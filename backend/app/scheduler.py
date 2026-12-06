from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone

from app.config import (
    DEFAULT_POLL_INTERVAL_SECONDS,
    MAX_POLL_INTERVAL_SECONDS,
    MIN_POLL_INTERVAL_SECONDS,
)
from app.database import MonitorDatabase, utc_now_iso
from app.engine.pipeline import AnalysisPipeline
from app.models import SchedulerStatus

logger = logging.getLogger(__name__)


class MonitorScheduler:
    """24-hour background monitoring loop for all symbols in the Watchlist."""

    def __init__(
        self,
        db: MonitorDatabase,
        pipeline: AnalysisPipeline,
        interval_seconds: int = DEFAULT_POLL_INTERVAL_SECONDS,
        initial_delay_seconds: float = 2.0,
    ) -> None:
        self.db = db
        self.pipeline = pipeline
        self.interval_seconds = max(
            MIN_POLL_INTERVAL_SECONDS,
            min(MAX_POLL_INTERVAL_SECONDS, interval_seconds),
        )
        self.initial_delay_seconds = max(0.0, initial_delay_seconds)
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._reschedule_event = asyncio.Event()
        self._scan_lock = asyncio.Lock()
        self.running: bool = False
        self.last_run_at: str | None = None
        self.next_run_at: str | None = None
        self.total_runs: int = 0
        self.last_scanned_symbols: list[str] = []
        self.last_error: str | None = None

    def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop_event.clear()
        self._reschedule_event.clear()
        self.running = True
        self._task = asyncio.create_task(self._loop(), name="tw-stock-24h-monitor")

    async def stop(self) -> None:
        self.running = False
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    def set_interval(self, interval_seconds: int) -> None:
        self.interval_seconds = max(
            MIN_POLL_INTERVAL_SECONDS,
            min(MAX_POLL_INTERVAL_SECONDS, interval_seconds),
        )
        if self.running:
            self.next_run_at = (
                datetime.now(timezone.utc) + timedelta(seconds=self.interval_seconds)
            ).isoformat()
            self._reschedule_event.set()

    def status(self) -> SchedulerStatus:
        return SchedulerStatus(
            running=self.running,
            interval_seconds=self.interval_seconds,
            last_run_at=self.last_run_at,
            next_run_at=self.next_run_at,
            total_runs=self.total_runs,
            last_scanned_symbols=list(self.last_scanned_symbols),
            last_error=self.last_error,
        )

    async def scan_all(self, trigger: str = "scheduled") -> list[str]:
        async with self._scan_lock:
            items = self.db.list_watchlist()
            symbols = [item.symbol for item in items]
            scanned: list[str] = []
            errors: list[str] = []

            sem = asyncio.Semaphore(3)

            async def _run_one(sym: str) -> None:
                async with sem:
                    try:
                        await self.pipeline.run(
                            sym,
                            trigger="scheduled" if trigger == "scheduled" else "manual",
                        )
                        scanned.append(sym)
                    except Exception as exc:
                        logger.warning("Scheduled scan failed for %s: %s", sym, exc)
                        errors.append(f"{sym}: {exc}")

            await asyncio.gather(*(_run_one(s) for s in symbols))

            self.last_run_at = utc_now_iso()
            self.total_runs += 1
            self.last_scanned_symbols = scanned
            self.last_error = "; ".join(errors) if errors else None
            return scanned

    async def _wait_for_next_cycle(self) -> bool:
        """Wait for current interval, waking early if stopped or rescheduled.

        Returns True if the loop should proceed to the next scan, False if stopped.
        """
        while not self._stop_event.is_set():
            self._reschedule_event.clear()
            timeout = self.interval_seconds
            self.next_run_at = (
                datetime.now(timezone.utc) + timedelta(seconds=timeout)
            ).isoformat()

            stop_task = asyncio.create_task(self._stop_event.wait())
            resched_task = asyncio.create_task(self._reschedule_event.wait())
            try:
                done, pending = await asyncio.wait(
                    {stop_task, resched_task},
                    timeout=timeout,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for p in pending:
                    p.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)

                if self._stop_event.is_set():
                    return False
                if resched_task in done:
                    # Interval was updated — immediately re-wait with the new interval
                    continue
                return True
            except asyncio.CancelledError:
                stop_task.cancel()
                resched_task.cancel()
                raise
        return False

    async def _loop(self) -> None:
        # Initial warm-up delay so server starts immediately without blocking
        try:
            if self.initial_delay_seconds > 0:
                await asyncio.sleep(self.initial_delay_seconds)
            while not self._stop_event.is_set():
                await self.scan_all(trigger="scheduled")
                should_continue = await self._wait_for_next_cycle()
                if not should_continue:
                    break
        except asyncio.CancelledError:
            self.running = False
            raise
