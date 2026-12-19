from __future__ import annotations

from contextlib import contextmanager
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from app.config import (
    DB_PATH,
    DEFAULT_WATCHLIST,
    KNOWN_TICKERS,
    LARGE_CAP_UNIVERSE,
    classify_market_cap_tier,
    get_fallback_market_cap,
    is_etf_symbol,
)
from app.engine.predictor import generate_prediction
from app.models import StockAnalysisReport, WatchlistItem


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class MonitorDatabase:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self._seed_default_watchlist()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS watchlist (
                    symbol TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    sector TEXT NOT NULL DEFAULT '',
                    is_etf INTEGER NOT NULL DEFAULT 0,
                    added_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS analysis_cache (
                    symbol TEXT PRIMARY KEY,
                    report_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS app_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )

    def _seed_default_watchlist(self) -> None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM app_meta WHERE key = 'seeded_defaults'"
            ).fetchone()
            if row is not None:
                return
            now = utc_now_iso()
            for sym in DEFAULT_WATCHLIST:
                info = KNOWN_TICKERS.get(sym, {})
                conn.execute(
                    """
                    INSERT OR IGNORE INTO watchlist (symbol, name, sector, is_etf, added_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        sym,
                        info.get("name", sym),
                        info.get("sector", "台股"),
                        1 if info.get("is_etf", is_etf_symbol(sym)) else 0,
                        now,
                    ),
                )
            conn.execute(
                "INSERT OR REPLACE INTO app_meta (key, value) VALUES ('seeded_defaults', '1')"
            )

    def list_watchlist(self) -> list[WatchlistItem]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT w.symbol, w.name, w.sector, w.is_etf, w.added_at,
                       c.report_json, c.updated_at
                FROM watchlist w
                LEFT JOIN analysis_cache c ON w.symbol = c.symbol
                ORDER BY w.rowid ASC
                """
            ).fetchall()

        items: list[WatchlistItem] = []
        for r in rows:
            price = None
            change = None
            change_pct = None
            market_cap = None
            market_cap_tier = ""
            decision = None
            composite = None
            sentiment_label = None
            predicted_return_pct = None
            predicted_price = None
            prediction_direction = None
            last_analyzed = r["updated_at"]

            if r["report_json"]:
                try:
                    data = json.loads(r["report_json"])
                    if not data.get("prediction"):
                        hydrated = self._hydrate_report(
                            StockAnalysisReport.model_validate(data)
                        )
                        data = hydrated.model_dump()
                    q = data.get("quote", {})
                    d = data.get("decision", {})
                    s = data.get("sentiment_summary", {})
                    p = data.get("prediction") or {}
                    price = q.get("price")
                    change = q.get("change")
                    change_pct = q.get("change_percent")
                    market_cap = q.get("market_cap") or get_fallback_market_cap(r["symbol"])
                    market_cap_tier = q.get("market_cap_tier") or classify_market_cap_tier(
                        market_cap, is_etf=bool(r["is_etf"])
                    )
                    decision = d.get("action")
                    composite = d.get("composite_score")
                    sentiment_label = s.get("overall_label")
                    predicted_return_pct = p.get("predicted_return_pct")
                    predicted_price = p.get("predicted_price")
                    prediction_direction = p.get("direction")
                except Exception:
                    pass

            items.append(
                WatchlistItem(
                    symbol=r["symbol"],
                    name=r["name"],
                    sector=r["sector"],
                    is_etf=bool(r["is_etf"]),
                    added_at=r["added_at"],
                    price=price,
                    change=change,
                    change_percent=change_pct,
                    market_cap=market_cap,
                    market_cap_tier=market_cap_tier,
                    decision=decision,
                    composite_score=composite,
                    sentiment_label=sentiment_label,
                    predicted_return_pct=predicted_return_pct,
                    predicted_price=predicted_price,
                    prediction_direction=prediction_direction,
                    last_analyzed_at=last_analyzed,
                )
            )
        return items

    def add_symbol(
        self, symbol: str, name: str, sector: str = "", is_etf: bool = False
    ) -> WatchlistItem:
        sym = symbol.strip().upper()
        now = utc_now_iso()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT symbol, name, sector, is_etf, added_at FROM watchlist WHERE symbol = ?",
                (sym,),
            ).fetchone()
            if existing:
                return WatchlistItem(
                    symbol=existing["symbol"],
                    name=existing["name"],
                    sector=existing["sector"],
                    is_etf=bool(existing["is_etf"]),
                    added_at=existing["added_at"],
                )
            conn.execute(
                """
                INSERT INTO watchlist (symbol, name, sector, is_etf, added_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (sym, name, sector, 1 if is_etf else 0, now),
            )
        return WatchlistItem(
            symbol=sym,
            name=name,
            sector=sector,
            is_etf=is_etf,
            added_at=now,
        )

    def update_symbol_meta(
        self, symbol: str, name: str, sector: str, is_etf: bool
    ) -> None:
        sym = symbol.strip().upper()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE watchlist
                SET name = ?, sector = ?, is_etf = ?
                WHERE symbol = ?
                """,
                (name, sector, 1 if is_etf else 0, sym),
            )

    def remove_symbol(self, symbol: str) -> bool:
        sym = symbol.strip().upper()
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM watchlist WHERE symbol = ?", (sym,))
            # Keep analysis cache for curated large-cap universe symbols so removing
            # from personal watchlist does not erase them from the large-cap ranking.
            if sym not in LARGE_CAP_UNIVERSE:
                conn.execute("DELETE FROM analysis_cache WHERE symbol = ?", (sym,))
            return cur.rowcount > 0

    def save_report(self, report: StockAnalysisReport) -> None:
        sym = report.symbol.strip().upper()
        payload = report.model_dump_json()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO analysis_cache (symbol, report_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    report_json = excluded.report_json,
                    updated_at = excluded.updated_at
                """,
                (sym, payload, report.generated_at),
            )
            conn.execute(
                """
                UPDATE watchlist
                SET name = ?, sector = ?, is_etf = ?
                WHERE symbol = ?
                """,
                (
                    report.quote.name,
                    report.quote.sector,
                    1 if report.quote.is_etf else 0,
                    sym,
                ),
            )

    def _hydrate_report(self, report: StockAnalysisReport) -> StockAnalysisReport:
        """Ensure legacy cached reports have market_cap tier and prediction populated."""
        if report.quote.market_cap is None:
            fb_cap = get_fallback_market_cap(report.symbol)
            if fb_cap is not None:
                report.quote.market_cap = fb_cap
        if not report.quote.market_cap_tier:
            report.quote.market_cap_tier = classify_market_cap_tier(
                report.quote.market_cap, is_etf=report.quote.is_etf
            )
        if (
            report.prediction is None
            or report.prediction.tomorrow is None
            or report.prediction.short_term is None
        ):
            report.prediction = generate_prediction(
                report.quote,
                report.raw_metrics,
                report.financial_health,
                report.decision,
                news=report.news,
            )
        return report

    def get_report(self, symbol: str) -> StockAnalysisReport | None:
        sym = symbol.strip().upper()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT report_json FROM analysis_cache WHERE symbol = ?",
                (sym,),
            ).fetchone()
        if not row:
            return None
        report = StockAnalysisReport.model_validate_json(row["report_json"])
        return self._hydrate_report(report)

    def get_watchlist_symbols(self) -> set[str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT symbol FROM watchlist").fetchall()
        return {str(r["symbol"]).strip().upper() for r in rows}

    def get_all_cached_reports(self) -> list[StockAnalysisReport]:
        with self._connect() as conn:
            rows = conn.execute("SELECT report_json FROM analysis_cache").fetchall()
        reports: list[StockAnalysisReport] = []
        for r in rows:
            try:
                report = StockAnalysisReport.model_validate_json(r["report_json"])
                reports.append(self._hydrate_report(report))
            except Exception:
                continue
        return reports

    def get_all_cached_news(
        self,
        limit: int = 50,
        symbol: str | None = None,
        sentiment: str | None = None,
    ) -> list[dict[str, Any]]:
        sym_filter = symbol.strip().upper() if symbol else None
        sent_filter = sentiment if sentiment in ("利多", "利空", "中立") else None

        with self._connect() as conn:
            if sym_filter:
                rows = conn.execute(
                    """
                    SELECT c.report_json
                    FROM analysis_cache c
                    INNER JOIN watchlist w ON w.symbol = c.symbol
                    WHERE c.symbol = ?
                    """,
                    (sym_filter,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT c.report_json
                    FROM analysis_cache c
                    INNER JOIN watchlist w ON w.symbol = c.symbol
                    """
                ).fetchall()

        all_news: list[dict[str, Any]] = []
        seen_urls: set[str] = set()
        for r in rows:
            try:
                data = json.loads(r["report_json"])
                for item in data.get("news", []):
                    if sym_filter and item.get("symbol") != sym_filter:
                        continue
                    if sent_filter and item.get("sentiment") != sent_filter:
                        continue
                    key = item.get("url") or item.get("title")
                    if key and key not in seen_urls:
                        seen_urls.add(key)
                        all_news.append(item)
            except Exception:
                continue
        all_news.sort(key=lambda x: x.get("published_at", ""), reverse=True)
        return all_news[:limit]
