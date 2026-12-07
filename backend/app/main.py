from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import DEFAULT_MIN_MARKET_CAP_BILLION, LARGE_CAP_UNIVERSE
from app.database import MonitorDatabase, utc_now_iso
from app.engine.decision import build_quick_trade_advice
from app.engine.pipeline import AnalysisPipeline
from app.models import (
    AddWatchlistRequest,
    PredictionRankingResponse,
    RankedStockPrediction,
    SchedulerStatus,
    StockAnalysisReport,
    UpdateSchedulerRequest,
    WatchlistItem,
)
from app.providers.market_data import validate_tw_symbol
from app.scheduler import MonitorScheduler

logger = logging.getLogger(__name__)

FRONTEND_DIST = Path(__file__).resolve().parent.parent.parent / "frontend" / "dist"


def create_app(
    db: MonitorDatabase | None = None,
    pipeline: AnalysisPipeline | None = None,
    enable_scheduler: bool | None = None,
) -> FastAPI:
    database = db or MonitorDatabase()
    analysis_pipeline = pipeline or AnalysisPipeline(database)
    scheduler = MonitorScheduler(database, analysis_pipeline)

    should_start_scheduler = (
        enable_scheduler
        if enable_scheduler is not None
        else os.environ.get("TW_MONITOR_DISABLE_SCHEDULER", "0") != "1"
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if should_start_scheduler:
            scheduler.start()
        try:
            yield
        finally:
            await scheduler.stop()

    app = FastAPI(
        title="台股 24 小時量化監控儀表板 API",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Expose internals on app.state for inspection/testing
    app.state.db = database
    app.state.pipeline = analysis_pipeline
    app.state.scheduler = scheduler
    large_cap_scan_lock = asyncio.Lock()

    def _build_ranking_response(
        min_market_cap_billion: float,
        bullish_only: bool,
        include_etf: bool,
        limit: int,
    ) -> PredictionRankingResponse:
        reports = database.get_all_cached_reports()
        watchlist_syms = database.get_watchlist_symbols()
        min_cap_twd = min_market_cap_billion * 1_000_000_000.0
        universe_set = set(LARGE_CAP_UNIVERSE)

        universe_scanned = sum(1 for r in reports if r.symbol in universe_set)
        excluded_small_cap = 0
        candidates: list[tuple[StockAnalysisReport, float]] = []

        for r in reports:
            if not include_etf and r.quote.is_etf:
                continue
            cap = r.quote.market_cap
            if cap is None or cap < min_cap_twd:
                excluded_small_cap += 1
                continue
            if r.prediction is None or r.quote.price is None or r.quote.price <= 0:
                continue
            if bullish_only and (
                r.prediction.predicted_return_pct <= 0.0
                or r.prediction.direction not in ("看多", "偏多震盪")
                or r.decision.action in ("減碼", "清倉")
            ):
                continue
            candidates.append((r, cap))

        candidates.sort(
            key=lambda pair: (
                pair[0].prediction.predicted_return_pct if pair[0].prediction else -999.0,
                pair[0].decision.composite_score,
                pair[1],
            ),
            reverse=True,
        )

        ranked_items: list[RankedStockPrediction] = []
        for idx, (r, cap) in enumerate(candidates[:limit], start=1):
            pred = r.prediction
            assert pred is not None
            catalyst = (
                r.decision.evidences[0].title
                if r.decision.evidences
                else pred.trend_signal
            )
            quick_advice = build_quick_trade_advice(
                action=r.decision.action,
                predicted_return_pct=pred.predicted_return_pct,
                confidence=pred.confidence,
                price=r.quote.price,
                predicted_price=pred.predicted_price,
                predicted_low=pred.predicted_low,
                predicted_high=pred.predicted_high,
            )
            ranked_items.append(
                RankedStockPrediction(
                    rank=idx,
                    symbol=r.symbol,
                    name=r.quote.name,
                    sector=r.quote.sector,
                    is_etf=r.quote.is_etf,
                    market_cap=cap,
                    market_cap_billion=round(cap / 1_000_000_000.0, 1),
                    market_cap_tier=r.quote.market_cap_tier,
                    price=r.quote.price,
                    change_percent=r.quote.change_percent,
                    predicted_price=pred.predicted_price,
                    predicted_low=pred.predicted_low,
                    predicted_high=pred.predicted_high,
                    predicted_return_pct=pred.predicted_return_pct,
                    tomorrow_return_pct=pred.tomorrow.predicted_return_pct if pred.tomorrow else None,
                    tomorrow_price=pred.tomorrow.predicted_price if pred.tomorrow else None,
                    short_term_return_pct=pred.short_term.predicted_return_pct if pred.short_term else None,
                    short_term_price=pred.short_term.predicted_price if pred.short_term else None,
                    direction=pred.direction,
                    confidence=pred.confidence,
                    action=r.decision.action,
                    composite_score=r.decision.composite_score,
                    fundamental_score=r.decision.fundamental_score,
                    sentiment_score=r.decision.sentiment_score,
                    trend_signal=pred.trend_signal,
                    key_catalyst=catalyst,
                    quick_advice=quick_advice,
                    in_watchlist=r.symbol in watchlist_syms,
                    updated_at=r.generated_at,
                )
            )

        cap_label = (
            f"{min_market_cap_billion / 1000:.1f} 兆"
            if min_market_cap_billion >= 1000
            else f"{min_market_cap_billion * 10:,.0f} 億"
        )
        filter_note = (
            f"嚴格大型股過濾：僅納入市值 ≥ 新台幣 {cap_label}元之大型權值／藍籌股"
            f"（已排除 {excluded_small_cap} 檔小型或市值未達標標的），"
            + ("僅顯示看多／偏多標的並依預估 30 日漲幅由高至低排序。" if bullish_only else "顯示全部達標大型股並依預估漲幅排序。")
        )

        return PredictionRankingResponse(
            items=ranked_items,
            min_market_cap_billion=min_market_cap_billion,
            bullish_only=bullish_only,
            include_etf=include_etf,
            total_cached_stocks=len(reports),
            qualified_count=len(candidates),
            excluded_small_cap_count=excluded_small_cap,
            universe_size=len(LARGE_CAP_UNIVERSE),
            universe_scanned_count=universe_scanned,
            generated_at=utc_now_iso(),
            filter_note=filter_note,
        )

    @app.get("/api/health")
    async def health() -> dict[str, str | bool]:
        return {"status": "ok", "scheduler_running": scheduler.running}

    @app.get("/api/watchlist", response_model=list[WatchlistItem])
    async def get_watchlist() -> list[WatchlistItem]:
        return database.list_watchlist()

    @app.post("/api/watchlist", response_model=WatchlistItem, status_code=201)
    async def add_watchlist_symbol(req: AddWatchlistRequest) -> WatchlistItem:
        try:
            sym = validate_tw_symbol(req.symbol)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        name, sector, is_etf = await analysis_pipeline.market_provider.resolve_symbol_meta(
            sym
        )
        return database.add_symbol(sym, name=name, sector=sector, is_etf=is_etf)

    @app.delete("/api/watchlist/{symbol}")
    async def delete_watchlist_symbol(symbol: str) -> dict[str, str | bool]:
        try:
            sym = validate_tw_symbol(symbol)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        removed = database.remove_symbol(sym)
        if not removed:
            raise HTTPException(status_code=404, detail=f"監控清單中找不到代號 {sym}")
        return {"removed": True, "symbol": sym}

    @app.get("/api/stocks/{symbol}/analysis", response_model=StockAnalysisReport)
    async def get_stock_analysis(
        symbol: str,
        refresh: bool = Query(default=False, description="是否強制重新執行四步驟分析流程"),
    ) -> StockAnalysisReport:
        try:
            sym = validate_tw_symbol(symbol)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if not refresh:
            cached = database.get_report(sym)
            if cached is not None:
                return cached
        return await analysis_pipeline.run(sym, trigger="manual")

    @app.post("/api/stocks/{symbol}/analyze", response_model=StockAnalysisReport)
    async def trigger_stock_analysis(symbol: str) -> StockAnalysisReport:
        try:
            sym = validate_tw_symbol(symbol)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return await analysis_pipeline.run(sym, trigger="manual")

    @app.get("/api/predictions/ranking", response_model=PredictionRankingResponse)
    async def get_prediction_ranking(
        min_market_cap_billion: float = Query(
            default=DEFAULT_MIN_MARKET_CAP_BILLION,
            ge=0.0,
            le=50000.0,
            description="最低市值門檻（新台幣十億元，預設 100 = 1,000 億元，排除小型股）",
        ),
        bullish_only: bool = Query(
            default=True,
            description="是否僅顯示看多／偏多看好標的",
        ),
        include_etf: bool = Query(
            default=False,
            description="是否包含 ETF 標的",
        ),
        limit: int = Query(default=20, ge=1, le=50),
    ) -> PredictionRankingResponse:
        return _build_ranking_response(
            min_market_cap_billion=min_market_cap_billion,
            bullish_only=bullish_only,
            include_etf=include_etf,
            limit=limit,
        )

    @app.post("/api/predictions/scan-large-caps", response_model=PredictionRankingResponse)
    async def scan_large_cap_universe(
        min_market_cap_billion: float = Query(
            default=DEFAULT_MIN_MARKET_CAP_BILLION,
            ge=0.0,
            le=50000.0,
        ),
        bullish_only: bool = Query(default=True),
        include_etf: bool = Query(default=False),
        limit: int = Query(default=20, ge=1, le=50),
    ) -> PredictionRankingResponse:
        async with large_cap_scan_lock:
            sem = asyncio.Semaphore(4)

            async def _scan_one(sym: str) -> None:
                async with sem:
                    try:
                        await analysis_pipeline.run(sym, trigger="manual")
                    except Exception as exc:
                        logger.warning("Large-cap scan failed for %s: %s", sym, exc)

            await asyncio.gather(*(_scan_one(s) for s in LARGE_CAP_UNIVERSE))

        return _build_ranking_response(
            min_market_cap_billion=min_market_cap_billion,
            bullish_only=bullish_only,
            include_etf=include_etf,
            limit=limit,
        )

    @app.get("/api/news")
    async def get_aggregated_news(
        symbol: str | None = Query(default=None),
        sentiment: str | None = Query(default=None),
        limit: int = Query(default=40, ge=1, le=100),
    ) -> list[dict]:
        return database.get_all_cached_news(
            limit=limit, symbol=symbol, sentiment=sentiment
        )

    @app.get("/api/scheduler/status", response_model=SchedulerStatus)
    async def get_scheduler_status() -> SchedulerStatus:
        return scheduler.status()

    @app.post("/api/scheduler/scan-all", response_model=SchedulerStatus)
    async def trigger_scan_all() -> SchedulerStatus:
        await scheduler.scan_all(trigger="manual")
        return scheduler.status()

    @app.put("/api/scheduler/config", response_model=SchedulerStatus)
    async def update_scheduler_config(req: UpdateSchedulerRequest) -> SchedulerStatus:
        scheduler.set_interval(req.interval_seconds)
        return scheduler.status()

    # Serve built React frontend if available
    if FRONTEND_DIST.exists() and (FRONTEND_DIST / "index.html").exists():
        assets_dir = FRONTEND_DIST / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        dist_root = FRONTEND_DIST.resolve()

        @app.get("/{full_path:path}")
        async def serve_spa(full_path: str) -> FileResponse:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API route not found")
            if full_path:
                candidate = (FRONTEND_DIST / full_path).resolve()
                if candidate.is_relative_to(dist_root) and candidate.is_file():
                    return FileResponse(str(candidate))
            return FileResponse(str(FRONTEND_DIST / "index.html"))

    return app


app = create_app()
