from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from app.database import MonitorDatabase
from app.engine.pipeline import AnalysisPipeline
from app.main import create_app
from app.providers.market_data import MarketDataProvider, TWSECache
from app.providers.news_provider import NewsProvider
from app.scheduler import MonitorScheduler


@pytest.mark.asyncio
async def test_news_query_avoids_english_company_name_in_zhtw():
    provider = NewsProvider()
    captured_queries: list[str] = []

    async def fake_gnews(query: str, max_items: int = 10) -> list[dict[str, Any]]:
        captured_queries.append(query)
        return []

    with (
        patch.object(provider, "_fetch_google_news_rss", side_effect=fake_gnews),
        patch.object(provider, "_fetch_cnyes_filtered", new=AsyncMock(return_value=[])),
    ):
        await provider.fetch_news_and_earnings("6488", "GLOBALWAFERS CO LTD", is_etf=False)
        assert captured_queries
        assert all("GLOBALWAFERS" not in q for q in captured_queries)
        assert any("6488 台股" in q for q in captured_queries)

        captured_queries.clear()
        await provider.fetch_news_and_earnings("6488", "環球晶", is_etf=False)
        assert any("6488 環球晶" in q for q in captured_queries)


@pytest.mark.asyncio
async def test_tpex_otc_resolution_and_metrics():
    provider = MarketDataProvider()
    cache = provider.twse_cache
    # Pre-populate TPEX cache and mark TWSE cache fresh but empty for 6488
    cache._bwibbu = {"2330": {"Code": "2330", "Name": "台積電"}}
    cache._bwibbu_ts = 1e12
    cache._day_all = {"2330": {"Code": "2330", "Name": "台積電"}}
    cache._day_all_ts = 1e12
    cache._tpex_quotes = {
        "6488": {
            "SecuritiesCompanyCode": "6488",
            "CompanyName": "環球晶",
            "Close": "578.00",
            "Change": "-24.00",
            "TradingShares": "7008000",
        }
    }
    cache._tpex_quotes_ts = 1e12
    cache._tpex_pe = {
        "6488": {
            "SecuritiesCompanyCode": "6488",
            "CompanyName": "環球晶",
            "PriceEarningRatio": "32.55",
            "YieldRatio": "1.33",
            "PriceBookRatio": "2.09",
        }
    }
    cache._tpex_pe_ts = 1e12

    name, sector, is_etf = await provider.resolve_symbol_meta("6488")
    assert name == "環球晶"
    assert sector == "台股上櫃"
    assert is_etf is False

    # Even if yfinance fails completely, TPEX fallback provides price, PE, PB, dividend yield
    with patch.object(provider, "_fetch_yfinance_sync", return_value={"ok": False}):
        quote, raw = await provider.fetch_market_and_financials("6488")
        assert quote.name == "環球晶"
        assert quote.market == "TPEX"
        assert quote.price == 578.0
        assert quote.change == -24.0
        assert quote.dividend_yield == 1.33
        assert quote.pb_ratio == 2.09
        assert raw.pe_ratio == 32.55
        assert "TPEX OpenAPI" in quote.data_source


@pytest.mark.asyncio
async def test_offline_resilience_when_all_external_providers_fail(tmp_path: Path):
    db = MonitorDatabase(db_path=tmp_path / "offline.db")
    market_provider = MarketDataProvider()
    news_provider = NewsProvider()
    pipeline = AnalysisPipeline(
        db=db, market_provider=market_provider, news_provider=news_provider
    )

    failing_client = AsyncMock()
    failing_client.__aenter__.return_value = failing_client
    failing_client.get.side_effect = httpx.ConnectError("Offline simulated")

    with (
        patch("app.providers.market_data.httpx.AsyncClient", return_value=failing_client),
        patch("app.providers.news_provider.httpx.AsyncClient", return_value=failing_client),
        patch.object(market_provider, "_fetch_yfinance_sync", return_value={"ok": False}),
    ):
        report = await pipeline.run("2330", trigger="manual")

    assert report.symbol == "2330"
    assert report.quote.price is None
    assert report.pipeline_steps[0].status == "partial"
    assert len(report.financial_health) == 5
    for m in report.financial_health:
        assert m.market_reference
        assert m.high_low_meaning
        assert m.price_impact
    assert report.decision.action in {"強力買進", "分批建倉", "觀望", "減碼", "清倉"}
    assert len(report.decision.evidences) == 3

    # Verify TWSECache failure backoff avoids hammering the failed endpoint on immediate retry
    call_count_after_first = failing_client.get.call_count
    await market_provider.twse_cache.get_bwibbu("2454")
    assert failing_client.get.call_count == call_count_after_first


@pytest.mark.asyncio
async def test_scheduler_set_interval_wakes_loop_immediately(tmp_path: Path):
    db = MonitorDatabase(db_path=tmp_path / "sched.db")

    class FastMockPipeline:
        def __init__(self) -> None:
            self.calls = 0

        async def run(self, symbol: str, trigger: str = "scheduled"):
            self.calls += 1
            return None

    mock_pipe = FastMockPipeline()
    sched = MonitorScheduler(
        db=db,
        pipeline=mock_pipe,  # type: ignore[arg-type]
        interval_seconds=3600,
        initial_delay_seconds=0.0,
    )
    sched.start()
    try:
        # Wait for first initial scan to complete
        for _ in range(50):
            if sched.total_runs >= 1:
                break
            await asyncio.sleep(0.02)
        assert sched.total_runs == 1

        # Now shorten interval directly and wake the loop — bypass clamp only for sub-second test
        sched.interval_seconds = 0.05  # type: ignore[assignment]
        sched._reschedule_event.set()

        # The loop MUST wake up and run a 2nd scan within 0.5s (not sleep 3600s!)
        for _ in range(40):
            if sched.total_runs >= 2:
                break
            await asyncio.sleep(0.02)
        assert sched.total_runs >= 2
    finally:
        await sched.stop()


@pytest.mark.asyncio
async def test_api_news_filters_before_limit_and_excludes_non_watchlist(tmp_path: Path):
    db = MonitorDatabase(db_path=tmp_path / "news_filter.db")

    from tests.test_api import FakeMarketProvider, FakeNewsProvider

    pipeline = AnalysisPipeline(
        db=db,
        market_provider=FakeMarketProvider(),  # type: ignore[arg-type]
        news_provider=FakeNewsProvider(),  # type: ignore[arg-type]
    )
    app = create_app(db=db, pipeline=pipeline, enable_scheduler=False)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Analyze 2330 (in watchlist) and 2317 (NOT in watchlist)
        await client.post("/api/stocks/2330/analyze")
        await client.post("/api/stocks/2317/analyze")

        # 2317 is not in watchlist, so /api/news should NOT include 2317
        r_all = await client.get("/api/news")
        assert r_all.status_code == 200
        symbols = {item["symbol"] for item in r_all.json()}
        assert "2330" in symbols
        assert "2317" not in symbols

        # Filtering by symbol + sentiment works accurately
        r_bear = await client.get("/api/news?symbol=2330&sentiment=利空&limit=1")
        assert r_bear.status_code == 200
        items = r_bear.json()
        assert len(items) == 1
        assert items[0]["symbol"] == "2330"
        assert items[0]["sentiment"] == "利空"
