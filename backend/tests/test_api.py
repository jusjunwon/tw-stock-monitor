from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from app.database import MonitorDatabase
from app.engine.pipeline import AnalysisPipeline
from app.main import create_app
from app.models import EarningsBrief, NewsItem, QuoteSnapshot, RawFinancialMetrics


class FakeMarketProvider:
    async def resolve_symbol_meta(self, symbol: str) -> tuple[str, str, bool]:
        if symbol == "2317":
            return "鴻海", "電腦及週邊設備", False
        return symbol, "台股", symbol.startswith("00")

    async def fetch_market_and_financials(
        self, symbol: str
    ) -> tuple[QuoteSnapshot, RawFinancialMetrics]:
        is_etf = symbol.startswith("00")
        quote = QuoteSnapshot(
            symbol=symbol,
            name="元大台灣50" if symbol == "0050" else ("台積電" if symbol == "2330" else symbol),
            sector="市值型 ETF" if is_etf else "半導體晶圓代工",
            is_etf=is_etf,
            price=1000.0,
            previous_close=985.0,
            change=15.0,
            change_percent=1.52,
            volume=32000,
            data_source="MockProvider",
        )
        raw = RawFinancialMetrics(
            eps=None if is_etf else 42.5,
            gross_margin=None if is_etf else 56.2,
            pe_ratio=19.8,
            revenue_yoy=26.4,
            revenue_qoq=8.5,
            data_sources=["MockProvider"],
        )
        return quote, raw


class FakeNewsProvider:
    async def fetch_news_and_earnings(
        self, symbol: str, name: str, is_etf: bool = False
    ) -> tuple[list[NewsItem], EarningsBrief]:
        items = [
            NewsItem(
                id=f"{symbol}-1",
                symbol=symbol,
                title=f"{name}法說報喜，毛利率優於預期外資買超",
                summary="法人看好全年成長動能。",
                source="鉅亨網",
                url=f"https://example.com/{symbol}/1",
                published_at="2026-12-06T08:00:00+00:00",
                category="法說會與季報",
                sentiment="利多",
                sentiment_score=0.72,
                matched_keywords=["利多:法說報喜", "利多:優於預期"],
            ),
            NewsItem(
                id=f"{symbol}-2",
                symbol=symbol,
                title=f"{name}短線面臨匯損與關稅風險觀察",
                summary="分析師提醒留意匯率波動。",
                source="經濟日報",
                url=f"https://example.com/{symbol}/2",
                published_at="2026-12-06T07:00:00+00:00",
                category="專家觀點",
                sentiment="利空",
                sentiment_score=-0.45,
                matched_keywords=["利空:匯損", "利空:關稅風險"],
            ),
        ]
        brief = EarningsBrief(
            headline=f"{symbol} {name} 最新法說與季報摘要",
            highlights=[f"[利多] {name}法說報喜，毛利率優於預期外資買超"],
            sources=["鉅亨網"],
        )
        return items, brief


@pytest.fixture
def test_app(tmp_path: Path):
    db = MonitorDatabase(db_path=tmp_path / "test_monitor.db")
    pipeline = AnalysisPipeline(
        db=db,
        market_provider=FakeMarketProvider(),  # type: ignore[arg-type]
        news_provider=FakeNewsProvider(),  # type: ignore[arg-type]
    )
    return create_app(db=db, pipeline=pipeline, enable_scheduler=False)


@pytest.mark.asyncio
async def test_default_watchlist_and_crud(test_app):
    transport = httpx.ASGITransport(app=test_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r = await client.get("/api/watchlist")
        assert r.status_code == 200
        symbols = [item["symbol"] for item in r.json()]
        assert symbols == ["2330", "2454", "3008", "0050", "00631L"]

        # Add valid symbol 2317
        r_add = await client.post("/api/watchlist", json={"symbol": "2317"})
        assert r_add.status_code == 201
        assert r_add.json()["symbol"] == "2317"
        assert r_add.json()["name"] == "鴻海"

        # Invalid symbol rejected
        r_bad = await client.post("/api/watchlist", json={"symbol": "INVALID!!"})
        assert r_bad.status_code == 400

        # Delete 2317
        r_del = await client.delete("/api/watchlist/2317")
        assert r_del.status_code == 200
        assert r_del.json()["removed"] is True

        # Delete again -> 404
        r_del2 = await client.delete("/api/watchlist/2317")
        assert r_del2.status_code == 404


@pytest.mark.asyncio
async def test_four_step_analysis_and_scheduler(test_app):
    transport = httpx.ASGITransport(app=test_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r = await client.post("/api/stocks/2330/analyze")
        assert r.status_code == 200
        data = r.json()
        assert data["symbol"] == "2330"
        assert len(data["pipeline_steps"]) == 4
        assert [s["step"] for s in data["pipeline_steps"]] == [1, 2, 3, 4]
        assert len(data["financial_health"]) == 5
        for m in data["financial_health"]:
            assert m["market_reference"]
            assert m["high_low_meaning"]
            assert m["price_impact"]
        assert data["decision"]["action"] in {
            "強力買進",
            "分批建倉",
            "觀望",
            "減碼",
            "清倉",
        }
        assert len(data["decision"]["evidences"]) == 3
        assert len(data["news"]) == 2

        # Cached read works without error
        r_cached = await client.get("/api/stocks/2330/analysis?refresh=false")
        assert r_cached.status_code == 200
        assert r_cached.json()["generated_at"] == data["generated_at"]

        # Aggregated news endpoint supports sentiment filtering
        r_news = await client.get("/api/news?sentiment=利多")
        assert r_news.status_code == 200
        assert all(n["sentiment"] == "利多" for n in r_news.json())

        # Scheduler scan-all & config update
        r_scan = await client.post("/api/scheduler/scan-all")
        assert r_scan.status_code == 200
        assert len(r_scan.json()["last_scanned_symbols"]) == 5

        r_cfg = await client.put("/api/scheduler/config", json={"interval_seconds": 300})
        assert r_cfg.status_code == 200
        assert r_cfg.json()["interval_seconds"] == 300

        # Out-of-range interval rejected
        r_cfg_bad = await client.put("/api/scheduler/config", json={"interval_seconds": 10})
        assert r_cfg_bad.status_code == 422


@pytest.mark.asyncio
async def test_spa_frontend_served(test_app):
    transport = httpx.ASGITransport(app=test_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r = await client.get("/")
        assert r.status_code == 200
        assert '<div id="root"></div>' in r.text

