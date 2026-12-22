from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from app.config import LARGE_CAP_UNIVERSE
from app.database import MonitorDatabase
from app.engine.analyzer import analyze_financial_metrics
from app.engine.decision import generate_decision
from app.engine.pipeline import AnalysisPipeline
from app.engine.predictor import generate_prediction
from app.main import create_app
from app.models import (
    EarningsBrief,
    InstitutionalFlowSnapshot,
    NewsItem,
    OvernightMacroSnapshot,
    QuoteSnapshot,
    RawFinancialMetrics,
)


def _make_sentiment(score: float, label: str) -> dict[str, int | float | str]:
    return {
        "total": 2,
        "bullish_count": 2 if label == "利多" else 0,
        "bearish_count": 2 if label == "利空" else 0,
        "neutral_count": 2 if label == "中立" else 0,
        "average_polarity": (score - 50.0) / 50.0,
        "score_0_100": score,
        "overall_label": label,
    }


def test_prediction_bullish_stock_has_positive_upside_and_valid_band():
    quote = QuoteSnapshot(
        symbol="2330",
        name="台積電",
        sector="半導體晶圓代工",
        is_etf=False,
        price=1000.0,
        market_cap=26_000_000_000_000.0,
        ma5=985.0,
        ma20=950.0,
        ma60=910.0,
        rsi_14=60.0,
        volatility_pct=24.0,
    )
    raw = RawFinancialMetrics(
        eps=48.0,
        gross_margin=57.0,
        pe_ratio=16.0,
        revenue_yoy=32.0,
        revenue_qoq=11.0,
    )
    metrics = analyze_financial_metrics(quote, raw)
    decision = generate_decision(quote, metrics, [], _make_sentiment(82.0, "利多"))
    pred = generate_prediction(quote, raw, metrics, decision)

    assert pred.horizon_days == 30
    assert pred.predicted_return_pct > 5.0
    assert pred.predicted_return_pct <= 22.0
    assert pred.direction == "看多"
    assert pred.predicted_price is not None and pred.predicted_price > 1000.0
    assert pred.predicted_low is not None and pred.predicted_high is not None
    assert pred.predicted_low < pred.predicted_price < pred.predicted_high
    assert len(pred.factors) == 4
    assert 32.0 <= pred.confidence <= 92.0


def test_prediction_bearish_stock_has_negative_return():
    quote = QuoteSnapshot(
        symbol="3008",
        name="大立光",
        sector="光學鏡頭",
        is_etf=False,
        price=2000.0,
        market_cap=300_000_000_000.0,
        ma5=2050.0,
        ma20=2120.0,
        ma60=2250.0,
        rsi_14=38.0,
        volatility_pct=30.0,
    )
    raw = RawFinancialMetrics(
        eps=-2.0,
        gross_margin=30.0,
        pe_ratio=45.0,
        revenue_yoy=-25.0,
        revenue_qoq=-18.0,
    )
    metrics = analyze_financial_metrics(quote, raw)
    decision = generate_decision(quote, metrics, [], _make_sentiment(18.0, "利空"))
    pred = generate_prediction(quote, raw, metrics, decision)

    assert pred.predicted_return_pct < -5.0
    assert pred.predicted_return_pct >= -18.0
    assert pred.direction == "看空"
    assert pred.predicted_price is not None and pred.predicted_price < 2000.0


def test_prediction_missing_price_and_empty_history_safe():
    quote = QuoteSnapshot(
        symbol="9999",
        name="測試股",
        sector="台股",
        is_etf=False,
        price=None,
        price_history=[],
    )
    raw = RawFinancialMetrics()
    metrics = analyze_financial_metrics(quote, raw)
    decision = generate_decision(quote, metrics, [], _make_sentiment(50.0, "中立"))
    pred = generate_prediction(quote, raw, metrics, decision)

    assert pred.current_price is None
    assert pred.predicted_price is None
    assert pred.predicted_low is None
    assert pred.predicted_high is None
    assert pred.direction == "中性盤整"
    assert len(pred.factors) == 4


def test_prediction_fallback_technicals_computed_from_price_history():
    history = [{"date": f"11/{i:02d}", "close": 100.0 + i * 1.2} for i in range(1, 25)]
    quote = QuoteSnapshot(
        symbol="2317",
        name="鴻海",
        sector="AI 伺服器與電子代工",
        is_etf=False,
        price=history[-1]["close"],
        price_history=history,
    )
    raw = RawFinancialMetrics(eps=12.0, gross_margin=6.5, pe_ratio=14.0, revenue_yoy=18.0, revenue_qoq=6.0)
    metrics = analyze_financial_metrics(quote, raw)
    decision = generate_decision(quote, metrics, [], _make_sentiment(65.0, "利多"))
    pred = generate_prediction(quote, raw, metrics, decision)

    assert pred.ma5 is not None
    assert pred.ma20 is not None
    assert pred.ma5 > pred.ma20
    assert pred.rsi_14 is not None and pred.rsi_14 > 50.0
    assert pred.volatility_pct is not None


class RankingMockMarketProvider:
    async def resolve_symbol_meta(self, symbol: str) -> tuple[str, str, bool]:
        return symbol, "台股", symbol.startswith("00")

    async def fetch_market_and_financials(
        self, symbol: str
    ) -> tuple[QuoteSnapshot, RawFinancialMetrics]:
        # Simulate diverse stocks:
        # 2330: mega-cap super bullish
        # 2317: large-cap moderately bullish
        # 2454: large-cap bearish
        # 9991: small junk stock (NT$5B market cap) with huge fake upside -> MUST be excluded!
        # 0050: large ETF -> excluded when include_etf=False
        is_etf = symbol.startswith("00")
        if symbol == "9991":
            return (
                QuoteSnapshot(
                    symbol="9991",
                    name="小小投機股",
                    sector="小型股",
                    is_etf=False,
                    price=12.5,
                    market_cap=5_000_000_000.0,  # 50 億 (< 1000 億)
                    market_cap_tier="中小型股 (<500億)",
                    ma5=12.0,
                    ma20=11.0,
                    ma60=10.0,
                    rsi_14=62.0,
                ),
                RawFinancialMetrics(eps=8.0, gross_margin=55.0, pe_ratio=8.0, revenue_yoy=45.0, revenue_qoq=20.0),
            )
        if symbol == "2454":
            return (
                QuoteSnapshot(
                    symbol="2454",
                    name="聯發科",
                    sector="IC 設計",
                    is_etf=False,
                    price=1200.0,
                    market_cap=2_100_000_000_000.0,
                    market_cap_tier="超大型權值股 (≥1兆)",
                    ma5=1230.0,
                    ma20=1280.0,
                    ma60=1320.0,
                    rsi_14=35.0,
                ),
                RawFinancialMetrics(eps=25.0, gross_margin=40.0, pe_ratio=35.0, revenue_yoy=-15.0, revenue_qoq=-12.0),
            )
        if symbol == "2317":
            return (
                QuoteSnapshot(
                    symbol="2317",
                    name="鴻海",
                    sector="AI 伺服器與電子代工",
                    is_etf=False,
                    price=210.0,
                    market_cap=2_500_000_000_000.0,
                    market_cap_tier="超大型權值股 (≥1兆)",
                    ma5=206.0,
                    ma20=200.0,
                    ma60=195.0,
                    rsi_14=58.0,
                ),
                RawFinancialMetrics(eps=13.0, gross_margin=6.8, pe_ratio=12.0, revenue_yoy=18.0, revenue_qoq=6.0),
            )
        if symbol == "0050":
            return (
                QuoteSnapshot(
                    symbol="0050",
                    name="元大台灣50",
                    sector="市值型 ETF",
                    is_etf=True,
                    price=195.0,
                    market_cap=450_000_000_000.0,
                    market_cap_tier="指數型 ETF",
                    ma5=193.0,
                    ma20=188.0,
                    ma60=182.0,
                    rsi_14=60.0,
                ),
                RawFinancialMetrics(pe_ratio=15.0, revenue_yoy=24.0, revenue_qoq=7.0),
            )
        # Default large-cap bullish (including 2330 and other universe stocks)
        cap = 26_000_000_000_000.0 if symbol == "2330" else 500_000_000_000.0
        yoy = 35.0 if symbol == "2330" else 16.0
        pe = 15.0 if symbol == "2330" else 16.0
        return (
            QuoteSnapshot(
                symbol=symbol,
                name="台積電" if symbol == "2330" else f"大型股{symbol}",
                sector="半導體晶圓代工",
                is_etf=is_etf,
                price=1050.0,
                market_cap=cap,
                market_cap_tier="超大型權值股 (≥1兆)" if cap >= 1e12 else "大型藍籌股 (≥1000億)",
                ma5=1030.0,
                ma20=990.0,
                ma60=940.0,
                rsi_14=61.0,
            ),
            RawFinancialMetrics(eps=46.0, gross_margin=56.0, pe_ratio=pe, revenue_yoy=yoy, revenue_qoq=10.0),
        )


class RankingMockNewsProvider:
    async def fetch_news_and_earnings(
        self, symbol: str, name: str, is_etf: bool = False
    ) -> tuple[list[NewsItem], EarningsBrief]:
        sentiment = "利空" if symbol == "2454" else "利多"
        score = -0.8 if symbol == "2454" else 0.75
        return (
            [
                NewsItem(
                    id=f"{symbol}-n1",
                    symbol=symbol,
                    title=f"{name}最新動態",
                    source="鉅亨網",
                    url=f"https://example.com/{symbol}",
                    published_at="2026-12-06T08:00:00+00:00",
                    sentiment=sentiment,  # type: ignore[arg-type]
                    sentiment_score=score,
                )
            ],
            EarningsBrief(headline=f"{symbol} 摘要", highlights=[], sources=["鉅亨網"]),
        )


@pytest.mark.asyncio
async def test_ranking_excludes_small_caps_and_sorts_by_upside(tmp_path: Path):
    db = MonitorDatabase(db_path=tmp_path / "ranking_test.db")
    pipeline = AnalysisPipeline(
        db=db,
        market_provider=RankingMockMarketProvider(),  # type: ignore[arg-type]
        news_provider=RankingMockNewsProvider(),  # type: ignore[arg-type]
    )
    app = create_app(db=db, pipeline=pipeline, enable_scheduler=False)

    # Analyze 5 symbols: 2330 (mega bullish), 2317 (large bullish), 2454 (large bearish), 9991 (small junk), 0050 (ETF)
    for sym in ("2330", "2317", "2454", "9991", "0050"):
        await pipeline.run(sym, trigger="manual")

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Default: min_market_cap_billion=100 (1,000 億), bullish_only=True, include_etf=False
        r = await client.get("/api/predictions/ranking")
        assert r.status_code == 200
        body = r.json()
        syms = [item["symbol"] for item in body["items"]]

        assert "9991" not in syms  # Small junk stock strictly excluded!
        assert "0050" not in syms  # ETF excluded by default!
        assert "2454" not in syms  # Bearish stock excluded when bullish_only=True!
        assert "2330" in syms and "2317" in syms
        assert body["excluded_small_cap_count"] == 1
        assert "1,000 億" in body["filter_note"]

        # Strictly sorted descending by predicted_return_pct
        returns = [item["predicted_return_pct"] for item in body["items"]]
        assert returns == sorted(returns, reverse=True)
        assert all(ret > 0 for ret in returns)

        # include_etf=True includes 0050
        r_etf = await client.get("/api/predictions/ranking?include_etf=true")
        assert "0050" in [item["symbol"] for item in r_etf.json()["items"]]

        # bullish_only=False includes bearish 2454
        r_all = await client.get("/api/predictions/ranking?bullish_only=false")
        assert "2454" in [item["symbol"] for item in r_all.json()["items"]]

        # min_market_cap_billion=1000 displays "1.0 兆"
        r_trillion = await client.get("/api/predictions/ranking?min_market_cap_billion=1000")
        assert "1.0 兆" in r_trillion.json()["filter_note"]


@pytest.mark.asyncio
async def test_scan_large_caps_populates_universe_without_polluting_watchlist(tmp_path: Path):
    db = MonitorDatabase(db_path=tmp_path / "universe_test.db")
    pipeline = AnalysisPipeline(
        db=db,
        market_provider=RankingMockMarketProvider(),  # type: ignore[arg-type]
        news_provider=RankingMockNewsProvider(),  # type: ignore[arg-type]
    )
    app = create_app(db=db, pipeline=pipeline, enable_scheduler=False)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r_scan = await client.post("/api/predictions/scan-large-caps")
        assert r_scan.status_code == 200
        body = r_scan.json()
        assert body["universe_size"] == len(LARGE_CAP_UNIVERSE)
        assert body["universe_scanned_count"] == len(LARGE_CAP_UNIVERSE)
        assert len(body["items"]) >= 10

        # Watchlist must remain the 5 default symbols (not polluted by the 20-stock universe scan)
        r_wl = await client.get("/api/watchlist")
        assert [item["symbol"] for item in r_wl.json()] == ["2330", "2454", "3008", "0050", "00631L"]


@pytest.mark.asyncio
async def test_remove_large_cap_from_watchlist_preserves_ranking_cache(tmp_path: Path):
    db = MonitorDatabase(db_path=tmp_path / "remove_preserve.db")
    pipeline = AnalysisPipeline(
        db=db,
        market_provider=RankingMockMarketProvider(),  # type: ignore[arg-type]
        news_provider=RankingMockNewsProvider(),  # type: ignore[arg-type]
    )
    app = create_app(db=db, pipeline=pipeline, enable_scheduler=False)

    await pipeline.run("2330", trigger="manual")
    await pipeline.run("9991", trigger="manual")
    db.add_symbol("9991", name="小小投機股", sector="小型股", is_etf=False)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Remove 2330 (in LARGE_CAP_UNIVERSE) from personal watchlist
        r_del = await client.delete("/api/watchlist/2330")
        assert r_del.status_code == 200

        # 2330 must remain in large-cap ranking with in_watchlist=False
        r_rank = await client.get("/api/predictions/ranking")
        assert r_rank.status_code == 200
        items = {it["symbol"]: it for it in r_rank.json()["items"]}
        assert "2330" in items
        assert items["2330"]["in_watchlist"] is False

        # Removing non-universe small-cap 9991 cleans up its cache too
        r_del_small = await client.delete("/api/watchlist/9991")
        assert r_del_small.status_code == 200
        assert db.get_report("9991") is None


@pytest.mark.asyncio
async def test_ranking_excludes_missing_price_and_sell_action_value_traps(tmp_path: Path):
    from app.models import (
        DecisionOutput,
        EvidenceItem,
        StockAnalysisReport,
        StockPrediction,
    )

    db = MonitorDatabase(db_path=tmp_path / "quality_filter.db")
    app = create_app(db=db, enable_scheduler=False)

    dummy_evidences = [
        EvidenceItem(rank=1, category="基本面", title="t1", detail="d1", impact="中性"),
        EvidenceItem(rank=2, category="情緒面", title="t2", detail="d2", impact="中性"),
        EvidenceItem(rank=3, category="估值與動能", title="t3", detail="d3", impact="中性"),
    ]

    # Stock 1: large cap but price=None (offline/failed quote) -> must be excluded
    no_price_report = StockAnalysisReport(
        symbol="2330",
        generated_at="2026-12-06T12:00:00+00:00",
        trigger="manual",
        quote=QuoteSnapshot(
            symbol="2330",
            name="台積電",
            sector="半導體",
            is_etf=False,
            price=None,
            market_cap=26_000_000_000_000.0,
            market_cap_tier="超大型權值股 (≥1兆)",
        ),
        raw_metrics=RawFinancialMetrics(),
        financial_health=[],
        earnings_brief=EarningsBrief(headline="", highlights=[], sources=[]),
        news=[],
        sentiment_summary={"overall_label": "利多", "score_0_100": 75.0},
        decision=DecisionOutput(
            action="分批建倉",
            composite_score=65.0,
            fundamental_score=60.0,
            sentiment_score=75.0,
            summary="ok",
            evidences=dummy_evidences,
        ),
        prediction=StockPrediction(
            horizon_days=30,
            current_price=None,
            predicted_price=None,
            predicted_low=None,
            predicted_high=None,
            predicted_return_pct=4.5,
            direction="偏多震盪",
            confidence=60.0,
            trend_signal="中性",
            factors=[],
            rationale="test",
        ),
        pipeline_steps=[],
    )
    db.save_report(no_price_report)

    # Stock 2: large cap value trap with action="減碼" despite positive predicted_return_pct -> excluded when bullish_only=True
    value_trap_report = StockAnalysisReport(
        symbol="2317",
        generated_at="2026-12-06T12:00:00+00:00",
        trigger="manual",
        quote=QuoteSnapshot(
            symbol="2317",
            name="鴻海",
            sector="代工",
            is_etf=False,
            price=200.0,
            market_cap=2_500_000_000_000.0,
            market_cap_tier="超大型權值股 (≥1兆)",
        ),
        raw_metrics=RawFinancialMetrics(),
        financial_health=[],
        earnings_brief=EarningsBrief(headline="", highlights=[], sources=[]),
        news=[],
        sentiment_summary={"overall_label": "利空", "score_0_100": 25.0},
        decision=DecisionOutput(
            action="減碼",
            composite_score=38.0,
            fundamental_score=46.0,
            sentiment_score=25.0,
            summary="weak",
            evidences=dummy_evidences,
        ),
        prediction=StockPrediction(
            horizon_days=30,
            current_price=200.0,
            predicted_price=208.0,
            predicted_low=195.0,
            predicted_high=220.0,
            predicted_return_pct=4.0,
            direction="偏多震盪",
            confidence=55.0,
            trend_signal="反彈",
            factors=[],
            rationale="test",
        ),
        pipeline_steps=[],
    )
    db.save_report(value_trap_report)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r = await client.get("/api/predictions/ranking?bullish_only=true")
        assert r.status_code == 200
        assert r.json()["items"] == []

        # When bullish_only=false, 2317 (valid price) appears, while 2330 (price=None) is still excluded
        r_all = await client.get("/api/predictions/ranking?bullish_only=false")
        assert [it["symbol"] for it in r_all.json()["items"]] == ["2317"]


def test_list_watchlist_hydrates_legacy_cache_without_prediction(tmp_path: Path):
    import json

    db = MonitorDatabase(db_path=tmp_path / "legacy_wl.db")
    quote = QuoteSnapshot(
        symbol="2330",
        name="台積電",
        sector="半導體晶圓代工",
        is_etf=False,
        price=1000.0,
        market_cap=None,
    )
    raw = RawFinancialMetrics(eps=42.0, gross_margin=55.0, pe_ratio=18.0, revenue_yoy=20.0, revenue_qoq=6.0)
    metrics = analyze_financial_metrics(quote, raw)
    decision = generate_decision(quote, metrics, [], _make_sentiment(70.0, "利多"))

    from app.models import StockAnalysisReport

    report = StockAnalysisReport(
        symbol="2330",
        generated_at="2026-12-06T12:00:00+00:00",
        trigger="manual",
        quote=quote,
        raw_metrics=raw,
        financial_health=metrics,
        earnings_brief=EarningsBrief(headline="h", highlights=[], sources=[]),
        news=[],
        sentiment_summary=_make_sentiment(70.0, "利多"),
        decision=decision,
        prediction=None,
        pipeline_steps=[],
    )
    # Write legacy JSON with prediction=None and market_cap=None directly
    legacy_payload = json.dumps(report.model_dump())
    with db._connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO analysis_cache (symbol, report_json, updated_at) VALUES (?, ?, ?)",
            ("2330", legacy_payload, report.generated_at),
        )

    items = {it.symbol: it for it in db.list_watchlist()}
    assert items["2330"].predicted_return_pct is not None
    assert items["2330"].predicted_price is not None
    assert items["2330"].market_cap is not None and items["2330"].market_cap >= 1e12


def test_yfinance_zero_gross_margin_sentinel_ignored_for_banks(monkeypatch):
    import pandas as pd
    from app.providers.market_data import MarketDataProvider

    class FakeBankTicker:
        def __init__(self, _sym: str) -> None:
            self.info = {
                "shortName": "Mega Financial",
                "marketCap": 700_000_000_000.0,
                "trailingPE": 17.5,
                "trailingEps": 2.36,
                "grossMargins": 0.0,  # Yahoo Finance placeholder for banks
                "revenueGrowth": 0.097,
            }
            self.quarterly_income_stmt = pd.DataFrame()

        def history(self, **_kwargs):
            idx = pd.date_range("2026-10-01", periods=30, freq="B")
            return pd.DataFrame(
                {"Close": [47.0 + i * 0.02 for i in range(30)], "High": [48.0] * 30, "Low": [46.0] * 30, "Volume": [20000] * 30},
                index=idx,
            )

    monkeypatch.setattr("app.providers.market_data.yf.Ticker", FakeBankTicker)
    provider = MarketDataProvider()
    res = provider._fetch_yfinance_sync("2886", is_etf=False)
    assert res["ok"] is True
    assert res["gross_margin"] is None  # 0.0 sentinel must be treated as missing, not 0.00%
    assert res["eps"] == 2.36


def test_quick_trade_advice_long_neutral_short_sizing():
    from app.engine.decision import build_quick_trade_advice

    strong_long = build_quick_trade_advice(
        action="強力買進",
        predicted_return_pct=11.2,
        confidence=82.0,
        price=1000.0,
        predicted_price=1112.0,
        predicted_low=940.0,
        predicted_high=1180.0,
    )
    assert strong_long.stance == "積極做多"
    assert strong_long.direction_type == "long"
    assert "15%~20%" in strong_long.allocation_label
    assert strong_long.stop_loss_price is not None and strong_long.stop_loss_price < 1000.0
    assert strong_long.take_profit_price == 1112.0

    short_case = build_quick_trade_advice(
        action="清倉",
        predicted_return_pct=-8.5,
        confidence=76.0,
        price=500.0,
        predicted_price=457.5,
        predicted_low=430.0,
        predicted_high=530.0,
    )
    assert short_case.stance == "偏空做空"
    assert short_case.direction_type == "short"
    assert "做空 5%~10%" in short_case.allocation_label
    assert short_case.stop_loss_price is not None and short_case.stop_loss_price > 500.0
    assert short_case.take_profit_price == 457.5

    neutral_case = build_quick_trade_advice(
        action="觀望",
        predicted_return_pct=0.8,
        confidence=60.0,
        price=100.0,
        predicted_price=100.8,
        predicted_low=95.0,
        predicted_high=105.0,
    )
    assert neutral_case.stance == "觀望為主"
    assert neutral_case.direction_type == "neutral"
    assert "0%~3%" in neutral_case.allocation_label


def test_prediction_includes_tomorrow_and_short_term_horizons():
    quote = QuoteSnapshot(
        symbol="2330",
        name="台積電",
        sector="半導體",
        is_etf=False,
        price=1000.0,
        change_percent=1.8,
        ma5=990.0,
        ma20=960.0,
        ma60=920.0,
        rsi_14=62.0,
        volatility_pct=28.0,
    )
    raw = RawFinancialMetrics(eps=45.0, gross_margin=56.0, pe_ratio=19.0, revenue_yoy=25.0, revenue_qoq=8.0)
    metrics = analyze_financial_metrics(quote, raw)
    decision = generate_decision(quote, metrics, [], _make_sentiment(72.0, "利多"))
    pred = generate_prediction(quote, raw, metrics, decision)

    assert pred.tomorrow is not None
    assert pred.tomorrow.horizon_days == 1
    assert -3.5 <= pred.tomorrow.predicted_return_pct <= 3.8
    assert pred.tomorrow.predicted_price is not None
    assert pred.tomorrow.predicted_low is not None and pred.tomorrow.predicted_high is not None
    assert pred.tomorrow.predicted_low < pred.tomorrow.predicted_price < pred.tomorrow.predicted_high

    assert pred.short_term is not None
    assert pred.short_term.horizon_days == 5
    assert -8.5 <= pred.short_term.predicted_return_pct <= 9.5
    assert pred.short_term.predicted_price is not None
    assert pred.short_term.predicted_low is not None and pred.short_term.predicted_high is not None
    assert pred.short_term.predicted_low < pred.short_term.predicted_price < pred.short_term.predicted_high


def test_prediction_1d_mean_reversion_after_sharp_selloff_and_spike():
    raw = RawFinancialMetrics(eps=20.0, gross_margin=35.0, pe_ratio=16.0, revenue_yoy=10.0, revenue_qoq=3.0)
    # Sharp -6.5% selloff with volume climax below MA5 -> expects short-term rebound
    selloff_quote = QuoteSnapshot(
        symbol="2317",
        name="鴻海",
        sector="電子代工",
        is_etf=False,
        price=200.0,
        change_percent=-6.5,
        volume=60_000_000,
        avg_volume_20d=30_000_000,
        ma5=212.0,
        ma20=215.0,
        ma60=210.0,
        rsi_14=36.0,
        volatility_pct=30.0,
    )
    metrics_down = analyze_financial_metrics(selloff_quote, raw)
    decision_down = generate_decision(selloff_quote, metrics_down, [], _make_sentiment(50.0, "中立"))
    pred_down = generate_prediction(selloff_quote, raw, metrics_down, decision_down)

    assert pred_down.tomorrow is not None
    assert pred_down.tomorrow.predicted_return_pct > 0.0
    assert "反彈" in pred_down.tomorrow.summary

    # Sharp +6.5% spike above MA5 with overbought RSI -> expects short-term pullback
    spike_quote = QuoteSnapshot(
        symbol="2317",
        name="鴻海",
        sector="電子代工",
        is_etf=False,
        price=230.0,
        change_percent=6.5,
        volume=50_000_000,
        avg_volume_20d=30_000_000,
        ma5=216.0,
        ma20=210.0,
        ma60=205.0,
        rsi_14=74.0,
        volatility_pct=30.0,
    )
    metrics_up = analyze_financial_metrics(spike_quote, raw)
    decision_up = generate_decision(spike_quote, metrics_up, [], _make_sentiment(50.0, "中立"))
    pred_up = generate_prediction(spike_quote, raw, metrics_up, decision_up)

    assert pred_up.tomorrow is not None
    assert pred_up.tomorrow.predicted_return_pct < 0.0
    assert "獲利回吐" in pred_up.tomorrow.summary


def test_prediction_30d_dampens_extreme_ma60_overextension():
    raw = RawFinancialMetrics(eps=25.0, gross_margin=45.0, pe_ratio=17.0, revenue_yoy=15.0, revenue_qoq=5.0)
    healthy_quote = QuoteSnapshot(
        symbol="2330",
        name="台積電",
        sector="半導體",
        is_etf=False,
        price=1050.0,
        ma5=1040.0,
        ma20=1020.0,
        ma60=1000.0,  # +5% above MA60
        rsi_14=58.0,
        volatility_pct=25.0,
    )
    overextended_quote = QuoteSnapshot(
        symbol="2330",
        name="台積電",
        sector="半導體",
        is_etf=False,
        price=1350.0,
        ma5=1300.0,
        ma20=1200.0,
        ma60=1000.0,  # +35% above MA60
        rsi_14=74.0,
        volatility_pct=35.0,
    )
    m1 = analyze_financial_metrics(healthy_quote, raw)
    d1 = generate_decision(healthy_quote, m1, [], _make_sentiment(55.0, "中立"))
    p1 = generate_prediction(healthy_quote, raw, m1, d1)

    m2 = analyze_financial_metrics(overextended_quote, raw)
    d2 = generate_decision(overextended_quote, m2, [], _make_sentiment(55.0, "中立"))
    p2 = generate_prediction(overextended_quote, raw, m2, d2)

    assert p2.predicted_return_pct < p1.predicted_return_pct
    assert "正乖離季線" in p2.trend_signal


def test_prediction_handles_zero_and_boundary_inputs_safely():
    quote = QuoteSnapshot(
        symbol="2330",
        name="台積電",
        sector="半導體",
        is_etf=False,
        price=0.0,
        change_percent=None,
        volume=0,
        avg_volume_20d=0,
        ma5=0.0,
        ma20=0.0,
        ma60=0.0,
        rsi_14=0.0,
        volatility_pct=0.0,
        price_history=[{"date": "12/07", "close": 100.0}, {"date": "12/08", "close": 95.0}],
    )
    raw = RawFinancialMetrics()
    metrics = analyze_financial_metrics(quote, raw)
    decision = generate_decision(quote, metrics, [], _make_sentiment(50.0, "中立"))
    pred = generate_prediction(quote, raw, metrics, decision)

    assert pred.current_price is None
    assert pred.predicted_price is None
    assert pred.tomorrow is not None
    assert pred.tomorrow.predicted_price is None
    assert pred.short_term is not None
    assert pred.short_term.predicted_price is None


def test_prediction_overnight_us_macro_fresh_vs_stale_and_sector_beta():
    raw = RawFinancialMetrics(eps=45.0, gross_margin=55.0, pe_ratio=18.0, revenue_yoy=20.0, revenue_qoq=5.0)
    crash_macro_fresh = OvernightMacroSnapshot(
        trade_date="2026-12-04",
        sp500_change_pct=-1.47,
        sox_change_pct=-6.40,
        tsm_adr_change_pct=-4.69,
        is_fresh_for_tw=True,
    )
    crash_macro_stale = OvernightMacroSnapshot(
        trade_date="2026-12-03",
        sp500_change_pct=-1.47,
        sox_change_pct=-6.40,
        tsm_adr_change_pct=-4.69,
        is_fresh_for_tw=False,
    )

    # Tech stock after mild -2.3% drop + fresh US semi crash -> must predict negative 1D return
    tech_base = QuoteSnapshot(
        symbol="2330",
        name="台積電",
        sector="半導體晶圓代工",
        is_etf=False,
        price=2260.0,
        change_percent=-2.38,
        ma5=2300.0,
        ma20=2280.0,
        ma60=2200.0,
        rsi_14=46.0,
        volatility_pct=28.0,
    )
    tech_fresh = tech_base.model_copy(update={"overnight_macro": crash_macro_fresh})
    tech_stale = tech_base.model_copy(update={"overnight_macro": crash_macro_stale})

    m = analyze_financial_metrics(tech_base, raw)
    d = generate_decision(tech_base, m, [], _make_sentiment(50.0, "中立"))
    p_none = generate_prediction(tech_base, raw, m, d)
    p_stale = generate_prediction(tech_stale, raw, m, d)
    p_fresh = generate_prediction(tech_fresh, raw, m, d)

    # Stale US macro must be completely ignored (no double-counting)
    assert p_stale.tomorrow is not None and p_none.tomorrow is not None
    assert p_stale.tomorrow.predicted_return_pct == p_none.tomorrow.predicted_return_pct

    # Fresh US semi crash must drive tech 1D forecast strongly negative
    assert p_fresh.tomorrow is not None
    assert p_fresh.tomorrow.predicted_return_pct < -1.0
    assert "隔夜美股" in p_fresh.tomorrow.summary

    # Defensive financial stock should have much smaller sensitivity to SOX/TSM crash than tech
    fin_fresh = tech_fresh.model_copy(
        update={"symbol": "2881", "name": "富邦金", "sector": "金融金控"}
    )
    p_fin = generate_prediction(fin_fresh, raw, m, d)
    assert p_fin.tomorrow is not None
    assert p_fin.tomorrow.predicted_return_pct > p_fresh.tomorrow.predicted_return_pct


def test_prediction_zero_ma_and_vol_fallback_to_price_history():
    history = [{"date": f"11/{i:02d}", "close": 100.0 + i * 0.5} for i in range(1, 25)]
    quote = QuoteSnapshot(
        symbol="2330",
        name="台積電",
        sector="半導體",
        is_etf=False,
        price=history[-1]["close"],
        ma5=0.0,
        ma20=0.0,
        volatility_pct=0.0,
        price_history=history,
    )
    raw = RawFinancialMetrics()
    m = analyze_financial_metrics(quote, raw)
    d = generate_decision(quote, m, [], _make_sentiment(50.0, "中立"))
    pred = generate_prediction(quote, raw, m, d)

    assert pred.ma5 is not None and pred.ma5 > 0
    assert pred.ma20 is not None and pred.ma20 > 0
    assert pred.volatility_pct is not None and pred.volatility_pct > 0


def test_prediction_multi_metric_valuation_dividend_yield_and_pb_without_pe():
    # High dividend yield + low P/B should provide positive valuation support even when P/E is missing
    quote = QuoteSnapshot(
        symbol="2886",
        name="兆豐金",
        sector="官股金融",
        is_etf=False,
        price=40.0,
        ma5=40.0,
        ma20=40.0,
        ma60=40.0,
        rsi_14=50.0,
        volatility_pct=16.0,
        dividend_yield=6.2,
        pb_ratio=0.95,
    )
    raw = RawFinancialMetrics(eps=2.5, gross_margin=None, pe_ratio=None, revenue_yoy=8.0, revenue_qoq=2.0)
    m = analyze_financial_metrics(quote, raw)
    d = generate_decision(quote, m, [], _make_sentiment(50.0, "中立"))
    pred = generate_prediction(quote, raw, m, d)

    val_factor = pred.factors[1]
    assert val_factor.name == "估值修復空間"
    assert val_factor.contribution_pct > 0.5
    assert "殖利率" in val_factor.detail
    assert "股價淨值比" in val_factor.detail


def test_prediction_relative_strength_vs_taiex_differentiates_leaders_and_laggards():
    macro = OvernightMacroSnapshot(
        trade_date="2026-12-04",
        twii_return_20d=2.0,
        twii_return_60d=5.0,
        is_fresh_for_tw=False,
    )
    raw = RawFinancialMetrics(eps=20.0, gross_margin=40.0, pe_ratio=16.5, revenue_yoy=10.0, revenue_qoq=3.0)
    leader = QuoteSnapshot(
        symbol="2330",
        name="台積電",
        sector="半導體",
        is_etf=False,
        price=1000.0,
        ma5=995.0,
        ma20=985.0,
        ma60=960.0,
        return_20d=14.0,  # +12% vs TAIEX
        return_60d=25.0,  # +20% vs TAIEX
        rsi_14=58.0,
        volatility_pct=24.0,
        overnight_macro=macro,
    )
    laggard = leader.model_copy(update={"return_20d": -8.0, "return_60d": -12.0})

    m = analyze_financial_metrics(leader, raw)
    d = generate_decision(leader, m, [], _make_sentiment(50.0, "中立"))
    p_lead = generate_prediction(leader, raw, m, d)
    p_lag = generate_prediction(laggard, raw, m, d)

    assert p_lead.predicted_return_pct > p_lag.predicted_return_pct
    assert p_lead.short_term is not None and p_lag.short_term is not None
    assert p_lead.short_term.predicted_return_pct > p_lag.short_term.predicted_return_pct
    assert "相對大盤強勢領漲" in p_lead.trend_signal
    assert "相對大盤動能落後" in p_lag.trend_signal


def test_prediction_institutional_flow_buy_vs_sell_and_zero_volume_safety():
    raw = RawFinancialMetrics(eps=20.0, gross_margin=40.0, pe_ratio=16.5, revenue_yoy=10.0, revenue_qoq=3.0)
    base = QuoteSnapshot(
        symbol="2317",
        name="鴻海",
        sector="電子代工",
        is_etf=False,
        price=200.0,
        volume=10_000_000,
        avg_volume_20d=10_000_000,
        ma5=200.0,
        ma20=200.0,
        ma60=200.0,
        rsi_14=50.0,
        volatility_pct=25.0,
    )
    buy_flow = InstitutionalFlowSnapshot(
        trade_date="2026-12-04",
        foreign_net_shares=1_500_000,
        trust_net_shares=500_000,
        dealer_net_shares=200_000,
        total_net_shares=2_200_000,
        net_volume_ratio=0.22,
    )
    sell_flow = InstitutionalFlowSnapshot(
        trade_date="2026-12-04",
        foreign_net_shares=-1_800_000,
        trust_net_shares=-400_000,
        dealer_net_shares=-100_000,
        total_net_shares=-2_300_000,
        net_volume_ratio=-0.23,
    )
    zero_vol_flow = InstitutionalFlowSnapshot(
        trade_date="2026-12-04",
        total_net_shares=100_000,
        net_volume_ratio=None,
    )

    m = analyze_financial_metrics(base, raw)
    d = generate_decision(base, m, [], _make_sentiment(50.0, "中立"))
    p_buy = generate_prediction(base.model_copy(update={"institutional_flow": buy_flow}), raw, m, d)
    p_sell = generate_prediction(base.model_copy(update={"institutional_flow": sell_flow}), raw, m, d)
    p_zero_vol = generate_prediction(
        base.model_copy(update={"volume": 0, "avg_volume_20d": 0, "institutional_flow": zero_vol_flow}),
        raw,
        m,
        d,
    )

    assert p_buy.predicted_return_pct > p_sell.predicted_return_pct
    assert p_buy.tomorrow is not None and p_sell.tomorrow is not None
    assert p_buy.tomorrow.predicted_return_pct > p_sell.tomorrow.predicted_return_pct
    assert p_buy.short_term is not None and p_sell.short_term is not None
    assert p_buy.short_term.predicted_return_pct > p_sell.short_term.predicted_return_pct
    assert "三大法人淨買超" in p_buy.trend_signal
    assert "投信同步加碼" in p_buy.trend_signal
    assert p_zero_vol.predicted_price is not None


def test_prediction_overnight_macro_carries_into_5d_and_clamps_extreme_vix():
    raw = RawFinancialMetrics(eps=20.0, gross_margin=40.0, pe_ratio=16.5, revenue_yoy=10.0, revenue_qoq=3.0)
    base = QuoteSnapshot(
        symbol="2330",
        name="台積電",
        sector="半導體晶圓代工",
        is_etf=False,
        price=1000.0,
        ma5=1000.0,
        ma20=1000.0,
        ma60=1000.0,
        rsi_14=50.0,
        volatility_pct=25.0,
    )
    shock = OvernightMacroSnapshot(
        trade_date="2026-12-04",
        sp500_change_pct=-2.5,
        sox_change_pct=-5.0,
        tsm_adr_change_pct=-4.5,
        vix_level=30.0,
        vix_change_pct=150.0,  # Extreme spike must be clamped safely
        is_fresh_for_tw=True,
    )
    stale = shock.model_copy(update={"is_fresh_for_tw": False})

    m = analyze_financial_metrics(base, raw)
    d = generate_decision(base, m, [], _make_sentiment(50.0, "中立"))
    p_none = generate_prediction(base, raw, m, d)
    p_stale = generate_prediction(base.model_copy(update={"overnight_macro": stale}), raw, m, d)
    p_fresh = generate_prediction(base.model_copy(update={"overnight_macro": shock}), raw, m, d)

    assert p_none.short_term is not None and p_stale.short_term is not None and p_fresh.short_term is not None
    assert p_stale.short_term.predicted_return_pct == p_none.short_term.predicted_return_pct
    assert p_fresh.short_term.predicted_return_pct < p_none.short_term.predicted_return_pct - 1.0
    assert p_fresh.tomorrow is not None
    assert -3.5 <= p_fresh.tomorrow.predicted_return_pct < -1.5


@pytest.mark.asyncio
async def test_twse_cache_t86_parsing_no_double_counting(monkeypatch):
    from app.providers.market_data import TWSECache

    fake_payload = {
        "stat": "OK",
        "data": [
            [
                "2330", "台積電",
                "10,000,000", "4,000,000", "6,000,000",  # 外陸資(不含自營) net = +6M
                "500,000", "200,000", "300,000",          # 外資自營 net = +0.3M -> foreign total = 6.3M
                "2,000,000", "500,000", "1,500,000",      # 投信 net = +1.5M
                "-800,000",                                # 自營商合計 net = -0.8M
                "100,000", "200,000", "-100,000",
                "100,000", "800,000", "-700,000",
                "7,000,000",                               # 三大法人買賣超股數 (official total)
            ]
        ],
    }

    class FakeResp:
        status_code = 200
        def json(self):
            return fake_payload

    class FakeClient:
        def __init__(self, **_kwargs):
            pass
        async def __aenter__(self):
            return self
        async def __aexit__(self, *_args):
            return False
        async def get(self, *_args, **_kwargs):
            return FakeResp()

    monkeypatch.setattr("app.providers.market_data.httpx.AsyncClient", FakeClient)
    cache = TWSECache()
    row = await cache.get_t86("2330")
    assert row is not None
    assert row["foreign_net_shares"] == 6_300_000
    assert row["trust_net_shares"] == 1_500_000
    assert row["dealer_net_shares"] == -800_000
    assert row["total_net_shares"] == 7_000_000


def test_prediction_nan_and_inf_inputs_do_not_poison_forecasts():
    import math

    raw = RawFinancialMetrics()
    base = QuoteSnapshot(
        symbol="2330",
        name="台積電",
        sector="半導體",
        is_etf=False,
        price=1000.0,
        ma5=1000.0,
        ma20=1000.0,
        ma60=1000.0,
        rsi_14=50.0,
        volatility_pct=26.0,
    )
    poisoned = base.model_copy(
        update={
            "rsi_14": float("nan"),
            "volatility_pct": float("nan"),
            "return_20d": float("nan"),
            "return_60d": float("inf"),
            "dividend_yield": float("nan"),
            "pb_ratio": float("inf"),
            "overnight_macro": OvernightMacroSnapshot(
                trade_date="2026-12-08",
                sp500_change_pct=float("nan"),
                vix_level=float("nan"),
                twii_return_20d=float("nan"),
                is_fresh_for_tw=True,
            ),
            "institutional_flow": InstitutionalFlowSnapshot(
                trade_date="2026-12-08",
                total_net_shares=100_000,
                net_volume_ratio=float("nan"),
            ),
        }
    )
    m = analyze_financial_metrics(base, raw)
    d = generate_decision(base, m, [], _make_sentiment(50.0, "中立"))
    p_clean = generate_prediction(base, raw, m, d)
    p_nan = generate_prediction(poisoned, raw, m, d)

    assert math.isfinite(p_nan.predicted_return_pct)
    assert p_nan.tomorrow is not None and math.isfinite(p_nan.tomorrow.predicted_return_pct)
    assert p_nan.short_term is not None and math.isfinite(p_nan.short_term.predicted_return_pct)
    # NaN in return_20d must NOT trigger max bullish relative strength bonus
    assert abs(p_nan.predicted_return_pct - p_clean.predicted_return_pct) < 1.0


def test_prediction_intraday_t86_ratio_clamped_and_vix_risk_premium():
    raw = RawFinancialMetrics(eps=20.0, gross_margin=40.0, pe_ratio=16.5, revenue_yoy=10.0, revenue_qoq=3.0)
    base = QuoteSnapshot(
        symbol="2330",
        name="台積電",
        sector="半導體",
        is_etf=False,
        price=1000.0,
        ma5=1000.0,
        ma20=1000.0,
        ma60=1000.0,
        rsi_14=50.0,
        volatility_pct=25.0,
    )
    # Absurd intraday mismatch ratio (-12.2x volume) must be clamped to <= 100%
    mismatch = base.model_copy(
        update={
            "institutional_flow": InstitutionalFlowSnapshot(
                trade_date="2026-12-07",
                total_net_shares=-6_000_000,
                net_volume_ratio=-12.2,
            )
        }
    )
    m = analyze_financial_metrics(base, raw)
    d = generate_decision(base, m, [], _make_sentiment(50.0, "中立"))
    p_mismatch = generate_prediction(mismatch, raw, m, d)
    assert "1220" not in p_mismatch.trend_signal
    assert "100.0%" in p_mismatch.trend_signal

    # VIX fear premium: elevated VIX (28) should lift 30D forecast vs complacent VIX (12)
    high_vix = base.model_copy(
        update={
            "overnight_macro": OvernightMacroSnapshot(
                trade_date="2026-12-08", vix_level=28.0, is_fresh_for_tw=False
            )
        }
    )
    low_vix = base.model_copy(
        update={
            "overnight_macro": OvernightMacroSnapshot(
                trade_date="2026-12-08", vix_level=12.0, is_fresh_for_tw=False
            )
        }
    )
    p_hi = generate_prediction(high_vix, raw, m, d)
    p_lo = generate_prediction(low_vix, raw, m, d)
    assert p_hi.predicted_return_pct > p_lo.predicted_return_pct + 1.0
    assert "VIX=28.0" in p_hi.trend_signal


@pytest.mark.asyncio
async def test_market_data_intraday_t86_uses_avg_volume_and_small_dy_not_scaled_100x(monkeypatch):
    import pandas as pd
    from app.providers.market_data import MarketDataProvider

    class FakeTicker:
        def __init__(self, _sym: str) -> None:
            self.info = {
                "shortName": "TSMC",
                "marketCap": 26_000_000_000_000.0,
                "trailingPE": 18.0,
                "dividendYield": 0.45,  # 0.45% already in percentage form -> must NOT become 45.0%
            }
            self.quarterly_income_stmt = pd.DataFrame()

        def history(self, **_kwargs):
            idx = pd.date_range("2026-11-01", periods=25, freq="B")
            vols = [30_000_000] * 24 + [500_000]  # Last bar is early intraday partial volume
            return pd.DataFrame(
                {"Close": [1000.0] * 25, "High": [1010.0] * 25, "Low": [990.0] * 25, "Volume": vols},
                index=idx,
            )

    monkeypatch.setattr("app.providers.market_data.yf.Ticker", FakeTicker)
    provider = MarketDataProvider()

    async def fake_none(_sym: str):
        return None

    async def fake_t86(_sym: str):
        return {
            "trade_date": "2026-12-03",  # Previous trading day != last_trade_date
            "foreign_net_shares": -3_000_000,
            "trust_net_shares": -1_000_000,
            "dealer_net_shares": -500_000,
            "total_net_shares": -4_500_000,
        }

    async def fake_macro(_dt: str | None):
        return None

    monkeypatch.setattr(provider.twse_cache, "get_bwibbu", fake_none)
    monkeypatch.setattr(provider.twse_cache, "get_day_all", fake_none)
    monkeypatch.setattr(provider.twse_cache, "get_tpex_quote", fake_none)
    monkeypatch.setattr(provider.twse_cache, "get_tpex_pe", fake_none)
    monkeypatch.setattr(provider.twse_cache, "get_t86", fake_t86)
    monkeypatch.setattr(provider.macro_cache, "get_snapshot", fake_macro)

    quote, _ = await provider.fetch_market_and_financials("2330")
    assert quote.dividend_yield == 0.45
    assert quote.institutional_flow is not None
    assert quote.institutional_flow.net_volume_ratio is not None
    # Divided by ~28.8M avg_volume_20d (~-0.156), NOT 500k partial intraday volume (-9.0)
    assert -0.25 < quote.institutional_flow.net_volume_ratio < -0.10


def test_prediction_spx_sox_divergence_favors_sox_tsm_for_tech_and_spx_for_defensive():
    """On SPX-up / SOX+TSM-down divergence days, Taiwan tech/ETFs must follow SOX/TSM while defensives follow SPX."""
    raw = RawFinancialMetrics()
    divergence_macro = OvernightMacroSnapshot(
        trade_date="2026-12-08",
        sp500_change_pct=0.50,
        sox_change_pct=-1.20,
        tsm_adr_change_pct=-1.50,
        vix_level=21.5,
        vix_change_pct=-4.0,
        is_fresh_for_tw=True,
    )
    base = QuoteSnapshot(
        symbol="2330",
        name="台積電",
        sector="半導體晶圓代工",
        is_etf=False,
        price=2130.0,
        ma5=2130.0,
        ma20=2130.0,
        ma60=2130.0,
        rsi_14=50.0,
        volatility_pct=28.0,
        overnight_macro=divergence_macro,
    )
    m = analyze_financial_metrics(base, raw)
    d = generate_decision(base, m, [], _make_sentiment(50.0, "中立"))

    p_tsmc = generate_prediction(base, raw, m, d)
    p_2x = generate_prediction(
        base.model_copy(update={"symbol": "00631L", "name": "元大台灣50正2", "sector": "槓桿型 ETF", "is_etf": True}),
        raw,
        m,
        d,
    )
    p_etf = generate_prediction(
        base.model_copy(update={"symbol": "0050", "name": "元大台灣50", "sector": "市值型 ETF", "is_etf": True}),
        raw,
        m,
        d,
    )
    p_tech = generate_prediction(
        base.model_copy(update={"symbol": "2454", "name": "聯發科", "sector": "IC 設計", "is_etf": False}),
        raw,
        m,
        d,
    )
    p_fin = generate_prediction(
        base.model_copy(update={"symbol": "2881", "name": "富邦金", "sector": "金融保險", "is_etf": False}),
        raw,
        m,
        d,
    )

    assert p_tsmc.tomorrow is not None and p_tsmc.tomorrow.predicted_return_pct < -0.4
    assert p_2x.tomorrow is not None and p_2x.tomorrow.predicted_return_pct < -0.4
    assert p_etf.tomorrow is not None and p_etf.tomorrow.predicted_return_pct < -0.3
    assert p_tech.tomorrow is not None and p_tech.tomorrow.predicted_return_pct < -0.2
    assert p_fin.tomorrow is not None and p_fin.tomorrow.predicted_return_pct > 0.0


@pytest.mark.asyncio
async def test_market_data_mi_index_patches_stale_yfinance_trailing_nan_bar(monkeypatch):
    import pandas as pd
    from app.providers.market_data import MarketDataProvider

    class TrailingNaNTicker:
        def __init__(self, _sym: str) -> None:
            self.info = {"shortName": "TSMC", "marketCap": 55_000_000_000_000.0}
            self.quarterly_income_stmt = pd.DataFrame()

        def history(self, **_kwargs):
            # 25 valid bars ending 2026-12-08 plus a trailing NaN Close bar on 2026-12-09
            idx = pd.date_range("2026-11-04", periods=26, freq="B")
            closes = [2130.0] * 25 + [float("nan")]
            vols = [40_000_000] * 25 + [float("nan")]
            return pd.DataFrame(
                {"Close": closes, "High": [2150.0] * 26, "Low": [2100.0] * 26, "Volume": vols},
                index=idx,
            )

    monkeypatch.setattr("app.providers.market_data.yf.Ticker", TrailingNaNTicker)
    provider = MarketDataProvider()

    async def fake_bw(_sym: str):
        return {"Code": "2330", "Name": "台積電", "PEratio": "25.0", "PBratio": "10.0", "DividendYield": "1.2"}

    async def fake_none(_sym: str):
        return None

    async def fake_mi(_sym: str):
        return {
            "trade_date": "2026-12-09",
            "name": "台積電",
            "close": 2120.0,
            "previous_close": 2130.0,
            "change": -10.0,
            "volume": 30_235_682,
        }

    async def fake_t86(_sym: str):
        return {
            "trade_date": "2026-12-09",
            "foreign_net_shares": -3_792_683,
            "trust_net_shares": 151_149,
            "dealer_net_shares": 110_371,
            "total_net_shares": -3_531_163,
        }

    async def fake_macro(_dt: str | None):
        return None

    monkeypatch.setattr(provider.twse_cache, "get_bwibbu", fake_bw)
    monkeypatch.setattr(provider.twse_cache, "get_day_all", fake_none)
    monkeypatch.setattr(provider.twse_cache, "get_mi_index", fake_mi)
    monkeypatch.setattr(provider.twse_cache, "get_t86", fake_t86)
    monkeypatch.setattr(provider.macro_cache, "get_snapshot", fake_macro)

    quote, _ = await provider.fetch_market_and_financials("2330")
    assert quote.price == 2120.0
    assert quote.previous_close == 2130.0
    assert quote.change == -10.0
    assert quote.volume == 30_235_682
    assert quote.last_trade_date == "2026-12-09"
    assert "TWSE MI_INDEX" in quote.data_source
    assert quote.price_history[-1] == {"date": "12/09", "close": 2120.0}
    assert quote.ma5 == 2128.0  # (4 * 2130 + 2120) / 5
    assert quote.institutional_flow is not None
    assert quote.institutional_flow.net_volume_ratio == round(-3_531_163 / 30_235_682, 4)

    # Also verify that when MI_INDEX is unavailable, volume aligns to last valid Close bar (not trailing NaN)
    monkeypatch.setattr(provider.twse_cache, "get_mi_index", fake_none)
    quote_fallback, _ = await provider.fetch_market_and_financials("2330")
    assert quote_fallback.price == 2130.0
    assert quote_fallback.volume == 40_000_000


@pytest.mark.asyncio
async def test_twse_cache_mi_index_parsing(monkeypatch):
    from app.providers.market_data import TWSECache

    fake_payload = {
        "stat": "OK",
        "tables": [
            {"title": "115年12月09日 價格指數", "data": []},
            {
                "title": "115年12月09日 每日收盤行情(全部(不含權證、牛熊證、可展延牛熊證))",
                "data": [
                    ["2330", "台積電", "30,235,682", "117,979", "63,993,469,736", "2,110.00", "2,135.00", "2,100.00", "2,120.00", "<p style= color:green>-</p>", "10.00"],
                    ["2345", "智邦", "5,000,000", "10,000", "8,000,000,000", "1,520.00", "1,660.00", "1,510.00", "1,660.00", "<p style= color:red>+</p>", "150.00"],
                    ["2886", "兆豐金", "12,000,000", "5,000", "546,000,000", "45.50", "45.60", "45.40", "45.50", " ", "0.00"],
                    ["00684R", "期元大美元指反1", "17,000", "2", "244,460", "14.38", "14.38", "14.38", "14.38", "<p>X</p>", "0.00"],
                    ["9999", "缺價股", "0", "0", "0", "--", "--", "--", "--", " ", "0.00"],
                ],
            },
        ],
    }

    class FakeResp:
        status_code = 200
        def json(self):
            return fake_payload

    class FakeClient:
        def __init__(self, **_kwargs):
            pass
        async def __aenter__(self):
            return self
        async def __aexit__(self, *_args):
            return False
        async def get(self, *_args, **_kwargs):
            return FakeResp()

    monkeypatch.setattr("app.providers.market_data.httpx.AsyncClient", FakeClient)
    cache = TWSECache()
    r2330 = await cache.get_mi_index("2330")
    r2345 = await cache.get_mi_index("2345")
    r2886 = await cache.get_mi_index("2886")
    r00684r = await cache.get_mi_index("00684R")
    r9999 = await cache.get_mi_index("9999")

    assert r2330 is not None
    assert r2330["close"] == 2120.0
    assert r2330["change"] == -10.0
    assert r2330["previous_close"] == 2130.0
    assert r2330["volume"] == 30_235_682

    assert r2345 is not None
    assert r2345["close"] == 1660.0
    assert r2345["change"] == 150.0
    assert r2345["previous_close"] == 1510.0

    assert r2886 is not None
    assert r2886["close"] == 45.5
    assert r2886["change"] == 0.0

    assert r00684r is not None
    assert r00684r["close"] == 14.38
    assert r00684r["change"] is None
    assert r00684r["previous_close"] is None
    assert r00684r["no_compare"] is True

    assert r9999 is None


@pytest.mark.asyncio
async def test_market_data_tpex_patches_stale_yfinance_and_excludes_trailing_nan_volume(monkeypatch):
    import pandas as pd
    from app.providers.market_data import MarketDataProvider

    class TrailingNaNOTCTicker:
        def __init__(self, sym: str) -> None:
            self.sym = sym
            self.info = {"shortName": "GlobalWafers", "marketCap": 250_000_000_000.0}
            self.quarterly_income_stmt = pd.DataFrame()

        def history(self, **_kwargs):
            if self.sym.endswith(".TW"):
                return pd.DataFrame()
            # 25 valid bars ending 2026-12-08 plus trailing NaN Close bar on 2026-12-09 with bogus Volume=0
            idx = pd.date_range("2026-11-04", periods=26, freq="B")
            closes = [541.0] * 25 + [float("nan")]
            vols = [8_000_000] * 25 + [0]
            return pd.DataFrame(
                {"Close": closes, "High": [550.0] * 26, "Low": [535.0] * 26, "Volume": vols},
                index=idx,
            )

    monkeypatch.setattr("app.providers.market_data.yf.Ticker", TrailingNaNOTCTicker)
    provider = MarketDataProvider()

    async def fake_none(_sym: str):
        return None

    async def fake_tpex_q(_sym: str):
        return {
            "Date": "1151209",
            "SecuritiesCompanyCode": "6488",
            "CompanyName": "環球晶",
            "Close": "530.00",
            "Change": "-11.00",
            "TradingShares": "4716000",
        }

    monkeypatch.setattr(provider.twse_cache, "get_bwibbu", fake_none)
    monkeypatch.setattr(provider.twse_cache, "get_day_all", fake_none)
    monkeypatch.setattr(provider.twse_cache, "get_t86", fake_none)
    monkeypatch.setattr(provider.twse_cache, "get_tpex_quote", fake_tpex_q)
    monkeypatch.setattr(provider.twse_cache, "get_tpex_pe", fake_none)
    monkeypatch.setattr(provider.macro_cache, "get_snapshot", fake_none)

    quote, _ = await provider.fetch_market_and_financials("6488")
    assert quote.price == 530.0
    assert quote.previous_close == 541.0
    assert quote.change == -11.0
    assert quote.change_percent == -2.03
    assert quote.volume == 4_716_000
    assert quote.avg_volume_20d == 8_000_000  # Trailing NaN-close bar Volume=0 must not corrupt avg_volume_20d
    assert quote.last_trade_date == "2026-12-09"
    assert quote.price_history[-1] == {"date": "12/09", "close": 530.0}
    assert quote.low_52w == 530.0
    assert quote.volatility_pct is not None and quote.volatility_pct > 0


@pytest.mark.asyncio
async def test_market_data_mi_index_rescues_when_twse_openapi_unavailable(monkeypatch):
    import pandas as pd
    from app.providers.market_data import MarketDataProvider

    class StaleTicker:
        def __init__(self, _sym: str) -> None:
            self.info = {"shortName": "TSMC"}
            self.quarterly_income_stmt = pd.DataFrame()

        def history(self, **_kwargs):
            idx = pd.date_range("2026-11-04", periods=25, freq="B")
            return pd.DataFrame(
                {"Close": [2130.0] * 25, "High": [2150.0] * 25, "Low": [2100.0] * 25, "Volume": [35_000_000] * 25},
                index=idx,
            )

    monkeypatch.setattr("app.providers.market_data.yf.Ticker", StaleTicker)
    provider = MarketDataProvider()

    async def fake_none(_sym: str):
        return None

    async def fake_mi(_sym: str):
        return {
            "trade_date": "2026-12-09",
            "name": "台積電",
            "close": 2120.0,
            "previous_close": 2130.0,
            "change": -10.0,
            "volume": 30_235_682,
            "no_compare": False,
        }

    # Simulate TWSE OpenAPI (BWIBBU_ALL & STOCK_DAY_ALL) both failing/unavailable
    monkeypatch.setattr(provider.twse_cache, "get_bwibbu", fake_none)
    monkeypatch.setattr(provider.twse_cache, "get_day_all", fake_none)
    monkeypatch.setattr(provider.twse_cache, "get_t86", fake_none)
    monkeypatch.setattr(provider.twse_cache, "get_tpex_quote", fake_none)
    monkeypatch.setattr(provider.twse_cache, "get_tpex_pe", fake_none)
    monkeypatch.setattr(provider.twse_cache, "get_mi_index", fake_mi)
    monkeypatch.setattr(provider.macro_cache, "get_snapshot", fake_none)

    quote, _ = await provider.fetch_market_and_financials("2330")
    assert quote.price == 2120.0
    assert quote.last_trade_date == "2026-12-09"
    assert "TWSE MI_INDEX" in quote.data_source


def test_prediction_cross_market_lead_lag_dedup_prevents_double_counting():
    """When overnight US macro is fresh, a stock that already surged in Taipei on day t must be discounted vs. one that fell."""
    raw = RawFinancialMetrics()
    fresh_macro = OvernightMacroSnapshot(
        trade_date="2026-12-09",
        sp500_change_pct=0.05,
        sox_change_pct=2.50,
        tsm_adr_change_pct=1.80,
        vix_level=20.5,
        vix_change_pct=-4.0,
        is_fresh_for_tw=True,
    )
    base = QuoteSnapshot(
        symbol="2330",
        name="台積電",
        sector="半導體晶圓代工",
        is_etf=False,
        price=2120.0,
        ma5=2120.0,
        ma20=2120.0,
        ma60=2120.0,
        rsi_14=50.0,
        volatility_pct=28.0,
        overnight_macro=fresh_macro,
    )
    m = analyze_financial_metrics(base, raw)
    d = generate_decision(base, m, [], _make_sentiment(50.0, "中立"))

    p_surged = generate_prediction(base.model_copy(update={"change_percent": 4.0}), raw, m, d)
    p_dropped = generate_prediction(base.model_copy(update={"change_percent": -4.0}), raw, m, d)
    assert p_surged.tomorrow is not None and p_dropped.tomorrow is not None
    assert p_dropped.tomorrow.predicted_return_pct > p_surged.tomorrow.predicted_return_pct + 0.6


def test_prediction_twii_60d_regime_trend_and_nan_safety():
    """Positive broad TAIEX 60D regime trend lifts 30D forecast vs. bear regime, and NaN/Inf does not poison."""
    import math

    raw = RawFinancialMetrics()
    base = QuoteSnapshot(
        symbol="2330",
        name="台積電",
        sector="半導體晶圓代工",
        is_etf=False,
        price=2110.0,
        ma5=2110.0,
        ma20=2110.0,
        ma60=2110.0,
        rsi_14=50.0,
        volatility_pct=28.0,
        return_60d=5.0,
        return_20d=2.0,
    )
    m = analyze_financial_metrics(base, raw)
    d = generate_decision(base, m, [], _make_sentiment(50.0, "中立"))

    bull_macro = OvernightMacroSnapshot(trade_date="2026-12-10", twii_return_60d=12.0, twii_return_20d=2.0, is_fresh_for_tw=False)
    bear_macro = OvernightMacroSnapshot(trade_date="2026-12-10", twii_return_60d=-12.0, twii_return_20d=2.0, is_fresh_for_tw=False)
    nan_macro = OvernightMacroSnapshot(trade_date="2026-12-10", twii_return_60d=float("nan"), twii_return_20d=float("inf"), is_fresh_for_tw=False)

    # Keep rs_60d identical by shifting return_60d alongside twii_return_60d so we isolate the pure regime effect
    p_bull = generate_prediction(base.model_copy(update={"return_60d": 17.0, "overnight_macro": bull_macro}), raw, m, d)
    p_bear = generate_prediction(base.model_copy(update={"return_60d": -7.0, "overnight_macro": bear_macro}), raw, m, d)
    p_nan = generate_prediction(base.model_copy(update={"overnight_macro": nan_macro}), raw, m, d)

    assert p_bull.predicted_return_pct > p_bear.predicted_return_pct + 1.0
    assert math.isfinite(p_nan.predicted_return_pct)
    assert p_nan.tomorrow is not None and math.isfinite(p_nan.tomorrow.predicted_return_pct)
    assert p_nan.short_term is not None and math.isfinite(p_nan.short_term.predicted_return_pct)


def test_prediction_non_finite_price_history_filtered():
    """Inf, NaN, and bool entries in price_history must be ignored so JSON serialization never crashes."""
    import math

    history = [
        {"date": f"11/{i:02d}", "close": float("inf") if i == 10 else (float("nan") if i == 12 else (True if i == 14 else 100.0 + i * 0.5))}
        for i in range(1, 26)
    ]
    quote = QuoteSnapshot(
        symbol="2330",
        name="台積電",
        sector="半導體晶圓代工",
        is_etf=False,
        price=112.5,
        price_history=history,
    )
    raw = RawFinancialMetrics()
    m = analyze_financial_metrics(quote, raw)
    d = generate_decision(quote, m, [], _make_sentiment(50.0, "中立"))
    pred = generate_prediction(quote, raw, m, d)

    assert pred.ma5 is not None and math.isfinite(pred.ma5)
    assert pred.ma20 is not None and math.isfinite(pred.ma20)
    assert pred.volatility_pct is not None and math.isfinite(pred.volatility_pct)
    assert math.isfinite(pred.predicted_return_pct)
    assert pred.tomorrow is not None and math.isfinite(pred.tomorrow.predicted_return_pct)
    assert pred.short_term is not None and math.isfinite(pred.short_term.predicted_return_pct)


def test_prediction_30d_drift_is_smooth_without_cliff_discontinuity():
    """Small perturbations in inputs must not cause >0.35% cliff jumps in 30D predicted return."""
    raw = RawFinancialMetrics()
    base = QuoteSnapshot(
        symbol="2330",
        name="台積電",
        sector="半導體晶圓代工",
        is_etf=False,
        price=100.0,
        ma5=101.0,
        ma20=102.0,
        ma60=103.0,
        rsi_14=45.0,
        volatility_pct=25.0,
    )
    m = analyze_financial_metrics(base, raw)
    d = generate_decision(base, m, [], _make_sentiment(50.0, "中立"))

    preds = []
    for twii60 in (-6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0):
        q = base.model_copy(
            update={
                "overnight_macro": OvernightMacroSnapshot(
                    trade_date="2026-12-10", twii_return_60d=twii60, is_fresh_for_tw=False
                )
            }
        )
        preds.append(generate_prediction(q, raw, m, d).predicted_return_pct)

    max_step = max(abs(preds[i] - preds[i - 1]) for i in range(1, len(preds)))
    assert max_step < 0.35, f"Unexpected discontinuity step {max_step:.2f}% in {preds}"


def test_prediction_bear_breakdown_suppresses_bullish_drift():
    """Stocks in deep bear breakdown (price < ma60 * 0.95) must not receive unconditional 1D/30D bullish drift."""
    raw = RawFinancialMetrics()
    base = QuoteSnapshot(
        symbol="2317",
        name="鴻海",
        sector="AI 伺服器與電子代工",
        is_etf=False,
        price=100.0,
        ma5=100.0,
        ma20=100.0,
        ma60=120.0,  # price < ma60 * 0.95 -> bear breakdown
        rsi_14=50.0,
        volatility_pct=25.0,
        change_percent=0.0,
    )
    m = analyze_financial_metrics(base, raw)
    d = generate_decision(base, m, [], _make_sentiment(50.0, "中立"))
    pred = generate_prediction(base, raw, m, d)
    assert pred.tomorrow is not None and pred.tomorrow.predicted_return_pct <= 0.0
    assert pred.predicted_return_pct <= 0.0


def test_central_bank_rate_hike_nim_vs_duration_and_2x_volatility_drag():
    """CBC rate hike + high US 10Y yield lifts bank NIM while penalizing 2x leveraged ETFs & high-PE duration."""
    import math

    rate_hike_macro = OvernightMacroSnapshot(
        trade_date="2026-12-17",
        us_10y_yield=4.95,
        us_10y_change_bp=14.0,
        us_10y_20d_change_bp=-5.0,
        us_10y_60d_change_bp=6.0,
        us_3m_yield=4.28,
        us_3m_60d_change_bp=22.0,
        usd_twd=33.12,
        usd_twd_change_pct=0.45,
        usd_twd_20d_change_pct=0.85,
        tw_policy_rate_pct=2.125,
        cbc_rate_change_bp=12.5,
        is_fresh_for_tw=True,
    )

    # 1. Financial holding (2881) gains NIM boost in Factor 2 & positive CBC transmission
    fin_base = QuoteSnapshot(
        symbol="2881",
        name="富邦金",
        sector="金融保險",
        is_etf=False,
        price=130.5,
        ma5=128.0,
        ma20=130.0,
        ma60=132.0,
        rsi_14=50.0,
        volatility_pct=28.0,
    )
    fin_raw = RawFinancialMetrics(eps=8.0, gross_margin=38.0, pe_ratio=12.1, revenue_yoy=10.0, revenue_qoq=5.0)
    fin_m = analyze_financial_metrics(fin_base, fin_raw)
    fin_d = generate_decision(fin_base, fin_m, [], _make_sentiment(55.0, "中立"))
    p_fin_no_rate = generate_prediction(fin_base, fin_raw, fin_m, fin_d)
    p_fin_hike = generate_prediction(
        fin_base.model_copy(update={"overnight_macro": rate_hike_macro}),
        fin_raw,
        fin_m,
        fin_d,
    )
    assert p_fin_hike.macro_rate_summary is not None
    assert "2.125%" in p_fin_hike.macro_rate_summary
    assert "存放款利差 (NIM)" in p_fin_hike.macro_rate_summary
    assert p_fin_hike.factors[1].contribution_pct > p_fin_no_rate.factors[1].contribution_pct + 0.3

    # 2. High-volatility 2x Leveraged ETF (00631L) incurs excess volatility decay + rate financing drag
    etf_2x = QuoteSnapshot(
        symbol="00631L",
        name="元大台灣50正2",
        sector="槓桿型 ETF (2X)",
        is_etf=True,
        price=23.74,
        ma5=23.0,
        ma20=24.5,
        ma60=28.0,
        rsi_14=46.0,
        volatility_pct=92.0,
    )
    etf_raw = RawFinancialMetrics(pe_ratio=17.6, revenue_yoy=30.0, revenue_qoq=-15.0)
    etf_m = analyze_financial_metrics(etf_2x, etf_raw)
    etf_d = generate_decision(etf_2x, etf_m, [], _make_sentiment(50.0, "中立"))
    p_2x_low_vol = generate_prediction(
        etf_2x.model_copy(update={"volatility_pct": 30.0}), etf_raw, etf_m, etf_d
    )
    p_2x_hike = generate_prediction(
        etf_2x.model_copy(update={"overnight_macro": rate_hike_macro}), etf_raw, etf_m, etf_d
    )
    assert "2倍槓桿波動耗損與融資成本" in p_2x_hike.trend_signal
    assert p_2x_hike.predicted_return_pct < p_2x_low_vol.predicted_return_pct - 1.5
    assert p_2x_hike.tomorrow is not None
    assert "美債10Y +14bp" in p_2x_hike.tomorrow.summary

    # 3. High-P/E tech stock faces DCF discount-rate valuation compression and yield-spike drag
    tech_q = QuoteSnapshot(
        symbol="2454",
        name="聯發科",
        sector="IC 設計",
        is_etf=False,
        price=3610.0,
        ma5=3550.0,
        ma20=3700.0,
        ma60=3900.0,
        rsi_14=48.0,
        volatility_pct=45.0,
    )
    tech_raw = RawFinancialMetrics(eps=62.0, gross_margin=47.0, pe_ratio=28.0, revenue_yoy=18.0, revenue_qoq=10.0)
    tech_m = analyze_financial_metrics(tech_q, tech_raw)
    tech_d = generate_decision(tech_q, tech_m, [], _make_sentiment(50.0, "中立"))
    p_tech_base = generate_prediction(tech_q, tech_raw, tech_m, tech_d)
    severe_spike_macro = rate_hike_macro.model_copy(
        update={"us_10y_20d_change_bp": 42.0, "us_10y_60d_change_bp": 75.0, "usd_twd_20d_change_pct": 2.4}
    )
    p_tech_spike = generate_prediction(
        tech_q.model_copy(update={"overnight_macro": severe_spike_macro}), tech_raw, tech_m, tech_d
    )
    assert p_tech_spike.predicted_return_pct < p_tech_base.predicted_return_pct - 1.2

    # 4. Non-finite / bool poison test across all new rate/FX and MOPS revenue fields
    poison_macro = OvernightMacroSnapshot(
        trade_date="2026-12-17",
        us_10y_yield=float("nan"),
        us_10y_change_bp=float("inf"),
        us_10y_20d_change_bp=float("-inf"),
        us_10y_60d_change_bp=float("nan"),
        usd_twd_20d_change_pct=float("nan"),
        tw_policy_rate_pct=float("nan"),
        cbc_rate_change_bp=float("inf"),
        is_fresh_for_tw=True,
    )
    poison_raw = tech_raw.model_copy(
        update={
            "monthly_revenue_yoy": float("nan"),
            "monthly_revenue_mom": float("inf"),
            "cumulative_revenue_yoy": float("-inf"),
        }
    )
    p_poison = generate_prediction(
        tech_q.model_copy(update={"overnight_macro": poison_macro}), poison_raw, tech_m, tech_d
    )
    assert math.isfinite(p_poison.predicted_return_pct)
    assert p_poison.tomorrow is not None and math.isfinite(p_poison.tomorrow.predicted_return_pct)
    assert p_poison.short_term is not None and math.isfinite(p_poison.short_term.predicted_return_pct)


def test_mops_monthly_revenue_pead_and_value_trap_guard():
    """Official MOPS monthly revenue acceleration lifts Factor 1, while low-margin falling knives trigger Factor 2 value-trap damping."""
    q_growth = QuoteSnapshot(
        symbol="2454",
        name="聯發科",
        sector="IC 設計",
        is_etf=False,
        price=3610.0,
        ma5=3500.0,
        ma20=3650.0,
        ma60=3800.0,
        rsi_14=50.0,
        volatility_pct=40.0,
    )
    raw_base = RawFinancialMetrics(eps=62.0, gross_margin=47.0, pe_ratio=22.0, revenue_yoy=18.3, revenue_qoq=10.4)
    raw_accel = raw_base.model_copy(
        update={
            "monthly_revenue_ym": "2026-11",
            "monthly_revenue_yoy": 52.48,
            "monthly_revenue_mom": 29.95,
            "monthly_revenue_note": "AI加速器ASIC首度大幅放量",
        }
    )
    raw_decel = raw_base.model_copy(
        update={
            "monthly_revenue_ym": "2026-11",
            "monthly_revenue_yoy": -8.5,
            "monthly_revenue_mom": -15.2,
        }
    )
    m = analyze_financial_metrics(q_growth, raw_base)
    d = generate_decision(q_growth, m, [], _make_sentiment(55.0, "中立"))
    p_accel = generate_prediction(q_growth, raw_accel, m, d)
    p_decel = generate_prediction(q_growth, raw_decel, m, d)
    assert p_accel.factors[0].contribution_pct > p_decel.factors[0].contribution_pct + 1.2
    assert "2026-11 單月營收" in p_accel.factors[0].detail

    # Value-Trap Guard: 3231 with cheap P/E (9.6x vs 17x ref) but weak gross margin (5.6% < 6.8% low),
    # price < MA20 < MA60, and heavy foreign institutional selling (-22% of volume)
    trap_quote = QuoteSnapshot(
        symbol="3231",
        name="緯創",
        sector="AI 伺服器",
        is_etf=False,
        price=144.0,
        volume=44_000_000,
        avg_volume_20d=40_000_000,
        ma5=144.7,
        ma20=156.0,
        ma60=172.0,
        rsi_14=32.0,
        volatility_pct=50.0,
        institutional_flow=InstitutionalFlowSnapshot(
            trade_date="2026-12-17",
            foreign_net_shares=-11_500_000,
            trust_net_shares=1_300_000,
            total_net_shares=-9_740_000,
            net_volume_ratio=-0.221,
        ),
    )
    healthy_quote = trap_quote.model_copy(
        update={
            "price": 162.0,
            "ma5": 160.0,
            "ma20": 156.0,
            "ma60": 150.0,
            "institutional_flow": None,
        }
    )
    trap_raw = RawFinancialMetrics(eps=8.0, gross_margin=5.6, pe_ratio=9.6, revenue_yoy=25.0, revenue_qoq=8.0)
    healthy_raw = trap_raw.model_copy(update={"gross_margin": 8.4})
    m_trap = analyze_financial_metrics(trap_quote, trap_raw)
    d_trap = generate_decision(trap_quote, m_trap, [], _make_sentiment(50.0, "中立"))
    m_hlth = analyze_financial_metrics(healthy_quote, healthy_raw)
    d_hlth = generate_decision(healthy_quote, m_hlth, [], _make_sentiment(50.0, "中立"))

    p_trap = generate_prediction(trap_quote, trap_raw, m_trap, d_trap)
    p_hlth = generate_prediction(healthy_quote, healthy_raw, m_hlth, d_hlth)
    assert p_trap.factors[1].contribution_pct < p_hlth.factors[1].contribution_pct * 0.65
    assert "價值陷阱" in p_trap.factors[1].detail
    assert "外資賣超佔量" in p_trap.trend_signal


@pytest.mark.asyncio
async def test_market_data_mops_monthly_revenue_enrichment(monkeypatch):
    from app.providers.market_data import TWSECache, _parse_roc_ym

    assert _parse_roc_ym("11511") == "2026-11"
    assert _parse_roc_ym("invalid") is None

    fake_rev_rows = [
        {
            "出表日期": "1151216",
            "資料年月": "11511",
            "公司代號": "2454",
            "公司名稱": "聯發科",
            "營業收入-上月比較增減(%)": "29.9486",
            "營業收入-去年同月增減(%)": "52.4768",
            "累計營業收入-前期比較增減(%)": "9.4037",
            "備註": "主要因資料中心AI加速器ASIC營收首度大幅放量。",
        }
    ]

    class FakeResp:
        status_code = 200
        def raise_for_status(self):
            return None
        def json(self):
            return fake_rev_rows

    class FakeClient:
        def __init__(self, **_kwargs):
            pass
        async def __aenter__(self):
            return self
        async def __aexit__(self, *_args):
            return False
        async def get(self, *_args, **_kwargs):
            return FakeResp()

    monkeypatch.setattr("app.providers.market_data.httpx.AsyncClient", FakeClient)
    cache = TWSECache()
    rev = await cache.get_twse_monthly_rev("2454")
    assert rev is not None
    assert _parse_roc_ym(rev["資料年月"]) == "2026-11"
    assert round(float(rev["營業收入-去年同月增減(%)"]), 2) == 52.48


@pytest.mark.asyncio
async def test_overnight_macro_cache_drops_lagging_1d_series_at_us_open(monkeypatch):
    import pandas as pd
    from app.providers.market_data import OvernightMacroCache

    class SkewedMacroTicker:
        def __init__(self, sym: str) -> None:
            self.sym = sym

        def history(self, **_kwargs):
            if self.sym == "TSM":
                # TSM already ticked on 2026-12-17 (+3.0%)
                idx = pd.to_datetime(["2026-12-16", "2026-12-17"])
                return pd.DataFrame({"Close": [330.0, 339.9]}, index=idx)
            if self.sym == "^SOX":
                # ^SOX delayed feed still shows 2026-12-16 (+6.0%) -> MUST NOT be mixed into 2026-12-17!
                idx = pd.to_datetime(["2026-12-15", "2026-12-16"])
                return pd.DataFrame({"Close": [8800.0, 9328.0]}, index=idx)
            return pd.DataFrame()

    monkeypatch.setattr("app.providers.market_data.yf.Ticker", SkewedMacroTicker)
    cache = OvernightMacroCache()
    snap = await cache.get_snapshot("2026-12-17")
    assert snap is not None
    assert snap.trade_date == "2026-12-17"
    assert snap.is_fresh_for_tw is True
    assert snap.tsm_adr_change_pct == 3.0
    assert snap.sox_change_pct is None  # Stale 2026-12-16 SOX 1D move safely dropped!


def test_clv_microstructure_reversal_gap_up_exhaustion_and_vol_expansion_52w_dd():
    """Verify CLV closing-auction reversal, same-sign gap-up exhaustion, vol20/vol60 risk premium, 52W drawdown cushion, and NaN/flat-bar safety."""
    import math

    # Build 65 bars with mild early volatility and elevated recent 20-day volatility (vol_exp > 1.12)
    base_bars = []
    px = 100.0
    for i in range(65):
        step = 0.25 if i < 45 else (2.2 if i % 2 == 0 else -2.0)
        px = max(50.0, px + step)
        base_bars.append(
            {
                "date": f"2026-10-{(i % 28) + 1:02d}",
                "open": px - 0.5,
                "high": px + 1.5,
                "low": px - 1.5,
                "close": px,
                "volume": 10_000_000.0,
            }
        )

    # Bar closing right at intraday high (CLV = +1.0) vs right at intraday low (CLV = -1.0)
    high_close_bars = list(base_bars[:-1]) + [
        {"date": "2026-12-18", "open": 98.0, "high": 104.0, "low": 98.0, "close": 104.0, "volume": 20_000_000.0}
    ]
    low_close_bars = list(base_bars[:-1]) + [
        {"date": "2026-12-18", "open": 103.5, "high": 104.0, "low": 98.0, "close": 98.0, "volume": 20_000_000.0}
    ]

    raw = RawFinancialMetrics(eps=25.0, gross_margin=45.0, pe_ratio=18.0, revenue_yoy=16.0, revenue_qoq=5.0)
    q_high_clv = QuoteSnapshot(
        symbol="2330",
        name="台積電",
        sector="半導體晶圓代工",
        is_etf=False,
        price=104.0,
        change_percent=0.5,
        volume=20_000_000,
        avg_volume_20d=10_000_000,
        ma5=102.0,
        ma20=102.0,
        ma60=102.0,
        rsi_14=52.0,
        volatility_pct=28.0,
        high_52w=105.0,
        ohlcv_history=high_close_bars,
    )
    q_low_clv = q_high_clv.model_copy(update={"price": 98.0, "ohlcv_history": low_close_bars})
    m = analyze_financial_metrics(q_high_clv, raw)
    d = generate_decision(q_high_clv, m, [], _make_sentiment(55.0, "中立"))

    p_hi = generate_prediction(q_high_clv, raw, m, d)
    p_lo = generate_prediction(q_low_clv, raw, m, d)
    assert p_hi.tomorrow is not None and p_lo.tomorrow is not None
    assert p_lo.tomorrow.predicted_return_pct > p_hi.tomorrow.predicted_return_pct + 0.35
    assert "收盤逼近當日高點" in p_hi.tomorrow.summary
    assert "爆量長上影/收低" in p_lo.tomorrow.summary
    assert "短線波動擴張具風險溢酬修復空間" in p_hi.trend_signal

    # Same-sign gap-up exhaustion (Dec 17 -> Dec 18 pattern): big prior TW surge + big bullish US overnight cue
    bull_us = OvernightMacroSnapshot(
        trade_date="2026-12-17",
        sp500_change_pct=3.19,
        sox_change_pct=8.65,
        tsm_adr_change_pct=7.10,
        vix_level=20.38,
        vix_change_pct=-14.26,
        is_fresh_for_tw=True,
    )
    q_fresh_rally = q_high_clv.model_copy(update={"change_percent": 0.2, "overnight_macro": bull_us})
    q_extended_rally = q_high_clv.model_copy(update={"change_percent": 6.5, "overnight_macro": bull_us})
    p_fresh = generate_prediction(q_fresh_rally, raw, m, d)
    p_ext = generate_prediction(q_extended_rally, raw, m, d)
    assert p_fresh.tomorrow is not None and p_ext.tomorrow is not None
    assert p_ext.tomorrow.predicted_return_pct < p_fresh.tomorrow.predicted_return_pct - 0.5
    assert "前日大漲後隔夜追高易逢獲利了結" in p_ext.tomorrow.summary

    # Quality-gated 52W drawdown cushion: sound fundamental stock (-25% from 52W high) gets cushion; junk stock does not
    q_dd = q_high_clv.model_copy(update={"price": 100.0, "high_52w": 135.0, "ohlcv_history": []})
    p_dd_good = generate_prediction(q_dd, raw, m, d)
    d_junk = generate_decision(q_dd, m, [], _make_sentiment(30.0, "利空")).model_copy(update={"fundamental_score": 38.0})
    p_dd_junk = generate_prediction(q_dd, raw, m, d_junk)
    assert "自52週高點回檔" in p_dd_good.trend_signal
    assert "自52週高點回檔" not in p_dd_junk.trend_signal

    # Flat bar (high == low) and NaN/Inf/bool OHLCV poison safety
    poison_bars = [
        {"date": "2026-12-17", "open": float("nan"), "high": float("inf"), "low": True, "close": 100.0, "volume": 0},
        {"date": "2026-12-18", "open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 1000},
    ]
    p_safe = generate_prediction(q_high_clv.model_copy(update={"ohlcv_history": poison_bars, "high_52w": float("nan")}), raw, m, d)
    assert math.isfinite(p_safe.predicted_return_pct)
    assert p_safe.tomorrow is not None and math.isfinite(p_safe.tomorrow.predicted_return_pct)


def test_earnings_catalyst_and_yield_curve_slope_transmission():
    """Fresh earnings-call / institutional target-price upgrades lift Factor 4, and positive 10Y-3M yield curve aids bank NIM."""
    fin_q = QuoteSnapshot(
        symbol="2881",
        name="富邦金",
        sector="金融保險",
        is_etf=False,
        price=130.0,
        ma5=128.0,
        ma20=126.0,
        ma60=122.0,
        rsi_14=55.0,
        volatility_pct=24.0,
    )
    raw = RawFinancialMetrics(eps=8.0, gross_margin=38.0, pe_ratio=12.0, revenue_yoy=12.0, revenue_qoq=4.0)
    m = analyze_financial_metrics(fin_q, raw)
    d = generate_decision(fin_q, m, [], _make_sentiment(55.0, "中立"))

    steep_macro = OvernightMacroSnapshot(trade_date="2026-12-18", us_10y_yield=4.98, us_3m_yield=4.29, is_fresh_for_tw=False)
    inverted_macro = OvernightMacroSnapshot(trade_date="2026-12-18", us_10y_yield=3.80, us_3m_yield=4.50, is_fresh_for_tw=False)
    p_steep = generate_prediction(fin_q.model_copy(update={"overnight_macro": steep_macro}), raw, m, d)
    p_inv = generate_prediction(fin_q.model_copy(update={"overnight_macro": inverted_macro}), raw, m, d)
    assert p_steep.macro_rate_summary is not None and "美債利差(10Y-3M) +0.69%" in p_steep.macro_rate_summary
    assert p_steep.factors[2].contribution_pct >= p_inv.factors[2].contribution_pct + 0.20

    bull_news = [
        NewsItem(
            id="e1",
            symbol="2881",
            title="富邦金法說報喜，高盛上調目標價並維持買進",
            source="鉅亨網",
            url="https://example.com/e1",
            published_at="2026-12-18T10:00:00+00:00",
            category="法說會與季報",
            sentiment="利多",
            sentiment_score=0.80,
        )
    ]
    bear_news = [
        NewsItem(
            id="e2",
            symbol="2881",
            title="法說下修財測且外資降評賣超",
            source="經濟日報",
            url="https://example.com/e2",
            published_at="2026-12-18T10:00:00+00:00",
            category="法說會與季報",
            sentiment="利空",
            sentiment_score=-0.80,
        )
    ]
    p_bull_cat = generate_prediction(fin_q, raw, m, d, news=bull_news)
    p_bear_cat = generate_prediction(fin_q, raw, m, d, news=bear_news)
    assert p_bull_cat.factors[3].contribution_pct > p_bear_cat.factors[3].contribution_pct + 1.0
    assert "偏多催化" in p_bull_cat.factors[3].detail
    assert "偏空壓抑" in p_bear_cat.factors[3].detail


def test_earnings_catalyst_and_microstructure_edge_cases_and_db_hydration(tmp_path):
    """Verify malformed/whitespace/mixed-tz timestamps, NaN catalyst safety, high<low & price>high_52w & price_history fallback, and DB hydration news parity."""
    import math
    from app.database import MonitorDatabase
    from app.engine.predictor import _compute_earnings_catalyst_signal, _extract_candle_microstructure
    from app.models import EarningsBrief, StockAnalysisReport

    # 1. Mixed tz-aware/naive, whitespace ISO, malformed ts, retail forum exclusion, and NaN score safety
    edge_news = [
        NewsItem(
            id="fresh-ws",
            symbol="2330",
            title="台積電法說報喜",
            source="鉅亨網",
            url="https://example.com/a",
            published_at=" 2026-12-18T18:00:00+08:00 ",
            category="法說會與季報",
            sentiment="利多",
            sentiment_score=0.80,
        ),
        NewsItem(
            id="stale-naive",
            symbol="2330",
            title="25天前舊利空",
            source="鉅亨網",
            url="https://example.com/b",
            published_at="2026-11-23T10:00:00",  # >14 days old -> excluded
            category="法說會與季報",
            sentiment="利空",
            sentiment_score=-0.80,
        ),
        NewsItem(
            id="forum-noise",
            symbol="2330",
            title="散戶喊空",
            source="股市爆料同學會",
            url="https://example.com/c",
            published_at="2026-12-18T11:00:00+00:00",
            category="專家觀點",
            sentiment="利空",
            sentiment_score=-0.90,
        ),
        NewsItem(
            id="bad-ts",
            symbol="2330",
            title="無效日期利空",
            source="財經媒體",
            url="https://example.com/d",
            published_at="garbage-ts",
            category="專家觀點",
            sentiment="利空",
            sentiment_score=-0.40,
        ),
        NewsItem.model_construct(
            id="nan-cat",
            symbol="2330",
            title="NaN資料",
            source="鉅亨網",
            url="https://example.com/e",
            published_at="2026-12-18T11:00:00+00:00",
            category="法說會與季報",
            sentiment="中立",
            sentiment_score=float("nan"),
        ),
    ]
    cat_val, cat_note = _compute_earnings_catalyst_signal(edge_news)
    assert math.isfinite(cat_val) and cat_val > 0.45
    assert cat_note is not None and "偏多催化" in cat_note

    # 2. Corrupted high < low bar, price > high_52w breakout, and <61 OHLCV bars falling back to >=61 price_history
    ph_65 = [{"date": f"10/{(i % 28) + 1:02d}", "close": 100.0 + (0.2 * i if i < 45 else (2.5 if i % 2 == 0 else -2.0))} for i in range(65)]
    q_edge = QuoteSnapshot(
        symbol="2330",
        name="台積電",
        sector="半導體晶圓代工",
        is_etf=False,
        price=120.0,
        high_52w=110.0,  # breakout above 52W high
        price_history=ph_65,
        ohlcv_history=[{"date": "2026-12-18", "open": 120.0, "high": 115.0, "low": 125.0, "close": 120.0, "volume": 1000}],  # high < low
    )
    clv, vol_exp, dd_52w = _extract_candle_microstructure(q_edge, 120.0)
    assert clv is None  # corrupted high < low bar safely ignored
    assert vol_exp is not None and math.isfinite(vol_exp) and vol_exp > 1.0  # fell back to 65-bar price_history
    assert dd_52w == 0.0  # breakout capped at 0.0

    # 3. Database._hydrate_report must pass report.news into generate_prediction()
    db = MonitorDatabase(db_path=tmp_path / "hydrate.db")
    raw = RawFinancialMetrics(eps=32.0, gross_margin=53.0, pe_ratio=19.0, revenue_yoy=15.0, revenue_qoq=5.0)
    q_hyd = QuoteSnapshot(
        symbol="2330",
        name="台積電",
        sector="半導體晶圓代工",
        is_etf=False,
        price=1000.0,
        ma5=995.0,
        ma20=990.0,
        ma60=980.0,
        rsi_14=55.0,
        volatility_pct=26.0,
    )
    m = analyze_financial_metrics(q_hyd, raw)
    d = generate_decision(q_hyd, m, edge_news[:1], _make_sentiment(55.0, "中立"))
    legacy_report = StockAnalysisReport(
        symbol="2330",
        generated_at="2026-12-18T12:00:00+00:00",
        trigger="manual",
        quote=q_hyd,
        raw_metrics=raw,
        financial_health=m,
        earnings_brief=EarningsBrief(headline="h", highlights=["hl"], sources=["s"]),
        news=edge_news[:1],
        sentiment_summary=_make_sentiment(55.0, "中立"),
        decision=d,
        prediction=None,
        pipeline_steps=[],
    )
    hydrated = db._hydrate_report(legacy_report)
    assert hydrated.prediction is not None
    assert "偏多催化" in hydrated.prediction.factors[3].detail


def test_non_fin_defensive_decoupled_from_financials_and_tech_in_overnight_macro():
    """Non-financial defensives (2412/1216) must have zero SOX/TSM beta and much lower US impulse than financials & tech."""
    from app.engine.predictor import _compute_overnight_macro_1d

    pure_semi_macro = OvernightMacroSnapshot(
        trade_date="2026-12-22",
        sp500_change_pct=0.0,
        sox_change_pct=8.0,
        tsm_adr_change_pct=7.0,
        vix_change_pct=0.0,
        is_fresh_for_tw=True,
    )
    broad_macro = OvernightMacroSnapshot(
        trade_date="2026-12-22",
        sp500_change_pct=2.5,
        sox_change_pct=8.0,
        tsm_adr_change_pct=7.0,
        vix_change_pct=-12.0,
        is_fresh_for_tw=True,
    )

    q_tel = QuoteSnapshot(
        symbol="2412",
        name="中華電",
        sector="電信通訊",
        is_etf=False,
        price=125.0,
        overnight_macro=pure_semi_macro,
    )
    q_fin = QuoteSnapshot(
        symbol="2881",
        name="富邦金",
        sector="金融保險",
        is_etf=False,
        price=130.0,
        overnight_macro=pure_semi_macro,
    )
    q_tech = QuoteSnapshot(
        symbol="2454",
        name="聯發科",
        sector="IC 設計",
        is_etf=False,
        price=1400.0,
        overnight_macro=pure_semi_macro,
    )

    c_tel_semi, _ = _compute_overnight_macro_1d(q_tel, vol_pct=14.0)
    c_fin_semi, _ = _compute_overnight_macro_1d(q_fin, vol_pct=22.0)
    c_tech_semi, _ = _compute_overnight_macro_1d(q_tech, vol_pct=36.0)
    assert c_tel_semi == 0.0
    assert c_fin_semi > 0.3
    assert c_tech_semi > 1.8

    c_tel_broad, _ = _compute_overnight_macro_1d(q_tel.model_copy(update={"overnight_macro": broad_macro}), vol_pct=14.0)
    c_fin_broad, _ = _compute_overnight_macro_1d(q_fin.model_copy(update={"overnight_macro": broad_macro}), vol_pct=22.0)
    assert 0.0 < c_tel_broad < c_fin_broad * 0.45


def test_restrictive_high_tnx_level_regime_drags_duration_smoothly():
    """Sustained ^TNX > 4.75% (even with zero 20D/60D velocity) must smoothly damp 5D/30D returns, more for tech/2x ETF than defensives."""
    import math

    raw = RawFinancialMetrics(eps=25.0, gross_margin=45.0, pe_ratio=18.0, revenue_yoy=15.0, revenue_qoq=5.0)
    q_tech = QuoteSnapshot(
        symbol="2454",
        name="聯發科",
        sector="IC 設計",
        is_etf=False,
        price=1400.0,
        ma5=1390.0,
        ma20=1380.0,
        ma60=1350.0,
        rsi_14=55.0,
        volatility_pct=34.0,
    )
    q_def = q_tech.model_copy(update={"symbol": "2412", "name": "中華電", "sector": "電信通訊", "volatility_pct": 14.0})
    m_tech = analyze_financial_metrics(q_tech, raw)
    d_tech = generate_decision(q_tech, m_tech, [], _make_sentiment(55.0, "中立"))
    m_def = analyze_financial_metrics(q_def, raw)
    d_def = generate_decision(q_def, m_def, [], _make_sentiment(55.0, "中立"))

    normal_macro = OvernightMacroSnapshot(
        trade_date="2026-12-22",
        us_10y_yield=4.20,
        us_10y_20d_change_bp=0.0,
        us_10y_60d_change_bp=0.0,
        is_fresh_for_tw=False,
    )
    restrictive_macro = normal_macro.model_copy(update={"us_10y_yield": 5.05})

    p_tech_norm = generate_prediction(q_tech.model_copy(update={"overnight_macro": normal_macro}), raw, m_tech, d_tech)
    p_tech_hi = generate_prediction(q_tech.model_copy(update={"overnight_macro": restrictive_macro}), raw, m_tech, d_tech)
    p_def_norm = generate_prediction(q_def.model_copy(update={"overnight_macro": normal_macro}), raw, m_def, d_def)
    p_def_hi = generate_prediction(q_def.model_copy(update={"overnight_macro": restrictive_macro}), raw, m_def, d_def)

    tech_drop = p_tech_norm.predicted_return_pct - p_tech_hi.predicted_return_pct
    def_drop = p_def_norm.predicted_return_pct - p_def_hi.predicted_return_pct
    assert tech_drop > 1.2
    assert tech_drop > def_drop + 0.35
    assert "限制性高利率區間" in p_tech_hi.trend_signal
    assert p_tech_hi.short_term is not None and p_tech_norm.short_term is not None
    assert p_tech_hi.short_term.predicted_return_pct < p_tech_norm.short_term.predicted_return_pct

    # Smoothness across 4.65 -> 5.05 (no cliff jumps)
    preds = [
        generate_prediction(
            q_tech.model_copy(update={"overnight_macro": normal_macro.model_copy(update={"us_10y_yield": y})}),
            raw,
            m_tech,
            d_tech,
        ).predicted_return_pct
        for y in (4.65, 4.75, 4.85, 4.95, 5.05)
    ]
    assert all(math.isfinite(v) for v in preds)
    assert max(abs(preds[i] - preds[i - 1]) for i in range(1, len(preds))) < 0.85


@pytest.mark.asyncio
async def test_cbc_decay_parity_and_us_intraday_macro_ttl(monkeypatch):
    """CBC rate impulse decays linearly over 45 days in live OvernightMacroCache, and US regular hours shorten TTL."""
    from datetime import datetime, timezone
    from app.config import compute_decayed_cbc_change_bp
    from app.providers.market_data import OvernightMacroCache, _is_us_regular_session

    assert compute_decayed_cbc_change_bp("2026-12-17", 12.5, as_of="2026-12-17") == 12.5
    assert compute_decayed_cbc_change_bp("2026-12-17", 12.5, as_of="2026-12-22") == 11.11
    assert compute_decayed_cbc_change_bp("2026-12-17", 12.5, as_of="2027-01-31") == 0.0
    assert compute_decayed_cbc_change_bp("2026-12-17", 12.5, as_of="2026-12-10") == 0.0
    assert compute_decayed_cbc_change_bp("bad-date", 12.5, as_of="2026-12-22") == 0.0
    assert compute_decayed_cbc_change_bp("2026-12-17", float("nan"), as_of="2026-12-22") == 0.0
    assert compute_decayed_cbc_change_bp("2026-12-17", True, as_of="2026-12-22") == 0.0  # type: ignore[arg-type]

    # Live OvernightMacroCache applies the same decay using tw_last_trade_date
    cache = OvernightMacroCache(ttl_seconds=1800, intraday_ttl_seconds=300)
    cache._data = {"trade_date": "2026-12-22", "sp500_change_pct": 0.5}
    cache._ts = 1e12
    snap_fresh = await cache.get_snapshot("2026-12-17")
    snap_stale = await cache.get_snapshot("2027-03-01")
    assert snap_fresh is not None and snap_fresh.cbc_rate_change_bp == 12.5
    assert snap_stale is not None and snap_stale.cbc_rate_change_bp == 0.0

    # US regular session detection (EST winter, EDT summer, after-hours, weekend)
    assert _is_us_regular_session(datetime(2026, 12, 22, 15, 0, tzinfo=timezone.utc)) is True  # Tue 10:00 EST
    assert _is_us_regular_session(datetime(2026, 7, 15, 14, 0, tzinfo=timezone.utc)) is True  # Wed 10:00 EDT
    assert _is_us_regular_session(datetime(2026, 12, 22, 22, 0, tzinfo=timezone.utc)) is False  # Tue 17:00 EST
    assert _is_us_regular_session(datetime(2026, 12, 19, 15, 0, tzinfo=timezone.utc)) is False  # Saturday

    # Intraday TTL (300s) triggers refresh after 400s during US regular session, but not when closed
    cache._ts = 1000.0
    monkeypatch.setattr("app.providers.market_data.time.monotonic", lambda: 1400.0)
    monkeypatch.setattr("app.providers.market_data._is_us_regular_session", lambda: True)
    assert cache._needs_refresh() is True
    monkeypatch.setattr("app.providers.market_data._is_us_regular_session", lambda: False)
    assert cache._needs_refresh() is False
