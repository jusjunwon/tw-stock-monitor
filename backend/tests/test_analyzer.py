from __future__ import annotations

from app.engine.analyzer import analyze_financial_metrics
from app.models import QuoteSnapshot, RawFinancialMetrics


def _sample_quote(symbol: str = "2330", name: str = "台積電", is_etf: bool = False) -> QuoteSnapshot:
    return QuoteSnapshot(
        symbol=symbol,
        name=name,
        sector="ETF" if is_etf else "半導體晶圓代工",
        is_etf=is_etf,
        price=1050.0,
        previous_close=1030.0,
        change=20.0,
        change_percent=1.94,
    )


def test_strict_three_part_rule_for_equity():
    quote = _sample_quote("2330", "台積電", is_etf=False)
    raw = RawFinancialMetrics(
        eps=45.2,
        gross_margin=57.8,
        pe_ratio=22.4,
        revenue_yoy=34.5,
        revenue_qoq=12.1,
    )
    results = analyze_financial_metrics(quote, raw)
    assert len(results) == 5
    keys = {m.key for m in results}
    assert keys == {"eps", "gross_margin", "pe_ratio", "revenue_yoy", "revenue_qoq"}

    for m in results:
        assert m.market_reference.strip(), f"{m.key} missing 市場參考值"
        assert m.high_low_meaning.strip(), f"{m.key} missing 過高或過低意義"
        assert "過高" in m.high_low_meaning and "過低" in m.high_low_meaning
        assert m.price_impact.strip(), f"{m.key} missing 對當前股價的潛在影響"
        assert 0.0 <= m.score <= 100.0


def test_negative_eps_and_high_pe_penalized():
    quote = _sample_quote("2454", "聯發科", is_etf=False)
    raw = RawFinancialMetrics(
        eps=-2.5,
        gross_margin=30.0,
        pe_ratio=45.0,
        revenue_yoy=-18.0,
        revenue_qoq=-12.0,
    )
    by_key = {m.key: m for m in analyze_financial_metrics(quote, raw)}
    assert by_key["eps"].status == "偏低"
    assert by_key["eps"].score < 30.0
    assert by_key["pe_ratio"].status == "偏高"
    assert by_key["pe_ratio"].score < 40.0
    assert by_key["gross_margin"].status == "偏低"
    assert by_key["revenue_yoy"].status == "偏低"
    assert by_key["revenue_qoq"].status == "偏低"


def test_etf_metrics_handled_gracefully():
    quote = _sample_quote("00631L", "元大台灣50正2", is_etf=True)
    raw = RawFinancialMetrics(
        eps=None,
        gross_margin=None,
        pe_ratio=None,
        revenue_yoy=42.0,
        revenue_qoq=11.5,
        yoy_label="近一年報酬率 (YoY)",
        qoq_label="近一季報酬率 (QoQ)",
    )
    results = analyze_financial_metrics(quote, raw)
    by_key = {m.key: m for m in results}
    assert by_key["eps"].status == "不適用"
    assert by_key["gross_margin"].status == "不適用"
    assert by_key["pe_ratio"].status == "資料缺漏"
    assert by_key["revenue_yoy"].status == "偏高"
    assert by_key["revenue_yoy"].score > 80.0
    for m in results:
        assert m.market_reference and m.high_low_meaning and m.price_impact


def test_all_missing_metrics_do_not_crash():
    quote = _sample_quote("9999", "測試股", is_etf=False)
    raw = RawFinancialMetrics()
    results = analyze_financial_metrics(quote, raw)
    assert len(results) == 5
    for m in results:
        assert m.status == "資料缺漏"
        assert m.score == 50.0
        assert m.market_reference and m.high_low_meaning and m.price_impact
