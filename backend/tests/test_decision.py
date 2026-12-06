from __future__ import annotations

import pytest

from app.engine.analyzer import analyze_financial_metrics
from app.engine.decision import generate_decision, map_score_to_action
from app.models import NewsItem, QuoteSnapshot, RawFinancialMetrics


@pytest.mark.parametrize(
    "score,expected",
    [
        (90.0, "強力買進"),
        (75.0, "強力買進"),
        (74.9, "分批建倉"),
        (60.0, "分批建倉"),
        (59.9, "觀望"),
        (45.0, "觀望"),
        (44.9, "減碼"),
        (32.0, "減碼"),
        (31.9, "清倉"),
        (0.0, "清倉"),
    ],
)
def test_score_to_action_boundaries(score: float, expected: str):
    assert map_score_to_action(score) == expected


def test_decision_weights_and_three_evidences():
    quote = QuoteSnapshot(
        symbol="2330",
        name="台積電",
        sector="半導體晶圓代工",
        is_etf=False,
        price=1080.0,
    )
    raw = RawFinancialMetrics(
        eps=46.0,
        gross_margin=58.0,
        pe_ratio=18.5,
        revenue_yoy=35.0,
        revenue_qoq=13.0,
    )
    metrics = analyze_financial_metrics(quote, raw)
    news = [
        NewsItem(
            id="n1",
            symbol="2330",
            title="台積電法說報喜，毛利率創高且上調財測",
            source="鉅亨網",
            url="https://example.com/n1",
            published_at="2026-12-06T03:00:00+00:00",
            sentiment="利多",
            sentiment_score=0.8,
        )
    ]
    sentiment_summary = {
        "total": 1,
        "bullish_count": 1,
        "bearish_count": 0,
        "neutral_count": 0,
        "average_polarity": 0.8,
        "score_0_100": 88.0,
        "overall_label": "利多",
    }

    dec = generate_decision(quote, metrics, news, sentiment_summary)
    assert dec.fundamental_weight == 0.60
    assert dec.sentiment_weight == 0.40
    expected_composite = round(dec.fundamental_score * 0.60 + dec.sentiment_score * 0.40, 1)
    assert dec.composite_score == expected_composite
    assert dec.action == "強力買進"
    assert len(dec.evidences) == 3
    assert [e.rank for e in dec.evidences] == [1, 2, 3]


def test_decision_bearish_triggers_sell_or_clear():
    quote = QuoteSnapshot(
        symbol="3008",
        name="大立光",
        sector="光學鏡頭",
        is_etf=False,
        price=2100.0,
    )
    raw = RawFinancialMetrics(
        eps=-1.0,
        gross_margin=32.0,
        pe_ratio=48.0,
        revenue_yoy=-30.0,
        revenue_qoq=-25.0,
    )
    metrics = analyze_financial_metrics(quote, raw)
    sentiment_summary = {
        "total": 3,
        "bullish_count": 0,
        "bearish_count": 3,
        "neutral_count": 0,
        "average_polarity": -0.7,
        "score_0_100": 15.0,
        "overall_label": "利空",
    }
    dec = generate_decision(quote, metrics, [], sentiment_summary)
    assert dec.action == "清倉"
    assert len(dec.evidences) == 3
