from __future__ import annotations

from app.engine.sentiment import (
    aggregate_sentiment,
    classify_news_category,
    classify_text_sentiment,
)
from app.models import NewsItem


def test_bullish_headline():
    res = classify_text_sentiment("台積電法說報喜！毛利率攀升優於預期，外資調升目標價")
    assert res.label == "利多"
    assert res.score > 0.2
    assert len(res.matched_keywords) >= 2


def test_bearish_headline():
    res = classify_text_sentiment("遭大客戶砍單且下修財測，外資賣超股價重挫")
    assert res.label == "利空"
    assert res.score < -0.2


def test_negation_overrides_positive():
    res = classify_text_sentiment("季報獲利不及預期且成長趨緩，市場擔憂利多出盡")
    assert res.label == "利空"
    assert res.score < 0


def test_neutral_and_empty_text():
    res_empty = classify_text_sentiment("", "")
    assert res_empty.label == "中立"
    assert res_empty.score == 0.0

    res_plain = classify_text_sentiment("公司將於下週四召開股東常會")
    assert res_plain.label == "中立"


def test_news_category_classification():
    assert classify_news_category("台積電法說會釋出最新毛利率財測") == "法說會與季報"
    assert classify_news_category("外資最新報告調升聯發科目標價") == "專家觀點"
    assert classify_news_category("台股今日成交量溫和放大") == "財經新聞"


def test_aggregate_sentiment_empty_and_mixed():
    empty_agg = aggregate_sentiment([])
    assert empty_agg["total"] == 0
    assert empty_agg["score_0_100"] == 50.0
    assert empty_agg["overall_label"] == "中立"

    items = [
        NewsItem(
            id="1",
            symbol="2330",
            title="創歷史新高優於預期",
            source="鉅亨網",
            url="https://example.com/1",
            published_at="2026-12-06T01:00:00+00:00",
            sentiment="利多",
            sentiment_score=0.75,
        ),
        NewsItem(
            id="2",
            symbol="2330",
            title="AI需求強勁外資買超",
            source="經濟日報",
            url="https://example.com/2",
            published_at="2026-12-06T02:00:00+00:00",
            sentiment="利多",
            sentiment_score=0.65,
        ),
    ]
    agg = aggregate_sentiment(items)
    assert agg["bullish_count"] == 2
    assert agg["bearish_count"] == 0
    assert agg["overall_label"] == "利多"
    assert float(agg["score_0_100"]) > 75.0
