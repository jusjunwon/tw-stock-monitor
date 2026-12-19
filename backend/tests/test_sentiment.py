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


def test_sector_aware_central_bank_rate_hike_and_authority_weighting():
    from app.providers.news_provider import _is_relevant_to_symbol

    headline = "台灣央行終結連10凍宣布升息半碼，重貼現率調升至2.125%"
    res_fin = classify_text_sentiment(headline, sector="金融保險")
    res_lev = classify_text_sentiment(headline, sector="槓桿型 ETF (2X)")
    assert res_fin.label == "利多"
    assert res_fin.score > 0.2
    assert res_lev.label == "利空"
    assert res_lev.score < -0.2

    # Authority weighting: bullish official earnings call outweighs bearish retail forum post
    mixed_items = [
        NewsItem(
            id="mops-1",
            symbol="2454",
            title="聯發科11月單月營收創單月歷史新高，AI加速器大幅放量",
            source="公開資訊觀測站 MOPS",
            url="https://mops.twse.com.tw/",
            published_at="2026-12-17T08:00:00+00:00",
            category="法說會與季報",
            sentiment="利多",
            sentiment_score=0.70,
        ),
        NewsItem(
            id="forum-1",
            symbol="2454",
            title="散戶看空減碼賣出",
            source="股市爆料同學會 (CMoney)",
            url="https://example.com/forum",
            published_at="2026-12-17T08:05:00+00:00",
            category="財經新聞",
            sentiment="利空",
            sentiment_score=-0.70,
        ),
    ]
    agg = aggregate_sentiment(mixed_items)
    # Equal raw magnitudes (+0.70 vs -0.70), but MOPS earnings filing carries ~4.3x the weight of retail forum
    assert float(agg["average_polarity"]) > 0.35
    assert float(agg["score_0_100"]) > 70.0
    assert agg["overall_label"] == "利多"

    # Cross-stock false-positive filter rejects unrelated airline article for 1216 統一
    assert (
        _is_relevant_to_symbol(
            "1216",
            "統一",
            False,
            "11月營收衝233億元！「航空大廠」貨運營收年增45%",
            "華航與長榮航受惠年底貨運旺季",
        )
        is False
    )
    assert (
        _is_relevant_to_symbol(
            "1216",
            "統一",
            False,
            "統一超商與食品本業穩健成長",
            "",
        )
        is True
    )
    assert (
        _is_relevant_to_symbol(
            "2881",
            "富邦金",
            False,
            "央行升息半碼終結連10凍",
            "",
            is_macro_item=True,
        )
        is True
    )


def test_sell_the_news_and_recency_time_decay_weighting():
    """Sell-the-news headlines (e.g. beat + after-hours plunge) must not score bullish, and fresh news outweighs stale 20-day news."""
    sell_news = classify_text_sentiment(
        "美光財報優於預期卻利多出盡，盤後反跌逾5%引發記憶體股開高走低爆量黑K"
    )
    assert sell_news.label == "利空"
    assert sell_news.score < -0.15

    # Recency decay: fresh bullish earnings call vs 21-day-old bearish headline of equal raw magnitude
    items = [
        NewsItem(
            id="fresh-1",
            symbol="2330",
            title="台積電高盛目標價調升至3500元，維持買進",
            source="經濟日報",
            url="https://example.com/fresh",
            published_at="2026-12-18T12:00:00+00:00",
            category="專家觀點",
            sentiment="利多",
            sentiment_score=0.70,
        ),
        NewsItem(
            id="stale-1",
            symbol="2330",
            title="舊聞：外資減碼賣超",
            source="經濟日報",
            url="https://example.com/stale",
            published_at="2026-11-27T12:00:00+00:00",
            category="專家觀點",
            sentiment="利空",
            sentiment_score=-0.70,
        ),
    ]
    agg = aggregate_sentiment(items)
    assert float(agg["average_polarity"]) > 0.25
    assert agg["overall_label"] == "利多"


def test_lexicon_longest_first_no_masking_or_double_counting_and_malformed_ts_safety():
    """Compound bearish/bullish terms must match longest-first without masking or double-counting; malformed timestamps & NaN scores must not distort aggregation."""
    import math

    # Compound bearish term '毛利率下滑' (1.7) must not be masked by shorter '下滑' (1.2)
    gm_drop = classify_text_sentiment("台積電毛利率下滑")
    assert "利空:毛利率下滑" in gm_drop.matched_keywords
    assert "利空:下滑" not in gm_drop.matched_keywords
    assert gm_drop.score < -0.60  # (1.7*1.5) / (1.7*1.5 + 1.5) = -0.630

    # Compound bullish terms must not double-count shorter substrings ('單月歷史新高', '營收創高', '重申買進')
    bull = classify_text_sentiment("高盛重申買進，台積電營收創高單月歷史新高")
    assert bull.matched_keywords == ["利多:單月歷史新高", "利多:重申買進", "利多:營收創高"]

    # Undated/malformed timestamp must not outrank valid 3-day-old article, and NaN score must not poison average_polarity
    mixed = [
        NewsItem(
            id="dated-3d",
            symbol="2330",
            title="最新法說利多",
            source="鉅亨網",
            url="https://example.com/1",
            published_at=" 2026-12-15T10:00:00Z ",  # leading/trailing whitespace must still parse
            category="法說會與季報",
            sentiment="利多",
            sentiment_score=0.70,
        ),
        NewsItem(
            id="undated",
            symbol="2330",
            title="無日期利空",
            source="鉅亨網",
            url="https://example.com/2",
            published_at="not-a-valid-date",
            category="法說會與季報",
            sentiment="利空",
            sentiment_score=-0.70,
        ),
        NewsItem.model_construct(
            id="nan-item",
            symbol="2330",
            title="異常NaN",
            source="鉅亨網",
            url="https://example.com/3",
            published_at="2026-12-18T10:00:00+00:00",
            category="財經新聞",
            sentiment="中立",
            sentiment_score=float("nan"),
        ),
    ]
    agg = aggregate_sentiment(mixed)
    assert math.isfinite(float(agg["average_polarity"]))
    assert float(agg["average_polarity"]) > 0.0
    assert float(agg["score_0_100"]) > 50.0
