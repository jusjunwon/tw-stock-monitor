from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from app.models import NewsItem, SentimentLabel

# Weighted Traditional Chinese financial lexicon (Taiwan market terminology)
BULLISH_TERMS: dict[str, float] = {
    "創高": 1.6,
    "創新高": 1.8,
    "歷史新高": 2.0,
    "優於預期": 1.8,
    "超乎預期": 1.8,
    "大幅成長": 1.7,
    "營收大增": 1.7,
    "獲利大增": 1.7,
    "上調財測": 2.0,
    "調升目標價": 1.8,
    "上調目標價": 1.8,
    "外資買超": 1.5,
    "投信買超": 1.4,
    "法人買超": 1.5,
    "買進": 1.3,
    "加碼": 1.3,
    "看好": 1.2,
    "樂觀": 1.2,
    "強勁": 1.3,
    "暢旺": 1.3,
    "滿載": 1.4,
    "供不應求": 1.5,
    "漲停": 1.8,
    "大漲": 1.5,
    "飆漲": 1.6,
    "反彈": 1.0,
    "走強": 1.1,
    "成長": 0.9,
    "年增": 0.8,
    "季增": 0.8,
    "突破": 1.1,
    "擴產": 1.0,
    "AI需求": 1.3,
    "AI商機": 1.3,
    "法說報喜": 1.8,
    "毛利率攀升": 1.7,
    "毛利率走揚": 1.5,
    "毛利率優於": 1.7,
    "配息新高": 1.4,
    "高殖利率": 1.1,
    "訂單滿手": 1.6,
    "轉虧為盈": 1.8,
    "受惠": 1.0,
    "利多": 1.5,
    "亮眼": 1.2,
    "回溫": 1.0,
    "看漲": 1.3,
}

BEARISH_TERMS: dict[str, float] = {
    "不如預期": 1.9,
    "低於預期": 1.8,
    "未達預期": 1.8,
    "下修財測": 2.0,
    "下調財測": 2.0,
    "調降目標價": 1.8,
    "下修目標價": 1.8,
    "外資賣超": 1.5,
    "投信賣超": 1.4,
    "法人賣超": 1.5,
    "提款": 1.2,
    "重挫": 1.8,
    "暴跌": 2.0,
    "大跌": 1.6,
    "跌停": 1.9,
    "走弱": 1.1,
    "疲軟": 1.3,
    "衰退": 1.5,
    "下滑": 1.2,
    "年減": 1.0,
    "季減": 1.0,
    "虧損": 1.6,
    "轉盈為虧": 2.0,
    "毛利率下滑": 1.7,
    "毛利率承壓": 1.6,
    "庫存調整": 1.3,
    "去化緩慢": 1.4,
    "砍單": 1.9,
    "掉單": 1.8,
    "地緣政治風險": 1.3,
    "關稅衝擊": 1.6,
    "關稅風險": 1.4,
    "管制": 1.1,
    "制裁": 1.5,
    "利空": 1.6,
    "保守": 1.1,
    "警訊": 1.4,
    "承壓": 1.2,
    "破底": 1.7,
    "新低": 1.5,
    "看空": 1.5,
    "減碼": 1.3,
    "賣出": 1.4,
    "降評": 1.8,
    "匯損": 1.3,
    "停工": 1.7,
    "成本上升": 1.2,
}

# Phrases that override/negate positive terms if present
NEGATION_PHRASES: dict[str, float] = {
    "不及預期": -1.8,
    "未如預期": -1.7,
    "成長趨緩": -1.3,
    "成長放緩": -1.3,
    "需求疲弱": -1.5,
    "需求放緩": -1.4,
    "利多出盡": -1.4,
    "漲多拉回": -0.9,
    "外資轉賣": -1.4,
}


@dataclass
class SentimentResult:
    label: SentimentLabel
    score: float  # -1.0 to +1.0
    matched_keywords: list[str]


def classify_text_sentiment(title: str, summary: str = "") -> SentimentResult:
    """Classify Traditional Chinese financial news text into 利多 / 利空 / 中立."""
    # Title carries 1.5x weight compared to body summary
    title_text = (title or "").strip()
    body_text = (summary or "").strip()

    pos_score = 0.0
    neg_score = 0.0
    matched: list[str] = []

    # First check explicit negation / compound overrides
    masked_title = title_text
    masked_body = body_text
    for phrase, weight in NEGATION_PHRASES.items():
        hit = False
        if phrase in masked_title:
            neg_score += abs(weight) * 1.5
            masked_title = masked_title.replace(phrase, " ")
            hit = True
        if phrase in masked_body:
            neg_score += abs(weight)
            masked_body = masked_body.replace(phrase, " ")
            hit = True
        if hit:
            matched.append(f"利空:{phrase}")

    for term, weight in BEARISH_TERMS.items():
        hit = False
        if term in masked_title:
            neg_score += weight * 1.5
            masked_title = masked_title.replace(term, " ")
            hit = True
        if term in masked_body:
            neg_score += weight
            masked_body = masked_body.replace(term, " ")
            hit = True
        if hit:
            matched.append(f"利空:{term}")

    for term, weight in BULLISH_TERMS.items():
        hit = False
        if term in masked_title:
            pos_score += weight * 1.5
            hit = True
        if term in masked_body:
            pos_score += weight
            hit = True
        if hit:
            matched.append(f"利多:{term}")

    total = pos_score + neg_score
    if total == 0:
        return SentimentResult(label="中立", score=0.0, matched_keywords=[])

    raw = (pos_score - neg_score) / (total + 1.5)
    score = round(max(-1.0, min(1.0, raw)), 3)

    if score >= 0.12:
        label: SentimentLabel = "利多"
    elif score <= -0.12:
        label = "利空"
    else:
        label = "中立"

    return SentimentResult(label=label, score=score, matched_keywords=matched[:6])


def classify_news_category(
    title: str, summary: str = ""
) -> Literal["財經新聞", "法說會與季報", "專家觀點"]:
    text = f"{title} {summary}"
    if any(k in text for k in ("法說會", "法說", "季報", "財報", "財測", "毛利率", "EPS", "獲利")):
        return "法說會與季報"
    if any(k in text for k in ("外資", "投信", "分析師", "券商", "目標價", "評等", "專家", "觀點", "法人")):
        return "專家觀點"
    return "財經新聞"


def aggregate_sentiment(news_items: list[NewsItem]) -> dict[str, int | float | str]:
    """Compute overall sentiment score (0-100) and breakdown across news items."""
    if not news_items:
        return {
            "total": 0,
            "bullish_count": 0,
            "bearish_count": 0,
            "neutral_count": 0,
            "average_polarity": 0.0,
            "score_0_100": 50.0,
            "overall_label": "中立",
        }

    bullish = sum(1 for n in news_items if n.sentiment == "利多")
    bearish = sum(1 for n in news_items if n.sentiment == "利空")
    neutral = sum(1 for n in news_items if n.sentiment == "中立")
    avg_polarity = sum(n.sentiment_score for n in news_items) / len(news_items)

    # Map polarity [-1, +1] -> [0, 100] with gentle scaling so extreme headlines reach ~85-95 / ~10-20
    score_100 = round(max(0.0, min(100.0, 50.0 + avg_polarity * 65.0)), 1)

    if score_100 >= 58.0:
        overall: SentimentLabel = "利多"
    elif score_100 <= 42.0:
        overall = "利空"
    else:
        overall = "中立"

    return {
        "total": len(news_items),
        "bullish_count": bullish,
        "bearish_count": bearish,
        "neutral_count": neutral,
        "average_polarity": round(avg_polarity, 3),
        "score_0_100": score_100,
        "overall_label": overall,
    }
