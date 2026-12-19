from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

from app.models import NewsItem, SentimentLabel

# Weighted Traditional Chinese financial lexicon (Taiwan market, earnings call & monetary policy terminology)
BULLISH_TERMS: dict[str, float] = {
    "創高": 1.6,
    "創新高": 1.8,
    "歷史新高": 2.0,
    "單月歷史新高": 2.0,
    "創單月新高": 1.9,
    "歷史次高": 1.6,
    "優於預期": 1.8,
    "超乎預期": 1.8,
    "大幅成長": 1.7,
    "營收大增": 1.7,
    "獲利大增": 1.7,
    "上調財測": 2.0,
    "上修全年": 1.9,
    "三度上修": 2.0,
    "調升目標價": 1.8,
    "上調目標價": 1.8,
    "外資買超": 1.5,
    "投信買超": 1.4,
    "法人買超": 1.5,
    "土洋同買": 1.7,
    "買進": 1.3,
    "加碼": 1.3,
    "補貨": 1.3,
    "敲進": 1.3,
    "回補": 1.2,
    "看好": 1.2,
    "樂觀": 1.2,
    "強勁": 1.3,
    "暢旺": 1.3,
    "滿載": 1.4,
    "產能滿載": 1.6,
    "遠超供給": 1.6,
    "供不應求": 1.5,
    "大幅放量": 1.7,
    "量產出貨": 1.6,
    "放量出貨": 1.6,
    "漲停": 1.8,
    "大漲": 1.5,
    "狂飆": 1.6,
    "飆漲": 1.6,
    "強彈": 1.4,
    "大反攻": 1.4,
    "反彈": 1.0,
    "走強": 1.1,
    "成長": 0.9,
    "年增": 0.8,
    "季增": 0.8,
    "月增": 0.7,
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
    "升息受惠": 1.6,
    "利差擴大": 1.6,
    "存放利差": 1.4,
    "鬆綁房市": 1.3,
    "信用管制鬆綁": 1.4,
    "上修GDP": 1.3,
    "受惠": 1.0,
    "利多": 1.5,
    "亮眼": 1.2,
    "回溫": 1.0,
    "看漲": 1.3,
    "目標價上看": 1.7,
    "目標價調升": 1.8,
    "維持買進": 1.4,
    "重申買進": 1.5,
    "外資回補": 1.5,
    "外資回頭": 1.4,
    "連買": 1.3,
    "現金流穩健": 1.3,
    "自由現金流": 1.0,
    "剛性需求": 1.3,
    "先進封裝": 1.2,
    "CoWoS": 1.2,
    "ASIC": 1.1,
    "AI機櫃": 1.3,
    "年底作帳": 1.1,
    "集團作帳": 1.1,
    "房市鬆綁": 1.3,
    "取消第二戶": 1.2,
    "營收創高": 1.8,
    "單季新高": 1.8,
    "超越財測": 1.9,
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
    "倒貨": 1.4,
    "連砍": 1.5,
    "挨砍": 1.4,
    "提款": 1.2,
    "重挫": 1.8,
    "暴跌": 2.0,
    "大跌": 1.6,
    "跌停": 1.9,
    "走弱": 1.1,
    "疲軟": 1.3,
    "衰退": 1.5,
    "下滑": 1.2,
    "淡季下滑": 1.4,
    "年減": 1.0,
    "季減": 1.0,
    "月減": 0.8,
    "虧損": 1.6,
    "轉盈為虧": 2.0,
    "毛利率下滑": 1.7,
    "毛利率承壓": 1.6,
    "稀釋毛利": 1.2,
    "庫存調整": 1.3,
    "去化緩慢": 1.4,
    "砍單": 1.9,
    "掉單": 1.8,
    "鷹派升息": 1.5,
    "升息衝擊": 1.6,
    "殺估值": 1.7,
    "本益比修正": 1.5,
    "殖利率飆升": 1.4,
    "資金外流": 1.4,
    "外資匯出": 1.4,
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
    "開高走低": 1.3,
    "爆量黑K": 1.5,
    "長上影線": 1.2,
    "解套賣壓": 1.3,
    "賣壓湧現": 1.3,
    "期貨空單": 1.2,
    "淨空單": 1.1,
    "盤後重挫": 1.7,
    "資本支出疑慮": 1.5,
    "AI泡沫": 1.6,
    "現金流惡化": 1.6,
    "負債比高": 1.3,
    "殖利率逼近5%": 1.4,
    "月線反壓": 1.2,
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
    "由買轉賣": -1.3,
    "轉賣": -1.1,
    "利多不漲": -1.4,
    "盤後反跌": -1.6,
    "反向下跌": -1.5,
    "功敗垂成": -1.2,
    "高檔反轉": -1.4,
    "獲利了結": -1.1,
}

RETAIL_FORUM_SOURCES = ("股市爆料同學會", "Dcard", "PTT", "Mobile01")
AUTHORITATIVE_EXPERT_SOURCES = (
    "公開資訊觀測站",
    "MOPS",
    "鉅亨網",
    "MoneyDJ",
    "經濟日報",
    "工商時報",
    "中央社",
    "豐雲學堂",
    "永豐金",
    "財訊",
    "先探",
    "財報狗",
    "優分析",
    "UAnalyze",
    "旺得富",
    "口袋證券",
    "商周",
    "今周刊",
    "玩股網",
    "凱基投顧",
    "元大投顧",
    "富邦投顧",
    "群益投顧",
    "高盛",
    "摩根士丹利",
    "大摩",
    "小摩",
    "花旗",
    "瑞銀",
    "野村",
    "FactSet",
)


_SORTED_NEGATION_PHRASES: tuple[tuple[str, float], ...] = tuple(
    sorted(NEGATION_PHRASES.items(), key=lambda kv: len(kv[0]), reverse=True)
)
_SORTED_BEARISH_TERMS: tuple[tuple[str, float], ...] = tuple(
    sorted(BEARISH_TERMS.items(), key=lambda kv: len(kv[0]), reverse=True)
)
_SORTED_BULLISH_TERMS: tuple[tuple[str, float], ...] = tuple(
    sorted(BULLISH_TERMS.items(), key=lambda kv: len(kv[0]), reverse=True)
)


@dataclass
class SentimentResult:
    label: SentimentLabel
    score: float  # -1.0 to +1.0
    matched_keywords: list[str]


def classify_text_sentiment(
    title: str, summary: str = "", sector: str = ""
) -> SentimentResult:
    """Classify Traditional Chinese financial news text into 利多 / 利空 / 中立 (with sector-aware rate logic)."""
    # Title carries 1.5x weight compared to body summary
    title_text = (title or "").strip()
    body_text = (summary or "").strip()

    pos_score = 0.0
    neg_score = 0.0
    matched: list[str] = []

    # First check explicit negation / compound overrides (longest-first to avoid shorter substrings masking compounds)
    masked_title = title_text
    masked_body = body_text
    for phrase, weight in _SORTED_NEGATION_PHRASES:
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

    for term, weight in _SORTED_BEARISH_TERMS:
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

    for term, weight in _SORTED_BULLISH_TERMS:
        hit = False
        if term in masked_title:
            pos_score += weight * 1.5
            masked_title = masked_title.replace(term, " ")
            hit = True
        if term in masked_body:
            pos_score += weight
            masked_body = masked_body.replace(term, " ")
            hit = True
        if hit:
            matched.append(f"利多:{term}")

    # Sector-aware Central Bank rate-hike transmission (央行升息 / 終結連10凍 / 升息半碼)
    combined_raw = f"{title_text} {body_text}"
    if any(k in combined_raw for k in ("央行升息", "升息半碼", "終結連10凍", "調升政策利率")):
        is_fin = any(k in (sector or "") for k in ("金融", "金控", "銀行"))
        is_lev = "槓桿" in (sector or "")
        if is_fin:
            pos_score += 1.5
            matched.append("利多:央行升息利差受惠")
        elif is_lev:
            neg_score += 1.2
            matched.append("利空:升息墊高槓桿融資成本")
        elif "預防性" not in combined_raw and "鬆綁" not in combined_raw:
            neg_score += 0.7
            matched.append("利空:央行升息評價收斂")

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
    if any(
        k in text
        for k in ("法說會", "法說", "季報", "財報", "財測", "毛利率", "EPS", "獲利", "單月營收", "累計營收", "重大訊息")
    ):
        return "法說會與季報"
    if any(
        k in text
        for k in (
            "外資",
            "投信",
            "分析師",
            "券商",
            "目標價",
            "評等",
            "專家",
            "觀點",
            "法人",
            "央行",
            "理監事",
            "聯準會",
            "FOMC",
            "升息",
        )
    ):
        return "專家觀點"
    return "財經新聞"


def _item_authority_weight(item: NewsItem) -> float:
    """Weight earnings calls & authoritative financial expert research above retail forum noise."""
    src = f"{item.source} {item.title}"
    if any(f in src for f in RETAIL_FORUM_SOURCES):
        return 0.35
    w = 1.0
    if item.category == "法說會與季報":
        w *= 1.30
    elif item.category == "專家觀點":
        w *= 1.18
    if any(auth in item.source for auth in AUTHORITATIVE_EXPERT_SOURCES):
        w *= 1.15
    return w


def _parse_published_ts(raw: str | None) -> float | None:
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    try:
        from datetime import datetime, timezone

        dt = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return None


def aggregate_sentiment(news_items: list[NewsItem]) -> dict[str, int | float | str]:
    """Compute authority- and recency-weighted overall sentiment score (0-100) and breakdown across news items."""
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

    # 7-day half-life time decay relative to the newest item in the batch (deterministic across backtests/tests)
    timestamps = [_parse_published_ts(n.published_at) for n in news_items]
    valid_ts = [t for t in timestamps if t is not None]
    newest_ts = max(valid_ts) if valid_ts else None

    weighted_sum = 0.0
    total_w = 0.0
    for n, ts in zip(news_items, timestamps):
        score_raw = n.sentiment_score
        if (
            not isinstance(score_raw, (int, float))
            or isinstance(score_raw, bool)
            or not math.isfinite(float(score_raw))
        ):
            continue
        w = _item_authority_weight(n)
        if newest_ts is not None:
            if ts is not None:
                age_days = max(0.0, (newest_ts - ts) / 86400.0)
                recency_w = max(0.35, 0.5 ** (age_days / 7.0))
            else:
                # Undated / malformed timestamp gets conservative weight rather than outranking fresh dated items
                recency_w = 0.50
            w *= recency_w
        weighted_sum += float(score_raw) * w
        total_w += w

    avg_polarity = (weighted_sum / total_w) if total_w > 0 else 0.0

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
