from __future__ import annotations

from app.config import FUNDAMENTAL_WEIGHT, SENTIMENT_WEIGHT
from app.models import (
    DecisionAction,
    DecisionOutput,
    EvidenceItem,
    MetricAnalysis,
    NewsItem,
    QuickTradeAdvice,
    QuoteSnapshot,
)

EQUITY_METRIC_WEIGHTS: dict[str, float] = {
    "eps": 0.22,
    "gross_margin": 0.24,
    "pe_ratio": 0.20,
    "revenue_yoy": 0.20,
    "revenue_qoq": 0.14,
}

ETF_METRIC_WEIGHTS: dict[str, float] = {
    "pe_ratio": 0.35,
    "revenue_yoy": 0.40,
    "revenue_qoq": 0.25,
}


def map_score_to_action(composite_score: float) -> DecisionAction:
    if composite_score >= 75.0:
        return "強力買進"
    if composite_score >= 60.0:
        return "分批建倉"
    if composite_score >= 45.0:
        return "觀望"
    if composite_score >= 32.0:
        return "減碼"
    return "清倉"


def compute_fundamental_score(
    metrics: list[MetricAnalysis], is_etf: bool
) -> float:
    weights = ETF_METRIC_WEIGHTS if is_etf else EQUITY_METRIC_WEIGHTS
    weighted_sum = 0.0
    total_weight = 0.0

    for m in metrics:
        w = weights.get(m.key, 0.0)
        if w <= 0:
            continue
        if m.status in ("不適用", "資料缺漏"):
            continue
        weighted_sum += m.score * w
        total_weight += w

    if total_weight <= 0:
        return 50.0
    return round(weighted_sum / total_weight, 1)


def _impact_from_score(score: float) -> str:
    if score >= 58.0:
        return "正向"
    if score <= 42.0:
        return "負向"
    return "中性"


def generate_decision(
    quote: QuoteSnapshot,
    metrics: list[MetricAnalysis],
    news: list[NewsItem],
    sentiment_summary: dict[str, int | float | str],
) -> DecisionOutput:
    """
    Step 4 (決策輸出):
    Weighted objective decision: 60% Fundamental + 40% News Sentiment.
    Always produces one of the 5 actions and exactly 3 core evidences.
    """
    fundamental_score = compute_fundamental_score(metrics, quote.is_etf)
    sentiment_score = round(float(sentiment_summary.get("score_0_100", 50.0)), 1)
    composite_score = round(
        fundamental_score * FUNDAMENTAL_WEIGHT + sentiment_score * SENTIMENT_WEIGHT, 1
    )
    action = map_score_to_action(composite_score)

    by_key = {m.key: m for m in metrics}

    # Evidence 1: Primary Fundamental Driver (strongest signal among available metrics)
    available = [m for m in metrics if m.status not in ("不適用", "資料缺漏")]
    if available:
        primary_metric = max(available, key=lambda m: abs(m.score - 50.0))
    else:
        primary_metric = metrics[0]

    val_str = (
        f"{primary_metric.value:.2f}{primary_metric.unit}"
        if primary_metric.value is not None
        else "暫無資料"
    )
    ref_str = (
        f"{primary_metric.reference_value:.1f}{primary_metric.unit}"
        if primary_metric.reference_value is not None
        else "無固定參考值"
    )
    ev1 = EvidenceItem(
        rank=1,
        category="基本面",
        title=f"{primary_metric.label} 表現為 {val_str}（參考值 {ref_str}）",
        detail=primary_metric.price_impact,
        impact=_impact_from_score(primary_metric.score),  # type: ignore[arg-type]
    )

    # Evidence 2: Valuation / Momentum Driver (distinct from Evidence 1)
    preferred_keys = ["pe_ratio", "revenue_yoy", "gross_margin", "revenue_qoq", "eps"]
    secondary_metric = next(
        (
            by_key[k]
            for k in preferred_keys
            if k in by_key
            and k != primary_metric.key
            and by_key[k].status not in ("不適用", "資料缺漏")
        ),
        None,
    )
    if secondary_metric is None:
        secondary_metric = next(
            (m for m in metrics if m.key != primary_metric.key), primary_metric
        )

    sec_val = (
        f"{secondary_metric.value:.2f}{secondary_metric.unit}"
        if secondary_metric.value is not None
        else "暫無資料"
    )
    ev2 = EvidenceItem(
        rank=2,
        category="估值與動能",
        title=f"{secondary_metric.label}：{sec_val}（狀態：{secondary_metric.status}）",
        detail=secondary_metric.price_impact,
        impact=_impact_from_score(secondary_metric.score),  # type: ignore[arg-type]
    )

    # Evidence 3: Past-24h News Sentiment Driver
    total_news = int(sentiment_summary.get("total", 0))
    bull = int(sentiment_summary.get("bullish_count", 0))
    bear = int(sentiment_summary.get("bearish_count", 0))
    neut = int(sentiment_summary.get("neutral_count", 0))
    overall_sent = str(sentiment_summary.get("overall_label", "中立"))

    if news:
        lead_news = max(news, key=lambda n: abs(n.sentiment_score))
        ev3_detail = (
            f"過去 24 小時與近期共追蹤 {total_news} 則財經與法說動態"
            f"（利多 {bull} 則、利空 {bear} 則、中立 {neut} 則），情緒綜合得分 {sentiment_score:.1f}/100。"
            f"關鍵焦點：「{lead_news.title}」（{lead_news.source}，判定為{lead_news.sentiment}）。"
        )
    else:
        ev3_detail = (
            f"過去 24 小時未偵測到重大異常新聞事件，新聞情緒面維持中立基準 {sentiment_score:.1f}/100，"
            "建議以財報基本面與量價結構為主要依據。"
        )

    ev3 = EvidenceItem(
        rank=3,
        category="情緒面",
        title=f"新聞情緒面判定為「{overall_sent}」（得分 {sentiment_score:.1f}/100）",
        detail=ev3_detail,
        impact=_impact_from_score(sentiment_score),  # type: ignore[arg-type]
    )

    summary = (
        f"針對 {quote.symbol} {quote.name}，系統依量化模型加權計算："
        f"財報基本面 {fundamental_score:.1f} 分（權重 60%）＋ 新聞情緒面 {sentiment_score:.1f} 分（權重 40%），"
        f"綜合評分 {composite_score:.1f}/100，客觀輸出建議為「{action}」。"
    )

    return DecisionOutput(
        action=action,
        fundamental_score=fundamental_score,
        sentiment_score=sentiment_score,
        fundamental_weight=FUNDAMENTAL_WEIGHT,
        sentiment_weight=SENTIMENT_WEIGHT,
        composite_score=composite_score,
        summary=summary,
        evidences=[ev1, ev2, ev3],
    )


def build_quick_trade_advice(
    action: DecisionAction,
    predicted_return_pct: float,
    confidence: float,
    price: float | None,
    predicted_price: float | None,
    predicted_low: float | None,
    predicted_high: float | None,
) -> QuickTradeAdvice:
    """Build a concise position-sizing & long/short quick recommendation."""
    p = price if (price is not None and price > 0) else None

    def _long_sl(default_ratio: float) -> float | None:
        if p is None:
            return None
        raw = predicted_low if (predicted_low is not None and 0 < predicted_low < p) else p * default_ratio
        bounded = min(p * 0.96, max(p * 0.90, raw))
        return round(bounded, 1)

    def _short_sl(default_ratio: float) -> float | None:
        if p is None:
            return None
        raw = predicted_high if (predicted_high is not None and predicted_high > p) else p * default_ratio
        bounded = max(p * 1.04, min(p * 1.09, raw))
        return round(bounded, 1)

    if action == "強力買進" and predicted_return_pct >= 3.0:
        stance = "積極做多"
        direction_type = "long"
        alloc = "建議進場 15%~20% 倉位" if confidence >= 75.0 else "建議進場 12%~15% 倉位"
        sl = _long_sl(0.93)
        tp = round(predicted_price, 1) if predicted_price is not None else (round(p * 1.10, 1) if p else None)
    elif action == "分批建倉" or (action == "強力買進" and predicted_return_pct > 0.0):
        stance = "分批做多"
        direction_type = "long"
        alloc = (
            "建議進場 10%~15%（分2~3批）"
            if (predicted_return_pct >= 7.0 and confidence >= 70.0)
            else "建議進場 8%~12%（分2~3批）"
        )
        sl = _long_sl(0.93)
        tp = round(predicted_price, 1) if predicted_price is not None else (round(p * 1.08, 1) if p else None)
    elif action == "清倉" or (action == "減碼" and predicted_return_pct <= -6.0):
        stance = "偏空做空"
        direction_type = "short"
        alloc = "出清多單｜輕倉做空 5%~10%"
        sl = _short_sl(1.06)
        tp = (
            round(predicted_price, 1)
            if (predicted_price is not None and (p is None or predicted_price < p))
            else (round(p * 0.92, 1) if p else None)
        )
    elif action == "減碼" or predicted_return_pct <= -2.0:
        stance = "減碼／輕空"
        direction_type = "short"
        alloc = "減碼 30%~50%｜或做空 3%~5%"
        sl = _short_sl(1.05)
        tp = (
            round(predicted_price, 1)
            if (predicted_price is not None and (p is None or predicted_price < p))
            else (round(p * 0.95, 1) if p else None)
        )
    elif predicted_return_pct >= 2.0:
        stance = "小額試單"
        direction_type = "long"
        alloc = "建議進場 3%~5% 試單"
        sl = _long_sl(0.94)
        tp = round(predicted_price, 1) if predicted_price is not None else None
    else:
        stance = "觀望為主"
        direction_type = "neutral"
        alloc = "建議倉位 0%~3%（靜待突破）"
        sl = _long_sl(0.95)
        tp = round(predicted_price, 1) if predicted_price is not None else None

    levels: list[str] = []
    if sl is not None:
        levels.append(f"停損 {sl:g}")
    if tp is not None:
        levels.append(f"目標 {tp:g}")
    level_suffix = f"（{' / '.join(levels)}）" if levels else ""

    return QuickTradeAdvice(
        stance=stance,  # type: ignore[arg-type]
        direction_type=direction_type,  # type: ignore[arg-type]
        allocation_label=alloc,
        stop_loss_price=sl,
        take_profit_price=tp,
        summary_text=f"{stance}｜{alloc}{level_suffix}",
    )
