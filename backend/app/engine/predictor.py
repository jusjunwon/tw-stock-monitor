from __future__ import annotations

import math

from app.config import get_benchmarks_for_symbol
from app.models import (
    DecisionOutput,
    HorizonForecast,
    MetricAnalysis,
    PredictionDirection,
    PredictionFactor,
    QuoteSnapshot,
    RawFinancialMetrics,
    StockPrediction,
)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _signal_from_contrib(contrib: float) -> str:
    if contrib >= 0.4:
        return "正向"
    if contrib <= -0.4:
        return "負向"
    return "中性"


def _direction_from_return(
    ret_pct: float,
    bull_thresh: float = 5.0,
    mild_bull_thresh: float = 1.5,
) -> PredictionDirection:
    if ret_pct >= bull_thresh:
        return "看多"
    if ret_pct >= mild_bull_thresh:
        return "偏多震盪"
    if ret_pct > -mild_bull_thresh:
        return "中性盤整"
    if ret_pct > -bull_thresh:
        return "偏空修正"
    return "看空"


def _compute_price_band(
    price: float | None,
    ret_pct: float,
    vol_pct: float | None,
    days: int,
    default_sigma: float,
    min_band: float,
    max_band: float,
) -> tuple[float | None, float | None, float | None]:
    if price is None:
        return None, None, None
    target = round(price * (1.0 + ret_pct / 100.0), 2)
    sigma = (
        (vol_pct / 100.0) * math.sqrt(days / 252.0)
        if (vol_pct is not None and vol_pct > 0)
        else default_sigma
    )
    half_band = _clamp(sigma * 0.75, min_band, max_band)
    low = round(max(0.01, target * (1.0 - half_band)), 2)
    high = round(target * (1.0 + half_band), 2)
    return target, low, high


def _extract_fallback_technicals(
    quote: QuoteSnapshot,
) -> tuple[float | None, float | None, float | None, float | None, float | None]:
    """Use precomputed technicals on QuoteSnapshot, falling back to price_history if needed."""
    ma5 = quote.ma5
    ma20 = quote.ma20
    ma60 = quote.ma60
    rsi_14 = quote.rsi_14
    vol_pct = quote.volatility_pct

    closes = [
        float(p["close"])
        for p in quote.price_history
        if isinstance(p.get("close"), (int, float)) and float(p["close"]) > 0
    ]

    if ma5 is None and len(closes) >= 5:
        ma5 = round(sum(closes[-5:]) / 5.0, 2)
    if ma20 is None and len(closes) >= 20:
        ma20 = round(sum(closes[-20:]) / 20.0, 2)
    if ma60 is None and len(closes) >= 60:
        ma60 = round(sum(closes[-60:]) / 60.0, 2)

    if rsi_14 is None and len(closes) >= 15:
        diffs = [closes[i] - closes[i - 1] for i in range(len(closes) - 14, len(closes))]
        gains = [d for d in diffs if d > 0]
        losses = [-d for d in diffs if d < 0]
        avg_gain = sum(gains) / 14.0
        avg_loss = sum(losses) / 14.0
        if avg_loss == 0:
            rsi_14 = 100.0 if avg_gain > 0 else 50.0
        else:
            rs = avg_gain / avg_loss
            rsi_14 = round(100.0 - (100.0 / (1.0 + rs)), 2)

    if vol_pct is None and len(closes) >= 10:
        rets = [
            (closes[i] - closes[i - 1]) / closes[i - 1]
            for i in range(1, len(closes))
            if closes[i - 1] > 0
        ]
        if len(rets) >= 5:
            mean_r = sum(rets) / len(rets)
            var = sum((r - mean_r) ** 2 for r in rets) / max(len(rets) - 1, 1)
            vol_pct = round(math.sqrt(var) * math.sqrt(252.0) * 100.0, 2)

    return ma5, ma20, ma60, rsi_14, vol_pct


def generate_prediction(
    quote: QuoteSnapshot,
    raw_metrics: RawFinancialMetrics,
    financial_health: list[MetricAnalysis],
    decision: DecisionOutput,
    horizon_days: int = 30,
) -> StockPrediction:
    """
    Pure-Python, zero-LLM-token multi-factor 30-trading-day stock price forecast engine.
    Combines:
      1. Fundamental Momentum (財報基本面動能)
      2. Valuation Mean-Reversion (本益比估值修復空間)
      3. Technical Trend & RSI (均線排列與 RSI 動能)
      4. Sentiment Momentum (24 小時新聞情緒動能)
    """
    benchmarks = get_benchmarks_for_symbol(quote.symbol)
    price = quote.price if (quote.price is not None and quote.price > 0) else None
    ma5, ma20, ma60, rsi_14, vol_pct = _extract_fallback_technicals(quote)

    # ── Factor 1: Fundamental Momentum (capped [-8.0%, +9.0%]) ──
    fund_delta = decision.fundamental_score - 50.0
    fund_contrib = round(_clamp(fund_delta * 0.18, -8.0, 9.0), 2)
    if fund_contrib >= 2.0:
        fund_detail = f"基本面得分 {decision.fundamental_score:.1f}/100，獲利與營收成長動能強勁，支撐中期股價上修。"
    elif fund_contrib <= -2.0:
        fund_detail = f"基本面得分 {decision.fundamental_score:.1f}/100，財報指標偏弱，壓抑中期評價表現。"
    else:
        fund_detail = f"基本面得分 {decision.fundamental_score:.1f}/100，體質維持中性穩健水準。"

    # ── Factor 2: Valuation Mean-Reversion (capped [-6.0%, +6.5%]) ──
    pe_val = raw_metrics.pe_ratio
    pe_ref = float(benchmarks.get("pe_ratio", {}).get("ref", 16.5))
    val_contrib = 0.0
    if pe_val is not None and pe_val > 0 and pe_ref > 0:
        # 25% partial mean-reversion toward historical/sector fair P/E
        reversion = ((pe_ref - pe_val) / pe_val) * 100.0 * 0.25
        val_contrib = round(_clamp(reversion, -6.0, 6.5), 2)
        if val_contrib >= 1.5:
            val_detail = f"目前本益比 {pe_val:.1f}x 低於參考基準 {pe_ref:.1f}x，具估值修復上行空間。"
        elif val_contrib <= -1.5:
            val_detail = f"目前本益比 {pe_val:.1f}x 高於參考基準 {pe_ref:.1f}x，須留意高估值獲利回吐壓力。"
        else:
            val_detail = f"目前本益比 {pe_val:.1f}x 接近歷史參考中樞 {pe_ref:.1f}x，估值處於合理區間。"
    else:
        val_detail = "暫無有效正值本益比數據，估值修復因子以中性 0.0% 計入。"

    # ── Factor 3: Technical Trend & RSI (capped [-6.0%, +6.5%]) ──
    tech_contrib = 0.0
    trend_parts: list[str] = []
    if price is not None and ma5 is not None and ma20 is not None:
        if price > ma5 > ma20:
            tech_contrib += 2.6
            trend_parts.append("短中期均線多頭排列")
        elif price < ma5 < ma20:
            tech_contrib -= 2.6
            trend_parts.append("短中期均線空頭排列")
        elif price >= ma20:
            tech_contrib += 1.0
            trend_parts.append("股價站穩月線 (MA20) 之上")
        else:
            tech_contrib -= 1.0
            trend_parts.append("股價位於月線 (MA20) 之下")

        if ma60 is not None:
            if price > ma60:
                tech_contrib += 1.2
                trend_parts.append("守穩季線支撐")
            else:
                tech_contrib -= 1.2
                trend_parts.append("承壓於季線之下")
    elif quote.change_percent is not None:
        # Fallback short-term drift if MA history unavailable
        tech_contrib += _clamp(quote.change_percent * 0.25, -1.5, 1.5)
        trend_parts.append("依最新日漲跌幅評估短線動能")

    if rsi_14 is not None:
        if rsi_14 >= 75.0:
            tech_contrib -= 1.6
            trend_parts.append(f"RSI(14)={rsi_14:.1f} 短線過熱降溫")
        elif rsi_14 <= 30.0 and decision.fundamental_score >= 55.0:
            tech_contrib += 1.8
            trend_parts.append(f"RSI(14)={rsi_14:.1f} 具超跌反彈契機")
        elif 52.0 <= rsi_14 < 70.0:
            tech_contrib += 0.8
            trend_parts.append(f"RSI(14)={rsi_14:.1f} 偏多健康區間")
        elif rsi_14 < 45.0:
            tech_contrib -= 0.7
            trend_parts.append(f"RSI(14)={rsi_14:.1f} 動能偏弱")

    tech_contrib = round(_clamp(tech_contrib, -6.0, 6.5), 2)
    trend_signal = "、".join(trend_parts) if trend_parts else "量價趨勢中性觀望"
    tech_detail = f"技術訊號：{trend_signal}。"

    # ── Factor 4: News Sentiment Momentum (capped [-4.0%, +4.5%]) ──
    sent_delta = decision.sentiment_score - 50.0
    sent_contrib = round(_clamp(sent_delta * 0.085, -4.0, 4.5), 2)
    if sent_contrib >= 1.0:
        sent_detail = f"新聞情緒得分 {decision.sentiment_score:.1f}/100，市場催化與法人觀點偏多。"
    elif sent_contrib <= -1.0:
        sent_detail = f"新聞情緒得分 {decision.sentiment_score:.1f}/100，負面消息壓抑短線買盤。"
    else:
        sent_detail = f"新聞情緒得分 {decision.sentiment_score:.1f}/100，市場消息面維持中性。"

    # ── Total Predicted 30-Trading-Day Return (%) ──
    raw_total = fund_contrib + val_contrib + tech_contrib + sent_contrib
    predicted_return_pct = round(_clamp(raw_total, -18.0, 22.0), 2)
    direction = _direction_from_return(predicted_return_pct)

    # ── Target Price & Volatility Band ──
    predicted_price: float | None = None
    predicted_low: float | None = None
    predicted_high: float | None = None
    if price is not None:
        predicted_price = round(price * (1.0 + predicted_return_pct / 100.0), 2)
        # 30-day band half-width scaled from annualized volatility (default ~6.5%)
        sigma_30d = (
            (vol_pct / 100.0) * math.sqrt(horizon_days / 252.0)
            if (vol_pct is not None and vol_pct > 0)
            else 0.065
        )
        half_band = _clamp(sigma_30d * 0.75, 0.035, 0.14)
        predicted_low = round(max(0.01, predicted_price * (1.0 - half_band)), 2)
        predicted_high = round(predicted_price * (1.0 + half_band), 2)

    # ── Confidence Score (35 ~ 92) ──
    available_metrics = sum(
        1 for m in financial_health if m.status not in ("不適用", "資料缺漏")
    )
    completeness = min(1.0, available_metrics / 4.0) * 28.0
    if price is not None:
        completeness += 10.0
    if ma20 is not None:
        completeness += 8.0
    if rsi_14 is not None:
        completeness += 6.0

    # Directional agreement bonus among the 4 factors
    contribs = [fund_contrib, val_contrib, tech_contrib, sent_contrib]
    pos_count = sum(1 for c in contribs if c >= 0.4)
    neg_count = sum(1 for c in contribs if c <= -0.4)
    dominant = max(pos_count, neg_count)
    agreement_bonus = {4: 26.0, 3: 18.0, 2: 10.0}.get(dominant, 4.0)

    # High volatility slightly reduces forecast confidence
    vol_penalty = 0.0
    if vol_pct is not None and vol_pct > 35.0:
        vol_penalty = min(10.0, (vol_pct - 35.0) * 0.25)

    confidence = round(_clamp(14.0 + completeness + agreement_bonus - vol_penalty, 32.0, 92.0), 1)

    factors = [
        PredictionFactor(
            name="基本面動能",
            contribution_pct=fund_contrib,
            signal=_signal_from_contrib(fund_contrib),  # type: ignore[arg-type]
            detail=fund_detail,
        ),
        PredictionFactor(
            name="估值修復空間",
            contribution_pct=val_contrib,
            signal=_signal_from_contrib(val_contrib),  # type: ignore[arg-type]
            detail=val_detail,
        ),
        PredictionFactor(
            name="技術均線與 RSI",
            contribution_pct=tech_contrib,
            signal=_signal_from_contrib(tech_contrib),  # type: ignore[arg-type]
            detail=tech_detail,
        ),
        PredictionFactor(
            name="新聞情緒動能",
            contribution_pct=sent_contrib,
            signal=_signal_from_contrib(sent_contrib),  # type: ignore[arg-type]
            detail=sent_detail,
        ),
    ]

    sign = "+" if predicted_return_pct >= 0 else ""
    target_clause = (
        f"，預估目標價 {predicted_price:.2f} 元（區間 {predicted_low:.2f} ~ {predicted_high:.2f} 元）"
        if (predicted_price is not None and predicted_low is not None and predicted_high is not None)
        else ""
    )
    rationale = (
        f"綜合基本面（{fund_contrib:+.1f}%）、估值修復（{val_contrib:+.1f}%）、"
        f"技術趨勢（{tech_contrib:+.1f}%）與新聞情緒（{sent_contrib:+.1f}%）四因子模型，"
        f"預測 {quote.symbol} {quote.name} 未來 {horizon_days} 個交易日偏向「{direction}」，"
        f"預估漲跌幅 {sign}{predicted_return_pct:.2f}%{target_clause}，模型信心度 {confidence:.0f}%。"
    )

    # ── Tomorrow (1D) & Short-Term (5D) Forecasts ──
    # 1D is driven primarily by technical momentum, 24h news sentiment, and short-term drift
    daily_drift = 0.0
    if quote.change_percent is not None:
        if rsi_14 is not None and rsi_14 >= 75.0 and quote.change_percent > 0:
            daily_drift = -_clamp(quote.change_percent * 0.08, 0.0, 0.45)
        elif rsi_14 is not None and rsi_14 <= 28.0 and quote.change_percent < 0:
            daily_drift = _clamp(abs(quote.change_percent) * 0.08, 0.0, 0.45)
        else:
            daily_drift = _clamp(quote.change_percent * 0.12, -0.6, 0.6)

    raw_1d = tech_contrib * 0.16 + sent_contrib * 0.24 + fund_contrib * 0.05 + daily_drift
    ret_1d = round(_clamp(raw_1d, -3.5, 3.8), 2)
    dir_1d = _direction_from_return(ret_1d, bull_thresh=1.2, mild_bull_thresh=0.35)
    p_1d, lo_1d, hi_1d = _compute_price_band(
        price, ret_1d, vol_pct, days=1, default_sigma=0.015, min_band=0.008, max_band=0.045
    )
    conf_1d = round(_clamp(confidence - 6.0, 30.0, 88.0), 1)
    s_1d = "+" if ret_1d >= 0 else ""
    tomorrow_forecast = HorizonForecast(
        key="tomorrow",
        label="明日預測（次一交易日）",
        horizon_days=1,
        predicted_price=p_1d,
        predicted_low=lo_1d,
        predicted_high=hi_1d,
        predicted_return_pct=ret_1d,
        direction=dir_1d,
        confidence=conf_1d,
        summary=(
            f"依短線量價動能與過去 24 小時新聞情緒推估，次一交易日偏向「{dir_1d}」"
            f"（預估 {s_1d}{ret_1d:.2f}%）。"
        ),
    )

    # 5D (near-term / 1-week) blends technical trend, sentiment, and near-term fundamentals
    raw_5d = (
        tech_contrib * 0.48
        + sent_contrib * 0.55
        + fund_contrib * 0.24
        + val_contrib * 0.18
    )
    ret_5d = round(_clamp(raw_5d, -8.5, 9.5), 2)
    dir_5d = _direction_from_return(ret_5d, bull_thresh=2.8, mild_bull_thresh=0.8)
    p_5d, lo_5d, hi_5d = _compute_price_band(
        price, ret_5d, vol_pct, days=5, default_sigma=0.032, min_band=0.018, max_band=0.08
    )
    conf_5d = round(_clamp(confidence - 3.0, 32.0, 90.0), 1)
    s_5d = "+" if ret_5d >= 0 else ""
    short_term_forecast = HorizonForecast(
        key="short_term",
        label="近期預測（未來 5 交易日）",
        horizon_days=5,
        predicted_price=p_5d,
        predicted_low=lo_5d,
        predicted_high=hi_5d,
        predicted_return_pct=ret_5d,
        direction=dir_5d,
        confidence=conf_5d,
        summary=(
            f"結合均線趨勢（{trend_signal}）與近期消息面催化，未來一週（5 交易日）偏向「{dir_5d}」"
            f"（預估 {s_5d}{ret_5d:.2f}%）。"
        ),
    )

    return StockPrediction(
        horizon_days=horizon_days,
        current_price=price,
        predicted_price=predicted_price,
        predicted_low=predicted_low,
        predicted_high=predicted_high,
        predicted_return_pct=predicted_return_pct,
        direction=direction,
        confidence=confidence,
        trend_signal=trend_signal,
        rsi_14=rsi_14,
        ma5=ma5,
        ma20=ma20,
        ma60=ma60,
        volatility_pct=vol_pct,
        tomorrow=tomorrow_forecast,
        short_term=short_term_forecast,
        factors=factors,
        rationale=rationale,
    )
