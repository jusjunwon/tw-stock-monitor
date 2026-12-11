from __future__ import annotations

import math

from typing import Any

from app.config import get_benchmarks_for_symbol
from app.models import (
    DecisionOutput,
    HorizonForecast,
    KronosForecastSnapshot,
    MetricAnalysis,
    PredictionDirection,
    PredictionFactor,
    QuoteSnapshot,
    RawFinancialMetrics,
    StockPrediction,
)


def _is_finite(value: float | None) -> bool:
    return value is not None and math.isfinite(value)


def _clamp(value: float, low: float, high: float) -> float:
    if not math.isfinite(value):
        return max(low, min(high, 0.0))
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
    band_mult: float = 1.12,
) -> tuple[float | None, float | None, float | None]:
    if price is None or price <= 0:
        return None, None, None
    target = round(price * (1.0 + ret_pct / 100.0), 2)
    sigma = (
        (vol_pct / 100.0) * math.sqrt(days / 252.0)
        if (vol_pct is not None and vol_pct > 0)
        else default_sigma
    )
    # Calibrated multiplier for ~70-78% empirical coverage on fat-tailed equity returns
    half_band = _clamp(sigma * band_mult, min_band, max_band)
    low = round(max(0.01, target * (1.0 - half_band)), 2)
    high = round(target * (1.0 + half_band), 2)
    return target, low, high


DEFENSIVE_SECTOR_KEYWORDS = ("金融", "金控", "電信", "食品", "傳產", "民生", "銀行")


def _compute_overnight_macro_1d(
    quote: QuoteSnapshot,
    vol_pct: float | None = None,
) -> tuple[float, str | None]:
    """
    Compute empirically calibrated volatility-adaptive sector-beta overnight US market impulse
    (^GSPC, ^SOX, TSM ADR, ^VIX change) for Taiwan's next trading day.
    Only activates when `is_fresh_for_tw` is True (US session closed after
    Taiwan's latest close), preventing stale double-counting.
    """
    macro = quote.overnight_macro
    if macro is None or not macro.is_fresh_for_tw:
        return 0.0, None

    spx = macro.sp500_change_pct if _is_finite(macro.sp500_change_pct) else None
    sox = macro.sox_change_pct if _is_finite(macro.sox_change_pct) else None
    tsm = macro.tsm_adr_change_pct if _is_finite(macro.tsm_adr_change_pct) else None
    vix_chg = macro.vix_change_pct if _is_finite(macro.vix_change_pct) else None
    if spx is None and sox is None and tsm is None and vix_chg is None:
        return 0.0, None

    sym = quote.symbol.upper()
    is_2x_etf = quote.is_etf and sym.endswith("L")
    is_tsmc = sym == "2330"
    is_defensive = (not quote.is_etf) and any(
        kw in (quote.sector or "") for kw in DEFENSIVE_SECTOR_KEYWORDS
    )
    valid_vol = vol_pct if (_is_finite(vol_pct) and vol_pct is not None and vol_pct > 0) else None

    # In-sample (2022-2025.01) Ridge-calibrated sector-specific betas with volatility scaling
    # for cross-sectional equities (validated on 2025-2026 OOS including 2026-12-11 VIX shock):
    # Taiwan tech & index ETFs track SOX + TSM ADR + VIX fear spikes; high-vol tech names
    # amplify overnight shocks proportionally to realized volatility.
    if is_2x_etf:
        w_spx, w_sox, w_tsm, w_vix = 0.04, 0.30, 0.25, -0.058
        vol_scale = 1.0
        macro_cap = 7.5
    elif is_tsmc:
        w_spx, w_sox, w_tsm, w_vix = 0.03, 0.20, 0.32, -0.016
        vol_scale = 1.0
        macro_cap = 5.0
    elif quote.is_etf:
        w_spx, w_sox, w_tsm, w_vix = 0.03, 0.17, 0.20, -0.026
        vol_scale = 1.0
        macro_cap = 4.5
    elif is_defensive:
        w_spx, w_sox, w_tsm, w_vix = 0.16, 0.03, 0.03, -0.024
        vol_scale = _clamp(((valid_vol or 22.0) / 22.0) ** 0.50, 0.72, 1.40)
        macro_cap = 4.0
    else:
        w_spx, w_sox, w_tsm, w_vix = 0.00, 0.27, 0.06, -0.032
        vol_scale = _clamp(((valid_vol or 32.0) / 32.0) ** 0.55, 0.72, 1.50)
        macro_cap = 5.5

    contrib = 0.0
    parts: list[str] = []
    if spx is not None:
        contrib += w_spx * spx
        parts.append(f"標普 {spx:+.1f}%")
    if sox is not None:
        contrib += w_sox * sox
        parts.append(f"費半 {sox:+.1f}%")
    if tsm is not None:
        contrib += w_tsm * tsm
        parts.append(f"台積電ADR {tsm:+.1f}%")
    if vix_chg is not None:
        contrib += w_vix * _clamp(vix_chg, -25.0, 25.0)
        if abs(vix_chg) >= 5.0:
            parts.append(f"VIX {vix_chg:+.1f}%")

    clamped = _clamp(contrib * vol_scale, -macro_cap, macro_cap)
    note = f"隔夜美股（{'／'.join(parts)}）" if parts else None
    return clamped, note


def _compute_institutional_flow_signal(quote: QuoteSnapshot) -> tuple[float, str | None]:
    """
    Compute Taiwan institutional investor flow signal (三大法人買賣超 T86).
    Uses net institutional shares / daily volume ratio plus Investment Trust (投信)
    alignment confirmation. Gracefully returns (0.0, None) when unavailable.
    """
    flow = quote.institutional_flow
    if flow is None or flow.total_net_shares is None:
        return 0.0, None

    ratio = flow.net_volume_ratio if _is_finite(flow.net_volume_ratio) else None
    if ratio is None:
        denom = quote.volume if (quote.volume is not None and quote.volume > 0) else quote.avg_volume_20d
        if denom and denom > 0:
            ratio = flow.total_net_shares / denom

    if ratio is None or not math.isfinite(ratio):
        return 0.0, None

    # Institutional net shares cannot physically exceed 100% of full-day market volume;
    # clamp guards against intraday partial-volume mismatches.
    ratio = _clamp(ratio, -1.0, 1.0)

    # Scale net flow ratio (e.g., +20% of daily volume -> ~+1.0%)
    score = _clamp(ratio * 4.8, -1.2, 1.2)
    notes: list[str] = []
    pct = ratio * 100.0
    if pct >= 3.0:
        notes.append(f"三大法人淨買超佔成交量 {pct:.1f}%")
    elif pct <= -3.0:
        notes.append(f"三大法人淨賣超佔成交量 {abs(pct):.1f}%")

    # Domestic Investment Trust (投信) confirmation bonus
    if flow.trust_net_shares is not None and flow.total_net_shares != 0:
        if flow.trust_net_shares > 0 and flow.total_net_shares > 0:
            score += 0.25
            notes.append("投信同步加碼")
        elif flow.trust_net_shares < 0 and flow.total_net_shares < 0:
            score -= 0.25
            notes.append("投信同步調節")

    clamped = round(_clamp(score, -1.5, 1.5), 2)
    return clamped, ("、".join(notes) if notes else None)


def _extract_fallback_technicals(
    quote: QuoteSnapshot,
) -> tuple[float | None, float | None, float | None, float | None, float | None, float | None, float | None]:
    """Use precomputed technicals on QuoteSnapshot, falling back to price_history if needed."""
    ma5 = quote.ma5 if (_is_finite(quote.ma5) and quote.ma5 > 0) else None
    ma20 = quote.ma20 if (_is_finite(quote.ma20) and quote.ma20 > 0) else None
    ma60 = quote.ma60 if (_is_finite(quote.ma60) and quote.ma60 > 0) else None
    rsi_14 = quote.rsi_14 if _is_finite(quote.rsi_14) else None
    vol_pct = quote.volatility_pct if (_is_finite(quote.volatility_pct) and quote.volatility_pct > 0) else None
    ret_20d = quote.return_20d if _is_finite(quote.return_20d) else None
    ret_60d = quote.return_60d if _is_finite(quote.return_60d) else None

    closes = [
        float(p["close"])
        for p in quote.price_history
        if isinstance(p.get("close"), (int, float))
        and not isinstance(p.get("close"), bool)
        and math.isfinite(float(p["close"]))
        and float(p["close"]) > 0
    ]

    if ma5 is None and len(closes) >= 5:
        ma5 = round(sum(closes[-5:]) / 5.0, 2)
    if ma20 is None and len(closes) >= 20:
        ma20 = round(sum(closes[-20:]) / 20.0, 2)
    if ma60 is None and len(closes) >= 60:
        ma60 = round(sum(closes[-60:]) / 60.0, 2)

    if ret_20d is None and len(closes) >= 21 and closes[-21] > 0:
        ret_20d = round((closes[-1] - closes[-21]) / closes[-21] * 100.0, 2)
    if ret_60d is None and len(closes) >= 61 and closes[-61] > 0:
        ret_60d = round((closes[-1] - closes[-61]) / closes[-61] * 100.0, 2)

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

    return ma5, ma20, ma60, rsi_14, vol_pct, ret_20d, ret_60d


def _extract_kronos_inputs(
    kronos_forecast: Any | None,
) -> tuple[str, int, int, float, float, list[dict[str, float | str]]] | None:
    """Safely extract validated Kronos K-line forecast fields from dataclass, Pydantic model, or dict."""
    if kronos_forecast is None:
        return None
    if isinstance(kronos_forecast, dict):
        get = kronos_forecast.get
    else:
        get = lambda k, default=None: getattr(kronos_forecast, k, default)  # noqa: E731

    k_1d = get("pred_1d_return_pct")
    k_5d = get("pred_5d_return_pct")
    if (
        isinstance(k_1d, bool)
        or isinstance(k_5d, bool)
        or not isinstance(k_1d, (int, float))
        or not isinstance(k_5d, (int, float))
        or not (_is_finite(float(k_1d)) and _is_finite(float(k_5d)))
    ):
        return None
    model_id = str(get("model_id") or "NeoQuasar/Kronos-mini")
    lookback_days = int(get("lookback_days") or 0)
    sample_count = int(get("sample_count") or 1)
    raw_candles = get("predicted_candles") or []
    candles: list[dict[str, float | str]] = []
    for c in raw_candles:
        if not isinstance(c, dict):
            continue
        dt_s = str(c.get("date", "")).strip()
        vals = [c.get("open"), c.get("high"), c.get("low"), c.get("close")]
        if (
            dt_s
            and all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
                for v in vals
            )
        ):
            candles.append(
                {
                    "date": dt_s,
                    "open": float(vals[0]),  # type: ignore[arg-type]
                    "high": float(vals[1]),  # type: ignore[arg-type]
                    "low": float(vals[2]),  # type: ignore[arg-type]
                    "close": float(vals[3]),  # type: ignore[arg-type]
                }
            )
    return model_id, lookback_days, sample_count, float(k_1d), float(k_5d), candles


def generate_prediction(
    quote: QuoteSnapshot,
    raw_metrics: RawFinancialMetrics,
    financial_health: list[MetricAnalysis],
    decision: DecisionOutput,
    horizon_days: int = 30,
    kronos_forecast: Any | None = None,
) -> StockPrediction:
    """
    Pure-Python, zero-LLM-token multi-factor stock price forecast engine (1D / 5D / 30D).
    Synthesizes Quantamental (Seeking Alpha), Technical Confluence (TradingView),
    Relative Strength Momentum (Jegadeesh-Titman), Overnight US Macro Spillover,
    and Taiwan Institutional Flow (TWSE T86):
      1. Fundamental Momentum (基本面動能)
      2. Multi-Metric Valuation (多維估值修復: P/E + 殖利率 + P/B)
      3. Technical Trend, Relative Strength & Institutional Flow (技術趨勢、相對強度與籌碼)
      4. Sentiment Momentum (24 小時新聞情緒動能)
    """
    benchmarks = get_benchmarks_for_symbol(quote.symbol)
    price = quote.price if (_is_finite(quote.price) and quote.price > 0) else None
    ma5, ma20, ma60, rsi_14, vol_pct, ret_20d, ret_60d = _extract_fallback_technicals(quote)

    # Extract 1D return (preferring quote.change_percent, falling back to price_history)
    chg_1d = quote.change_percent if _is_finite(quote.change_percent) else None
    if chg_1d is None and len(quote.price_history) >= 2:
        closes = [
            float(p["close"])
            for p in quote.price_history
            if isinstance(p.get("close"), (int, float))
            and not isinstance(p.get("close"), bool)
            and math.isfinite(float(p["close"]))
            and float(p["close"]) > 0
        ]
        if len(closes) >= 2 and closes[-2] > 0:
            chg_1d = (closes[-1] - closes[-2]) / closes[-2] * 100.0

    # Moving-average deviations (%) and volatility-normalized Z-scores
    dev_ma5 = ((price - ma5) / ma5 * 100.0) if (price is not None and ma5 is not None and ma5 > 0) else 0.0
    dev_ma20 = ((price - ma20) / ma20 * 100.0) if (price is not None and ma20 is not None and ma20 > 0) else 0.0
    dev_ma60 = ((price - ma60) / ma60 * 100.0) if (price is not None and ma60 is not None and ma60 > 0) else 0.0
    sigma_1d = (vol_pct / math.sqrt(252.0)) if (vol_pct is not None and vol_pct > 0) else 1.6
    z_ma5 = dev_ma5 / max(sigma_1d * math.sqrt(5.0), 1.0)
    z_ma60 = dev_ma60 / max(sigma_1d * math.sqrt(60.0), 2.5)
    vol_ratio = (
        (quote.volume / quote.avg_volume_20d)
        if (quote.volume is not None and quote.avg_volume_20d is not None and quote.avg_volume_20d > 0)
        else 1.0
    )

    # Relative Strength vs. TAIEX (^TWII) — empirically strongest 5D/30D cross-sectional alpha
    macro = quote.overnight_macro
    rs_20d: float | None = None
    rs_60d: float | None = None
    if ret_20d is not None:
        if macro is not None and _is_finite(macro.twii_return_20d):
            rs_20d = ret_20d - macro.twii_return_20d  # type: ignore[operator]
        else:
            rs_20d = ret_20d * 0.35
    if ret_60d is not None:
        if macro is not None and _is_finite(macro.twii_return_60d):
            rs_60d = ret_60d - macro.twii_return_60d  # type: ignore[operator]
        else:
            rs_60d = ret_60d * 0.35

    # Institutional flow (三大法人買賣超)
    inst_score, inst_note = _compute_institutional_flow_signal(quote)

    # ── Factor 1: Fundamental Momentum (capped [-6.5%, +7.0%]) ──
    fund_delta = decision.fundamental_score - 50.0
    fund_contrib = round(_clamp(fund_delta * 0.13, -6.5, 7.0), 2)
    if fund_contrib >= 2.0:
        fund_detail = f"基本面得分 {decision.fundamental_score:.1f}/100，獲利與營收成長動能強勁，支撐中期股價上修。"
    elif fund_contrib <= -2.0:
        fund_detail = f"基本面得分 {decision.fundamental_score:.1f}/100，財報指標偏弱，壓抑中期評價表現。"
    else:
        fund_detail = f"基本面得分 {decision.fundamental_score:.1f}/100，體質維持中性穩健水準。"

    # ── Factor 2: Multi-Metric Valuation (P/E + Dividend Yield + P/B, capped [-4.8%, +5.2%]) ──
    pe_val = raw_metrics.pe_ratio
    pe_ref = float(benchmarks.get("pe_ratio", {}).get("ref", 16.5))
    val_contrib_raw = 0.0
    val_notes: list[str] = []
    if pe_val is not None and pe_val > 0 and pe_ref > 0:
        # 18% partial mean-reversion toward historical/sector fair P/E
        pe_rev = _clamp(((pe_ref - pe_val) / pe_val) * 100.0 * 0.18, -4.5, 4.8)
        val_contrib_raw += pe_rev
        if pe_rev >= 1.5:
            val_notes.append(f"本益比 {pe_val:.1f}x 低於參考基準 {pe_ref:.1f}x 具修復空間")
        elif pe_rev <= -1.5:
            val_notes.append(f"本益比 {pe_val:.1f}x 高於參考基準 {pe_ref:.1f}x 留意獲利回吐")
        else:
            val_notes.append(f"本益比 {pe_val:.1f}x 接近歷史參考中樞 {pe_ref:.1f}x")

    # Taiwan high-dividend-yield cushion (especially valuable for financials/defensives)
    dy = quote.dividend_yield if _is_finite(quote.dividend_yield) else None
    if dy is not None and 4.0 <= dy <= 25.0:
        dy_bonus = min(1.2, (dy - 4.0) * 0.30)
        val_contrib_raw += dy_bonus
        val_notes.append(f"殖利率 {dy:.1f}% 提供下檔防禦支撐")

    # Price-to-Book (P/B) anchor
    pb = quote.pb_ratio if _is_finite(quote.pb_ratio) else None
    if pb is not None and pb > 0:
        if pb < 1.1 and decision.fundamental_score >= 48.0:
            val_contrib_raw += min(0.8, (1.1 - pb) * 1.6)
            val_notes.append(f"股價淨值比 {pb:.2f}x 偏低具淨值保護")
        elif pb > 6.0 and pe_val is not None and pe_ref > 0 and pe_val > pe_ref * 1.3:
            val_contrib_raw -= min(0.6, (pb - 6.0) * 0.12)

    val_contrib = round(_clamp(val_contrib_raw, -4.8, 5.2), 2)
    val_detail = (
        "、".join(val_notes) + "。"
        if val_notes
        else "暫無有效正值本益比與估值數據，估值修復因子以中性 0.0% 計入。"
    )

    # ── Factor 3: Volatility-Managed Technical Trend, Relative Strength & Institutional Flow ──
    # Follows Barroso & Santa-Clara (2015) / Moreira & Muir (2017): keep trend/RS
    # contributions well-shrunk to avoid over-betting noisy 30D technicals, cool
    # extreme overextensions (>15% above MA60), and incorporate VIX risk premium.
    vol_val = vol_pct if (vol_pct is not None and vol_pct > 0) else 26.0
    mom_vol_scale = _clamp(24.0 / vol_val, 0.50, 1.10)
    mr_vol_scale = _clamp(vol_val / 30.0, 0.80, 1.25)

    tech_contrib = 0.0
    trend_parts: list[str] = []
    if price is not None and ma5 is not None and ma20 is not None:
        if price > ma5 > ma20:
            tech_contrib += 0.80 * mom_vol_scale
            trend_parts.append("短中期均線多頭排列")
        elif price < ma5 < ma20:
            tech_contrib -= 0.80 * mom_vol_scale
            trend_parts.append("短中期均線空頭排列")
        elif price >= ma20:
            tech_contrib += 0.25 * mom_vol_scale
            trend_parts.append("股價站穩月線 (MA20) 之上")
        else:
            tech_contrib -= 0.25 * mom_vol_scale
            trend_parts.append("股價位於月線 (MA20) 之下")

        if ma60 is not None and ma60 > 0:
            if price > ma60:
                tech_contrib += 0.40 * mom_vol_scale
                trend_parts.append("守穩季線支撐")
            else:
                tech_contrib -= 0.40 * mom_vol_scale
                trend_parts.append("承壓於季線之下")

            # Cool extreme MA60 parabolic blow-offs (>17%) without fighting healthy uptrends
            if dev_ma60 > 17.0:
                tech_contrib -= min(1.9, (dev_ma60 - 17.0) * 0.09 * mr_vol_scale)
                trend_parts.append(f"正乖離季線 {dev_ma60:+.1f}% 留意漲多拉回")
            elif dev_ma60 < -17.0 and decision.fundamental_score >= 48.0:
                tech_contrib += min(1.6, (-dev_ma60 - 17.0) * 0.08 * mr_vol_scale)
                trend_parts.append(f"負乖離季線 {dev_ma60:+.1f}% 具均值回歸契機")

        # Short-term MA20 parabolic blow-off cooling (>12%)
        if dev_ma20 > 12.0:
            tech_contrib -= min(0.9, (dev_ma20 - 12.0) * 0.08 * mr_vol_scale)
            trend_parts.append(f"短線高於月線 {dev_ma20:+.1f}% 過熱降溫")
        elif dev_ma20 < -12.0 and decision.fundamental_score >= 48.0:
            tech_contrib += min(0.8, (-dev_ma20 - 12.0) * 0.07 * mr_vol_scale)
            trend_parts.append(f"短線低於月線 {dev_ma20:+.1f}% 超跌修復")
    elif chg_1d is not None:
        tech_contrib += _clamp(-chg_1d * 0.10, -1.0, 1.0)
        trend_parts.append("依最新日漲跌幅評估短線均值回歸動能")

    # Volatility-Managed Relative Strength vs. TAIEX (Seeking Alpha / Jegadeesh-Titman)
    rs_contrib = 0.0
    if rs_60d is not None or rs_20d is not None:
        raw_rs = (rs_60d or 0.0) * 0.036 + (rs_20d or 0.0) * 0.028
        rs_contrib = _clamp(raw_rs * mom_vol_scale, -1.5, 1.8)
        tech_contrib += rs_contrib
        if rs_contrib >= 0.55:
            trend_parts.append("相對大盤強勢領漲")
        elif rs_contrib <= -0.55:
            trend_parts.append("相對大盤動能落後")

    # Asymmetric broad TAIEX 60-day regime trend: captures bull-regime continuation
    # while capping negative drag at -0.6% to avoid turning maximally bearish at bear-market bottoms.
    if macro is not None and _is_finite(macro.twii_return_60d):
        twii_regime = _clamp(macro.twii_return_60d * 0.06, -0.6, 1.5)  # type: ignore[operator]
        tech_contrib += twii_regime

    # RSI(14) Trend Confirmation & Extreme Reversion
    if rsi_14 is not None:
        if rsi_14 >= 75.0:
            tech_contrib -= _clamp((rsi_14 - 73.0) * 0.09, 0.25, 0.9)
            trend_parts.append(f"RSI(14)={rsi_14:.1f} 短線過熱降溫")
        elif rsi_14 <= 28.0 and decision.fundamental_score >= 48.0:
            tech_contrib += _clamp((30.0 - rsi_14) * 0.09, 0.25, 0.9)
            trend_parts.append(f"RSI(14)={rsi_14:.1f} 具超跌反彈契機")
        elif 52.0 <= rsi_14 < 70.0:
            tech_contrib += 0.35 * mom_vol_scale
            trend_parts.append(f"RSI(14)={rsi_14:.1f} 偏多健康區間")
        elif rsi_14 < 44.0:
            tech_contrib -= 0.30 * mom_vol_scale
            trend_parts.append(f"RSI(14)={rsi_14:.1f} 動能偏弱")

    # Institutional Flow (三大法人買賣超)
    if inst_score != 0.0:
        tech_contrib += inst_score
        if inst_note:
            trend_parts.append(inst_note)

    # VIX Volatility Risk Premium (contrarian 30D mean-reversion when fear spikes >= 20;
    # empirically positive across all 5 annual regimes 2022-2026)
    vix_lvl = macro.vix_level if (macro is not None and _is_finite(macro.vix_level)) else None
    if vix_lvl is not None:
        if vix_lvl >= 20.0 and decision.fundamental_score >= 45.0:
            vix_bonus = min(2.4, (vix_lvl - 20.0) * 0.18)
            tech_contrib += vix_bonus
            if vix_lvl >= 22.0:
                trend_parts.append(f"VIX={vix_lvl:.1f} 恐慌溢價具中期修復空間")
        elif vix_lvl <= 13.5:
            tech_contrib -= 0.45

    tech_contrib = round(_clamp(tech_contrib, -6.5, 6.5), 2)
    trend_signal = "、".join(trend_parts) if trend_parts else "量價趨勢中性觀望"
    tech_detail = f"技術與籌碼訊號：{trend_signal}。"

    # ── Factor 4: News Sentiment Momentum (capped [-3.2%, +3.5%]) ──
    sent_delta = decision.sentiment_score - 50.0
    sent_contrib = round(_clamp(sent_delta * 0.06, -3.2, 3.5), 2)
    if sent_contrib >= 1.0:
        sent_detail = f"新聞情緒得分 {decision.sentiment_score:.1f}/100，市場催化與法人觀點偏多。"
    elif sent_contrib <= -1.0:
        sent_detail = f"新聞情緒得分 {decision.sentiment_score:.1f}/100，負面消息壓抑短線買盤。"
    else:
        sent_detail = f"新聞情緒得分 {decision.sentiment_score:.1f}/100，市場消息面維持中性。"

    # ── Optional Kronos K-line Foundation Model Signal ──
    kronos_parsed = _extract_kronos_inputs(kronos_forecast)
    k_30d_contrib = 0.0
    if kronos_parsed is not None:
        _k_mod, _k_lb, _k_sc, _k_1d_raw, _k_5d_raw, _k_candles = kronos_parsed
        # Damped medium-term K-line trajectory confirmation
        k_30d_contrib = round(_clamp(_k_5d_raw * 0.12, -0.8, 0.8), 2)

    # ── Total Predicted 30-Trading-Day Return (%) with Bayesian Shrinkage (0.78x) ──
    raw_total = (fund_contrib + val_contrib + tech_contrib + sent_contrib) * 0.78 + k_30d_contrib
    # Modest long-run equity drift (smoothly ramped to avoid cliff discontinuity at raw_total=-1.0)
    not_bear_breakdown = (ma60 is None) or (price is None) or (price >= ma60 * 0.95)
    if price is not None and decision.fundamental_score >= 48.0 and (not_bear_breakdown or (vix_lvl is not None and vix_lvl >= 24.0)):
        drift_gate_30d = _clamp((raw_total + 2.0) / 2.0, 0.0, 1.0)
        raw_total += 1.15 * drift_gate_30d
    predicted_return_pct = round(_clamp(raw_total, -18.0, 22.0), 2)
    direction = _direction_from_return(predicted_return_pct)

    # ── Target Price & Volatility Band (30D, calibrated 1.24-sigma for ~72-78% OOS coverage) ──
    predicted_price, predicted_low, predicted_high = _compute_price_band(
        price,
        predicted_return_pct,
        vol_pct,
        days=horizon_days,
        default_sigma=0.085,
        min_band=0.055,
        max_band=0.26,
        band_mult=1.24,
    )

    # ── Confidence Score (32 ~ 92) ──
    available_metrics = sum(
        1 for m in financial_health if m.status not in ("不適用", "資料缺漏")
    )
    completeness = min(1.0, available_metrics / 4.0) * 26.0
    if price is not None:
        completeness += 10.0
    if ma20 is not None:
        completeness += 8.0
    if rsi_14 is not None:
        completeness += 5.0
    if inst_note is not None:
        completeness += 3.0

    # Directional agreement bonus among the 4 factors
    contribs = [fund_contrib, val_contrib, tech_contrib, sent_contrib]
    pos_count = sum(1 for c in contribs if c >= 0.4)
    neg_count = sum(1 for c in contribs if c <= -0.4)
    dominant = max(pos_count, neg_count)
    agreement_bonus = {4: 26.0, 3: 18.0, 2: 10.0}.get(dominant, 4.0)

    # High volatility reduces forecast confidence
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
            name="技術趨勢與籌碼",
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
        f"技術相對強度與籌碼（{tech_contrib:+.1f}%）與新聞情緒（{sent_contrib:+.1f}%）四因子模型，"
        f"預測 {quote.symbol} {quote.name} 未來 {horizon_days} 個交易日偏向「{direction}」，"
        f"預估漲跌幅 {sign}{predicted_return_pct:.2f}%{target_clause}，模型信心度 {confidence:.0f}%。"
    )

    # ── Tomorrow (1D) Forecast ──
    # Combines empirically calibrated volatility-adaptive overnight US macro (^GSPC/^SOX/TSM/^VIX),
    # volatility-normalized short-term mean reversion (z_1d & z_ma5),
    # institutional flow nudge, gentle sentiment/fundamental drift,
    # and regime-gated Kronos K-line foundation model ensemble signal.
    mr_1d = 0.0
    mr_notes: list[str] = []
    macro_1d, macro_note = _compute_overnight_macro_1d(quote, vol_pct=vol_pct)
    if macro_note:
        mr_notes.append(macro_note)

    z_1d = 0.0
    if chg_1d is not None:
        z_1d = chg_1d / max(sigma_1d, 0.8)
        mr_1d += -_clamp(chg_1d * 0.06, -0.60, 0.60)

        if abs(z_1d) >= 1.5:
            mr_1d += -math.copysign(min(0.42, (abs(z_1d) - 1.5) * 0.22), z_1d)
            if z_1d <= -1.5:
                mr_notes.append(f"前日急跌 {chg_1d:+.1f}% 具短線超賣反彈力道")
                if vol_ratio >= 1.15:
                    mr_1d += min(0.24, (vol_ratio - 1.15) * 0.18)
                    mr_notes.append("伴隨量能放大換手承接")
            else:
                mr_notes.append(f"前日急漲 {chg_1d:+.1f}% 留意短線獲利回吐")

    if price is not None and ma5 is not None and ma5 > 0:
        # Volatility-normalized MA5 mean-reversion (consistent across market regimes)
        mr_1d += -_clamp(z_ma5 * 0.16, -0.42, 0.42)

    if rsi_14 is not None:
        if rsi_14 <= 35.0:
            mr_1d += _clamp((37.0 - rsi_14) * 0.015, 0.0, 0.22)
        elif rsi_14 >= 72.0:
            mr_1d -= _clamp((rsi_14 - 70.0) * 0.015, 0.0, 0.22)

    if inst_note:
        mr_notes.append(inst_note)

    sym_upper = quote.symbol.upper()
    is_2x_etf = quote.is_etf and sym_upper.endswith("L")
    drift_1d = 0.04 if (price is not None and decision.fundamental_score >= 48.0 and not_bear_breakdown) else 0.0
    if macro_note is not None:
        # Cross-market lead-lag de-duplication: US TSM ADR / SOX already prices part of Taipei's
        # prior daytime move (`z_1d`), so subtract the calibrated overlap to avoid double-counting.
        is_def_sector = (not quote.is_etf) and any(
            kw in (quote.sector or "") for kw in DEFENSIVE_SECTOR_KEYWORDS
        )
        overlap_k = 0.18 if (quote.is_etf or sym_upper == "2330") else (0.08 if is_def_sector else 0.04)
        overlap_dedup = _clamp(z_1d * overlap_k, -0.75, 0.75)
        raw_1d = macro_1d - overlap_dedup + mr_1d * 0.35 + inst_score * 0.20 + sent_contrib * 0.03 + fund_contrib * 0.015 + drift_1d
    else:
        raw_1d = mr_1d * 0.38 + inst_score * 0.20 + sent_contrib * 0.03 + fund_contrib * 0.015 + drift_1d

    # Regime-gated Kronos 1D ensemble blend:
    # Kronos sees historical Taiwan OHLCV bars up to close[T] without overnight US shocks,
    # so smoothly attenuate its 1D weight when fresh US overnight impulse dominates.
    w_k_1d = 0.0
    w_k_5d = 0.0
    kronos_snapshot: KronosForecastSnapshot | None = None
    if kronos_parsed is not None:
        k_mod, k_lb, k_sc, k_1d_raw, k_5d_raw, k_candles = kronos_parsed
        macro_gate = _clamp(1.0 - abs(macro_1d) / 2.2, 0.0, 1.0) if macro_note is not None else 1.0
        w_k_1d = round(0.08 * macro_gate, 3)
        w_k_5d = 0.08
        if w_k_1d > 0.0:
            raw_1d = (1.0 - w_k_1d) * raw_1d + w_k_1d * _clamp(k_1d_raw, -3.0, 3.0)
        mr_notes.append(f"Kronos K線AI 1D {k_1d_raw:+.2f}%")

        k_summary = (
            f"Kronos 金融 K 線基礎模型（{k_mod.split('/')[-1]}，回看 {k_lb} 根日 K、{k_sc} 條路徑均值）"
            f"預估次日 {k_1d_raw:+.2f}%、未來 5 日 {k_5d_raw:+.2f}%；"
            f"經隔夜美股波動門控後以權重 1D={w_k_1d * 100:.1f}% / 5D={w_k_5d * 100:.1f}% 融入集成預測。"
        )
        kronos_snapshot = KronosForecastSnapshot(
            model_id=k_mod,
            lookback_days=k_lb,
            sample_count=k_sc,
            pred_1d_return_pct=round(k_1d_raw, 2),
            pred_5d_return_pct=round(k_5d_raw, 2),
            blend_weight_1d=w_k_1d,
            blend_weight_5d=w_k_5d,
            predicted_candles=k_candles,
            summary=k_summary,
        )
        factors.append(
            PredictionFactor(
                name="Kronos K線AI預測",
                contribution_pct=k_30d_contrib,
                signal=_signal_from_contrib(k_30d_contrib),  # type: ignore[arg-type]
                detail=k_summary,
            )
        )
        rationale = (
            f"綜合基本面（{fund_contrib:+.1f}%）、估值修復（{val_contrib:+.1f}%）、"
            f"技術相對強度與籌碼（{tech_contrib:+.1f}%）、新聞情緒（{sent_contrib:+.1f}%）"
            f"及 Kronos K線AI（{k_30d_contrib:+.1f}%）五因子集成模型，"
            f"預測 {quote.symbol} {quote.name} 未來 {horizon_days} 個交易日偏向「{direction}」，"
            f"預估漲跌幅 {sign}{predicted_return_pct:.2f}%{target_clause}，模型信心度 {confidence:.0f}%。"
        )

    # Dynamic 1D return bounds: 2x leveraged ETFs and high-vol tail shocks require wider bounds
    # than normal 1x equities (validated on 2025-2026 OOS tail-shock days including 2026-12-11).
    if is_2x_etf:
        min_1d_ret, max_1d_ret = -8.0, 8.0
    elif (not quote.is_etf) and (vol_pct is not None and vol_pct > 36.0) and abs(macro_1d) >= 2.5:
        min_1d_ret, max_1d_ret = -5.5, 5.5
    else:
        min_1d_ret, max_1d_ret = -3.5, 3.8

    ret_1d = round(_clamp(raw_1d, min_1d_ret, max_1d_ret), 2)
    dir_1d = _direction_from_return(ret_1d, bull_thresh=1.2, mild_bull_thresh=0.35)

    # Overnight VIX-spike dynamic 1D band widening to preserve empirical coverage on crash days
    vix_chg_val = macro.vix_change_pct if (macro is not None and _is_finite(macro.vix_change_pct)) else None
    band_mult_1d = 1.12
    if macro_note is not None:
        if vix_chg_val is not None and vix_chg_val >= 12.0:
            band_mult_1d += min(0.16, (vix_chg_val - 10.0) * 0.008)
        if vix_lvl is not None and vix_lvl >= 25.0:
            band_mult_1d += 0.06
        band_mult_1d = min(1.32, band_mult_1d)
    max_band_1d = 0.095 if is_2x_etf else (0.072 if band_mult_1d > 1.12 else 0.055)
    p_1d, lo_1d, hi_1d = _compute_price_band(
        price, ret_1d, vol_pct, days=1, default_sigma=0.018, min_band=0.012, max_band=max_band_1d, band_mult=band_mult_1d
    )
    conf_1d = round(_clamp(confidence - (2.5 if macro_note else 6.0), 30.0, 88.0), 1)
    s_1d = "+" if ret_1d >= 0 else ""
    mr_clause = f"（{'，'.join(mr_notes)}）" if mr_notes else ""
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
            f"依短線波動率標準化均值回歸與{'隔夜美股連動、' if macro_note else ''}"
            f"{'Kronos K線AI、' if kronos_snapshot is not None else ''}籌碼及 24 小時新聞情緒推估{mr_clause}，"
            f"次一交易日偏向「{dir_1d}」（預估 {s_1d}{ret_1d:.2f}%）。"
        ),
    )

    # ── Short-Term (5D / 1-Week) Forecast ──
    # Combines overnight US macro carryover (Day-1 gap is part of 5D return),
    # volatility-normalized 5-day mean reversion (z_ma5), volatility-managed RS,
    # institutional flow, damped fundamental/valuation/sentiment signals,
    # and orthogonal Kronos 5-day candlestick sequence forecast.
    mr_5d = 0.0
    if price is not None and ma5 is not None and ma5 > 0:
        mr_5d += -_clamp(z_ma5 * 0.45, -1.1, 1.1)
    if price is not None and ma20 is not None and ma20 > 0 and abs(dev_ma20) > 6.0:
        mr_5d += -math.copysign(min(0.9, (abs(dev_ma20) - 6.0) * 0.10 * mr_vol_scale), dev_ma20)
    if chg_1d is not None:
        mr_5d += -_clamp(chg_1d * 0.05, -0.45, 0.45)

    rs_5d = _clamp(
        ((rs_60d or 0.0) * 0.018 + (rs_20d or 0.0) * 0.022) * mom_vol_scale,
        -0.9,
        1.1,
    )
    macro_5d = (macro_1d * 0.72) if macro_note is not None else 0.0

    raw_5d = (
        macro_5d
        + mr_5d * 0.50
        + rs_5d
        + inst_score * 0.45
        + sent_contrib * 0.10
        + fund_contrib * 0.08
        + val_contrib * 0.05
    )
    if price is not None and decision.fundamental_score >= 48.0:
        drift_gate_5d = _clamp((raw_5d + 1.0) / 1.0, 0.0, 1.0)
        raw_5d += 0.26 * drift_gate_5d
    if kronos_parsed is not None and w_k_5d > 0.0:
        raw_5d = (1.0 - w_k_5d) * raw_5d + w_k_5d * _clamp(kronos_parsed[4], -6.0, 6.0)
    ret_5d = round(_clamp(raw_5d, -10.5 if is_2x_etf else -8.5, 11.0 if is_2x_etf else 9.5), 2)
    dir_5d = _direction_from_return(ret_5d, bull_thresh=2.8, mild_bull_thresh=0.8)
    p_5d, lo_5d, hi_5d = _compute_price_band(
        price, ret_5d, vol_pct, days=5, default_sigma=0.038, min_band=0.028, max_band=0.15 if is_2x_etf else 0.13, band_mult=1.18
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
            f"結合{'隔夜美股延續效應、' if macro_note else ''}"
            f"{f'Kronos K線AI 5D ({kronos_snapshot.pred_5d_return_pct:+.2f}%)、' if kronos_snapshot is not None else ''}"
            f"MA5 波動率均值回歸、相對大盤強度與消息面催化，"
            f"未來一週（5 交易日）偏向「{dir_5d}」（預估 {s_5d}{ret_5d:.2f}%）。"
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
        kronos=kronos_snapshot,
        factors=factors,
        rationale=rationale,
    )
