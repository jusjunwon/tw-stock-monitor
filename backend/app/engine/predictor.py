from __future__ import annotations

import math
from typing import Any

from app.config import get_benchmarks_for_symbol
from app.models import (
    DecisionOutput,
    HorizonForecast,
    KronosForecastSnapshot,
    MetricAnalysis,
    NewsItem,
    PredictionDirection,
    PredictionFactor,
    QuoteSnapshot,
    RawFinancialMetrics,
    StockPrediction,
)


def _is_finite(value: float | None) -> bool:
    return value is not None and not isinstance(value, bool) and math.isfinite(value)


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


FINANCIAL_SECTOR_KEYWORDS = ("金融", "金控", "銀行", "保險")
NON_FIN_DEFENSIVE_KEYWORDS = ("電信", "食品", "傳產", "民生", "零售", "通路")
DEFENSIVE_SECTOR_KEYWORDS = FINANCIAL_SECTOR_KEYWORDS + NON_FIN_DEFENSIVE_KEYWORDS


def _classify_sector_flags(quote: QuoteSnapshot) -> tuple[bool, bool, bool, bool]:
    """Return (is_financial, is_pure_bank, is_non_fin_defensive, is_defensive)."""
    if quote.is_etf:
        return False, False, False, False
    sec = quote.sector or ""
    is_fin = any(kw in sec for kw in FINANCIAL_SECTOR_KEYWORDS)
    is_pure_bank = is_fin and ("保險" not in sec)
    is_nf_def = (not is_fin) and any(kw in sec for kw in NON_FIN_DEFENSIVE_KEYWORDS)
    return is_fin, is_pure_bank, is_nf_def, (is_fin or is_nf_def)


def _compute_overnight_macro_1d(
    quote: QuoteSnapshot,
    vol_pct: float | None = None,
) -> tuple[float, str | None]:
    """
    Compute empirically calibrated volatility-adaptive sector-beta overnight US market & bond/FX impulse
    (^GSPC, ^SOX, TSM ADR, ^VIX, ^TNX 10Y yield bps, USD/TWD FX) for Taiwan's next trading day.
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
    tnx_d1_bp = macro.us_10y_change_bp if _is_finite(macro.us_10y_change_bp) else None
    twd_r1 = macro.usd_twd_change_pct if _is_finite(macro.usd_twd_change_pct) else None
    if (
        spx is None
        and sox is None
        and tsm is None
        and vix_chg is None
        and tnx_d1_bp is None
        and twd_r1 is None
    ):
        return 0.0, None

    sym = quote.symbol.upper()
    is_2x_etf = quote.is_etf and sym.endswith("L")
    is_tsmc = sym == "2330"
    is_fin, _is_bank, is_nf_def, _is_defensive = _classify_sector_flags(quote)
    valid_vol = vol_pct if (_is_finite(vol_pct) and vol_pct is not None and vol_pct > 0) else None

    # In-sample (2022-2025.01) Ridge/OLS-calibrated sector-specific betas with volatility scaling
    # including incremental US 10Y Treasury yield discount-rate shock (-0.008%/bp controlling for SOX/TSM/SPX):
    if is_2x_etf:
        w_spx, w_sox, w_tsm, w_vix, w_tnx, w_fx = 0.04, 0.30, 0.25, -0.058, -0.014, -0.14
        vol_scale = 1.0
        macro_cap = 7.5
    elif is_tsmc:
        w_spx, w_sox, w_tsm, w_vix, w_tnx, w_fx = 0.03, 0.20, 0.32, -0.016, -0.008, -0.08
        vol_scale = 1.0
        macro_cap = 5.0
    elif quote.is_etf:
        w_spx, w_sox, w_tsm, w_vix, w_tnx, w_fx = 0.03, 0.17, 0.20, -0.026, -0.008, -0.08
        vol_scale = 1.0
        macro_cap = 4.5
    elif is_nf_def:
        # Domestic telecom/consumer defensives have minimal US semiconductor ADR transmission
        w_spx, w_sox, w_tsm, w_vix, w_tnx, w_fx = 0.08, 0.00, 0.00, -0.010, -0.002, -0.02
        vol_scale = _clamp(((valid_vol or 16.0) / 16.0) ** 0.45, 0.70, 1.25)
        macro_cap = 2.0
    elif is_fin:
        w_spx, w_sox, w_tsm, w_vix, w_tnx, w_fx = 0.16, 0.03, 0.03, -0.024, -0.005, -0.05
        vol_scale = _clamp(((valid_vol or 22.0) / 22.0) ** 0.50, 0.72, 1.40)
        macro_cap = 4.0
    else:
        w_spx, w_sox, w_tsm, w_vix, w_tnx, w_fx = 0.00, 0.25, 0.055, -0.030, -0.008, -0.07
        vol_scale = _clamp(((valid_vol or 32.0) / 32.0) ** 0.50, 0.72, 1.38)
        macro_cap = 5.2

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
    if tnx_d1_bp is not None:
        contrib += w_tnx * _clamp(tnx_d1_bp, -25.0, 25.0)
        if abs(tnx_d1_bp) >= 6.0:
            parts.append(f"美債10Y {tnx_d1_bp:+.0f}bp")
    if twd_r1 is not None and abs(twd_r1) >= 0.25:
        contrib += w_fx * _clamp(twd_r1, -1.5, 1.5)
        if abs(twd_r1) >= 0.40:
            parts.append(f"美元/台幣 {twd_r1:+.2f}%")

    clamped = _clamp(contrib * vol_scale, -macro_cap, macro_cap)
    note = f"隔夜美股（{'／'.join(parts)}）" if parts else None
    return clamped, note


def _compute_institutional_flow_signal(quote: QuoteSnapshot) -> tuple[float, str | None]:
    """
    Compute Taiwan institutional investor flow signal (三大法人買賣超 T86).
    Uses net institutional shares / daily volume ratio, Investment Trust (投信)
    alignment confirmation, and Foreign + Trust resonance / heavy foreign outflow guards.
    """
    flow = quote.institutional_flow
    if flow is None or flow.total_net_shares is None:
        return 0.0, None

    denom = quote.volume if (quote.volume is not None and quote.volume > 0) else quote.avg_volume_20d
    ratio = flow.net_volume_ratio if _is_finite(flow.net_volume_ratio) else None
    if ratio is None and denom and denom > 0:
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

    # Domestic Investment Trust (投信) confirmation & Foreign-Trust (土洋) resonance
    has_trust = flow.trust_net_shares is not None and _is_finite(float(flow.trust_net_shares))
    has_foreign = flow.foreign_net_shares is not None and _is_finite(float(flow.foreign_net_shares))
    if has_trust and flow.total_net_shares != 0:
        if flow.trust_net_shares > 0 and flow.total_net_shares > 0:  # type: ignore[operator]
            score += 0.25
            notes.append("投信同步加碼")
        elif flow.trust_net_shares < 0 and flow.total_net_shares < 0:  # type: ignore[operator]
            score -= 0.25
            notes.append("投信同步調節")

    if has_foreign and denom and denom > 0:
        f_ratio = _clamp(float(flow.foreign_net_shares) / denom, -1.0, 1.0)  # type: ignore[arg-type]
        if (
            has_trust
            and flow.foreign_net_shares > 0  # type: ignore[operator]
            and flow.trust_net_shares > 0  # type: ignore[operator]
            and ratio >= 0.05
        ):
            score += _clamp((ratio - 0.04) * 1.2, 0.0, 0.18)
            notes.append("土洋法人同買")
        elif f_ratio <= -0.12:
            # Heavy foreign capital outflow dominates large-cap Taiwan equities even if domestic funds nibble
            score += _clamp((f_ratio + 0.12) * 1.5, -0.35, 0.0)
            if "外資大舉調節" not in notes:
                notes.append(f"外資賣超佔量 {abs(f_ratio) * 100:.1f}%")

    clamped = round(_clamp(score, -1.6, 1.6), 2)
    return clamped, ("、".join(notes) if notes else None)


def _compute_monetary_rate_fx_context(
    quote: QuoteSnapshot,
    raw_metrics: RawFinancialMetrics,
    decision: DecisionOutput,
) -> tuple[float, list[str], str | None]:
    """
    Compute medium-term (30D) monetary policy, bond-yield velocity (Bernanke-Kuttner 2005),
    and open-economy USD/TWD capital-flow (Uncovered Interest Parity / FINI flow) signal.
    Gracefully returns (0.0, [], None) when rate/FX telemetry is absent.
    """
    macro = quote.overnight_macro
    if macro is None:
        return 0.0, [], None

    tnx_lvl = macro.us_10y_yield if _is_finite(macro.us_10y_yield) else None
    tnx_d20 = macro.us_10y_20d_change_bp if _is_finite(macro.us_10y_20d_change_bp) else None
    tnx_d60 = macro.us_10y_60d_change_bp if _is_finite(macro.us_10y_60d_change_bp) else None
    irx_lvl = macro.us_3m_yield if _is_finite(macro.us_3m_yield) else None
    irx_d60 = macro.us_3m_60d_change_bp if _is_finite(macro.us_3m_60d_change_bp) else None
    twd_spot = macro.usd_twd if _is_finite(macro.usd_twd) else None
    twd_r20 = macro.usd_twd_20d_change_pct if _is_finite(macro.usd_twd_20d_change_pct) else None
    tw_rate = macro.tw_policy_rate_pct if _is_finite(macro.tw_policy_rate_pct) else None
    cbc_bp = macro.cbc_rate_change_bp if _is_finite(macro.cbc_rate_change_bp) else None

    if all(
        v is None
        for v in (tnx_lvl, tnx_d20, tnx_d60, irx_lvl, irx_d60, twd_spot, twd_r20, tw_rate, cbc_bp)
    ):
        return 0.0, [], None

    sym = quote.symbol.upper()
    is_2x_etf = quote.is_etf and sym.endswith("L")
    is_fin, is_pure_bank, is_nf_def, _is_def = _classify_sector_flags(quote)
    is_insurer_fin = is_fin and (not is_pure_bank)

    contrib = 0.0
    notes: list[str] = []
    summary_parts: list[str] = []

    # 1. Global bond-yield velocity & Fed short-rate tightening impulse
    has_vel = (tnx_d60 is not None) or (tnx_d20 is not None) or (irx_d60 is not None)
    yield_vel_bp = (
        0.65 * (tnx_d60 or 0.0)
        + 0.35 * (tnx_d20 or 0.0)
        + 0.25 * max(0.0, (irx_d60 or 0.0) - 10.0)
    )
    if has_vel:
        if yield_vel_bp > 15.0:
            # Pure banks & telecom/consumer defensives withstand US yield spikes best;
            # life-insurance holdings (保險) & long-duration tech/2x ETFs face bond/DCF valuation pressure.
            vel_scale = (
                1.35
                if is_2x_etf
                else (0.45 if is_nf_def else (0.60 if is_pure_bank else (1.05 if is_insurer_fin else 1.0)))
            )
            drag = _clamp((yield_vel_bp - 15.0) * 0.020 * vel_scale, 0.0, 2.0)
            contrib -= drag
            if drag >= 0.30:
                notes.append(f"美債殖利率上衝壓抑折現評價 (-{drag:.2f}%)")
        elif yield_vel_bp < -20.0 and (tnx_lvl is None or tnx_lvl >= 3.2):
            ease_scale = 1.25 if is_2x_etf else (0.65 if is_nf_def else 1.0)
            boost = _clamp((-yield_vel_bp - 20.0) * 0.011 * ease_scale, 0.0, 0.95)
            contrib += boost
            if boost >= 0.30:
                notes.append(f"美債殖利率回落舒緩估值 (+{boost:.2f}%)")

    # 1b. Sustained restrictive global risk-free rate hurdle (^TNX > 4.75%, ERP & duration compression for non-financials)
    if tnx_lvl is not None and tnx_lvl > 4.75 and not is_fin:
        lvl_scale = 1.35 if is_2x_etf else (0.35 if is_nf_def else 1.0)
        lvl_drag = _clamp((tnx_lvl - 4.75) * 2.8 * lvl_scale, 0.0, 1.65)
        contrib -= lvl_drag
        if lvl_drag >= 0.28:
            notes.append(f"美債10Y處 {tnx_lvl:.2f}% 限制性高利率區間壓抑評價 (-{lvl_drag:.2f}%)")

    # 2. Open-economy USD/TWD 20D capital flow (rising USD/TWD = TWD depreciation = FINI outflow headwind)
    if twd_r20 is not None:
        fx_mag = max(0.0, abs(twd_r20) - 0.40)
        if fx_mag > 0.0:
            fx_scale = 1.25 if is_2x_etf else (0.65 if is_nf_def else 1.0)
            fx_adj = -math.copysign(_clamp(fx_mag * 0.16 * fx_scale, 0.0, 0.85), twd_r20)
            contrib += fx_adj
            if fx_adj <= -0.20:
                notes.append(f"台幣近20日貶值 {twd_r20:+.1f}% 留意國際資金匯出")
            elif fx_adj >= 0.20:
                notes.append(f"台幣近20日升值 {abs(twd_r20):.1f}% 有利外資回流")

    # 3. Domestic Taiwan CBC policy rate hike / cut sector transmission
    yield_spike_damp = _clamp(1.0 - max(0.0, (tnx_d20 or 0.0) - 10.0) / 25.0, 0.0, 1.0)
    if cbc_bp is not None and abs(cbc_bp) > 0.5:
        if cbc_bp > 0:
            if is_fin:
                cbc_adj = _clamp(cbc_bp * 0.024, 0.0, 0.50) * yield_spike_damp
                contrib += cbc_adj
                if cbc_adj >= 0.15:
                    notes.append("台灣央行升息助益金融利差")
            elif is_2x_etf:
                cbc_adj = -_clamp(cbc_bp * 0.034, 0.0, 0.70)
                contrib += cbc_adj
                notes.append("央行升息墊高槓桿期貨融資成本")
            else:
                best_yoy = max(
                    raw_metrics.monthly_revenue_yoy if _is_finite(raw_metrics.monthly_revenue_yoy) else -999.0,  # type: ignore[arg-type]
                    raw_metrics.revenue_yoy if _is_finite(raw_metrics.revenue_yoy) else -999.0,  # type: ignore[arg-type]
                )
                # Verified high-growth AI exporters absorb preventive hikes better than low-growth/high-multiple names
                slope = 0.010 if (decision.fundamental_score >= 68.0 and best_yoy >= 35.0) else 0.018
                cbc_adj = -_clamp(cbc_bp * slope, 0.0, 0.45)
                contrib += cbc_adj
                if abs(cbc_adj) >= 0.15:
                    notes.append("央行預防性升息微幅收斂資金評價")
        else:
            # Rate-cut cycle eases discount rates
            cbc_ease = _clamp(abs(cbc_bp) * (0.008 if is_fin else 0.016), 0.0, 0.55)
            contrib += cbc_ease

    # 4. US Treasury Yield-Curve Slope (10Y - 3M, Estrella & Mishkin 1998) for bank NIM & macro cycle
    yc_slope = (tnx_lvl - irx_lvl) if (tnx_lvl is not None and irx_lvl is not None) else None
    if yc_slope is not None and is_fin:
        if yc_slope > 0.30:
            yc_adj = _clamp((yc_slope - 0.30) * 0.30, 0.0, 0.30)
            contrib += yc_adj
            if yc_adj >= 0.15:
                notes.append(f"美債殖利率曲線正斜率 (+{yc_slope:.2f}%) 有利銀行利差")
        elif yc_slope < -0.25:
            yc_adj = -_clamp((-yc_slope - 0.25) * 0.30, 0.0, 0.30)
            contrib += yc_adj
            if yc_adj <= -0.15:
                notes.append(f"美債殖利率曲線倒掛 ({yc_slope:+.2f}%) 壓抑金融利差")

    # Build human-readable macro & central-bank rate summary banner
    if tw_rate is not None:
        if cbc_bp is not None and cbc_bp > 0:
            summary_parts.append(f"台灣央行重貼現率 {tw_rate:.3f}%（升息 {cbc_bp:+.1f}bp 半碼・預防性抗通膨）")
        elif cbc_bp is not None and cbc_bp < 0:
            summary_parts.append(f"台灣央行重貼現率 {tw_rate:.3f}%（降息 {cbc_bp:+.1f}bp）")
        else:
            summary_parts.append(f"台灣央行重貼現率 {tw_rate:.3f}%")
    if tnx_lvl is not None:
        d20_txt = f"（近20日 {tnx_d20:+.0f}bp）" if tnx_d20 is not None else ""
        summary_parts.append(f"美債10Y殖利率 {tnx_lvl:.2f}%{d20_txt}")
    if irx_lvl is not None:
        summary_parts.append(f"美3M短率 {irx_lvl:.2f}%")
    if yc_slope is not None:
        summary_parts.append(f"美債利差(10Y-3M) {yc_slope:+.2f}%")
    if twd_spot is not None:
        fx20_txt = f"（20日 {twd_r20:+.2f}%）" if twd_r20 is not None else ""
        summary_parts.append(f"美元/台幣 {twd_spot:.2f}{fx20_txt}")

    if summary_parts:
        if is_fin:
            transmission = "金融族群受惠存放款利差 (NIM) 與高利率再投資收益支撐"
        elif is_2x_etf:
            transmission = "高利率與高波動環境下須留意 2 倍槓桿期貨融資成本與波動耗損"
        elif is_nf_def:
            transmission = "內需防禦與高息標的於升息震盪期具低 Beta 避險韌性"
        else:
            transmission = "高利率環境依 DCF 股權久期折現率檢視本益比，資金聚焦實質營收獲利成長股"
        macro_summary = f"央行利率與總經傳導：{' ｜ '.join(summary_parts)} → {transmission}。"
    else:
        macro_summary = None

    return _clamp(contrib, -3.0, 1.5), notes, macro_summary


def _extract_fallback_technicals(
    quote: QuoteSnapshot,
) -> tuple[float | None, float | None, float | None, float | None, float | None, float | None, float | None]:
    """Use precomputed technicals on QuoteSnapshot, falling back to price_history if needed."""
    ma5 = quote.ma5 if (_is_finite(quote.ma5) and quote.ma5 > 0) else None  # type: ignore[operator]
    ma20 = quote.ma20 if (_is_finite(quote.ma20) and quote.ma20 > 0) else None  # type: ignore[operator]
    ma60 = quote.ma60 if (_is_finite(quote.ma60) and quote.ma60 > 0) else None  # type: ignore[operator]
    rsi_14 = quote.rsi_14 if _is_finite(quote.rsi_14) else None
    vol_pct = quote.volatility_pct if (_is_finite(quote.volatility_pct) and quote.volatility_pct > 0) else None  # type: ignore[operator]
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


def _extract_candle_microstructure(
    quote: QuoteSnapshot,
    price: float | None,
) -> tuple[float | None, float | None, float | None]:
    """
    Extract microstructure & volatility-regime features strictly from point-in-time OHLCV:
      - clv: Close Location Value ((C - L) - (H - C)) / (H - L) in [-1, +1] (closing-auction reversal)
      - vol_exp: beta-neutral vol20 / vol60 expansion ratio (French-Schwert-Stambaugh risk premium)
      - dd_52w: drawdown (%) from 52-week high (<= 0, De Bondt-Thaler quality-gated mean reversion)
    """
    clv: float | None = None
    ohlcv_closes: list[float] = []
    ohlcv_highs: list[float] = []
    for bar in quote.ohlcv_history:
        if not isinstance(bar, dict):
            continue
        c_raw = bar.get("close")
        h_raw = bar.get("high")
        l_raw = bar.get("low")
        if (
            isinstance(c_raw, (int, float))
            and not isinstance(c_raw, bool)
            and math.isfinite(float(c_raw))
            and float(c_raw) > 0
        ):
            ohlcv_closes.append(float(c_raw))
        if (
            isinstance(h_raw, (int, float))
            and not isinstance(h_raw, bool)
            and math.isfinite(float(h_raw))
            and float(h_raw) > 0
        ):
            ohlcv_highs.append(float(h_raw))

    if quote.ohlcv_history:
        last_bar = quote.ohlcv_history[-1]
        if isinstance(last_bar, dict):
            h_v = last_bar.get("high")
            l_v = last_bar.get("low")
            c_v = last_bar.get("close")
            if all(
                isinstance(x, (int, float))
                and not isinstance(x, bool)
                and math.isfinite(float(x))
                and float(x) > 0
                for x in (h_v, l_v, c_v)
            ):
                hf, lf, cf = float(h_v), float(l_v), float(c_v)  # type: ignore[arg-type]
                rng = hf - lf
                if rng > 1e-9:
                    clv = _clamp(((cf - lf) - (hf - cf)) / rng, -1.0, 1.0)

    # Prefer ohlcv_history closes, fallback to price_history closes for vol20 / vol60 ratio
    closes = ohlcv_closes
    if len(closes) < 61:
        ph_closes = [
            float(p["close"])
            for p in quote.price_history
            if isinstance(p, dict)
            and isinstance(p.get("close"), (int, float))
            and not isinstance(p.get("close"), bool)
            and math.isfinite(float(p["close"]))
            and float(p["close"]) > 0
        ]
        if len(ph_closes) > len(closes):
            closes = ph_closes

    vol_exp: float | None = None
    if len(closes) >= 61:
        rets = [
            (closes[i] - closes[i - 1]) / closes[i - 1]
            for i in range(len(closes) - 60, len(closes))
            if closes[i - 1] > 0
        ]
        if len(rets) >= 60:
            r20 = rets[-20:]
            m20 = sum(r20) / len(r20)
            v20 = math.sqrt(sum((r - m20) ** 2 for r in r20) / max(len(r20) - 1, 1))
            m60 = sum(rets) / len(rets)
            v60 = math.sqrt(sum((r - m60) ** 2 for r in rets) / max(len(rets) - 1, 1))
            if v60 > 1e-6:
                vol_exp = _clamp(v20 / v60, 0.35, 3.0)

    high_52w = (
        float(quote.high_52w)
        if (_is_finite(quote.high_52w) and quote.high_52w > 0)  # type: ignore[operator]
        else (max(ohlcv_highs) if len(ohlcv_highs) >= 60 else None)
    )
    dd_52w: float | None = None
    if price is not None and high_52w is not None and high_52w > 0:
        dd_52w = min(0.0, (price / high_52w - 1.0) * 100.0)

    return clv, vol_exp, dd_52w


def _compute_earnings_catalyst_signal(
    news: list[NewsItem] | None,
) -> tuple[float, str | None]:
    """
    Extract fresh (<=14d) earnings-call / MOPS filing / institutional target-price catalyst
    from structured NewsItem records. Gracefully returns (0.0, None) when news is absent.
    """
    if not news:
        return 0.0, None
    from app.engine.sentiment import RETAIL_FORUM_SOURCES, _item_authority_weight, _parse_published_ts

    timestamps = [_parse_published_ts(n.published_at) for n in news]
    valid_ts = [t for t in timestamps if t is not None]
    newest_ts = max(valid_ts) if valid_ts else None

    weighted_sum = 0.0
    total_w = 0.0
    for item, ts in zip(news, timestamps):
        if item.category not in ("法說會與季報", "專家觀點"):
            continue
        if any(f in f"{item.source} {item.title}" for f in RETAIL_FORUM_SOURCES):
            continue
        if not _is_finite(item.sentiment_score):
            continue
        recency_w = 1.0
        if newest_ts is not None:
            if ts is not None:
                age_days = max(0.0, (newest_ts - ts) / 86400.0)
                if age_days > 14.0:
                    continue
                recency_w = max(0.35, 0.5 ** (age_days / 5.0))
            else:
                # Undated / malformed timestamp gets conservative weight rather than outranking dated items
                recency_w = 0.50
        w = _item_authority_weight(item) * recency_w
        weighted_sum += float(item.sentiment_score) * w
        total_w += w

    if total_w <= 0.0:
        return 0.0, None

    avg_pol = weighted_sum / total_w
    contrib = round(_clamp(avg_pol * 1.15, -0.85, 0.95), 2)
    if contrib >= 0.30:
        return contrib, "近期法說會財報與法人目標價觀點偏多催化"
    if contrib <= -0.30:
        return contrib, "近期法說財測或法人評等偏空壓抑"
    return contrib, None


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
    news: list[NewsItem] | None = None,
) -> StockPrediction:
    """
    Pure-Python, zero-LLM-token multi-factor stock price forecast engine (1D / 5D / 30D).
    Synthesizes:
      1. Fundamental & Official MOPS Monthly Revenue Acceleration / PEAD (基本面與每月營收動能)
      2. Central-Bank Rate-Adjusted DCF Equity Duration, Bank NIM & Value-Trap Guard (多維估值修復)
      3. Volatility-Managed Trend, Relative Strength, TWSE T86 Dual-Flow, Monetary Yield-Velocity & 2X Vol-Drag (技術趨勢與籌碼)
      4. Authority-Weighted Earnings Call, Expert Research & Central-Bank News Sentiment (新聞情緒動能)
      5. Optional Pure-NumPy Kronos K-Line Foundation Model Ensemble (Kronos K線AI預測)
    """
    benchmarks = get_benchmarks_for_symbol(quote.symbol)
    price = quote.price if (_is_finite(quote.price) and quote.price > 0) else None  # type: ignore[operator]
    ma5, ma20, ma60, rsi_14, vol_pct, ret_20d, ret_60d = _extract_fallback_technicals(quote)
    clv, vol_exp, dd_52w = _extract_candle_microstructure(quote, price)
    sym_upper = quote.symbol.upper()
    is_2x_etf = quote.is_etf and sym_upper.endswith("L")
    is_fin, _is_pure_bank, is_nf_def, is_defensive = _classify_sector_flags(quote)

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

    # Monetary policy, bond-yield velocity & USD/TWD capital-flow context
    rate_fx_30d, rate_fx_notes, macro_rate_summary = _compute_monetary_rate_fx_context(
        quote, raw_metrics, decision
    )

    # ── Factor 1: Fundamental & Official MOPS Monthly Revenue Acceleration / PEAD (capped [-6.5%, +7.0%]) ──
    fund_delta = decision.fundamental_score - 50.0
    pead_contrib = 0.0
    pead_clause = ""
    if (not quote.is_etf) and (not is_fin) and _is_finite(raw_metrics.monthly_revenue_yoy):
        m_yoy = float(raw_metrics.monthly_revenue_yoy)  # type: ignore[arg-type]
        m_mom = float(raw_metrics.monthly_revenue_mom) if _is_finite(raw_metrics.monthly_revenue_mom) else 0.0  # type: ignore[arg-type]
        base_yoy = (
            float(raw_metrics.revenue_yoy)  # type: ignore[arg-type]
            if _is_finite(raw_metrics.revenue_yoy)
            else float(benchmarks.get("revenue_yoy", {}).get("ref", 10.0))
        )
        pead_raw = (
            (m_yoy - base_yoy) * 0.020
            + m_mom * 0.016
            + max(0.0, m_yoy - 35.0) * 0.008
            - max(0.0, -m_yoy - 3.0) * 0.022
        )
        pead_contrib = _clamp(pead_raw, -1.30, 1.50)
        ym_tag = f"{raw_metrics.monthly_revenue_ym} " if raw_metrics.monthly_revenue_ym else "最新"
        mom_tag = f"、月增 {m_mom:+.1f}%" if _is_finite(raw_metrics.monthly_revenue_mom) else ""
        if pead_contrib >= 0.35:
            pead_clause = f"此外 {ym_tag}單月營收年增 {m_yoy:+.1f}%{mom_tag}，營收動能加速強化盈餘支撐。"
        elif pead_contrib <= -0.35:
            pead_clause = f"惟 {ym_tag}單月營收年增 {m_yoy:+.1f}%{mom_tag}，短期拉貨動能趨緩。"

    fund_contrib = round(_clamp(fund_delta * 0.13 + pead_contrib, -6.5, 7.0), 2)
    if fund_contrib >= 2.0:
        fund_detail = f"基本面得分 {decision.fundamental_score:.1f}/100，獲利與營收成長動能強勁，支撐中期股價上修。{pead_clause}"
    elif fund_contrib <= -2.0:
        fund_detail = f"基本面得分 {decision.fundamental_score:.1f}/100，財報指標偏弱，壓抑中期評價表現。{pead_clause}"
    else:
        fund_detail = f"基本面得分 {decision.fundamental_score:.1f}/100，體質維持中性穩健水準。{pead_clause}"

    # ── Factor 2: Rate-Adjusted DCF Multi-Metric Valuation & Value-Trap Guard (capped [-4.8%, +5.2%]) ──
    pe_val = raw_metrics.pe_ratio if _is_finite(raw_metrics.pe_ratio) else None
    pe_ref = float(benchmarks.get("pe_ratio", {}).get("ref", 16.5))
    tnx_lvl = macro.us_10y_yield if (macro is not None and _is_finite(macro.us_10y_yield)) else None
    tnx_d20 = macro.us_10y_20d_change_bp if (macro is not None and _is_finite(macro.us_10y_20d_change_bp)) else None
    cbc_bp = macro.cbc_rate_change_bp if (macro is not None and _is_finite(macro.cbc_rate_change_bp)) else None
    tw_rate = macro.tw_policy_rate_pct if (macro is not None and _is_finite(macro.tw_policy_rate_pct)) else None

    # Gordon Growth / Fed Model DCF equity-duration fair P/E adjustment in restrictive rate regimes
    # Includes convex WACC stress when US 10Y Treasury approaches/exceeds 4.75%-5.0%
    rate_pe_haircut = 0.0
    if not is_fin:
        tnx_excess = max(0.0, tnx_lvl - 4.0) if tnx_lvl is not None else 0.0
        tnx_5pct_stress = max(0.0, tnx_lvl - 4.75) if tnx_lvl is not None else 0.0
        if decision.fundamental_score >= 70.0:
            tnx_5pct_stress *= 0.50
        cbc_pos = max(0.0, cbc_bp) if cbc_bp is not None else 0.0
        rate_pe_haircut = _clamp(tnx_excess * 0.042 + tnx_5pct_stress * 0.055 + cbc_pos * 0.0016, 0.0, 0.12)
    eff_pe_ref = pe_ref * (1.0 - rate_pe_haircut)

    val_contrib_raw = 0.0
    val_notes: list[str] = []
    if pe_val is not None and pe_val > 0 and eff_pe_ref > 0:
        # 18% partial mean-reversion toward rate-adjusted fair P/E
        pe_rev = _clamp(((eff_pe_ref - pe_val) / pe_val) * 100.0 * 0.18, -4.5, 4.8)

        # Novy-Marx (2013) & Asness et al. (2013) Value-Trap Guard:
        # Optical cheapness during gross-margin breakdown or MA20/MA60 downtrend + institutional dumping is discounted.
        trap_noted = False
        if pe_rev > 0.0 and not is_fin and not quote.is_etf:
            gm_low_raw = benchmarks.get("gross_margin", {}).get("low")
            gm_low = float(gm_low_raw) if (gm_low_raw is not None and float(gm_low_raw) > 0) else None
            gm_haircut = (
                _clamp(
                    (gm_low - float(raw_metrics.gross_margin)) / max(gm_low * 0.25, 2.0) * 0.30,  # type: ignore[arg-type]
                    0.0,
                    0.32,
                )
                if (_is_finite(raw_metrics.gross_margin) and gm_low is not None and float(raw_metrics.gross_margin) < gm_low)  # type: ignore[arg-type]
                else 0.0
            )
            distrib_haircut = (
                _clamp((-inst_score - 0.15) * 0.32, 0.0, 0.28)
                if (
                    price is not None
                    and ma20 is not None
                    and ma60 is not None
                    and price < ma20 < ma60
                    and inst_score < -0.15
                )
                else 0.0
            )
            total_trap_haircut = _clamp(gm_haircut + distrib_haircut, 0.0, 0.52)
            if total_trap_haircut >= 0.15:
                pe_rev *= 1.0 - total_trap_haircut
                trap_noted = True

        val_contrib_raw += pe_rev
        ref_note = (
            f"利率折現調整後基準 {eff_pe_ref:.1f}x"
            if rate_pe_haircut >= 0.02
            else f"參考基準 {pe_ref:.1f}x"
        )
        if pe_rev >= 1.5:
            val_notes.append(f"本益比 {pe_val:.1f}x 低於{ref_note}具修復空間")
        elif pe_rev <= -1.5:
            val_notes.append(f"本益比 {pe_val:.1f}x 高於{ref_note}留意高利率折現與獲利回吐")
        else:
            val_notes.append(f"本益比 {pe_val:.1f}x 接近{ref_note}")
        if trap_noted:
            val_notes.append("惟毛利率或法人趨勢承壓，已折減估值修復權重以防價值陷阱")

    # Banking / Financial NIM expansion under elevated policy rates (when US bond yields are not acutely crashing)
    if is_fin and ((cbc_bp is not None and cbc_bp > 0) or (tnx_lvl is not None and tnx_lvl >= 3.9)):
        yield_spike_damp = _clamp(1.0 - max(0.0, (tnx_d20 or 0.0) - 10.0) / 25.0, 0.0, 1.0)
        nim_bonus = _clamp(
            (max(0.0, cbc_bp or 0.0) * 0.026 + max(0.0, (tnx_lvl or 3.8) - 3.8) * 0.26)
            * yield_spike_damp,
            0.0,
            0.80,
        )
        if nim_bonus >= 0.15:
            val_contrib_raw += nim_bonus
            val_notes.append("央行升息與高利率環境有利存放款利差 (NIM) 擴張")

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
        elif pb > 6.0 and pe_val is not None and eff_pe_ref > 0 and pe_val > eff_pe_ref * 1.3:
            val_contrib_raw -= min(0.6, (pb - 6.0) * 0.12)

    val_contrib = round(_clamp(val_contrib_raw, -4.8, 5.2), 2)
    val_detail = (
        "、".join(val_notes) + "。"
        if val_notes
        else "暫無有效正值本益比與估值數據，估值修復因子以中性 0.0% 計入。"
    )

    # ── Factor 3: Volatility-Managed Technical Trend, Relative Strength, Institutional Flow & Rate/FX Regime ──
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

        # Empirical sector mean-reversion for non-financial defensives (電信/食品 corr(dev_ma20, fwd30) < 0)
        if is_nf_def:
            tech_contrib += _clamp(-dev_ma20 * 0.16, -1.10, 1.10)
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

    # Asymmetric broad TAIEX 60-day regime trend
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

    # VIX Volatility Risk Premium (contrarian 30D mean-reversion when fear spikes >= 20)
    vix_lvl = macro.vix_level if (macro is not None and _is_finite(macro.vix_level)) else None
    if vix_lvl is not None:
        if vix_lvl >= 20.0 and decision.fundamental_score >= 45.0:
            vix_bonus = min(2.4, (vix_lvl - 20.0) * 0.18)
            tech_contrib += vix_bonus
            if vix_lvl >= 22.0:
                trend_parts.append(f"VIX={vix_lvl:.1f} 恐慌溢價具中期修復空間")
        elif vix_lvl <= 13.5:
            tech_contrib -= 0.45

    # Beta-Neutral Stock-Specific Volatility Expansion Risk Premium (vol20 / vol60, French-Schwert-Stambaugh)
    if vol_exp is not None:
        if vol_exp > 1.12 and decision.fundamental_score >= 48.0:
            ve_bonus = min(1.8, (vol_exp - 1.12) * 2.4)
            tech_contrib += ve_bonus
            if ve_bonus >= 0.45:
                trend_parts.append("短線波動擴張具風險溢酬修復空間")
        elif vol_exp < 0.78:
            tech_contrib -= min(0.45, (0.78 - vol_exp) * 1.5)

    # Quality-Gated 52-Week High Drawdown Cushion (De Bondt & Thaler contrarian mean-reversion)
    if dd_52w is not None and dd_52w < -10.0 and decision.fundamental_score >= 50.0:
        dd_bonus = min(1.8, (-dd_52w - 10.0) * 0.08)
        tech_contrib += dd_bonus
        if dd_bonus >= 0.50:
            trend_parts.append(f"自52週高點回檔 {abs(dd_52w):.0f}% 具基本面支撐修復")

    # Monetary Yield-Velocity, CBC Rate Transmission & USD/TWD Capital-Flow Adjustment
    if rate_fx_30d != 0.0:
        tech_contrib += rate_fx_30d
    for r_note in rate_fx_notes:
        trend_parts.append(r_note)

    # Avellaneda & Zhang (2010) 2x Leveraged ETF Excess Volatility Whipsaw Decay & Futures Financing Drag
    lev_drag_30d = 0.0
    if is_2x_etf:
        sig_1x = (vol_val / 100.0) * 0.5
        excess_var = max(0.0, (sig_1x ** 2) - (0.23 ** 2))
        rf_excess = max(0.0, ((tw_rate or 2.0) - 1.5) / 100.0)
        lev_drag_30d = _clamp((excess_var + rf_excess) * (horizon_days / 252.0) * 100.0, 0.0, 2.50)
        if lev_drag_30d >= 0.15:
            tech_contrib -= lev_drag_30d
            trend_parts.append(f"2倍槓桿波動耗損與融資成本 (-{lev_drag_30d:.2f}%)")

    tech_contrib = round(_clamp(tech_contrib, -6.5, 6.5), 2)
    trend_signal = "、".join(trend_parts) if trend_parts else "量價趨勢中性觀望"
    tech_detail = f"技術與籌碼訊號：{trend_signal}。"

    # ── Factor 4: News, Earnings Call & Expert Sentiment Momentum (capped [-3.5%, +3.8%]) ──
    sent_delta = decision.sentiment_score - 50.0
    catalyst_30d, catalyst_note = _compute_earnings_catalyst_signal(news)
    sent_contrib = round(_clamp(sent_delta * 0.06 + catalyst_30d, -3.5, 3.8), 2)
    cat_clause = f"（{catalyst_note}）" if catalyst_note else ""
    if sent_contrib >= 1.0:
        sent_detail = f"新聞與專家情緒得分 {decision.sentiment_score:.1f}/100，法說催化與法人觀點偏多{cat_clause}。"
    elif sent_contrib <= -1.0:
        sent_detail = f"新聞與專家情緒得分 {decision.sentiment_score:.1f}/100，負面消息或總經緊縮壓抑短線買盤{cat_clause}。"
    else:
        sent_detail = f"新聞與專家情緒得分 {decision.sentiment_score:.1f}/100，市場消息面維持中性{cat_clause}。"

    # ── Optional Kronos K-line Foundation Model Signal ──
    kronos_parsed = _extract_kronos_inputs(kronos_forecast)
    k_30d_contrib = 0.0
    if kronos_parsed is not None:
        _k_mod, _k_lb, _k_sc, _k_1d_raw, _k_5d_raw, _k_candles = kronos_parsed
        # Damped medium-term K-line trajectory confirmation
        k_30d_contrib = round(_clamp(_k_5d_raw * 0.12, -0.8, 0.8), 2)

    # ── Total Predicted 30-Trading-Day Return (%) with Bayesian Shrinkage (0.78x) ──
    raw_total = (fund_contrib + val_contrib + tech_contrib + sent_contrib) * 0.78 + k_30d_contrib
    # Modest long-run equity drift (smoothly ramped to avoid cliff discontinuity and damped in restrictive ^TNX > 4.75% regimes)
    tnx_drift_damp = _clamp(1.0 - max(0.0, (tnx_lvl or 0.0) - 4.75) / 0.30, 0.0, 1.0)
    not_bear_breakdown = (ma60 is None) or (price is None) or (price >= ma60 * 0.95)
    if (
        price is not None
        and decision.fundamental_score >= 48.0
        and (not_bear_breakdown or (vix_lvl is not None and vix_lvl >= 24.0))
    ):
        drift_gate_30d = _clamp((raw_total + 2.0) / 2.0, 0.0, 1.0) * tnx_drift_damp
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
    rate_clause = "（已納入央行利率與債匯折現評估）" if macro_rate_summary else ""
    rationale = (
        f"綜合基本面（{fund_contrib:+.1f}%）、估值修復（{val_contrib:+.1f}%）、"
        f"技術相對強度與籌碼（{tech_contrib:+.1f}%）與新聞情緒（{sent_contrib:+.1f}%）四因子模型{rate_clause}，"
        f"預測 {quote.symbol} {quote.name} 未來 {horizon_days} 個交易日偏向「{direction}」，"
        f"預估漲跌幅 {sign}{predicted_return_pct:.2f}%{target_clause}，模型信心度 {confidence:.0f}%。"
    )

    # ── Tomorrow (1D) Forecast ──
    mr_1d = 0.0
    mr_notes: list[str] = []
    macro_1d, macro_note = _compute_overnight_macro_1d(quote, vol_pct=vol_pct)
    if macro_note:
        mr_notes.append(macro_note)

    z_1d = 0.0
    if chg_1d is not None:
        z_1d = chg_1d / max(sigma_1d, 0.8)
        mr_1d += -_clamp(chg_1d * 0.035, -0.45, 0.45)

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
        mr_1d += -_clamp(z_ma5 * 0.14, -0.38, 0.38)

    if rsi_14 is not None:
        if rsi_14 <= 35.0:
            mr_1d += _clamp((37.0 - rsi_14) * 0.015, 0.0, 0.22)
        elif rsi_14 >= 72.0:
            mr_1d -= _clamp((rsi_14 - 70.0) * 0.015, 0.0, 0.22)

    if inst_note:
        mr_notes.append(inst_note)
    if cbc_bp is not None and cbc_bp > 0:
        mr_notes.append(f"央行升息 {cbc_bp:+.1f}bp")

    drift_1d = (
        0.04
        if (price is not None and decision.fundamental_score >= 48.0 and not_bear_breakdown)
        else 0.0
    )
    rate_1d_nudge = _clamp(rate_fx_30d * 0.04, -0.10, 0.08)
    catalyst_1d_nudge = _clamp(catalyst_30d * 0.25, -0.22, 0.22)

    # Intraday Close Location Value (CLV) closing-auction liquidity reversal (consistent across 2022-2026)
    clv_1d = 0.0
    if clv is not None:
        vol_amp = _clamp(1.0 + max(0.0, vol_ratio - 1.25) * 0.20, 1.0, 1.25)
        clv_1d = _clamp(-clv * 0.22 * vol_amp, -0.28, 0.28)
        if clv >= 0.75 and vol_ratio >= 1.25:
            mr_notes.append("收盤逼近當日高點留意短線獲利調節")
        elif clv <= -0.75 and vol_ratio >= 1.25:
            mr_notes.append("爆量長上影/收低釋放短線超賣反彈")

    if macro_note is not None:
        # Cross-market lead-lag de-duplication: US TSM ADR / SOX already prices part of Taipei's prior daytime move
        overlap_k = 0.18 if (quote.is_etf or sym_upper == "2330") else (0.08 if is_defensive else 0.04)
        overlap_dedup = _clamp(z_1d * overlap_k, -0.75, 0.75)
        raw_1d = (
            macro_1d
            - overlap_dedup
            + mr_1d * 0.35
            + clv_1d
            + inst_score * 0.20
            + sent_contrib * 0.03
            + catalyst_1d_nudge
            + fund_contrib * 0.015
            + drift_1d
            + rate_1d_nudge
        )
        # Same-sign gap-up exhaustion damping when Taiwan already surged strongly before a bullish US cue
        if raw_1d > 1.0 and chg_1d is not None and chg_1d > 1.5:
            exhaustion_1d = _clamp((chg_1d - 1.5) * 0.06 * min(1.0, raw_1d / 2.0), 0.0, 0.35)
            raw_1d -= exhaustion_1d
            if exhaustion_1d >= 0.12:
                mr_notes.append("前日大漲後隔夜追高易逢獲利了結")
    else:
        raw_1d = (
            mr_1d * 0.38
            + clv_1d
            + inst_score * 0.20
            + sent_contrib * 0.03
            + catalyst_1d_nudge
            + fund_contrib * 0.015
            + drift_1d
            + rate_1d_nudge
        )

    # Empirical downside tail concavity calibration (prevents overshooting on sharp crash days; scaled 2x for 2x ETFs)
    downside_knee = -4.4 if is_2x_etf else -2.2
    if raw_1d < downside_knee:
        raw_1d = downside_knee + (raw_1d - downside_knee) * 0.72

    # Regime-gated Kronos 1D ensemble blend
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
            f"及 Kronos K線AI（{k_30d_contrib:+.1f}%）五因子集成模型{rate_clause}，"
            f"預測 {quote.symbol} {quote.name} 未來 {horizon_days} 個交易日偏向「{direction}」，"
            f"預估漲跌幅 {sign}{predicted_return_pct:.2f}%{target_clause}，模型信心度 {confidence:.0f}%。"
        )

    # Dynamic 1D return bounds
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
        price,
        ret_1d,
        vol_pct,
        days=1,
        default_sigma=0.018,
        min_band=0.012,
        max_band=max_band_1d,
        band_mult=band_mult_1d,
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
            f"{'Kronos K線AI、' if kronos_snapshot is not None else ''}籌碼、利率環境及 24 小時新聞情緒推估{mr_clause}，"
            f"次一交易日偏向「{dir_1d}」（預估 {s_1d}{ret_1d:.2f}%）。"
        ),
    )

    # ── Short-Term (5D / 1-Week) Forecast ──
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
    def_5d = _clamp(-dev_ma20 * 0.04, -0.30, 0.30) if is_nf_def else 0.0
    clv_5d = _clamp(-clv * 0.34, -0.38, 0.38) if clv is not None else 0.0
    ve_5d = (
        _clamp((vol_exp - 1.15) * 0.60, 0.0, 0.45)
        if (vol_exp is not None and vol_exp > 1.15 and decision.fundamental_score >= 48.0)
        else 0.0
    )
    catalyst_5d = _clamp(catalyst_30d * 0.45, -0.40, 0.40)

    raw_5d = (
        macro_5d
        + mr_5d * 0.50
        + clv_5d
        + ve_5d
        + rs_5d
        + inst_score * 0.45
        + sent_contrib * 0.10
        + catalyst_5d
        + fund_contrib * 0.08
        + val_contrib * 0.05
        + rate_fx_30d * 0.28
        - lev_drag_30d * 0.18
        + def_5d
    )
    if price is not None and decision.fundamental_score >= 48.0:
        drift_gate_5d = _clamp((raw_5d + 1.0) / 1.0, 0.0, 1.0) * tnx_drift_damp
        raw_5d += 0.26 * drift_gate_5d
    if kronos_parsed is not None and w_k_5d > 0.0:
        raw_5d = (1.0 - w_k_5d) * raw_5d + w_k_5d * _clamp(kronos_parsed[4], -6.0, 6.0)
    ret_5d = round(_clamp(raw_5d, -10.5 if is_2x_etf else -8.5, 11.0 if is_2x_etf else 9.5), 2)
    dir_5d = _direction_from_return(ret_5d, bull_thresh=2.8, mild_bull_thresh=0.8)
    p_5d, lo_5d, hi_5d = _compute_price_band(
        price,
        ret_5d,
        vol_pct,
        days=5,
        default_sigma=0.038,
        min_band=0.028,
        max_band=0.15 if is_2x_etf else 0.13,
        band_mult=1.18,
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
            f"MA5 波動率均值回歸、相對大盤強度、利率籌碼與消息面催化，"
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
        macro_rate_summary=macro_rate_summary,
        factors=factors,
        rationale=rationale,
    )
