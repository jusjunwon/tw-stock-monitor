from __future__ import annotations

import argparse
import math
import pickle
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

import httpx
import numpy as np
import pandas as pd
import yfinance as yf

from app.config import KNOWN_TICKERS, LARGE_CAP_UNIVERSE, compute_decayed_cbc_change_bp
from app.engine.predictor import generate_prediction
from app.models import (
    DecisionOutput,
    EvidenceItem,
    OvernightMacroSnapshot,
    QuoteSnapshot,
    RawFinancialMetrics,
)
from app.providers.market_data import HTTP_HEADERS, TWSE_MI_INDEX_URL, _safe_float, _safe_int

DEFAULT_CACHE_PATH = BACKEND_ROOT / "data" / "backtest_cache.pkl"
REQUIRED_MACROS = ["^GSPC", "^SOX", "TSM", "^VIX", "^TWII", "^TNX", "^IRX", "TWD=X"]

# Official historical Taiwan Central Bank (CBC) rediscount rate decisions (point-in-time, zero look-ahead)
CBC_POLICY_SCHEDULE: list[tuple[pd.Timestamp, float, float]] = [
    (pd.Timestamp("2020-03-19"), 1.125, -25.0),
    (pd.Timestamp("2022-03-17"), 1.375, 25.0),
    (pd.Timestamp("2022-06-16"), 1.500, 12.5),
    (pd.Timestamp("2022-09-22"), 1.625, 12.5),
    (pd.Timestamp("2022-12-15"), 1.750, 12.5),
    (pd.Timestamp("2023-03-23"), 1.875, 12.5),
    (pd.Timestamp("2024-03-21"), 2.000, 12.5),
    (pd.Timestamp("2026-12-17"), 2.125, 12.5),
]


def point_in_time_cbc_state(dt: pd.Timestamp) -> tuple[float, float]:
    """Return (tw_policy_rate_pct, active_cbc_rate_change_bp) known as of date `dt`."""
    rate = 1.125
    active_chg = 0.0
    for d_eff, r_val, chg_bp in CBC_POLICY_SCHEDULE:
        if dt >= d_eff:
            rate = r_val
            active_chg = compute_decayed_cbc_change_bp(d_eff, chg_bp, as_of=dt)
    return rate, active_chg


def _patch_recent_tw_bars_from_mi_index(
    stocks: dict[str, pd.DataFrame],
    macros: dict[str, pd.DataFrame],
    lookback_weekdays: int = 5,
) -> int:
    """Patch recent missing or NaN Taiwan stock / ^TWII bars using official TWSE MI_INDEX."""
    tw_tz = timezone(timedelta(hours=8))
    today_tw = datetime.now(tw_tz).date()
    patched_cells = 0
    checked_weekdays = 0
    try:
        with httpx.Client(timeout=10.0, headers=HTTP_HEADERS) as client:
            for offset in range(12):
                if checked_weekdays >= lookback_weekdays:
                    break
                dt_obj = today_tw - timedelta(days=offset)
                if dt_obj.weekday() >= 5:
                    continue
                checked_weekdays += 1
                resp = client.get(
                    TWSE_MI_INDEX_URL,
                    params={"date": dt_obj.strftime("%Y%m%d"), "type": "ALLBUT0999", "response": "json"},
                )
                if resp.status_code != 200:
                    continue
                payload = resp.json()
                if payload.get("stat") != "OK" or not payload.get("tables"):
                    continue
                ts = pd.Timestamp(dt_obj)
                for tbl in payload["tables"]:
                    title = str(tbl.get("title", ""))
                    if "價格指數(臺灣證券交易所)" in title and tbl.get("data") and "^TWII" in macros:
                        for idx_row in tbl["data"]:
                            if idx_row and "發行量加權股價指數" in str(idx_row[0]):
                                t_close = _safe_float(idx_row[1])
                                if t_close is not None and t_close > 0:
                                    twii_df = macros["^TWII"]
                                    needs_patch = (ts not in twii_df.index) or pd.isna(twii_df.loc[ts, "Close"])
                                    if needs_patch:
                                        twii_df.loc[ts, ["Open", "High", "Low", "Close", "Volume"]] = [
                                            t_close,
                                            t_close,
                                            t_close,
                                            t_close,
                                            0.0,
                                        ]
                                        macros["^TWII"] = twii_df.sort_index()
                                        patched_cells += 1
                                break
                    if "每日收盤行情" not in title or not tbl.get("data"):
                        continue
                    for row in tbl["data"]:
                        if not isinstance(row, list) or len(row) < 9:
                            continue
                        code = str(row[0]).strip().upper()
                        if code not in stocks:
                            continue
                        close_p = _safe_float(row[8])
                        if close_p is None or close_p <= 0:
                            continue
                        df = stocks[code]
                        needs_patch = (ts not in df.index) or pd.isna(df.loc[ts, "Close"])
                        if needs_patch:
                            open_p = _safe_float(row[5]) or close_p
                            high_p = _safe_float(row[6]) or max(open_p, close_p)
                            low_p = _safe_float(row[7]) or min(open_p, close_p)
                            vol_p = float(_safe_int(row[2]) or 0)
                            df.loc[ts, ["Open", "High", "Low", "Close", "Volume"]] = [
                                open_p,
                                high_p,
                                low_p,
                                close_p,
                                vol_p,
                            ]
                            stocks[code] = df.sort_index()
                            patched_cells += 1
    except Exception as exc:
        print(f"Warning: TWSE MI_INDEX patch skipped due to error: {exc}")
    return patched_cells


def ensure_cache(cache_path: Path, period: str = "5y", refresh: bool = False) -> dict:
    """Load cached OHLCV + macro/rate/FX data, downloading missing series from Yahoo Finance if needed."""
    if cache_path.exists() and not refresh:
        with open(cache_path, "rb") as f:
            cached = pickle.load(f)
        if all(m in cached.get("macros", {}) for m in REQUIRED_MACROS):
            return cached

    tickers = list(dict.fromkeys(list(LARGE_CAP_UNIVERSE) + ["0050", "00631L"]))
    print(f"Downloading {period} daily history for {len(tickers)} TW tickers + {len(REQUIRED_MACROS)} macro/rate/FX indices...")
    stocks: dict[str, pd.DataFrame] = {}
    for sym in tickers:
        df = yf.Ticker(f"{sym}.TW").history(period=period, interval="1d", auto_adjust=False)
        if df is not None and not df.empty:
            df.index = df.index.tz_localize(None).normalize()
            stocks[sym] = df[["Open", "High", "Low", "Close", "Volume"]].copy()

    macros: dict[str, pd.DataFrame] = {}
    for m in REQUIRED_MACROS:
        df = yf.Ticker(m).history(period=period, interval="1d", auto_adjust=False)
        if df is not None and not df.empty:
            df.index = df.index.tz_localize(None).normalize()
            macros[m] = df[["Open", "High", "Low", "Close", "Volume"]].copy()

    patched = _patch_recent_tw_bars_from_mi_index(stocks, macros)
    if patched:
        print(f"Patched {patched} missing/NaN recent Taiwan bars from official TWSE MI_INDEX.")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"stocks": stocks, "macros": macros}
    with open(cache_path, "wb") as f:
        pickle.dump(payload, f)
    print(f"Cached {len(stocks)} stocks and {len(macros)} macro series to {cache_path}")
    return payload


def build_panel(cache: dict) -> pd.DataFrame:
    stocks = cache["stocks"]
    macros = cache["macros"]

    def pct_ret(df: pd.DataFrame) -> pd.Series:
        return df["Close"].pct_change() * 100.0

    spx_r = pct_ret(macros["^GSPC"]).dropna()
    sox_r = pct_ret(macros["^SOX"]).dropna()
    tsm_r = pct_ret(macros["TSM"]).dropna()
    vix_c = macros["^VIX"]["Close"]
    vix_r = pct_ret(macros["^VIX"]).dropna()
    twii_c = macros["^TWII"]["Close"]
    twii_r20 = twii_c.pct_change(20) * 100.0
    twii_r60 = twii_c.pct_change(60) * 100.0

    tnx_c = macros["^TNX"]["Close"] if "^TNX" in macros else pd.Series(dtype=float)
    tnx_d1 = tnx_c.diff(1) * 100.0
    tnx_d20 = tnx_c.diff(20) * 100.0
    tnx_d60 = tnx_c.diff(60) * 100.0
    irx_c = macros["^IRX"]["Close"] if "^IRX" in macros else pd.Series(dtype=float)
    irx_d60 = irx_c.diff(60) * 100.0
    twd_c = macros["TWD=X"]["Close"] if "TWD=X" in macros else pd.Series(dtype=float)
    twd_r1 = twd_c.pct_change(1) * 100.0
    twd_r20 = twd_c.pct_change(20) * 100.0

    dummy_ev = [
        EvidenceItem(rank=1, category="基本面", title="t", detail="d", impact="中性"),
        EvidenceItem(rank=2, category="情緒面", title="t", detail="d", impact="中性"),
        EvidenceItem(rank=3, category="估值與動能", title="t", detail="d", impact="中性"),
    ]
    neutral_decision = DecisionOutput(
        action="觀望",
        fundamental_score=50.0,
        sentiment_score=50.0,
        composite_score=50.0,
        summary="neutral",
        evidences=dummy_ev,
    )
    neutral_raw = RawFinancialMetrics()

    rows: list[dict] = []
    for sym, raw_df in stocks.items():
        df = raw_df.dropna(subset=["Close"])
        if len(df) < 67:
            continue
        meta = KNOWN_TICKERS.get(sym, {})
        sector = meta.get("sector", "台股")
        is_etf = bool(meta.get("is_etf", sym.startswith("00")))
        c = df["Close"]
        v = df["Volume"]

        ma5 = c.rolling(5).mean()
        ma20 = c.rolling(20).mean()
        ma60 = c.rolling(60).mean()
        vol60 = c.pct_change().rolling(60).std() * math.sqrt(252.0) * 100.0
        avg_vol20 = v.rolling(20).mean()
        high_252 = df["High"].rolling(252, min_periods=60).max()
        low_252 = df["Low"].rolling(252, min_periods=60).min()
        ohlcv_all = [
            {
                "date": df.index[j].strftime("%Y-%m-%d"),
                "open": float(df["Open"].iloc[j]),
                "high": float(df["High"].iloc[j]),
                "low": float(df["Low"].iloc[j]),
                "close": float(df["Close"].iloc[j]),
                "volume": float(df["Volume"].iloc[j]) if pd.notna(df["Volume"].iloc[j]) else 0.0,
            }
            for j in range(len(df))
        ]

        delta = c.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta).clip(lower=0).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi14 = 100.0 - (100.0 / (1.0 + rs))

        fwd1 = (c.shift(-1) / c - 1.0) * 100.0
        fwd5 = (c.shift(-5) / c - 1.0) * 100.0
        fwd30 = (c.shift(-30) / c - 1.0) * 100.0

        ret1 = c.pct_change(1) * 100.0
        ret20 = c.pct_change(20) * 100.0
        ret60 = c.pct_change(60) * 100.0

        tnx_lvl_s = tnx_c.reindex(df.index).ffill() if not tnx_c.empty else pd.Series(np.nan, index=df.index)
        tnx_20_s = tnx_d20.reindex(df.index).ffill() if not tnx_d20.empty else pd.Series(np.nan, index=df.index)
        tnx_60_s = tnx_d60.reindex(df.index).ffill() if not tnx_d60.empty else pd.Series(np.nan, index=df.index)
        irx_lvl_s = irx_c.reindex(df.index).ffill() if not irx_c.empty else pd.Series(np.nan, index=df.index)
        irx_60_s = irx_d60.reindex(df.index).ffill() if not irx_d60.empty else pd.Series(np.nan, index=df.index)
        twd_lvl_s = twd_c.reindex(df.index).ffill() if not twd_c.empty else pd.Series(np.nan, index=df.index)
        twd_20_s = twd_r20.reindex(df.index).ffill() if not twd_r20.empty else pd.Series(np.nan, index=df.index)

        for i in range(65, len(df) - 1):
            dt = df.index[i]
            dt_str = dt.strftime("%Y-%m-%d")
            price = float(c.iloc[i])

            # Point-in-time US session close on date `dt` occurs between TW close[dt] and TW open[dt+1]
            spx_v = float(spx_r.loc[dt]) if dt in spx_r.index else None
            sox_v = float(sox_r.loc[dt]) if dt in sox_r.index else None
            tsm_v = float(tsm_r.loc[dt]) if dt in tsm_r.index else None
            vix_v = float(vix_c.loc[dt]) if dt in vix_c.index else None
            vix_chg = float(vix_r.loc[dt]) if dt in vix_r.index else None
            twii20 = float(twii_r20.loc[dt]) if dt in twii_r20.index and pd.notna(twii_r20.loc[dt]) else None
            twii60 = float(twii_r60.loc[dt]) if dt in twii_r60.index and pd.notna(twii_r60.loc[dt]) else None

            tnx_d1_v = float(tnx_d1.loc[dt]) if dt in tnx_d1.index and pd.notna(tnx_d1.loc[dt]) else None
            twd_r1_v = float(twd_r1.loc[dt]) if dt in twd_r1.index and pd.notna(twd_r1.loc[dt]) else None
            tnx_lvl_v = float(tnx_lvl_s.iloc[i]) if pd.notna(tnx_lvl_s.iloc[i]) else None
            tnx_20_v = float(tnx_20_s.iloc[i]) if pd.notna(tnx_20_s.iloc[i]) else None
            tnx_60_v = float(tnx_60_s.iloc[i]) if pd.notna(tnx_60_s.iloc[i]) else None
            irx_lvl_v = float(irx_lvl_s.iloc[i]) if pd.notna(irx_lvl_s.iloc[i]) else None
            irx_60_v = float(irx_60_s.iloc[i]) if pd.notna(irx_60_s.iloc[i]) else None
            twd_lvl_v = float(twd_lvl_s.iloc[i]) if pd.notna(twd_lvl_s.iloc[i]) else None
            twd_20_v = float(twd_20_s.iloc[i]) if pd.notna(twd_20_s.iloc[i]) else None
            tw_rate_v, cbc_bp_v = point_in_time_cbc_state(dt)

            has_macro = (spx_v is not None) or (sox_v is not None) or (tsm_v is not None)
            macro_snap = (
                OvernightMacroSnapshot(
                    trade_date=dt_str,
                    sp500_change_pct=spx_v,
                    sox_change_pct=sox_v,
                    tsm_adr_change_pct=tsm_v,
                    vix_level=vix_v,
                    vix_change_pct=vix_chg,
                    twii_return_20d=twii20,
                    twii_return_60d=twii60,
                    us_10y_yield=tnx_lvl_v,
                    us_10y_change_bp=tnx_d1_v if has_macro else None,
                    us_10y_20d_change_bp=tnx_20_v,
                    us_10y_60d_change_bp=tnx_60_v,
                    us_3m_yield=irx_lvl_v,
                    us_3m_60d_change_bp=irx_60_v,
                    usd_twd=twd_lvl_v,
                    usd_twd_change_pct=twd_r1_v if has_macro else None,
                    usd_twd_20d_change_pct=twd_20_v,
                    tw_policy_rate_pct=tw_rate_v,
                    cbc_rate_change_bp=cbc_bp_v,
                    is_fresh_for_tw=has_macro,
                )
                if (has_macro or twii20 is not None or vix_v is not None or tnx_lvl_v is not None)
                else None
            )

            q = QuoteSnapshot(
                symbol=sym,
                name=meta.get("name", sym),
                sector=sector,
                is_etf=is_etf,
                price=price,
                change_percent=float(ret1.iloc[i]) if pd.notna(ret1.iloc[i]) else None,
                volume=int(v.iloc[i]) if pd.notna(v.iloc[i]) else None,
                avg_volume_20d=int(avg_vol20.iloc[i]) if pd.notna(avg_vol20.iloc[i]) else None,
                ma5=float(ma5.iloc[i]),
                ma20=float(ma20.iloc[i]),
                ma60=float(ma60.iloc[i]),
                return_20d=float(ret20.iloc[i]) if pd.notna(ret20.iloc[i]) else None,
                return_60d=float(ret60.iloc[i]) if pd.notna(ret60.iloc[i]) else None,
                rsi_14=float(rsi14.iloc[i]) if pd.notna(rsi14.iloc[i]) else 50.0,
                volatility_pct=float(vol60.iloc[i]) if pd.notna(vol60.iloc[i]) else 25.0,
                high_52w=float(high_252.iloc[i]) if pd.notna(high_252.iloc[i]) else None,
                low_52w=float(low_252.iloc[i]) if pd.notna(low_252.iloc[i]) else None,
                last_trade_date=dt_str,
                overnight_macro=macro_snap,
                ohlcv_history=ohlcv_all[max(0, i - 64) : i + 1],
            )
            pred = generate_prediction(q, neutral_raw, [], neutral_decision)
            rows.append(
                {
                    "date": dt,
                    "year": dt.year,
                    "symbol": sym,
                    "price": price,
                    "pred_1d": pred.tomorrow.predicted_return_pct if pred.tomorrow else 0.0,
                    "lo_1d": pred.tomorrow.predicted_low if pred.tomorrow else price,
                    "hi_1d": pred.tomorrow.predicted_high if pred.tomorrow else price,
                    "pred_5d": pred.short_term.predicted_return_pct if pred.short_term else 0.0,
                    "lo_5d": pred.short_term.predicted_low if pred.short_term else price,
                    "hi_5d": pred.short_term.predicted_high if pred.short_term else price,
                    "pred_30d": pred.predicted_return_pct,
                    "lo_30d": pred.predicted_low,
                    "hi_30d": pred.predicted_high,
                    "fwd_1d": float(fwd1.iloc[i]) if pd.notna(fwd1.iloc[i]) else np.nan,
                    "fwd_5d": float(fwd5.iloc[i]) if pd.notna(fwd5.iloc[i]) else np.nan,
                    "fwd_30d": float(fwd30.iloc[i]) if pd.notna(fwd30.iloc[i]) else np.nan,
                    "p_next1": float(c.iloc[i + 1]),
                    "p_next5": float(c.iloc[i + 5]) if i + 5 < len(df) else np.nan,
                    "p_next30": float(c.iloc[i + 30]) if i + 30 < len(df) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def spearman(a: pd.Series, b: pd.Series) -> float:
    df = pd.concat([a, b], axis=1).dropna()
    if len(df) < 3:
        return float("nan")
    return float(df.iloc[:, 0].rank().corr(df.iloc[:, 1].rank()))


def evaluate_predictions(sub: pd.DataFrame, label: str) -> None:
    print(f"\n=== {label} (n={len(sub)}, mean_fwd30={sub['fwd_30d'].mean():+.2f}%) ===")
    for h, pc, fc, lc, hc, pnext in [
        ("1D", "pred_1d", "fwd_1d", "lo_1d", "hi_1d", "p_next1"),
        ("5D", "pred_5d", "fwd_5d", "lo_5d", "hi_5d", "p_next5"),
        ("30D", "pred_30d", "fwd_30d", "lo_30d", "hi_30d", "p_next30"),
    ]:
        s = sub.dropna(subset=[pc, fc, pnext])
        if s.empty:
            continue
        ic = s[pc].corr(s[fc])
        ric = spearman(s[pc], s[fc])
        nz = s[(s[pc] != 0) & (s[fc] != 0)]
        hit = (np.sign(nz[pc]) == np.sign(nz[fc])).mean() * 100.0
        mae = (s[pc] - s[fc]).abs().mean()
        rmse = math.sqrt(((s[pc] - s[fc]) ** 2).mean())
        bias = (s[pc] - s[fc]).mean()
        cov = ((s[pnext] >= s[lc]) & (s[pnext] <= s[hc])).mean() * 100.0
        mae0 = s[fc].abs().mean()
        rmse0 = math.sqrt((s[fc] ** 2).mean())
        cs_ics = []
        spreads = []
        for _, grp in s.groupby("date"):
            if len(grp) >= 10 and grp[pc].nunique() > 1 and grp[fc].nunique() > 1:
                cs_ics.append(spearman(grp[pc], grp[fc]))
            if len(grp) >= 15:
                spreads.append(grp.nlargest(4, pc)[fc].mean() - grp.nsmallest(4, pc)[fc].mean())
        cs_ric = float(np.mean(cs_ics)) if cs_ics else float("nan")
        ls_spread = float(np.mean(spreads)) if spreads else float("nan")
        print(
            f"  {h:3s}: IC={ic:+.4f} RankIC={ric:+.4f} CS_IC={cs_ric:+.4f} "
            f"Hit={hit:5.2f}% MAE={mae:.3f}(0:{mae0:.3f}) RMSE={rmse:.3f}(0:{rmse0:.3f}) "
            f"Bias={bias:+.3f} Cov={cov:5.1f}% L-S={ls_spread:+.3f}%"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-regime walk-forward backtest for predictor.py")
    parser.add_argument("--period", default="5y", help="Yahoo Finance history period (default: 5y)")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE_PATH, help="Cache pickle path")
    parser.add_argument("--refresh", action="store_true", help="Force re-download from Yahoo Finance")
    args = parser.parse_args()

    cache = ensure_cache(args.cache, period=args.period, refresh=args.refresh)
    pdf = build_panel(cache)
    dates = sorted(pdf["date"].unique())
    split_dt = dates[int(len(dates) * 0.60)]
    print(
        f"Total obs: {len(pdf)} | Dates: {dates[0].strftime('%Y-%m-%d')} -> {dates[-1].strftime('%Y-%m-%d')} | "
        f"60/40 Split: {split_dt.strftime('%Y-%m-%d')}"
    )

    evaluate_predictions(pdf, "FULL MULTI-REGIME PANEL")
    evaluate_predictions(pdf[pdf["date"] < split_dt], "IN-SAMPLE (FIRST 60%)")
    evaluate_predictions(pdf[pdf["date"] >= split_dt], "OUT-OF-SAMPLE (HELD-OUT 40%)")

    for yr in sorted(pdf["year"].unique()):
        sub = pdf[pdf["year"] == yr]
        if len(sub) >= 200:
            evaluate_predictions(sub, f"ANNUAL REGIME {yr}")


if __name__ == "__main__":
    main()
