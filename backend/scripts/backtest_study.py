from __future__ import annotations

import argparse
import math
import pickle
import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

import numpy as np
import pandas as pd
import yfinance as yf

from app.config import KNOWN_TICKERS, LARGE_CAP_UNIVERSE
from app.engine.predictor import generate_prediction
from app.models import (
    DecisionOutput,
    EvidenceItem,
    OvernightMacroSnapshot,
    QuoteSnapshot,
    RawFinancialMetrics,
)

DEFAULT_CACHE_PATH = BACKEND_ROOT / "data" / "backtest_cache.pkl"


def ensure_cache(cache_path: Path, period: str = "5y", refresh: bool = False) -> dict:
    """Load cached OHLCV + macro data, downloading from Yahoo Finance if missing or refresh=True."""
    if cache_path.exists() and not refresh:
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    tickers = list(dict.fromkeys(list(LARGE_CAP_UNIVERSE) + ["0050", "00631L"]))
    print(f"Downloading {period} daily history for {len(tickers)} TW tickers + 5 macro indices...")
    stocks: dict[str, pd.DataFrame] = {}
    for sym in tickers:
        df = yf.Ticker(f"{sym}.TW").history(period=period, interval="1d", auto_adjust=False)
        if df is not None and not df.empty:
            df.index = df.index.tz_localize(None).normalize()
            stocks[sym] = df[["Open", "High", "Low", "Close", "Volume"]].copy()

    macros: dict[str, pd.DataFrame] = {}
    for m in ["^GSPC", "^SOX", "TSM", "^VIX", "^TWII"]:
        df = yf.Ticker(m).history(period=period, interval="1d", auto_adjust=False)
        if df is not None and not df.empty:
            df.index = df.index.tz_localize(None).normalize()
            macros[m] = df[["Open", "High", "Low", "Close", "Volume"]].copy()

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
                    is_fresh_for_tw=has_macro,
                )
                if (has_macro or twii20 is not None or vix_v is not None)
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
                last_trade_date=dt_str,
                overnight_macro=macro_snap,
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
