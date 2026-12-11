"""
Empirical research & calibration study for integrating Kronos (shiyu-coder/Kronos)
with the Taiwan Stock 24H Quant Monitor multi-factor engine, including 2026-12-11 data.
"""

from __future__ import annotations

import argparse
import math
import pickle
import sys
import time
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

import httpx
import numpy as np
import pandas as pd

from app.config import KNOWN_TICKERS
from app.engine.kronos_model import (
    KronosModelNumpy,
    KronosPredictorNumpy,
    KronosTokenizerNumpy,
    download_hf_repo_files,
    load_safetensors,
    next_trading_dates,
)
from app.engine.predictor import generate_prediction
from app.models import (
    DecisionOutput,
    EvidenceItem,
    OvernightMacroSnapshot,
    QuoteSnapshot,
    RawFinancialMetrics,
)
from app.providers.market_data import HTTP_HEADERS, TWSE_MI_INDEX_URL, _safe_float, _safe_int

CACHE_PATH = BACKEND_ROOT / "data" / "backtest_cache.pkl"


def fetch_mi_index_date(date_yyyymmdd: str) -> tuple[float | None, dict[str, dict[str, float]]]:
    r = httpx.get(
        TWSE_MI_INDEX_URL,
        params={"date": date_yyyymmdd, "type": "ALLBUT0999", "response": "json"},
        headers=HTTP_HEADERS,
        timeout=15.0,
    )
    payload = r.json()
    if payload.get("stat") != "OK":
        return None, {}
    twii_close: float | None = None
    stocks: dict[str, dict[str, float]] = {}
    for tbl in payload.get("tables", []):
        title = str(tbl.get("title", ""))
        rows = tbl.get("data", [])
        if "價格指數(臺灣證券交易所)" in title:
            for row in rows:
                if row and "發行量加權股價指數" in str(row[0]):
                    twii_close = _safe_float(row[1])
        if "每日收盤行情" in title:
            for row in rows:
                if len(row) >= 11:
                    code = str(row[0]).strip().upper()
                    o = _safe_float(row[5])
                    h = _safe_float(row[6])
                    l = _safe_float(row[7])
                    c = _safe_float(row[8])
                    v = _safe_int(row[2])
                    if code and c and c > 0:
                        stocks[code] = {
                            "Open": o or c,
                            "High": h or c,
                            "Low": l or c,
                            "Close": c,
                            "Volume": float(v or 0),
                        }
    return twii_close, stocks


def patch_cache_with_mi_index(cache: dict, date_iso: str) -> dict:
    """Append official TWSE MI_INDEX OHLCV bar for `date_iso` if missing from yfinance."""
    yyyymmdd = date_iso.replace("-", "")
    twii_close, mi_stocks = fetch_mi_index_date(yyyymmdd)
    ts = pd.Timestamp(date_iso)
    patched = 0
    for sym, df in cache["stocks"].items():
        if sym in mi_stocks:
            bar = mi_stocks[sym]
            if ts not in df.index or pd.isna(df.loc[ts, "Close"]):
                df.loc[ts, ["Open", "High", "Low", "Close", "Volume"]] = [
                    bar["Open"],
                    bar["High"],
                    bar["Low"],
                    bar["Close"],
                    bar["Volume"],
                ]
                cache["stocks"][sym] = df.sort_index()
                patched += 1
    if twii_close is not None and "^TWII" in cache["macros"]:
        tdf = cache["macros"]["^TWII"]
        if ts not in tdf.index or pd.isna(tdf.loc[ts, "Close"]):
            tdf.loc[ts, ["Open", "High", "Low", "Close", "Volume"]] = [
                twii_close,
                twii_close,
                twii_close,
                twii_close,
                0.0,
            ]
            cache["macros"]["^TWII"] = tdf.sort_index()
    print(f"Patched {patched} stocks + TAIEX={twii_close} from TWSE MI_INDEX for {date_iso}")
    return cache


def audit_single_day(cache: dict, prev_date: str, target_date: str) -> None:
    macros = cache["macros"]
    spx_r = macros["^GSPC"]["Close"].pct_change() * 100.0
    sox_r = macros["^SOX"]["Close"].pct_change() * 100.0
    tsm_r = macros["TSM"]["Close"].pct_change() * 100.0
    vix_c = macros["^VIX"]["Close"]
    vix_r = vix_c.pct_change() * 100.0
    twii_c = macros["^TWII"]["Close"]
    twii_r20 = twii_c.pct_change(20) * 100.0
    twii_r60 = twii_c.pct_change(60) * 100.0

    dt = pd.Timestamp(prev_date)
    dt_next = pd.Timestamp(target_date)
    print(f"\n=== US Overnight on {prev_date} (leading into TW {target_date}) ===")
    print(
        f"SPX={spx_r.loc[dt]:+.2f}%  SOX={sox_r.loc[dt]:+.2f}%  "
        f"TSM={tsm_r.loc[dt]:+.2f}%  VIX={vix_c.loc[dt]:.2f} ({vix_r.loc[dt]:+.2f}%)"
    )

    dummy_ev = [
        EvidenceItem(rank=k, category="基本面", title="t", detail="d", impact="中性")
        for k in (1, 2, 3)
    ]
    neutral_dec = DecisionOutput(
        action="觀望",
        fundamental_score=50.0,
        sentiment_score=50.0,
        composite_score=50.0,
        summary="n",
        evidences=dummy_ev,
    )
    neutral_raw = RawFinancialMetrics()

    rows = []
    print(f"\n{'SYM':<7} {'NAME':<7} {'PRED_1D':>8} {'ACT_1D':>8} {'ERR':>8} {'BAND':>18} {'IN?':>5}")
    for sym, raw_df in cache["stocks"].items():
        df = raw_df.dropna(subset=["Close"])
        if dt not in df.index or dt_next not in df.index:
            continue
        idx = df.index.get_loc(dt)
        c = df["Close"].iloc[: idx + 1]
        v = df["Volume"].iloc[: idx + 1]
        price = float(c.iloc[-1])
        act_close = float(df.loc[dt_next, "Close"])
        act_ret = (act_close - price) / price * 100.0
        meta = KNOWN_TICKERS.get(sym, {})
        macro_snap = OvernightMacroSnapshot(
            trade_date=prev_date,
            sp500_change_pct=float(spx_r.loc[dt]),
            sox_change_pct=float(sox_r.loc[dt]),
            tsm_adr_change_pct=float(tsm_r.loc[dt]),
            vix_level=float(vix_c.loc[dt]),
            vix_change_pct=float(vix_r.loc[dt]),
            twii_return_20d=float(twii_r20.loc[dt]),
            twii_return_60d=float(twii_r60.loc[dt]),
            is_fresh_for_tw=True,
        )
        vol60 = float(c.pct_change().tail(60).std() * math.sqrt(252.0) * 100.0)
        delta = c.diff().tail(14)
        ag, al = float(delta.clip(lower=0).mean()), float((-delta).clip(lower=0).mean())
        rsi = 100.0 - 100.0 / (1.0 + ag / al) if al > 0 else 50.0
        q = QuoteSnapshot(
            symbol=sym,
            name=meta.get("name", sym),
            sector=meta.get("sector", "台股"),
            is_etf=bool(meta.get("is_etf", sym.startswith("00"))),
            price=price,
            change_percent=float((c.iloc[-1] / c.iloc[-2] - 1) * 100),
            volume=int(v.iloc[-1]),
            avg_volume_20d=int(v.tail(20).mean()),
            ma5=float(c.tail(5).mean()),
            ma20=float(c.tail(20).mean()),
            ma60=float(c.tail(60).mean()),
            return_20d=float((c.iloc[-1] / c.iloc[-21] - 1) * 100),
            return_60d=float((c.iloc[-1] / c.iloc[-61] - 1) * 100),
            rsi_14=rsi,
            volatility_pct=vol60,
            last_trade_date=prev_date,
            overnight_macro=macro_snap,
        )
        pred = generate_prediction(q, neutral_raw, [], neutral_dec)
        p1 = pred.tomorrow.predicted_return_pct
        lo, hi = pred.tomorrow.predicted_low, pred.tomorrow.predicted_high
        in_band = lo <= act_close <= hi
        rows.append((sym, p1, act_ret, p1 - act_ret, in_band))
        print(
            f"{sym:<7} {meta.get('name', sym):<7} {p1:>+7.2f}% {act_ret:>+7.2f}% "
            f"{p1 - act_ret:>+7.2f}% [{lo:6.1f},{hi:6.1f}] {str(in_band):>5}"
        )

    df_e = pd.DataFrame(rows, columns=["sym", "pred", "act", "err", "in_band"])
    hit = (np.sign(df_e["pred"]) == np.sign(df_e["act"])).mean() * 100.0
    ic = df_e["pred"].corr(df_e["act"])
    print(
        f"\n{target_date} Summary (n={len(df_e)}): Hit={hit:.1f}% | IC={ic:+.3f} | "
        f"MAE={df_e['err'].abs().mean():.2f}% (0-base={df_e['act'].abs().mean():.2f}%) | "
        f"Bias={df_e['err'].mean():+.2f}% | Cov={df_e['in_band'].mean() * 100:.1f}%"
    )


def evaluate_kronos_walkforward(
    cache: dict,
    model_repo: str = "NeoQuasar/Kronos-mini",
    tokenizer_repo: str = "NeoQuasar/Kronos-Tokenizer-2k",
    lookback: int = 120,
    pred_len: int = 5,
    sample_count: int = 3,
    top_k: int = 0,
    temperature: float = 0.8,
    step_days: int = 20,
    symbols: list[str] | None = None,
) -> pd.DataFrame:
    """Walk-forward backtest of Kronos on Taiwan stocks vs existing baseline predictor."""
    t0 = time.perf_counter()
    tok_cfg, tok_path = download_hf_repo_files(tokenizer_repo)
    mod_cfg, mod_path = download_hf_repo_files(model_repo)
    tok = KronosTokenizerNumpy(tok_cfg, load_safetensors(tok_path))
    mod = KronosModelNumpy(mod_cfg, load_safetensors(mod_path))
    max_ctx = 2048 if "mini" in model_repo.lower() else 512
    kp = KronosPredictorNumpy(mod, tok, max_context=max_ctx, model_id=model_repo)
    print(f"\nLoaded {model_repo} in {time.perf_counter() - t0:.2f}s")

    macros = cache["macros"]
    spx_r = macros["^GSPC"]["Close"].pct_change() * 100.0
    sox_r = macros["^SOX"]["Close"].pct_change() * 100.0
    tsm_r = macros["TSM"]["Close"].pct_change() * 100.0
    vix_c = macros["^VIX"]["Close"]
    vix_r = vix_c.pct_change() * 100.0
    twii_c = macros["^TWII"]["Close"]
    twii_r20 = twii_c.pct_change(20) * 100.0
    twii_r60 = twii_c.pct_change(60) * 100.0

    dummy_ev = [
        EvidenceItem(rank=k, category="基本面", title="t", detail="d", impact="中性")
        for k in (1, 2, 3)
    ]
    neutral_dec = DecisionOutput(
        action="觀望",
        fundamental_score=50.0,
        sentiment_score=50.0,
        composite_score=50.0,
        summary="n",
        evidences=dummy_ev,
    )
    neutral_raw = RawFinancialMetrics()

    target_syms = symbols or list(cache["stocks"].keys())
    records = []
    t_run = time.perf_counter()

    for sym in target_syms:
        raw_df = cache["stocks"][sym].dropna(subset=["Open", "High", "Low", "Close"])
        if len(raw_df) < lookback + 35:
            continue
        meta = KNOWN_TICKERS.get(sym, {})
        c = raw_df["Close"]
        v = raw_df["Volume"].fillna(0.0)
        ma5 = c.rolling(5).mean()
        ma20 = c.rolling(20).mean()
        ma60 = c.rolling(60).mean()
        vol60 = c.pct_change().rolling(60).std() * math.sqrt(252.0) * 100.0
        avg_vol20 = v.rolling(20).mean()
        delta = c.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta).clip(lower=0).rolling(14).mean()
        rsi14 = 100.0 - (100.0 / (1.0 + gain / loss.replace(0, np.nan)))
        ret1 = c.pct_change(1) * 100.0
        ret20 = c.pct_change(20) * 100.0
        ret60 = c.pct_change(60) * 100.0

        # Sample evaluation points spaced by step_days across 2022..2026
        eval_indices = list(range(lookback, len(raw_df) - 5, step_days))
        # Always include 2026-12-10 -> 2026-12-11 if present
        if len(raw_df) - 2 not in eval_indices:
            eval_indices.append(len(raw_df) - 2)

        for idx in eval_indices:
            dt = raw_df.index[idx]
            dt_str = dt.strftime("%Y-%m-%d")
            win = raw_df.iloc[idx - lookback + 1 : idx + 1]
            ohlcv = win[["Open", "High", "Low", "Close", "Volume"]].values.astype(np.float32)
            x_ts = [d.strftime("%Y-%m-%d") for d in win.index]
            y_ts = next_trading_dates(dt_str, pred_len)
            preds = kp.predict_ohlcv(
                ohlcv=ohlcv,
                x_timestamps=x_ts,
                y_timestamps=y_ts,
                pred_len=pred_len,
                temperature=temperature,
                top_k=top_k,
                top_p=0.9,
                sample_count=sample_count,
                seed=42 + idx,
            )
            price = float(c.iloc[idx])
            k_1d = (float(preds[0, 3]) - price) / price * 100.0
            k_5d = (float(preds[min(4, pred_len - 1), 3]) - price) / price * 100.0
            k_last = (float(preds[-1, 3]) - price) / price * 100.0

            # Baseline predictor
            spx_v = float(spx_r.loc[dt]) if dt in spx_r.index and pd.notna(spx_r.loc[dt]) else None
            sox_v = float(sox_r.loc[dt]) if dt in sox_r.index and pd.notna(sox_r.loc[dt]) else None
            tsm_v = float(tsm_r.loc[dt]) if dt in tsm_r.index and pd.notna(tsm_r.loc[dt]) else None
            vix_v = float(vix_c.loc[dt]) if dt in vix_c.index and pd.notna(vix_c.loc[dt]) else None
            vix_chg = float(vix_r.loc[dt]) if dt in vix_r.index and pd.notna(vix_r.loc[dt]) else None
            t20 = float(twii_r20.loc[dt]) if dt in twii_r20.index and pd.notna(twii_r20.loc[dt]) else None
            t60 = float(twii_r60.loc[dt]) if dt in twii_r60.index and pd.notna(twii_r60.loc[dt]) else None
            has_macro = any(x is not None for x in (spx_v, sox_v, tsm_v))
            macro_snap = OvernightMacroSnapshot(
                trade_date=dt_str,
                sp500_change_pct=spx_v,
                sox_change_pct=sox_v,
                tsm_adr_change_pct=tsm_v,
                vix_level=vix_v,
                vix_change_pct=vix_chg,
                twii_return_20d=t20,
                twii_return_60d=t60,
                is_fresh_for_tw=has_macro,
            )
            q = QuoteSnapshot(
                symbol=sym,
                name=meta.get("name", sym),
                sector=meta.get("sector", "台股"),
                is_etf=bool(meta.get("is_etf", sym.startswith("00"))),
                price=price,
                change_percent=float(ret1.iloc[idx]) if pd.notna(ret1.iloc[idx]) else None,
                volume=int(v.iloc[idx]),
                avg_volume_20d=int(avg_vol20.iloc[idx]) if pd.notna(avg_vol20.iloc[idx]) else None,
                ma5=float(ma5.iloc[idx]),
                ma20=float(ma20.iloc[idx]),
                ma60=float(ma60.iloc[idx]),
                return_20d=float(ret20.iloc[idx]) if pd.notna(ret20.iloc[idx]) else None,
                return_60d=float(ret60.iloc[idx]) if pd.notna(ret60.iloc[idx]) else None,
                rsi_14=float(rsi14.iloc[idx]) if pd.notna(rsi14.iloc[idx]) else 50.0,
                volatility_pct=float(vol60.iloc[idx]) if pd.notna(vol60.iloc[idx]) else 25.0,
                last_trade_date=dt_str,
                overnight_macro=macro_snap,
            )
            base_pred = generate_prediction(q, neutral_raw, [], neutral_dec)
            fwd1 = (float(c.iloc[idx + 1]) - price) / price * 100.0 if idx + 1 < len(c) else np.nan
            fwd5 = (float(c.iloc[idx + 5]) - price) / price * 100.0 if idx + 5 < len(c) else np.nan
            fwd30 = (float(c.iloc[idx + 30]) - price) / price * 100.0 if idx + 30 < len(c) else np.nan

            records.append(
                {
                    "date": dt,
                    "symbol": sym,
                    "base_1d": base_pred.tomorrow.predicted_return_pct,
                    "base_5d": base_pred.short_term.predicted_return_pct,
                    "base_30d": base_pred.predicted_return_pct,
                    "k_1d": k_1d,
                    "k_5d": k_5d,
                    "k_last": k_last,
                    "fwd_1d": fwd1,
                    "fwd_5d": fwd5,
                    "fwd_30d": fwd30,
                }
            )

    res_df = pd.DataFrame(records)
    elapsed = time.perf_counter() - t_run
    print(f"Evaluated {len(res_df)} samples in {elapsed:.1f}s ({elapsed / max(len(res_df), 1) * 1000:.1f} ms/sample)")

    def _report(name: str, pcol: str, fcol: str, df_in: pd.DataFrame) -> None:
        s = df_in.dropna(subset=[pcol, fcol])
        ic = s[pcol].corr(s[fcol])
        ric = s[pcol].rank().corr(s[fcol].rank())
        nz = s[(s[pcol] != 0) & (s[fcol] != 0)]
        hit = (np.sign(nz[pcol]) == np.sign(nz[fcol])).mean() * 100.0
        mae = (s[pcol] - s[fcol]).abs().mean()
        bias = (s[pcol] - s[fcol]).mean()
        print(f"  {name:24s}: IC={ic:+.4f} RankIC={ric:+.4f} Hit={hit:5.2f}% MAE={mae:.3f} Bias={bias:+.3f}")

    for label, sub in [
        ("ALL", res_df),
        ("IN-SAMPLE (<2025-01-17)", res_df[res_df["date"] < pd.Timestamp("2025-01-17")]),
        ("OOS (>=2025-01-17)", res_df[res_df["date"] >= pd.Timestamp("2025-01-17")]),
    ]:
        print(f"\n--- {model_repo} ({label}, n={len(sub)}) ---")
        _report("Base 1D", "base_1d", "fwd_1d", sub)
        _report("Kronos 1D", "k_1d", "fwd_1d", sub)
        for w in [0.05, 0.10, 0.15, 0.25]:
            sub = sub.copy()
            sub["ens"] = (1 - w) * sub["base_1d"] + w * np.clip(sub["k_1d"], -3.0, 3.0)
            _report(f"Blend 1D (w_k={w:.2f})", "ens", "fwd_1d", sub)

        _report("Base 5D", "base_5d", "fwd_5d", sub)
        _report("Kronos 5D", "k_5d", "fwd_5d", sub)
        for w in [0.05, 0.10, 0.15, 0.25]:
            sub = sub.copy()
            sub["ens5"] = (1 - w) * sub["base_5d"] + w * np.clip(sub["k_5d"], -6.0, 6.0)
            _report(f"Blend 5D (w_k={w:.2f})", "ens5", "fwd_5d", sub)

        # Correlation between Kronos residual and base
        s5 = sub.dropna(subset=["base_5d", "k_5d", "fwd_5d"])
        if len(s5) > 10:
            print(f"  Corr(base_1d, k_1d)={sub['base_1d'].corr(sub['k_1d']):+.3f} | Corr(base_5d, k_5d)={s5['base_5d'].corr(s5['k_5d']):+.3f}")
    return res_df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--patch-date", default="2026-12-11")
    parser.add_argument("--save-cache", action="store_true")
    parser.add_argument("--model", default="NeoQuasar/Kronos-mini")
    parser.add_argument("--tokenizer", default="NeoQuasar/Kronos-Tokenizer-2k")
    parser.add_argument("--step-days", type=int, default=25)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--skip-kronos", action="store_true")
    args = parser.parse_args()

    cache = pickle.load(open(CACHE_PATH, "rb"))
    if args.patch_date:
        cache = patch_cache_with_mi_index(cache, args.patch_date)
        if args.save_cache:
            with open(CACHE_PATH, "wb") as f:
                pickle.dump(cache, f)
            print(f"Saved patched cache to {CACHE_PATH}")

    audit_single_day(cache, "2026-12-10", "2026-12-11")

    if not args.skip_kronos:
        evaluate_kronos_walkforward(
            cache,
            model_repo=args.model,
            tokenizer_repo=args.tokenizer,
            step_days=args.step_days,
            sample_count=args.samples,
            top_k=args.top_k,
        )


if __name__ == "__main__":
    main()
