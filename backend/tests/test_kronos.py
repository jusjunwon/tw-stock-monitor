from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.database import MonitorDatabase
from app.engine.analyzer import analyze_financial_metrics
from app.engine.decision import generate_decision
from app.engine.kronos_model import (
    KronosEngine,
    KronosModelNumpy,
    KronosPredictionResult,
    KronosPredictorNumpy,
    KronosTokenizerNumpy,
    load_safetensors,
    next_trading_dates,
    timestamps_to_array,
)
from app.engine.pipeline import AnalysisPipeline
from app.engine.predictor import generate_prediction
from app.models import (
    EarningsBrief,
    NewsItem,
    OvernightMacroSnapshot,
    QuoteSnapshot,
    RawFinancialMetrics,
)


def _write_safetensors(path: Path, arrays: dict[str, tuple[str, np.ndarray]]) -> None:
    """Helper to write a valid .safetensors file with arbitrary dtypes for unit testing."""
    header: dict[str, Any] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, (dtype_str, arr) in arrays.items():
        raw = arr.tobytes()
        header[name] = {
            "dtype": dtype_str,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header).encode("utf-8")
    payload = struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(chunks)
    path.write_bytes(payload)


def _build_tiny_kronos(seed: int = 7) -> tuple[KronosModelNumpy, KronosTokenizerNumpy]:
    """Build a tiny deterministic Kronos + Tokenizer pair for fast offline mathematical tests."""
    rng = np.random.default_rng(seed)
    d_model = 16
    ff_dim = 32
    n_heads = 2
    head_dim = d_model // n_heads
    s1_bits = 4
    s2_bits = 4
    codebook_dim = s1_bits + s2_bits
    vocab = 1 << s1_bits

    def w(shape: tuple[int, ...], scale: float = 0.08) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    inv_freq = (1.0 / (10000.0 ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))).astype(np.float32)

    def add_block(weights: dict[str, np.ndarray], prefix: str) -> None:
        weights[f"{prefix}.norm1.weight"] = np.ones((d_model,), dtype=np.float32)
        weights[f"{prefix}.norm2.weight"] = np.ones((d_model,), dtype=np.float32)
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            weights[f"{prefix}.self_attn.{proj}.weight"] = w((d_model, d_model))
            weights[f"{prefix}.self_attn.{proj}.bias"] = np.zeros((d_model,), dtype=np.float32)
        weights[f"{prefix}.self_attn.rotary.inv_freq"] = inv_freq.copy()
        weights[f"{prefix}.ffn.w1.weight"] = w((ff_dim, d_model))
        weights[f"{prefix}.ffn.w2.weight"] = w((d_model, ff_dim))
        weights[f"{prefix}.ffn.w3.weight"] = w((ff_dim, d_model))

    tok_cfg = {
        "d_in": 6,
        "d_model": d_model,
        "n_heads": n_heads,
        "ff_dim": ff_dim,
        "n_enc_layers": 2,
        "n_dec_layers": 2,
        "s1_bits": s1_bits,
        "s2_bits": s2_bits,
    }
    tok_w: dict[str, np.ndarray] = {
        "embed.weight": w((d_model, 6)),
        "embed.bias": np.zeros((d_model,), dtype=np.float32),
        "head.weight": w((6, d_model)),
        "head.bias": np.zeros((6,), dtype=np.float32),
        "quant_embed.weight": w((codebook_dim, d_model)),
        "quant_embed.bias": np.zeros((codebook_dim,), dtype=np.float32),
        "post_quant_embed.weight": w((d_model, codebook_dim)),
        "post_quant_embed.bias": np.zeros((d_model,), dtype=np.float32),
    }
    add_block(tok_w, "encoder.0")
    add_block(tok_w, "decoder.0")

    mod_cfg = {
        "s1_bits": s1_bits,
        "s2_bits": s2_bits,
        "n_layers": 2,
        "d_model": d_model,
        "n_heads": n_heads,
        "ff_dim": ff_dim,
        "learn_te": True,
    }
    ca_head_dim = d_model // 2
    ca_inv_freq = (1.0 / (10000.0 ** (np.arange(0, ca_head_dim, 2, dtype=np.float32) / ca_head_dim))).astype(np.float32)
    mod_w: dict[str, np.ndarray] = {
        "embedding.emb_s1.weight": w((vocab, d_model)),
        "embedding.emb_s2.weight": w((vocab, d_model)),
        "embedding.fusion_proj.weight": w((d_model, d_model * 2)),
        "embedding.fusion_proj.bias": np.zeros((d_model,), dtype=np.float32),
        "time_emb.minute_embed.weight": w((60, d_model), 0.02),
        "time_emb.hour_embed.weight": w((24, d_model), 0.02),
        "time_emb.weekday_embed.weight": w((7, d_model), 0.02),
        "time_emb.day_embed.weight": w((32, d_model), 0.02),
        "time_emb.month_embed.weight": w((13, d_model), 0.02),
        "norm.weight": np.ones((d_model,), dtype=np.float32),
        "head.proj_s1.weight": w((vocab, d_model)),
        "head.proj_s1.bias": np.zeros((vocab,), dtype=np.float32),
        "head.proj_s2.weight": w((vocab, d_model)),
        "head.proj_s2.bias": np.zeros((vocab,), dtype=np.float32),
        "dep_layer.norm.weight": np.ones((d_model,), dtype=np.float32),
        "dep_layer.cross_attn.rotary.inv_freq": ca_inv_freq,
    }
    for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
        mod_w[f"dep_layer.cross_attn.{proj}.weight"] = w((d_model, d_model))
        mod_w[f"dep_layer.cross_attn.{proj}.bias"] = np.zeros((d_model,), dtype=np.float32)
    add_block(mod_w, "transformer.0")
    add_block(mod_w, "transformer.1")

    return KronosModelNumpy(mod_cfg, mod_w), KronosTokenizerNumpy(tok_cfg, tok_w)


def test_safetensors_loader_supports_f32_f16_bf16_i64_and_rejects_corrupt(tmp_path: Path):
    f32 = np.array([[1.25, -2.5], [0.0, 3.75]], dtype="<f4")
    f16 = np.array([0.5, -1.5], dtype="<f2")
    bf16_src = np.array([1.5, -4.0], dtype="<f4")
    bf16_u16 = (bf16_src.view("<u4") >> 16).astype("<u2")
    i64 = np.array([1, 2, 4, 8], dtype="<i8")

    st_path = tmp_path / "test.safetensors"
    _write_safetensors(
        st_path,
        {
            "a_f32": ("F32", f32),
            "b_f16": ("F16", f16),
            "c_bf16": ("BF16", bf16_u16),
            "d_i64": ("I64", i64),
        },
    )
    loaded = load_safetensors(st_path)
    np.testing.assert_allclose(loaded["a_f32"], f32, rtol=1e-6)
    np.testing.assert_allclose(loaded["b_f16"], f16.astype(np.float32), rtol=1e-3)
    np.testing.assert_allclose(loaded["c_bf16"], bf16_src, rtol=1e-2)
    np.testing.assert_array_equal(loaded["d_i64"], i64)

    bad_path = tmp_path / "corrupt.safetensors"
    bad_path.write_bytes(b"abc")
    with pytest.raises(ValueError):
        load_safetensors(bad_path)


def test_kronos_kv_cache_matches_non_cached_sliding_window_exactly():
    model, tokenizer = _build_tiny_kronos(seed=11)
    rng = np.random.default_rng(123)
    ohlcv = np.column_stack(
        [
            100.0 + np.cumsum(rng.normal(0, 1.0, 24)),
            102.0 + np.cumsum(rng.normal(0, 1.0, 24)),
            98.0 + np.cumsum(rng.normal(0, 1.0, 24)),
            100.5 + np.cumsum(rng.normal(0, 1.0, 24)),
            np.full(24, 1_000_000.0),
        ]
    ).astype(np.float32)
    x_dates = next_trading_dates("2026-10-01", 24)
    y_dates = next_trading_dates(x_dates[-1], 5)

    # max_context=64 triggers KV-cache path (24 + 5 <= 64)
    pred_kv = KronosPredictorNumpy(model, tokenizer, max_context=64).predict_ohlcv(
        ohlcv, x_dates, y_dates, pred_len=5, temperature=1.0, top_k=1, top_p=1.0, sample_count=1
    )
    assert pred_kv.shape == (5, 6)
    assert np.all(np.isfinite(pred_kv))

    # Actually exercise the non-cached sliding-window branch (init_len + pred_len > max_context)
    # and the lookback-truncation path (init_len > max_context)
    pred_sw_28 = KronosPredictorNumpy(model, tokenizer, max_context=28).predict_ohlcv(
        ohlcv, x_dates, y_dates, pred_len=5, temperature=1.0, top_k=1, top_p=1.0, sample_count=1
    )
    assert pred_sw_28.shape == (5, 6)
    assert np.all(np.isfinite(pred_sw_28))
    # First 4 generated steps share exact same prefix, decoder only drops 1 oldest token -> OHLC within 0.05
    np.testing.assert_allclose(pred_sw_28[:, :4], pred_kv[:, :4], atol=0.05)

    # Truncation path: passing 24 bars into max_context=16 must match passing the last 16 bars directly
    pred_trunc_a = KronosPredictorNumpy(model, tokenizer, max_context=16).predict_ohlcv(
        ohlcv, x_dates, y_dates, pred_len=5, temperature=1.0, top_k=1, top_p=1.0, sample_count=1
    )
    pred_trunc_b = KronosPredictorNumpy(model, tokenizer, max_context=16).predict_ohlcv(
        ohlcv[-16:], x_dates[-16:], y_dates, pred_len=5, temperature=1.0, top_k=1, top_p=1.0, sample_count=1
    )
    np.testing.assert_allclose(pred_trunc_a, pred_trunc_b, rtol=1e-6, atol=1e-6)

    # pred_len <= 0 must raise ValueError (not silently return full history via decoded[:, -0:, :])
    with pytest.raises(ValueError):
        KronosPredictorNumpy(model, tokenizer, max_context=64).predict_ohlcv(
            ohlcv, x_dates, [], pred_len=0, top_k=1
        )

    # Direct exact numerical parity check between full recompute and KV-cached incremental steps
    s1_in = np.array([[1, 3, 5, 7, 2, 4, 6]], dtype=np.int64)
    s2_in = np.array([[2, 4, 6, 1, 3, 5, 7]], dtype=np.int64)
    stamps = timestamps_to_array(x_dates[:7])[None, :, :]

    logits_full, ctx_full, _ = model.decode_s1_step(s1_in, s2_in, stamps, kv_caches=None, start_pos=0)

    _, ctx_pre, kv = model.decode_s1_step(s1_in[:, :5], s2_in[:, :5], stamps[:, :5, :], kv_caches=None, start_pos=0)
    _, ctx_s5, kv = model.decode_s1_step(s1_in[:, 5:6], s2_in[:, 5:6], stamps[:, 5:6, :], kv_caches=kv, start_pos=5)
    logits_kv, ctx_s6, _ = model.decode_s1_step(s1_in[:, 6:7], s2_in[:, 6:7], stamps[:, 6:7, :], kv_caches=kv, start_pos=6)

    np.testing.assert_allclose(logits_kv, logits_full, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        np.concatenate([ctx_pre, ctx_s5, ctx_s6], axis=1), ctx_full, rtol=1e-5, atol=1e-5
    )


def test_kronos_engine_deterministic_ohlc_invariants_and_disable_switch(monkeypatch):
    model, tokenizer = _build_tiny_kronos(seed=99)
    engine = KronosEngine()
    engine._predictor = KronosPredictorNumpy(model, tokenizer, max_context=64, model_id="test/Kronos-tiny")

    dates = next_trading_dates("2026-10-01", 30)
    bars = [
        {
            "date": d,
            "open": 100.0 + i * 0.5,
            "high": 102.0 + i * 0.5,
            "low": 98.5 + i * 0.5,
            "close": 100.8 + i * 0.5,
            "volume": 20_000_000.0,
        }
        for i, d in enumerate(dates)
    ]

    r1 = engine.forecast_from_ohlcv_records("2330", bars, pred_len=5, sample_count=3)
    engine._result_cache.clear()
    r2 = engine.forecast_from_ohlcv_records("2330", bars, pred_len=5, sample_count=3)
    assert r1 is not None and r2 is not None
    assert r1.pred_1d_return_pct == r2.pred_1d_return_pct
    assert r1.pred_5d_return_pct == r2.pred_5d_return_pct
    assert len(r1.predicted_candles) == 5
    for c in r1.predicted_candles:
        assert float(c["high"]) >= max(float(c["open"]), float(c["close"]))
        assert 0.0 < float(c["low"]) <= min(float(c["open"]), float(c["close"]))

    # Short history (<20 bars) or invalid pred_len returns None safely
    assert engine.forecast_from_ohlcv_records("2330", bars[:10]) is None
    assert engine.forecast_from_ohlcv_records("2330", bars, pred_len=0) is None

    # Intraday / MI_INDEX close update on the SAME last_date must NOT return stale cached result
    bars_updated = list(bars[:-1]) + [
        {
            "date": dates[-1],
            "open": bars[-1]["open"],
            "high": bars[-1]["high"] + 15.0,
            "low": bars[-1]["low"],
            "close": bars[-1]["close"] + 12.0,
            "volume": 35_000_000.0,
        }
    ]
    r_upd = engine.forecast_from_ohlcv_records("2330", bars_updated, pred_len=5, sample_count=3)
    assert r_upd is not None
    assert r_upd.last_close == round(bars_updated[-1]["close"], 2)
    assert r_upd.last_close != r1.last_close

    # Different sample_count with same bars must NOT collide in cache
    r_sc1 = engine.forecast_from_ohlcv_records("2330", bars, pred_len=5, sample_count=1)
    assert r_sc1 is not None and r_sc1.sample_count == 1

    # Disable switch turns off Kronos cleanly
    monkeypatch.setenv("TW_MONITOR_ENABLE_KRONOS", "0")
    assert engine.forecast_from_ohlcv_records("2330", bars) is None


def test_kronos_engine_retries_after_transient_load_failure_backoff(monkeypatch):
    calls = {"count": 0}
    model, tokenizer = _build_tiny_kronos(seed=13)

    def flaky_download(*_args, **_kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("Simulated HF 503")
        return {}, Path("dummy")

    monkeypatch.setattr("app.engine.kronos_model.download_hf_repo_files", flaky_download)
    monkeypatch.setattr("app.engine.kronos_model.load_safetensors", lambda _p: {})
    monkeypatch.setattr("app.engine.kronos_model.KronosTokenizerNumpy", lambda _c, _w: tokenizer)
    monkeypatch.setattr("app.engine.kronos_model.KronosModelNumpy", lambda _c, _w: model)

    engine = KronosEngine(fail_backoff_seconds=60.0)
    # 1st attempt fails and enters backoff
    assert engine.ensure_loaded() is None
    assert calls["count"] == 1
    # Immediate 2nd attempt stays in backoff (does not hammer HF)
    assert engine.ensure_loaded() is None
    assert calls["count"] == 1
    # Once backoff expires, engine retries and succeeds
    engine._load_fail_ts -= 120.0
    loaded = engine.ensure_loaded()
    assert loaded is not None
    assert calls["count"] == 3  # tokenizer + model download succeeded


def test_predictor_kronos_regime_gated_blending_and_nan_safety():
    raw = RawFinancialMetrics(eps=45.0, gross_margin=55.0, pe_ratio=18.0, revenue_yoy=20.0, revenue_qoq=6.0)
    base = QuoteSnapshot(
        symbol="2330",
        name="台積電",
        sector="半導體晶圓代工",
        is_etf=False,
        price=2010.0,
        ma5=2050.0,
        ma20=2080.0,
        ma60=2100.0,
        rsi_14=42.0,
        volatility_pct=30.0,
    )
    m = analyze_financial_metrics(base, raw)
    d = generate_decision(base, m, [], {"score_0_100": 50.0, "overall_label": "中立", "total": 0})

    kronos_bull = KronosPredictionResult(
        model_id="NeoQuasar/Kronos-mini",
        lookback_days=120,
        sample_count=5,
        last_close=2010.0,
        last_trade_date="2026-12-11",
        pred_1d_return_pct=2.5,
        pred_5d_return_pct=5.5,
        pred_30d_return_pct=None,
        predicted_candles=[
            {"date": "2026-12-14", "open": 2015.0, "high": 2070.0, "low": 2005.0, "close": 2060.0}
        ],
    )

    # 1. Quiet day (no US overnight macro): Kronos 1D gets full 8% weight, 5D gets 8%, 5 factors total
    p_no_k = generate_prediction(base, raw, m, d)
    p_quiet = generate_prediction(base, raw, m, d, kronos_forecast=kronos_bull)
    assert len(p_no_k.factors) == 4
    assert len(p_quiet.factors) == 5
    assert p_quiet.factors[-1].name == "Kronos K線AI預測"
    assert p_quiet.kronos is not None
    assert p_quiet.kronos.blend_weight_1d == 0.08
    assert p_quiet.kronos.blend_weight_5d == 0.08
    assert p_quiet.tomorrow is not None and p_no_k.tomorrow is not None
    assert p_quiet.tomorrow.predicted_return_pct > p_no_k.tomorrow.predicted_return_pct
    assert p_quiet.short_term is not None and p_no_k.short_term is not None
    assert p_quiet.short_term.predicted_return_pct > p_no_k.short_term.predicted_return_pct

    # 2. Severe US overnight crash day (|macro_1d| >= 2.2%): Kronos 1D weight MUST attenuate to 0.0!
    crash_macro = OvernightMacroSnapshot(
        trade_date="2026-12-10",
        sp500_change_pct=-2.91,
        sox_change_pct=-4.69,
        tsm_adr_change_pct=-5.03,
        vix_level=26.23,
        vix_change_pct=26.53,
        is_fresh_for_tw=True,
    )
    crash_q = base.model_copy(update={"overnight_macro": crash_macro})
    p_crash_no_k = generate_prediction(crash_q, raw, m, d)
    p_crash_k = generate_prediction(crash_q, raw, m, d, kronos_forecast=kronos_bull)
    assert p_crash_k.kronos is not None
    assert p_crash_k.kronos.blend_weight_1d == 0.0
    assert p_crash_k.tomorrow is not None and p_crash_no_k.tomorrow is not None
    assert p_crash_k.tomorrow.predicted_return_pct == p_crash_no_k.tomorrow.predicted_return_pct

    # 3. Non-finite or boolean Kronos payload is safely ignored without poisoning
    bad_kronos = {"pred_1d_return_pct": float("nan"), "pred_5d_return_pct": float("inf")}
    p_bad = generate_prediction(base, raw, m, d, kronos_forecast=bad_kronos)
    assert p_bad.kronos is None
    assert len(p_bad.factors) == 4
    assert math.isfinite(p_bad.predicted_return_pct)

    bool_kronos = {"pred_1d_return_pct": True, "pred_5d_return_pct": False}
    p_bool = generate_prediction(base, raw, m, d, kronos_forecast=bool_kronos)
    assert p_bool.kronos is None

    # Non-finite candle entries are stripped rather than crashing JSON serialization
    dirty_candles = {
        "pred_1d_return_pct": 1.0,
        "pred_5d_return_pct": 2.0,
        "predicted_candles": [
            {"date": "2026-12-14", "open": 100.0, "high": 102.0, "low": 99.0, "close": 101.0},
            {"date": "2026-12-15", "open": float("nan"), "high": 102.0, "low": 99.0, "close": 101.0},
        ],
    }
    p_dirty = generate_prediction(base, raw, m, d, kronos_forecast=dirty_candles)
    assert p_dirty.kronos is not None
    assert len(p_dirty.kronos.predicted_candles) == 1


def test_volatility_adaptive_macro_beta_2x_etf_tail_bounds_and_vix_band_widening():
    raw = RawFinancialMetrics()
    crash_macro = OvernightMacroSnapshot(
        trade_date="2026-12-10",
        sp500_change_pct=-2.91,
        sox_change_pct=-4.69,
        tsm_adr_change_pct=-5.03,
        vix_level=26.23,
        vix_change_pct=26.53,
        is_fresh_for_tw=True,
    )
    calm_macro = OvernightMacroSnapshot(
        trade_date="2026-12-10",
        sp500_change_pct=-0.30,
        sox_change_pct=-0.50,
        tsm_adr_change_pct=-0.40,
        vix_level=15.0,
        vix_change_pct=1.0,
        is_fresh_for_tw=True,
    )

    low_vol_tech = QuoteSnapshot(
        symbol="2357",
        name="華碩",
        sector="AI PC",
        is_etf=False,
        price=750.0,
        ma5=750.0,
        ma20=750.0,
        ma60=750.0,
        rsi_14=50.0,
        volatility_pct=22.0,
        overnight_macro=crash_macro,
    )
    high_vol_tech = low_vol_tech.model_copy(
        update={"symbol": "2454", "name": "聯發科", "sector": "IC 設計", "volatility_pct": 58.0}
    )
    etf_2x = low_vol_tech.model_copy(
        update={
            "symbol": "00631L",
            "name": "元大台灣50正2",
            "sector": "槓桿型 ETF (2X)",
            "is_etf": True,
            "price": 24.5,
            "ma5": 24.5,
            "ma20": 24.5,
            "ma60": 24.5,
            "volatility_pct": 62.0,
        }
    )

    m = analyze_financial_metrics(low_vol_tech, raw)
    d = generate_decision(low_vol_tech, m, [], {"score_0_100": 50.0, "overall_label": "中立", "total": 0})
    p_low = generate_prediction(low_vol_tech, raw, m, d)
    p_high = generate_prediction(high_vol_tech, raw, m, d)
    p_2x = generate_prediction(etf_2x, raw, m, d)

    assert p_low.tomorrow is not None and p_high.tomorrow is not None and p_2x.tomorrow is not None
    # High-volatility tech name must drop more sharply than low-volatility tech name on same US crash
    assert p_high.tomorrow.predicted_return_pct < p_low.tomorrow.predicted_return_pct - 0.8
    # 2x leveraged ETF must NOT be artificially clipped at -3.5% during severe US semi/VIX crash
    assert p_2x.tomorrow.predicted_return_pct < -3.8

    # VIX panic spike widens relative 1D price band compared to calm session
    p_calm = generate_prediction(low_vol_tech.model_copy(update={"overnight_macro": calm_macro}), raw, m, d)
    assert p_calm.tomorrow is not None
    band_crash = (p_low.tomorrow.predicted_high - p_low.tomorrow.predicted_low) / p_low.tomorrow.predicted_price  # type: ignore[operator]
    band_calm = (p_calm.tomorrow.predicted_high - p_calm.tomorrow.predicted_low) / p_calm.tomorrow.predicted_price  # type: ignore[operator]
    assert band_crash > band_calm * 1.12


@pytest.mark.asyncio
async def test_mi_index_patches_ohlcv_history_and_stale_twii(monkeypatch):
    import pandas as pd
    from app.providers.market_data import MarketDataProvider, TWSECache

    # 1. Verify TWSECache extracts OHLC + official TAIEX close from MI_INDEX
    fake_payload = {
        "stat": "OK",
        "tables": [
            {
                "title": "115年12月11日 價格指數(臺灣證券交易所)",
                "data": [["發行量加權股價指數", "36,814.39", "-", "2,065.73", "-5.31"]],
            },
            {
                "title": "115年12月11日 每日收盤行情(全部(不含權證、牛熊證、可展延牛熊證))",
                "data": [
                    ["2330", "台積電", "39,832,879", "120,000", "80,000,000,000", "2,040.00", "2,055.00", "2,005.00", "2,010.00", "<p>-</p>", "100.00"],
                ],
            },
        ],
    }

    class FakeResp:
        status_code = 200
        def json(self):
            return fake_payload

    class FakeClient:
        def __init__(self, **_kwargs):
            pass
        async def __aenter__(self):
            return self
        async def __aexit__(self, *_args):
            return False
        async def get(self, *_args, **_kwargs):
            return FakeResp()

    monkeypatch.setattr("app.providers.market_data.httpx.AsyncClient", FakeClient)
    cache = TWSECache()
    row = await cache.get_mi_index("2330")
    twii = await cache.get_mi_twii()
    assert row is not None
    assert row["open"] == 2040.0 and row["high"] == 2055.0 and row["low"] == 2005.0 and row["close"] == 2010.0
    assert twii is not None and twii["close"] == 36814.39

    # 2. Verify OvernightMacroCache patches stale ^TWII returns using official MI_INDEX TAIEX close
    provider = MarketDataProvider()
    provider.macro_cache._data = {
        "trade_date": "2026-12-11",
        "sp500_change_pct": 0.62,
        "twii_return_20d": -9.77,
        "twii_return_60d": -17.17,
        "_twii_last_date": "2026-12-10",
        "_twii_closes_tail": [40000.0] * 60 + [38880.12],
    }
    provider.macro_cache._ts = 1e12
    snap = await provider.macro_cache.get_snapshot(
        "2026-12-11", mi_twii={"trade_date": "2026-12-11", "close": 36814.39}
    )
    assert snap is not None
    # Updated 20D return uses 36814.39 / 40000 - 1 = -7.96% instead of stale -9.77%
    assert snap.twii_return_20d == round((36814.39 - 40000.0) / 40000.0 * 100.0, 2)

    # 3. Verify TPEX (OTC) stock lazily fetches MI_INDEX TAIEX to patch stale ^TWII
    #    even when no TWSE stock has been fetched yet (_mi_index_twii is None).
    otc_provider = MarketDataProvider()

    async def fake_none(_sym: str):
        return None

    async def fake_tpex_q(_sym: str):
        return {
            "Date": "1151211",
            "SecuritiesCompanyCode": "6488",
            "CompanyName": "環球晶",
            "Open": "518.00",
            "High": "522.00",
            "Low": "497.50",
            "Close": "505.00",
            "Change": "-44.00",
            "TradingShares": "4697000",
        }

    async def fake_mi_twii():
        return {"trade_date": "2026-12-11", "close": 36814.39}

    monkeypatch.setattr(otc_provider.twse_cache, "get_bwibbu", fake_none)
    monkeypatch.setattr(otc_provider.twse_cache, "get_day_all", fake_none)
    monkeypatch.setattr(otc_provider.twse_cache, "get_t86", fake_none)
    monkeypatch.setattr(otc_provider.twse_cache, "get_tpex_quote", fake_tpex_q)
    monkeypatch.setattr(otc_provider.twse_cache, "get_tpex_pe", fake_none)
    monkeypatch.setattr(otc_provider.twse_cache, "get_mi_twii", fake_mi_twii)
    monkeypatch.setattr(
        otc_provider,
        "_fetch_yfinance_sync",
        lambda _sym, _etf: {
            "ok": True,
            "yf_symbol": "6488.TWO",
            "market": "TPEX",
            "price": 549.0,
            "last_trade_date": "2026-12-10",
            "_closes_tail": [500.0] * 60 + [549.0],
        },
    )
    otc_provider.macro_cache._data = {
        "trade_date": "2026-12-10",
        "sp500_change_pct": -2.91,
        "twii_return_20d": -9.77,
        "twii_return_60d": -17.17,
        "_twii_last_date": "2026-12-10",
        "_twii_closes_tail": [40000.0] * 60 + [38880.12],
    }
    otc_provider.macro_cache._ts = 1e12
    otc_q, _ = await otc_provider.fetch_market_and_financials("6488")
    assert otc_q.last_trade_date == "2026-12-11"
    assert otc_q.overnight_macro is not None
    assert otc_q.overnight_macro.twii_return_20d == round((36814.39 - 40000.0) / 40000.0 * 100.0, 2)


@pytest.mark.asyncio
async def test_pipeline_runs_kronos_on_ohlcv_and_falls_back_gracefully_on_error(tmp_path: Path):
    dates = next_trading_dates("2026-10-01", 25)
    ohlcv = [
        {"date": d, "open": 100.0 + i, "high": 102.0 + i, "low": 99.0 + i, "close": 101.0 + i, "volume": 1e6}
        for i, d in enumerate(dates)
    ]

    class OHLCVMarketProvider:
        async def resolve_symbol_meta(self, symbol: str) -> tuple[str, str, bool]:
            return "台積電", "半導體", False

        async def fetch_market_and_financials(self, symbol: str) -> tuple[QuoteSnapshot, RawFinancialMetrics]:
            return (
                QuoteSnapshot(
                    symbol=symbol,
                    name="台積電",
                    sector="半導體",
                    is_etf=False,
                    price=125.0,
                    ma5=123.0,
                    ma20=115.0,
                    ma60=110.0,
                    rsi_14=58.0,
                    volatility_pct=25.0,
                    ohlcv_history=ohlcv,
                ),
                RawFinancialMetrics(eps=45.0, gross_margin=55.0, pe_ratio=18.0, revenue_yoy=20.0, revenue_qoq=5.0),
            )

    class SimpleNewsProvider:
        async def fetch_news_and_earnings(self, symbol: str, name: str, is_etf: bool = False):
            return (
                [
                    NewsItem(
                        id="n1",
                        symbol=symbol,
                        title="法說報喜",
                        source="鉅亨網",
                        url="https://example.com/1",
                        published_at="2026-12-11T08:00:00+00:00",
                        sentiment="利多",
                        sentiment_score=0.6,
                    )
                ],
                EarningsBrief(headline="h", highlights=[], sources=["鉅亨網"]),
            )

    model, tokenizer = _build_tiny_kronos(seed=5)
    tiny_engine = KronosEngine()
    tiny_engine._predictor = KronosPredictorNumpy(model, tokenizer, max_context=64, model_id="NeoQuasar/Kronos-mini")

    db = MonitorDatabase(db_path=tmp_path / "kronos_pipe.db")
    pipe = AnalysisPipeline(
        db=db,
        market_provider=OHLCVMarketProvider(),  # type: ignore[arg-type]
        news_provider=SimpleNewsProvider(),  # type: ignore[arg-type]
        kronos_engine=tiny_engine,
    )
    report = await pipe.run("2330", trigger="manual")
    assert report.prediction is not None
    assert report.prediction.kronos is not None
    assert len(report.prediction.kronos.predicted_candles) == 5
    assert len(report.prediction.factors) == 5
    assert "Kronos K線AI" in report.pipeline_steps[-1].detail

    # Failure in Kronos inference must never crash the pipeline
    class FailingKronosEngine(KronosEngine):
        def forecast_from_ohlcv_records(self, *args, **kwargs):
            raise RuntimeError("Simulated Kronos OOM")

    pipe_fail = AnalysisPipeline(
        db=db,
        market_provider=OHLCVMarketProvider(),  # type: ignore[arg-type]
        news_provider=SimpleNewsProvider(),  # type: ignore[arg-type]
        kronos_engine=FailingKronosEngine(),
    )
    report_fallback = await pipe_fail.run("2330", trigger="manual")
    assert report_fallback.prediction is not None
    assert report_fallback.prediction.kronos is None
    assert len(report_fallback.prediction.factors) == 4
