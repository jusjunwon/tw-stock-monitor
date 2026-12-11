"""
Pure-NumPy inference engine for Kronos: A Foundation Model for the Language of Financial Markets
(https://github.com/shiyu-coder/Kronos, AAAI 2026).

Loads official pre-trained Hugging Face checkpoints (e.g., NeoQuasar/Kronos-mini +
NeoQuasar/Kronos-Tokenizer-2k, or NeoQuasar/Kronos-small + NeoQuasar/Kronos-Tokenizer-base)
directly from `model.safetensors` + `config.json` without requiring PyTorch at runtime.
This keeps memory footprint under ~80 MB so Kronos runs live on both local machines and
512 MB cloud containers (e.g., Render free tier), while preserving exact mathematical
equivalence to the official PyTorch implementation.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import struct
import threading
import time
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from app.config import DATA_DIR

logger = logging.getLogger(__name__)

DEFAULT_KRONOS_MODEL_REPO = os.environ.get("TW_MONITOR_KRONOS_MODEL", "NeoQuasar/Kronos-mini")
DEFAULT_KRONOS_TOKENIZER_REPO = os.environ.get(
    "TW_MONITOR_KRONOS_TOKENIZER",
    "NeoQuasar/Kronos-Tokenizer-2k"
    if "mini" in os.environ.get("TW_MONITOR_KRONOS_MODEL", "NeoQuasar/Kronos-mini").lower()
    else "NeoQuasar/Kronos-Tokenizer-base",
)
DEFAULT_KRONOS_MAX_CONTEXT = 2048 if "mini" in DEFAULT_KRONOS_MODEL_REPO.lower() else 512
DEFAULT_KRONOS_CACHE_DIR = Path(
    os.environ.get("TW_MONITOR_KRONOS_CACHE_DIR", str(DATA_DIR / "kronos_cache"))
)

HF_BASE_URL = "https://huggingface.co"


# ---------------------------------------------------------------------------
# Minimal safetensors loader (pure stdlib + NumPy, zero external deps)
# ---------------------------------------------------------------------------


def load_safetensors(path: Path) -> dict[str, np.ndarray]:
    """Read a .safetensors file into a dict of NumPy arrays (float32 / int64)."""
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"Invalid safetensors file (too small): {path}")
    header_len = struct.unpack("<Q", raw[:8])[0]
    header_end = 8 + header_len
    if header_end > len(raw):
        raise ValueError(f"Corrupted safetensors header in {path}")
    header = json.loads(raw[8:header_end].decode("utf-8"))
    data_buf = memoryview(raw)[header_end:]

    tensors: dict[str, np.ndarray] = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        dtype_str = meta["dtype"]
        shape = tuple(meta["shape"])
        start, end = meta["data_offsets"]
        if start < 0 or end < start or end > len(data_buf):
            raise ValueError(f"Invalid safetensors data_offsets ({start}, {end}) for {name}")
        chunk = data_buf[start:end]
        if dtype_str == "F32":
            arr = np.frombuffer(chunk, dtype="<f4").reshape(shape).copy()
        elif dtype_str == "F16":
            arr = np.frombuffer(chunk, dtype="<f2").reshape(shape).astype(np.float32)
        elif dtype_str == "BF16":
            u16 = np.frombuffer(chunk, dtype="<u2").astype(np.uint32) << 16
            arr = u16.view("<f4").reshape(shape).copy()
        elif dtype_str == "I64":
            arr = np.frombuffer(chunk, dtype="<i8").reshape(shape).copy()
        elif dtype_str == "I32":
            arr = np.frombuffer(chunk, dtype="<i4").reshape(shape).astype(np.int64)
        else:
            raise ValueError(f"Unsupported safetensors dtype '{dtype_str}' for {name}")
        tensors[name] = arr
    return tensors


def download_hf_repo_files(
    repo_id: str,
    cache_dir: Path = DEFAULT_KRONOS_CACHE_DIR,
    revision: str = "main",
    timeout: float = 60.0,
) -> tuple[dict[str, Any], Path]:
    """Ensure `config.json` and `model.safetensors` from a Hugging Face repo exist locally."""
    safe_name = f"{repo_id.replace('/', '__')}__{revision}"
    local_dir = cache_dir / safe_name
    local_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = local_dir / "config.json"
    weights_path = local_dir / "model.safetensors"

    if not cfg_path.exists() or not weights_path.exists():
        headers = {"User-Agent": "tw-stock-monitor/kronos-numpy"}
        tmp_suffix = f".{os.getpid()}.{threading.get_ident()}.tmp"
        with httpx.Client(follow_redirects=True, timeout=timeout, headers=headers) as client:
            if not cfg_path.exists():
                url = f"{HF_BASE_URL}/{repo_id}/resolve/{revision}/config.json"
                tmp = cfg_path.with_name(cfg_path.name + tmp_suffix)
                try:
                    resp = client.get(url)
                    resp.raise_for_status()
                    tmp.write_bytes(resp.content)
                    tmp.replace(cfg_path)
                except Exception:
                    tmp.unlink(missing_ok=True)
                    raise
            if not weights_path.exists():
                url = f"{HF_BASE_URL}/{repo_id}/resolve/{revision}/model.safetensors"
                tmp = weights_path.with_name(weights_path.name + tmp_suffix)
                try:
                    with client.stream("GET", url) as resp:
                        resp.raise_for_status()
                        with open(tmp, "wb") as f:
                            for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                                f.write(chunk)
                    tmp.replace(weights_path)
                except Exception:
                    tmp.unlink(missing_ok=True)
                    raise

    config = json.loads(cfg_path.read_text(encoding="utf-8"))
    return config, weights_path


# ---------------------------------------------------------------------------
# Core Transformer & Quantizer primitives (exact eval-mode parity with PyTorch)
# ---------------------------------------------------------------------------


def _rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32)
    return (x / np.sqrt(ms + np.float32(eps))) * weight


def _silu(x: np.ndarray) -> np.ndarray:
    # Numerically stable SiLU = x * sigmoid(x)
    x_clip = np.clip(x, -60.0, 60.0)
    return x / (np.float32(1.0) + np.exp(-x_clip))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


def _linear(x: np.ndarray, weight_t: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
    out = x @ weight_t
    if bias is not None:
        out = out + bias
    return out


def _rotate_half(x: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def _rope_cos_sin(inv_freq: np.ndarray, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    freqs = np.outer(positions.astype(np.float32), inv_freq.astype(np.float32))
    emb = np.concatenate([freqs, freqs], axis=-1)
    return np.cos(emb)[None, None, :, :], np.sin(emb)[None, None, :, :]


def _apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    return (x * cos) + (_rotate_half(x) * sin)


class _TransformerBlockNumpy:
    """Eval-mode mirror of shiyu-coder/Kronos `TransformerBlock` with optional KV-cache."""

    def __init__(self, weights: dict[str, np.ndarray], prefix: str) -> None:
        self.norm1_w = weights[f"{prefix}.norm1.weight"]
        self.norm2_w = weights[f"{prefix}.norm2.weight"]

        attn = f"{prefix}.self_attn"
        self.q_wt = np.ascontiguousarray(weights[f"{attn}.q_proj.weight"].T)
        self.q_b = weights[f"{attn}.q_proj.bias"]
        self.k_wt = np.ascontiguousarray(weights[f"{attn}.k_proj.weight"].T)
        self.k_b = weights[f"{attn}.k_proj.bias"]
        self.v_wt = np.ascontiguousarray(weights[f"{attn}.v_proj.weight"].T)
        self.v_b = weights[f"{attn}.v_proj.bias"]
        self.o_wt = np.ascontiguousarray(weights[f"{attn}.out_proj.weight"].T)
        self.o_b = weights[f"{attn}.out_proj.bias"]
        self.inv_freq = weights[f"{attn}.rotary.inv_freq"]

        self.d_model = int(self.norm1_w.shape[0])
        self.head_dim = int(self.inv_freq.shape[0]) * 2
        self.n_heads = self.d_model // self.head_dim
        self.scale = np.float32(1.0 / math.sqrt(self.head_dim))

        ffn = f"{prefix}.ffn"
        self.w1_wt = np.ascontiguousarray(weights[f"{ffn}.w1.weight"].T)
        self.w2_wt = np.ascontiguousarray(weights[f"{ffn}.w2.weight"].T)
        self.w3_wt = np.ascontiguousarray(weights[f"{ffn}.w3.weight"].T)

    def forward(
        self,
        x: np.ndarray,
        kv_cache: tuple[np.ndarray, np.ndarray] | None = None,
        start_pos: int = 0,
    ) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
        b, q_len, d = x.shape
        h = _rms_norm(x, self.norm1_w)

        q = _linear(h, self.q_wt, self.q_b).reshape(b, q_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = _linear(h, self.k_wt, self.k_b).reshape(b, q_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = _linear(h, self.v_wt, self.v_b).reshape(b, q_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)

        positions = np.arange(start_pos, start_pos + q_len, dtype=np.float32)
        cos, sin = _rope_cos_sin(self.inv_freq, positions)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if kv_cache is not None:
            k = np.concatenate([kv_cache[0], k], axis=2)
            v = np.concatenate([kv_cache[1], v], axis=2)
        new_cache = (k, v)

        kv_len = k.shape[2]
        scores = np.matmul(q, np.swapaxes(k, -2, -1)) * self.scale
        if q_len > 1:
            # Causal mask: query position (start_pos + i) can attend to key positions <= (start_pos + i)
            q_pos = np.arange(start_pos, start_pos + q_len)[:, None]
            k_pos = np.arange(kv_len)[None, :]
            mask = k_pos > q_pos
            scores = np.where(mask[None, None, :, :], np.float32(-1e9), scores)

        attn_w = _softmax(scores, axis=-1)
        ctx = np.matmul(attn_w, v).transpose(0, 2, 1, 3).reshape(b, q_len, d)
        x = x + _linear(ctx, self.o_wt, self.o_b)

        h2 = _rms_norm(x, self.norm2_w)
        ffn_out = (_silu(h2 @ self.w1_wt) * (h2 @ self.w3_wt)) @ self.w2_wt
        x = x + ffn_out
        return x, new_cache


class KronosTokenizerNumpy:
    """Eval-mode mirror of `shiyu-coder/Kronos` KronosTokenizer (BSQuantizer + Enc/Dec Transformers)."""

    def __init__(self, config: dict[str, Any], weights: dict[str, np.ndarray]) -> None:
        self.s1_bits = int(config["s1_bits"])
        self.s2_bits = int(config["s2_bits"])
        self.codebook_dim = self.s1_bits + self.s2_bits
        self.q_scale = np.float32(1.0 / math.sqrt(self.codebook_dim))
        self.n_enc_blocks = int(config["n_enc_layers"]) - 1
        self.n_dec_blocks = int(config["n_dec_layers"]) - 1

        self.embed_wt = np.ascontiguousarray(weights["embed.weight"].T)
        self.embed_b = weights["embed.bias"]
        self.head_wt = np.ascontiguousarray(weights["head.weight"].T)
        self.head_b = weights["head.bias"]
        self.quant_embed_wt = np.ascontiguousarray(weights["quant_embed.weight"].T)
        self.quant_embed_b = weights["quant_embed.bias"]
        self.post_quant_wt = np.ascontiguousarray(weights["post_quant_embed.weight"].T)
        self.post_quant_b = weights["post_quant_embed.bias"]

        self.encoder = [_TransformerBlockNumpy(weights, f"encoder.{i}") for i in range(self.n_enc_blocks)]
        self.decoder = [_TransformerBlockNumpy(weights, f"decoder.{i}") for i in range(self.n_dec_blocks)]

        self._s1_powers = (1 << np.arange(self.s1_bits, dtype=np.int64))
        self._s2_powers = (1 << np.arange(self.s2_bits, dtype=np.int64))

    def encode(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Encode normalized OHLCVA (B, T, 6) into hierarchical discrete tokens (s1_ids, s2_ids)."""
        z = _linear(x.astype(np.float32), self.embed_wt, self.embed_b)
        for block in self.encoder:
            z, _ = block.forward(z)
        z = _linear(z, self.quant_embed_wt, self.quant_embed_b)

        # BSQuantizer: L2 normalize -> sign (> 0 => +1 else -1) -> LSB-first bit indices
        norms = np.linalg.norm(z, axis=-1, keepdims=True)
        z_norm = z / np.maximum(norms, np.float32(1e-12))
        bits = (z_norm > 0).astype(np.int64)
        s1_ids = np.sum(bits[:, :, : self.s1_bits] * self._s1_powers, axis=-1)
        s2_ids = np.sum(bits[:, :, self.s1_bits :] * self._s2_powers, axis=-1)
        return s1_ids, s2_ids

    def decode(self, s1_ids: np.ndarray, s2_ids: np.ndarray) -> np.ndarray:
        """Decode hierarchical discrete tokens (s1_ids, s2_ids) back to normalized OHLCVA (B, T, 6)."""
        b1 = ((s1_ids[..., None] & self._s1_powers) != 0).astype(np.float32)
        b2 = ((s2_ids[..., None] & self._s2_powers) != 0).astype(np.float32)
        bits = np.concatenate([b1, b2], axis=-1) * np.float32(2.0) - np.float32(1.0)
        quantized = bits * self.q_scale

        z = _linear(quantized, self.post_quant_wt, self.post_quant_b)
        for block in self.decoder:
            z, _ = block.forward(z)
        return _linear(z, self.head_wt, self.head_b)


class KronosModelNumpy:
    """Eval-mode mirror of `shiyu-coder/Kronos` autoregressive Transformer + DependencyAwareLayer."""

    def __init__(self, config: dict[str, Any], weights: dict[str, np.ndarray]) -> None:
        self.s1_bits = int(config["s1_bits"])
        self.s2_bits = int(config["s2_bits"])
        self.d_model = int(config["d_model"])
        self.n_layers = int(config["n_layers"])
        self.sqrt_d = np.float32(math.sqrt(self.d_model))

        # Hierarchical embedding
        self.emb_s1 = weights["embedding.emb_s1.weight"]
        self.emb_s2 = weights["embedding.emb_s2.weight"]
        self.fusion_wt = np.ascontiguousarray(weights["embedding.fusion_proj.weight"].T)
        self.fusion_b = weights["embedding.fusion_proj.bias"]

        # Temporal embedding (supports both learn_te=True and FixedEmbedding learn_te=False)
        def _get_te(name: str) -> np.ndarray:
            k1 = f"time_emb.{name}.weight"
            k2 = f"time_emb.{name}.emb.weight"
            return weights[k1] if k1 in weights else weights[k2]

        self.minute_emb = _get_te("minute_embed")
        self.hour_emb = _get_te("hour_embed")
        self.weekday_emb = _get_te("weekday_embed")
        self.day_emb = _get_te("day_embed")
        self.month_emb = _get_te("month_embed")

        # Main causal Transformer stack
        self.blocks = [_TransformerBlockNumpy(weights, f"transformer.{i}") for i in range(self.n_layers)]
        self.norm_w = weights["norm.weight"]

        # DualHead
        self.proj_s1_wt = np.ascontiguousarray(weights["head.proj_s1.weight"].T)
        self.proj_s1_b = weights["head.proj_s1.bias"]
        self.proj_s2_wt = np.ascontiguousarray(weights["head.proj_s2.weight"].T)
        self.proj_s2_b = weights["head.proj_s2.bias"]

        # DependencyAwareLayer (Cross-Attention from sampled s1 token -> Transformer context)
        ca = "dep_layer.cross_attn"
        self.ca_q_wt = np.ascontiguousarray(weights[f"{ca}.q_proj.weight"].T)
        self.ca_q_b = weights[f"{ca}.q_proj.bias"]
        self.ca_k_wt = np.ascontiguousarray(weights[f"{ca}.k_proj.weight"].T)
        self.ca_k_b = weights[f"{ca}.k_proj.bias"]
        self.ca_v_wt = np.ascontiguousarray(weights[f"{ca}.v_proj.weight"].T)
        self.ca_v_b = weights[f"{ca}.v_proj.bias"]
        self.ca_o_wt = np.ascontiguousarray(weights[f"{ca}.out_proj.weight"].T)
        self.ca_o_b = weights[f"{ca}.out_proj.bias"]
        self.ca_inv_freq = weights[f"{ca}.rotary.inv_freq"]
        self.dep_norm_w = weights["dep_layer.norm.weight"]

        self.ca_head_dim = int(self.ca_inv_freq.shape[0]) * 2
        self.ca_n_heads = self.d_model // self.ca_head_dim
        self.ca_scale = np.float32(1.0 / math.sqrt(self.ca_head_dim))

    def _embed_inputs(
        self, s1_ids: np.ndarray, s2_ids: np.ndarray, stamp: np.ndarray
    ) -> np.ndarray:
        e1 = self.emb_s1[s1_ids] * self.sqrt_d
        e2 = self.emb_s2[s2_ids] * self.sqrt_d
        tok = _linear(np.concatenate([e1, e2], axis=-1), self.fusion_wt, self.fusion_b)
        st = stamp.astype(np.int64)
        te = (
            self.minute_emb[np.clip(st[:, :, 0], 0, self.minute_emb.shape[0] - 1)]
            + self.hour_emb[np.clip(st[:, :, 1], 0, self.hour_emb.shape[0] - 1)]
            + self.weekday_emb[np.clip(st[:, :, 2], 0, self.weekday_emb.shape[0] - 1)]
            + self.day_emb[np.clip(st[:, :, 3], 0, self.day_emb.shape[0] - 1)]
            + self.month_emb[np.clip(st[:, :, 4], 0, self.month_emb.shape[0] - 1)]
        )
        return tok + te

    def decode_s1_step(
        self,
        s1_ids: np.ndarray,
        s2_ids: np.ndarray,
        stamp: np.ndarray,
        kv_caches: list[tuple[np.ndarray, np.ndarray]] | None = None,
        start_pos: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
        """Run Transformer blocks (full prefill or single-token KV-cached step)."""
        x = self._embed_inputs(s1_ids, s2_ids, stamp)
        new_caches: list[tuple[np.ndarray, np.ndarray]] = []
        for idx, block in enumerate(self.blocks):
            prev_kv = kv_caches[idx] if kv_caches is not None else None
            x, kv = block.forward(x, kv_cache=prev_kv, start_pos=start_pos)
            new_caches.append(kv)
        context = _rms_norm(x, self.norm_w)
        s1_logits = _linear(context[:, -1, :], self.proj_s1_wt, self.proj_s1_b)
        return s1_logits, context, new_caches

    def decode_s2_last(self, full_context: np.ndarray, sample_s1: np.ndarray) -> np.ndarray:
        """
        Condition s2 prediction on `full_context` (B, T, D) and sampled `sample_s1` (B, 1).
        Matches official `Kronos.decode_s2` + `DependencyAwareLayer` in eval mode (`is_causal=False`).
        """
        b, t_len, d = full_context.shape
        # Official line 1272: sibling_embed = self.embedding.emb_s1(s1_ids) (no sqrt(d) scale)
        sibling = self.emb_s1[sample_s1]  # (B, 1, D)

        q = _linear(sibling, self.ca_q_wt, self.ca_q_b).reshape(b, 1, self.ca_n_heads, self.ca_head_dim).transpose(0, 2, 1, 3)
        k = _linear(full_context, self.ca_k_wt, self.ca_k_b).reshape(b, t_len, self.ca_n_heads, self.ca_head_dim).transpose(0, 2, 1, 3)
        v = _linear(full_context, self.ca_v_wt, self.ca_v_b).reshape(b, t_len, self.ca_n_heads, self.ca_head_dim).transpose(0, 2, 1, 3)

        # Official RoPE uses q_len=1 -> pos=0 (cos=1, sin=0 -> identity rotation)
        cos, sin = _rope_cos_sin(self.ca_inv_freq, np.zeros((1,), dtype=np.float32))
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        scores = np.matmul(q, np.swapaxes(k, -2, -1)) * self.ca_scale
        attn_w = _softmax(scores, axis=-1)
        attn_out = np.matmul(attn_w, v).transpose(0, 2, 1, 3).reshape(b, 1, d)
        attn_out = _linear(attn_out, self.ca_o_wt, self.ca_o_b)

        # Only last position is read by auto_regressive_inference (`s2_logits[:, -1, :]`)
        x2_last = _rms_norm(full_context[:, -1:, :] + attn_out, self.dep_norm_w)
        return _linear(x2_last[:, 0, :], self.proj_s2_wt, self.proj_s2_b)


# ---------------------------------------------------------------------------
# Sampling & Autoregressive Forecaster
# ---------------------------------------------------------------------------


def _sample_from_logits(
    logits: np.ndarray,
    rng: np.random.Generator,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.9,
) -> np.ndarray:
    """Top-k / nucleus (top-p) sampling matching shiyu-coder/Kronos."""
    if top_k == 1 or temperature <= 1e-6:
        return np.argmax(logits, axis=-1, keepdims=True).astype(np.int64)

    scaled = logits.astype(np.float64) / max(float(temperature), 1e-6)
    vocab = scaled.shape[-1]

    if top_k > 0:
        k = min(max(int(top_k), 1), vocab)
        kth = np.partition(scaled, vocab - k, axis=-1)[:, vocab - k : vocab - k + 1]
        scaled = np.where(scaled < kth, -np.inf, scaled)
    if top_p < 1.0:
        order = np.argsort(-scaled, axis=-1)
        sorted_logits = np.take_along_axis(scaled, order, axis=-1)
        sorted_probs = _softmax(sorted_logits, axis=-1)
        cum_probs = np.cumsum(sorted_probs, axis=-1)
        remove = cum_probs > top_p
        remove[:, 1:] = remove[:, :-1].copy()
        remove[:, 0] = False
        inv_remove = np.zeros_like(remove)
        np.put_along_axis(inv_remove, order, remove, axis=-1)
        scaled = np.where(inv_remove, -np.inf, scaled)

    probs = _softmax(scaled, axis=-1)
    # Vectorized inverse-CDF sampling per batch element
    cdf = np.cumsum(probs, axis=-1)
    cdf[:, -1] = 1.0
    u = rng.random((probs.shape[0], 1))
    samples = np.argmax(cdf >= u, axis=-1, keepdims=True).astype(np.int64)
    return samples


def timestamps_to_array(timestamps: list[Any]) -> np.ndarray:
    """Convert list of datetime / date / pandas.Timestamp / ISO strings to (T, 5) [min, hr, wkday, day, month]."""
    out = np.zeros((len(timestamps), 5), dtype=np.float32)
    for i, ts in enumerate(timestamps):
        if isinstance(ts, str):
            s = ts.strip()[:19]
            if len(s) == 10:
                d = date.fromisoformat(s)
                out[i] = (0, 0, d.weekday(), d.day, d.month)
            else:
                # YYYY-MM-DD HH:MM:SS
                d = date.fromisoformat(s[:10])
                hr = int(s[11:13]) if len(s) >= 13 else 0
                mn = int(s[14:16]) if len(s) >= 16 else 0
                out[i] = (mn, hr, d.weekday(), d.day, d.month)
        elif hasattr(ts, "hour"):
            out[i] = (ts.minute, ts.hour, ts.weekday(), ts.day, ts.month)
        elif hasattr(ts, "weekday"):
            out[i] = (0, 0, ts.weekday(), ts.day, ts.month)
    return out


def next_trading_dates(last_date_str: str, n_days: int) -> list[str]:
    """Generate next `n_days` weekday (Mon-Fri) ISO dates after `last_date_str`."""
    try:
        cur = date.fromisoformat(last_date_str[:10])
    except Exception:
        cur = date.today()
    out: list[str] = []
    while len(out) < n_days:
        cur += timedelta(days=1)
        if cur.weekday() < 5:
            out.append(cur.isoformat())
    return out


class KronosPredictorNumpy:
    """High-level OHLCV K-line forecaster backed by official Hugging Face Kronos weights."""

    def __init__(
        self,
        model: KronosModelNumpy,
        tokenizer: KronosTokenizerNumpy,
        max_context: int = DEFAULT_KRONOS_MAX_CONTEXT,
        clip: float = 5.0,
        model_id: str = DEFAULT_KRONOS_MODEL_REPO,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_context = max_context
        self.clip = clip
        self.model_id = model_id

    def predict_ohlcv(
        self,
        ohlcv: np.ndarray,
        x_timestamps: list[Any],
        y_timestamps: list[Any],
        pred_len: int,
        temperature: float = 0.85,
        top_k: int = 0,
        top_p: float = 0.9,
        sample_count: int = 3,
        seed: int = 42,
    ) -> np.ndarray:
        """
        Forecast `pred_len` future K-line candles from historical OHLCV(A) array.

        Args:
            ohlcv: shape (T, 4), (T, 5), or (T, 6) for [open, high, low, close, (volume), (amount)].
            x_timestamps: length T timestamps.
            y_timestamps: length pred_len future timestamps.
        Returns:
            Array of shape (pred_len, 6): [open, high, low, close, volume, amount].
        """
        if pred_len < 1:
            raise ValueError(f"pred_len must be >= 1, got {pred_len}")
        arr = np.asarray(ohlcv, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] < 5 or arr.shape[1] < 4:
            raise ValueError(f"Expected OHLCV array of shape (T>=5, 4..6), got {arr.shape}")

        if arr.shape[1] == 4:
            vol = np.zeros((arr.shape[0], 1), dtype=np.float32)
            amt = np.zeros((arr.shape[0], 1), dtype=np.float32)
            x = np.concatenate([arr, vol, amt], axis=1)
        elif arr.shape[1] == 5:
            mean_price = np.mean(arr[:, :4], axis=1, keepdims=True)
            amt = arr[:, 4:5] * mean_price
            x = np.concatenate([arr, amt], axis=1)
        else:
            x = arr[:, :6].copy()

        if not np.all(np.isfinite(x)):
            raise ValueError("OHLCV input contains NaN or Inf values.")

        x_stamp = timestamps_to_array(x_timestamps)
        y_stamp = timestamps_to_array(y_timestamps)
        if x_stamp.shape[0] != x.shape[0] or y_stamp.shape[0] != pred_len:
            raise ValueError("Timestamp lengths do not match OHLCV / pred_len.")

        # Match official KronosPredictor: cap lookback to max_context before normalizing & encoding
        if x.shape[0] > self.max_context:
            x = x[-self.max_context :]
            x_stamp = x_stamp[-self.max_context :]

        x_mean = np.mean(x, axis=0)
        x_std = np.std(x, axis=0)
        x_norm = np.clip((x - x_mean) / (x_std + np.float32(1e-5)), -self.clip, self.clip)

        # Encode once (B=1) then tile across `sample_count` Monte Carlo paths
        s1_hist_1, s2_hist_1 = self.tokenizer.encode(x_norm[None, :, :])
        init_len = s1_hist_1.shape[1]

        effective_samples = 1 if (top_k == 1 or temperature <= 1e-6) else max(1, int(sample_count))
        s1_hist = np.repeat(s1_hist_1, effective_samples, axis=0)
        s2_hist = np.repeat(s2_hist_1, effective_samples, axis=0)
        full_stamp = np.repeat(
            np.concatenate([x_stamp, y_stamp], axis=0)[None, :, :],
            effective_samples,
            axis=0,
        )

        gen_s1 = np.zeros((effective_samples, pred_len), dtype=np.int64)
        gen_s2 = np.zeros((effective_samples, pred_len), dtype=np.int64)
        rng = np.random.default_rng(seed)

        # Sliding-window token buffers
        max_ctx = self.max_context
        use_kv_cache = (init_len + pred_len) <= max_ctx

        if use_kv_cache:
            # Fast O(1)-per-step KV-cached decoding: prefill ONCE at B=1 then tile across sample paths
            s1_logits_1, ctx_prefill_1, kv_caches_1 = self.model.decode_s1_step(
                s1_hist_1,
                s2_hist_1,
                full_stamp[:1, :init_len, :],
                kv_caches=None,
                start_pos=0,
            )
            if effective_samples > 1:
                s1_logits = np.repeat(s1_logits_1, effective_samples, axis=0)
                kv_caches = [
                    (
                        np.repeat(k_c, effective_samples, axis=0),
                        np.repeat(v_c, effective_samples, axis=0),
                    )
                    for k_c, v_c in kv_caches_1
                ]
            else:
                s1_logits = s1_logits_1
                kv_caches = kv_caches_1

            ctx_buf = np.empty(
                (effective_samples, init_len + pred_len, self.model.d_model), dtype=np.float32
            )
            ctx_buf[:, :init_len, :] = (
                np.repeat(ctx_prefill_1, effective_samples, axis=0)
                if effective_samples > 1
                else ctx_prefill_1
            )
            cur_len = init_len

            for step in range(pred_len):
                if step > 0:
                    s1_logits, ctx_new, kv_caches = self.model.decode_s1_step(
                        gen_s1[:, step - 1 : step],
                        gen_s2[:, step - 1 : step],
                        full_stamp[:, cur_len - 1 : cur_len, :],
                        kv_caches=kv_caches,
                        start_pos=cur_len - 1,
                    )
                    ctx_buf[:, cur_len - 1 : cur_len, :] = ctx_new

                sample_s1 = _sample_from_logits(
                    s1_logits, rng, temperature=temperature, top_k=top_k, top_p=top_p
                )
                s2_logits = self.model.decode_s2_last(ctx_buf[:, :cur_len, :], sample_s1)
                sample_s2 = _sample_from_logits(
                    s2_logits, rng, temperature=temperature, top_k=top_k, top_p=top_p
                )
                gen_s1[:, step] = sample_s1[:, 0]
                gen_s2[:, step] = sample_s2[:, 0]
                cur_len += 1
        else:
            # Sliding-window fallback when init_len + pred_len > max_context
            buf_s1 = np.zeros((effective_samples, max_ctx), dtype=np.int64)
            buf_s2 = np.zeros((effective_samples, max_ctx), dtype=np.int64)
            buf_len = min(init_len, max_ctx)
            start_idx = max(0, init_len - max_ctx)
            buf_s1[:, :buf_len] = s1_hist[:, start_idx : start_idx + buf_len]
            buf_s2[:, :buf_len] = s2_hist[:, start_idx : start_idx + buf_len]

            for step in range(pred_len):
                cur_seq_len = init_len + step
                win_len = min(cur_seq_len, max_ctx)
                in_s1 = buf_s1[:, :win_len]
                in_s2 = buf_s2[:, :win_len]
                ctx_start = max(0, cur_seq_len - max_ctx)
                cur_stamp = full_stamp[:, ctx_start:cur_seq_len, :]

                s1_logits, ctx_full, _ = self.model.decode_s1_step(in_s1, in_s2, cur_stamp)
                sample_s1 = _sample_from_logits(
                    s1_logits, rng, temperature=temperature, top_k=top_k, top_p=top_p
                )
                s2_logits = self.model.decode_s2_last(ctx_full, sample_s1)
                sample_s2 = _sample_from_logits(
                    s2_logits, rng, temperature=temperature, top_k=top_k, top_p=top_p
                )
                gen_s1[:, step] = sample_s1[:, 0]
                gen_s2[:, step] = sample_s2[:, 0]

                if cur_seq_len < max_ctx:
                    buf_s1[:, cur_seq_len] = sample_s1[:, 0]
                    buf_s2[:, cur_seq_len] = sample_s2[:, 0]
                else:
                    buf_s1[:, :-1] = buf_s1[:, 1:]
                    buf_s2[:, :-1] = buf_s2[:, 1:]
                    buf_s1[:, -1] = sample_s1[:, 0]
                    buf_s2[:, -1] = sample_s2[:, 0]

        full_s1 = np.concatenate([s1_hist, gen_s1], axis=1)
        full_s2 = np.concatenate([s2_hist, gen_s2], axis=1)
        total_len = init_len + pred_len
        dec_start = max(0, total_len - max_ctx)
        decoded = self.tokenizer.decode(
            full_s1[:, dec_start:total_len], full_s2[:, dec_start:total_len]
        )
        # Average across sample paths and denormalize
        preds_norm = np.mean(decoded[:, -pred_len:, :], axis=0)
        preds = preds_norm * (x_std + np.float32(1e-5)) + x_mean
        return preds


# ---------------------------------------------------------------------------
# Singleton Engine Manager with Thread-Safe Lazy Loading & Per-Symbol Caching
# ---------------------------------------------------------------------------


@dataclass
class KronosPredictionResult:
    model_id: str
    lookback_days: int
    sample_count: int
    last_close: float
    last_trade_date: str
    pred_1d_return_pct: float
    pred_5d_return_pct: float
    pred_30d_return_pct: float | None
    predicted_candles: list[dict[str, float | str]]


class KronosEngine:
    """Thread-safe lazy loader & cached inference wrapper for live Taiwan stock K-line forecasting."""

    def __init__(
        self,
        model_repo: str = DEFAULT_KRONOS_MODEL_REPO,
        tokenizer_repo: str = DEFAULT_KRONOS_TOKENIZER_REPO,
        cache_dir: Path = DEFAULT_KRONOS_CACHE_DIR,
        max_context: int = DEFAULT_KRONOS_MAX_CONTEXT,
        fail_backoff_seconds: float = 300.0,
    ) -> None:
        self.model_repo = model_repo
        self.tokenizer_repo = tokenizer_repo
        self.cache_dir = cache_dir
        self.max_context = max_context
        self.fail_backoff_seconds = fail_backoff_seconds
        self._predictor: KronosPredictorNumpy | None = None
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._load_fail_ts: float = 0.0
        self._result_cache: dict[tuple[Any, ...], KronosPredictionResult] = {}

    def is_enabled(self) -> bool:
        return os.environ.get("TW_MONITOR_ENABLE_KRONOS", "1") != "0"

    def _in_fail_backoff(self) -> bool:
        return (
            self._load_fail_ts > 0.0
            and (time.monotonic() - self._load_fail_ts) < self.fail_backoff_seconds
        )

    def ensure_loaded(self) -> KronosPredictorNumpy | None:
        if not self.is_enabled():
            return None
        if self._predictor is not None:
            return self._predictor
        if self._in_fail_backoff():
            return None
        with self._load_lock:
            if self._predictor is not None:
                return self._predictor
            if self._in_fail_backoff():
                return None
            try:
                tok_cfg, tok_path = download_hf_repo_files(self.tokenizer_repo, self.cache_dir)
                mod_cfg, mod_path = download_hf_repo_files(self.model_repo, self.cache_dir)
                tokenizer = KronosTokenizerNumpy(tok_cfg, load_safetensors(tok_path))
                model = KronosModelNumpy(mod_cfg, load_safetensors(mod_path))
                self._predictor = KronosPredictorNumpy(
                    model=model,
                    tokenizer=tokenizer,
                    max_context=self.max_context,
                    model_id=self.model_repo,
                )
                self._load_fail_ts = 0.0
                logger.info("Loaded Kronos model %s + %s (pure-NumPy)", self.model_repo, self.tokenizer_repo)
                return self._predictor
            except Exception as exc:
                self._load_fail_ts = time.monotonic()
                logger.warning("Kronos model unavailable (retry in %.0fs): %s", self.fail_backoff_seconds, exc)
                return None

    def forecast_from_ohlcv_records(
        self,
        symbol: str,
        ohlcv_history: list[dict[str, Any]],
        pred_len: int = 5,
        lookback: int = 120,
        sample_count: int = 5,
        temperature: float = 0.80,
        top_p: float = 0.90,
    ) -> KronosPredictionResult | None:
        """Run deterministic-seeded Kronos K-line forecast on OHLCV bar dicts."""
        if not self.is_enabled() or pred_len < 1 or len(ohlcv_history) < 20:
            return None

        clean_rows: list[tuple[str, float, float, float, float, float]] = []
        for bar in ohlcv_history:
            try:
                dt_s = str(bar.get("date", "")).strip()
                o = float(bar["open"])
                h = float(bar["high"])
                l = float(bar["low"])
                c = float(bar["close"])
                v = float(bar.get("volume", 0.0) or 0.0)
                if (
                    len(dt_s) >= 10
                    and all(math.isfinite(x) for x in (o, h, l, c, v))
                    and o > 0
                    and h > 0
                    and l > 0
                    and c > 0
                ):
                    clean_rows.append((dt_s[:10], o, h, l, c, max(0.0, v)))
            except (KeyError, TypeError, ValueError):
                continue

        if len(clean_rows) < 20:
            return None

        window = clean_rows[-lookback:]
        last_date = window[-1][0]
        last_close = window[-1][4]
        x_dates = [r[0] for r in window]
        y_dates = next_trading_dates(last_date, pred_len)
        ohlcv_arr = np.array([[r[1], r[2], r[3], r[4], r[5]] for r in window], dtype=np.float32)

        # Fingerprint full OHLCV window + params so intraday / MI_INDEX updates never hit stale cache
        bar_sig = hashlib.blake2b(ohlcv_arr.tobytes(), digest_size=8).digest()
        cache_key = (
            symbol.upper(),
            last_date,
            bar_sig,
            pred_len,
            lookback,
            sample_count,
            round(float(temperature), 3),
            round(float(top_p), 3),
        )
        with self._cache_lock:
            cached = self._result_cache.get(cache_key)
        if cached is not None:
            return cached

        predictor = self.ensure_loaded()
        if predictor is None:
            return None

        # Deterministic per-(symbol, last_date) seed for reproducible dashboard output
        seed_bytes = hashlib.sha256(f"{symbol.upper()}:{last_date}".encode("utf-8")).digest()
        seed = int.from_bytes(seed_bytes[:4], "little")

        # Serialize NumPy BLAS matmuls across worker threads to avoid 4x transient RAM spikes on 512 MB containers
        with self._infer_lock:
            preds = predictor.predict_ohlcv(
                ohlcv=ohlcv_arr,
                x_timestamps=x_dates,
                y_timestamps=y_dates,
                pred_len=pred_len,
                temperature=temperature,
                top_k=0,
                top_p=top_p,
                sample_count=sample_count,
                seed=seed,
            )

        if not np.all(np.isfinite(preds)):
            return None

        candles: list[dict[str, float | str]] = []
        for i in range(pred_len):
            o_p, h_p, l_p, c_p = (
                float(preds[i, 0]),
                float(preds[i, 1]),
                float(preds[i, 2]),
                float(preds[i, 3]),
            )
            # Enforce physical OHLC ordering (high >= max(open, close), low <= min(open, close))
            o_fix = max(0.01, o_p)
            c_fix = max(0.01, c_p)
            hi_fix = max(0.01, h_p, o_fix, c_fix)
            lo_fix = max(0.01, min(l_p, o_fix, c_fix))
            candles.append(
                {
                    "date": y_dates[i],
                    "open": round(o_fix, 2),
                    "high": round(hi_fix, 2),
                    "low": round(lo_fix, 2),
                    "close": round(c_fix, 2),
                }
            )

        c1 = max(0.01, float(preds[0, 3]))
        c5 = max(0.01, float(preds[min(4, pred_len - 1), 3]))
        ret_1d = round((c1 - last_close) / last_close * 100.0, 2)
        ret_5d = round((c5 - last_close) / last_close * 100.0, 2)
        ret_30d: float | None = None
        if pred_len >= 20:
            c_last = max(0.01, float(preds[-1, 3]))
            ret_30d = round((c_last - last_close) / last_close * 100.0, 2)

        res = KronosPredictionResult(
            model_id=self.model_repo,
            lookback_days=len(window),
            sample_count=sample_count,
            last_close=round(last_close, 2),
            last_trade_date=last_date,
            pred_1d_return_pct=ret_1d,
            pred_5d_return_pct=ret_5d,
            pred_30d_return_pct=ret_30d,
            predicted_candles=candles,
        )
        # Bound cache size to avoid unbounded memory growth
        with self._cache_lock:
            if len(self._result_cache) > 512:
                self._result_cache.clear()
            self._result_cache[cache_key] = res
        return res


_DEFAULT_ENGINE: KronosEngine | None = None
_ENGINE_LOCK = threading.Lock()


def get_kronos_engine() -> KronosEngine:
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        with _ENGINE_LOCK:
            if _DEFAULT_ENGINE is None:
                _DEFAULT_ENGINE = KronosEngine()
    return _DEFAULT_ENGINE
