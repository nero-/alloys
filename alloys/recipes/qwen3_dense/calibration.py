"""Layer-by-layer offline calibration & ``smelt.quant.calibrate`` bridge for ``qwen3_dense``.

Implements Week 2's calibrated quantization pipeline while keeping peak RAM
strictly bounded (processing one transformer layer at a time and freeing per-layer
Gram matrices immediately):

- ``superalloy-int8``: Exact offline SmoothQuant on ``input_layernorm -> q/k/v``,
  ``post_attention_layernorm -> gate/up``, and ``up_proj <-> down_proj`` (killing
  the post-SiLU ``down_proj`` outlier spike without touching ``embed_tokens`` or
  residual streams).
- ``superalloy-mxfp4``: Delegates to ``smelt.quant.calibrate.quantize_mxfp4_gptaq``
  when installed (with a built-in OAS/Midmax + blockwise GPTQ/Cholesky fallback).
- ``superalloy-w4a8``: Offline SmoothQuant + ``smelt.quant.calibrate.quantize_pqa8_calibrated``
  (with a built-in Hessian-weighted ``[-119, 119]`` progressive fallback).
"""

from __future__ import annotations

import importlib
import inspect
import json
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from alloys.recipes._types import align_up
from alloys.recipes.qwen3_dense.spec import Qwen3DenseConfig
from alloys.reference.quant_math import (
    MXFP4Tensor,
    Pqa8Quantized,
    _eval_pqa8_level2_candidate,
    _pack_nibbles_even_low,
    dequantize_fp4_e2m1,
    quantize_fp4_e2m1,
    ue8m0_to_fp64,
)
from alloys.reference.qwen3_dense import (
    Qwen3BlockWeights,
    Qwen3ModelWeights,
    apply_rope,
    precompute_rope_cos_sin,
    rmsnorm,
)

VALID_CALIBRATION_PRESETS: frozenset[str] = frozenset(
    {"superalloy-int8", "superalloy-mxfp4", "superalloy-w4a8"}
)

DEFAULT_CALIBRATION_CORPUS: str = """\
# Mixed Technical Prose, Code, and Arithmetic Calibration Corpus (Zero Network)

Apple silicon unified memory places weights, KV cache pages, and scratch arenas
inside a single coherent address space. During prefill, unbroken long-K int8
multiply-accumulate reaches twice bfloat16 compute throughput on Apple10 Neural
Accelerators, while decode is strictly governed by bytes read per token.

```python
def compute_smooth_scale(act_max: list[float], w_max: list[float], alpha: float = 0.5) -> list[float]:
    scales = []
    for a, w in zip(act_max, w_max):
        a_safe = max(a, 1e-5)
        w_safe = max(w, 1e-5)
        s = (a_safe ** alpha) / (w_safe ** (1.0 - alpha))
        scales.append(min(max(s, 1e-2), 1e2))
    return scales
```

```rust
pub fn align_up(value: usize, align: usize) -> usize {
    assert!(align > 0);
    ((value + align - 1) / align) * align
}
```

Arithmetic check: If a 4096-element vector is quantized into 128 blocks of 32
elements using 4-bit E2M1 nibbles and 8-bit UE8M0 exponents, storage is
2048 + 128 = 2176 bytes (4.25 bits per parameter). Compared against 8192 bytes
in BF16, bandwidth drops by a factor of 8192 / 2176 = 3.765x.

For Gated DeltaNet hybrid layers, keeping the O(1) recurrent state matrix S_t
in FP32 or BF16 prevents multi-step quantization error accumulation, whereas
quantizing GQA KV caches with block-16 4o6kv (9 bytes per 16 elements) saves
43.75% relative to unscaled FP8 and 71.875% relative to BF16.
"""


def _try_import_smelt_calibrate() -> Any | None:
    """Import ``smelt.quant.calibrate`` when available (never raises if absent)."""
    try:
        return importlib.import_module("smelt.quant.calibrate")
    except ModuleNotFoundError:
        return None


def _call_with_compatible_kwargs(fn: Any, candidates: list[tuple[tuple[Any, ...], dict[str, Any]]]) -> Any:
    """Invoke ``fn`` using the first signature-compatible argument tuple/kwargs."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        args, kwargs = candidates[0]
        return fn(*args, **kwargs)

    for args, kwargs in candidates:
        try:
            sig.bind(*args, **kwargs)
        except TypeError:
            continue
        return fn(*args, **kwargs)
    # Fallback to first positional/keyword convention if introspection was inconclusive.
    args, kwargs = candidates[0]
    return fn(*args, **kwargs)


def tokenize_calibration_corpus(
    tokenizer_json_bytes: bytes,
    vocab_size: int,
    *,
    num_tokens: int = 512,
    corpus: str = DEFAULT_CALIBRATION_CORPUS,
    synthetic: bool = False,
) -> list[int]:
    """Deterministically tokenize the built-in mixed calibration corpus without network access."""
    n_tok = max(8, int(num_tokens))
    if synthetic or not tokenizer_json_bytes:
        raw = corpus.encode("utf-8")
        mod = max(16, vocab_size - 8)
        out: list[int] = []
        i = 0
        while len(out) < n_tok:
            b0 = raw[i % len(raw)]
            b1 = raw[(i + 1) % len(raw)]
            tid = 1 + ((b0 * 31 + b1 * 7 + (i // len(raw)) * 13) % (mod - 1))
            out.append(int(tid))
            i += 1
        return out

    try:
        from tokenizers import Tokenizer  # type: ignore[import-not-found]

        tok = Tokenizer.from_str(tokenizer_json_bytes.decode("utf-8"))
        ids = [int(t) for t in tok.encode(corpus).ids if 0 <= int(t) < vocab_size]
        if ids:
            while len(ids) < n_tok:
                ids.extend(ids[: max(1, n_tok - len(ids))])
            return ids[:n_tok]
    except Exception:
        pass

    # Pure-Python greedy piece match over tokenizer.json vocab.
    try:
        doc = json.loads(tokenizer_json_bytes.decode("utf-8"))
        vocab_map: dict[str, int] = dict(doc.get("model", {}).get("vocab", {}))
    except Exception:
        vocab_map = {}

    if not vocab_map:
        return tokenize_calibration_corpus(b"", vocab_size, num_tokens=n_tok, corpus=corpus, synthetic=True)

    max_piece_len = min(16, max((len(k) for k in vocab_map), default=1))
    normalized = corpus.replace(" ", "Ġ").replace("\n", "Ċ")
    ids = []
    idx = 0
    n = len(normalized)
    while idx < n and len(ids) < n_tok:
        matched: int | None = None
        upper = min(max_piece_len, n - idx)
        for length in range(upper, 0, -1):
            piece = normalized[idx : idx + length]
            if piece in vocab_map:
                matched = int(vocab_map[piece])
                idx += length
                break
        if matched is None:
            ch = normalized[idx]
            matched = int(vocab_map.get(ch, 1 + (ord(ch) % max(1, vocab_size - 2))))
            idx += 1
        if 0 <= matched < vocab_size:
            ids.append(matched)
    if not ids:
        ids = [1]
    while len(ids) < n_tok:
        ids.extend(ids[: max(1, n_tok - len(ids))])
    return ids[:n_tok]


def compute_smoothquant_scales_bridge(
    act_absmax: np.ndarray,
    weight_absmax: np.ndarray,
    *,
    alpha: float = 0.5,
    eps: float = 1e-5,
    clamp_min: float = 1e-2,
    clamp_max: float = 1e2,
) -> np.ndarray:
    """Compute SmoothQuant channel scales ``s[K]`` via ``smelt.quant.calibrate`` or local FP64 math."""
    act = np.asarray(act_absmax, dtype=np.float64)
    w = np.asarray(weight_absmax, dtype=np.float64)
    if act.shape != w.shape or act.ndim != 1:
        raise ValueError(f"SmoothQuant expects matching 1D shapes, got act={act.shape}, w={w.shape}")

    smelt_cal = _try_import_smelt_calibrate()
    if smelt_cal is not None and hasattr(smelt_cal, "compute_smoothquant_scales"):
        fn = smelt_cal.compute_smoothquant_scales
        res = _call_with_compatible_kwargs(
            fn,
            [
                ((act, w), {"alpha": alpha, "eps": eps}),
                ((act, w), {"alpha": alpha}),
                ((act, w), {}),
            ],
        )
        s = np.asarray(res, dtype=np.float64).reshape(-1)
        if s.shape == act.shape and np.all(np.isfinite(s)) and np.all(s > 0.0):
            return np.clip(s, clamp_min, clamp_max)

    act_safe = np.maximum(act, eps)
    w_safe = np.maximum(w, eps)
    s = np.power(act_safe, alpha) / np.power(w_safe, 1.0 - alpha)
    s = np.where(np.isfinite(s) & (s > 0.0), s, 1.0)
    return np.clip(s, clamp_min, clamp_max).astype(np.float64, copy=False)


def apply_smoothquant_to_block(
    lw: Qwen3BlockWeights,
    *,
    act_absmax_in: np.ndarray,
    act_absmax_post: np.ndarray,
    act_absmax_down: np.ndarray,
    alpha: float = 0.5,
    smooth_attn_in: bool = True,
    smooth_mlp_in: bool = True,
    smooth_up_down: bool = True,
) -> tuple[Qwen3BlockWeights, dict[str, np.ndarray]]:
    """Apply mathematically exact offline SmoothQuant absorption to one Qwen3 block.

    Preserves exact layer equivalence before quantization:
    - Pair 1: ``input_layernorm /= s_in`` and ``(q_proj, k_proj, v_proj) *= s_in``
    - Pair 2: ``post_attention_layernorm /= s_post`` and ``(gate_proj, up_proj) *= s_post``
    - Pair 3: ``up_proj /= s_down[:, None]`` and ``down_proj *= s_down[None, :]``
    """
    dtype = lw.q_proj.dtype
    device = lw.q_proj.device

    in_ln = lw.input_layernorm.detach().cpu().to(torch.float64).numpy()
    q_w = lw.q_proj.detach().cpu().to(torch.float64).numpy()
    k_w = lw.k_proj.detach().cpu().to(torch.float64).numpy()
    v_w = lw.v_proj.detach().cpu().to(torch.float64).numpy()
    o_w = lw.o_proj.detach().cpu().to(torch.float64).numpy()
    q_n = lw.q_norm.detach().cpu().to(torch.float64).numpy()
    k_n = lw.k_norm.detach().cpu().to(torch.float64).numpy()
    post_ln = lw.post_attention_layernorm.detach().cpu().to(torch.float64).numpy()
    gate_w = lw.gate_proj.detach().cpu().to(torch.float64).numpy()
    up_w = lw.up_proj.detach().cpu().to(torch.float64).numpy()
    down_w = lw.down_proj.detach().cpu().to(torch.float64).numpy()

    # Pair 1: input_layernorm -> q/k/v
    if smooth_attn_in:
        w_in_max = np.maximum.reduce(
            [
                np.max(np.abs(q_w), axis=0),
                np.max(np.abs(k_w), axis=0),
                np.max(np.abs(v_w), axis=0),
            ]
        )
        s_in = compute_smoothquant_scales_bridge(act_absmax_in, w_in_max, alpha=alpha)
        in_ln = in_ln / s_in
        q_w = q_w * s_in[None, :]
        k_w = k_w * s_in[None, :]
        v_w = v_w * s_in[None, :]
    else:
        s_in = np.ones(in_ln.shape[0], dtype=np.float64)

    # Pair 2: post_attention_layernorm -> gate/up
    if smooth_mlp_in:
        w_post_max = np.maximum(np.max(np.abs(gate_w), axis=0), np.max(np.abs(up_w), axis=0))
        s_post = compute_smoothquant_scales_bridge(act_absmax_post, w_post_max, alpha=alpha)
        post_ln = post_ln / s_post
        gate_w = gate_w * s_post[None, :]
        up_w = up_w * s_post[None, :]
    else:
        s_post = np.ones(post_ln.shape[0], dtype=np.float64)

    # Pair 3: up_proj <-> down_proj (eliminates post-SiLU activation spikes!)
    if smooth_up_down:
        w_down_max = np.max(np.abs(down_w), axis=0)
        s_down = compute_smoothquant_scales_bridge(act_absmax_down, w_down_max, alpha=alpha)
        up_w = up_w / s_down[:, None]
        down_w = down_w * s_down[None, :]
    else:
        s_down = np.ones(down_w.shape[1], dtype=np.float64)

    def _to_t(arr: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(arr)).to(device=device, dtype=dtype)

    smoothed = Qwen3BlockWeights(
        input_layernorm=_to_t(in_ln),
        q_proj=_to_t(q_w),
        k_proj=_to_t(k_w),
        v_proj=_to_t(v_w),
        o_proj=_to_t(o_w),
        q_norm=_to_t(q_n),
        k_norm=_to_t(k_n),
        post_attention_layernorm=_to_t(post_ln),
        gate_proj=_to_t(gate_w),
        up_proj=_to_t(up_w),
        down_proj=_to_t(down_w),
    )
    return smoothed, {"s_in": s_in, "s_post": s_post, "s_down": s_down}


@dataclass
class LayerCalibrationStats:
    """Single-layer activation statistics freed immediately after packing layer ``l``."""

    act_absmax_in: np.ndarray
    act_absmax_o: np.ndarray
    act_absmax_post: np.ndarray
    act_absmax_down: np.ndarray
    h_in: np.ndarray | None = None
    h_o: np.ndarray | None = None
    h_post: np.ndarray | None = None
    h_down: np.ndarray | None = None


def forward_one_layer_collect_stats(
    config: Qwen3DenseConfig,
    lw: Qwen3BlockWeights,
    hidden: torch.Tensor,
    positions: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    collect_hessians: bool,
) -> tuple[torch.Tensor, LayerCalibrationStats]:
    """Run one Qwen3 block forward pass and collect per-projection activation stats & Gram matrices."""
    t_len = hidden.shape[0]
    scale = 1.0 / math.sqrt(float(config.head_dim))

    def _gram(x: torch.Tensor) -> np.ndarray | None:
        if not collect_hessians:
            return None
        xf = x.to(torch.float32)
        h_mat = (xf.T @ xf) / float(max(t_len, 1))
        return h_mat.detach().cpu().numpy().astype(np.float64, copy=False)

    def _absmax(x: torch.Tensor) -> np.ndarray:
        return x.abs().amax(dim=0).detach().cpu().numpy().astype(np.float64, copy=False)

    with torch.no_grad():
        normed = rmsnorm(hidden, lw.input_layernorm, config.rms_norm_eps)
        act_absmax_in = _absmax(normed)
        h_in = _gram(normed)

        q = F.linear(normed, lw.q_proj).reshape(t_len, config.num_attention_heads, config.head_dim)
        k = F.linear(normed, lw.k_proj).reshape(t_len, config.num_key_value_heads, config.head_dim)
        v = F.linear(normed, lw.v_proj).reshape(t_len, config.num_key_value_heads, config.head_dim)

        q = rmsnorm(q, lw.q_norm, config.rms_norm_eps)
        k = rmsnorm(k, lw.k_norm, config.rms_norm_eps)
        q = apply_rope(q, cos, sin, positions)
        k = apply_rope(k, cos, sin, positions)

        if config.gqa_group_size > 1:
            k_exp = k.repeat_interleave(config.gqa_group_size, dim=1)
            v_exp = v.repeat_interleave(config.gqa_group_size, dim=1)
        else:
            k_exp, v_exp = k, v

        q_h = q.transpose(0, 1)
        k_h = k_exp.transpose(0, 1)
        v_h = v_exp.transpose(0, 1)
        scores = torch.matmul(q_h, k_h.transpose(-2, -1)) * scale
        causal = positions.unsqueeze(0) <= positions.unsqueeze(1)
        scores = scores.masked_fill(~causal.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores.to(torch.float32), dim=-1).to(hidden.dtype)
        attn_out = torch.matmul(probs, v_h)
        attn_flat = attn_out.transpose(0, 1).contiguous().reshape(t_len, config.q_proj_out_features)

        act_absmax_o = _absmax(attn_flat)
        h_o = _gram(attn_flat)

        h_mid = hidden + F.linear(attn_flat, lw.o_proj)

        post_normed = rmsnorm(h_mid, lw.post_attention_layernorm, config.rms_norm_eps)
        act_absmax_post = _absmax(post_normed)
        h_post = _gram(post_normed)

        gate = F.linear(post_normed, lw.gate_proj)
        up = F.linear(post_normed, lw.up_proj)
        mlp_act = F.silu(gate) * up

        act_absmax_down = _absmax(mlp_act)
        h_down = _gram(mlp_act)

        h_out = h_mid + F.linear(mlp_act, lw.down_proj)

    return h_out, LayerCalibrationStats(
        act_absmax_in=act_absmax_in,
        act_absmax_o=act_absmax_o,
        act_absmax_post=act_absmax_post,
        act_absmax_down=act_absmax_down,
        h_in=h_in,
        h_o=h_o,
        h_post=h_post,
        h_down=h_down,
    )


def apply_smoothquant_to_model(
    config: Qwen3DenseConfig,
    weights: Qwen3ModelWeights,
    calib_tokens: list[int],
    *,
    alpha: float = 0.5,
) -> Qwen3ModelWeights:
    """Apply exact offline SmoothQuant across all Qwen3 blocks using a single forward pass.

    Preserves ``embed_tokens``, ``final_norm``, and tied/untied ``lm_head`` untouched.
    """
    dtype = weights.embed_tokens.dtype
    device = weights.embed_tokens.device
    tok_t = torch.tensor(calib_tokens, dtype=torch.long, device=device)
    pos_t = torch.arange(len(calib_tokens), dtype=torch.long, device=device)
    cos, sin = precompute_rope_cos_sin(
        config.head_dim,
        max(len(calib_tokens) + 16, 64),
        rope_theta=config.rope_theta,
        dtype=dtype,
        device=device,
    )

    with torch.no_grad():
        h = F.embedding(tok_t, weights.embed_tokens)

    new_layers: list[Qwen3BlockWeights] = []
    for lw in weights.layers:
        h, stats = forward_one_layer_collect_stats(
            config, lw, h, pos_t, cos, sin, collect_hessians=False
        )
        smoothed_lw, _ = apply_smoothquant_to_block(
            lw,
            act_absmax_in=stats.act_absmax_in,
            act_absmax_post=stats.act_absmax_post,
            act_absmax_down=stats.act_absmax_down,
            alpha=alpha,
        )
        new_layers.append(smoothed_lw)

    return Qwen3ModelWeights(
        embed_tokens=weights.embed_tokens,
        layers=tuple(new_layers),
        final_norm=weights.final_norm,
        lm_head=weights.lm_head,
    )


def _rescale_hessian(h: np.ndarray | None, scale: np.ndarray) -> np.ndarray | None:
    """Analytically transform Gram matrix ``H`` under ``X_tilde = X / scale``."""
    if h is None:
        return None
    inv_s = 1.0 / np.asarray(scale, dtype=np.float64)
    return (h * inv_s[:, None]) * inv_s[None, :]


def _quantize_mxfp4_block32_oas(
    block: np.ndarray,
    h_diag: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """OAS/Midmax UE8M0 scale selection for a single 32-column block ``[N, 32]``.

    Evaluates candidate exponents ``e0 - 1, e0, e0 + 1`` (where ``e0`` is standard
    OCP MX ``floor(log2(amax)) - 2 + 127``) and picks the hardware-legal ``UE8M0``
    exponent minimizing Hessian-diagonal-weighted squared error.
    """
    amax = np.max(np.abs(block), axis=-1)  # [N]
    safe = np.where(amax > 0.0, amax, 1.0)
    e0 = np.clip(np.floor(np.log2(safe)).astype(np.int32) - 2 + 127, 0, 254)

    weights = np.ones((1, 32), dtype=np.float64) if h_diag is None else h_diag[None, :]
    best_err = np.full(block.shape[0], np.inf, dtype=np.float64)
    best_codes = np.zeros_like(block, dtype=np.uint8)
    best_scales = np.zeros(block.shape[0], dtype=np.uint8)
    best_recon = np.zeros_like(block, dtype=np.float64)

    for delta in (-1, 0, 1):
        cand_u8 = np.where(amax > 0.0, np.clip(e0 + delta, 0, 254), 0).astype(np.uint8)
        s_f64 = ue8m0_to_fp64(cand_u8)[:, None]
        normed = np.where(amax[:, None] > 0.0, block / s_f64, 0.0)
        codes = quantize_fp4_e2m1(normed)
        recon = dequantize_fp4_e2m1(codes) * s_f64
        err = np.sum(weights * ((block - recon) ** 2), axis=-1)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_scales = np.where(better, cand_u8, best_scales)
        best_codes = np.where(better[:, None], codes, best_codes)
        best_recon = np.where(better[:, None], recon, best_recon)

    return best_codes, best_scales, best_recon


def _quantize_mxfp4_gptaq_fallback(
    w_f64: np.ndarray,
    hessian: np.ndarray | None,
    *,
    damp_ratio: float = 0.01,
) -> MXFP4Tensor:
    """Local OAS/Midmax + block-32 GPTQ/GPTAQ Cholesky Hessian MXFP4 quantizer."""
    arr = np.asarray(w_f64, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D [N, K], got {arr.shape}")
    n_rows, k_logical = arr.shape
    if k_logical <= 0 or k_logical % 32 != 0:
        raise ValueError(f"MXFP4 requires K % 32 == 0, got K={k_logical}")

    s_elems = align_up(k_logical, 256)
    num_blocks = k_logical // 32

    if hessian is None:
        w_work = arr.copy()
        codes_all = np.zeros((n_rows, s_elems), dtype=np.uint8)
        scales_all = np.zeros((n_rows, s_elems // 32), dtype=np.uint8)
        for b in range(num_blocks):
            c0, c1 = b * 32, (b + 1) * 32
            codes_b, scales_b, _ = _quantize_mxfp4_block32_oas(w_work[:, c0:c1])
            codes_all[:, c0:c1] = codes_b
            scales_all[:, b] = scales_b
        return MXFP4Tensor(
            packed=_pack_nibbles_even_low(codes_all),
            scales=scales_all,
            n_rows=n_rows,
            k_logical=k_logical,
            s_elems=s_elems,
        )

    h = np.asarray(hessian, dtype=np.float64).copy()
    h = 0.5 * (h + h.T)
    diag = np.diag(h)
    dead = diag <= 0.0
    if np.any(dead):
        h[dead, dead] = 1.0
    mean_diag = float(np.mean(np.diag(h)))
    damp = max(damp_ratio * mean_diag, 1e-6)
    h[np.arange(k_logical), np.arange(k_logical)] += damp

    try:
        chol_h = np.linalg.cholesky(h)
        h_inv_lower = np.linalg.inv(chol_h)
        h_inv = h_inv_lower.T @ h_inv_lower
        h_inv_chol = np.linalg.cholesky(h_inv).T  # upper triangular U s.t. U^T U = H^-1
    except np.linalg.LinAlgError:
        h_diag_vec = np.maximum(np.diag(h), 1e-8)
        h_inv_chol = None
    else:
        h_diag_vec = np.maximum(np.diag(h), 1e-8)

    w_work = arr.copy()
    codes_all = np.zeros((n_rows, s_elems), dtype=np.uint8)
    scales_all = np.zeros((n_rows, s_elems // 32), dtype=np.uint8)

    for b in range(num_blocks):
        c0, c1 = b * 32, (b + 1) * 32
        codes_b, scales_b, recon_b = _quantize_mxfp4_block32_oas(
            w_work[:, c0:c1], h_diag=h_diag_vec[c0:c1]
        )
        codes_all[:, c0:c1] = codes_b
        scales_all[:, b] = scales_b

        if h_inv_chol is not None and c1 < k_logical:
            # Blockwise GPTQ/Cholesky error update onto remaining columns [c1:K].
            err = w_work[:, c0:c1] - recon_b  # [N, 32]
            u_bb = h_inv_chol[c0:c1, c0:c1]
            u_br = h_inv_chol[c0:c1, c1:]
            # Solve U_bb^T * coeff^T = err^T -> coeff = err @ inv(U_bb)
            try:
                coeff = np.linalg.solve(u_bb.T, err.T).T
                w_work[:, c1:] -= coeff @ u_br
            except np.linalg.LinAlgError:
                pass

    return MXFP4Tensor(
        packed=_pack_nibbles_even_low(codes_all),
        scales=scales_all,
        n_rows=n_rows,
        k_logical=k_logical,
        s_elems=s_elems,
    )


def _adapt_mxfp4_result(res: Any, n_rows: int, k_logical: int) -> MXFP4Tensor | None:
    """Adapt a ``smelt.quant.calibrate`` MXFP4 return value into ``MXFP4Tensor``."""
    packed = getattr(res, "packed", None)
    scales = getattr(res, "scales", None)
    if packed is None and isinstance(res, dict):
        packed = res.get("packed")
        scales = res.get("scales")
    elif packed is None and isinstance(res, tuple) and len(res) >= 2:
        packed, scales = res[0], res[1]
    if packed is None or scales is None:
        return None
    p_u8 = np.ascontiguousarray(packed, dtype=np.uint8)
    s_u8 = np.ascontiguousarray(scales, dtype=np.uint8)
    s_elems = align_up(k_logical, 256)
    if p_u8.shape == (n_rows, s_elems // 2) and s_u8.shape == (n_rows, s_elems // 32):
        return MXFP4Tensor(
            packed=p_u8,
            scales=s_u8,
            n_rows=n_rows,
            k_logical=k_logical,
            s_elems=s_elems,
        )
    return None


def quantize_mxfp4_calibrated_bridge(
    w_f64: np.ndarray,
    hessian: np.ndarray | None,
) -> MXFP4Tensor:
    """Quantize 2D NT ``[N, K]`` to calibrated OCP MXFP4 via ``smelt.quant.calibrate`` or local GPTAQ."""
    arr = np.asarray(w_f64, dtype=np.float64)
    n_rows, k_logical = arr.shape
    smelt_cal = _try_import_smelt_calibrate()
    if smelt_cal is not None:
        if hessian is not None and hasattr(smelt_cal, "quantize_mxfp4_gptaq"):
            res = _call_with_compatible_kwargs(
                smelt_cal.quantize_mxfp4_gptaq,
                [
                    ((arr, hessian), {}),
                    ((arr,), {"hessian": hessian}),
                    ((arr,), {"H": hessian}),
                ],
            )
            adapted = _adapt_mxfp4_result(res, n_rows, k_logical)
            if adapted is not None:
                return adapted
        elif hasattr(smelt_cal, "quantize_mxfp4_oas"):
            res = smelt_cal.quantize_mxfp4_oas(arr)
            adapted = _adapt_mxfp4_result(res, n_rows, k_logical)
            if adapted is not None:
                return adapted
        elif hasattr(smelt_cal, "quantize_mxfp4_midmax"):
            res = smelt_cal.quantize_mxfp4_midmax(arr)
            adapted = _adapt_mxfp4_result(res, n_rows, k_logical)
            if adapted is not None:
                return adapted
    return _quantize_mxfp4_gptaq_fallback(arr, hessian)


def _quantize_pqa8_calibrated_fallback(
    w_f64: np.ndarray,
    hessian: np.ndarray | None,
    *,
    group_size: int = 128,
) -> Pqa8Quantized:
    """Hessian-weighted Level-1 ``[-119, 119]`` + Level-2 ``(s2, z2)`` PQA8 quantizer."""
    arr = np.asarray(w_f64, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D [N, K], got {arr.shape}")
    if group_size not in (64, 128):
        raise ValueError(f"PQA8 requires group_size in {{64, 128}}, got {group_size}")
    n_rows, k_logical = arr.shape
    if k_logical <= 0 or k_logical % 32 != 0:
        raise ValueError(f"PQA8 requires K % 32 == 0, got K={k_logical}")

    if hessian is not None:
        h_diag = np.maximum(np.diag(np.asarray(hessian, dtype=np.float64)), 1e-8)
    else:
        h_diag = np.ones(k_logical, dtype=np.float64)

    s_elems = align_up(k_logical, 256)
    num_groups = (k_logical + group_size - 1) // group_size
    padded_g_elems = num_groups * group_size

    h_g = np.zeros((1, padded_g_elems), dtype=np.float64)
    h_g[0, :k_logical] = h_diag
    h_blocks = h_g.reshape(1, num_groups, group_size)

    valid_flat = np.zeros((1, padded_g_elems), dtype=bool)
    valid_flat[0, :k_logical] = True
    vmask = valid_flat.reshape(1, num_groups, group_size)

    row_amax = np.max(np.abs(arr), axis=-1)
    best_row_err = np.full(n_rows, np.inf, dtype=np.float64)
    best_s1 = np.zeros(n_rows, dtype=np.float32)
    best_s2 = np.zeros((n_rows, num_groups), dtype=np.uint8)
    best_z2 = np.zeros((n_rows, num_groups), dtype=np.uint8)
    best_qnib = np.zeros((n_rows, padded_g_elems), dtype=np.uint8)

    for clip_ratio in (1.0, 0.96, 0.92, 0.88):
        s1_f32 = np.where(row_amax > 0.0, (row_amax * clip_ratio) / 119.0, 0.0).astype(np.float32)
        s1_f64 = s1_f32.astype(np.float64)[:, None]
        safe_s1 = np.where(s1_f64 > 0.0, s1_f64, 1.0)
        w_i8 = np.where(
            s1_f64 > 0.0,
            np.clip(np.rint(arr / safe_s1), -119, 119),
            0,
        ).astype(np.int32)

        w_g = np.zeros((n_rows, padded_g_elems), dtype=np.int32)
        w_g[:, :k_logical] = w_i8
        blocks = w_g.reshape(n_rows, num_groups, group_size)

        w_min = np.min(np.where(vmask, blocks, 0), axis=-1)
        w_max = np.max(np.where(vmask, blocks, 0), axis=-1)
        neg = -w_min
        eff_span = neg + w_max

        s2_floor = np.where(eff_span > 0, np.maximum(1, eff_span // 15), 0).astype(np.int32)
        s2_ceil = np.where(eff_span > 0, np.maximum(1, (eff_span + 14) // 15), 0).astype(np.int32)
        s2_tight = np.where(eff_span > 0, np.maximum(1, s2_floor - 1), 0).astype(np.int32)

        cand_best_err = np.full((n_rows, num_groups), np.inf, dtype=np.float64)
        cand_s2 = np.zeros((n_rows, num_groups), dtype=np.uint8)
        cand_z2 = np.zeros((n_rows, num_groups), dtype=np.uint8)
        cand_q = np.zeros((n_rows, num_groups, group_size), dtype=np.uint8)

        for s2_c in (s2_tight, s2_floor, s2_ceil):
            q_c, z2_c, _ = _eval_pqa8_level2_candidate(blocks, vmask, neg, s2_c)
            recon_i8 = (q_c - z2_c[..., None]) * s2_c[..., None]
            # Hessian-weighted float reconstruction error against original arr
            recon_f = recon_i8.astype(np.float64) * s1_f64[:, None, :]
            orig_b = np.zeros((n_rows, padded_g_elems), dtype=np.float64)
            orig_b[:, :k_logical] = arr
            diff2 = (orig_b.reshape(n_rows, num_groups, group_size) - recon_f) ** 2
            w_err = np.sum(np.where(vmask, h_blocks * diff2, 0.0), axis=-1)
            better_g = w_err < cand_best_err
            cand_best_err = np.where(better_g, w_err, cand_best_err)
            cand_s2 = np.where(better_g, s2_c.astype(np.uint8), cand_s2)
            cand_z2 = np.where(better_g, z2_c.astype(np.uint8), cand_z2)
            cand_q = np.where(better_g[..., None], q_c.astype(np.uint8), cand_q)

        row_err = np.sum(cand_best_err, axis=-1)
        better_row = row_err < best_row_err
        best_row_err = np.where(better_row, row_err, best_row_err)
        best_s1 = np.where(better_row, s1_f32, best_s1)
        best_s2 = np.where(better_row[:, None], cand_s2, best_s2)
        best_z2 = np.where(better_row[:, None], cand_z2, best_z2)
        best_qnib = np.where(
            better_row[:, None],
            cand_q.reshape(n_rows, padded_g_elems),
            best_qnib,
        )

    padded_nib = np.zeros((n_rows, s_elems), dtype=np.uint8)
    padded_nib[:, :k_logical] = best_qnib[:, :k_logical] & np.uint8(0x0F)
    return Pqa8Quantized(
        q_u4=_pack_nibbles_even_low(padded_nib),
        s1=best_s1,
        s2=best_s2,
        z2=best_z2,
        n_rows=n_rows,
        k_logical=k_logical,
        s_elems=s_elems,
        group_size=group_size,
        num_groups=num_groups,
    )


def _adapt_pqa8_result(
    res: Any, n_rows: int, k_logical: int, group_size: int
) -> Pqa8Quantized | None:
    """Adapt a ``smelt.quant.calibrate.quantize_pqa8_calibrated`` return value into ``Pqa8Quantized``."""
    q_u4 = getattr(res, "q_u4", None)
    s1 = getattr(res, "s1", None)
    s2 = getattr(res, "s2", None)
    z2 = getattr(res, "z2", None)
    if q_u4 is None and isinstance(res, dict):
        q_u4 = res.get("q_u4", res.get("packed"))
        s1 = res.get("s1")
        s2 = res.get("s2")
        z2 = res.get("z2")
    elif q_u4 is None and isinstance(res, tuple) and len(res) >= 4:
        q_u4, s1, s2, z2 = res[0], res[1], res[2], res[3]
    if q_u4 is None or s1 is None or s2 is None or z2 is None:
        return None
    s_elems = align_up(k_logical, 256)
    num_groups = (k_logical + group_size - 1) // group_size
    padded_groups = s_elems // group_size
    q_arr = np.ascontiguousarray(q_u4, dtype=np.uint8)
    s1_arr = np.ascontiguousarray(s1, dtype=np.float32)
    s2_arr = np.ascontiguousarray(s2, dtype=np.uint8)
    z2_arr = np.ascontiguousarray(z2, dtype=np.uint8)
    if (
        q_arr.shape == (n_rows, s_elems // 2)
        and s1_arr.shape == (n_rows,)
        and s2_arr.ndim == 2
        and z2_arr.ndim == 2
        and s2_arr.shape[0] == n_rows
        and z2_arr.shape[0] == n_rows
        and s2_arr.shape[1] in (num_groups, padded_groups)
        and z2_arr.shape[1] == s2_arr.shape[1]
    ):
        obj = Pqa8Quantized(
            q_u4=q_arr,
            s1=s1_arr,
            s2=np.ascontiguousarray(s2_arr[:, :num_groups], dtype=np.uint8),
            z2=np.ascontiguousarray(z2_arr[:, :num_groups], dtype=np.uint8),
            n_rows=n_rows,
            k_logical=k_logical,
            s_elems=s_elems,
            group_size=group_size,
            num_groups=num_groups,
        )
        # Validate protective range [-119, 119] before accepting external output.
        obj.unpack_int8()
        return obj
    return None


def quantize_pqa8_calibrated_bridge(
    w_f64: np.ndarray,
    hessian: np.ndarray | None,
    *,
    group_size: int = 128,
) -> Pqa8Quantized:
    """Quantize 2D NT ``[N, K]`` to calibrated PQA8 via ``smelt.quant.calibrate`` or local fallback."""
    arr = np.asarray(w_f64, dtype=np.float64)
    n_rows, k_logical = arr.shape
    smelt_cal = _try_import_smelt_calibrate()
    if smelt_cal is not None and hasattr(smelt_cal, "quantize_pqa8_calibrated"):
        res = _call_with_compatible_kwargs(
            smelt_cal.quantize_pqa8_calibrated,
            [
                ((arr, hessian), {"group_size": group_size}),
                ((arr,), {"hessian": hessian, "group_size": group_size}),
                ((arr,), {"H": hessian, "group_size": group_size}),
                ((arr,), {"group_size": group_size}),
            ],
        )
        adapted = _adapt_pqa8_result(res, n_rows, k_logical, group_size)
        if adapted is not None:
            return adapted
    return _quantize_pqa8_calibrated_fallback(arr, hessian, group_size=group_size)


__all__ = [
    "DEFAULT_CALIBRATION_CORPUS",
    "LayerCalibrationStats",
    "VALID_CALIBRATION_PRESETS",
    "apply_smoothquant_to_block",
    "apply_smoothquant_to_model",
    "compute_smoothquant_scales_bridge",
    "forward_one_layer_collect_stats",
    "quantize_mxfp4_calibrated_bridge",
    "quantize_pqa8_calibrated_bridge",
    "tokenize_calibration_corpus",
]
