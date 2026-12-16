"""Canonical PyTorch FP64/FP32 numerical reference for ``openai/gpt-oss-20b`` (Rung 1).

Implements every ``gpt_oss`` architectural component with exact FP64 math:
- Pre-norm ``rmsnorm`` (``eps = 1e-5``)
- GQA attention (``Hq = 64, Hkv = 8, D = 64, GQA = 8``) with QKV/O biases,
  NeoX ``RoPE`` (``rope_theta = 150000.0``, NO QK-RMSNorm), alternating
  sliding-window (``window_size = 128`` on even layers) and full causal
  (``window_size = 0`` on odd layers), and learned per-head FP32 attention
  ``sinks[Hq]`` included in the softmax denominator (virtual zero-value key)
- Sparse MoE routing (``E = 32, top_k = 4``): ``router_topk`` with bias and
  softmax strictly over selected top-k logits (weights sum to ``1.0``),
  deterministic smaller-ID tie-breaking matching ``grain/kernels/moe/router_topk.metal``
- Interleaved ``gate_up_proj`` + bias -> GPT-OSS clamped SwiGLU
  (``g = min(gate, 7.0)``, ``u = clamp(up, -7.0, 7.0)``,
   ``y = g * sigmoid(1.702 * g) * (u + 1.0)``) -> ``down_proj`` + bias ->
  weighted scatter-add
- Native OCP ``MXFP4`` (``UE8M0`` g32) 3D expert packing & FP64 dequantization
  enforcing ``K = 2880 -> S_elems = 3072, data_row_bytes = 1536 B, scale_stride = 96 B``
  with strictly zero-filled padding tails ``[K..S_elems)``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from alloys.recipes._types import align_up
from alloys.recipes.gpt_oss.spec import (
    GPT_OSS_SWIGLU_ALPHA,
    GPT_OSS_SWIGLU_LIMIT,
    GptOssConfig,
)
from alloys.recipes.gpt_oss.validation import validate_gpt_oss_mxfp4_expert_tensor
from alloys.reference.quant_math import (
    dequantize_mxfp4_fp64,
    quantize_mxfp4,
)
from alloys.reference.qwen3_dense import (
    PagedKVCacheReference,
    apply_rope,
    precompute_rope_cos_sin,
    rmsnorm,
)


# ---------------------------------------------------------------------------
# Native OCP MXFP4 3D MoE expert packing & FP64 dequantization (K=2880->3072)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GptOssMxfp4Experts:
    """Metal 4 3D MoE ``[E, N, K]`` OCP MXFP4 tensor with coupled ``S_elems // 32`` scale stride."""

    packed: np.ndarray  # uint8 [E, N, S_elems // 2]
    scales: np.ndarray  # uint8 [E, N, S_elems // 32] (UE8M0)
    num_experts: int
    out_features: int
    k_logical: int
    s_elems: int
    scale_stride: int

    def dequantize_fp64(self) -> np.ndarray:
        return dequantize_gpt_oss_mxfp4_experts_fp64(
            self.packed, self.scales, k_logical=self.k_logical
        )


def pack_gpt_oss_mxfp4_experts(weights: np.ndarray | torch.Tensor) -> GptOssMxfp4Experts:
    """Quantize 3D MoE expert weights ``[E, N, K]`` to Metal 4 padded OCP MXFP4.

    For ``GPT-OSS-20B`` ``K = 2880``:
    - ``S_elems = align_up(2880, 256) = 3072``
    - ``packed`` shape = ``[E, N, 1536]`` (padding bytes ``[1440..1536)`` strictly zero)
    - ``scales`` shape = ``[E, N, 96]`` (padding bytes ``[90..96)`` strictly zero; NOT ``90 B``!)
    """
    arr = (
        weights.detach().cpu().to(torch.float64).numpy()
        if isinstance(weights, torch.Tensor)
        else np.asarray(weights, dtype=np.float64)
    )
    if arr.ndim != 3:
        raise ValueError(f"pack_gpt_oss_mxfp4_experts expects 3D [E, N, K], got {arr.shape}")
    e_cnt, n_out, k_logical = arr.shape
    q_flat = quantize_mxfp4(arr.reshape(e_cnt * n_out, k_logical))
    s_elems = q_flat.s_elems
    scale_stride = s_elems // 32
    packed = np.ascontiguousarray(q_flat.packed.reshape(e_cnt, n_out, s_elems // 2), dtype=np.uint8)
    scales = np.ascontiguousarray(q_flat.scales.reshape(e_cnt, n_out, scale_stride), dtype=np.uint8)

    validate_gpt_oss_mxfp4_expert_tensor(
        num_experts=e_cnt,
        out_features=n_out,
        k_logical=k_logical,
        packed_shape=packed.shape,
        scales_shape=scales.shape,
        packed_data=packed,
        scale_data=scales,
    )
    return GptOssMxfp4Experts(
        packed=packed,
        scales=scales,
        num_experts=e_cnt,
        out_features=n_out,
        k_logical=k_logical,
        s_elems=s_elems,
        scale_stride=scale_stride,
    )


def pad_native_mxfp4_experts_to_metal4(
    blocks_u8: np.ndarray,
    scales_u8: np.ndarray,
    *,
    k_logical: int | None = None,
) -> GptOssMxfp4Experts:
    """Losslessly repack native HF ``openai/gpt-oss-20b`` MXFP4 expert slabs to Metal 4 strides.

    Accepts both official HF 4D ``[E, N, K//32, 16]`` + ``[E, N, K//32]`` and flat 3D
    ``[E, N, K//2]`` + ``[E, N, K//32]`` (as well as already-padded Metal 4 tensors).
    Zero-fills padding tails ``[K//2..S_elems//2)`` and ``[K//32..S_elems//32)``.
    """
    b = np.asarray(blocks_u8, dtype=np.uint8)
    s = np.asarray(scales_u8, dtype=np.uint8)
    if s.ndim != 3:
        raise ValueError(f"Expected 3D UE8M0 scales [E, N, groups], got {s.shape}")
    e_cnt, n_out, s_cols = s.shape

    if b.ndim == 4:
        if b.shape != (e_cnt, n_out, s_cols, 16):
            raise ValueError(
                f"4D MXFP4 blocks shape {b.shape} incompatible with scales shape {s.shape}"
            )
        b_flat = np.ascontiguousarray(b).reshape(e_cnt, n_out, s_cols * 16)
    elif b.ndim == 3:
        if b.shape[:2] != (e_cnt, n_out) or b.shape[2] != s_cols * 16:
            raise ValueError(
                f"3D MXFP4 blocks shape {b.shape} incompatible with scales shape {s.shape}"
            )
        b_flat = np.ascontiguousarray(b)
    else:
        raise ValueError(f"Expected 3D or 4D MXFP4 blocks, got {b.shape}")

    inferred_k = s_cols * 32
    k = inferred_k if k_logical is None else int(k_logical)
    if k <= 0 or k % 32 != 0 or k > inferred_k:
        raise ValueError(f"Invalid k_logical={k} for scale columns {s_cols} (inferred K={inferred_k})")

    s_elems = align_up(k, 256)
    scale_stride = s_elems // 32
    data_row_bytes = s_elems // 2

    packed = np.zeros((e_cnt, n_out, data_row_bytes), dtype=np.uint8)
    scales = np.zeros((e_cnt, n_out, scale_stride), dtype=np.uint8)
    packed[:, :, : k // 2] = b_flat[:, :, : k // 2]
    scales[:, :, : k // 32] = s[:, :, : k // 32]

    validate_gpt_oss_mxfp4_expert_tensor(
        num_experts=e_cnt,
        out_features=n_out,
        k_logical=k,
        packed_shape=packed.shape,
        scales_shape=scales.shape,
        packed_data=packed,
        scale_data=scales,
    )
    return GptOssMxfp4Experts(
        packed=packed,
        scales=scales,
        num_experts=e_cnt,
        out_features=n_out,
        k_logical=k,
        s_elems=s_elems,
        scale_stride=scale_stride,
    )


def dequantize_gpt_oss_mxfp4_experts_fp64(
    packed: np.ndarray,
    scales: np.ndarray,
    *,
    k_logical: int,
) -> np.ndarray:
    """Bit-exact FP64 dequantization of Metal 4 3D ``[E, N, S//2]`` + ``[E, N, S//32]`` MXFP4."""
    p = np.asarray(packed, dtype=np.uint8)
    s = np.asarray(scales, dtype=np.uint8)
    if p.ndim != 3 or s.ndim != 3:
        raise ValueError(f"Expected 3D packed & scales, got packed={p.shape}, scales={s.shape}")
    e_cnt, n_out, _ = p.shape
    validate_gpt_oss_mxfp4_expert_tensor(
        num_experts=e_cnt,
        out_features=n_out,
        k_logical=k_logical,
        packed_shape=p.shape,
        scales_shape=s.shape,
        packed_data=p,
        scale_data=s,
    )
    deq = dequantize_mxfp4_fp64(
        p.reshape(e_cnt * n_out, p.shape[2]),
        s.reshape(e_cnt * n_out, s.shape[2]),
        k_logical=k_logical,
    )
    return deq.reshape(e_cnt, n_out, k_logical)


# ---------------------------------------------------------------------------
# Exact GPT-OSS primitives: clamped SwiGLU, router top-k, sliding+sink attn
# ---------------------------------------------------------------------------


def gpt_oss_clamped_swiglu(
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    alpha: float = GPT_OSS_SWIGLU_ALPHA,
    limit: float = GPT_OSS_SWIGLU_LIMIT,
) -> torch.Tensor:
    """Exact GPT-OSS clamped SwiGLU: ``g = min(gate, limit)``, ``u = clamp(up, -limit, limit)``,
    ``y = g * sigmoid(alpha * g) * (u + 1.0)``."""
    g = torch.clamp(gate.to(torch.float64), max=float(limit))
    u = torch.clamp(up.to(torch.float64), min=-float(limit), max=float(limit))
    y = g * torch.sigmoid(float(alpha) * g) * (u + 1.0)
    return y.to(gate.dtype)


def gpt_oss_clamped_swiglu_interleaved(
    gate_up: torch.Tensor,
    *,
    alpha: float = GPT_OSS_SWIGLU_ALPHA,
    limit: float = GPT_OSS_SWIGLU_LIMIT,
) -> torch.Tensor:
    """Clamped SwiGLU over interleaved ``[g0, u0, g1, u1, ...]`` tensor ``[..., 2 * I]``."""
    if gate_up.shape[-1] % 2 != 0:
        raise ValueError(f"Interleaved gate_up last dim must be even, got {gate_up.shape[-1]}")
    gate = gate_up[..., 0::2]
    up = gate_up[..., 1::2]
    return gpt_oss_clamped_swiglu(gate, up, alpha=alpha, limit=limit)


def gpt_oss_router_topk(
    hidden: torch.Tensor,
    router_weight: torch.Tensor,
    router_bias: torch.Tensor | None = None,
    *,
    top_k: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact GPT-OSS MoE router: select top-k largest logits FIRST, then softmax over top-k.

    Matches ``grain/kernels/moe/router_topk.metal`` (``softmax_before_topk=0, normalize_weights=1``)
    with deterministic smaller-ID tie-breaking. Returns ``(expert_ids [T, top_k] int64,
    expert_weights [T, top_k] float64/dtype)`` whose rows sum to ``1.0``.
    """
    logits = F.linear(
        hidden.to(torch.float64),
        router_weight.to(torch.float64),
        None if router_bias is None else router_bias.to(torch.float64),
    )
    if top_k <= 0 or top_k > logits.shape[-1]:
        raise ValueError(f"top_k ({top_k}) must be in [1, {logits.shape[-1]}]")

    # Deterministic tie-breaking: smaller expert ID wins ties (sort descending by value, ascending by ID).
    t_len, num_experts = logits.shape
    logits_np = logits.detach().cpu().numpy()
    ids_out = np.empty((t_len, top_k), dtype=np.int64)
    vals_out = np.empty((t_len, top_k), dtype=np.float64)
    for row_idx in range(t_len):
        row = logits_np[row_idx]
        # lexsort sorts ascending by last key first -> (-row, expert_id) puts largest value, smallest ID first.
        order = np.lexsort((np.arange(num_experts, dtype=np.int64), -row))
        sel = order[:top_k]
        ids_out[row_idx] = sel
        vals_out[row_idx] = row[sel]

    sel_vals = torch.from_numpy(vals_out).to(device=hidden.device, dtype=torch.float64)
    weights = torch.softmax(sel_vals, dim=-1).to(dtype=hidden.dtype)
    expert_ids = torch.from_numpy(ids_out).to(device=hidden.device, dtype=torch.long)
    return expert_ids, weights


def gpt_oss_sliding_sink_attention_scores(
    scores: torch.Tensor,
    q_positions: torch.Tensor,
    kv_positions: torch.Tensor,
    sinks: torch.Tensor,
    *,
    window_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply causal + optional sliding-window mask and learned per-head ``sinks[Hq]`` softmax.

    Parameters
    ----------
    scores : Tensor ``[Hq, T, S]``
        Unmasked scaled dot-product logits ``(Q @ K^T) / sqrt(D)``.
    q_positions : Tensor ``[T]``
        Logical query token positions.
    kv_positions : Tensor ``[S]``
        Logical key/value token positions.
    sinks : Tensor ``[Hq]``
        Learned per-head attention sink logit (virtual zero-value key appended to softmax).
    window_size : int
        ``0`` for full causal attention; ``> 0`` (e.g. ``128``) for sliding-window causal
        attention where visible KV positions satisfy ``kv_pos <= q_pos`` and
        ``q_pos - kv_pos < window_size``.

    Returns ``(probs [Hq, T, S] float64, sink_probs [Hq, T] float64)`` such that
    ``probs.sum(dim=-1) + sink_probs == 1.0``.
    """
    scores_f64 = scores.to(torch.float64)
    causal = kv_positions.unsqueeze(0) <= q_positions.unsqueeze(1)  # [T, S]
    if window_size > 0:
        in_window = (q_positions.unsqueeze(1) - kv_positions.unsqueeze(0)) < int(window_size)
        mask = causal & in_window
    else:
        mask = causal

    masked = scores_f64.masked_fill(~mask.unsqueeze(0), float("-inf"))  # [Hq, T, S]
    sink_col = sinks.to(torch.float64).view(-1, 1, 1).expand(scores.shape[0], scores.shape[1], 1)
    combined = torch.cat((masked, sink_col), dim=-1)  # [Hq, T, S + 1]
    combined_probs = torch.softmax(combined, dim=-1)
    return combined_probs[..., :-1], combined_probs[..., -1]


# ---------------------------------------------------------------------------
# Weight containers & canonical model reference
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GptOssBlockWeights:
    """All weight tensors for one ``openai/gpt-oss-20b`` transformer block."""

    input_layernorm: torch.Tensor  # [H]
    q_proj: torch.Tensor  # [Hq * D, H]
    q_bias: torch.Tensor  # [Hq * D]
    k_proj: torch.Tensor  # [Hkv * D, H]
    k_bias: torch.Tensor  # [Hkv * D]
    v_proj: torch.Tensor  # [Hkv * D, H]
    v_bias: torch.Tensor  # [Hkv * D]
    o_proj: torch.Tensor  # [H, Hq * D]
    o_bias: torch.Tensor  # [H]
    sinks: torch.Tensor  # [Hq] (FP32/FP64 per-head learned attention sinks)
    post_attention_layernorm: torch.Tensor  # [H]
    router_weight: torch.Tensor  # [E, H]
    router_bias: torch.Tensor  # [E]
    gate_up_proj: torch.Tensor  # [E, 2 * I, H] (interleaved [g0, u0, g1, u1, ...])
    gate_up_bias: torch.Tensor  # [E, 2 * I] (interleaved [bg0, bu0, ...])
    down_proj: torch.Tensor  # [E, H, I]
    down_bias: torch.Tensor  # [E, H]
    gate_up_mxfp4: GptOssMxfp4Experts | None = None
    down_mxfp4: GptOssMxfp4Experts | None = None


@dataclass(frozen=True)
class GptOssModelWeights:
    """Full ``openai/gpt-oss-20b`` model weights."""

    embed_tokens: torch.Tensor  # [V, H]
    layers: tuple[GptOssBlockWeights, ...]
    final_norm: torch.Tensor  # [H]
    lm_head: torch.Tensor | None = None  # [V, H] (untied for canonical GPT-OSS-20B)


class GptOssAttentionReference:
    """Canonical GPT-OSS GQA attention with QKV/O biases, RoPE, sliding/full mask & sinks."""

    def __init__(self, config: GptOssConfig, weights: GptOssBlockWeights, layer_idx: int) -> None:
        self.config = config
        self.weights = weights
        self.layer_idx = layer_idx
        self.window_size = config.window_size_for_layer(layer_idx)
        self.scale = 1.0 / math.sqrt(float(config.head_dim))

    def forward(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        kv_cache: PagedKVCacheReference | None = None,
        block_table: Sequence[int] | None = None,
        slot_indices: Sequence[int] | None = None,
        total_kv_len: int | None = None,
    ) -> torch.Tensor:
        t_len = hidden.shape[0]
        cfg = self.config
        w = self.weights

        q = F.linear(hidden, w.q_proj, w.q_bias if cfg.attention_bias else None).reshape(
            t_len, cfg.num_attention_heads, cfg.head_dim
        )
        k = F.linear(hidden, w.k_proj, w.k_bias if cfg.attention_bias else None).reshape(
            t_len, cfg.num_key_value_heads, cfg.head_dim
        )
        v = F.linear(hidden, w.v_proj, w.v_bias if cfg.attention_bias else None).reshape(
            t_len, cfg.num_key_value_heads, cfg.head_dim
        )

        # GPT-OSS applies NeoX RoPE directly to Q & K (no QK-RMSNorm).
        q = apply_rope(q, cos, sin, positions)
        k = apply_rope(k, cos, sin, positions)

        if kv_cache is not None:
            if block_table is None or slot_indices is None or total_kv_len is None:
                raise ValueError(
                    "Paged attention requires block_table, slot_indices, and total_kv_len"
                )
            kv_cache.write_slots(self.layer_idx, k, v, slot_indices)
            k_full, v_full = kv_cache.gather_sequence(self.layer_idx, block_table, total_kv_len)
            kv_positions = torch.arange(total_kv_len, dtype=torch.long, device=hidden.device)
        else:
            k_full = k
            v_full = v
            kv_positions = positions

        if cfg.gqa_group_size > 1:
            k_exp = k_full.repeat_interleave(cfg.gqa_group_size, dim=1)
            v_exp = v_full.repeat_interleave(cfg.gqa_group_size, dim=1)
        else:
            k_exp = k_full
            v_exp = v_full

        q_h = q.transpose(0, 1)  # [Hq, T, D]
        k_h = k_exp.transpose(0, 1)  # [Hq, S, D]
        v_h = v_exp.transpose(0, 1)  # [Hq, S, D]

        scores = torch.matmul(q_h.to(torch.float64), k_h.to(torch.float64).transpose(-2, -1)) * self.scale
        if cfg.has_attention_sinks:
            probs, _sink_probs = gpt_oss_sliding_sink_attention_scores(
                scores,
                positions,
                kv_positions,
                w.sinks,
                window_size=self.window_size,
            )
        else:
            causal = kv_positions.unsqueeze(0) <= positions.unsqueeze(1)
            if self.window_size > 0:
                causal = causal & ((positions.unsqueeze(1) - kv_positions.unsqueeze(0)) < self.window_size)
            probs = torch.softmax(scores.masked_fill(~causal.unsqueeze(0), float("-inf")), dim=-1)

        attn_out = torch.matmul(probs, v_h.to(torch.float64)).to(hidden.dtype)  # [Hq, T, D]
        attn_flat = attn_out.transpose(0, 1).contiguous().reshape(t_len, cfg.q_proj_out_features)
        return F.linear(attn_flat, w.o_proj, w.o_bias if cfg.attention_bias else None)


class GptOssMoeReference:
    """Canonical GPT-OSS sparse MoE block (top-k before softmax + clamped SwiGLU + biases)."""

    def __init__(self, config: GptOssConfig, weights: GptOssBlockWeights) -> None:
        self.config = config
        self.weights = weights

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        t_len, h_dim = hidden.shape
        cfg = self.config
        w = self.weights

        expert_ids, expert_weights = gpt_oss_router_topk(
            hidden,
            w.router_weight,
            w.router_bias,
            top_k=cfg.num_experts_per_tok,
        )  # [T, top_k], [T, top_k]

        out = torch.zeros((t_len, h_dim), dtype=torch.float64, device=hidden.device)
        x_f64 = hidden.to(torch.float64)
        ew_f64 = expert_weights.to(torch.float64)

        for t in range(t_len):
            x_t = x_f64[t : t + 1]  # [1, H]
            for slot in range(cfg.num_experts_per_tok):
                eid = int(expert_ids[t, slot].item())
                weight_k = ew_f64[t, slot]
                gu = F.linear(
                    x_t,
                    w.gate_up_proj[eid].to(torch.float64),
                    w.gate_up_bias[eid].to(torch.float64) if cfg.moe_bias else None,
                )  # [1, 2*I]
                act = gpt_oss_clamped_swiglu_interleaved(
                    gu, alpha=cfg.swiglu_alpha, limit=cfg.swiglu_limit
                )  # [1, I]
                down = F.linear(
                    act,
                    w.down_proj[eid].to(torch.float64),
                    w.down_bias[eid].to(torch.float64) if cfg.moe_bias else None,
                )  # [1, H]
                out[t] = out[t] + weight_k * down[0]

        return out.to(hidden.dtype)


class GptOssBlockReference:
    """Single canonical ``gpt_oss`` transformer block (pre-norm + sliding/full sink attn + MoE)."""

    def __init__(self, config: GptOssConfig, weights: GptOssBlockWeights, layer_idx: int) -> None:
        self.config = config
        self.weights = weights
        self.layer_idx = layer_idx
        self.attn = GptOssAttentionReference(config, weights, layer_idx)
        self.moe = GptOssMoeReference(config, weights)

    def forward(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        kv_cache: PagedKVCacheReference | None = None,
        block_table: Sequence[int] | None = None,
        slot_indices: Sequence[int] | None = None,
        total_kv_len: int | None = None,
    ) -> torch.Tensor:
        normed = rmsnorm(hidden, self.weights.input_layernorm, self.config.rms_norm_eps)
        h = hidden + self.attn.forward(
            normed,
            positions,
            cos,
            sin,
            kv_cache=kv_cache,
            block_table=block_table,
            slot_indices=slot_indices,
            total_kv_len=total_kv_len,
        )
        post_normed = rmsnorm(h, self.weights.post_attention_layernorm, self.config.rms_norm_eps)
        return h + self.moe.forward(post_normed)


class GptOssModelReference:
    """Full canonical ``openai/gpt-oss-20b`` reference supporting dense and paged execution."""

    def __init__(
        self,
        config: GptOssConfig,
        weights: GptOssModelWeights,
        *,
        max_rope_len: int | None = None,
    ) -> None:
        if len(weights.layers) != config.num_hidden_layers:
            raise ValueError(
                f"Expected {config.num_hidden_layers} layers, got {len(weights.layers)}"
            )
        self.config = config
        self.weights = weights
        self.dtype = weights.embed_tokens.dtype
        self.device = weights.embed_tokens.device
        rope_len = config.context_limit if max_rope_len is None else max_rope_len
        self.cos, self.sin = precompute_rope_cos_sin(
            config.head_dim,
            rope_len,
            rope_theta=config.rope_theta,
            dtype=self.dtype,
            device=self.device,
        )
        self.blocks = tuple(
            GptOssBlockReference(config, lw, idx) for idx, lw in enumerate(weights.layers)
        )

    def forward_hidden(
        self,
        token_ids: torch.Tensor,
        positions: torch.Tensor,
        *,
        kv_cache: PagedKVCacheReference | None = None,
        block_table: Sequence[int] | None = None,
        slot_indices: Sequence[int] | None = None,
        total_kv_len: int | None = None,
    ) -> torch.Tensor:
        h = F.embedding(token_ids, self.weights.embed_tokens)
        for block in self.blocks:
            h = block.forward(
                h,
                positions,
                self.cos,
                self.sin,
                kv_cache=kv_cache,
                block_table=block_table,
                slot_indices=slot_indices,
                total_kv_len=total_kv_len,
            )
        return rmsnorm(h, self.weights.final_norm, self.config.rms_norm_eps)

    def project_logits(self, final_hidden: torch.Tensor) -> torch.Tensor:
        head = self.weights.embed_tokens if self.weights.lm_head is None else self.weights.lm_head
        return F.linear(final_hidden, head)

    def forward(
        self,
        token_ids: torch.Tensor,
        positions: torch.Tensor,
        *,
        kv_cache: PagedKVCacheReference | None = None,
        block_table: Sequence[int] | None = None,
        slot_indices: Sequence[int] | None = None,
        total_kv_len: int | None = None,
    ) -> torch.Tensor:
        final_hidden = self.forward_hidden(
            token_ids,
            positions,
            kv_cache=kv_cache,
            block_table=block_table,
            slot_indices=slot_indices,
            total_kv_len=total_kv_len,
        )
        return self.project_logits(final_hidden)


def make_seeded_gpt_oss_reference(
    config: GptOssConfig,
    *,
    seed: int = 20261216,
    dtype: torch.dtype = torch.float64,
    max_rope_len: int = 512,
    initializer_range: float = 0.02,
    residual_scale: float | None = None,
    quantize_experts_mxfp4: bool = False,
) -> GptOssModelReference:
    """Build a deterministic seeded ``GptOssModelReference`` for fast numerical & GPU parity."""
    rng = np.random.default_rng(seed)
    res_scale = (
        (1.0 / math.sqrt(2.0 * float(config.num_hidden_layers)))
        if residual_scale is None
        else float(residual_scale)
    )

    def _mat(shape: tuple[int, ...], scale_mult: float = 1.0) -> torch.Tensor:
        arr = rng.normal(0.0, float(initializer_range) * scale_mult, size=shape)
        return torch.from_numpy(arr).to(dtype)

    def _bias(shape: tuple[int, ...], std: float = 0.01) -> torch.Tensor:
        return torch.from_numpy(rng.normal(0.0, std, size=shape)).to(dtype)

    def _norm(dim: int) -> torch.Tensor:
        return torch.from_numpy(1.0 + rng.normal(0.0, 0.05, size=(dim,))).to(dtype)

    H = config.hidden_size
    I = config.intermediate_size
    E = config.num_local_experts
    Q_dim = config.q_proj_out_features
    KV_dim = config.kv_proj_out_features

    embed = _mat((config.vocab_size, H), 1.0)
    layers: list[GptOssBlockWeights] = []
    for _ in range(config.num_hidden_layers):
        gu_t = _mat((E, 2 * I, H), 1.0)
        dn_t = _mat((E, H, I), res_scale)
        gu_mx: GptOssMxfp4Experts | None = None
        dn_mx: GptOssMxfp4Experts | None = None
        if quantize_experts_mxfp4:
            gu_mx = pack_gpt_oss_mxfp4_experts(gu_t)
            dn_mx = pack_gpt_oss_mxfp4_experts(dn_t)
            gu_t = torch.from_numpy(gu_mx.dequantize_fp64()).to(dtype)
            dn_t = torch.from_numpy(dn_mx.dequantize_fp64()).to(dtype)

        layers.append(
            GptOssBlockWeights(
                input_layernorm=_norm(H),
                q_proj=_mat((Q_dim, H), 1.0),
                q_bias=_bias((Q_dim,)),
                k_proj=_mat((KV_dim, H), 1.0),
                k_bias=_bias((KV_dim,)),
                v_proj=_mat((KV_dim, H), 1.0),
                v_bias=_bias((KV_dim,)),
                o_proj=_mat((H, Q_dim), res_scale),
                o_bias=_bias((H,)),
                sinks=torch.from_numpy(rng.normal(0.5, 0.5, size=(config.num_attention_heads,))).to(
                    dtype
                ),
                post_attention_layernorm=_norm(H),
                router_weight=_mat((E, H), 1.0),
                router_bias=_bias((E,), std=0.25),
                gate_up_proj=gu_t,
                gate_up_bias=_bias((E, 2 * I)),
                down_proj=dn_t,
                down_bias=_bias((E, H)),
                gate_up_mxfp4=gu_mx,
                down_mxfp4=dn_mx,
            )
        )

    lm_head = None if config.tie_word_embeddings else _mat((config.vocab_size, H), 1.0)
    weights = GptOssModelWeights(
        embed_tokens=embed,
        layers=tuple(layers),
        final_norm=_norm(H),
        lm_head=lm_head,
    )
    return GptOssModelReference(config, weights, max_rope_len=max_rope_len)


__all__ = [
    "GptOssAttentionReference",
    "GptOssBlockReference",
    "GptOssBlockWeights",
    "GptOssModelReference",
    "GptOssModelWeights",
    "GptOssMoeReference",
    "GptOssMxfp4Experts",
    "dequantize_gpt_oss_mxfp4_experts_fp64",
    "gpt_oss_clamped_swiglu",
    "gpt_oss_clamped_swiglu_interleaved",
    "gpt_oss_router_topk",
    "gpt_oss_sliding_sink_attention_scores",
    "make_seeded_gpt_oss_reference",
    "pack_gpt_oss_mxfp4_experts",
    "pad_native_mxfp4_experts_to_metal4",
]
