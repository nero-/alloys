"""Rung 0 ``Qwen3.5-4B`` 3:1 Hybrid GDN + GQA reference and ``S_t`` precision law verifier.

Directly models the hybrid Gated DeltaNet (GDN) + Grouped-Query Softmax Attention (GQA)
architecture from ``research/mac-quantization-strategy/report.md`` (§1.2, §2, S30, S35):
- 3:1 block cadence: 3 GDN linear-attention layers per 1 GQA softmax-attention layer
  (``QWEN3_5_4B_HYBRID_GEOMETRY``: 32 layers = 24 GDN + 8 GQA, ``H=2560``, ``D=128``,
  ``S_t`` recurrent state shape ``[H_gdn, d_k, d_v]`` strictly ``FP32``/``BF16``).
- Exact FP64/FP32 Gated DeltaNet recurrence:
      ``S_t = alpha_t * S_{t-1} + beta_t * (v_t - S_{t-1} k_t) k_t^T``
      ``y_t = S_t q_t``
  paired with QK-RMSNorm + NeoX RoPE + ``4o6kv`` GQA layers.
- ``verify_gdn_state_precision_law(...)`` proves on seeded multi-step sequences that
  4-bit ``MXFP4`` / ``PQA8`` GDN linear weights + ``BF16``/``FP32`` ``S_t`` + ``4o6kv``
  GQA preserve accuracy, whereas quantizing ``S_t`` itself to 4-bit triggers
  catastrophic recurrence divergence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from alloys.recipes._types import (
    DefaultSamplingParameters,
    RecipeDeclaration,
    RecipeStatus,
    SamplingBound,
)
from alloys.reference.quant_math import (
    dequantize_mxfp4_fp64,
    dequantize_pqa8,
    quantize_mxfp4,
    quantize_pqa8,
)
from alloys.reference.qwen3_dense import (
    apply_rope,
    kv_roundtrip_4o6,
    precompute_rope_cos_sin,
    rmsnorm,
)

VALID_GDN_STATE_PRECISIONS: frozenset[str] = frozenset({"fp32", "bf16"})


@dataclass(frozen=True, slots=True)
class Qwen35GdnConfig:
    """Hybrid 3:1 GDN linear-attention + GQA softmax-attention geometry (``Qwen3.5-4B``)."""

    model_type: str = "qwen3_5"
    architecture: str = "Qwen3_5ForCausalLM"
    num_hidden_layers: int = 32
    hidden_size: int = 2560
    intermediate_size: int = 9216
    num_gdn_heads: int = 16
    gdn_key_dim: int = 128
    gdn_value_dim: int = 128
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 128
    vocab_size: int = 151_936
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    context_limit: int = 32_768
    page_tokens: int = 64
    gdn_ratio: int = 3  # 3 GDN layers per 1 GQA layer (3:1 hybrid cadence)
    state_precision: str = "fp32"
    tie_word_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.num_hidden_layers <= 0:
            raise ValueError("num_hidden_layers must be positive")
        if self.gdn_ratio <= 0:
            raise ValueError("gdn_ratio must be positive")
        if self.num_hidden_layers % (self.gdn_ratio + 1) != 0:
            raise ValueError(
                f"num_hidden_layers ({self.num_hidden_layers}) must be a multiple of "
                f"gdn_ratio + 1 ({self.gdn_ratio + 1})"
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.head_dim <= 0 or self.head_dim % 16 != 0:
            raise ValueError(f"head_dim must be a positive multiple of 16, got {self.head_dim}")
        if self.gdn_key_dim <= 0 or self.gdn_value_dim <= 0:
            raise ValueError("gdn_key_dim and gdn_value_dim must be positive")
        if self.state_precision not in VALID_GDN_STATE_PRECISIONS:
            raise ValueError(
                f"GDN recurrent state S_t MUST remain BF16 or FP32 (report.md §1.2 / S35), "
                f"got {self.state_precision!r}"
            )

    def is_gdn_layer(self, layer_idx: int) -> bool:
        """Return ``True`` for GDN linear-attention layers, ``False`` for GQA layers (3:1)."""
        if not (0 <= layer_idx < self.num_hidden_layers):
            raise IndexError(f"layer_idx {layer_idx} out of range [0, {self.num_hidden_layers})")
        return ((layer_idx + 1) % (self.gdn_ratio + 1)) != 0

    @property
    def num_gdn_layers(self) -> int:
        return sum(1 for i in range(self.num_hidden_layers) if self.is_gdn_layer(i))

    @property
    def num_gqa_layers(self) -> int:
        return self.num_hidden_layers - self.num_gdn_layers

    @property
    def gqa_group_size(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def state_shape(self) -> tuple[int, int, int]:
        """Per-layer GDN recurrent state shape ``[H_gdn, d_k, d_v]``."""
        return (self.num_gdn_heads, self.gdn_key_dim, self.gdn_value_dim)

    @property
    def state_bytes_per_layer_per_seq(self) -> int:
        elem_bytes = 4 if self.state_precision == "fp32" else 2
        return self.num_gdn_heads * self.gdn_key_dim * self.gdn_value_dim * elem_bytes

    @property
    def total_state_bytes_per_seq(self) -> int:
        return self.num_gdn_layers * self.state_bytes_per_layer_per_seq


QWEN3_5_4B_HYBRID_GEOMETRY = Qwen35GdnConfig()

QWEN3_5_GDN_DEFAULT_SAMPLING = DefaultSamplingParameters(
    temperature=0.6,
    top_p=0.95,
    top_k=20,
    min_p=0.0,
    presence_penalty=0.0,
    repetition_penalty=1.0,
    temperature_bounds=SamplingBound(0.01, 2.0),
    top_p_bounds=SamplingBound(0.01, 1.0),
    top_k_bounds=SamplingBound(1, QWEN3_5_4B_HYBRID_GEOMETRY.vocab_size),
    source="Qwen3.5-4B hybrid GDN+GQA model card defaults (never read from generation_config.json)",
)

QWEN3_5_GDN_RECIPE = RecipeDeclaration(
    name="qwen3_5_gdn",
    stage="rung0",
    milestone="M2",
    status=RecipeStatus.PLANNED,
    model_types=("qwen3_5", "qwen3_5_gdn"),
    architectures=("Qwen3_5ForCausalLM", "Qwen3_5GdnForCausalLM"),
    canonical_model_id="Qwen/Qwen3.5-4B",
    default_sampling=QWEN3_5_GDN_DEFAULT_SAMPLING,
    quant_arms=(),
    implemented_module=None,
    notes=(
        "Rung 0 hybrid GDN reference & S_t law verifier (Qwen3.5-4B 3:1 GDN+GQA, H=2560, D=128, "
        "strict BF16/FP32 S_t + 4o6kv GQA); Metal 4 GDN kernels land in Week 4 alongside Qwen4-35B-A3B."
    ),
)


@dataclass(frozen=True)
class GdnBlockWeights:
    """Weights for one Gated DeltaNet (GDN) linear-attention block + SwiGLU MLP."""

    input_layernorm: torch.Tensor  # [H]
    qkv_proj: torch.Tensor  # [H_gdn * (d_k + d_k + d_v), H]
    z_proj: torch.Tensor  # [H_gdn * d_v, H]
    a_proj: torch.Tensor  # [H_gdn, H] (decay gate)
    b_proj: torch.Tensor  # [H_gdn, H] (write gate)
    out_proj: torch.Tensor  # [H, H_gdn * d_v]
    post_attention_layernorm: torch.Tensor  # [H]
    gate_proj: torch.Tensor  # [I, H]
    up_proj: torch.Tensor  # [I, H]
    down_proj: torch.Tensor  # [H, I]


@dataclass(frozen=True)
class GqaHybridBlockWeights:
    """Weights for one GQA softmax-attention block inside a 3:1 GDN+GQA hybrid model."""

    input_layernorm: torch.Tensor  # [H]
    q_proj: torch.Tensor  # [Hq * D, H]
    k_proj: torch.Tensor  # [Hkv * D, H]
    v_proj: torch.Tensor  # [Hkv * D, H]
    o_proj: torch.Tensor  # [H, Hq * D]
    q_norm: torch.Tensor  # [D]
    k_norm: torch.Tensor  # [D]
    post_attention_layernorm: torch.Tensor  # [H]
    gate_proj: torch.Tensor  # [I, H]
    up_proj: torch.Tensor  # [I, H]
    down_proj: torch.Tensor  # [H, I]


@dataclass(frozen=True)
class HybridGdnModelWeights:
    """Full weights for a 3:1 hybrid GDN + GQA model."""

    embed_tokens: torch.Tensor  # [V, H]
    layers: tuple[GdnBlockWeights | GqaHybridBlockWeights, ...]
    final_norm: torch.Tensor  # [H]
    lm_head: torch.Tensor | None = None


def _quantize_state_4bit_bad(state: torch.Tensor) -> torch.Tensor:
    """Simulate 4-bit per-head-row symmetric INT4 quantization of GDN recurrent state ``S_t`` (S35).

    Quantizes each ``[H_gdn, d_v, d_k]`` state row across ``d_k`` into signed 4-bit ``[-7, 7]``
    at every recurrence step ``t``, directly modeling the multi-step quantization error
    compounding diagnosed in ``report.md §1.2`` / ``S35``.
    """
    s_f64 = state.to(torch.float64)
    amax = torch.amax(torch.abs(s_f64), dim=-1, keepdim=True)
    scale = torch.where(amax > 0.0, amax / 7.0, torch.ones_like(amax))
    q = torch.clamp(torch.round(s_f64 / scale), -7.0, 7.0)
    recon = torch.where(amax > 0.0, q * scale, torch.zeros_like(s_f64))
    return recon.to(dtype=state.dtype)


def _quantize_matrix_4bit(tensor: torch.Tensor, mode: str) -> torch.Tensor:
    """Round-trip a 2D weight tensor through 4-bit ``mxfp4`` or ``pqa8``."""
    arr = tensor.detach().cpu().to(torch.float64).numpy()
    if mode == "mxfp4":
        q = quantize_mxfp4(arr)
        recon = dequantize_mxfp4_fp64(q.packed, q.scales, k_logical=q.k_logical)
    elif mode == "pqa8":
        g = 128 if arr.shape[1] % 128 == 0 else 64
        q_p = quantize_pqa8(arr, group_size=g)
        recon = dequantize_pqa8(q_p)
    else:
        raise ValueError(f"Unsupported 4-bit weight mode: {mode!r}")
    return torch.from_numpy(recon).to(device=tensor.device, dtype=tensor.dtype)


def gdn_recurrence_forward(
    hidden: torch.Tensor,
    weights: GdnBlockWeights,
    config: Qwen35GdnConfig,
    *,
    state_mode: str = "fp32",  # "fp32" | "bf16" | "fp4_bad"
    decay_bias: float = 4.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Canonical FP64/FP32 Gated DeltaNet recurrence:

        S_t = alpha_t * S_{t-1} + beta_t * (v_t - S_{t-1} k_t) k_t^T
        y_t = (S_t q_t) * silu(z_t)

    Returns ``(out [T, H], final_state [H_gdn, d_v, d_k])``.
    """
    if state_mode not in ("fp32", "bf16", "fp4_bad"):
        raise ValueError(f"Unsupported state_mode {state_mode!r}")

    t_len = hidden.shape[0]
    h_gdn = config.num_gdn_heads
    d_k = config.gdn_key_dim
    d_v = config.gdn_value_dim

    qkv = F.linear(hidden, weights.qkv_proj)  # [T, H_gdn * (2*d_k + d_v)]
    q_end = h_gdn * d_k
    k_end = q_end + h_gdn * d_k
    q_all = qkv[:, :q_end].reshape(t_len, h_gdn, d_k)
    k_all = qkv[:, q_end:k_end].reshape(t_len, h_gdn, d_k)
    v_all = qkv[:, k_end:].reshape(t_len, h_gdn, d_v)

    # L2-normalize q_t and k_t per head for contraction-stable DeltaNet updates.
    q_all = q_all / (torch.linalg.vector_norm(q_all, dim=-1, keepdim=True) + 1e-6)
    k_all = k_all / (torch.linalg.vector_norm(k_all, dim=-1, keepdim=True) + 1e-6)

    # Decay gate alpha_t in (0, 1) (retention-biased so S_t carries long-range memory)
    # and write gate beta_t in (0, 1).
    alpha_all = torch.sigmoid(F.linear(hidden, weights.a_proj) + decay_bias)  # [T, H_gdn]
    beta_all = torch.sigmoid(F.linear(hidden, weights.b_proj))  # [T, H_gdn]
    z_all = F.silu(F.linear(hidden, weights.z_proj)).reshape(t_len, h_gdn, d_v)

    # Recurrent state S_t of shape [H_gdn, d_v, d_k] (matches [H_gdn, d_k, d_v] for d_k == d_v).
    state = torch.zeros((h_gdn, d_v, d_k), dtype=hidden.dtype, device=hidden.device)
    outputs: list[torch.Tensor] = []

    for t in range(t_len):
        q_t = q_all[t]  # [H_gdn, d_k]
        k_t = k_all[t]  # [H_gdn, d_k]
        v_t = v_all[t]  # [H_gdn, d_v]
        alpha_t = alpha_all[t].unsqueeze(-1).unsqueeze(-1)  # [H_gdn, 1, 1]
        beta_t = beta_all[t].unsqueeze(-1).unsqueeze(-1)  # [H_gdn, 1, 1]

        # Prediction S_{t-1} k_t -> [H_gdn, d_v]
        pred_v = torch.einsum("hvk,hk->hv", state, k_t)
        delta_v = v_t - pred_v  # [H_gdn, d_v]
        # Rank-1 delta update: (v_t - S_{t-1} k_t) k_t^T -> [H_gdn, d_v, d_k]
        update = torch.einsum("hv,hk->hvk", delta_v, k_t)
        state = alpha_t * state + beta_t * update

        if state_mode == "bf16":
            state = state.to(torch.bfloat16).to(hidden.dtype)
        elif state_mode == "fp4_bad":
            state = _quantize_state_4bit_bad(state)

        y_t = torch.einsum("hvk,hk->hv", state, q_t) * z_all[t]
        outputs.append(y_t.reshape(h_gdn * d_v))

    y_seq = torch.stack(outputs, dim=0)  # [T, H_gdn * d_v]
    return F.linear(y_seq, weights.out_proj), state


def _gqa_hybrid_forward(
    hidden: torch.Tensor,
    weights: GqaHybridBlockWeights,
    config: Qwen35GdnConfig,
    positions: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    use_4o6kv: bool,
) -> torch.Tensor:
    t_len = hidden.shape[0]
    scale = 1.0 / math.sqrt(float(config.head_dim))

    q = F.linear(hidden, weights.q_proj).reshape(t_len, config.num_attention_heads, config.head_dim)
    k = F.linear(hidden, weights.k_proj).reshape(t_len, config.num_key_value_heads, config.head_dim)
    v = F.linear(hidden, weights.v_proj).reshape(t_len, config.num_key_value_heads, config.head_dim)

    q = rmsnorm(q, weights.q_norm, config.rms_norm_eps)
    k = rmsnorm(k, weights.k_norm, config.rms_norm_eps)
    q = apply_rope(q, cos, sin, positions)
    k = apply_rope(k, cos, sin, positions)

    if use_4o6kv:
        k = kv_roundtrip_4o6(k)
        v = kv_roundtrip_4o6(v)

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
    probs = torch.softmax(scores.to(torch.float64), dim=-1).to(hidden.dtype)
    attn_out = torch.matmul(probs, v_h)
    attn_flat = attn_out.transpose(0, 1).contiguous().reshape(t_len, config.num_attention_heads * config.head_dim)
    return F.linear(attn_flat, weights.o_proj)


class Qwen35GdnModelReference:
    """Canonical FP64/FP32 reference for 3:1 hybrid GDN + GQA models."""

    def __init__(
        self,
        config: Qwen35GdnConfig,
        weights: HybridGdnModelWeights,
        *,
        max_rope_len: int = 256,
    ) -> None:
        if len(weights.layers) != config.num_hidden_layers:
            raise ValueError(f"Expected {config.num_hidden_layers} layers, got {len(weights.layers)}")
        self.config = config
        self.weights = weights
        self.dtype = weights.embed_tokens.dtype
        self.device = weights.embed_tokens.device
        self.cos, self.sin = precompute_rope_cos_sin(
            config.head_dim,
            max_rope_len,
            rope_theta=config.rope_theta,
            dtype=self.dtype,
            device=self.device,
        )

    def forward(
        self,
        token_ids: torch.Tensor,
        positions: torch.Tensor,
        *,
        state_mode: str = "fp32",
        use_4o6kv: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Run full hybrid forward pass returning ``(logits [T, V], gdn_final_states)``."""
        h = F.embedding(token_ids, self.weights.embed_tokens)
        gdn_states: list[torch.Tensor] = []

        for idx, lw in enumerate(self.weights.layers):
            normed = rmsnorm(h, lw.input_layernorm, self.config.rms_norm_eps)
            if isinstance(lw, GdnBlockWeights):
                attn_delta, s_final = gdn_recurrence_forward(
                    normed, lw, self.config, state_mode=state_mode
                )
                gdn_states.append(s_final)
            else:
                attn_delta = _gqa_hybrid_forward(
                    normed,
                    lw,
                    self.config,
                    positions,
                    self.cos,
                    self.sin,
                    use_4o6kv=use_4o6kv,
                )
            h = h + attn_delta
            post_normed = rmsnorm(h, lw.post_attention_layernorm, self.config.rms_norm_eps)
            mlp_out = F.linear(
                F.silu(F.linear(post_normed, lw.gate_proj)) * F.linear(post_normed, lw.up_proj),
                lw.down_proj,
            )
            h = h + mlp_out

        final_h = rmsnorm(h, self.weights.final_norm, self.config.rms_norm_eps)
        head = self.weights.embed_tokens if self.weights.lm_head is None else self.weights.lm_head
        return F.linear(final_h, head), gdn_states


def make_seeded_qwen35_gdn_reference(
    config: Qwen35GdnConfig,
    *,
    seed: int = 20261216,
    dtype: torch.dtype = torch.float64,
    max_rope_len: int = 256,
    initializer_range: float = 0.02,
) -> Qwen35GdnModelReference:
    """Build a deterministic seeded 3:1 hybrid GDN + GQA reference model."""
    rng = np.random.default_rng(seed)
    res_scale = 1.0 / math.sqrt(2.0 * float(config.num_hidden_layers))

    def _mat(out_dim: int, in_dim: int, scale_mult: float = 1.0) -> torch.Tensor:
        std = float(initializer_range) * scale_mult
        return torch.from_numpy(rng.normal(0.0, std, size=(out_dim, in_dim))).to(dtype)

    def _norm(dim: int) -> torch.Tensor:
        return torch.from_numpy(1.0 + rng.normal(0.0, 0.05, size=(dim,))).to(dtype)

    embed = _mat(config.vocab_size, config.hidden_size, 1.0)
    layers: list[GdnBlockWeights | GqaHybridBlockWeights] = []
    gdn_qkv_out = config.num_gdn_heads * (2 * config.gdn_key_dim + config.gdn_value_dim)
    gdn_v_out = config.num_gdn_heads * config.gdn_value_dim
    q_out = config.num_attention_heads * config.head_dim
    kv_out = config.num_key_value_heads * config.head_dim

    for idx in range(config.num_hidden_layers):
        if config.is_gdn_layer(idx):
            layers.append(
                GdnBlockWeights(
                    input_layernorm=_norm(config.hidden_size),
                    qkv_proj=_mat(gdn_qkv_out, config.hidden_size),
                    z_proj=_mat(gdn_v_out, config.hidden_size),
                    a_proj=_mat(config.num_gdn_heads, config.hidden_size),
                    b_proj=_mat(config.num_gdn_heads, config.hidden_size),
                    out_proj=_mat(config.hidden_size, gdn_v_out, res_scale),
                    post_attention_layernorm=_norm(config.hidden_size),
                    gate_proj=_mat(config.intermediate_size, config.hidden_size),
                    up_proj=_mat(config.intermediate_size, config.hidden_size),
                    down_proj=_mat(config.hidden_size, config.intermediate_size, res_scale),
                )
            )
        else:
            layers.append(
                GqaHybridBlockWeights(
                    input_layernorm=_norm(config.hidden_size),
                    q_proj=_mat(q_out, config.hidden_size),
                    k_proj=_mat(kv_out, config.hidden_size),
                    v_proj=_mat(kv_out, config.hidden_size),
                    o_proj=_mat(config.hidden_size, q_out, res_scale),
                    q_norm=_norm(config.head_dim),
                    k_norm=_norm(config.head_dim),
                    post_attention_layernorm=_norm(config.hidden_size),
                    gate_proj=_mat(config.intermediate_size, config.hidden_size),
                    up_proj=_mat(config.intermediate_size, config.hidden_size),
                    down_proj=_mat(config.hidden_size, config.intermediate_size, res_scale),
                )
            )

    lm_head = None if config.tie_word_embeddings else _mat(config.vocab_size, config.hidden_size)
    weights = HybridGdnModelWeights(
        embed_tokens=embed,
        layers=tuple(layers),
        final_norm=_norm(config.hidden_size),
        lm_head=lm_head,
    )
    return Qwen35GdnModelReference(config, weights, max_rope_len=max_rope_len)


def _quantize_hybrid_weights_4bit(weights: HybridGdnModelWeights, mode: str) -> HybridGdnModelWeights:
    """Quantize all GDN (``qkv/z/out/a/b``) & GQA/MLP linear weights to 4-bit (keeping norms/K/V/embed exact)."""
    q_layers: list[GdnBlockWeights | GqaHybridBlockWeights] = []
    for lw in weights.layers:
        if isinstance(lw, GdnBlockWeights):
            q_layers.append(
                GdnBlockWeights(
                    input_layernorm=lw.input_layernorm,
                    qkv_proj=_quantize_matrix_4bit(lw.qkv_proj, mode),
                    z_proj=_quantize_matrix_4bit(lw.z_proj, mode),
                    a_proj=_quantize_matrix_4bit(lw.a_proj, mode),
                    b_proj=_quantize_matrix_4bit(lw.b_proj, mode),
                    out_proj=_quantize_matrix_4bit(lw.out_proj, mode),
                    post_attention_layernorm=lw.post_attention_layernorm,
                    gate_proj=_quantize_matrix_4bit(lw.gate_proj, mode),
                    up_proj=_quantize_matrix_4bit(lw.up_proj, mode),
                    down_proj=_quantize_matrix_4bit(lw.down_proj, mode),
                )
            )
        else:
            q_layers.append(
                GqaHybridBlockWeights(
                    input_layernorm=lw.input_layernorm,
                    q_proj=_quantize_matrix_4bit(lw.q_proj, mode),
                    k_proj=lw.k_proj,
                    v_proj=lw.v_proj,
                    o_proj=_quantize_matrix_4bit(lw.o_proj, mode),
                    q_norm=lw.q_norm,
                    k_norm=lw.k_norm,
                    post_attention_layernorm=lw.post_attention_layernorm,
                    gate_proj=_quantize_matrix_4bit(lw.gate_proj, mode),
                    up_proj=_quantize_matrix_4bit(lw.up_proj, mode),
                    down_proj=_quantize_matrix_4bit(lw.down_proj, mode),
                )
            )
    return HybridGdnModelWeights(
        embed_tokens=weights.embed_tokens,
        layers=tuple(q_layers),
        final_norm=weights.final_norm,
        lm_head=weights.lm_head,
    )


def _mean_kl_divergence(ref_logits: torch.Tensor, test_logits: torch.Tensor) -> float:
    r = ref_logits.detach().cpu().to(torch.float64).numpy()
    t = test_logits.detach().cpu().to(torch.float64).numpy()
    r_lp = r - np.max(r, axis=-1, keepdims=True)
    r_lp -= np.log(np.sum(np.exp(r_lp), axis=-1, keepdims=True))
    t_lp = t - np.max(t, axis=-1, keepdims=True)
    t_lp -= np.log(np.sum(np.exp(t_lp), axis=-1, keepdims=True))
    kl = np.maximum(0.0, np.sum(np.exp(r_lp) * (r_lp - t_lp), axis=-1))
    return float(np.mean(kl))


def _mean_state_rel_l2(ref_states: list[torch.Tensor], test_states: list[torch.Tensor]) -> float:
    errs = []
    for rs, ts in zip(ref_states, test_states):
        diff = torch.linalg.vector_norm((rs - ts).to(torch.float64)).item()
        denom = max(torch.linalg.vector_norm(rs.to(torch.float64)).item(), 1e-12)
        errs.append(diff / denom)
    return float(np.mean(errs))


@dataclass(frozen=True, slots=True)
class GdnStatePrecisionArmResult:
    """Measured accuracy & state drift for one GDN precision configuration."""

    name: str
    weight_mode: str
    state_mode: str
    kv_mode: str
    mean_kl: float
    state_rel_l2: float
    max_abs_logit_diff: float


@dataclass(frozen=True, slots=True)
class GdnStatePrecisionReport:
    """Verification receipt for the GDN ``S_t`` precision law (report.md §1.2 / S35)."""

    seq_len: int
    num_gdn_layers: int
    num_gqa_layers: int
    bf16_state_only: GdnStatePrecisionArmResult
    mxfp4_bf16_state_4o6kv: GdnStatePrecisionArmResult
    pqa8_fp32_state_4o6kv: GdnStatePrecisionArmResult
    fp32_weights_fp4_state_collapse: GdnStatePrecisionArmResult
    state_collapse_ratio_vs_bf16: float
    law_verified: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq_len": self.seq_len,
            "num_gdn_layers": self.num_gdn_layers,
            "num_gqa_layers": self.num_gqa_layers,
            "arms": {
                "bf16_state_only": {
                    "mean_kl": round(self.bf16_state_only.mean_kl, 8),
                    "state_rel_l2": round(self.bf16_state_only.state_rel_l2, 6),
                    "max_abs_logit_diff": round(self.bf16_state_only.max_abs_logit_diff, 6),
                },
                "mxfp4_bf16_state_4o6kv": {
                    "mean_kl": round(self.mxfp4_bf16_state_4o6kv.mean_kl, 6),
                    "state_rel_l2": round(self.mxfp4_bf16_state_4o6kv.state_rel_l2, 6),
                    "max_abs_logit_diff": round(self.mxfp4_bf16_state_4o6kv.max_abs_logit_diff, 6),
                },
                "pqa8_fp32_state_4o6kv": {
                    "mean_kl": round(self.pqa8_fp32_state_4o6kv.mean_kl, 6),
                    "state_rel_l2": round(self.pqa8_fp32_state_4o6kv.state_rel_l2, 6),
                    "max_abs_logit_diff": round(self.pqa8_fp32_state_4o6kv.max_abs_logit_diff, 6),
                },
                "fp32_weights_fp4_state_collapse": {
                    "mean_kl": round(self.fp32_weights_fp4_state_collapse.mean_kl, 6),
                    "state_rel_l2": round(self.fp32_weights_fp4_state_collapse.state_rel_l2, 6),
                    "max_abs_logit_diff": round(
                        self.fp32_weights_fp4_state_collapse.max_abs_logit_diff, 6
                    ),
                },
            },
            "state_collapse_ratio_vs_bf16": round(self.state_collapse_ratio_vs_bf16, 3),
            "law_verified": self.law_verified,
        }


def verify_gdn_state_precision_law(
    *,
    seq_len: int = 128,
    seed: int = 20261216,
    config: Qwen35GdnConfig | None = None,
) -> GdnStatePrecisionReport:
    """Verify the GDN ``S_t`` precision law (report.md §1.2 & S35) on a seeded 3:1 hybrid model.

    Demonstrates directly that:
    1. Quantizing GDN linear weights (``qkv/z/out/a/b``) + MLP/GQA to 4-bit ``MXFP4`` or ``PQA8``
       while keeping ``S_t`` in ``BF16``/``FP32`` + ``4o6kv`` on GQA maintains low KL & state error.
    2. Quantizing the recurrent state ``S_t`` itself to 4-bit (even with exact FP32 weights!)
       causes severe multi-step recurrence divergence.
    """
    cfg = config or Qwen35GdnConfig(
        num_hidden_layers=4,  # 3 GDN + 1 GQA (exact 3:1 cadence)
        hidden_size=128,
        intermediate_size=256,
        num_gdn_heads=4,
        gdn_key_dim=32,
        gdn_value_dim=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=256,
        context_limit=256,
        page_tokens=64,
        gdn_ratio=3,
        state_precision="fp32",
    )

    ref_model = make_seeded_qwen35_gdn_reference(
        cfg, seed=seed, dtype=torch.float64, max_rope_len=max(256, seq_len + 16)
    )
    rng = np.random.default_rng(seed + 1)
    tok_ids = torch.tensor(rng.integers(0, cfg.vocab_size, size=(seq_len,)), dtype=torch.long)
    pos_ids = torch.arange(seq_len, dtype=torch.long)

    with torch.no_grad():
        ref_logits, ref_states = ref_model.forward(
            tok_ids, pos_ids, state_mode="fp32", use_4o6kv=False
        )

        # Arm (a0): Exact weights + BF16 S_t (proves BF16 S_t stays nearly lossless across T steps)
        lg_bf16_st, st_bf16 = ref_model.forward(
            tok_ids, pos_ids, state_mode="bf16", use_4o6kv=False
        )

        # Arm (a1): 4-bit MXFP4 weights + BF16 S_t + 4o6kv GQA
        w_mxfp4 = _quantize_hybrid_weights_4bit(ref_model.weights, "mxfp4")
        m_mxfp4 = Qwen35GdnModelReference(cfg, w_mxfp4, max_rope_len=max(256, seq_len + 16))
        lg_mx, st_mx = m_mxfp4.forward(tok_ids, pos_ids, state_mode="bf16", use_4o6kv=True)

        # Arm (a2): 4-bit PQA8 weights + FP32 S_t + 4o6kv GQA
        w_pqa8 = _quantize_hybrid_weights_4bit(ref_model.weights, "pqa8")
        m_pqa8 = Qwen35GdnModelReference(cfg, w_pqa8, max_rope_len=max(256, seq_len + 16))
        lg_pq, st_pq = m_pqa8.forward(tok_ids, pos_ids, state_mode="fp32", use_4o6kv=True)

        # Arm (b): Exact FP32 weights + 4-bit quantized S_t (pure recurrence collapse!)
        lg_bad, st_bad = ref_model.forward(tok_ids, pos_ids, state_mode="fp4_bad", use_4o6kv=False)

    res_bf16 = GdnStatePrecisionArmResult(
        name="bf16_state_only",
        weight_mode="fp32",
        state_mode="bf16",
        kv_mode="fp32",
        mean_kl=_mean_kl_divergence(ref_logits, lg_bf16_st),
        state_rel_l2=_mean_state_rel_l2(ref_states, st_bf16),
        max_abs_logit_diff=float(torch.max(torch.abs(ref_logits - lg_bf16_st)).item()),
    )
    res_mx = GdnStatePrecisionArmResult(
        name="mxfp4_bf16_state_4o6kv",
        weight_mode="mxfp4",
        state_mode="bf16",
        kv_mode="4o6kv",
        mean_kl=_mean_kl_divergence(ref_logits, lg_mx),
        state_rel_l2=_mean_state_rel_l2(ref_states, st_mx),
        max_abs_logit_diff=float(torch.max(torch.abs(ref_logits - lg_mx)).item()),
    )
    res_pq = GdnStatePrecisionArmResult(
        name="pqa8_fp32_state_4o6kv",
        weight_mode="pqa8",
        state_mode="fp32",
        kv_mode="4o6kv",
        mean_kl=_mean_kl_divergence(ref_logits, lg_pq),
        state_rel_l2=_mean_state_rel_l2(ref_states, st_pq),
        max_abs_logit_diff=float(torch.max(torch.abs(ref_logits - lg_pq)).item()),
    )
    res_bad = GdnStatePrecisionArmResult(
        name="fp32_weights_fp4_state_collapse",
        weight_mode="fp32",
        state_mode="fp4_bad",
        kv_mode="fp32",
        mean_kl=_mean_kl_divergence(ref_logits, lg_bad),
        state_rel_l2=_mean_state_rel_l2(ref_states, st_bad),
        max_abs_logit_diff=float(torch.max(torch.abs(ref_logits - lg_bad)).item()),
    )

    collapse_ratio = res_bad.state_rel_l2 / max(res_bf16.state_rel_l2, 1e-9)
    # Law verified when:
    # 1. Both 4-bit-weight + BF16/FP32-state + 4o6kv arms maintain very low KL (< 0.015),
    # 2. BF16 S_t stays tight (state_rel_l2 < 0.05), AND
    # 3. 4-bit S_t causes severe recurrence collapse (state_rel_l2 > 0.35 and > 10x BF16 S_t drift,
    #    exceeding even 4-bit weight quantization drift!).
    law_verified = (
        res_mx.mean_kl < 0.015
        and res_pq.mean_kl < 0.015
        and res_bf16.state_rel_l2 < 0.05
        and res_bad.state_rel_l2 > 0.35
        and collapse_ratio > 10.0
        and res_bad.state_rel_l2 > max(res_mx.state_rel_l2, res_pq.state_rel_l2)
    )

    return GdnStatePrecisionReport(
        seq_len=seq_len,
        num_gdn_layers=cfg.num_gdn_layers,
        num_gqa_layers=cfg.num_gqa_layers,
        bf16_state_only=res_bf16,
        mxfp4_bf16_state_4o6kv=res_mx,
        pqa8_fp32_state_4o6kv=res_pq,
        fp32_weights_fp4_state_collapse=res_bad,
        state_collapse_ratio_vs_bf16=collapse_ratio,
        law_verified=law_verified,
    )


__all__ = [
    "GdnBlockWeights",
    "GdnStatePrecisionArmResult",
    "GdnStatePrecisionReport",
    "GqaHybridBlockWeights",
    "HybridGdnModelWeights",
    "QWEN3_5_4B_HYBRID_GEOMETRY",
    "QWEN3_5_GDN_DEFAULT_SAMPLING",
    "QWEN3_5_GDN_RECIPE",
    "Qwen35GdnConfig",
    "Qwen35GdnModelReference",
    "VALID_GDN_STATE_PRECISIONS",
    "gdn_recurrence_forward",
    "make_seeded_qwen35_gdn_reference",
    "verify_gdn_state_precision_law",
]
