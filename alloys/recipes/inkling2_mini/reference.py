"""Canonical PyTorch FP64 numerical reference for ``thinkingmachines/Inkling-2-Mini`` (Rung 3).

Implements every M3 architectural & speculative component in exact FP64 math:
1. **Looped physical layers (``6..17 x 3`` -> 48 logical visits)** with cross-pass
   residual router and rank-64 ``controllers.{attn, k, v, mlp}`` message gates.
2. **Attention-residual mixing (``attn_res``)** across residual blocks with optional
   fused downstream RMSNorm.
3. **Static & dynamic causal short convolutions (``sconv``)** (`W = 4`, tail state = 3 rows).
4. **Attention** with `qk_l2_clip` (`22.627416997969522`), `rel_l2_clip` (`8.0`),
   gainless `use_value_norm_no_gamma = True`, global `log_scaling` (`floor=8192, alpha=0.1`),
   relative logit bias (`d_rel=16, rel_extent=1024`), learned attention sink, and head output gate.
5. **SiTU MoE** (`gate_softcap=4.0, up_softcap=25.0, route_scale=8.0, gate.bias`).
6. **Final logit softcapping (`30.0`)** + **`unpadded_vocab_size = 200058`** `-inf` masking.
7. **Native 3-layer DSpark / MTP drafter** (`mtp.safetensors`, `markov_head_type="rnn_hidden"`).
8. **IncoAI 5-layer DFlash2 drafter** (`embed_norm=ON` mandatory, grouped conv, shortlist
   selector with `selector_softcap_mode="after_correction"` preserving `-inf`, `valid_vocab`).
9. **Zero-copy 10-entry rotated ring verify (`#120`)** matching exact greedy & stochastic
   rejection-sampling acceptance with circular wraparound (`head = (head + accepted) % 10`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from alloys.recipes.inkling2_mini.spec import (
    INKLING2_MINI_GEOMETRY,
    RUNG3_RING_VERIFY_ENTRIES,
    Inkling2Dflash2Config,
    Inkling2LoopConfig,
    Inkling2MiniConfig,
    Inkling2MtpConfig,
    RotatedRingVerifyLayout,
)
from alloys.reference.qwen3_dense import apply_rope, precompute_rope_cos_sin

# ---------------------------------------------------------------------------
# Exact Inkling-2-Mini primitives (FP64)
# ---------------------------------------------------------------------------


def inkling_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """RMSNorm in FP64 (with optional gamma weight; gainless when ``weight is None``)."""
    acc = x.to(torch.float64)
    inv = torch.rsqrt(acc.square().mean(dim=-1, keepdim=True) + eps)
    y = acc * inv
    if weight is not None:
        y = y * weight.to(torch.float64)
    return y.to(dtype=x.dtype)


def inkling_log_scaling(positions: torch.Tensor, n_floor: int = 8192, alpha: float = 0.1) -> torch.Tensor:
    """Global-layer logarithmic attention scaling ``1 + alpha * log(max((pos + 1) / floor, 1))``."""
    pos = positions.clamp_min(0).to(torch.float64)
    ratio = torch.clamp((pos + 1.0) / float(n_floor), min=1.0)
    return 1.0 + float(alpha) * torch.log(ratio)


def inkling_l2_clip(
    x: torch.Tensor,
    threshold: float,
    *,
    scale: torch.Tensor | None = None,
    tau: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """L2 norm clipping ``y * min(1, threshold / (|y|_2 + eps))`` after optional per-head scale."""
    vals = x.to(torch.float64)
    if scale is not None:
        s = scale.to(torch.float64)
        if s.ndim == 1 and vals.ndim >= 2 and s.shape[0] == vals.shape[-2]:
            # Per-head scale [H] applied along head axis (dim=-2) of [..., H, D]
            s = s.reshape(*([1] * (vals.ndim - 2)), s.shape[0], 1)
        elif s.ndim == 1 and s.shape[0] == vals.shape[-1]:
            s = s.reshape(*([1] * (vals.ndim - 1)), s.shape[0])
        else:
            while s.ndim < vals.ndim:
                s = s.unsqueeze(-1)
        vals = vals * s
    norm = torch.sqrt(vals.square().sum(dim=-1, keepdim=True))
    y = vals * torch.clamp(float(threshold) / (norm + eps), max=1.0)
    if tau is not None:
        t = tau.to(torch.float64).reshape(-1, *([1] * (vals.ndim - 1)))
        y = y * t
    return y.to(dtype=x.dtype)


def inkling_attn_res_mix(
    sources: Sequence[torch.Tensor],
    queries: torch.Tensor,
    *,
    addend: torch.Tensor | None = None,
    norms: Sequence[torch.Tensor] | None = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, ...]:
    """Attention-residual mixing over ``sources`` with prescaled FP64 queries ``q * H^-0.5``.

    ``queries`` has shape ``[streams, H]`` (raw checkpoint queries, scaled here by ``H^-0.5``).
    When ``norms`` is supplied, applies weighted RMSNorm to each mixed stream.
    """
    vals = [s.to(torch.float64) for s in sources]
    if addend is not None:
        vals[-1] = vals[-1] + addend.to(torch.float64)
    hidden = vals[0].shape[-1]
    inv = [torch.rsqrt(v.square().mean(dim=-1) + eps) for v in vals]  # [T]
    q_scaled = queries.to(torch.float64).reshape(-1, hidden) * (hidden ** -0.5)
    outputs: list[torch.Tensor] = []
    for s_idx in range(q_scaled.shape[0]):
        q_row = q_scaled[s_idx]
        scores = torch.stack([(v @ q_row) * inv_v for v, inv_v in zip(vals, inv, strict=True)], dim=0)
        probs = torch.softmax(scores, dim=0)  # [num_sources, T]
        mixed = torch.zeros_like(vals[0])
        for src_i, v in enumerate(vals):
            mixed = mixed + v * (probs[src_i] * inv[src_i]).unsqueeze(-1)
        if norms is not None:
            mixed = inkling_rms_norm(mixed, norms[s_idx], eps=eps)
        outputs.append(mixed.to(dtype=sources[0].dtype))
    return tuple(outputs)


def inkling_static_sconv(
    x: torch.Tensor,
    weight: torch.Tensor,
    history_in: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Static causal depthwise short conv: ``(sum_j w[c, j] * x[t - W + 1 + j, c] + x[t, c]) / sqrt(W + 1)``.

    ``x`` is ``[T, C]``, ``weight`` is ``[C, 1, W]`` or ``[C, W]``, ``history_in`` is ``[W - 1, C]``
    (oldest first). Returns ``(output [T, C], history_out [W - 1, C])``.
    """
    t_len, channels = x.shape
    taps = weight.reshape(channels, -1).to(torch.float64)  # [C, W]
    width = taps.shape[1]
    hist_len = width - 1
    x64 = x.to(torch.float64)
    if history_in is None:
        hist = torch.zeros((hist_len, channels), dtype=torch.float64, device=x.device)
    else:
        hist = history_in.to(device=x.device, dtype=torch.float64)
    padded = torch.cat((hist, x64), dim=0)  # [hist_len + T, C]
    total = torch.zeros_like(x64)
    for j in range(width):
        lag = width - 1 - j
        start = hist_len - lag
        total = total + padded[start : start + t_len] * taps[:, j].unsqueeze(0)
    out = (total + x64) * ((width + 1) ** -0.5)
    new_hist = padded[-hist_len:].clone() if hist_len > 0 else hist
    return out.to(dtype=x.dtype), new_hist.to(dtype=x.dtype)


def inkling_dynamic_sconv(
    x: torch.Tensor,
    static_weight: torch.Tensor,
    dynamic_lags: torch.Tensor,
    history_in: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Global-layer dynamic causal short conv:
    ``(sum_lag (static[lag, c] + dyn[t, head, lag]) * x[t - lag, c] + x[t, c]) / sqrt(2W + 1)``.

    ``static_weight`` is ``[W, C]`` (lag 0 first), ``dynamic_lags`` is ``[T, kv_heads, W]``.
    """
    t_len, channels = x.shape
    w64 = static_weight.to(torch.float64)
    width = w64.shape[0]
    hist_len = width - 1
    kv_heads = dynamic_lags.shape[1]
    dyn_exp = dynamic_lags.to(torch.float64).repeat_interleave(channels // kv_heads, dim=1)  # [T, C, W]
    x64 = x.to(torch.float64)
    if history_in is None:
        hist = torch.zeros((hist_len, channels), dtype=torch.float64, device=x.device)
    else:
        hist = history_in.to(device=x.device, dtype=torch.float64)
    padded = torch.cat((hist, x64), dim=0)
    total = torch.zeros_like(x64)
    for lag in range(width):
        start = hist_len - lag
        coeff = w64[lag].unsqueeze(0) + dyn_exp[:, :, lag]
        total = total + padded[start : start + t_len] * coeff
    out = (total + x64) * ((2 * width + 1) ** -0.5)
    new_hist = padded[-hist_len:].clone() if hist_len > 0 else hist
    return out.to(dtype=x.dtype), new_hist.to(dtype=x.dtype)


def inkling_situ_activation(
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    gate_softcap: float = 4.0,
    up_softcap: float = 25.0,
) -> torch.Tensor:
    """Exact SiTU activation: ``(gate_cap * tanh(g / gate_cap) * sigmoid(g)) * (up_cap * tanh(u / up_cap))``."""
    g = gate.to(torch.float64)
    u = up.to(torch.float64)
    sig_g = torch.sigmoid(g)
    g_capped = float(gate_softcap) * torch.tanh(g / float(gate_softcap))
    u_capped = float(up_softcap) * torch.tanh(u / float(up_softcap))
    return ((g_capped * sig_g) * u_capped).to(dtype=gate.dtype)


def inkling_router_topk(
    hidden: torch.Tensor,
    gate_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    *,
    top_k: int = 8,
    route_scale: float = 8.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Inkling-2-Mini sigmoid + correction-bias top-k router with ``route_scale``."""
    logits = F.linear(hidden.to(torch.float64), gate_weight.to(torch.float64))
    scores = torch.sigmoid(logits)
    biased = scores + gate_bias.to(torch.float64).unsqueeze(0)
    t_len, num_experts = scores.shape
    b_np = biased.detach().cpu().numpy()
    s_np = scores.detach().cpu().numpy()
    ids_out = np.empty((t_len, top_k), dtype=np.int64)
    w_out = np.empty((t_len, top_k), dtype=np.float64)
    for row in range(t_len):
        order = np.lexsort((np.arange(num_experts, dtype=np.int64), -b_np[row]))
        sel = order[:top_k]
        ids_out[row] = sel
        sel_s = s_np[row, sel]
        denom = float(np.sum(sel_s))
        normed = (sel_s / denom) if denom > 0.0 else np.full((top_k,), 1.0 / top_k)
        w_out[row] = normed * float(route_scale)
    return (
        torch.from_numpy(ids_out).to(device=hidden.device, dtype=torch.long),
        torch.from_numpy(w_out).to(device=hidden.device, dtype=hidden.dtype),
    )


def apply_logit_softcap_and_valid_vocab(
    logits: torch.Tensor,
    *,
    softcap: float = 30.0,
    valid_vocab_size: int | None = None,
) -> torch.Tensor:
    """Apply ``softcap * tanh(x / softcap)`` preserving ``-inf`` and masking ``id >= valid_vocab_size``."""
    x = logits.to(torch.float64)
    finite = torch.isfinite(x)
    capped = torch.where(finite, float(softcap) * torch.tanh(torch.where(finite, x, 0.0) / float(softcap)), x)
    if valid_vocab_size is not None and valid_vocab_size < capped.shape[-1]:
        cols = torch.arange(capped.shape[-1], device=logits.device)
        capped = torch.where(cols < valid_vocab_size, capped, torch.tensor(float("-inf"), dtype=torch.float64, device=logits.device))
    return capped.to(dtype=logits.dtype)


# ---------------------------------------------------------------------------
# Weight containers for Inkling-2-Mini target, MTP/DSpark, and DFlash2
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Inkling2ControllerGateWeights:
    """Rank-64 cross-pass message gate for one stream (``attn``, ``k``, ``v``, or ``mlp``)."""

    down_weight: torch.Tensor    # [R, 2*H]
    forget_weight: torch.Tensor  # [H, R]
    gain_weight: torch.Tensor    # [H, R]


@dataclass(frozen=True)
class Inkling2LayerControllers:
    attn: Inkling2ControllerGateWeights
    k: Inkling2ControllerGateWeights
    v: Inkling2ControllerGateWeights
    mlp: Inkling2ControllerGateWeights


@dataclass(frozen=True)
class Inkling2LayerWeights:
    """All weights for one physical layer of ``Inkling-2-Mini``."""

    is_local: bool
    # Input norms (1 for local: attn_norm; 3 for global: q_input_norm, k_input_norm, v_input_norm)
    input_norms: tuple[torch.Tensor, ...]
    mlp_norm: torch.Tensor  # [H]
    attn_res_query: torch.Tensor | None  # None on layer 0, else [1 or 3, H]
    mlp_res_query: torch.Tensor          # [1, H]
    # Attention projections
    wq_du: torch.Tensor            # [Hq * D, H]
    gate_attn: torch.Tensor        # [Hq * D, H]
    wk_dv: torch.Tensor            # [Hkv * D, H]
    wv_dv: torch.Tensor            # [Hkv * D, H]
    wo_ud: torch.Tensor            # [H, Hq * D]
    wr_du: torch.Tensor            # [Hq * d_rel, H]
    attn_sink_proj: torch.Tensor   # [Hq, H]
    q_l2_clip_scale: torch.Tensor  # [Hq]
    rel_l2_clip_scale: torch.Tensor  # [Hq]
    rel_logits_proj: torch.Tensor  # [d_rel, rel_extent]
    # K/V sconv (static [kv_dim, W] on local; static_w [W, kv_dim] + weight_proj [Hkv*W, H] on global)
    k_sconv_static: torch.Tensor
    v_sconv_static: torch.Tensor
    k_sconv_dyn_proj: torch.Tensor | None
    v_sconv_dyn_proj: torch.Tensor | None
    # Output sconv ([H, W])
    attn_sconv: torch.Tensor
    mlp_sconv: torch.Tensor
    # SiTU MoE
    router_weight: torch.Tensor  # [E, H]
    router_bias: torch.Tensor    # [E]
    w13_gate: torch.Tensor       # [E, I, H]
    w13_up: torch.Tensor         # [E, I, H]
    w2_down: torch.Tensor        # [E, H, I]
    # Middle-cycle controllers (only for core_start <= layer < core_end)
    controllers: Inkling2LayerControllers | None = None


@dataclass(frozen=True)
class Inkling2MiniWeights:
    embed_weight: torch.Tensor     # [V, H]
    embed_norm: torch.Tensor       # [H]
    final_norm: torch.Tensor       # [H]
    unembed_weight: torch.Tensor   # [V, H]
    output_query: torch.Tensor     # [H]
    cross_pass_queries: torch.Tensor     # [2 * core_layers, H] (attn, mlp)
    cross_pass_kv_queries: torch.Tensor  # [2 * core_layers, H] (k, v)
    layers: tuple[Inkling2LayerWeights, ...]


def _apply_cross_pass_gate(
    hidden: torch.Tensor,
    n0: torch.Tensor,
    n1: torch.Tensor,
    p1: torch.Tensor,
    gate: Inkling2ControllerGateWeights,
    norm_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Exact cross-pass message controller: ``(1 - tanh(f)) * h + tanh(g) * msg -> RMSNorm``."""
    h64 = hidden.to(torch.float64)
    p = p1.to(torch.float64).unsqueeze(-1)  # [T, 1]
    msg = (1.0 - p) * n0.to(torch.float64) + p * n1.to(torch.float64)
    nh = inkling_rms_norm(h64, None, eps=eps)
    nm = inkling_rms_norm(msg, None, eps=eps)
    cat = torch.cat((nh, nm), dim=-1)  # [T, 2H]
    z = F.linear(cat, gate.down_weight.to(torch.float64))  # [T, R]
    f = torch.tanh(F.linear(z, gate.forget_weight.to(torch.float64)))
    g = torch.tanh(F.linear(z, gate.gain_weight.to(torch.float64)))
    mixed = (1.0 - f) * h64 + g * msg
    return inkling_rms_norm(mixed, norm_weight, eps=eps).to(dtype=hidden.dtype)


class Inkling2MiniReference:
    """Canonical FP64 PyTorch reference for ``thinkingmachines/Inkling-2-Mini``."""

    def __init__(self, config: Inkling2MiniConfig, weights: Inkling2MiniWeights) -> None:
        if len(weights.layers) != config.num_hidden_layers:
            raise ValueError(
                f"Expected {config.num_hidden_layers} physical layers, got {len(weights.layers)}"
            )
        self.config = config
        self.weights = weights
        self.dtype = weights.embed_weight.dtype
        self.device = weights.embed_weight.device

    def forward(
        self,
        token_ids: torch.Tensor,
        positions: torch.Tensor,
        *,
        tap_layer_ids: Sequence[int] | None = None,
        kv_cache_in: Mapping[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
        sconv_histories_in: Mapping[int, dict[str, torch.Tensor]] | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        dict[int, torch.Tensor],
        dict[int, tuple[torch.Tensor, torch.Tensor]],
        dict[int, dict[str, torch.Tensor]],
    ]:
        """Run all 48 logical visits (entry + 3x middle cycle + exit).

        Returns ``(logits [T, V], final_hidden [T, H], taps {visit_id: [T, H]}, kv_out, sconv_out)``.
        """
        cfg = self.config
        w = self.weights
        t_len = token_ids.shape[0]
        h_dim = cfg.hidden_size
        hq = cfg.num_attention_heads
        hkv = cfg.num_key_value_heads
        hd = cfg.head_dim
        gqa = cfg.gqa_group_size
        sm_scale = 1.0 / math.sqrt(float(hd))

        tap_set = set(tap_layer_ids or ())
        taps: dict[int, torch.Tensor] = {}
        kv_out: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        sconv_out: dict[int, dict[str, torch.Tensor]] = {}

        # Embedding + mandatory embed_norm
        hidden = F.embedding(token_ids.long(), w.embed_weight)
        hidden = inkling_rms_norm(hidden, w.embed_norm, eps=cfg.rms_norm_eps)
        hidden = torch.where((positions >= 0).unsqueeze(-1), hidden, torch.zeros_like(hidden))

        blocks: tuple[torch.Tensor, ...] = ()
        partial = hidden
        prelude: tuple[tuple[torch.Tensor, ...], torch.Tensor] | None = None
        cross_pass: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

        lc = cfg.loop_config
        # Build [4 * core_layers, H] cross-pass query bank matching mini_weights.py
        core_q_rows: list[torch.Tensor] = []
        for offset in range(lc.core_physical_layers):
            q_pair = w.cross_pass_queries[2 * offset : 2 * offset + 2]
            kv_pair = w.cross_pass_kv_queries[2 * offset : 2 * offset + 2]
            core_q_rows.extend([q_pair[0], kv_pair[0], kv_pair[1], q_pair[1]])
        cross_q_all = (
            torch.stack(core_q_rows, dim=0).to(torch.float64) * (h_dim ** -0.5)
            if core_q_rows
            else torch.zeros((0, h_dim), dtype=torch.float64, device=self.device)
        )

        for visit, (phys_idx, pass_idx) in enumerate(cfg.visits):
            if phys_idx == lc.core_start:
                if pass_idx == 0:
                    prelude = (blocks, partial)
                else:
                    assert prelude is not None
                    prev_blocks = blocks[len(prelude[0]) + 1 :]
                    s_list = (*prev_blocks, partial)
                    assert len(s_list) >= 2
                    s0, s1 = s_list[-2], s_list[-1]
                    n0 = inkling_rms_norm(s0, None, eps=cfg.rms_norm_eps)
                    n1 = inkling_rms_norm(s1, None, eps=cfg.rms_norm_eps)
                    diff = n1.to(torch.float64) - n0.to(torch.float64)
                    probs = torch.sigmoid(diff @ cross_q_all.transpose(0, 1))  # [T, 4*core]
                    cross_pass = (n0, n1, probs)
                    blocks, partial = prelude

            if visit in tap_set:
                taps[visit] = partial.clone()

            lw = w.layers[phys_idx]
            prev_hist = (sconv_histories_in or {}).get(visit, {})

            # 1. Input streams via attn_res (+ cross-pass controllers on pass_idx > 0)
            if pass_idx == 0:
                if lw.attn_res_query is None:
                    streams = tuple(
                        inkling_rms_norm(partial, n, eps=cfg.rms_norm_eps) for n in lw.input_norms
                    )
                else:
                    streams = inkling_attn_res_mix(
                        (*blocks, partial),
                        lw.attn_res_query,
                        norms=lw.input_norms,
                        eps=cfg.rms_norm_eps,
                    )
            else:
                assert cross_pass is not None and lw.controllers is not None
                n0, n1, probs = cross_pass
                base_s = 4 * (phys_idx - lc.core_start)
                assert lw.attn_res_query is not None
                dests = inkling_attn_res_mix(
                    (*blocks, partial),
                    lw.attn_res_query,
                    norms=None,
                    eps=cfg.rms_norm_eps,
                )
                in_norms_3 = lw.input_norms if len(lw.input_norms) == 3 else lw.input_norms * 3
                dests_3 = dests if len(dests) == 3 else dests * 3
                gates_3 = (lw.controllers.attn, lw.controllers.k, lw.controllers.v)
                streams = tuple(
                    _apply_cross_pass_gate(
                        dests_3[i], n0, n1, probs[:, base_s + i], gates_3[i], in_norms_3[i], cfg.rms_norm_eps
                    )
                    for i in range(3)
                )

            q_in = streams[0]
            k_in = streams[1] if len(streams) == 3 else streams[0]
            v_in = streams[2] if len(streams) == 3 else streams[0]

            # 2. Attention projections + K/V sconv + L2 clip + gainless value norm
            q_raw = F.linear(q_in, lw.wq_du)
            gate_raw = F.linear(q_in, lw.gate_attn)
            rel_raw = F.linear(q_in, lw.wr_du)
            sink_raw = F.linear(q_in, lw.attn_sink_proj).to(torch.float64)  # [T, Hq]
            k_raw = F.linear(k_in, lw.wk_dv)
            v_raw = F.linear(v_in, lw.wv_dv)

            if lw.is_local:
                k_conv, k_hist_new = inkling_static_sconv(k_raw, lw.k_sconv_static, prev_hist.get("k"))
                v_conv, v_hist_new = inkling_static_sconv(v_raw, lw.v_sconv_static, prev_hist.get("v"))
                tau = None
            else:
                assert lw.k_sconv_dyn_proj is not None and lw.v_sconv_dyn_proj is not None
                k_dyn = F.linear(k_in, lw.k_sconv_dyn_proj).reshape(t_len, hkv, cfg.sconv_kernel_size)
                v_dyn = F.linear(v_in, lw.v_sconv_dyn_proj).reshape(t_len, hkv, cfg.sconv_kernel_size)
                k_conv, k_hist_new = inkling_dynamic_sconv(k_raw, lw.k_sconv_static, k_dyn, prev_hist.get("k"))
                v_conv, v_hist_new = inkling_dynamic_sconv(v_raw, lw.v_sconv_static, v_dyn, prev_hist.get("v"))
                tau = inkling_log_scaling(positions, cfg.log_scaling_n_floor, cfg.log_scaling_alpha)

            q_h = inkling_l2_clip(
                q_raw.reshape(t_len, hq, hd),
                cfg.qk_l2_clip_threshold,
                scale=lw.q_l2_clip_scale,
                tau=tau,
                eps=cfg.rms_norm_eps,
            )
            k_h = inkling_l2_clip(
                k_conv.reshape(t_len, hkv, hd),
                cfg.qk_l2_clip_threshold,
                eps=cfg.rms_norm_eps,
            )
            # Mandatory gainless value RMSNorm (use_value_norm_no_gamma = True)
            v_h = inkling_rms_norm(v_conv.reshape(t_len, hkv, hd), None, eps=cfg.rms_norm_eps)
            rel_h = inkling_l2_clip(
                rel_raw.reshape(t_len, hq, cfg.d_rel),
                cfg.rel_l2_clip_threshold,
                scale=lw.rel_l2_clip_scale,
                tau=tau,
                eps=cfg.rms_norm_eps,
            )

            # Append to per-visit KV cache
            if kv_cache_in is not None and visit in kv_cache_in:
                k_prev, v_prev = kv_cache_in[visit]
                k_full = torch.cat((k_prev, k_h), dim=0)
                v_full = torch.cat((v_prev, v_h), dim=0)
            else:
                k_full, v_full = k_h, v_h
            kv_out[visit] = (k_full, v_full)

            # Relative bias [T, Hq, rel_extent]
            rel_bias = torch.einsum(
                "thr,re->the",
                rel_h.to(torch.float64),
                lw.rel_logits_proj.to(torch.float64),
            )
            s_len = k_full.shape[0]
            k_exp = k_full.repeat_interleave(gqa, dim=1).to(torch.float64)  # [S, Hq, D]
            v_exp = v_full.repeat_interleave(gqa, dim=1).to(torch.float64)

            attended_rows: list[torch.Tensor] = []
            for t in range(t_len):
                q_pos = int(positions[t].item())
                if q_pos < 0:
                    attended_rows.append(torch.zeros((hq * hd,), dtype=self.dtype, device=self.device))
                    continue
                first_k = max(0, q_pos - cfg.sliding_window_size + 1) if lw.is_local else 0
                end_k = min(q_pos + 1, s_len)
                k_sl = k_exp[first_k:end_k]  # [L_k, Hq, D]
                v_sl = v_exp[first_k:end_k]
                logits_t = torch.einsum("hd,khd->hk", q_h[t].to(torch.float64), k_sl) * sm_scale
                # Relative distance bias: dist = q_pos - k_pos (clamped to rel_extent - 1)
                k_positions = torch.arange(first_k, end_k, device=self.device, dtype=torch.long)
                dists = (q_pos - k_positions).clamp(0, cfg.rel_extent - 1)
                logits_t = logits_t + rel_bias[t][:, dists]
                # Attention sink (extra virtual key with zero value)
                logits_with_sink = torch.cat((logits_t, sink_raw[t].unsqueeze(-1)), dim=-1)
                probs_t = torch.softmax(logits_with_sink, dim=-1)[:, :-1]
                out_t = torch.einsum("hk,khd->hd", probs_t, v_sl).reshape(hq * hd).to(self.dtype)
                attended_rows.append(out_t)

            attended = torch.stack(attended_rows, dim=0)
            gated = (attended.to(torch.float64) * torch.sigmoid(gate_raw.to(torch.float64))).to(self.dtype)
            attn_raw = F.linear(gated, lw.wo_ud)
            attn_out, attn_hist_new = inkling_static_sconv(attn_raw, lw.attn_sconv, prev_hist.get("attn"))

            # 3. MLP input via attn_res (+ cross-pass mlp controller on pass_idx > 0)
            at_block_boundary = (phys_idx % cfg.n_layers_per_attn_res_block) == 0
            mlp_sources = (*blocks, partial, attn_out) if at_block_boundary else (*blocks, partial)
            mlp_addend = None if at_block_boundary else attn_out
            if pass_idx == 0:
                mlp_in = inkling_attn_res_mix(
                    mlp_sources,
                    lw.mlp_res_query,
                    addend=mlp_addend,
                    norms=(lw.mlp_norm,),
                    eps=cfg.rms_norm_eps,
                )[0]
            else:
                assert cross_pass is not None and lw.controllers is not None
                n0, n1, probs = cross_pass
                base_s = 4 * (phys_idx - lc.core_start)
                mlp_dest = inkling_attn_res_mix(
                    mlp_sources,
                    lw.mlp_res_query,
                    addend=mlp_addend,
                    norms=None,
                    eps=cfg.rms_norm_eps,
                )[0]
                mlp_in = _apply_cross_pass_gate(
                    mlp_dest, n0, n1, probs[:, base_s + 3], lw.controllers.mlp, lw.mlp_norm, cfg.rms_norm_eps
                )

            # 4. SiTU MoE (gate.bias + route_scale + gate_softcap=4.0 + up_softcap=25.0)
            e_ids, e_weights = inkling_router_topk(
                mlp_in,
                lw.router_weight,
                lw.router_bias,
                top_k=cfg.num_experts_per_tok,
                route_scale=cfg.route_scale,
            )
            moe_acc = torch.zeros((t_len, h_dim), dtype=torch.float64, device=self.device)
            for t in range(t_len):
                xt = mlp_in[t : t + 1]
                for slot in range(cfg.num_experts_per_tok):
                    eid = int(e_ids[t, slot].item())
                    wt = e_weights[t, slot].to(torch.float64)
                    g_val = F.linear(xt, lw.w13_gate[eid])
                    u_val = F.linear(xt, lw.w13_up[eid])
                    act = inkling_situ_activation(
                        g_val,
                        u_val,
                        gate_softcap=cfg.mlp_gate_softcap,
                        up_softcap=cfg.mlp_up_softcap,
                    ) * wt.to(dtype=self.dtype)
                    moe_acc[t] = moe_acc[t] + F.linear(act, lw.w2_down[eid])[0].to(torch.float64)

            mlp_raw = moe_acc.to(self.dtype)
            mlp_out, mlp_hist_new = inkling_static_sconv(mlp_raw, lw.mlp_sconv, prev_hist.get("mlp"))

            sconv_out[visit] = {
                "k": k_hist_new,
                "v": v_hist_new,
                "attn": attn_hist_new,
                "mlp": mlp_hist_new,
            }

            if at_block_boundary:
                blocks = (*blocks, partial)
                partial = (attn_out.to(torch.float64) + mlp_out.to(torch.float64)).to(self.dtype)
            else:
                partial = (partial.to(torch.float64) + attn_out.to(torch.float64) + mlp_out.to(torch.float64)).to(self.dtype)

        # Final attention-residual output mix + final norm
        normalized = inkling_attn_res_mix(
            (*blocks, partial),
            w.output_query.unsqueeze(0),
            norms=(w.final_norm,),
            eps=cfg.rms_norm_eps,
        )[0]
        if cfg.num_logical_layers in tap_set:
            taps[cfg.num_logical_layers] = normalized.clone()

        raw_logits = F.linear(normalized.to(torch.float64), w.unembed_weight.to(torch.float64))
        logits = apply_logit_softcap_and_valid_vocab(
            raw_logits,
            softcap=cfg.final_logit_softcapping,
            valid_vocab_size=cfg.unpadded_vocab_size,
        )
        return logits.to(self.dtype), normalized, taps, kv_out, sconv_out


# ---------------------------------------------------------------------------
# Native 3-layer DSpark / MTP Draft Reference (`mtp.safetensors`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Inkling2MtpLayerWeights:
    dflare_norm: torch.Tensor
    input_layernorm: torch.Tensor
    post_attention_layernorm: torch.Tensor
    q_proj: torch.Tensor
    k_proj: torch.Tensor
    v_proj: torch.Tensor
    k_proj_ctx: torch.Tensor
    v_proj_ctx: torch.Tensor
    o_proj: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    k_norm_ctx: torch.Tensor
    gate_proj: torch.Tensor
    up_proj: torch.Tensor
    down_proj: torch.Tensor


@dataclass(frozen=True)
class Inkling2MtpWeights:
    fuse_weight: torch.Tensor      # [4, 4]
    mask_embed: torch.Tensor       # [H]
    norm: torch.Tensor             # [H]
    layers: tuple[Inkling2MtpLayerWeights, ...]
    markov_dflare_norm: torch.Tensor  # [H]
    markov_w1: torch.Tensor           # [V, rank]
    rnn_proj_weight: torch.Tensor     # [3*rank, 2*H + 2*rank]
    rnn_proj_bias: torch.Tensor       # [3*rank]
    hidden_out_weight: torch.Tensor   # [H, rank]
    hidden_out_bias: torch.Tensor     # [H]


def dspark_mix_features(
    taps_stacked: torch.Tensor,  # [T, num_taps, H]
    alpha: torch.Tensor,         # [num_taps] (softmax-normalized weights)
    norm_weight: torch.Tensor,   # [H]
    eps: float = 1e-6,
) -> torch.Tensor:
    mixed = torch.einsum("tnh,n->th", taps_stacked.to(torch.float64), alpha.to(torch.float64))
    return inkling_rms_norm(mixed, norm_weight, eps=eps).to(dtype=taps_stacked.dtype)


def dspark_markov_step(
    state: torch.Tensor,        # [rank]
    prev_token: int,
    draft_hidden: torch.Tensor, # [H]
    rnn_context: torch.Tensor,  # [H]
    base_logits: torch.Tensor,  # [V]
    weights: Inkling2MtpWeights,
    unembed_weight: torch.Tensor,
    *,
    softcap: float = 30.0,
    valid_vocab_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact DSpark ``rnn_hidden`` Markov step with logit softcap.

    Matches Hyperflare ``dspark_weights.py`` / ``recurrent_proposal.py`` exact
    ``markov_head.rnn_proj.weight`` column layout:
    ``[rnn_state (R), markov_w1[prev_token] (R), draft_hidden (H), rnn_context (H)]``.
    """
    prev_emb = weights.markov_w1[int(prev_token)].to(torch.float64)  # [rank]
    inp = torch.cat(
        (
            state.to(torch.float64),
            prev_emb,
            draft_hidden.to(torch.float64),
            rnn_context.to(torch.float64),
        ),
        dim=-1,
    )
    raw = F.linear(inp, weights.rnn_proj_weight.to(torch.float64), weights.rnn_proj_bias.to(torch.float64))
    gate_raw, cand_raw, out_raw = raw.chunk(3, dim=-1)
    gate = torch.sigmoid(gate_raw)
    cand = torch.tanh(cand_raw)
    next_state = gate * state.to(torch.float64) + (1.0 - gate) * cand
    latent = torch.tanh(out_raw)
    delta_h = F.linear(latent, weights.hidden_out_weight.to(torch.float64), weights.hidden_out_bias.to(torch.float64))
    corr_logits = F.linear(delta_h, unembed_weight.to(torch.float64))
    combined = base_logits.to(torch.float64) + corr_logits
    capped = apply_logit_softcap_and_valid_vocab(
        combined, softcap=softcap, valid_vocab_size=valid_vocab_size
    )
    return next_state.to(dtype=state.dtype), capped.to(dtype=base_logits.dtype)


class Inkling2MtpReference:
    """Canonical FP64 reference for Inkling-2-Mini's bundled 3-layer DSpark MTP head."""

    def __init__(
        self,
        config: Inkling2MtpConfig,
        weights: Inkling2MtpWeights,
        *,
        target_embed: torch.Tensor,
        target_embed_norm: torch.Tensor,
        target_unembed: torch.Tensor,
        softcap: float = 30.0,
        valid_vocab_size: int | None = None,
        max_rope_len: int = 512,
    ) -> None:
        self.config = config
        self.weights = weights
        self.target_embed = target_embed
        self.target_embed_norm = target_embed_norm
        self.target_unembed = target_unembed
        self.softcap = float(softcap)
        self.valid_vocab_size = valid_vocab_size
        self.dtype = target_embed.dtype
        self.device = target_embed.device
        self.cos, self.sin = precompute_rope_cos_sin(
            config.head_dim,
            max_rope_len,
            rope_theta=config.rope_theta,
            dtype=self.dtype,
            device=self.device,
        )

    def propose_block(
        self,
        anchor_token_id: int,
        anchor_pos: int,
        context_taps: torch.Tensor,  # [C_ctx, num_taps, H]
        context_positions: torch.Tensor,  # [C_ctx]
    ) -> tuple[list[int], torch.Tensor]:
        """Propose ``block_size - 1`` (7) draft tokens sequentially via DSpark + Markov RNN head."""
        cfg = self.config
        w = self.weights
        blk = cfg.block_size
        hq = cfg.num_attention_heads
        hkv = cfg.num_key_value_heads
        hd = cfg.head_dim
        gqa = hq // hkv
        sm_scale = 1.0 / math.sqrt(float(hd))

        # Slot 0 uses embed_norm(embed(anchor_token_id)); slots 1..blk-1 use mask_embed
        anchor_emb = inkling_rms_norm(
            F.embedding(torch.tensor([anchor_token_id], dtype=torch.long, device=self.device), self.target_embed),
            self.target_embed_norm,
            eps=cfg.rms_norm_eps,
        )  # [1, H]
        masks = w.mask_embed.unsqueeze(0).expand(blk - 1, -1)
        hidden = torch.cat((anchor_emb, masks), dim=0)  # [blk, H]
        blk_positions = torch.arange(anchor_pos, anchor_pos + blk, dtype=torch.long, device=self.device)

        # Hyperflare dspark_weights.py: alpha = fuse.float().softmax(-1).bfloat16()
        alpha = torch.softmax(w.fuse_weight.to(torch.float32), dim=-1).to(torch.bfloat16).to(self.dtype)

        for l_idx, lw in enumerate(w.layers):
            if l_idx in cfg.local_layer_ids and context_taps.shape[0] > cfg.sliding_window_size:
                layer_taps = context_taps[-cfg.sliding_window_size :]
                layer_pos = context_positions[-cfg.sliding_window_size :]
            else:
                layer_taps = context_taps
                layer_pos = context_positions
            ctx_feat = dspark_mix_features(layer_taps, alpha[l_idx], lw.dflare_norm, eps=cfg.rms_norm_eps)
            k_ctx = F.linear(ctx_feat, lw.k_proj_ctx).reshape(-1, hkv, hd)
            v_ctx = F.linear(ctx_feat, lw.v_proj_ctx).reshape(-1, hkv, hd)
            k_ctx = apply_rope(inkling_rms_norm(k_ctx, lw.k_norm_ctx, eps=cfg.rms_norm_eps), self.cos, self.sin, layer_pos)

            h_norm = inkling_rms_norm(hidden, lw.input_layernorm, eps=cfg.rms_norm_eps)
            q = apply_rope(
                inkling_rms_norm(F.linear(h_norm, lw.q_proj).reshape(blk, hq, hd), lw.q_norm, eps=cfg.rms_norm_eps),
                self.cos,
                self.sin,
                blk_positions,
            )
            k_blk = apply_rope(
                inkling_rms_norm(F.linear(h_norm, lw.k_proj).reshape(blk, hkv, hd), lw.k_norm, eps=cfg.rms_norm_eps),
                self.cos,
                self.sin,
                blk_positions,
            )
            v_blk = F.linear(h_norm, lw.v_proj).reshape(blk, hkv, hd)

            k_all = torch.cat((k_ctx, k_blk), dim=0).repeat_interleave(gqa, dim=1).to(torch.float64)
            v_all = torch.cat((v_ctx, v_blk), dim=0).repeat_interleave(gqa, dim=1).to(torch.float64)
            # Non-causal block attention over [context, block]
            scores = torch.einsum("thd,khd->thk", q.to(torch.float64), k_all) * sm_scale
            probs = torch.softmax(scores, dim=-1)
            attn = torch.einsum("thk,khd->thd", probs, v_all).reshape(blk, hq * hd).to(self.dtype)
            hidden = (hidden.to(torch.float64) + F.linear(attn, lw.o_proj).to(torch.float64)).to(self.dtype)

            h_post = inkling_rms_norm(hidden, lw.post_attention_layernorm, eps=cfg.rms_norm_eps)
            mlp_act = F.silu(F.linear(h_post, lw.gate_proj).to(torch.float64)) * F.linear(h_post, lw.up_proj).to(torch.float64)
            hidden = (hidden.to(torch.float64) + F.linear(mlp_act.to(self.dtype), lw.down_proj).to(torch.float64)).to(self.dtype)

        draft_h = inkling_rms_norm(hidden, w.norm, eps=cfg.rms_norm_eps)  # [blk, H]
        base_logits = F.linear(draft_h.to(torch.float64), self.target_unembed.to(torch.float64))

        # Recurrent Markov head predicts tokens for slots 1..blk-1 conditioned on prior sampled token
        rnn_ctx = dspark_mix_features(
            context_taps[-1:], alpha[-1], w.markov_dflare_norm, eps=cfg.rms_norm_eps
        )[0]
        rnn_state = torch.zeros((cfg.markov_rank,), dtype=self.dtype, device=self.device)
        prev_tok = int(anchor_token_id)
        proposed: list[int] = []
        step_logits: list[torch.Tensor] = []
        for s in range(1, blk):
            rnn_state, s_logits = dspark_markov_step(
                rnn_state,
                prev_tok,
                draft_h[s],
                rnn_ctx,
                base_logits[s].to(self.dtype),
                w,
                self.target_unembed,
                softcap=self.softcap,
                valid_vocab_size=self.valid_vocab_size,
            )
            prev_tok = int(torch.argmax(s_logits).item())
            proposed.append(prev_tok)
            step_logits.append(s_logits)

        return proposed, torch.stack(step_logits, dim=0)


# ---------------------------------------------------------------------------
# IncoAI 5-layer DFlash2 Draft Reference (`embed_norm=ON`, `after_correction` `-inf` safe)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DFlash2GroupedConvWeights:
    base_kernel: torch.Tensor        # [2, K_conv, H]
    kernel_projection: torch.Tensor  # [2 * K_conv * (H // group_size), H]


@dataclass(frozen=True)
class DFlash2LayerWeights:
    input_layernorm: torch.Tensor
    post_attention_layernorm: torch.Tensor
    attention_conv: DFlash2GroupedConvWeights
    mlp_conv: DFlash2GroupedConvWeights
    q_proj: torch.Tensor
    k_proj: torch.Tensor
    v_proj: torch.Tensor
    o_proj: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    gate_proj: torch.Tensor
    up_proj: torch.Tensor
    down_proj: torch.Tensor


@dataclass(frozen=True)
class DFlash2Weights:
    fc_weight: torch.Tensor            # [H, num_taps * H]
    hidden_norm: torch.Tensor          # [H]
    norm: torch.Tensor                 # [H]
    layers: tuple[DFlash2LayerWeights, ...]
    selector_hidden_proj: torch.Tensor  # [selector_rank, H]
    predecessor_codebook: torch.Tensor  # [V, selector_rank]
    successor_codebook: torch.Tensor    # [V, selector_rank]


def dflash2_grouped_conv(
    x: torch.Tensor,  # [blk, H]
    weights: DFlash2GroupedConvWeights,
    *,
    side: int,
    coeffs: torch.Tensor | None = None,
    group_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact block-local DFlash2 grouped dynamic convolution (side 0 = before, side 1 = after)."""
    blk, h = x.shape
    taps = weights.base_kernel.shape[1]
    groups = h // group_size
    if coeffs is None:
        coeffs = F.linear(x.to(torch.float64), weights.kernel_projection.to(torch.float64))  # [blk, 2*taps*groups]
    c64 = coeffs.to(torch.float64).reshape(blk, 2, taps, groups)
    b64 = weights.base_kernel.to(torch.float64)  # [2, taps, H]
    x64 = x.to(torch.float64)
    out = torch.zeros_like(x64)
    for tap in range(taps):
        delta = c64[:, side, tap, :].repeat_interleave(group_size, dim=-1)  # [blk, H]
        coeff = b64[side, tap].unsqueeze(0) + delta
        for r in range(blk):
            if r >= tap:
                out[r] = out[r] + coeff[r] * x64[r - tap]
    return out.to(dtype=x.dtype), coeffs


def dflash2_score_shortlist(
    unary_logits: torch.Tensor,          # [V] or [top_k]
    candidate_ids: torch.Tensor,         # [top_k]
    predecessor_token_id: int,
    selector_feature: torch.Tensor,      # [selector_rank]
    predecessor_codebook: torch.Tensor,  # [V, selector_rank]
    successor_codebook: torch.Tensor,    # [V, selector_rank]
    *,
    valid_vocab_size: int | None = None,
    final_logit_softcapping: float | None = 30.0,
    selector_softcap_mode: str = "after_correction",
) -> torch.Tensor:
    """Score DFlash2 top-k shortlist with predecessor-conditioned low-rank correction.

    Crucial invariants (PR #6):
    - Masked / out-of-range IDs (`id < 0` or `id >= valid_vocab_size`) receive `-inf`.
    - When `selector_softcap_mode == "after_correction"`, softcapping is applied AFTER
      adding the predecessor correction and strictly guarded by `torch.isfinite(scores)`
      so `-inf` entries are NEVER turned into `-softcap` (`-30.0`)!
    """
    vocab_limit = (
        min(int(valid_vocab_size), int(successor_codebook.shape[0]))
        if valid_vocab_size is not None
        else int(successor_codebook.shape[0])
    )
    ids = candidate_ids.long()
    valid = (ids >= 0) & (ids < vocab_limit)
    safe_ids = ids.clamp(0, successor_codebook.shape[0] - 1)

    u = unary_logits.to(torch.float64)
    if final_logit_softcapping is not None and selector_softcap_mode == "before_correction":
        fin_u = torch.isfinite(u)
        u = torch.where(
            fin_u,
            float(final_logit_softcapping) * torch.tanh(torch.where(fin_u, u, 0.0) / float(final_logit_softcapping)),
            u,
        )

    coded = predecessor_codebook[int(predecessor_token_id)].to(torch.float64) * selector_feature.to(torch.float64)
    succ = successor_codebook[safe_ids].to(torch.float64)  # [top_k, rank]
    corr = succ @ coded  # [top_k]
    scores = torch.where(valid, u + corr, torch.tensor(float("-inf"), dtype=torch.float64, device=ids.device))

    if final_logit_softcapping is not None and selector_softcap_mode == "after_correction":
        fin = torch.isfinite(scores)
        scores = torch.where(
            fin,
            float(final_logit_softcapping) * torch.tanh(torch.where(fin, scores, 0.0) / float(final_logit_softcapping)),
            scores,
        )
    return scores.to(dtype=unary_logits.dtype)


class Inkling2Dflash2Reference:
    """Canonical FP64 reference for ``incoai/Inkling-2-Mini-DFlash2`` (and Qwen4 DFlash2)."""

    def __init__(
        self,
        config: Inkling2Dflash2Config,
        weights: DFlash2Weights,
        *,
        target_embed: torch.Tensor,
        target_embed_norm: torch.Tensor | None,
        target_unembed: torch.Tensor,
        max_rope_len: int = 512,
    ) -> None:
        self.config = config
        self.weights = weights
        self.target_embed = target_embed
        self.target_embed_norm = target_embed_norm
        self.target_unembed = target_unembed
        self.dtype = target_embed.dtype
        self.device = target_embed.device
        self.cos, self.sin = precompute_rope_cos_sin(
            config.head_dim,
            max_rope_len,
            rope_theta=config.rope_theta,
            dtype=self.dtype,
            device=self.device,
        )

    def propose_block(
        self,
        anchor_token_id: int,
        anchor_pos: int,
        context_taps: torch.Tensor,       # [C_ctx, num_taps, H]
        context_positions: torch.Tensor,  # [C_ctx]
        *,
        apply_embed_norm: bool = True,
    ) -> tuple[list[int], torch.Tensor, torch.Tensor]:
        """Propose ``block_size - 1`` draft tokens via DFlash2 + shortlist candidate selector.

        ``apply_embed_norm`` defaults to ``True`` (mandatory for Inkling-2-Mini); exposed only
        so qualification tests can verify the `embed_norm=ON` vs `OFF` divergence explicitly.
        """
        cfg = self.config
        w = self.weights
        blk = cfg.block_size
        hq = cfg.num_attention_heads
        hkv = cfg.num_key_value_heads
        hd = cfg.head_dim
        gqa = hq // hkv
        sm_scale = 1.0 / math.sqrt(float(hd))

        # 1. Context feature fusion: hidden_norm(fc(concat(taps)))
        ctx_flat = context_taps.reshape(context_taps.shape[0], -1)  # [C_ctx, num_taps * H]
        ctx_proj = inkling_rms_norm(F.linear(ctx_flat, w.fc_weight), w.hidden_norm, eps=cfg.rms_norm_eps)

        # 2. Draft block token embeddings: [anchor, mask, mask, ..., mask] + target embed_norm
        block_ids = torch.tensor(
            [int(anchor_token_id)] + [int(cfg.mask_token_id)] * (blk - 1),
            dtype=torch.long,
            device=self.device,
        )
        hidden = F.embedding(block_ids, self.target_embed)
        if apply_embed_norm and self.target_embed_norm is not None:
            hidden = inkling_rms_norm(hidden, self.target_embed_norm, eps=cfg.rms_norm_eps)

        blk_positions = torch.arange(anchor_pos, anchor_pos + blk, dtype=torch.long, device=self.device)

        # 3. 5 non-causal sliding-window draft layers with grouped conv
        for lw in w.layers:
            normed = inkling_rms_norm(hidden, lw.input_layernorm, eps=cfg.rms_norm_eps)
            attn_in, attn_coeffs = dflash2_grouped_conv(
                normed, lw.attention_conv, side=0, group_size=cfg.conv_group_size
            )
            k_ctx = apply_rope(
                inkling_rms_norm(F.linear(ctx_proj, lw.k_proj).reshape(-1, hkv, hd), lw.k_norm, eps=cfg.rms_norm_eps),
                self.cos,
                self.sin,
                context_positions,
            )
            v_ctx = F.linear(ctx_proj, lw.v_proj).reshape(-1, hkv, hd)

            q = apply_rope(
                inkling_rms_norm(F.linear(attn_in, lw.q_proj).reshape(blk, hq, hd), lw.q_norm, eps=cfg.rms_norm_eps),
                self.cos,
                self.sin,
                blk_positions,
            )
            k_blk = apply_rope(
                inkling_rms_norm(F.linear(attn_in, lw.k_proj).reshape(blk, hkv, hd), lw.k_norm, eps=cfg.rms_norm_eps),
                self.cos,
                self.sin,
                blk_positions,
            )
            v_blk = F.linear(attn_in, lw.v_proj).reshape(blk, hkv, hd)

            # Sliding window cap on context
            if k_ctx.shape[0] > cfg.sliding_window:
                k_ctx = k_ctx[-cfg.sliding_window :]
                v_ctx = v_ctx[-cfg.sliding_window :]

            k_all = torch.cat((k_ctx, k_blk), dim=0).repeat_interleave(gqa, dim=1).to(torch.float64)
            v_all = torch.cat((v_ctx, v_blk), dim=0).repeat_interleave(gqa, dim=1).to(torch.float64)
            scores = torch.einsum("thd,khd->thk", q.to(torch.float64), k_all) * sm_scale
            probs = torch.softmax(scores, dim=-1)
            attn_raw = F.linear(
                torch.einsum("thk,khd->thd", probs, v_all).reshape(blk, hq * hd).to(self.dtype),
                lw.o_proj,
            )
            attn_fin, _ = dflash2_grouped_conv(
                attn_raw, lw.attention_conv, side=1, coeffs=attn_coeffs, group_size=cfg.conv_group_size
            )
            hidden = (hidden.to(torch.float64) + attn_fin.to(torch.float64)).to(self.dtype)

            post_norm = inkling_rms_norm(hidden, lw.post_attention_layernorm, eps=cfg.rms_norm_eps)
            mlp_in, mlp_coeffs = dflash2_grouped_conv(
                post_norm, lw.mlp_conv, side=0, group_size=cfg.conv_group_size
            )
            mlp_act = F.silu(F.linear(mlp_in, lw.gate_proj).to(torch.float64)) * F.linear(mlp_in, lw.up_proj).to(torch.float64)
            mlp_raw = F.linear(mlp_act.to(self.dtype), lw.down_proj)
            mlp_fin, _ = dflash2_grouped_conv(
                mlp_raw, lw.mlp_conv, side=1, coeffs=mlp_coeffs, group_size=cfg.conv_group_size
            )
            hidden = (hidden.to(torch.float64) + mlp_fin.to(torch.float64)).to(self.dtype)

        out_h = inkling_rms_norm(hidden, w.norm, eps=cfg.rms_norm_eps)  # [blk, H]
        # Target lm_head projected over valid vocabulary only (200058 < 201024)
        valid_v = min(cfg.valid_vocab_size, self.target_unembed.shape[0])
        unary_all = F.linear(out_h.to(torch.float64), self.target_unembed[:valid_v].to(torch.float64))
        top_k = min(cfg.selector_top_k, valid_v)
        unary_vals, cand_ids = torch.topk(unary_all, k=top_k, dim=-1)
        sel_feats = F.linear(out_h.to(torch.float64), w.selector_hidden_proj.to(torch.float64))

        prev_tok = int(anchor_token_id)
        proposed: list[int] = []
        scored_list: list[torch.Tensor] = []
        for s in range(1, blk):
            sc = dflash2_score_shortlist(
                unary_vals[s],
                cand_ids[s],
                prev_tok,
                sel_feats[s],
                w.predecessor_codebook,
                w.successor_codebook,
                valid_vocab_size=valid_v,
                final_logit_softcapping=cfg.final_logit_softcapping,
                selector_softcap_mode=cfg.selector_softcap_mode,
            )
            best_idx = int(torch.argmax(sc).item())
            prev_tok = int(cand_ids[s, best_idx].item())
            proposed.append(prev_tok)
            scored_list.append(sc)

        return proposed, torch.stack(scored_list, dim=0), cand_ids[1:]


# ---------------------------------------------------------------------------
# Exact 10-entry rotated ring verify (#120) reference (greedy + rejection sampling)
# ---------------------------------------------------------------------------


@dataclass
class RotatedRingVerifyState:
    """Mutable 10-entry circular verification ring buffer (``#120``)."""

    ring_entries: int = RUNG3_RING_VERIFY_ENTRIES
    head: int = 0
    total_committed: int = 0
    slots_token_id: list[int] | None = None
    slots_position: list[int] | None = None

    def __post_init__(self) -> None:
        if self.slots_token_id is None:
            self.slots_token_id = [-1] * self.ring_entries
        if self.slots_position is None:
            self.slots_position = [-1] * self.ring_entries


@dataclass(frozen=True, slots=True)
class RingVerifyStepResult:
    emitted_tokens: tuple[int, ...]
    accepted_drafts: int
    offered_drafts: int
    old_head: int
    new_head: int
    written_slots: tuple[int, ...]
    committed_slots: tuple[int, ...]


def verify_and_commit_rotated_ring(
    ring: RotatedRingVerifyState,
    *,
    draft_tokens: Sequence[int],
    target_logits: torch.Tensor,          # [K + 1, V]
    draft_probs: torch.Tensor | None = None,  # [K, V] (required when temperature > 0)
    temperature: float = 0.0,
    uniform_draws: Sequence[float] | None = None,
    bonus_uniform: float | None = None,
    valid_vocab_size: int | None = None,
) -> RingVerifyStepResult:
    """Exact 10-entry rotated ring verify (``#120``) matching greedy & stochastic rejection sampling.

    - Writes candidate tokens ``[0..K]`` into circular slots ``(head + i) % ring_entries``.
    - Greedy mode (``temperature == 0.0``): accepts draft ``d`` iff ``draft_tokens[d] == argmax(target_logits[d])``,
      then emits target argmax at first mismatch (or bonus token at ``K`` when all drafts match).
    - Rejection sampling mode (``temperature > 0.0``): accepts draft ``d`` with probability
      ``min(1, p_target(tok_d) / p_draft(tok_d))``; on first rejection samples from exact
      normalized residual distribution ``max(0, p_target - p_draft) / Z``.
    - Advances ``ring.head = (old_head + emitted_count) % ring_entries`` with zero copy!
    """
    k_drafts = len(draft_tokens)
    verify_width = k_drafts + 1
    if target_logits.shape[0] != verify_width:
        raise ValueError(
            f"target_logits rows ({target_logits.shape[0]}) != len(draft_tokens) + 1 ({verify_width})"
        )
    layout = RotatedRingVerifyLayout(
        ring_entries=ring.ring_entries,
        max_draft_tokens=max(7, k_drafts),
        verify_width=max(8, verify_width),
    )
    old_head = ring.head
    written_slots = tuple((old_head + i) % ring.ring_entries for i in range(verify_width))

    logits64 = target_logits.to(torch.float64)
    if valid_vocab_size is not None and valid_vocab_size < logits64.shape[-1]:
        cols = torch.arange(logits64.shape[-1], device=logits64.device)
        logits64 = torch.where(
            cols < valid_vocab_size,
            logits64,
            torch.tensor(float("-inf"), dtype=torch.float64, device=logits64.device),
        )

    emitted: list[int] = []
    accepted = 0

    if temperature <= 0.0:
        # Exact greedy verification
        for d in range(k_drafts):
            t_tok = int(torch.argmax(logits64[d]).item())
            if t_tok == int(draft_tokens[d]):
                emitted.append(t_tok)
                accepted += 1
            else:
                emitted.append(t_tok)
                break
        else:
            # All K drafts accepted -> emit bonus token from slot K
            emitted.append(int(torch.argmax(logits64[k_drafts]).item()))
    else:
        # Exact Leviathan et al. rejection sampling + residual draw
        if draft_probs is None:
            raise ValueError("draft_probs is required for stochastic rejection sampling (temperature > 0)")
        draws = list(uniform_draws) if uniform_draws is not None else [0.5] * k_drafts
        p_all = torch.softmax(logits64 / float(temperature), dim=-1)
        q_all = draft_probs.to(torch.float64)
        for d in range(k_drafts):
            tok_d = int(draft_tokens[d])
            p_d = float(p_all[d, tok_d].item())
            q_d = max(float(q_all[d, tok_d].item()), 1e-30)
            accept_prob = min(1.0, p_d / q_d)
            if float(draws[d]) < accept_prob:
                emitted.append(tok_d)
                accepted += 1
            else:
                residual = torch.clamp(p_all[d] - q_all[d], min=0.0)
                r_sum = float(residual.sum().item())
                dist = (residual / r_sum) if r_sum > 0.0 else p_all[d]
                u_draw = float(bonus_uniform if bonus_uniform is not None else 0.5)
                cdf = torch.cumsum(dist, dim=-1)
                idx = int(torch.searchsorted(cdf, torch.tensor(u_draw, dtype=torch.float64, device=cdf.device)).item())
                emitted.append(min(idx, dist.numel() - 1))
                break
        else:
            u_draw = float(bonus_uniform if bonus_uniform is not None else 0.5)
            cdf = torch.cumsum(p_all[k_drafts], dim=-1)
            idx = int(torch.searchsorted(cdf, torch.tensor(u_draw, dtype=torch.float64, device=cdf.device)).item())
            emitted.append(min(idx, p_all.shape[-1] - 1))

    # Zero-copy rotated ring commit: record only emitted tokens and wrap head modulo ring_entries
    assert ring.slots_token_id is not None and ring.slots_position is not None
    committed_slots: list[int] = []
    for i, tok in enumerate(emitted):
        slot = (old_head + i) % ring.ring_entries
        ring.slots_token_id[slot] = tok
        ring.slots_position[slot] = ring.total_committed + i
        committed_slots.append(slot)

    new_head = layout.advance_head(old_head, len(emitted))
    ring.head = new_head
    ring.total_committed += len(emitted)

    return RingVerifyStepResult(
        emitted_tokens=tuple(emitted),
        accepted_drafts=accepted,
        offered_drafts=k_drafts,
        old_head=old_head,
        new_head=new_head,
        written_slots=written_slots,
        committed_slots=tuple(committed_slots),
    )


# ---------------------------------------------------------------------------
# Deterministic seeded smoke builders for Inkling-2-Mini + MTP + DFlash2
# ---------------------------------------------------------------------------


def make_seeded_inkling2_smoke_config() -> Inkling2MiniConfig:
    """Compact 6-physical-layer -> 10-logical-visit looped config for fast exact M3 parity & GPU smoke.

    Entry: 0..1 (2 physical), Middle cycle: 2..3 × 3 passes (6 logical), Exit: 4..5 (2 physical)
    -> 10 logical layers! Preserves every architectural feature (loop controllers, attn_res,
    static + dynamic sconv, SiTU MoE with gate.bias, softcap=30, unpadded_vocab < vocab).
    """
    return Inkling2MiniConfig(
        num_hidden_layers=6,
        hidden_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        d_rel=16,
        rel_extent=64,
        sliding_window_size=64,
        local_layer_ids=(0, 2, 4),  # layers 1, 3, 5 are global -> 5 local + 5 global visits
        sconv_kernel_size=4,
        n_layers_per_attn_res_block=1,
        attn_res_normalize_values=True,
        n_routed_experts=8,
        num_experts_per_tok=2,
        n_shared_experts=0,
        intermediate_size=64,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
        route_scale=8.0,
        use_gate_bias=True,
        vocab_size=256,
        unpadded_vocab_size=240,
        final_logit_softcapping=30.0,
        qk_l2_clip_threshold=22.627416997969522,
        rel_l2_clip_threshold=8.0,
        use_value_norm_no_gamma=True,
        log_scaling_n_floor=8192,
        log_scaling_alpha=0.1,
        rms_norm_eps=1e-6,
        model_max_length=2048,
        eos_token_id=239,
        context_limit=1024,
        page_tokens=16,
        ring_entries=10,
        loop_config=Inkling2LoopConfig(core_start=2, core_end=4, num_passes=3, gate_rank=16, is_varloop=False),
        vision_config=None,
        mtp_config=Inkling2MtpConfig(
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            intermediate_size=256,
            local_layer_ids=(0,),
            sliding_window_size=64,
            block_size=8,
            markov_rank=32,
            markov_head_type="rnn_hidden",
            target_layer_ids=(1, 5, 8, 10),
        ),
        dflash2_config=Inkling2Dflash2Config(
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            intermediate_size=256,
            vocab_size=256,
            valid_vocab_size=240,
            num_target_layers=10,
            sliding_window=64,
            block_size=8,
            mask_token_id=238,
            conv_group_size=16,
            conv_kernel_size=2,
            selector_rank=32,
            selector_top_k=16,
            final_logit_softcapping=30.0,
            selector_softcap_mode="after_correction",
            target_layer_ids=(1, 5, 8, 10),
            embed_norm=True,
        ),
        nvfp4_expert_layers=(0, 1, 2, 3),
        mxfp8_expert_layers=(4, 5),
    )


def make_seeded_inkling2_reference(
    config: Inkling2MiniConfig | None = None,
    *,
    seed: int = 20261216,
    dtype: torch.dtype = torch.float64,
    initializer_range: float = 0.02,
) -> Inkling2MiniReference:
    """Create a deterministic seeded ``Inkling2MiniReference`` for exact FP64 & Metal 4 parity."""
    cfg = make_seeded_inkling2_smoke_config() if config is None else config
    rng = np.random.default_rng(seed)

    def _mat(shape: tuple[int, ...], scale: float = initializer_range) -> torch.Tensor:
        return torch.from_numpy(rng.normal(0.0, scale, size=shape)).to(dtype=dtype)

    def _ones(shape: tuple[int, ...]) -> torch.Tensor:
        return torch.from_numpy(1.0 + rng.normal(0.0, 0.02, size=shape)).to(dtype=dtype)

    h = cfg.hidden_size
    hq = cfg.num_attention_heads
    hkv = cfg.num_key_value_heads
    hd = cfg.head_dim
    i_dim = cfg.intermediate_size
    e_cnt = cfg.n_routed_experts
    w_conv = cfg.sconv_kernel_size
    lc = cfg.loop_config

    layers: list[Inkling2LayerWeights] = []
    for l_idx in range(cfg.num_hidden_layers):
        is_local = cfg.is_local_physical(l_idx)
        in_norms = (_ones((h,)),) if is_local else (_ones((h,)), _ones((h,)), _ones((h,)))
        attn_res_q = None if l_idx == 0 else _mat((1 if is_local else 3, h), scale=0.05)

        if is_local:
            k_sconv_st = _mat((hkv * hd, w_conv), scale=0.05)
            v_sconv_st = _mat((hkv * hd, w_conv), scale=0.05)
            k_sconv_dyn = None
            v_sconv_dyn = None
        else:
            k_sconv_st = _mat((w_conv, hkv * hd), scale=0.05)
            v_sconv_st = _mat((w_conv, hkv * hd), scale=0.05)
            k_sconv_dyn = _mat((hkv * w_conv, h), scale=0.02)
            v_sconv_dyn = _mat((hkv * w_conv, h), scale=0.02)

        ctrls = None
        if lc.core_start <= l_idx < lc.core_end:
            def _gate() -> Inkling2ControllerGateWeights:
                return Inkling2ControllerGateWeights(
                    down_weight=_mat((lc.gate_rank, 2 * h), scale=0.02),
                    forget_weight=_mat((h, lc.gate_rank), scale=0.02),
                    gain_weight=_mat((h, lc.gate_rank), scale=0.02),
                )
            ctrls = Inkling2LayerControllers(attn=_gate(), k=_gate(), v=_gate(), mlp=_gate())

        layers.append(
            Inkling2LayerWeights(
                is_local=is_local,
                input_norms=in_norms,
                mlp_norm=_ones((h,)),
                attn_res_query=attn_res_q,
                mlp_res_query=_mat((1, h), scale=0.05),
                wq_du=_mat((hq * hd, h)),
                gate_attn=_mat((hq * hd, h)),
                wk_dv=_mat((hkv * hd, h)),
                wv_dv=_mat((hkv * hd, h)),
                wo_ud=_mat((h, hq * hd)),
                wr_du=_mat((hq * cfg.d_rel, h)),
                attn_sink_proj=_mat((hq, h)),
                q_l2_clip_scale=_ones((hq,)),
                rel_l2_clip_scale=_ones((hq,)),
                rel_logits_proj=_mat((cfg.d_rel, cfg.rel_extent), scale=0.05),
                k_sconv_static=k_sconv_st,
                v_sconv_static=v_sconv_st,
                k_sconv_dyn_proj=k_sconv_dyn,
                v_sconv_dyn_proj=v_sconv_dyn,
                attn_sconv=_mat((h, w_conv), scale=0.05),
                mlp_sconv=_mat((h, w_conv), scale=0.05),
                router_weight=_mat((e_cnt, h), scale=0.05),
                router_bias=_mat((e_cnt,), scale=0.05),
                w13_gate=_mat((e_cnt, i_dim, h)),
                w13_up=_mat((e_cnt, i_dim, h)),
                w2_down=_mat((e_cnt, h, i_dim)),
                controllers=ctrls,
            )
        )

    weights = Inkling2MiniWeights(
        embed_weight=_mat((cfg.vocab_size, h), scale=0.05),
        embed_norm=_ones((h,)),
        final_norm=_ones((h,)),
        unembed_weight=_mat((cfg.vocab_size, h), scale=0.05),
        output_query=_mat((h,), scale=0.05),
        cross_pass_queries=_mat((2 * lc.core_physical_layers, h), scale=0.05),
        cross_pass_kv_queries=_mat((2 * lc.core_physical_layers, h), scale=0.05),
        layers=tuple(layers),
    )
    return Inkling2MiniReference(cfg, weights)


def make_seeded_inkling2_mtp_reference(
    target_ref: Inkling2MiniReference,
    *,
    seed: int = 20261217,
) -> Inkling2MtpReference:
    cfg = target_ref.config.mtp_config
    dtype = target_ref.dtype
    rng = np.random.default_rng(seed)

    def _mat(shape: tuple[int, ...], scale: float = 0.02) -> torch.Tensor:
        return torch.from_numpy(rng.normal(0.0, scale, size=shape)).to(dtype=dtype)

    def _ones(shape: tuple[int, ...]) -> torch.Tensor:
        return torch.from_numpy(1.0 + rng.normal(0.0, 0.02, size=shape)).to(dtype=dtype)

    h = cfg.hidden_size
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    n_taps = len(cfg.target_layer_ids)
    layers = tuple(
        Inkling2MtpLayerWeights(
            dflare_norm=_ones((h,)),
            input_layernorm=_ones((h,)),
            post_attention_layernorm=_ones((h,)),
            q_proj=_mat((q_dim, h)),
            k_proj=_mat((kv_dim, h)),
            v_proj=_mat((kv_dim, h)),
            k_proj_ctx=_mat((kv_dim, h)),
            v_proj_ctx=_mat((kv_dim, h)),
            o_proj=_mat((h, q_dim)),
            q_norm=_ones((cfg.head_dim,)),
            k_norm=_ones((cfg.head_dim,)),
            k_norm_ctx=_ones((cfg.head_dim,)),
            gate_proj=_mat((cfg.intermediate_size, h)),
            up_proj=_mat((cfg.intermediate_size, h)),
            down_proj=_mat((h, cfg.intermediate_size)),
        )
        for _ in range(cfg.num_hidden_layers)
    )
    w = Inkling2MtpWeights(
        fuse_weight=torch.full((cfg.num_hidden_layers + 1, n_taps), 1.0 / n_taps, dtype=dtype),
        mask_embed=_mat((h,), scale=0.05),
        norm=_ones((h,)),
        layers=layers,
        markov_dflare_norm=_ones((h,)),
        markov_w1=_mat((target_ref.config.vocab_size, cfg.markov_rank), scale=0.05),
        rnn_proj_weight=_mat((3 * cfg.markov_rank, 2 * h + 2 * cfg.markov_rank), scale=0.02),
        rnn_proj_bias=_mat((3 * cfg.markov_rank,), scale=0.01),
        hidden_out_weight=_mat((h, cfg.markov_rank), scale=0.02),
        hidden_out_bias=_mat((h,), scale=0.01),
    )
    return Inkling2MtpReference(
        cfg,
        w,
        target_embed=target_ref.weights.embed_weight,
        target_embed_norm=target_ref.weights.embed_norm,
        target_unembed=target_ref.weights.unembed_weight,
        softcap=target_ref.config.final_logit_softcapping,
        valid_vocab_size=target_ref.config.unpadded_vocab_size,
    )


def make_seeded_inkling2_dflash2_reference(
    target_ref: Inkling2MiniReference,
    *,
    seed: int = 20261218,
) -> Inkling2Dflash2Reference:
    cfg = target_ref.config.dflash2_config
    dtype = target_ref.dtype
    rng = np.random.default_rng(seed)

    def _mat(shape: tuple[int, ...], scale: float = 0.02) -> torch.Tensor:
        return torch.from_numpy(rng.normal(0.0, scale, size=shape)).to(dtype=dtype)

    def _ones(shape: tuple[int, ...]) -> torch.Tensor:
        return torch.from_numpy(1.0 + rng.normal(0.0, 0.02, size=shape)).to(dtype=dtype)

    h = cfg.hidden_size
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    conv_proj_dim = 2 * cfg.conv_kernel_size * (h // cfg.conv_group_size)
    layers = tuple(
        DFlash2LayerWeights(
            input_layernorm=_ones((h,)),
            post_attention_layernorm=_ones((h,)),
            attention_conv=DFlash2GroupedConvWeights(
                base_kernel=_mat((2, cfg.conv_kernel_size, h), scale=0.05),
                kernel_projection=_mat((conv_proj_dim, h), scale=0.02),
            ),
            mlp_conv=DFlash2GroupedConvWeights(
                base_kernel=_mat((2, cfg.conv_kernel_size, h), scale=0.05),
                kernel_projection=_mat((conv_proj_dim, h), scale=0.02),
            ),
            q_proj=_mat((q_dim, h)),
            k_proj=_mat((kv_dim, h)),
            v_proj=_mat((kv_dim, h)),
            o_proj=_mat((h, q_dim)),
            q_norm=_ones((cfg.head_dim,)),
            k_norm=_ones((cfg.head_dim,)),
            gate_proj=_mat((cfg.intermediate_size, h)),
            up_proj=_mat((cfg.intermediate_size, h)),
            down_proj=_mat((h, cfg.intermediate_size)),
        )
        for _ in range(cfg.num_hidden_layers)
    )
    w = DFlash2Weights(
        fc_weight=_mat((h, len(cfg.target_layer_ids) * h)),
        hidden_norm=_ones((h,)),
        norm=_ones((h,)),
        layers=layers,
        selector_hidden_proj=_mat((cfg.selector_rank, h)),
        predecessor_codebook=_mat((cfg.vocab_size, cfg.selector_rank), scale=0.05),
        successor_codebook=_mat((cfg.vocab_size, cfg.selector_rank), scale=0.05),
    )
    return Inkling2Dflash2Reference(
        cfg,
        w,
        target_embed=target_ref.weights.embed_weight,
        target_embed_norm=target_ref.weights.embed_norm,
        target_unembed=target_ref.weights.unembed_weight,
    )


__all__ = [
    "DFlash2GroupedConvWeights",
    "DFlash2LayerWeights",
    "DFlash2Weights",
    "Inkling2ControllerGateWeights",
    "Inkling2Dflash2Reference",
    "Inkling2LayerControllers",
    "Inkling2LayerWeights",
    "Inkling2MiniReference",
    "Inkling2MiniWeights",
    "Inkling2MtpLayerWeights",
    "Inkling2MtpReference",
    "Inkling2MtpWeights",
    "RingVerifyStepResult",
    "RotatedRingVerifyState",
    "apply_logit_softcap_and_valid_vocab",
    "dflash2_grouped_conv",
    "dflash2_score_shortlist",
    "dspark_markov_step",
    "dspark_mix_features",
    "inkling_attn_res_mix",
    "inkling_dynamic_sconv",
    "inkling_l2_clip",
    "inkling_log_scaling",
    "inkling_rms_norm",
    "inkling_router_topk",
    "inkling_situ_activation",
    "inkling_static_sconv",
    "make_seeded_inkling2_dflash2_reference",
    "make_seeded_inkling2_mtp_reference",
    "make_seeded_inkling2_reference",
    "make_seeded_inkling2_smoke_config",
    "verify_and_commit_rotated_ring",
]
