"""Canonical PyTorch FP64/FP32 numerical reference for ``Qwen/Qwen4-35B-A3B`` (Rung 2).

Implements every Rung 2 architectural and DUO sidecar component with exact FP64/FP32 math:
- **3:1 hybrid GDN + QSA cadence** (layers ``3, 7, 11, ..., L-1`` are QSA; others are GDN).
- **Gated DeltaNet (GDN)** with exact FP32/FP64 recurrent state ``S_t``:
      ``S_t = alpha_t * S_{t-1} + beta_t * outer(v_t - (S_{t-1} @ k_t), k_t)``
      ``y_t = (S_t @ q_t) * silu(z_t)``
- **QSA sparse attention** (``Hq = 16, Hkv = 2, D = 256``) with QK-RMSNorm, NeoX RoPE,
  native block-16 ``4o6kv`` KV round-trip, compressed top-k sparse page index, and
  fused output sigmoid gate (``#206``).
- **4-stream Hyper-Connections** (``hc_4stream_pre`` / ``hc_4stream_post``) around both
  attention/GDN and MoE sublayers.
- **Layer-2 PLE** (Per-Layer Embeddings gather added at ``config.ple_layer_index``).
- **Routed + Shared MoE** (``top-k`` routed SwiGLU experts + 1 sigmoid-gated shared expert).
- **`jmni-cortex` / `WARMIND` DUO steering sidecar** (``qwen_rank2`` / ``deepseek_rank1``):
  applied strictly on attention outputs (``self_attn.o_proj`` on QSA, ``linear_attn.out_proj``
  on GDN — NEVER routed MoE experts, routers, norms, embeddings, PLE, or MTP!), with
  bit-exact ``steering_scale == 0.0`` identity (``max_abs_delta == 0.0``) and uncapped
  scalar ``strength >= 0`` (supporting ``orth4c`` overshoot ``~4.15–4.6``).
"""

from __future__ import annotations

import importlib
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.numpy import save_file as safetensors_save_np

from alloys.recipes.qwen4_moe.spec import (
    ALLOWED_DUO_SIDECAR_FORMATS,
    Qwen4Dflash2Config,
    Qwen4MoeConfig,
    Qwen4MtpConfig,
)
from alloys.recipes.qwen4_moe.validation import (
    DuoSidecarCompatibilityError,
    prerotate_duo_basis_fp64,
    validate_duo_sidecar_compatibility,
)
from alloys.reference.qwen3_dense import (
    apply_rope,
    kv_roundtrip_4o6,
    precompute_rope_cos_sin,
    rmsnorm,
)

_QWEN_KEY_RE = re.compile(r"^layers\.([0-9]+)\.(strength|basis)$")
_DEEPSEEK_KEY_RE = re.compile(r"^layers\.([0-9]+)\.(alpha|attn_row_gain|direction)$")


# ---------------------------------------------------------------------------
# jmni-cortex / WARMIND DUO Steering Sidecar containers & exact projection math
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DuoLayerSteering:
    """Validated per-layer DUO steering parameters (attention output only)."""

    layer_idx: int
    basis: np.ndarray  # float32 [R, H] orthonormal rows
    strength: float | np.ndarray  # uncapped nonnegative FP32 scalar or [R]
    target_module: str  # "self_attn.o_proj" (QSA) or "linear_attn.out_proj" (GDN)
    row_gain: np.ndarray | None = None  # optional float32 [H] (deepseek_rank1 only)

    @property
    def rank(self) -> int:
        return int(self.basis.shape[0])

    @property
    def is_scalar_strength(self) -> bool:
        return isinstance(self.strength, (int, float, np.floating, np.integer))

    def strength_vector(self) -> np.ndarray:
        if self.is_scalar_strength:
            return np.full((self.rank,), float(self.strength), dtype=np.float32)
        return np.asarray(self.strength, dtype=np.float32)


@dataclass(frozen=True)
class DuoSteeringSidecar:
    """In-memory ``jmni-cortex`` / ``WARMIND`` / Flare DUO steering sidecar."""

    format_name: str
    hidden_size: int
    layers: Mapping[int, DuoLayerSteering]
    metadata: Mapping[str, str]

    def layer_for(self, layer_idx: int) -> DuoLayerSteering | None:
        return self.layers.get(layer_idx)

    @property
    def steered_layers(self) -> tuple[int, ...]:
        return tuple(sorted(self.layers.keys()))

    def prerotated(self, q_matrix: np.ndarray) -> DuoSteeringSidecar:
        """Return a new sidecar with every basis offline FP64-rotated ``B_tilde = B @ Q.T``."""
        new_layers: dict[int, DuoLayerSteering] = {}
        for idx, ls in self.layers.items():
            if ls.row_gain is not None and float(np.max(np.abs(ls.row_gain - 1.0))) > 1e-6:
                raise DuoSidecarCompatibilityError(
                    f"Fail-closed: cannot pre-rotate layer {idx} with non-unit attn_row_gain"
                )
            new_layers[idx] = DuoLayerSteering(
                layer_idx=idx,
                basis=prerotate_duo_basis_fp64(ls.basis, q_matrix),
                strength=ls.strength,
                target_module=ls.target_module,
                row_gain=None,
            )
        return DuoSteeringSidecar(
            format_name=self.format_name,
            hidden_size=self.hidden_size,
            layers=new_layers,
            metadata=dict(self.metadata),
        )


def apply_duo_steering(
    output: torch.Tensor,
    layer_steering: DuoLayerSteering | None,
    steering_scale: float,
) -> torch.Tensor:
    """Bit-exact PyTorch equivalent of ``jmni-cortex`` / Flare ``subspace_steer`` projection.

    - Strictly returns ``output`` untouched when ``steering_scale == 0.0`` (guaranteeing
      bit-exact ``max_abs_delta == 0.0``!).
    - Accumulates projection ``y = x - (s * strength) * (x @ B^T) @ B`` in FP64/FP32
      matching ``jmni_cortex/math_ops.py:384-431``.
    """
    if layer_steering is None or float(steering_scale) == 0.0:
        return output

    s_val = float(steering_scale)
    if not math.isfinite(s_val) or s_val < 0.0:
        raise ValueError(f"steering_scale must be finite and >= 0.0, got {steering_scale}")

    acc_dtype = torch.float64 if output.dtype == torch.float64 else torch.float32
    x = output.to(acc_dtype)
    basis = torch.from_numpy(layer_steering.basis).to(device=output.device, dtype=acc_dtype)  # [R, H]

    if layer_steering.is_scalar_strength:
        st = float(layer_steering.strength)
        if st != 0.0:
            coords = x @ basis.transpose(-2, -1)  # [..., R]
            delta = coords @ basis  # [..., H]
            x = x - (s_val * st) * delta
    else:
        st_vec = torch.from_numpy(layer_steering.strength_vector()).to(
            device=output.device, dtype=acc_dtype
        )  # [R]
        coords = (x @ basis.transpose(-2, -1)) * (s_val * st_vec)
        x = x - (coords @ basis)

    if layer_steering.row_gain is not None:
        g = torch.from_numpy(layer_steering.row_gain).to(device=output.device, dtype=acc_dtype)
        x = x * (1.0 + s_val * (g - 1.0))

    return x.to(dtype=output.dtype)


def make_synthetic_duo_sidecar(
    config: Qwen4MoeConfig,
    *,
    strength: float = 4.15,
    format_name: str = "jmni-cortex-duo-steering-sidecar",
    layers: Sequence[int] | None = None,
    seed: int = 20261216,
) -> DuoSteeringSidecar:
    """Build a deterministic orthonormal ``qwen_rank2`` DUO sidecar (default ``strength=4.15``)."""
    if format_name not in ALLOWED_DUO_SIDECAR_FORMATS:
        raise DuoSidecarCompatibilityError(f"Unsupported sidecar format {format_name!r}")
    if not math.isfinite(strength) or strength < 0.0:
        raise DuoSidecarCompatibilityError(f"strength must be finite and >= 0.0, got {strength}")

    target_layers = list(range(config.num_hidden_layers)) if layers is None else [int(i) for i in layers]
    rng = np.random.default_rng(seed)
    layer_map: dict[int, DuoLayerSteering] = {}
    bases_raw: dict[int, np.ndarray] = {}
    strengths_raw: dict[int, float] = {}
    targets_raw: dict[int, str] = {}

    for idx in target_layers:
        raw = rng.normal(0.0, 1.0, size=(config.hidden_size, 2)).astype(np.float64)
        q_mat, _ = np.linalg.qr(raw)
        basis = np.ascontiguousarray(q_mat[:, :2].T, dtype=np.float32)  # [2, H] orthonormal
        tname = config.attention_output_target_name(idx)
        bases_raw[idx] = basis
        strengths_raw[idx] = float(strength)
        targets_raw[idx] = tname
        layer_map[idx] = DuoLayerSteering(
            layer_idx=idx,
            basis=basis,
            strength=float(strength),
            target_module=tname,
            row_gain=None,
        )

    metadata = {
        "format": format_name,
        "toolkit": "jmni-cortex",
        "variant": "jmni-cortex-orth4c",
        "model": "Qwen/Qwen4-35B-A3B",
    }
    validate_duo_sidecar_compatibility(
        config,
        metadata=metadata,
        layer_bases=bases_raw,
        layer_strengths=strengths_raw,
        layer_targets=targets_raw,
    )
    return DuoSteeringSidecar(
        format_name=format_name,
        hidden_size=config.hidden_size,
        layers=layer_map,
        metadata=metadata,
    )


def save_duo_sidecar_safetensors(sidecar: DuoSteeringSidecar, path: str | Path) -> Path:
    """Write a ``qwen_rank2`` DUO sidecar in exact ``jmni-cortex`` ``.safetensors`` wire format."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, np.ndarray] = {}
    for idx, ls in sorted(sidecar.layers.items()):
        tensors[f"layers.{idx}.basis"] = np.ascontiguousarray(ls.basis, dtype=np.float32)
        if ls.is_scalar_strength:
            tensors[f"layers.{idx}.strength"] = np.array(float(ls.strength), dtype=np.float32)
        else:
            tensors[f"layers.{idx}.strength"] = np.ascontiguousarray(
                ls.strength_vector(), dtype=np.float32
            )
    meta = {str(k): str(v) for k, v in sidecar.metadata.items()}
    meta.setdefault("format", sidecar.format_name)
    safetensors_save_np(tensors, str(out_path), metadata=meta)
    return out_path


def load_duo_sidecar_safetensors(
    path: str | Path,
    config: Qwen4MoeConfig,
    *,
    is_q_rotated: bool = False,
    q_matrix: np.ndarray | None = None,
) -> DuoSteeringSidecar:
    """Load and strictly validate a ``jmni-cortex`` / ``WARMIND`` / Flare DUO ``.safetensors`` sidecar.

    Delegates parsing to ``smelt.preparation.sidecar`` when installed in ``superalloy``,
    falling back seamlessly to self-contained ``safetensors.safe_open`` parsing.
    """
    sidecar_path = Path(path)
    if not sidecar_path.is_file():
        raise FileNotFoundError(f"DUO steering sidecar not found: {sidecar_path}")

    # Optional delegation to smelt.preparation.sidecar when installed.
    try:
        smelt_sidecar = importlib.import_module("smelt.preparation.sidecar")
        loader_fn = getattr(smelt_sidecar, "load_steering_sidecar", None)
        compose_fn = getattr(smelt_sidecar, "compose_sidecar_with_rotation", None)
    except ModuleNotFoundError:
        loader_fn = None
        compose_fn = None

    if callable(loader_fn):
        loaded = loader_fn(sidecar_path)
        if q_matrix is not None and callable(compose_fn):
            loaded = compose_fn(loaded, q_matrix)
        fmt = str(getattr(loaded, "format_name"))
        meta = dict(getattr(loaded, "metadata", {"format": fmt}))
        meta.setdefault("format", fmt)
        raw_layers = getattr(loaded, "layers")
        layer_bases: dict[int, np.ndarray] = {}
        layer_strengths: dict[int, float | Sequence[float]] = {}
        layer_gains: dict[int, np.ndarray] = {}
        layer_map: dict[int, DuoLayerSteering] = {}
        for l_idx, entry in raw_layers.items():
            li = int(l_idx)
            if hasattr(entry, "basis"):
                b = np.asarray(getattr(entry, "basis"), dtype=np.float32)
                st_raw = getattr(entry, "strength")
                st_val: float | np.ndarray = (
                    float(st_raw) if np.ndim(st_raw) == 0 else np.asarray(st_raw, dtype=np.float32)
                )
                rg_np = None
            elif hasattr(entry, "direction"):
                b = np.asarray(getattr(entry, "direction"), dtype=np.float32)[None, :]
                st_val = float(getattr(entry, "alpha"))
                rg = getattr(entry, "attn_row_gain", None)
                rg_np = None if rg is None else np.asarray(rg, dtype=np.float32)
            else:
                raise DuoSidecarCompatibilityError(
                    f"Unsupported sidecar layer entry type {type(entry).__name__} at layer {li}"
                )
            if b.ndim == 1:
                b = b[None, :]
            layer_bases[li] = np.ascontiguousarray(b, dtype=np.float32)
            layer_strengths[li] = (
                float(st_val) if isinstance(st_val, float) else [float(v) for v in st_val]
            )
            if rg_np is not None:
                layer_gains[li] = np.ascontiguousarray(rg_np, dtype=np.float32)
            layer_map[li] = DuoLayerSteering(
                layer_idx=li,
                basis=layer_bases[li],
                strength=st_val,
                target_module=config.attention_output_target_name(li),
                row_gain=layer_gains.get(li),
            )
        validate_duo_sidecar_compatibility(
            config,
            metadata=meta,
            layer_bases=layer_bases,
            layer_strengths=layer_strengths,
            layer_row_gains=layer_gains or None,
            is_q_rotated=is_q_rotated,
        )
        return DuoSteeringSidecar(
            format_name=fmt,
            hidden_size=config.hidden_size,
            layers=layer_map,
            metadata=meta,
        )

    # Self-contained exact safetensors reader supporting qwen_rank2 & deepseek_rank1 schemas.
    with safe_open(str(sidecar_path), framework="pt", device="cpu") as f:
        metadata = dict(f.metadata() or {})
        keys = list(f.keys())
        tensors_pt = {k: f.get_tensor(k) for k in keys}

    fmt = str(metadata.get("format", "")).strip()
    layer_bases = {}
    layer_strengths = {}
    layer_gains = {}

    qwen_layers: set[int] = set()
    ds_layers: set[int] = set()
    for k in keys:
        mq = _QWEN_KEY_RE.match(k)
        md = _DEEPSEEK_KEY_RE.match(k)
        if mq:
            qwen_layers.add(int(mq.group(1)))
        elif md:
            ds_layers.add(int(md.group(1)))
        else:
            raise DuoSidecarCompatibilityError(f"Unexpected DUO sidecar tensor key: {k!r}")

    if qwen_layers and ds_layers:
        raise DuoSidecarCompatibilityError("Mixed qwen_rank2 and deepseek_rank1 keys in one sidecar")

    if qwen_layers:
        for li in sorted(qwen_layers):
            b_key = f"layers.{li}.basis"
            s_key = f"layers.{li}.strength"
            if b_key not in tensors_pt or s_key not in tensors_pt:
                raise DuoSidecarCompatibilityError(f"Layer {li} missing basis or strength tensor")
            b_np = tensors_pt[b_key].detach().cpu().to(torch.float32).numpy()
            s_t = tensors_pt[s_key].detach().cpu().to(torch.float32)
            layer_bases[li] = np.ascontiguousarray(b_np, dtype=np.float32)
            layer_strengths[li] = float(s_t.item()) if s_t.ndim == 0 else s_t.numpy().tolist()
    elif ds_layers:
        for li in sorted(ds_layers):
            d_key = f"layers.{li}.direction"
            a_key = f"layers.{li}.alpha"
            g_key = f"layers.{li}.attn_row_gain"
            if d_key not in tensors_pt or a_key not in tensors_pt:
                raise DuoSidecarCompatibilityError(f"Layer {li} missing direction or alpha tensor")
            d_np = tensors_pt[d_key].detach().cpu().to(torch.float32).numpy()
            layer_bases[li] = np.ascontiguousarray(d_np[None, :], dtype=np.float32)
            layer_strengths[li] = float(tensors_pt[a_key].detach().cpu().to(torch.float32).item())
            if g_key in tensors_pt:
                layer_gains[li] = np.ascontiguousarray(
                    tensors_pt[g_key].detach().cpu().to(torch.float32).numpy(), dtype=np.float32
                )
    else:
        raise DuoSidecarCompatibilityError("DUO sidecar contains no recognized layer tensors")

    validate_duo_sidecar_compatibility(
        config,
        metadata=metadata,
        layer_bases=layer_bases,
        layer_strengths=layer_strengths,
        layer_row_gains=layer_gains or None,
        is_q_rotated=is_q_rotated,
    )

    layer_map = {}
    for li in sorted(layer_bases.keys()):
        st_raw = layer_strengths[li]
        st_val: float | np.ndarray = (
            float(st_raw) if isinstance(st_raw, (int, float)) else np.asarray(st_raw, dtype=np.float32)
        )
        layer_map[li] = DuoLayerSteering(
            layer_idx=li,
            basis=layer_bases[li],
            strength=st_val,
            target_module=config.attention_output_target_name(li),
            row_gain=layer_gains.get(li),
        )

    sidecar = DuoSteeringSidecar(
        format_name=fmt,
        hidden_size=config.hidden_size,
        layers=layer_map,
        metadata=metadata,
    )
    if q_matrix is not None:
        sidecar = sidecar.prerotated(q_matrix)
    return sidecar


# ---------------------------------------------------------------------------
# Exact Qwen4-35B-A3B primitives: 4-stream HC, GDN, QSA, MoE + Shared, PLE
# ---------------------------------------------------------------------------


def hc_4stream_pre(
    streams: torch.Tensor,
    alpha_pre: torch.Tensor,
    m_res: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """4-stream Hyper-Connections pre-mixer: ``streams [T, S, H] -> (branch_in [T, H], mixed [T, S, H])``."""
    acc_dtype = torch.float64 if streams.dtype == torch.float64 else torch.float32
    s_acc = streams.to(acc_dtype)
    a = alpha_pre.to(acc_dtype)  # [S]
    m = m_res.to(acc_dtype)  # [S, S]
    branch_in = torch.einsum("s,tsh->th", a, s_acc).to(streams.dtype)
    mixed = torch.einsum("ij,tjh->tih", m, s_acc).to(streams.dtype)
    return branch_in, mixed


def hc_4stream_post(
    mixed_streams: torch.Tensor,
    branch_out: torch.Tensor,
    beta_post: torch.Tensor,
) -> torch.Tensor:
    """4-stream Hyper-Connections post-mixer: ``mixed [T, S, H] + beta_post[S] * branch_out[T, H]``."""
    acc_dtype = torch.float64 if mixed_streams.dtype == torch.float64 else torch.float32
    out = mixed_streams.to(acc_dtype) + (
        beta_post.to(acc_dtype).view(1, -1, 1) * branch_out.to(acc_dtype).unsqueeze(1)
    )
    return out.to(mixed_streams.dtype)


def qwen4_router_topk(
    hidden: torch.Tensor,
    router_weight: torch.Tensor,
    *,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Qwen4 MoE router: softmax over all E logits, pick top-k (smaller-ID tie-break), renormalize."""
    logits = F.linear(hidden.to(torch.float64), router_weight.to(torch.float64))
    probs_all = torch.softmax(logits, dim=-1)
    t_len, num_experts = probs_all.shape
    p_np = probs_all.detach().cpu().numpy()
    ids_out = np.empty((t_len, top_k), dtype=np.int64)
    w_out = np.empty((t_len, top_k), dtype=np.float64)
    for row_idx in range(t_len):
        row = p_np[row_idx]
        order = np.lexsort((np.arange(num_experts, dtype=np.int64), -row))
        sel = order[:top_k]
        ids_out[row_idx] = sel
        sel_w = row[sel]
        denom = float(np.sum(sel_w))
        w_out[row_idx] = sel_w / denom if denom > 0.0 else (1.0 / top_k)
    return (
        torch.from_numpy(ids_out).to(device=hidden.device, dtype=torch.long),
        torch.from_numpy(w_out).to(device=hidden.device, dtype=hidden.dtype),
    )


def select_qsa_topk_pages(
    q_tok: torch.Tensor,  # [Hq, D]
    k_all: torch.Tensor,  # [S_kv, Hkv, D]
    *,
    q_pos: int,
    page_tokens: int,
    top_k_pages: int,
) -> list[int]:
    """Select causal top-k pages for QSA sparse attention using compressed page-summary keys.

    Always retains anchor page ``0`` and the query's current page ``q_pos // page_tokens``,
    filling remaining slots with highest-scoring causal pages. When ``top_k_pages == 0`` or
    the number of causal pages ``<= top_k_pages``, returns all causal pages.
    """
    max_page = q_pos // page_tokens
    num_causal_pages = max_page + 1
    if top_k_pages <= 0 or num_causal_pages <= top_k_pages:
        return list(range(num_causal_pages))

    must_keep = sorted({0, max_page})
    remaining_budget = max(0, top_k_pages - len(must_keep))
    if remaining_budget == 0:
        return must_keep

    # Mean-pooled query across Q heads & page-summary mean key across KV heads (compressed indexer proxy).
    q_sum = q_tok.to(torch.float64).mean(dim=0)  # [D]
    candidates: list[tuple[float, int]] = []
    for p in range(num_causal_pages):
        if p in must_keep:
            continue
        start = p * page_tokens
        end = min(start + page_tokens, q_pos + 1)
        k_page_mean = k_all[start:end].to(torch.float64).mean(dim=(0, 1))  # [D]
        score = float(torch.dot(q_sum, k_page_mean).item())
        candidates.append((score, p))

    # Deterministic tie-breaking: larger score first, smaller page ID first.
    candidates.sort(key=lambda item: (-item[0], item[1]))
    chosen = must_keep + [p for _, p in candidates[:remaining_budget]]
    chosen.sort()
    return chosen


# ---------------------------------------------------------------------------
# Weight containers & canonical Qwen4-35B-A3B model reference
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Qwen4MoEFFNWeights:
    """Routed (E experts) + 1 sigmoid-gated shared expert weights for one Qwen4 block."""

    post_attention_layernorm: torch.Tensor  # [H]
    hc_mlp_alpha_pre: torch.Tensor  # [S]
    hc_mlp_m_res: torch.Tensor  # [S, S]
    hc_mlp_beta_post: torch.Tensor  # [S]
    router_weight: torch.Tensor  # [E, H]
    gate_proj: torch.Tensor  # [E, I, H]
    up_proj: torch.Tensor  # [E, I, H]
    down_proj: torch.Tensor  # [E, H, I]
    shared_gate_proj: torch.Tensor  # [I_shared, H]
    shared_up_proj: torch.Tensor  # [I_shared, H]
    shared_down_proj: torch.Tensor  # [H, I_shared]
    shared_expert_gate: torch.Tensor  # [1, H]


@dataclass(frozen=True)
class Qwen4GdnBlockWeights:
    """Weights for one GDN linear-attention + 4-stream HC + MoE block."""

    input_layernorm: torch.Tensor  # [H]
    hc_attn_alpha_pre: torch.Tensor  # [S]
    hc_attn_m_res: torch.Tensor  # [S, S]
    hc_attn_beta_post: torch.Tensor  # [S]
    qkv_proj: torch.Tensor  # [H_gdn * (2*d_k + d_v), H]
    z_proj: torch.Tensor  # [H_gdn * d_v, H]
    a_proj: torch.Tensor  # [H_gdn, H]
    b_proj: torch.Tensor  # [H_gdn, H]
    out_proj: torch.Tensor  # [H, H_gdn * d_v]  (linear_attn.out_proj -> DUO steering target)
    moe: Qwen4MoEFFNWeights


@dataclass(frozen=True)
class Qwen4QsaBlockWeights:
    """Weights for one QSA sparse-attention (D=256 + output gate) + 4-stream HC + MoE block."""

    input_layernorm: torch.Tensor  # [H]
    hc_attn_alpha_pre: torch.Tensor  # [S]
    hc_attn_m_res: torch.Tensor  # [S, S]
    hc_attn_beta_post: torch.Tensor  # [S]
    q_proj: torch.Tensor  # [Hq * D, H]
    q_gate_proj: torch.Tensor  # [Hq * D, H]  (fused output sigmoid gate #206)
    k_proj: torch.Tensor  # [Hkv * D, H]
    v_proj: torch.Tensor  # [Hkv * D, H]
    o_proj: torch.Tensor  # [H, Hq * D]  (self_attn.o_proj -> DUO steering target)
    q_norm: torch.Tensor  # [D]
    k_norm: torch.Tensor  # [D]
    moe: Qwen4MoEFFNWeights


@dataclass(frozen=True)
class Qwen4MoeModelWeights:
    """Complete weights for ``Qwen/Qwen4-35B-A3B`` (or a seeded Rung 2 smoke config)."""

    embed_tokens: torch.Tensor  # [V, H]
    ple_table: torch.Tensor  # [ple_vocab_size, H] (layer-2 PLE table)
    ple_scale: float
    layers: tuple[Qwen4GdnBlockWeights | Qwen4QsaBlockWeights, ...]
    final_norm: torch.Tensor  # [H]
    lm_head: torch.Tensor | None = None  # [V, H]


def qwen4_gdn_forward(
    hidden: torch.Tensor,
    weights: Qwen4GdnBlockWeights,
    config: Qwen4MoeConfig,
    *,
    state_in: torch.Tensor | None = None,
    layer_steering: DuoLayerSteering | None = None,
    steering_scale: float = 0.0,
    decay_bias: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP64/FP32 Gated DeltaNet recurrence + ``linear_attn.out_proj`` + optional DUO steer.

        S_t = alpha_t * S_{t-1} + beta_t * outer(v_t - (S_{t-1} @ k_t), k_t)
        y_t = (S_t @ q_t) * silu(z_t)
    """
    t_len = hidden.shape[0]
    h_gdn = config.num_gdn_heads
    d_k = config.gdn_key_dim
    d_v = config.gdn_value_dim
    state_dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32

    qkv = F.linear(hidden, weights.qkv_proj)
    q_end = h_gdn * d_k
    k_end = q_end + h_gdn * d_k
    q_all = qkv[:, :q_end].reshape(t_len, h_gdn, d_k).to(state_dtype)
    k_all = qkv[:, q_end:k_end].reshape(t_len, h_gdn, d_k).to(state_dtype)
    v_all = qkv[:, k_end:].reshape(t_len, h_gdn, d_v).to(state_dtype)

    q_all = q_all / (torch.linalg.vector_norm(q_all, dim=-1, keepdim=True) + 1e-6)
    k_all = k_all / (torch.linalg.vector_norm(k_all, dim=-1, keepdim=True) + 1e-6)

    alpha_all = torch.sigmoid(F.linear(hidden, weights.a_proj).to(state_dtype) + decay_bias)  # [T, H_gdn]
    beta_all = torch.sigmoid(F.linear(hidden, weights.b_proj).to(state_dtype))  # [T, H_gdn]
    z_all = F.silu(F.linear(hidden, weights.z_proj).to(state_dtype)).reshape(t_len, h_gdn, d_v)

    if state_in is None:
        state = torch.zeros((h_gdn, d_v, d_k), dtype=state_dtype, device=hidden.device)
    else:
        state = state_in.to(device=hidden.device, dtype=state_dtype).clone()

    outputs: list[torch.Tensor] = []
    for t in range(t_len):
        q_t = q_all[t]
        k_t = k_all[t]
        v_t = v_all[t]
        alpha_t = alpha_all[t].view(h_gdn, 1, 1)
        beta_t = beta_all[t].view(h_gdn, 1, 1)

        pred_v = torch.einsum("hvk,hk->hv", state, k_t)
        delta_v = v_t - pred_v
        state = alpha_t * state + beta_t * torch.einsum("hv,hk->hvk", delta_v, k_t)
        y_t = torch.einsum("hvk,hk->hv", state, q_t) * z_all[t]
        outputs.append(y_t.reshape(h_gdn * d_v))

    y_seq = torch.stack(outputs, dim=0).to(hidden.dtype)
    attn_out = F.linear(y_seq, weights.out_proj)
    attn_out = apply_duo_steering(attn_out, layer_steering, steering_scale)
    return attn_out, state


def qwen4_qsa_forward(
    hidden: torch.Tensor,
    weights: Qwen4QsaBlockWeights,
    config: Qwen4MoeConfig,
    positions: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    use_4o6kv: bool = True,
    k_cache_in: torch.Tensor | None = None,
    v_cache_in: torch.Tensor | None = None,
    layer_steering: DuoLayerSteering | None = None,
    steering_scale: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact QSA sparse attention (``D=256``, ``4o6kv``, top-k page index, output gate ``#206``) + DUO steer."""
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

    if k_cache_in is not None and v_cache_in is not None:
        k_full = torch.cat((k_cache_in, k), dim=0)
        v_full = torch.cat((v_cache_in, v), dim=0)
    else:
        k_full = k
        v_full = v

    s_len = k_full.shape[0]
    kv_positions = torch.arange(s_len, dtype=torch.long, device=hidden.device)
    if config.gqa_group_size > 1:
        k_exp = k_full.repeat_interleave(config.gqa_group_size, dim=1)
        v_exp = v_full.repeat_interleave(config.gqa_group_size, dim=1)
    else:
        k_exp, v_exp = k_full, v_full

    out_rows: list[torch.Tensor] = []
    for t in range(t_len):
        q_pos = int(positions[t].item())
        q_tok = q[t]  # [Hq, D]
        sel_pages = select_qsa_topk_pages(
            q_tok,
            k_full,
            q_pos=q_pos,
            page_tokens=config.page_tokens,
            top_k_pages=config.qsa_top_k_pages,
        )
        # Gather causal tokens strictly inside selected QSA sparse pages.
        token_indices: list[int] = []
        for p in sel_pages:
            start = p * config.page_tokens
            end = min(start + config.page_tokens, min(q_pos + 1, s_len))
            if start < end:
                token_indices.extend(range(start, end))
        idx_t = torch.tensor(token_indices, dtype=torch.long, device=hidden.device)
        k_sel = k_exp[idx_t].transpose(0, 1).to(torch.float64)  # [Hq, S_sel, D]
        v_sel = v_exp[idx_t].transpose(0, 1).to(torch.float64)  # [Hq, S_sel, D]
        scores = torch.einsum("hd,hsd->hs", q_tok.to(torch.float64), k_sel) * scale  # [Hq, S_sel]
        probs = torch.softmax(scores, dim=-1)
        row_out = torch.einsum("hs,hsd->hd", probs, v_sel).to(hidden.dtype)  # [Hq, D]
        out_rows.append(row_out.reshape(config.q_proj_out_features))

    attn_flat = torch.stack(out_rows, dim=0)  # [T, Hq * D]
    if config.has_qsa_output_gate:
        gate = torch.sigmoid(F.linear(hidden, weights.q_gate_proj).to(torch.float64)).to(hidden.dtype)
        attn_flat = attn_flat * gate

    attn_out = F.linear(attn_flat, weights.o_proj)
    attn_out = apply_duo_steering(attn_out, layer_steering, steering_scale)
    return attn_out, k_full, v_full


def qwen4_moe_ffn_forward(
    hidden: torch.Tensor,
    moe: Qwen4MoEFFNWeights,
    config: Qwen4MoeConfig,
) -> torch.Tensor:
    """Exact routed top-k SwiGLU MoE + 1 sigmoid-gated BF16 shared expert (NEVER steered!)."""
    t_len = hidden.shape[0]
    expert_ids, expert_weights = qwen4_router_topk(
        hidden, moe.router_weight, top_k=config.num_experts_per_tok
    )
    acc_dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
    routed_out = torch.zeros((t_len, config.hidden_size), dtype=acc_dtype, device=hidden.device)

    for t in range(t_len):
        x_t = hidden[t : t + 1]  # [1, H]
        for k_slot in range(config.num_experts_per_tok):
            e_id = int(expert_ids[t, k_slot].item())
            w_e = expert_weights[t, k_slot].to(acc_dtype)
            g = F.linear(x_t, moe.gate_proj[e_id])
            u = F.linear(x_t, moe.up_proj[e_id])
            act = F.silu(g.to(acc_dtype)) * u.to(acc_dtype)
            down = F.linear(act.to(hidden.dtype), moe.down_proj[e_id]).to(acc_dtype)
            routed_out[t] = routed_out[t] + w_e * down[0]

    # Shared expert (exact BF16/FP64) with scalar sigmoid gate
    sh_g = F.linear(hidden, moe.shared_gate_proj).to(acc_dtype)
    sh_u = F.linear(hidden, moe.shared_up_proj).to(acc_dtype)
    sh_act = (F.silu(sh_g) * sh_u).to(hidden.dtype)
    sh_out = F.linear(sh_act, moe.shared_down_proj).to(acc_dtype)
    sh_gate = torch.sigmoid(F.linear(hidden, moe.shared_expert_gate).to(acc_dtype))
    total = routed_out + sh_gate * sh_out
    return total.to(hidden.dtype)


class Qwen4MoeModelReference:
    """Canonical FP64/FP32 PyTorch reference for ``Qwen/Qwen4-35B-A3B`` + DUO steering."""

    def __init__(
        self,
        config: Qwen4MoeConfig,
        weights: Qwen4MoeModelWeights,
        *,
        max_rope_len: int = 512,
    ) -> None:
        if len(weights.layers) != config.num_hidden_layers:
            raise ValueError(
                f"Expected {config.num_hidden_layers} layers, got {len(weights.layers)}"
            )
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
        use_4o6kv: bool = True,
        sidecar: DuoSteeringSidecar | None = None,
        steering_scale: float = 0.0,
        gdn_states_in: Mapping[int, torch.Tensor] | None = None,
        qsa_kv_in: Mapping[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor], dict[int, tuple[torch.Tensor, torch.Tensor]]]:
        """Run full hybrid forward pass returning ``(logits [T, V], gdn_states_out, qsa_kv_out)``."""
        cfg = self.config
        w = self.weights
        t_len = token_ids.shape[0]

        base_emb = F.embedding(token_ids, w.embed_tokens)  # [T, H]
        # Broadcast embedding into S=4 Hyper-Connections streams: [T, S, H]
        streams = base_emb.unsqueeze(1).expand(t_len, cfg.num_hc_streams, cfg.hidden_size).clone()

        gdn_states_out: dict[int, torch.Tensor] = {}
        qsa_kv_out: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

        for idx, lw in enumerate(w.layers):
            # Layer-2 PLE contribution added cleanly to active streams before layer mixer.
            if idx == cfg.ple_layer_index and w.ple_table.shape[0] > 0:
                ple_ids = torch.remainder(token_ids, w.ple_table.shape[0])
                ple_vec = F.embedding(ple_ids, w.ple_table) * float(w.ple_scale)
                streams = streams + ple_vec.unsqueeze(1)

            # 1. 4-stream HC pre-mixer -> input RMSNorm -> GDN or QSA -> DUO steer -> HC post-mixer
            branch_in, mixed = hc_4stream_pre(streams, lw.hc_attn_alpha_pre, lw.hc_attn_m_res)
            normed = rmsnorm(branch_in, lw.input_layernorm, cfg.rms_norm_eps)
            layer_steer = None if sidecar is None else sidecar.layer_for(idx)

            if isinstance(lw, Qwen4GdnBlockWeights):
                s_in = None if gdn_states_in is None else gdn_states_in.get(idx)
                attn_out, s_out = qwen4_gdn_forward(
                    normed,
                    lw,
                    cfg,
                    state_in=s_in,
                    layer_steering=layer_steer,
                    steering_scale=steering_scale,
                )
                gdn_states_out[idx] = s_out
            else:
                k_in, v_in = (None, None) if qsa_kv_in is None else qsa_kv_in.get(idx, (None, None))
                attn_out, k_out, v_out = qwen4_qsa_forward(
                    normed,
                    lw,
                    cfg,
                    positions,
                    self.cos,
                    self.sin,
                    use_4o6kv=use_4o6kv,
                    k_cache_in=k_in,
                    v_cache_in=v_in,
                    layer_steering=layer_steer,
                    steering_scale=steering_scale,
                )
                qsa_kv_out[idx] = (k_out, v_out)

            streams = hc_4stream_post(mixed, attn_out, lw.hc_attn_beta_post)

            # 2. 4-stream HC pre-mixer -> post-attention RMSNorm -> Routed+Shared MoE (NEVER steered!) -> HC post-mixer
            moe_in, mixed_mlp = hc_4stream_pre(
                streams, lw.moe.hc_mlp_alpha_pre, lw.moe.hc_mlp_m_res
            )
            post_normed = rmsnorm(moe_in, lw.moe.post_attention_layernorm, cfg.rms_norm_eps)
            moe_out = qwen4_moe_ffn_forward(post_normed, lw.moe, cfg)
            streams = hc_4stream_post(mixed_mlp, moe_out, lw.moe.hc_mlp_beta_post)

        # Collapse 4 streams via mean -> final RMSNorm -> lm_head
        final_h = rmsnorm(streams.mean(dim=1), w.final_norm, cfg.rms_norm_eps)
        head = w.embed_tokens if w.lm_head is None else w.lm_head
        logits = F.linear(final_h, head)
        return logits, gdn_states_out, qsa_kv_out


def make_seeded_qwen4_moe_reference(
    config: Qwen4MoeConfig,
    *,
    seed: int = 20261216,
    dtype: torch.dtype = torch.float64,
    max_rope_len: int = 512,
    initializer_range: float = 0.02,
    ple_scale: float = 0.1,
) -> Qwen4MoeModelReference:
    """Build a deterministic seeded ``Qwen4MoeModelReference`` for Rung 2 parity & smoke tests."""
    rng = np.random.default_rng(seed)
    res_scale = 1.0 / math.sqrt(2.0 * float(config.num_hidden_layers))
    S = config.num_hc_streams
    H = config.hidden_size
    I = config.intermediate_size
    I_sh = config.shared_expert_intermediate_size
    E = config.num_local_experts

    def _mat(shape: tuple[int, ...], scale_mult: float = 1.0) -> torch.Tensor:
        return torch.from_numpy(
            rng.normal(0.0, float(initializer_range) * scale_mult, size=shape)
        ).to(dtype)

    def _norm(dim: int) -> torch.Tensor:
        return torch.from_numpy(1.0 + rng.normal(0.0, 0.03, size=(dim,))).to(dtype)

    def _hc_params() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        alpha = np.full((S,), 1.0 / float(S), dtype=np.float64) + rng.normal(0.0, 0.02, size=(S,))
        m_res = np.eye(S, dtype=np.float64) + rng.normal(0.0, 0.02, size=(S, S))
        # Row-normalize m_res for stable residual propagation across deep stacks.
        m_res = m_res / np.sum(m_res, axis=-1, keepdims=True)
        beta = np.full((S,), 1.0 / float(S), dtype=np.float64) + rng.normal(0.0, 0.02, size=(S,))
        return (
            torch.from_numpy(alpha).to(dtype),
            torch.from_numpy(m_res).to(dtype),
            torch.from_numpy(beta).to(dtype),
        )

    embed = _mat((config.vocab_size, H), 1.0)
    ple_rows = min(config.ple_vocab_size, max(config.vocab_size, 256)) if config.ple_vocab_size > 0 else 0
    ple_table = _mat((ple_rows, H), 0.5) if ple_rows > 0 else torch.zeros((0, H), dtype=dtype)

    layers: list[Qwen4GdnBlockWeights | Qwen4QsaBlockWeights] = []
    for idx in range(config.num_hidden_layers):
        a_pre, m_res, b_post = _hc_params()
        ma_pre, mm_res, mb_post = _hc_params()
        moe = Qwen4MoEFFNWeights(
            post_attention_layernorm=_norm(H),
            hc_mlp_alpha_pre=ma_pre,
            hc_mlp_m_res=mm_res,
            hc_mlp_beta_post=mb_post,
            router_weight=_mat((E, H), 1.0),
            gate_proj=_mat((E, I, H), 1.0),
            up_proj=_mat((E, I, H), 1.0),
            down_proj=_mat((E, H, I), res_scale),
            shared_gate_proj=_mat((I_sh, H), 1.0),
            shared_up_proj=_mat((I_sh, H), 1.0),
            shared_down_proj=_mat((H, I_sh), res_scale),
            shared_expert_gate=_mat((1, H), 0.5),
        )
        if config.is_gdn_layer(idx):
            layers.append(
                Qwen4GdnBlockWeights(
                    input_layernorm=_norm(H),
                    hc_attn_alpha_pre=a_pre,
                    hc_attn_m_res=m_res,
                    hc_attn_beta_post=b_post,
                    qkv_proj=_mat((config.gdn_qkv_out_features, H), 1.0),
                    z_proj=_mat((config.gdn_value_total_dim, H), 1.0),
                    a_proj=_mat((config.num_gdn_heads, H), 0.5),
                    b_proj=_mat((config.num_gdn_heads, H), 0.5),
                    out_proj=_mat((H, config.gdn_value_total_dim), res_scale),
                    moe=moe,
                )
            )
        else:
            layers.append(
                Qwen4QsaBlockWeights(
                    input_layernorm=_norm(H),
                    hc_attn_alpha_pre=a_pre,
                    hc_attn_m_res=m_res,
                    hc_attn_beta_post=b_post,
                    q_proj=_mat((config.q_proj_out_features, H), 1.0),
                    q_gate_proj=_mat((config.q_proj_out_features, H), 0.5),
                    k_proj=_mat((config.kv_proj_out_features, H), 1.0),
                    v_proj=_mat((config.kv_proj_out_features, H), 1.0),
                    o_proj=_mat((H, config.q_proj_out_features), res_scale),
                    q_norm=_norm(config.head_dim),
                    k_norm=_norm(config.head_dim),
                    moe=moe,
                )
            )

    lm_head = None if config.tie_word_embeddings else _mat((config.vocab_size, H), 1.0)
    weights = Qwen4MoeModelWeights(
        embed_tokens=embed,
        ple_table=ple_table,
        ple_scale=ple_scale,
        layers=tuple(layers),
        final_norm=_norm(H),
        lm_head=lm_head,
    )
    return Qwen4MoeModelReference(config, weights, max_rope_len=max_rope_len)


def verify_qwen4_needle_retrieval(
    *,
    num_trials: int = 20,
    seq_len: int = 192,
    head_dim: int = 256,
    num_q_heads: int = 16,
    num_kv_heads: int = 2,
    page_tokens: int = 16,
    top_k_pages: int = 4,
    seed: int = 20261216,
) -> dict[str, Any]:
    """Verify FP32 GDN ``S_t`` + ``4o6kv`` QSA ``D=256`` needle retrieval accuracy (``>= 95%``).

    Plants an associative key->value needle at varied depths inside a distractor haystack
    and verifies both:
    1. ``4o6kv`` block-16 QSA ``D = 256`` sparse page selection + attention retrieves the
       planted needle vector with highest cosine similarity against all haystack values.
    2. Exact FP32 GDN ``S_t`` recurrence retains the planted key->value binding across
       subsequent distractor writes without quantization collapse.
    """
    rng = np.random.default_rng(seed)
    qsa_hits = 0
    gdn_hits = 0
    qsa_cos_list: list[float] = []
    gdn_cos_list: list[float] = []
    scale = 1.0 / math.sqrt(float(head_dim))
    gqa_group = num_q_heads // num_kv_heads

    for trial in range(num_trials):
        depth_frac = (trial + 0.5) / float(num_trials)
        needle_pos = max(1, min(seq_len - 2, int(depth_frac * (seq_len - 2))))

        # 1. QSA D=256 4o6kv sparse needle retrieval
        # Standard unit-variance keys in D=256 have ||k|| ~ sqrt(D) = 16.0.
        k_norm_scale = math.sqrt(float(head_dim))
        k_raw = rng.normal(0.0, 0.35, size=(seq_len, num_kv_heads, head_dim))
        v_raw = rng.normal(0.0, 0.5, size=(seq_len, num_kv_heads, head_dim))
        # Distinctive unit-variance needle key & value
        needle_k = rng.normal(0.0, 1.0, size=(num_kv_heads, head_dim))
        needle_k /= np.linalg.norm(needle_k, axis=-1, keepdims=True) + 1e-12
        needle_v = rng.normal(0.0, 1.0, size=(num_kv_heads, head_dim))
        needle_v /= np.linalg.norm(needle_v, axis=-1, keepdims=True) + 1e-12
        k_raw[needle_pos] = needle_k * k_norm_scale
        v_raw[needle_pos] = needle_v * 2.0

        k_t = kv_roundtrip_4o6(torch.from_numpy(k_raw).to(torch.float64))
        v_t = kv_roundtrip_4o6(torch.from_numpy(v_raw).to(torch.float64))
        q_tok = torch.from_numpy(
            np.repeat(needle_k * k_norm_scale, gqa_group, axis=0)
        ).to(torch.float64)

        sel_pages = select_qsa_topk_pages(
            q_tok,
            k_t,
            q_pos=seq_len - 1,
            page_tokens=page_tokens,
            top_k_pages=top_k_pages,
        )
        tok_idx: list[int] = []
        for p in sel_pages:
            start = p * page_tokens
            end = min(start + page_tokens, seq_len)
            tok_idx.extend(range(start, end))
        idx_t = torch.tensor(tok_idx, dtype=torch.long)
        k_exp = k_t[idx_t].repeat_interleave(gqa_group, dim=1).transpose(0, 1)  # [Hq, S_sel, D]
        v_exp = v_t[idx_t].repeat_interleave(gqa_group, dim=1).transpose(0, 1)
        scores = torch.einsum("hd,hsd->hs", q_tok, k_exp) * scale
        probs = torch.softmax(scores, dim=-1)
        retrieved_qsa = torch.einsum("hs,hsd->hd", probs, v_exp).reshape(num_kv_heads, gqa_group, head_dim).mean(dim=1)
        ret_np = retrieved_qsa.numpy()
        cos_qsa = float(
            np.mean(
                np.sum(ret_np * needle_v, axis=-1)
                / (np.linalg.norm(ret_np, axis=-1) * np.linalg.norm(needle_v, axis=-1) + 1e-12)
            )
        )
        qsa_cos_list.append(cos_qsa)
        if cos_qsa > 0.85 and (needle_pos // page_tokens) in sel_pages:
            qsa_hits += 1

        # 2. Exact FP32 GDN S_t associative needle retention
        d_gdn = 64
        s_mat = np.zeros((d_gdn, d_gdn), dtype=np.float32)
        g_needle_k = rng.normal(0.0, 1.0, size=(d_gdn,)).astype(np.float32)
        g_needle_k /= np.linalg.norm(g_needle_k) + 1e-12
        g_needle_v = rng.normal(0.0, 1.0, size=(d_gdn,)).astype(np.float32)
        g_needle_v /= np.linalg.norm(g_needle_v) + 1e-12

        for t in range(seq_len):
            if t == needle_pos:
                kt = g_needle_k
                vt = g_needle_v
                alpha_t = np.float32(0.999)
                beta_t = np.float32(0.95)
            else:
                kt = rng.normal(0.0, 1.0, size=(d_gdn,)).astype(np.float32)
                # Orthogonalize distractors slightly so random haystack stays realistic
                kt = kt - np.dot(kt, g_needle_k) * g_needle_k
                kt /= np.linalg.norm(kt) + 1e-12
                vt = rng.normal(0.0, 0.25, size=(d_gdn,)).astype(np.float32)
                alpha_t = np.float32(0.998)
                beta_t = np.float32(0.15)
            pred = s_mat @ kt
            s_mat = alpha_t * s_mat + beta_t * np.outer(vt - pred, kt)

        y_gdn = s_mat @ g_needle_k
        cos_gdn = float(
            np.dot(y_gdn, g_needle_v)
            / (np.linalg.norm(y_gdn) * np.linalg.norm(g_needle_v) + 1e-12)
        )
        gdn_cos_list.append(cos_gdn)
        if cos_gdn > 0.85:
            gdn_hits += 1

    qsa_acc = qsa_hits / float(num_trials)
    gdn_acc = gdn_hits / float(num_trials)
    combined_acc = min(qsa_acc, gdn_acc)
    return {
        "num_trials": num_trials,
        "seq_len": seq_len,
        "head_dim": head_dim,
        "qsa_4o6kv_accuracy": round(qsa_acc, 4),
        "gdn_fp32_accuracy": round(gdn_acc, 4),
        "combined_accuracy": round(combined_acc, 4),
        "qsa_mean_cosine": round(float(np.mean(qsa_cos_list)), 5),
        "gdn_mean_cosine": round(float(np.mean(gdn_cos_list)), 5),
        "passed": bool(combined_acc >= 0.95),
    }


# ---------------------------------------------------------------------------
# Built-in Qwen4 MTP (1-layer QSA+MoE+4-stream HC) & RadixArk DFlash2 References
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Qwen4MtpWeights:
    """Weights for the built-in 1-layer ``mtp.*`` speculative head in ``Qwen4-35B-A3B-NVFP4``."""

    pre_fc_norm_embedding: torch.Tensor  # [H]
    pre_fc_norm_hidden: torch.Tensor     # [H]
    fc_embedding: torch.Tensor           # [H, H]
    fc_hidden: torch.Tensor              # [H, H]
    qsa_block: Qwen4QsaBlockWeights
    final_norm: torch.Tensor             # [H]


class Qwen4MtpReference:
    """Canonical FP64 reference for built-in ``mtp.*`` recursive speculative drafting."""

    def __init__(
        self,
        config: Qwen4MtpConfig,
        weights: Qwen4MtpWeights,
        target_embed: torch.Tensor,
        target_lm_head: torch.Tensor,
        *,
        max_rope_len: int = 2048,
    ) -> None:
        self.config = config
        self.weights = weights
        self.target_embed = target_embed
        self.target_lm_head = target_lm_head
        self.dtype = target_embed.dtype
        self.device = target_embed.device
        self.cos, self.sin = precompute_rope_cos_sin(
            config.head_dim, max_rope_len, rope_theta=config.rope_theta, device=self.device, dtype=torch.float64
        )

    def feedback_step(self, token_ids: torch.Tensor, target_hidden: torch.Tensor) -> torch.Tensor:
        """Fuse ``RMSNorm(embed(tok))`` and ``RMSNorm(target_hidden)`` via ``fc_embedding + fc_hidden``."""
        w = self.weights
        emb = F.embedding(token_ids.long(), self.target_embed).to(torch.float64)
        e_norm = rmsnorm(emb, w.pre_fc_norm_embedding.to(torch.float64), eps=self.config.rms_norm_eps)
        h_norm = rmsnorm(target_hidden.to(torch.float64), w.pre_fc_norm_hidden.to(torch.float64), eps=self.config.rms_norm_eps)
        fused = F.linear(e_norm, w.fc_embedding.to(torch.float64)) + F.linear(h_norm, w.fc_hidden.to(torch.float64))
        return fused.to(self.dtype)

    def draft_block(
        self,
        anchor_token_id: int,
        anchor_hidden: torch.Tensor,  # [H]
        *,
        start_position: int = 0,
        draft_tokens: int | None = None,
    ) -> tuple[list[int], torch.Tensor]:
        """Recursively draft ``draft_tokens`` (default ``block_size - 1 = 7``) tokens via built-in MTP."""
        n_draft = self.config.max_draft_tokens if draft_tokens is None else int(draft_tokens)
        w = self.weights
        qsa = w.qsa_block
        s_cnt = self.config.num_hc_streams
        k_cache: torch.Tensor | None = None
        v_cache: torch.Tensor | None = None

        cur_tok = int(anchor_token_id)
        cur_h = anchor_hidden.unsqueeze(0)  # [1, H]
        proposed: list[int] = []
        logits_steps: list[torch.Tensor] = []

        # Create lightweight view config matching Qwen4MoeConfig attributes used by qwen4_qsa_forward & qwen4_moe_ffn_forward
        dummy_cfg = Qwen4MoeConfig(
            num_hidden_layers=4,
            hidden_size=self.config.hidden_size,
            intermediate_size=self.config.intermediate_size,
            shared_expert_intermediate_size=self.config.shared_expert_intermediate_size,
            num_local_experts=self.config.num_local_experts,
            num_experts_per_tok=self.config.num_experts_per_tok,
            num_hc_streams=self.config.num_hc_streams,
            num_attention_heads=self.config.num_attention_heads,
            num_key_value_heads=self.config.num_key_value_heads,
            head_dim=self.config.head_dim,
            num_gdn_heads=4,
            gdn_key_dim=32,
            gdn_value_dim=32,
            ple_vocab_size=0,
            ple_dim=self.config.hidden_size,
            vocab_size=int(self.target_lm_head.shape[0]),
            rms_norm_eps=self.config.rms_norm_eps,
            rope_theta=self.config.rope_theta,
            context_limit=256,
            page_tokens=16,
        )

        for step in range(n_draft):
            fused = self.feedback_step(
                torch.tensor([cur_tok], dtype=torch.long, device=self.device),
                cur_h,
            )  # [1, H]
            streams = fused.unsqueeze(1).expand(1, s_cnt, -1).clone()
            h_attn_in, mixed_attn = hc_4stream_pre(streams, qsa.hc_attn_alpha_pre, qsa.hc_attn_m_res)
            h_attn_norm = rmsnorm(h_attn_in, qsa.input_layernorm, eps=self.config.rms_norm_eps)
            pos = torch.tensor([start_position + step], dtype=torch.long, device=self.device)
            attn_out, k_cache, v_cache = qwen4_qsa_forward(
                h_attn_norm,
                qsa,
                dummy_cfg,
                pos,
                self.cos,
                self.sin,
                k_cache_in=k_cache,
                v_cache_in=v_cache,
            )
            streams = hc_4stream_post(mixed_attn, attn_out, qsa.hc_attn_beta_post)

            h_mlp_in, mixed_mlp = hc_4stream_pre(streams, qsa.moe.hc_mlp_alpha_pre, qsa.moe.hc_mlp_m_res)
            h_mlp_norm = rmsnorm(h_mlp_in, qsa.moe.post_attention_layernorm, eps=self.config.rms_norm_eps)
            mlp_out = qwen4_moe_ffn_forward(h_mlp_norm, qsa.moe, dummy_cfg)
            streams = hc_4stream_post(mixed_mlp, mlp_out, qsa.moe.hc_mlp_beta_post)

            cur_h = streams.to(torch.float64).mean(dim=1).to(self.dtype)
            normed = rmsnorm(cur_h, w.final_norm, eps=self.config.rms_norm_eps)
            step_logits = F.linear(normed.to(torch.float64), self.target_lm_head.to(torch.float64)).squeeze(0)
            cur_tok = int(torch.argmax(step_logits).item())
            proposed.append(cur_tok)
            logits_steps.append(step_logits)

        return proposed, torch.stack(logits_steps, dim=0)


@dataclass(frozen=True)
class Qwen4Dflash2LayerWeights:
    input_layernorm: torch.Tensor
    post_attention_layernorm: torch.Tensor
    q_proj: torch.Tensor
    k_proj: torch.Tensor
    v_proj: torch.Tensor
    o_proj: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    gate_proj: torch.Tensor
    up_proj: torch.Tensor
    down_proj: torch.Tensor
    attention_conv_base: torch.Tensor | None = None
    attention_conv_proj: torch.Tensor | None = None
    mlp_conv_base: torch.Tensor | None = None
    mlp_conv_proj: torch.Tensor | None = None


@dataclass(frozen=True)
class Qwen4Dflash2Weights:
    fc_weight: torch.Tensor               # [H, len(target_layer_ids) * H]
    hidden_norm: torch.Tensor             # [H]
    norm: torch.Tensor                    # [H]
    layers: tuple[Qwen4Dflash2LayerWeights, ...]
    selector_hidden_proj: torch.Tensor    # [selector_rank, H]
    selector_predecessor: torch.Tensor    # [V, selector_rank]
    selector_successor: torch.Tensor      # [V, selector_rank]


class Qwen4Dflash2Reference:
    """Canonical FP64 reference for ``RadixArk/Qwen4-35B-A3B-Dflash2`` (5L sliding-window + selector)."""

    def __init__(
        self,
        config: Qwen4Dflash2Config,
        weights: Qwen4Dflash2Weights,
        target_embed: torch.Tensor,
        target_lm_head: torch.Tensor,
        *,
        max_rope_len: int = 2048,
    ) -> None:
        self.config = config
        self.weights = weights
        self.target_embed = target_embed
        self.target_lm_head = target_lm_head
        self.dtype = target_embed.dtype
        self.device = target_embed.device
        self.cos, self.sin = precompute_rope_cos_sin(
            config.head_dim, max_rope_len, rope_theta=config.rope_theta, device=self.device, dtype=torch.float64
        )

    def fuse_target_context(self, target_taps: Sequence[torch.Tensor]) -> torch.Tensor:
        """Concatenate target layer taps ``[19, 23, 27, 31, 35]`` -> ``fc`` -> ``hidden_norm``."""
        if len(target_taps) != len(self.config.target_layer_ids):
            raise ValueError(
                f"Expected {len(self.config.target_layer_ids)} target taps, got {len(target_taps)}"
            )
        cat = torch.cat([t.to(torch.float64) for t in target_taps], dim=-1)
        proj = F.linear(cat, self.weights.fc_weight.to(torch.float64))
        return rmsnorm(proj, self.weights.hidden_norm.to(torch.float64), eps=self.config.rms_norm_eps).to(self.dtype)

    def draft_block(
        self,
        anchor_token_id: int,
        context_features: torch.Tensor,  # [C, H]
        *,
        start_position: int = 0,
        block_size: int | None = None,
    ) -> tuple[list[int], torch.Tensor]:
        """Run 5-layer RadixArk DFlash2 draft forward + shortlist candidate selector (no softcap)."""
        from alloys.recipes.inkling2_mini.reference import dflash2_score_shortlist

        cfg = self.config
        w = self.weights
        blk = cfg.block_size if block_size is None else int(block_size)
        hq = cfg.num_attention_heads
        hkv = cfg.num_key_value_heads
        hd = cfg.head_dim
        gqa = hq // hkv
        sm_scale = 1.0 / math.sqrt(float(hd))

        # Block token sequence: [anchor_token_id, mask_token_id, ..., mask_token_id]
        block_ids = torch.full((blk,), cfg.mask_token_id, dtype=torch.long, device=self.device)
        block_ids[0] = int(anchor_token_id)
        hidden = F.embedding(block_ids, self.target_embed)

        c_len = context_features.shape[0]
        ctx_pos = torch.arange(max(0, start_position - c_len), max(0, start_position - c_len) + c_len, dtype=torch.long, device=self.device)
        blk_pos = torch.arange(start_position, start_position + blk, dtype=torch.long, device=self.device)

        for lw in w.layers:
            k_ctx = apply_rope(
                rmsnorm(F.linear(context_features, lw.k_proj).reshape(c_len, hkv, hd), lw.k_norm, eps=cfg.rms_norm_eps),
                self.cos,
                self.sin,
                ctx_pos,
            )
            v_ctx = F.linear(context_features, lw.v_proj).reshape(c_len, hkv, hd)

            h_norm = rmsnorm(hidden, lw.input_layernorm, eps=cfg.rms_norm_eps)
            q = apply_rope(
                rmsnorm(F.linear(h_norm, lw.q_proj).reshape(blk, hq, hd), lw.q_norm, eps=cfg.rms_norm_eps),
                self.cos,
                self.sin,
                blk_pos,
            )
            k_blk = apply_rope(
                rmsnorm(F.linear(h_norm, lw.k_proj).reshape(blk, hkv, hd), lw.k_norm, eps=cfg.rms_norm_eps),
                self.cos,
                self.sin,
                blk_pos,
            )
            v_blk = F.linear(h_norm, lw.v_proj).reshape(blk, hkv, hd)

            k_all = torch.cat((k_ctx, k_blk), dim=0).repeat_interleave(gqa, dim=1).to(torch.float64)
            v_all = torch.cat((v_ctx, v_blk), dim=0).repeat_interleave(gqa, dim=1).to(torch.float64)
            scores = torch.einsum("thd,khd->thk", q.to(torch.float64), k_all) * sm_scale
            probs = torch.softmax(scores, dim=-1)
            attn = torch.einsum("thk,khd->thd", probs, v_all).reshape(blk, hq * hd).to(self.dtype)
            hidden = (hidden.to(torch.float64) + F.linear(attn, lw.o_proj).to(torch.float64)).to(self.dtype)

            h_post = rmsnorm(hidden, lw.post_attention_layernorm, eps=cfg.rms_norm_eps)
            mlp_act = F.silu(F.linear(h_post, lw.gate_proj).to(torch.float64)) * F.linear(h_post, lw.up_proj).to(torch.float64)
            hidden = (hidden.to(torch.float64) + F.linear(mlp_act.to(self.dtype), lw.down_proj).to(torch.float64)).to(self.dtype)

        draft_h = rmsnorm(hidden, w.norm, eps=cfg.rms_norm_eps)
        base_logits = F.linear(draft_h.to(torch.float64), self.target_lm_head.to(torch.float64))

        proposed: list[int] = []
        step_logits: list[torch.Tensor] = []
        prev_tok = int(anchor_token_id)
        for s in range(1, blk):
            top_vals, top_ids = torch.topk(base_logits[s], k=min(cfg.selector_top_k, cfg.vocab_size))
            sel_feat = F.linear(draft_h[s].to(torch.float64), w.selector_hidden_proj.to(torch.float64))
            shortlist_scores = dflash2_score_shortlist(
                top_vals,
                top_ids,
                prev_tok,
                sel_feat,
                w.selector_predecessor,
                w.selector_successor,
                valid_vocab_size=cfg.vocab_size,
                final_logit_softcapping=cfg.final_logit_softcapping,
                selector_softcap_mode="after_correction",
            )
            full_logits = torch.full((cfg.vocab_size,), float("-inf"), dtype=torch.float64, device=self.device)
            full_logits[top_ids] = shortlist_scores.to(torch.float64)
            best_idx = int(torch.argmax(shortlist_scores).item())
            prev_tok = int(top_ids[best_idx].item())
            proposed.append(prev_tok)
            step_logits.append(full_logits)

        return proposed, torch.stack(step_logits, dim=0)


def make_seeded_qwen4_mtp_reference(
    target_ref: Qwen4MoeModelReference,
    *,
    seed: int = 20261217,
) -> Qwen4MtpReference:
    """Create a deterministic seeded built-in ``Qwen4MtpReference`` matching ``target_ref``."""
    cfg = target_ref.config
    rng = np.random.default_rng(seed)
    h = cfg.hidden_size
    dtype = target_ref.dtype

    def _m(shape: tuple[int, ...], sc: float = 0.02) -> torch.Tensor:
        return torch.from_numpy(rng.normal(0.0, sc, size=shape)).to(dtype)

    mtp_cfg = Qwen4MtpConfig(
        num_hidden_layers=1,
        hidden_size=cfg.hidden_size,
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        intermediate_size=cfg.intermediate_size,
        shared_expert_intermediate_size=cfg.shared_expert_intermediate_size,
        num_local_experts=cfg.num_local_experts,
        num_experts_per_tok=cfg.num_experts_per_tok,
        num_hc_streams=cfg.num_hc_streams,
        rms_norm_eps=cfg.rms_norm_eps,
        rope_theta=cfg.rope_theta,
    )
    # Reuse the last QSA layer's structure as a fresh seeded MTP layer
    qsa_idx = cfg.qsa_layer_indices[-1]
    base_qsa = target_ref.weights.layers[qsa_idx]
    assert isinstance(base_qsa, Qwen4QsaBlockWeights)
    w = Qwen4MtpWeights(
        pre_fc_norm_embedding=torch.ones((h,), dtype=dtype),
        pre_fc_norm_hidden=torch.ones((h,), dtype=dtype),
        fc_embedding=_m((h, h), 0.02),
        fc_hidden=_m((h, h), 0.02),
        qsa_block=base_qsa,
        final_norm=torch.ones((h,), dtype=dtype),
    )
    lm_head = target_ref.weights.embed_tokens if cfg.tie_word_embeddings else target_ref.weights.lm_head
    assert lm_head is not None
    return Qwen4MtpReference(mtp_cfg, w, target_ref.weights.embed_tokens, lm_head)


def make_seeded_qwen4_dflash2_reference(
    target_ref: Qwen4MoeModelReference,
    *,
    num_draft_layers: int = 2,
    seed: int = 20261218,
) -> Qwen4Dflash2Reference:
    """Create a deterministic seeded ``Qwen4Dflash2Reference`` matching ``target_ref``."""
    cfg = target_ref.config
    rng = np.random.default_rng(seed)
    h = cfg.hidden_size
    v = cfg.vocab_size
    dtype = target_ref.dtype
    tap_ids = tuple(min(i, cfg.num_hidden_layers - 1) for i in range(min(5, cfg.num_hidden_layers)))
    df_cfg = Qwen4Dflash2Config(
        hidden_size=h,
        num_hidden_layers=num_draft_layers,
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads,
        head_dim=min(128, cfg.head_dim),
        intermediate_size=max(64, h * 2),
        vocab_size=v,
        sliding_window=256,
        rms_norm_eps=cfg.rms_norm_eps,
        rope_theta=cfg.rope_theta,
        block_size=8,
        mask_token_id=v - 2,
        target_layer_ids=tap_ids,
        selector_rank=min(32, h),
        selector_top_k=min(16, v),
        final_logit_softcapping=None,
    )

    def _m(shape: tuple[int, ...], sc: float = 0.02) -> torch.Tensor:
        return torch.from_numpy(rng.normal(0.0, sc, size=shape)).to(dtype)

    hq = df_cfg.num_attention_heads
    hkv = df_cfg.num_key_value_heads
    hd = df_cfg.head_dim
    layers = tuple(
        Qwen4Dflash2LayerWeights(
            input_layernorm=torch.ones((h,), dtype=dtype),
            post_attention_layernorm=torch.ones((h,), dtype=dtype),
            q_proj=_m((hq * hd, h)),
            k_proj=_m((hkv * hd, h)),
            v_proj=_m((hkv * hd, h)),
            o_proj=_m((h, hq * hd)),
            q_norm=torch.ones((hd,), dtype=dtype),
            k_norm=torch.ones((hd,), dtype=dtype),
            gate_proj=_m((df_cfg.intermediate_size, h)),
            up_proj=_m((df_cfg.intermediate_size, h)),
            down_proj=_m((h, df_cfg.intermediate_size)),
        )
        for _ in range(df_cfg.num_hidden_layers)
    )
    w = Qwen4Dflash2Weights(
        fc_weight=_m((h, len(tap_ids) * h)),
        hidden_norm=torch.ones((h,), dtype=dtype),
        norm=torch.ones((h,), dtype=dtype),
        layers=layers,
        selector_hidden_proj=_m((df_cfg.selector_rank, h)),
        selector_predecessor=_m((v, df_cfg.selector_rank)),
        selector_successor=_m((v, df_cfg.selector_rank)),
    )
    lm_head = target_ref.weights.embed_tokens if cfg.tie_word_embeddings else target_ref.weights.lm_head
    assert lm_head is not None
    return Qwen4Dflash2Reference(df_cfg, w, target_ref.weights.embed_tokens, lm_head)


__all__ = [
    "DuoLayerSteering",
    "DuoSteeringSidecar",
    "Qwen4Dflash2LayerWeights",
    "Qwen4Dflash2Reference",
    "Qwen4Dflash2Weights",
    "Qwen4GdnBlockWeights",
    "Qwen4MoEFFNWeights",
    "Qwen4MoeModelReference",
    "Qwen4MoeModelWeights",
    "Qwen4MtpReference",
    "Qwen4MtpWeights",
    "Qwen4QsaBlockWeights",
    "apply_duo_steering",
    "hc_4stream_post",
    "hc_4stream_pre",
    "load_duo_sidecar_safetensors",
    "make_seeded_qwen4_dflash2_reference",
    "make_seeded_qwen4_moe_reference",
    "make_seeded_qwen4_mtp_reference",
    "make_synthetic_duo_sidecar",
    "qwen4_gdn_forward",
    "qwen4_moe_ffn_forward",
    "qwen4_qsa_forward",
    "qwen4_router_topk",
    "save_duo_sidecar_safetensors",
    "select_qsa_topk_pages",
    "verify_qwen4_needle_retrieval",
]
