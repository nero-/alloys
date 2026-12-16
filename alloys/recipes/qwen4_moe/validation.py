"""Strict ``config.json``, FP32 GDN ``S_t`` law, and DUO sidecar validators for ``qwen4_moe``.

Enforces every Rung 2 ``Qwen/Qwen4-35B-A3B`` contract:
1. ``model_type == "qwen4_moe"`` and ``"Qwen4MoeForCausalLM"`` architecture check.
2. Exact 3:1 hybrid cadence: 3 GDN linear-attention layers per 1 QSA sparse-attention
   layer (layers ``3, 7, 11, ..., L-1`` are QSA), 256E/top-8 + 1 shared expert,
   4-stream Hyper-Connections, and ``D = 256`` QSA attention.
3. **Strict FP32/BF16 GDN ``S_t`` law (``report.md §1.2`` / ``S35``):** rejects any
   attempt to quantize GDN recurrent state ``S_t`` below BF16 (e.g., 4-bit, FP8, INT8).
4. **Locked ``jmni-cortex`` / ``WARMIND`` DUO sidecar compatibility (``report.md §4.1–§4.2``):**
   - Whitelists ``"jmni-cortex-duo-steering-sidecar"``,
     ``"warmind-qwen4-duo-steering-sidecar"``, and ``"flare-runtime-steering-v1/v2/v3"``.
   - Leaves scalar ``strength >= 0`` uncapped (supporting ``orth4c`` overshoot ``~4.6``).
   - Restricts steering targets strictly to attention outputs (``self_attn.o_proj`` on
     QSA layers, ``linear_attn.out_proj`` on GDN layers — NEVER routed MoE experts,
     routers, norms, embeddings, PLE, or MTP!).
   - Composes orthogonally under rotation ``Q`` via offline FP64 ``B_tilde = B @ Q.T``
     and fails closed if non-unit ``attn_row_gain`` meets a ``Q``-rotated stream.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from alloys.recipes.qwen3_dense.validation import (
    ConfigValidationError,
    QuantContractError,
    StrideContractError,
)
from alloys.recipes.qwen4_moe.spec import (
    ALLOWED_DUO_SIDECAR_FORMATS,
    QWEN4_35B_A3B_GEOMETRY,
    VALID_GDN_STATE_PRECISIONS,
    VALID_QWEN4_LAYER_TYPES,
    Qwen4MoeConfig,
    default_qwen4_layer_types,
)

FORBIDDEN_STEERING_TARGET_SUBSTRINGS: tuple[str, ...] = (
    "mlp.experts",
    "experts.",
    "router",
    "gate_proj",
    "up_proj",
    "down_proj",
    "layernorm",
    "rms_norm",
    "embed_tokens",
    "lm_head",
    "ple",
    "engram",
    "mtp",
    "vision",
)

ALLOWED_QWEN4_STEERING_TARGETS: frozenset[str] = frozenset(
    {
        "self_attn.o_proj",
        "linear_attn.out_proj",
    }
)


class GdnStatePrecisionError(QuantContractError):
    """Raised when a configuration attempts to quantize GDN recurrent state ``S_t`` below BF16."""


class DuoSidecarCompatibilityError(QuantContractError):
    """Raised when a DUO steering sidecar violates Qwen4 / jmni-cortex / WARMIND invariants."""


def validate_gdn_state_precision(precision: str) -> str:
    """Enforce the GDN ``S_t`` precision law: ONLY ``'fp32'`` or ``'bf16'`` are legal.

    Rejects 4-bit (``fp4``, ``int4``, ``4o6``, ``mxfp4``) and 8-bit (``fp8``, ``int8``)
    GDN recurrent states per ``report.md §1.2`` / ``S35``.
    """
    norm = str(precision).strip().lower()
    if norm not in VALID_GDN_STATE_PRECISIONS:
        raise GdnStatePrecisionError(
            f"Refusing GDN recurrent state S_t precision {precision!r}: GDN S_t MUST remain "
            f"FP32 or BF16 (never 4-bit or uncompensated 8-bit; report.md §1.2 / S35)."
        )
    return norm


def validate_qwen4_moe_config(
    config_dict: Mapping[str, Any],
    *,
    context_limit: int = 32_768,
    page_tokens: int = 64,
    require_3_to_1_hybrid: bool = True,
    require_d256: bool = True,
    require_4stream_hc: bool = True,
    require_qwen4_35b_exact: bool = False,
) -> Qwen4MoeConfig:
    """Strictly validate a HuggingFace ``config.json`` mapping for ``qwen4_moe``."""
    model_type = config_dict.get("model_type")
    if model_type != "qwen4_moe":
        raise ConfigValidationError(
            f"qwen4_moe requires model_type == 'qwen4_moe', got {model_type!r}"
        )

    architectures = config_dict.get("architectures")
    if architectures is not None:
        if (
            not isinstance(architectures, (list, tuple))
            or "Qwen4MoeForCausalLM" not in architectures
        ):
            raise ConfigValidationError(
                f"qwen4_moe requires 'Qwen4MoeForCausalLM' in architectures, got {architectures!r}"
            )

    required_int_fields = (
        "num_hidden_layers",
        "hidden_size",
        "intermediate_size",
        "num_local_experts",
        "num_experts_per_tok",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "vocab_size",
    )
    missing = [k for k in required_int_fields if k not in config_dict]
    if missing:
        raise ConfigValidationError(f"Missing required qwen4_moe config.json fields: {missing}")

    def _req_pos_int(key: str) -> int:
        val = config_dict[key]
        if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
            raise ConfigValidationError(
                f"Config field {key!r} must be a positive int, got {val!r}"
            )
        return val

    num_hidden_layers = _req_pos_int("num_hidden_layers")
    hidden_size = _req_pos_int("hidden_size")
    intermediate_size = _req_pos_int("intermediate_size")
    num_local_experts = _req_pos_int("num_local_experts")
    num_experts_per_tok = _req_pos_int("num_experts_per_tok")
    num_attention_heads = _req_pos_int("num_attention_heads")
    num_key_value_heads = _req_pos_int("num_key_value_heads")
    head_dim = _req_pos_int("head_dim")
    vocab_size = _req_pos_int("vocab_size")

    if num_experts_per_tok > num_local_experts:
        raise ConfigValidationError(
            f"num_experts_per_tok ({num_experts_per_tok}) exceeds "
            f"num_local_experts ({num_local_experts})"
        )
    if num_attention_heads % num_key_value_heads != 0:
        raise ConfigValidationError(
            f"num_attention_heads ({num_attention_heads}) not divisible by "
            f"num_key_value_heads ({num_key_value_heads})"
        )
    if require_d256 and head_dim != 256:
        raise ConfigValidationError(
            f"Qwen4 QSA requires head_dim == 256, got {head_dim}"
        )
    if head_dim % 16 != 0:
        raise ConfigValidationError(f"QSA 4o6kv requires head_dim % 16 == 0, got {head_dim}")

    shared_intermediate = int(
        config_dict.get("shared_expert_intermediate_size", 2 * intermediate_size)
    )
    for dim_name, dim_val in (
        ("hidden_size", hidden_size),
        ("intermediate_size", intermediate_size),
        ("shared_expert_intermediate_size", shared_intermediate),
    ):
        if dim_val <= 0 or dim_val % 32 != 0:
            raise ConfigValidationError(
                f"Metal 4 contract requires {dim_name} % 32 == 0, got {dim_val}"
            )

    num_hc_streams = int(config_dict.get("num_hc_streams", 4))
    if require_4stream_hc and num_hc_streams != 4:
        raise ConfigValidationError(
            f"Qwen4 requires 4-stream Hyper-Connections (num_hc_streams == 4), got {num_hc_streams}"
        )

    gdn_ratio = int(config_dict.get("gdn_ratio", 3))
    if require_3_to_1_hybrid and gdn_ratio != 3:
        raise ConfigValidationError(
            f"Qwen4 requires 3:1 GDN+QSA hybrid cadence (gdn_ratio == 3), got {gdn_ratio}"
        )

    raw_state_prec = config_dict.get("gdn_state_precision", "fp32")
    gdn_state_precision = validate_gdn_state_precision(str(raw_state_prec))

    raw_layer_types = config_dict.get("layer_types")
    if raw_layer_types is None:
        if num_hidden_layers % (gdn_ratio + 1) != 0:
            raise ConfigValidationError(
                f"num_hidden_layers ({num_hidden_layers}) must be a multiple of "
                f"gdn_ratio + 1 ({gdn_ratio + 1}) for 3:1 GDN+QSA hybrid"
            )
        layer_types = default_qwen4_layer_types(num_hidden_layers, gdn_ratio=gdn_ratio)
    else:
        if not isinstance(raw_layer_types, (list, tuple)):
            raise ConfigValidationError(
                f"layer_types must be a list/tuple, got {type(raw_layer_types).__name__}"
            )
        if len(raw_layer_types) != num_hidden_layers:
            raise ConfigValidationError(
                f"layer_types length ({len(raw_layer_types)}) != num_hidden_layers ({num_hidden_layers})"
            )
        norm_map = {
            "gdn": "gdn",
            "linear_attention": "gdn",
            "gated_deltanet": "gdn",
            "qsa": "qsa",
            "full_attention": "qsa",
            "sparse_attention": "qsa",
        }
        parsed_types: list[str] = []
        for t in raw_layer_types:
            key = str(t).strip().lower()
            if key not in norm_map:
                raise ConfigValidationError(
                    f"Unsupported layer_types entry {t!r}; expected {sorted(VALID_QWEN4_LAYER_TYPES)}"
                )
            parsed_types.append(norm_map[key])
        layer_types = tuple(parsed_types)
        if require_3_to_1_hybrid:
            if num_hidden_layers % 4 != 0:
                raise ConfigValidationError(
                    f"3:1 GDN+QSA hybrid requires num_hidden_layers % 4 == 0, got {num_hidden_layers}"
                )
            expected_lt = default_qwen4_layer_types(num_hidden_layers, gdn_ratio=3)
            if layer_types != expected_lt:
                raise ConfigValidationError(
                    "Qwen4 requires 3:1 GDN+QSA hybrid pattern (layers 3, 7, 11, ... are QSA), "
                    f"got {layer_types[:8]!r}"
                )

    num_gdn_heads = int(config_dict.get("num_gdn_heads", 32))
    gdn_key_dim = int(config_dict.get("gdn_key_dim", 128))
    gdn_value_dim = int(config_dict.get("gdn_value_dim", 128))
    gdn_conv_kernel = int(config_dict.get("gdn_conv_kernel", 4))
    qsa_top_k_pages = int(config_dict.get("qsa_top_k_pages", 32))
    qsa_indexer_bytes_per_tok = int(config_dict.get("qsa_indexer_bytes_per_tok", 64))
    has_qsa_output_gate = bool(config_dict.get("has_qsa_output_gate", True))
    ple_vocab_size = int(config_dict.get("ple_vocab_size", 10_000_000))
    ple_dim = int(config_dict.get("ple_dim", hidden_size))
    ple_layer_index = int(config_dict.get("ple_layer_index", min(2, num_hidden_layers - 1)))
    rms_norm_eps = float(config_dict.get("rms_norm_eps", 1e-6))
    rope_theta = float(config_dict.get("rope_theta", 1_000_000.0))
    max_position_embeddings = int(config_dict.get("max_position_embeddings", 262_144))
    mtp_vision_params = int(config_dict.get("mtp_vision_params", 1_500_000_000))
    tie_word_embeddings = bool(config_dict.get("tie_word_embeddings", False))

    if context_limit > max_position_embeddings:
        raise ConfigValidationError(
            f"context_limit ({context_limit}) exceeds max_position_embeddings ({max_position_embeddings})"
        )

    cfg = Qwen4MoeConfig(
        num_hidden_layers=num_hidden_layers,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        shared_expert_intermediate_size=shared_intermediate,
        num_local_experts=num_local_experts,
        num_experts_per_tok=num_experts_per_tok,
        num_hc_streams=num_hc_streams,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        qsa_top_k_pages=qsa_top_k_pages,
        qsa_indexer_bytes_per_tok=qsa_indexer_bytes_per_tok,
        has_qsa_output_gate=has_qsa_output_gate,
        num_gdn_heads=num_gdn_heads,
        gdn_key_dim=gdn_key_dim,
        gdn_value_dim=gdn_value_dim,
        gdn_conv_kernel=gdn_conv_kernel,
        gdn_ratio=gdn_ratio,
        gdn_state_precision=gdn_state_precision,
        ple_vocab_size=ple_vocab_size,
        ple_dim=ple_dim,
        ple_layer_index=ple_layer_index,
        vocab_size=vocab_size,
        rms_norm_eps=rms_norm_eps,
        rope_theta=rope_theta,
        max_position_embeddings=max_position_embeddings,
        context_limit=context_limit,
        page_tokens=page_tokens,
        mtp_vision_params=mtp_vision_params,
        layer_types=layer_types,
        tie_word_embeddings=tie_word_embeddings,
    )

    if require_qwen4_35b_exact:
        canon = QWEN4_35B_A3B_GEOMETRY
        exact = (
            cfg.num_hidden_layers == canon.num_hidden_layers
            and cfg.num_gdn_layers == 30
            and cfg.num_qsa_layers == 10
            and cfg.hidden_size == canon.hidden_size
            and cfg.intermediate_size == canon.intermediate_size
            and cfg.shared_expert_intermediate_size == canon.shared_expert_intermediate_size
            and cfg.num_local_experts == canon.num_local_experts
            and cfg.num_experts_per_tok == canon.num_experts_per_tok
            and cfg.num_hc_streams == canon.num_hc_streams
            and cfg.num_attention_heads == canon.num_attention_heads
            and cfg.num_key_value_heads == canon.num_key_value_heads
            and cfg.head_dim == canon.head_dim
            and cfg.ple_vocab_size == canon.ple_vocab_size
            and cfg.ple_dim == canon.ple_dim
            and cfg.vocab_size == canon.vocab_size
            and cfg.layer_types == canon.layer_types
        )
        if not exact:
            raise ConfigValidationError(
                f"Config does not match canonical Qwen/Qwen4-35B-A3B geometry: got {cfg}"
            )

    return cfg


def validate_steering_target_module(
    config: Qwen4MoeConfig,
    layer_idx: int,
    target_module: str,
) -> str:
    """Ensure DUO steering attaches ONLY to attention outputs (never MoE/PLE/norms/MTP)."""
    if not (0 <= layer_idx < config.num_hidden_layers):
        raise DuoSidecarCompatibilityError(
            f"Steering layer index {layer_idx} out of range [0, {config.num_hidden_layers})"
        )
    low = target_module.strip().lower()
    for bad in FORBIDDEN_STEERING_TARGET_SUBSTRINGS:
        if bad in low:
            raise DuoSidecarCompatibilityError(
                f"Refusing to attach DUO steering to forbidden target {target_module!r} "
                f"(layer {layer_idx}): steering is restricted strictly to attention outputs "
                f"('self_attn.o_proj' on QSA layers, 'linear_attn.out_proj' on GDN layers)."
            )
    expected = config.attention_output_target_name(layer_idx)
    if target_module != expected:
        raise DuoSidecarCompatibilityError(
            f"Layer {layer_idx} ({'QSA' if config.is_qsa_layer(layer_idx) else 'GDN'}) "
            f"requires steering target {expected!r}, got {target_module!r}"
        )
    return expected


def prerotate_duo_basis_fp64(basis: np.ndarray, q_matrix: np.ndarray) -> np.ndarray:
    """Exact offline FP64 orthogonal pre-rotation ``B_tilde = B @ Q.T`` (zero runtime FWHT).

    Under between-block orthogonal rotation ``h_tilde = h @ Q.T`` (``Q.T @ Q == I``),
    projecting in the rotated basis ``B_tilde = B @ Q.T`` preserves the rank-r DUO
    operator identically for any uncapped overshoot ``strength >= 0``.
    """
    b = np.asarray(basis, dtype=np.float64)
    q = np.asarray(q_matrix, dtype=np.float64)
    if b.ndim != 2 or q.ndim != 2:
        raise DuoSidecarCompatibilityError(
            f"prerotate_duo_basis_fp64 expects 2D basis [R, H] and Q [H, H], got {b.shape}, {q.shape}"
        )
    h = b.shape[1]
    if q.shape != (h, h):
        raise DuoSidecarCompatibilityError(
            f"Rotation matrix Q shape {q.shape} must be {(h, h)} to match basis {b.shape}"
        )
    if not (np.all(np.isfinite(b)) and np.all(np.isfinite(q))):
        raise DuoSidecarCompatibilityError("Basis or rotation matrix Q contains non-finite values")
    ortho_err = float(np.max(np.abs(q.T @ q - np.eye(h, dtype=np.float64))))
    if ortho_err > 1e-4:
        raise DuoSidecarCompatibilityError(
            f"Rotation matrix Q is not orthogonal (max |Q^T Q - I| = {ortho_err:.3e} > 1e-4)"
        )
    return np.ascontiguousarray((b @ q.T).astype(np.float32))


@dataclass(frozen=True, slots=True)
class ValidatedDuoSidecarSummary:
    """Summary returned after validating a ``jmni-cortex`` / ``WARMIND`` DUO sidecar."""

    format_name: str
    steered_layers: tuple[int, ...]
    max_strength: float
    rank: int
    has_non_unit_row_gain: bool
    is_q_rotated_compatible: bool
    target_map: dict[int, str]


def validate_duo_sidecar_compatibility(
    config: Qwen4MoeConfig,
    *,
    metadata: Mapping[str, str],
    layer_bases: Mapping[int, np.ndarray],
    layer_strengths: Mapping[int, float | Sequence[float]],
    layer_row_gains: Mapping[int, np.ndarray] | None = None,
    layer_targets: Mapping[int, str] | None = None,
    is_q_rotated: bool = False,
) -> ValidatedDuoSidecarSummary:
    """Strictly validate a ``jmni-cortex`` / ``WARMIND`` / Flare DUO sidecar against ``config``.

    Enforces:
    - Whitelisted ``metadata["format"]`` (including ``"jmni-cortex-duo-steering-sidecar"``
      and ``"warmind-qwen4-duo-steering-sidecar"`` alongside ``flare-runtime-steering-v1/v2/v3``).
    - Finite, nonnegative, **uncapped** scalar ``strength >= 0`` (supports ``orth4c`` overshoot ``~4.6``).
    - Orthonormal basis rows (norm within ``2e-3``, mutual ``|dot| < 2e-3``).
    - Attention-output-only targets (``self_attn.o_proj`` / ``linear_attn.out_proj``).
    - Fail-closed guard if non-unit ``attn_row_gain`` meets a ``Q``-rotated residual stream.
    """
    fmt = str(metadata.get("format", "")).strip()
    if fmt not in ALLOWED_DUO_SIDECAR_FORMATS:
        raise DuoSidecarCompatibilityError(
            f"Unsupported DUO sidecar format {fmt!r}; allowed formats: "
            f"{sorted(ALLOWED_DUO_SIDECAR_FORMATS)}"
        )

    if not layer_bases:
        raise DuoSidecarCompatibilityError("DUO sidecar contains no layer basis tensors")
    if set(layer_bases.keys()) != set(layer_strengths.keys()):
        raise DuoSidecarCompatibilityError(
            "DUO sidecar layer_bases and layer_strengths keys do not match"
        )

    max_strength = 0.0
    max_rank = 0
    has_non_unit_gain = False
    target_map: dict[int, str] = {}
    any_effective = False

    for layer_idx in sorted(layer_bases.keys()):
        if not (0 <= layer_idx < config.num_hidden_layers):
            raise DuoSidecarCompatibilityError(
                f"Sidecar layer {layer_idx} exceeds model layer count {config.num_hidden_layers}"
            )
        target_name = (
            layer_targets[layer_idx]
            if (layer_targets is not None and layer_idx in layer_targets)
            else config.attention_output_target_name(layer_idx)
        )
        target_map[layer_idx] = validate_steering_target_module(config, layer_idx, target_name)

        basis = np.asarray(layer_bases[layer_idx], dtype=np.float64)
        if basis.ndim == 1:
            basis = basis[None, :]
        if basis.ndim != 2 or basis.shape[1] != config.hidden_size:
            raise DuoSidecarCompatibilityError(
                f"Layer {layer_idx} basis shape {basis.shape} must be [R, {config.hidden_size}]"
            )
        if not (1 <= basis.shape[0] <= 3):
            raise DuoSidecarCompatibilityError(
                f"Layer {layer_idx} basis rank {basis.shape[0]} must be in 1..=3"
            )
        if not np.all(np.isfinite(basis)):
            raise DuoSidecarCompatibilityError(f"Layer {layer_idx} basis contains non-finite values")
        max_rank = max(max_rank, int(basis.shape[0]))

        nz_rows = 0
        for r in range(basis.shape[0]):
            rn = float(np.linalg.norm(basis[r]))
            if rn > 0.0:
                if abs(rn - 1.0) >= 2e-3:
                    raise DuoSidecarCompatibilityError(
                        f"Layer {layer_idx} basis[{r}] norm {rn:.6f} outside 2e-3 unit tolerance"
                    )
                nz_rows += 1
        for r0 in range(basis.shape[0]):
            for r1 in range(r0 + 1, basis.shape[0]):
                dot = float(abs(np.dot(basis[r0], basis[r1])))
                if dot >= 2e-3:
                    raise DuoSidecarCompatibilityError(
                        f"Layer {layer_idx} basis rows ({r0}, {r1}) not orthogonal (|dot|={dot:.6f})"
                    )

        raw_s = layer_strengths[layer_idx]
        if isinstance(raw_s, (int, float, np.floating, np.integer)):
            s_vals = [float(raw_s)]
        else:
            s_vals = [float(x) for x in raw_s]
            if len(s_vals) != basis.shape[0]:
                raise DuoSidecarCompatibilityError(
                    f"Layer {layer_idx} vector strength len {len(s_vals)} != basis rank {basis.shape[0]}"
                )
        for sv in s_vals:
            if not math.isfinite(sv) or sv < 0.0:
                raise DuoSidecarCompatibilityError(
                    f"Layer {layer_idx} strength must be finite and >= 0.0 (got {sv})"
                )
            max_strength = max(max_strength, sv)
        if any(sv > 0.0 for sv in s_vals):
            if nz_rows == 0:
                raise DuoSidecarCompatibilityError(
                    f"Layer {layer_idx} has positive strength with all-zero basis"
                )
            any_effective = True

        if layer_row_gains is not None and layer_idx in layer_row_gains:
            g = np.asarray(layer_row_gains[layer_idx], dtype=np.float64)
            if g.shape != (config.hidden_size,):
                raise DuoSidecarCompatibilityError(
                    f"Layer {layer_idx} attn_row_gain shape {g.shape} != ({config.hidden_size},)"
                )
            if not np.all(np.isfinite(g)):
                raise DuoSidecarCompatibilityError(
                    f"Layer {layer_idx} attn_row_gain contains non-finite values"
                )
            if float(np.max(np.abs(g - 1.0))) > 1e-6:
                has_non_unit_gain = True
                if is_q_rotated:
                    raise DuoSidecarCompatibilityError(
                        f"Fail-closed: layer {layer_idx} has non-unit attn_row_gain on a "
                        f"Q-rotated residual stream (diagonal gain does not commute with Q; "
                        f"use qwen_rank2 or unit gain = 1.0)."
                    )

    if not any_effective:
        raise DuoSidecarCompatibilityError(
            "DUO sidecar must contain at least one positive-strength layer with non-zero basis"
        )

    return ValidatedDuoSidecarSummary(
        format_name=fmt,
        steered_layers=tuple(sorted(layer_bases.keys())),
        max_strength=max_strength,
        rank=max_rank,
        has_non_unit_row_gain=has_non_unit_gain,
        is_q_rotated_compatible=(not has_non_unit_gain),
        target_map=target_map,
    )


__all__ = [
    "ALLOWED_QWEN4_STEERING_TARGETS",
    "FORBIDDEN_STEERING_TARGET_SUBSTRINGS",
    "ConfigValidationError",
    "DuoSidecarCompatibilityError",
    "GdnStatePrecisionError",
    "QuantContractError",
    "StrideContractError",
    "ValidatedDuoSidecarSummary",
    "prerotate_duo_basis_fp64",
    "validate_duo_sidecar_compatibility",
    "validate_gdn_state_precision",
    "validate_qwen4_moe_config",
    "validate_steering_target_module",
]
