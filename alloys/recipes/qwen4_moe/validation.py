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

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open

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
    Qwen4Dflash2Config,
    Qwen4MoeConfig,
    Qwen4MtpConfig,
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
    context_limit: int | None = 32_768,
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
    allowed_archs = {"Qwen4MoeForCausalLM", "Qwen4MoeForConditionalGeneration"}
    if architectures is not None:
        if (
            not isinstance(architectures, (list, tuple))
            or not any(a in allowed_archs for a in architectures)
        ):
            raise ConfigValidationError(
                f"qwen4_moe requires 'Qwen4MoeForCausalLM' or 'Qwen4MoeForConditionalGeneration' "
                f"in architectures, got {architectures!r}"
            )

    # Support both flat config.json dicts and real HF nested text_config (nvidia/Qwen4-35B-A3B-NVFP4)
    text_cfg: Mapping[str, Any] = (
        config_dict["text_config"]
        if isinstance(config_dict.get("text_config"), Mapping)
        else config_dict
    )

    def _lookup_alias(*keys: str) -> tuple[bool, Any]:
        for k in keys:
            if k in text_cfg:
                return True, text_cfg[k]
            if k in config_dict:
                return True, config_dict[k]
        return False, None

    required_field_groups: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("num_hidden_layers", ("num_hidden_layers",)),
        ("hidden_size", ("hidden_size",)),
        ("intermediate_size", ("intermediate_size", "moe_intermediate_size")),
        ("num_local_experts", ("num_local_experts", "num_experts")),
        ("num_experts_per_tok", ("num_experts_per_tok",)),
        ("num_attention_heads", ("num_attention_heads",)),
        ("num_key_value_heads", ("num_key_value_heads",)),
        ("head_dim", ("head_dim",)),
        ("vocab_size", ("vocab_size",)),
    )
    missing = [name for name, aliases in required_field_groups if not _lookup_alias(*aliases)[0]]
    if missing:
        raise ConfigValidationError(f"Missing required qwen4_moe config.json fields: {missing}")

    def _req_pos_int(name: str, *aliases: str) -> int:
        found, val = _lookup_alias(*aliases)
        assert found
        if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
            raise ConfigValidationError(
                f"Config field {name!r} must be a positive int, got {val!r}"
            )
        return val

    num_hidden_layers = _req_pos_int("num_hidden_layers", "num_hidden_layers")
    hidden_size = _req_pos_int("hidden_size", "hidden_size")
    intermediate_size = _req_pos_int("intermediate_size", "intermediate_size", "moe_intermediate_size")
    num_local_experts = _req_pos_int("num_local_experts", "num_local_experts", "num_experts")
    num_experts_per_tok = _req_pos_int("num_experts_per_tok", "num_experts_per_tok")
    num_attention_heads = _req_pos_int("num_attention_heads", "num_attention_heads")
    num_key_value_heads = _req_pos_int("num_key_value_heads", "num_key_value_heads")
    head_dim = _req_pos_int("head_dim", "head_dim")
    vocab_size = _req_pos_int("vocab_size", "vocab_size")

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

    has_sh, sh_raw = _lookup_alias("shared_expert_intermediate_size")
    shared_intermediate = int(sh_raw) if has_sh and sh_raw is not None else 2 * intermediate_size
    for dim_name, dim_val in (
        ("hidden_size", hidden_size),
        ("intermediate_size", intermediate_size),
        ("shared_expert_intermediate_size", shared_intermediate),
    ):
        if dim_val <= 0 or dim_val % 32 != 0:
            raise ConfigValidationError(
                f"Metal 4 contract requires {dim_name} % 32 == 0, got {dim_val}"
            )

    has_hc, hc_raw = _lookup_alias("num_hc_streams", "hc_count")
    num_hc_streams = int(hc_raw) if has_hc and hc_raw is not None else 4
    if require_4stream_hc and num_hc_streams != 4:
        raise ConfigValidationError(
            f"Qwen4 requires 4-stream Hyper-Connections (num_hc_streams == 4), got {num_hc_streams}"
        )

    has_gr, gr_raw = _lookup_alias("gdn_ratio")
    has_fi, fi_raw = _lookup_alias("full_attention_interval")
    gdn_ratio = int(gr_raw) if has_gr and gr_raw is not None else (int(fi_raw) - 1 if has_fi and fi_raw is not None else 3)
    if require_3_to_1_hybrid and gdn_ratio != 3:
        raise ConfigValidationError(
            f"Qwen4 requires 3:1 GDN+QSA hybrid cadence (gdn_ratio == 3), got {gdn_ratio}"
        )

    has_sp, raw_state_prec = _lookup_alias("gdn_state_precision", "mamba_ssm_dtype")
    if not has_sp or raw_state_prec is None:
        raw_state_prec = "fp32"
    state_prec_norm = str(raw_state_prec).strip().lower()
    if state_prec_norm in ("float32", "fp32"):
        state_prec_norm = "fp32"
    elif state_prec_norm in ("bfloat16", "bf16"):
        state_prec_norm = "bf16"
    gdn_state_precision = validate_gdn_state_precision(state_prec_norm)

    _, raw_layer_types = _lookup_alias("layer_types")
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

    def _opt_int(default: int, *aliases: str) -> int:
        found, val = _lookup_alias(*aliases)
        return int(val) if found and val is not None else default

    def _opt_float(default: float, *aliases: str) -> float:
        found, val = _lookup_alias(*aliases)
        return float(val) if found and val is not None else default

    num_gdn_heads = _opt_int(32, "num_gdn_heads", "linear_num_value_heads")
    has_gkh, raw_gkh = _lookup_alias("num_gdn_key_heads", "linear_num_key_heads")
    num_gdn_key_heads = int(raw_gkh) if has_gkh and raw_gkh is not None else None
    gdn_key_dim = _opt_int(128, "gdn_key_dim", "linear_key_head_dim")
    gdn_value_dim = _opt_int(128, "gdn_value_dim", "linear_value_head_dim")
    gdn_conv_kernel = _opt_int(4, "gdn_conv_kernel", "linear_conv_kernel_dim")
    has_gdt, raw_gdt = _lookup_alias("gdn_output_gate_type", "output_gate_type")
    gdn_output_gate_type = (
        str(raw_gdt).strip().lower() if has_gdt and raw_gdt is not None else "silu"
    )
    hc_lowrank = _opt_int(0, "hc_lowrank")
    qsa_top_k_pages = _opt_int(32, "qsa_top_k_pages")
    qsa_indexer_bytes_per_tok = _opt_int(64, "qsa_indexer_bytes_per_tok")
    has_og, og_raw = _lookup_alias("has_qsa_output_gate")
    has_qsa_output_gate = bool(og_raw) if has_og and og_raw is not None else True
    ple_vocab_size = _opt_int(10_000_000, "ple_vocab_size", "ngram_vocab_size_base")
    ple_dim = _opt_int(hidden_size, "ple_dim", "ple_embed_dim")
    has_pl, pl_ids = _lookup_alias("ple_layer_ids")
    # Qwen4 config.json `ple_layer_ids` is 1-based (`[2]` -> 0-based `layers.1.ple` per Hyperflare `ple.py`).
    default_ple_idx = (
        max(0, int(pl_ids[0]) - 1)
        if (has_pl and isinstance(pl_ids, (list, tuple)) and pl_ids)
        else min(2, num_hidden_layers - 1)
    )
    ple_layer_index = _opt_int(default_ple_idx, "ple_layer_index")
    ple_conv_kernel_size = _opt_int(4, "ple_conv_kernel_size")
    ple_ngram_size = _opt_int(3, "ngram_size")
    ple_heads_per_ngram = _opt_int(8, "heads_per_ngram")
    has_eos, raw_eos = _lookup_alias("eos_token_id")
    if has_eos and raw_eos is not None:
        eos_token_id = int(raw_eos[0] if isinstance(raw_eos, (list, tuple)) else raw_eos)
    else:
        eos_token_id = 248_044
    rms_norm_eps = _opt_float(1e-6, "rms_norm_eps")
    rope_params = text_cfg.get("rope_parameters") if isinstance(text_cfg.get("rope_parameters"), Mapping) else {}
    rope_theta = _opt_float(float(rope_params.get("rope_theta", 1_000_000.0)), "rope_theta")
    partial_rotary_factor = _opt_float(
        float(rope_params.get("partial_rotary_factor", 1.0)), "partial_rotary_factor"
    )
    max_position_embeddings = _opt_int(262_144, "max_position_embeddings")
    mtp_vision_params = _opt_int(1_500_000_000, "mtp_vision_params")
    _, tie_raw = _lookup_alias("tie_word_embeddings")
    tie_word_embeddings = bool(tie_raw) if tie_raw is not None else False
    resolved_arch = str(architectures[0]) if isinstance(architectures, (list, tuple)) and architectures else "Qwen4MoeForCausalLM"

    resolved_context_limit = (
        (max_position_embeddings // page_tokens) * page_tokens
        if context_limit is None
        else int(context_limit)
    )
    if resolved_context_limit <= 0:
        raise ConfigValidationError(
            f"context_limit ({resolved_context_limit}) must be positive"
        )
    if resolved_context_limit > max_position_embeddings:
        raise ConfigValidationError(
            f"context_limit ({resolved_context_limit}) exceeds max_position_embeddings ({max_position_embeddings})"
        )

    cfg = Qwen4MoeConfig(
        architecture=resolved_arch,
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
        num_gdn_key_heads=num_gdn_key_heads,
        gdn_key_dim=gdn_key_dim,
        gdn_value_dim=gdn_value_dim,
        gdn_conv_kernel=gdn_conv_kernel,
        gdn_ratio=gdn_ratio,
        gdn_state_precision=gdn_state_precision,
        gdn_output_gate_type=gdn_output_gate_type,
        hc_lowrank=hc_lowrank,
        partial_rotary_factor=partial_rotary_factor,
        ple_vocab_size=ple_vocab_size,
        ple_dim=ple_dim,
        ple_layer_index=ple_layer_index,
        ple_conv_kernel_size=ple_conv_kernel_size,
        ple_ngram_size=ple_ngram_size,
        ple_heads_per_ngram=ple_heads_per_ngram,
        eos_token_id=eos_token_id,
        vocab_size=vocab_size,
        rms_norm_eps=rms_norm_eps,
        rope_theta=rope_theta,
        max_position_embeddings=max_position_embeddings,
        context_limit=resolved_context_limit,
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


# ---------------------------------------------------------------------------
# Real nvidia/Qwen4-35B-A3B-NVFP4 + RadixArk/Qwen4-35B-A3B-Dflash2 Validators
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ValidatedQwen4Nvfp4Checkpoint:
    """Validated metadata summary for a real ``Qwen4-35B-A3B-NVFP4`` (or QAD MIXED_PRECISION) checkpoint."""

    checkpoint_dir: Path
    config: Qwen4MoeConfig
    mtp_config: Qwen4MtpConfig | None
    indexed_tensor_count: int
    shard_files: tuple[str, ...]
    shards_present_on_disk: bool
    num_gdn_layers: int
    num_qsa_layers: int
    ple_shard_count: int
    has_mtp_weights: bool
    mtp_tensor_count: int
    tokenizer_path: Path | None
    chat_template_path: Path | None
    quant_algo: str = "NVFP4"
    mxfp8_linear_count: int = 0
    ple_format: str = "fp8_e4m3"
    mtp_expert_format: str = "none"


@dataclass(frozen=True, slots=True)
class ValidatedQwen4Dflash2Checkpoint:
    """Validated metadata summary for a ``RadixArk/Qwen4-35B-A3B-Dflash2`` draft checkpoint."""

    draft_dir: Path
    config: Qwen4Dflash2Config
    tensor_count: int
    weights_file: Path


def validate_qwen4_nvfp4_checkpoint(
    checkpoint_dir: str | Path,
    *,
    require_shards_present: bool = False,
    context_limit: int | None = None,
) -> ValidatedQwen4Nvfp4Checkpoint:
    """Validate real ``nvidia/Qwen4-35B-A3B-NVFP4`` checkpoint layout & quant metadata."""
    cdir = Path(checkpoint_dir)
    if not cdir.is_dir():
        raise ConfigValidationError(f"Qwen4-NVFP4 checkpoint directory does not exist: {cdir}")
    cfg_path = cdir / "config.json"
    idx_path = cdir / "model.safetensors.index.json"
    if not cfg_path.is_file():
        raise ConfigValidationError(f"Missing config.json in {cdir}")
    if not idx_path.is_file():
        raise ConfigValidationError(f"Missing model.safetensors.index.json in {cdir}")

    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg = validate_qwen4_moe_config(raw_cfg, context_limit=context_limit)

    idx_json = json.loads(idx_path.read_text(encoding="utf-8"))
    weight_map = idx_json.get("weight_map")
    if not isinstance(weight_map, Mapping) or not weight_map:
        raise ConfigValidationError(f"Empty or invalid weight_map in {idx_path}")

    shard_files = tuple(sorted(set(str(v) for v in weight_map.values())))
    shards_present = all((cdir / s).is_file() for s in shard_files)
    if require_shards_present and not shards_present:
        missing_sh = [s for s in shard_files if not (cdir / s).is_file()]
        raise ConfigValidationError(f"Missing Qwen4-NVFP4 weight shards on disk: {missing_sh}")

    # Verify required global tensors
    for req_k in (
        "model.language_model.embed_tokens.weight",
        "lm_head.weight",
        "model.language_model.hyper_connection_mixer.hc_norm.weight",
    ):
        if req_k not in weight_map:
            raise ConfigValidationError(f"Qwen4-NVFP4 index missing required tensor {req_k!r}")

    # Verify all 30 GDN + 10 QSA + 4-stream HC + NVFP4 routed expert schemas
    for l_idx in range(cfg.num_hidden_layers):
        lp = f"model.language_model.layers.{l_idx}"
        if cfg.is_qsa_layer(l_idx):
            for suffix in (
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "self_attn.o_proj.weight",
                "self_attn.indexer.index_qk_proj.weight",
            ):
                k = f"{lp}.{suffix}"
                if k not in weight_map:
                    raise ConfigValidationError(f"Missing QSA tensor {k!r} in index")
        else:
            for suffix in (
                "linear_attn.in_proj_qkv.weight",
                "linear_attn.in_proj_z.weight",
                "linear_attn.in_proj_a.weight",
                "linear_attn.in_proj_b.weight",
                "linear_attn.out_proj.weight",
                "linear_attn.conv1d.weight",
                "linear_attn.A_log",
            ):
                k = f"{lp}.{suffix}"
                if k not in weight_map:
                    raise ConfigValidationError(f"Missing GDN tensor {k!r} in index")

        # 4-stream hyper_connection + router + sample expert NVFP4 triplet check
        for hc_sub in ("attn_hyper_connection", "mlp_hyper_connection"):
            if f"{lp}.{hc_sub}.hc_norm.weight" not in weight_map:
                raise ConfigValidationError(f"Missing 4-stream HC tensor {lp}.{hc_sub}.hc_norm.weight")
        if f"{lp}.mlp.gate.weight" not in weight_map:
            raise ConfigValidationError(f"Missing MoE router {lp}.mlp.gate.weight")

        # Verify expert 0 and last expert have NVFP4 weight + weight_scale + weight_scale_2
        for e_chk in (0, cfg.num_local_experts - 1):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                for suf in ("weight", "weight_scale", "weight_scale_2"):
                    ek = f"{lp}.mlp.experts.{e_chk}.{proj}.{suf}"
                    if ek not in weight_map:
                        raise ConfigValidationError(f"Missing NVFP4 expert tensor {ek!r}")

    # Count PLE ngram_embedding shards & detect FP8 vs NVFP4 PLE format
    ple_prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_"
    ple_shards = [k for k in weight_map if k.startswith(ple_prefix) and k.endswith(".weight")]
    if ple_shards:
        first_ple_scale = f"{ple_prefix}0.weight_scale"
        if first_ple_scale in weight_map:
            ple_format = "nvfp4"
            if "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale_2" not in weight_map:
                raise ConfigValidationError(
                    "NVFP4 PLE shards detected but missing 'ngram_embedding.weight_scale_2'"
                )
        else:
            ple_format = "fp8_e4m3"
    else:
        ple_format = "none"

    # Detect quant_algo (NVFP4 vs MIXED_PRECISION QAD) and count MXFP8 linears
    quant_algo = "NVFP4"
    qcfg_path = cdir / "hf_quant_config.json"
    if qcfg_path.is_file():
        qcfg_raw = json.loads(qcfg_path.read_text(encoding="utf-8"))
        q_node = qcfg_raw.get("quantization", qcfg_raw)
        if isinstance(q_node, Mapping) and q_node.get("quant_algo"):
            quant_algo = str(q_node["quant_algo"])
    elif isinstance(raw_cfg.get("quantization_config"), Mapping):
        qc = raw_cfg["quantization_config"]
        if qc.get("quant_algo"):
            quant_algo = str(qc["quant_algo"])

    mxfp8_linear_count = sum(
        1
        for k in weight_map
        if k.endswith(".weight")
        and f"{k[:-7]}.weight_scale" in weight_map
        and f"{k[:-7]}.weight_scale_2" not in weight_map
        and ".ngram_embedding.shard_" not in k
    )

    # Validate built-in mtp.* tensors if present (supports both stacked BF16 & per-expert NVFP4 MTP)
    mtp_keys = [k for k in weight_map if k.startswith("mtp.")]
    has_mtp = len(mtp_keys) > 0
    mtp_cfg: Qwen4MtpConfig | None = None
    mtp_expert_format = "none"
    if has_mtp:
        for req_mtp in (
            "mtp.fc_embedding.weight",
            "mtp.fc_hidden.weight",
            "mtp.pre_fc_norm_embedding.weight",
            "mtp.pre_fc_norm_hidden.weight",
            "mtp.layers.0.self_attn.q_proj.weight",
        ):
            if req_mtp not in weight_map:
                raise ConfigValidationError(f"Incomplete built-in mtp.* head: missing {req_mtp!r}")
        if "mtp.layers.0.mlp.experts.0.gate_proj.weight" in weight_map:
            mtp_expert_format = "nvfp4_per_expert"
            for e_chk in (0, cfg.num_local_experts - 1):
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    for suf in ("weight", "weight_scale", "weight_scale_2"):
                        ek = f"mtp.layers.0.mlp.experts.{e_chk}.{proj}.{suf}"
                        if ek not in weight_map:
                            raise ConfigValidationError(f"Missing NVFP4 MTP expert tensor {ek!r}")
        elif "mtp.layers.0.mlp.experts.gate_up_proj" in weight_map:
            mtp_expert_format = "bf16_stacked"
        text_cfg = raw_cfg.get("text_config", raw_cfg)
        raw_mtp = text_cfg.get("mtp") if isinstance(text_cfg, Mapping) else None
        mtp_rope = float(raw_mtp.get("rope_theta", cfg.rope_theta)) if isinstance(raw_mtp, Mapping) else cfg.rope_theta
        mtp_cfg = Qwen4MtpConfig(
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
            rope_theta=mtp_rope,
        )

    # Locate tokenizer.json / chat_template.jinja in root or tokenizer-compat/
    tok_path: Path | None = None
    for cand in (cdir / "tokenizer.json", cdir / "tokenizer-compat" / "tokenizer.json"):
        if cand.is_file():
            tok_path = cand
            break
    ct_path: Path | None = None
    for cand in (cdir / "chat_template.jinja", cdir / "tokenizer-compat" / "chat_template.jinja"):
        if cand.is_file():
            ct_path = cand
            break

    return ValidatedQwen4Nvfp4Checkpoint(
        checkpoint_dir=cdir,
        config=cfg,
        mtp_config=mtp_cfg,
        indexed_tensor_count=len(weight_map),
        shard_files=shard_files,
        shards_present_on_disk=shards_present,
        num_gdn_layers=cfg.num_gdn_layers,
        num_qsa_layers=cfg.num_qsa_layers,
        ple_shard_count=len(ple_shards),
        has_mtp_weights=has_mtp,
        mtp_tensor_count=len(mtp_keys),
        tokenizer_path=tok_path,
        chat_template_path=ct_path,
        quant_algo=quant_algo,
        mxfp8_linear_count=mxfp8_linear_count,
        ple_format=ple_format,
        mtp_expert_format=mtp_expert_format,
    )


def validate_qwen4_dflash2_config(
    config_dict: Mapping[str, Any],
    *,
    target_config: Qwen4MoeConfig | None = None,
) -> Qwen4Dflash2Config:
    """Strictly validate ``RadixArk/Qwen4-35B-A3B-Dflash2`` ``config.json``."""
    archs = config_dict.get("architectures")
    if archs is not None and "DFlash2DraftModel" not in archs:
        raise ConfigValidationError(
            f"Qwen4 DFlash2 draft requires 'DFlash2DraftModel' in architectures, got {archs!r}"
        )
    df = config_dict.get("dflash_config")
    if not isinstance(df, Mapping):
        raise ConfigValidationError("Qwen4 DFlash2 config.json missing 'dflash_config' mapping")

    hidden_size = int(config_dict["hidden_size"])
    num_hidden_layers = int(config_dict["num_hidden_layers"])
    num_attention_heads = int(config_dict["num_attention_heads"])
    num_key_value_heads = int(config_dict["num_key_value_heads"])
    head_dim = int(config_dict["head_dim"])
    intermediate_size = int(config_dict["intermediate_size"])
    vocab_size = int(config_dict["vocab_size"])
    sliding_window = int(config_dict.get("sliding_window", 2048))
    rms_norm_eps = float(config_dict.get("rms_norm_eps", 1e-6))
    rope_theta = float(config_dict.get("rope_theta", 10_000_000.0))
    block_size = int(df.get("block_size", config_dict.get("block_size", 8)))
    mask_token_id = int(df["mask_token_id"])
    target_layer_ids = tuple(int(x) for x in df["target_layer_ids"])
    conv_kernel_size = int(df.get("conv_kernel_size", 2))
    conv_group_size = int(df.get("conv_group_size", 16))
    selector_rank = int(df.get("selector_rank", 256))
    selector_top_k = int(df.get("selector_top_k", 16))
    raw_sc = df.get("final_logit_softcapping")
    final_logit_softcapping = None if raw_sc is None else float(raw_sc)
    has_embed_tokens = bool(config_dict.get("has_embed_tokens", False))

    cfg = Qwen4Dflash2Config(
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        intermediate_size=intermediate_size,
        vocab_size=vocab_size,
        sliding_window=sliding_window,
        rms_norm_eps=rms_norm_eps,
        rope_theta=rope_theta,
        block_size=block_size,
        mask_token_id=mask_token_id,
        target_layer_ids=target_layer_ids,
        conv_kernel_size=conv_kernel_size,
        conv_group_size=conv_group_size,
        selector_rank=selector_rank,
        selector_top_k=selector_top_k,
        final_logit_softcapping=final_logit_softcapping,
        has_embed_tokens=has_embed_tokens,
    )

    if target_config is not None:
        if cfg.hidden_size != target_config.hidden_size:
            raise ConfigValidationError(
                f"DFlash2 hidden_size ({cfg.hidden_size}) != target hidden_size ({target_config.hidden_size})"
            )
        if cfg.vocab_size != target_config.vocab_size:
            raise ConfigValidationError(
                f"DFlash2 vocab_size ({cfg.vocab_size}) != target vocab_size ({target_config.vocab_size})"
            )
        for tid in cfg.target_layer_ids:
            if not (0 <= tid < target_config.num_hidden_layers):
                raise ConfigValidationError(
                    f"DFlash2 target_layer_id {tid} out of target layer range [0, {target_config.num_hidden_layers})"
                )

    return cfg


def validate_qwen4_dflash2_checkpoint(
    draft_dir: str | Path,
    *,
    target_config: Qwen4MoeConfig | None = None,
) -> ValidatedQwen4Dflash2Checkpoint:
    """Validate ``RadixArk/Qwen4-35B-A3B-Dflash2`` draft directory & safetensors schema."""
    ddir = Path(draft_dir)
    if not ddir.is_dir():
        raise ConfigValidationError(f"Qwen4 DFlash2 draft directory does not exist: {ddir}")
    cfg_path = ddir / "config.json"
    if not cfg_path.is_file():
        raise ConfigValidationError(f"Missing config.json in {ddir}")
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg = validate_qwen4_dflash2_config(raw_cfg, target_config=target_config)

    weights_file = ddir / "model.safetensors"
    if not weights_file.is_file():
        st_files = sorted(ddir.glob("*.safetensors"))
        if not st_files:
            raise ConfigValidationError(f"No .safetensors files found in {ddir}")
        weights_file = st_files[0]

    with safe_open(weights_file, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        fc_slice = f.get_slice("fc.weight") if "fc.weight" in keys else None
        if fc_slice is None:
            raise ConfigValidationError(f"Qwen4 DFlash2 weights missing 'fc.weight' in {weights_file}")
        expected_fc_cols = len(cfg.target_layer_ids) * cfg.hidden_size
        if tuple(fc_slice.get_shape()) != (cfg.hidden_size, expected_fc_cols):
            raise ConfigValidationError(
                f"DFlash2 fc.weight shape {fc_slice.get_shape()} != ({cfg.hidden_size}, {expected_fc_cols})"
            )

    for req_k in (
        "hidden_norm.weight",
        "norm.weight",
        "candidate_selector.hidden_projection.weight",
        "candidate_selector.predecessor_codebook",
        "candidate_selector.successor_codebook",
    ):
        if req_k not in keys:
            raise ConfigValidationError(f"Qwen4 DFlash2 weights missing required tensor {req_k!r}")
    for l_idx in range(cfg.num_hidden_layers):
        for suf in (
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ):
            k = f"layers.{l_idx}.{suf}"
            if k not in keys:
                raise ConfigValidationError(f"Qwen4 DFlash2 weights missing layer tensor {k!r}")

    return ValidatedQwen4Dflash2Checkpoint(
        draft_dir=ddir,
        config=cfg,
        tensor_count=len(keys),
        weights_file=weights_file,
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
    "ValidatedQwen4Dflash2Checkpoint",
    "ValidatedQwen4Nvfp4Checkpoint",
    "prerotate_duo_basis_fp64",
    "validate_duo_sidecar_compatibility",
    "validate_gdn_state_precision",
    "validate_qwen4_dflash2_checkpoint",
    "validate_qwen4_dflash2_config",
    "validate_qwen4_moe_config",
    "validate_qwen4_nvfp4_checkpoint",
    "validate_steering_target_module",
]
