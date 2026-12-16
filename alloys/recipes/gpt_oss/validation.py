"""Strict ``config.json``, alternating layer-type, and Metal 4 stride validators for ``gpt_oss``.

Enforces every Rung 1 ``openai/gpt-oss-20b`` contract:
1. ``model_type == "gpt_oss"`` and ``"GptOssForCausalLM"`` architecture check.
2. Alternating ``layer_types`` (even layers = ``"sliding_attention"``, odd layers =
   ``"full_attention"``) and positive ``sliding_window`` (canonical ``128``).
3. Non-256-aligned Metal 4 MXFP4 stride law on ``K = 2880 -> S_elems = 3072``:
   - ``data_row_bytes == 1536 B`` (multiple of 128 B)
   - Coupled ``UE8M0`` scale stride ``scale_row_bytes == S_elems // 32 == 96 B``
     (explicitly rejecting unpadded ``K // 32 == 90 B``!)
   - NT layout (``transpose_right = True``) and zero-filled padding tails ``[K..S_elems)``.
4. Native HF ``openai/gpt-oss-20b`` MXFP4 expert tensor shape validation
   (both 4D ``[E, N, K//32, 16]`` block layout and 3D ``[E, N, K//2]`` / ``[E, N, S//2]``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from alloys.recipes._types import align_up
from alloys.recipes.gpt_oss.spec import (
    GPT_OSS_20B_GEOMETRY,
    GPT_OSS_SWIGLU_ALPHA,
    GPT_OSS_SWIGLU_LIMIT,
    VALID_GPT_OSS_LAYER_TYPES,
    GptOssConfig,
    default_gpt_oss_layer_types,
)
from alloys.recipes.qwen3_dense.validation import (
    ConfigValidationError,
    QuantContractError,
    StrideContractError,
    ValidatedMetal4Stride,
    required_outer_stride_elems,
    validate_mxfp_padded_stride,
)


def validate_gpt_oss_config(
    config_dict: Mapping[str, Any],
    *,
    context_limit: int = 16_384,
    page_tokens: int = 64,
    require_alternating_layer_types: bool = True,
    require_gpt_oss_20b_exact: bool = False,
) -> GptOssConfig:
    """Strictly validate a HuggingFace ``config.json`` mapping for ``gpt_oss``."""
    model_type = config_dict.get("model_type")
    if model_type != "gpt_oss":
        raise ConfigValidationError(
            f"gpt_oss requires model_type == 'gpt_oss', got {model_type!r}"
        )

    architectures = config_dict.get("architectures")
    if architectures is not None:
        if not isinstance(architectures, (list, tuple)) or "GptOssForCausalLM" not in architectures:
            raise ConfigValidationError(
                f"gpt_oss requires 'GptOssForCausalLM' in architectures, got {architectures!r}"
            )

    required_int_fields = (
        "num_hidden_layers",
        "hidden_size",
        "intermediate_size",
        "num_local_experts",
        "num_experts_per_tok",
        "num_attention_heads",
        "num_key_value_heads",
        "vocab_size",
    )
    missing = [k for k in required_int_fields if k not in config_dict]
    if missing:
        raise ConfigValidationError(f"Missing required gpt_oss config.json fields: {missing}")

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

    head_dim = config_dict.get("head_dim")
    if head_dim is None:
        if hidden_size % num_attention_heads != 0:
            raise ConfigValidationError(
                "head_dim omitted and hidden_size is not divisible by num_attention_heads"
            )
        head_dim = hidden_size // num_attention_heads
    elif isinstance(head_dim, bool) or not isinstance(head_dim, int) or head_dim <= 0:
        raise ConfigValidationError(f"head_dim must be a positive int, got {head_dim!r}")

    for dim_name, dim_val in (
        ("hidden_size", hidden_size),
        ("intermediate_size", intermediate_size),
    ):
        if dim_val % 32 != 0:
            raise ConfigValidationError(
                f"Metal 4 MXFP4 contract requires {dim_name} % 32 == 0, got {dim_val}"
            )
    if head_dim % 16 != 0:
        raise ConfigValidationError(f"gpt_oss requires head_dim % 16 == 0, got {head_dim}")

    raw_sliding_window = config_dict.get("sliding_window", 128)
    if isinstance(raw_sliding_window, bool) or not isinstance(raw_sliding_window, int) or raw_sliding_window <= 0:
        raise ConfigValidationError(
            f"sliding_window must be a positive int, got {raw_sliding_window!r}"
        )

    raw_layer_types = config_dict.get("layer_types")
    if raw_layer_types is None:
        layer_types = default_gpt_oss_layer_types(num_hidden_layers)
    else:
        if not isinstance(raw_layer_types, (list, tuple)):
            raise ConfigValidationError(
                f"layer_types must be a list/tuple of strings, got {type(raw_layer_types).__name__}"
            )
        if len(raw_layer_types) != num_hidden_layers:
            raise ConfigValidationError(
                f"layer_types length ({len(raw_layer_types)}) != num_hidden_layers ({num_hidden_layers})"
            )
        layer_types = tuple(str(t) for t in raw_layer_types)
        invalid = [t for t in layer_types if t not in VALID_GPT_OSS_LAYER_TYPES]
        if invalid:
            raise ConfigValidationError(
                f"Unsupported layer_types entries {invalid!r}; expected {sorted(VALID_GPT_OSS_LAYER_TYPES)}"
            )
        if require_alternating_layer_types:
            expected = default_gpt_oss_layer_types(num_hidden_layers)
            if layer_types != expected:
                raise ConfigValidationError(
                    "gpt_oss requires alternating layer_types "
                    "(even='sliding_attention', odd='full_attention'), "
                    f"got {layer_types[:6]!r}..."
                )

    rms_norm_eps = float(config_dict.get("rms_norm_eps", 1e-5))
    rope_theta = float(config_dict.get("rope_theta", 150_000.0))
    max_position_embeddings = int(config_dict.get("max_position_embeddings", 131_072))
    swiglu_limit = float(config_dict.get("swiglu_limit", GPT_OSS_SWIGLU_LIMIT))
    swiglu_alpha = float(config_dict.get("swiglu_alpha", GPT_OSS_SWIGLU_ALPHA))
    attention_bias = bool(config_dict.get("attention_bias", True))
    moe_bias = bool(config_dict.get("moe_bias", True))
    tie_word_embeddings = bool(config_dict.get("tie_word_embeddings", False))

    if context_limit > max_position_embeddings:
        raise ConfigValidationError(
            f"context_limit ({context_limit}) exceeds max_position_embeddings ({max_position_embeddings})"
        )

    cfg = GptOssConfig(
        num_hidden_layers=num_hidden_layers,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_local_experts=num_local_experts,
        num_experts_per_tok=num_experts_per_tok,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        vocab_size=vocab_size,
        rms_norm_eps=rms_norm_eps,
        rope_theta=rope_theta,
        max_position_embeddings=max_position_embeddings,
        context_limit=context_limit,
        page_tokens=page_tokens,
        sliding_window=raw_sliding_window,
        layer_types=layer_types,
        swiglu_limit=swiglu_limit,
        swiglu_alpha=swiglu_alpha,
        attention_bias=attention_bias,
        moe_bias=moe_bias,
        tie_word_embeddings=tie_word_embeddings,
    )

    if require_gpt_oss_20b_exact:
        canon = GPT_OSS_20B_GEOMETRY
        matches = (
            cfg.num_hidden_layers == canon.num_hidden_layers
            and cfg.hidden_size == canon.hidden_size
            and cfg.intermediate_size == canon.intermediate_size
            and cfg.num_local_experts == canon.num_local_experts
            and cfg.num_experts_per_tok == canon.num_experts_per_tok
            and cfg.num_attention_heads == canon.num_attention_heads
            and cfg.num_key_value_heads == canon.num_key_value_heads
            and cfg.head_dim == canon.head_dim
            and cfg.vocab_size == canon.vocab_size
            and cfg.sliding_window == canon.sliding_window
            and cfg.layer_types == canon.layer_types
        )
        if not matches:
            raise ConfigValidationError(
                f"Config does not match canonical openai/gpt-oss-20b geometry: got {cfg}"
            )

    return cfg


@dataclass(frozen=True, slots=True)
class ValidatedGptOssExpertStride:
    """Verified 3D ``[E, N, ...]`` Metal 4 MXFP4 expert tensor stride contract."""

    num_experts: int
    out_features: int
    stride: ValidatedMetal4Stride


def validate_gpt_oss_mxfp4_expert_tensor(
    *,
    num_experts: int,
    out_features: int,
    k_logical: int,
    packed_shape: Sequence[int],
    scales_shape: Sequence[int],
    packed_data: np.ndarray | None = None,
    scale_data: np.ndarray | None = None,
    transpose_right: bool = True,
    data_offset_bytes: int = 0,
    scale_offset_bytes: int = 0,
    require_ingot_page_offset: bool = False,
) -> ValidatedGptOssExpertStride:
    """Validate Metal 4 3D ``[E, N, S_elems//2]`` + ``[E, N, S_elems//32]`` MXFP4 expert slabs.

    Directly enforces the silicon-verified ``K = 2880 -> S_elems = 3072`` law:
    - ``data_row_bytes == 1536 B`` (multiple of 128 B)
    - ``scale_row_bytes == 96 B`` (``S_elems // 32``, explicitly rejecting ``90 B``!)
    - Zero-filled padding tails ``[K//2 .. S_elems//2)`` and ``[K//32 .. S_elems//32)``
      across every expert ``e in [0, E)``.
    """
    if len(packed_shape) != 3 or len(scales_shape) != 3:
        raise StrideContractError(
            f"Expected 3D [E, N, row_bytes] expert tensors, got packed={tuple(packed_shape)}, "
            f"scales={tuple(scales_shape)}"
        )
    e_p, n_p, data_row_bytes = int(packed_shape[0]), int(packed_shape[1]), int(packed_shape[2])
    e_s, n_s, scale_row_bytes = int(scales_shape[0]), int(scales_shape[1]), int(scales_shape[2])

    if e_p != num_experts or e_s != num_experts:
        raise StrideContractError(
            f"Expert count mismatch: expected E={num_experts}, got packed E={e_p}, scales E={e_s}"
        )
    if n_p != out_features or n_s != out_features:
        raise StrideContractError(
            f"Output feature mismatch: expected N={out_features}, got packed N={n_p}, scales N={n_s}"
        )

    flat_packed = None
    if packed_data is not None:
        if tuple(packed_data.shape) != (e_p, n_p, data_row_bytes):
            raise StrideContractError(
                f"packed_data shape {packed_data.shape} != expected {(e_p, n_p, data_row_bytes)}"
            )
        flat_packed = packed_data.reshape(e_p * n_p, data_row_bytes)

    flat_scales = None
    if scale_data is not None:
        if tuple(scale_data.shape) != (e_s, n_s, scale_row_bytes):
            raise StrideContractError(
                f"scale_data shape {scale_data.shape} != expected {(e_s, n_s, scale_row_bytes)}"
            )
        flat_scales = scale_data.reshape(e_s * n_s, scale_row_bytes)

    stride = validate_mxfp_padded_stride(
        k_logical=k_logical,
        bits=4,
        data_row_bytes=data_row_bytes,
        scale_row_bytes=scale_row_bytes,
        has_ue8m0_scale_plane=True,
        data_offset_bytes=data_offset_bytes,
        scale_offset_bytes=scale_offset_bytes,
        transpose_right=transpose_right,
        require_ingot_page_offset=require_ingot_page_offset,
        packed_data=flat_packed,
        scale_data=flat_scales,
    )
    return ValidatedGptOssExpertStride(
        num_experts=num_experts,
        out_features=out_features,
        stride=stride,
    )


def validate_gpt_oss_native_mxfp4_checkpoint_shapes(
    config: GptOssConfig,
    tensor_shapes: Mapping[str, Sequence[int]],
) -> dict[str, str]:
    """Validate native MXFP4 expert tensor shapes in an HF ``openai/gpt-oss-20b`` checkpoint.

    Accepts both:
    - Official OpenAI HF layout: ``model.layers.{l}.mlp.experts.{gate_up_proj,down_proj}_blocks``
      with shape ``[E, N, K//32, 16]`` (or padded ``[E, N, S//32, 16]``) and ``*_scales``
      with shape ``[E, N, K//32]`` (or padded ``[E, N, S//32]``), AND
    - Flat 3D MXFP4 layout: ``[E, N, K//2]`` / ``[E, N, S//2]`` + ``[E, N, K//32]`` / ``[E, N, S//32]``.

    Returns a summary mapping each checked expert matrix to ``'unpadded_hf'`` or ``'padded_metal4'``.
    """
    summary: dict[str, str] = {}
    E = config.num_local_experts
    H = config.hidden_size
    I = config.intermediate_size

    specs = (
        ("gate_up_proj", 2 * I, H),
        ("down_proj", H, I),
    )

    for layer_idx in range(config.num_hidden_layers):
        prefix = f"model.layers.{layer_idx}.mlp.experts"
        for proj, n_out, k_in in specs:
            s_elems = required_outer_stride_elems(k_in, 4)
            k_groups = k_in // 32
            s_groups = s_elems // 32

            b_key = f"{prefix}.{proj}_blocks"
            s_key = f"{prefix}.{proj}_scales"
            if b_key not in tensor_shapes or s_key not in tensor_shapes:
                raise QuantContractError(
                    f"Missing native MXFP4 expert tensors {b_key!r} / {s_key!r}"
                )
            b_shape = tuple(int(x) for x in tensor_shapes[b_key])
            s_shape = tuple(int(x) for x in tensor_shapes[s_key])

            if b_shape == (E, n_out, k_groups, 16) and s_shape == (E, n_out, k_groups):
                summary[b_key] = "unpadded_hf"
            elif b_shape == (E, n_out, k_in // 2) and s_shape == (E, n_out, k_groups):
                summary[b_key] = "unpadded_hf"
            elif b_shape == (E, n_out, s_groups, 16) and s_shape == (E, n_out, s_groups):
                summary[b_key] = "padded_metal4"
            elif b_shape == (E, n_out, s_elems // 2) and s_shape == (E, n_out, s_groups):
                summary[b_key] = "padded_metal4"
            else:
                raise QuantContractError(
                    f"Invalid native MXFP4 shape for {b_key}: blocks={b_shape}, scales={s_shape} "
                    f"(expected E={E}, N={n_out}, K={k_in} -> unpadded K/32={k_groups} or "
                    f"Metal 4 padded S={s_elems}, S/32={s_groups})"
                )

    return summary


__all__ = [
    "ConfigValidationError",
    "QuantContractError",
    "StrideContractError",
    "ValidatedGptOssExpertStride",
    "ValidatedMetal4Stride",
    "align_up",
    "required_outer_stride_elems",
    "validate_gpt_oss_config",
    "validate_gpt_oss_mxfp4_expert_tensor",
    "validate_gpt_oss_native_mxfp4_checkpoint_shapes",
    "validate_mxfp_padded_stride",
]
