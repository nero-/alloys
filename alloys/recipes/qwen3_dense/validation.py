"""Strict ``config.json``, safetensors quant-contract, and Metal 4 stride validators.

Implements the verified invariants from PLAN.md §3 & §5 and R1-formats.md:
1. Strict ``config.json`` validation for ``qwen3_dense`` (never reads ``generation_config.json``).
2. Affine shape refutation: ``bits * group_size == 32 * w_cols / scales_cols``,
   disambiguated against ``in_features`` from ``config.json``, and hard rejection of ``.g_idx``.
3. Metal 4 macOS 27.2.1 multi-plane & sub-byte outer stride law:
   - ``K % 32 == 0``
   - ``S_elems = align_up(K, 256)`` (4-bit), ``align_up(K, 128)`` (8-bit), ``align_up(K, 512)`` (2-bit)
   - Coupled ``UE8M0`` scale-row stride law: ``scale_row_bytes == S_elems // 32``
     (catching ``K = 2880 -> S_elems = 3072`` where ``90 B`` is invalid and ``96 B`` is required)
   - Zero-filled padding tail ``[K .. S_elems)`` and 128-byte plane offsets.
4. Safetensors header bounds validation (100 MB / 128 MiB cap, non-overlapping spans,
   optional 16 KiB ``ingot`` payload alignment).
"""

from __future__ import annotations

import json
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from alloys.recipes._types import (
    INGOT_PAGE_ALIGN_BYTES,
    METAL4_STRIDE_ALIGN_BYTES,
    align_up,
)
from alloys.recipes.qwen3_dense.spec import (
    QWEN3_1_7B_GEOMETRY,
    QWEN3_4B_GEOMETRY,
    Qwen3DenseConfig,
)

SAFETENSORS_MAX_HEADER_BYTES: int = 100 * 1000 * 1000  # 100 MB standard safetensors cap
INGOT_MAX_HEADER_BYTES: int = 128 * 1024 * 1024  # 128 MiB ingot manifest cap
VALID_AFFINE_BITS: frozenset[int] = frozenset({1, 2, 3, 4, 5, 6, 8})
VALID_AFFINE_GROUPS: frozenset[int] = frozenset({32, 64, 128})
VALID_SCALE_DTYPES: frozenset[str] = frozenset({"bf16", "fp16", "fp32", "ue8m0", "e4m3"})


class ConfigValidationError(ValueError):
    """Raised when a checkpoint ``config.json`` violates the recipe contract."""


class QuantContractError(ValueError):
    """Raised when checkpoint quantization metadata disagrees with tensor shapes or rules."""


class StrideContractError(ValueError):
    """Raised when a Metal 4 tensor violates 128-byte stride or coupled scale-stride laws."""


class SafetensorsHeaderError(ValueError):
    """Raised when a safetensors header exceeds caps or contains invalid/overlapping bounds."""


def validate_qwen3_config(
    config_dict: Mapping[str, Any],
    *,
    context_limit: int = 32_768,
    page_tokens: int = 64,
    require_qwen3_4b_exact: bool = False,
    require_known_geometry: bool = False,
) -> Qwen3DenseConfig:
    """Strictly validate a HuggingFace ``config.json`` mapping for ``qwen3_dense``."""
    model_type = config_dict.get("model_type")
    if model_type != "qwen3":
        raise ConfigValidationError(
            f"qwen3_dense requires model_type == 'qwen3', got {model_type!r}"
        )

    architectures = config_dict.get("architectures")
    if architectures is not None:
        if not isinstance(architectures, (list, tuple)) or "Qwen3ForCausalLM" not in architectures:
            raise ConfigValidationError(
                f"qwen3_dense requires 'Qwen3ForCausalLM' in architectures, got {architectures!r}"
            )

    required_int_fields = (
        "num_hidden_layers",
        "hidden_size",
        "intermediate_size",
        "num_attention_heads",
        "num_key_value_heads",
        "vocab_size",
    )
    missing = [k for k in required_int_fields if k not in config_dict]
    if missing:
        raise ConfigValidationError(f"Missing required Qwen3 config.json fields: {missing}")

    def _req_pos_int(key: str) -> int:
        val = config_dict[key]
        if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
            raise ConfigValidationError(f"Config field {key!r} must be a positive int, got {val!r}")
        return val

    num_hidden_layers = _req_pos_int("num_hidden_layers")
    hidden_size = _req_pos_int("hidden_size")
    intermediate_size = _req_pos_int("intermediate_size")
    num_attention_heads = _req_pos_int("num_attention_heads")
    num_key_value_heads = _req_pos_int("num_key_value_heads")
    vocab_size = _req_pos_int("vocab_size")

    head_dim = config_dict.get("head_dim")
    if head_dim is None:
        if hidden_size % num_attention_heads != 0:
            raise ConfigValidationError(
                "head_dim omitted and hidden_size is not divisible by num_attention_heads"
            )
        head_dim = hidden_size // num_attention_heads
    elif isinstance(head_dim, bool) or not isinstance(head_dim, int) or head_dim <= 0:
        raise ConfigValidationError(f"head_dim must be a positive int, got {head_dim!r}")

    if num_attention_heads % num_key_value_heads != 0:
        raise ConfigValidationError(
            f"num_attention_heads ({num_attention_heads}) not divisible by "
            f"num_key_value_heads ({num_key_value_heads})"
        )

    # Metal 4 quantized linear projections require K % 32 == 0.
    for dim_name, dim_val in (
        ("hidden_size", hidden_size),
        ("intermediate_size", intermediate_size),
        ("q_proj_out_features", num_attention_heads * head_dim),
        ("head_dim", head_dim),
    ):
        if dim_val % 32 != 0:
            raise ConfigValidationError(
                f"Metal 4 contract requires {dim_name} % 32 == 0, got {dim_val}"
            )

    if config_dict.get("attention_bias", False):
        raise ConfigValidationError("qwen3_dense expects attention_bias == False")

    hidden_act = str(config_dict.get("hidden_act", "silu"))
    if hidden_act != "silu":
        raise ConfigValidationError(f"qwen3_dense requires hidden_act == 'silu', got {hidden_act!r}")

    rms_norm_eps = float(config_dict.get("rms_norm_eps", 1e-6))
    rope_theta = float(config_dict.get("rope_theta", 1_000_000.0))
    max_position_embeddings = int(config_dict.get("max_position_embeddings", 40_960))
    tie_word_embeddings = bool(config_dict.get("tie_word_embeddings", True))

    if context_limit > max_position_embeddings:
        raise ConfigValidationError(
            f"context_limit ({context_limit}) exceeds max_position_embeddings ({max_position_embeddings})"
        )

    cfg = Qwen3DenseConfig(
        num_hidden_layers=num_hidden_layers,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        vocab_size=vocab_size,
        rms_norm_eps=rms_norm_eps,
        rope_theta=rope_theta,
        max_position_embeddings=max_position_embeddings,
        context_limit=context_limit,
        page_tokens=page_tokens,
        tie_word_embeddings=tie_word_embeddings,
    )

    def _matches_geometry(a: Qwen3DenseConfig, b: Qwen3DenseConfig) -> bool:
        return (
            a.num_hidden_layers == b.num_hidden_layers
            and a.hidden_size == b.hidden_size
            and a.intermediate_size == b.intermediate_size
            and a.num_attention_heads == b.num_attention_heads
            and a.num_key_value_heads == b.num_key_value_heads
            and a.head_dim == b.head_dim
            and a.vocab_size == b.vocab_size
        )

    if require_qwen3_4b_exact:
        if not _matches_geometry(cfg, QWEN3_4B_GEOMETRY):
            raise ConfigValidationError(
                f"Config does not match canonical Qwen/Qwen3-4B geometry: got {cfg}"
            )
    elif require_known_geometry:
        if not (
            _matches_geometry(cfg, QWEN3_4B_GEOMETRY)
            or _matches_geometry(cfg, QWEN3_1_7B_GEOMETRY)
        ):
            raise ConfigValidationError(
                f"Config does not match canonical Qwen3-1.7B or Qwen3-4B geometry: got {cfg}"
            )

    return cfg


@dataclass(frozen=True, slots=True)
class ValidatedQuantContract:
    """Verified affine quantized matrix contract after shape refutation."""

    bits: int
    group_size: int
    out_features: int
    in_features: int
    w_cols: int
    scales_cols: int
    scale_dtype: str


def validate_safetensors_quant_contract(
    *,
    bits: int,
    group_size: int,
    weight_shape: Sequence[int],
    scales_shape: Sequence[int],
    in_features: int | None = None,
    biases_shape: Sequence[int] | None = None,
    scale_dtype: str = "bf16",
    tensor_names: Sequence[str] = (),
) -> ValidatedQuantContract:
    """Validate declared affine quantization metadata against safetensors shapes.

    Enforces PLAN.md §5 & R1-formats.md:
    - Rejects any ``.g_idx`` activation-order reindex tensor.
    - Checks ``bits * group_size == 32 * w_cols / scales_cols`` exactly in integer math.
    - When ``in_features`` (``K`` from ``config.json``) is supplied, independently verifies
      ``bits == 32 * w_cols / K`` and ``group_size == K / scales_cols`` so 4-bit/g128 can
      never be confused with 8-bit/g64.
    """
    for name in tensor_names:
        if name.endswith(".g_idx") or name == "g_idx":
            raise QuantContractError(
                f"Unsupported GPTQ activation-order tensor {name!r} (.g_idx is rejected)"
            )

    if bits not in VALID_AFFINE_BITS:
        raise QuantContractError(f"Unsupported affine bit width {bits}; valid: {sorted(VALID_AFFINE_BITS)}")
    if group_size not in VALID_AFFINE_GROUPS:
        raise QuantContractError(
            f"Unsupported affine group_size {group_size}; valid: {sorted(VALID_AFFINE_GROUPS)}"
        )
    if scale_dtype.lower() not in VALID_SCALE_DTYPES:
        raise QuantContractError(
            f"Unsupported scale_dtype {scale_dtype!r}; valid: {sorted(VALID_SCALE_DTYPES)}"
        )

    if len(weight_shape) != 2 or len(scales_shape) != 2:
        raise QuantContractError(
            f"Expected 2D weight and scale tensors, got weight={tuple(weight_shape)}, "
            f"scales={tuple(scales_shape)}"
        )

    n_w, w_cols = int(weight_shape[0]), int(weight_shape[1])
    n_s, scales_cols = int(scales_shape[0]), int(scales_shape[1])
    if n_w <= 0 or w_cols <= 0 or n_s <= 0 or scales_cols <= 0:
        raise QuantContractError("Weight and scale dimensions must be positive")
    if n_w != n_s:
        raise QuantContractError(
            f"Row count mismatch between weight ({n_w}) and scales ({n_s})"
        )
    if biases_shape is not None and tuple(biases_shape) != (n_s, scales_cols):
        raise QuantContractError(
            f"biases_shape {tuple(biases_shape)} must match scales_shape {(n_s, scales_cols)}"
        )

    # Exact shape refutation invariant: bits * group_size == 32 * w_cols / scales_cols
    if (32 * w_cols) % scales_cols != 0 or bits * group_size * scales_cols != 32 * w_cols:
        actual_product = (32 * w_cols) / scales_cols
        raise QuantContractError(
            f"Quant contract shape refutation failed: declared bits*group={bits}*{group_size}="
            f"{bits * group_size} != 32*w_cols/scales_cols=32*{w_cols}/{scales_cols}={actual_product:g}"
        )

    if (32 * w_cols) % bits != 0:
        raise QuantContractError(
            f"Packed uint32 columns ({w_cols}) * 32 is not divisible by bits ({bits})"
        )

    inferred_k = (32 * w_cols) // bits
    if inferred_k != scales_cols * group_size:
        raise QuantContractError(
            f"Inconsistent K: from weights K={inferred_k}, from scales K={scales_cols * group_size}"
        )

    if in_features is not None:
        if in_features <= 0:
            raise QuantContractError(f"in_features must be positive, got {in_features}")
        if in_features % group_size != 0:
            raise QuantContractError(
                f"in_features ({in_features}) must be divisible by group_size ({group_size})"
            )
        if inferred_k != in_features:
            raise QuantContractError(
                f"Declared bits={bits}, group_size={group_size} disagrees with config.json "
                f"in_features={in_features} (shapes imply K={inferred_k}; "
                f"check for 4-bit/g128 vs 8-bit/g64 mismatch)"
            )
        if scales_cols * group_size != in_features:
            raise QuantContractError(
                f"scales_cols ({scales_cols}) * group_size ({group_size}) != in_features ({in_features})"
            )

    return ValidatedQuantContract(
        bits=bits,
        group_size=group_size,
        out_features=n_w,
        in_features=inferred_k,
        w_cols=w_cols,
        scales_cols=scales_cols,
        scale_dtype=scale_dtype.lower(),
    )


@dataclass(frozen=True, slots=True)
class ValidatedMetal4Stride:
    """Verified macOS 27 Metal 4 sub-byte / 1-byte tensor stride contract."""

    k_logical: int
    s_elems: int
    bits: int
    data_row_bytes: int
    scale_row_bytes: int | None
    transpose_right: bool


def required_outer_stride_elems(k_logical: int, bits: int) -> int:
    """Compute required 128-byte-aligned element row stride ``S_elems`` per PLAN.md §3.6."""
    if k_logical <= 0 or k_logical % 32 != 0:
        raise StrideContractError(
            f"Metal 4 sub-byte/1-byte tensors require K > 0 and K % 32 == 0, got K={k_logical}"
        )
    if bits == 4:
        return align_up(k_logical, 256)
    if bits == 8:
        return align_up(k_logical, 128)
    if bits == 2:
        return align_up(k_logical, 512)
    raise StrideContractError(f"Unsupported sub-byte/1-byte bit width: {bits} (expected 2, 4, or 8)")


def validate_mxfp_padded_stride(
    *,
    k_logical: int,
    bits: int,
    data_row_bytes: int,
    scale_row_bytes: int | None = None,
    has_ue8m0_scale_plane: bool = True,
    data_offset_bytes: int = 0,
    scale_offset_bytes: int = 0,
    transpose_right: bool = True,
    require_ingot_page_offset: bool = False,
    packed_data: np.ndarray | None = None,
    scale_data: np.ndarray | None = None,
) -> ValidatedMetal4Stride:
    """Validate Metal 4 128-byte outer stride and coupled ``UE8M0`` scale-stride laws.

    Silicon-verified hardware rule (PLAN.md §3.6):
    - ``K % 32 == 0``
    - ``S_elems = align_up(K, 256)`` for 4-bit, ``align_up(K, 128)`` for 8-bit,
      ``align_up(K, 512)`` for 2-bit
    - ``data_row_bytes == S_elems * bits // 8`` (multiple of 128 bytes)
    - When ``has_ue8m0_scale_plane`` is True:
      - ``transpose_right`` MUST be True (NT ``[N, K]`` layout)
      - ``scale_row_bytes`` MUST equal ``S_elems // 32`` bytes (NOT ``K // 32``!),
        catching e.g. ``GPT-OSS-20B`` ``K = 2880 -> S_elems = 3072`` (96 B required, 90 B rejected)
    - Buffer plane byte offsets must be multiples of 128 B (or 16 KiB for ``ingot`` weights).
    - If ``packed_data`` / ``scale_data`` are provided, padding tail ``[K .. S_elems)`` must be 0.
    """
    s_elems = required_outer_stride_elems(k_logical, bits)
    expected_data_row_bytes = (s_elems * bits) // 8
    if expected_data_row_bytes % METAL4_STRIDE_ALIGN_BYTES != 0:
        raise AssertionError("Internal stride calculation must produce 128 B multiple")

    if data_row_bytes != expected_data_row_bytes:
        raise StrideContractError(
            f"Metal 4 {bits}-bit data_row_bytes mismatch for K={k_logical}: "
            f"expected {expected_data_row_bytes} B (S_elems={s_elems}), got {data_row_bytes} B"
        )

    offset_align = INGOT_PAGE_ALIGN_BYTES if require_ingot_page_offset else METAL4_STRIDE_ALIGN_BYTES
    if data_offset_bytes < 0 or data_offset_bytes % offset_align != 0:
        raise StrideContractError(
            f"data_offset_bytes ({data_offset_bytes}) must be a multiple of {offset_align} B"
        )

    expected_scale_row_bytes: int | None = None
    if has_ue8m0_scale_plane:
        if not transpose_right:
            raise StrideContractError(
                "UE8M0 tensor_plane_scales weights require NT layout (transpose_right=True); "
                "never pre-transpose MXFP4/MXFP8 weights to [K, N]"
            )
        expected_scale_row_bytes = s_elems // 32
        if scale_row_bytes is None:
            raise StrideContractError(
                f"scale_row_bytes is required for UE8M0 scale plane (expected {expected_scale_row_bytes} B)"
            )
        if scale_row_bytes != expected_scale_row_bytes:
            logical_scale_bytes = k_logical // 32
            raise StrideContractError(
                f"Coupled UE8M0 scale-stride law violated for K={k_logical} (S_elems={s_elems}): "
                f"expected scale_row_bytes={expected_scale_row_bytes} B (S_elems/32), "
                f"got {scale_row_bytes} B (logical K/32={logical_scale_bytes} B is invalid when S_elems > K)"
            )
        if scale_offset_bytes < 0 or scale_offset_bytes % offset_align != 0:
            raise StrideContractError(
                f"scale_offset_bytes ({scale_offset_bytes}) must be a multiple of {offset_align} B"
            )

    if packed_data is not None:
        if packed_data.ndim != 2 or packed_data.dtype != np.uint8:
            raise StrideContractError(
                f"packed_data must be 2D uint8, got shape={packed_data.shape}, dtype={packed_data.dtype}"
            )
        if packed_data.shape[1] != expected_data_row_bytes:
            raise StrideContractError(
                f"packed_data.shape[1] ({packed_data.shape[1]}) != expected {expected_data_row_bytes}"
            )
        logical_data_bytes = (k_logical * bits) // 8
        if logical_data_bytes < expected_data_row_bytes:
            if np.any(packed_data[:, logical_data_bytes:] != 0):
                raise StrideContractError(
                    f"Padding data tail [{logical_data_bytes}:{expected_data_row_bytes}] must be zero-filled"
                )

    if scale_data is not None and has_ue8m0_scale_plane:
        assert expected_scale_row_bytes is not None
        if scale_data.ndim != 2 or scale_data.dtype != np.uint8:
            raise StrideContractError(
                f"scale_data must be 2D uint8, got shape={scale_data.shape}, dtype={scale_data.dtype}"
            )
        if scale_data.shape[1] != expected_scale_row_bytes:
            raise StrideContractError(
                f"scale_data.shape[1] ({scale_data.shape[1]}) != expected {expected_scale_row_bytes}"
            )
        logical_scale_bytes = k_logical // 32
        if logical_scale_bytes < expected_scale_row_bytes:
            if np.any(scale_data[:, logical_scale_bytes:] != 0):
                raise StrideContractError(
                    f"Padding scale tail [{logical_scale_bytes}:{expected_scale_row_bytes}] must be zero-filled"
                )

    return ValidatedMetal4Stride(
        k_logical=k_logical,
        s_elems=s_elems,
        bits=bits,
        data_row_bytes=data_row_bytes,
        scale_row_bytes=expected_scale_row_bytes,
        transpose_right=transpose_right,
    )


def validate_safetensors_header_bounds(
    raw_bytes: bytes,
    *,
    is_ingot_core: bool = False,
    require_16k_alignment: bool = False,
) -> dict[str, dict[str, Any]]:
    """Validate raw safetensors file framing, header cap, non-overlapping spans, and 16 KiB alignment."""
    if len(raw_bytes) < 8:
        raise SafetensorsHeaderError("Safetensors payload shorter than 8-byte header length prefix")

    (header_len,) = struct.unpack_from("<Q", raw_bytes, 0)
    max_header = INGOT_MAX_HEADER_BYTES if is_ingot_core else SAFETENSORS_MAX_HEADER_BYTES
    if header_len == 0 or header_len > max_header:
        raise SafetensorsHeaderError(
            f"Safetensors header_len ({header_len}) out of allowed range (0, {max_header}]"
        )
    data_start = 8 + header_len
    if data_start > len(raw_bytes):
        raise SafetensorsHeaderError(
            f"Safetensors header_len ({header_len}) exceeds payload length ({len(raw_bytes)})"
        )
    if require_16k_alignment and data_start % INGOT_PAGE_ALIGN_BYTES != 0:
        raise SafetensorsHeaderError(
            f"ingot header end ({data_start}) is not {INGOT_PAGE_ALIGN_BYTES}-byte aligned"
        )

    try:
        header = json.loads(raw_bytes[8:data_start].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SafetensorsHeaderError(f"Malformed safetensors JSON header: {exc}") from exc

    if not isinstance(header, dict):
        raise SafetensorsHeaderError("Safetensors JSON header must be an object")

    payload_size = len(raw_bytes) - data_start
    spans: list[tuple[int, int, str]] = []
    tensors: dict[str, dict[str, Any]] = {}

    for name, meta in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(meta, dict) or "data_offsets" not in meta:
            raise SafetensorsHeaderError(f"Tensor {name!r} missing data_offsets")
        offsets = meta["data_offsets"]
        if not isinstance(offsets, list) or len(offsets) != 2:
            raise SafetensorsHeaderError(f"Tensor {name!r} data_offsets must be [start, end]")
        start, end = int(offsets[0]), int(offsets[1])
        if start < 0 or end < start or end > payload_size:
            raise SafetensorsHeaderError(
                f"Tensor {name!r} bounds [{start}, {end}] outside payload size {payload_size}"
            )
        if require_16k_alignment and not name.startswith("align."):
            if (data_start + start) % INGOT_PAGE_ALIGN_BYTES != 0:
                raise SafetensorsHeaderError(
                    f"ingot tensor {name!r} absolute offset {data_start + start} "
                    f"is not {INGOT_PAGE_ALIGN_BYTES}-byte aligned"
                )
        spans.append((start, end, name))
        tensors[name] = meta

    spans.sort(key=lambda s: (s[0], s[1]))
    cursor = 0
    for start, end, name in spans:
        if start < cursor:
            raise SafetensorsHeaderError(
                f"Overlapping safetensors payload detected at tensor {name!r} (start={start} < prev_end={cursor})"
            )
        if start > cursor:
            raise SafetensorsHeaderError(
                f"Gap detected in safetensors payload before tensor {name!r} (expected {cursor}, got {start})"
            )
        cursor = end

    if cursor != payload_size:
        raise SafetensorsHeaderError(
            f"Trailing unreferenced bytes in safetensors payload: covered {cursor} of {payload_size} B"
        )

    return tensors


__all__ = [
    "ConfigValidationError",
    "INGOT_MAX_HEADER_BYTES",
    "QuantContractError",
    "SAFETENSORS_MAX_HEADER_BYTES",
    "SafetensorsHeaderError",
    "StrideContractError",
    "ValidatedMetal4Stride",
    "ValidatedQuantContract",
    "required_outer_stride_elems",
    "validate_mxfp_padded_stride",
    "validate_qwen3_config",
    "validate_safetensors_header_bounds",
    "validate_safetensors_quant_contract",
]
