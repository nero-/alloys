"""Pure-NumPy bit-exact quantization & numerical safety references (FP64 dequant).

Implements every Mac-native and compatibility format in PLAN.md §5 and VERDICT.md:
1. OCP ``MXFP4`` (``E2M1``, g32, ``UE8M0``, ``S_elems = align_up(K, 256)``,
   scale stride ``S_elems // 32`` bytes, NT ``[N, K]`` layout).
2. OCP ``MXFP8`` (``E4M3FN``, g32, ``UE8M0``, ``S_elems = align_up(K, 128)``,
   scale stride ``S_elems // 32`` bytes).
3. Signed ``INT4`` g64 ``QA8`` (``q_s = q ^ 0x8``, ``B' = B + 8 * S``),
   lossless g128 -> 2xg64 split, plus AWQ / GGUF ``Q4_0`` / GGUF ``Q4_K``
   nibble de-interleave reference repacks.
4. Per-row power-of-two ``bfloat -> half`` pre-scale reference for
   ``half x metal_fp4_e2m1_format`` (preserving full BF16 range including
   ``|x| = 1e5`` outliers with zero mantissa loss).
5. Block-16 ``4o6kv`` (``E2M1 + E4M3`` 4-or-6 L1-MAE) K/V quantize & dequantize.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from alloys.recipes._types import align_up

# OCP FP4 E2M1 codebook: index 0..7 positive, 8..15 negative (sign bit 0x8).
FP4_E2M1_LUT: np.ndarray = np.array(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=np.float64,
)

# AWQ uint32 word nibble shifts (in 4-bit nibble units) to recover logical
# elements 0..7 (R1-formats.md / mlx-lm utils.py:104).
AWQ_NIBBLE_SHIFTS: tuple[int, ...] = (0, 4, 1, 5, 2, 6, 3, 7)


def _build_fp8_e4m3_lut() -> np.ndarray:
    """Exact 256-entry OCP FP8 E4M3FN lookup table in FP64 (0x7F and 0xFF are NaN)."""
    lut = np.empty(256, dtype=np.float64)
    for code in range(256):
        sign = -1.0 if (code & 0x80) else 1.0
        exp = (code >> 3) & 0x0F
        mant = code & 0x07
        if exp == 0x0F and mant == 0x07:
            lut[code] = np.nan
        elif exp == 0:
            lut[code] = sign * (mant / 8.0) * (2.0**-6)
        else:
            lut[code] = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return lut


FP8_E4M3_LUT: np.ndarray = _build_fp8_e4m3_lut()
_FP8_E4M3_POS_MAGS: np.ndarray = FP8_E4M3_LUT[:127].copy()  # 0.0 .. 448.0 strictly increasing
_FP8_E4M3_MAX: float = 448.0


def bf16_round(x: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 round-to-nearest-even conversion to BF16 (returned as float32)."""
    f32 = np.asarray(x, dtype=np.float32)
    u32 = f32.view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFF_FFFF)) > np.uint32(0x7F80_0000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    rounded = (u32 + rounding_bias) & np.uint32(0xFFFF_0000)
    qnan = (u32 & np.uint32(0xFFFF_0000)) | np.uint32(0x0040_0000)
    out = np.where(is_nan, qnan, rounded).astype(np.uint32)
    return out.view(np.float32)


def quantize_fp4_e2m1(x: np.ndarray) -> np.ndarray:
    """Quantize finite floats to 4-bit OCP ``E2M1`` codes (uint8 in ``0..15``, RNE)."""
    arr = np.asarray(x, dtype=np.float64)
    sign = np.signbit(arr).astype(np.uint8) << np.uint8(3)
    a = np.abs(arr)

    # IEEE-754 ties-to-even midpoints between {0, 0.5, 1, 1.5, 2, 3, 4, 6}:
    # even indices {0, 2, 4, 6} win exact midpoint ties.
    mag = np.zeros_like(a, dtype=np.uint8)
    mag = np.where((a > 0.25) & (a < 0.75), np.uint8(1), mag)
    mag = np.where((a >= 0.75) & (a <= 1.25), np.uint8(2), mag)
    mag = np.where((a > 1.25) & (a < 1.75), np.uint8(3), mag)
    mag = np.where((a >= 1.75) & (a <= 2.5), np.uint8(4), mag)
    mag = np.where((a > 2.5) & (a < 3.5), np.uint8(5), mag)
    mag = np.where((a >= 3.5) & (a <= 5.0), np.uint8(6), mag)
    mag = np.where(a > 5.0, np.uint8(7), mag)
    return (sign | mag).astype(np.uint8)


def dequantize_fp4_e2m1(codes: np.ndarray) -> np.ndarray:
    """Decode uint8 ``E2M1`` nibble codes (``0..15``) to exact FP64 values."""
    idx = np.asarray(codes, dtype=np.uint8) & np.uint8(0x0F)
    return FP4_E2M1_LUT[idx]


def quantize_fp8_e4m3(x: np.ndarray) -> np.ndarray:
    """Quantize floats to 8-bit OCP ``E4M3FN`` codes (uint8, RNE, saturating to +-448.0)."""
    arr = np.asarray(x, dtype=np.float64)
    is_nan = np.isnan(arr)
    sign = np.signbit(arr).astype(np.uint8) << np.uint8(7)
    a = np.minimum(np.abs(np.where(is_nan, 0.0, arr)), _FP8_E4M3_MAX)

    hi = np.searchsorted(_FP8_E4M3_POS_MAGS, a, side="left")
    hi = np.minimum(hi, 126)
    lo = np.maximum(hi - 1, 0)

    d_lo = a - _FP8_E4M3_POS_MAGS[lo]
    d_hi = _FP8_E4M3_POS_MAGS[hi] - a

    choose_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((hi & 1) == 0))
    mag = np.where(choose_hi, hi, lo).astype(np.uint8)
    encoded = (sign | mag).astype(np.uint8)
    return np.where(is_nan, np.uint8(0x7F), encoded).astype(np.uint8)


def dequantize_fp8_e4m3(codes: np.ndarray) -> np.ndarray:
    """Decode uint8 ``E4M3FN`` bytes to exact FP64 values (0x7F/0xFF -> NaN)."""
    return FP8_E4M3_LUT[np.asarray(codes, dtype=np.uint8)]


def ue8m0_to_fp64(scales: np.ndarray) -> np.ndarray:
    """Decode ``UE8M0`` biased-127 exponent bytes to exact FP64 powers of two (255 -> NaN)."""
    u = np.asarray(scales, dtype=np.uint8)
    exps = u.astype(np.int32) - 127
    vals = np.ldexp(1.0, np.where(u == 255, 0, exps))
    return np.where(u == 255, np.nan, vals).astype(np.float64)


def _compute_ue8m0_scales(amax: np.ndarray, emax_elem: int) -> np.ndarray:
    """OCP MX v1.0 shared UE8M0 exponent: ``floor(log2(amax)) - emax_elem + 127``."""
    safe = np.where(amax > 0.0, amax, 1.0)
    shared_exp = np.floor(np.log2(safe)).astype(np.int32) - emax_elem
    biased = np.clip(shared_exp + 127, 0, 254).astype(np.uint8)
    return np.where(amax > 0.0, biased, np.uint8(0)).astype(np.uint8)


def _pack_nibbles_even_low(nibbles: np.ndarray) -> np.ndarray:
    """Pack uint8 4-bit codes ``[..., 2*M]`` into ``byte[i] = elem[2i] | (elem[2i+1] << 4)``."""
    if nibbles.shape[-1] % 2 != 0:
        raise ValueError(f"Last dimension must be even for 4-bit packing, got {nibbles.shape[-1]}")
    lo = nibbles[..., 0::2] & np.uint8(0x0F)
    hi = (nibbles[..., 1::2] & np.uint8(0x0F)) << np.uint8(4)
    return (lo | hi).astype(np.uint8)


def _unpack_nibbles_even_low(packed: np.ndarray) -> np.ndarray:
    """Unpack ``byte[i] = elem[2i] | (elem[2i+1] << 4)`` into uint8 nibbles ``[..., 2*M]``."""
    p = np.asarray(packed, dtype=np.uint8)
    out = np.empty((*p.shape[:-1], p.shape[-1] * 2), dtype=np.uint8)
    out[..., 0::2] = p & np.uint8(0x0F)
    out[..., 1::2] = (p >> np.uint8(4)) & np.uint8(0x0F)
    return out


# ---------------------------------------------------------------------------
# 1. OCP MXFP4 (E2M1, g32, UE8M0) — Metal 4 native multi-plane format
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MXFP4Tensor:
    """Metal 4 NT ``[N, K]`` OCP MXFP4 tensor with coupled 128 B / ``S_elems // 32`` strides."""

    packed: np.ndarray  # uint8 [N, S_elems // 2]
    scales: np.ndarray  # uint8 [N, S_elems // 32] (UE8M0)
    n_rows: int
    k_logical: int
    s_elems: int


def quantize_mxfp4(w: np.ndarray) -> MXFP4Tensor:
    """Quantize 2D NT weight ``[N, K]`` (``K % 32 == 0``) to Metal 4 OCP MXFP4."""
    arr = np.asarray(w, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"quantize_mxfp4 expects 2D [N, K], got shape {arr.shape}")
    n_rows, k_logical = arr.shape
    if k_logical <= 0 or k_logical % 32 != 0:
        raise ValueError(f"MXFP4 requires K > 0 and K % 32 == 0, got K={k_logical}")

    s_elems = align_up(k_logical, 256)
    padded = np.zeros((n_rows, s_elems), dtype=np.float64)
    padded[:, :k_logical] = arr

    blocks = padded.reshape(n_rows, s_elems // 32, 32)
    amax = np.max(np.abs(blocks), axis=-1)
    scales = _compute_ue8m0_scales(amax, emax_elem=2)
    # Zero padding scale groups [K // 32 .. S_elems // 32).
    if s_elems > k_logical:
        scales[:, k_logical // 32 :] = np.uint8(0)

    scale_f64 = ue8m0_to_fp64(scales)[..., None]
    normalized = np.where(amax[..., None] > 0.0, blocks / scale_f64, 0.0)
    codes = quantize_fp4_e2m1(normalized).reshape(n_rows, s_elems)
    if s_elems > k_logical:
        codes[:, k_logical:] = np.uint8(0)

    packed = _pack_nibbles_even_low(codes)
    return MXFP4Tensor(
        packed=packed,
        scales=scales,
        n_rows=n_rows,
        k_logical=k_logical,
        s_elems=s_elems,
    )


def dequantize_mxfp4_fp64(
    packed: np.ndarray,
    scales: np.ndarray,
    *,
    k_logical: int | None = None,
) -> np.ndarray:
    """Bit-exact FP64 dequantization of Metal 4 OCP MXFP4 ``packed`` + ``UE8M0`` ``scales``."""
    p = np.asarray(packed, dtype=np.uint8)
    s = np.asarray(scales, dtype=np.uint8)
    if p.ndim != 2 or s.ndim != 2 or p.shape[0] != s.shape[0]:
        raise ValueError(f"Incompatible MXFP4 shapes: packed={p.shape}, scales={s.shape}")

    n_rows = p.shape[0]
    s_elems = p.shape[1] * 2
    if s_elems % 256 != 0:
        raise ValueError(f"MXFP4 S_elems ({s_elems}) must be a multiple of 256 (128 B row stride)")
    if s.shape[1] != s_elems // 32:
        raise ValueError(
            f"MXFP4 scale row stride ({s.shape[1]} B) must equal S_elems // 32 ({s_elems // 32} B)"
        )

    k = s_elems if k_logical is None else k_logical
    if k <= 0 or k > s_elems or k % 32 != 0:
        raise ValueError(f"Invalid k_logical={k} for s_elems={s_elems}")
    if align_up(k, 256) != s_elems:
        raise ValueError(f"s_elems ({s_elems}) != align_up(k_logical={k}, 256)")

    codes = _unpack_nibbles_even_low(p)
    if s_elems > k:
        if np.any(codes[:, k:] != 0):
            raise ValueError("Non-zero padding nibbles found in MXFP4 tail [K..S_elems)")
        if np.any(s[:, k // 32 :] != 0):
            raise ValueError("Non-zero padding scale bytes found in MXFP4 scale tail")

    vals = dequantize_fp4_e2m1(codes).reshape(n_rows, s_elems // 32, 32)
    scale_f64 = ue8m0_to_fp64(s)[..., None]
    out = (vals * scale_f64).reshape(n_rows, s_elems)
    return out[:, :k].astype(np.float64, copy=False)


# ---------------------------------------------------------------------------
# 2. OCP MXFP8 (E4M3FN, g32, UE8M0)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MXFP8Tensor:
    """Metal 4 NT ``[N, K]`` OCP MXFP8 tensor with 128 B data stride and ``S_elems // 32`` scale stride."""

    packed: np.ndarray  # uint8 [N, S_elems] (E4M3FN)
    scales: np.ndarray  # uint8 [N, S_elems // 32] (UE8M0)
    n_rows: int
    k_logical: int
    s_elems: int


def quantize_mxfp8(w: np.ndarray) -> MXFP8Tensor:
    """Quantize 2D NT tensor ``[N, K]`` (``K % 32 == 0``) to Metal 4 OCP MXFP8."""
    arr = np.asarray(w, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"quantize_mxfp8 expects 2D [N, K], got shape {arr.shape}")
    n_rows, k_logical = arr.shape
    if k_logical <= 0 or k_logical % 32 != 0:
        raise ValueError(f"MXFP8 requires K > 0 and K % 32 == 0, got K={k_logical}")

    s_elems = align_up(k_logical, 128)
    padded = np.zeros((n_rows, s_elems), dtype=np.float64)
    padded[:, :k_logical] = arr

    blocks = padded.reshape(n_rows, s_elems // 32, 32)
    amax = np.max(np.abs(blocks), axis=-1)
    scales = _compute_ue8m0_scales(amax, emax_elem=8)
    if s_elems > k_logical:
        scales[:, k_logical // 32 :] = np.uint8(0)

    scale_f64 = ue8m0_to_fp64(scales)[..., None]
    normalized = np.where(amax[..., None] > 0.0, blocks / scale_f64, 0.0)
    packed = quantize_fp8_e4m3(normalized).reshape(n_rows, s_elems)
    if s_elems > k_logical:
        packed[:, k_logical:] = np.uint8(0)

    return MXFP8Tensor(
        packed=packed,
        scales=scales,
        n_rows=n_rows,
        k_logical=k_logical,
        s_elems=s_elems,
    )


def dequantize_mxfp8_fp64(
    packed: np.ndarray,
    scales: np.ndarray,
    *,
    k_logical: int | None = None,
) -> np.ndarray:
    """Bit-exact FP64 dequantization of Metal 4 OCP MXFP8 ``packed`` + ``UE8M0`` ``scales``."""
    p = np.asarray(packed, dtype=np.uint8)
    s = np.asarray(scales, dtype=np.uint8)
    if p.ndim != 2 or s.ndim != 2 or p.shape[0] != s.shape[0]:
        raise ValueError(f"Incompatible MXFP8 shapes: packed={p.shape}, scales={s.shape}")

    n_rows, s_elems = p.shape
    if s_elems % 128 != 0:
        raise ValueError(f"MXFP8 S_elems ({s_elems}) must be a multiple of 128 (128 B row stride)")
    if s.shape[1] != s_elems // 32:
        raise ValueError(
            f"MXFP8 scale row stride ({s.shape[1]} B) must equal S_elems // 32 ({s_elems // 32} B)"
        )

    k = s_elems if k_logical is None else k_logical
    if k <= 0 or k > s_elems or k % 32 != 0:
        raise ValueError(f"Invalid k_logical={k} for s_elems={s_elems}")
    if align_up(k, 128) != s_elems:
        raise ValueError(f"s_elems ({s_elems}) != align_up(k_logical={k}, 128)")

    if s_elems > k:
        if np.any(p[:, k:] != 0):
            raise ValueError("Non-zero padding bytes found in MXFP8 tail [K..S_elems)")
        if np.any(s[:, k // 32 :] != 0):
            raise ValueError("Non-zero padding scale bytes found in MXFP8 scale tail")

    vals = dequantize_fp8_e4m3(p).reshape(n_rows, s_elems // 32, 32)
    scale_f64 = ue8m0_to_fp64(s)[..., None]
    out = (vals * scale_f64).reshape(n_rows, s_elems)
    return out[:, :k].astype(np.float64, copy=False)


# ---------------------------------------------------------------------------
# 3. Signed INT4 QA8 (q_s = q ^ 0x8, B' = B + 8*S), g128->2xg64 split,
#    AWQ / GGUF Q4_0 / GGUF Q4_K reference repacks
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class QA8Tensor:
    """Signed ``INT4`` affine tensor for Metal 4 ``QA8`` (``int8_t x int4b_format -> int32_t``).

    Codes are stored as 4-bit two's-complement nibbles ``q_s in [-8, 7]`` packed
    2 per byte (``byte[i] = (q_s[2i] & 0xF) | ((q_s[2i+1] & 0xF) << 4)``),
    padded to ``S_elems = align_up(K, 256)``.
    Dequantization formula: ``w = scales * q_s + biases``.
    """

    packed: np.ndarray  # uint8 [N, S_elems // 2]
    scales: np.ndarray  # float64/float32 [N, S_elems // group_size]
    biases: np.ndarray  # float64/float32 [N, S_elems // group_size] (B' = B + 8*S)
    n_rows: int
    k_logical: int
    s_elems: int
    group_size: int


def unsigned_to_signed_qa8(
    q_unsigned: np.ndarray,
    scales: np.ndarray,
    biases: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact algebraic conversion from unsigned affine ``w = S*q + B`` to signed ``QA8``.

    Applies ``q_s_nibble = q ^ 0x8`` (which maps unsigned ``q in [0, 15]`` to
    4-bit two's-complement ``q - 8 in [-8, 7]``) and ``B' = B + 8 * S`` so
    ``S * signed_int4(q_s_nibble) + B' == S * q + B`` identically (including
    when ``S`` is negative).
    """
    q_u = np.asarray(q_unsigned, dtype=np.uint8)
    if np.any(q_u > 15):
        raise ValueError("q_unsigned values must lie in [0, 15]")
    s = np.asarray(scales, dtype=np.float64)
    b = np.asarray(biases, dtype=np.float64)
    q_signed_nibbles = (q_u ^ np.uint8(0x08)).astype(np.uint8)
    biases_shifted = b + 8.0 * s
    return q_signed_nibbles, s.copy(), biases_shifted


def pack_int4_qa8(
    q_signed_nibbles: np.ndarray,
    scales: np.ndarray,
    biases_shifted: np.ndarray,
    *,
    group_size: int = 64,
) -> QA8Tensor:
    """Pack signed 4-bit two's-complement nibbles ``[N, K]`` into padded ``QA8Tensor``."""
    q_nib = np.asarray(q_signed_nibbles, dtype=np.uint8)
    s = np.asarray(scales, dtype=np.float64)
    b = np.asarray(biases_shifted, dtype=np.float64)
    if q_nib.ndim != 2:
        raise ValueError(f"Expected 2D nibbles [N, K], got {q_nib.shape}")
    n_rows, k_logical = q_nib.shape
    if group_size not in (32, 64, 128):
        raise ValueError(f"Unsupported QA8 group_size: {group_size}")
    if k_logical <= 0 or k_logical % group_size != 0:
        raise ValueError(f"K ({k_logical}) must be a positive multiple of group_size ({group_size})")
    expected_groups = k_logical // group_size
    if s.shape != (n_rows, expected_groups) or b.shape != (n_rows, expected_groups):
        raise ValueError(
            f"scales {s.shape} / biases {b.shape} must have shape {(n_rows, expected_groups)}"
        )

    s_elems = align_up(k_logical, 256)
    padded_nib = np.zeros((n_rows, s_elems), dtype=np.uint8)
    padded_nib[:, :k_logical] = q_nib & np.uint8(0x0F)

    padded_groups = s_elems // group_size
    padded_s = np.zeros((n_rows, padded_groups), dtype=np.float64)
    padded_b = np.zeros((n_rows, padded_groups), dtype=np.float64)
    padded_s[:, :expected_groups] = s
    padded_b[:, :expected_groups] = b

    return QA8Tensor(
        packed=_pack_nibbles_even_low(padded_nib),
        scales=padded_s,
        biases=padded_b,
        n_rows=n_rows,
        k_logical=k_logical,
        s_elems=s_elems,
        group_size=group_size,
    )


def dequantize_int4_qa8_fp64(tensor: QA8Tensor) -> np.ndarray:
    """Bit-exact FP64 dequantization of signed ``QA8Tensor`` (``w = S * q_s + B'``)."""
    nibbles = _unpack_nibbles_even_low(tensor.packed)
    if tensor.s_elems > tensor.k_logical:
        if np.any(nibbles[:, tensor.k_logical :] != 0):
            raise ValueError("Non-zero padding nibbles in QA8Tensor tail")
    # Sign-extend 4-bit two's complement: values 8..15 become -8..-1.
    q_signed = nibbles.astype(np.int16)
    q_signed = np.where(q_signed >= 8, q_signed - 16, q_signed).astype(np.float64)

    g = tensor.group_size
    blocks = q_signed.reshape(tensor.n_rows, tensor.s_elems // g, g)
    out = (blocks * tensor.scales[..., None] + tensor.biases[..., None]).reshape(
        tensor.n_rows, tensor.s_elems
    )
    return out[:, : tensor.k_logical].astype(np.float64, copy=False)


def quantize_int4_qa8(w: np.ndarray, *, group_size: int = 64) -> QA8Tensor:
    """Quantize 2D ``[N, K]`` weights to unsigned affine and convert losslessly to signed ``QA8``."""
    arr = np.asarray(w, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {arr.shape}")
    n_rows, k_logical = arr.shape
    if group_size not in (32, 64):
        raise ValueError(f"Serving QA8 requires group_size in {{32, 64}}, got {group_size}")
    if k_logical <= 0 or k_logical % group_size != 0:
        raise ValueError(f"K ({k_logical}) must be a positive multiple of group_size ({group_size})")

    blocks = arr.reshape(n_rows, k_logical // group_size, group_size)
    w_min = np.min(blocks, axis=-1)
    w_max = np.max(blocks, axis=-1)
    span = w_max - w_min
    scales = np.where(span > 0.0, span / 15.0, 0.0)
    biases = w_min

    q_u = np.where(
        scales[..., None] > 0.0,
        np.clip(np.rint((blocks - biases[..., None]) / np.where(scales[..., None] > 0.0, scales[..., None], 1.0)), 0, 15),
        0,
    ).astype(np.uint8).reshape(n_rows, k_logical)

    q_signed_nibbles, s_out, b_shifted = unsigned_to_signed_qa8(q_u, scales, biases)
    return pack_int4_qa8(q_signed_nibbles, s_out, b_shifted, group_size=group_size)


def split_affine_g128_to_g64(tensor: QA8Tensor) -> QA8Tensor:
    """Losslessly split a group-128 ``QA8Tensor`` into two identical group-64 entries (R1)."""
    if tensor.group_size != 128:
        raise ValueError(f"Expected group_size == 128 for split, got {tensor.group_size}")
    scales_g64 = np.repeat(tensor.scales, 2, axis=1)
    biases_g64 = np.repeat(tensor.biases, 2, axis=1)
    return QA8Tensor(
        packed=tensor.packed.copy(),
        scales=scales_g64,
        biases=biases_g64,
        n_rows=tensor.n_rows,
        k_logical=tensor.k_logical,
        s_elems=tensor.s_elems,
        group_size=64,
    )


def _unpack_awq_u32(packed_u32: np.ndarray) -> np.ndarray:
    """De-interleave AWQ GEMM uint32 words ``[R, C // 8]`` -> logical uint8 nibbles ``[R, C]``."""
    w = np.asarray(packed_u32, dtype=np.uint32)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D AWQ uint32 tensor, got {w.shape}")
    rows, words = w.shape
    out = np.empty((rows, words, 8), dtype=np.uint8)
    for logical_idx, nibble_shift in enumerate(AWQ_NIBBLE_SHIFTS):
        out[:, :, logical_idx] = ((w >> np.uint32(4 * nibble_shift)) & np.uint32(0x0F)).astype(
            np.uint8
        )
    return out.reshape(rows, words * 8)


def dequantize_awq_raw_fp64(
    qweight_u32: np.ndarray,
    scales: np.ndarray,
    qzeros_u32: np.ndarray | None = None,
    *,
    group_size: int = 128,
) -> np.ndarray:
    """Reference FP64 dequantization of AWQ GEMM tensors, returned in NT ``[N, K]`` layout."""
    q_kn = _unpack_awq_u32(qweight_u32)  # [K, N]
    k_dim, n_dim = q_kn.shape
    s = np.asarray(scales, dtype=np.float64)
    if s.shape != (k_dim // group_size, n_dim):
        raise ValueError(f"AWQ scales shape {s.shape} != {(k_dim // group_size, n_dim)}")
    if qzeros_u32 is not None:
        z = _unpack_awq_u32(qzeros_u32).astype(np.float64)  # [K // G, N]
        if z.shape != s.shape:
            raise ValueError(f"Unpacked AWQ qzeros shape {z.shape} != scales shape {s.shape}")
    else:
        # Symmetric AWQ (zero_point=False): fixed zero point = 8 (R1-formats.md).
        z = np.full_like(s, 8.0)

    q_blocks = q_kn.reshape(k_dim // group_size, group_size, n_dim).astype(np.float64)
    w_kn = ((q_blocks - z[:, None, :]) * s[:, None, :]).reshape(k_dim, n_dim)
    return w_kn.T.astype(np.float64, copy=True)  # NT [N, K]


def repack_awq_to_qa8(
    qweight_u32: np.ndarray,
    scales: np.ndarray,
    qzeros_u32: np.ndarray | None = None,
    *,
    group_size: int = 128,
) -> QA8Tensor:
    """Lossless AWQ GEMM repack: de-interleave, transpose to NT ``[N, K]``, flip to QA8, split g128->g64."""
    q_kn = _unpack_awq_u32(qweight_u32)  # [K, N]
    q_nk = np.ascontiguousarray(q_kn.T)  # [N, K]
    s_nk = np.ascontiguousarray(np.asarray(scales, dtype=np.float64).T)  # [N, K // G]

    if qzeros_u32 is not None:
        z_nk = np.ascontiguousarray(_unpack_awq_u32(qzeros_u32).astype(np.float64).T)
        biases_nk = -z_nk * s_nk
    else:
        biases_nk = -8.0 * s_nk

    q_signed_nibbles, s_out, b_shifted = unsigned_to_signed_qa8(q_nk, s_nk, biases_nk)
    qa8 = pack_int4_qa8(q_signed_nibbles, s_out, b_shifted, group_size=group_size)
    if group_size == 128:
        return split_affine_g128_to_g64(qa8)
    return qa8


def dequantize_gguf_q4_0_raw_fp64(
    blocks_bytes: bytes | np.ndarray,
    *,
    n_rows: int,
    k_cols: int,
) -> np.ndarray:
    """Reference FP64 dequantization of GGUF ``Q4_0`` (18 B per 32-element block; half-split nibbles)."""
    if k_cols <= 0 or k_cols % 32 != 0:
        raise ValueError(f"GGUF Q4_0 requires k_cols % 32 == 0, got {k_cols}")
    n_blocks_per_row = k_cols // 32
    expected_bytes = n_rows * n_blocks_per_row * 18
    raw = np.frombuffer(blocks_bytes, dtype=np.uint8)
    if raw.size != expected_bytes:
        raise ValueError(f"Expected {expected_bytes} bytes for Q4_0 [{n_rows}, {k_cols}], got {raw.size}")

    blocks = raw.reshape(n_rows, n_blocks_per_row, 18)
    d = np.ascontiguousarray(blocks[:, :, :2]).view(np.float16).reshape(n_rows, n_blocks_per_row).astype(np.float64)
    qs = blocks[:, :, 2:]  # [N, B, 16]
    # Half-split nibble layout: byte j holds element j (low) and element j+16 (high).
    q_lo = (qs & np.uint8(0x0F)).astype(np.float64)
    q_hi = ((qs >> np.uint8(4)) & np.uint8(0x0F)).astype(np.float64)
    q = np.concatenate([q_lo, q_hi], axis=-1)  # [N, B, 32]
    return ((q - 8.0) * d[..., None]).reshape(n_rows, k_cols)


def repack_gguf_q4_0_to_qa8(
    blocks_bytes: bytes | np.ndarray,
    *,
    n_rows: int,
    k_cols: int,
) -> QA8Tensor:
    """Lossless GGUF ``Q4_0`` repack to signed ``QA8`` g32 (``bias = -8*d`` -> ``bias' = 0``)."""
    if k_cols <= 0 or k_cols % 32 != 0:
        raise ValueError(f"GGUF Q4_0 requires k_cols % 32 == 0, got {k_cols}")
    n_blocks_per_row = k_cols // 32
    raw = np.frombuffer(blocks_bytes, dtype=np.uint8)
    expected_bytes = n_rows * n_blocks_per_row * 18
    if raw.size != expected_bytes:
        raise ValueError(f"Expected {expected_bytes} bytes for Q4_0, got {raw.size}")

    blocks = raw.reshape(n_rows, n_blocks_per_row, 18)
    d = np.ascontiguousarray(blocks[:, :, :2]).view(np.float16).reshape(n_rows, n_blocks_per_row).astype(np.float64)
    qs = blocks[:, :, 2:]
    q_u = np.concatenate([qs & np.uint8(0x0F), (qs >> np.uint8(4)) & np.uint8(0x0F)], axis=-1).reshape(
        n_rows, k_cols
    )
    biases = -8.0 * d
    q_signed_nibbles, s_out, b_shifted = unsigned_to_signed_qa8(q_u, d, biases)
    return pack_int4_qa8(q_signed_nibbles, s_out, b_shifted, group_size=32)


def _decode_q4_k_scales_mins(scales_12: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decode llama.cpp ``get_scale_min_k4`` 12-byte 6-bit packed header -> ``(sc[8], m[8])``."""
    s = scales_12.astype(np.uint16)
    sc = np.empty((*s.shape[:-1], 8), dtype=np.float64)
    m = np.empty((*s.shape[:-1], 8), dtype=np.float64)
    for j in range(4):
        sc[..., j] = (s[..., j] & 63).astype(np.float64)
        m[..., j] = (s[..., j + 4] & 63).astype(np.float64)
    for j in range(4, 8):
        sc[..., j] = ((s[..., j + 4] & 0x0F) | ((s[..., j - 4] >> 6) << 4)).astype(np.float64)
        m[..., j] = ((s[..., j + 4] >> 4) | ((s[..., j] >> 6) << 4)).astype(np.float64)
    return sc, m


def _unpack_q4_k_blocks(
    blocks_bytes: bytes | np.ndarray,
    *,
    n_rows: int,
    k_cols: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse 144-byte GGUF ``Q4_K`` super-blocks (QK_K=256) into ``(q_u, scales, biases)``."""
    if k_cols <= 0 or k_cols % 256 != 0:
        raise ValueError(f"GGUF Q4_K requires k_cols % 256 == 0, got {k_cols}")
    n_super = k_cols // 256
    expected_bytes = n_rows * n_super * 144
    raw = np.frombuffer(blocks_bytes, dtype=np.uint8)
    if raw.size != expected_bytes:
        raise ValueError(f"Expected {expected_bytes} bytes for Q4_K, got {raw.size}")

    sb = raw.reshape(n_rows, n_super, 144)
    d = np.ascontiguousarray(sb[:, :, 0:2]).view(np.float16).reshape(n_rows, n_super).astype(np.float64)
    dmin = np.ascontiguousarray(sb[:, :, 2:4]).view(np.float16).reshape(n_rows, n_super).astype(np.float64)
    sc, m = _decode_q4_k_scales_mins(sb[:, :, 4:16])  # [N, n_super, 8]

    scales = (d[..., None] * sc).reshape(n_rows, n_super * 8)
    biases = (-dmin[..., None] * m).reshape(n_rows, n_super * 8)

    # De-interleave four 32-byte chunks: chunk c -> group 2c (low nibbles) & group 2c+1 (high nibbles).
    qs = sb[:, :, 16:144].reshape(n_rows, n_super, 4, 32)
    q_groups = np.empty((n_rows, n_super, 8, 32), dtype=np.uint8)
    for c in range(4):
        q_groups[:, :, 2 * c, :] = qs[:, :, c, :] & np.uint8(0x0F)
        q_groups[:, :, 2 * c + 1, :] = (qs[:, :, c, :] >> np.uint8(4)) & np.uint8(0x0F)

    return q_groups.reshape(n_rows, k_cols), scales, biases


def dequantize_gguf_q4_k_raw_fp64(
    blocks_bytes: bytes | np.ndarray,
    *,
    n_rows: int,
    k_cols: int,
) -> np.ndarray:
    """Reference FP64 dequantization of GGUF ``Q4_K`` (``w = (d*sc)*q - dmin*m``)."""
    q_u, scales, biases = _unpack_q4_k_blocks(blocks_bytes, n_rows=n_rows, k_cols=k_cols)
    q_blocks = q_u.reshape(n_rows, k_cols // 32, 32).astype(np.float64)
    return (q_blocks * scales[..., None] + biases[..., None]).reshape(n_rows, k_cols)


def repack_gguf_q4_k_to_qa8(
    blocks_bytes: bytes | np.ndarray,
    *,
    n_rows: int,
    k_cols: int,
) -> QA8Tensor:
    """Lossless GGUF ``Q4_K`` repack (nibble de-interleave + 6-bit scale/min decode) to ``QA8`` g32."""
    q_u, scales, biases = _unpack_q4_k_blocks(blocks_bytes, n_rows=n_rows, k_cols=k_cols)
    q_signed_nibbles, s_out, b_shifted = unsigned_to_signed_qa8(q_u, scales, biases)
    return pack_int4_qa8(q_signed_nibbles, s_out, b_shifted, group_size=32)


# ---------------------------------------------------------------------------
# 4. Per-Row Power-of-Two bfloat -> half Pre-Scale (PLAN.md §5)
# ---------------------------------------------------------------------------


def prescale_bfloat_to_half(
    x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-row power-of-two ``bfloat -> half`` pre-scale preserving full BF16 range.

    For each row ``i`` of BF16 activations ``x[..., K]``, selects an integer
    exponent ``e_i`` so ``s_i = 2^{e_i}`` maps ``max(|x_i|) / s_i`` safely inside
    normal FP16 range (avoiding overflow on ``|x| = 1e5`` .. ``3.38e38`` and
    underflow on tiny rows) while keeping ``bfloat16 -> float16`` mantissa-lossless.

    Returns ``(x_half [float16], row_exponents [int32], row_scales [float32])``.
    """
    x_bf16 = bf16_round(np.asarray(x, dtype=np.float32))
    if x_bf16.ndim < 1:
        raise ValueError("prescale_bfloat_to_half requires at least 1D input")

    row_amax = np.max(np.abs(x_bf16.astype(np.float64)), axis=-1)
    safe_amax = np.where(row_amax > 0.0, row_amax, 1.0)
    log2_amax = np.floor(np.log2(safe_amax)).astype(np.int32)

    # Normal FP16 safe band: [2^-10, 2^14] (max FP16 is 65504 < 2^16).
    # - Above 2^14: shift down so row_amax / 2^e_i in [2^14, 2^15).
    # - Below 2^-10 (non-zero): shift up so row_amax / 2^e_i in [2^-10, 2^-9).
    # - Inside band or zero: e_i = 0.
    e_high = log2_amax - 14
    e_low = log2_amax + 10
    exponents = np.where(
        row_amax > 16384.0,
        e_high,
        np.where((row_amax > 0.0) & (row_amax < (2.0**-10)), e_low, 0),
    ).astype(np.int32)
    exponents = np.clip(exponents, -126, 126).astype(np.int32)

    scaled_f64 = np.ldexp(x_bf16.astype(np.float64), -exponents[..., None])
    x_half = scaled_f64.astype(np.float16)
    row_scales = np.ldexp(1.0, exponents).astype(np.float32)
    return x_half, exponents, row_scales


def matmul_half_mxfp4_prescaled_fp64(
    x: np.ndarray,
    w_mxfp4: MXFP4Tensor,
) -> np.ndarray:
    """Reference ``half x MXFP4 -> float`` matmul with per-row 2^e pre-scale and epilogue rescale."""
    x_half, _exponents, row_scales = prescale_bfloat_to_half(x)
    w_f64 = dequantize_mxfp4_fp64(w_mxfp4.packed, w_mxfp4.scales, k_logical=w_mxfp4.k_logical)
    acc = x_half.astype(np.float64) @ w_f64.T
    return acc * row_scales.astype(np.float64)[..., None]


# ---------------------------------------------------------------------------
# 5. Block-16 4o6kv (E2M1 + E4M3 4-or-6 L1-MAE) K/V Quantization
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class KV4o6Tensor:
    """Block-16 ``4o6kv`` quantized K or V tensor (exact 4.5 bpw: 4b E2M1 + 8b/16 E4M3 scale)."""

    packed: np.ndarray  # uint8 [..., D // 2]
    scales: np.ndarray  # uint8 [..., D // 16] (FP8 E4M3FN)
    used_four_mask: np.ndarray  # bool [..., D // 16] (diagnostic: True where 4-scale won L1-MAE)
    original_shape: tuple[int, ...]

    @property
    def bits_per_element(self) -> float:
        total_elems = 1
        for dim in self.original_shape:
            total_elems *= dim
        total_bytes = self.packed.nbytes + self.scales.nbytes
        return (total_bytes * 8.0) / total_elems


def _quantize_block16_fp4_candidate(
    blocks: np.ndarray,
    amax: np.ndarray,
    divisor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize block-16 tensor with candidate E4M3 scale ``amax / divisor`` and compute L1-MAE."""
    s_code = quantize_fp8_e4m3(amax / divisor)
    s_val = dequantize_fp8_e4m3(s_code)
    nonzero = s_val > 0.0
    safe_s = np.where(nonzero, s_val, 1.0)[..., None]
    q = np.where(nonzero[..., None], quantize_fp4_e2m1(blocks / safe_s), np.uint8(0)).astype(np.uint8)
    recon = dequantize_fp4_e2m1(q) * s_val[..., None]
    l1_mae = np.mean(np.abs(blocks - recon), axis=-1)
    return q, s_code, l1_mae


def quantize_plain_fp4_kv(x: np.ndarray) -> KV4o6Tensor:
    """Baseline block-16 ``E2M1 + E4M3`` quantization (always scaling block peak to 6.0)."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[-1] % 16 != 0:
        raise ValueError(f"Block-16 KV requires last dim % 16 == 0, got shape {arr.shape}")

    lead = arr.shape[:-1]
    d = arr.shape[-1]
    blocks = arr.reshape(*lead, d // 16, 16)
    amax = np.max(np.abs(blocks), axis=-1)
    q6, s6_code, _ = _quantize_block16_fp4_candidate(blocks, amax, divisor=6.0)

    packed = _pack_nibbles_even_low(q6.reshape(*lead, d))
    return KV4o6Tensor(
        packed=packed,
        scales=s6_code,
        used_four_mask=np.zeros_like(s6_code, dtype=bool),
        original_shape=arr.shape,
    )


def quantize_4o6kv(x: np.ndarray) -> KV4o6Tensor:
    """Block-16 ``4o6kv`` (``E2M1 + E4M3`` 4-or-6 L1-MAE) K/V quantization reference.

    For each 16-element block, evaluates both ``scale_6 = E4M3(amax / 6.0)`` and
    ``scale_4 = E4M3(amax / 4.0)`` and picks the candidate with strictly lower
    L1-MAE. Zero extra metadata bits: decoder is identical to plain block-16 FP4.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[-1] % 16 != 0:
        raise ValueError(f"4o6kv requires last dim % 16 == 0, got shape {arr.shape}")

    lead = arr.shape[:-1]
    d = arr.shape[-1]
    blocks = arr.reshape(*lead, d // 16, 16)
    amax = np.max(np.abs(blocks), axis=-1)

    q6, s6_code, err6 = _quantize_block16_fp4_candidate(blocks, amax, divisor=6.0)
    q4, s4_code, err4 = _quantize_block16_fp4_candidate(blocks, amax, divisor=4.0)

    use_four = (err4 < err6) & (amax > 0.0)
    scales = np.where(use_four, s4_code, s6_code).astype(np.uint8)
    codes = np.where(use_four[..., None], q4, q6).astype(np.uint8).reshape(*lead, d)

    return KV4o6Tensor(
        packed=_pack_nibbles_even_low(codes),
        scales=scales,
        used_four_mask=use_four,
        original_shape=arr.shape,
    )


def dequantize_4o6kv_fp64(tensor: KV4o6Tensor) -> np.ndarray:
    """Branch-free FP64 dequantization of block-16 ``4o6kv`` (and plain block-16 FP4)."""
    codes = _unpack_nibbles_even_low(tensor.packed)
    lead = tensor.original_shape[:-1]
    d = tensor.original_shape[-1]
    vals = dequantize_fp4_e2m1(codes).reshape(*lead, d // 16, 16)
    scales = dequantize_fp8_e4m3(tensor.scales)[..., None]
    return (vals * scales).reshape(tensor.original_shape).astype(np.float64, copy=False)


# ---------------------------------------------------------------------------
# 6. Per-Channel Symmetric Long-K W8A8 INT8 ([-127, 127], S_elems=align_up(K,128))
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class W8A8Int8Quantized:
    """Per-channel symmetric signed INT8 weight tensor for Metal 4 long-K W8A8 NAX.

    Stored as ``int8[N, S_elems]`` in ``[-127, 127]`` where ``S_elems = align_up(K, 128)``
    with zero-filled padding tail ``[K .. S_elems)`` and per-row FP32 scales ``scales[N]``.
    Dequantization formula: ``w[n, k] = float64(q_i8[n, k]) * float64(scales[n])``.
    """

    q_i8: np.ndarray  # int8 [N, S_elems]
    scales: np.ndarray  # float32 [N]
    n_rows: int
    k_logical: int
    s_elems: int

    @property
    def packed(self) -> np.ndarray:
        return self.q_i8


def quantize_w8a8_int8(w_f64: np.ndarray) -> W8A8Int8Quantized:
    """Quantize 2D NT weight ``[N, K]`` (``K % 32 == 0``) to per-channel symmetric INT8 ``[-127, 127]``."""
    arr = np.asarray(w_f64, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"quantize_w8a8_int8 expects 2D [N, K], got shape {arr.shape}")
    n_rows, k_logical = arr.shape
    if k_logical <= 0 or k_logical % 32 != 0:
        raise ValueError(f"W8A8 INT8 requires K > 0 and K % 32 == 0, got K={k_logical}")

    s_elems = align_up(k_logical, 128)
    row_amax = np.max(np.abs(arr), axis=-1)
    scales_f32 = np.where(row_amax > 0.0, row_amax / 127.0, 0.0).astype(np.float32)
    scales_f64 = scales_f32.astype(np.float64)[:, None]
    safe_s = np.where(scales_f64 > 0.0, scales_f64, 1.0)
    q_vals = np.where(
        scales_f64 > 0.0,
        np.clip(np.rint(arr / safe_s), -127, 127),
        0,
    ).astype(np.int8)

    padded = np.zeros((n_rows, s_elems), dtype=np.int8)
    padded[:, :k_logical] = q_vals
    return W8A8Int8Quantized(
        q_i8=padded,
        scales=scales_f32,
        n_rows=n_rows,
        k_logical=k_logical,
        s_elems=s_elems,
    )


def dequantize_w8a8_int8(q: W8A8Int8Quantized) -> np.ndarray:
    """Bit-exact FP64 dequantization of per-channel symmetric ``W8A8Int8Quantized``."""
    if q.q_i8.dtype != np.int8 or q.q_i8.ndim != 2:
        raise ValueError(f"Expected 2D int8 q_i8, got shape={q.q_i8.shape}, dtype={q.q_i8.dtype}")
    if q.scales.dtype != np.float32 or q.scales.shape != (q.n_rows,):
        raise ValueError(f"Expected float32 scales[{(q.n_rows,)}], got shape={q.scales.shape}, dtype={q.scales.dtype}")
    if q.s_elems % 128 != 0 or q.q_i8.shape != (q.n_rows, q.s_elems):
        raise ValueError(f"Invalid W8A8Int8Quantized shape {q.q_i8.shape} for s_elems={q.s_elems}")
    if q.s_elems > q.k_logical and np.any(q.q_i8[:, q.k_logical :] != 0):
        raise ValueError("Non-zero padding bytes found in W8A8Int8Quantized tail [K..S_elems)")
    return (
        q.q_i8[:, : q.k_logical].astype(np.float64) * q.scales.astype(np.float64)[:, None]
    ).astype(np.float64, copy=False)


# ---------------------------------------------------------------------------
# 7. QServe Two-Level Progressive W4A8 (`PQA8`, [-119, 119] protective range)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Pqa8Quantized:
    """QServe two-level progressive W4A8 (``PQA8``) quantized weight tensor.

    Level-1: per-channel FP32 scale ``s1[N]`` mapping weights into protective ``[-119, 119]``.
    Level-2: per-group ``uint8`` scale ``s2[N, G]`` and zero-point ``z2[N, G]`` in ``0..15``
    with packed ``UINT4`` codes ``q_u4[N, align_up(K, 256) // 2]`` (low=even, high=odd).
    Guarantees ``(int(q_u4) - int(z2)) * int(s2) in [-119, 119]`` for every element.
    """

    q_u4: np.ndarray  # uint8 [N, S_elems // 2]
    s1: np.ndarray  # float32 [N]
    s2: np.ndarray  # uint8 [N, G]
    z2: np.ndarray  # uint8 [N, G] (values in 0..15)
    n_rows: int
    k_logical: int
    s_elems: int
    group_size: int
    num_groups: int

    @property
    def packed(self) -> np.ndarray:
        return self.q_u4

    def unpack_int8(self) -> np.ndarray:
        """Exact integer unpack ``(int(q_u4) - int(z2)) * int(s2)`` into ``int8[N, K]`` in ``[-119, 119]``."""
        if self.q_u4.dtype != np.uint8 or self.q_u4.ndim != 2:
            raise ValueError(f"Expected 2D uint8 q_u4, got shape={self.q_u4.shape}, dtype={self.q_u4.dtype}")
        if self.s_elems % 256 != 0 or self.q_u4.shape != (self.n_rows, self.s_elems // 2):
            raise ValueError(f"Invalid Pqa8Quantized q_u4 shape {self.q_u4.shape} for s_elems={self.s_elems}")
        if self.s2.shape != (self.n_rows, self.num_groups) or self.z2.shape != (self.n_rows, self.num_groups):
            raise ValueError(
                f"s2 {self.s2.shape} / z2 {self.z2.shape} must match {(self.n_rows, self.num_groups)}"
            )
        if np.any(self.z2 > 15):
            raise ValueError("Pqa8Quantized z2 values must lie in [0, 15]")

        nibbles = _unpack_nibbles_even_low(self.q_u4)
        if self.s_elems > self.k_logical and np.any(nibbles[:, self.k_logical :] != 0):
            raise ValueError("Non-zero padding nibbles found in Pqa8Quantized tail [K..S_elems)")

        valid_nib = nibbles[:, : self.k_logical].astype(np.int32)
        group_idx = np.arange(self.k_logical, dtype=np.int64) // self.group_size
        s2_exp = self.s2[:, group_idx].astype(np.int32)
        z2_exp = self.z2[:, group_idx].astype(np.int32)
        w_i8 = (valid_nib - z2_exp) * s2_exp
        if np.any(w_i8 < -119) or np.any(w_i8 > 119):
            raise ValueError(
                f"PQA8 protective range [-119, 119] violated: [{int(w_i8.min())}, {int(w_i8.max())}]"
            )
        return w_i8.astype(np.int8)


def _eval_pqa8_level2_candidate(
    blocks: np.ndarray,
    valid_mask: np.ndarray,
    neg: np.ndarray,
    s2_cand: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate a candidate uint8 Level-2 scale ``s2_cand`` under strict ``[-119, 119]`` clamping."""
    safe_s2 = np.where(s2_cand > 0, s2_cand, 1)
    z2_cand = np.where(
        s2_cand > 0,
        np.clip(np.rint(neg / safe_s2), 0, 15),
        0,
    ).astype(np.int32)
    max_step = np.where(s2_cand > 0, 119 // safe_s2, 0)
    q_lo = np.maximum(0, z2_cand - max_step)
    q_hi = np.minimum(15, z2_cand + max_step)
    q_cand = np.where(
        s2_cand[..., None] > 0,
        np.clip(
            np.rint(blocks / safe_s2[..., None]) + z2_cand[..., None],
            q_lo[..., None],
            q_hi[..., None],
        ),
        0,
    ).astype(np.int32)
    recon = (q_cand - z2_cand[..., None]) * s2_cand[..., None]
    err = np.sum(np.where(valid_mask, (blocks - recon) ** 2, 0), axis=-1)
    return q_cand, z2_cand, err


def quantize_pqa8(w_f64: np.ndarray, *, group_size: int = 128) -> Pqa8Quantized:
    """Quantize 2D NT weight ``[N, K]`` to QServe two-level progressive W4A8 (``PQA8``).

    Level 1 maps each output channel into protective ``int8`` range ``[-119, 119]`` via FP32
    ``s1[N]``. Level 2 quantizes each group of ``group_size in {64, 128}`` elements into packed
    ``UINT4`` codes ``q_u4`` with ``uint8`` scale ``s2`` and zero-point ``z2 in [0, 15]`` while
    strictly guaranteeing ``(int(q_u4) - int(z2)) * int(s2) in [-119, 119]``.
    """
    arr = np.asarray(w_f64, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"quantize_pqa8 expects 2D [N, K], got shape {arr.shape}")
    if group_size not in (64, 128):
        raise ValueError(f"PQA8 requires group_size in {{64, 128}}, got {group_size}")
    n_rows, k_logical = arr.shape
    if k_logical <= 0 or k_logical % 32 != 0:
        raise ValueError(f"PQA8 requires K > 0 and K % 32 == 0, got K={k_logical}")

    # Level-1: per-channel symmetric into protective [-119, 119]
    row_amax = np.max(np.abs(arr), axis=-1)
    s1_f32 = np.where(row_amax > 0.0, row_amax / 119.0, 0.0).astype(np.float32)
    s1_f64 = s1_f32.astype(np.float64)[:, None]
    safe_s1 = np.where(s1_f64 > 0.0, s1_f64, 1.0)
    w_i8 = np.where(
        s1_f64 > 0.0,
        np.clip(np.rint(arr / safe_s1), -119, 119),
        0,
    ).astype(np.int32)

    # Level-2: per-group integer scale s2 (uint8) + zero-point z2 (0..15) + UINT4 q_u4
    s_elems = align_up(k_logical, 256)
    num_groups = (k_logical + group_size - 1) // group_size
    padded_g_elems = num_groups * group_size

    w_g = np.zeros((n_rows, padded_g_elems), dtype=np.int32)
    w_g[:, :k_logical] = w_i8
    valid_flat = np.zeros((1, padded_g_elems), dtype=bool)
    valid_flat[0, :k_logical] = True

    blocks = w_g.reshape(n_rows, num_groups, group_size)
    vmask = valid_flat.reshape(1, num_groups, group_size)

    # Zero is always representable since z2 in [0, 15], so span covers [min(w_min, 0), max(w_max, 0)].
    w_min = np.min(np.where(vmask, blocks, 0), axis=-1)
    w_max = np.max(np.where(vmask, blocks, 0), axis=-1)
    neg = -w_min
    pos = w_max
    eff_span = neg + pos

    s2_floor = np.where(eff_span > 0, np.maximum(1, eff_span // 15), 0).astype(np.int32)
    s2_ceil = np.where(eff_span > 0, np.maximum(1, (eff_span + 14) // 15), 0).astype(np.int32)

    q_a, z2_a, err_a = _eval_pqa8_level2_candidate(blocks, vmask, neg, s2_floor)
    q_b, z2_b, err_b = _eval_pqa8_level2_candidate(blocks, vmask, neg, s2_ceil)

    choose_b = err_b < err_a
    s2 = np.where(choose_b, s2_ceil, s2_floor).astype(np.uint8)
    z2 = np.where(choose_b, z2_b, z2_a).astype(np.uint8)
    q_nib = np.where(choose_b[..., None], q_b, q_a).astype(np.uint8).reshape(n_rows, padded_g_elems)

    padded_nib = np.zeros((n_rows, s_elems), dtype=np.uint8)
    padded_nib[:, :k_logical] = q_nib[:, :k_logical] & np.uint8(0x0F)
    q_u4 = _pack_nibbles_even_low(padded_nib)

    return Pqa8Quantized(
        q_u4=q_u4,
        s1=s1_f32,
        s2=s2,
        z2=z2,
        n_rows=n_rows,
        k_logical=k_logical,
        s_elems=s_elems,
        group_size=group_size,
        num_groups=num_groups,
    )


def dequantize_pqa8(q: Pqa8Quantized) -> np.ndarray:
    """Bit-exact FP64 dequantization of QServe ``Pqa8Quantized``."""
    if q.s1.dtype != np.float32 or q.s1.shape != (q.n_rows,):
        raise ValueError(f"Expected float32 s1[{(q.n_rows,)}], got shape={q.s1.shape}, dtype={q.s1.dtype}")
    w_i8 = q.unpack_int8().astype(np.float64)
    return (w_i8 * q.s1.astype(np.float64)[:, None]).astype(np.float64, copy=False)


__all__ = [
    "AWQ_NIBBLE_SHIFTS",
    "FP4_E2M1_LUT",
    "FP8_E4M3_LUT",
    "KV4o6Tensor",
    "MXFP4Tensor",
    "MXFP8Tensor",
    "Pqa8Quantized",
    "QA8Tensor",
    "W8A8Int8Quantized",
    "bf16_round",
    "dequantize_4o6kv_fp64",
    "dequantize_awq_raw_fp64",
    "dequantize_fp4_e2m1",
    "dequantize_fp8_e4m3",
    "dequantize_gguf_q4_0_raw_fp64",
    "dequantize_gguf_q4_k_raw_fp64",
    "dequantize_int4_qa8_fp64",
    "dequantize_mxfp4_fp64",
    "dequantize_mxfp8_fp64",
    "dequantize_pqa8",
    "dequantize_w8a8_int8",
    "matmul_half_mxfp4_prescaled_fp64",
    "pack_int4_qa8",
    "prescale_bfloat_to_half",
    "quantize_4o6kv",
    "quantize_fp4_e2m1",
    "quantize_fp8_e4m3",
    "quantize_int4_qa8",
    "quantize_mxfp4",
    "quantize_mxfp8",
    "quantize_plain_fp4_kv",
    "quantize_pqa8",
    "quantize_w8a8_int8",
    "repack_awq_to_qa8",
    "repack_gguf_q4_0_to_qa8",
    "repack_gguf_q4_k_to_qa8",
    "split_affine_g128_to_g64",
    "ue8m0_to_fp64",
    "unsigned_to_signed_qa8",
]
