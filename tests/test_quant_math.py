"""Bit-exact tests for ``alloys.reference.quant_math``."""

from __future__ import annotations

import struct

import numpy as np
import pytest
import torch

from alloys.reference.quant_math import (
    AWQ_NIBBLE_SHIFTS,
    FP4_E2M1_LUT,
    FP8_E4M3_LUT,
    bf16_round,
    dequantize_4o6kv_fp64,
    dequantize_awq_raw_fp64,
    dequantize_fp4_e2m1,
    dequantize_fp8_e4m3,
    dequantize_gguf_q4_0_raw_fp64,
    dequantize_gguf_q4_k_raw_fp64,
    dequantize_int4_qa8_fp64,
    dequantize_mxfp4_fp64,
    dequantize_mxfp8_fp64,
    dequantize_pqa8,
    dequantize_w8a8_int8,
    matmul_half_mxfp4_prescaled_fp64,
    pack_int4_qa8,
    prescale_bfloat_to_half,
    quantize_4o6kv,
    quantize_fp4_e2m1,
    quantize_fp8_e4m3,
    quantize_int4_qa8,
    quantize_mxfp4,
    quantize_mxfp8,
    quantize_plain_fp4_kv,
    quantize_pqa8,
    quantize_w8a8_int8,
    repack_awq_to_qa8,
    repack_gguf_q4_0_to_qa8,
    repack_gguf_q4_k_to_qa8,
    split_affine_g128_to_g64,
    unsigned_to_signed_qa8,
)


def test_bf16_round_matches_torch_bit_exact() -> None:
    rng = np.random.default_rng(7)
    vals = np.concatenate(
        [
            rng.normal(0.0, 10.0, size=2048).astype(np.float32),
            np.array([0.0, -0.0, 1e5, -1e5, 1e-35, 3.38e38, 1.0 + 2**-8, 1.0 + 3 * 2**-8], dtype=np.float32),
        ]
    )
    ours = bf16_round(vals)
    torch_ref = torch.from_numpy(vals).to(torch.bfloat16).to(torch.float32).numpy()
    np.testing.assert_array_equal(ours.view(np.uint32), torch_ref.view(np.uint32))


def test_fp4_e2m1_and_fp8_e4m3_exact_codebooks_and_rne() -> None:
    # All 16 E2M1 codes round-trip identically.
    all_fp4 = np.arange(16, dtype=np.uint8)
    decoded_fp4 = dequantize_fp4_e2m1(all_fp4)
    np.testing.assert_array_equal(decoded_fp4, FP4_E2M1_LUT)
    assert np.all(quantize_fp4_e2m1(decoded_fp4) == all_fp4)

    # Ties-to-even midpoints map to even codes {0, 2, 4, 6}.
    midpoints = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float64)
    expected_even = np.array([0, 2, 2, 4, 4, 6, 6], dtype=np.uint8)
    np.testing.assert_array_equal(quantize_fp4_e2m1(midpoints), expected_even)

    # All 254 finite E4M3FN codes round-trip identically; 0x7F and 0xFF are NaN.
    assert np.isnan(FP8_E4M3_LUT[0x7F]) and np.isnan(FP8_E4M3_LUT[0xFF])
    assert FP8_E4M3_LUT[0x7E] == 448.0 and FP8_E4M3_LUT[0xFE] == -448.0
    finite_codes = np.array([c for c in range(256) if c not in (0x7F, 0xFF)], dtype=np.uint8)
    decoded_fp8 = dequantize_fp8_e4m3(finite_codes)
    reencoded_fp8 = quantize_fp8_e4m3(decoded_fp8)
    np.testing.assert_array_equal(reencoded_fp8, finite_codes)


def test_mxfp4_roundtrip_and_padded_k2880_stride() -> None:
    rng = np.random.default_rng(42)
    # 1. Exact E2M1 grid values scaled by per-block powers of two -> 0.0 error!
    n_rows, k_exact = 8, 2880
    n_groups = k_exact // 32
    grid_codes = rng.integers(0, 16, size=(n_rows, n_groups, 32), dtype=np.uint8)
    # Force at least one element with |val|=6.0 per block so OCP shared_exp matches block_exp exactly.
    grid_codes[:, :, 0] = np.uint8(7)
    block_exps = rng.integers(-6, 7, size=(n_rows, n_groups), dtype=np.int32)
    exact_w = (FP4_E2M1_LUT[grid_codes] * np.ldexp(1.0, block_exps)[..., None]).reshape(n_rows, k_exact)

    q = quantize_mxfp4(exact_w)
    assert q.k_logical == 2880
    assert q.s_elems == 3072
    assert q.packed.shape == (n_rows, 1536)
    assert q.scales.shape == (n_rows, 96)  # S_elems // 32 == 96 B, NOT 90 B!
    assert np.all(q.packed[:, 1440:] == 0)
    assert np.all(q.scales[:, 90:] == 0)

    recon = dequantize_mxfp4_fp64(q.packed, q.scales, k_logical=2880)
    np.testing.assert_allclose(recon, exact_w, rtol=0.0, atol=0.0)

    # 2. Tampering with padding tail raises ValueError.
    bad_scales = q.scales.copy()
    bad_scales[0, 95] = 127
    with pytest.raises(ValueError, match="Non-zero padding scale bytes"):
        dequantize_mxfp4_fp64(q.packed, bad_scales, k_logical=2880)


def test_mxfp8_roundtrip_and_padded_stride() -> None:
    rng = np.random.default_rng(99)
    n_rows, k_logical = 6, 2880  # align_up(2880, 128) == 2944, scales = 92 B
    n_groups = k_logical // 32
    codes = rng.integers(0, 127, size=(n_rows, n_groups, 32), dtype=np.uint8)
    signs = rng.integers(0, 2, size=(n_rows, n_groups, 32), dtype=np.uint8) << np.uint8(7)
    codes = (codes | signs).astype(np.uint8)
    codes[:, :, 0] = np.uint8(0x7E)  # 448.0 -> exact OCP emax_elem=8 anchor
    block_exps = rng.integers(-4, 5, size=(n_rows, n_groups), dtype=np.int32)
    exact_w = (FP8_E4M3_LUT[codes] * np.ldexp(1.0, block_exps)[..., None]).reshape(n_rows, k_logical)

    q = quantize_mxfp8(exact_w)
    assert q.s_elems == 2944
    assert q.packed.shape == (n_rows, 2944)
    assert q.scales.shape == (n_rows, 92)
    assert np.all(q.packed[:, 2880:] == 0)
    assert np.all(q.scales[:, 90:] == 0)

    recon = dequantize_mxfp8_fp64(q.packed, q.scales, k_logical=k_logical)
    np.testing.assert_allclose(recon, exact_w, rtol=0.0, atol=0.0)


def test_qa8_bias_shift_equivalence_including_negative_scales() -> None:
    rng = np.random.default_rng(123)
    n_rows, k_cols, group_size = 12, 320, 64  # K=320 pads to S_elems=512
    q_u = rng.integers(0, 16, size=(n_rows, k_cols), dtype=np.uint8)
    # Include both positive AND negative scales (R1-formats.md MLX negative scale contract!).
    scales = rng.uniform(-0.5, 0.5, size=(n_rows, k_cols // group_size))
    scales[scales == 0.0] = 0.1
    biases = rng.uniform(-2.0, 2.0, size=(n_rows, k_cols // group_size))

    expected = (
        q_u.reshape(n_rows, k_cols // group_size, group_size).astype(np.float64) * scales[..., None]
        + biases[..., None]
    ).reshape(n_rows, k_cols)

    q_s_nib, s_out, b_shifted = unsigned_to_signed_qa8(q_u, scales, biases)
    qa8 = pack_int4_qa8(q_s_nib, s_out, b_shifted, group_size=group_size)
    assert qa8.s_elems == 512
    recon = dequantize_int4_qa8_fp64(qa8)

    max_err = float(np.max(np.abs(recon - expected)))
    assert max_err < 1e-12

    # End-to-end quantize_int4_qa8 sanity check on continuous Gaussian weights.
    w = rng.normal(0.0, 0.2, size=(16, 256))
    qa8_w = quantize_int4_qa8(w, group_size=64)
    recon_w = dequantize_int4_qa8_fp64(qa8_w)
    assert float(np.mean(np.abs(w - recon_w))) < 0.03


def test_lossless_g128_to_g64_split() -> None:
    rng = np.random.default_rng(456)
    n_rows, k_cols = 8, 512
    q_u = rng.integers(0, 16, size=(n_rows, k_cols), dtype=np.uint8)
    scales = rng.uniform(-1.0, 1.0, size=(n_rows, k_cols // 128))
    biases = rng.uniform(-3.0, 3.0, size=(n_rows, k_cols // 128))

    q_s, s_out, b_out = unsigned_to_signed_qa8(q_u, scales, biases)
    qa8_g128 = pack_int4_qa8(q_s, s_out, b_out, group_size=128)
    qa8_g64 = split_affine_g128_to_g64(qa8_g128)

    assert qa8_g64.group_size == 64
    assert qa8_g64.scales.shape == (n_rows, k_cols // 64)
    np.testing.assert_array_equal(qa8_g64.packed, qa8_g128.packed)
    max_err = float(np.max(np.abs(dequantize_int4_qa8_fp64(qa8_g64) - dequantize_int4_qa8_fp64(qa8_g128))))
    assert max_err < 1e-15


def _pack_awq_u32_for_test(nibbles_rc: np.ndarray) -> np.ndarray:
    rows, cols = nibbles_rc.shape
    words = cols // 8
    reshaped = nibbles_rc.reshape(rows, words, 8).astype(np.uint32)
    packed = np.zeros((rows, words), dtype=np.uint32)
    for logical_idx, nibble_shift in enumerate(AWQ_NIBBLE_SHIFTS):
        packed |= (reshaped[:, :, logical_idx] & np.uint32(0x0F)) << np.uint32(4 * nibble_shift)
    return packed


def test_awq_repack_to_qa8_asymmetric_and_symmetric() -> None:
    rng = np.random.default_rng(789)
    k_dim, n_dim, group_size = 256, 32, 128
    q_kn = rng.integers(0, 16, size=(k_dim, n_dim), dtype=np.uint8)
    z_gn = rng.integers(0, 16, size=(k_dim // group_size, n_dim), dtype=np.uint8)
    scales = rng.uniform(0.01, 0.5, size=(k_dim // group_size, n_dim))

    qweight_u32 = _pack_awq_u32_for_test(q_kn)
    qzeros_u32 = _pack_awq_u32_for_test(z_gn)

    # Asymmetric (with qzeros)
    raw_asym = dequantize_awq_raw_fp64(qweight_u32, scales, qzeros_u32, group_size=group_size)
    qa8_asym = repack_awq_to_qa8(qweight_u32, scales, qzeros_u32, group_size=group_size)
    assert qa8_asym.group_size == 64  # g128 losslessly split to g64!
    assert float(np.max(np.abs(dequantize_int4_qa8_fp64(qa8_asym) - raw_asym))) < 1e-12

    # Symmetric (zero_point=False -> qzeros=None)
    raw_sym = dequantize_awq_raw_fp64(qweight_u32, scales, None, group_size=group_size)
    qa8_sym = repack_awq_to_qa8(qweight_u32, scales, None, group_size=group_size)
    assert qa8_sym.group_size == 64
    assert float(np.max(np.abs(dequantize_int4_qa8_fp64(qa8_sym) - raw_sym))) < 1e-12


def test_gguf_q4_0_and_q4_k_repack_to_qa8_exact() -> None:
    rng = np.random.default_rng(321)

    # 1. GGUF Q4_0: 18 B per 32-element block
    n_rows, k_cols = 4, 256
    buf_q4_0 = bytearray()
    for _ in range(n_rows * (k_cols // 32)):
        d = np.float16(rng.uniform(0.01, 0.5))
        qs = rng.integers(0, 256, size=16, dtype=np.uint8)
        buf_q4_0.extend(d.tobytes())
        buf_q4_0.extend(qs.tobytes())
    raw_q4_0 = dequantize_gguf_q4_0_raw_fp64(bytes(buf_q4_0), n_rows=n_rows, k_cols=k_cols)
    qa8_q4_0 = repack_gguf_q4_0_to_qa8(bytes(buf_q4_0), n_rows=n_rows, k_cols=k_cols)
    assert float(np.max(np.abs(dequantize_int4_qa8_fp64(qa8_q4_0) - raw_q4_0))) < 1e-12

    # 2. GGUF Q4_K: 144 B per 256-element super-block
    n_rows_k, k_cols_k = 4, 512
    buf_q4_k = bytearray()
    for _ in range(n_rows_k * (k_cols_k // 256)):
        d = np.float16(rng.uniform(0.005, 0.2))
        dmin = np.float16(rng.uniform(0.005, 0.2))
        scales_12 = rng.integers(0, 256, size=12, dtype=np.uint8)
        qs_128 = rng.integers(0, 256, size=128, dtype=np.uint8)
        buf_q4_k.extend(struct.pack("<2s2s", d.tobytes(), dmin.tobytes()))
        buf_q4_k.extend(scales_12.tobytes())
        buf_q4_k.extend(qs_128.tobytes())
    raw_q4_k = dequantize_gguf_q4_k_raw_fp64(bytes(buf_q4_k), n_rows=n_rows_k, k_cols=k_cols_k)
    qa8_q4_k = repack_gguf_q4_k_to_qa8(bytes(buf_q4_k), n_rows=n_rows_k, k_cols=k_cols_k)
    assert float(np.max(np.abs(dequantize_int4_qa8_fp64(qa8_q4_k) - raw_q4_k))) < 1e-12


def test_bfloat_to_half_pow2_prescale_preserves_1e5_and_extreme_outliers() -> None:
    rng = np.random.default_rng(654)
    x = rng.normal(0.0, 1.0, size=(8, 256)).astype(np.float32)
    x[0, 3] = 1e5
    x[1, 17] = -1e5
    x[2, 5] = 1e38  # Near BF16 max (~3.3895e38)
    x[3, :] = 1e-35  # Tiny BF16 row that would underflow to 0 in plain FP16
    x[4, :] = 0.0  # All-zero row
    x_bf16 = bf16_round(x)

    # Naive float16 cast overflows rows 0, 1, 2 to +-Inf and underflows row 3 to 0!
    with np.errstate(over="ignore"):
        naive_half = x_bf16.astype(np.float16)
    assert np.isinf(naive_half[0, 3])
    assert np.isinf(naive_half[1, 17])
    assert np.isinf(naive_half[2, 5])
    assert np.all(naive_half[3, :] == 0.0)

    # Pre-scaled half stays 100% finite and exact on outliers & tiny rows!
    x_half, exponents, row_scales = prescale_bfloat_to_half(x_bf16)
    assert np.all(np.isfinite(x_half))
    assert exponents[0] > 0 and exponents[1] > 0 and exponents[2] > 100
    assert exponents[3] < -100
    assert exponents[4] == 0

    reconstructed = x_half.astype(np.float64) * row_scales.astype(np.float64)[:, None]
    # Exact mantissa preservation on the 1e5, -1e5, 1e38, and 1e-35 values!
    assert reconstructed[0, 3] == float(x_bf16[0, 3])
    assert reconstructed[1, 17] == float(x_bf16[1, 17])
    assert reconstructed[2, 5] == float(x_bf16[2, 5])
    assert np.allclose(reconstructed[3, :], x_bf16[3, :].astype(np.float64), rtol=0.0, atol=0.0)

    # End-to-end matmul parity against exact FP64 reference on MXFP4 weights.
    w = rng.normal(0.0, 0.2, size=(64, 256))
    w_mxfp4 = quantize_mxfp4(w)
    w_deq = dequantize_mxfp4_fp64(w_mxfp4.packed, w_mxfp4.scales, k_logical=256)

    y_prescaled = matmul_half_mxfp4_prescaled_fp64(x_bf16[:2], w_mxfp4)
    y_exact = x_bf16[:2].astype(np.float64) @ w_deq.T
    assert np.all(np.isfinite(y_prescaled))
    np.testing.assert_allclose(y_prescaled, y_exact, rtol=1e-6, atol=1e-6)


def test_4o6kv_l1_mae_strictly_beats_plain_fp4_at_exact_4p5_bpw() -> None:
    rng = np.random.default_rng(2026)
    # Realistic K/V tensor [tokens=64, kv_heads=8, head_dim=128].
    kv = rng.normal(0.0, 1.0, size=(64, 8, 128))

    q_plain = quantize_plain_fp4_kv(kv)
    q_4o6 = quantize_4o6kv(kv)

    assert q_4o6.bits_per_element == pytest.approx(4.5)
    assert q_plain.bits_per_element == pytest.approx(4.5)

    recon_plain = dequantize_4o6kv_fp64(q_plain)
    recon_4o6 = dequantize_4o6kv_fp64(q_4o6)

    # Per-block L1-MAE guarantee: 4o6kv <= plain FP4 on EVERY SINGLE 16-element block!
    err_plain_blk = np.mean(np.abs(kv - recon_plain).reshape(-1, 16), axis=-1)
    err_4o6_blk = np.mean(np.abs(kv - recon_4o6).reshape(-1, 16), axis=-1)
    assert np.all(err_4o6_blk <= err_plain_blk + 1e-15)

    # Aggregate L1-MAE strictly improves over plain FP4, and a meaningful fraction picks 4-scale.
    assert float(np.mean(err_4o6_blk)) < float(np.mean(err_plain_blk))
    assert float(np.mean(q_4o6.used_four_mask)) > 0.25


def test_w8a8_int8_quantize_dequantize_and_k2880_padding() -> None:
    rng = np.random.default_rng(202612)
    n_rows, k_logical = 12, 2880  # align_up(2880, 128) == 2944
    w = rng.normal(0.0, 0.25, size=(n_rows, k_logical))
    w[0, :] = 0.0  # All-zero row edge case
    w[1, 17] = -42.5  # Extreme outlier row

    q = quantize_w8a8_int8(w)
    assert q.q_i8.dtype == np.int8
    assert q.scales.dtype == np.float32
    assert q.k_logical == 2880
    assert q.s_elems == 2944
    assert q.q_i8.shape == (n_rows, 2944)
    assert q.scales.shape == (n_rows,)
    assert int(q.q_i8.min()) >= -127 and int(q.q_i8.max()) <= 127
    assert np.all(q.q_i8[:, k_logical:] == 0)
    assert q.scales[0] == 0.0

    recon = dequantize_w8a8_int8(q)
    assert recon.shape == (n_rows, k_logical)
    assert recon.dtype == np.float64
    assert np.all(recon[0, :] == 0.0)
    # Per-channel max error bounded by 0.5 * scale (+ tiny FP32 scale rounding).
    row_max_err = np.max(np.abs(recon - w), axis=-1)
    assert np.all(row_max_err <= 0.501 * q.scales.astype(np.float64) + 1e-6)

    # Exact grid round-trip for integer-multiple rows.
    ints = rng.integers(-127, 128, size=(4, 256), dtype=np.int32)
    ints[:, 0] = 127
    exact_s = np.array([0.25, 0.5, 0.125, 1.0], dtype=np.float32)
    exact_w = ints.astype(np.float64) * exact_s.astype(np.float64)[:, None]
    q_ex = quantize_w8a8_int8(exact_w)
    np.testing.assert_allclose(dequantize_w8a8_int8(q_ex), exact_w, rtol=0.0, atol=1e-12)

    # Tampered padding tail must be rejected.
    bad_q_i8 = q.q_i8.copy()
    bad_q_i8[2, 2900] = 1
    with pytest.raises(ValueError, match="Non-zero padding"):
        dequantize_w8a8_int8(
            type(q)(q_i8=bad_q_i8, scales=q.scales, n_rows=q.n_rows, k_logical=q.k_logical, s_elems=q.s_elems)
        )


@pytest.mark.parametrize("group_size", [64, 128])
def test_pqa8_quantize_dequantize_protective_range_and_k2880_padding(group_size: int) -> None:
    rng = np.random.default_rng(1216 + group_size)
    n_rows, k_logical = 10, 2880  # align_up(2880, 256) == 3072
    w = rng.normal(0.0, 0.2, size=(n_rows, k_logical))
    # Adversarial edge cases: all-zero, all-positive, all-negative, extreme symmetric +-119 spikes, constant.
    w[0, :] = 0.0
    w[1, :] = np.abs(w[1, :]) + 0.5
    w[2, :] = -(np.abs(w[2, :]) + 0.5)
    w[3, 0] = 1e4
    w[3, 1] = -1e4
    w[4, :] = 0.75

    q = quantize_pqa8(w, group_size=group_size)
    assert q.s1.dtype == np.float32 and q.s1.shape == (n_rows,)
    assert q.s2.dtype == np.uint8 and q.z2.dtype == np.uint8
    assert q.q_u4.dtype == np.uint8
    assert q.k_logical == 2880
    assert q.s_elems == 3072
    assert q.q_u4.shape == (n_rows, 1536)  # align_up(2880, 256) // 2
    expected_groups = (k_logical + group_size - 1) // group_size
    assert q.num_groups == expected_groups
    assert q.s2.shape == (n_rows, expected_groups)
    assert q.z2.shape == (n_rows, expected_groups)
    assert int(q.z2.max()) <= 15
    assert np.all(q.q_u4[:, k_logical // 2 :] == 0)

    # Exact integer unpack invariant: (int(q_u4) - int(z2)) * int(s2) strictly in [-119, 119]!
    w_i8 = q.unpack_int8()
    assert w_i8.dtype == np.int8 and w_i8.shape == (n_rows, k_logical)
    assert int(w_i8.min()) >= -119 and int(w_i8.max()) <= 119

    # Cross-check manual nibble unpack matches unpack_int8 & dequantize_pqa8 bit-exactly.
    lo = q.q_u4[:, : k_logical // 2] & np.uint8(0x0F)
    hi = (q.q_u4[:, : k_logical // 2] >> np.uint8(4)) & np.uint8(0x0F)
    manual_u4 = np.empty((n_rows, k_logical), dtype=np.int32)
    manual_u4[:, 0::2] = lo
    manual_u4[:, 1::2] = hi
    g_idx = np.arange(k_logical) // group_size
    manual_i8 = (manual_u4 - q.z2[:, g_idx].astype(np.int32)) * q.s2[:, g_idx].astype(np.int32)
    assert int(manual_i8.min()) >= -119 and int(manual_i8.max()) <= 119
    np.testing.assert_array_equal(manual_i8, w_i8.astype(np.int32))

    recon = dequantize_pqa8(q)
    expected_recon = manual_i8.astype(np.float64) * q.s1.astype(np.float64)[:, None]
    np.testing.assert_allclose(recon, expected_recon, rtol=0.0, atol=0.0)
    assert np.all(recon[0, :] == 0.0)
    # Normal Gaussian rows (rows 5..9) must reconstruct cleanly.
    assert float(np.mean(np.abs(recon[5:] - w[5:]))) < 0.04
