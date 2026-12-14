"""Tests for deterministic M0/M1 linear operator fixtures."""

from __future__ import annotations

import numpy as np

from alloys.fixtures import (
    M0_LINEAR_M_BANDS,
    POISON_BYTE_PATTERN,
    POISON_FP32_HEX,
    STAGE0_LINEAR_SHAPES,
    make_bf16_outlier_linear_fixture,
    make_gpt_oss_padded_stride_fixture,
    make_normal_linear_fixture,
    make_poisoned_buffer,
    make_tile_boundary_sweep_fixtures,
)
from alloys.recipes.qwen3_dense import validate_mxfp_padded_stride
from alloys.reference.quant_math import (
    dequantize_mxfp4_fp64,
    matmul_half_mxfp4_prescaled_fp64,
    quantize_mxfp4,
)


def test_normal_fixture_is_deterministic_and_finite() -> None:
    f1 = make_normal_linear_fixture(16, 64, 256, seed=101)
    f2 = make_normal_linear_fixture(16, 64, 256, seed=101)
    f3 = make_normal_linear_fixture(16, 64, 256, seed=102)

    np.testing.assert_array_equal(f1.x, f2.x)
    np.testing.assert_array_equal(f1.w, f2.w)
    np.testing.assert_array_equal(f1.expected_y_fp64, f2.expected_y_fp64)
    assert not np.array_equal(f1.x, f3.x)
    assert f1.padded_k_4bit == 256
    assert f1.scale_stride_4bit_bytes == 8


def test_bf16_outlier_fixture_overflows_naive_half_but_passes_prescale() -> None:
    fix = make_bf16_outlier_linear_fixture(m=8, n=32, k=256, outlier_magnitude=1e5)
    assert fix.has_bf16_outliers is True
    assert float(np.max(np.abs(fix.x))) >= 9.9e4
    with np.errstate(over="ignore"):
        assert np.any(np.isinf(fix.x.astype(np.float16)))

    w_mxfp4 = quantize_mxfp4(fix.w)
    y_prescaled = matmul_half_mxfp4_prescaled_fp64(fix.x, w_mxfp4)
    w_deq = dequantize_mxfp4_fp64(w_mxfp4.packed, w_mxfp4.scales, k_logical=fix.k)
    y_ref = fix.x.astype(np.float64) @ w_deq.T

    assert np.all(np.isfinite(y_prescaled))
    np.testing.assert_allclose(y_prescaled, y_ref, rtol=1e-6, atol=1e-6)


def test_gpt_oss_k2880_padded_stride_fixture() -> None:
    fix = make_gpt_oss_padded_stride_fixture(m=8, n=32, k=2880)
    assert fix.k == 2880
    assert fix.padded_k_4bit == 3072
    assert fix.scale_stride_4bit_bytes == 96
    assert fix.padded_k_8bit == 2944
    assert fix.scale_stride_8bit_bytes == 92

    q = quantize_mxfp4(fix.w)
    validated = validate_mxfp_padded_stride(
        k_logical=fix.k,
        bits=4,
        data_row_bytes=q.packed.shape[1],
        scale_row_bytes=q.scales.shape[1],
        packed_data=q.packed,
        scale_data=q.scales,
    )
    assert validated.s_elems == 3072
    assert validated.scale_row_bytes == 96


def test_tile_boundary_sweep_covers_all_required_edges() -> None:
    sweep = make_tile_boundary_sweep_fixtures(tile_m=64, tile_n=64, k_base=256)
    ms = {f.m for f in sweep}
    ns = {f.n for f in sweep}
    ks = {f.k for f in sweep}

    assert {1, 63, 64, 65}.issubset(ms)
    assert {31, 33, 63, 64, 65}.issubset(ns)
    assert {192, 256, 320}.issubset(ks)
    for f in sweep:
        assert f.k % 32 == 0
        assert np.all(np.isfinite(f.expected_y_fp64))


def test_stage0_shapes_and_poisoned_buffers() -> None:
    assert len(STAGE0_LINEAR_SHAPES) == 7
    assert M0_LINEAR_M_BANDS[0] == 1 and M0_LINEAR_M_BANDS[-1] == 512

    f32_poison = make_poisoned_buffer((4, 8), np.float32)
    assert np.all(np.isnan(f32_poison))
    assert np.all(f32_poison.view(np.uint32) == np.uint32(POISON_FP32_HEX))

    u8_poison = make_poisoned_buffer((16,), np.uint8)
    assert np.all(u8_poison == np.uint8(POISON_BYTE_PATTERN))
