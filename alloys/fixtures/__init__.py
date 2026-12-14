"""Deterministic finite operator fixtures for M0/M1 tuning and qualification."""

from __future__ import annotations

from alloys.fixtures.linear_fixtures import (
    M0_LINEAR_M_BANDS,
    POISON_BYTE_PATTERN,
    POISON_FP32_HEX,
    STAGE0_LINEAR_SHAPES,
    LinearFixture,
    make_bf16_outlier_linear_fixture,
    make_gpt_oss_padded_stride_fixture,
    make_normal_linear_fixture,
    make_poisoned_buffer,
    make_tile_boundary_sweep_fixtures,
)

__all__ = [
    "LinearFixture",
    "M0_LINEAR_M_BANDS",
    "POISON_BYTE_PATTERN",
    "POISON_FP32_HEX",
    "STAGE0_LINEAR_SHAPES",
    "make_bf16_outlier_linear_fixture",
    "make_gpt_oss_padded_stride_fixture",
    "make_normal_linear_fixture",
    "make_poisoned_buffer",
    "make_tile_boundary_sweep_fixtures",
]
