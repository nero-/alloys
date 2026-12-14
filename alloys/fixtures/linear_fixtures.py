"""Deterministic seeded finite linear-operator fixtures for M0/M1 gates.

Covers all 4 ``metal-kernel`` gate fixture classes (PLAN.md §7.3 & §9):
1. Normal finite Gaussian activations & NT weights.
2. BF16 ``|x| = 1e5`` outlier activations (testing per-row 2^e ``bfloat -> half``
   pre-scale on ``half x MXFP4`` where direct FP16 overflows to Inf/NaN).
3. Non-256-aligned ``K = 2880 -> S_elems = 3072`` padded-stride tensors
   (``GPT-OSS-20B`` coupled ``96 B`` vs ``90 B`` UE8M0 scale-stride hazard).
4. ``tile +- 1``, ``N % 32 +- 1``, and ``K % 256 +- 64`` boundary shape sweeps.
5. Poisoned buffer fills (``0x7FC0_DEAD`` NaN / ``0xA5``) for replay verification.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from alloys.recipes._types import align_up
from alloys.reference.quant_math import bf16_round

POISON_FP32_HEX: int = 0x7FC0_DEAD
POISON_BYTE_PATTERN: int = 0xA5

# Canonical Stage 0 Qwen3-4B (N, K) linear projection shapes.
STAGE0_LINEAR_SHAPES: tuple[tuple[str, int, int], ...] = (
    ("q_proj", 4096, 2560),
    ("k_proj", 1024, 2560),
    ("v_proj", 1024, 2560),
    ("o_proj", 2560, 4096),
    ("gate_proj", 9728, 2560),
    ("up_proj", 9728, 2560),
    ("down_proj", 2560, 9728),
)

# M0/M1 M-bands across decode, verify, and prefill regimes.
M0_LINEAR_M_BANDS: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)


@dataclass(frozen=True)
class LinearFixture:
    """Deterministic finite operator test case in NT ``Y = X @ W^T`` convention."""

    name: str
    description: str
    m: int
    n: int
    k: int
    x: np.ndarray  # float32 [M, K] (BF16-representable values)
    w: np.ndarray  # float32 [N, K] (NT row-major, BF16-representable values)
    expected_y_fp64: np.ndarray  # float64 [M, N]
    padded_k_4bit: int
    padded_k_8bit: int
    scale_stride_4bit_bytes: int
    scale_stride_8bit_bytes: int
    has_bf16_outliers: bool
    seed: int

    def __post_init__(self) -> None:
        if self.x.shape != (self.m, self.k):
            raise ValueError(f"x shape {self.x.shape} != {(self.m, self.k)}")
        if self.w.shape != (self.n, self.k):
            raise ValueError(f"w shape {self.w.shape} != {(self.n, self.k)}")
        if self.expected_y_fp64.shape != (self.m, self.n):
            raise ValueError(
                f"expected_y_fp64 shape {self.expected_y_fp64.shape} != {(self.m, self.n)}"
            )
        if not (
            np.all(np.isfinite(self.x))
            and np.all(np.isfinite(self.w))
            and np.all(np.isfinite(self.expected_y_fp64))
        ):
            raise ValueError(f"Fixture {self.name!r} contains non-finite values")


def _build_fixture(
    *,
    name: str,
    description: str,
    x_bf16: np.ndarray,
    w_bf16: np.ndarray,
    has_bf16_outliers: bool,
    seed: int,
) -> LinearFixture:
    m, k = x_bf16.shape
    n, k_w = w_bf16.shape
    if k != k_w:
        raise ValueError(f"Inner dimension mismatch: x K={k}, w K={k_w}")
    padded_k_4bit = align_up(k, 256)
    padded_k_8bit = align_up(k, 128)
    expected_y = x_bf16.astype(np.float64) @ w_bf16.astype(np.float64).T
    return LinearFixture(
        name=name,
        description=description,
        m=m,
        n=n,
        k=k,
        x=x_bf16,
        w=w_bf16,
        expected_y_fp64=expected_y,
        padded_k_4bit=padded_k_4bit,
        padded_k_8bit=padded_k_8bit,
        scale_stride_4bit_bytes=padded_k_4bit // 32,
        scale_stride_8bit_bytes=padded_k_8bit // 32,
        has_bf16_outliers=has_bf16_outliers,
        seed=seed,
    )


def make_normal_linear_fixture(
    m: int,
    n: int,
    k: int,
    *,
    seed: int = 1001,
    name: str | None = None,
) -> LinearFixture:
    """Deterministic Gaussian BF16-rounded activations and weights."""
    if m <= 0 or n <= 0 or k <= 0:
        raise ValueError(f"Dimensions must be positive, got (M={m}, N={n}, K={k})")
    rng = np.random.default_rng(seed)
    x_raw = rng.normal(0.0, 1.0, size=(m, k)).astype(np.float32)
    w_raw = rng.normal(0.0, 1.0 / math.sqrt(float(k)), size=(n, k)).astype(np.float32)
    return _build_fixture(
        name=name or f"normal_m{m}_n{n}_k{k}",
        description=f"Standard Gaussian finite BF16 fixture (M={m}, N={n}, K={k})",
        x_bf16=bf16_round(x_raw),
        w_bf16=bf16_round(w_raw),
        has_bf16_outliers=False,
        seed=seed,
    )


def make_bf16_outlier_linear_fixture(
    m: int = 16,
    n: int = 64,
    k: int = 256,
    *,
    outlier_magnitude: float = 1e5,
    seed: int = 2002,
    name: str | None = None,
) -> LinearFixture:
    """Deterministic BF16 activation fixture containing ``+-1e5`` FP16-overflowing outliers.

    Injects exact BF16-rounded ``+outlier_magnitude`` and ``-outlier_magnitude`` spikes
    into selected rows/columns while keeping other rows in normal ``O(1)`` range so
    per-row ``2^e`` pre-scaling is tested across both outlier and non-outlier rows.
    """
    if m <= 0 or n <= 0 or k <= 0:
        raise ValueError(f"Dimensions must be positive, got (M={m}, N={n}, K={k})")
    if not math.isfinite(outlier_magnitude) or outlier_magnitude <= 65504.0:
        raise ValueError(
            f"outlier_magnitude must exceed FP16 max (65504.0) to test overflow guard, "
            f"got {outlier_magnitude}"
        )
    rng = np.random.default_rng(seed)
    x_raw = rng.normal(0.0, 0.5, size=(m, k)).astype(np.float32)
    # Inject deterministic positive & negative outliers on even rows.
    for row in range(0, m, 2):
        col_pos = (row * 17) % k
        col_neg = (row * 31 + 7) % k
        x_raw[row, col_pos] = np.float32(outlier_magnitude)
        if col_neg != col_pos:
            x_raw[row, col_neg] = np.float32(-outlier_magnitude)

    w_raw = rng.normal(0.0, 1.0 / math.sqrt(float(k)), size=(n, k)).astype(np.float32)
    return _build_fixture(
        name=name or f"bf16_outlier_1e5_m{m}_n{n}_k{k}",
        description=(
            f"BF16 outlier fixture (|x|={outlier_magnitude:g} > FP16 max 65504) "
            f"verifying per-row 2^e bfloat->half pre-scale"
        ),
        x_bf16=bf16_round(x_raw),
        w_bf16=bf16_round(w_raw),
        has_bf16_outliers=True,
        seed=seed,
    )


def make_gpt_oss_padded_stride_fixture(
    m: int = 32,
    n: int = 128,
    k: int = 2880,
    *,
    seed: int = 3003,
) -> LinearFixture:
    """Non-256-aligned ``K = 2880 -> S_elems = 3072`` padded-stride fixture (PLAN.md §3.6).

    Exercises the silicon-verified hardware rule where ``K = 2880`` (``GPT-OSS-20B``)
    requires 4-bit outer row stride ``S_elems = 3072`` (``1536 B``) and coupled
    ``UE8M0`` scale row stride ``96 B`` (``3072 / 32``), NOT ``90 B`` (``2880 / 32``).
    """
    if k % 32 != 0:
        raise ValueError(f"Padded-stride fixture requires K % 32 == 0, got K={k}")
    return make_normal_linear_fixture(
        m=m,
        n=n,
        k=k,
        seed=seed,
        name=f"gpt_oss_padded_stride_m{m}_n{n}_k{k}",
    )


def make_tile_boundary_sweep_fixtures(
    *,
    tile_m: int = 64,
    tile_n: int = 64,
    k_base: int = 256,
    seed: int = 4004,
) -> tuple[LinearFixture, ...]:
    """Generate the ``metal-kernel`` 4th-artifact boundary shape sweep (PLAN.md §9 & VERDICT B7).

    Covers:
    - ``M in {1, tile_m - 1, tile_m, tile_m + 1}``
    - ``N in {tile_n - 1, tile_n, tile_n + 1, 31, 33}`` (``tile +- 1`` and ``N % 32 +- 1``)
    - ``K in {k_base - 64, k_base, k_base + 64}`` (``K % 256 +- 64``, all multiples of 32)
    """
    if tile_m < 2 or tile_n < 2:
        raise ValueError("tile_m and tile_n must be >= 2")
    if k_base < 128 or k_base % 256 != 0:
        raise ValueError(f"k_base must be a positive multiple of 256, got {k_base}")

    shapes: list[tuple[str, int, int, int]] = [
        # M tile +- 1 sweep at canonical (tile_n, k_base)
        ("boundary_m1", 1, tile_n, k_base),
        ("boundary_m_tile_minus1", tile_m - 1, tile_n, k_base),
        ("boundary_m_tile_exact", tile_m, tile_n, k_base),
        ("boundary_m_tile_plus1", tile_m + 1, tile_n, k_base),
        # N tile +- 1 and N % 32 +- 1 sweep
        ("boundary_n_tile_minus1", tile_m, tile_n - 1, k_base),
        ("boundary_n_tile_plus1", tile_m, tile_n + 1, k_base),
        ("boundary_n_mod32_minus1", 16, 31, k_base),
        ("boundary_n_mod32_plus1", 16, 33, k_base),
        # K % 256 +- 64 sweep (non-256-aligned padded-stride boundaries)
        ("boundary_k_mod256_minus64", 16, tile_n, k_base - 64),
        ("boundary_k_mod256_plus64", 16, tile_n, k_base + 64),
        # Combined corner: all three axes off-tile simultaneously
        ("boundary_corner_all_plus1", tile_m + 1, tile_n + 1, k_base + 64),
        ("boundary_corner_all_minus1", tile_m - 1, tile_n - 1, k_base - 64),
    ]

    fixtures: list[LinearFixture] = []
    for idx, (label, m, n, k) in enumerate(shapes):
        fixtures.append(
            make_normal_linear_fixture(m=m, n=n, k=k, seed=seed + idx, name=label)
        )
    return tuple(fixtures)


def make_poisoned_buffer(
    shape: tuple[int, ...],
    dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Allocate a qualification buffer pre-filled with the PLAN.md §9 poison pattern.

    - ``float32``: every element filled with bit pattern ``0x7FC0_DEAD`` (quiet NaN).
    - ``uint8`` / other types: every byte filled with ``0xA5``.
    """
    dt = np.dtype(dtype)
    if dt == np.float32:
        raw = np.full(shape, np.uint32(POISON_FP32_HEX), dtype=np.uint32)
        return raw.view(np.float32)
    buf = np.empty(shape, dtype=dt)
    buf.view(np.uint8).fill(np.uint8(POISON_BYTE_PATTERN))
    return buf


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
