"""Rung 0 ``qwen3_5_gdn`` hybrid GDN + GQA reference & ``S_t`` law verifier."""

from __future__ import annotations

from alloys.recipes.qwen3_5_gdn.reference import (
    QWEN3_5_4B_HYBRID_GEOMETRY,
    QWEN3_5_GDN_DEFAULT_SAMPLING,
    QWEN3_5_GDN_RECIPE,
    VALID_GDN_STATE_PRECISIONS,
    GdnBlockWeights,
    GdnStatePrecisionArmResult,
    GdnStatePrecisionReport,
    GqaHybridBlockWeights,
    HybridGdnModelWeights,
    Qwen35GdnConfig,
    Qwen35GdnModelReference,
    gdn_recurrence_forward,
    make_seeded_qwen35_gdn_reference,
    verify_gdn_state_precision_law,
)

__all__ = [
    "GdnBlockWeights",
    "GdnStatePrecisionArmResult",
    "GdnStatePrecisionReport",
    "GqaHybridBlockWeights",
    "HybridGdnModelWeights",
    "QWEN3_5_4B_HYBRID_GEOMETRY",
    "QWEN3_5_GDN_DEFAULT_SAMPLING",
    "QWEN3_5_GDN_RECIPE",
    "Qwen35GdnConfig",
    "Qwen35GdnModelReference",
    "VALID_GDN_STATE_PRECISIONS",
    "gdn_recurrence_forward",
    "make_seeded_qwen35_gdn_reference",
    "verify_gdn_state_precision_law",
]
