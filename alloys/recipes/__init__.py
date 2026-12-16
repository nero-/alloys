"""Explicit official recipe registry for ``alloys``.

No plugin discovery: every recipe is registered explicitly in ``OFFICIAL_RECIPES``.
Implemented recipes (currently Stage 0 ``qwen3_dense``) are strictly distinguished
from planned metadata-only Stage 1–2 architecture-matching stubs via
``RecipeStatus.IMPLEMENTED`` vs ``RecipeStatus.PLANNED`` (with
``implemented_module=None`` and zero unimplemented forward paths on stubs).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from alloys.recipes._types import (
    CONTINUATION_ALIGN_BYTES,
    HASH_BLOCK_TOKENS,
    INGOT_PAGE_ALIGN_BYTES,
    METAL4_STRIDE_ALIGN_BYTES,
    VALID_PAGE_TOKENS,
    CacheGeometrySpec,
    CachePlaneSpec,
    ContinuationLayoutSpec,
    DefaultSamplingParameters,
    KvCachePrecision,
    ProgramKind,
    ProgramSpec,
    QuantArmSpec,
    RecipeDeclaration,
    RecipeStatus,
    SamplingBound,
    StateRegionSpec,
    WeightPrecision,
    align_up,
)
from alloys.recipes.qwen3_dense.spec import QWEN3_DENSE_RECIPE
from alloys.recipes.qwen3_5_gdn.reference import QWEN3_5_GDN_RECIPE

# Metadata-only planned stubs for Stage 1–2 architecture matching (PLAN.md §6).
# Strictly ``RecipeStatus.PLANNED`` with ``implemented_module=None`` — no fake
# forward paths or stubbed kernel dispatches.

_PLANNED_GPT_OSS_RECIPE = RecipeDeclaration(
    name="gpt_oss",
    stage="stage1a",
    milestone="M2",
    status=RecipeStatus.PLANNED,
    model_types=("gpt_oss",),
    architectures=("GptOssForCausalLM",),
    canonical_model_id="openai/gpt-oss-20b",
    default_sampling=DefaultSamplingParameters(
        temperature=1.0,
        top_p=1.0,
        top_k=64,
        temperature_bounds=SamplingBound(0.01, 2.0),
        top_p_bounds=SamplingBound(0.01, 1.0),
        source="Planned Stage 1A metadata stub (GPT-OSS-20B model card defaults; not yet implemented)",
    ),
    quant_arms=(),
    implemented_module=None,
    notes="Planned M2 Stage 1A target: native OCP MXFP4 MoE, K=2880->3072 padded stride, sliding+full attn + sinks.",
)

_PLANNED_QWEN4_MOE_RECIPE = RecipeDeclaration(
    name="qwen4_moe",
    stage="stage1b",
    milestone="M2",
    status=RecipeStatus.PLANNED,
    model_types=("qwen4_moe",),
    architectures=("Qwen4MoeForCausalLM",),
    canonical_model_id="Qwen/Qwen4-35B-A3B",
    default_sampling=DefaultSamplingParameters(
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        temperature_bounds=SamplingBound(0.01, 2.0),
        top_p_bounds=SamplingBound(0.01, 1.0),
        source="Planned Stage 1B metadata stub (Qwen4-35B-A3B model card defaults; not yet implemented)",
    ),
    quant_arms=(),
    implemented_module=None,
    notes="Planned M2 Stage 1B target: 3:1 GDN + QSA + PLE + 4o6kv + NVFP4/CSF + DFlash2.",
)

_PLANNED_INKLING2_RECIPE = RecipeDeclaration(
    name="inkling2",
    stage="stage2",
    milestone="M3",
    status=RecipeStatus.PLANNED,
    model_types=("inkling2",),
    architectures=("Inkling2ForCausalLM",),
    canonical_model_id="Inkling-2-Mini",
    default_sampling=DefaultSamplingParameters(
        temperature=0.7,
        top_p=0.95,
        top_k=40,
        temperature_bounds=SamplingBound(0.01, 2.0),
        top_p_bounds=SamplingBound(0.01, 1.0),
        source="Planned Stage 2 metadata stub (Inkling-2-Mini defaults; not yet implemented)",
    ),
    quant_arms=(),
    implemented_module=None,
    notes="Planned M3 Stage 2 target: looped-core 6..17x3, rotated ring verify, SiTU, sconv, attn_res, DFlash2.",
)


OFFICIAL_RECIPES: tuple[RecipeDeclaration, ...] = (
    QWEN3_DENSE_RECIPE,
    QWEN3_5_GDN_RECIPE,
    _PLANNED_GPT_OSS_RECIPE,
    _PLANNED_QWEN4_MOE_RECIPE,
    _PLANNED_INKLING2_RECIPE,
)

IMPLEMENTED_RECIPES: tuple[RecipeDeclaration, ...] = tuple(
    r for r in OFFICIAL_RECIPES if r.status is RecipeStatus.IMPLEMENTED
)

PLANNED_RECIPES: tuple[RecipeDeclaration, ...] = tuple(
    r for r in OFFICIAL_RECIPES if r.status is RecipeStatus.PLANNED
)


def get_recipe(name: str, *, require_implemented: bool = False) -> RecipeDeclaration:
    """Look up an official recipe by exact name."""
    for recipe in OFFICIAL_RECIPES:
        if recipe.name == name:
            if require_implemented and not recipe.is_implemented:
                raise NotImplementedError(
                    f"Recipe {name!r} is registered as a {recipe.milestone} ({recipe.stage}) "
                    f"planned stub and is not yet implemented"
                )
            return recipe
    available = ", ".join(r.name for r in OFFICIAL_RECIPES)
    raise KeyError(f"Unknown recipe {name!r} (registered: {available})")


def match_recipe_for_config(
    config_dict: Mapping[str, Any],
    *,
    require_implemented: bool = False,
) -> RecipeDeclaration:
    """Match a HuggingFace ``config.json`` dict against ``OFFICIAL_RECIPES``."""
    model_type = config_dict.get("model_type")
    architectures = config_dict.get("architectures") or ()
    arch_set = set(architectures) if isinstance(architectures, (list, tuple)) else set()

    for recipe in OFFICIAL_RECIPES:
        type_match = isinstance(model_type, str) and model_type in recipe.model_types
        arch_match = bool(arch_set.intersection(recipe.architectures))
        if type_match or arch_match:
            if require_implemented and not recipe.is_implemented:
                raise NotImplementedError(
                    f"Checkpoint matched planned recipe {recipe.name!r} "
                    f"({recipe.milestone}/{recipe.stage}), which is not yet implemented"
                )
            return recipe

    raise KeyError(
        f"No official recipe matches model_type={model_type!r}, architectures={list(arch_set)!r}"
    )


__all__ = [
    "CONTINUATION_ALIGN_BYTES",
    "CacheGeometrySpec",
    "CachePlaneSpec",
    "ContinuationLayoutSpec",
    "DefaultSamplingParameters",
    "HASH_BLOCK_TOKENS",
    "IMPLEMENTED_RECIPES",
    "INGOT_PAGE_ALIGN_BYTES",
    "KvCachePrecision",
    "METAL4_STRIDE_ALIGN_BYTES",
    "OFFICIAL_RECIPES",
    "PLANNED_RECIPES",
    "ProgramKind",
    "ProgramSpec",
    "QWEN3_5_GDN_RECIPE",
    "QWEN3_DENSE_RECIPE",
    "QuantArmSpec",
    "RecipeDeclaration",
    "RecipeStatus",
    "SamplingBound",
    "StateRegionSpec",
    "VALID_PAGE_TOKENS",
    "WeightPrecision",
    "align_up",
    "get_recipe",
    "match_recipe_for_config",
]
