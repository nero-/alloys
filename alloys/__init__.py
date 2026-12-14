"""Official model recipes, numerical references, and fixtures for superalloy."""

from __future__ import annotations

from alloys.recipes import (
    CacheGeometrySpec,
    CachePlaneSpec,
    ContinuationLayoutSpec,
    DefaultSamplingParameters,
    IMPLEMENTED_RECIPES,
    KvCachePrecision,
    OFFICIAL_RECIPES,
    PLANNED_RECIPES,
    ProgramKind,
    ProgramSpec,
    QuantArmSpec,
    RecipeDeclaration,
    RecipeStatus,
    SamplingBound,
    StateRegionSpec,
    WeightPrecision,
    get_recipe,
    match_recipe_for_config,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "CacheGeometrySpec",
    "CachePlaneSpec",
    "ContinuationLayoutSpec",
    "DefaultSamplingParameters",
    "IMPLEMENTED_RECIPES",
    "KvCachePrecision",
    "OFFICIAL_RECIPES",
    "PLANNED_RECIPES",
    "ProgramKind",
    "ProgramSpec",
    "QuantArmSpec",
    "RecipeDeclaration",
    "RecipeStatus",
    "SamplingBound",
    "StateRegionSpec",
    "WeightPrecision",
    "get_recipe",
    "match_recipe_for_config",
]
