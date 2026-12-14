"""CLI entry point for alloys.

Passes the explicit ``OFFICIAL_RECIPES`` tuple directly to ``smelt.cli.main``
without plugin discovery or environment-variable toggles (supporting ``plan``,
``export``, and ``debug-serve``). Also provides a standalone ``--list-recipes``
diagnostic mode when inspecting recipes locally.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any

from alloys.recipes import (
    IMPLEMENTED_RECIPES,
    OFFICIAL_RECIPES,
    RecipeDeclaration,
    RecipeStatus,
)


def _serialize_recipe(recipe: RecipeDeclaration) -> dict[str, Any]:
    return {
        "name": recipe.name,
        "stage": recipe.stage,
        "milestone": recipe.milestone,
        "status": recipe.status.value,
        "canonical_model_id": recipe.canonical_model_id,
        "model_types": list(recipe.model_types),
        "architectures": list(recipe.architectures),
        "implemented_module": recipe.implemented_module,
        "quant_arms": [arm.name for arm in recipe.quant_arms],
        "default_sampling": {
            "temperature": recipe.default_sampling.temperature,
            "top_p": recipe.default_sampling.top_p,
            "top_k": recipe.default_sampling.top_k,
            "min_p": recipe.default_sampling.min_p,
            "presence_penalty": recipe.default_sampling.presence_penalty,
            "repetition_penalty": recipe.default_sampling.repetition_penalty,
            "source": recipe.default_sampling.source,
        },
        "notes": recipe.notes,
    }


def _format_recipe_table(recipes: Sequence[RecipeDeclaration]) -> str:
    lines = [
        f"{'NAME':<14} {'STATUS':<12} {'STAGE':<8} {'MILESTONE':<9} "
        f"{'ARMS':<20} {'MODEL'}",
        "-" * 92,
    ]
    for recipe in recipes:
        arms = ",".join(arm.name for arm in recipe.quant_arms) if recipe.quant_arms else "-"
        lines.append(
            f"{recipe.name:<14} {recipe.status.value:<12} {recipe.stage:<8} "
            f"{recipe.milestone:<9} {arms:<20} {recipe.canonical_model_id}"
        )
    return "\n".join(lines)


def _build_diagnostic_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="alloys",
        description=(
            "superalloy official recipe runner. Forwards preparation commands "
            "to smelt.cli.main with the explicit OFFICIAL_RECIPES registry."
        ),
        add_help=True,
    )
    parser.add_argument(
        "--list-recipes",
        action="store_true",
        help="List all explicitly registered official recipes and exit.",
    )
    parser.add_argument(
        "--implemented-only",
        action="store_true",
        help="With --list-recipes, show only implemented recipes.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="With --list-recipes, emit machine-readable JSON.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``alloys`` console script."""
    args_list = list(sys.argv[1:] if argv is None else argv)

    if "--list-recipes" in args_list:
        parser = _build_diagnostic_parser()
        parsed = parser.parse_args(args_list)
        selected = (
            IMPLEMENTED_RECIPES
            if parsed.implemented_only
            else OFFICIAL_RECIPES
        )
        if parsed.json:
            payload = {
                "recipes": [_serialize_recipe(r) for r in selected],
                "implemented_count": sum(
                    1 for r in selected if r.status is RecipeStatus.IMPLEMENTED
                ),
                "planned_count": sum(
                    1 for r in selected if r.status is RecipeStatus.PLANNED
                ),
            }
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            print(_format_recipe_table(selected))
        return 0

    try:
        import smelt.cli as smelt_cli  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        if not args_list or args_list[0] in ("-h", "--help"):
            _build_diagnostic_parser().print_help()
            return 0
        print(
            "alloys: 'smelt' is not installed in this Python environment. "
            "Install superalloy's 'smelt' package to run preparation commands, "
            "or run 'alloys --list-recipes' to inspect registered recipes.",
            file=sys.stderr,
        )
        return 2

    result = smelt_cli.main(args_list, recipes=OFFICIAL_RECIPES)
    return 0 if result is None else int(result)


if __name__ == "__main__":
    raise SystemExit(main())
