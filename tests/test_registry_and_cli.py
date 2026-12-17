"""Tests for official recipe registry, CLI entry, and strict boundary hygiene."""

from __future__ import annotations

import ast
import json
import sys
import types
from pathlib import Path

import pytest

import alloys
from alloys import cli
from alloys.recipes import (
    IMPLEMENTED_RECIPES,
    OFFICIAL_RECIPES,
    PLANNED_RECIPES,
    RecipeDeclaration,
    RecipeStatus,
    DefaultSamplingParameters,
    get_recipe,
    match_recipe_for_config,
)


def test_registry_distinguishes_implemented_and_planned() -> None:
    assert len(OFFICIAL_RECIPES) == 5
    assert [r.name for r in IMPLEMENTED_RECIPES] == [
        "qwen3_dense",
        "gpt_oss",
        "qwen4_moe",
        "inkling2_mini",
    ]
    assert [r.name for r in PLANNED_RECIPES] == ["qwen3_5_gdn"]

    for recipe in IMPLEMENTED_RECIPES:
        assert recipe.is_implemented
        assert recipe.status is RecipeStatus.IMPLEMENTED
        assert recipe.implemented_module is not None
        assert len(recipe.quant_arms) >= 1

    for stub in PLANNED_RECIPES:
        assert not stub.is_implemented
        assert stub.status is RecipeStatus.PLANNED
        assert stub.implemented_module is None
        assert stub.quant_arms == ()


def test_planned_recipe_cannot_claim_implemented_module() -> None:
    sampling = DefaultSamplingParameters(
        temperature=0.7,
        top_p=0.95,
        top_k=20,
        source="Unit test model card default",
    )
    with pytest.raises(ValueError, match="implemented_module=None"):
        RecipeDeclaration(
            name="fake_stub",
            stage="stage9",
            milestone="M9",
            status=RecipeStatus.PLANNED,
            model_types=("fake",),
            architectures=("FakeForCausalLM",),
            canonical_model_id="org/fake",
            default_sampling=sampling,
            quant_arms=(),
            implemented_module="alloys.recipes.fake_stub",
        )


def test_get_and_match_recipe_for_config() -> None:
    qwen3 = get_recipe("qwen3_dense", require_implemented=True)
    assert qwen3.canonical_model_id == "Qwen/Qwen3-4B"

    matched = match_recipe_for_config(
        {"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]},
        require_implemented=True,
    )
    assert matched is qwen3

    # Rung 1 gpt_oss is now an implemented recipe and matches with require_implemented=True.
    gpt_oss = match_recipe_for_config(
        {"model_type": "gpt_oss", "architectures": ["GptOssForCausalLM"]},
        require_implemented=True,
    )
    assert gpt_oss.name == "gpt_oss"
    assert gpt_oss.is_implemented
    assert get_recipe("gpt_oss", require_implemented=True) is gpt_oss

    # Rung 2 qwen4_moe is now an implemented recipe and matches with require_implemented=True.
    qwen4 = match_recipe_for_config(
        {"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForCausalLM"]},
        require_implemented=True,
    )
    assert qwen4.name == "qwen4_moe"
    assert qwen4.is_implemented
    assert get_recipe("qwen4_moe", require_implemented=True) is qwen4

    # Rung 3 inkling2_mini is now an implemented recipe and matches with require_implemented=True.
    inkling2 = match_recipe_for_config(
        {"model_type": "inkling2_loop", "architectures": ["Inkling2LoopForConditionalGeneration"]},
        require_implemented=True,
    )
    assert inkling2.name == "inkling2_mini"
    assert inkling2.is_implemented
    assert get_recipe("inkling2_mini", require_implemented=True) is inkling2

    # Planned stub qwen3_5_gdn still matches metadata when require_implemented=False, fails cleanly otherwise.
    gdn = match_recipe_for_config({"model_type": "qwen3_5"})
    assert gdn.name == "qwen3_5_gdn"
    assert not gdn.is_implemented

    with pytest.raises(NotImplementedError, match="not yet implemented"):
        get_recipe("qwen3_5_gdn", require_implemented=True)

    with pytest.raises(NotImplementedError, match="not yet implemented"):
        match_recipe_for_config({"model_type": "qwen3_5"}, require_implemented=True)

    with pytest.raises(KeyError):
        match_recipe_for_config({"model_type": "unknown_arch"})


def test_cli_list_recipes_text_and_json(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli.main(["--list-recipes"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "qwen3_dense" in out
    assert "qwen4_moe" in out
    assert "implemented" in out
    assert "planned" in out
    assert "bf16,mxfp4,qa8" in out

    rc_json = cli.main(["--list-recipes", "--json"])
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["implemented_count"] == 4
    assert payload["planned_count"] == 1
    names = [r["name"] for r in payload["recipes"]]
    assert names == ["qwen3_dense", "qwen3_5_gdn", "gpt_oss", "qwen4_moe", "inkling2_mini"]

    rc_impl = cli.main(["--list-recipes", "--implemented-only", "--json"])
    assert rc_impl == 0
    impl_payload = json.loads(capsys.readouterr().out)
    assert [r["name"] for r in impl_payload["recipes"]] == [
        "qwen3_dense",
        "gpt_oss",
        "qwen4_moe",
        "inkling2_mini",
    ]


def test_cli_forwards_official_recipes_to_smelt(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_smelt_main(argv: list[str], *, recipes: tuple[RecipeDeclaration, ...]) -> int:
        captured["argv"] = argv
        captured["recipes"] = recipes
        return 0

    fake_smelt = types.ModuleType("smelt")
    fake_smelt_cli = types.ModuleType("smelt.cli")
    fake_smelt_cli.main = fake_smelt_main  # type: ignore[attr-defined]
    fake_smelt.cli = fake_smelt_cli  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "smelt", fake_smelt)
    monkeypatch.setitem(sys.modules, "smelt.cli", fake_smelt_cli)

    rc = cli.main(["prepare", "--model", "Qwen/Qwen3-4B"])
    assert rc == 0
    assert captured["argv"] == ["prepare", "--model", "Qwen/Qwen3-4B"]
    assert captured["recipes"] == OFFICIAL_RECIPES


def test_zero_forbidden_imports_or_env_toggles() -> None:
    """Enforce AGENTS.md / PLAN.md rules across every source file in ``alloys/``."""
    pkg_root = Path(alloys.__file__).resolve().parent
    py_files = sorted(pkg_root.rglob("*.py"))
    assert len(py_files) >= 8

    forbidden_modules = {"forge", "ingot", "quench", "temper", "flux", "lattice"}
    forbidden_attrs = {"environ", "getenv", "entry_points", "iter_modules"}

    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden_modules, f"Forbidden import {alias.name} in {path}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in forbidden_modules, f"Forbidden import {node.module} in {path}"
            elif isinstance(node, ast.Attribute):
                assert (
                    node.attr not in forbidden_attrs
                ), f"Forbidden env/plugin attribute {node.attr!r} in {path}"
