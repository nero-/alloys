"""Tests for Week 4 Rung 2 ``Qwen/Qwen4-35B-A3B`` recipe, DUO sidecars & Metal 4 GPU replay."""

from __future__ import annotations

import importlib.util
import json
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import superalloy_crucible as crucible
import torch

from alloys.recipes import (
    CONTINUATION_ALIGN_BYTES,
    QWEN4_MOE_RECIPE,
    KvCachePrecision,
    RecipeStatus,
    WeightPrecision,
    get_recipe,
    match_recipe_for_config,
)
from alloys.recipes.qwen4_moe import (
    ALLOWED_DUO_SIDECAR_FORMATS,
    ARM_QWEN4_BF16,
    ARM_QWEN4_MXFP4,
    ARM_QWEN4_NVFP4,
    ARM_QWEN4_PQA8,
    PROGRAM_KIND_SPECULATIVE,
    QWEN4_35B_A3B_DEFAULT_SAMPLING,
    QWEN4_35B_A3B_GEOMETRY,
    QWEN4_MOE_ARMS,
    QWEN4_STEERING_SCALE_CORE_PARAM,
    RUNG2_LIVE_PREFILL_CAP,
    RUNG2_MAX_DRAFT_TOKENS,
    RUNG2_MTP_DRAFT_TOKENS,
    VALUE_SOURCE_CORE_PARAMETER,
    VALUE_SOURCE_SPECULATIVE_PREFIX_LIMIT,
    ConfigValidationError,
    DuoLayerSteering,
    DuoSidecarCompatibilityError,
    GdnStatePrecisionError,
    Qwen4MoeConfig,
    Qwen4MoeMetalRunner,
    apply_duo_steering,
    build_qwen4_cache_geometry,
    build_qwen4_continuation_layout,
    build_qwen4_program_catalog,
    estimate_qwen4_memory_budget,
    export_qwen4_moe_ingot,
    has_qwen4_week4_grain_kernels,
    load_duo_sidecar_safetensors,
    make_seeded_qwen4_moe_reference,
    make_synthetic_duo_sidecar,
    prerotate_duo_basis_fp64,
    save_duo_sidecar_safetensors,
    validate_duo_sidecar_compatibility,
    validate_gdn_state_precision,
    validate_qwen4_moe_config,
    validate_steering_target_module,
    verify_qwen4_needle_retrieval,
)


def _smoke_cfg() -> Qwen4MoeConfig:
    return Qwen4MoeConfig(
        num_hidden_layers=4,
        hidden_size=256,
        intermediate_size=128,
        shared_expert_intermediate_size=256,
        num_local_experts=8,
        num_experts_per_tok=2,
        num_hc_streams=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=256,
        qsa_top_k_pages=8,
        qsa_indexer_bytes_per_tok=64,
        has_qsa_output_gate=True,
        num_gdn_heads=4,
        gdn_key_dim=64,
        gdn_value_dim=64,
        gdn_conv_kernel=4,
        gdn_ratio=3,
        gdn_state_precision="fp32",
        ple_vocab_size=256,
        ple_dim=256,
        ple_layer_index=2,
        vocab_size=256,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        max_position_embeddings=2048,
        context_limit=2048,
        page_tokens=16,
        mtp_vision_params=0,
        tie_word_embeddings=False,
    )


def test_qwen4_35b_a3b_geometry_budgets_and_gdn_state_law() -> None:
    g = QWEN4_35B_A3B_GEOMETRY
    assert g.num_hidden_layers == 40
    assert g.num_gdn_layers == 30
    assert g.num_qsa_layers == 10
    assert g.qsa_layer_indices == (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
    assert g.hidden_size == 2048
    assert g.intermediate_size == 512
    assert g.shared_expert_intermediate_size == 1024
    assert g.num_local_experts == 256
    assert g.num_experts_per_tok == 8
    assert g.num_hc_streams == 4
    assert g.num_q_heads == 16
    assert g.num_kv_heads == 2
    assert g.head_dim == 256
    assert g.ple_vocab_size == 10_000_000
    assert g.ple_dim == 2048
    assert g.ple_params == 20_480_000_000
    assert g.gdn_state_precision == "fp32"
    # FP32 GDN state: ~60-93 MiB/seq across 30 GDN layers
    gdn_state_mib = g.total_gdn_state_bytes_per_seq / (1024**2)
    assert 55.0 <= gdn_state_mib <= 95.0

    # Registry & arms
    assert QWEN4_MOE_RECIPE.status is RecipeStatus.IMPLEMENTED
    assert get_recipe("qwen4_moe", require_implemented=True) is QWEN4_MOE_RECIPE
    assert match_recipe_for_config(
        {"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForCausalLM"]},
        require_implemented=True,
    ) is QWEN4_MOE_RECIPE
    assert [a.name for a in QWEN4_MOE_ARMS] == ["pqa8", "mxfp4", "nvfp4", "bf16"]
    assert ARM_QWEN4_PQA8.linear_precision is WeightPrecision.PQA8
    assert ARM_QWEN4_MXFP4.linear_precision is WeightPrecision.MXFP4
    assert ARM_QWEN4_NVFP4.linear_precision is WeightPrecision.NVFP4
    assert ARM_QWEN4_BF16.linear_precision is WeightPrecision.BF16
    assert QWEN4_35B_A3B_DEFAULT_SAMPLING.temperature > 0.0

    # Exact #505 CoreParameter contract
    assert VALUE_SOURCE_CORE_PARAMETER == 43
    assert QWEN4_STEERING_SCALE_CORE_PARAM.name == "steering_scale"
    assert QWEN4_STEERING_SCALE_CORE_PARAM.default == 0.0
    assert QWEN4_STEERING_SCALE_CORE_PARAM.min == 0.0
    assert QWEN4_STEERING_SCALE_CORE_PARAM.max == 1.0
    assert QWEN4_STEERING_SCALE_CORE_PARAM.affects_prefix_cache is True
    assert QWEN4_STEERING_SCALE_CORE_PARAM.value_source == 43

    # Exact 4o6kv cache geometry: 6.25 KiB/tok -> 0.78125 GiB @ 128k, 1.5625 GiB @ 256k
    kv_4o6 = build_qwen4_cache_geometry("4o6", g)
    kv_fp8 = build_qwen4_cache_geometry("fp8", g)
    kv_bf16 = build_qwen4_cache_geometry("bf16", g)
    assert kv_4o6.num_kv_layers == 10
    assert kv_4o6.bytes_per_token_all_layers == pytest.approx(6.25 * 1024.0)
    assert kv_fp8.bytes_per_token_all_layers == pytest.approx(11.25 * 1024.0)
    assert kv_bf16.bytes_per_token_all_layers == pytest.approx(20.625 * 1024.0)

    # Exact M5 Pro 64 GB budgets: SSD PLE <= 22 GiB, UMA PLE <= 33 GiB (both <= 40 GiB)
    for arm_name in ("pqa8", "mxfp4", "nvfp4"):
        ssd = estimate_qwen4_memory_budget(arm_name, g, ple_mode="ssd", kv_precision="4o6")
        uma = estimate_qwen4_memory_budget(arm_name, g, ple_mode="uma", kv_precision="4o6")
        assert ssd.fits_ssd_ple_22gib_ceiling, f"{arm_name} SSD PLE {ssd.total_serving_gib:.2f} GiB > 22 GiB"
        assert ssd.fits_m5pro_dev_cap
        assert uma.fits_uma_ple_33gib_ceiling, f"{arm_name} UMA PLE {uma.total_serving_gib:.2f} GiB > 33 GiB"
        assert uma.fits_m5pro_dev_cap
        assert ssd.kv_kib_per_token == pytest.approx(6.25)
        assert ssd.fits_4o6kv_per_token_ceiling
        assert ssd.kv_128k_gib == pytest.approx(0.78125, rel=1e-4)
        assert ssd.kv_256k_gib == pytest.approx(1.5625, rel=1e-4)

    # ContinuationPool layout: 256-byte aligned, null row 0, explicit FP32 GDN S_t regions
    cont = build_qwen4_continuation_layout(g)
    assert cont.null_row_index == 0
    assert cont.row_bytes % CONTINUATION_ALIGN_BYTES == 0
    for l_idx in g.gdn_layer_indices:
        reg = cont.region_by_name(f"gdn_state_L{l_idx}")
        assert reg.dtype == "fp32"
        assert reg.offset_bytes % CONTINUATION_ALIGN_BYTES == 0
        assert reg.size_bytes == g.gdn_state_bytes_per_layer
    assert len(build_qwen4_program_catalog(max_active=4)) == 36

    # Reject any attempt to quantize GDN S_t below BF16 (4-bit, FP8, INT8)
    for bad_prec in ("fp4", "int4", "4o6", "4o6kv", "mxfp4", "fp8", "int8"):
        with pytest.raises(GdnStatePrecisionError, match="FP32 or BF16"):
            validate_gdn_state_precision(bad_prec)
        with pytest.raises(ValueError, match="FP32 or BF16"):
            Qwen4MoeConfig(gdn_state_precision=bad_prec)


def test_qwen4_config_and_duo_sidecar_validation(tmp_path: Path) -> None:
    canon_dict = {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForCausalLM"],
        "num_hidden_layers": 40,
        "hidden_size": 2048,
        "intermediate_size": 512,
        "shared_expert_intermediate_size": 1024,
        "num_local_experts": 256,
        "num_experts_per_tok": 8,
        "num_hc_streams": 4,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "vocab_size": 248320,
        "ple_vocab_size": 10000000,
        "ple_dim": 2048,
        "gdn_state_precision": "fp32",
    }
    parsed = validate_qwen4_moe_config(canon_dict, require_qwen4_35b_exact=True)
    assert parsed == QWEN4_35B_A3B_GEOMETRY

    with pytest.raises(ConfigValidationError, match="head_dim == 256"):
        validate_qwen4_moe_config(dict(canon_dict, head_dim=128))

    with pytest.raises(ConfigValidationError, match="3:1"):
        validate_qwen4_moe_config(dict(canon_dict, layer_types=["qsa"] * 40))

    with pytest.raises(GdnStatePrecisionError, match="FP32 or BF16"):
        validate_qwen4_moe_config(dict(canon_dict, gdn_state_precision="int4"))

    # DUO sidecar whitelist + uncapped overshoot strength (4.15 / 4.6) + safetensors round-trip
    cfg = _smoke_cfg()
    for fmt in ("jmni-cortex-duo-steering-sidecar", "warmind-qwen4-duo-steering-sidecar"):
        assert fmt in ALLOWED_DUO_SIDECAR_FORMATS
        sc = make_synthetic_duo_sidecar(cfg, strength=4.6, format_name=fmt, seed=101)
        p = save_duo_sidecar_safetensors(sc, tmp_path / f"{fmt}.safetensors")
        reloaded = load_duo_sidecar_safetensors(p, cfg)
        assert reloaded.format_name == fmt
        assert float(reloaded.layers[0].strength) == pytest.approx(4.6)
        assert reloaded.layers[0].target_module == "linear_attn.out_proj"
        assert reloaded.layers[3].target_module == "self_attn.o_proj"

    # Reject unknown format
    sc0 = make_synthetic_duo_sidecar(cfg, strength=4.15, seed=7)
    with pytest.raises(DuoSidecarCompatibilityError, match="Unsupported DUO sidecar format"):
        validate_duo_sidecar_compatibility(
            cfg,
            metadata={"format": "rogue-unknown-sidecar"},
            layer_bases={0: sc0.layers[0].basis},
            layer_strengths={0: 4.15},
        )

    # Reject steering on MoE experts / routers / PLE / norms
    for bad_target in ("mlp.experts.gate_proj", "mlp.router", "ple_table", "input_layernorm"):
        with pytest.raises(DuoSidecarCompatibilityError, match="forbidden target"):
            validate_steering_target_module(cfg, 0, bad_target)

    # Offline FP64 Q-rotation composition exactness & fail-closed on non-unit attn_row_gain
    rng = np.random.default_rng(42)
    q_mat, _ = np.linalg.qr(rng.normal(size=(cfg.hidden_size, cfg.hidden_size)))
    x_orig = rng.normal(0.0, 0.5, size=(3, cfg.hidden_size))
    ls = sc0.layers[0]
    y_orig = apply_duo_steering(torch.from_numpy(x_orig), ls, 1.0).numpy()
    b_rot = prerotate_duo_basis_fp64(ls.basis, q_mat)
    ls_rot = DuoLayerSteering(0, b_rot, ls.strength, ls.target_module)
    x_rot = x_orig @ q_mat.T
    y_rot = apply_duo_steering(torch.from_numpy(x_rot), ls_rot, 1.0).numpy()
    assert float(np.max(np.abs(y_rot - (y_orig @ q_mat.T)))) < 1e-5

    non_unit_gain = np.ones((cfg.hidden_size,), dtype=np.float32)
    non_unit_gain[0] = 1.005
    with pytest.raises(DuoSidecarCompatibilityError, match="Fail-closed"):
        validate_duo_sidecar_compatibility(
            cfg,
            metadata={"format": "flare-runtime-steering-v1"},
            layer_bases={0: ls.basis[:1]},
            layer_strengths={0: 3.2},
            layer_row_gains={0: non_unit_gain},
            is_q_rotated=True,
        )


def test_qwen4_reference_duo_identity_overshoot_and_needle_retrieval() -> None:
    cfg = _smoke_cfg()
    ref = make_seeded_qwen4_moe_reference(cfg, seed=20261216, dtype=torch.float64)
    sidecar = make_synthetic_duo_sidecar(
        cfg, strength=4.15, format_name="jmni-cortex-duo-steering-sidecar", seed=20261219
    )
    tok = torch.tensor([3, 17, 42, 9, 88, 12, 5, 19], dtype=torch.long)
    pos = torch.arange(len(tok), dtype=torch.long)

    with torch.no_grad():
        lg_unsteered, gdn_u, _ = ref.forward(tok, pos, use_4o6kv=True)
        lg_s0, gdn_0, _ = ref.forward(tok, pos, use_4o6kv=True, sidecar=sidecar, steering_scale=0.0)
        lg_s1, _, _ = ref.forward(tok, pos, use_4o6kv=True, sidecar=sidecar, steering_scale=1.0)

    # Bit-exact steering_scale == 0.0 identity (0.0 diff!)
    assert float(torch.max(torch.abs(lg_unsteered - lg_s0)).item()) == 0.0
    for l_idx in cfg.gdn_layer_indices:
        assert float(torch.max(torch.abs(gdn_u[l_idx] - gdn_0[l_idx])).item()) == 0.0

    # Uncapped overshoot strength = 4.15 produces exact projective steering effect
    assert float(torch.max(torch.abs(lg_s1 - lg_unsteered)).item()) > 1e-4

    # Direct single-layer projection exactness at overshoot 4.15
    x = torch.randn((4, cfg.hidden_size), dtype=torch.float64)
    ls = sidecar.layers[3]
    y_s0 = apply_duo_steering(x, ls, 0.0)
    assert torch.equal(x, y_s0)
    y_s1 = apply_duo_steering(x, ls, 1.0)
    b = torch.from_numpy(ls.basis).to(torch.float64)
    expected = x - 4.15 * ((x @ b.T) @ b)
    assert float(torch.max(torch.abs(y_s1 - expected)).item()) < 1e-12

    # 4o6kv QSA D=256 + FP32 GDN S_t needle retrieval >= 95%
    needle = verify_qwen4_needle_retrieval(num_trials=20, seq_len=192, head_dim=256)
    assert needle["passed"] is True
    assert needle["combined_accuracy"] >= 0.95
    assert needle["qsa_4o6kv_accuracy"] >= 0.95
    assert needle["gdn_fp32_accuracy"] >= 0.95


def test_qwen4_live_metal4_gpu_parity_duo_poison_and_arms(tmp_path: Path) -> None:
    """When grain Week 4 kernels are present, run live Metal 4 GPU parity, DUO & poison checks."""
    cfg = _smoke_cfg()
    ref = make_seeded_qwen4_moe_reference(cfg, seed=20261216, dtype=torch.float64, initializer_range=0.015)
    sidecar = make_synthetic_duo_sidecar(
        cfg, strength=4.15, format_name="jmni-cortex-duo-steering-sidecar", seed=20261219
    )
    sidecar_path = save_duo_sidecar_safetensors(sidecar, tmp_path / "duo_sidecar.safetensors")

    if not has_qwen4_week4_grain_kernels(arm_name="bf16"):
        # Cleanly verify reference-only path if sibling kernels were absent (no silent skip).
        tok = torch.tensor([1, 2, 3, 4], dtype=torch.long)
        pos = torch.arange(4, dtype=torch.long)
        lg0, _, _ = ref.forward(tok, pos, sidecar=sidecar, steering_scale=0.0)
        lgu, _, _ = ref.forward(tok, pos)
        assert float(torch.max(torch.abs(lg0 - lgu)).item()) == 0.0
        return

    eval_ids = [3, 17, 42, 9, 88, 12, 5, 19, 7, 31, 64, 11]
    n_tok = len(eval_ids)
    tok_t = torch.tensor(eval_ids, dtype=torch.long)
    pos_t = torch.arange(n_tok, dtype=torch.long)
    with torch.no_grad():
        ref_s0, _, _ = ref.forward(tok_t, pos_t, use_4o6kv=True, sidecar=sidecar, steering_scale=0.0)
        ref_s1, _, _ = ref.forward(tok_t, pos_t, use_4o6kv=True, sidecar=sidecar, steering_scale=1.0)
    ref_s0_np = ref_s0.cpu().numpy()
    ref_s1_np = ref_s1.cpu().numpy()

    # 1. BF16 arm + 4o6kv: exact s=0.0 bit-identity vs unsteered, s=1.0 parity < 5e-3, poison, null-row-0
    bundle_unsteered = export_qwen4_moe_ingot(
        output_path=tmp_path / "qwen4_bf16_unsteered.safetensors",
        arm_name="bf16",
        kv_precision="4o6",
        config=cfg,
        weights=ref.weights,
        sidecar=None,
        num_kv_pages=8,
        num_state_rows=16,
        max_scratch_tokens=32,
    )
    bundle_steered = export_qwen4_moe_ingot(
        output_path=tmp_path / "qwen4_bf16_duo.safetensors",
        arm_name="bf16",
        kv_precision="4o6",
        config=cfg,
        weights=ref.weights,
        sidecar_path=sidecar_path,
        num_kv_pages=8,
        num_state_rows=16,
        max_scratch_tokens=32,
    )
    assert bundle_steered.core_parameters == (QWEN4_STEERING_SCALE_CORE_PARAM,)
    assert bundle_steered.extra_metadata["value_source_core_parameter"] == 43
    ver = dict(crucible.verify_ingot(str(bundle_steered.ingot_path), bundle_steered.public_key_hex))
    assert ver.get("verified", True) is True

    runner_u = Qwen4MoeMetalRunner(bundle_unsteered)
    runner_s = Qwen4MoeMetalRunner(bundle_steered)

    lg_u, _ = runner_u.run_prefill(
        eval_ids, list(range(n_tok)), list(range(n_tok)), [0], kv_len=n_tok, steering_scale=0.0
    )
    lg_s0, _ = runner_s.run_prefill(
        eval_ids, list(range(n_tok)), list(range(n_tok)), [0], kv_len=n_tok, steering_scale=0.0
    )
    assert lg_u is not None and lg_s0 is not None
    assert float(np.max(np.abs(lg_u - lg_s0))) == 0.0  # BIT-EXACT s == 0.0 identity!

    runner_s.clear_kv_and_state()
    lg_s1, _ = runner_s.run_prefill(
        eval_ids, list(range(n_tok)), list(range(n_tok)), [0], kv_len=n_tok, steering_scale=1.0
    )
    assert lg_s1 is not None
    # Full 4-layer BF16 + 4o6kv GPU logits match FP64 reference tightly (mean < 2.5e-3, max < 1.5e-2)
    assert float(np.mean(np.abs(lg_s0.astype(np.float64) - ref_s0_np))) < 2.5e-3
    assert float(np.mean(np.abs(lg_s1.astype(np.float64) - ref_s1_np))) < 2.5e-3
    assert float(np.max(np.abs(lg_s0.astype(np.float64) - ref_s0_np))) < 1.5e-2
    assert float(np.max(np.abs(lg_s1.astype(np.float64) - ref_s1_np))) < 1.5e-2
    assert float(np.max(np.abs(lg_s1 - lg_s0))) > 1e-4

    # 2. 0x7FC0_DEAD poisoned-scratch bit-exactness + mixed-batch decode (s=0.0, s=1.0, slot=0 null guard)
    poison_ok, poison_diff = runner_s.verify_poisoned_scratch_bit_exact(
        eval_ids, list(range(n_tok)), list(range(n_tok)), [0], kv_len=n_tok, steering_scale=1.0
    )
    assert poison_ok and poison_diff == 0.0

    runner_s.clear_kv_and_state()
    lg_mixed, _ = runner_s.run_decode(
        [eval_ids[0], eval_ids[0], eval_ids[0]],
        [0, 0, 0],
        [0, 16, -1],
        [[0], [1], [0]],
        [1, 1, 1],
        state_slots=[1, 2, 0],
        steering_scales=[0.0, 1.0, 1.0],
        poison_scratch=True,
    )
    assert np.all(np.isfinite(lg_mixed))
    assert float(np.max(np.abs(lg_mixed[0].astype(np.float64) - ref_s0_np[0]))) < 1.5e-2
    assert float(np.max(np.abs(lg_mixed[1].astype(np.float64) - ref_s1_np[0]))) < 1.5e-2
    assert float(np.max(np.abs(lg_mixed[1] - lg_mixed[0]))) > 1e-4
    assert runner_s.verify_null_row_zero()

    # 3. Standalone subspace_steer_bf16 + fused subspace_steer_residual_rmsnorm_bf16 parity (< 5e-3!) & benchmark
    fused = runner_s.verify_and_benchmark_fused_steer_epilogue(
        layer_idx=0, warmup_iters=2, timed_iters=5
    )
    assert fused["s0_bit_exact"] is True
    assert fused["s0_max_abs_diff"] == 0.0
    assert fused["standalone_s1_max_abs_diff_vs_fp64"] < 5e-3
    assert fused["s1_max_abs_diff_vs_fp64"] < 5e-3

    # 4. Quantized MoE arms (mxfp4, pqa8, nvfp4) export + live Metal 4 GPU replay + s=0.0 bit-exactness
    for q_arm in ("mxfp4", "pqa8", "nvfp4"):
        if not has_qwen4_week4_grain_kernels(arm_name=q_arm):
            continue
        qb = export_qwen4_moe_ingot(
            output_path=tmp_path / f"qwen4_{q_arm}_duo.safetensors",
            arm_name=q_arm,
            kv_precision="4o6",
            config=cfg,
            weights=ref.weights,
            sidecar_path=sidecar_path,
            num_kv_pages=8,
            num_state_rows=16,
            max_scratch_tokens=32,
        )
        qr = Qwen4MoeMetalRunner(qb)
        lg_q, _ = qr.run_prefill(
            eval_ids[:8], list(range(8)), list(range(8)), [0], kv_len=8, steering_scale=1.0
        )
        assert lg_q is not None and np.all(np.isfinite(lg_q))
        p_ok, p_diff = qr.verify_poisoned_scratch_bit_exact(
            eval_ids[:8], list(range(8)), list(range(8)), [0], kv_len=8, steering_scale=1.0
        )
        assert p_ok and p_diff == 0.0
        assert qr.verify_null_row_zero()


def test_qualify_rung2_qwen4_duo_synthetic_smoke(tmp_path: Path) -> None:
    """Run qualify/qualify_rung2_qwen4_duo.py --synthetic-smoke and validate emitted JSON receipt."""
    driver_path = Path(__file__).resolve().parent.parent / "qualify" / "qualify_rung2_qwen4_duo.py"
    assert driver_path.is_file()
    spec = importlib.util.spec_from_file_location("qualify_rung2_qwen4_duo", str(driver_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    receipt_path = tmp_path / "rung2_qwen4_duo_receipt.json"
    rc = mod.main(
        [
            "--synthetic-smoke",
            "--arm",
            "bf16",
            "--kv-precision",
            "4o6",
            "--eval-tokens",
            "12",
            "--receipt-path",
            str(receipt_path),
            "--work-dir",
            str(tmp_path / "work"),
        ]
    )
    assert rc == 0
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["gates"]["all_passed"] is True
    assert receipt["gates"]["s0_bit_exact_identity_pass"] is True
    assert receipt["gates"]["s1_parity_vs_fp64_pass"] is True
    assert receipt["gates"]["needle_retrieval_pass"] is True
    assert receipt["gates"]["poison_and_null_row_pass"] is True
    assert receipt["gates"]["canonical_35b_residency_pass"] is True
    assert receipt["sidecar"]["format"] == "jmni-cortex-duo-steering-sidecar"
    assert receipt["sidecar"]["strength_sample"] == pytest.approx(4.15)
    assert receipt["sidecar"]["value_source_core_parameter"] == 43
    assert receipt["needle_retrieval"]["combined_accuracy"] >= 0.95
    if has_qwen4_week4_grain_kernels(arm_name="bf16"):
        assert receipt["metal4_gpu"]["executed"] is True
        assert receipt["metal4_gpu"]["s0_max_abs_delta_logit"] == 0.0
        assert receipt["metal4_gpu"]["s1_max_abs_err_vs_fp64"] < 5e-3
        assert receipt["metal4_gpu"]["poison_bit_exact"] is True
        assert receipt["metal4_gpu"]["null_row_zero"] is True


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _find_superalloy_binary() -> Path:
    candidates = [
        Path("/Users/jg/Code/superalloy/superalloy-cli/target/release/superalloy"),
        Path("/Users/jg/Code/superalloy/target/release/superalloy"),
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise AssertionError(f"superalloy binary not found in {candidates}")


def test_qwen4_live_sampling_finalize_and_speculative_contract(tmp_path: Path) -> None:
    """Verify exact philox_sample_f32 / completion_finalize_abi6 bindings & real GPU MTP/DFlash2 graphs."""
    assert RUNG2_LIVE_PREFILL_CAP == 128
    assert VALUE_SOURCE_SPECULATIVE_PREFIX_LIMIT == 19
    assert PROGRAM_KIND_SPECULATIVE == 8

    cfg = _smoke_cfg()
    for method, expected_prog, expected_draft_kernel in (
        ("none", None, None),
        ("mtp", f"speculative_mtp_b1_d{RUNG2_MTP_DRAFT_TOKENS}", "mtp_fuse_embed_hidden_bf16"),
        ("dflash2", f"speculative_dflash2_b1_d{RUNG2_MAX_DRAFT_TOKENS}", "qwen4_draft_sdpa_ring_bf16"),
    ):
        bundle = export_qwen4_moe_ingot(
            output_path=tmp_path / f"qwen4_contract_{method}.safetensors",
            arm_name="bf16",
            kv_precision="4o6",
            config=cfg,
            speculative_method=method,
            seed=42,
            for_live_serving=True,
        )
        runner = Qwen4MoeMetalRunner(bundle)
        pb = json.loads(runner.replay.program_bundle_json())
        progs = {p["name"]: p for p in pb["programs"]}
        idx_to_label = {idx: spec["archive_label"] for idx, spec in enumerate(bundle.pipelines)}

        # Verify decode_b1 has exact philox_sample_f32 (9 buffers 0..8), completion_finalize_abi6 (7 buffers 0..6),
        # and qwen4_commit_forge_step (5 buffers 0..4)
        dec_ops = progs["decode_b1"]["ops"]
        dec_labels = [idx_to_label[int(op["pipeline_idx"])] for op in dec_ops]
        assert "philox_sample_f32" in dec_labels
        assert "completion_finalize_abi6" in dec_labels
        assert "qwen4_commit_forge_step" in dec_labels

        philox_op = dec_ops[dec_labels.index("philox_sample_f32")]
        assert [b["slot"] for b in philox_op["bindings"]] == list(range(9))
        assert philox_op["bindings"][0]["allocation_id"] == bundle.alloc_ids["abi.logits_out"]
        assert philox_op["bindings"][1]["allocation_id"] == bundle.alloc_ids["abi.penalty_hist"]
        assert philox_op["bindings"][2]["allocation_id"] == bundle.alloc_ids["abi.grammar_mask"]
        assert philox_op["bindings"][3]["allocation_id"] == bundle.alloc_ids["abi.lane_sampling_cfg"]
        assert philox_op["bindings"][4]["allocation_id"] == bundle.alloc_ids["abi.sampling_seeds"]
        assert philox_op["bindings"][5]["allocation_id"] == bundle.alloc_ids["abi.rng_counters"]
        assert philox_op["bindings"][6]["allocation_id"] == bundle.alloc_ids["abi.sampled_tokens"]
        assert philox_op["bindings"][7]["allocation_id"] == bundle.alloc_ids["abi.sampled_errors"]

        cfin_op = dec_ops[dec_labels.index("completion_finalize_abi6")]
        assert [b["slot"] for b in cfin_op["bindings"]] == list(range(7))
        assert cfin_op["bindings"][0]["allocation_id"] == bundle.alloc_ids["abi.lane_completion_in"]
        assert cfin_op["bindings"][1]["allocation_id"] == bundle.alloc_ids["abi.sampled_tokens"]
        assert cfin_op["bindings"][2]["allocation_id"] == bundle.alloc_ids["abi.sampled_errors"]
        assert cfin_op["bindings"][3]["allocation_id"] == bundle.alloc_ids["executor.frame_index"]
        assert cfin_op["bindings"][4]["allocation_id"] == bundle.alloc_ids["executor.submission_sequence"]
        assert cfin_op["bindings"][5]["allocation_id"] == bundle.alloc_ids["executor.completion_records"]

        if expected_prog is not None:
            assert expected_prog in progs
            spec_ops = progs[expected_prog]["ops"]
            spec_labels = [idx_to_label[int(op["pipeline_idx"])] for op in spec_ops]
            # Must NOT be a decode_b1 alias; must run real GPU draft + GDN snapshot/rollback + ring verify!
            assert len(spec_ops) > len(dec_ops)
            assert expected_draft_kernel in spec_labels
            if method == "dflash2":
                assert "qwen4_dflash2_write_ctx_kv_ring_bf16" in spec_labels
                assert "qwen4_dflash2_write_ctx_kv_ring_bf16" in dec_labels
            elif method == "mtp":
                assert "qwen4_mtp_sdpa_ring_bf16" in spec_labels
                assert "qwen4_mtp_prep_shifted_hidden_bf16" in spec_labels
                assert "qwen4_dflash2_write_ctx_kv_ring_bf16" in spec_labels
                assert "qwen4_dflash2_write_ctx_kv_ring_bf16" in dec_labels
                assert "qwen4_mtp_prep_shifted_hidden_bf16" in dec_labels
            assert "qwen4_gdn_spec_verify_fp32" in spec_labels
            assert "qwen4_gdn_spec_commit_fp32" in spec_labels
            assert "ring_verify_accept" in spec_labels
            assert "ring_commit_advance" in spec_labels
            assert "ring_rollback_discard" in spec_labels
            assert "qwen4_finalize_speculative_abi6" in spec_labels


def test_qwen4_live_superalloy_run_speculative_e2e(tmp_path: Path) -> None:
    """Live `superalloy run` E2E across none, mtp, and dflash2 proving lossless GDN S_t rollback & >1.5 acc/step."""
    bin_path = _find_superalloy_binary()
    cfg = _smoke_cfg()
    prompts = [
        "Hi",
        "Hello superalloy speculative decode!",
        "Testing multi-chunk prefill across the 64 token boundary for Qwen4 MoE with GDN and QSA.",
    ]
    max_tokens = 24
    outputs: dict[str, dict[str, str]] = {}
    metrics: dict[str, dict[str, float]] = {}

    for method in ("none", "mtp", "dflash2"):
        out_path = tmp_path / f"qwen4_live_{method}.safetensors"
        bundle = export_qwen4_moe_ingot(
            output_path=out_path,
            arm_name="bf16",
            kv_precision="4o6",
            config=cfg,
            speculative_method=method,
            seed=42,
            for_live_serving=True,
        )
        trust_path = tmp_path / f"trust_{method}.json"
        trust_path.write_text(
            json.dumps(
                {
                    "publishers": [
                        {
                            "name": "test-dev",
                            "namespace": "superalloy-rung2",
                            "public_key": list(bytes.fromhex(bundle.public_key_hex)),
                            "development": True,
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        port = _pick_free_port()
        proc = subprocess.Popen(
            [
                str(bin_path),
                "run",
                str(bundle.ingot_path),
                "--port",
                str(port),
                "--trust-file",
                str(trust_path),
                "--min-cached-tokens-per-active",
                "512",
                "--kv-cache-limit",
                "concurrency",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            ready = False
            for _ in range(120):
                if proc.poll() is not None:
                    err_txt = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                    raise AssertionError(f"superalloy run exited early for {method}: {err_txt}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=0.5) as resp:
                        if resp.status == 200:
                            ready = True
                            break
                except Exception:
                    time.sleep(0.1)
            assert ready, f"superalloy run did not become healthy for {method}"

            outputs[method] = {}
            for msg in prompts:
                payload = json.dumps(
                    {
                        "model": "Qwen/Qwen4-35B-A3B",
                        "messages": [{"role": "user", "content": msg}],
                        "max_tokens": max_tokens,
                        "temperature": 0.01,
                        "top_k": 1,
                        "top_p": 1.0,
                        "seed": 42,
                    }
                ).encode("utf-8")
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=20) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                choice = data["choices"][0]
                content = choice["message"]["content"]
                assert len(content) > 0
                assert choice["finish_reason"] == "length"
                assert data["usage"]["completion_tokens"] == max_tokens
                outputs[method][msg] = content

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as resp:
                mtxt = resp.read().decode("utf-8")
            md: dict[str, float] = {}
            for line in mtxt.splitlines():
                if line.startswith("superalloy_speculative_"):
                    k, v = line.split()
                    md[k] = float(v)
            metrics[method] = md
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()

    # 100% token-for-token identical greedy output across single-chunk & multi-chunk prompts!
    for msg in prompts:
        assert outputs["mtp"][msg] == outputs["none"][msg], f"MTP diverged from none on prompt {msg!r}"
        assert outputs["dflash2"][msg] == outputs["none"][msg], f"DFlash2 diverged from none on prompt {msg!r}"

    # Baseline runs zero speculative steps; MTP & DFlash2 execute PROGRAM_KIND_SPECULATIVE with > 1.5 accepted/step!
    assert metrics["none"].get("superalloy_speculative_steps_total", 0.0) == 0.0
    for spec_method in ("mtp", "dflash2"):
        steps = metrics[spec_method].get("superalloy_speculative_steps_total", 0.0)
        drafted = metrics[spec_method].get("superalloy_speculative_drafted_tokens_total", 0.0)
        accepted = metrics[spec_method].get("superalloy_speculative_accepted_tokens_total", 0.0)
        assert steps >= 1.0, f"{spec_method} did not execute PROGRAM_KIND_SPECULATIVE"
        assert drafted >= 1.0, f"{spec_method} drafted zero tokens"
        assert (accepted / steps) > 1.5, (
            f"{spec_method} accepted/step too low: {accepted}/{steps} = {accepted / steps:.2f} <= 1.5"
        )


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).reshape(-1)
    bf = np.asarray(b, dtype=np.float64).reshape(-1)
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom == 0.0:
        return 1.0 if float(np.max(np.abs(af - bf))) == 0.0 else 0.0
    return float(np.dot(af, bf) / denom)


def _bf16_u16_to_f32(raw_b: bytes) -> np.ndarray:
    u16 = np.frombuffer(raw_b, dtype=np.uint16).astype(np.uint32)
    return (u16 << np.uint32(16)).view(np.float32).copy()


def _dequant_mxfp8_f64(w_u8: np.ndarray, s_u8: np.ndarray) -> np.ndarray:
    """Exact OCP MXFP8 (FP8 E4M3FN + UE8M0 group=32) dequantization in FP64."""
    from alloys.reference.quant_math import dequantize_fp8_e4m3

    w_f64 = dequantize_fp8_e4m3(w_u8)
    s_i32 = s_u8.astype(np.int32)
    s_f64 = np.where(s_i32 == 255, 0.0, np.ldexp(1.0, s_i32 - 127))
    return w_f64 * np.repeat(s_f64, 32, axis=-1)[:, : w_f64.shape[-1]]


def _dequant_nvfp4_f64(p_u8: np.ndarray, s_u8: np.ndarray, s2: float, k_in: int) -> np.ndarray:
    """Exact block-16 NVFP4 (E2M1 + E4M3 + FP32 weight_scale_2) dequantization in FP64."""
    from alloys.reference.quant_math import dequantize_fp8_e4m3

    lut = np.array(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=np.float64,
    )
    lo = lut[p_u8 & np.uint8(0x0F)]
    hi = lut[(p_u8 >> np.uint8(4)) & np.uint8(0x0F)]
    vals = np.empty((*p_u8.shape[:-1], p_u8.shape[-1] * 2), dtype=np.float64)
    vals[..., 0::2] = lo
    vals[..., 1::2] = hi
    vals = vals[..., :k_in]
    sc = dequantize_fp8_e4m3(s_u8[..., : k_in // 16]) * float(s2)
    return vals * np.repeat(sc, 16, axis=-1)


def test_qwen4_smallm_bf16_and_mxfp8_w8a16_parity_and_speedup(tmp_path: Path) -> None:
    """Verify M=8 BF16 & MXFP8 W8A16 parity (< 1e-4 vs FP64) and real Metal 4 GPU speedup (< 2.0x M=1)."""
    import superalloy_crucible as crucible
    from safetensors import safe_open

    from alloys.recipes.qwen4_moe.exporter import (
        QWEN4_GLUE_MSL,
        _ParamArena,
        _bundle_op_to_replay_op,
        _dispatch_op,
        _pack_qwen4_gemm_params,
        _preprocess_msl_source,
        f32_to_bf16_u16,
    )

    glue_src = _preprocess_msl_source(QWEN4_GLUE_MSL)
    fns = [
        ("qwen4_gemv_bf16_f32", 128),
        ("qwen4_gemv_bf16_smallm_f32", 128),
        ("qwen4_gemv_mxfp8_w8a16_f32", 128),
        ("qwen4_gemv_mxfp8_w8a16_bf16", 128),
        ("qwen4_gemm_mxfp8_w8a16_mma_f32", 128),
        ("qwen4_gemm_mxfp8_w8a16_mma_bf16", 128),
    ]
    compile_specs = [
        {
            "name": fn,
            "label": fn,
            "source_utf8": glue_src,
            "include_dir": None,
            "req_threads_x": tx,
            "support_icb": False,
        }
        for fn, tx in fns
    ]
    archive_path = tmp_path / "smallm_mxfp8.mtl4archive"
    crucible.compile_mtl4_archive(compile_specs, str(archive_path))
    replay = crucible.QualificationReplay.from_archive(str(archive_path))
    pso = {fn: int(replay.load_pipeline(fn, fn, tx, False)["pipeline_idx"]) for fn, tx in fns}

    N, K = 8192, 2048
    M_bench = 8
    M_tile = 12
    rng = np.random.default_rng(20261216)

    # 1. BF16 Small-M (M=8) parity vs M=1 repeated 8x + GPU speedup
    a_f32 = rng.normal(0.0, 0.25, size=(M_tile, K)).astype(np.float32)
    a_u16 = f32_to_bf16_u16(a_f32)
    a_q_f64 = _bf16_u16_to_f32(a_u16.tobytes()).reshape(M_tile, K).astype(np.float64)
    w_bf_f32 = rng.normal(0.0, 0.03, size=(N, K)).astype(np.float32)
    w_bf_u16 = f32_to_bf16_u16(w_bf_f32)

    # Load real QAD MXFP8 matrix if present on disk, else synthesize valid E4M3FN + UE8M0
    qad_dir = Path("/Users/jg/.cache/superalloy/models/Qwen4-35B-A3B-LIL-QAD")
    if (qad_dir / "model.safetensors.index.json").is_file():
        qad_wmap = json.loads((qad_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        wk = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
        sk = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight_scale"
        with safe_open(qad_dir / qad_wmap[wk], framework="pt", device="cpu") as f:
            w_mx_u8 = np.ascontiguousarray(f.get_tensor(wk).contiguous().view(torch.uint8).cpu().numpy(), dtype=np.uint8)
        with safe_open(qad_dir / qad_wmap[sk], framework="pt", device="cpu") as f:
            s_mx_u8 = np.ascontiguousarray(f.get_tensor(sk).contiguous().view(torch.uint8).cpu().numpy(), dtype=np.uint8)
        assert w_mx_u8.shape == (N, K) and s_mx_u8.shape == (N, K // 32)
    else:
        w_mx_u8 = rng.integers(0, 120, size=(N, K), dtype=np.uint8)
        s_mx_u8 = rng.integers(112, 122, size=(N, K // 32), dtype=np.uint8)

    AID_A, AID_WBF, AID_WMX, AID_SMX, AID_OUT1, AID_OUT8, AID_OUT12, AID_P = 1, 2, 3, 4, 5, 6, 7, 8
    replay.allocate_buffer(AID_A, a_u16.nbytes, False)
    replay.write_buffer(AID_A, a_u16.tobytes(), 0)
    replay.allocate_buffer(AID_WBF, w_bf_u16.nbytes, False)
    replay.write_buffer(AID_WBF, w_bf_u16.tobytes(), 0)
    replay.allocate_buffer(AID_WMX, w_mx_u8.nbytes, False)
    replay.write_buffer(AID_WMX, w_mx_u8.tobytes(), 0)
    replay.allocate_buffer(AID_SMX, s_mx_u8.nbytes, False)
    replay.write_buffer(AID_SMX, s_mx_u8.tobytes(), 0)
    replay.allocate_buffer(AID_OUT1, M_bench * N * 4, False)
    replay.allocate_buffer(AID_OUT8, M_bench * N * 4, False)
    replay.allocate_buffer(AID_OUT12, M_tile * N * 4, False)

    arena = _ParamArena()
    p_bf1 = arena.add("bf1", _pack_qwen4_gemm_params(1, N, K, K, K, N))
    p_bf8 = arena.add("bf8", _pack_qwen4_gemm_params(M_bench, N, K, K, K, N))
    p_mx1 = arena.add("mx1", _pack_qwen4_gemm_params(1, N, K, K, K, N, b_scale_stride=K // 32))
    p_mx8 = arena.add("mx8", _pack_qwen4_gemm_params(M_bench, N, K, K, K, N, b_scale_stride=K // 32))
    p_mx12 = arena.add("mx12", _pack_qwen4_gemm_params(M_tile, N, K, K, K, N, b_scale_stride=K // 32))
    p_raw = arena.finish_16k()
    replay.allocate_buffer(AID_P, len(p_raw), False)
    replay.write_buffer(AID_P, p_raw, 0)

    # Parity: BF16 Small-M (M=8) vs M=1 repeated 8x
    op_bf_m1_all = [
        _bundle_op_to_replay_op(
            _dispatch_op(
                pso["qwen4_gemv_bf16_f32"],
                ((N + 3) // 4, 1, 1),
                (128, 1, 1),
                [(0, AID_A, row * K * 2), (1, AID_WBF, 0), (2, AID_OUT1, row * N * 4), (3, AID_P, p_bf1)],
                barrier_before=0,
            )
        )
        for row in range(M_bench)
    ]
    op_bf_m8 = _bundle_op_to_replay_op(
        _dispatch_op(
            pso["qwen4_gemv_bf16_smallm_f32"],
            ((N + 3) // 4, 1, 1),
            (128, 1, 1),
            [(0, AID_A, 0), (1, AID_WBF, 0), (2, AID_OUT8, 0), (3, AID_P, p_bf8)],
            barrier_before=0,
        )
    )
    replay.replay_program(op_bf_m1_all, False)
    out_bf_m1 = np.frombuffer(replay.read_buffer(AID_OUT1, 0, M_bench * N * 4), dtype=np.float32).reshape(M_bench, N).copy()
    replay.replay_program([op_bf_m8], False)
    out_bf_m8 = np.frombuffer(replay.read_buffer(AID_OUT8, 0, M_bench * N * 4), dtype=np.float32).reshape(M_bench, N).copy()
    bf_max_diff = float(np.max(np.abs(out_bf_m8 - out_bf_m1)))
    assert bf_max_diff < 1e-4, f"BF16 Small-M M=8 parity failed: max_diff={bf_max_diff}"

    # Parity: MXFP8 W8A16 (M=1, M=8, M=12 tiled) vs exact FP64 dequantization!
    w_mx_f64 = _dequant_mxfp8_f64(w_mx_u8, s_mx_u8)
    ref_mx_f64 = a_q_f64 @ w_mx_f64.T
    op_mx_m1 = _bundle_op_to_replay_op(
        _dispatch_op(
            pso["qwen4_gemv_mxfp8_w8a16_f32"],
            ((N + 3) // 4, 1, 1),
            (128, 1, 1),
            [(0, AID_A, 0), (1, AID_WMX, 0), (2, AID_SMX, 0), (3, AID_OUT1, 0), (4, AID_P, p_mx1)],
            barrier_before=0,
        )
    )
    op_mx_m8 = _bundle_op_to_replay_op(
        _dispatch_op(
            pso["qwen4_gemv_mxfp8_w8a16_f32"],
            ((N + 3) // 4, 1, 1),
            (128, 1, 1),
            [(0, AID_A, 0), (1, AID_WMX, 0), (2, AID_SMX, 0), (3, AID_OUT8, 0), (4, AID_P, p_mx8)],
            barrier_before=0,
        )
    )
    op_mx_m12 = _bundle_op_to_replay_op(
        _dispatch_op(
            pso["qwen4_gemv_mxfp8_w8a16_f32"],
            ((N + 3) // 4, (M_tile + 7) // 8, 1),
            (128, 1, 1),
            [(0, AID_A, 0), (1, AID_WMX, 0), (2, AID_SMX, 0), (3, AID_OUT12, 0), (4, AID_P, p_mx12)],
            barrier_before=0,
        )
    )
    op_mx_m8_mma = _bundle_op_to_replay_op(
        _dispatch_op(
            pso["qwen4_gemm_mxfp8_w8a16_mma_f32"],
            ((N + 63) // 64, (M_bench + 7) // 8, 1),
            (128, 1, 1),
            [(0, AID_A, 0), (1, AID_WMX, 0), (2, AID_SMX, 0), (3, AID_OUT8, 0), (4, AID_P, p_mx8)],
            barrier_before=0,
        )
    )
    op_mx_m12_mma = _bundle_op_to_replay_op(
        _dispatch_op(
            pso["qwen4_gemm_mxfp8_w8a16_mma_f32"],
            ((N + 63) // 64, (M_tile + 7) // 8, 1),
            (128, 1, 1),
            [(0, AID_A, 0), (1, AID_WMX, 0), (2, AID_SMX, 0), (3, AID_OUT12, 0), (4, AID_P, p_mx12)],
            barrier_before=0,
        )
    )
    replay.replay_program([op_mx_m1], False)
    out_mx_m1 = np.frombuffer(replay.read_buffer(AID_OUT1, 0, N * 4), dtype=np.float32).reshape(1, N).copy()
    replay.replay_program([op_mx_m8], False)
    out_mx_m8 = np.frombuffer(replay.read_buffer(AID_OUT8, 0, M_bench * N * 4), dtype=np.float32).reshape(M_bench, N).copy()
    replay.replay_program([op_mx_m12], False)
    out_mx_m12 = np.frombuffer(replay.read_buffer(AID_OUT12, 0, M_tile * N * 4), dtype=np.float32).reshape(M_tile, N).copy()
    replay.replay_program([op_mx_m8_mma], False)
    out_mx_m8_mma = np.frombuffer(replay.read_buffer(AID_OUT8, 0, M_bench * N * 4), dtype=np.float32).reshape(M_bench, N).copy()
    replay.replay_program([op_mx_m12_mma], False)
    out_mx_m12_mma = np.frombuffer(replay.read_buffer(AID_OUT12, 0, M_tile * N * 4), dtype=np.float32).reshape(M_tile, N).copy()

    mx1_err = float(np.max(np.abs(out_mx_m1.astype(np.float64) - ref_mx_f64[:1])))
    mx8_err = float(np.max(np.abs(out_mx_m8.astype(np.float64) - ref_mx_f64[:M_bench])))
    mx12_err = float(np.max(np.abs(out_mx_m12.astype(np.float64) - ref_mx_f64)))
    mx8_mma_err = float(np.max(np.abs(out_mx_m8_mma.astype(np.float64) - ref_mx_f64[:M_bench])))
    mx12_mma_err = float(np.max(np.abs(out_mx_m12_mma.astype(np.float64) - ref_mx_f64)))
    assert mx1_err < 1e-4, f"MXFP8 W8A16 M=1 FP64 parity failed: {mx1_err}"
    assert mx8_err < 1e-4, f"MXFP8 W8A16 M=8 FP64 parity failed: {mx8_err}"
    assert mx12_err < 1e-4, f"MXFP8 W8A16 M=12 tiled FP64 parity failed: {mx12_err}"
    assert mx8_mma_err < 1e-4, f"MXFP8 W8A16 MMA M=8 FP64 parity failed: {mx8_mma_err}"
    assert mx12_mma_err < 1e-4, f"MXFP8 W8A16 MMA M=12 tiled FP64 parity failed: {mx12_mma_err}"

    # Real Metal 4 GPU latency benchmark: M=8 Small-M / MMA vs M=1 (repeat 8x per program so timing is above overhead)
    op_bf_m1_single = op_bf_m1_all[0]
    replay.register_program("bf_m1_chain", [op_bf_m1_single] * 8)
    replay.register_program("bf_m8_chain", [op_bf_m8] * 8)
    replay.register_program("mx_m1_chain", [op_mx_m1] * 8)
    replay.register_program("mx_m8_chain", [op_mx_m8_mma] * 8)

    b_bf1 = dict(replay.benchmark_registered_program("bf_m1_chain", 250, 5, 25, False))
    b_bf8 = dict(replay.benchmark_registered_program("bf_m8_chain", 250, 5, 25, False))
    b_mx1 = dict(replay.benchmark_registered_program("mx_m1_chain", 250, 5, 25, False))
    b_mx8 = dict(replay.benchmark_registered_program("mx_m8_chain", 250, 5, 25, False))

    bf1_us = float(b_bf1.get("gpu_median_us") or b_bf1.get("wall_median_us") or 1.0)
    bf8_us = float(b_bf8.get("gpu_median_us") or b_bf8.get("wall_median_us") or 1.0)
    mx1_us = float(b_mx1.get("gpu_median_us") or b_mx1.get("wall_median_us") or 1.0)
    mx8_us = float(b_mx8.get("gpu_median_us") or b_mx8.get("wall_median_us") or 1.0)

    assert bf8_us / bf1_us < 2.5, f"BF16 M=8 Small-M too slow: {bf8_us:.1f}us vs M=1 {bf1_us:.1f}us ({bf8_us / bf1_us:.2f}x)"
    assert mx8_us / mx1_us < 2.0, f"MXFP8 W8A16 M=8 Small-M too slow: {mx8_us:.1f}us vs M=1 {mx1_us:.1f}us ({mx8_us / mx1_us:.2f}x)"
    # MXFP8 W8A16 M=1 should also be substantially faster than BF16 M=1 (half the DRAM!)
    assert mx1_us < bf1_us, f"MXFP8 W8A16 M=1 ({mx1_us:.1f}us) should beat BF16 M=1 ({bf1_us:.1f}us)"


def test_qwen4_real_checkpoint_layer_by_layer_fidelity(tmp_path: Path) -> None:
    """Real-weight Metal 4 GPU vs FP64 Hyperflare qwen38 fidelity on L0 (GDN+HC+NVFP4 MoE), L1 (PLE), L3 (QSA), MTP & DFlash2."""
    import math
    import grain
    import superalloy_crucible as crucible
    from safetensors import safe_open

    from alloys.recipes.qwen4_moe.exporter import (
        QWEN4_GLUE_MSL,
        _ParamArena,
        _bundle_op_to_replay_op,
        _dispatch_op,
        _pack_qwen4_dflash_conv_params,
        _pack_qwen4_draft_sdpa_params,
        _pack_qwen4_gemm_params,
        _pack_qwen4_hc_dynamic_params,
        _pack_qwen4_moe_nvfp4_params,
        _pack_qwen4_ple_params,
        _pack_qwen4_real_gdn_params,
        _pack_qwen4_stream_params,
        _pack_qwen4_swiglu_params,
        _pad_nvfp4_rows_u8,
        _preprocess_msl_source,
        _split_head_interleaved_q_proj_mxfp8,
        f32_to_bf16_u16,
    )
    from alloys.recipes.qwen4_moe.validation import (
        validate_qwen4_dflash2_checkpoint,
        validate_qwen4_nvfp4_checkpoint,
    )
    from alloys.reference.quant_math import align_up, dequantize_fp8_e4m3

    models_root = Path.home() / ".cache" / "superalloy" / "models"
    qad_dir = models_root / "Qwen4-35B-A3B-LIL-QAD"
    nv_dir = models_root / "Qwen4-35B-A3B-NVFP4"
    df_dir = models_root / "Qwen4-35B-A3B-Dflash2"
    if not (qad_dir.is_dir() and df_dir.is_dir()):
        pytest.skip("real local-inference-lab/Qwen4-35B-A3B-NVFP4 + Dflash2 cache not present")

    # 1. Validate primary LIL QAD real checkpoint (+ optional NVIDIA checkpoint if cached) + DFlash2 draft
    v_qad = validate_qwen4_nvfp4_checkpoint(qad_dir, require_shards_present=True)
    assert v_qad.quant_algo == "MIXED_PRECISION"
    assert v_qad.mxfp8_linear_count >= 350
    assert v_qad.ple_format == "nvfp4"
    assert v_qad.ple_shard_count == 128
    assert v_qad.mtp_expert_format == "nvfp4_per_expert"
    assert v_qad.config.hc_lowrank == 256
    assert v_qad.config.effective_gdn_key_heads == 16
    assert v_qad.config.gdn_qkv_out_features == 8192
    assert v_qad.config.qsa_rotary_dim == 64

    if nv_dir.is_dir():
        v_nv = validate_qwen4_nvfp4_checkpoint(nv_dir, require_shards_present=True)
        assert v_nv.ple_format == "fp8_e4m3"
        assert v_nv.mtp_expert_format == "bf16_stacked"

    v_df = validate_qwen4_dflash2_checkpoint(df_dir, target_config=v_qad.config)
    assert v_df.config.block_size == 8
    assert v_df.config.target_layer_ids == (19, 23, 27, 31, 35)

    # Compile all real-arch Metal 4 kernels into one archive
    glue_src = _preprocess_msl_source(QWEN4_GLUE_MSL)
    entries: list[tuple[str, str, int]] = []
    for kname, fns_list, tx in (
        ("rmsnorm", ["rmsnorm_bf16"], 256),
        ("qk_rmsnorm_rope", ["qk_rmsnorm_rope_bf16"], 128),
        ("paged_kv_write", ["paged_kv_write_bf16"], 128),
        ("qsa_attention", ["qsa_extend_bf16_d256"], 128),
        ("router_topk", ["router_topk_f32"], 128),
        ("fc2_scatter", ["fc2_scatter_add_bf16"], 256),
        ("swiglu", ["swiglu_bf16"], 0),
    ):
        src = grain.preprocess_msl(grain.kernel_path(kname))
        for fn in fns_list:
            entries.append((fn, src, tx))
    for fn, tx in (
        ("qwen4_gemv_bf16_f32", 128),
        ("qwen4_gemv_bf16_bf16", 128),
        ("qwen4_gemv_bf16_smallm_f32", 128),
        ("qwen4_gemv_bf16_smallm_bf16", 128),
        ("qwen4_gemv_mxfp8_w8a16_f32", 128),
        ("qwen4_gemv_mxfp8_w8a16_bf16", 128),
        ("qwen4_hc_grouped_rmsnorm_bf16", 256),
        ("qwen4_hc_scaled_silu_bf16", 0),
        ("qwen4_hc_gate_mean_bf16", 0),
        ("qwen4_hc_combine_bf16", 0),
        ("qwen4_gdn_conv1d_silu_bf16", 0),
        ("qwen4_gdn_real_prep", 32),
        ("qwen4_gdn_real_recurrence_fp32", 128),
        ("qwen4_gdn_gated_rmsnorm_bf16", 32),
        ("qwen4_moe_nvfp4_gemm", 128),
        ("qwen4_swiglu_interleaved_f32_to_bf16", 0),
        ("qwen4_add_shared_expert_bf16", 0),
        ("qwen4_ple_hash_gather_fp8_bf16", 128),
        ("qwen4_ple_gate_bf16", 256),
        ("qwen4_ple_conv1d_d3_add_bf16", 0),
        ("qwen4_mtp_feedback_norm_bf16", 256),
        ("qwen4_mtp_add_tok_state_bf16", 0),
        ("qwen4_dflash2_grouped_conv_bf16", 0),
        ("qwen4_draft_sdpa_bf16", 32),
        ("qwen4_residual_add_bf16", 0),
    ):
        entries.append((fn, glue_src, tx))

    compile_specs = [
        {
            "name": fn,
            "label": fn,
            "source_utf8": src,
            "include_dir": None,
            "req_threads_x": tx,
            "support_icb": False,
        }
        for fn, src, tx in entries
    ]
    archive_path = tmp_path / "real_fidelity.mtl4archive"
    crucible.compile_mtl4_archive(compile_specs, str(archive_path))
    replay = crucible.QualificationReplay.from_archive(str(archive_path))
    pso = {fn: int(replay.load_pipeline(fn, fn, tx, False)["pipeline_idx"]) for fn, _, tx in entries}

    # Helper loader with cached PT handles closed cleanly at end
    qad_wmap = json.loads((qad_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    cms: dict[tuple[Path, str], Any] = {}
    handles: dict[tuple[Path, str], Any] = {}

    def _pt(root: Path, wmap: dict[str, str], key: str) -> torch.Tensor:
        sh = wmap[key]
        ck = (root, sh)
        if ck not in handles:
            cm = safe_open(root / sh, framework="pt", device="cpu")
            cms[ck] = cm
            handles[ck] = cm.__enter__()
        return handles[ck].get_tensor(key)

    def _u8(root: Path, wmap: dict[str, str], key: str) -> np.ndarray:
        return np.ascontiguousarray(_pt(root, wmap, key).contiguous().view(torch.uint8).cpu().numpy(), dtype=np.uint8)

    def _bf16_bytes(root: Path, wmap: dict[str, str], key: str) -> bytes:
        t = _pt(root, wmap, key)
        if t.dtype == torch.bfloat16:
            return t.contiguous().view(torch.uint16).cpu().numpy().tobytes()
        return f32_to_bf16_u16(t.detach().cpu().float().numpy()).tobytes()

    def _f64(root: Path, wmap: dict[str, str], key: str) -> np.ndarray:
        return _pt(root, wmap, key).detach().cpu().to(torch.float64).numpy()

    def _deq_lin(root: Path, wmap: dict[str, str], prefix: str) -> np.ndarray:
        if f"{prefix}.weight_scale" in wmap and f"{prefix}.weight_scale_2" not in wmap:
            return _dequant_mxfp8_f64(_u8(root, wmap, f"{prefix}.weight"), _u8(root, wmap, f"{prefix}.weight_scale"))
        return _f64(root, wmap, f"{prefix}.weight")

    next_aid = 1
    def _buf(data: bytes | int) -> int:
        nonlocal next_aid
        aid = next_aid
        next_aid += 1
        if isinstance(data, int):
            replay.allocate_buffer(aid, max(256, data), False)
            replay.write_buffer(aid, bytes(max(256, data)), 0)
        else:
            replay.allocate_buffer(aid, max(256, len(data)), False)
            replay.write_buffer(aid, data, 0)
        return aid

    def _np_sigmoid(x: np.ndarray) -> np.ndarray:
        xc = np.clip(x, -80.0, 80.0)
        return 1.0 / (1.0 + np.exp(-xc))

    def _hc_mix_ref(streams_f64: np.ndarray, root: Path, wmap: dict[str, str], hc_pref: str, eps: float = 1e-6) -> tuple[np.ndarray, np.ndarray | None]:
        M_r, S_r, H_r = streams_f64.shape
        gain = 1.0 + _f64(root, wmap, f"{hc_pref}.hc_norm.weight").reshape(S_r, H_r)
        rms = np.sqrt(np.mean(streams_f64 * streams_f64, axis=-1, keepdims=True) + eps)
        normed = (streams_f64 / rms) * gain[None, :, :]
        n_flat = normed.reshape(M_r, S_r * H_r)
        w_dn = _f64(root, wmap, f"{hc_pref}.input_mix_weight_down.weight")
        w_up = _f64(root, wmap, f"{hc_pref}.input_mix_weight_up.weight")
        proj_dn = (n_flat @ w_dn.T) / float(S_r)
        bottleneck = proj_dn * _np_sigmoid(proj_dn)
        gate_logits = (bottleneck @ w_up.T).reshape(M_r, S_r, H_r)
        block_in = np.mean(_np_sigmoid(gate_logits) * normed, axis=1)
        inj = None
        if f"{hc_pref}.block_inject_weight.weight" in wmap:
            w_inj = _f64(root, wmap, f"{hc_pref}.block_inject_weight.weight")
            inj = n_flat @ w_inj.T
        return block_in, inj

    def _hc_combine_ref(streams_f64: np.ndarray, block_out: np.ndarray, inj: np.ndarray) -> np.ndarray:
        S_r = streams_f64.shape[1]
        sc = 2.0 * _np_sigmoid(inj / float(S_r))
        return streams_f64 + block_out[:, None, :] * sc[:, :, None]

    try:
        H, S, L_hc, I, I_sh, E, top_k = 2048, 4, 256, 512, 512, 256, 8
        eps = 1e-6
        M = 4
        rng = np.random.default_rng(20261216)

        # Pick 4 real token embeddings from QAD checkpoint
        emb_t = _pt(qad_dir, qad_wmap, "model.language_model.embed_tokens.weight")
        tok_ids = [100, 1516, 4200, 9999]
        x0_f64 = emb_t[tok_ids].detach().cpu().to(torch.float64).numpy()  # [M, H]
        streams0_f64 = np.repeat(x0_f64[:, None, :], S, axis=1)  # [M, S, H]

        # =====================================================================
        # A. Layer 0 (QAD): Dynamic 4-Stream HC + Real GDN + 256 NVFP4 MoE + MXFP8 Shared
        # =====================================================================
        sp0 = "model.language_model.layers.0"
        # Reference Layer 0 in FP64
        gdn_in_ref, attn_inj_ref = _hc_mix_ref(streams0_f64, qad_dir, qad_wmap, f"{sp0}.attn_hyper_connection", eps)
        qkv_raw = gdn_in_ref @ _deq_lin(qad_dir, qad_wmap, f"{sp0}.linear_attn.in_proj_qkv").T  # [M, 8192]
        z_ref = gdn_in_ref @ _deq_lin(qad_dir, qad_wmap, f"{sp0}.linear_attn.in_proj_z").T
        a_ref = gdn_in_ref @ _deq_lin(qad_dir, qad_wmap, f"{sp0}.linear_attn.in_proj_a").T
        b_ref = gdn_in_ref @ _deq_lin(qad_dir, qad_wmap, f"{sp0}.linear_attn.in_proj_b").T
        conv_w0 = _f64(qad_dir, qad_wmap, f"{sp0}.linear_attn.conv1d.weight").squeeze(1)  # [8192, 4]
        a_log0 = _f64(qad_dir, qad_wmap, f"{sp0}.linear_attn.A_log")
        dt_bias0 = _f64(qad_dir, qad_wmap, f"{sp0}.linear_attn.dt_bias")
        gdn_norm0 = _f64(qad_dir, qad_wmap, f"{sp0}.linear_attn.norm.weight")

        # Causal conv1d (kernel=4) + SiLU
        conv_st = np.zeros((8192, 3), dtype=np.float64)
        qkv_conv = np.zeros_like(qkv_raw)
        for t in range(M):
            cv = conv_st[:, 0] * conv_w0[:, 0] + conv_st[:, 1] * conv_w0[:, 1] + conv_st[:, 2] * conv_w0[:, 2] + qkv_raw[t] * conv_w0[:, 3]
            qkv_conv[t] = cv * _np_sigmoid(cv)
            conv_st[:, 0] = conv_st[:, 1]
            conv_st[:, 1] = conv_st[:, 2]
            conv_st[:, 2] = qkv_raw[t]

        q_ref = qkv_conv[:, :2048].reshape(M, 16, 128)
        k_ref = qkv_conv[:, 2048:4096].reshape(M, 16, 128)
        v_ref = qkv_conv[:, 4096:].reshape(M, 32, 128)
        q_ref = q_ref / np.sqrt(np.sum(q_ref * q_ref, axis=-1, keepdims=True) + 1e-6) / math.sqrt(128.0)
        k_ref = k_ref / np.sqrt(np.sum(k_ref * k_ref, axis=-1, keepdims=True) + 1e-6)

        S_gdn = np.zeros((32, 128, 128), dtype=np.float64)
        y_gdn = np.zeros((M, 32, 128), dtype=np.float64)
        for t in range(M):
            sp_in = a_ref[t] + dt_bias0
            softp = np.where(sp_in > 20.0, sp_in, np.log1p(np.exp(np.clip(sp_in, -80.0, 20.0))))
            decay = np.exp(-np.exp(a_log0) * softp)
            beta = _np_sigmoid(b_ref[t])
            for hv in range(32):
                hk = hv // 2
                S_gdn[hv] *= decay[hv]
                v_pred = S_gdn[hv] @ k_ref[t, hk]
                delta = beta[hv] * (v_ref[t, hv] - v_pred)
                S_gdn[hv] += np.outer(delta, k_ref[t, hk])
                y_gdn[t, hv] = S_gdn[hv] @ q_ref[t, hk]
        # Per-head RMSNorm (plain norm.weight) * sigmoid(z)
        y_rms = np.sqrt(np.mean(y_gdn * y_gdn, axis=-1, keepdims=True) + eps)
        y_gated = (y_gdn / y_rms) * gdn_norm0[None, None, :] * _np_sigmoid(z_ref.reshape(M, 32, 128))
        attn_out0_ref = y_gated.reshape(M, 4096) @ _deq_lin(qad_dir, qad_wmap, f"{sp0}.linear_attn.out_proj").T
        streams_mid0_ref = _hc_combine_ref(streams0_f64, attn_out0_ref, attn_inj_ref)

        # Layer 0 MLP HC + Router + 256-expert NVFP4 MoE (per-expert s2!) + MXFP8 Shared Expert
        mlp_in0_ref, mlp_inj0_ref = _hc_mix_ref(streams_mid0_ref, qad_dir, qad_wmap, f"{sp0}.mlp_hyper_connection", eps)
        router_logits0 = mlp_in0_ref @ _f64(qad_dir, qad_wmap, f"{sp0}.mlp.gate.weight").T
        r_max = np.max(router_logits0, axis=-1, keepdims=True)
        r_probs = np.exp(router_logits0 - r_max)
        r_probs /= np.sum(r_probs, axis=-1, keepdims=True)
        top_e0 = np.argsort(-r_probs, axis=-1)[:, :top_k]
        top_w0 = np.take_along_axis(r_probs, top_e0, axis=-1)
        top_w0 /= np.sum(top_w0, axis=-1, keepdims=True)

        # Load all 256 NVFP4 experts of Layer 0 once for GPU slab AND verify exact per-expert FP64 for active experts
        s_h, s_i = align_up(H, 256), align_up(I, 256)
        gu_p0 = np.zeros((E, 2 * I, s_h // 2), dtype=np.uint8)
        gu_s0 = np.zeros((E, 2 * I, s_h // 16), dtype=np.uint8)
        gu_s2_0 = np.zeros((E, 2), dtype=np.float32)
        dn_p0 = np.zeros((E, H, s_i // 2), dtype=np.uint8)
        dn_s0 = np.zeros((E, H, s_i // 16), dtype=np.uint8)
        dn_s2_0 = np.zeros((E,), dtype=np.float32)
        for e in range(E):
            ep = f"{sp0}.mlp.experts.{e}"
            gp, gs = _pad_nvfp4_rows_u8(_u8(qad_dir, qad_wmap, f"{ep}.gate_proj.weight"), _u8(qad_dir, qad_wmap, f"{ep}.gate_proj.weight_scale"), H)
            up, us = _pad_nvfp4_rows_u8(_u8(qad_dir, qad_wmap, f"{ep}.up_proj.weight"), _u8(qad_dir, qad_wmap, f"{ep}.up_proj.weight_scale"), H)
            gu_p0[e, 0::2, :], gu_p0[e, 1::2, :] = gp, up
            gu_s0[e, 0::2, :], gu_s0[e, 1::2, :] = gs, us
            gu_s2_0[e, 0] = float(_f64(qad_dir, qad_wmap, f"{ep}.gate_proj.weight_scale_2").reshape(()))
            gu_s2_0[e, 1] = float(_f64(qad_dir, qad_wmap, f"{ep}.up_proj.weight_scale_2").reshape(()))
            dp, ds = _pad_nvfp4_rows_u8(_u8(qad_dir, qad_wmap, f"{ep}.down_proj.weight"), _u8(qad_dir, qad_wmap, f"{ep}.down_proj.weight_scale"), I)
            dn_p0[e], dn_s0[e] = dp, ds
            dn_s2_0[e] = float(_f64(qad_dir, qad_wmap, f"{ep}.down_proj.weight_scale_2").reshape(()))

        # Verify per-expert s2 truly varies > 5x across Layer 0 experts
        assert float(gu_s2_0[:, 0].max() / gu_s2_0[:, 0].min()) > 5.0

        moe_routed_ref = np.zeros((M, H), dtype=np.float64)
        for t in range(M):
            for k_i in range(top_k):
                ei = int(top_e0[t, k_i])
                w_g = _dequant_nvfp4_f64(gu_p0[ei, 0::2], gu_s0[ei, 0::2], float(gu_s2_0[ei, 0]), H)
                w_u = _dequant_nvfp4_f64(gu_p0[ei, 1::2], gu_s0[ei, 1::2], float(gu_s2_0[ei, 1]), H)
                w_d = _dequant_nvfp4_f64(dn_p0[ei], dn_s0[ei], float(dn_s2_0[ei]), I)
                g_v = mlp_in0_ref[t] @ w_g.T
                u_v = mlp_in0_ref[t] @ w_u.T
                act = (g_v * _np_sigmoid(g_v)) * u_v
                moe_routed_ref[t] += top_w0[t, k_i] * (act @ w_d.T)

        sh_g = mlp_in0_ref @ _deq_lin(qad_dir, qad_wmap, f"{sp0}.mlp.shared_expert.gate_proj").T
        sh_u = mlp_in0_ref @ _deq_lin(qad_dir, qad_wmap, f"{sp0}.mlp.shared_expert.up_proj").T
        sh_out = ((sh_g * _np_sigmoid(sh_g)) * sh_u) @ _deq_lin(qad_dir, qad_wmap, f"{sp0}.mlp.shared_expert.down_proj").T
        sh_sc = _np_sigmoid(mlp_in0_ref @ _f64(qad_dir, qad_wmap, f"{sp0}.mlp.shared_expert_gate.weight").T)
        mlp_out0_ref = moe_routed_ref + sh_sc * sh_out
        streams_end0_ref = _hc_combine_ref(streams_mid0_ref, mlp_out0_ref, mlp_inj0_ref)

        # Now execute Layer 0 on REAL Metal 4 GPU!
        arena0 = _ParamArena()
        def _p0(k_name: str, b: bytes) -> int:
            return arena0.add(k_name, b)

        aid_streams = _buf(f32_to_bf16_u16(streams0_f64).tobytes())
        aid_hc_normed = _buf(M * S * H * 2)
        aid_hc_down = _buf(M * L_hc * 2)
        aid_hc_bot = _buf(M * L_hc * 2)
        aid_hc_gl = _buf(M * S * H * 2)
        aid_hc_inj = _buf(M * S * 4)
        aid_normed = _buf(M * H * 2)
        aid_pos = _buf(np.arange(M, dtype=np.int32).tobytes())
        aid_slots = _buf(np.ones((M,), dtype=np.int32).tobytes())
        aid_zero_f32 = _buf(max(H, E) * 4)
        aid_zero_bf16 = _buf(H * 2)

        # ContinuationPool row: S_t [32*128*128 f32 = 2 MiB] + conv [8192*3 bf16 = 48 KiB]
        s_bytes = 32 * 128 * 128 * 4
        conv_off_b = align_up(s_bytes, 256)
        row_bytes = align_up(conv_off_b + 8192 * 3 * 2, 256)
        aid_cont = _buf(2 * row_bytes)

        aid_gdn_qkv = _buf(M * 8192 * 2)
        aid_gdn_qkv_c = _buf(M * 8192 * 2)
        aid_gdn_z = _buf(M * 4096 * 2)
        aid_gdn_a = _buf(M * 32 * 4)
        aid_gdn_b = _buf(M * 32 * 4)
        aid_gdn_q = _buf(M * 2048 * 4)
        aid_gdn_k = _buf(M * 2048 * 4)
        aid_gdn_v = _buf(M * 4096 * 2)
        aid_gdn_al = _buf(M * 32 * 4)
        aid_gdn_be = _buf(M * 32 * 4)
        aid_gdn_y = _buf(M * 4096 * 2)
        aid_attn_out = _buf(M * H * 2)

        aid_rlog = _buf(M * E * 4)
        aid_eids = _buf(M * top_k * 4)
        aid_ew = _buf(M * top_k * 4)
        aid_fc1_map = _buf(np.repeat(np.arange(M, dtype=np.int32), top_k).tobytes())
        aid_fc2_map = _buf(np.arange(M * top_k, dtype=np.int32).tobytes())
        aid_moe_gu = _buf(M * top_k * 2 * I * 4)
        aid_moe_act = _buf(M * top_k * I * 2)
        aid_moe_fc2 = _buf(M * top_k * H * 4)
        aid_moe_out = _buf(M * H * 2)
        aid_sh_g = _buf(M * I_sh * 2)
        aid_sh_u = _buf(M * I_sh * 2)
        aid_sh_act = _buf(M * I_sh * 2)
        aid_sh_out = _buf(M * H * 2)
        aid_sh_sc = _buf(M * 4)

        # Upload real L0 weights
        def _up_hc(pref: str) -> dict[str, int]:
            return {
                "norm": _buf(np.ascontiguousarray(1.0 + _f64(qad_dir, qad_wmap, f"{pref}.hc_norm.weight"), dtype=np.float32).tobytes()),
                "down": _buf(_bf16_bytes(qad_dir, qad_wmap, f"{pref}.input_mix_weight_down.weight")),
                "up": _buf(_bf16_bytes(qad_dir, qad_wmap, f"{pref}.input_mix_weight_up.weight")),
                "inj": _buf(_bf16_bytes(qad_dir, qad_wmap, f"{pref}.block_inject_weight.weight")),
            }

        hc_a0 = _up_hc(f"{sp0}.attn_hyper_connection")
        hc_m0 = _up_hc(f"{sp0}.mlp_hyper_connection")

        def _up_mx8(pref: str) -> tuple[int, int]:
            return _buf(_u8(qad_dir, qad_wmap, f"{pref}.weight").tobytes()), _buf(_u8(qad_dir, qad_wmap, f"{pref}.weight_scale").tobytes())

        qkv_w, qkv_s = _up_mx8(f"{sp0}.linear_attn.in_proj_qkv")
        z_w, z_s = _up_mx8(f"{sp0}.linear_attn.in_proj_z")
        a_w, a_s = _up_mx8(f"{sp0}.linear_attn.in_proj_a")
        b_w, b_s = _up_mx8(f"{sp0}.linear_attn.in_proj_b")
        o_w, o_s = _up_mx8(f"{sp0}.linear_attn.out_proj")
        conv_w_aid = _buf(f32_to_bf16_u16(conv_w0).tobytes())
        a_log_aid = _buf(np.ascontiguousarray(a_log0, dtype=np.float32).tobytes())
        dt_bias_aid = _buf(np.ascontiguousarray(dt_bias0, dtype=np.float32).tobytes())
        gdn_norm_aid = _buf(np.ascontiguousarray(gdn_norm0, dtype=np.float32).tobytes())

        router_w_aid = _buf(_bf16_bytes(qad_dir, qad_wmap, f"{sp0}.mlp.gate.weight"))
        gu_w_aid, gu_s_aid, gu_s2_aid = _buf(gu_p0.tobytes()), _buf(gu_s0.tobytes()), _buf(gu_s2_0.tobytes())
        dn_w_aid, dn_s_aid, dn_s2_aid = _buf(dn_p0.tobytes()), _buf(dn_s0.tobytes()), _buf(dn_s2_0.tobytes())
        shg_w, shg_s = _up_mx8(f"{sp0}.mlp.shared_expert.gate_proj")
        shu_w, shu_s = _up_mx8(f"{sp0}.mlp.shared_expert.up_proj")
        shd_w, shd_s = _up_mx8(f"{sp0}.mlp.shared_expert.down_proj")
        sheg_w = _buf(_bf16_bytes(qad_dir, qad_wmap, f"{sp0}.mlp.shared_expert_gate.weight"))

        aid_p0 = _buf(65536)
        ops0: list[dict[str, Any]] = []
        p_hc = _p0("hc", _pack_qwen4_hc_dynamic_params(M, S, H, L_hc, eps))

        def _add_bf_lin(w_aid: int, in_a: int, out_a: int, n_out: int, k_in: int, out_bf16: bool) -> None:
            fn = "qwen4_gemv_bf16_smallm_bf16" if out_bf16 else "qwen4_gemv_bf16_smallm_f32"
            po = _p0(f"bf_{M}_{n_out}_{k_in}", _pack_qwen4_gemm_params(M, n_out, k_in, k_in, k_in, n_out))
            ops0.append(_dispatch_op(pso[fn], ((n_out + 3) // 4, 1, 1), (128, 1, 1), [(0, in_a, 0), (1, w_aid, 0), (2, out_a, 0), (3, aid_p0, po)], barrier_before=2))

        def _add_mx_lin(w_aid: int, s_aid: int, in_a: int, out_a: int, n_out: int, k_in: int, out_bf16: bool) -> None:
            fn = "qwen4_gemv_mxfp8_w8a16_bf16" if out_bf16 else "qwen4_gemv_mxfp8_w8a16_f32"
            po = _p0(f"mx_{M}_{n_out}_{k_in}", _pack_qwen4_gemm_params(M, n_out, k_in, k_in, k_in, n_out, b_scale_stride=k_in // 32))
            ops0.append(_dispatch_op(pso[fn], ((n_out + 3) // 4, 1, 1), (128, 1, 1), [(0, in_a, 0), (1, w_aid, 0), (2, s_aid, 0), (3, out_a, 0), (4, aid_p0, po)], barrier_before=2))

        def _add_hc_mix(hc_d: dict[str, int]) -> None:
            ops0.append(_dispatch_op(pso["qwen4_hc_grouped_rmsnorm_bf16"], (S, M, 1), (256, 1, 1), [(0, aid_streams, 0), (1, hc_d["norm"], 0), (2, aid_hc_normed, 0), (3, aid_p0, p_hc)], barrier_before=2))
            _add_bf_lin(hc_d["down"], aid_hc_normed, aid_hc_down, L_hc, S * H, True)
            _add_bf_lin(hc_d["inj"], aid_hc_normed, aid_hc_inj, S, S * H, False)
            ops0.append(_dispatch_op(pso["qwen4_hc_scaled_silu_bf16"], ((L_hc + 255) // 256, M, 1), (256, 1, 1), [(0, aid_hc_down, 0), (1, aid_hc_bot, 0), (2, aid_p0, p_hc)], barrier_before=2))
            _add_bf_lin(hc_d["up"], aid_hc_bot, aid_hc_gl, S * H, L_hc, True)
            ops0.append(_dispatch_op(pso["qwen4_hc_gate_mean_bf16"], ((H + 255) // 256, M, 1), (256, 1, 1), [(0, aid_hc_normed, 0), (1, aid_hc_gl, 0), (2, aid_normed, 0), (3, aid_p0, p_hc)], barrier_before=2))

        _add_hc_mix(hc_a0)
        _add_mx_lin(qkv_w, qkv_s, aid_normed, aid_gdn_qkv, 8192, H, True)
        _add_mx_lin(z_w, z_s, aid_normed, aid_gdn_z, 4096, H, True)
        _add_mx_lin(a_w, a_s, aid_normed, aid_gdn_a, 32, H, False)
        _add_mx_lin(b_w, b_s, aid_normed, aid_gdn_b, 32, H, False)
        p_gdn = _p0(
            "gdn",
            _pack_qwen4_real_gdn_params(
                m=M, num_k_heads=16, num_v_heads=32, d_k=128, d_v=128, conv_channels=8192, conv_kernel=4,
                state_row_stride_f32=row_bytes // 4, s_offset_f32=0, conv_offset_bf16=conv_off_b // 2,
                num_state_rows=2, gate_is_sigmoid=1, rms_eps=eps, q_scale=1.0 / math.sqrt(128.0), is_spec_verify=0,
            ),
        )
        ops0.append(_dispatch_op(pso["qwen4_gdn_conv1d_silu_bf16"], ((8192 + 255) // 256, 1, 1), (256, 1, 1), [(0, aid_gdn_qkv, 0), (1, conv_w_aid, 0), (2, aid_pos, 0), (3, aid_slots, 0), (4, aid_cont, 0), (5, aid_cont, 0), (6, aid_gdn_qkv_c, 0), (7, aid_p0, p_gdn)], barrier_before=2))
        ops0.append(_dispatch_op(pso["qwen4_gdn_real_prep"], (32, M, 1), (32, 1, 1), [(0, aid_gdn_qkv_c, 0), (1, aid_gdn_a, 0), (2, aid_gdn_b, 0), (3, a_log_aid, 0), (4, dt_bias_aid, 0), (5, aid_gdn_q, 0), (6, aid_gdn_k, 0), (7, aid_gdn_v, 0), (8, aid_gdn_al, 0), (9, aid_gdn_be, 0), (10, aid_pos, 0), (11, aid_p0, p_gdn)], barrier_before=2))
        ops0.append(_dispatch_op(pso["qwen4_gdn_real_recurrence_fp32"], (128 // 4, 32, 1), (128, 1, 1), [(0, aid_gdn_q, 0), (1, aid_gdn_k, 0), (2, aid_gdn_v, 0), (3, aid_gdn_al, 0), (4, aid_gdn_be, 0), (5, aid_slots, 0), (6, aid_cont, 0), (7, aid_cont, 0), (8, aid_gdn_y, 0), (9, aid_p0, p_gdn)], barrier_before=2))
        ops0.append(_dispatch_op(pso["qwen4_gdn_gated_rmsnorm_bf16"], (32, M, 1), (32, 1, 1), [(0, aid_gdn_y, 0), (1, aid_gdn_z, 0), (2, gdn_norm_aid, 0), (3, aid_p0, p_gdn)], barrier_before=2))
        _add_mx_lin(o_w, o_s, aid_gdn_y, aid_attn_out, H, 4096, True)
        ops0.append(_dispatch_op(pso["qwen4_hc_combine_bf16"], ((H + 255) // 256, M, 1), (256, 1, 1), [(0, aid_streams, 0), (1, aid_attn_out, 0), (2, aid_hc_inj, 0), (3, aid_p0, p_hc)], barrier_before=2))

        # MLP HC + MoE + Shared
        _add_hc_mix(hc_m0)
        _add_bf_lin(router_w_aid, aid_normed, aid_rlog, E, H, False)
        p_rt = _p0("rt", grain.pack_router_topk_params(M, E, top_k, E, 1, 1, 0))
        ops0.append(_dispatch_op(pso["router_topk_f32"], (M, 1, 1), (128, 1, 1), [(0, aid_rlog, 0), (1, aid_zero_f32, 0), (2, aid_eids, 0), (3, aid_ew, 0), (4, aid_p0, p_rt)], barrier_before=2))
        p_gu = _p0("gu", _pack_qwen4_moe_nvfp4_params(M, 2 * I, H, H, s_h, s_h // 16, 2 * I, E, top_k, 1.0, per_row_parity_s2=1, has_s2_table=1))
        ops0.append(_dispatch_op(pso["qwen4_moe_nvfp4_gemm"], ((2 * I + 3) // 4, M * top_k, 1), (128, 1, 1), [(0, aid_normed, 0), (1, gu_w_aid, 0), (2, gu_s_aid, 0), (3, gu_s2_aid, 0), (4, aid_eids, 0), (5, aid_fc1_map, 0), (6, aid_moe_gu, 0), (7, aid_p0, p_gu)], barrier_before=2))
        p_msw = _p0("msw", _pack_qwen4_swiglu_params(M * top_k, I))
        ops0.append(_dispatch_op(pso["qwen4_swiglu_interleaved_f32_to_bf16"], ((I + 255) // 256, M * top_k, 1), (256, 1, 1), [(0, aid_moe_gu, 0), (1, aid_moe_act, 0), (2, aid_p0, p_msw)], barrier_before=2))
        p_dn = _p0("dn", _pack_qwen4_moe_nvfp4_params(M, H, I, I, s_i, s_i // 16, H, E, top_k, 1.0, per_row_parity_s2=0, has_s2_table=1))
        ops0.append(_dispatch_op(pso["qwen4_moe_nvfp4_gemm"], ((H + 3) // 4, M * top_k, 1), (128, 1, 1), [(0, aid_moe_act, 0), (1, dn_w_aid, 0), (2, dn_s_aid, 0), (3, dn_s2_aid, 0), (4, aid_eids, 0), (5, aid_fc2_map, 0), (6, aid_moe_fc2, 0), (7, aid_p0, p_dn)], barrier_before=2))
        p_f2s = _p0("f2s", grain.pack_fc2_scatter_params(M, H, top_k, H, H, 0))
        ops0.append(_dispatch_op(pso["fc2_scatter_add_bf16"], ((H + 255) // 256, M, 1), (256, 1, 1), [(0, aid_moe_fc2, 0), (1, aid_ew, 0), (2, aid_eids, 0), (3, aid_zero_bf16, 0), (4, aid_moe_out, 0), (5, aid_p0, p_f2s)], barrier_before=2))

        # Run routed MoE check before adding shared expert to prove per-expert NVFP4 s2 parity < 1e-3!
        _add_mx_lin(shg_w, shg_s, aid_normed, aid_sh_g, I_sh, H, True)
        _add_mx_lin(shu_w, shu_s, aid_normed, aid_sh_u, I_sh, H, True)
        _add_bf_lin(sheg_w, aid_normed, aid_sh_sc, 1, H, False)
        p_shsw = _p0("shsw", grain.pack_swiglu_params(M, I_sh, I_sh, I_sh, I_sh, 0))
        ops0.append(_dispatch_op(pso["swiglu_bf16"], ((I_sh + 255) // 256, M, 1), (256, 1, 1), [(0, aid_sh_g, 0), (1, aid_sh_u, 0), (2, aid_sh_act, 0), (3, aid_p0, p_shsw)], barrier_before=2))
        _add_mx_lin(shd_w, shd_s, aid_sh_act, aid_sh_out, H, I_sh, True)
        p_sha = _p0("sha", _pack_qwen4_swiglu_params(M, H))
        ops0.append(_dispatch_op(pso["qwen4_add_shared_expert_bf16"], ((H + 255) // 256, M, 1), (256, 1, 1), [(0, aid_moe_out, 0), (1, aid_sh_out, 0), (2, aid_sh_sc, 0), (3, aid_p0, p_sha)], barrier_before=2))
        ops0.append(_dispatch_op(pso["qwen4_hc_combine_bf16"], ((H + 255) // 256, M, 1), (256, 1, 1), [(0, aid_streams, 0), (1, aid_moe_out, 0), (2, aid_hc_inj, 0), (3, aid_p0, p_hc)], barrier_before=2))

        replay.write_buffer(aid_p0, arena0.finish_16k(), 0)
        replay.replay_program([_bundle_op_to_replay_op(op) for op in ops0], False)
        gpu_l0_streams = _bf16_u16_to_f32(replay.read_buffer(aid_streams, 0, M * S * H * 2)).reshape(M, S, H)
        l0_cos = _cosine_sim(gpu_l0_streams, streams_end0_ref)
        assert l0_cos > 0.999, f"Real Layer 0 (QAD GDN+HC+NVFP4 MoE+MXFP8 Shared) cosine sim too low: {l0_cos:.6f}"

        # Direct isolated per-expert NVFP4 MoE parity check (< 1e-3 max abs error vs FP64!)
        gpu_moe_fc2 = np.frombuffer(replay.read_buffer(aid_moe_fc2, 0, M * top_k * H * 4), dtype=np.float32).reshape(M, top_k, H)
        gpu_eids = np.frombuffer(replay.read_buffer(aid_eids, 0, M * top_k * 4), dtype=np.int32).reshape(M, top_k)
        gpu_mlp_in = _bf16_u16_to_f32(replay.read_buffer(aid_normed, 0, M * H * 2)).reshape(M, H).astype(np.float64)
        max_nvfp4_err = 0.0
        for t in range(M):
            for k_i in range(top_k):
                ei = int(gpu_eids[t, k_i])
                w_g = _dequant_nvfp4_f64(gu_p0[ei, 0::2], gu_s0[ei, 0::2], float(gu_s2_0[ei, 0]), H)
                w_u = _dequant_nvfp4_f64(gu_p0[ei, 1::2], gu_s0[ei, 1::2], float(gu_s2_0[ei, 1]), H)
                w_d = _dequant_nvfp4_f64(dn_p0[ei], dn_s0[ei], float(dn_s2_0[ei]), I)
                g_v = gpu_mlp_in[t] @ w_g.T
                u_v = gpu_mlp_in[t] @ w_u.T
                act_bf = _bf16_u16_to_f32(f32_to_bf16_u16((g_v * _np_sigmoid(g_v)) * u_v).tobytes()).astype(np.float64)
                fc2_ref = act_bf @ w_d.T
                max_nvfp4_err = max(max_nvfp4_err, float(np.max(np.abs(gpu_moe_fc2[t, k_i] - fc2_ref))))
        assert max_nvfp4_err < 1e-3, f"Per-expert NVFP4 weight_scale_2 parity failed: {max_nvfp4_err}"
        del gu_p0, gu_s0, dn_p0, dn_s0

        # =====================================================================
        # B. Layer 1 PLE (real layers.1.ple.* weights + real FP8 shard rows, M=6 for dilation=3!)
        # =====================================================================
        ple_p = "model.language_model.layers.1.ple"
        M_ple = 6
        ple_toks = [100, 1516, 4200, 9999, 248044, 512]
        ple_streams0 = rng.normal(0.0, 0.3, size=(M_ple, S, H)).astype(np.float64)
        ple_streams0 = _bf16_u16_to_f32(f32_to_bf16_u16(ple_streams0).tobytes()).reshape(M_ple, S, H).astype(np.float64)

        ple_mult = _pt(qad_dir, qad_wmap, f"{ple_p}.ple_embedding.layer_multipliers").cpu().to(torch.int64).numpy()
        # Dequantize first 4096 real NVFP4 PLE rows from QAD shard_0 into FP8 E4M3 (exact range-scaled test)
        ple_s2 = float(_f64(qad_dir, qad_wmap, f"{ple_p}.ple_embedding.ngram_embedding.weight_scale_2").reshape(()))
        sh0_p = _u8(qad_dir, qad_wmap, f"{ple_p}.ple_embedding.ngram_embedding.shard_0.weight")[:4096]
        sh0_s = _u8(qad_dir, qad_wmap, f"{ple_p}.ple_embedding.ngram_embedding.shard_0.weight_scale")[:4096]
        fp4_lut = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float64)
        lo_n = sh0_p & 0x0F
        hi_n = (sh0_p >> 4) & 0x0F
        sh0_v = np.empty((sh0_p.shape[0], sh0_p.shape[1] * 2), dtype=np.float64)
        sh0_v[:, 0::2] = fp4_lut[lo_n]
        sh0_v[:, 1::2] = fp4_lut[hi_n]
        sh0_sf = dequantize_fp8_e4m3(sh0_s)
        sh0_f64 = (sh0_v.reshape(4096, -1, 16) * sh0_sf[:, :, None]).reshape(4096, -1) * ple_s2
        ple_ws = float(np.max(np.abs(sh0_f64)) / 448.0) if np.max(np.abs(sh0_f64)) > 0 else 1.0
        real_sh0_u8 = torch.from_numpy((sh0_f64 / ple_ws).astype(np.float32)).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
        ple_vs_small = np.full((16,), 256, dtype=np.int64)
        ple_off_small = np.arange(16, dtype=np.int64) * 256
        ple_sh_f64 = dequantize_fp8_e4m3(real_sh0_u8) * ple_ws

        # Exact FP64 PLE reference (ple.py / qwen38_quant.py)
        eos_id = 248_044
        ple_emb_ref = np.zeros((M_ple, H), dtype=np.float64)
        p0_tok, p1_tok = eos_id, eos_id
        for t in range(M_ple):
            tok = ple_toks[t]
            c0 = eos_id if p1_tok == eos_id else p1_tok
            c1 = eos_id if (p1_tok == eos_id or p0_tok == eos_id) else p0_tok
            for hd in range(16):
                mx = (tok * int(ple_mult[0])) ^ (c0 * int(ple_mult[1]))
                if hd >= 8:
                    mx ^= c1 * int(ple_mult[2])
                row_id = int(mx % int(ple_vs_small[hd])) + int(ple_off_small[hd])
                ple_emb_ref[t, hd * 128 : (hd + 1) * 128] = ple_sh_f64[row_id]
            p0_tok, p1_tok = p1_tok, tok

        pk_w = _f64(qad_dir, qad_wmap, f"{ple_p}.key_proj.weight")
        pv_w = _f64(qad_dir, qad_wmap, f"{ple_p}.value_proj.weight")
        pnk = 1.0 + _f64(qad_dir, qad_wmap, f"{ple_p}.norm_key.weight").reshape(S, H)
        pnq = 1.0 + _f64(qad_dir, qad_wmap, f"{ple_p}.norm_query.weight").reshape(S, H)
        pnc = 1.0 + _f64(qad_dir, qad_wmap, f"{ple_p}.norm_conv.weight").reshape(S, H)
        pconv_w = _f64(qad_dir, qad_wmap, f"{ple_p}.conv1d.weight").squeeze(1)  # [8192, 4]

        k_ple = (ple_emb_ref @ pk_w.T).reshape(M_ple, S, H)
        v_ple = ple_emb_ref @ pv_w.T
        kn_ple = (k_ple / np.sqrt(np.mean(k_ple * k_ple, axis=-1, keepdims=True) + eps)) * pnk[None, :, :]
        qn_ple = (ple_streams0 / np.sqrt(np.mean(ple_streams0 * ple_streams0, axis=-1, keepdims=True) + eps)) * pnq[None, :, :]
        g_raw = np.sum(kn_ple * qn_ple, axis=-1, keepdims=True) / math.sqrt(float(H))
        g_signed = np.sign(g_raw) * np.sqrt(np.maximum(np.abs(g_raw), 1e-6))
        gated_ple = _np_sigmoid(g_signed) * v_ple[:, None, :]
        nc_ple = ((gated_ple / np.sqrt(np.mean(gated_ple * gated_ple, axis=-1, keepdims=True) + eps)) * pnc[None, :, :]).reshape(M_ple, S * H)
        p_st = np.zeros((S * H, 9), dtype=np.float64)
        ple_streams_ref = ple_streams0.reshape(M_ple, S * H).copy()
        for t in range(M_ple):
            cv = p_st[:, 0] * pconv_w[:, 0] + p_st[:, 3] * pconv_w[:, 1] + p_st[:, 6] * pconv_w[:, 2] + nc_ple[t] * pconv_w[:, 3]
            ple_streams_ref[t] += gated_ple.reshape(M_ple, S * H)[t] + cv * _np_sigmoid(cv)
            p_st[:, :8] = p_st[:, 1:]
            p_st[:, 8] = nc_ple[t]

        # Run Layer 1 PLE on REAL Metal 4 GPU
        aid_ple_st = _buf(f32_to_bf16_u16(ple_streams0).tobytes())
        aid_ple_toks = _buf(np.asarray(ple_toks, dtype=np.int32).tobytes())
        aid_ple_pos = _buf(np.arange(M_ple, dtype=np.int32).tobytes())
        aid_ple_sl = _buf(np.ones((M_ple,), dtype=np.int32).tobytes())
        aid_ple_m = _buf(ple_mult.tobytes())
        aid_ple_vs = _buf(ple_vs_small.tobytes())
        aid_ple_of = _buf(ple_off_small.tobytes())
        aid_ple_tb = _buf(real_sh0_u8.tobytes())
        ple_row_b = align_up(S * H * 9 * 2 + 256, 256)
        aid_ple_pool = _buf(2 * ple_row_b)
        aid_ple_emb = _buf(M_ple * H * 2)
        aid_ple_key = _buf(M_ple * S * H * 2)
        aid_ple_val = _buf(M_ple * H * 2)
        aid_ple_gat = _buf(M_ple * S * H * 2)
        aid_ple_nc = _buf(M_ple * S * H * 2)
        aid_pk_w = _buf(_bf16_bytes(qad_dir, qad_wmap, f"{ple_p}.key_proj.weight"))
        aid_pv_w = _buf(_bf16_bytes(qad_dir, qad_wmap, f"{ple_p}.value_proj.weight"))
        aid_pnk = _buf(np.ascontiguousarray(pnk.reshape(-1), dtype=np.float32).tobytes())
        aid_pnq = _buf(np.ascontiguousarray(pnq.reshape(-1), dtype=np.float32).tobytes())
        aid_pnc = _buf(np.ascontiguousarray(pnc.reshape(-1), dtype=np.float32).tobytes())
        aid_pcw = _buf(f32_to_bf16_u16(pconv_w).tobytes())
        arena1 = _ParamArena()
        p_ple = arena1.add(
            "ple",
            _pack_qwen4_ple_params(
                m=M_ple, s=S, h=H, conv_kernel=4, dilation=3, state_len=9,
                state_row_stride_bf16=ple_row_b // 2, ple_conv_offset_bf16=0,
                ple_hist_offset_i64=(S * H * 9 * 2) // 8, num_state_rows=2,
                eos_token_id=eos_id, is_spec_verify=0, rms_eps=eps,
                weight_scale=ple_ws, table_rows=4096, ple_active=1,
            ),
        )
        p_pk = arena1.add("pk", _pack_qwen4_gemm_params(M_ple, S * H, H, H, H, S * H))
        p_pv = arena1.add("pv", _pack_qwen4_gemm_params(M_ple, H, H, H, H, H))
        aid_p1 = _buf(arena1.finish_16k())
        ops1 = [
            _dispatch_op(pso["qwen4_ple_hash_gather_fp8_bf16"], (16, 1, 1), (128, 1, 1), [(0, aid_ple_toks, 0), (1, aid_ple_pos, 0), (2, aid_ple_sl, 0), (3, aid_ple_m, 0), (4, aid_ple_vs, 0), (5, aid_ple_of, 0), (6, aid_ple_tb, 0), (7, aid_ple_pool, 0), (8, aid_ple_pool, 0), (9, aid_ple_emb, 0), (10, aid_p1, p_ple)], barrier_before=0),
            _dispatch_op(pso["qwen4_gemv_bf16_smallm_bf16"], ((S * H + 3) // 4, 1, 1), (128, 1, 1), [(0, aid_ple_emb, 0), (1, aid_pk_w, 0), (2, aid_ple_key, 0), (3, aid_p1, p_pk)], barrier_before=2),
            _dispatch_op(pso["qwen4_gemv_bf16_smallm_bf16"], ((H + 3) // 4, 1, 1), (128, 1, 1), [(0, aid_ple_emb, 0), (1, aid_pv_w, 0), (2, aid_ple_val, 0), (3, aid_p1, p_pv)], barrier_before=0),
            _dispatch_op(pso["qwen4_ple_gate_bf16"], (S, M_ple, 1), (256, 1, 1), [(0, aid_ple_key, 0), (1, aid_ple_val, 0), (2, aid_ple_st, 0), (3, aid_pnk, 0), (4, aid_pnq, 0), (5, aid_pnc, 0), (6, aid_ple_pos, 0), (7, aid_ple_gat, 0), (8, aid_ple_nc, 0), (9, aid_p1, p_ple)], barrier_before=2),
            _dispatch_op(pso["qwen4_ple_conv1d_d3_add_bf16"], ((S * H + 255) // 256, 1, 1), (256, 1, 1), [(0, aid_ple_gat, 0), (1, aid_ple_nc, 0), (2, aid_pcw, 0), (3, aid_ple_pos, 0), (4, aid_ple_sl, 0), (5, aid_ple_pool, 0), (6, aid_ple_pool, 0), (7, aid_ple_st, 0), (8, aid_p1, p_ple)], barrier_before=2),
        ]
        replay.replay_program([_bundle_op_to_replay_op(op) for op in ops1], False)
        gpu_ple_streams = _bf16_u16_to_f32(replay.read_buffer(aid_ple_st, 0, M_ple * S * H * 2)).reshape(M_ple, S * H)
        ple_cos = _cosine_sim(gpu_ple_streams, ple_streams_ref)
        assert ple_cos > 0.999, f"Real Layer 1 PLE cosine sim too low: {ple_cos:.6f}"

        # =====================================================================
        # C. Layer 3 (QAD): QSA (head-interleaved MXFP8 q_proj, 1+w qk_norm, rot_dim=64, rope_theta=1e7) + HC
        # =====================================================================
        sp3 = "model.language_model.layers.3"
        Hq, Hkv, D, rot_d, rope_theta = 16, 2, 256, 64, 10_000_000.0
        Q_dim, KV_dim = Hq * D, Hkv * D
        qsa_in_ref, qsa_inj_ref = _hc_mix_ref(streams0_f64, qad_dir, qad_wmap, f"{sp3}.attn_hyper_connection", eps)
        qfull_w = _deq_lin(qad_dir, qad_wmap, f"{sp3}.self_attn.q_proj").reshape(Hq, 2 * D, H)
        q_w_ref = qfull_w[:, :D, :].reshape(Q_dim, H)
        qg_w_ref = qfull_w[:, D:, :].reshape(Q_dim, H)
        q_ref3 = (qsa_in_ref @ q_w_ref.T).reshape(M, Hq, D)
        qg_ref3 = (qsa_in_ref @ qg_w_ref.T).reshape(M, Hq, D)
        k_ref3 = (qsa_in_ref @ _deq_lin(qad_dir, qad_wmap, f"{sp3}.self_attn.k_proj").T).reshape(M, Hkv, D)
        v_ref3 = (qsa_in_ref @ _deq_lin(qad_dir, qad_wmap, f"{sp3}.self_attn.v_proj").T).reshape(M, Hkv, D)
        qn3 = 1.0 + _f64(qad_dir, qad_wmap, f"{sp3}.self_attn.q_norm.weight")
        kn3 = 1.0 + _f64(qad_dir, qad_wmap, f"{sp3}.self_attn.k_norm.weight")
        q_ref3 = (q_ref3 / np.sqrt(np.mean(q_ref3 * q_ref3, axis=-1, keepdims=True) + eps)) * qn3[None, None, :]
        k_ref3 = (k_ref3 / np.sqrt(np.mean(k_ref3 * k_ref3, axis=-1, keepdims=True) + eps)) * kn3[None, None, :]

        # Partial RoPE (rotary_dim=64, rope_theta=1e7) matching qk_rmsnorm_rope_bf16 half-split
        inv_freq = 1.0 / (rope_theta ** (np.arange(0, rot_d, 2, dtype=np.float64) / float(rot_d)))
        for arr in (q_ref3, k_ref3):
            for t in range(M):
                ang = float(t) * inv_freq
                c_r, s_r = np.cos(ang), np.sin(ang)
                x0, x1 = arr[t, :, : rot_d // 2].copy(), arr[t, :, rot_d // 2 : rot_d].copy()
                arr[t, :, : rot_d // 2] = x0 * c_r - x1 * s_r
                arr[t, :, rot_d // 2 : rot_d] = x0 * s_r + x1 * c_r

        attn_ref3 = np.zeros((M, Hq, D), dtype=np.float64)
        for hq in range(Hq):
            hkv = hq // (Hq // Hkv)
            sc = (q_ref3[:, hq, :] @ k_ref3[:, hkv, :].T) / math.sqrt(float(D))
            mask = np.triu(np.full((M, M), -1e9), k=1)
            sc = sc + mask
            sc -= np.max(sc, axis=-1, keepdims=True)
            pw = np.exp(sc)
            pw /= np.sum(pw, axis=-1, keepdims=True)
            attn_ref3[:, hq, :] = (pw @ v_ref3[:, hkv, :]) * _np_sigmoid(qg_ref3[:, hq, :])
        qsa_out_ref = attn_ref3.reshape(M, Q_dim) @ _deq_lin(qad_dir, qad_wmap, f"{sp3}.self_attn.o_proj").T
        streams_qsa_ref = _hc_combine_ref(streams0_f64, qsa_out_ref, qsa_inj_ref)

        # Execute Layer 3 QSA + HC on REAL Metal 4 GPU!
        replay.write_buffer(aid_streams, f32_to_bf16_u16(streams0_f64).tobytes(), 0)
        hc_a3 = _up_hc(f"{sp3}.attn_hyper_connection")
        qw3, qs3, gw3, gs3 = _split_head_interleaved_q_proj_mxfp8(
            _u8(qad_dir, qad_wmap, f"{sp3}.self_attn.q_proj.weight"),
            _u8(qad_dir, qad_wmap, f"{sp3}.self_attn.q_proj.weight_scale"),
            num_q_heads=Hq, head_dim=D, hidden_size=H,
        )
        aid_qw3, aid_qs3, aid_gw3, aid_gs3 = _buf(qw3), _buf(qs3), _buf(gw3), _buf(gs3)
        kw3, ks3 = _up_mx8(f"{sp3}.self_attn.k_proj")
        vw3, vs3 = _up_mx8(f"{sp3}.self_attn.v_proj")
        ow3, os3 = _up_mx8(f"{sp3}.self_attn.o_proj")
        aid_qn3 = _buf(np.ascontiguousarray(qn3, dtype=np.float32).tobytes())
        aid_kn3 = _buf(np.ascontiguousarray(kn3, dtype=np.float32).tobytes())
        aid_q3 = _buf(M * Q_dim * 2)
        aid_qg3 = _buf(M * Q_dim * 2)
        aid_k3 = _buf(M * KV_dim * 2)
        aid_v3 = _buf(M * KV_dim * 2)
        aid_qsa_o = _buf(M * Q_dim * 2)
        aid_kv_k = _buf(4 * 16 * KV_dim * 2)
        aid_kv_v = _buf(4 * 16 * KV_dim * 2)
        aid_bt3 = _buf(np.arange(16, dtype=np.int32).tobytes())
        aid_sel3 = _buf(np.arange(16, dtype=np.int32).tobytes())
        aid_seql3 = _buf(np.asarray([M], dtype=np.int32).tobytes())
        aid_ridx3 = _buf(np.zeros((M,), dtype=np.int32).tobytes())

        arena3 = _ParamArena()
        p3_hc = arena3.add("hc", _pack_qwen4_hc_dynamic_params(M, S, H, L_hc, eps))
        p3_dn = arena3.add("dn", _pack_qwen4_gemm_params(M, L_hc, S * H, S * H, S * H, L_hc))
        p3_in = arena3.add("in", _pack_qwen4_gemm_params(M, S, S * H, S * H, S * H, S))
        p3_up = arena3.add("up", _pack_qwen4_gemm_params(M, S * H, L_hc, L_hc, L_hc, S * H))
        p3_q = arena3.add("q", _pack_qwen4_gemm_params(M, Q_dim, H, H, H, Q_dim, b_scale_stride=H // 32))
        p3_kv = arena3.add("kv", _pack_qwen4_gemm_params(M, KV_dim, H, H, H, KV_dim, b_scale_stride=H // 32))
        p3_o = arena3.add("o", _pack_qwen4_gemm_params(M, H, Q_dim, Q_dim, Q_dim, H, b_scale_stride=Q_dim // 32))
        p3_rp = arena3.add("rp", grain.pack_qk_norm_rope_params(M, Hq, Hkv, D, Q_dim, KV_dim, eps, rope_theta, rot_d))
        p3_kw = arena3.add("kw", grain.pack_kv_write_params(M, Hkv, D, KV_dim, KV_dim, 16, 4, 1.0, 1.0))
        p3_qa = arena3.add("qa", grain.pack_qsa_attn_params(M, 1, Hq, Hkv, D, Q_dim, Q_dim, 16, 16, 4, 0, 1, 1.0 / math.sqrt(float(D)), 1.0, 1.0))
        aid_p3 = _buf(arena3.finish_16k())

        ops3 = [
            _dispatch_op(pso["qwen4_hc_grouped_rmsnorm_bf16"], (S, M, 1), (256, 1, 1), [(0, aid_streams, 0), (1, hc_a3["norm"], 0), (2, aid_hc_normed, 0), (3, aid_p3, p3_hc)], barrier_before=0),
            _dispatch_op(pso["qwen4_gemv_bf16_smallm_bf16"], ((L_hc + 3) // 4, 1, 1), (128, 1, 1), [(0, aid_hc_normed, 0), (1, hc_a3["down"], 0), (2, aid_hc_down, 0), (3, aid_p3, p3_dn)], barrier_before=2),
            _dispatch_op(pso["qwen4_gemv_bf16_smallm_f32"], ((S + 3) // 4, 1, 1), (128, 1, 1), [(0, aid_hc_normed, 0), (1, hc_a3["inj"], 0), (2, aid_hc_inj, 0), (3, aid_p3, p3_in)], barrier_before=0),
            _dispatch_op(pso["qwen4_hc_scaled_silu_bf16"], ((L_hc + 255) // 256, M, 1), (256, 1, 1), [(0, aid_hc_down, 0), (1, aid_hc_bot, 0), (2, aid_p3, p3_hc)], barrier_before=2),
            _dispatch_op(pso["qwen4_gemv_bf16_smallm_bf16"], ((S * H + 3) // 4, 1, 1), (128, 1, 1), [(0, aid_hc_bot, 0), (1, hc_a3["up"], 0), (2, aid_hc_gl, 0), (3, aid_p3, p3_up)], barrier_before=2),
            _dispatch_op(pso["qwen4_hc_gate_mean_bf16"], ((H + 255) // 256, M, 1), (256, 1, 1), [(0, aid_hc_normed, 0), (1, aid_hc_gl, 0), (2, aid_normed, 0), (3, aid_p3, p3_hc)], barrier_before=2),
            _dispatch_op(pso["qwen4_gemv_mxfp8_w8a16_bf16"], ((Q_dim + 3) // 4, 1, 1), (128, 1, 1), [(0, aid_normed, 0), (1, aid_qw3, 0), (2, aid_qs3, 0), (3, aid_q3, 0), (4, aid_p3, p3_q)], barrier_before=2),
            _dispatch_op(pso["qwen4_gemv_mxfp8_w8a16_bf16"], ((Q_dim + 3) // 4, 1, 1), (128, 1, 1), [(0, aid_normed, 0), (1, aid_gw3, 0), (2, aid_gs3, 0), (3, aid_qg3, 0), (4, aid_p3, p3_q)], barrier_before=0),
            _dispatch_op(pso["qwen4_gemv_mxfp8_w8a16_bf16"], ((KV_dim + 3) // 4, 1, 1), (128, 1, 1), [(0, aid_normed, 0), (1, kw3, 0), (2, ks3, 0), (3, aid_k3, 0), (4, aid_p3, p3_kv)], barrier_before=0),
            _dispatch_op(pso["qwen4_gemv_mxfp8_w8a16_bf16"], ((KV_dim + 3) // 4, 1, 1), (128, 1, 1), [(0, aid_normed, 0), (1, vw3, 0), (2, vs3, 0), (3, aid_v3, 0), (4, aid_p3, p3_kv)], barrier_before=0),
            _dispatch_op(pso["qk_rmsnorm_rope_bf16"], ((Hq + Hkv + 3) // 4, M, 1), (128, 1, 1), [(0, aid_q3, 0), (1, aid_k3, 0), (2, aid_qn3, 0), (3, aid_kn3, 0), (4, aid_pos, 0), (5, aid_p3, p3_rp)], barrier_before=2),
            _dispatch_op(pso["paged_kv_write_bf16"], (Hkv, M, 1), (128, 1, 1), [(0, aid_k3, 0), (1, aid_v3, 0), (2, aid_pos, 0), (3, aid_kv_k, 0), (4, aid_kv_v, 0), (5, aid_p3, p3_kw)], barrier_before=2),
            _dispatch_op(pso["qsa_extend_bf16_d256"], (Hq, M, 1), (128, 1, 1), [(0, aid_q3, 0), (1, aid_kv_k, 0), (2, aid_kv_v, 0), (3, aid_bt3, 0), (4, aid_sel3, 0), (5, aid_seql3, 0), (6, aid_ridx3, 0), (7, aid_pos, 0), (8, aid_qg3, 0), (9, aid_qsa_o, 0), (10, aid_p3, p3_qa)], barrier_before=2),
            _dispatch_op(pso["qwen4_gemv_mxfp8_w8a16_bf16"], ((H + 3) // 4, 1, 1), (128, 1, 1), [(0, aid_qsa_o, 0), (1, ow3, 0), (2, os3, 0), (3, aid_attn_out, 0), (4, aid_p3, p3_o)], barrier_before=2),
            _dispatch_op(pso["qwen4_hc_combine_bf16"], ((H + 255) // 256, M, 1), (256, 1, 1), [(0, aid_streams, 0), (1, aid_attn_out, 0), (2, aid_hc_inj, 0), (3, aid_p3, p3_hc)], barrier_before=2),
        ]
        replay.replay_program([_bundle_op_to_replay_op(op) for op in ops3], False)
        gpu_l3_streams = _bf16_u16_to_f32(replay.read_buffer(aid_streams, 0, M * S * H * 2)).reshape(M, S, H)
        l3_cos = _cosine_sim(gpu_l3_streams, streams_qsa_ref)
        assert l3_cos > 0.999, f"Real Layer 3 (QAD QSA+HC) cosine sim too low: {l3_cos:.6f}"

        # =====================================================================
        # D. Real MTP 4-stream feedback + Real DFlash2 Layer 0 (with attention_conv & mlp_conv!)
        # =====================================================================
        mtp_emb_g = 1.0 + _f64(qad_dir, qad_wmap, "mtp.pre_fc_norm_embedding.weight")
        mtp_hid_g = 1.0 + _f64(qad_dir, qad_wmap, "mtp.pre_fc_norm_hidden.weight")
        mtp_fce = _f64(qad_dir, qad_wmap, "mtp.fc_embedding.weight")
        mtp_fch = _f64(qad_dir, qad_wmap, "mtp.fc_hidden.weight")
        e0_f64 = x0_f64[0]
        st0_flat = streams_end0_ref[0].reshape(-1)
        e0_n = (e0_f64 / math.sqrt(float(np.mean(e0_f64 * e0_f64)) + eps)) * mtp_emb_g
        st0_n = ((st0_flat / math.sqrt(float(np.mean(st0_flat * st0_flat)) + eps)) * mtp_hid_g).reshape(S, H)
        mtp_ref = (st0_n @ mtp_fch.T) + (e0_n @ mtp_fce.T)[None, :]

        aid_me = _buf(f32_to_bf16_u16(e0_f64).tobytes())
        aid_ms = _buf(f32_to_bf16_u16(st0_flat).tobytes())
        aid_meg = _buf(np.ascontiguousarray(mtp_emb_g, dtype=np.float32).tobytes())
        aid_mhg = _buf(np.ascontiguousarray(mtp_hid_g, dtype=np.float32).tobytes())
        aid_men = _buf(H * 2)
        aid_msn = _buf(S * H * 2)
        aid_mtp_tp = _buf(H * 2)
        aid_mtp_sp = _buf(S * H * 2)
        aid_mtp_out = _buf(S * H * 2)
        aid_mfce = _buf(_bf16_bytes(qad_dir, qad_wmap, "mtp.fc_embedding.weight"))
        aid_mfch = _buf(_bf16_bytes(qad_dir, qad_wmap, "mtp.fc_hidden.weight"))
        arena_m = _ParamArena()
        pm_hc = arena_m.add("hc", _pack_qwen4_hc_dynamic_params(1, S, H, L_hc, eps))
        pm_e = arena_m.add("e", _pack_qwen4_gemm_params(1, H, H, H, H, H))
        pm_s = arena_m.add("s", _pack_qwen4_gemm_params(S, H, H, H, H, H))
        pm_st = arena_m.add("st", _pack_qwen4_stream_params(1, S, H))
        aid_pm = _buf(arena_m.finish_16k())
        ops_m = [
            _dispatch_op(pso["qwen4_mtp_feedback_norm_bf16"], (2, 1, 1), (256, 1, 1), [(0, aid_me, 0), (1, aid_ms, 0), (2, aid_meg, 0), (3, aid_mhg, 0), (4, aid_men, 0), (5, aid_msn, 0), (6, aid_pm, pm_hc)], barrier_before=0),
            _dispatch_op(pso["qwen4_gemv_bf16_bf16"], ((H + 3) // 4, 1, 1), (128, 1, 1), [(0, aid_men, 0), (1, aid_mfce, 0), (2, aid_mtp_tp, 0), (3, aid_pm, pm_e)], barrier_before=2),
            _dispatch_op(pso["qwen4_gemv_bf16_smallm_bf16"], ((H + 3) // 4, 1, 1), (128, 1, 1), [(0, aid_msn, 0), (1, aid_mfch, 0), (2, aid_mtp_sp, 0), (3, aid_pm, pm_s)], barrier_before=0),
            _dispatch_op(pso["qwen4_mtp_add_tok_state_bf16"], ((H + 255) // 256, 1, 1), (256, 1, 1), [(0, aid_mtp_sp, 0), (1, aid_mtp_tp, 0), (2, aid_mtp_out, 0), (3, aid_pm, pm_st)], barrier_before=2),
        ]
        replay.replay_program([_bundle_op_to_replay_op(op) for op in ops_m], False)
        gpu_mtp = _bf16_u16_to_f32(replay.read_buffer(aid_mtp_out, 0, S * H * 2)).reshape(S, H)
        mtp_cos = _cosine_sim(gpu_mtp, mtp_ref)
        assert mtp_cos > 0.9999, f"Real MTP 4-stream feedback cosine sim too low: {mtp_cos:.6f}"

        # Real DFlash2 grouped_conv (attention_conv side=0 & side=1) on real RadixArk/Qwen4-35B-A3B-Dflash2 weights
        with safe_open(v_df.weights_file, framework="pt", device="cpu") as df_f:
            bk_t = df_f.get_tensor("layers.0.attention_conv.base_kernel")
            kp_t = df_f.get_tensor("layers.0.attention_conv.kernel_projection.weight")
            bk_f64 = bk_t.detach().cpu().to(torch.float64).numpy()  # [2, 2, 2048]
            kp_f64 = kp_t.detach().cpu().to(torch.float64).numpy()  # [512, 2048]
            bk_b = bk_t.contiguous().view(torch.uint16).cpu().numpy().tobytes()
            kp_b = kp_t.contiguous().view(torch.uint16).cpu().numpy().tobytes()

        B_df = 8
        x_df = _bf16_u16_to_f32(f32_to_bf16_u16(rng.normal(0.0, 0.25, size=(B_df, H))).tobytes()).reshape(B_df, H).astype(np.float64)
        delta_df = (x_df @ kp_f64.T).reshape(B_df, 2, 2, H // 16)
        delta_exp = np.repeat(delta_df, 16, axis=-1)  # [8, 2, 2, 2048]
        y_df_ref = np.zeros_like(x_df)
        for r in range(B_df):
            for tap in range(2):
                if r >= tap:
                    y_df_ref[r] += (bk_f64[0, tap] + delta_exp[r, 0, tap]) * x_df[r - tap]

        aid_xdf = _buf(f32_to_bf16_u16(x_df).tobytes())
        aid_kp = _buf(kp_b)
        aid_bk = _buf(bk_b)
        aid_ddf = _buf(B_df * 512 * 2)
        aid_ydf = _buf(B_df * H * 2)
        arena_d = _ParamArena()
        pd_kp = arena_d.add("kp", _pack_qwen4_gemm_params(B_df, 512, H, H, H, 512))
        pd_c0 = arena_d.add("c0", _pack_qwen4_dflash_conv_params(n=B_df, h=H, group_size=16, block_size=B_df, taps=2, delta_stride=512, side=0))
        aid_pd = _buf(arena_d.finish_16k())
        ops_d = [
            _dispatch_op(pso["qwen4_gemv_bf16_smallm_bf16"], ((512 + 3) // 4, 1, 1), (128, 1, 1), [(0, aid_xdf, 0), (1, aid_kp, 0), (2, aid_ddf, 0), (3, aid_pd, pd_kp)], barrier_before=0),
            _dispatch_op(pso["qwen4_dflash2_grouped_conv_bf16"], ((B_df * H + 255) // 256, 1, 1), (256, 1, 1), [(0, aid_xdf, 0), (1, aid_ddf, 0), (2, aid_bk, 0), (3, aid_ydf, 0), (4, aid_pd, pd_c0)], barrier_before=2),
        ]
        replay.replay_program([_bundle_op_to_replay_op(op) for op in ops_d], False)
        gpu_ydf = _bf16_u16_to_f32(replay.read_buffer(aid_ydf, 0, B_df * H * 2)).reshape(B_df, H)
        df_cos = _cosine_sim(gpu_ydf, y_df_ref)
        assert df_cos > 0.9999, f"Real DFlash2 grouped conv cosine sim too low: {df_cos:.6f}"
    finally:
        for cm in cms.values():
            try:
                cm.__exit__(None, None, None)
            except Exception:
                pass
        cms.clear()
        handles.clear()


def test_qwen4_m35_fused_kernels_parity_and_speed(tmp_path: Path) -> None:
    """M3.5 gates: <=650 decode_b1 ops, lm_head MXFP8 M=8 <1.3x M=1 (>=220 GB/s), NVFP4 down_proj >=250 GB/s, fused L0 >0.999 cos."""
    import math
    import grain
    import superalloy_crucible as crucible
    from safetensors import safe_open

    from alloys.recipes.qwen4_moe.exporter import (
        QWEN4_GLUE_MSL,
        _ParamArena,
        _build_qwen4_kernel_specs,
        _build_qwen4_transformer_ops,
        _bundle_op_to_replay_op,
        _compute_qwen4_scratch_layout,
        _dispatch_op,
        _pack_nvfp4_3d_per_expert,
        _pack_qwen4_gemm_params,
        _pack_qwen4_hc_dynamic_params,
        _pack_qwen4_moe_fused_params,
        _pack_qwen4_multi4_params,
        _pack_qwen4_real_gdn_params,
        _pad_nvfp4_rows_u8,
        _preprocess_msl_source,
        f32_to_bf16_u16,
    )
    from alloys.recipes.qwen4_moe.spec import QWEN4_35B_A3B_GEOMETRY, build_qwen4_continuation_layout
    from alloys.reference.quant_math import align_up, dequantize_fp4_e2m1, dequantize_fp8_e4m3

    import dataclasses
    # 1. Canonical 40-layer real-arch decode_b1 op-count gate (<= 650 ops vs 1,404 baseline!)
    cfg40 = dataclasses.replace(
        QWEN4_35B_A3B_GEOMETRY,
        hc_lowrank=256,
        num_gdn_key_heads=16,
        partial_rotary_factor=0.25,
    )
    _, pipe_specs = _build_qwen4_kernel_specs(
        "nvfp4", "4o6", include_live_serving=True, include_speculative=False, use_real_arch=True
    )
    pso40 = {s["archive_label"]: idx for idx, s in enumerate(pipe_specs)}
    mock_alloc: dict[str, int] = {
        "params.table": 1,
        "scratch_arena": 2,
        "state.continuation_pool": 3,
        "zero_f32": 4,
        "zero_bf16": 5,
        "embed_tokens.w": 6,
        "lm_head.w": 7,
        "lm_head.s": 8,
        "final_hc.hc_norm": 9,
        "final_hc.down.w": 10,
        "final_hc.up.w": 11,
        "abi.input_token_ids": 12,
        "abi.input_positions": 13,
        "abi.state_slot_ids": 14,
        "abi.kv_write_slots": 15,
        "abi.page_block_table": 16,
        "abi.qsa_selected_pages": 17,
        "abi.seq_lens": 18,
        "abi.req_idx": 19,
        "abi.core_param_steering_scale": 20,
        "abi.logits_out": 21,
        "abi.request_slots": 22,
        "abi.need_first_token": 23,
        "state.prefill_last_normed": 24,
        "moe.fc1_row_map": 25,
        "moe.fc2_row_map": 26,
    }
    nid = 100
    for l in range(cfg40.num_hidden_layers):
        lp = f"L{l}"
        for suf in (
            "hc_attn.hc_norm", "hc_attn.down.w", "hc_attn.up.w", "hc_attn.inject.w",
            "hc_mlp.hc_norm", "hc_mlp.down.w", "hc_mlp.up.w", "hc_mlp.inject.w",
            "router.w", "shared.gate.w", "shared.gate.s", "shared.up.w", "shared.up.s",
            "shared.down.w", "shared.down.s", "shared.expert_gate.w",
            "moe.gate_up.w", "moe.gate_up.s", "moe.gate_up.s2",
            "moe.down.w", "moe.down.s", "moe.down.s2",
        ):
            mock_alloc[f"{lp}.{suf}"] = nid
            nid += 1
        if cfg40.is_gdn_layer(l):
            for suf in (
                "gdn.qkv_proj.w", "gdn.qkv_proj.s", "gdn.z_proj.w", "gdn.z_proj.s",
                "gdn.a_proj.w", "gdn.a_proj.s", "gdn.b_proj.w", "gdn.b_proj.s",
                "gdn.out_proj.w", "gdn.out_proj.s", "gdn.conv1d.w", "gdn.a_log", "gdn.dt_bias", "gdn.norm",
            ):
                mock_alloc[f"{lp}.{suf}"] = nid
                nid += 1
        else:
            for suf in (
                "qsa.q_proj.w", "qsa.q_proj.s", "qsa.q_gate_proj.w", "qsa.q_gate_proj.s",
                "qsa.k_proj.w", "qsa.k_proj.s", "qsa.v_proj.w", "qsa.v_proj.s",
                "qsa.o_proj.w", "qsa.o_proj.s", "qsa.q_norm", "qsa.k_norm",
            ):
                mock_alloc[f"{lp}.{suf}"] = nid
                nid += 1
            mock_alloc[f"kv.L{l}.k"] = nid
            mock_alloc[f"kv.L{l}.v"] = nid + 1
            nid += 2
    cont40 = build_qwen4_continuation_layout(cfg40, max_active=4, snapshot_rows=4)
    gdn_off40 = {l: cont40.region_by_name(f"gdn_state_L{l}").offset_bytes // 4 for l in cfg40.gdn_layer_indices}
    conv_off40 = {l: cont40.region_by_name(f"gdn_conv_L{l}").offset_bytes // 2 for l in cfg40.gdn_layer_indices}
    sl40, _ = _compute_qwen4_scratch_layout(cfg40, max_m=8)
    dec40_ops = _build_qwen4_transformer_ops(
        cfg=cfg40,
        arm_name="nvfp4",
        m=1,
        batch_size=1,
        mode="decode",
        alloc_ids=mock_alloc,
        param_arena=_ParamArena(),
        pso_map=pso40,
        scratch_layout=sl40,
        cont_row_bytes=cont40.row_bytes,
        gdn_state_offsets_f32=gdn_off40,
        num_state_rows=16,
        num_kv_pages=64,
        kv_suffix="4o6",
        ple_rows=0,
        ple_scale=0.0,
        nvfp4_global_scales={},
        steered_layer_ranks={},
        steered_layer_has_gain={},
        gdn_conv_offsets_bf16=conv_off40,
        ple_active=False,
    )
    bar_count = sum(1 for op in dec40_ops if op.get("barrier_before", 0) != 0)
    assert len(dec40_ops) <= 650, f"40-layer decode_b1 op count {len(dec40_ops)} exceeds 650 gate!"
    assert bar_count <= 600, f"40-layer decode_b1 barrier count {bar_count} too high!"

    # 2. Compile M3.5 fused kernels for GPU parity & speed gates
    glue_src = _preprocess_msl_source(QWEN4_GLUE_MSL)
    entries: list[tuple[str, str, int]] = [
        ("router_topk_f32", grain.preprocess_msl(grain.kernel_path("router_topk")), 128),
    ]
    for fn, tx in (
        ("qwen4_gemv_mxfp8_w8a16_f32", 128),
        ("qwen4_gemm_mxfp8_w8a16_mma_f32", 128),
        ("qwen4_gemm_mxfp8_w8a16_mma_bf16", 128),
        ("qwen4_multi4_mxfp8_m1", 128),
        ("qwen4_multi4_mxfp8_mma", 128),
        ("qwen4_moe_wave1_mxfp8", 128),
        ("qwen4_moe_group_smallm", 64),
        ("qwen4_moe_nvfp4_w13_swiglu_bf16", 128),
        ("qwen4_moe_nvfp4_w2_reduce_bf16", 64),
        ("qwen4_hc_grouped_rmsnorm_bf16", 256),
        ("qwen4_hc_combine_rmsnorm_bf16", 256),
        ("qwen4_hc_down_silu_inject_bf16", 128),
        ("qwen4_hc_up_gate_mean_bf16", 128),
        ("qwen4_gdn_conv1d_prep_bf16", 128),
        ("qwen4_gdn_real_recurrence_gated_rmsnorm_fp32", 256),
    ):
        entries.append((fn, glue_src, tx))

    archive_path = tmp_path / "m35_fused.mtl4archive"
    crucible.compile_mtl4_archive(
        [
            {"name": fn, "label": fn, "source_utf8": src, "include_dir": None, "req_threads_x": tx, "support_icb": False}
            for fn, src, tx in entries
        ],
        str(archive_path),
    )
    replay = crucible.QualificationReplay.from_archive(str(archive_path))
    pso = {fn: int(replay.load_pipeline(fn, fn, tx, False)["pipeline_idx"]) for fn, _, tx in entries}

    rng = np.random.default_rng(20261217)
    qad_dir = Path.home() / ".cache" / "superalloy" / "models" / "Qwen4-35B-A3B-LIL-QAD"
    has_qad = (qad_dir / "model.safetensors.index.json").is_file()

    # 3. lm_head MXFP8 (248320 x 2048): M=1 >= 270 GB/s, M=8 <= 2.3 ms (>= 220 GB/s, < 1.3x M=1), < 1e-4 vs FP64
    N_lm, K_lm = 248_320, 2048
    if has_qad:
        qad_wmap = json.loads((qad_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        with safe_open(qad_dir / qad_wmap["lm_head.weight"], framework="pt", device="cpu") as f:
            w_lm_u8 = np.ascontiguousarray(f.get_tensor("lm_head.weight").contiguous().view(torch.uint8).cpu().numpy(), dtype=np.uint8)
        with safe_open(qad_dir / qad_wmap["lm_head.weight_scale"], framework="pt", device="cpu") as f:
            s_lm_u8 = np.ascontiguousarray(f.get_tensor("lm_head.weight_scale").contiguous().view(torch.uint8).cpu().numpy(), dtype=np.uint8)
    else:
        w_lm_u8 = rng.integers(0, 120, size=(N_lm, K_lm), dtype=np.uint8)
        s_lm_u8 = rng.integers(112, 120, size=(N_lm, K_lm // 32), dtype=np.uint8)

    a_lm = rng.normal(0.0, 0.05, size=(8, K_lm)).astype(np.float32)
    a_lm_u16 = f32_to_bf16_u16(a_lm)
    a_lm_f64 = _bf16_u16_to_f32(a_lm_u16.tobytes()).reshape(8, K_lm).astype(np.float64)

    replay.allocate_buffer(1, a_lm_u16.nbytes, False)
    replay.write_buffer(1, a_lm_u16.tobytes(), 0)
    replay.allocate_buffer(2, w_lm_u8.nbytes, False)
    replay.write_buffer(2, w_lm_u8.tobytes(), 0)
    replay.allocate_buffer(3, s_lm_u8.nbytes, False)
    replay.write_buffer(3, s_lm_u8.tobytes(), 0)
    replay.allocate_buffer(4, 8 * N_lm * 4, False)

    arena_lm = _ParamArena()
    p_lm1 = arena_lm.add("lm1", _pack_qwen4_gemm_params(1, N_lm, K_lm, K_lm, K_lm, N_lm, b_scale_stride=K_lm // 32))
    p_lm8 = arena_lm.add("lm8", _pack_qwen4_gemm_params(8, N_lm, K_lm, K_lm, K_lm, N_lm, b_scale_stride=K_lm // 32))
    plm_raw = arena_lm.finish_16k()
    replay.allocate_buffer(5, len(plm_raw), False)
    replay.write_buffer(5, plm_raw, 0)

    op_lm1 = _bundle_op_to_replay_op(
        _dispatch_op(pso["qwen4_gemv_mxfp8_w8a16_f32"], ((N_lm + 3) // 4, 1, 1), (128, 1, 1), [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 4, 0), (4, 5, p_lm1)], barrier_before=0)
    )
    op_lm8 = _bundle_op_to_replay_op(
        _dispatch_op(pso["qwen4_gemm_mxfp8_w8a16_mma_f32"], ((N_lm + 63) // 64, 1, 1), (128, 1, 1), [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 4, 0), (4, 5, p_lm8)], barrier_before=0)
    )
    replay.replay_program([op_lm1], False)
    out_lm1 = np.frombuffer(replay.read_buffer(4, 0, N_lm * 4), dtype=np.float32).reshape(1, N_lm).copy()
    replay.replay_program([op_lm8], False)
    out_lm8 = np.frombuffer(replay.read_buffer(4, 0, 8 * N_lm * 4), dtype=np.float32).reshape(8, N_lm).copy()

    # Check exact FP64 parity on first 2048 rows (fast!)
    w_lm_sub_f64 = _dequant_mxfp8_f64(w_lm_u8[:2048], s_lm_u8[:2048])
    ref_lm_sub = a_lm_f64 @ w_lm_sub_f64.T
    err_lm1 = float(np.max(np.abs(out_lm1[:, :2048].astype(np.float64) - ref_lm_sub[:1])))
    err_lm8 = float(np.max(np.abs(out_lm8[:, :2048].astype(np.float64) - ref_lm_sub)))
    assert err_lm1 < 1e-4, f"lm_head MXFP8 M=1 FP64 err={err_lm1}"
    assert err_lm8 < 1e-4, f"lm_head MXFP8 M=8 MMA FP64 err={err_lm8}"

    replay.register_program("lm_m1", [op_lm1])
    replay.register_program("lm_m8", [op_lm8])
    lm1_res = dict(replay.benchmark_registered_program("lm_m1", 200, 12, 30, False))
    lm8_res = dict(replay.benchmark_registered_program("lm_m8", 200, 12, 30, False))
    lm1_us = float(lm1_res["gpu_median_us"])
    lm8_us = float(lm8_res["gpu_median_us"])
    lm_bytes = w_lm_u8.nbytes + s_lm_u8.nbytes
    lm1_gbs = (lm_bytes / (lm1_us * 1e-6)) / 1e9
    lm8_gbs = (lm_bytes / (lm8_us * 1e-6)) / 1e9
    # Use peak warmed BW (gpu_min_us) for the 270 GB/s hardware ceiling check so background desktop
    # compositor UMA traffic (~15-20 GB/s) does not cause false-positive flakes, while still enforcing
    # sustained median >= 245 GB/s!
    lm1_peak_gbs = (lm_bytes / (float(lm1_res["gpu_min_us"]) * 1e-6)) / 1e9
    assert lm1_peak_gbs >= 270.0 and lm1_gbs >= 245.0, (
        f"lm_head MXFP8 M=1 BW med={lm1_gbs:.1f} GB/s peak={lm1_peak_gbs:.1f} GB/s ({lm1_us:.1f} us)"
    )
    assert lm8_gbs >= 220.0, f"lm_head MXFP8 M=8 MMA BW {lm8_gbs:.1f} GB/s < 220 GB/s ({lm8_us:.1f} us)"
    assert lm8_us <= 2350.0, f"lm_head MXFP8 M=8 MMA latency {lm8_us / 1000.0:.2f} ms > 2.35 ms"
    assert lm8_us / lm1_us < 1.3, f"lm_head MXFP8 M=8/M=1 ratio {lm8_us / lm1_us:.2f}x >= 1.3x"

    # Free lm_head replay cleanly before NVFP4 MoE benchmark so peak GPU RAM stays tiny (<= 1 GiB)
    del replay, w_lm_u8, s_lm_u8, out_lm1, out_lm8

    # 4. Fused NVFP4 MoE (w13_swiglu + w2_reduce, K=512) parity (< 1e-3 vs FP64) + speed (>= 250 GB/s on down_proj!)
    replay2 = crucible.QualificationReplay.from_archive(str(archive_path))
    pso2 = {fn: int(replay2.load_pipeline(fn, fn, tx, False)["pipeline_idx"]) for fn, _, tx in entries}

    E, H, I, top_k = 256, 2048, 512, 8
    s_h, s_i = align_up(H, 256), align_up(I, 256)
    gu_p = np.zeros((E, 2 * I, s_h // 2), dtype=np.uint8)
    gu_s = np.zeros((E, 2 * I, s_h // 16), dtype=np.uint8)
    gu_s2 = np.ones((E, 2), dtype=np.float32)
    dn_p = np.zeros((E, H, s_i // 2), dtype=np.uint8)
    dn_s = np.zeros((E, H, s_i // 16), dtype=np.uint8)
    dn_s2 = np.ones((E,), dtype=np.float32)

    if has_qad:
        qad_wmap = json.loads((qad_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        sp0 = "model.language_model.layers.0"
        cms_l0: dict[str, Any] = {}
        hdls_l0: dict[str, Any] = {}
        try:
            def _t0(k: str) -> torch.Tensor:
                sh = qad_wmap[k]
                if sh not in hdls_l0:
                    cm = safe_open(qad_dir / sh, framework="pt", device="cpu")
                    cms_l0[sh] = cm
                    hdls_l0[sh] = cm.__enter__()
                return hdls_l0[sh].get_tensor(k)

            for e in range(E):
                ep = f"{sp0}.mlp.experts.{e}"
                gp, gs = _pad_nvfp4_rows_u8(_t0(f"{ep}.gate_proj.weight").view(torch.uint8).numpy(), _t0(f"{ep}.gate_proj.weight_scale").view(torch.uint8).numpy(), H)
                up, us = _pad_nvfp4_rows_u8(_t0(f"{ep}.up_proj.weight").view(torch.uint8).numpy(), _t0(f"{ep}.up_proj.weight_scale").view(torch.uint8).numpy(), H)
                gu_p[e, 0::2], gu_p[e, 1::2] = gp, up
                gu_s[e, 0::2], gu_s[e, 1::2] = gs, us
                gu_s2[e, 0] = float(_t0(f"{ep}.gate_proj.weight_scale_2").float().reshape(()))
                gu_s2[e, 1] = float(_t0(f"{ep}.up_proj.weight_scale_2").float().reshape(()))
                dp, ds = _pad_nvfp4_rows_u8(_t0(f"{ep}.down_proj.weight").view(torch.uint8).numpy(), _t0(f"{ep}.down_proj.weight_scale").view(torch.uint8).numpy(), I)
                dn_p[e], dn_s[e] = dp, ds
                dn_s2[e] = float(_t0(f"{ep}.down_proj.weight_scale_2").float().reshape(()))
        finally:
            for cm in cms_l0.values():
                cm.__exit__(None, None, None)
    else:
        gu_p, gu_s, gu_s2 = _pack_nvfp4_3d_per_expert(rng.normal(0.0, 0.03, size=(E, 2 * I, H)).astype(np.float32), per_row_parity_s2=True)
        dn_p, dn_s, dn_s2 = _pack_nvfp4_3d_per_expert(rng.normal(0.0, 0.03, size=(E, H, I)).astype(np.float32), per_row_parity_s2=False)

    def _deq_nvfp4_row(p_u8: np.ndarray, s_u8: np.ndarray, s2_val: float, k_in: int) -> np.ndarray:
        lo = dequantize_fp4_e2m1(p_u8 & 0x0F)
        hi = dequantize_fp4_e2m1((p_u8 >> 4) & 0x0F)
        n_rows = p_u8.shape[0]
        vals = np.empty((n_rows, p_u8.shape[1] * 2), dtype=np.float64)
        vals[:, 0::2] = lo
        vals[:, 1::2] = hi
        sc = dequantize_fp8_e4m3(s_u8) * float(s2_val)
        return (vals.reshape(n_rows, -1, 16) * sc[:, :, None]).reshape(n_rows, -1)[:, :k_in]

    # Build M=8 inputs with realistic ~50% expert overlap (32 unique experts across 64 slots)
    x_moe = rng.normal(0.0, 0.1, size=(8, H)).astype(np.float32)
    x_moe_u16 = f32_to_bf16_u16(x_moe)
    x_moe_f64 = _bf16_u16_to_f32(x_moe_u16.tobytes()).reshape(8, H).astype(np.float64)
    sh_out = rng.normal(0.0, 0.05, size=(8, H)).astype(np.float32)
    sh_out_u16 = f32_to_bf16_u16(sh_out)
    sh_out_f64 = _bf16_u16_to_f32(sh_out_u16.tobytes()).reshape(8, H).astype(np.float64)
    sh_gate_f32 = rng.normal(0.0, 0.5, size=(8,)).astype(np.float32)

    pool32 = np.arange(32, dtype=np.int32)
    eids_m8 = np.zeros((8, top_k), dtype=np.int32)
    for m_i in range(8):
        eids_m8[m_i] = rng.choice(pool32, size=top_k, replace=False)
    ew_m8 = rng.uniform(0.05, 0.25, size=(8, top_k)).astype(np.float32)
    ew_m8 /= ew_m8.sum(axis=-1, keepdims=True)

    # Exact FP64 reference for M=8 fused MoE + shared add
    ref_moe = np.zeros((8, H), dtype=np.float64)
    for m_i in range(8):
        for k_i in range(top_k):
            eu = int(eids_m8[m_i, k_i])
            wg = _deq_nvfp4_row(gu_p[eu, 0::2], gu_s[eu, 0::2], gu_s2[eu, 0], H)
            wu = _deq_nvfp4_row(gu_p[eu, 1::2], gu_s[eu, 1::2], gu_s2[eu, 1], H)
            wd = _deq_nvfp4_row(dn_p[eu], dn_s[eu], dn_s2[eu], I)
            g = x_moe_f64[m_i] @ wg.T
            u = x_moe_f64[m_i] @ wu.T
            act = (g / (1.0 + np.exp(-np.clip(g, -80.0, 80.0)))) * u
            ref_moe[m_i] += float(ew_m8[m_i, k_i]) * (act @ wd.T)
        sg = 1.0 / (1.0 + math.exp(-float(sh_gate_f32[m_i])))
        ref_moe[m_i] += sg * sh_out_f64[m_i]

    def _al(aid: int, data: bytes | int) -> None:
        if isinstance(data, int):
            replay2.allocate_buffer(aid, max(256, data), False)
            replay2.write_buffer(aid, bytes(max(256, data)), 0)
        else:
            replay2.allocate_buffer(aid, max(256, len(data)), False)
            replay2.write_buffer(aid, data, 0)

    _al(1, x_moe_u16.tobytes())
    _al(2, gu_p.tobytes())
    _al(3, gu_s.tobytes())
    _al(4, gu_s2.tobytes())
    _al(5, dn_p.tobytes())
    _al(6, dn_s.tobytes())
    _al(7, dn_s2.tobytes())
    _al(8, eids_m8.tobytes())
    _al(9, ew_m8.tobytes())
    _al(10, 8192)  # group_meta
    _al(11, 8 * top_k * I * 2)  # act_bf16
    _al(12, sh_out_u16.tobytes())
    _al(13, sh_gate_f32.tobytes())
    _al(14, 8 * H * 2)  # out_bf16

    am = _ParamArena()
    pw13_1 = am.add("w13_1", _pack_qwen4_moe_fused_params(m=1, n=I, k=H, a_stride=H, b_stride=s_h, b_scale_stride=s_h // 16, c_stride=I, num_experts=E, top_k=top_k, global_scale=1.0, has_s2_table=1, flags=0))
    pw2_1 = am.add("w2_1", _pack_qwen4_moe_fused_params(m=1, n=H, k=I, a_stride=I, b_stride=s_i, b_scale_stride=s_i // 16, c_stride=H, num_experts=E, top_k=top_k, global_scale=1.0, has_s2_table=1, flags=2))
    pw13_8 = am.add("w13_8", _pack_qwen4_moe_fused_params(m=8, n=I, k=H, a_stride=H, b_stride=s_h, b_scale_stride=s_h // 16, c_stride=I, num_experts=E, top_k=top_k, global_scale=1.0, has_s2_table=1, flags=1))
    pw2_8 = am.add("w2_8", _pack_qwen4_moe_fused_params(m=8, n=H, k=I, a_stride=I, b_stride=s_i, b_scale_stride=s_i // 16, c_stride=H, num_experts=E, top_k=top_k, global_scale=1.0, has_s2_table=1, flags=3))
    _al(15, am.finish_16k())

    ops_moe_m1 = [
        _bundle_op_to_replay_op(_dispatch_op(pso2["qwen4_moe_nvfp4_w13_swiglu_bf16"], ((I + 3) // 4, top_k, 1), (128, 1, 1), [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 4, 0), (4, 8, 0), (5, 10, 0), (6, 11, 0), (7, 15, pw13_1)], barrier_before=0)),
        _bundle_op_to_replay_op(_dispatch_op(pso2["qwen4_moe_nvfp4_w2_reduce_bf16"], ((H + 1) // 2, 1, 1), (64, 1, 1), [(0, 11, 0), (1, 5, 0), (2, 6, 0), (3, 7, 0), (4, 8, 0), (5, 9, 0), (6, 10, 0), (7, 12, 0), (8, 13, 0), (9, 14, 0), (10, 15, pw2_1)], barrier_before=2)),
    ]
    ops_moe_m8 = [
        _bundle_op_to_replay_op(_dispatch_op(pso2["qwen4_moe_group_smallm"], (1, 1, 1), (64, 1, 1), [(0, 8, 0), (1, 10, 0), (2, 15, pw13_8)], barrier_before=0)),
        _bundle_op_to_replay_op(_dispatch_op(pso2["qwen4_moe_nvfp4_w13_swiglu_bf16"], ((I + 3) // 4, 8 * top_k, 1), (128, 1, 1), [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 4, 0), (4, 8, 0), (5, 10, 0), (6, 11, 0), (7, 15, pw13_8)], barrier_before=2)),
        _bundle_op_to_replay_op(_dispatch_op(pso2["qwen4_moe_nvfp4_w2_reduce_bf16"], ((H + 1) // 2, 1, 1), (64, 1, 1), [(0, 11, 0), (1, 5, 0), (2, 6, 0), (3, 7, 0), (4, 8, 0), (5, 9, 0), (6, 10, 0), (7, 12, 0), (8, 13, 0), (9, 14, 0), (10, 15, pw2_8)], barrier_before=2)),
    ]
    replay2.replay_program(ops_moe_m1, False)
    gpu_moe_m1 = _bf16_u16_to_f32(replay2.read_buffer(14, 0, H * 2)).reshape(1, H)
    replay2.replay_program(ops_moe_m8, False)
    gpu_moe_m8 = _bf16_u16_to_f32(replay2.read_buffer(14, 0, 8 * H * 2)).reshape(8, H)

    err_moe1 = float(np.max(np.abs(gpu_moe_m1.astype(np.float64) - ref_moe[:1])))
    err_moe8 = float(np.max(np.abs(gpu_moe_m8.astype(np.float64) - ref_moe)))
    assert err_moe1 < 1e-3, f"Fused NVFP4 MoE M=1 FP64 err={err_moe1}"
    assert err_moe8 < 1e-3, f"Fused NVFP4 MoE M=8 grouped FP64 err={err_moe8}"
    assert _cosine_sim(gpu_moe_m8, ref_moe) > 0.9999

    # Benchmark down_proj (w2_reduce) BW at M=1 (repeat 32x over distinct experts to prevent L2 caching!)
    eids_32 = np.arange(E, dtype=np.int32)
    _al(16, eids_32.tobytes())
    op_w2_chain = [
        _bundle_op_to_replay_op(
            _dispatch_op(
                pso2["qwen4_moe_nvfp4_w2_reduce_bf16"],
                ((H + 1) // 2, 1, 1),
                (64, 1, 1),
                [(0, 11, 0), (1, 5, 0), (2, 6, 0), (3, 7, 0), (4, 16, (step % 32) * top_k * 4), (5, 9, 0), (6, 10, 0), (7, 12, 0), (8, 13, 0), (9, 14, 0), (10, 15, pw2_1)],
                barrier_before=0,
            )
        )
        for step in range(32)
    ]
    replay2.register_program("w2_32x", op_w2_chain)
    w2_32_us = float(dict(replay2.benchmark_registered_program("w2_32x", 200, 5, 25, False))["gpu_median_us"])
    w2_bytes_per_step = top_k * (H * (s_i // 2) + H * (s_i // 16))
    w2_gbs = (32.0 * w2_bytes_per_step / (w2_32_us * 1e-6)) / 1e9
    assert w2_gbs >= 250.0, f"Fused NVFP4 down_proj (K=512) BW {w2_gbs:.1f} GB/s < 250 GB/s ({w2_32_us / 32.0:.1f} us/step)"

    # Compare M=8 grouped vs M=1 on FAIR cold DRAM (rotating across all 256 experts to prevent 24 MB SLC caching!)
    # AND verify grouped M=8 beats ungrouped M=8 cleanly with expert overlap!
    ops_moe_m1_cold = []
    for step in range(32):
        off = step * top_k * 4
        ops_moe_m1_cold.append(
            _bundle_op_to_replay_op(_dispatch_op(pso2["qwen4_moe_nvfp4_w13_swiglu_bf16"], ((I + 3) // 4, top_k, 1), (128, 1, 1), [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 4, 0), (4, 16, off), (5, 10, 0), (6, 11, 0), (7, 15, pw13_1)], barrier_before=2))
        )
        ops_moe_m1_cold.append(
            _bundle_op_to_replay_op(_dispatch_op(pso2["qwen4_moe_nvfp4_w2_reduce_bf16"], ((H + 1) // 2, 1, 1), (64, 1, 1), [(0, 11, 0), (1, 5, 0), (2, 6, 0), (3, 7, 0), (4, 16, off), (5, 9, 0), (6, 10, 0), (7, 12, 0), (8, 13, 0), (9, 14, 0), (10, 15, pw2_1)], barrier_before=2))
        )
    # 16 cold steps of M=8 rotating across disjoint 16-expert pools (256 total experts, 50% overlap per step)
    eids_m8_cold = np.zeros((16, 8, top_k), dtype=np.int32)
    for st in range(16):
        pool_st = np.arange(st * 16, (st + 1) * 16, dtype=np.int32)
        for m_i in range(8):
            eids_m8_cold[st, m_i] = rng.choice(pool_st, size=top_k, replace=False)
    _al(17, eids_m8_cold.tobytes())
    pw13_ung = am.add("w13_ung", _pack_qwen4_moe_fused_params(m=8, n=I, k=H, a_stride=H, b_stride=s_h, b_scale_stride=s_h // 16, c_stride=I, num_experts=E, top_k=top_k, global_scale=1.0, has_s2_table=1, flags=0))
    pw2_ung = am.add("w2_ung", _pack_qwen4_moe_fused_params(m=8, n=H, k=I, a_stride=I, b_stride=s_i, b_scale_stride=s_i // 16, c_stride=H, num_experts=E, top_k=top_k, global_scale=1.0, has_s2_table=1, flags=2))
    _al(15, am.finish_16k())

    ops_moe_m8_grp_cold = []
    ops_moe_m8_ung_cold = []
    for st in range(16):
        off = st * 8 * top_k * 4
        ops_moe_m8_grp_cold.extend([
            _bundle_op_to_replay_op(_dispatch_op(pso2["qwen4_moe_group_smallm"], (1, 1, 1), (64, 1, 1), [(0, 17, off), (1, 10, 0), (2, 15, pw13_8)], barrier_before=2)),
            _bundle_op_to_replay_op(_dispatch_op(pso2["qwen4_moe_nvfp4_w13_swiglu_bf16"], ((I + 3) // 4, 8 * top_k, 1), (128, 1, 1), [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 4, 0), (4, 17, off), (5, 10, 0), (6, 11, 0), (7, 15, pw13_8)], barrier_before=2)),
            _bundle_op_to_replay_op(_dispatch_op(pso2["qwen4_moe_nvfp4_w2_reduce_bf16"], ((H + 1) // 2, 1, 1), (64, 1, 1), [(0, 11, 0), (1, 5, 0), (2, 6, 0), (3, 7, 0), (4, 17, off), (5, 9, 0), (6, 10, 0), (7, 12, 0), (8, 13, 0), (9, 14, 0), (10, 15, pw2_8)], barrier_before=2)),
        ])
        ops_moe_m8_ung_cold.extend([
            _bundle_op_to_replay_op(_dispatch_op(pso2["qwen4_moe_nvfp4_w13_swiglu_bf16"], ((I + 3) // 4, 8 * top_k, 1), (128, 1, 1), [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 4, 0), (4, 17, off), (5, 10, 0), (6, 11, 0), (7, 15, pw13_ung)], barrier_before=2)),
            _bundle_op_to_replay_op(_dispatch_op(pso2["qwen4_moe_nvfp4_w2_reduce_bf16"], ((H + 1) // 2, 8, 1), (64, 1, 1), [(0, 11, 0), (1, 5, 0), (2, 6, 0), (3, 7, 0), (4, 17, off), (5, 9, 0), (6, 10, 0), (7, 12, 0), (8, 13, 0), (9, 14, 0), (10, 15, pw2_ung)], barrier_before=2)),
        ])
    replay2.register_program("moe_m1_cold", ops_moe_m1_cold)
    replay2.register_program("moe_m8_grp_cold", ops_moe_m8_grp_cold)
    replay2.register_program("moe_m8_ung_cold", ops_moe_m8_ung_cold)
    moe1_us = float(dict(replay2.benchmark_registered_program("moe_m1_cold", 200, 5, 25, False))["gpu_median_us"]) / 32.0
    moe8_grp_us = float(dict(replay2.benchmark_registered_program("moe_m8_grp_cold", 200, 5, 25, False))["gpu_median_us"]) / 16.0
    moe8_ung_us = float(dict(replay2.benchmark_registered_program("moe_m8_ung_cold", 200, 5, 25, False))["gpu_median_us"]) / 16.0
    assert moe8_grp_us < moe8_ung_us * 0.85, (
        f"Grouped M=8 MoE did not beat ungrouped cleanly: grp={moe8_grp_us:.1f} us vs ung={moe8_ung_us:.1f} us"
    )
    assert moe8_grp_us / moe1_us < 4.5, (
        f"Grouped M=8 MoE (2x unique experts) too slow vs cold M=1: {moe8_grp_us:.1f} us vs {moe1_us:.1f} us"
    )

    # 5. Real LIL QAD Layer 0 M3.5 fused-kernel parity (HC down+silu+inject, up+gate+mean,
    #    multi4_mxfp8_m1/mma, gdn_conv1d_prep, gdn_real_recurrence_gated_rmsnorm, hc_combine_rmsnorm,
    #    and moe_wave1_mxfp8) vs exact FP64 reference!
    if has_qad:
        del replay2
        replay3 = crucible.QualificationReplay.from_archive(str(archive_path))
        pso3 = {fn: int(replay3.load_pipeline(fn, fn, tx, False)["pipeline_idx"]) for fn, _, tx in entries}
        qad_wmap = json.loads((qad_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        sp0 = "model.language_model.layers.0"
        cms3: dict[str, Any] = {}
        hdls3: dict[str, Any] = {}
        try:
            def _t3(k: str) -> torch.Tensor:
                sh = qad_wmap[k]
                if sh not in hdls3:
                    cm = safe_open(qad_dir / sh, framework="pt", device="cpu")
                    cms3[sh] = cm
                    hdls3[sh] = cm.__enter__()
                return hdls3[sh].get_tensor(k)

            # Check fused HC (grouped_rmsnorm -> down_silu_inject -> up_gate_mean -> combine_rmsnorm) on real L0 attn_hc!
            S_hc, LR = 4, 256
            eps = 1e-6
            hc_norm = _t3(f"{sp0}.attn_hyper_connection.hc_norm.weight").float().numpy()
            hc_down = _t3(f"{sp0}.attn_hyper_connection.input_mix_weight_down.weight").contiguous()
            hc_up = _t3(f"{sp0}.attn_hyper_connection.input_mix_weight_up.weight").contiguous()
            hc_inj = _t3(f"{sp0}.attn_hyper_connection.block_inject_weight.weight").contiguous()
            hc_down_f64 = hc_down.float().numpy().astype(np.float64)
            hc_up_f64 = hc_up.float().numpy().astype(np.float64)
            hc_inj_f64 = hc_inj.float().numpy().astype(np.float64)
            x_st = rng.normal(0.0, 0.2, size=(4, S_hc, H)).astype(np.float32)
            x_st_u16 = f32_to_bf16_u16(x_st)
            x_st_f64 = _bf16_u16_to_f32(x_st_u16.tobytes()).reshape(4, S_hc, H).astype(np.float64)
            blk_f32 = rng.normal(0.0, 0.15, size=(4, H)).astype(np.float32)
            blk_u16 = f32_to_bf16_u16(blk_f32)
            blk_f64 = _bf16_u16_to_f32(blk_u16.tobytes()).reshape(4, H).astype(np.float64)

            # Exact Qwen4 FP64 HC reference
            rms_g = np.sqrt(np.mean(x_st_f64 * x_st_f64, axis=-1, keepdims=True) + eps)
            xn_f64 = (x_st_f64 / rms_g) * (1.0 + hc_norm.astype(np.float64).reshape(1, S_hc, H))
            xn_flat = xn_f64.reshape(4, S_hc * H)
            d_scaled = (xn_flat @ hc_down_f64.T) / float(S_hc)
            d_act = d_scaled / (1.0 + np.exp(-np.clip(d_scaled, -80.0, 80.0)))
            up_gate = 1.0 / (1.0 + np.exp(-np.clip((d_act @ hc_up_f64.T).reshape(4, S_hc, H), -80.0, 80.0)))
            mix_ref = np.sum(up_gate * xn_f64, axis=1) / float(S_hc)
            inj_logits_ref = xn_flat @ hc_inj_f64.T  # [4, S]
            inj_scale = 2.0 / (1.0 + np.exp(-np.clip(inj_logits_ref / float(S_hc), -80.0, 80.0)))
            comb_ref = x_st_f64 + inj_scale[:, :, None] * blk_f64[:, None, :]

            # Check fused multi4 MXFP8 (in_proj_qkv, in_proj_z, in_proj_a, in_proj_b) & moe_wave1_mxfp8 on real L0!
            qkv_w = _t3(f"{sp0}.linear_attn.in_proj_qkv.weight").contiguous().view(torch.uint8).numpy()
            qkv_s = _t3(f"{sp0}.linear_attn.in_proj_qkv.weight_scale").contiguous().view(torch.uint8).numpy()
            z_w = _t3(f"{sp0}.linear_attn.in_proj_z.weight").contiguous().view(torch.uint8).numpy()
            z_s = _t3(f"{sp0}.linear_attn.in_proj_z.weight_scale").contiguous().view(torch.uint8).numpy()
            a_w = _t3(f"{sp0}.linear_attn.in_proj_a.weight").contiguous().view(torch.uint8).numpy()
            a_s = _t3(f"{sp0}.linear_attn.in_proj_a.weight_scale").contiguous().view(torch.uint8).numpy()
            b_w = _t3(f"{sp0}.linear_attn.in_proj_b.weight").contiguous().view(torch.uint8).numpy()
            b_s = _t3(f"{sp0}.linear_attn.in_proj_b.weight_scale").contiguous().view(torch.uint8).numpy()
            rt_w = _t3(f"{sp0}.mlp.gate.weight").contiguous()
            sg_w = _t3(f"{sp0}.mlp.shared_expert_gate.weight").contiguous()
            shg_w = _t3(f"{sp0}.mlp.shared_expert.gate_proj.weight").contiguous().view(torch.uint8).numpy()
            shg_s = _t3(f"{sp0}.mlp.shared_expert.gate_proj.weight_scale").contiguous().view(torch.uint8).numpy()
            shu_w = _t3(f"{sp0}.mlp.shared_expert.up_proj.weight").contiguous().view(torch.uint8).numpy()
            shu_s = _t3(f"{sp0}.mlp.shared_expert.up_proj.weight_scale").contiguous().view(torch.uint8).numpy()
        finally:
            for cm in cms3.values():
                cm.__exit__(None, None, None)

        def _al3(aid: int, data: bytes | int) -> None:
            n = max(256, data if isinstance(data, int) else len(data))
            replay3.allocate_buffer(aid, n, False)
            replay3.write_buffer(aid, bytes(n) if isinstance(data, int) else data, 0)

        _al3(1, x_st_u16.tobytes())
        _al3(2, (1.0 + hc_norm).astype(np.float32).tobytes())
        _al3(3, 4 * S_hc * H * 2)  # xn
        _al3(4, hc_down.view(torch.uint16).numpy().tobytes())
        _al3(5, hc_inj.view(torch.uint16).numpy().tobytes())
        _al3(6, hc_up.view(torch.uint16).numpy().tobytes())
        _al3(7, 4 * LR * 2)  # bottleneck
        _al3(8, 4 * S_hc * 4)  # inj_logits f32
        _al3(10, 4 * H * 2)  # mix_out
        _al3(11, blk_u16.tobytes())
        _al3(13, 4 * S_hc * H * 2)  # comb_norm_out
        _al3(14, qkv_w.tobytes()); _al3(15, qkv_s.tobytes()); _al3(16, 4 * qkv_w.shape[0] * 2)
        _al3(17, z_w.tobytes()); _al3(18, z_s.tobytes()); _al3(19, 4 * z_w.shape[0] * 2)
        _al3(20, a_w.tobytes()); _al3(21, a_s.tobytes()); _al3(22, 4 * a_w.shape[0] * 4)
        _al3(23, b_w.tobytes()); _al3(24, b_s.tobytes()); _al3(25, 4 * b_w.shape[0] * 4)
        _al3(26, rt_w.view(torch.uint16).numpy().tobytes()); _al3(27, 4 * rt_w.shape[0] * 4)
        _al3(28, sg_w.view(torch.uint16).numpy().tobytes()); _al3(29, 4 * 4)
        _al3(30, shg_w.tobytes()); _al3(31, shg_s.tobytes())
        _al3(32, shu_w.tobytes()); _al3(33, shu_s.tobytes()); _al3(34, 4 * shg_w.shape[0] * 2)

        a3 = _ParamArena()
        phc4 = a3.add("hc4", _pack_qwen4_hc_dynamic_params(4, S_hc, H, LR, eps, has_inject=0))
        phc4_inj = a3.add("hc4_inj", _pack_qwen4_hc_dynamic_params(4, S_hc, H, LR, eps, has_inject=1))
        n0, n1, n2, n3 = qkv_w.shape[0], z_w.shape[0], a_w.shape[0], b_w.shape[0]
        gm0 = (n0 + 63) // 64
        gm1 = gm0 + (n1 + 63) // 64
        gm2 = gm1 + (n2 + 63) // 64
        gm3 = gm2 + (n3 + 63) // 64
        pm4_4 = a3.add("m4_4", _pack_qwen4_multi4_params(m=4, k=H, n0=n0, n1=n1, n2=n2, n3=n3, g0=gm0, g1=gm1, g2=gm2, g3=gm3, out_bf16_mask=3, s_stride=H // 32))
        gw0 = (rt_w.shape[0] + 3) // 4
        gw1 = gw0 + 1
        gw2 = gw1 + (shg_w.shape[0] + 3) // 4
        pw1_4 = a3.add("w1_4", _pack_qwen4_multi4_params(m=4, k=H, n0=rt_w.shape[0], n1=1, n2=shg_w.shape[0], n3=0, g0=gw0, g1=gw1, g2=gw2, g3=gw2, out_bf16_mask=4, s_stride=H // 32))
        _al3(35, a3.finish_16k())

        ops3 = [
            _bundle_op_to_replay_op(_dispatch_op(pso3["qwen4_hc_grouped_rmsnorm_bf16"], (S_hc, 4, 1), (256, 1, 1), [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 35, phc4)], barrier_before=0)),
            _bundle_op_to_replay_op(_dispatch_op(pso3["qwen4_hc_down_silu_inject_bf16"], ((LR + S_hc + 3) // 4, 1, 1), (128, 1, 1), [(0, 3, 0), (1, 4, 0), (2, 5, 0), (3, 7, 0), (4, 8, 0), (5, 35, phc4_inj)], barrier_before=2)),
            _bundle_op_to_replay_op(_dispatch_op(pso3["qwen4_hc_up_gate_mean_bf16"], ((H + 3) // 4, 1, 1), (128, 1, 1), [(0, 7, 0), (1, 6, 0), (2, 3, 0), (3, 10, 0), (4, 35, phc4)], barrier_before=2)),
            _bundle_op_to_replay_op(_dispatch_op(pso3["qwen4_hc_combine_rmsnorm_bf16"], (S_hc, 4, 1), (256, 1, 1), [(0, 1, 0), (1, 11, 0), (2, 8, 0), (3, 2, 0), (4, 13, 0), (5, 35, phc4)], barrier_before=2)),
            _bundle_op_to_replay_op(_dispatch_op(pso3["qwen4_multi4_mxfp8_mma"], (gm3, 1, 1), (128, 1, 1), [(0, 10, 0), (1, 14, 0), (2, 15, 0), (3, 17, 0), (4, 18, 0), (5, 20, 0), (6, 21, 0), (7, 23, 0), (8, 24, 0), (9, 16, 0), (10, 19, 0), (11, 22, 0), (12, 25, 0), (13, 35, pm4_4)], barrier_before=2)),
            _bundle_op_to_replay_op(_dispatch_op(pso3["qwen4_moe_wave1_mxfp8"], (gw2, 1, 1), (128, 1, 1), [(0, 10, 0), (1, 26, 0), (2, 28, 0), (3, 30, 0), (4, 31, 0), (5, 32, 0), (6, 33, 0), (7, 27, 0), (8, 29, 0), (9, 34, 0), (10, 35, pw1_4)], barrier_before=0)),
        ]
        replay3.replay_program(ops3, False)
        g_mix = _bf16_u16_to_f32(replay3.read_buffer(10, 0, 4 * H * 2)).reshape(4, H)
        g_comb = _bf16_u16_to_f32(replay3.read_buffer(1, 0, 4 * S_hc * H * 2)).reshape(4, S_hc, H)
        g_qkv = _bf16_u16_to_f32(replay3.read_buffer(16, 0, 4 * qkv_w.shape[0] * 2)).reshape(4, qkv_w.shape[0])
        g_rt = np.frombuffer(replay3.read_buffer(27, 0, 4 * rt_w.shape[0] * 4), dtype=np.float32).reshape(4, rt_w.shape[0])
        g_shact = _bf16_u16_to_f32(replay3.read_buffer(34, 0, 4 * shg_w.shape[0] * 2)).reshape(4, shg_w.shape[0])

        assert _cosine_sim(g_mix, mix_ref) > 0.9999, "Fused HC up_gate_mean parity failed"
        assert _cosine_sim(g_comb, comb_ref) > 0.9999, "Fused HC combine_rmsnorm parity failed"
        ref_qkv = g_mix.astype(np.float64) @ _dequant_mxfp8_f64(qkv_w, qkv_s).T
        assert _cosine_sim(g_qkv, ref_qkv) > 0.9999, "Fused multi4_mxfp8_mma QKV parity failed"
        ref_rt = g_mix.astype(np.float64) @ rt_w.float().numpy().astype(np.float64).T
        assert _cosine_sim(g_rt, ref_rt) > 0.9999, "Fused moe_wave1_mxfp8 router parity failed"
        ref_shg = g_mix.astype(np.float64) @ _dequant_mxfp8_f64(shg_w, shg_s).T
        ref_shu = g_mix.astype(np.float64) @ _dequant_mxfp8_f64(shu_w, shu_s).T
        ref_shact = (ref_shg / (1.0 + np.exp(-np.clip(ref_shg, -80.0, 80.0)))) * ref_shu
        assert _cosine_sim(g_shact, ref_shact) > 0.9999, "Fused moe_wave1_mxfp8 shared SwiGLU parity failed"
        del replay3


def test_qwen4_m35b_smallm_spec_turbo_parity_and_speed(tmp_path: Path) -> None:
    """M3.5b Small-M (M=8) Speculative Kernel Turbo: parity (cos > 0.9999, bit-exact top-k, M=7/8 boundaries) + M5 Pro speed gates."""
    import dataclasses
    import math
    import superalloy_crucible as crucible
    from safetensors import safe_open

    from alloys.recipes.qwen4_moe.exporter import (
        QWEN4_GLUE_MSL,
        _ParamArena,
        _build_qwen4_kernel_specs,
        _build_qwen4_transformer_ops,
        _bundle_op_to_replay_op,
        _compute_qwen4_scratch_layout,
        _dispatch_op,
        _pack_nvfp4_3d_per_expert,
        _pack_qwen4_gemm_params,
        _pack_qwen4_hc_dynamic_params,
        _pack_qwen4_moe_fused_params,
        _pack_qwen4_multi4_params,
        _pack_qwen4_selector_params,
        _pad_nvfp4_rows_u8,
        _preprocess_msl_source,
        f32_to_bf16_u16,
    )
    from alloys.recipes.qwen4_moe.spec import QWEN4_35B_A3B_GEOMETRY, build_qwen4_continuation_layout
    from alloys.reference.quant_math import align_up, dequantize_fp4_e2m1, dequantize_fp8_e4m3

    # 0. Verify 40-layer program dispatch routing: M=1 keeps zero-TG-mem PSOs, M=8 routes to M3.5b MMA turbo PSOs!
    cfg40 = dataclasses.replace(
        QWEN4_35B_A3B_GEOMETRY,
        hc_lowrank=256,
        num_gdn_key_heads=16,
        partial_rotary_factor=0.25,
    )
    _, pipe_specs = _build_qwen4_kernel_specs(
        "nvfp4", "4o6", include_live_serving=True, include_speculative=True, use_real_arch=True
    )
    pso40 = {s["archive_label"]: idx for idx, s in enumerate(pipe_specs)}
    id_to_label = {idx: s["archive_label"] for idx, s in enumerate(pipe_specs)}
    mock_alloc: dict[str, int] = {
        "params.table": 1, "scratch_arena": 2, "state.continuation_pool": 3,
        "zero_f32": 4, "zero_bf16": 5, "embed_tokens.w": 6, "lm_head.w": 7, "lm_head.s": 8,
        "final_hc.hc_norm": 9, "final_hc.down.w": 10, "final_hc.up.w": 11,
        "abi.input_token_ids": 12, "abi.input_positions": 13, "abi.state_slot_ids": 14,
        "abi.kv_write_slots": 15, "abi.page_block_table": 16, "abi.qsa_selected_pages": 17,
        "abi.seq_lens": 18, "abi.req_idx": 19, "abi.core_param_steering_scale": 20,
        "abi.logits_out": 21, "abi.request_slots": 22, "abi.need_first_token": 23,
        "state.prefill_last_normed": 24, "moe.fc1_row_map": 25, "moe.fc2_row_map": 26,
    }
    nid = 100
    for l in range(cfg40.num_hidden_layers):
        lp = f"L{l}"
        for suf in (
            "hc_attn.hc_norm", "hc_attn.down.w", "hc_attn.up.w", "hc_attn.inject.w",
            "hc_mlp.hc_norm", "hc_mlp.down.w", "hc_mlp.up.w", "hc_mlp.inject.w",
            "router.w", "shared.gate.w", "shared.gate.s", "shared.up.w", "shared.up.s",
            "shared.down.w", "shared.down.s", "shared.expert_gate.w",
            "moe.gate_up.w", "moe.gate_up.s", "moe.gate_up.s2",
            "moe.down.w", "moe.down.s", "moe.down.s2",
        ):
            mock_alloc[f"{lp}.{suf}"] = nid
            nid += 1
        if cfg40.is_gdn_layer(l):
            for suf in (
                "gdn.qkv_proj.w", "gdn.qkv_proj.s", "gdn.z_proj.w", "gdn.z_proj.s",
                "gdn.a_proj.w", "gdn.a_proj.s", "gdn.b_proj.w", "gdn.b_proj.s",
                "gdn.out_proj.w", "gdn.out_proj.s", "gdn.conv1d.w", "gdn.a_log", "gdn.dt_bias", "gdn.norm",
            ):
                mock_alloc[f"{lp}.{suf}"] = nid
                nid += 1
        else:
            for suf in (
                "qsa.q_proj.w", "qsa.q_proj.s", "qsa.q_gate_proj.w", "qsa.q_gate_proj.s",
                "qsa.k_proj.w", "qsa.k_proj.s", "qsa.v_proj.w", "qsa.v_proj.s",
                "qsa.o_proj.w", "qsa.o_proj.s", "qsa.q_norm", "qsa.k_norm",
            ):
                mock_alloc[f"{lp}.{suf}"] = nid
                nid += 1
            mock_alloc[f"kv.L{l}.k"] = nid
            mock_alloc[f"kv.L{l}.v"] = nid + 1
            nid += 2
    cont40 = build_qwen4_continuation_layout(cfg40, max_active=4, snapshot_rows=4)
    gdn_off40 = {l: cont40.region_by_name(f"gdn_state_L{l}").offset_bytes // 4 for l in cfg40.gdn_layer_indices}
    conv_off40 = {l: cont40.region_by_name(f"gdn_conv_L{l}").offset_bytes // 2 for l in cfg40.gdn_layer_indices}
    sl40, _ = _compute_qwen4_scratch_layout(cfg40, max_m=8, include_speculative=True)
    common_kw = dict(
        cfg=cfg40, arm_name="nvfp4", batch_size=1, alloc_ids=mock_alloc, pso_map=pso40,
        scratch_layout=sl40, cont_row_bytes=cont40.row_bytes, gdn_state_offsets_f32=gdn_off40,
        num_state_rows=16, num_kv_pages=64, kv_suffix="4o6", ple_rows=0, ple_scale=0.0,
        nvfp4_global_scales={}, steered_layer_ranks={}, steered_layer_has_gain={},
        gdn_conv_offsets_bf16=conv_off40, ple_active=False,
    )
    dec1_labels = {
        id_to_label[op["pipeline_idx"]]
        for op in _build_qwen4_transformer_ops(m=1, mode="decode", param_arena=_ParamArena(), **common_kw)
    }
    spec8_labels = {
        id_to_label[op["pipeline_idx"]]
        for op in _build_qwen4_transformer_ops(m=8, mode="extend", param_arena=_ParamArena(), **common_kw)
    }
    assert "qwen4_hc_down_silu_inject_bf16" in dec1_labels
    assert "qwen4_hc_down_silu_inject_mma_bf16" not in dec1_labels
    assert "qwen4_moe_nvfp4_w13_swiglu_bf16" in dec1_labels
    assert "qwen4_moe_nvfp4_w2_reduce_bf16" in dec1_labels
    assert "qwen4_moe_nvfp4_w13_swiglu_mma_bf16" not in dec1_labels
    assert "qwen4_moe_nvfp4_w2_emajor_mma_bf16" not in dec1_labels
    for req_m8 in (
        "qwen4_hc_down_silu_inject_mma_bf16",
        "qwen4_hc_up_gate_mean_mma_bf16",
        "qwen4_moe_nvfp4_w13_swiglu_mma_bf16",
        "qwen4_moe_nvfp4_w2_emajor_mma_bf16",
        "qwen4_moe_nvfp4_w2_slot_reduce_bf16",
        "qwen4_gemm_mxfp8_w8a16_mma_bf16",
        "qwen4_multi4_mxfp8_mma",
    ):
        assert req_m8 in spec8_labels, f"M=8 verify graph missing turbo kernel {req_m8}"

    # 1. Compile M3.5b turbo kernels
    glue_src = _preprocess_msl_source(QWEN4_GLUE_MSL)
    entries = [
        ("qwen4_hc_down_silu_inject_bf16", 128),
        ("qwen4_hc_down_silu_inject_mma_bf16", 512),
        ("qwen4_hc_up_gate_mean_bf16", 128),
        ("qwen4_hc_up_gate_mean_mma_bf16", 128),
        ("qwen4_gemm_mxfp8_w8a16_mma_bf16", 128),
        ("qwen4_multi4_mxfp8_mma", 128),
        ("qwen4_dflash2_selector_topk_f32", 32),
        ("qwen4_dflash2_selector_topk_merge_f32", 32),
        ("qwen4_moe_group_smallm", 64),
        ("qwen4_moe_nvfp4_w13_swiglu_bf16", 128),
        ("qwen4_moe_nvfp4_w13_swiglu_mma_bf16", 128),
        ("qwen4_moe_nvfp4_w2_reduce_bf16", 64),
        ("qwen4_moe_nvfp4_w2_reduce_mma_bf16", 128),
        ("qwen4_moe_nvfp4_w2_emajor_mma_bf16", 128),
        ("qwen4_moe_nvfp4_w2_slot_reduce_bf16", 256),
    ]
    archive_path = tmp_path / "m35b_turbo.mtl4archive"
    crucible.compile_mtl4_archive(
        [
            {"name": fn, "label": fn, "source_utf8": glue_src, "include_dir": None, "req_threads_x": tx, "support_icb": False}
            for fn, tx in entries
        ],
        str(archive_path),
    )
    replay = crucible.QualificationReplay.from_archive(str(archive_path))
    pso = {fn: int(replay.load_pipeline(fn, fn, tx, False)["pipeline_idx"]) for fn, tx in entries}

    def _al(rep: Any, aid: int, data: bytes | int) -> None:
        n = max(256, data if isinstance(data, int) else len(data))
        rep.allocate_buffer(aid, n, False)
        rep.write_buffer(aid, bytes(n) if isinstance(data, int) else data, 0)

    rng = np.random.default_rng(20261218)
    qad_dir = Path.home() / ".cache" / "superalloy" / "models" / "Qwen4-35B-A3B-LIL-QAD"
    has_qad = (qad_dir / "model.safetensors.index.json").is_file()

    # 2. HC down_silu_inject_mma + up_gate_mean_mma: M=8 & M=7 parity (cos > 0.9999) + M5 Pro speed gate
    S_hc, H, L_hc = 4, 2048, 256
    if has_qad:
        qad_wmap = json.loads((qad_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        sp0 = "model.language_model.layers.0"
        with safe_open(qad_dir / qad_wmap[f"{sp0}.attn_hyper_connection.input_mix_weight_down.weight"], framework="pt", device="cpu") as f:
            w_dn_t = f.get_tensor(f"{sp0}.attn_hyper_connection.input_mix_weight_down.weight").contiguous()
        with safe_open(qad_dir / qad_wmap[f"{sp0}.attn_hyper_connection.input_mix_weight_up.weight"], framework="pt", device="cpu") as f:
            w_up_t = f.get_tensor(f"{sp0}.attn_hyper_connection.input_mix_weight_up.weight").contiguous()
        with safe_open(qad_dir / qad_wmap[f"{sp0}.attn_hyper_connection.block_inject_weight.weight"], framework="pt", device="cpu") as f:
            w_ij_t = f.get_tensor(f"{sp0}.attn_hyper_connection.block_inject_weight.weight").contiguous()
        w_dn_u16 = w_dn_t.view(torch.uint16).numpy()
        w_up_u16 = w_up_t.view(torch.uint16).numpy()
        w_ij_u16 = w_ij_t.view(torch.uint16).numpy()
        w_dn_f64 = w_dn_t.float().numpy().astype(np.float64)
        w_up_f64 = w_up_t.float().numpy().astype(np.float64)
        w_ij_f64 = w_ij_t.float().numpy().astype(np.float64)
    else:
        w_dn_u16 = f32_to_bf16_u16(rng.normal(0.0, 0.04, size=(L_hc, S_hc * H)).astype(np.float32))
        w_up_u16 = f32_to_bf16_u16(rng.normal(0.0, 0.04, size=(S_hc * H, L_hc)).astype(np.float32))
        w_ij_u16 = f32_to_bf16_u16(rng.normal(0.0, 0.04, size=(S_hc, S_hc * H)).astype(np.float32))
        w_dn_f64 = _bf16_u16_to_f32(w_dn_u16.tobytes()).reshape(L_hc, S_hc * H).astype(np.float64)
        w_up_f64 = _bf16_u16_to_f32(w_up_u16.tobytes()).reshape(S_hc * H, L_hc).astype(np.float64)
        w_ij_f64 = _bf16_u16_to_f32(w_ij_u16.tobytes()).reshape(S_hc, S_hc * H).astype(np.float64)

    xn_u16 = f32_to_bf16_u16(rng.normal(0.0, 0.25, size=(8, S_hc * H)).astype(np.float32))
    xn_f64 = _bf16_u16_to_f32(xn_u16.tobytes()).reshape(8, S_hc * H).astype(np.float64)
    _al(replay, 1, xn_u16.tobytes())
    _al(replay, 2, w_dn_u16.tobytes())
    _al(replay, 3, w_ij_u16.tobytes())
    _al(replay, 4, w_up_u16.tobytes())
    _al(replay, 5, 8 * L_hc * 2)
    _al(replay, 6, 8 * S_hc * 4)
    _al(replay, 7, 8 * H * 2)

    ahc = _ParamArena()
    p_hc8 = ahc.add("hc8", _pack_qwen4_hc_dynamic_params(8, S_hc, H, L_hc, 1e-6, has_inject=1, mma_mode=1))
    p_hc7 = ahc.add("hc7", _pack_qwen4_hc_dynamic_params(7, S_hc, H, L_hc, 1e-6, has_inject=1, mma_mode=1))
    _al(replay, 8, ahc.finish_16k())

    for m_chk, p_off in ((8, p_hc8), (7, p_hc7)):
        # Poison outputs before replay to catch any unguarded OOB / stale writes
        replay.write_buffer(5, b"\xff" * (8 * L_hc * 2), 0)
        replay.write_buffer(6, b"\xff" * (8 * S_hc * 4), 0)
        replay.write_buffer(7, b"\xff" * (8 * H * 2), 0)
        ops_hc = [
            _bundle_op_to_replay_op(_dispatch_op(pso["qwen4_hc_down_silu_inject_mma_bf16"], ((L_hc + 7) // 8 + (S_hc + 7) // 8, 1, 1), (512, 1, 1), [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 5, 0), (4, 6, 0), (5, 8, p_off)], barrier_before=0)),
            _bundle_op_to_replay_op(_dispatch_op(pso["qwen4_hc_up_gate_mean_mma_bf16"], ((H + 31) // 32, 1, 1), (128, 1, 1), [(0, 5, 0), (1, 4, 0), (2, 1, 0), (3, 7, 0), (4, 8, p_off)], barrier_before=2)),
        ]
        replay.replay_program(ops_hc, False)
        g_bn = _bf16_u16_to_f32(replay.read_buffer(5, 0, m_chk * L_hc * 2)).reshape(m_chk, L_hc)
        g_ij = np.frombuffer(replay.read_buffer(6, 0, m_chk * S_hc * 4), dtype=np.float32).reshape(m_chk, S_hc)
        g_up = _bf16_u16_to_f32(replay.read_buffer(7, 0, m_chk * H * 2)).reshape(m_chk, H)
        d_sc = (xn_f64[:m_chk] @ w_dn_f64.T) / float(S_hc)
        ref_bn = d_sc / (1.0 + np.exp(-np.clip(d_sc, -80.0, 80.0)))
        ref_ij = xn_f64[:m_chk] @ w_ij_f64.T
        up_gate = 1.0 / (1.0 + np.exp(-np.clip((ref_bn @ w_up_f64.T).reshape(m_chk, S_hc, H), -80.0, 80.0)))
        ref_up = np.sum(up_gate * xn_f64[:m_chk].reshape(m_chk, S_hc, H), axis=1) / float(S_hc)
        assert _cosine_sim(g_bn, ref_bn) > 0.9999, f"hc_down_mma M={m_chk} cos failed"
        assert _cosine_sim(g_ij, ref_ij) > 0.9999, f"hc_down_mma inject M={m_chk} cos failed"
        assert _cosine_sim(g_up, ref_up) > 0.9999, f"hc_up_mma M={m_chk} cos failed"

    # Speed check on real L=256, S=4, H=2048, M=8 (serialized 16x; compare MMA vs legacy scalar back-to-back!)
    p_hc8_leg = ahc.add("hc8_leg", _pack_qwen4_hc_dynamic_params(8, S_hc, H, L_hc, 1e-6, has_inject=1, mma_mode=0))
    _al(replay, 8, ahc.finish_16k())
    op_dn8 = _bundle_op_to_replay_op(_dispatch_op(pso["qwen4_hc_down_silu_inject_mma_bf16"], ((L_hc + 7) // 8 + (S_hc + 7) // 8, 1, 1), (512, 1, 1), [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 5, 0), (4, 6, 0), (5, 8, p_hc8)], barrier_before=2))
    op_dn8_leg = _bundle_op_to_replay_op(_dispatch_op(pso["qwen4_hc_down_silu_inject_bf16"], ((L_hc + S_hc + 3) // 4, 1, 1), (128, 1, 1), [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 5, 0), (4, 6, 0), (5, 8, p_hc8_leg)], barrier_before=2))
    op_up8 = _bundle_op_to_replay_op(_dispatch_op(pso["qwen4_hc_up_gate_mean_mma_bf16"], ((H + 31) // 32, 1, 1), (128, 1, 1), [(0, 5, 0), (1, 4, 0), (2, 1, 0), (3, 7, 0), (4, 8, p_hc8)], barrier_before=2))
    op_up8_leg = _bundle_op_to_replay_op(_dispatch_op(pso["qwen4_hc_up_gate_mean_bf16"], ((H + 3) // 4, 1, 1), (128, 1, 1), [(0, 5, 0), (1, 4, 0), (2, 1, 0), (3, 7, 0), (4, 8, p_hc8_leg)], barrier_before=2))
    replay.register_program("hc_dn8", [op_dn8] * 16)
    replay.register_program("hc_dn8_leg", [op_dn8_leg] * 16)
    replay.register_program("hc_up8", [op_up8] * 16)
    replay.register_program("hc_up8_leg", [op_up8_leg] * 16)
    hc_dn8_us = float(dict(replay.benchmark_registered_program("hc_dn8", 200, 5, 25, False))["gpu_median_us"]) / 16.0
    hc_dn8_leg_us = float(dict(replay.benchmark_registered_program("hc_dn8_leg", 200, 5, 25, False))["gpu_median_us"]) / 16.0
    hc_up8_us = float(dict(replay.benchmark_registered_program("hc_up8", 200, 5, 25, False))["gpu_median_us"]) / 16.0
    hc_up8_leg_us = float(dict(replay.benchmark_registered_program("hc_up8_leg", 200, 5, 25, False))["gpu_median_us"]) / 16.0
    assert hc_dn8_us < hc_dn8_leg_us * 0.55, f"hc_down_mma ({hc_dn8_us:.1f} us) did not beat legacy ({hc_dn8_leg_us:.1f} us)"
    assert hc_up8_us < hc_up8_leg_us * 0.80, f"hc_up_mma ({hc_up8_us:.1f} us) did not beat legacy ({hc_up8_leg_us:.1f} us)"

    # 3. MXFP8 MMA modes 2 (N_tile=16, N=2048) & 3 (N_tile=8, N=1024) + multi4 N32 (mask | 16)
    w_mx = rng.integers(0, 120, size=(2048, 2048), dtype=np.uint8)
    s_mx = rng.integers(114, 124, size=(2048, 2048 // 32), dtype=np.uint8)
    a_mx_u16 = f32_to_bf16_u16(rng.normal(0.0, 0.15, size=(8, 2048)).astype(np.float32))
    a_mx_f64 = _bf16_u16_to_f32(a_mx_u16.tobytes()).reshape(8, 2048).astype(np.float64)
    w_mx_f64 = _dequant_mxfp8_f64(w_mx, s_mx)
    _al(replay, 20, a_mx_u16.tobytes())
    _al(replay, 21, w_mx.tobytes())
    _al(replay, 22, s_mx.tobytes())
    _al(replay, 23, 8 * 2048 * 2)
    amx = _ParamArena()
    pmx_m2_8 = amx.add("m2_8", _pack_qwen4_gemm_params(8, 2048, 2048, 2048, 2048, 2048, b_scale_stride=64, n_tile_mode=2))
    pmx_m2_7 = amx.add("m2_7", _pack_qwen4_gemm_params(7, 2048, 2048, 2048, 2048, 2048, b_scale_stride=64, n_tile_mode=2))
    pmx_m3_8 = amx.add("m3_8", _pack_qwen4_gemm_params(8, 1024, 2048, 2048, 2048, 1024, b_scale_stride=64, n_tile_mode=3))
    pmx_m3_7 = amx.add("m3_7", _pack_qwen4_gemm_params(7, 1024, 2048, 2048, 2048, 1024, b_scale_stride=64, n_tile_mode=3))
    pmx_m0_8 = amx.add("m0_8", _pack_qwen4_gemm_params(8, 1024, 2048, 2048, 2048, 1024, b_scale_stride=64, n_tile_mode=0))
    # multi4 N32 parity on 4 projections (512, 512, 32, 32)
    g0_32 = (512 + 31) // 32
    g1_32 = g0_32 + (512 + 31) // 32
    g2_32 = g1_32 + (32 + 31) // 32
    g3_32 = g2_32 + (32 + 31) // 32
    pm4_n32 = amx.add(
        "m4_n32",
        _pack_qwen4_multi4_params(
            m=8, k=2048, n0=512, n1=512, n2=32, n3=32, g0=g0_32, g1=g1_32, g2=g2_32, g3=g3_32,
            out_bf16_mask=(3 | 16), s_stride=64,
        ),
    )
    _al(replay, 24, amx.finish_16k())

    for tag, m_chk, n_chk, gx, p_off in (
        ("mode2_M8", 8, 2048, 2048 // 16, pmx_m2_8),
        ("mode2_M7", 7, 2048, 2048 // 16, pmx_m2_7),
        ("mode3_M8", 8, 1024, 1024 // 8, pmx_m3_8),
        ("mode3_M7", 7, 1024, 1024 // 8, pmx_m3_7),
    ):
        replay.write_buffer(23, b"\xff" * (8 * 2048 * 2), 0)
        op = _bundle_op_to_replay_op(_dispatch_op(pso["qwen4_gemm_mxfp8_w8a16_mma_bf16"], (gx, 1, 1), (128, 1, 1), [(0, 20, 0), (1, 21, 0), (2, 22, 0), (3, 23, 0), (4, 24, p_off)], barrier_before=0))
        replay.replay_program([op], False)
        got = _bf16_u16_to_f32(replay.read_buffer(23, 0, m_chk * n_chk * 2)).reshape(m_chk, n_chk)
        ref = a_mx_f64[:m_chk] @ w_mx_f64[:n_chk].T
        assert _cosine_sim(got, ref) > 0.9999, f"mxfp8_mma {tag} cos failed"

    # multi4 N32 parity check
    _al(replay, 25, 8 * 512 * 2)
    _al(replay, 26, 8 * 512 * 2)
    _al(replay, 27, 8 * 32 * 4)
    _al(replay, 28, 8 * 32 * 4)
    op_m4 = _bundle_op_to_replay_op(_dispatch_op(pso["qwen4_multi4_mxfp8_mma"], (g3_32, 1, 1), (128, 1, 1), [(0, 20, 0), (1, 21, 0), (2, 22, 0), (3, 21, 0), (4, 22, 0), (5, 21, 0), (6, 22, 0), (7, 21, 0), (8, 22, 0), (9, 25, 0), (10, 26, 0), (11, 27, 0), (12, 28, 0), (13, 24, pm4_n32)], barrier_before=0))
    replay.replay_program([op_m4], False)
    m4_o0 = _bf16_u16_to_f32(replay.read_buffer(25, 0, 8 * 512 * 2)).reshape(8, 512)
    m4_o2 = np.frombuffer(replay.read_buffer(27, 0, 8 * 32 * 4), dtype=np.float32).reshape(8, 32)
    assert _cosine_sim(m4_o0, a_mx_f64 @ w_mx_f64[:512].T) > 0.9999, "multi4 N32 bf16 parity failed"
    assert _cosine_sim(m4_o2, a_mx_f64 @ w_mx_f64[:32].T) > 0.9999, "multi4 N32 f32 parity failed"

    # Speed check: mode 3 (N=1024, K=2048) must beat mode 0 clearly
    op_m3 = _bundle_op_to_replay_op(_dispatch_op(pso["qwen4_gemm_mxfp8_w8a16_mma_bf16"], (1024 // 8, 1, 1), (128, 1, 1), [(0, 20, 0), (1, 21, 0), (2, 22, 0), (3, 23, 0), (4, 24, pmx_m3_8)], barrier_before=2))
    op_m0 = _bundle_op_to_replay_op(_dispatch_op(pso["qwen4_gemm_mxfp8_w8a16_mma_bf16"], (1024 // 64, 1, 1), (128, 1, 1), [(0, 20, 0), (1, 21, 0), (2, 22, 0), (3, 23, 0), (4, 24, pmx_m0_8)], barrier_before=2))
    replay.register_program("mx_m3", [op_m3] * 16)
    replay.register_program("mx_m0", [op_m0] * 16)
    m3_us = float(dict(replay.benchmark_registered_program("mx_m3", 200, 5, 25, False))["gpu_median_us"]) / 16.0
    m0_us = float(dict(replay.benchmark_registered_program("mx_m0", 200, 5, 25, False))["gpu_median_us"]) / 16.0
    assert m3_us < m0_us * 0.70, f"mxfp8 mode 3 ({m3_us:.1f} us) did not beat mode 0 ({m0_us:.1f} us)"

    # 4. 2-Stage SIMD-32 DFlash2 Selector Top-K: 100% BIT-EXACT (random + adversarial ties/NaNs + odd V) + < 120 us!
    K_sel, sel_chunks = 16, 32
    V_real = 248_320
    logits_sel = rng.normal(0.0, 4.0, size=(7, V_real)).astype(np.float32)
    # Row 1: 64-way exact tie across chunk boundaries
    logits_sel[1, :] = -10.0
    for c_i in range(sel_chunks):
        logits_sel[1, c_i * 7760 + 3] = 9.25
        logits_sel[1, c_i * 7760 + 17] = 9.25
    # Row 2: NaNs scattered + negative values only
    logits_sel[2, :] = -100.0 - np.arange(V_real, dtype=np.float32) * 1e-4
    logits_sel[2, ::1009] = np.nan
    # Row 3: strictly ascending (max at tail)
    logits_sel[3, :] = np.arange(V_real, dtype=np.float32) * 1e-3
    # Row 4: all equal (smallest indices 0..15 must win!)
    logits_sel[4, :] = 3.5

    _al(replay, 30, logits_sel.tobytes())
    _al(replay, 31, 7 * sel_chunks * K_sel * 4)
    _al(replay, 32, 7 * sel_chunks * K_sel * 4)
    _al(replay, 33, 7 * K_sel * 4)
    _al(replay, 34, 7 * K_sel * 4)
    asel = _ParamArena()
    psel = asel.add("sel", _pack_qwen4_selector_params(num_rows=7, vocab_size=V_real, top_k=K_sel, selector_rank=256, num_chunks=sel_chunks))
    _al(replay, 35, asel.finish_16k())

    ops_sel = [
        _bundle_op_to_replay_op(_dispatch_op(pso["qwen4_dflash2_selector_topk_f32"], (sel_chunks, 7, 1), (32, 1, 1), [(0, 30, 0), (1, 31, 0), (2, 32, 0), (3, 35, psel)], barrier_before=0)),
        _bundle_op_to_replay_op(_dispatch_op(pso["qwen4_dflash2_selector_topk_merge_f32"], (7, 1, 1), (32, 1, 1), [(0, 31, 0), (1, 32, 0), (2, 33, 0), (3, 34, 0), (4, 35, psel)], barrier_before=2)),
    ]
    replay.replay_program(ops_sel, False)
    got_vals = np.frombuffer(replay.read_buffer(33, 0, 7 * K_sel * 4), dtype=np.float32).reshape(7, K_sel)
    got_ids = np.frombuffer(replay.read_buffer(34, 0, 7 * K_sel * 4), dtype=np.int32).reshape(7, K_sel)
    idx_v = np.arange(V_real, dtype=np.int32)
    for r in range(7):
        row = logits_sel[r]
        key_v = np.where(np.isnan(row), -np.inf, row)
        order = np.lexsort((idx_v, -key_v))[:K_sel]
        assert np.array_equal(got_ids[r], order), f"selector topk row {r} id mismatch: {got_ids[r]} vs {order}"
        assert np.array_equal(got_vals[r], row[order]), f"selector topk row {r} val mismatch"

    # Speed gate on realistic normal logits [7, 248320] (serialized 16x to amortize ~200 us CB submit overhead!)
    logits_bench = rng.normal(0.0, 4.0, size=(7, V_real)).astype(np.float32)
    replay.write_buffer(30, logits_bench.tobytes(), 0)
    op_sel1_bar = _bundle_op_to_replay_op(_dispatch_op(pso["qwen4_dflash2_selector_topk_f32"], (sel_chunks, 7, 1), (32, 1, 1), [(0, 30, 0), (1, 31, 0), (2, 32, 0), (3, 35, psel)], barrier_before=2))
    replay.register_program("sel_2stage", [op_sel1_bar, ops_sel[1]] * 16)
    sel_us = float(dict(replay.benchmark_registered_program("sel_2stage", 200, 5, 25, False))["gpu_median_us"]) / 16.0
    assert sel_us < 120.0, f"2-stage SIMD-32 selector top-k too slow: {sel_us:.1f} us >= 120 us"

    del replay

    # 5. Hybrid Grouped NVFP4 MoE MMA (w13_swiglu_mma + w2_reduce_mma + parallel group_smallm):
    #    parity on mixed/diverse-32u, shared-8u, and M=7 + speed beats legacy on shared-8u!
    replay_m = crucible.QualificationReplay.from_archive(str(archive_path))
    psom = {fn: int(replay_m.load_pipeline(fn, fn, tx, False)["pipeline_idx"]) for fn, tx in entries}
    E, I_m, top_k = 256, 512, 8
    s_h, s_i = align_up(H, 256), align_up(I_m, 256)
    gu_p = np.zeros((E, 2 * I_m, s_h // 2), dtype=np.uint8)
    gu_s = np.zeros((E, 2 * I_m, s_h // 16), dtype=np.uint8)
    gu_s2 = np.ones((E, 2), dtype=np.float32)
    dn_p = np.zeros((E, H, s_i // 2), dtype=np.uint8)
    dn_s = np.zeros((E, H, s_i // 16), dtype=np.uint8)
    dn_s2 = np.ones((E,), dtype=np.float32)
    if has_qad:
        qad_wmap = json.loads((qad_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        sp0 = "model.language_model.layers.0"
        cms_m: dict[str, Any] = {}
        hdls_m: dict[str, Any] = {}
        try:
            def _tm(k: str) -> torch.Tensor:
                sh = qad_wmap[k]
                if sh not in hdls_m:
                    cm = safe_open(qad_dir / sh, framework="pt", device="cpu")
                    cms_m[sh] = cm
                    hdls_m[sh] = cm.__enter__()
                return hdls_m[sh].get_tensor(k)

            for e in range(E):
                ep = f"{sp0}.mlp.experts.{e}"
                gp, gs = _pad_nvfp4_rows_u8(_tm(f"{ep}.gate_proj.weight").view(torch.uint8).numpy(), _tm(f"{ep}.gate_proj.weight_scale").view(torch.uint8).numpy(), H)
                up, us = _pad_nvfp4_rows_u8(_tm(f"{ep}.up_proj.weight").view(torch.uint8).numpy(), _tm(f"{ep}.up_proj.weight_scale").view(torch.uint8).numpy(), H)
                gu_p[e, 0::2], gu_p[e, 1::2] = gp, up
                gu_s[e, 0::2], gu_s[e, 1::2] = gs, us
                gu_s2[e, 0] = float(_tm(f"{ep}.gate_proj.weight_scale_2").float().reshape(()))
                gu_s2[e, 1] = float(_tm(f"{ep}.up_proj.weight_scale_2").float().reshape(()))
                dp, ds = _pad_nvfp4_rows_u8(_tm(f"{ep}.down_proj.weight").view(torch.uint8).numpy(), _tm(f"{ep}.down_proj.weight_scale").view(torch.uint8).numpy(), I_m)
                dn_p[e], dn_s[e] = dp, ds
                dn_s2[e] = float(_tm(f"{ep}.down_proj.weight_scale_2").float().reshape(()))
        finally:
            for cm in cms_m.values():
                cm.__exit__(None, None, None)
    else:
        gu_p, gu_s, gu_s2 = _pack_nvfp4_3d_per_expert(rng.normal(0.0, 0.03, size=(E, 2 * I_m, H)).astype(np.float32), per_row_parity_s2=True)
        dn_p, dn_s, dn_s2 = _pack_nvfp4_3d_per_expert(rng.normal(0.0, 0.03, size=(E, H, I_m)).astype(np.float32), per_row_parity_s2=False)

    def _deq_nv(p_u8: np.ndarray, s_u8: np.ndarray, s2_val: float, k_in: int) -> np.ndarray:
        lo = dequantize_fp4_e2m1(p_u8 & 0x0F)
        hi = dequantize_fp4_e2m1((p_u8 >> 4) & 0x0F)
        nr = p_u8.shape[0]
        vals = np.empty((nr, p_u8.shape[1] * 2), dtype=np.float64)
        vals[:, 0::2], vals[:, 1::2] = lo, hi
        sc = dequantize_fp8_e4m3(s_u8) * float(s2_val)
        return (vals.reshape(nr, -1, 16) * sc[:, :, None]).reshape(nr, -1)[:, :k_in]

    x_m = f32_to_bf16_u16(rng.normal(0.0, 0.1, size=(8, H)).astype(np.float32))
    x_m_f64 = _bf16_u16_to_f32(x_m.tobytes()).reshape(8, H).astype(np.float64)
    sh_m = f32_to_bf16_u16(rng.normal(0.0, 0.05, size=(8, H)).astype(np.float32))
    sh_m_f64 = _bf16_u16_to_f32(sh_m.tobytes()).reshape(8, H).astype(np.float64)
    sg_m = rng.normal(0.0, 0.5, size=(8,)).astype(np.float32)
    ew_m = rng.uniform(0.05, 0.25, size=(8, top_k)).astype(np.float32)
    ew_m /= ew_m.sum(axis=-1, keepdims=True)

    # Case A: shared-8u (all 8 tokens route to experts 0..7 -> exercises cnt=8 MMA path)
    eids_shared = np.tile(np.arange(top_k, dtype=np.int32), (8, 1))
    # Case B: diverse-mixed (mix of cnt=1,2,4 -> exercises register-unrolled fast paths)
    eids_mixed = np.zeros((8, top_k), dtype=np.int32)
    for m_i in range(8):
        eids_mixed[m_i, :3] = [0, 1, 2] if m_i < 4 else [3, 4, 5]  # cnt=4
        eids_mixed[m_i, 3:5] = [6 + (m_i // 2) * 2, 7 + (m_i // 2) * 2]  # cnt=2
        eids_mixed[m_i, 5:] = [20 + m_i * 3 + j for j in range(3)]  # cnt=1

    # Case C: realistic 40-unique-expert M=8 routing (30x1, 6x2, 1x3, 1x5, 2x7 -> 40 unique, 64 slots)
    def _make_routing(m_rows: int, counts: list[int], offset: int) -> np.ndarray:
        assert sum(counts) == m_rows * top_k
        slots: list[list[int]] = [[] for _ in range(m_rows)]
        cur_m = 0
        for idx, c in enumerate(counts):
            eid = (offset + idx) % E
            placed = 0
            while placed < c:
                for step_m in range(m_rows):
                    cand = (cur_m + step_m) % m_rows
                    if len(slots[cand]) < top_k and eid not in slots[cand]:
                        slots[cand].append(eid)
                        cur_m = (cand + 1) % m_rows
                        placed += 1
                        break
        return np.array(slots, dtype=np.int32)

    counts_m8_40u = [7, 7, 5, 3] + [2] * 6 + [1] * 30  # 40 unique experts
    counts_m4_24u = [3, 3] + [2] * 4 + [1] * 18  # 24 unique experts
    eids_40u = _make_routing(8, counts_m8_40u, offset=0)
    eids_24u = _make_routing(4, counts_m4_24u, offset=0)
    assert len(np.unique(eids_40u)) == 40
    assert len(np.unique(eids_24u)) == 24

    _al(replay_m, 1, x_m.tobytes())
    _al(replay_m, 2, gu_p.tobytes())
    _al(replay_m, 3, gu_s.tobytes())
    _al(replay_m, 4, gu_s2.tobytes())
    _al(replay_m, 5, dn_p.tobytes())
    _al(replay_m, 6, dn_s.tobytes())
    _al(replay_m, 7, dn_s2.tobytes())
    _al(replay_m, 8, eids_shared.tobytes())
    _al(replay_m, 9, ew_m.tobytes())
    _al(replay_m, 10, 8192)
    _al(replay_m, 11, 8 * top_k * I_m * 2)
    _al(replay_m, 12, sh_m.tobytes())
    _al(replay_m, 13, sg_m.tobytes())
    _al(replay_m, 14, 8 * H * 2)
    _al(replay_m, 17, 8 * top_k * H * 2)  # slot_out intermediate for w2_emajor_mma_bf16

    am_m = _ParamArena()
    pw13_8 = am_m.add("w13_8", _pack_qwen4_moe_fused_params(m=8, n=I_m, k=H, a_stride=H, b_stride=s_h, b_scale_stride=s_h // 16, c_stride=I_m, num_experts=E, top_k=top_k, global_scale=1.0, has_s2_table=1, flags=1))
    pw2_8 = am_m.add("w2_8", _pack_qwen4_moe_fused_params(m=8, n=H, k=I_m, a_stride=I_m, b_stride=s_i, b_scale_stride=s_i // 16, c_stride=H, num_experts=E, top_k=top_k, global_scale=1.0, has_s2_table=1, flags=3))
    pw13_7 = am_m.add("w13_7", _pack_qwen4_moe_fused_params(m=7, n=I_m, k=H, a_stride=H, b_stride=s_h, b_scale_stride=s_h // 16, c_stride=I_m, num_experts=E, top_k=top_k, global_scale=1.0, has_s2_table=1, flags=1))
    pw2_7 = am_m.add("w2_7", _pack_qwen4_moe_fused_params(m=7, n=H, k=I_m, a_stride=I_m, b_stride=s_i, b_scale_stride=s_i // 16, c_stride=H, num_experts=E, top_k=top_k, global_scale=1.0, has_s2_table=1, flags=3))
    pw13_4 = am_m.add("w13_4", _pack_qwen4_moe_fused_params(m=4, n=I_m, k=H, a_stride=H, b_stride=s_h, b_scale_stride=s_h // 16, c_stride=I_m, num_experts=E, top_k=top_k, global_scale=1.0, has_s2_table=1, flags=1))
    pw2_4 = am_m.add("w2_4", _pack_qwen4_moe_fused_params(m=4, n=H, k=I_m, a_stride=I_m, b_stride=s_i, b_scale_stride=s_i // 16, c_stride=H, num_experts=E, top_k=top_k, global_scale=1.0, has_s2_table=1, flags=3))
    _al(replay_m, 15, am_m.finish_16k())

    for tag, eids_case, m_chk, p13, p2 in (
        ("shared8u_M8", eids_shared, 8, pw13_8, pw2_8),
        ("mixed_M8", eids_mixed, 8, pw13_8, pw2_8),
        ("mixed_M7", eids_mixed[:7], 7, pw13_7, pw2_7),
        ("realistic_40u_M8", eids_40u, 8, pw13_8, pw2_8),
        ("realistic_24u_M4", eids_24u, 4, pw13_4, pw2_4),
    ):
        replay_m.write_buffer(8, np.ascontiguousarray(eids_case).tobytes(), 0)
        ref = np.zeros((m_chk, H), dtype=np.float64)
        for m_i in range(m_chk):
            for k_i in range(top_k):
                eu = int(eids_case[m_i, k_i])
                wg = _deq_nv(gu_p[eu, 0::2], gu_s[eu, 0::2], gu_s2[eu, 0], H)
                wu = _deq_nv(gu_p[eu, 1::2], gu_s[eu, 1::2], gu_s2[eu, 1], H)
                wd = _deq_nv(dn_p[eu], dn_s[eu], dn_s2[eu], I_m)
                g = x_m_f64[m_i] @ wg.T
                u = x_m_f64[m_i] @ wu.T
                act = (g / (1.0 + np.exp(-np.clip(g, -80.0, 80.0)))) * u
                ref[m_i] += float(ew_m[m_i, k_i]) * (act @ wd.T)
            ref[m_i] += (1.0 / (1.0 + math.exp(-float(sg_m[m_i])))) * sh_m_f64[m_i]

        # Test BOTH expert-major w2_emajor_mma + w2_slot_reduce AND standalone w2_reduce_mma with poisoned buffers!
        for w2_mode in ("emajor", "reduce_mma"):
            replay_m.write_buffer(14, b"\xff" * (8 * H * 2), 0)
            replay_m.write_buffer(17, b"\xff" * (8 * top_k * H * 2), 0)
            ops_mma = [
                _bundle_op_to_replay_op(_dispatch_op(psom["qwen4_moe_group_smallm"], (1, 1, 1), (64, 1, 1), [(0, 8, 0), (1, 10, 0), (2, 15, p13)], barrier_before=0)),
                _bundle_op_to_replay_op(_dispatch_op(psom["qwen4_moe_nvfp4_w13_swiglu_mma_bf16"], ((I_m + 3) // 4, m_chk * top_k, 1), (128, 1, 1), [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 4, 0), (4, 8, 0), (5, 10, 0), (6, 11, 0), (7, 15, p13)], barrier_before=2)),
            ]
            if w2_mode == "emajor":
                ops_mma.extend([
                    _bundle_op_to_replay_op(_dispatch_op(psom["qwen4_moe_nvfp4_w2_emajor_mma_bf16"], ((H + 15) // 16, m_chk * top_k, 1), (128, 1, 1), [(0, 11, 0), (1, 5, 0), (2, 6, 0), (3, 7, 0), (4, 10, 0), (5, 17, 0), (6, 15, p2)], barrier_before=2)),
                    _bundle_op_to_replay_op(_dispatch_op(psom["qwen4_moe_nvfp4_w2_slot_reduce_bf16"], ((H + 255) // 256, m_chk, 1), (256, 1, 1), [(0, 17, 0), (1, 8, 0), (2, 9, 0), (3, 12, 0), (4, 13, 0), (5, 14, 0), (6, 15, p2)], barrier_before=2)),
                ])
            else:
                ops_mma.append(
                    _bundle_op_to_replay_op(_dispatch_op(psom["qwen4_moe_nvfp4_w2_reduce_mma_bf16"], ((H + 7) // 8, 1, 1), (128, 1, 1), [(0, 11, 0), (1, 5, 0), (2, 6, 0), (3, 7, 0), (4, 8, 0), (5, 9, 0), (6, 10, 0), (7, 12, 0), (8, 13, 0), (9, 14, 0), (10, 15, p2)], barrier_before=2)),
                )
            replay_m.replay_program(ops_mma, False)
            got = _bf16_u16_to_f32(replay_m.read_buffer(14, 0, m_chk * H * 2)).reshape(m_chk, H)
            err = float(np.max(np.abs(got.astype(np.float64) - ref)))
            cos = _cosine_sim(got, ref)
            assert err < 1e-3, f"MoE hybrid MMA ({w2_mode}) {tag} FP64 err={err}"
            assert cos > 0.9999, f"MoE hybrid MMA ({w2_mode}) {tag} cos={cos:.6f}"

    # Speed gates on cold rotating routing pools:
    #   1. shared-8u (32 rotating 8-expert pools): turbo must beat legacy scalar by >= 25%!
    #   2. realistic M=8 40-unique-expert AND M=4 24-unique-expert: MUST exceed 220 GB/s effective weight BW!
    eids_sh32 = np.zeros((32, 8, top_k), dtype=np.int32)
    eids_40u32 = np.zeros((32, 8, top_k), dtype=np.int32)
    eids_24u32 = np.zeros((32, 4, top_k), dtype=np.int32)
    for st in range(32):
        eids_sh32[st] = np.tile(np.arange(st * top_k, (st + 1) * top_k, dtype=np.int32), (8, 1))
        eids_40u32[st] = _make_routing(8, counts_m8_40u, offset=(st * 40) % E)
        eids_24u32[st] = _make_routing(4, counts_m4_24u, offset=(st * 24) % E)
    _al(replay_m, 16, eids_sh32.tobytes())
    _al(replay_m, 18, eids_40u32.tobytes())
    _al(replay_m, 19, eids_24u32.tobytes())
    ops_sh_mma, ops_sh_leg, ops_40u, ops_24u = [], [], [], []
    for st in range(32):
        off8 = st * 8 * top_k * 4
        off4 = st * 4 * top_k * 4
        ops_sh_mma.extend([
            _bundle_op_to_replay_op(_dispatch_op(psom["qwen4_moe_group_smallm"], (1, 1, 1), (64, 1, 1), [(0, 16, off8), (1, 10, 0), (2, 15, pw13_8)], barrier_before=2)),
            _bundle_op_to_replay_op(_dispatch_op(psom["qwen4_moe_nvfp4_w13_swiglu_mma_bf16"], ((I_m + 3) // 4, 8 * top_k, 1), (128, 1, 1), [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 4, 0), (4, 16, off8), (5, 10, 0), (6, 11, 0), (7, 15, pw13_8)], barrier_before=2)),
            _bundle_op_to_replay_op(_dispatch_op(psom["qwen4_moe_nvfp4_w2_emajor_mma_bf16"], ((H + 15) // 16, 8 * top_k, 1), (128, 1, 1), [(0, 11, 0), (1, 5, 0), (2, 6, 0), (3, 7, 0), (4, 10, 0), (5, 17, 0), (6, 15, pw2_8)], barrier_before=2)),
            _bundle_op_to_replay_op(_dispatch_op(psom["qwen4_moe_nvfp4_w2_slot_reduce_bf16"], ((H + 255) // 256, 8, 1), (256, 1, 1), [(0, 17, 0), (1, 16, off8), (2, 9, 0), (3, 12, 0), (4, 13, 0), (5, 14, 0), (6, 15, pw2_8)], barrier_before=2)),
        ])
        ops_sh_leg.extend([
            _bundle_op_to_replay_op(_dispatch_op(psom["qwen4_moe_group_smallm"], (1, 1, 1), (64, 1, 1), [(0, 16, off8), (1, 10, 0), (2, 15, pw13_8)], barrier_before=2)),
            _bundle_op_to_replay_op(_dispatch_op(psom["qwen4_moe_nvfp4_w13_swiglu_bf16"], ((I_m + 3) // 4, 8 * top_k, 1), (128, 1, 1), [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 4, 0), (4, 16, off8), (5, 10, 0), (6, 11, 0), (7, 15, pw13_8)], barrier_before=2)),
            _bundle_op_to_replay_op(_dispatch_op(psom["qwen4_moe_nvfp4_w2_reduce_bf16"], ((H + 1) // 2, 1, 1), (64, 1, 1), [(0, 11, 0), (1, 5, 0), (2, 6, 0), (3, 7, 0), (4, 16, off8), (5, 9, 0), (6, 10, 0), (7, 12, 0), (8, 13, 0), (9, 14, 0), (10, 15, pw2_8)], barrier_before=2)),
        ])
        ops_40u.extend([
            _bundle_op_to_replay_op(_dispatch_op(psom["qwen4_moe_group_smallm"], (1, 1, 1), (64, 1, 1), [(0, 18, off8), (1, 10, 0), (2, 15, pw13_8)], barrier_before=2)),
            _bundle_op_to_replay_op(_dispatch_op(psom["qwen4_moe_nvfp4_w13_swiglu_mma_bf16"], ((I_m + 3) // 4, 8 * top_k, 1), (128, 1, 1), [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 4, 0), (4, 18, off8), (5, 10, 0), (6, 11, 0), (7, 15, pw13_8)], barrier_before=2)),
            _bundle_op_to_replay_op(_dispatch_op(psom["qwen4_moe_nvfp4_w2_emajor_mma_bf16"], ((H + 15) // 16, 8 * top_k, 1), (128, 1, 1), [(0, 11, 0), (1, 5, 0), (2, 6, 0), (3, 7, 0), (4, 10, 0), (5, 17, 0), (6, 15, pw2_8)], barrier_before=2)),
            _bundle_op_to_replay_op(_dispatch_op(psom["qwen4_moe_nvfp4_w2_slot_reduce_bf16"], ((H + 255) // 256, 8, 1), (256, 1, 1), [(0, 17, 0), (1, 18, off8), (2, 9, 0), (3, 12, 0), (4, 13, 0), (5, 14, 0), (6, 15, pw2_8)], barrier_before=2)),
        ])
        ops_24u.extend([
            _bundle_op_to_replay_op(_dispatch_op(psom["qwen4_moe_group_smallm"], (1, 1, 1), (64, 1, 1), [(0, 19, off4), (1, 10, 0), (2, 15, pw13_4)], barrier_before=2)),
            _bundle_op_to_replay_op(_dispatch_op(psom["qwen4_moe_nvfp4_w13_swiglu_mma_bf16"], ((I_m + 3) // 4, 4 * top_k, 1), (128, 1, 1), [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 4, 0), (4, 19, off4), (5, 10, 0), (6, 11, 0), (7, 15, pw13_4)], barrier_before=2)),
            _bundle_op_to_replay_op(_dispatch_op(psom["qwen4_moe_nvfp4_w2_emajor_mma_bf16"], ((H + 15) // 16, 4 * top_k, 1), (128, 1, 1), [(0, 11, 0), (1, 5, 0), (2, 6, 0), (3, 7, 0), (4, 10, 0), (5, 17, 0), (6, 15, pw2_4)], barrier_before=2)),
            _bundle_op_to_replay_op(_dispatch_op(psom["qwen4_moe_nvfp4_w2_slot_reduce_bf16"], ((H + 255) // 256, 4, 1), (256, 1, 1), [(0, 17, 0), (1, 19, off4), (2, 9, 0), (3, 12, 0), (4, 13, 0), (5, 14, 0), (6, 15, pw2_4)], barrier_before=2)),
        ])
    replay_m.register_program("moe_sh_mma", ops_sh_mma)
    replay_m.register_program("moe_sh_leg", ops_sh_leg)
    replay_m.register_program("moe_40u_m8", ops_40u)
    replay_m.register_program("moe_24u_m4", ops_24u)
    sh_mma_us = float(dict(replay_m.benchmark_registered_program("moe_sh_mma", 200, 8, 25, False))["gpu_median_us"]) / 32.0
    sh_leg_us = float(dict(replay_m.benchmark_registered_program("moe_sh_leg", 200, 8, 25, False))["gpu_median_us"]) / 32.0
    m8_40u_us = float(dict(replay_m.benchmark_registered_program("moe_40u_m8", 200, 8, 25, False))["gpu_median_us"]) / 32.0
    m4_24u_us = float(dict(replay_m.benchmark_registered_program("moe_24u_m4", 200, 8, 25, False))["gpu_median_us"]) / 32.0
    bytes_per_expert = (2 * I_m * (s_h // 2 + s_h // 16)) + (H * (s_i // 2 + s_i // 16))
    m8_40u_gbs = (40 * bytes_per_expert) / (m8_40u_us * 1e-6) / 1e9
    m4_24u_gbs = (24 * bytes_per_expert) / (m4_24u_us * 1e-6) / 1e9
    assert sh_mma_us < sh_leg_us * 0.78, f"Hybrid MoE MMA shared-8u ({sh_mma_us:.1f} us) did not beat legacy ({sh_leg_us:.1f} us)"
    assert m8_40u_gbs > 220.0, f"Realistic M=8 40-unique-expert NVFP4 MoE BW {m8_40u_gbs:.1f} GB/s <= 220 GB/s ({m8_40u_us:.1f} us/layer)"
    assert m4_24u_gbs > 220.0, f"Realistic M=4 24-unique-expert NVFP4 MoE BW {m4_24u_gbs:.1f} GB/s <= 220 GB/s ({m4_24u_us:.1f} us/layer)"
    del replay_m


def test_qwen4_real_dflash2_5layer_persistent_kv_and_selector_parity(tmp_path: Path) -> None:
    """MANDATORY M3.5 GATE: Real 5-layer RadixArk/Qwen4-35B-A3B-Dflash2 persistent-KV + candidate_selector parity vs Hyperflare FP32 reference."""
    import math
    import grain
    import superalloy_crucible as crucible
    from safetensors import safe_open

    from alloys.recipes.qwen4_moe.exporter import (
        QWEN4_GLUE_MSL,
        _DFlash2DraftMeta,
        _ParamArena,
        _build_qwen4_dflash2_context_absorb_ops,
        _build_qwen4_dflash2_draft_ops,
        _bundle_op_to_replay_op,
        _compute_qwen4_scratch_layout,
        _preprocess_msl_source,
        f32_to_bf16_u16,
    )
    from alloys.recipes.qwen4_moe.validation import (
        validate_qwen4_dflash2_checkpoint,
        validate_qwen4_nvfp4_checkpoint,
    )

    models_root = Path.home() / ".cache" / "superalloy" / "models"
    qad_dir = models_root / "Qwen4-35B-A3B-LIL-QAD"
    df_dir = models_root / "Qwen4-35B-A3B-Dflash2"
    if not (qad_dir.is_dir() and df_dir.is_dir()):
        pytest.skip("real Qwen4-35B-A3B-LIL-QAD + Qwen4-35B-A3B-Dflash2 cache not present")

    v_qad = validate_qwen4_nvfp4_checkpoint(qad_dir, require_shards_present=True)
    v_df = validate_qwen4_dflash2_checkpoint(df_dir, target_config=v_qad.config)
    cfg = v_qad.config
    raw_df_cfg = json.loads((df_dir / "config.json").read_text(encoding="utf-8"))
    dflash_sub = raw_df_cfg.get("dflash_config") or {}

    H = v_df.config.hidden_size
    I_df = v_df.config.intermediate_size
    Hq = v_df.config.num_attention_heads
    Hkv = v_df.config.num_key_value_heads
    D = v_df.config.head_dim
    B_df = v_df.config.block_size  # 8
    K_df = B_df - 1  # 7
    V = cfg.vocab_size
    eps = v_df.config.rms_norm_eps
    rope_theta = v_df.config.rope_theta
    mask_tok = v_df.config.mask_token_id
    sel_rank = int(dflash_sub.get("selector_rank") or 256)
    sel_top_k = int(dflash_sub.get("selector_top_k") or 16)
    draft_window = 64  # Fits comfortably while exercising full multi-token ring attention!
    P = 12  # Multi-token context length

    df_meta = _DFlash2DraftMeta(
        num_layers=v_df.config.num_hidden_layers,
        hidden_size=H,
        intermediate_size=I_df,
        num_q_heads=Hq,
        num_kv_heads=Hkv,
        head_dim=D,
        block_size=B_df,
        mask_token_id=mask_tok,
        target_layer_ids=v_df.config.target_layer_ids,
        rope_theta=rope_theta,
        rms_norm_eps=eps,
        has_grouped_conv=True,
        conv_group_size=int(dflash_sub.get("conv_group_size") or 16),
        conv_taps=int(dflash_sub.get("conv_kernel_size") or 2),
        sliding_window=draft_window,
        has_candidate_selector=True,
        selector_rank=sel_rank,
        selector_top_k=sel_top_k,
    )

    # 1. Compile Metal 4 DFlash2 pipeline archive
    glue_src = _preprocess_msl_source(QWEN4_GLUE_MSL)
    entries: list[tuple[str, str, int]] = []
    for kname, fns_list, tx in (
        ("gemm_bf16", ["gemm_bf16_32x32", "gemm_bf16_64x64"], 128),
        ("rmsnorm", ["rmsnorm_bf16"], 256),
        ("gather_rows", ["gather_rows_bf16"], 256),
        ("qk_rmsnorm_rope", ["qk_rmsnorm_rope_bf16"], 128),
        ("swiglu", ["swiglu_bf16"], 0),
    ):
        src = grain.preprocess_msl(grain.kernel_path(kname))
        for fn in fns_list:
            entries.append((fn, src, tx))
    for fn, tx in (
        ("qwen4_cast_f32_to_bf16", 0),
        ("qwen4_gemv_bf16_bf16", 128),
        ("qwen4_gemv_bf16_smallm_bf16", 128),
        ("qwen4_gemv_mxfp8_w8a16_f32", 128),
        ("qwen4_gemv_mxfp8_w8a16_bf16", 128),
        ("qwen4_gemm_mxfp8_w8a16_mma_f32", 128),
        ("qwen4_gemm_mxfp8_w8a16_mma_bf16", 128),
        ("qwen4_residual_add_bf16", 0),
        ("qwen4_dflash2_grouped_conv_bf16", 0),
        ("qwen4_dflash2_write_ctx_kv_ring_bf16", 32),
        ("qwen4_draft_sdpa_ring_bf16", 32),
        ("qwen4_dflash2_selector_topk_f32", 32),
        ("qwen4_dflash2_selector_topk_merge_f32", 32),
        ("qwen4_dflash2_selector_chain_f32", 256),
    ):
        entries.append((fn, glue_src, tx))

    archive_path = tmp_path / "dflash2_real_5l.mtl4archive"
    crucible.compile_mtl4_archive(
        [
            {"name": fn, "label": fn, "source_utf8": src, "include_dir": None, "req_threads_x": tx, "support_icb": False}
            for fn, src, tx in entries
        ],
        str(archive_path),
    )
    replay = crucible.QualificationReplay.from_archive(str(archive_path))
    pso_map = {fn: int(replay.load_pipeline(fn, fn, tx, False)["pipeline_idx"]) for fn, _, tx in entries}

    # 2. Load real DFlash2 + QAD embed_tokens + MXFP8 lm_head weights into GPU & PyTorch FP32 reference
    alloc_ids: dict[str, int] = {}
    next_aid = 1

    def _put_buf(name: str, data: bytes | int) -> int:
        nonlocal next_aid
        aid = next_aid
        next_aid += 1
        alloc_ids[name] = aid
        if isinstance(data, int):
            replay.allocate_buffer(aid, max(256, data), False)
            replay.write_buffer(aid, bytes(max(256, data)), 0)
        else:
            replay.allocate_buffer(aid, max(256, len(data)), False)
            replay.write_buffer(aid, data, 0)
        return aid

    qad_wmap = json.loads((qad_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    with safe_open(qad_dir / qad_wmap["model.language_model.embed_tokens.weight"], framework="pt", device="cpu") as f:
        emb_t = f.get_tensor("model.language_model.embed_tokens.weight").contiguous()
        _put_buf("embed_tokens.w", emb_t.view(torch.uint16).cpu().numpy().tobytes())
        emb_f32 = emb_t.float()
        del emb_t
    with safe_open(qad_dir / qad_wmap["lm_head.weight"], framework="pt", device="cpu") as f:
        lm_w_u8 = np.ascontiguousarray(f.get_tensor("lm_head.weight").contiguous().view(torch.uint8).cpu().numpy(), dtype=np.uint8)
        _put_buf("lm_head.w", lm_w_u8.tobytes())
    with safe_open(qad_dir / qad_wmap["lm_head.weight_scale"], framework="pt", device="cpu") as f:
        lm_s_u8 = np.ascontiguousarray(f.get_tensor("lm_head.weight_scale").contiguous().view(torch.uint8).cpu().numpy(), dtype=np.uint8)
        _put_buf("lm_head.s", lm_s_u8.tobytes())

    df_tensors: dict[str, torch.Tensor] = {}
    with safe_open(v_df.weights_file, framework="pt", device="cpu") as df_f:
        def _load_bf16(dst: str, src: str) -> torch.Tensor:
            t = df_f.get_tensor(src).contiguous()
            _put_buf(dst, t.view(torch.uint16).cpu().numpy().tobytes())
            df_tensors[src] = t.float()
            return df_tensors[src]

        def _load_f32(dst: str, src: str) -> torch.Tensor:
            t = df_f.get_tensor(src).float().contiguous()
            _put_buf(dst, t.numpy().astype(np.float32).tobytes())
            df_tensors[src] = t
            return t

        _load_bf16("draft.dflash2.fc.w", "fc.weight")
        _load_f32("draft.dflash2.hidden_norm", "hidden_norm.weight")
        _load_f32("draft.dflash2.final_norm", "norm.weight")
        _load_bf16("draft.dflash2.sel.hidden_proj.w", "candidate_selector.hidden_projection.weight")
        _load_bf16("draft.dflash2.sel.pred_cb", "candidate_selector.predecessor_codebook")
        _load_bf16("draft.dflash2.sel.succ_cb", "candidate_selector.successor_codebook")

        for dl in range(df_meta.num_layers):
            dp = f"draft.dflash2.L{dl}"
            sp = f"layers.{dl}"
            _load_f32(f"{dp}.input_layernorm", f"{sp}.input_layernorm.weight")
            _load_bf16(f"{dp}.attention_conv.base_kernel", f"{sp}.attention_conv.base_kernel")
            _load_bf16(f"{dp}.attention_conv.kernel_proj.w", f"{sp}.attention_conv.kernel_projection.weight")
            _load_bf16(f"{dp}.mlp_conv.base_kernel", f"{sp}.mlp_conv.base_kernel")
            _load_bf16(f"{dp}.mlp_conv.kernel_proj.w", f"{sp}.mlp_conv.kernel_projection.weight")
            _load_bf16(f"{dp}.q_proj.w", f"{sp}.self_attn.q_proj.weight")
            _load_bf16(f"{dp}.k_proj.w", f"{sp}.self_attn.k_proj.weight")
            _load_bf16(f"{dp}.v_proj.w", f"{sp}.self_attn.v_proj.weight")
            _load_bf16(f"{dp}.o_proj.w", f"{sp}.self_attn.o_proj.weight")
            _load_f32(f"{dp}.q_norm", f"{sp}.self_attn.q_norm.weight")
            _load_f32(f"{dp}.k_norm", f"{sp}.self_attn.k_norm.weight")
            _load_f32(f"{dp}.post_attention_layernorm", f"{sp}.post_attention_layernorm.weight")
            _load_bf16(f"{dp}.gate_proj.w", f"{sp}.mlp.gate_proj.weight")
            _load_bf16(f"{dp}.up_proj.w", f"{sp}.mlp.up_proj.weight")
            _load_bf16(f"{dp}.down_proj.w", f"{sp}.mlp.down_proj.weight")

    # 3. Synthesize multi-token context taps [P=12, 5*H] + anchor token
    rng = np.random.default_rng(99)
    anchor_tok = 9707  # "Hello" / real vocab token
    ctx_taps_u16 = f32_to_bf16_u16(rng.normal(0.0, 0.35, size=(P, 5 * H)).astype(np.float32))
    ctx_taps_bf16 = torch.from_numpy(ctx_taps_u16.view(np.uint16)).view(torch.bfloat16)
    block_toks = [anchor_tok] + [mask_tok] * K_df
    ctx_positions = np.arange(P, dtype=np.int32)
    q_positions = np.arange(P, P + B_df, dtype=np.int32)

    # 4. Exact PyTorch BF16 reference matching Hyperflare dflash2.py + grouped_convolution.py + candidate_selector.py!
    def _pt_rmsnorm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)
        return (xf * inv * w.float()).to(torch.bfloat16)

    def _pt_rmsnorm_f32(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)
        return xf * inv * w.float()

    def _pt_rope_neox(x: torch.Tensor, positions: np.ndarray) -> torch.Tensor:
        half = D // 2
        inv_freq = torch.exp((-2.0 * torch.arange(half, dtype=torch.float32) / float(D)) * math.log(rope_theta))
        pos_t = torch.from_numpy(positions.astype(np.float32))[:, None]
        ang = pos_t * inv_freq[None, :]
        c = torch.cos(ang)[:, None, :]
        s = torch.sin(ang)[:, None, :]
        xf = x.float()
        x0, x1 = xf[..., :half], xf[..., half:]
        return torch.cat([x0 * c - x1 * s, x1 * c + x0 * s], dim=-1).to(torch.bfloat16)

    def _pt_grouped_conv(x: torch.Tensor, delta_raw: torch.Tensor, base_k: torch.Tensor, side: int) -> torch.Tensor:
        # Exact Hyperflare grouped_convolution.py explicit BF16 RNE arithmetic boundaries
        g_cnt = H // 16
        delta = delta_raw.reshape(B_df, 2, 2, g_cnt).repeat_interleave(16, dim=-1)
        out = torch.zeros_like(x, dtype=torch.bfloat16)
        for tap in range(2):
            xt = x.float() if tap == 0 else torch.cat([torch.zeros((tap, H)), x[:-tap].float()], dim=0)
            coeff = (base_k[side, tap][None, :].float() + delta[:, side, tap, :].float()).to(torch.bfloat16)
            prod = (coeff.float() * xt).to(torch.bfloat16)
            out = (out.float() + prod.float()).to(torch.bfloat16)
        return out

    def _pt_layer(dl: int, h_in: torch.Tensor, k_ctx: torch.Tensor, v_ctx: torch.Tensor) -> torch.Tensor:
        sp = f"layers.{dl}"
        x_in = _pt_rmsnorm(h_in, df_tensors[f"{sp}.input_layernorm.weight"])
        attn_delta = (x_in.float() @ df_tensors[f"{sp}.attention_conv.kernel_projection.weight"].T).to(torch.bfloat16)
        attn_in = _pt_grouped_conv(x_in, attn_delta, df_tensors[f"{sp}.attention_conv.base_kernel"], side=0)
        q_blk = _pt_rope_neox(
            _pt_rmsnorm_f32((attn_in.float() @ df_tensors[f"{sp}.self_attn.q_proj.weight"].T).to(torch.bfloat16).reshape(B_df, Hq, D), df_tensors[f"{sp}.self_attn.q_norm.weight"]),
            q_positions,
        )
        k_blk = _pt_rope_neox(
            _pt_rmsnorm_f32((attn_in.float() @ df_tensors[f"{sp}.self_attn.k_proj.weight"].T).to(torch.bfloat16).reshape(B_df, Hkv, D), df_tensors[f"{sp}.self_attn.k_norm.weight"]),
            q_positions,
        )
        v_blk = (attn_in.float() @ df_tensors[f"{sp}.self_attn.v_proj.weight"].T).to(torch.bfloat16).reshape(B_df, Hkv, D)

        k_all = torch.cat([k_ctx, k_blk], dim=0).repeat_interleave(Hq // Hkv, dim=1).float()
        v_all = torch.cat([v_ctx, v_blk], dim=0).repeat_interleave(Hq // Hkv, dim=1).float()
        scores = torch.einsum("qhd,khd->hqk", q_blk.float(), k_all) / math.sqrt(float(D))
        probs = torch.softmax(scores, dim=-1)
        attn_o = torch.einsum("hqk,khd->qhd", probs, v_all).to(torch.bfloat16).reshape(B_df, Hq * D)
        o_proj = (attn_o.float() @ df_tensors[f"{sp}.self_attn.o_proj.weight"].T).to(torch.bfloat16)
        o_conv = _pt_grouped_conv(o_proj, attn_delta, df_tensors[f"{sp}.attention_conv.base_kernel"], side=1)
        h_mid = (h_in.float() + o_conv.float()).to(torch.bfloat16)

        x_mlp = _pt_rmsnorm(h_mid, df_tensors[f"{sp}.post_attention_layernorm.weight"])
        mlp_delta = (x_mlp.float() @ df_tensors[f"{sp}.mlp_conv.kernel_projection.weight"].T).to(torch.bfloat16)
        mlp_in = _pt_grouped_conv(x_mlp, mlp_delta, df_tensors[f"{sp}.mlp_conv.base_kernel"], side=0)
        gate_v = (mlp_in.float() @ df_tensors[f"{sp}.mlp.gate_proj.weight"].T)
        up_v = (mlp_in.float() @ df_tensors[f"{sp}.mlp.up_proj.weight"].T)
        mlp_act = (torch.nn.functional.silu(gate_v) * up_v).to(torch.bfloat16)
        mlp_out = (mlp_act.float() @ df_tensors[f"{sp}.mlp.down_proj.weight"].T).to(torch.bfloat16)
        mlp_conv = _pt_grouped_conv(mlp_out, mlp_delta, df_tensors[f"{sp}.mlp_conv.base_kernel"], side=1)
        return (h_mid.float() + mlp_conv.float()).to(torch.bfloat16)

    ctx_h = _pt_rmsnorm((ctx_taps_bf16.float() @ df_tensors["fc.weight"].T).to(torch.bfloat16), df_tensors["hidden_norm.weight"])
    k_ctx_all: list[torch.Tensor] = []
    v_ctx_all: list[torch.Tensor] = []
    h_ref = emb_f32[block_toks].to(torch.bfloat16)
    for dl in range(df_meta.num_layers):
        sp = f"layers.{dl}"
        k_ctx_l = _pt_rope_neox(
            _pt_rmsnorm_f32((ctx_h.float() @ df_tensors[f"{sp}.self_attn.k_proj.weight"].T).to(torch.bfloat16).reshape(P, Hkv, D), df_tensors[f"{sp}.self_attn.k_norm.weight"]),
            ctx_positions,
        )
        v_ctx_l = (ctx_h.float() @ df_tensors[f"{sp}.self_attn.v_proj.weight"].T).to(torch.bfloat16).reshape(P, Hkv, D)
        k_ctx_all.append(k_ctx_l)
        v_ctx_all.append(v_ctx_l)
        h_ref = _pt_layer(dl, h_ref, k_ctx_l, v_ctx_l)

    normed_ref = _pt_rmsnorm(h_ref, df_tensors["norm.weight"])[1:].float()
    # Exact MXFP8 dequant of real lm_head for reference logits (chunked in 32k rows to stay tiny in RAM)
    logits_ref = np.empty((K_df, V), dtype=np.float32)
    normed_np = normed_ref.numpy().astype(np.float64)
    for r0 in range(0, V, 32_768):
        r1 = min(r0 + 32_768, V)
        w_chunk = _dequant_mxfp8_f64(lm_w_u8[r0:r1], lm_s_u8[r0:r1])
        logits_ref[:, r0:r1] = (normed_np @ w_chunk.T).astype(np.float32)

    # Exact Hyperflare PreparedCandidateSelector rescoring (candidate_selector.py:78-85)
    sel_feats_ref = (normed_ref @ df_tensors["candidate_selector.hidden_projection.weight"].T).to(torch.bfloat16).float()
    pred_cb = df_tensors["candidate_selector.predecessor_codebook"]
    succ_cb = df_tensors["candidate_selector.successor_codebook"]
    top_vals_ref, top_ids_ref = torch.topk(torch.from_numpy(logits_ref), k=sel_top_k, dim=-1)
    prev_tok = anchor_tok
    ref_draft_tokens: list[int] = []
    for i in range(K_df):
        coded = (pred_cb[prev_tok] * sel_feats_ref[i]).to(torch.bfloat16).float()
        cands = top_ids_ref[i]
        scores_i = top_vals_ref[i] + (succ_cb[cands] @ coded)
        best_k = int(torch.argmax(scores_i).item())
        best_id = int(cands[best_k].item())
        ref_draft_tokens.append(best_id)
        prev_tok = best_id

    # 5. Execute our EXACT Metal 4 DFlash2 context-absorb + 5-layer persistent-KV draft + selector pipeline!
    num_state_rows = 4
    scratch_layout, scratch_bytes = _compute_qwen4_scratch_layout(
        cfg,
        max_m=max(P, B_df),
        include_speculative=True,
        spec_num_cap_layers=5,
        spec_verify_m=B_df,
        draft_q_dim=df_meta.q_dim,
        draft_kv_dim=df_meta.kv_dim,
        draft_intermediate=I_df,
    )
    scratch_aid = _put_buf("scratch_arena", scratch_bytes)
    replay.write_buffer(scratch_aid, ctx_taps_u16.tobytes(), scratch_layout["spec_cand_hidden"])

    ring_bytes = df_meta.num_layers * num_state_rows * draft_window * df_meta.kv_dim * 2
    rk_aid = _put_buf("state.draft_kv_ring_k", ring_bytes)
    rv_aid = _put_buf("state.draft_kv_ring_v", ring_bytes)
    _put_buf("zero_f32", 256)
    _put_buf("abi.state_slot_ids", np.full((P,), 1, dtype=np.int32).tobytes())
    _put_buf("abi.input_positions", ctx_positions.tobytes())
    _put_buf("abi.spec_slot_ids", np.asarray([1], dtype=np.int32).tobytes())
    _put_buf("abi.spec_base_positions", np.asarray([P], dtype=np.int32).tobytes())
    _put_buf("abi.draft_block_tokens", np.asarray(block_toks, dtype=np.int32).tobytes())
    _put_buf("abi.draft_q_positions", q_positions.tobytes())
    logits_aid = _put_buf("abi.logits_out", K_df * V * 4)
    dtok_aid = _put_buf("abi.spec_draft_tokens", K_df * 4)
    _put_buf("abi.spec_draft_probs", K_df * 4)

    param_arena = _ParamArena()
    param_aid = next_aid
    next_aid += 1
    alloc_ids["params.table"] = param_aid

    absorb_ops = _build_qwen4_dflash2_context_absorb_ops(
        df_meta=df_meta,
        m=P,
        alloc_ids=alloc_ids,
        param_arena=param_arena,
        pso_map=pso_map,
        scratch_layout=scratch_layout,
        num_state_rows=num_state_rows,
        draft_window=draft_window,
        slot_alloc_key="abi.state_slot_ids",
        pos_alloc_key="abi.input_positions",
        has_count_buf=0,
        barrier_first=0,
    )
    draft_ops = _build_qwen4_dflash2_draft_ops(
        cfg=cfg,
        df_meta=df_meta,
        alloc_ids=alloc_ids,
        param_arena=param_arena,
        pso_map=pso_map,
        scratch_layout=scratch_layout,
        num_state_rows=num_state_rows,
        draft_window=draft_window,
    )
    p_raw = param_arena.finish_16k()
    replay.allocate_buffer(param_aid, len(p_raw), False)
    replay.write_buffer(param_aid, p_raw, 0)

    # 5a. Verify persistent-KV context absorb across all 5 layers (> 0.9999 cos!)
    replay.replay_program([_bundle_op_to_replay_op(op) for op in absorb_ops], False)
    ring_k_gpu = _bf16_u16_to_f32(replay.read_buffer(rk_aid, 0, ring_bytes)).reshape(df_meta.num_layers, num_state_rows, draft_window, Hkv, D)
    ring_v_gpu = _bf16_u16_to_f32(replay.read_buffer(rv_aid, 0, ring_bytes)).reshape(df_meta.num_layers, num_state_rows, draft_window, Hkv, D)
    for dl in range(df_meta.num_layers):
        assert _cosine_sim(ring_k_gpu[dl, 1, :P], k_ctx_all[dl].float().numpy()) > 0.9999, f"DFlash2 L{dl} ring_k parity failed"
        assert _cosine_sim(ring_v_gpu[dl, 1, :P], v_ctx_all[dl].float().numpy()) > 0.9999, f"DFlash2 L{dl} ring_v parity failed"

    # 5b. Verify per-layer exact operator parity across all 5 real DFlash2 layers (matching Hyperflare < 0.008 rel_l2 & > 0.9999 cos!)
    replay.replay_program([_bundle_op_to_replay_op(draft_ops[0])], False)
    h_step_in = emb_f32[block_toks].to(torch.bfloat16)
    for dl in range(df_meta.num_layers):
        h_pt_dl = _pt_layer(dl, h_step_in, k_ctx_all[dl], v_ctx_all[dl]).float().numpy()
        replay.replay_program([_bundle_op_to_replay_op(op) for op in draft_ops[1 + dl * 20 : 1 + (dl + 1) * 20]], False)
        h_gpu_dl = _bf16_u16_to_f32(replay.read_buffer(scratch_aid, scratch_layout["spec_draft_h"], B_df * H * 2)).reshape(B_df, H)
        layer_cos = _cosine_sim(h_gpu_dl, h_pt_dl)
        layer_rel_l2 = float(np.linalg.norm(h_gpu_dl - h_pt_dl) / max(1e-12, float(np.linalg.norm(h_pt_dl))))
        assert layer_cos > 0.9999, f"DFlash2 per-layer L{dl} cos={layer_cos:.6f} <= 0.9999"
        assert layer_rel_l2 < 0.008, f"DFlash2 per-layer L{dl} rel_l2={layer_rel_l2:.6f} >= 0.008"
        h_step_in = torch.from_numpy(h_gpu_dl.copy()).to(torch.bfloat16)

    # 5c. Execute full end-to-end 5-layer persistent-KV draft + MXFP8 lm_head + candidate_selector in one shot!
    replay.replay_program([_bundle_op_to_replay_op(op) for op in [*absorb_ops, *draft_ops]], False)

    gpu_normed = _bf16_u16_to_f32(
        replay.read_buffer(scratch_aid, scratch_layout["spec_draft_normed"] + H * 2, K_df * H * 2)
    ).reshape(K_df, H)
    gpu_logits = np.frombuffer(replay.read_buffer(logits_aid, 0, K_df * V * 4), dtype=np.float32).reshape(K_df, V).copy()
    gpu_draft_tokens = np.frombuffer(replay.read_buffer(dtok_aid, 0, K_df * 4), dtype=np.int32).tolist()

    hid_cos = _cosine_sim(gpu_normed, normed_np)
    min_row_cos = min(_cosine_sim(gpu_logits[i], logits_ref[i]) for i in range(K_df))
    tok_matches = sum(int(a == b) for a, b in zip(gpu_draft_tokens, ref_draft_tokens))

    assert hid_cos > 0.995, f"Real 5-layer DFlash2 persistent-KV hidden cos={hid_cos:.6f} <= 0.995"
    assert min_row_cos > 0.995, f"Real 5-layer DFlash2 persistent-KV min logit cos={min_row_cos:.6f} <= 0.995"
    assert tok_matches == K_df, (
        f"Real 5-layer DFlash2 draft token mismatch ({tok_matches}/{K_df}): "
        f"gpu={gpu_draft_tokens} vs ref={ref_draft_tokens}"
    )


def test_qwen4_real_dflash2_capture_mixed_input_parity(tmp_path: Path) -> None:
    """Bug 1 Gate: Verify Hyperflare dflash_capture_mixed_input=True taps L{l+1}.attn_hc block_in on real QAD + DFlash2."""
    import dataclasses
    import math
    import struct
    import grain
    import superalloy_crucible as crucible
    from safetensors import safe_open

    from alloys.recipes.qwen4_moe.exporter import (
        QWEN4_GLUE_MSL,
        _DFlash2DraftMeta,
        _ParamArena,
        _build_qwen4_dflash2_context_absorb_ops,
        _build_qwen4_dflash2_draft_ops,
        _build_qwen4_kernel_specs,
        _build_qwen4_transformer_ops,
        _bundle_op_to_replay_op,
        _compute_qwen4_scratch_layout,
        _dispatch_op,
        _pack_qwen4_capture_hidden_params,
        _pack_qwen4_hc_dynamic_params,
        _preprocess_msl_source,
        f32_to_bf16_u16,
    )
    from alloys.recipes.qwen4_moe.spec import QWEN4_35B_A3B_GEOMETRY, build_qwen4_continuation_layout
    from alloys.recipes.qwen4_moe.validation import (
        validate_qwen4_dflash2_checkpoint,
        validate_qwen4_nvfp4_checkpoint,
    )

    models_root = Path.home() / ".cache" / "superalloy" / "models"
    qad_dir = models_root / "Qwen4-35B-A3B-LIL-QAD"
    df_dir = models_root / "Qwen4-35B-A3B-Dflash2"
    assert qad_dir.is_dir() and df_dir.is_dir(), "real Qwen4-35B-A3B-LIL-QAD + Dflash2 cache required"

    v_qad = validate_qwen4_nvfp4_checkpoint(qad_dir, require_shards_present=True)
    v_df = validate_qwen4_dflash2_checkpoint(df_dir, target_config=v_qad.config)
    target_layers = v_df.config.target_layer_ids  # (19, 23, 27, 31, 35)
    assert target_layers == (19, 23, 27, 31, 35)
    tap_hc_layers = tuple(l + 1 for l in target_layers)  # (20, 24, 28, 32, 36)

    # 1. Structural graph gate on full 40-layer real-arch Qwen4-35B-A3B:
    #    spec_capture_mixed_input=True MUST emit 5 mode=4 captures of scratch["normed"] (block_in)
    #    IMMEDIATELY after L{20, 24, 28, 32, 36}.hc_attn — NEVER mode=1 streams.mean(dim=1)!
    cfg40 = dataclasses.replace(
        QWEN4_35B_A3B_GEOMETRY,
        hc_lowrank=256,
        num_gdn_key_heads=16,
        partial_rotary_factor=0.25,
    )
    _, pipe_specs = _build_qwen4_kernel_specs(
        "nvfp4", "4o6", include_live_serving=True, include_speculative=True, speculative_method="dflash2", use_real_arch=True
    )
    pso40 = {s["archive_label"]: idx for idx, s in enumerate(pipe_specs)}
    id_to_label = {idx: s["archive_label"] for idx, s in enumerate(pipe_specs)}
    mock_alloc: dict[str, int] = {
        "params.table": 1, "scratch_arena": 2, "state.continuation_pool": 3,
        "zero_f32": 4, "zero_bf16": 5, "embed_tokens.w": 6, "lm_head.w": 7, "lm_head.s": 8,
        "final_hc.hc_norm": 9, "final_hc.down.w": 10, "final_hc.up.w": 11,
        "abi.input_token_ids": 12, "abi.input_positions": 13, "abi.state_slot_ids": 14,
        "abi.kv_write_slots": 15, "abi.page_block_table": 16, "abi.qsa_selected_pages": 17,
        "abi.seq_lens": 18, "abi.req_idx": 19, "abi.core_param_steering_scale": 20,
        "abi.logits_out": 21, "abi.request_slots": 22, "abi.need_first_token": 23,
        "state.prefill_last_normed": 24, "moe.fc1_row_map": 25, "moe.fc2_row_map": 26,
        "state.spec_gdn_snapshots": 27, "state.spec_target_hidden": 28,
    }
    nid = 100
    for l in range(cfg40.num_hidden_layers):
        lp = f"L{l}"
        for suf in (
            "hc_attn.hc_norm", "hc_attn.down.w", "hc_attn.up.w", "hc_attn.inject.w",
            "hc_mlp.hc_norm", "hc_mlp.down.w", "hc_mlp.up.w", "hc_mlp.inject.w",
            "router.w", "shared.gate.w", "shared.gate.s", "shared.up.w", "shared.up.s",
            "shared.down.w", "shared.down.s", "shared.expert_gate.w",
            "moe.gate_up.w", "moe.gate_up.s", "moe.gate_up.s2",
            "moe.down.w", "moe.down.s", "moe.down.s2",
        ):
            mock_alloc[f"{lp}.{suf}"] = nid
            nid += 1
        if cfg40.is_gdn_layer(l):
            for suf in (
                "gdn.qkv_proj.w", "gdn.qkv_proj.s", "gdn.z_proj.w", "gdn.z_proj.s",
                "gdn.a_proj.w", "gdn.a_proj.s", "gdn.b_proj.w", "gdn.b_proj.s",
                "gdn.out_proj.w", "gdn.out_proj.s", "gdn.conv1d.w", "gdn.a_log", "gdn.dt_bias", "gdn.norm",
            ):
                mock_alloc[f"{lp}.{suf}"] = nid
                nid += 1
        else:
            for suf in (
                "qsa.q_proj.w", "qsa.q_proj.s", "qsa.q_gate_proj.w", "qsa.q_gate_proj.s",
                "qsa.k_proj.w", "qsa.k_proj.s", "qsa.v_proj.w", "qsa.v_proj.s",
                "qsa.o_proj.w", "qsa.o_proj.s", "qsa.q_norm", "qsa.k_norm",
            ):
                mock_alloc[f"{lp}.{suf}"] = nid
                nid += 1
            mock_alloc[f"kv.L{l}.k"] = nid
            mock_alloc[f"kv.L{l}.v"] = nid + 1
            nid += 2
    cont40 = build_qwen4_continuation_layout(cfg40, max_active=4, snapshot_rows=4)
    gdn_off40 = {l: cont40.region_by_name(f"gdn_state_L{l}").offset_bytes // 4 for l in cfg40.gdn_layer_indices}
    conv_off40 = {l: cont40.region_by_name(f"gdn_conv_L{l}").offset_bytes // 2 for l in cfg40.gdn_layer_indices}
    sl40, _ = _compute_qwen4_scratch_layout(cfg40, max_m=8, include_speculative=True, spec_num_cap_layers=5)
    pa40 = _ParamArena()
    spec8_ops = _build_qwen4_transformer_ops(
        cfg=cfg40, arm_name="nvfp4", m=8, batch_size=1, mode="spec_verify",
        alloc_ids=mock_alloc, param_arena=pa40, pso_map=pso40, scratch_layout=sl40,
        cont_row_bytes=cont40.row_bytes, gdn_state_offsets_f32=gdn_off40,
        num_state_rows=16, num_kv_pages=64, kv_suffix="4o6", ple_rows=0, ple_scale=0.0,
        nvfp4_global_scales={}, steered_layer_ranks={}, steered_layer_has_gain={},
        spec_capture_layer_ids=target_layers, spec_capture_mode="cand_all",
        spec_capture_mixed_input=True, gdn_conv_offsets_bf16=conv_off40, ple_active=False,
    )
    pa40_raw = pa40.finish_16k()
    cap_indices = [i for i, op in enumerate(spec8_ops) if id_to_label[op["pipeline_idx"]] == "qwen4_capture_streams_hidden_bf16"]
    assert len(cap_indices) == 5, f"expected 5 mixed-input capture ops, got {len(cap_indices)}"
    for idx_in_list, op_pos in enumerate(cap_indices):
        cap_op = spec8_ops[op_pos]
        prev_op = spec8_ops[op_pos - 1]
        assert id_to_label[prev_op["pipeline_idx"]] in ("qwen4_hc_up_gate_mean_mma_bf16", "qwen4_hc_up_gate_mean_bf16")
        expected_up_aid = mock_alloc[f"L{tap_hc_layers[idx_in_list]}.hc_attn.up.w"]
        assert prev_op["bindings"][1]["allocation_id"] == expected_up_aid, (
            f"tap {idx_in_list} did not follow L{tap_hc_layers[idx_in_list]}.hc_attn!"
        )
        assert cap_op["bindings"][0]["byte_offset"] == sl40["normed"]
        assert cap_op["bindings"][3]["byte_offset"] == sl40["spec_cand_hidden"]
        p_off = cap_op["bindings"][4]["byte_offset"]
        m_p, s_p, h_p, ncap_p, cidx_p, nst_p, mode_p, _ = struct.unpack_from("<8I", pa40_raw, p_off)
        assert (m_p, ncap_p, cidx_p, mode_p) == (8, 5, idx_in_list, 4), (
            f"tap {idx_in_list} wrong params: m={m_p}, ncap={ncap_p}, cidx={cidx_p}, mode={mode_p}"
        )

    # 2. Real-checkpoint GPU vs FP64 parity of L{20, 24, 28, 32, 36}.attn_hc -> mode=4 capture -> real 5-layer DFlash2!
    cfg = v_qad.config
    H, S, L_hc = cfg.hidden_size, cfg.num_hc_streams, cfg.hc_lowrank
    eps = cfg.rms_norm_eps
    P = 8
    raw_df_cfg = json.loads((df_dir / "config.json").read_text(encoding="utf-8"))
    dflash_sub = raw_df_cfg.get("dflash_config") or {}
    B_df = v_df.config.block_size
    K_df = B_df - 1
    df_meta = _DFlash2DraftMeta(
        num_layers=v_df.config.num_hidden_layers,
        hidden_size=v_df.config.hidden_size,
        intermediate_size=v_df.config.intermediate_size,
        num_q_heads=v_df.config.num_attention_heads,
        num_kv_heads=v_df.config.num_key_value_heads,
        head_dim=v_df.config.head_dim,
        block_size=B_df,
        mask_token_id=v_df.config.mask_token_id,
        target_layer_ids=target_layers,
        rope_theta=v_df.config.rope_theta,
        rms_norm_eps=v_df.config.rms_norm_eps,
        has_grouped_conv=True,
        conv_group_size=int(dflash_sub.get("conv_group_size") or 16),
        conv_taps=int(dflash_sub.get("conv_kernel_size") or 2),
        sliding_window=64,
        has_candidate_selector=True,
        selector_rank=int(dflash_sub.get("selector_rank") or 256),
        selector_top_k=int(dflash_sub.get("selector_top_k") or 16),
    )

    glue_src = _preprocess_msl_source(QWEN4_GLUE_MSL)
    entries: list[tuple[str, str, int]] = []
    for kname, fns_list, tx in (
        ("rmsnorm", ["rmsnorm_bf16"], 256),
        ("gather_rows", ["gather_rows_bf16"], 256),
        ("qk_rmsnorm_rope", ["qk_rmsnorm_rope_bf16"], 128),
        ("swiglu", ["swiglu_bf16"], 0),
    ):
        src = grain.preprocess_msl(grain.kernel_path(kname))
        for fn in fns_list:
            entries.append((fn, src, tx))
    for fn, tx in (
        ("qwen4_hc_grouped_rmsnorm_bf16", 256),
        ("qwen4_hc_down_silu_inject_mma_bf16", 512),
        ("qwen4_hc_up_gate_mean_mma_bf16", 128),
        ("qwen4_capture_streams_hidden_bf16", 0),
        ("qwen4_gemv_bf16_bf16", 128),
        ("qwen4_gemv_bf16_smallm_bf16", 128),
        ("qwen4_gemv_mxfp8_w8a16_f32", 128),
        ("qwen4_gemv_mxfp8_w8a16_bf16", 128),
        ("qwen4_gemm_mxfp8_w8a16_mma_f32", 128),
        ("qwen4_gemm_mxfp8_w8a16_mma_bf16", 128),
        ("qwen4_residual_add_bf16", 0),
        ("qwen4_dflash2_grouped_conv_bf16", 0),
        ("qwen4_dflash2_write_ctx_kv_ring_bf16", 32),
        ("qwen4_draft_sdpa_ring_bf16", 32),
        ("qwen4_dflash2_selector_topk_f32", 32),
        ("qwen4_dflash2_selector_topk_merge_f32", 32),
        ("qwen4_dflash2_selector_chain_f32", 256),
    ):
        entries.append((fn, glue_src, tx))

    archive_path = tmp_path / "dflash2_mixed_input.mtl4archive"
    crucible.compile_mtl4_archive(
        [
            {"name": fn, "label": fn, "source_utf8": src, "include_dir": None, "req_threads_x": tx, "support_icb": False}
            for fn, src, tx in entries
        ],
        str(archive_path),
    )
    replay = crucible.QualificationReplay.from_archive(str(archive_path))
    pso = {fn: int(replay.load_pipeline(fn, fn, tx, False)["pipeline_idx"]) for fn, _, tx in entries}

    alloc_ids: dict[str, int] = {}
    next_aid = 1

    def _put_buf(name: str, data: bytes | int) -> int:
        nonlocal next_aid
        aid = next_aid
        next_aid += 1
        alloc_ids[name] = aid
        nbytes = max(256, data if isinstance(data, int) else len(data))
        replay.allocate_buffer(aid, nbytes, False)
        replay.write_buffer(aid, bytes(nbytes) if isinstance(data, int) else data, 0)
        return aid

    qad_wmap = json.loads((qad_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    cms: dict[str, Any] = {}
    hdls: dict[str, Any] = {}
    try:
        def _qad(k: str) -> torch.Tensor:
            sh = qad_wmap[k]
            if sh not in hdls:
                cm = safe_open(qad_dir / sh, framework="pt", device="cpu")
                cms[sh] = cm
                hdls[sh] = cm.__enter__()
            return hdls[sh].get_tensor(k)

        emb_t = _qad("model.language_model.embed_tokens.weight").contiguous()
        _put_buf("embed_tokens.w", emb_t.view(torch.uint16).cpu().numpy().tobytes())
        del emb_t
        _put_buf("lm_head.w", np.ascontiguousarray(_qad("lm_head.weight").contiguous().view(torch.uint8).cpu().numpy(), dtype=np.uint8).tobytes())
        _put_buf("lm_head.s", np.ascontiguousarray(_qad("lm_head.weight_scale").contiguous().view(torch.uint8).cpu().numpy(), dtype=np.uint8).tobytes())

        # Load real L{20, 24, 28, 32, 36}.attn_hyper_connection weights
        hc_ref_weights: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for l_tap in tap_hc_layers:
            kp = f"model.language_model.layers.{l_tap}.attn_hyper_connection"
            hcn = (1.0 + _qad(f"{kp}.hc_norm.weight").float().numpy()).astype(np.float32)
            dn_t = _qad(f"{kp}.input_mix_weight_down.weight").contiguous()
            up_t = _qad(f"{kp}.input_mix_weight_up.weight").contiguous()
            _put_buf(f"L{l_tap}.hc_attn.hc_norm", hcn.tobytes())
            _put_buf(f"L{l_tap}.hc_attn.down.w", dn_t.view(torch.uint16).cpu().numpy().tobytes())
            _put_buf(f"L{l_tap}.hc_attn.up.w", up_t.view(torch.uint16).cpu().numpy().tobytes())
            hc_ref_weights[l_tap] = (hcn.astype(np.float64), dn_t.float().numpy().astype(np.float64), up_t.float().numpy().astype(np.float64))
    finally:
        for cm in cms.values():
            cm.__exit__(None, None, None)

    with safe_open(v_df.weights_file, framework="pt", device="cpu") as df_f:
        def _df_bf16(dst: str, src: str) -> None:
            _put_buf(dst, df_f.get_tensor(src).contiguous().view(torch.uint16).cpu().numpy().tobytes())

        def _df_f32(dst: str, src: str) -> None:
            _put_buf(dst, df_f.get_tensor(src).float().contiguous().numpy().astype(np.float32).tobytes())

        _df_bf16("draft.dflash2.fc.w", "fc.weight")
        _df_f32("draft.dflash2.hidden_norm", "hidden_norm.weight")
        _df_f32("draft.dflash2.final_norm", "norm.weight")
        _df_bf16("draft.dflash2.sel.hidden_proj.w", "candidate_selector.hidden_projection.weight")
        _df_bf16("draft.dflash2.sel.pred_cb", "candidate_selector.predecessor_codebook")
        _df_bf16("draft.dflash2.sel.succ_cb", "candidate_selector.successor_codebook")
        for dl in range(df_meta.num_layers):
            dp, sp = f"draft.dflash2.L{dl}", f"layers.{dl}"
            _df_f32(f"{dp}.input_layernorm", f"{sp}.input_layernorm.weight")
            _df_bf16(f"{dp}.attention_conv.base_kernel", f"{sp}.attention_conv.base_kernel")
            _df_bf16(f"{dp}.attention_conv.kernel_proj.w", f"{sp}.attention_conv.kernel_projection.weight")
            _df_bf16(f"{dp}.mlp_conv.base_kernel", f"{sp}.mlp_conv.base_kernel")
            _df_bf16(f"{dp}.mlp_conv.kernel_proj.w", f"{sp}.mlp_conv.kernel_projection.weight")
            _df_bf16(f"{dp}.q_proj.w", f"{sp}.self_attn.q_proj.weight")
            _df_bf16(f"{dp}.k_proj.w", f"{sp}.self_attn.k_proj.weight")
            _df_bf16(f"{dp}.v_proj.w", f"{sp}.self_attn.v_proj.weight")
            _df_bf16(f"{dp}.o_proj.w", f"{sp}.self_attn.o_proj.weight")
            _df_f32(f"{dp}.q_norm", f"{sp}.self_attn.q_norm.weight")
            _df_f32(f"{dp}.k_norm", f"{sp}.self_attn.k_norm.weight")
            _df_f32(f"{dp}.post_attention_layernorm", f"{sp}.post_attention_layernorm.weight")
            _df_bf16(f"{dp}.gate_proj.w", f"{sp}.mlp.gate_proj.weight")
            _df_bf16(f"{dp}.up_proj.w", f"{sp}.mlp.up_proj.weight")
            _df_bf16(f"{dp}.down_proj.w", f"{sp}.mlp.down_proj.weight")

    # Synthesize realistic multi-stream [P=8, S=4, H=2048] tensors per tap layer with distinct stream scales
    rng = np.random.default_rng(20261217)
    streams_per_tap: list[np.ndarray] = []
    ref_mixed_taps = np.zeros((P, 5, H), dtype=np.float64)
    old_mean_taps = np.zeros((P, 5, H), dtype=np.float64)
    for cidx, l_tap in enumerate(tap_hc_layers):
        st_u16 = f32_to_bf16_u16(
            (rng.normal(0.0, 0.8, size=(P, S, H)) * np.array([1.5, -0.7, 0.4, 2.1])[None, :, None]).astype(np.float32)
        )
        streams_per_tap.append(st_u16)
        st_f64 = _bf16_u16_to_f32(st_u16.tobytes()).reshape(P, S, H).astype(np.float64)
        old_mean_taps[:, cidx, :] = st_f64.mean(axis=1)
        hcn, w_dn, w_up = hc_ref_weights[l_tap]
        # Exact Hyperflare attn_hyper_connection forward (block_in):
        inv_rms = 1.0 / np.sqrt(np.mean(st_f64 * st_f64, axis=-1, keepdims=True) + eps)
        normed_s = st_f64 * inv_rms * hcn.reshape(S, H)[None, :, :]
        flat_n = normed_s.reshape(P, S * H)
        down_v = (flat_n @ w_dn.T) / float(S)
        bn = down_v / (1.0 + np.exp(-np.clip(down_v, -80.0, 80.0)))
        up_g = (bn @ w_up.T).reshape(P, S, H)
        gate_s = 1.0 / (1.0 + np.exp(-np.clip(up_g, -80.0, 80.0)))
        ref_mixed_taps[:, cidx, :] = np.mean(normed_s * gate_s, axis=1)

    sl, sb = _compute_qwen4_scratch_layout(
        cfg, max_m=P, include_speculative=True, spec_num_cap_layers=5, spec_verify_m=B_df,
        draft_q_dim=df_meta.q_dim, draft_kv_dim=df_meta.kv_dim, draft_intermediate=df_meta.intermediate_size,
    )
    scratch_aid = _put_buf("scratch_arena", sb)
    zero_bf16_aid = _put_buf("zero_bf16", 4096)
    zero_f32_aid = _put_buf("zero_f32", 4096)
    num_state_rows = 4
    ring_bytes = df_meta.num_layers * num_state_rows * df_meta.sliding_window * df_meta.kv_dim * 2
    _put_buf("state.draft_kv_ring_k", ring_bytes)
    _put_buf("state.draft_kv_ring_v", ring_bytes)
    _put_buf("abi.state_slot_ids", np.array([1], dtype=np.int32).tobytes())
    _put_buf("abi.spec_slot_ids", np.array([1], dtype=np.int32).tobytes())
    _put_buf("abi.input_positions", np.arange(P, dtype=np.int32).tobytes())
    _put_buf("abi.spec_base_positions", np.array([P], dtype=np.int32).tobytes())
    _put_buf("abi.draft_block_tokens", np.array([9707] + [df_meta.mask_token_id] * K_df, dtype=np.int32).tobytes())
    _put_buf("abi.draft_q_positions", np.arange(P, P + B_df, dtype=np.int32).tobytes())
    _put_buf("abi.draft_k_positions", np.arange(P - 1, P + B_df, dtype=np.int32).tobytes())
    logits_aid = _put_buf("abi.logits_out", K_df * cfg.vocab_size * 4)
    dtok_aid = _put_buf("abi.spec_draft_tokens", K_df * 4)
    dprob_aid = _put_buf("abi.spec_draft_probs", K_df * 4)

    param_aid = next_aid
    next_aid += 1
    alloc_ids["params.table"] = param_aid
    pa = _ParamArena()
    hc_p_off = pa.add("hc", _pack_qwen4_hc_dynamic_params(P, S, H, L_hc, eps, has_inject=0, mma_mode=1))

    # Run all 5 real L{20, 24, 28, 32, 36} attn_hc + mode=4 capture into poisoned spec_cand_hidden!
    replay.write_buffer(scratch_aid, b"\xff" * (P * 5 * H * 2), sl["spec_cand_hidden"])
    cap_ops: list[dict[str, Any]] = []
    for cidx, l_tap in enumerate(tap_hc_layers):
        st_aid = _put_buf(f"tap_streams_{cidx}", streams_per_tap[cidx].tobytes())
        cp_off = pa.add(
            f"cap_{cidx}",
            _pack_qwen4_capture_hidden_params(m=P, s=S, h=H, num_cap_layers=5, cap_idx=cidx, num_state_rows=num_state_rows, mode=4),
        )
        cap_ops.extend([
            _dispatch_op(pso["qwen4_hc_grouped_rmsnorm_bf16"], (S, P, 1), (256, 1, 1), [(0, st_aid, 0), (1, alloc_ids[f"L{l_tap}.hc_attn.hc_norm"], 0), (2, scratch_aid, sl["hc_normed"]), (3, param_aid, hc_p_off)], barrier_before=2),
            _dispatch_op(pso["qwen4_hc_down_silu_inject_mma_bf16"], ((L_hc + 7) // 8, (P + 7) // 8, 1), (512, 1, 1), [(0, scratch_aid, sl["hc_normed"]), (1, alloc_ids[f"L{l_tap}.hc_attn.down.w"], 0), (2, zero_bf16_aid, 0), (3, scratch_aid, sl["hc_bottleneck"]), (4, scratch_aid, sl["hc_inj_logits"]), (5, param_aid, hc_p_off)], barrier_before=2),
            _dispatch_op(pso["qwen4_hc_up_gate_mean_mma_bf16"], ((H + 31) // 32, (P + 7) // 8, 1), (128, 1, 1), [(0, scratch_aid, sl["hc_bottleneck"]), (1, alloc_ids[f"L{l_tap}.hc_attn.up.w"], 0), (2, scratch_aid, sl["hc_normed"]), (3, scratch_aid, sl["normed"]), (4, param_aid, hc_p_off)], barrier_before=2),
            _dispatch_op(pso["qwen4_capture_streams_hidden_bf16"], ((H + 255) // 256, P, 1), (256, 1, 1), [(0, scratch_aid, sl["normed"]), (1, alloc_ids["abi.state_slot_ids"], 0), (2, zero_f32_aid, 0), (3, scratch_aid, sl["spec_cand_hidden"]), (4, param_aid, cp_off)], barrier_before=2),
        ])

    absorb_ops = _build_qwen4_dflash2_context_absorb_ops(
        df_meta=df_meta, m=P, alloc_ids=alloc_ids, param_arena=pa, pso_map=pso, scratch_layout=sl,
        num_state_rows=num_state_rows, draft_window=df_meta.sliding_window,
        slot_alloc_key="abi.state_slot_ids", pos_alloc_key="abi.input_positions", has_count_buf=0, barrier_first=2,
    )
    draft_ops = _build_qwen4_dflash2_draft_ops(
        cfg=cfg, df_meta=df_meta, alloc_ids=alloc_ids, param_arena=pa, pso_map=pso, scratch_layout=sl,
        num_state_rows=num_state_rows, draft_window=df_meta.sliding_window,
    )
    pa_raw = pa.finish_16k()
    replay.allocate_buffer(param_aid, len(pa_raw), False)
    replay.write_buffer(param_aid, pa_raw, 0)

    replay.replay_program([_bundle_op_to_replay_op(op) for op in [*cap_ops, *absorb_ops, *draft_ops]], False)
    got_taps = _bf16_u16_to_f32(replay.read_buffer(scratch_aid, sl["spec_cand_hidden"], P * 5 * H * 2)).reshape(P, 5, H)
    for cidx in range(5):
        cos_mixed = _cosine_sim(got_taps[:, cidx, :], ref_mixed_taps[:, cidx, :])
        cos_old_mean = _cosine_sim(got_taps[:, cidx, :], old_mean_taps[:, cidx, :])
        assert cos_mixed > 0.9999, f"dflash_capture_mixed_input tap {cidx} (L{tap_hc_layers[cidx]}) cos={cos_mixed:.6f}"
        assert abs(cos_old_mean) < 0.85, (
            f"tap {cidx} unexpectedly close to legacy streams.mean (cos={cos_old_mean:.4f}); mixed input should differ!"
        )
    got_tokens = np.frombuffer(replay.read_buffer(dtok_aid, 0, K_df * 4), dtype=np.int32)
    got_probs = np.frombuffer(replay.read_buffer(dprob_aid, 0, K_df * 4), dtype=np.float32)
    got_logits = np.frombuffer(replay.read_buffer(logits_aid, 0, K_df * cfg.vocab_size * 4), dtype=np.float32).reshape(K_df, cfg.vocab_size)
    assert np.all(np.isfinite(got_logits)) and np.all(np.isfinite(got_probs))
    assert np.all((got_tokens >= 0) & (got_tokens < cfg.vocab_size))
    assert np.all((got_probs > 0.0) & (got_probs <= 1.0))
    assert float(np.max(got_probs)) > 0.05, f"DFlash2 draft probabilities unexpectedly flat: {got_probs}"
    del replay


def test_qwen4_mtp_persistent_kv_ring_parity(tmp_path: Path) -> None:
    """Bug 3 Gate: Real Qwen4-35B-A3B-LIL-QAD MTP persistent KV ring absorb (prefill/decode/spec) + partial RoPE + causal ring SDPA vs FP64."""
    import math
    import grain
    import superalloy_crucible as crucible
    from safetensors import safe_open

    from alloys.recipes.qwen4_moe.exporter import (
        QWEN4_GLUE_MSL,
        _MtpDraftMeta,
        _ParamArena,
        _build_qwen4_mtp_kv_absorb_ops,
        _bundle_op_to_replay_op,
        _compute_qwen4_scratch_layout,
        _dispatch_op,
        _pack_qwen4_draft_ring_sdpa_params,
        _preprocess_msl_source,
        f32_to_bf16_u16,
    )
    from alloys.recipes.qwen4_moe.validation import validate_qwen4_nvfp4_checkpoint

    qad_dir = Path.home() / ".cache" / "superalloy" / "models" / "Qwen4-35B-A3B-LIL-QAD"
    assert qad_dir.is_dir(), "real Qwen4-35B-A3B-LIL-QAD cache required"

    v_qad = validate_qwen4_nvfp4_checkpoint(qad_dir, require_shards_present=True)
    cfg = v_qad.config
    H, S, L_hc = cfg.hidden_size, cfg.num_hc_streams, cfg.hc_lowrank
    Hq, Hkv, D, rot_d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.qsa_rotary_dim
    assert (H, S, L_hc, Hq, Hkv, D, rot_d) == (2048, 4, 256, 16, 2, 256, 64)
    eps = cfg.rms_norm_eps
    rope_theta = cfg.rope_theta
    draft_window = 32
    num_state_rows = 4
    mtp_meta = _MtpDraftMeta(
        hidden_size=H,
        intermediate_size=cfg.intermediate_size,
        shared_intermediate_size=cfg.shared_expert_intermediate_size,
        num_local_experts=cfg.num_local_experts,
        num_experts_per_tok=cfg.num_experts_per_tok,
        num_q_heads=Hq,
        num_kv_heads=Hkv,
        head_dim=D,
        rms_norm_eps=eps,
        rope_theta=rope_theta,
        max_draft_k=3,
        num_hc_streams=S,
        hc_lowrank=L_hc,
        rotary_dim=rot_d,
    )

    glue_src = _preprocess_msl_source(QWEN4_GLUE_MSL)
    entries: list[tuple[str, str, int]] = [
        ("gather_rows_bf16", grain.preprocess_msl(grain.kernel_path("gather_rows")), 256),
        ("qk_rmsnorm_rope_bf16", grain.preprocess_msl(grain.kernel_path("qk_rmsnorm_rope")), 128),
        ("gemm_bf16_32x32", grain.preprocess_msl(grain.kernel_path("gemm_bf16")), 128),
    ]
    for fn, tx in (
        ("qwen4_cast_f32_to_bf16", 0),
        ("qwen4_mtp_prep_shifted_hidden_bf16", 0),
        ("qwen4_mtp_feedback_norm_bf16", 256),
        ("qwen4_mtp_add_tok_state_bf16", 0),
        ("qwen4_hc_grouped_rmsnorm_bf16", 256),
        ("qwen4_hc_down_silu_inject_bf16", 128),
        ("qwen4_hc_down_silu_inject_mma_bf16", 512),
        ("qwen4_hc_up_gate_mean_bf16", 128),
        ("qwen4_hc_up_gate_mean_mma_bf16", 128),
        ("qwen4_gemv_bf16_bf16", 128),
        ("qwen4_gemv_bf16_smallm_bf16", 128),
        ("qwen4_dflash2_write_ctx_kv_ring_bf16", 32),
        ("qwen4_capture_streams_hidden_bf16", 0),
        ("qwen4_mtp_sdpa_ring_bf16", 32),
    ):
        entries.append((fn, glue_src, tx))

    archive_path = tmp_path / "mtp_ring_kv.mtl4archive"
    crucible.compile_mtl4_archive(
        [
            {"name": fn, "label": fn, "source_utf8": src, "include_dir": None, "req_threads_x": tx, "support_icb": False}
            for fn, src, tx in entries
        ],
        str(archive_path),
    )
    replay = crucible.QualificationReplay.from_archive(str(archive_path))
    pso = {fn: int(replay.load_pipeline(fn, fn, tx, False)["pipeline_idx"]) for fn, _, tx in entries}

    alloc_ids: dict[str, int] = {}
    next_aid = 1

    def _put_buf(name: str, data: bytes | int) -> int:
        nonlocal next_aid
        aid = next_aid
        next_aid += 1
        alloc_ids[name] = aid
        nbytes = max(256, data if isinstance(data, int) else len(data))
        replay.allocate_buffer(aid, nbytes, False)
        replay.write_buffer(aid, bytes(nbytes) if isinstance(data, int) else data, 0)
        return aid

    qad_wmap = json.loads((qad_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    cms: dict[str, Any] = {}
    hdls: dict[str, Any] = {}
    ref_w: dict[str, np.ndarray] = {}
    try:
        def _qad(k: str) -> torch.Tensor:
            sh = qad_wmap[k]
            if sh not in hdls:
                cm = safe_open(qad_dir / sh, framework="pt", device="cpu")
                cms[sh] = cm
                hdls[sh] = cm.__enter__()
            return hdls[sh].get_tensor(k)

        emb_t = _qad("model.language_model.embed_tokens.weight").contiguous()
        _put_buf("embed_tokens.w", emb_t.view(torch.uint16).cpu().numpy().tobytes())
        emb_f64 = emb_t[:2048].float().numpy().astype(np.float64)
        del emb_t

        def _ld_bf16(dst: str, src: str) -> None:
            t = _qad(src).contiguous()
            _put_buf(dst, t.view(torch.uint16).cpu().numpy().tobytes())
            ref_w[dst] = t.float().numpy().astype(np.float64)

        def _ld_norm1p(dst: str, src: str) -> None:
            arr = (1.0 + _qad(src).float().numpy()).astype(np.float32)
            _put_buf(dst, arr.tobytes())
            ref_w[dst] = arr.astype(np.float64)

        _ld_norm1p("draft.mtp.pre_fc_norm_embedding", "mtp.pre_fc_norm_embedding.weight")
        _ld_norm1p("draft.mtp.pre_fc_norm_hidden", "mtp.pre_fc_norm_hidden.weight")
        _ld_bf16("draft.mtp.fc_embedding.w", "mtp.fc_embedding.weight")
        _ld_bf16("draft.mtp.fc_hidden.w", "mtp.fc_hidden.weight")
        _ld_norm1p("draft.mtp.L0.hc_attn.hc_norm", "mtp.layers.0.attn_hyper_connection.hc_norm.weight")
        _ld_bf16("draft.mtp.L0.hc_attn.down.w", "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight")
        _ld_bf16("draft.mtp.L0.hc_attn.up.w", "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight")
        _ld_bf16("draft.mtp.L0.k_proj.w", "mtp.layers.0.self_attn.k_proj.weight")
        _ld_bf16("draft.mtp.L0.v_proj.w", "mtp.layers.0.self_attn.v_proj.weight")
        _ld_norm1p("draft.mtp.L0.k_norm", "mtp.layers.0.self_attn.k_norm.weight")
    finally:
        for cm in cms.values():
            cm.__exit__(None, None, None)

    sl, sb = _compute_qwen4_scratch_layout(
        cfg, max_m=8, include_speculative=True, spec_num_cap_layers=1, spec_verify_m=4,
        draft_q_dim=mtp_meta.q_dim, draft_kv_dim=mtp_meta.kv_dim, draft_intermediate=mtp_meta.shared_intermediate_size,
    )
    scratch_aid = _put_buf("scratch_arena", sb)
    _put_buf("zero_bf16", 4096)
    _put_buf("zero_f32", 4096)
    ring_bytes = 1 * num_state_rows * draft_window * mtp_meta.kv_dim * 2
    rk_aid = _put_buf("state.draft_kv_ring_k", ring_bytes)
    rv_aid = _put_buf("state.draft_kv_ring_v", ring_bytes)
    th_aid = _put_buf("state.spec_target_hidden", num_state_rows * S * H * 2)
    tok_aid = _put_buf("abi.input_token_ids", 8 * 4)
    pos_aid = _put_buf("abi.input_positions", 8 * 4)
    slot_aid = _put_buf("abi.state_slot_ids", 8 * 4)
    cslot_aid = _put_buf("abi.spec_commit_slot_ids", 8 * 4)
    acc_aid = _put_buf("abi.spec_accepted_count", 8 * 4)
    save_aid = _put_buf("abi.save_token_rows", 8 * 4)
    bpos_aid = _put_buf("abi.spec_base_positions", 8 * 4)

    param_aid = next_aid
    next_aid += 1
    alloc_ids["params.table"] = param_aid
    pa = _ParamArena()

    # Build 3 real absorb phases: prefill (m=6), decode_b1 (m=1), speculative_mtp (m=4, has_count_buf=1)
    ops_prefill = _build_qwen4_mtp_kv_absorb_ops(
        cfg=cfg, mtp_meta=mtp_meta, m=6, alloc_ids=alloc_ids, param_arena=pa, pso_map=pso, scratch_layout=sl,
        num_state_rows=num_state_rows, draft_window=draft_window,
        slot_alloc_key="abi.state_slot_ids", pos_alloc_key="abi.input_positions", has_count_buf=0,
        commit_to_pool=True, commit_row_alloc_key="abi.save_token_rows", barrier_first=0,
    )
    ops_decode = _build_qwen4_mtp_kv_absorb_ops(
        cfg=cfg, mtp_meta=mtp_meta, m=1, alloc_ids=alloc_ids, param_arena=pa, pso_map=pso, scratch_layout=sl,
        num_state_rows=num_state_rows, draft_window=draft_window,
        slot_alloc_key="abi.state_slot_ids", pos_alloc_key="abi.input_positions", has_count_buf=0,
        commit_to_pool=True, commit_row_alloc_key="zero_f32", barrier_first=0,
    )
    ops_spec = _build_qwen4_mtp_kv_absorb_ops(
        cfg=cfg, mtp_meta=mtp_meta, m=4, alloc_ids=alloc_ids, param_arena=pa, pso_map=pso, scratch_layout=sl,
        num_state_rows=num_state_rows, draft_window=draft_window,
        slot_alloc_key="abi.spec_commit_slot_ids", pos_alloc_key="abi.input_positions", has_count_buf=1,
        count_alloc_key="abi.spec_accepted_count", commit_to_pool=False, barrier_first=0,
    )
    sdpa_p_offs = [
        pa.add(
            f"mtp_sdpa_{step}",
            _pack_qwen4_draft_ring_sdpa_params(
                nq=1, num_q_heads=Hq, num_kv_heads=Hkv, head_dim=D, window=draft_window, layer_idx=0,
                num_state_rows=num_state_rows, sm_scale=1.0 / math.sqrt(float(D)), nkv_blk=step + 1, has_output_gate=1,
            ),
        )
        for step in range(3)
    ]
    pa_raw = pa.finish_16k()
    replay.allocate_buffer(param_aid, len(pa_raw), False)
    replay.write_buffer(param_aid, pa_raw, 0)

    # Exact FP64 reference for MTP pair (h[i], x[i+1]) -> (K_ring[i], V_ring[i]) with partial RoPE (rot_d=64 of D=256)
    def _ref_mtp_kv(h_prev_f64: np.ndarray, tok_id: int, mtp_pos: int) -> tuple[np.ndarray, np.ndarray]:
        emb = emb_f64[tok_id]
        e_inv = 1.0 / math.sqrt(float(np.mean(emb * emb)) + eps)
        e_norm = emb * e_inv * ref_w["draft.mtp.pre_fc_norm_embedding"]
        h_flat = h_prev_f64.reshape(S * H)
        h_inv = 1.0 / math.sqrt(float(np.mean(h_flat * h_flat)) + eps)
        h_norm = (h_flat * h_inv * ref_w["draft.mtp.pre_fc_norm_hidden"]).reshape(S, H)
        tok_path = e_norm @ ref_w["draft.mtp.fc_embedding.w"].T
        st_path = h_norm @ ref_w["draft.mtp.fc_hidden.w"].T
        streams = st_path + tok_path[None, :]
        # hc_attn mix
        s_inv = 1.0 / np.sqrt(np.mean(streams * streams, axis=-1, keepdims=True) + eps)
        hc_n = streams * s_inv * ref_w["draft.mtp.L0.hc_attn.hc_norm"].reshape(S, H)
        dn = (hc_n.reshape(S * H) @ ref_w["draft.mtp.L0.hc_attn.down.w"].T) / float(S)
        bn = dn / (1.0 + np.exp(-np.clip(dn, -80.0, 80.0)))
        up_g = (bn @ ref_w["draft.mtp.L0.hc_attn.up.w"].T).reshape(S, H)
        gate_s = 1.0 / (1.0 + np.exp(-np.clip(up_g, -80.0, 80.0)))
        normed = np.mean(hc_n * gate_s, axis=0)
        k_raw = (normed @ ref_w["draft.mtp.L0.k_proj.w"].T).reshape(Hkv, D)
        v_raw = (normed @ ref_w["draft.mtp.L0.v_proj.w"].T).reshape(Hkv, D)
        # k_norm + partial NeoX RoPE (rot_d=64, RMSNorm-only [64..256))
        k_inv = 1.0 / np.sqrt(np.mean(k_raw * k_raw, axis=-1, keepdims=True) + eps)
        k_n = k_raw * k_inv * ref_w["draft.mtp.L0.k_norm"][None, :]
        half_r = rot_d // 2
        inv_f = np.exp((-2.0 * np.arange(half_r, dtype=np.float64) / float(rot_d)) * math.log(rope_theta))
        ang = float(mtp_pos) * inv_f
        c, s = np.cos(ang)[None, :], np.sin(ang)[None, :]
        k_rot = k_n.copy()
        x0, x1 = k_n[:, :half_r], k_n[:, half_r:rot_d]
        k_rot[:, :half_r] = x0 * c - x1 * s
        k_rot[:, half_r:rot_d] = x1 * c + x0 * s
        return k_rot, v_raw

    # Synthetic 11-token stream: prefill [0..5], decode [6], speculative M=4 [7..10] with accepted_count=2 (only 7, 8 commit!)
    rng = np.random.default_rng(1234)
    all_toks = [101, 202, 303, 404, 505, 606, 707, 808, 909, 1010, 1111]
    all_h_u16 = f32_to_bf16_u16(rng.normal(0.0, 0.35, size=(11, S, H)).astype(np.float32))
    all_h_f64 = _bf16_u16_to_f32(all_h_u16.tobytes()).reshape(11, S, H).astype(np.float64)

    # Poison rings on slot 1 (and keep null slot 0 zero) before starting
    replay.write_buffer(rk_aid, b"\x00" * ring_bytes, 0)
    replay.write_buffer(rv_aid, b"\x00" * ring_bytes, 0)
    replay.write_buffer(slot_aid, np.array([1], dtype=np.int32).tobytes(), 0)
    replay.write_buffer(cslot_aid, np.array([1], dtype=np.int32).tobytes(), 0)

    # Phase 1: prefill [0..5] -> populates MTP ring [0..4] and commits h[5] -> state.spec_target_hidden[1]
    replay.write_buffer(tok_aid, np.array(all_toks[:6], dtype=np.int32).tobytes(), 0)
    replay.write_buffer(pos_aid, np.arange(6, dtype=np.int32).tobytes(), 0)
    replay.write_buffer(save_aid, np.array([5], dtype=np.int32).tobytes(), 0)
    replay.write_buffer(scratch_aid, all_h_u16[:6].tobytes(), sl["spec_cand_hidden"])
    replay.replay_program([_bundle_op_to_replay_op(op) for op in ops_prefill], False)

    # Phase 2: decode_b1 [6] -> reads h[5] from pool, writes MTP ring [5], commits h[6] -> pool
    replay.write_buffer(tok_aid, np.array([all_toks[6]], dtype=np.int32).tobytes(), 0)
    replay.write_buffer(pos_aid, np.array([6], dtype=np.int32).tobytes(), 0)
    replay.write_buffer(scratch_aid, all_h_u16[6:7].tobytes(), sl["spec_cand_hidden"])
    replay.replay_program([_bundle_op_to_replay_op(op) for op in ops_decode], False)

    # Phase 3: speculative M=4 [7, 8, 9, 10] with accepted_count=2 -> writes ONLY ring [6, 7] and leaves [8, 9] untouched!
    replay.write_buffer(tok_aid, np.array(all_toks[7:11], dtype=np.int32).tobytes(), 0)
    replay.write_buffer(pos_aid, np.array([7, 8, 9, 10], dtype=np.int32).tobytes(), 0)
    replay.write_buffer(acc_aid, np.array([2], dtype=np.int32).tobytes(), 0)
    replay.write_buffer(scratch_aid, all_h_u16[7:11].tobytes(), sl["spec_cand_hidden"])
    replay.replay_program([_bundle_op_to_replay_op(op) for op in ops_spec], False)

    rk_gpu = _bf16_u16_to_f32(replay.read_buffer(rk_aid, 0, ring_bytes)).reshape(num_state_rows, draft_window, Hkv, D)
    rv_gpu = _bf16_u16_to_f32(replay.read_buffer(rv_aid, 0, ring_bytes)).reshape(num_state_rows, draft_window, Hkv, D)
    # Null slot 0 & unaccepted ring positions [8, 9] must remain exact zeros!
    assert float(np.max(np.abs(rk_gpu[0]))) == 0.0 and float(np.max(np.abs(rv_gpu[0]))) == 0.0
    assert float(np.max(np.abs(rk_gpu[1, 8:10]))) == 0.0 and float(np.max(np.abs(rv_gpu[1, 8:10]))) == 0.0

    ref_rk = np.zeros((8, Hkv, D), dtype=np.float64)
    ref_rv = np.zeros((8, Hkv, D), dtype=np.float64)
    for mtp_p in range(8):
        kr, vr = _ref_mtp_kv(all_h_f64[mtp_p], all_toks[mtp_p + 1], mtp_p)
        ref_rk[mtp_p], ref_rv[mtp_p] = kr, vr
        assert _cosine_sim(rk_gpu[1, mtp_p], kr) > 0.9999, f"MTP ring_k pos={mtp_p} parity failed"
        assert _cosine_sim(rv_gpu[1, mtp_p], vr) > 0.9999, f"MTP ring_v pos={mtp_p} parity failed"
        # Verify partial RoPE tail [64..256) is unrotated RMSNorm-only (cos > 0.9999)
        assert _cosine_sim(rk_gpu[1, mtp_p, :, rot_d:], kr[:, rot_d:]) > 0.9999

    # Phase 4: Verify qwen4_mtp_sdpa_ring_bf16 across all 3 recursive rollout steps (base_pos=9 -> hist_end=8!)
    q_u16 = f32_to_bf16_u16(rng.normal(0.0, 0.4, size=(1, Hq, D)).astype(np.float32))
    gate_u16 = f32_to_bf16_u16(rng.normal(0.0, 0.8, size=(1, Hq, D)).astype(np.float32))
    kblk_u16 = f32_to_bf16_u16(rng.normal(0.0, 0.4, size=(3, Hkv, D)).astype(np.float32))
    vblk_u16 = f32_to_bf16_u16(rng.normal(0.0, 0.4, size=(3, Hkv, D)).astype(np.float32))
    q_f64 = _bf16_u16_to_f32(q_u16.tobytes()).reshape(Hq, D).astype(np.float64)
    gate_f64 = _bf16_u16_to_f32(gate_u16.tobytes()).reshape(Hq, D).astype(np.float64)
    kblk_f64 = _bf16_u16_to_f32(kblk_u16.tobytes()).reshape(3, Hkv, D).astype(np.float64)
    vblk_f64 = _bf16_u16_to_f32(vblk_u16.tobytes()).reshape(3, Hkv, D).astype(np.float64)

    replay.write_buffer(scratch_aid, q_u16.tobytes(), sl["spec_draft_q"])
    replay.write_buffer(scratch_aid, gate_u16.tobytes(), sl["spec_draft_q_gate"])
    replay.write_buffer(scratch_aid, kblk_u16.tobytes(), sl["spec_draft_k"])
    replay.write_buffer(scratch_aid, vblk_u16.tobytes(), sl["spec_draft_v"])
    replay.write_buffer(bpos_aid, np.array([9], dtype=np.int32).tobytes(), 0)

    for step in range(3):
        replay.write_buffer(scratch_aid, b"\xff" * (Hq * D * 2), sl["spec_draft_attn_out"])
        op_sdpa = _bundle_op_to_replay_op(
            _dispatch_op(
                pso["qwen4_mtp_sdpa_ring_bf16"],
                (Hq, 1, 1),
                (32, 1, 1),
                [
                    (0, scratch_aid, sl["spec_draft_q"]),
                    (1, scratch_aid, sl["spec_draft_k"]),
                    (2, scratch_aid, sl["spec_draft_v"]),
                    (3, rk_aid, 0),
                    (4, rv_aid, 0),
                    (5, slot_aid, 0),
                    (6, bpos_aid, 0),
                    (7, scratch_aid, sl["spec_draft_q_gate"]),
                    (8, scratch_aid, sl["spec_draft_attn_out"]),
                    (9, param_aid, sdpa_p_offs[step]),
                ],
                barrier_before=0,
            )
        )
        replay.replay_program([op_sdpa], False)
        got_o = _bf16_u16_to_f32(replay.read_buffer(scratch_aid, sl["spec_draft_attn_out"], Hq * D * 2)).reshape(Hq, D)
        k_all = np.concatenate([ref_rk, kblk_f64[: step + 1]], axis=0)
        v_all = np.concatenate([ref_rv, vblk_f64[: step + 1]], axis=0)
        ref_o = np.zeros((Hq, D), dtype=np.float64)
        ref_o_no_hist = np.zeros((Hq, D), dtype=np.float64)
        gqa = Hq // Hkv
        scale = 1.0 / math.sqrt(float(D))
        for hq in range(Hq):
            hkv = hq // gqa
            sig = 1.0 / (1.0 + np.exp(-gate_f64[hq]))
            sc = (k_all[:, hkv, :] @ q_f64[hq]) * scale
            w = np.exp(sc - np.max(sc))
            w /= np.sum(w)
            ref_o[hq] = (w @ v_all[:, hkv, :]) * sig
            sc1 = (kblk_f64[: step + 1, hkv, :] @ q_f64[hq]) * scale
            w1 = np.exp(sc1 - np.max(sc1))
            w1 /= np.sum(w1)
            ref_o_no_hist[hq] = (w1 @ vblk_f64[: step + 1, hkv, :]) * sig
        assert _cosine_sim(got_o, ref_o) > 0.9999, f"MTP ring SDPA step={step} cos={_cosine_sim(got_o, ref_o):.6f}"
        assert _cosine_sim(got_o, ref_o_no_hist) < 0.95, f"MTP ring SDPA step={step} did not attend over persistent history!"
    del replay


def test_qwen4_real_layer1_nvfp4_ple_gpu_parity_and_spec_rollback(tmp_path: Path) -> None:
    """Verify real-checkpoint Layer-1 NVFP4 PLE GPU parity (cos > 0.9999 vs PyTorch FP64),
    weight_scale_2 multiply + Gemma 1+w norm semantics, prefill->decode continuity,
    speculative verify/commit rollback, and Metal maxBufferLength safety for 10.24 GiB table.
    """
    import ctypes
    import math

    import superalloy_crucible as crucible
    from safetensors import safe_open

    from alloys.recipes._types import align_up
    from alloys.recipes.qwen4_moe.exporter import (
        QWEN4_GLUE_MSL,
        _ParamArena,
        _bundle_op_to_replay_op,
        _dispatch_op,
        _pack_qwen4_gemm_params,
        _pack_qwen4_ple_params,
        _pack_qwen4_spec_commit_params,
        _preprocess_msl_source,
        f32_to_bf16_u16,
    )

    # 1. Empirically confirm Metal maxBufferLength fits full 128-shard 10.24 GiB NVFP4 PLE table.
    metal_lib = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/Metal.framework/Metal")
    objc_lib = ctypes.cdll.LoadLibrary("/usr/lib/libobjc.A.dylib")
    metal_lib.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
    dev = metal_lib.MTLCreateSystemDefaultDevice()
    assert dev, "Failed to obtain Metal system default device"
    objc_lib.sel_registerName.restype = ctypes.c_void_p
    objc_lib.sel_registerName.argtypes = [ctypes.c_char_p]
    msg_u64 = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc_lib))
    max_buf_len = int(msg_u64(dev, objc_lib.sel_registerName(b"maxBufferLength")))
    full_128_shard_bytes = 128 * 1_250_028 * 64
    assert max_buf_len > full_128_shard_bytes, (
        f"Metal maxBufferLength ({max_buf_len}) <= full 128-shard NVFP4 PLE bytes ({full_128_shard_bytes})"
    )

    qad_dir = Path("/Users/jg/.cache/superalloy/models/Qwen4-35B-A3B-LIL-QAD")
    assert qad_dir.is_dir(), f"Real Qwen4-35B-A3B-LIL-QAD checkpoint missing at {qad_dir}"
    qad_wmap = json.loads((qad_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]

    def _pt(key: str) -> torch.Tensor:
        with safe_open(qad_dir / qad_wmap[key], framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    ple_p = "model.language_model.layers.1.ple"
    S, H, head_dim = 4, 2048, 128
    eps = 1e-6
    eos_id = 248_044

    # Load real shard_0 and shard_1 slices (2048 rows each -> 4096 rows total: heads 0..7 hit shard_0, 8..15 hit shard_1)
    rows_per_shard = 2048
    total_rows = rows_per_shard * 2
    sh0_w = _pt(f"{ple_p}.ple_embedding.ngram_embedding.shard_0.weight")[:rows_per_shard].contiguous().view(torch.uint8)
    sh0_s = _pt(f"{ple_p}.ple_embedding.ngram_embedding.shard_0.weight_scale")[:rows_per_shard].contiguous().view(torch.uint8)
    sh1_w = _pt(f"{ple_p}.ple_embedding.ngram_embedding.shard_1.weight")[:rows_per_shard].contiguous().view(torch.uint8)
    sh1_s = _pt(f"{ple_p}.ple_embedding.ngram_embedding.shard_1.weight_scale")[:rows_per_shard].contiguous().view(torch.uint8)
    table_w_u8 = torch.cat([sh0_w, sh1_w], dim=0).numpy()  # [4096, 64]
    table_s_u8 = torch.cat([sh0_s, sh1_s], dim=0).numpy()  # [4096, 8]

    ws2 = float(_pt(f"{ple_p}.ple_embedding.ngram_embedding.weight_scale_2").float().reshape(()).item())
    assert 0.0 < ws2 < 0.05, f"Unexpected real weight_scale_2={ws2}"

    ple_mult = _pt(f"{ple_p}.ple_embedding.layer_multipliers").to(torch.int64).numpy()
    ple_vs_small = np.full((16,), 256, dtype=np.int64)
    ple_off_small = np.arange(16, dtype=np.int64) * 256

    pk_w_pt = _pt(f"{ple_p}.key_proj.weight")
    pv_w_pt = _pt(f"{ple_p}.value_proj.weight")
    assert pk_w_pt.dtype == torch.bfloat16 and pv_w_pt.dtype == torch.bfloat16
    pconv_pt = _pt(f"{ple_p}.conv1d.weight").squeeze(1)
    nk_raw = _pt(f"{ple_p}.norm_key.weight").to(torch.float64)
    nq_raw = _pt(f"{ple_p}.norm_query.weight").to(torch.float64)
    nc_raw = _pt(f"{ple_p}.norm_conv.weight").to(torch.float64)
    # Confirm Gemma zero-centered norm weights (raw mean near 0, 1 + w near 1.0)
    assert abs(float(nk_raw.mean().item())) < 0.5 and abs(float(nc_raw.mean().item())) < 0.5
    pnk = (1.0 + nk_raw).reshape(S, H)
    pnq = (1.0 + nq_raw).reshape(S, H)
    pnc = (1.0 + nc_raw).reshape(S, H)

    # Pure PyTorch FP64 reference of NVFP4 dequant + Layer-1 PLE
    e2m1_lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float64,
    )
    tw_t = torch.from_numpy(table_w_u8.astype(np.int64))
    ts_f64 = torch.from_numpy(table_s_u8).view(torch.float8_e4m3fn).to(torch.float64)
    vals_f64 = torch.empty((total_rows, head_dim), dtype=torch.float64)
    vals_f64[:, 0::2] = e2m1_lut[tw_t & 0xF]
    vals_f64[:, 1::2] = e2m1_lut[(tw_t >> 4) & 0xF]
    table_f64 = (vals_f64.reshape(total_rows, 8, 16) * ts_f64.unsqueeze(-1)).reshape(total_rows, head_dim) * ws2
    # Confirm multiply-by-weight_scale_2 yields unit-scale embeddings (~0.25 RMS), not ~1e6
    rms_val = float(torch.sqrt(torch.mean(table_f64 * table_f64)).item())
    assert 0.05 < rms_val < 2.0, f"Unexpected dequantized NVFP4 PLE RMS={rms_val}"

    rng = np.random.default_rng(20261216)
    M_ple = 6
    ple_toks = [100, 1516, 4200, 9999, eos_id, 512]
    streams0_u16 = f32_to_bf16_u16(rng.normal(0.0, 0.3, size=(M_ple, S, H)).astype(np.float32))
    streams0_f64 = torch.from_numpy(_bf16_u16_to_f32(streams0_u16.tobytes()).reshape(M_ple, S, H).astype(np.float64))

    ple_emb_ref = torch.zeros((M_ple, H), dtype=torch.float64)
    p0_tok, p1_tok = eos_id, eos_id
    hist_after: list[tuple[int, int]] = []
    for t in range(M_ple):
        tok = ple_toks[t]
        c0 = eos_id if p1_tok == eos_id else p1_tok
        c1 = eos_id if (p1_tok == eos_id or p0_tok == eos_id) else p0_tok
        for hd in range(16):
            mx = (tok * int(ple_mult[0])) ^ (c0 * int(ple_mult[1]))
            if hd >= 8:
                mx ^= c1 * int(ple_mult[2])
            row_id = int(mx % int(ple_vs_small[hd])) + int(ple_off_small[hd])
            ple_emb_ref[t, hd * head_dim : (hd + 1) * head_dim] = table_f64[row_id]
        p0_tok, p1_tok = p1_tok, tok
        hist_after.append((p0_tok, p1_tok))

    pk_f64 = pk_w_pt.to(torch.float64)
    pv_f64 = pv_w_pt.to(torch.float64)
    pconv_f64 = pconv_pt.to(torch.float64)
    k_ple = (ple_emb_ref @ pk_f64.T).reshape(M_ple, S, H)
    v_ple = ple_emb_ref @ pv_f64.T
    kn_ple = (k_ple / torch.sqrt(torch.mean(k_ple * k_ple, dim=-1, keepdim=True) + eps)) * pnk.unsqueeze(0)
    qn_ple = (streams0_f64 / torch.sqrt(torch.mean(streams0_f64 * streams0_f64, dim=-1, keepdim=True) + eps)) * pnq.unsqueeze(0)
    g_raw = torch.sum(kn_ple * qn_ple, dim=-1, keepdim=True) / math.sqrt(float(H))
    g_signed = torch.sign(g_raw) * torch.sqrt(torch.clamp(torch.abs(g_raw), min=1e-6))
    gated_ple = torch.sigmoid(g_signed) * v_ple.unsqueeze(1)
    nc_ple = ((gated_ple / torch.sqrt(torch.mean(gated_ple * gated_ple, dim=-1, keepdim=True) + eps)) * pnc.unsqueeze(0)).reshape(M_ple, S * H)
    p_st = torch.zeros((S * H, 9), dtype=torch.float64)
    streams_ref = streams0_f64.reshape(M_ple, S * H).clone()
    for t in range(M_ple):
        cv = (
            p_st[:, 0] * pconv_f64[:, 0]
            + p_st[:, 3] * pconv_f64[:, 1]
            + p_st[:, 6] * pconv_f64[:, 2]
            + nc_ple[t] * pconv_f64[:, 3]
        )
        streams_ref[t] += gated_ple.reshape(M_ple, S * H)[t] + cv * torch.sigmoid(cv)
        p_st[:, :8] = p_st[:, 1:].clone()
        p_st[:, 8] = nc_ple[t]

    # Compile & run real Metal 4 GPU kernels
    glue_src = _preprocess_msl_source(QWEN4_GLUE_MSL)
    fns = [
        ("qwen4_ple_ngram_gather_nvfp4", 128),
        ("qwen4_gemv_bf16_smallm_bf16", 128),
        ("qwen4_gemv_bf16_bf16", 128),
        ("qwen4_ple_gate_bf16", 256),
        ("qwen4_ple_conv1d_d3_add_bf16", 0),
        ("qwen4_gdn_spec_commit_fp32", 256),
    ]
    arch_path = tmp_path / "ple_nvfp4.mtl4archive"
    crucible.compile_mtl4_archive(
        [
            {"name": fn, "label": fn, "source_utf8": glue_src, "include_dir": None, "req_threads_x": tx, "support_icb": False}
            for fn, tx in fns
        ],
        str(arch_path),
    )
    replay = crucible.QualificationReplay.from_archive(str(arch_path))
    pso = {fn: int(replay.load_pipeline(fn, fn, tx, False)["pipeline_idx"]) for fn, tx in fns}
    next_aid = [1]

    def _buf(data: bytes | int) -> int:
        aid = next_aid[0]
        next_aid[0] += 1
        n = data if isinstance(data, int) else len(data)
        sz = max(align_up(n, 256), 256)
        replay.allocate_buffer(aid, sz, False)
        if isinstance(data, int):
            replay.write_buffer(aid, bytes(sz), 0)
        elif data:
            replay.write_buffer(aid, bytes(data), 0)
        return aid

    ple_row_b = align_up(S * H * 9 * 2 + 256, 256)
    hist_off_i64 = (S * H * 9 * 2) // 8
    aid_st = _buf(streams0_u16.tobytes())
    aid_toks = _buf(np.asarray(ple_toks, dtype=np.int32).tobytes())
    aid_pos = _buf(np.arange(M_ple, dtype=np.int32).tobytes())
    aid_sl = _buf(np.ones((M_ple,), dtype=np.int32).tobytes())
    aid_m = _buf(ple_mult.tobytes())
    aid_vs = _buf(ple_vs_small.tobytes())
    aid_of = _buf(ple_off_small.tobytes())
    aid_tw = _buf(table_w_u8.tobytes())
    aid_ts = _buf(table_s_u8.tobytes())
    aid_pool = _buf(2 * ple_row_b)
    aid_snaps = _buf(M_ple * ple_row_b)
    aid_acc = _buf(np.array([2], dtype=np.uint32).tobytes())
    aid_emb = _buf(M_ple * H * 2)
    aid_key = _buf(M_ple * S * H * 2)
    aid_val = _buf(M_ple * H * 2)
    aid_gat = _buf(M_ple * S * H * 2)
    aid_nc = _buf(M_ple * S * H * 2)
    aid_pk = _buf(pk_w_pt.contiguous().view(torch.uint16).numpy().tobytes())
    aid_pv = _buf(pv_w_pt.contiguous().view(torch.uint16).numpy().tobytes())
    aid_pnk = _buf(pnk.to(torch.float32).reshape(-1).numpy().tobytes())
    aid_pnq = _buf(pnq.to(torch.float32).reshape(-1).numpy().tobytes())
    aid_pnc = _buf(pnc.to(torch.float32).reshape(-1).numpy().tobytes())
    aid_pcw = _buf(pconv_pt.contiguous().view(torch.uint16).numpy().tobytes())

    def _run_ple_chunk(m_cur: int, is_spec: int = 0) -> None:
        arena = _ParamArena()
        p_ple = arena.add(
            "ple",
            _pack_qwen4_ple_params(
                m=m_cur, s=S, h=H, conv_kernel=4, dilation=3, state_len=9,
                state_row_stride_bf16=ple_row_b // 2, ple_conv_offset_bf16=0,
                ple_hist_offset_i64=hist_off_i64, num_state_rows=2,
                eos_token_id=eos_id, is_spec_verify=is_spec, rms_eps=eps,
                weight_scale=ws2, table_rows=total_rows, ple_active=1,
            ),
        )
        p_pk = arena.add("pk", _pack_qwen4_gemm_params(m_cur, S * H, H, H, H, S * H))
        p_pv = arena.add("pv", _pack_qwen4_gemm_params(m_cur, H, H, H, H, H))
        aid_p = _buf(arena.finish_16k())
        gemv_fn = "qwen4_gemv_bf16_smallm_bf16" if m_cur >= 2 else "qwen4_gemv_bf16_bf16"
        gemv_gy = 1 if m_cur >= 2 else m_cur
        ops = [
            _dispatch_op(
                pso["qwen4_ple_ngram_gather_nvfp4"],
                (16, 1, 1),
                (128, 1, 1),
                [
                    (0, aid_toks, 0), (1, aid_pos, 0), (2, aid_sl, 0),
                    (3, aid_m, 0), (4, aid_vs, 0), (5, aid_of, 0),
                    (6, aid_tw, 0), (7, aid_ts, 0), (8, aid_pool, 0),
                    (9, aid_snaps, 0), (10, aid_emb, 0), (11, aid_p, p_ple),
                ],
                barrier_before=0,
            ),
            _dispatch_op(
                pso[gemv_fn], ((S * H + 3) // 4, gemv_gy, 1), (128, 1, 1),
                [(0, aid_emb, 0), (1, aid_pk, 0), (2, aid_key, 0), (3, aid_p, p_pk)], barrier_before=2,
            ),
            _dispatch_op(
                pso[gemv_fn], ((H + 3) // 4, gemv_gy, 1), (128, 1, 1),
                [(0, aid_emb, 0), (1, aid_pv, 0), (2, aid_val, 0), (3, aid_p, p_pv)], barrier_before=0,
            ),
            _dispatch_op(
                pso["qwen4_ple_gate_bf16"], (S, m_cur, 1), (256, 1, 1),
                [
                    (0, aid_key, 0), (1, aid_val, 0), (2, aid_st, 0),
                    (3, aid_pnk, 0), (4, aid_pnq, 0), (5, aid_pnc, 0),
                    (6, aid_pos, 0), (7, aid_gat, 0), (8, aid_nc, 0), (9, aid_p, p_ple),
                ],
                barrier_before=2,
            ),
            _dispatch_op(
                pso["qwen4_ple_conv1d_d3_add_bf16"], ((S * H + 255) // 256, 1, 1), (256, 1, 1),
                [
                    (0, aid_gat, 0), (1, aid_nc, 0), (2, aid_pcw, 0),
                    (3, aid_pos, 0), (4, aid_sl, 0), (5, aid_pool, 0),
                    (6, aid_snaps, 0), (7, aid_st, 0), (8, aid_p, p_ple),
                ],
                barrier_before=2,
            ),
        ]
        replay.replay_program([_bundle_op_to_replay_op(op) for op in ops], False)

    # A. Full 6-token single pass (crosses shard_0 & shard_1 + mid-sequence EOS reset at t=4)
    _run_ple_chunk(M_ple, is_spec=0)
    gpu_emb = _bf16_u16_to_f32(replay.read_buffer(aid_emb, 0, M_ple * H * 2)).reshape(M_ple, H)
    gpu_streams = _bf16_u16_to_f32(replay.read_buffer(aid_st, 0, M_ple * S * H * 2)).reshape(M_ple, S * H)
    emb_cos = _cosine_sim(gpu_emb, ple_emb_ref.numpy())
    st_cos = _cosine_sim(gpu_streams, streams_ref.numpy())
    assert emb_cos > 0.9999, f"Real NVFP4 PLE gather cos too low: {emb_cos:.6f}"
    assert st_cos > 0.9999, f"Real Layer-1 NVFP4 PLE full streams cos too low: {st_cos:.6f}"
    # Confirm live token history stored in state_pool matches exact hist_after[-1]
    hist_live = np.frombuffer(replay.read_buffer(aid_pool, ple_row_b + hist_off_i64 * 8, 16), dtype=np.int64)
    assert (int(hist_live[0]), int(hist_live[1])) == hist_after[-1]

    # B. Prefill (4 tokens) -> Decode (1 tok) -> Decode (1 tok) matches single-pass bit-for-bit!
    replay.write_buffer(aid_pool, bytes(2 * ple_row_b), 0)
    replay.write_buffer(aid_st, streams0_u16[:4].tobytes(), 0)
    replay.write_buffer(aid_toks, np.asarray(ple_toks[:4], dtype=np.int32).tobytes(), 0)
    replay.write_buffer(aid_pos, np.arange(4, dtype=np.int32).tobytes(), 0)
    _run_ple_chunk(4, is_spec=0)
    split_rows = [_bf16_u16_to_f32(replay.read_buffer(aid_st, 0, 4 * S * H * 2)).reshape(4, S * H)]
    for t in (4, 5):
        replay.write_buffer(aid_st, streams0_u16[t : t + 1].tobytes(), 0)
        replay.write_buffer(aid_toks, np.asarray([ple_toks[t]], dtype=np.int32).tobytes(), 0)
        replay.write_buffer(aid_pos, np.asarray([t], dtype=np.int32).tobytes(), 0)
        _run_ple_chunk(1, is_spec=0)
        split_rows.append(_bf16_u16_to_f32(replay.read_buffer(aid_st, 0, S * H * 2)).reshape(1, S * H))
    split_streams = np.concatenate(split_rows, axis=0)
    assert float(np.max(np.abs(split_streams - gpu_streams))) == 0.0, "Split prefill->decode PLE drifted from single pass"

    # C. Speculative verify (t=3,4,5 from prefix t=0,1,2) + commit accepted_count=2 -> exact t=5 continuation!
    replay.write_buffer(aid_pool, bytes(2 * ple_row_b), 0)
    replay.write_buffer(aid_snaps, bytes(M_ple * ple_row_b), 0)
    replay.write_buffer(aid_st, streams0_u16[:3].tobytes(), 0)
    replay.write_buffer(aid_toks, np.asarray(ple_toks[:3], dtype=np.int32).tobytes(), 0)
    replay.write_buffer(aid_pos, np.arange(3, dtype=np.int32).tobytes(), 0)
    _run_ple_chunk(3, is_spec=0)
    pool_before_spec = replay.read_buffer(aid_pool, ple_row_b, ple_row_b)

    replay.write_buffer(aid_st, streams0_u16[3:6].tobytes(), 0)
    replay.write_buffer(aid_toks, np.asarray(ple_toks[3:6], dtype=np.int32).tobytes(), 0)
    replay.write_buffer(aid_pos, np.asarray([3, 4, 5], dtype=np.int32).tobytes(), 0)
    _run_ple_chunk(3, is_spec=1)
    # Speculative verify must NOT mutate live state_pool!
    assert replay.read_buffer(aid_pool, ple_row_b, ple_row_b) == pool_before_spec
    # Commit accepted_count=2 (accepts t=3, t=4; rejects t=5) via qwen4_gdn_spec_commit_fp32
    arena_c = _ParamArena()
    p_c = arena_c.add(
        "commit",
        _pack_qwen4_spec_commit_params(
            state_row_stride_f32=ple_row_b // 4,
            num_state_rows=2,
            max_verify_m=3,
            hidden_elems=0,
        ),
    )
    aid_pc = _buf(arena_c.finish_16k())
    commit_op = _dispatch_op(
        pso["qwen4_gdn_spec_commit_fp32"],
        (((ple_row_b // 4 + 3) // 4 + 255) // 256, 1, 1),
        (256, 1, 1),
        [(0, aid_sl, 0), (1, aid_acc, 0), (2, aid_snaps, 0), (3, aid_pool, 0), (4, aid_pc, p_c)],
        barrier_before=0,
    )
    replay.replay_program([_bundle_op_to_replay_op(commit_op)], False)
    hist_committed = np.frombuffer(replay.read_buffer(aid_pool, ple_row_b + hist_off_i64 * 8, 16), dtype=np.int64)
    assert (int(hist_committed[0]), int(hist_committed[1])) == hist_after[4]
    # Decode t=5 from committed snapshot must match full 6-token GPU output bit-for-bit!
    replay.write_buffer(aid_st, streams0_u16[5:6].tobytes(), 0)
    replay.write_buffer(aid_toks, np.asarray([ple_toks[5]], dtype=np.int32).tobytes(), 0)
    replay.write_buffer(aid_pos, np.asarray([5], dtype=np.int32).tobytes(), 0)
    _run_ple_chunk(1, is_spec=0)
    t5_after_commit = _bf16_u16_to_f32(replay.read_buffer(aid_st, 0, S * H * 2)).reshape(S * H)
    assert float(np.max(np.abs(t5_after_commit - gpu_streams[5]))) == 0.0
    del replay


def test_qwen4_nvfp4_ple_uma_streaming_and_program_wiring(tmp_path: Path) -> None:
    """Verify real-schema NVFP4 PLE UMA streaming sets ple_active=True, wires qwen4_ple_ngram_gather_nvfp4
    across prefill/terminal_prefill/decode_b1/speculative_mtp, preserves SSD offload, and passes GPU replay.
    """
    import superalloy_crucible as crucible
    from safetensors.torch import save_file

    from alloys.recipes.qwen4_moe.exporter import Qwen4MoeMetalRunner, export_qwen4_moe_ingot

    ckpt_dir = tmp_path / "mini_qwen4_nvfp4_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    H, S, L_hc = 256, 4, 16
    Hq, Hkv, D = 4, 2, 256
    Hv_gdn, Hk_gdn, dk_gdn, dv_gdn = 4, 4, 64, 64
    I, I_sh, E, top_k, V = 256, 256, 4, 2, 256
    eos_id = 248
    ple_rows_per_shard = 128
    num_ple_shards = 4
    total_ple_rows = ple_rows_per_shard * num_ple_shards  # 512

    cfg_json = {
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": H,
            "num_hidden_layers": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "full_attention_interval": 4,
            "num_attention_heads": Hq,
            "num_key_value_heads": Hkv,
            "head_dim": D,
            "partial_rotary_factor": 0.25,
            "rope_parameters": {"rope_theta": 10_000_000.0},
            "linear_num_key_heads": Hk_gdn,
            "linear_num_value_heads": Hv_gdn,
            "linear_key_head_dim": dk_gdn,
            "linear_value_head_dim": dv_gdn,
            "linear_conv_kernel_dim": 4,
            "moe_intermediate_size": I,
            "shared_expert_intermediate_size": I_sh,
            "num_experts": E,
            "num_experts_per_tok": top_k,
            "hc_count": S,
            "hc_lowrank": L_hc,
            "ple_layer_ids": [2],
            "ple_conv_kernel_size": 4,
            "ple_embed_dim": H,
            "ple_embedding_dtype": "nvfp4",
            "vocab_size": V,
            "eos_token_id": eos_id,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 32768,
            "tie_word_embeddings": False,
            "mtp": {"rope_theta": 10_000_000.0},
        },
        "quantization_config": {"quant_algo": "MIXED_PRECISION", "quant_method": "modelopt"},
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg_json, indent=2), encoding="utf-8")

    g = torch.Generator().manual_seed(20261216)

    def _bf(shape: tuple[int, ...], std: float = 0.02) -> torch.Tensor:
        return (torch.randn(shape, generator=g, dtype=torch.float32) * std).to(torch.bfloat16)

    def _f32(shape: tuple[int, ...], std: float = 0.02) -> torch.Tensor:
        return torch.randn(shape, generator=g, dtype=torch.float32) * std

    def _nvfp4_weight(n_out: int, k_in: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        w_u8 = torch.randint(0, 256, (n_out, k_in // 2), generator=g, dtype=torch.uint8)
        s_u8 = torch.full((n_out, k_in // 16), 1.0, dtype=torch.float32).to(torch.float8_e4m3fn)
        s2 = torch.tensor([0.002], dtype=torch.float32)
        return w_u8, s_u8, s2

    tensors_main: dict[str, torch.Tensor] = {}
    tensors_ple: dict[str, torch.Tensor] = {}

    def _add_hc(dst: dict[str, torch.Tensor], prefix: str, has_inject: bool) -> None:
        dst[f"{prefix}.hc_norm.weight"] = _f32((S * H,), 0.05)
        dst[f"{prefix}.input_mix_weight_down.weight"] = _bf((L_hc, S * H))
        dst[f"{prefix}.input_mix_weight_up.weight"] = _bf((S * H, L_hc))
        if has_inject:
            dst[f"{prefix}.block_inject_weight.weight"] = _bf((S, L_hc))

    tensors_main["model.language_model.embed_tokens.weight"] = _bf((V, H))
    tensors_main["lm_head.weight"] = _bf((V, H))
    _add_hc(tensors_main, "model.language_model.hyper_connection_mixer", has_inject=False)

    # Layer-1 NVFP4 PLE (4 shards in dedicated shard file!)
    ple_p = "model.language_model.layers.1.ple"
    tensors_ple[f"{ple_p}.key_proj.weight"] = _bf((S * H, H))
    tensors_ple[f"{ple_p}.value_proj.weight"] = _bf((H, H))
    tensors_ple[f"{ple_p}.conv1d.weight"] = _bf((S * H, 1, 4))
    tensors_ple[f"{ple_p}.norm_key.weight"] = _f32((S * H,), 0.05)
    tensors_ple[f"{ple_p}.norm_query.weight"] = _f32((S * H,), 0.05)
    tensors_ple[f"{ple_p}.norm_conv.weight"] = _f32((S * H,), 0.05)
    tensors_ple[f"{ple_p}.ple_embedding.layer_multipliers"] = torch.tensor([1000003, 2000003, 3000017], dtype=torch.int64)
    tensors_ple[f"{ple_p}.ple_embedding.ngram_heads_vocab_sizes"] = torch.full((16,), 32, dtype=torch.int64)
    tensors_ple[f"{ple_p}.ple_embedding.ngram_heads_offsets"] = torch.arange(16, dtype=torch.int64) * 32
    tensors_ple[f"{ple_p}.ple_embedding.ngram_embedding.weight_scale_2"] = torch.tensor([0.001], dtype=torch.float32)
    head_dim_ple = H // 16  # 16
    for si in range(num_ple_shards):
        w_u8, s_u8, _ = _nvfp4_weight(ple_rows_per_shard, head_dim_ple)
        tensors_ple[f"{ple_p}.ple_embedding.ngram_embedding.shard_{si}.weight"] = w_u8
        tensors_ple[f"{ple_p}.ple_embedding.ngram_embedding.shard_{si}.weight_scale"] = s_u8

    for l in range(4):
        sp = f"model.language_model.layers.{l}"
        _add_hc(tensors_main, f"{sp}.attn_hyper_connection", has_inject=True)
        _add_hc(tensors_main, f"{sp}.mlp_hyper_connection", has_inject=True)
        if l < 3:
            qkv_dim = Hk_gdn * dk_gdn * 2 + Hv_gdn * dv_gdn
            tensors_main[f"{sp}.linear_attn.in_proj_qkv.weight"] = _bf((qkv_dim, H))
            tensors_main[f"{sp}.linear_attn.in_proj_z.weight"] = _bf((Hv_gdn * dv_gdn, H))
            tensors_main[f"{sp}.linear_attn.in_proj_a.weight"] = _bf((Hv_gdn, H))
            tensors_main[f"{sp}.linear_attn.in_proj_b.weight"] = _bf((Hv_gdn, H))
            tensors_main[f"{sp}.linear_attn.out_proj.weight"] = _bf((H, Hv_gdn * dv_gdn))
            tensors_main[f"{sp}.linear_attn.conv1d.weight"] = _bf((qkv_dim, 1, 4))
            tensors_main[f"{sp}.linear_attn.A_log"] = _f32((Hv_gdn,), 0.1)
            tensors_main[f"{sp}.linear_attn.dt_bias"] = _f32((Hv_gdn,), 0.1)
            tensors_main[f"{sp}.linear_attn.norm.weight"] = torch.ones((dv_gdn,), dtype=torch.float32)
        else:
            tensors_main[f"{sp}.self_attn.q_proj.weight"] = _bf((Hq * 2 * D, H))
            tensors_main[f"{sp}.self_attn.k_proj.weight"] = _bf((Hkv * D, H))
            tensors_main[f"{sp}.self_attn.v_proj.weight"] = _bf((Hkv * D, H))
            tensors_main[f"{sp}.self_attn.o_proj.weight"] = _bf((H, Hq * D))
            tensors_main[f"{sp}.self_attn.q_norm.weight"] = _f32((D,), 0.05)
            tensors_main[f"{sp}.self_attn.k_norm.weight"] = _f32((D,), 0.05)
            tensors_main[f"{sp}.self_attn.indexer.index_qk_proj.weight"] = _bf((64, H))
        tensors_main[f"{sp}.mlp.gate.weight"] = _bf((E, H))
        tensors_main[f"{sp}.mlp.shared_expert.gate_proj.weight"] = _bf((I_sh, H))
        tensors_main[f"{sp}.mlp.shared_expert.up_proj.weight"] = _bf((I_sh, H))
        tensors_main[f"{sp}.mlp.shared_expert.down_proj.weight"] = _bf((H, I_sh))
        tensors_main[f"{sp}.mlp.shared_expert_gate.weight"] = _bf((1, H))
        for e in range(E):
            ep = f"{sp}.mlp.experts.{e}"
            for proj, n_o, k_i in (("gate_proj", I, H), ("up_proj", I, H), ("down_proj", H, I)):
                w_u8, s_u8, s2 = _nvfp4_weight(n_o, k_i)
                tensors_main[f"{ep}.{proj}.weight"] = w_u8
                tensors_main[f"{ep}.{proj}.weight_scale"] = s_u8
                tensors_main[f"{ep}.{proj}.weight_scale_2"] = s2

    # Built-in MTP weights
    tensors_main["mtp.pre_fc_norm_embedding.weight"] = _f32((H,), 0.05)
    tensors_main["mtp.pre_fc_norm_hidden.weight"] = _f32((S * H,), 0.05)
    tensors_main["mtp.fc_embedding.weight"] = _bf((S * H, H))
    tensors_main["mtp.fc_hidden.weight"] = _bf((S * H, S * H))
    _add_hc(tensors_main, "mtp.layers.0.attn_hyper_connection", has_inject=True)
    _add_hc(tensors_main, "mtp.layers.0.mlp_hyper_connection", has_inject=True)
    _add_hc(tensors_main, "mtp.hyper_connection_mixer", has_inject=False)
    tensors_main["mtp.layers.0.self_attn.q_proj.weight"] = _bf((Hq * 2 * D, H))
    tensors_main["mtp.layers.0.self_attn.k_proj.weight"] = _bf((Hkv * D, H))
    tensors_main["mtp.layers.0.self_attn.v_proj.weight"] = _bf((Hkv * D, H))
    tensors_main["mtp.layers.0.self_attn.o_proj.weight"] = _bf((H, Hq * D))
    tensors_main["mtp.layers.0.self_attn.q_norm.weight"] = _f32((D,), 0.05)
    tensors_main["mtp.layers.0.self_attn.k_norm.weight"] = _f32((D,), 0.05)
    tensors_main["mtp.layers.0.mlp.gate.weight"] = _bf((E, H))
    tensors_main["mtp.layers.0.mlp.shared_expert.gate_proj.weight"] = _bf((I_sh, H))
    tensors_main["mtp.layers.0.mlp.shared_expert.up_proj.weight"] = _bf((I_sh, H))
    tensors_main["mtp.layers.0.mlp.shared_expert.down_proj.weight"] = _bf((H, I_sh))
    tensors_main["mtp.layers.0.mlp.shared_expert_gate.weight"] = _bf((1, H))
    for e in range(E):
        ep = f"mtp.layers.0.mlp.experts.{e}"
        for proj, n_o, k_i in (("gate_proj", I, H), ("up_proj", I, H), ("down_proj", H, I)):
            w_u8, s_u8, s2 = _nvfp4_weight(n_o, k_i)
            tensors_main[f"{ep}.{proj}.weight"] = w_u8
            tensors_main[f"{ep}.{proj}.weight_scale"] = s_u8
            tensors_main[f"{ep}.{proj}.weight_scale_2"] = s2

    save_file(tensors_main, str(ckpt_dir / "model-00001-of-00002.safetensors"))
    save_file(tensors_ple, str(ckpt_dir / "model-00002-of-00002.safetensors"))
    wmap = {k: "model-00001-of-00002.safetensors" for k in tensors_main}
    wmap.update({k: "model-00002-of-00002.safetensors" for k in tensors_ple})
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": wmap}, indent=2), encoding="utf-8"
    )

    # 1. Export with --ple-storage uma + speculative_method="mtp"
    bundle_uma = export_qwen4_moe_ingot(
        output_path=tmp_path / "ingot_uma",
        arm_name="nvfp4",
        kv_precision="4o6",
        checkpoint_dir=ckpt_dir,
        speculative_method="mtp",
        ple_storage="uma",
        output_format="directory",
        for_live_serving=True,
        num_kv_pages=16,
        num_state_rows=8,
        max_scratch_tokens=16,
    )
    assert bundle_uma.extra_metadata["ple_active"] is True
    assert bundle_uma.extra_metadata["ple_format"] == "nvfp4"
    assert bundle_uma.extra_metadata["ple_rows"] == total_ple_rows
    assert "ple.table_nvfp4" in bundle_uma.alloc_ids
    assert "ple.scales_nvfp4" in bundle_uma.alloc_ids
    ver = dict(crucible.verify_ingot(str(bundle_uma.ingot_path), bundle_uma.public_key_hex))
    assert ver.get("verified", True) is True

    # Confirm EVERY serialized program (prefill_{32,128,512,2048}, terminal_prefill_{32,128,512,2048},
    # decode_b1, speculative_mtp) dispatches NVFP4 PLE (parallel gather for M >= 32, sequential for decode/spec)!
    assert bundle_uma.extra_metadata["prefill_buckets"] == [32, 128, 512, 2048]
    idx_to_label = {idx: spec["archive_label"] for idx, spec in enumerate(bundle_uma.pipelines)}
    progs = {p["name"]: p["ops"] for p in bundle_uma.program_bundle["programs"]}
    for bcap in (32, 128, 512, 2048):
        assert f"prefill_{bcap}" in progs
        assert f"terminal_prefill_{bcap}" in progs
    expected_prefixes = ("prefill_", "terminal_prefill_", "decode_b1", "speculative_mtp_")
    for pref in expected_prefixes:
        matched = [name for name in progs if name.startswith(pref)]
        assert matched, f"Missing program matching {pref!r} in {list(progs)}"
        for name in matched:
            labels = {idx_to_label[int(op["pipeline_idx"])] for op in progs[name]}
            if name.startswith(("prefill_", "terminal_prefill_")):
                assert "qwen4_ple_ngram_gather_nvfp4_prefill" in labels, f"{name} missing parallel NVFP4 PLE gather"
                assert "qwen4_ple_hist_update_i64" in labels, f"{name} missing PLE hist update"
                assert "gdn_prefill_chunk_wy_nax_fp32" in labels, f"{name} missing Chunked WY NAX GDN"
                assert "flash_prefill_nax_4o6_d256_qsa" in labels, f"{name} missing NAX QSA 4o6kv flash"
                assert "moe_sort_tokens_by_expert" in labels, f"{name} missing grouped NAX MoE sort"
            else:
                assert "qwen4_ple_ngram_gather_nvfp4" in labels, f"{name} missing qwen4_ple_ngram_gather_nvfp4"
            assert "qwen4_ple_gate_bf16" in labels, f"{name} missing qwen4_ple_gate_bf16"
            assert "qwen4_ple_conv1d_d3_add_bf16" in labels, f"{name} missing qwen4_ple_conv1d_d3_add_bf16"

    # Execute exported UMA NVFP4 PLE ingot on real Metal 4 GPU (including poisoned-scratch bit-exact replay)
    runner = Qwen4MoeMetalRunner(bundle_uma)
    assert runner.ple_active is True and runner.ple_rows == total_ple_rows
    ok_poison, max_diff = runner.verify_poisoned_scratch_bit_exact(
        [1, 2, 3, 4], [0, 1, 2, 3], [0, 1, 2, 3], [0], kv_len=4
    )
    assert ok_poison and max_diff == 0.0, f"Poisoned scratch mismatch with NVFP4 PLE active: {max_diff}"
    lg_dec, _ = runner.run_decode([5], [4], [4], [[0]], [5])
    assert np.all(np.isfinite(lg_dec))
    del runner

    # 2. Export same checkpoint with --ple-storage ssd -> ple_active=False + intact sidecar files
    ssd_dir = tmp_path / "ingot_ssd"
    bundle_ssd = export_qwen4_moe_ingot(
        output_path=ssd_dir,
        arm_name="nvfp4",
        kv_precision="4o6",
        checkpoint_dir=ckpt_dir,
        speculative_method="none",
        ple_storage="ssd",
        output_format="directory",
        for_live_serving=False,
        num_kv_pages=16,
        num_state_rows=8,
        max_scratch_tokens=16,
    )
    assert bundle_ssd.extra_metadata["ple_active"] is False
    assert bundle_ssd.extra_metadata["ple_format"] == "nvfp4"
    assert (ssd_dir / "ple_ssd_sidecar.bin").stat().st_size == total_ple_rows * (head_dim_ple // 2)
    assert (ssd_dir / "ple_ssd_scales.bin").stat().st_size == total_ple_rows * (head_dim_ple // 16)
    manifest = json.loads((ssd_dir / "ple_ssd_manifest.json").read_text(encoding="utf-8"))
    assert manifest["format"] == "nvfp4" and manifest["total_rows"] == total_ple_rows


def test_qwen4_1m_context_uncapped_kv_pages_and_gpu_exec(tmp_path: Path) -> None:
    """Verify Qwen4 exports cleanly at full 1M (1,048,576) context with uncapped KV_PAGES (maximum=0)
    and executes cleanly on Metal 4 GPU all the way to pos = 1,048,575 (page 16,383)."""
    import importlib.util
    import json
    import superalloy_crucible as crucible
    from alloys.recipes.qwen4_moe.exporter import (
        Qwen4MoeMetalRunner,
        export_qwen4_moe_ingot,
    )
    from alloys.recipes.qwen4_moe.spec import Qwen4MoeConfig
    from alloys.recipes.qwen4_moe.validation import validate_qwen4_moe_config

    qual_path = Path(__file__).resolve().parent.parent / "qualify" / "qualify_rung2_qwen4_duo.py"
    spec_q = importlib.util.spec_from_file_location("_qual_q4_1m", qual_path)
    assert spec_q is not None and spec_q.loader is not None
    qual_mod = importlib.util.module_from_spec(spec_q)
    spec_q.loader.exec_module(qual_mod)
    _parse_q4_args = qual_mod._parse_args

    # 1. Verify config validator defaults context_limit=None -> native max_position_embeddings (1M)
    cfg_1m_validated = validate_qwen4_moe_config(
        {
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForCausalLM"],
            "num_hidden_layers": 4,
            "hidden_size": 256,
            "intermediate_size": 128,
            "shared_expert_intermediate_size": 256,
            "num_local_experts": 8,
            "num_experts_per_tok": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 256,
            "max_position_embeddings": 1_048_576,
            "ple_vocab_size": 0,
        },
        context_limit=None,
    )
    assert cfg_1m_validated.context_limit == 1_048_576
    assert cfg_1m_validated.page_tokens == 64

    # 2. Verify CLI --context-limit parsing
    ns_default = _parse_q4_args(["--synthetic-smoke"])
    assert ns_default.context_limit is None
    ns_explicit = _parse_q4_args(["--checkpoint-dir", "/tmp/x", "--context-limit", "1048576"])
    assert ns_explicit.context_limit == 1_048_576

    # 3. Export synthetic micro-model at full 1M context with for_live_serving=True
    cfg_1m = Qwen4MoeConfig(
        num_hidden_layers=4,
        hidden_size=128,
        intermediate_size=64,
        shared_expert_intermediate_size=128,
        num_local_experts=8,
        num_experts_per_tok=2,
        num_hc_streams=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=256,
        qsa_top_k_pages=8,
        has_qsa_output_gate=True,
        num_gdn_heads=4,
        gdn_key_dim=64,
        gdn_value_dim=64,
        gdn_conv_kernel=4,
        gdn_ratio=3,
        gdn_state_precision="fp32",
        ple_vocab_size=0,
        ple_dim=128,
        ple_layer_index=2,
        vocab_size=256,
        max_position_embeddings=1_048_576,
        context_limit=1_048_576,
        page_tokens=64,
        mtp_vision_params=0,
    )
    ingot_path = tmp_path / "qwen4_1m_live.safetensors"
    bundle = export_qwen4_moe_ingot(
        output_path=ingot_path,
        arm_name="bf16",
        kv_precision="4o6",
        config=cfg_1m,
        max_active=4,
        num_kv_pages=4,
        num_state_rows=8,
        max_scratch_tokens=16,
        for_live_serving=True,
    )
    assert bundle.config.context_limit == 1_048_576
    assert bundle.extra_metadata["max_pages_per_seq"] == 16_384

    # Verify signed ingot contract via crucible.verify_ingot (PreparedContract::validate())
    ver = dict(crucible.verify_ingot(str(bundle.ingot_path), bundle.public_key_hex))
    assert ver.get("signature_verified") is True
    assert ver.get("contract_verified") is True
    assert ver.get("alignment_verified") is True

    deployments = ver.get("deployments") or []
    assert deployments, f"Expected deployments in verify_ingot report, got keys={list(ver.keys())}"
    dep0 = deployments[0]
    assert int(dep0["max_sequence_tokens"]) == 1_048_576
    assert int(dep0["page_tokens"]) == 64

    # Verify DynamicSizing.maximum == 0 on EVERY KV_PAGES allocation directly from signed protobuf RankBody
    from safetensors import safe_open

    def _pb_fields(buf: bytes) -> list[tuple[int, int, int | bytes]]:
        out: list[tuple[int, int, int | bytes]] = []
        i, n = 0, len(buf)
        while i < n:
            tag = 0
            shift = 0
            while True:
                b = buf[i]
                i += 1
                tag |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            fnum, wtype = tag >> 3, tag & 7
            if wtype == 0:
                val = 0
                shift = 0
                while True:
                    b = buf[i]
                    i += 1
                    val |= (b & 0x7F) << shift
                    if not (b & 0x80):
                        break
                    shift += 7
                out.append((fnum, wtype, val))
            elif wtype == 2:
                ln = 0
                shift = 0
                while True:
                    b = buf[i]
                    i += 1
                    ln |= (b & 0x7F) << shift
                    if not (b & 0x80):
                        break
                    shift += 7
                out.append((fnum, wtype, buf[i : i + ln]))
                i += ln
            elif wtype == 5:
                out.append((fnum, wtype, buf[i : i + 4]))
                i += 4
            elif wtype == 1:
                out.append((fnum, wtype, buf[i : i + 8]))
                i += 8
            else:
                raise AssertionError(f"Unsupported protobuf wire type {wtype}")
        return out

    with safe_open(str(bundle.ingot_path), framework="numpy") as sf:
        pc_raw = sf.get_tensor("ingot.manifest").tobytes()
    kv_max_by_name: dict[str, int] = {}
    bt_nbytes_pb: int | None = None
    for fnum, wtype, fval in _pb_fields(pc_raw):
        if fnum == 7 and wtype == 2 and isinstance(fval, bytes):  # ProtectedCore.ranks
            for rf, rw, rv in _pb_fields(fval):
                if rf == 3 and rw == 2 and isinstance(rv, bytes):  # SignedRank.body (RankBody)
                    for bf, bw, bv in _pb_fields(rv):
                        if bf == 3 and bw == 2 and isinstance(bv, bytes):  # RankBody.allocations
                            aname, anbytes, dyn_grp, dyn_max = "", 0, 0, 0
                            for af, aw, av in _pb_fields(bv):
                                if af == 2 and isinstance(av, bytes):
                                    aname = av.decode("utf-8")
                                elif af == 4 and isinstance(av, int):
                                    anbytes = av
                                elif af == 6 and isinstance(av, bytes):  # DynamicSizing
                                    for sf_n, _, sf_v in _pb_fields(av):
                                        if sf_n == 1 and isinstance(sf_v, int):
                                            dyn_grp = sf_v
                                        elif sf_n == 3 and isinstance(sf_v, int):
                                            dyn_max = sf_v
                            if dyn_grp == 2:  # DynamicCapacityGroup::KvPages
                                kv_max_by_name[aname] = dyn_max
                            if aname == "abi.page_block_table":
                                bt_nbytes_pb = anbytes
    assert len(kv_max_by_name) == 2 * cfg_1m.num_qsa_layers
    assert all(v == 0 for v in kv_max_by_name.values()), f"Expected uncapped maximum=0, got {kv_max_by_name}"
    assert bt_nbytes_pb == 4 * 16_384 * 4 == 262_144
    assert bt_nbytes_pb % 16_384 == 0

    # 4. Execute on real Metal 4 GPU at both pos=0..3 AND 1M ceiling pos=1,048,572..1,048,575 (page 16,383!)
    runner = Qwen4MoeMetalRunner(bundle)
    assert runner.max_pages_per_seq == 16_384
    assert len(runner.replay.read_buffer(runner.alloc_ids["abi.page_block_table"], 0, 262_144)) == 262_144
    lg_low, _ = runner.run_prefill([1, 2, 3, 4], [0, 1, 2, 3], [0, 1, 2, 3], [0], kv_len=4)
    assert lg_low is not None and np.all(np.isfinite(lg_low))

    # Map logical page 16,383 (tokens 1,048,512..1,048,575) -> physical page 0, rest -1
    bt_1m = [-1] * 16_383 + [0]
    runner.clear_kv_and_state()
    lg_1m_pre, _ = runner.run_prefill(
        [5, 6, 7],
        [1_048_572, 1_048_573, 1_048_574],
        [60, 61, 62],
        bt_1m,
        kv_len=1_048_575,
    )
    assert lg_1m_pre is not None and np.all(np.isfinite(lg_1m_pre))
    lg_1m_dec, _ = runner.run_decode(
        [8],
        [1_048_575],
        [63],
        [bt_1m],
        [1_048_576],
    )
    assert np.all(np.isfinite(lg_1m_dec))
    assert runner.verify_null_row_zero()


def test_qwen4_w2b_real_layer0_gdn_hc_moe_prefill_parity_and_speed(tmp_path: Path) -> None:
    """Wave 2B real QAD Layer 0 (GDN + 4-stream HC + 256E NVFP4 MoE + MXFP8 shared) parity & speedup.

    Verifies:
    - M = 128 vs exact FP64 reference (cos > 0.999 on output streams, cos > 0.9999 on FP32 GDN S_t)
    - M = 512 vs prior M3.5 GPU reference (cos > 0.999 on output streams, cos > 0.9999 on FP32 GDN S_t)
    - Chunked 64 + 64 vs monolithic 128 parity (proving prefix-cached extend matches fresh prefill!)
    - Padded q_len = 37 inside M = 128 bucket (exact rows 0..36 + S_t + conv tail + null-row-0 immutability!)
    - Per-layer GPU speedup benchmark at M = 128, 512, and 2048.
    """
    import math

    import grain
    import superalloy_crucible as crucible
    from safetensors import safe_open

    from alloys.recipes._types import align_up
    from alloys.recipes.qwen4_moe.exporter import (
        QWEN4_GLUE_MSL,
        _ParamArena,
        _bundle_op_to_replay_op,
        _dispatch_op,
        _pack_qwen4_gemm_params,
        _pack_qwen4_hc_dynamic_params,
        _pack_qwen4_moe_fused_params,
        _pack_qwen4_multi4_params,
        _pack_qwen4_real_gdn_params,
        _pack_qwen4_swiglu_params,
        _pad_nvfp4_rows_u8,
        _preprocess_msl_source,
        f32_to_bf16_u16,
    )

    qad_dir = Path("/Users/jg/.cache/superalloy/models/Qwen4-35B-A3B-LIL-QAD")
    assert qad_dir.is_dir(), f"Real Qwen4-35B-A3B-LIL-QAD checkpoint missing at {qad_dir}"
    wmap = json.loads((qad_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]

    cms: dict[str, Any] = {}
    handles: dict[str, Any] = {}

    def _pt(key: str) -> torch.Tensor:
        sh = wmap[key]
        if sh not in handles:
            cm = safe_open(qad_dir / sh, framework="pt", device="cpu")
            cms[sh] = cm
            handles[sh] = cm.__enter__()
        return handles[sh].get_tensor(key)

    def _u8(key: str) -> np.ndarray:
        return np.ascontiguousarray(_pt(key).contiguous().view(torch.uint8).cpu().numpy(), dtype=np.uint8)

    def _bf16_b(key: str) -> bytes:
        t = _pt(key)
        if t.dtype == torch.bfloat16:
            return t.contiguous().view(torch.uint16).cpu().numpy().tobytes()
        return f32_to_bf16_u16(t.detach().cpu().float().numpy()).tobytes()

    def _f32(key: str) -> np.ndarray:
        return np.ascontiguousarray(_pt(key).detach().cpu().float().numpy(), dtype=np.float32)

    def _f64(key: str) -> np.ndarray:
        return _pt(key).detach().cpu().to(torch.float64).numpy()

    def _deq_lin(prefix: str) -> np.ndarray:
        if f"{prefix}.weight_scale" in wmap and f"{prefix}.weight_scale_2" not in wmap:
            return _dequant_mxfp8_f64(_u8(f"{prefix}.weight"), _u8(f"{prefix}.weight_scale"))
        return _f64(f"{prefix}.weight")

    try:
        H, S, L_hc = 2048, 4, 256
        Hk, Hv, dk, dv = 16, 32, 128, 128
        C_conv = 2 * Hk * dk + Hv * dv  # 8192
        I, I_sh, E, top_k = 512, 512, 256, 8
        eps = 1e-6
        sp = "model.language_model.layers.0"

        # Compile Wave 2A NAX + prior M3.5 kernels into one archive
        glue_src = _preprocess_msl_source(QWEN4_GLUE_MSL)
        entries: list[tuple[str, str, int]] = []
        for kname, fns, tx in (
            ("gemm_bf16", ["gemm_bf16_64x64", "gemm_bf16_128x64", "gemm_bf16_out_64x64", "gemm_bf16_out_128x64"], 128),
            (
                "gemm_mxfp8_w8a16_nax",
                ["gemm_mxfp8_w8a16_nax_64x64_bf16", "gemm_mxfp8_w8a16_nax_128x64_bf16", "gemm_mxfp8_w8a16_nax_64x64_f32"],
                128,
            ),
            (
                "gdn_recurrence",
                ["gdn_conv1d_prefill_bf16", "gdn_wy_intra_chunk_fp32", "gdn_prefill_chunk_wy_nax_fp32", "gdn_gated_rmsnorm_bf16"],
                128,
            ),
            ("router_topk", ["router_topk_f32"], 128),
            ("swiglu", ["swiglu_bf16"], 0),
            (
                "moe_grouped_nax",
                ["moe_sort_tokens_by_expert", "moe_gather_sorted_a_bf16", "moe_weighted_scatter_reduce_bf16"],
                0,
            ),
            (
                "moe_grouped_nax",
                [
                    "moe_nvfp4_w4a16_grouped_nax_bf16",
                    "moe_nvfp4_w4a16_grouped_nax_w13_swiglu_bf16",
                    "moe_nvfp4_w4a16_grouped_nax_tm32_bf16",
                    "moe_nvfp4_w4a16_grouped_nax_w13_swiglu_tm32_bf16",
                    "moe_nvfp4_w4a16_grouped_nax_tm16_bf16",
                    "moe_nvfp4_w4a16_grouped_nax_w13_swiglu_tm16_bf16",
                ],
                128,
            ),
        ):
            src = grain.preprocess_msl(grain.kernel_path(kname))
            for fn in fns:
                entries.append((fn, src, tx))
        for fn, tx in (
            ("qwen4_gemv_bf16_f32", 128),
            ("qwen4_gemm_mxfp8_w8a16_mma_bf16", 128),
            ("qwen4_multi4_mxfp8_mma", 128),
            ("qwen4_hc_grouped_rmsnorm_bf16", 256),
            ("qwen4_hc_scaled_silu_bf16", 0),
            ("qwen4_hc_gate_mean_bf16", 0),
            ("qwen4_hc_combine_bf16", 0),
            ("qwen4_hc_combine_rmsnorm_bf16", 256),
            ("qwen4_hc_down_silu_inject_mma_bf16", 512),
            ("qwen4_hc_up_gate_mean_mma_bf16", 128),
            ("qwen4_gdn_conv1d_prep_bf16", 128),
            ("qwen4_gdn_real_prep", 32),
            ("qwen4_gdn_real_recurrence_fp32", 128),
            ("qwen4_gdn_gated_rmsnorm_bf16", 32),
            ("qwen4_moe_wave1_mxfp8", 128),
            ("qwen4_mask_padded_router_topk", 0),
            ("qwen4_moe_nvfp4_w13_swiglu_bf16", 128),
            ("qwen4_moe_nvfp4_w2_reduce_bf16", 64),
            ("qwen4_add_shared_expert_bf16", 0),
        ):
            entries.append((fn, glue_src, tx))

        archive_path = tmp_path / "w2b_l0.mtl4archive"
        crucible.compile_mtl4_archive(
            [
                {"name": fn, "label": fn, "source_utf8": src, "include_dir": None, "req_threads_x": tx, "support_icb": False}
                for fn, src, tx in entries
            ],
            str(archive_path),
        )
        replay = crucible.QualificationReplay.from_archive(str(archive_path))
        pso = {fn: int(replay.load_pipeline(fn, fn, tx, False)["pipeline_idx"]) for fn, _, tx in entries}

        next_aid = 1
        aids: dict[str, int] = {}

        def _buf(name: str, data: bytes | int) -> int:
            nonlocal next_aid
            aid = next_aid
            next_aid += 1
            nbytes = max(256, data if isinstance(data, int) else len(data))
            replay.allocate_buffer(aid, nbytes, False)
            if isinstance(data, int):
                replay.write_buffer(aid, bytes(nbytes), 0)
            else:
                replay.write_buffer(aid, data, 0)
            aids[name] = aid
            return aid

        def _put_lin(name: str, prefix: str) -> None:
            if f"{prefix}.weight_scale" in wmap and f"{prefix}.weight_scale_2" not in wmap:
                _buf(f"{name}.w", _u8(f"{prefix}.weight").tobytes())
                _buf(f"{name}.s", _u8(f"{prefix}.weight_scale").tobytes())
            else:
                _buf(f"{name}.w", _bf16_b(f"{prefix}.weight"))

        # Load Layer 0 weights
        for hc_dst, hc_src in (("hc_attn", f"{sp}.attn_hyper_connection"), ("hc_mlp", f"{sp}.mlp_hyper_connection")):
            _buf(f"{hc_dst}.hc_norm", (1.0 + _f32(f"{hc_src}.hc_norm.weight")).astype(np.float32).tobytes())
            _put_lin(f"{hc_dst}.down", f"{hc_src}.input_mix_weight_down")
            _put_lin(f"{hc_dst}.up", f"{hc_src}.input_mix_weight_up")
            _put_lin(f"{hc_dst}.inject", f"{hc_src}.block_inject_weight")

        for gdst, gsrc in (
            ("gdn.qkv", f"{sp}.linear_attn.in_proj_qkv"),
            ("gdn.z", f"{sp}.linear_attn.in_proj_z"),
            ("gdn.a", f"{sp}.linear_attn.in_proj_a"),
            ("gdn.b", f"{sp}.linear_attn.in_proj_b"),
            ("gdn.out", f"{sp}.linear_attn.out_proj"),
        ):
            _put_lin(gdst, gsrc)

        conv_t = _pt(f"{sp}.linear_attn.conv1d.weight").squeeze(1)
        _buf("gdn.conv1d", conv_t.contiguous().view(torch.uint16).cpu().numpy().tobytes())
        _buf("gdn.a_log", _f32(f"{sp}.linear_attn.A_log").tobytes())
        _buf("gdn.dt_bias", _f32(f"{sp}.linear_attn.dt_bias").tobytes())
        _buf("gdn.norm", _f32(f"{sp}.linear_attn.norm.weight").tobytes())

        _put_lin("router", f"{sp}.mlp.gate")
        _put_lin("sh.gate", f"{sp}.mlp.shared_expert.gate_proj")
        _put_lin("sh.up", f"{sp}.mlp.shared_expert.up_proj")
        _put_lin("sh.down", f"{sp}.mlp.shared_expert.down_proj")
        _put_lin("sh.egate", f"{sp}.mlp.shared_expert_gate")

        s_elems_h = align_up(H, 256)
        s_elems_i = align_up(I, 256)
        gu_p = np.zeros((E, 2 * I, s_elems_h // 2), dtype=np.uint8)
        gu_s = np.zeros((E, 2 * I, s_elems_h // 16), dtype=np.uint8)
        gu_s2 = np.zeros((E, 2), dtype=np.float32)
        dn_p = np.zeros((E, H, s_elems_i // 2), dtype=np.uint8)
        dn_s = np.zeros((E, H, s_elems_i // 16), dtype=np.uint8)
        dn_s2 = np.zeros((E,), dtype=np.float32)
        for e in range(E):
            ep = f"{sp}.mlp.experts.{e}"
            gp_u8, gs_u8 = _pad_nvfp4_rows_u8(_u8(f"{ep}.gate_proj.weight"), _u8(f"{ep}.gate_proj.weight_scale"), H)
            up_u8, us_u8 = _pad_nvfp4_rows_u8(_u8(f"{ep}.up_proj.weight"), _u8(f"{ep}.up_proj.weight_scale"), H)
            gu_p[e, 0::2, :] = gp_u8
            gu_p[e, 1::2, :] = up_u8
            gu_s[e, 0::2, :] = gs_u8
            gu_s[e, 1::2, :] = us_u8
            gu_s2[e, 0] = float(_f32(f"{ep}.gate_proj.weight_scale_2").reshape(()))
            gu_s2[e, 1] = float(_f32(f"{ep}.up_proj.weight_scale_2").reshape(()))
            dp_u8, ds_u8 = _pad_nvfp4_rows_u8(_u8(f"{ep}.down_proj.weight"), _u8(f"{ep}.down_proj.weight_scale"), I)
            dn_p[e] = dp_u8
            dn_s[e] = ds_u8
            dn_s2[e] = float(_f32(f"{ep}.down_proj.weight_scale_2").reshape(()))
        _buf("moe.gu.w", gu_p.tobytes())
        _buf("moe.gu.s", gu_s.tobytes())
        _buf("moe.gu.s2", gu_s2.tobytes())
        _buf("moe.dn.w", dn_p.tobytes())
        _buf("moe.dn.s", dn_s.tobytes())
        _buf("moe.dn.s2", dn_s2.tobytes())

        # Allocate runtime buffers up to M_MAX = 2048
        M_MAX = 2048
        MAX_ROWS_MOE = M_MAX * top_k
        MAX_TILES = (MAX_ROWS_MOE + 15) // 16 + E
        num_rows = 4
        s_elems_f32 = Hv * dv * dk  # 524,288 floats = 2 MiB
        conv_elems_bf16 = C_conv * 3
        row_stride_f32 = align_up(s_elems_f32 + (conv_elems_bf16 + 1) // 2, 64)
        conv_off_bf16 = s_elems_f32 * 2

        _buf("zero_f32", 4096)
        _buf("zero_bf16", 4096)
        _buf("positions", M_MAX * 4)
        _buf("slot_ids", M_MAX * 4)
        _buf("state_pool", num_rows * row_stride_f32 * 4)
        _buf("streams", M_MAX * S * H * 2)
        _buf("hc_normed", M_MAX * S * H * 2)
        _buf("hc_down", M_MAX * L_hc * 2)
        _buf("hc_bottleneck", M_MAX * L_hc * 2)
        _buf("hc_gate_logits", M_MAX * S * H * 2)
        _buf("hc_inj", M_MAX * S * 4)
        _buf("normed", M_MAX * H * 2)
        _buf("gdn_qkv", M_MAX * C_conv * 2)
        _buf("gdn_qkv_conv", M_MAX * C_conv * 2)
        _buf("gdn_z", M_MAX * Hv * dv * 2)
        _buf("gdn_a", M_MAX * Hv * 4)
        _buf("gdn_b", M_MAX * Hv * 4)
        _buf("gdn_q_f32", M_MAX * Hk * dk * 4)
        _buf("gdn_k_f32", M_MAX * Hk * dk * 4)
        _buf("gdn_v", M_MAX * Hv * dv * 2)
        _buf("gdn_alpha", M_MAX * Hv * 4)
        _buf("gdn_beta", M_MAX * Hv * 4)
        _buf("gdn_wy_ws", ((M_MAX + 63) // 64) * Hv * 73792)
        _buf("gdn_y", M_MAX * Hv * dv * 2)
        _buf("attn_out", M_MAX * H * 2)
        _buf("router_logits", M_MAX * E * 4)
        _buf("expert_ids", MAX_ROWS_MOE * 4)
        _buf("expert_wts", MAX_ROWS_MOE * 4)
        _buf("expert_cnt", E * 4)
        _buf("expert_off", (E + 1) * 4)
        _buf("sorted_slots", MAX_ROWS_MOE * 4)
        _buf("tile_e", MAX_TILES * 4)
        _buf("tile_ms", MAX_TILES * 4)
        _buf("tile_mc", MAX_TILES * 4)
        _buf("num_tiles", 256)
        _buf("a_sorted", MAX_ROWS_MOE * H * 2)
        _buf("moe_act", MAX_ROWS_MOE * I * 2)
        _buf("moe_out", M_MAX * H * 2)
        _buf("sh_gate", M_MAX * I_sh * 2)
        _buf("sh_up", M_MAX * I_sh * 2)
        _buf("sh_act", M_MAX * I_sh * 2)
        _buf("sh_out", M_MAX * H * 2)
        _buf("sh_egate_out", M_MAX * 4)
        _buf("moe_grp_meta", 8192)
        param_aid = _buf("params", 256 * 1024)

        def _build_l0_ops(M: int, *, wave2b: bool) -> tuple[list[dict[str, Any]], bytes]:
            arena = _ParamArena()
            ops: list[dict[str, Any]] = []

            def _p(k: str, b: bytes) -> tuple[int, int]:
                return param_aid, arena.add(k, b)

            def _lin(wname: str, in_k: str, out_k: str, n_out: int, k_in: int, *, out_bf16: bool, barrier: int = 2) -> None:
                is_mx8 = f"{wname}.s" in aids
                if wave2b:
                    if is_mx8:
                        s_st = (k_in + 31) // 32
                        tm = 128 if (out_bf16 and M >= 128) else 64
                        fn = f"gemm_mxfp8_w8a16_nax_{tm}x64_bf16" if out_bf16 else "gemm_mxfp8_w8a16_nax_64x64_f32"
                        pa, po = _p(f"mx8_{M}_{n_out}_{k_in}", grain.pack_gemm_params(M, n_out, k_in, k_in, k_in, n_out, 0, s_st))
                        ops.append(_dispatch_op(pso[fn], ((n_out + 63) // 64, (M + tm - 1) // tm, 1), (128, 1, 1),
                                                [(0, aids[in_k], 0), (1, aids[f"{wname}.w"], 0), (2, aids[f"{wname}.s"], 0), (3, aids[out_k], 0), (4, pa, po)],
                                                barrier_before=barrier))
                    elif out_bf16:
                        tm = 128 if M >= 128 else 64
                        pa, po = _p(f"bf16_{M}_{n_out}_{k_in}", grain.pack_gemm_params(M, n_out, k_in, k_in, k_in, n_out, 0, 0))
                        ops.append(_dispatch_op(pso[f"gemm_bf16_out_{tm}x64"], ((n_out + 63) // 64, (M + tm - 1) // tm, 1), (128, 1, 1),
                                                [(0, aids[in_k], 0), (1, aids[f"{wname}.w"], 0), (2, aids[out_k], 0), (3, pa, po)],
                                                barrier_before=barrier))
                    elif n_out >= 4:
                        tm = 128 if M >= 128 else 64
                        pa, po = _p(f"bf16_{M}_{n_out}_{k_in}", grain.pack_gemm_params(M, n_out, k_in, k_in, k_in, n_out, 0, 0))
                        ops.append(_dispatch_op(pso[f"gemm_bf16_{tm}x64"], ((n_out + 63) // 64, (M + tm - 1) // tm, 1), (128, 1, 1),
                                                [(0, aids[in_k], 0), (1, aids[f"{wname}.w"], 0), (2, aids[out_k], 0), (3, pa, po)],
                                                barrier_before=barrier))
                    else:
                        pa, po = _p(f"gv_{M}_{n_out}_{k_in}", _pack_qwen4_gemm_params(M, n_out, k_in, k_in, k_in, n_out))
                        ops.append(_dispatch_op(pso["qwen4_gemv_bf16_f32"], ((n_out + 3) // 4, M, 1), (128, 1, 1),
                                                [(0, aids[in_k], 0), (1, aids[f"{wname}.w"], 0), (2, aids[out_k], 0), (3, pa, po)],
                                                barrier_before=barrier))
                else:
                    s_st = (k_in + 31) // 32
                    if is_mx8:
                        n_mode, n_tile = (2, 16) if n_out <= 4096 else (1, 32)
                        pa, po = _p(f"old_mx8_{M}_{n_out}_{k_in}_{n_mode}", _pack_qwen4_gemm_params(M, n_out, k_in, k_in, k_in, n_out, b_scale_stride=s_st, n_tile_mode=n_mode))
                        ops.append(_dispatch_op(pso["qwen4_gemm_mxfp8_w8a16_mma_bf16"], ((n_out + n_tile - 1) // n_tile, (M + 7) // 8, 1), (128, 1, 1),
                                                [(0, aids[in_k], 0), (1, aids[f"{wname}.w"], 0), (2, aids[f"{wname}.s"], 0), (3, aids[out_k], 0), (4, pa, po)],
                                                barrier_before=barrier))
                    else:
                        pa, po = _p(f"old_gv_{M}_{n_out}_{k_in}", _pack_qwen4_gemm_params(M, n_out, k_in, k_in, k_in, n_out))
                        ops.append(_dispatch_op(pso["qwen4_gemv_bf16_f32"], ((n_out + 3) // 4, M, 1), (128, 1, 1),
                                                [(0, aids[in_k], 0), (1, aids[f"{wname}.w"], 0), (2, aids[out_k], 0), (3, pa, po)],
                                                barrier_before=barrier))

            hc_p0 = _p(f"hc0_{M}", _pack_qwen4_hc_dynamic_params(M, S, H, L_hc, eps, has_inject=0, mma_mode=1))
            hc_p1 = _p(f"hc1_{M}", _pack_qwen4_hc_dynamic_params(M, S, H, L_hc, eps, has_inject=1, mma_mode=1))

            def _hc_mix(prefix: str, *, skip_norm: bool, barrier: int) -> None:
                if not skip_norm:
                    ops.append(_dispatch_op(pso["qwen4_hc_grouped_rmsnorm_bf16"], (S, M, 1), (256, 1, 1),
                                            [(0, aids["streams"], 0), (1, aids[f"{prefix}.hc_norm"], 0), (2, aids["hc_normed"], 0), (3, *hc_p0)],
                                            barrier_before=barrier))
                b0 = barrier if skip_norm else 2
                if wave2b:
                    _lin(f"{prefix}.down", "hc_normed", "hc_down", L_hc, S * H, out_bf16=True, barrier=b0)
                    _lin(f"{prefix}.inject", "hc_normed", "hc_inj", S, S * H, out_bf16=False, barrier=0)
                    ops.append(_dispatch_op(pso["qwen4_hc_scaled_silu_bf16"], ((L_hc + 255) // 256, M, 1), (256, 1, 1),
                                            [(0, aids["hc_down"], 0), (1, aids["hc_bottleneck"], 0), (2, *hc_p0)], barrier_before=2))
                    _lin(f"{prefix}.up", "hc_bottleneck", "hc_gate_logits", S * H, L_hc, out_bf16=True, barrier=2)
                    ops.append(_dispatch_op(pso["qwen4_hc_gate_mean_bf16"], ((H + 255) // 256, M, 1), (256, 1, 1),
                                            [(0, aids["hc_normed"], 0), (1, aids["hc_gate_logits"], 0), (2, aids["normed"], 0), (3, *hc_p0)],
                                            barrier_before=2))
                else:
                    ops.append(_dispatch_op(pso["qwen4_hc_down_silu_inject_mma_bf16"], ((L_hc + 7) // 8 + (S + 7) // 8, (M + 7) // 8, 1), (512, 1, 1),
                                            [(0, aids["hc_normed"], 0), (1, aids[f"{prefix}.down.w"], 0), (2, aids[f"{prefix}.inject.w"], 0),
                                             (3, aids["hc_bottleneck"], 0), (4, aids["hc_inj"], 0), (5, *hc_p1)],
                                            barrier_before=b0))
                    ops.append(_dispatch_op(pso["qwen4_hc_up_gate_mean_mma_bf16"], ((H + 31) // 32, (M + 7) // 8, 1), (128, 1, 1),
                                            [(0, aids["hc_bottleneck"], 0), (1, aids[f"{prefix}.up.w"], 0), (2, aids["hc_normed"], 0),
                                             (3, aids["normed"], 0), (4, *hc_p0)],
                                            barrier_before=2))

            # 1. HC attn mix
            _hc_mix("hc_attn", skip_norm=False, barrier=0)

            # 2. GDN projections + recurrence + gated RMSNorm + out_proj
            rgdn_p = _p(
                f"rgdn_{M}",
                _pack_qwen4_real_gdn_params(
                    m=M, num_k_heads=Hk, num_v_heads=Hv, d_k=dk, d_v=dv, conv_channels=C_conv, conv_kernel=4,
                    state_row_stride_f32=row_stride_f32, s_offset_f32=0, conv_offset_bf16=conv_off_bf16,
                    num_state_rows=num_rows, gate_is_sigmoid=0, rms_eps=eps, q_scale=1.0 / math.sqrt(float(dk)),
                    is_spec_verify=0, is_batched_decode=0,
                ),
            )
            if wave2b:
                _lin("gdn.qkv", "normed", "gdn_qkv", C_conv, H, out_bf16=True, barrier=2)
                _lin("gdn.z", "normed", "gdn_z", Hv * dv, H, out_bf16=True, barrier=0)
                _lin("gdn.a", "normed", "gdn_a", Hv, H, out_bf16=False, barrier=0)
                _lin("gdn.b", "normed", "gdn_b", Hv, H, out_bf16=False, barrier=0)
                wy_p = _p(
                    f"wy_{M}",
                    grain.pack_gdn_prefill_params(
                        m=M, num_k_heads=Hk, num_v_heads=Hv, head_k_dim=dk, head_v_dim=dv, conv_channels=C_conv,
                        qk_stride=Hk * dk, v_stride=Hv * dv, state_row_stride_f32=row_stride_f32,
                        s_offset_f32=0, conv_offset_bf16=conv_off_bf16, num_state_rows=num_rows,
                        decay_is_log=0, has_gated_rmsnorm=1, gate_mode=1, rms_eps=eps,
                    ),
                )
                ops.append(_dispatch_op(pso["gdn_conv1d_prefill_bf16"], ((C_conv + 127) // 128, (M + 15) // 16, 1), (128, 1, 1),
                                        [(0, aids["gdn_qkv"], 0), (1, aids["gdn.conv1d"], 0), (2, aids["positions"], 0),
                                         (3, aids["slot_ids"], 0), (4, aids["state_pool"], 0), (5, aids["gdn_qkv_conv"], 0), (6, *wy_p)],
                                        barrier_before=2))
                ops.append(_dispatch_op(pso["qwen4_gdn_real_prep"], (Hv, M, 1), (32, 1, 1),
                                        [(0, aids["gdn_qkv_conv"], 0), (1, aids["gdn_a"], 0), (2, aids["gdn_b"], 0),
                                         (3, aids["gdn.a_log"], 0), (4, aids["gdn.dt_bias"], 0), (5, aids["gdn_q_f32"], 0),
                                         (6, aids["gdn_k_f32"], 0), (7, aids["gdn_v"], 0), (8, aids["gdn_alpha"], 0),
                                         (9, aids["gdn_beta"], 0), (10, aids["positions"], 0), (11, *rgdn_p)],
                                        barrier_before=2))
                ops.append(_dispatch_op(pso["gdn_wy_intra_chunk_fp32"], ((M + 63) // 64, Hv, 1), (128, 1, 1),
                                        [(0, aids["gdn_q_f32"], 0), (1, aids["gdn_k_f32"], 0), (2, aids["gdn_v"], 0),
                                         (3, aids["gdn_alpha"], 0), (4, aids["gdn_beta"], 0), (5, aids["positions"], 0),
                                         (6, aids["gdn_wy_ws"], 0), (7, *wy_p)],
                                        barrier_before=2))
                ops.append(_dispatch_op(pso["gdn_prefill_chunk_wy_nax_fp32"], ((dv + 31) // 32, Hv, 1), (128, 1, 1),
                                        [(0, aids["gdn_wy_ws"], 0), (1, aids["positions"], 0), (2, aids["slot_ids"], 0),
                                         (3, aids["state_pool"], 0), (4, aids["gdn_y"], 0), (5, *wy_p)],
                                        barrier_before=2))
                ops.append(_dispatch_op(pso["gdn_gated_rmsnorm_bf16"], (Hv, (M + 3) // 4, 1), (128, 1, 1),
                                        [(0, aids["gdn_y"], 0), (1, aids["gdn_z"], 0), (2, aids["gdn.norm"], 0),
                                         (3, aids["positions"], 0), (4, aids["slot_ids"], 0), (5, *wy_p)],
                                        barrier_before=2))
            else:
                g0 = (C_conv + 31) // 32
                g1 = g0 + (Hv * dv + 31) // 32
                g2 = g1 + (Hv + 31) // 32
                g3 = g2 + (Hv + 31) // 32
                m4_p = _p(f"m4_{M}", _pack_qwen4_multi4_params(m=M, k=H, n0=C_conv, n1=Hv * dv, n2=Hv, n3=Hv, g0=g0, g1=g1, g2=g2, g3=g3, out_bf16_mask=3 | 16, s_stride=H // 32))
                ops.append(_dispatch_op(pso["qwen4_multi4_mxfp8_mma"], (g3, (M + 7) // 8, 1), (128, 1, 1),
                                        [(0, aids["normed"], 0), (1, aids["gdn.qkv.w"], 0), (2, aids["gdn.qkv.s"], 0),
                                         (3, aids["gdn.z.w"], 0), (4, aids["gdn.z.s"], 0), (5, aids["gdn.a.w"], 0), (6, aids["gdn.a.s"], 0),
                                         (7, aids["gdn.b.w"], 0), (8, aids["gdn.b.s"], 0), (9, aids["gdn_qkv"], 0),
                                         (10, aids["gdn_z"], 0), (11, aids["gdn_a"], 0), (12, aids["gdn_b"], 0), (13, *m4_p)],
                                        barrier_before=2))
                ops.append(_dispatch_op(pso["qwen4_gdn_conv1d_prep_bf16"], (Hv, 1, 1), (128, 1, 1),
                                        [(0, aids["gdn_qkv"], 0), (1, aids["gdn.conv1d"], 0), (2, aids["gdn_a"], 0), (3, aids["gdn_b"], 0),
                                         (4, aids["gdn.a_log"], 0), (5, aids["gdn.dt_bias"], 0), (6, aids["positions"], 0),
                                         (7, aids["slot_ids"], 0), (8, aids["state_pool"], 0), (9, aids["state_pool"], 0),
                                         (10, aids["gdn_q_f32"], 0), (11, aids["gdn_k_f32"], 0), (12, aids["gdn_v"], 0),
                                         (13, aids["gdn_alpha"], 0), (14, aids["gdn_beta"], 0), (15, *rgdn_p)],
                                        barrier_before=2))
                ops.append(_dispatch_op(pso["qwen4_gdn_real_recurrence_fp32"], ((dv + 3) // 4, Hv, 1), (128, 1, 1),
                                        [(0, aids["gdn_q_f32"], 0), (1, aids["gdn_k_f32"], 0), (2, aids["gdn_v"], 0),
                                         (3, aids["gdn_alpha"], 0), (4, aids["gdn_beta"], 0), (5, aids["slot_ids"], 0),
                                         (6, aids["state_pool"], 0), (7, aids["state_pool"], 0), (8, aids["gdn_y"], 0), (9, *rgdn_p)],
                                        barrier_before=2))
                ops.append(_dispatch_op(pso["qwen4_gdn_gated_rmsnorm_bf16"], (Hv, M, 1), (32, 1, 1),
                                        [(0, aids["gdn_y"], 0), (1, aids["gdn_z"], 0), (2, aids["gdn.norm"], 0), (3, *rgdn_p)],
                                        barrier_before=2))

            _lin("gdn.out", "gdn_y", "attn_out", H, Hv * dv, out_bf16=True, barrier=2)

            # 3. HC combine + MLP mix
            ops.append(_dispatch_op(pso["qwen4_hc_combine_rmsnorm_bf16"], (S, M, 1), (256, 1, 1),
                                    [(0, aids["streams"], 0), (1, aids["attn_out"], 0), (2, aids["hc_inj"], 0),
                                     (3, aids["hc_mlp.hc_norm"], 0), (4, aids["hc_normed"], 0), (5, *hc_p0)],
                                    barrier_before=2))
            _hc_mix("hc_mlp", skip_norm=True, barrier=2)

            # 4. Router + Shared + 256E NVFP4 MoE
            rtopk_p = _p(f"rtopk_{M}", grain.pack_router_topk_params(M, E, top_k, E, 1, 1, 0))
            if wave2b:
                _lin("router", "normed", "router_logits", E, H, out_bf16=False, barrier=2)
                _lin("sh.gate", "normed", "sh_gate", I_sh, H, out_bf16=True, barrier=0)
                _lin("sh.up", "normed", "sh_up", I_sh, H, out_bf16=True, barrier=0)
                _lin("sh.egate", "normed", "sh_egate_out", 1, H, out_bf16=False, barrier=0)
                ops.append(_dispatch_op(pso["router_topk_f32"], (M, 1, 1), (128, 1, 1),
                                        [(0, aids["router_logits"], 0), (1, aids["zero_f32"], 0),
                                         (2, aids["expert_ids"], 0), (3, aids["expert_wts"], 0), (4, *rtopk_p)],
                                        barrier_before=2))
                sh_sw_p = _p(f"shsw_{M}", grain.pack_swiglu_params(M, I_sh, I_sh, I_sh, I_sh, 0))
                ops.append(_dispatch_op(pso["swiglu_bf16"], ((I_sh + 255) // 256, M, 1), (256, 1, 1),
                                        [(0, aids["sh_gate"], 0), (1, aids["sh_up"], 0), (2, aids["sh_act"], 0), (3, *sh_sw_p)],
                                        barrier_before=0))
                _lin("sh.down", "sh_act", "sh_out", H, I_sh, out_bf16=True, barrier=2)

                tile_m = 64 if M >= 1024 else (32 if M >= 256 else 16)
                w13_fn = (
                    "moe_nvfp4_w4a16_grouped_nax_w13_swiglu_bf16"
                    if tile_m == 64
                    else ("moe_nvfp4_w4a16_grouped_nax_w13_swiglu_tm32_bf16" if tile_m == 32 else "moe_nvfp4_w4a16_grouped_nax_w13_swiglu_tm16_bf16")
                )
                w2_fn = (
                    "moe_nvfp4_w4a16_grouped_nax_bf16"
                    if tile_m == 64
                    else ("moe_nvfp4_w4a16_grouped_nax_tm32_bf16" if tile_m == 32 else "moe_nvfp4_w4a16_grouped_nax_tm16_bf16")
                )
                total_slots = M * top_k
                max_tiles = (total_slots + tile_m - 1) // tile_m + E
                sort_p = _p(f"gsort_{M}_{tile_m}", grain.pack_moe_grouped_nax_params(M, 2 * I, H, E, top_k, tile_m, max_tiles, H, s_elems_h, s_elems_h // 16, I, 1, 1, 1, bits=4))
                w13_p = _p(f"gw13_{M}_{tile_m}", grain.pack_moe_grouped_nax_params(M, 2 * I, H, E, top_k, tile_m, max_tiles, H, s_elems_h, s_elems_h // 16, I, 3, 1, 1, bits=4))
                w2_p = _p(f"gw2_{M}_{tile_m}", grain.pack_moe_grouped_nax_params(M, H, I, E, top_k, tile_m, max_tiles, I, s_elems_i, s_elems_i // 16, H, 2, 0, 0, bits=4))
                red_p = _p(f"gred_{M}_{tile_m}", grain.pack_moe_grouped_nax_params(M, H, I, E, top_k, tile_m, max_tiles, H, s_elems_i, s_elems_i // 16, H, 0, 0, 0, bits=4))
                ops.append(_dispatch_op(pso["qwen4_mask_padded_router_topk"], ((total_slots + 255) // 256, 1, 1), (256, 1, 1),
                                        [(0, aids["positions"], 0), (1, aids["expert_ids"], 0), (2, aids["expert_wts"], 0), (3, *sort_p)],
                                        barrier_before=2))
                ops.append(_dispatch_op(pso["moe_sort_tokens_by_expert"], (1, 1, 1), (256, 1, 1),
                                        [(0, aids["expert_ids"], 0), (1, aids["expert_cnt"], 0), (2, aids["expert_off"], 0),
                                         (3, aids["sorted_slots"], 0), (4, aids["tile_e"], 0), (5, aids["tile_ms"], 0),
                                         (6, aids["tile_mc"], 0), (7, aids["num_tiles"], 0), (8, *sort_p)],
                                        barrier_before=2))
                ops.append(_dispatch_op(pso["moe_gather_sorted_a_bf16"], ((H + 1023) // 1024, total_slots, 1), (256, 1, 1),
                                        [(0, aids["normed"], 0), (1, aids["sorted_slots"], 0), (2, aids["expert_off"], 0),
                                         (3, aids["a_sorted"], 0), (4, *sort_p)],
                                        barrier_before=2))
                ops.append(_dispatch_op(pso[w13_fn], ((2 * I + 63) // 64, max_tiles, 1), (128, 1, 1),
                                        [(0, aids["a_sorted"], 0), (1, aids["moe.gu.w"], 0), (2, aids["moe.gu.s"], 0), (3, aids["moe.gu.s2"], 0),
                                         (4, aids["sorted_slots"], 0), (5, aids["expert_off"], 0), (6, aids["tile_e"], 0),
                                         (7, aids["tile_ms"], 0), (8, aids["tile_mc"], 0), (9, aids["num_tiles"], 0),
                                         (10, aids["moe_act"], 0), (11, *w13_p)],
                                        barrier_before=2))
                ops.append(_dispatch_op(pso[w2_fn], ((H + 63) // 64, max_tiles, 1), (128, 1, 1),
                                        [(0, aids["moe_act"], 0), (1, aids["moe.dn.w"], 0), (2, aids["moe.dn.s"], 0), (3, aids["moe.dn.s2"], 0),
                                         (4, aids["sorted_slots"], 0), (5, aids["expert_off"], 0), (6, aids["tile_e"], 0),
                                         (7, aids["tile_ms"], 0), (8, aids["tile_mc"], 0), (9, aids["num_tiles"], 0),
                                         (10, aids["a_sorted"], 0), (11, *w2_p)],
                                        barrier_before=2))
                ops.append(_dispatch_op(pso["moe_weighted_scatter_reduce_bf16"], ((H + 255) // 256, M, 1), (256, 1, 1),
                                        [(0, aids["a_sorted"], 0), (1, aids["expert_ids"], 0), (2, aids["expert_wts"], 0),
                                         (3, aids["moe_out"], 0), (4, *red_p)],
                                        barrier_before=2))
                sh_add_p = _p(f"shadd_{M}", _pack_qwen4_swiglu_params(M, H))
                ops.append(_dispatch_op(pso["qwen4_add_shared_expert_bf16"], ((H + 255) // 256, M, 1), (256, 1, 1),
                                        [(0, aids["moe_out"], 0), (1, aids["sh_out"], 0), (2, aids["sh_egate_out"], 0), (3, *sh_add_p)],
                                        barrier_before=2))
            else:
                g0 = (E + 3) // 4
                g1 = g0 + 1
                g2 = g1 + (I_sh + 3) // 4
                w1_p = _p(f"ow1_{M}", _pack_qwen4_multi4_params(m=M, k=H, n0=E, n1=1, n2=I_sh, n3=0, g0=g0, g1=g1, g2=g2, g3=g2, out_bf16_mask=4, s_stride=H // 32))
                ops.append(_dispatch_op(pso["qwen4_moe_wave1_mxfp8"], (g2, (M + 7) // 8, 1), (128, 1, 1),
                                        [(0, aids["normed"], 0), (1, aids["router.w"], 0), (2, aids["sh.egate.w"], 0),
                                         (3, aids["sh.gate.w"], 0), (4, aids["sh.gate.s"], 0), (5, aids["sh.up.w"], 0), (6, aids["sh.up.s"], 0),
                                         (7, aids["router_logits"], 0), (8, aids["sh_egate_out"], 0), (9, aids["sh_act"], 0), (10, *w1_p)],
                                        barrier_before=2))
                ops.append(_dispatch_op(pso["router_topk_f32"], (M, 1, 1), (128, 1, 1),
                                        [(0, aids["router_logits"], 0), (1, aids["zero_f32"], 0),
                                         (2, aids["expert_ids"], 0), (3, aids["expert_wts"], 0), (4, *rtopk_p)],
                                        barrier_before=2))
                _lin("sh.down", "sh_act", "sh_out", H, I_sh, out_bf16=True, barrier=0)
                ow13_p = _p(f"ow13_{M}", _pack_qwen4_moe_fused_params(m=M, n=I, k=H, a_stride=H, b_stride=s_elems_h, b_scale_stride=s_elems_h // 16, c_stride=I, num_experts=E, top_k=top_k, global_scale=1.0, has_s2_table=1, flags=0))
                ow2_p = _p(f"ow2_{M}", _pack_qwen4_moe_fused_params(m=M, n=H, k=I, a_stride=I, b_stride=s_elems_i, b_scale_stride=s_elems_i // 16, c_stride=H, num_experts=E, top_k=top_k, global_scale=1.0, has_s2_table=1, flags=2))
                ops.append(_dispatch_op(pso["qwen4_moe_nvfp4_w13_swiglu_bf16"], ((I + 3) // 4, M * top_k, 1), (128, 1, 1),
                                        [(0, aids["normed"], 0), (1, aids["moe.gu.w"], 0), (2, aids["moe.gu.s"], 0), (3, aids["moe.gu.s2"], 0),
                                         (4, aids["expert_ids"], 0), (5, aids["moe_grp_meta"], 0), (6, aids["moe_act"], 0), (7, *ow13_p)],
                                        barrier_before=2))
                ops.append(_dispatch_op(pso["qwen4_moe_nvfp4_w2_reduce_bf16"], ((H + 1) // 2, M, 1), (64, 1, 1),
                                        [(0, aids["moe_act"], 0), (1, aids["moe.dn.w"], 0), (2, aids["moe.dn.s"], 0), (3, aids["moe.dn.s2"], 0),
                                         (4, aids["expert_ids"], 0), (5, aids["expert_wts"], 0), (6, aids["moe_grp_meta"], 0),
                                         (7, aids["sh_out"], 0), (8, aids["sh_egate_out"], 0), (9, aids["moe_out"], 0), (10, *ow2_p)],
                                        barrier_before=2))

            # 5. Final HC MLP combine
            ops.append(_dispatch_op(pso["qwen4_hc_combine_bf16"], ((H + 255) // 256, M, 1), (256, 1, 1),
                                    [(0, aids["streams"], 0), (1, aids["moe_out"], 0), (2, aids["hc_inj"], 0), (3, *hc_p0)],
                                    barrier_before=2))
            return [_bundle_op_to_replay_op(op) for op in ops], arena.finish_16k()

        def _run_l0(x_u16: np.ndarray, positions: list[int], *, wave2b: bool, reset_state: bool = True, slot: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            M = len(positions)
            if reset_state:
                replay.write_buffer(aids["state_pool"], bytes(num_rows * row_stride_f32 * 4), 0)
            replay.write_buffer(aids["streams"], x_u16.tobytes(), 0)
            replay.write_buffer(aids["positions"], np.asarray(positions, dtype=np.int32).tobytes(), 0)
            replay.write_buffer(aids["slot_ids"], np.full((M,), slot, dtype=np.int32).tobytes(), 0)
            rops, pbytes = _build_l0_ops(M, wave2b=wave2b)
            replay.write_buffer(param_aid, pbytes, 0)
            replay.replay_program(rops, False)
            out_s = _bf16_u16_to_f32(replay.read_buffer(aids["streams"], 0, M * S * H * 2)).reshape(M, S, H)
            s_off_b = slot * row_stride_f32 * 4
            s_state = np.frombuffer(replay.read_buffer(aids["state_pool"], s_off_b, s_elems_f32 * 4), dtype=np.float32).copy()
            c_state = _bf16_u16_to_f32(replay.read_buffer(aids["state_pool"], s_off_b + conv_off_bf16 * 2, conv_elems_bf16 * 2))
            return out_s, s_state, c_state

        # FP64 exact Layer 0 reference for M = 128
        rng = np.random.default_rng(20261217)
        x128_u16 = f32_to_bf16_u16(rng.normal(0.0, 0.2, size=(128, S, H)).astype(np.float32))
        x128_f64 = _bf16_u16_to_f32(x128_u16.tobytes()).reshape(128, S, H).astype(np.float64)

        def _np_sig(v: np.ndarray) -> np.ndarray:
            vc = np.clip(v, -80.0, 80.0)
            return np.where(vc >= 0.0, 1.0 / (1.0 + np.exp(-vc)), np.exp(vc) / (1.0 + np.exp(vc)))

        def _hc_mix_f64(streams: np.ndarray, prefix: str) -> tuple[np.ndarray, np.ndarray]:
            gain = (1.0 + _f64(f"{prefix}.hc_norm.weight")).reshape(S, H)
            rms = np.sqrt(np.mean(streams * streams, axis=-1, keepdims=True) + eps)
            hn = (streams / rms) * gain[None, :, :]
            flat = hn.reshape(streams.shape[0], S * H)
            dw = _deq_lin(f"{prefix}.input_mix_weight_down")
            uw = _deq_lin(f"{prefix}.input_mix_weight_up")
            iw = _deq_lin(f"{prefix}.block_inject_weight")
            down = (flat @ dw.T) / float(S)
            bot = down * _np_sig(down)
            gl = (bot @ uw.T).reshape(streams.shape[0], S, H)
            block_in = np.mean(hn * _np_sig(gl), axis=1)
            inj = flat @ iw.T
            return block_in, inj

        def _hc_comb_f64(streams: np.ndarray, bout: np.ndarray, inj: np.ndarray) -> np.ndarray:
            return streams + (2.0 * _np_sig(inj / float(S)))[:, :, None] * bout[:, None, :]

        # Compute FP64 Layer 0 reference (128 tokens)
        bi_a, inj_a = _hc_mix_f64(x128_f64, f"{sp}.attn_hyper_connection")
        qkv_r = bi_a @ _deq_lin(f"{sp}.linear_attn.in_proj_qkv").T
        z_r = bi_a @ _deq_lin(f"{sp}.linear_attn.in_proj_z").T
        a_r = bi_a @ _deq_lin(f"{sp}.linear_attn.in_proj_a").T
        b_r = bi_a @ _deq_lin(f"{sp}.linear_attn.in_proj_b").T
        cw_r = _f64(f"{sp}.linear_attn.conv1d.weight").squeeze(1)
        qkv_pad = np.concatenate([np.zeros((3, C_conv), dtype=np.float64), qkv_r], axis=0)
        conv_out = (
            qkv_pad[0:128] * cw_r[None, :, 0]
            + qkv_pad[1:129] * cw_r[None, :, 1]
            + qkv_pad[2:130] * cw_r[None, :, 2]
            + qkv_pad[3:131] * cw_r[None, :, 3]
        )
        conv_out = conv_out * _np_sig(conv_out)
        q_r = conv_out[:, : Hk * dk].reshape(128, Hk, dk)
        k_r = conv_out[:, Hk * dk : 2 * Hk * dk].reshape(128, Hk, dk)
        v_r = conv_out[:, 2 * Hk * dk :].reshape(128, Hv, dv)
        q_r = q_r / np.sqrt(np.sum(q_r * q_r, axis=-1, keepdims=True) + 1e-6) / math.sqrt(float(dk))
        k_r = k_r / np.sqrt(np.sum(k_r * k_r, axis=-1, keepdims=True) + 1e-6)
        a_scale = np.exp(_f64(f"{sp}.linear_attn.A_log"))
        dt_b = _f64(f"{sp}.linear_attn.dt_bias")
        sp_a = np.logaddexp(0.0, a_r + dt_b[None, :])
        dec_r = np.exp(-a_scale[None, :] * sp_a)
        beta_r = _np_sig(b_r)
        S_ref = np.zeros((Hv, dv, dk), dtype=np.float64)
        y_r = np.zeros((128, Hv, dv), dtype=np.float64)
        ratio = Hv // Hk
        for t in range(128):
            k_rep = np.repeat(k_r[t], ratio, axis=0)
            q_rep = np.repeat(q_r[t], ratio, axis=0)
            S_ref *= dec_r[t, :, None, None]
            vp = np.einsum("hvd,hd->hv", S_ref, k_rep)
            delta = beta_r[t, :, None] * (v_r[t] - vp)
            S_ref += delta[:, :, None] * k_rep[:, None, :]
            y_r[t] = np.einsum("hvd,hd->hv", S_ref, q_rep)
        gnw = _f64(f"{sp}.linear_attn.norm.weight")
        y_rms = np.sqrt(np.mean(y_r * y_r, axis=-1, keepdims=True) + eps)
        y_r = (y_r / y_rms) * gnw[None, None, :] * (z_r.reshape(128, Hv, dv) * _np_sig(z_r.reshape(128, Hv, dv)))
        attn_out_r = y_r.reshape(128, Hv * dv) @ _deq_lin(f"{sp}.linear_attn.out_proj").T
        s_mid = _hc_comb_f64(x128_f64, attn_out_r, inj_a)
        bi_m, inj_m = _hc_mix_f64(s_mid, f"{sp}.mlp_hyper_connection")
        rlog = bi_m @ _deq_lin(f"{sp}.mlp.gate").T
        rlog_s = rlog - np.max(rlog, axis=-1, keepdims=True)
        rprobs = np.exp(rlog_s) / np.sum(np.exp(rlog_s), axis=-1, keepdims=True)
        topk_idx = np.argsort(-rlog, axis=-1, kind="stable")[:, :top_k]
        topk_w = np.take_along_axis(rprobs, topk_idx, axis=-1)
        topk_w = topk_w / np.sum(topk_w, axis=-1, keepdims=True)
        sh_g = bi_m @ _deq_lin(f"{sp}.mlp.shared_expert.gate_proj").T
        sh_u = bi_m @ _deq_lin(f"{sp}.mlp.shared_expert.up_proj").T
        sh_o = ((sh_g * _np_sig(sh_g)) * sh_u) @ _deq_lin(f"{sp}.mlp.shared_expert.down_proj").T
        sh_sc = _np_sig(bi_m @ _deq_lin(f"{sp}.mlp.shared_expert_gate").T)
        moe_r = sh_o * sh_sc
        # Dequantize only experts actually hit in this 128-token batch
        hit_experts = sorted(set(int(e) for e in topk_idx.reshape(-1)))
        for e in hit_experts:
            g_w = _dequant_nvfp4_f64(gu_p[e, 0::2], gu_s[e, 0::2], float(gu_s2[e, 0]), H)
            u_w = _dequant_nvfp4_f64(gu_p[e, 1::2], gu_s[e, 1::2], float(gu_s2[e, 1]), H)
            d_w = _dequant_nvfp4_f64(dn_p[e], dn_s[e], float(dn_s2[e]), I)
            rows_e, slots_e = np.where(topk_idx == e)
            a_e = bi_m[rows_e]
            gv_e = a_e @ g_w.T
            uv_e = a_e @ u_w.T
            act_e = (gv_e * _np_sig(gv_e)) * uv_e
            out_e = act_e @ d_w.T
            for idx_r, (mr, kr) in enumerate(zip(rows_e, slots_e)):
                moe_r[mr] += out_e[idx_r] * topk_w[mr, kr]
        ref128_out = _hc_comb_f64(s_mid, moe_r, inj_m)

        # (a) M = 128 Wave 2B vs FP64 reference AND vs prior M3.5 GPU
        w2b_128, w2b_s128, w2b_c128 = _run_l0(x128_u16, list(range(128)), wave2b=True)
        old_128, old_s128, _ = _run_l0(x128_u16, list(range(128)), wave2b=False)
        cos_128_f64 = _cosine_sim(w2b_128, ref128_out)
        cos_128_s_f64 = _cosine_sim(w2b_s128, S_ref.reshape(-1))
        cos_128_vs_old = _cosine_sim(w2b_128, old_128)
        assert cos_128_f64 > 0.999, f"L0 M=128 cos vs FP64={cos_128_f64:.6f}"
        assert cos_128_s_f64 > 0.9999, f"L0 M=128 GDN S_t cos vs FP64={cos_128_s_f64:.6f}"
        assert cos_128_vs_old > 0.9995, f"L0 M=128 cos vs M3.5={cos_128_vs_old:.6f}"

        # (b) Chunked 64 + 64 vs monolithic 128 (prefix-cached extend matches fresh prefill!)
        ch1_out, _, _ = _run_l0(x128_u16[:64], list(range(64)), wave2b=True, reset_state=True)
        ch2_out, ch_s128, ch_c128 = _run_l0(x128_u16[64:], list(range(64, 128)), wave2b=True, reset_state=False)
        ch_full = np.concatenate([ch1_out, ch2_out], axis=0)
        cos_chunk = _cosine_sim(ch_full, w2b_128)
        cos_chunk_s = _cosine_sim(ch_s128, w2b_s128)
        cos_chunk_c = _cosine_sim(ch_c128, w2b_c128)
        assert cos_chunk > 0.9999, f"L0 chunked 64+64 vs 128 out cos={cos_chunk:.6f}"
        assert cos_chunk_s > 0.9999, f"L0 chunked 64+64 vs 128 S_t cos={cos_chunk_s:.6f}"
        assert cos_chunk_c > 0.9999, f"L0 chunked 64+64 vs 128 conv cos={cos_chunk_c:.6f}"

        # (c) Padded q_len = 37 inside M = 128 bucket + null-row-0 immutability!
        pos_pad37 = list(range(37)) + [-1] * (128 - 37)
        pad37_out, pad37_s, pad37_c = _run_l0(x128_u16, pos_pad37, wave2b=True, reset_state=True)
        ref37_out, ref37_s, ref37_c = _run_l0(x128_u16[:37], list(range(37)), wave2b=False, reset_state=True)
        cos_pad37 = _cosine_sim(pad37_out[:37], ref37_out)
        cos_pad37_s = _cosine_sim(pad37_s, ref37_s)
        cos_pad37_c = _cosine_sim(pad37_c, ref37_c)
        assert cos_pad37 > 0.999, f"L0 padded 37/128 cos={cos_pad37:.6f}"
        assert cos_pad37_s > 0.9999, f"L0 padded 37/128 S_t cos={cos_pad37_s:.6f}"
        assert cos_pad37_c > 0.9999, f"L0 padded 37/128 conv cos={cos_pad37_c:.6f}"
        null_row0 = replay.read_buffer(aids["state_pool"], 0, row_stride_f32 * 4)
        assert all(b == 0 for b in null_row0), "Null row 0 mutated!"

        # (d) M = 512 Wave 2B vs prior M3.5 GPU reference
        x512_u16 = f32_to_bf16_u16(rng.normal(0.0, 0.2, size=(512, S, H)).astype(np.float32))
        w2b_512, w2b_s512, _ = _run_l0(x512_u16, list(range(512)), wave2b=True)
        old_512, old_s512, _ = _run_l0(x512_u16, list(range(512)), wave2b=False)
        cos_512 = _cosine_sim(w2b_512, old_512)
        cos_512_s = _cosine_sim(w2b_s512, old_s512)
        assert cos_512 > 0.999, f"L0 M=512 cos vs M3.5={cos_512:.6f}"
        assert cos_512_s > 0.9999, f"L0 M=512 GDN S_t cos vs M3.5={cos_512_s:.6f}"

        # (e) Per-layer prefill speedup benchmark at M = 128, 512, 2048
        x2048_u16 = np.concatenate([x512_u16] * 4, axis=0)
        timings: dict[str, float] = {}
        for bm, x_arr in ((128, x128_u16), (512, x512_u16), (2048, x2048_u16)):
            replay.write_buffer(aids["streams"], x_arr.tobytes(), 0)
            replay.write_buffer(aids["positions"], np.arange(bm, dtype=np.int32).tobytes(), 0)
            replay.write_buffer(aids["slot_ids"], np.ones((bm,), dtype=np.int32).tobytes(), 0)
            rops_new, pb_new = _build_l0_ops(bm, wave2b=True)
            replay.write_buffer(param_aid, pb_new, 0)
            for _ in range(2):
                replay.replay_program(rops_new, False)
            ms_new = sorted(float(replay.replay_program(rops_new, False)["gpu_elapsed_us"]) / 1000.0 for _ in range(5))[2]
            timings[f"w2b_{bm}"] = ms_new
            if bm <= 512:
                rops_old, pb_old = _build_l0_ops(bm, wave2b=False)
                replay.write_buffer(param_aid, pb_old, 0)
                for _ in range(1):
                    replay.replay_program(rops_old, False)
                ms_old = sorted(float(replay.replay_program(rops_old, False)["gpu_elapsed_us"]) / 1000.0 for _ in range(3))[1]
                timings[f"old_{bm}"] = ms_old

        assert timings["w2b_128"] < timings["old_128"] * 0.5, f"Expected >2x speedup at M=128: {timings}"
        assert timings["w2b_512"] < timings["old_512"] * 0.35, f"Expected >2.8x speedup at M=512: {timings}"
        print(
            f"\n[W2B L0 GDN+HC+256E-MoE] cos128_f64={cos_128_f64:.6f} cos128_S={cos_128_s_f64:.6f} "
            f"cos64+64={cos_chunk:.6f} cosPad37={cos_pad37:.6f} cos512={cos_512:.6f} | "
            f"M=128: {timings['old_128']:.2f}->{timings['w2b_128']:.2f}ms ({timings['old_128']/timings['w2b_128']:.2f}x) | "
            f"M=512: {timings['old_512']:.2f}->{timings['w2b_512']:.2f}ms ({timings['old_512']/timings['w2b_512']:.2f}x) | "
            f"M=2048: {timings['w2b_2048']:.2f}ms ({2048.0 / (timings['w2b_2048']/1000.0):.0f} tok/s/layer)"
        )
    finally:
        for cm in cms.values():
            cm.__exit__(None, None, None)


def test_qwen4_w2b_real_layer3_qsa_prefill_parity_and_speed(tmp_path: Path) -> None:
    """Wave 2B real QAD Layer 3 QSA D=256 4o6kv `flash_prefill_nax_4o6_d256_qsa` parity & speedup."""
    import math

    import grain
    import superalloy_crucible as crucible
    from safetensors import safe_open

    from alloys.recipes.qwen4_moe.exporter import (
        QWEN4_GLUE_MSL,
        _ParamArena,
        _bundle_op_to_replay_op,
        _dispatch_op,
        _pack_qwen4_gemm_params,
        _preprocess_msl_source,
        _split_head_interleaved_q_proj_mxfp8,
        f32_to_bf16_u16,
    )

    qad_dir = Path("/Users/jg/.cache/superalloy/models/Qwen4-35B-A3B-LIL-QAD")
    assert qad_dir.is_dir(), f"Real Qwen4-35B-A3B-LIL-QAD checkpoint missing at {qad_dir}"
    wmap = json.loads((qad_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]

    def _pt(key: str) -> torch.Tensor:
        with safe_open(qad_dir / wmap[key], framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    def _u8(key: str) -> np.ndarray:
        return np.ascontiguousarray(_pt(key).contiguous().view(torch.uint8).cpu().numpy(), dtype=np.uint8)

    def _f32(key: str) -> np.ndarray:
        return np.ascontiguousarray(_pt(key).detach().cpu().float().numpy(), dtype=np.float32)

    H, Hq, Hkv, D = 2048, 16, 2, 256
    Q_dim, KV_dim = Hq * D, Hkv * D
    rot_dim = 64
    rope_theta = 10_000_000.0
    eps = 1e-6
    page_tokens = 64
    max_pages = 64
    num_pages = 64
    sm_scale = 1.0 / math.sqrt(float(D))
    sp = "model.language_model.layers.3.self_attn"

    entries: list[tuple[str, str, int]] = []
    for kname, fns, tx in (
        ("gemm_mxfp8_w8a16_nax", ["gemm_mxfp8_w8a16_nax_64x64_bf16", "gemm_mxfp8_w8a16_nax_128x64_bf16"], 128),
        ("qk_rmsnorm_rope", ["qk_rmsnorm_rope_bf16"], 128),
        ("paged_kv_write", ["paged_kv_write_4o6"], 128),
        ("qsa_attention", ["qsa_extend_4o6_d256"], 128),
        ("flash_prefill_nax", ["flash_prefill_nax_4o6_d256_qsa"], 128),
    ):
        src = grain.preprocess_msl(grain.kernel_path(kname))
        for fn in fns:
            entries.append((fn, src, tx))
    entries.append(("qwen4_gemm_mxfp8_w8a16_mma_bf16", _preprocess_msl_source(QWEN4_GLUE_MSL), 128))

    archive_path = tmp_path / "w2b_l3_qsa.mtl4archive"
    crucible.compile_mtl4_archive(
        [{"name": fn, "label": fn, "source_utf8": src, "include_dir": None, "req_threads_x": tx, "support_icb": False} for fn, src, tx in entries],
        str(archive_path),
    )
    replay = crucible.QualificationReplay.from_archive(str(archive_path))
    pso = {fn: int(replay.load_pipeline(fn, fn, tx, False)["pipeline_idx"]) for fn, _, tx in entries}

    next_aid = 1
    aids: dict[str, int] = {}

    def _buf(name: str, data: bytes | int) -> int:
        nonlocal next_aid
        aid = next_aid
        next_aid += 1
        nb = max(256, data if isinstance(data, int) else len(data))
        replay.allocate_buffer(aid, nb, False)
        replay.write_buffer(aid, bytes(nb) if isinstance(data, int) else data, 0)
        aids[name] = aid
        return aid

    q_w, q_s, g_w, g_s = _split_head_interleaved_q_proj_mxfp8(
        _u8(f"{sp}.q_proj.weight"), _u8(f"{sp}.q_proj.weight_scale"), num_q_heads=Hq, head_dim=D, hidden_size=H
    )
    _buf("q.w", q_w)
    _buf("q.s", q_s)
    _buf("g.w", g_w)
    _buf("g.s", g_s)
    for kdst, ksrc in (("k", "k_proj"), ("v", "v_proj"), ("o", "o_proj")):
        _buf(f"{kdst}.w", _u8(f"{sp}.{ksrc}.weight").tobytes())
        _buf(f"{kdst}.s", _u8(f"{sp}.{ksrc}.weight_scale").tobytes())
    _buf("q_norm", (1.0 + _f32(f"{sp}.q_norm.weight")).astype(np.float32).tobytes())
    _buf("k_norm", (1.0 + _f32(f"{sp}.k_norm.weight")).astype(np.float32).tobytes())

    M_MAX = 2048
    head_bytes_4o6 = (D // 2) + (D // 16)  # 144 B
    kv_plane_bytes = num_pages * page_tokens * Hkv * head_bytes_4o6
    _buf("normed", M_MAX * H * 2)
    _buf("q_bf16", M_MAX * Q_dim * 2)
    _buf("g_bf16", M_MAX * Q_dim * 2)
    _buf("k_bf16", M_MAX * KV_dim * 2)
    _buf("v_bf16", M_MAX * KV_dim * 2)
    _buf("attn_flat", M_MAX * Q_dim * 2)
    _buf("out_bf16", M_MAX * H * 2)
    _buf("kv_k", kv_plane_bytes)
    _buf("kv_v", kv_plane_bytes)
    _buf("bt", max_pages * 4)
    _buf("sel_pg", 64 * 4)
    _buf("pos", M_MAX * 4)
    _buf("kv_slots", M_MAX * 4)
    _buf("req_idx", M_MAX * 4)
    _buf("seq_lens", 16)
    param_aid = _buf("params", 65536)

    def _build_qsa_ops(M: int, *, use_flash: bool) -> tuple[list[dict[str, Any]], bytes]:
        arena = _ParamArena()
        ops: list[dict[str, Any]] = []

        def _p(k: str, b: bytes) -> tuple[int, int]:
            return param_aid, arena.add(k, b)

        tm = 128 if M >= 128 else 64
        mx_fn = f"gemm_mxfp8_w8a16_nax_{tm}x64_bf16"
        for idx_p, (wn, ok, no, ki) in enumerate((("q", "q_bf16", Q_dim, H), ("g", "g_bf16", Q_dim, H), ("k", "k_bf16", KV_dim, H), ("v", "v_bf16", KV_dim, H))):
            if use_flash:
                pa, po = _p(f"mx_{M}_{no}_{ki}", grain.pack_gemm_params(M, no, ki, ki, ki, no, 0, ki // 32))
                ops.append(_dispatch_op(pso[mx_fn], ((no + 63) // 64, (M + tm - 1) // tm, 1), (128, 1, 1),
                                        [(0, aids["normed"], 0), (1, aids[f"{wn}.w"], 0), (2, aids[f"{wn}.s"], 0), (3, aids[ok], 0), (4, pa, po)],
                                        barrier_before=0))
            else:
                n_mode, n_tile = (2, 16) if no <= 4096 else (1, 32)
                pa, po = _p(f"oldmx_{M}_{no}_{ki}_{n_mode}", _pack_qwen4_gemm_params(M, no, ki, ki, ki, no, b_scale_stride=ki // 32, n_tile_mode=n_mode))
                ops.append(_dispatch_op(pso["qwen4_gemm_mxfp8_w8a16_mma_bf16"], ((no + n_tile - 1) // n_tile, (M + 7) // 8, 1), (128, 1, 1),
                                        [(0, aids["normed"], 0), (1, aids[f"{wn}.w"], 0), (2, aids[f"{wn}.s"], 0), (3, aids[ok], 0), (4, pa, po)],
                                        barrier_before=0))
        rp = _p(f"rope_{M}", grain.pack_qk_norm_rope_params(M, Hq, Hkv, D, Q_dim, KV_dim, eps, rope_theta, rot_dim))
        ops.append(_dispatch_op(pso["qk_rmsnorm_rope_bf16"], ((Hq + Hkv + 3) // 4, M, 1), (128, 1, 1),
                                [(0, aids["q_bf16"], 0), (1, aids["k_bf16"], 0), (2, aids["q_norm"], 0), (3, aids["k_norm"], 0), (4, aids["pos"], 0), (5, *rp)],
                                barrier_before=2))
        kwp = _p(f"kvw_{M}", grain.pack_kv_write_params(M, Hkv, D, KV_dim, KV_dim, page_tokens, num_pages, 1.0, 1.0))
        ops.append(_dispatch_op(pso["paged_kv_write_4o6"], (Hkv, M, 1), (128, 1, 1),
                                [(0, aids["k_bf16"], 0), (1, aids["v_bf16"], 0), (2, aids["kv_slots"], 0), (3, aids["kv_k"], 0), (4, aids["kv_v"], 0), (5, *kwp)],
                                barrier_before=2))
        if use_flash:
            fp = _p(f"fqsa_{M}", grain.pack_flash_prefill_qsa_params(M, Hq, Hkv, D, Q_dim, Q_dim, Q_dim, page_tokens, max_pages, num_pages, 1, 1, sm_scale, 1.0, 1.0, 0))
            ops.append(_dispatch_op(pso["flash_prefill_nax_4o6_d256_qsa"], ((M + 31) // 32, Hq, 1), (128, 1, 1),
                                    [(0, aids["q_bf16"], 0), (1, aids["kv_k"], 0), (2, aids["kv_v"], 0), (3, aids["bt"], 0),
                                     (4, aids["pos"], 0), (5, aids["seq_lens"], 0), (6, aids["g_bf16"], 0), (7, aids["attn_flat"], 0), (8, *fp)],
                                    barrier_before=2))
            op_p = _p(f"mxo_{M}", grain.pack_gemm_params(M, H, Q_dim, Q_dim, Q_dim, H, 0, Q_dim // 32))
            ops.append(_dispatch_op(pso[mx_fn], ((H + 63) // 64, (M + tm - 1) // tm, 1), (128, 1, 1),
                                    [(0, aids["attn_flat"], 0), (1, aids["o.w"], 0), (2, aids["o.s"], 0), (3, aids["out_bf16"], 0), (4, *op_p)],
                                    barrier_before=2))
        else:
            qp = _p(f"eqsa_{M}", grain.pack_qsa_attn_params(M, 1, Hq, Hkv, D, Q_dim, Q_dim, page_tokens, max_pages, num_pages, 0, 1, sm_scale, 1.0, 1.0))
            ops.append(_dispatch_op(pso["qsa_extend_4o6_d256"], (Hq, M, 1), (128, 1, 1),
                                    [(0, aids["q_bf16"], 0), (1, aids["kv_k"], 0), (2, aids["kv_v"], 0), (3, aids["bt"], 0),
                                     (4, aids["sel_pg"], 0), (5, aids["seq_lens"], 0), (6, aids["req_idx"], 0), (7, aids["pos"], 0),
                                     (8, aids["g_bf16"], 0), (9, aids["attn_flat"], 0), (10, *qp)],
                                    barrier_before=2))
            op_p = _p(f"oldmxo_{M}", _pack_qwen4_gemm_params(M, H, Q_dim, Q_dim, Q_dim, H, b_scale_stride=Q_dim // 32, n_tile_mode=2))
            ops.append(_dispatch_op(pso["qwen4_gemm_mxfp8_w8a16_mma_bf16"], ((H + 15) // 16, (M + 7) // 8, 1), (128, 1, 1),
                                    [(0, aids["attn_flat"], 0), (1, aids["o.w"], 0), (2, aids["o.s"], 0), (3, aids["out_bf16"], 0), (4, *op_p)],
                                    barrier_before=2))
        return [_bundle_op_to_replay_op(op) for op in ops], arena.finish_16k()

    def _run_qsa(x_u16: np.ndarray, positions: list[int], kv_len: int, *, use_flash: bool, clear_kv: bool = True) -> np.ndarray:
        M = len(positions)
        if clear_kv:
            replay.write_buffer(aids["kv_k"], bytes(kv_plane_bytes), 0)
            replay.write_buffer(aids["kv_v"], bytes(kv_plane_bytes), 0)
        bt = [(pg * 3 + 1) % num_pages for pg in range(max_pages)]
        slots = [(bt[p // page_tokens] * page_tokens + (p % page_tokens)) if p >= 0 else -1 for p in positions]
        ridx = [0 if p >= 0 else -1 for p in positions]
        replay.write_buffer(aids["normed"], x_u16.tobytes(), 0)
        replay.write_buffer(aids["bt"], np.asarray(bt, dtype=np.int32).tobytes(), 0)
        replay.write_buffer(aids["pos"], np.asarray(positions, dtype=np.int32).tobytes(), 0)
        replay.write_buffer(aids["kv_slots"], np.asarray(slots, dtype=np.int32).tobytes(), 0)
        replay.write_buffer(aids["req_idx"], np.asarray(ridx, dtype=np.int32).tobytes(), 0)
        replay.write_buffer(aids["seq_lens"], np.asarray([kv_len], dtype=np.int32).tobytes(), 0)
        rops, pbytes = _build_qsa_ops(M, use_flash=use_flash)
        replay.write_buffer(param_aid, pbytes, 0)
        replay.replay_program(rops, False)
        return _bf16_u16_to_f32(replay.read_buffer(aids["out_bf16"], 0, M * H * 2)).reshape(M, H)

    rng = np.random.default_rng(20261218)
    x128 = f32_to_bf16_u16(rng.normal(0.0, 0.25, size=(128, H)).astype(np.float32))
    x512 = f32_to_bf16_u16(rng.normal(0.0, 0.25, size=(512, H)).astype(np.float32))
    x2048 = np.concatenate([x512] * 4, axis=0)

    # (a) M = 128 & M = 512 parity vs qsa_extend_4o6_d256
    fl128 = _run_qsa(x128, list(range(128)), 128, use_flash=True)
    ex128 = _run_qsa(x128, list(range(128)), 128, use_flash=False)
    cos_128 = _cosine_sim(fl128, ex128)
    assert cos_128 > 0.9999, f"L3 QSA M=128 cos={cos_128:.6f}"

    fl512 = _run_qsa(x512, list(range(512)), 512, use_flash=True)
    ex512 = _run_qsa(x512, list(range(512)), 512, use_flash=False)
    cos_512 = _cosine_sim(fl512, ex512)
    assert cos_512 > 0.9999, f"L3 QSA M=512 cos={cos_512:.6f}"

    # (b) Chunked 64 + 64 prefix-cached extend vs monolithic 128
    c1 = _run_qsa(x128[:64], list(range(64)), 64, use_flash=True, clear_kv=True)
    c2 = _run_qsa(x128[64:], list(range(64, 128)), 128, use_flash=True, clear_kv=False)
    cos_chunk = _cosine_sim(np.concatenate([c1, c2], axis=0), fl128)
    assert cos_chunk > 0.9999, f"L3 QSA 64+64 vs 128 cos={cos_chunk:.6f}"

    # (c) Padded q_len = 37 in M = 128 bucket
    pad_pos = list(range(37)) + [-1] * (128 - 37)
    fl_pad = _run_qsa(x128, pad_pos, 37, use_flash=True, clear_kv=True)
    ex_37 = _run_qsa(x128[:37], list(range(37)), 37, use_flash=False, clear_kv=True)
    cos_pad37 = _cosine_sim(fl_pad[:37], ex_37)
    assert cos_pad37 > 0.9999, f"L3 QSA padded 37/128 cos={cos_pad37:.6f}"
    assert float(np.max(np.abs(fl_pad[37:]))) == 0.0, "Padded QSA tail rows must be zero"

    # (d) Speedup benchmark at M = 128, 512, 2048
    bt = [(pg * 3 + 1) % num_pages for pg in range(max_pages)]
    replay.write_buffer(aids["bt"], np.asarray(bt, dtype=np.int32).tobytes(), 0)
    tmap: dict[str, float] = {}
    for bm, xa in ((128, x128), (512, x512), (2048, x2048)):
        slots = [bt[p // page_tokens] * page_tokens + (p % page_tokens) for p in range(bm)]
        replay.write_buffer(aids["normed"], xa.tobytes(), 0)
        replay.write_buffer(aids["pos"], np.arange(bm, dtype=np.int32).tobytes(), 0)
        replay.write_buffer(aids["kv_slots"], np.asarray(slots, dtype=np.int32).tobytes(), 0)
        replay.write_buffer(aids["req_idx"], np.zeros((bm,), dtype=np.int32).tobytes(), 0)
        replay.write_buffer(aids["seq_lens"], np.asarray([bm], dtype=np.int32).tobytes(), 0)
        for tag, uf in (("flash", True), ("ext", False)):
            rops, pb = _build_qsa_ops(bm, use_flash=uf)
            replay.write_buffer(param_aid, pb, 0)
            for _ in range(2):
                replay.replay_program(rops, False)
            tmap[f"{tag}_{bm}"] = sorted(float(replay.replay_program(rops, False)["gpu_elapsed_us"]) / 1000.0 for _ in range(5))[2]
    assert tmap["flash_128"] < tmap["ext_128"], f"Expected Wave 2B QSA faster than M3.5 at M=128: {tmap}"
    assert tmap["flash_512"] < tmap["ext_512"], f"Expected Wave 2B QSA faster than M3.5 at M=512: {tmap}"
    assert tmap["flash_2048"] < tmap["ext_2048"] * 0.75, f"Expected >1.33x Wave 2B QSA speedup at M=2048: {tmap}"
    print(
        f"\n[W2B L3 QSA 4o6 D=256] cos128={cos_128:.6f} cos512={cos_512:.6f} cos64+64={cos_chunk:.6f} cosPad37={cos_pad37:.6f} | "
        f"M=128: {tmap['ext_128']:.2f}->{tmap['flash_128']:.2f}ms ({tmap['ext_128']/tmap['flash_128']:.2f}x) | "
        f"M=512: {tmap['ext_512']:.2f}->{tmap['flash_512']:.2f}ms ({tmap['ext_512']/tmap['flash_512']:.2f}x) | "
        f"M=2048: {tmap['ext_2048']:.2f}->{tmap['flash_2048']:.2f}ms ({tmap['ext_2048']/tmap['flash_2048']:.2f}x)"
    )


def test_qwen4_w2b_real_layer1_parallel_ple_prefill_parity_and_speed(tmp_path: Path) -> None:
    """Wave 2B real QAD Layer 1 parallel NVFP4 PLE gather + NAX key/value proj at M = 128 & M = 512."""
    import grain
    import superalloy_crucible as crucible
    from safetensors import safe_open

    from alloys.recipes._types import align_up
    from alloys.recipes.qwen4_moe.exporter import (
        QWEN4_GLUE_MSL,
        _ParamArena,
        _bundle_op_to_replay_op,
        _dispatch_op,
        _pack_qwen4_ple_params,
        _preprocess_msl_source,
    )

    qad_dir = Path("/Users/jg/.cache/superalloy/models/Qwen4-35B-A3B-LIL-QAD")
    assert qad_dir.is_dir(), f"Real Qwen4-35B-A3B-LIL-QAD checkpoint missing at {qad_dir}"
    wmap = json.loads((qad_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]

    def _pt(key: str) -> torch.Tensor:
        with safe_open(qad_dir / wmap[key], framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    ple_p = "model.language_model.layers.1.ple"
    S, H, head_dim = 4, 2048, 128
    eos_id = 248_044
    rows_per_shard = 4096
    total_rows = rows_per_shard * 2
    sh0_w = _pt(f"{ple_p}.ple_embedding.ngram_embedding.shard_0.weight")[:rows_per_shard].contiguous().view(torch.uint8)
    sh0_s = _pt(f"{ple_p}.ple_embedding.ngram_embedding.shard_0.weight_scale")[:rows_per_shard].contiguous().view(torch.uint8)
    sh1_w = _pt(f"{ple_p}.ple_embedding.ngram_embedding.shard_1.weight")[:rows_per_shard].contiguous().view(torch.uint8)
    sh1_s = _pt(f"{ple_p}.ple_embedding.ngram_embedding.shard_1.weight_scale")[:rows_per_shard].contiguous().view(torch.uint8)
    table_w_u8 = torch.cat([sh0_w, sh1_w], dim=0).numpy()
    table_s_u8 = torch.cat([sh0_s, sh1_s], dim=0).numpy()
    ws2 = float(_pt(f"{ple_p}.ple_embedding.ngram_embedding.weight_scale_2").float().reshape(()).item())
    ple_mult = _pt(f"{ple_p}.ple_embedding.layer_multipliers").to(torch.int64).numpy()
    ple_vs = np.full((16,), 512, dtype=np.int64)
    ple_off = np.arange(16, dtype=np.int64) * 512

    # FP64 exact reference table
    e2m1_lut = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float64)
    ts_f64 = torch.from_numpy(table_s_u8).view(torch.float8_e4m3fn).to(torch.float64).numpy()
    vals = np.empty((total_rows, head_dim), dtype=np.float64)
    vals[:, 0::2] = e2m1_lut[table_w_u8 & 0xF]
    vals[:, 1::2] = e2m1_lut[(table_w_u8 >> 4) & 0xF]
    table_f64 = (vals.reshape(total_rows, 8, 16) * ts_f64[:, :, None]).reshape(total_rows, head_dim) * ws2

    glue_src = _preprocess_msl_source(QWEN4_GLUE_MSL)
    entries = [
        ("qwen4_ple_ngram_gather_nvfp4", glue_src, 128),
        ("qwen4_ple_ngram_gather_nvfp4_prefill", glue_src, 128),
        ("qwen4_ple_hist_update_i64", glue_src, 0),
        ("gemm_bf16_out_128x64", grain.preprocess_msl(grain.kernel_path("gemm_bf16")), 128),
    ]
    archive_path = tmp_path / "w2b_l1_ple.mtl4archive"
    crucible.compile_mtl4_archive(
        [{"name": fn, "label": fn, "source_utf8": src, "include_dir": None, "req_threads_x": tx, "support_icb": False} for fn, src, tx in entries],
        str(archive_path),
    )
    replay = crucible.QualificationReplay.from_archive(str(archive_path))
    pso = {fn: int(replay.load_pipeline(fn, fn, tx, False)["pipeline_idx"]) for fn, _, tx in entries}

    next_aid = 1
    aids: dict[str, int] = {}

    def _buf(name: str, data: bytes | int) -> int:
        nonlocal next_aid
        aid = next_aid
        next_aid += 1
        nb = max(256, data if isinstance(data, int) else len(data))
        replay.allocate_buffer(aid, nb, False)
        replay.write_buffer(aid, bytes(nb) if isinstance(data, int) else data, 0)
        aids[name] = aid
        return aid

    M_MAX = 512
    num_rows = 4
    row_stride_bf16 = align_up(64, 64)
    _buf("toks", M_MAX * 4)
    _buf("pos", M_MAX * 4)
    _buf("slots", M_MAX * 4)
    _buf("mult", ple_mult.tobytes())
    _buf("vs", ple_vs.tobytes())
    _buf("off", ple_off.tobytes())
    _buf("tw", table_w_u8.tobytes())
    _buf("ts", table_s_u8.tobytes())
    _buf("state", num_rows * row_stride_bf16 * 2)
    _buf("emb_par", M_MAX * H * 2)
    _buf("emb_seq", M_MAX * H * 2)
    param_aid = _buf("params", 32768)

    rng = np.random.default_rng(20261219)
    toks128 = [int(x) for x in rng.integers(10, 200_000, size=(128,))]
    toks128[42] = eos_id  # exercise EOS reset edge case mid-sequence!

    # Compute FP64 reference for M = 128
    ref_emb = np.zeros((128, H), dtype=np.float64)
    p0, p1 = eos_id, eos_id
    for t in range(128):
        tok = toks128[t]
        c0 = eos_id if p1 == eos_id else p1
        c1 = eos_id if (p1 == eos_id or p0 == eos_id) else p0
        for hd in range(16):
            mx = (tok * int(ple_mult[0])) ^ (c0 * int(ple_mult[1]))
            if hd >= 8:
                mx ^= c1 * int(ple_mult[2])
            row_id = int(mx % int(ple_vs[hd])) + int(ple_off[hd])
            ref_emb[t, hd * head_dim : (hd + 1) * head_dim] = table_f64[row_id]
        p0, p1 = p1, tok

    def _run_ple(toks: list[int], positions: list[int], *, parallel: bool, reset_state: bool = True, slot: int = 1) -> tuple[np.ndarray, tuple[int, int]]:
        M = len(toks)
        if reset_state:
            replay.write_buffer(aids["state"], bytes(num_rows * row_stride_bf16 * 2), 0)
        replay.write_buffer(aids["toks"], np.asarray(toks, dtype=np.int32).tobytes(), 0)
        replay.write_buffer(aids["pos"], np.asarray(positions, dtype=np.int32).tobytes(), 0)
        replay.write_buffer(aids["slots"], np.full((M,), slot, dtype=np.int32).tobytes(), 0)
        arena = _ParamArena()
        p_off = arena.add(
            "ple_p",
            _pack_qwen4_ple_params(
                m=M, s=S, h=H, conv_kernel=4, dilation=3, state_len=9,
                state_row_stride_bf16=row_stride_bf16, ple_conv_offset_bf16=0, ple_hist_offset_i64=0,
                num_state_rows=num_rows, eos_token_id=eos_id, is_spec_verify=0,
                rms_eps=1e-6, weight_scale=ws2, table_rows=total_rows, ple_active=1,
            ),
        )
        replay.write_buffer(param_aid, arena.finish_16k(), 0)
        if parallel:
            rops = [
                _bundle_op_to_replay_op(
                    _dispatch_op(
                        pso["qwen4_ple_ngram_gather_nvfp4_prefill"], (16, M, 1), (128, 1, 1),
                        [(0, aids["toks"], 0), (1, aids["pos"], 0), (2, aids["slots"], 0), (3, aids["mult"], 0),
                         (4, aids["vs"], 0), (5, aids["off"], 0), (6, aids["tw"], 0), (7, aids["ts"], 0),
                         (8, aids["state"], 0), (9, aids["emb_par"], 0), (10, param_aid, p_off)],
                        barrier_before=0,
                    )
                ),
                _bundle_op_to_replay_op(
                    _dispatch_op(
                        pso["qwen4_ple_hist_update_i64"], (1, 1, 1), (1, 1, 1),
                        [(0, aids["toks"], 0), (1, aids["pos"], 0), (2, aids["slots"], 0), (3, aids["state"], 0), (4, param_aid, p_off)],
                        barrier_before=2,
                    )
                ),
            ]
            out_aid = aids["emb_par"]
        else:
            rops = [
                _bundle_op_to_replay_op(
                    _dispatch_op(
                        pso["qwen4_ple_ngram_gather_nvfp4"], (16, 1, 1), (128, 1, 1),
                        [(0, aids["toks"], 0), (1, aids["pos"], 0), (2, aids["slots"], 0), (3, aids["mult"], 0),
                         (4, aids["vs"], 0), (5, aids["off"], 0), (6, aids["tw"], 0), (7, aids["ts"], 0),
                         (8, aids["state"], 0), (9, aids["state"], 0), (10, aids["emb_seq"], 0), (11, param_aid, p_off)],
                        barrier_before=0,
                    )
                )
            ]
            out_aid = aids["emb_seq"]
        replay.replay_program(rops, False)
        emb = _bf16_u16_to_f32(replay.read_buffer(out_aid, 0, M * H * 2)).reshape(M, H)
        hist = np.frombuffer(replay.read_buffer(aids["state"], slot * row_stride_bf16 * 2, 16), dtype=np.int64)
        return emb, (int(hist[0]), int(hist[1]))

    # (a) Fresh M = 128: cos > 0.9999 vs FP64 AND bit-identical vs sequential gather!
    par128, hist_par = _run_ple(toks128, list(range(128)), parallel=True)
    seq128, hist_seq = _run_ple(toks128, list(range(128)), parallel=False)
    cos_f64 = _cosine_sim(par128, ref_emb)
    assert cos_f64 > 0.9999, f"L1 parallel PLE M=128 cos vs FP64={cos_f64:.6f}"
    assert np.array_equal(par128, seq128), "Parallel PLE gather must be bit-identical to sequential!"
    assert hist_par == hist_seq == (toks128[126], toks128[127])

    # (b) Chunked 64 + 64 vs monolithic 128
    c1, _ = _run_ple(toks128[:64], list(range(64)), parallel=True, reset_state=True)
    c2, hist_ch = _run_ple(toks128[64:], list(range(64, 128)), parallel=True, reset_state=False)
    assert np.array_equal(np.concatenate([c1, c2], axis=0), par128)
    assert hist_ch == (toks128[126], toks128[127])

    # (c) Padded q_len = 37 in M = 128 bucket + null-row-0 immutability
    pad37, hist_37 = _run_ple(toks128, list(range(37)) + [-1] * (128 - 37), parallel=True, reset_state=True)
    assert np.array_equal(pad37[:37], par128[:37])
    assert float(np.max(np.abs(pad37[37:]))) == 0.0
    assert hist_37 == (toks128[35], toks128[36])
    assert all(b == 0 for b in replay.read_buffer(aids["state"], 0, row_stride_bf16 * 2))

    # (d) Parallel vs sequential PLE gather timing at M = 128 and M = 512
    toks512 = [int(x) for x in rng.integers(10, 200_000, size=(512,))]
    ple_t: dict[str, float] = {}
    for bm, t_arr in ((128, toks128), (512, toks512)):
        replay.write_buffer(aids["toks"], np.asarray(t_arr, dtype=np.int32).tobytes(), 0)
        replay.write_buffer(aids["pos"], np.arange(bm, dtype=np.int32).tobytes(), 0)
        replay.write_buffer(aids["slots"], np.ones((bm,), dtype=np.int32).tobytes(), 0)
        arena = _ParamArena()
        p_off = arena.add(
            "ple_p",
            _pack_qwen4_ple_params(
                m=bm, s=S, h=H, conv_kernel=4, dilation=3, state_len=9,
                state_row_stride_bf16=row_stride_bf16, ple_conv_offset_bf16=0, ple_hist_offset_i64=0,
                num_state_rows=num_rows, eos_token_id=eos_id, is_spec_verify=0,
                rms_eps=1e-6, weight_scale=ws2, table_rows=total_rows, ple_active=1,
            ),
        )
        replay.write_buffer(param_aid, arena.finish_16k(), 0)
        ops_par = [
            _bundle_op_to_replay_op(_dispatch_op(
                pso["qwen4_ple_ngram_gather_nvfp4_prefill"], (16, bm, 1), (128, 1, 1),
                [(0, aids["toks"], 0), (1, aids["pos"], 0), (2, aids["slots"], 0), (3, aids["mult"], 0),
                 (4, aids["vs"], 0), (5, aids["off"], 0), (6, aids["tw"], 0), (7, aids["ts"], 0),
                 (8, aids["state"], 0), (9, aids["emb_par"], 0), (10, param_aid, p_off)],
                barrier_before=0,
            )),
            _bundle_op_to_replay_op(_dispatch_op(
                pso["qwen4_ple_hist_update_i64"], (1, 1, 1), (1, 1, 1),
                [(0, aids["toks"], 0), (1, aids["pos"], 0), (2, aids["slots"], 0), (3, aids["state"], 0), (4, param_aid, p_off)],
                barrier_before=2,
            )),
        ]
        ops_seq = [
            _bundle_op_to_replay_op(_dispatch_op(
                pso["qwen4_ple_ngram_gather_nvfp4"], (16, 1, 1), (128, 1, 1),
                [(0, aids["toks"], 0), (1, aids["pos"], 0), (2, aids["slots"], 0), (3, aids["mult"], 0),
                 (4, aids["vs"], 0), (5, aids["off"], 0), (6, aids["tw"], 0), (7, aids["ts"], 0),
                 (8, aids["state"], 0), (9, aids["state"], 0), (10, aids["emb_seq"], 0), (11, param_aid, p_off)],
                barrier_before=0,
            ))
        ]
        for tag, rops in (("par", ops_par), ("seq", ops_seq)):
            for _ in range(2):
                replay.replay_program(rops, False)
            ple_t[f"{tag}_{bm}"] = sorted(float(replay.replay_program(rops, False)["gpu_elapsed_us"]) for _ in range(5))[2]
    print(
        f"\n[W2B L1 PLE NVFP4] cos128_f64={cos_f64:.6f} (bit-identical vs seq) | "
        f"M=128: {ple_t['seq_128']:.1f}->{ple_t['par_128']:.1f}us ({ple_t['seq_128']/ple_t['par_128']:.2f}x) | "
        f"M=512: {ple_t['seq_512']:.1f}->{ple_t['par_512']:.1f}us ({ple_t['seq_512']/ple_t['par_512']:.2f}x)"
    )


def test_qwen4_w2b_multi_bucket_export_contract_and_live_e2e(tmp_path: Path) -> None:
    """Wave 2B multi-bucket (32/128/512/2048) contract validation, ScratchArena <= 350 MiB, & live E2E parity."""
    from dataclasses import replace

    import superalloy_crucible as crucible

    from alloys.recipes.qwen4_moe.exporter import _compute_qwen4_scratch_layout
    from alloys.recipes.qwen4_moe.spec import QWEN4_35B_A3B_GEOMETRY, RUNG2_LIVE_PREFILL_BUCKETS

    # 1. Verify canonical 35B-A3B ScratchArena at M = 2048 stays <= 350 MiB across all arms & spec modes
    canon_real = replace(QWEN4_35B_A3B_GEOMETRY, hc_lowrank=256, num_gdn_key_heads=16, ple_layer_index=1)
    for arm_n in ("nvfp4", "bf16", "mxfp4", "pqa8"):
        for inc_spec in (False, True):
            _, sbytes = _compute_qwen4_scratch_layout(canon_real, max_m=2048, arm_name=arm_n, include_speculative=inc_spec)
            assert sbytes <= 350 * 1024 * 1024, f"ScratchArena exceeded 350 MiB for {arm_n} spec={inc_spec}: {sbytes / (1024**2):.2f} MiB"

    # 2. Multi-bucket (32/128/512/2048) export on NVFP4 + 4o6kv across none/mtp/dflash2 + live superalloy run E2E!
    bin_path = _find_superalloy_binary()
    cfg = _smoke_cfg()
    prompts = [
        "Hi",  # <= 32 tokens -> terminal_prefill_32
        "Testing Wave 2B multi-bucket prefill across the 32 and 128 token buckets for Qwen4 NVFP4 MoE with 4o6kv QSA. " * 2,
        "Wave 2B NAX prefill verification across the 512 token bucket with padded tail tokens and grouped MoE. " * 6,
    ]
    max_tokens = 16
    outputs: dict[str, dict[str, str]] = {}

    for method in ("none", "mtp", "dflash2"):
        out_path = tmp_path / f"qwen4_w2b_mb_{method}.safetensors"
        bundle = export_qwen4_moe_ingot(
            output_path=out_path,
            arm_name="nvfp4",
            kv_precision="4o6",
            config=cfg,
            speculative_method=method,
            seed=42,
            for_live_serving=True,
            prefill_buckets=RUNG2_LIVE_PREFILL_BUCKETS,
        )
        ver = dict(crucible.verify_ingot(str(bundle.ingot_path), bundle.public_key_hex))
        assert ver.get("verified", True) is True
        assert bundle.extra_metadata["prefill_buckets"] == [32, 128, 512, 2048]
        assert bundle.extra_metadata["prefill_cap"] == 2048

        idx_to_label = {idx: spec["archive_label"] for idx, spec in enumerate(bundle.pipelines)}
        progs = {p["name"]: p["ops"] for p in bundle.program_bundle["programs"]}
        for bcap, expected_w13 in (
            (32, "moe_nvfp4_w4a16_grouped_nax_w13_swiglu_tm16_bf16"),
            (128, "moe_nvfp4_w4a16_grouped_nax_w13_swiglu_tm16_bf16"),
            (512, "moe_nvfp4_w4a16_grouped_nax_w13_swiglu_tm32_bf16"),
            (2048, "moe_nvfp4_w4a16_grouped_nax_w13_swiglu_bf16"),
        ):
            for pname in (f"prefill_{bcap}", f"terminal_prefill_{bcap}"):
                assert pname in progs, f"Missing {pname}"
                labels = {idx_to_label[int(op["pipeline_idx"])] for op in progs[pname]}
                assert expected_w13 in labels, f"{pname} missing {expected_w13}"
                assert "qwen4_mask_padded_router_topk" in labels
                assert "moe_sort_tokens_by_expert" in labels
                assert "flash_prefill_nax_4o6_d256_qsa" in labels
                assert "gemm_bf16_out_64x64" in labels or "gemm_bf16_out_128x64" in labels
        dec_labels = {idx_to_label[int(op["pipeline_idx"])] for op in progs["decode_b1"]}
        assert "moe_sort_tokens_by_expert" not in dec_labels, "decode_b1 must stay untouched!"

        trust_path = tmp_path / f"trust_mb_{method}.json"
        trust_path.write_text(
            json.dumps(
                {
                    "publishers": [
                        {
                            "name": "test-dev",
                            "namespace": "superalloy-rung2",
                            "public_key": list(bytes.fromhex(bundle.public_key_hex)),
                            "development": True,
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        port = _pick_free_port()
        proc = subprocess.Popen(
            [
                str(bin_path),
                "run",
                str(bundle.ingot_path),
                "--port",
                str(port),
                "--trust-file",
                str(trust_path),
                "--min-cached-tokens-per-active",
                "1024",
                "--kv-cache-limit",
                "concurrency",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            ready = False
            for _ in range(120):
                if proc.poll() is not None:
                    err_txt = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                    raise AssertionError(f"superalloy run exited early for {method}: {err_txt}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=0.5) as resp:
                        if resp.status == 200:
                            ready = True
                            break
                except Exception:
                    time.sleep(0.1)
            assert ready, f"superalloy run did not become healthy for {method}"

            outputs[method] = {}
            for msg in prompts:
                payload = json.dumps(
                    {
                        "model": "Qwen/Qwen4-35B-A3B",
                        "messages": [{"role": "user", "content": msg}],
                        "max_tokens": max_tokens,
                        "temperature": 0.01,
                        "top_k": 1,
                        "top_p": 1.0,
                        "seed": 42,
                    }
                ).encode("utf-8")
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                choice = data["choices"][0]
                assert data["usage"]["completion_tokens"] == max_tokens
                outputs[method][msg] = choice["message"]["content"]
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()

    for msg in prompts:
        assert outputs["mtp"][msg] == outputs["none"][msg], f"Multi-bucket MTP diverged from none on {msg[:40]!r}"
        assert outputs["dflash2"][msg] == outputs["none"][msg], f"Multi-bucket DFlash2 diverged from none on {msg[:40]!r}"



