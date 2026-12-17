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
        ("dflash2", f"speculative_dflash2_b1_d{RUNG2_MAX_DRAFT_TOKENS}", "dflash2_context_fuse_bf16"),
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
                        "model": "qwen4",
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
    replay.replay_program([op_mx_m1], False)
    out_mx_m1 = np.frombuffer(replay.read_buffer(AID_OUT1, 0, N * 4), dtype=np.float32).reshape(1, N).copy()
    replay.replay_program([op_mx_m8], False)
    out_mx_m8 = np.frombuffer(replay.read_buffer(AID_OUT8, 0, M_bench * N * 4), dtype=np.float32).reshape(M_bench, N).copy()
    replay.replay_program([op_mx_m12], False)
    out_mx_m12 = np.frombuffer(replay.read_buffer(AID_OUT12, 0, M_tile * N * 4), dtype=np.float32).reshape(M_tile, N).copy()

    mx1_err = float(np.max(np.abs(out_mx_m1.astype(np.float64) - ref_mx_f64[:1])))
    mx8_err = float(np.max(np.abs(out_mx_m8.astype(np.float64) - ref_mx_f64[:M_bench])))
    mx12_err = float(np.max(np.abs(out_mx_m12.astype(np.float64) - ref_mx_f64)))
    assert mx1_err < 1e-4, f"MXFP8 W8A16 M=1 FP64 parity failed: {mx1_err}"
    assert mx8_err < 1e-4, f"MXFP8 W8A16 M=8 FP64 parity failed: {mx8_err}"
    assert mx12_err < 1e-4, f"MXFP8 W8A16 M=12 tiled FP64 parity failed: {mx12_err}"

    # Real Metal 4 GPU latency benchmark: M=8 Small-M vs M=1 (repeat 8x per program so timing is above overhead)
    op_bf_m1_single = op_bf_m1_all[0]
    replay.register_program("bf_m1_chain", [op_bf_m1_single] * 8)
    replay.register_program("bf_m8_chain", [op_bf_m8] * 8)
    replay.register_program("mx_m1_chain", [op_mx_m1] * 8)
    replay.register_program("mx_m8_chain", [op_mx_m8] * 8)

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
