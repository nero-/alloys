"""Tests for Week 4 Rung 2 ``Qwen/Qwen4-35B-A3B`` recipe, DUO sidecars & Metal 4 GPU replay."""

from __future__ import annotations

import importlib.util
import json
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
    QWEN4_35B_A3B_DEFAULT_SAMPLING,
    QWEN4_35B_A3B_GEOMETRY,
    QWEN4_MOE_ARMS,
    QWEN4_STEERING_SCALE_CORE_PARAM,
    VALUE_SOURCE_CORE_PARAMETER,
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
