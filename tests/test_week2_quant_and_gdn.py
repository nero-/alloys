"""Week 2 tests: 4o6kv budget & wiring, MXFP8 control arm, SmoothQuant & calibrated export, GDN S_t law, and shootout."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import types
from pathlib import Path

import grain
import numpy as np
import pytest
import superalloy_crucible as crucible
import torch

from alloys.recipes import KvCachePrecision, get_recipe, match_recipe_for_config
from alloys.recipes.qwen3_5_gdn import (
    QWEN3_5_4B_HYBRID_GEOMETRY,
    QWEN3_5_GDN_RECIPE,
    Qwen35GdnConfig,
    verify_gdn_state_precision_law,
)
from alloys.recipes.qwen3_dense import (
    ARM_BF16,
    ARM_MXFP4,
    ARM_MXFP8,
    ARM_PQA8,
    ARM_QA8,
    ARM_W8A8_INT8,
    QWEN3_1_7B_GEOMETRY,
    QWEN3_4B_GEOMETRY,
    QWEN3_DENSE_ARMS,
    STAGE0_SERVING_RESIDENCY_LIMIT_BYTES,
    Qwen3DenseConfig,
    Stage0MetalRunner,
    apply_smoothquant_to_model,
    build_prepared_artifacts,
    build_qwen3_cache_geometry,
    estimate_qwen3_memory_budget,
    export_stage0_ingot,
    kv_head_bytes_for_precision,
    kv_unit_bytes_for_precision,
)
from alloys.recipes.qwen3_dense.exporter import (
    _ParamArena,
    _build_transformer_ops,
    _compute_scratch_layout,
)
from alloys.reference.quant_math import quantize_mxfp4, quantize_pqa8
from alloys.reference.qwen3_dense import Qwen3ModelReference, make_seeded_qwen3_reference


def _small_2layer_cfg() -> Qwen3DenseConfig:
    return Qwen3DenseConfig(
        num_hidden_layers=2,
        hidden_size=512,
        intermediate_size=1024,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=128,
        vocab_size=512,
        max_position_embeddings=2048,
        context_limit=2048,
        page_tokens=64,
        tie_word_embeddings=True,
    )


def _grain_has_4o6kv_kernels() -> bool:
    required = [
        ("paged_kv_write", "paged_kv_write_4o6"),
        ("paged_decode", "paged_decode_4o6"),
        ("paged_extend", "paged_extend_4o6"),
        ("flash_prefill_nax", "flash_prefill_nax_4o6"),
    ]
    for kname, fn in required:
        spec = grain.KERNEL_CATALOG.get(kname)
        if spec is None or fn not in getattr(spec, "entry_" + "points", ()):
            return False
    return True


def test_4o6kv_memory_budget_geometry_and_builder_wiring() -> None:
    # 1. Exact per-head and per-page KV byte math: 9 * (D // 16)
    assert kv_head_bytes_for_precision("bf16", 128) == 256
    assert kv_head_bytes_for_precision("fp8", 128) == 128
    assert kv_head_bytes_for_precision("4o6", 128) == 72
    assert kv_head_bytes_for_precision("4o6", 256) == 144

    for cfg in (QWEN3_1_7B_GEOMETRY, QWEN3_4B_GEOMETRY):
        unit_bf16 = kv_unit_bytes_for_precision("bf16", cfg)
        unit_fp8 = kv_unit_bytes_for_precision("fp8", cfg)
        unit_4o6 = kv_unit_bytes_for_precision("4o6", cfg)
        assert unit_4o6 == cfg.page_tokens * cfg.num_key_value_heads * (9 * (cfg.head_dim // 16))
        # -43.75% vs unscaled 8-bit FP8 and -71.875% vs BF16
        assert (unit_fp8 - unit_4o6) / unit_fp8 == pytest.approx(0.4375)
        assert (unit_bf16 - unit_4o6) / unit_bf16 == pytest.approx(0.71875)

        geom_4o6 = build_qwen3_cache_geometry("4o6", cfg)
        assert geom_4o6.kv_precision is KvCachePrecision.KV_4O6
        assert geom_4o6.bytes_per_page_total == cfg.num_hidden_layers * 2 * unit_4o6

        # Every arm fits strictly <= 8 GiB with 4o6kv on both Qwen3-1.7B and Qwen3-4B.
        for arm in QWEN3_DENSE_ARMS:
            b_4o6 = estimate_qwen3_memory_budget(arm, cfg, kv_precision="4o6")
            b_fp8 = estimate_qwen3_memory_budget(arm, cfg, kv_precision="fp8")
            assert b_4o6.fits_stage0_ceiling, (
                f"L={cfg.num_hidden_layers} arm={arm.name} 4o6 exceeded 8 GiB: {b_4o6.total_serving_gib:.3f}"
            )
            assert b_4o6.total_serving_bytes <= STAGE0_SERVING_RESIDENCY_LIMIT_BYTES
            if b_4o6.kv_tokens_capacity == b_fp8.kv_tokens_capacity:
                assert b_4o6.kv_cache_bytes < b_fp8.kv_cache_bytes

    # 2. Symbolic builder with kv_precision="4o6" emits 4o6kv entry points across all 33 programs.
    art = build_prepared_artifacts(arm_name="pqa8", kv_precision="4o6", config=QWEN3_4B_GEOMETRY)
    assert len(art.catalog) == 33
    assert art.inspection_summary["kv_precision"] == "4o6kv"
    assert art.inspection_summary["fits_stage0_ceiling"] is True
    breakdown = art.catalog.kernel_dispatch_breakdown()
    assert "paged_kv_write_4o6" in breakdown
    assert any(k.startswith("paged_decode_4o6") for k in breakdown)
    assert any(k.startswith("paged_extend_4o6") for k in breakdown)
    assert any(k.startswith("flash_prefill_nax_4o6") for k in breakdown)


def test_exporter_4o6kv_ops_wiring_and_mxfp8_gpu_replay(tmp_path: Path) -> None:
    cfg = _small_2layer_cfg()

    # 1. Verify _build_transformer_ops wires exact 4o6 entry points for decode, extend, and prefill.
    fake_pso_names = [
        "gather_rows_bf16",
        "rmsnorm_bf16",
        "qk_rmsnorm_rope_bf16",
        "stage0_f32_to_bf16",
        "stage0_residual_rmsnorm_f32_bf16",
        "stage0_swiglu_f32_to_bf16",
        "stage0_residual_add_f32_bf16",
        "stage0_gemv_bf16_bf16",
        "stage0_gemv_bf16_f32",
        "gemm_bf16_32x32",
        "qmv4_mxfp4_bm1",
        "act_prescale_half",
        "gemm_mxfp4_a16_inline_32x32",
        "paged_kv_write_4o6",
        "paged_decode_4o6",
        "paged_decode_combine",
        "paged_extend_4o6",
        "flash_prefill_nax_4o6",
    ]
    pso_map = {name: i for i, name in enumerate(fake_pso_names)}
    idx_to_name = {i: name for name, i in pso_map.items()}
    alloc_ids = {
        "params.table": 1,
        "scratch_arena": 2,
        "embed_tokens.w": 3,
        "final_norm": 4,
        "abi.input_token_ids": 5,
        "abi.input_positions": 6,
        "abi.kv_write_slots": 7,
        "abi.page_block_table": 8,
        "abi.seq_lens": 9,
        "abi.req_idx": 10,
        "abi.logits_out": 11,
    }
    aid = 12
    for l in range(cfg.num_hidden_layers):
        for k in (
            f"L{l}.input_layernorm",
            f"L{l}.q_norm",
            f"L{l}.k_norm",
            f"L{l}.post_attention_layernorm",
            f"L{l}.q_proj.w",
            f"L{l}.q_proj.s",
            f"L{l}.k_proj.w",
            f"L{l}.v_proj.w",
            f"L{l}.o_proj.w",
            f"L{l}.o_proj.s",
            f"L{l}.gate_proj.w",
            f"L{l}.gate_proj.s",
            f"L{l}.up_proj.w",
            f"L{l}.up_proj.s",
            f"L{l}.down_proj.w",
            f"L{l}.down_proj.s",
            f"kv.L{l}.k",
            f"kv.L{l}.v",
        ):
            alloc_ids[k] = aid
            aid += 1

    scratch_layout, _ = _compute_scratch_layout(cfg, max_m=16)
    for mode, expected_attn_fn in [
        ("decode", "paged_decode_4o6"),
        ("extend", "paged_extend_4o6"),
        ("prefill_flash", "flash_prefill_nax_4o6"),
        ("prefill_paged", "flash_prefill_nax_4o6"),
    ]:
        ops = _build_transformer_ops(
            cfg=cfg,
            arm_name="mxfp4",
            kv_precision="4o6",
            m=1 if mode == "decode" else 16,
            batch_size=1,
            mode=mode,
            alloc_ids=alloc_ids,
            param_arena=_ParamArena(),
            pso_map=pso_map,
            scratch_layout=scratch_layout,
            num_kv_pages=8,
            kv_len_for_flash=16,
        )
        fns = [idx_to_name[op["pipeline_idx"]] for op in ops]
        assert "paged_kv_write_4o6" in fns
        assert expected_attn_fn in fns
        assert "paged_kv_write_fp8" not in fns

    # If grain's 4o6kv kernels have landed, run real GPU replay; otherwise verify crisp RuntimeError.
    if _grain_has_4o6kv_kernels():
        b4o6 = export_stage0_ingot(
            output_path=tmp_path / "mxfp4_4o6.safetensors",
            arm_name="mxfp4",
            kv_precision="4o6",
            config=cfg,
            num_kv_pages=8,
            max_scratch_tokens=32,
        )
        assert b4o6.kv_precision == "4o6"
        assert b4o6.kv_unit_bytes == kv_unit_bytes_for_precision("4o6", cfg)
        runner_4o6 = Stage0MetalRunner(b4o6)
        lg, _ = runner_4o6.run_prefill([1, 2, 3, 4], [0, 1, 2, 3], [0, 1, 2, 3], [0], kv_len=4, is_paged=True)
        assert lg is not None and np.all(np.isfinite(lg))
    else:
        with pytest.raises(RuntimeError, match="4o6kv"):
            export_stage0_ingot(
                output_path=tmp_path / "mxfp4_4o6_missing.safetensors",
                arm_name="mxfp4",
                kv_precision="4o6",
                config=cfg,
                num_kv_pages=8,
                max_scratch_tokens=32,
            )

    # 2. Negative-control arm `mxfp8` real Metal 4 GPU export + replay verification.
    bundle_fp8 = export_stage0_ingot(
        output_path=tmp_path / "control_mxfp8.safetensors",
        arm_name="mxfp8",
        kv_precision="fp8",
        config=cfg,
        seed=20261214,
        initializer_range=0.02,
        residual_scale=1.0 / math.sqrt(2.0 * cfg.num_hidden_layers),
        num_kv_pages=8,
        max_scratch_tokens=32,
    )
    ver = crucible.verify_ingot(str(bundle_fp8.ingot_path), bundle_fp8.public_key_hex)
    assert ver["signature_verified"] is True
    assert ver["alignment_verified"] is True
    runner = Stage0MetalRunner(bundle_fp8)
    toks = [11, 22, 33, 44, 55, 66, 77, 88]
    pos = list(range(len(toks)))
    lg_gpu, _ = runner.run_prefill(toks, pos, pos, [0], kv_len=len(toks), is_paged=True, poison_scratch=True)
    assert lg_gpu is not None and np.all(np.isfinite(lg_gpu))
    lg_dec, _ = runner.run_decode([99], [len(toks)], [len(toks)], [[0]], [len(toks) + 1], poison_scratch=True)
    assert np.all(np.isfinite(lg_dec))

    assert bundle_fp8.reference_model is not None
    with torch.no_grad():
        lg_ref = bundle_fp8.reference_model.forward(
            torch.tensor(toks, dtype=torch.long), torch.tensor(pos, dtype=torch.long)
        ).numpy()
    r = lg_ref.astype(np.float64)
    t = lg_gpu.astype(np.float64)
    r_lp = r - np.max(r, axis=-1, keepdims=True)
    r_lp -= np.log(np.sum(np.exp(r_lp), axis=-1, keepdims=True))
    t_lp = t - np.max(t, axis=-1, keepdims=True)
    t_lp -= np.log(np.sum(np.exp(t_lp), axis=-1, keepdims=True))
    mean_kl = float(np.mean(np.sum(np.exp(r_lp) * (r_lp - t_lp), axis=-1)))
    assert mean_kl < 0.015


def test_smoothquant_exact_invariance_and_calibrated_export_gpu_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _small_2layer_cfg()
    ref = make_seeded_qwen3_reference(
        cfg,
        seed=20261216,
        dtype=torch.float64,
        max_rope_len=256,
        initializer_range=0.02,
        residual_scale=1.0 / math.sqrt(2.0 * cfg.num_hidden_layers),
    )

    # 1. Verify SmoothQuant absorption before quantization is mathematically exact (< 1e-5 diff!).
    calib_toks = [(i * 19 + 5) % cfg.vocab_size for i in range(64)]
    smoothed_weights = apply_smoothquant_to_model(cfg, ref.weights, calib_toks, alpha=0.5)
    # Must NEVER touch embed_tokens, final_norm, or tie_word_embeddings!
    assert smoothed_weights.embed_tokens is ref.weights.embed_tokens
    assert smoothed_weights.final_norm is ref.weights.final_norm
    assert smoothed_weights.lm_head is None
    # Verify non-trivial scales were actually absorbed into layer weights & norms.
    assert not torch.allclose(
        smoothed_weights.layers[0].input_layernorm, ref.weights.layers[0].input_layernorm
    )
    assert not torch.allclose(
        smoothed_weights.layers[0].down_proj, ref.weights.layers[0].down_proj
    )

    smoothed_ref = Qwen3ModelReference(cfg, smoothed_weights, max_rope_len=256)
    eval_toks = torch.tensor([(i * 13 + 3) % cfg.vocab_size for i in range(16)], dtype=torch.long)
    eval_pos = torch.arange(16, dtype=torch.long)
    with torch.no_grad():
        logits_orig = ref.forward(eval_toks, eval_pos)
        logits_smooth = smoothed_ref.forward(eval_toks, eval_pos)
    max_diff = float(torch.max(torch.abs(logits_orig - logits_smooth)).item())
    assert max_diff < 1e-5, f"SmoothQuant absorption broke invariance: max_diff={max_diff}"

    # 2. Verify all 3 calibrated presets export & replay cleanly on Metal 4 GPU.
    for arm_name, preset in [
        ("w8a8_int8", "superalloy-int8"),
        ("mxfp4", "superalloy-mxfp4"),
        ("pqa8", "superalloy-w4a8"),
    ]:
        bundle = export_stage0_ingot(
            output_path=tmp_path / f"cal_{arm_name}.safetensors",
            arm_name=arm_name,
            kv_precision="fp8",
            calibration_preset=preset,
            calibration_tokens=calib_toks[:32],
            config=cfg,
            seed=20261216,
            initializer_range=0.02,
            residual_scale=1.0 / math.sqrt(2.0 * cfg.num_hidden_layers),
            num_kv_pages=8,
            max_scratch_tokens=32,
        )
        assert bundle.calibration_preset == preset
        assert bundle.extra_metadata["calibration_tokens"] == 32
        runner = Stage0MetalRunner(bundle)
        toks = eval_toks.tolist()
        pos = eval_pos.tolist()
        lg_gpu, _ = runner.run_prefill(toks, pos, pos, [0], kv_len=len(toks), is_paged=True, poison_scratch=True)
        assert lg_gpu is not None and np.all(np.isfinite(lg_gpu))
        r = logits_orig.numpy()
        t = lg_gpu.astype(np.float64)
        r_lp = r - np.max(r, axis=-1, keepdims=True)
        r_lp -= np.log(np.sum(np.exp(r_lp), axis=-1, keepdims=True))
        t_lp = t - np.max(t, axis=-1, keepdims=True)
        t_lp -= np.log(np.sum(np.exp(t_lp), axis=-1, keepdims=True))
        mean_kl = float(np.mean(np.sum(np.exp(r_lp) * (r_lp - t_lp), axis=-1)))
        assert mean_kl < 0.015, f"{preset} mean_kl={mean_kl} exceeded 0.015"

    # 3. Verify delegation to smelt.quant.calibrate (spy live module when installed, else mock).
    calls: list[str] = []
    if importlib.util.find_spec("smelt.quant.calibrate") is not None:
        import smelt.quant.calibrate as live_cal

        orig_sq = live_cal.compute_smoothquant_scales
        orig_gptaq = live_cal.quantize_mxfp4_gptaq
        orig_pqa8 = live_cal.quantize_pqa8_calibrated

        def _spy_sq(*args, **kwargs):
            calls.append("smoothquant")
            return orig_sq(*args, **kwargs)

        def _spy_gptaq(*args, **kwargs):
            calls.append("mxfp4_gptaq")
            return orig_gptaq(*args, **kwargs)

        def _spy_pqa8(*args, **kwargs):
            calls.append("pqa8_calibrated")
            return orig_pqa8(*args, **kwargs)

        monkeypatch.setattr(live_cal, "compute_smoothquant_scales", _spy_sq)
        monkeypatch.setattr(live_cal, "quantize_mxfp4_gptaq", _spy_gptaq)
        monkeypatch.setattr(live_cal, "quantize_pqa8_calibrated", _spy_pqa8)
    else:
        fake_quant = types.ModuleType("smelt.quant")
        fake_cal = types.ModuleType("smelt.quant.calibrate")

        def _fake_sq(act_absmax: np.ndarray, w_absmax: np.ndarray, alpha: float = 0.5, eps: float = 1e-5) -> np.ndarray:
            calls.append("smoothquant")
            return np.clip(np.power(np.maximum(act_absmax, eps), alpha) / np.power(np.maximum(w_absmax, eps), 1.0 - alpha), 1e-2, 1e2)

        def _fake_gptaq(w: np.ndarray, hessian: np.ndarray | None = None):
            calls.append("mxfp4_gptaq")
            return quantize_mxfp4(w)

        def _fake_pqa8(w: np.ndarray, hessian: np.ndarray | None = None, group_size: int = 128):
            calls.append("pqa8_calibrated")
            return quantize_pqa8(w, group_size=group_size)

        fake_cal.compute_smoothquant_scales = _fake_sq  # type: ignore[attr-defined]
        fake_cal.quantize_mxfp4_gptaq = _fake_gptaq  # type: ignore[attr-defined]
        fake_cal.quantize_pqa8_calibrated = _fake_pqa8  # type: ignore[attr-defined]
        fake_quant.calibrate = fake_cal  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "smelt.quant", fake_quant)
        monkeypatch.setitem(sys.modules, "smelt.quant.calibrate", fake_cal)

    export_stage0_ingot(
        output_path=tmp_path / "delegated_mxfp4.safetensors",
        arm_name="mxfp4",
        calibration_preset="superalloy-mxfp4",
        calibration_tokens=calib_toks[:16],
        config=cfg,
        num_kv_pages=8,
        max_scratch_tokens=32,
    )
    export_stage0_ingot(
        output_path=tmp_path / "delegated_pqa8.safetensors",
        arm_name="pqa8",
        calibration_preset="superalloy-w4a8",
        calibration_tokens=calib_toks[:16],
        config=cfg,
        num_kv_pages=8,
        max_scratch_tokens=32,
    )
    assert "mxfp4_gptaq" in calls
    assert "smoothquant" in calls
    assert "pqa8_calibrated" in calls


def test_qwen3_5_gdn_geometry_registry_and_state_precision_law() -> None:
    g = QWEN3_5_4B_HYBRID_GEOMETRY
    assert g.num_hidden_layers == 32
    assert g.num_gdn_layers == 24
    assert g.num_gqa_layers == 8
    assert g.hidden_size == 2560
    assert g.head_dim == 128
    assert g.state_shape == (16, 128, 128)
    assert g.state_precision in ("fp32", "bf16")
    # 3:1 cadence: layers 0,1,2 are GDN; layer 3 is GQA
    assert [g.is_gdn_layer(i) for i in range(8)] == [True, True, True, False, True, True, True, False]

    # S_t precision law enforced at config construction time.
    with pytest.raises(ValueError, match="BF16 or FP32"):
        Qwen35GdnConfig(state_precision="fp4")
    with pytest.raises(ValueError, match="BF16 or FP32"):
        Qwen35GdnConfig(state_precision="int8")

    # Registry lookup & config matching.
    rec = get_recipe("qwen3_5_gdn")
    assert rec is QWEN3_5_GDN_RECIPE
    assert match_recipe_for_config({"model_type": "qwen3_5"}) is QWEN3_5_GDN_RECIPE
    assert match_recipe_for_config({"architectures": ["Qwen3_5ForCausalLM"]}) is QWEN3_5_GDN_RECIPE

    # Run GDN S_t precision law verifier: 4-bit weights + BF16/FP32 S_t + 4o6kv PASS vs 4-bit S_t collapse!
    report = verify_gdn_state_precision_law(seq_len=128, seed=20261216)
    assert report.law_verified is True
    assert report.num_gdn_layers == 3 and report.num_gqa_layers == 1
    assert report.mxfp4_bf16_state_4o6kv.mean_kl < 0.015
    assert report.pqa8_fp32_state_4o6kv.mean_kl < 0.015
    assert report.bf16_state_only.state_rel_l2 < 0.05
    assert report.fp32_weights_fp4_state_collapse.state_rel_l2 > 0.35
    assert report.state_collapse_ratio_vs_bf16 > 10.0


def test_qualify_rung0_real_week2_shootout_mode(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script_path = Path(__file__).resolve().parent.parent / "qualify" / "qualify_rung0_real.py"
    spec = importlib.util.spec_from_file_location("qualify_rung0_real_w2", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Use native 4o6kv if sibling grain kernels have landed, else fp8 so all 7 shootout arms run live on GPU right now.
    kv_arg = "auto" if _grain_has_4o6kv_kernels() else "fp8"
    receipt_path = tmp_path / "week2_shootout_smoke.json"
    rc = mod.main(
        [
            "--synthetic-smoke",
            "--shootout",
            "--kv-precision",
            kv_arg,
            "--eval-tokens",
            "32",
            "--receipt-path",
            str(receipt_path),
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "| arm | kv | cal |" in stdout
    assert "A0_bf16" in stdout
    assert "A2_mxfp8_ctrl" in stdout
    assert "A6_pqa8_cal" in stdout

    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["shootout"] is True
    assert receipt["smoke_passed"] is True
    assert receipt["arms_evaluated"] == [
        "A0_bf16",
        "A1_int8_cal",
        "A2_mxfp8_ctrl",
        "A3_mxfp4_rtn",
        "A4_mxfp4_cal",
        "A5_qa8_rtn",
        "A6_pqa8_cal",
    ]
    assert receipt["arms"]["A2_mxfp8_ctrl"]["is_negative_control"] is True
    assert receipt["arms"]["A1_int8_cal"]["calibration_preset"] == "superalloy-int8"
    assert receipt["arms"]["A4_mxfp4_cal"]["calibration_preset"] == "superalloy-mxfp4"
    assert receipt["arms"]["A6_pqa8_cal"]["calibration_preset"] == "superalloy-w4a8"
    for label, entry in receipt["arms"].items():
        assert entry["prefill_ms"] > 0.0, f"{label} missing prefill_ms"
        assert entry["c1_decode_tok_s"] > 0.0
        assert entry["mean_kl"] < 0.015
