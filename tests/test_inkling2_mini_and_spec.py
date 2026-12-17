"""Milestone M3 tests for Rung 3 ``inkling2_mini`` & Rung 2 ``qwen4_moe`` real-checkpoint + MTP/DFlash2."""

from __future__ import annotations

import importlib.util
import json
import shutil
import socket
import struct
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.numpy import save_file

from alloys.recipes.inkling2_mini import (
    INKLING2_MINI_GEOMETRY,
    INKLING2_MINI_RECIPE,
    PROGRAM_KIND_SPECULATIVE,
    RUNG3_M5PRO_RESIDENCY_LIMIT_BYTES,
    RUNG3_RING_VERIFY_ENTRIES,
    DFlash2Weights,
    Inkling2MiniMetalRunner,
    Inkling2MtpWeights,
    RotatedRingVerifyLayout,
    RotatedRingVerifyState,
    build_inkling2_cache_geometry,
    build_inkling2_continuation_layout,
    build_inkling2_program_catalog,
    build_prepared_artifacts,
    dflash2_score_shortlist,
    estimate_inkling2_memory_budget,
    export_inkling2_mini_ingot,
    has_inkling2_m3_grain_kernels,
    make_seeded_inkling2_dflash2_reference,
    make_seeded_inkling2_mtp_reference,
    make_seeded_inkling2_reference,
    make_seeded_inkling2_smoke_config,
    validate_inkling2_dflash2_checkpoint,
    validate_inkling2_dflash2_config,
    validate_inkling2_mini_checkpoint,
    validate_inkling2_mini_config,
    verify_and_commit_rotated_ring,
)
from alloys.recipes.qwen3_dense.validation import ConfigValidationError
from alloys.recipes.qwen4_moe import (
    QWEN4_35B_A3B_GEOMETRY,
    QWEN4_DFLASH2_DEFAULT,
    QWEN4_MTP_DEFAULT,
    Qwen4MoeConfig,
    estimate_qwen4_memory_budget,
    export_qwen4_moe_ingot,
    make_seeded_qwen4_dflash2_reference,
    make_seeded_qwen4_moe_reference,
    make_seeded_qwen4_mtp_reference,
    validate_qwen4_dflash2_checkpoint,
    validate_qwen4_dflash2_config,
    validate_qwen4_moe_config,
    validate_qwen4_nvfp4_checkpoint,
)


def _load_qualify_rung3_module() -> object:
    driver_path = Path(__file__).resolve().parent.parent / "qualify" / "qualify_rung3_inkling2.py"
    spec = importlib.util.spec_from_file_location("qualify_rung3_inkling2", str(driver_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_inkling2_mini_geometry_residency_and_plan_artifacts() -> None:
    cfg = INKLING2_MINI_GEOMETRY
    assert cfg.num_hidden_layers == 24
    assert cfg.num_logical_layers == 48
    assert cfg.hidden_size == 2304
    assert cfg.num_attention_heads == 24
    assert cfg.num_key_value_heads == 8
    assert cfg.head_dim == 128
    assert cfg.d_rel == 16
    assert cfg.rel_extent == 1024
    assert cfg.local_layer_ids == (0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22)
    assert cfg.sconv_kernel_size == 4
    assert cfg.vocab_size == 201_024
    assert cfg.unpadded_vocab_size == 200_058
    assert cfg.final_logit_softcapping == 30.0
    assert cfg.qk_l2_clip_threshold == pytest.approx(22.627416997969522)
    assert cfg.rel_l2_clip_threshold == 8.0
    assert cfg.use_value_norm_no_gamma is True
    assert cfg.log_scaling_n_floor == 8192
    assert cfg.log_scaling_alpha == 0.1
    assert cfg.eos_token_id == 200_006
    assert cfg.mtp_config.num_hidden_layers == 3
    assert cfg.mtp_config.block_size == 8
    assert cfg.mtp_config.markov_rank == 256
    assert cfg.mtp_config.markov_head_type == "rnn_hidden"
    assert cfg.mtp_config.target_layer_ids == (5, 23, 41, 48)
    assert cfg.dflash2_config.num_hidden_layers == 5
    assert cfg.dflash2_config.block_size == 8
    assert cfg.dflash2_config.mask_token_id == 200_056
    assert cfg.dflash2_config.target_layer_ids == (5, 23, 41, 48)
    assert cfg.dflash2_config.selector_rank == 256
    assert cfg.dflash2_config.selector_top_k == 16
    assert cfg.dflash2_config.final_logit_softcapping == 30.0
    assert cfg.dflash2_config.selector_softcap_mode == "after_correction"
    assert cfg.dflash2_config.embed_norm is True

    # Verify canonical residency <= 36 GiB across none, mtp, and dflash2 on M5 Pro!
    for spec_mode in ("none", "mtp", "dflash2"):
        for arm_name in ("nvfp4", "mxfp4", "pqa8"):
            b = estimate_inkling2_memory_budget(arm_name, cfg, speculative_method=spec_mode, kv_tokens=16_384)
            assert b.total_serving_bytes <= RUNG3_M5PRO_RESIDENCY_LIMIT_BYTES, (
                f"{arm_name}/{spec_mode} exceeded 36 GiB: {b.total_serving_gib:.3f} GiB"
            )
            assert b.fits_m5pro_36gib_ceiling

    # Verify build_prepared_artifacts (used by `alloys plan --recipe inkling2_mini`)
    artifacts = build_prepared_artifacts(arm_name="nvfp4")
    assert artifacts.inspection_summary["all_speculative_modes_fit_36gib"] is True
    assert artifacts.inspection_summary["logical_layers"] == 48
    assert artifacts.inspection_summary["ring_verify_entries"] == RUNG3_RING_VERIFY_ENTRIES
    assert INKLING2_MINI_RECIPE.is_implemented

    # Verify cache geometry (8 global paged KV visits; 40 local sliding-window visits live in ContinuationPool!)
    kv_geo = build_inkling2_cache_geometry("4o6", cfg, speculative_method="dflash2")
    assert kv_geo.num_kv_layers == 8
    cont = build_inkling2_continuation_layout(cfg, speculative_method="dflash2")
    assert cont.region_by_name("ring_verify_meta").size_bytes > 0
    progs = build_inkling2_program_catalog(speculative_method="dflash2")
    assert any(p.kind.value == "speculative" and p.draft_tokens == 7 for p in progs)

    # Ring layout wraparound arithmetic (#120)
    layout = RotatedRingVerifyLayout(ring_entries=10, max_draft_tokens=7, verify_width=8)
    assert layout.candidate_slots(8, 4) == (8, 9, 0, 1)
    assert layout.advance_head(8, 4) == 2


def test_inkling2_looped_core_dflash2_mtp_and_ring_verify_reference() -> None:
    cfg = make_seeded_inkling2_smoke_config()
    assert cfg.num_hidden_layers == 6
    assert cfg.num_logical_layers == 10  # 2 entry + 2*3 middle cycle + 2 exit
    ref = make_seeded_inkling2_reference(cfg, seed=20261216, dtype=torch.float64)
    tokens = torch.tensor([3, 7, 11, 5], dtype=torch.long)
    positions = torch.arange(4, dtype=torch.long)

    # Full looped-core forward with taps
    tap_ids = cfg.dflash2_config.target_layer_ids
    logits, final_h, taps, kv_cache, sconv_hist = ref.forward(tokens, positions, tap_layer_ids=tap_ids)
    assert logits.shape == (4, cfg.vocab_size)
    assert final_h.shape == (4, cfg.hidden_size)
    assert set(taps.keys()) == set(tap_ids)
    # Softcap 30 + unpadded vocab -inf masking
    assert torch.all(torch.isneginf(logits[:, cfg.unpadded_vocab_size :]))
    valid_logits = logits[:, : cfg.unpadded_vocab_size]
    assert torch.all(torch.isfinite(valid_logits))
    assert float(torch.max(torch.abs(valid_logits)).item()) <= cfg.final_logit_softcapping + 1e-9

    # Single-token incremental decode matches full-sequence logits identically!
    logits_full5, _, _, _, _ = ref.forward(
        torch.tensor([3, 7, 11, 5, 9], dtype=torch.long),
        torch.arange(5, dtype=torch.long),
    )
    logits_step5, _, _, _, _ = ref.forward(
        torch.tensor([9], dtype=torch.long),
        torch.tensor([4], dtype=torch.long),
        kv_cache_in=kv_cache,
        sconv_histories_in=sconv_hist,
    )
    assert float(
        torch.max(
            torch.abs(
                logits_full5[-1, : cfg.unpadded_vocab_size]
                - logits_step5[0, : cfg.unpadded_vocab_size]
            )
        ).item()
    ) < 1e-10

    # DFlash2: embed_norm=ON vs OFF divergence + post_softcap -inf preservation + valid_vocab
    df_ref = make_seeded_inkling2_dflash2_reference(ref, seed=20261218)
    ctx_taps = torch.stack([taps[tid] for tid in tap_ids], dim=1)
    toks_on, cand_on, sc_on = df_ref.propose_block(5, 3, ctx_taps, positions, apply_embed_norm=True)
    toks_off, _, sc_off = df_ref.propose_block(5, 3, ctx_taps, positions, apply_embed_norm=False)
    assert len(toks_on) == cfg.dflash2_config.block_size - 1
    assert all(0 <= t < cfg.unpadded_vocab_size for t in toks_on)
    fin = torch.isfinite(sc_on) & torch.isfinite(sc_off)
    assert float(torch.max(torch.abs(sc_on[fin] - sc_off[fin])).item()) > 1e-6 or toks_on != toks_off

    # post_softcap -inf preservation: masked unary -inf and out-of-range IDs MUST stay -inf (never -30.0!)
    k_sel = cfg.dflash2_config.selector_top_k
    cids = torch.arange(k_sel, dtype=torch.long)
    cids[-1] = cfg.unpadded_vocab_size + 3
    unary = torch.linspace(-40.0, 40.0, k_sel, dtype=torch.float64)
    unary[-2] = float("-inf")
    sel_feat = torch.nn.functional.linear(taps[tap_ids[-1]][-1], df_ref.weights.selector_hidden_proj)
    scored = dflash2_score_shortlist(
        unary,
        cids,
        5,
        sel_feat,
        df_ref.weights.predecessor_codebook,
        df_ref.weights.successor_codebook,
        valid_vocab_size=cfg.unpadded_vocab_size,
        final_logit_softcapping=30.0,
        selector_softcap_mode="after_correction",
    )
    assert torch.isneginf(scored[-1]) and torch.isneginf(scored[-2])
    assert not torch.any(torch.isnan(scored))
    assert float(torch.max(torch.abs(scored[:-2])).item()) <= 30.0 + 1e-9

    # Native MTP / DSpark 3-layer + Markov rnn_hidden reference
    mtp_ref = make_seeded_inkling2_mtp_reference(ref, seed=20261217)
    mtp_toks, mtp_logits = mtp_ref.propose_block(5, 3, ctx_taps, positions)
    assert len(mtp_toks) == cfg.mtp_config.block_size - 1
    assert all(0 <= t < cfg.unpadded_vocab_size for t in mtp_toks)
    assert torch.all(torch.isneginf(mtp_logits[:, cfg.unpadded_vocab_size :]))

    # 10-entry rotated ring verify wraparound (head=8 + 4 -> 2) greedy AND stochastic rejection sampling
    tlog = torch.full((8, cfg.vocab_size), -10.0, dtype=torch.float64)
    for i, tok in enumerate([10, 20, 30, 99, 50, 60, 70, 80]):
        tlog[i, tok] = 10.0
    ring_g = RotatedRingVerifyState(ring_entries=10, head=8)
    res_g = verify_and_commit_rotated_ring(
        ring_g,
        draft_tokens=[10, 20, 30, 40, 50, 60, 70],
        target_logits=tlog,
        temperature=0.0,
        valid_vocab_size=cfg.unpadded_vocab_size,
    )
    assert res_g.old_head == 8
    assert res_g.accepted_drafts == 3
    assert res_g.emitted_tokens == (10, 20, 30, 99)
    assert res_g.new_head == 2
    assert ring_g.head == 2

    # Stochastic rejection sampling: high p_target/p_draft accepts first 2, rejects 3rd (u=0.99 > p/q)
    draft_probs = torch.full((7, cfg.vocab_size), 1e-6, dtype=torch.float64)
    draft_probs[:, 10] = 0.5
    draft_probs[:, 20] = 0.5
    draft_probs[:, 30] = 0.99
    draft_probs = draft_probs / draft_probs.sum(dim=-1, keepdim=True)
    tlog_s = torch.full((8, cfg.vocab_size), -8.0, dtype=torch.float64)
    tlog_s[0, 10] = 8.0
    tlog_s[1, 20] = 8.0
    tlog_s[2, 77] = 8.0  # target prefers 77 while draft proposes 30
    ring_s = RotatedRingVerifyState(ring_entries=10, head=9)
    res_s = verify_and_commit_rotated_ring(
        ring_s,
        draft_tokens=[10, 20, 30, 40, 50, 60, 70],
        target_logits=tlog_s,
        draft_probs=draft_probs,
        temperature=1.0,
        uniform_draws=[0.1, 0.1, 0.99, 0.5, 0.5, 0.5, 0.5],
        valid_vocab_size=cfg.unpadded_vocab_size,
    )
    assert res_s.accepted_drafts == 2
    assert res_s.emitted_tokens == (10, 20, 77)
    assert res_s.new_head == 2  # (9 + 3) % 10 == 2


def test_inkling2_and_qwen4_checkpoint_validators_synthetic_and_cached(tmp_path: Path) -> None:
    # 1. Synthetic Inkling-2-Mini DFlash2 validator: reject missing embed_norm or invalid target_layer_ids
    bad_df_cfg = {
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": 2304,
        "num_hidden_layers": 5,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "intermediate_size": 6912,
        "vocab_size": 201024,
        "dflash_config": {
            "block_size": 8,
            "mask_token_id": 200056,
            "target_layer_ids": [5, 23, 41, 99],  # out of range for 48 logical layers!
            "selector_rank": 256,
            "selector_top_k": 16,
            "final_logit_softcapping": 30.0,
            "selector_softcap_mode": "after_correction",
        },
    }
    with pytest.raises(ConfigValidationError):
        validate_inkling2_dflash2_config(bad_df_cfg, target_config=INKLING2_MINI_GEOMETRY)

    # 2. Synthetic Qwen4 nested text_config + RadixArk DFlash2 fixture validation
    q4_nested = {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {
            "num_hidden_layers": 4,
            "hidden_size": 256,
            "moe_intermediate_size": 128,
            "shared_expert_intermediate_size": 128,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "hc_count": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 64,
            "linear_value_head_dim": 64,
            "linear_conv_kernel_dim": 4,
            "mamba_ssm_dtype": "float32",
            "ngram_vocab_size_base": 256,
            "ple_embed_dim": 256,
            "ple_layer_ids": [2],
            "vocab_size": 512,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        },
    }
    q4_cfg = validate_qwen4_moe_config(q4_nested, context_limit=512, page_tokens=16)
    assert q4_cfg.num_gdn_layers == 3 and q4_cfg.num_qsa_layers == 1
    assert q4_cfg.gdn_state_precision == "fp32"

    # Build a tiny synthetic Qwen4-DFlash2 draft fixture and validate it end-to-end
    df_dir = tmp_path / "qwen4_dflash2_fixture"
    df_dir.mkdir()
    (df_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["DFlash2DraftModel"],
                "hidden_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "intermediate_size": 512,
                "vocab_size": 512,
                "dflash_config": {
                    "block_size": 8,
                    "mask_token_id": 500,
                    "target_layer_ids": [0, 1, 2, 3],
                    "selector_rank": 32,
                    "selector_top_k": 16,
                    "final_logit_softcapping": None,
                },
            }
        ),
        encoding="utf-8",
    )
    tensors: dict[str, np.ndarray] = {
        "fc.weight": np.zeros((256, 4 * 256), dtype=np.float32),
        "hidden_norm.weight": np.ones((256,), dtype=np.float32),
        "norm.weight": np.ones((256,), dtype=np.float32),
        "candidate_selector.hidden_projection.weight": np.zeros((32, 256), dtype=np.float32),
        "candidate_selector.predecessor_codebook": np.zeros((512, 32), dtype=np.float32),
        "candidate_selector.successor_codebook": np.zeros((512, 32), dtype=np.float32),
    }
    for l_idx in range(2):
        for suf, sh in (
            ("self_attn.q_proj.weight", (256, 256)),
            ("self_attn.k_proj.weight", (128, 256)),
            ("self_attn.v_proj.weight", (128, 256)),
            ("self_attn.o_proj.weight", (256, 256)),
            ("mlp.gate_proj.weight", (512, 256)),
            ("mlp.up_proj.weight", (512, 256)),
            ("mlp.down_proj.weight", (256, 512)),
        ):
            tensors[f"layers.{l_idx}.{suf}"] = np.zeros(sh, dtype=np.float32)
    save_file(tensors, str(df_dir / "model.safetensors"))
    v_df = validate_qwen4_dflash2_checkpoint(df_dir, target_config=q4_cfg)
    assert v_df.config.block_size == 8
    assert v_df.config.mask_token_id == 500
    assert v_df.config.final_logit_softcapping is None

    # 3. Validate real local cached checkpoints if present on this machine (metadata only, instant!)
    cache_root = Path("/Users/jg/.cache/superalloy/models")
    if (cache_root / "Inkling-2-Mini" / "config.json").is_file():
        v_ink = validate_inkling2_mini_checkpoint(cache_root / "Inkling-2-Mini", require_shards_present=False)
        assert v_ink.config.num_hidden_layers == 24
        assert v_ink.config.num_logical_layers == 48
        assert v_ink.has_mtp_sidecar is True
    if (cache_root / "Inkling-2-Mini-DFlash2" / "config.json").is_file():
        v_ink_df = validate_inkling2_dflash2_checkpoint(
            cache_root / "Inkling-2-Mini-DFlash2", target_config=INKLING2_MINI_GEOMETRY
        )
        assert v_ink_df.config.embed_norm is True
        assert v_ink_df.config.target_layer_ids == (5, 23, 41, 48)
    if (cache_root / "Qwen4-35B-A3B-NVFP4" / "config.json").is_file():
        v_q4 = validate_qwen4_nvfp4_checkpoint(cache_root / "Qwen4-35B-A3B-NVFP4", require_shards_present=False)
        assert v_q4.indexed_tensor_count == 124_267
        assert v_q4.num_gdn_layers == 30 and v_q4.num_qsa_layers == 10
        assert v_q4.ple_shard_count == 128
        assert v_q4.has_mtp_weights is True
        if (cache_root / "Qwen4-35B-A3B-Dflash2" / "config.json").is_file():
            v_q4_df = validate_qwen4_dflash2_checkpoint(
                cache_root / "Qwen4-35B-A3B-Dflash2", target_config=v_q4.config
            )
            assert v_q4_df.config.target_layer_ids == (19, 23, 27, 31, 35)
            assert v_q4_df.config.mask_token_id == 248_077


def test_qwen4_speculative_residency_references_and_export(tmp_path: Path) -> None:
    # 1. Canonical Qwen4-35B-A3B SSD PLE residency stays <= 26 GiB across none, mtp, and dflash2!
    assert QWEN4_DFLASH2_DEFAULT.target_layer_ids == (19, 23, 27, 31, 35)
    assert QWEN4_DFLASH2_DEFAULT.mask_token_id == 248_077
    assert QWEN4_MTP_DEFAULT.num_hidden_layers == 1
    for spec_mode in ("none", "mtp", "dflash2"):
        b = estimate_qwen4_memory_budget(
            "nvfp4", QWEN4_35B_A3B_GEOMETRY, ple_mode="ssd", speculative_method=spec_mode
        )
        assert b.fits_ssd_ple_26gib_ceiling, f"Qwen4 SSD+{spec_mode} exceeded 26 GiB: {b.total_serving_gib:.3f}"

    # 2. Qwen4 MTP & DFlash2 FP64 references produce valid 7-token blocks
    cfg = Qwen4MoeConfig(
        num_hidden_layers=4,
        hidden_size=256,
        intermediate_size=128,
        shared_expert_intermediate_size=128,
        num_local_experts=8,
        num_experts_per_tok=2,
        num_hc_streams=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=256,
        num_gdn_heads=4,
        gdn_key_dim=32,
        gdn_value_dim=32,
        ple_vocab_size=64,
        ple_dim=256,
        ple_layer_index=2,
        vocab_size=128,
        context_limit=512,
        page_tokens=16,
        mtp_vision_params=0,
    )
    ref = make_seeded_qwen4_moe_reference(cfg, seed=20261216)
    mtp_ref = make_seeded_qwen4_mtp_reference(ref, seed=20261217)
    df_ref = make_seeded_qwen4_dflash2_reference(ref, num_draft_layers=2, seed=20261218)

    anchor_h = torch.randn((cfg.hidden_size,), dtype=torch.float64)
    mtp_toks, mtp_lg = mtp_ref.draft_block(5, anchor_h, start_position=4)
    assert len(mtp_toks) == 7 and mtp_lg.shape == (7, cfg.vocab_size)

    taps = [torch.randn((3, cfg.hidden_size), dtype=torch.float64) for _ in df_ref.config.target_layer_ids]
    ctx = df_ref.fuse_target_context(taps)
    df_toks, df_lg = df_ref.draft_block(5, ctx, start_position=4)
    assert len(df_toks) == 7 and df_lg.shape == (7, cfg.vocab_size)

    # 3. Export Qwen4 with ple_storage="ssd" + speculative_method="dflash2" (PROGRAM_KIND_SPECULATIVE = 8)
    bundle = export_qwen4_moe_ingot(
        output_path=tmp_path / "qwen4_dflash2_ssd.safetensors",
        arm_name="nvfp4",
        kv_precision="4o6",
        config=cfg,
        weights=ref.weights,
        speculative_method="dflash2",
        ple_storage="ssd",
        num_kv_pages=8,
        num_state_rows=8,
        max_scratch_tokens=16,
    )
    prog_names = [p["name"] for p in bundle.program_bundle["programs"]]
    assert any(n.startswith("prefill_") for n in prog_names)
    assert any(n.startswith("terminal_prefill_") for n in prog_names)
    assert "decode_b1" in prog_names
    assert "speculative_dflash2_b1_d7" in prog_names
    assert bundle.extra_metadata["program_kind_speculative"] == PROGRAM_KIND_SPECULATIVE
    assert Path(bundle.extra_metadata["ple_sidecar_path"]).is_file()


def test_inkling2_live_metal4_gpu_and_qualify_rung3_synthetic_smoke(tmp_path: Path) -> None:
    assert has_inkling2_m3_grain_kernels()
    receipt_file = tmp_path / "m3_rung3_receipt.json"
    qual_mod = _load_qualify_rung3_module()
    receipt = qual_mod.run_rung3_qualification(
        arm_name="bf16",
        speculative_method="dflash2",
        synthetic_smoke=True,
        receipt_path=receipt_file,
        work_dir=tmp_path / "work",
    )
    assert receipt_file.is_file()
    gates = receipt["gates"]
    assert gates["all_passed"] is True, f"M3 synthetic smoke failed: {gates}"
    assert gates["canonical_residency_le_36gib"] is True
    assert gates["looped_core_bf16_gpu_parity"] is True
    assert gates["looped_core_nvfp4_gpu_parity"] is True
    assert gates["ring_verify_10entry_wraparound_cpu"] is True
    assert gates["ring_verify_10entry_wraparound_gpu"] is True
    assert gates["poison_0x7fc0dead_bit_exact"] is True
    assert gates["null_row_zero_immutable"] is True
    assert gates["dflash2_embed_norm_on_vs_off"] is True
    assert gates["dflash2_post_softcap_neginf"] is True
    assert gates["mtp_dspark_reference_parity"] is True
    assert gates["ssd_prefix_restore_under_500ms"] is True

    # Also test exporting inkling2_mini with speculative_method="none" and "mtp"
    cfg = make_seeded_inkling2_smoke_config()
    ref = make_seeded_inkling2_reference(cfg, seed=20261216, dtype=torch.float64)
    for spec_mode in ("none", "mtp"):
        b = export_inkling2_mini_ingot(
            output_path=tmp_path / f"ink2_{spec_mode}.safetensors",
            arm_name="bf16",
            speculative_method=spec_mode,
            config=cfg,
            reference_model=ref,
            max_active=2,
            kv_cap=64,
            num_state_rows=6,
            max_scratch_tokens=16,
        )
        pnames = [p["name"] for p in b.program_bundle["programs"]]
        assert "prefill_16" in pnames and "terminal_prefill_16" in pnames and "decode_b1" in pnames
        if spec_mode == "mtp":
            assert "speculative_mtp_b1_d7" in pnames
        else:
            assert not any(n.startswith("speculative_") for n in pnames)
        runner = Inkling2MiniMetalRunner(b)
        lg, _ = runner.run_decode(3, 0, state_slot=1)
        assert lg.shape == (1, cfg.vocab_size)
        assert np.all(np.isneginf(lg[:, cfg.unpadded_vocab_size :]))


_DEFAULT_SUPERALLOY_BIN = Path("/Users/jg/Code/superalloy/superalloy-cli/target/release/superalloy")


def _resolve_superalloy_bin() -> str:
    exe = shutil.which("superalloy")
    if exe is None and _DEFAULT_SUPERALLOY_BIN.is_file():
        exe = str(_DEFAULT_SUPERALLOY_BIN)
    assert exe is not None, "superalloy CLI binary must be built for live E2E tests"
    return exe


def _serve_and_query_live(
    ingot_path: Path,
    requests_spec: list[dict[str, object]],
    *,
    startup_timeout_s: float = 30.0,
) -> tuple[list[dict[str, object]], dict[str, float]]:
    """Boot ``superalloy run <ingot>``, issue ``/v1/chat/completions`` requests, and scrape ``/metrics``."""
    exe = _resolve_superalloy_bin()
    trust = ingot_path / "publisher.json" if ingot_path.is_dir() else ingot_path.with_suffix(".publisher.json")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])
    base_url = f"http://127.0.0.1:{port}"
    with subprocess.Popen(
        [
            exe,
            "run",
            str(ingot_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--min-cached-tokens-per-active",
            "32",
            "--kv-cache-limit",
            "concurrency",
            "--trust-file",
            str(trust),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as proc:
        try:
            deadline = time.monotonic() + startup_timeout_s
            ready = False
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    err_txt = proc.stderr.read() if proc.stderr is not None else ""
                    raise RuntimeError(f"superalloy run exited early ({proc.returncode}): {err_txt[-1000:]}")
                try:
                    with urllib.request.urlopen(f"{base_url}/health", timeout=1.0) as resp:
                        if resp.status == 200:
                            ready = True
                            break
                except (urllib.error.URLError, TimeoutError, OSError):
                    time.sleep(0.1)
            assert ready, "superalloy run did not become healthy before timeout"

            responses: list[dict[str, object]] = []
            for payload in requests_spec:
                req = urllib.request.Request(
                    f"{base_url}/v1/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=30.0) as resp:
                    assert resp.status == 200
                    responses.append(json.loads(resp.read().decode("utf-8")))

            metrics_map: dict[str, float] = {}
            with urllib.request.urlopen(f"{base_url}/metrics", timeout=5.0) as mresp:
                for line in mresp.read().decode("utf-8", errors="replace").splitlines():
                    if line and not line.startswith("#"):
                        parts = line.split()
                        if len(parts) == 2:
                            try:
                                metrics_map[parts[0]] = float(parts[1])
                            except ValueError:
                                pass
            return responses, metrics_map
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)


def test_inkling2_gpu_draft_parity_and_live_superalloy_speculative_e2e(tmp_path: Path) -> None:
    """Verify exact GPU draft parity AND live ``superalloy run`` lossless multi-token MTP & DFlash2."""
    cfg = make_seeded_inkling2_smoke_config()

    # 1. Exact CPU FP64 vs Metal 4 GPU draft parity for both MTP and DFlash2 (with target tap capture!)
    ref_parity = make_seeded_inkling2_reference(cfg, seed=20261216, dtype=torch.float64)
    mtp_ref_p = make_seeded_inkling2_mtp_reference(ref_parity, seed=20261217)
    df_ref_p = make_seeded_inkling2_dflash2_reference(ref_parity, seed=20261218)
    prompt_toks = [3, 7, 11, 5]
    prompt_pos = [0, 1, 2, 3]
    with torch.no_grad():
        _, _, taps_p, _, _ = ref_parity.forward(
            torch.tensor(prompt_toks, dtype=torch.long),
            torch.tensor(prompt_pos, dtype=torch.long),
            tap_layer_ids=cfg.dflash2_config.target_layer_ids,
        )
        ctx_taps_p = torch.stack([taps_p[tid] for tid in cfg.dflash2_config.target_layer_ids], dim=1)
        cpu_mtp_toks, _ = mtp_ref_p.propose_block(9, 4, ctx_taps_p, torch.tensor(prompt_pos, dtype=torch.long))
        cpu_df_toks, _, _ = df_ref_p.propose_block(9, 4, ctx_taps_p, torch.tensor(prompt_pos, dtype=torch.long))

    for mode, cpu_toks, mw_p, dw_p in (
        ("mtp", cpu_mtp_toks, mtp_ref_p.weights, None),
        ("dflash2", cpu_df_toks, None, df_ref_p.weights),
    ):
        b_p = export_inkling2_mini_ingot(
            output_path=tmp_path / f"parity_{mode}.safetensors",
            arm_name="bf16",
            speculative_method=mode,
            config=cfg,
            reference_model=ref_parity,
            mtp_weights=mw_p,
            dflash2_weights=dw_p,
            max_active=2,
            kv_cap=64,
            num_state_rows=6,
            max_scratch_tokens=16,
        )
        # Verify real multi-token speculative program is wired (not a decode_b1 alias!)
        progs_map = {p["name"]: p["ops"] for p in b_p.program_bundle["programs"]}
        spec_name = f"speculative_{mode}_b1_d7"
        assert len(progs_map[spec_name]) > len(progs_map["decode_b1"])
        idx_to_label = {idx: s["archive_label"] for idx, s in enumerate(b_p.pipelines)}
        # Verify fixed philox_sample_f32 & completion_finalize_abi6 bindings + ink2_commit_forge_step
        dec_ops = progs_map["decode_b1"]
        philox_op = next(op for op in dec_ops if idx_to_label[op["pipeline_idx"]] == "philox_sample_f32")
        ph_bufs = {b["slot"]: b["allocation_id"] for b in philox_op["bindings"]}
        assert ph_bufs[3] == b_p.alloc_ids["abi.sampling_cfgs"]
        assert ph_bufs[4] == b_p.alloc_ids["abi.rng_seeds"]
        assert ph_bufs[5] == b_p.alloc_ids["abi.rng_counters"]
        cfin_op = next(op for op in dec_ops if idx_to_label[op["pipeline_idx"]] == "completion_finalize_abi6")
        cf_bufs = {b["slot"]: b["allocation_id"] for b in cfin_op["bindings"]}
        assert cf_bufs[0] == b_p.alloc_ids["abi.completion_inputs"]
        assert cf_bufs[1] == b_p.alloc_ids["abi.sampled_tokens"]
        assert cf_bufs[2] == b_p.alloc_ids["abi.sample_errors"]
        assert any(idx_to_label[op["pipeline_idx"]] == "ink2_commit_forge_step" for op in dec_ops)

        runner = Inkling2MiniMetalRunner(b_p)
        aid = runner.alloc_ids
        runner.replay.write_buffer(aid["abi.request_slots"], np.array([1, 0], dtype=np.int32).tobytes(), 0)
        runner.replay.write_buffer(aid["abi.request_gens"], np.array([1, 0], dtype=np.int64).tobytes(), 0)
        runner.replay.write_buffer(aid["abi.query_lengths"], np.array([4, 0], dtype=np.int32).tobytes(), 0)
        runner.replay.write_buffer(aid["abi.prompt_tokens"], np.array(prompt_toks + [0] * 12, dtype=np.int32).tobytes(), 0)
        runner.replay.write_buffer(aid["abi.prompt_positions"], np.array(prompt_pos + [-1] * 12, dtype=np.int32).tobytes(), 0)
        runner.replay.write_buffer(aid["abi.consumed_tokens"], np.array([0, 0], dtype=np.int64).tobytes(), 0)
        runner.replay.write_buffer(aid["abi.grammar_mask"], bytes([0xFF] * 64), 0)
        runner.replay.write_buffer(
            aid["abi.sampling_params"], struct.pack("<6f2I", 0.01, 1.0, 0.0, 1.0, 0.0, 0.0, 0, 24), 0
        )
        runner.replay.replay_program(runner._prog_ops["terminal_prefill_16"], True)

        runner.replay.write_buffer(aid["abi.decode_tokens"], np.array([9, 0], dtype=np.int32).tobytes(), 0)
        runner.replay.write_buffer(aid["abi.decode_positions"], np.array([4, -1], dtype=np.int32).tobytes(), 0)
        runner.replay.write_buffer(aid["abi.consumed_tokens"], np.array([4, 0], dtype=np.int64).tobytes(), 0)
        runner.replay.write_buffer(aid["abi.spec_prefix_limit"], np.array([8, 0], dtype=np.int32).tobytes(), 0)
        runner.replay.replay_program(runner._prog_ops[spec_name], True)
        gpu_toks = np.frombuffer(runner.replay.read_buffer(aid["ring.draft_tokens"], 0, 7 * 4), dtype=np.int32).tolist()
        assert gpu_toks == cpu_toks, f"{mode} GPU draft mismatch: gpu={gpu_toks} vs cpu={cpu_toks}"
        assert runner.verify_null_row_zero()

    # 2. Live `superalloy run` E2E: cyclic non-constant 8-token target ('A'..'H')
    ref = make_seeded_inkling2_reference(cfg, seed=20261216, dtype=torch.float32)
    cycle = list(range(65, 73))  # 'A'..'H'
    with torch.no_grad():
        e = ref.weights.embed_weight
        u = ref.weights.unembed_weight
        e.mul_(0.05)
        u.mul_(0.05)
        e[:, 12] = 0.6
        for i, tok in enumerate(cycle):
            e[tok, i] = 2.5
            nxt = cycle[(i + 1) % len(cycle)]
            u[nxt, i] = 4.0
            u[nxt, 12] = 1.5
        for lw in ref.weights.layers:
            lw.wo_ud.mul_(0.05)
            lw.w2_down.mul_(0.05)

    chat_req = {
        "model": "thinkingmachines/Inkling-2-Mini",
        "messages": [{"role": "user", "content": "Test multi-chunk prefill and speculative decode"}],
        "max_tokens": 24,
        "temperature": 0.01,
    }

    # 2a. Baseline `none` over live `superalloy run` (finishes cleanly at max_tokens=24, no infinite loop!)
    b_none = export_inkling2_mini_ingot(
        output_path=tmp_path / "live_none.safetensors",
        arm_name="bf16",
        speculative_method="none",
        config=cfg,
        reference_model=ref,
        max_active=2,
        kv_cap=128,
        num_state_rows=6,
        max_scratch_tokens=16,
    )
    res_none, met_none = _serve_and_query_live(b_none.ingot_path, [chat_req])
    choice_none = res_none[0]["choices"][0]
    text_none = str(choice_none["message"]["content"])
    assert len(text_none) == 24
    assert len(set(text_none)) >= 4, f"Expected varying non-constant token sequence, got {text_none!r}"
    assert choice_none["finish_reason"] == "length"
    assert res_none[0]["usage"]["completion_tokens"] == 24
    assert res_none[0]["usage"]["prompt_tokens"] > 16  # exercised multi-chunk Prefill -> TerminalPrefill!
    assert met_none.get("superalloy_speculative_steps_total", 0.0) == 0.0

    # Extract observed target transitions to build self-consistent MTP & DFlash2 draft weights
    toks_none = list(text_none.encode("ascii"))
    transitions: dict[int, int] = {}
    for a, b_tok in zip(toks_none[:-1], toks_none[1:]):
        transitions.setdefault(a, b_tok)

    # 2b. Uncalibrated seeded MTP & DFlash2: 100% lossless greedy equivalence even under draft rejection!
    for mode in ("mtp", "dflash2"):
        b_u = export_inkling2_mini_ingot(
            output_path=tmp_path / f"live_{mode}_uncal.safetensors",
            arm_name="bf16",
            speculative_method=mode,
            config=cfg,
            reference_model=ref,
            max_active=2,
            kv_cap=128,
            num_state_rows=6,
            max_scratch_tokens=16,
        )
        res_u, met_u = _serve_and_query_live(b_u.ingot_path, [chat_req])
        assert res_u[0]["choices"][0]["message"]["content"] == text_none
        assert res_u[0]["choices"][0]["finish_reason"] == "length"
        assert met_u.get("superalloy_speculative_steps_total", 0.0) > 0.0

    # 2c. Self-consistent calibrated MTP: 100% lossless greedy match + alpha > 1.5 over live /metrics!
    mtp_base = make_seeded_inkling2_mtp_reference(ref, seed=99).weights
    h_dim, r_dim, v_dim = cfg.hidden_size, cfg.mtp_config.markov_rank, cfg.vocab_size
    markov_w1 = torch.zeros((v_dim, r_dim), dtype=torch.float32)
    rnn_proj_w = torch.zeros((3 * r_dim, 2 * h_dim + 2 * r_dim), dtype=torch.float32)
    rnn_proj_b = torch.zeros((3 * r_dim,), dtype=torch.float32)
    hidden_out_w = torch.zeros((h_dim, r_dim), dtype=torch.float32)
    hidden_out_b = torch.zeros((h_dim,), dtype=torch.float32)
    for i, (prev_t, next_t) in enumerate(transitions.items()):
        markov_w1[prev_t, i] = 1.0
        rnn_proj_w[2 * r_dim + i, r_dim + i] = 12.0
        hidden_out_w[(cycle.index(next_t) - 1) % len(cycle), i] = 10.0
    cal_mtp = Inkling2MtpWeights(
        fuse_weight=mtp_base.fuse_weight,
        mask_embed=mtp_base.mask_embed,
        norm=mtp_base.norm,
        layers=mtp_base.layers,
        markov_dflare_norm=mtp_base.markov_dflare_norm,
        markov_w1=markov_w1,
        rnn_proj_weight=rnn_proj_w,
        rnn_proj_bias=rnn_proj_b,
        hidden_out_weight=hidden_out_w,
        hidden_out_bias=hidden_out_b,
    )
    b_mtp = export_inkling2_mini_ingot(
        output_path=tmp_path / "live_mtp_cal.safetensors",
        arm_name="bf16",
        speculative_method="mtp",
        config=cfg,
        reference_model=ref,
        mtp_weights=cal_mtp,
        max_active=2,
        kv_cap=128,
        num_state_rows=6,
        max_scratch_tokens=16,
    )
    res_mtp, met_mtp = _serve_and_query_live(b_mtp.ingot_path, [chat_req])
    assert res_mtp[0]["choices"][0]["message"]["content"] == text_none
    assert res_mtp[0]["choices"][0]["finish_reason"] == "length"
    mtp_steps = met_mtp.get("superalloy_speculative_steps_total", 0.0)
    mtp_acc = met_mtp.get("superalloy_speculative_accepted_tokens_total", 0.0)
    assert mtp_steps > 0.0
    assert (mtp_acc / mtp_steps) > 1.5, f"Expected MTP alpha > 1.5, got {mtp_acc}/{mtp_steps}"

    # 2d. Self-consistent calibrated DFlash2: 100% lossless greedy match + alpha > 1.5 + stochastic check!
    df_base = make_seeded_inkling2_dflash2_reference(ref, seed=101).weights
    sr_dim = cfg.dflash2_config.selector_rank
    sel_h = torch.zeros((sr_dim, h_dim), dtype=torch.float32)
    sel_h[:, 12] = 1.0
    pred_cb = torch.zeros((v_dim, sr_dim), dtype=torch.float32)
    succ_cb = torch.zeros((v_dim, sr_dim), dtype=torch.float32)
    for i, (prev_t, next_t) in enumerate(transitions.items()):
        pred_cb[prev_t, i] = 4.0
        succ_cb[next_t, i] = 4.0
    cal_df = DFlash2Weights(
        fc_weight=df_base.fc_weight,
        hidden_norm=df_base.hidden_norm,
        norm=df_base.norm,
        layers=df_base.layers,
        selector_hidden_proj=sel_h,
        predecessor_codebook=pred_cb,
        successor_codebook=succ_cb,
    )
    b_df = export_inkling2_mini_ingot(
        output_path=tmp_path / "live_dflash2_cal.safetensors",
        arm_name="bf16",
        speculative_method="dflash2",
        config=cfg,
        reference_model=ref,
        dflash2_weights=cal_df,
        max_active=2,
        kv_cap=128,
        num_state_rows=6,
        max_scratch_tokens=16,
    )
    stoch_req = dict(chat_req, max_tokens=12, temperature=0.8)
    res_df, met_df = _serve_and_query_live(b_df.ingot_path, [chat_req, stoch_req])
    assert res_df[0]["choices"][0]["message"]["content"] == text_none
    assert res_df[0]["choices"][0]["finish_reason"] == "length"
    assert len(str(res_df[1]["choices"][0]["message"]["content"])) == 12
    assert res_df[1]["choices"][0]["finish_reason"] == "length"
    df_steps = met_df.get("superalloy_speculative_steps_total", 0.0)
    df_acc = met_df.get("superalloy_speculative_accepted_tokens_total", 0.0)
    assert df_steps > 0.0
    assert (df_acc / df_steps) > 1.5, f"Expected DFlash2 alpha > 1.5, got {df_acc}/{df_steps}"

    # 2e. EOS mid-speculative burst trimming check (`finish_reason == "stop"`, exact trimmed content)
    ref_eos = make_seeded_inkling2_reference(cfg, seed=20261216, dtype=torch.float32)
    eos_seq = [65, 66, 67, 68, cfg.eos_token_id]
    with torch.no_grad():
        ee = ref_eos.weights.embed_weight
        uu = ref_eos.weights.unembed_weight
        ee.mul_(0.05)
        uu.mul_(0.05)
        ee[:, 12] = 0.6
        for i, tok in enumerate(eos_seq[:-1]):
            ee[tok, i] = 2.5
            nxt = eos_seq[i + 1]
            uu[nxt, i] = 4.0
            uu[nxt, 12] = 1.5
        ee[10, 5] = 2.5
        uu[65, 5] = 4.0
        uu[65, 12] = 1.5
        for lw in ref_eos.weights.layers:
            lw.wo_ud.mul_(0.05)
            lw.w2_down.mul_(0.05)
    pred_eos = torch.zeros((v_dim, sr_dim), dtype=torch.float32)
    succ_eos = torch.zeros((v_dim, sr_dim), dtype=torch.float32)
    for i, (a, b_tok) in enumerate(zip(eos_seq[:-1], eos_seq[1:])):
        pred_eos[a, i] = 4.0
        succ_eos[b_tok, i] = 4.0
    cal_df_eos = DFlash2Weights(
        fc_weight=df_base.fc_weight,
        hidden_norm=df_base.hidden_norm,
        norm=df_base.norm,
        layers=df_base.layers,
        selector_hidden_proj=sel_h,
        predecessor_codebook=pred_eos,
        successor_codebook=succ_eos,
    )
    b_eos_none = export_inkling2_mini_ingot(
        output_path=tmp_path / "eos_none.safetensors",
        arm_name="bf16",
        speculative_method="none",
        config=cfg,
        reference_model=ref_eos,
        max_active=2,
        kv_cap=128,
        num_state_rows=6,
        max_scratch_tokens=16,
    )
    b_eos_df = export_inkling2_mini_ingot(
        output_path=tmp_path / "eos_df.safetensors",
        arm_name="bf16",
        speculative_method="dflash2",
        config=cfg,
        reference_model=ref_eos,
        dflash2_weights=cal_df_eos,
        max_active=2,
        kv_cap=128,
        num_state_rows=6,
        max_scratch_tokens=16,
    )
    eos_req = {"model": "thinkingmachines/Inkling-2-Mini", "messages": [{"role": "user", "content": "go"}], "max_tokens": 20, "temperature": 0.01}
    r_en, _ = _serve_and_query_live(b_eos_none.ingot_path, [eos_req])
    r_ed, _ = _serve_and_query_live(b_eos_df.ingot_path, [eos_req])
    assert r_en[0]["choices"][0]["message"]["content"] == "ABCD"
    assert r_en[0]["choices"][0]["finish_reason"] == "stop"
    assert r_ed[0]["choices"][0]["message"]["content"] == "ABCD"
    assert r_ed[0]["choices"][0]["finish_reason"] == "stop"


def test_inkling2_smallm_bf16_gemv_and_grouped_moe_gpu_parity_and_speedup(tmp_path: Path) -> None:
    """Real Metal 4 GPU gate:
    1. Weight-reusing small-M BF16 GEMV on real unembed.w shape (N=201024, K=2304):
       M=8 matches 8x M=1 to < 1e-4 max abs diff AND runs < 2.0x of M=1 latency!
    2. Expert-grouped small-M NVFP4 & MXFP8 MoE on real Inkling-2-Mini expert shapes
       (H=2304, I=1152, top_k=8): M=8 grouped matches ungrouped to < 1e-3 max abs diff
       AND achieves significant speedup when tokens share experts!
    """
    import superalloy_crucible as crucible
    from alloys.recipes.inkling2_mini.exporter import (
        INKLING2_GLUE_MSL,
        _bundle_op_to_replay_op,
        _dispatch_op,
        _pack_ink2_gemm_params,
        _pack_ink2_situ_params,
        _pack_nvfp4_experts_3d,
        _preprocess_msl_source,
    )
    from alloys.recipes.inkling2_mini.spec import Inkling2MiniConfig
    from alloys.recipes.qwen3_dense.exporter import f32_to_bf16_u16
    from alloys.reference.quant_math import quantize_fp8_e4m3

    def _quantize_mxfp8(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rows, cols = mat.shape
        blks = mat.reshape(rows, cols // 32, 32)
        amax = np.max(np.abs(blks), axis=-1)
        exp_i = np.where(amax > 0.0, np.ceil(np.log2(np.maximum(amax, 1e-30) / 448.0)), -127.0)
        ue8m0 = np.clip(exp_i + 127.0, 0.0, 254.0).astype(np.uint8)
        scale = np.exp2(ue8m0.astype(np.float32) - 127.0)[..., None]
        fp8 = quantize_fp8_e4m3((blks / np.where(scale > 0.0, scale, 1.0)).astype(np.float64)).reshape(rows, cols)
        return fp8, ue8m0

    glue_src = _preprocess_msl_source(INKLING2_GLUE_MSL)
    kernels = [
        ("ink2_gemv_bf16_f32", 128),
        ("ink2_gemm_smallm_bf16_f32", 128),
        ("ink2_moe_group_smallm", 128),
        ("ink2_situ_moe_w13_nvfp4", 128),
        ("ink2_situ_moe_w2_nvfp4", 128),
        ("ink2_situ_moe_w13_nvfp4_grouped", 128),
        ("ink2_situ_moe_w2_nvfp4_grouped", 128),
        ("ink2_situ_moe_w13_mxfp8", 128),
        ("ink2_situ_moe_w2_mxfp8", 128),
        ("ink2_situ_moe_w13_mxfp8_grouped", 128),
        ("ink2_situ_moe_w2_mxfp8_grouped", 128),
        ("ink2_situ_moe_w2_reduce_bf16", 0),
    ]
    archive_path = tmp_path / "smallm_bench.mtl4archive"
    compile_specs = [
        {"name": fn, "label": fn, "source_utf8": glue_src, "include_dir": None, "req_threads_x": tx, "support_icb": False}
        for fn, tx in kernels
    ]
    crucible.compile_mtl4_archive(compile_specs, str(archive_path))
    replay = crucible.QualificationReplay.from_archive(str(archive_path))
    pso = {
        fn: int(replay.load_pipeline(fn, fn, tx, False)["pipeline_idx"])
        for fn, tx in kernels
    }

    # --- Part A: Real unembed.w shape (N=201024, K=2304, 926 MB BF16) ---
    rng = np.random.default_rng(20261216)
    n_out, k_in, m_batch = 201024, 2304, 8
    a_f32 = rng.normal(0.0, 0.25, size=(m_batch, k_in)).astype(np.float32)
    a_bf16 = f32_to_bf16_u16(a_f32)
    # Build BF16 weight matrix [201024, 2304] fast without huge FP64 peak RAM
    b_tile = f32_to_bf16_u16(rng.normal(0.0, 0.02, size=(1024, k_in)).astype(np.float32))
    b_bf16 = np.tile(b_tile, ((n_out + 1023) // 1024, 1))[:n_out]
    b_bytes = np.ascontiguousarray(b_bf16).tobytes()

    replay.allocate_buffer(1, a_bf16.nbytes, False)
    replay.allocate_buffer(2, len(b_bytes), False)
    replay.allocate_buffer(3, m_batch * n_out * 4, False)
    replay.allocate_buffer(4, m_batch * n_out * 4, False)
    replay.allocate_buffer(5, 256, False)
    replay.allocate_buffer(6, 256, False)
    replay.write_buffer(1, a_bf16.tobytes(), 0)
    replay.write_buffer(2, b_bytes, 0)
    replay.write_buffer(5, _pack_ink2_gemm_params(1, n_out, k_in, k_in, k_in, n_out), 0)
    replay.write_buffer(6, _pack_ink2_gemm_params(m_batch, n_out, k_in, k_in, k_in, n_out), 0)

    op_m1 = _bundle_op_to_replay_op(
        _dispatch_op(pso["ink2_gemv_bf16_f32"], ((n_out + 3) // 4, 1, 1), (128, 1, 1), [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 5, 0)], barrier_before=0)
    )
    op_m8_old = _bundle_op_to_replay_op(
        _dispatch_op(pso["ink2_gemv_bf16_f32"], ((n_out + 3) // 4, m_batch, 1), (128, 1, 1), [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 6, 0)], barrier_before=0)
    )
    op_m8_new = _bundle_op_to_replay_op(
        _dispatch_op(pso["ink2_gemm_smallm_bf16_f32"], ((n_out + 3) // 4, 1, 1), (128, 1, 1), [(0, 1, 0), (1, 2, 0), (2, 4, 0), (3, 6, 0)], barrier_before=0)
    )

    replay.replay_program([op_m8_old], False)
    replay.replay_program([op_m8_new], False)
    ref_out = np.frombuffer(replay.read_buffer(3, 0, m_batch * n_out * 4), dtype=np.float32).reshape(m_batch, n_out)
    new_out = np.frombuffer(replay.read_buffer(4, 0, m_batch * n_out * 4), dtype=np.float32).reshape(m_batch, n_out)
    gemv_max_diff = float(np.max(np.abs(ref_out - new_out)))
    assert gemv_max_diff < 1e-4, f"Small-M BF16 GEMV parity failed: max_abs_diff={gemv_max_diff}"

    replay.register_program("gemv_m1", [op_m1])
    replay.register_program("gemv_m8_new", [op_m8_new])
    rep_m1 = dict(replay.benchmark_registered_program("gemv_m1", 250, 3, 10, False))
    rep_m8 = dict(replay.benchmark_registered_program("gemv_m8_new", 250, 3, 10, False))
    m1_ms = float(rep_m1["gpu_median_us"]) / 1000.0
    m8_ms = float(rep_m8["gpu_median_us"]) / 1000.0
    ratio_m8_m1 = m8_ms / max(m1_ms, 1e-6)
    print(f"\n[Small-M BF16 GEMV N={n_out} K={k_in}] M=1 p50={m1_ms:.3f} ms, M=8 p50={m8_ms:.3f} ms, ratio={ratio_m8_m1:.2f}x, max_diff={gemv_max_diff:.2e}")
    assert ratio_m8_m1 < 2.0, f"M=8 weight-reusing BF16 GEMV too slow vs M=1: {m8_ms:.3f}ms / {m1_ms:.3f}ms = {ratio_m8_m1:.2f}x"

    # Free the 926 MB buffer by creating a fresh replay session for Part B (keeps peak RAM <= 2 GiB!)
    del replay, b_bf16, b_bytes, ref_out, new_out

    # --- Part B: Real Inkling-2-Mini expert shapes (H=2304, I=1152, top_k=8, E=32) ---
    replay = crucible.QualificationReplay.from_archive(str(archive_path))
    pso = {fn: int(replay.load_pipeline(fn, fn, tx, False)["pipeline_idx"]) for fn, tx in kernels}

    h_dim, i_dim, e_cnt, top_k = 2304, 1152, 32, 8
    moe_cfg = Inkling2MiniConfig(hidden_size=h_dim, intermediate_size=i_dim, n_routed_experts=e_cnt, num_experts_per_tok=top_k)
    x_bf16 = f32_to_bf16_u16(rng.normal(0.0, 0.2, size=(m_batch, h_dim)).astype(np.float32))
    # Realistic shared-expert routing (M=8 tokens sharing 8 active experts + partial-overlap 20-expert parity)
    eids_shared = np.tile(np.arange(top_k, dtype=np.int32), (m_batch, 1))
    eids_mid = np.zeros((m_batch, top_k), dtype=np.int32)
    hot_experts = np.arange(16, dtype=np.int32)
    for m_i in range(m_batch):
        chosen = rng.choice(hot_experts, size=top_k - 1, replace=False)
        eids_mid[m_i] = np.concatenate([chosen, [16 + (m_i % 4)]]).astype(np.int32)
    ew = rng.uniform(0.5, 1.5, size=(m_batch, top_k)).astype(np.float32)

    # Pack NVFP4 experts [E, 2*I, H] and [E, H, I] (compact ~145 MB)
    w13_f32 = rng.normal(0.0, 0.04, size=(e_cnt, 2 * i_dim, h_dim)).astype(np.float32)
    w2_f32 = rng.normal(0.0, 0.04, size=(e_cnt, h_dim, i_dim)).astype(np.float32)
    p13, s13, o13 = _pack_nvfp4_experts_3d(w13_f32)
    p2, s2, o2 = _pack_nvfp4_experts_3d(w2_f32)
    k_pad_w13, k_pad_w2 = p13.shape[2] * 2, p2.shape[2] * 2

    # Pack MXFP8 experts [E, 2*I, H] and [E, H, I] (~255 MB)
    mx13_fp8, mx13_sc = _quantize_mxfp8(w13_f32.reshape(-1, h_dim))
    mx2_fp8, mx2_sc = _quantize_mxfp8(w2_f32.reshape(-1, i_dim))
    del w13_f32, w2_f32

    bufs = {
        1: x_bf16.tobytes(),
        2: eids_mid.tobytes(),
        3: ew.tobytes(),
        4: bytes(m_batch * top_k * i_dim * 2),
        5: bytes(m_batch * h_dim * 2),
        6: bytes(m_batch * h_dim * 2),
        7: bytes(m_batch * top_k * 4),
        8: bytes(m_batch * top_k * 4),
        9: bytes(m_batch * top_k * 8 * 4),
        10: bytes(256),
        11: bytes(m_batch * top_k * h_dim * 4),
        12: p13.tobytes(),
        13: s13.tobytes(),
        14: o13.tobytes(),
        15: p2.tobytes(),
        16: s2.tobytes(),
        17: o2.tobytes(),
        18: _pack_ink2_situ_params(m_batch, moe_cfg, k_padded=k_pad_w13, scale_stride=k_pad_w13 // 16),
        19: _pack_ink2_situ_params(m_batch, moe_cfg, k_padded=k_pad_w2, scale_stride=k_pad_w2 // 16),
        20: np.ascontiguousarray(mx13_fp8).tobytes(),
        21: np.ascontiguousarray(mx13_sc).tobytes(),
        22: np.ascontiguousarray(mx2_fp8).tobytes(),
        23: np.ascontiguousarray(mx2_sc).tobytes(),
        24: _pack_ink2_situ_params(m_batch, moe_cfg, k_padded=h_dim, scale_stride=h_dim // 32),
        25: _pack_ink2_situ_params(m_batch, moe_cfg, k_padded=i_dim, scale_stride=i_dim // 32),
        26: _pack_ink2_situ_params(1, moe_cfg, k_padded=k_pad_w13, scale_stride=k_pad_w13 // 16),
        27: _pack_ink2_situ_params(1, moe_cfg, k_padded=k_pad_w2, scale_stride=k_pad_w2 // 16),
        28: _pack_ink2_situ_params(1, moe_cfg, k_padded=h_dim, scale_stride=h_dim // 32),
        29: _pack_ink2_situ_params(1, moe_cfg, k_padded=i_dim, scale_stride=i_dim // 32),
    }
    for bid, data in bufs.items():
        replay.allocate_buffer(bid, len(data), False)
        replay.write_buffer(bid, data, 0)

    def _to_f32_bf16(raw: bytes) -> np.ndarray:
        u16 = np.frombuffer(raw, dtype=np.uint16)
        return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)

    nv_m1 = [
        _bundle_op_to_replay_op(_dispatch_op(pso["ink2_situ_moe_w13_nvfp4"], ((i_dim + 1) // 2, top_k, 1), (128, 1, 1), [(0, 1, 0), (1, 12, 0), (2, 13, 0), (3, 14, 0), (4, 2, 0), (5, 3, 0), (6, 4, 0), (7, 26, 0)], barrier_before=0)),
        _bundle_op_to_replay_op(_dispatch_op(pso["ink2_situ_moe_w2_nvfp4"], ((h_dim + 3) // 4, 1, 1), (128, 1, 1), [(0, 4, 0), (1, 15, 0), (2, 16, 0), (3, 17, 0), (4, 2, 0), (5, 5, 0), (6, 27, 0)], barrier_before=2)),
    ]
    nv_ungrouped = [
        _bundle_op_to_replay_op(_dispatch_op(pso["ink2_situ_moe_w13_nvfp4"], ((i_dim + 1) // 2, m_batch * top_k, 1), (128, 1, 1), [(0, 1, 0), (1, 12, 0), (2, 13, 0), (3, 14, 0), (4, 2, 0), (5, 3, 0), (6, 4, 0), (7, 18, 0)], barrier_before=0)),
        _bundle_op_to_replay_op(_dispatch_op(pso["ink2_situ_moe_w2_nvfp4"], ((h_dim + 3) // 4, m_batch, 1), (128, 1, 1), [(0, 4, 0), (1, 15, 0), (2, 16, 0), (3, 17, 0), (4, 2, 0), (5, 5, 0), (6, 19, 0)], barrier_before=2)),
    ]
    nv_grouped = [
        _bundle_op_to_replay_op(_dispatch_op(pso["ink2_moe_group_smallm"], (1, 1, 1), (128, 1, 1), [(0, 2, 0), (1, 7, 0), (2, 8, 0), (3, 9, 0), (4, 10, 0), (5, 18, 0)], barrier_before=0)),
        _bundle_op_to_replay_op(_dispatch_op(pso["ink2_situ_moe_w13_nvfp4_grouped"], ((i_dim + 3) // 4, m_batch * top_k, 1), (128, 1, 1), [(0, 1, 0), (1, 12, 0), (2, 13, 0), (3, 14, 0), (4, 7, 0), (5, 8, 0), (6, 9, 0), (7, 10, 0), (8, 3, 0), (9, 4, 0), (10, 18, 0)], barrier_before=2)),
        _bundle_op_to_replay_op(_dispatch_op(pso["ink2_situ_moe_w2_nvfp4_grouped"], ((h_dim + 7) // 8, m_batch * top_k, 1), (128, 1, 1), [(0, 4, 0), (1, 15, 0), (2, 16, 0), (3, 17, 0), (4, 7, 0), (5, 8, 0), (6, 9, 0), (7, 10, 0), (8, 11, 0), (9, 19, 0)], barrier_before=2)),
        _bundle_op_to_replay_op(_dispatch_op(pso["ink2_situ_moe_w2_reduce_bf16"], ((h_dim + 255) // 256, m_batch, 1), (256, 1, 1), [(0, 11, 0), (1, 2, 0), (2, 6, 0), (3, 19, 0)], barrier_before=2)),
    ]
    mx_m1 = [
        _bundle_op_to_replay_op(_dispatch_op(pso["ink2_situ_moe_w13_mxfp8"], ((i_dim + 1) // 2, top_k, 1), (128, 1, 1), [(0, 1, 0), (1, 20, 0), (2, 21, 0), (3, 2, 0), (4, 3, 0), (5, 4, 0), (6, 28, 0)], barrier_before=0)),
        _bundle_op_to_replay_op(_dispatch_op(pso["ink2_situ_moe_w2_mxfp8"], ((h_dim + 3) // 4, 1, 1), (128, 1, 1), [(0, 4, 0), (1, 22, 0), (2, 23, 0), (3, 2, 0), (4, 5, 0), (5, 29, 0)], barrier_before=2)),
    ]
    mx_ungrouped = [
        _bundle_op_to_replay_op(_dispatch_op(pso["ink2_situ_moe_w13_mxfp8"], ((i_dim + 1) // 2, m_batch * top_k, 1), (128, 1, 1), [(0, 1, 0), (1, 20, 0), (2, 21, 0), (3, 2, 0), (4, 3, 0), (5, 4, 0), (6, 24, 0)], barrier_before=0)),
        _bundle_op_to_replay_op(_dispatch_op(pso["ink2_situ_moe_w2_mxfp8"], ((h_dim + 3) // 4, m_batch, 1), (128, 1, 1), [(0, 4, 0), (1, 22, 0), (2, 23, 0), (3, 2, 0), (4, 5, 0), (5, 25, 0)], barrier_before=2)),
    ]
    mx_grouped = [
        _bundle_op_to_replay_op(_dispatch_op(pso["ink2_moe_group_smallm"], (1, 1, 1), (128, 1, 1), [(0, 2, 0), (1, 7, 0), (2, 8, 0), (3, 9, 0), (4, 10, 0), (5, 24, 0)], barrier_before=0)),
        _bundle_op_to_replay_op(_dispatch_op(pso["ink2_situ_moe_w13_mxfp8_grouped"], ((i_dim + 3) // 4, m_batch * top_k, 1), (128, 1, 1), [(0, 1, 0), (1, 20, 0), (2, 21, 0), (3, 7, 0), (4, 8, 0), (5, 9, 0), (6, 10, 0), (7, 3, 0), (8, 4, 0), (9, 24, 0)], barrier_before=2)),
        _bundle_op_to_replay_op(_dispatch_op(pso["ink2_situ_moe_w2_mxfp8_grouped"], ((h_dim + 7) // 8, m_batch * top_k, 1), (128, 1, 1), [(0, 4, 0), (1, 22, 0), (2, 23, 0), (3, 7, 0), (4, 8, 0), (5, 9, 0), (6, 10, 0), (7, 11, 0), (8, 25, 0)], barrier_before=2)),
        _bundle_op_to_replay_op(_dispatch_op(pso["ink2_situ_moe_w2_reduce_bf16"], ((h_dim + 255) // 256, m_batch, 1), (256, 1, 1), [(0, 11, 0), (1, 2, 0), (2, 6, 0), (3, 25, 0)], barrier_before=2)),
    ]

    # Verify numerical parity on mixed-overlap routing (20 unique experts) AND shared-expert routing (8 unique experts)
    for tag, eids_case in (("mid_20u", eids_mid), ("shared_8u", eids_shared)):
        replay.write_buffer(2, eids_case.tobytes(), 0)
        replay.replay_program(nv_ungrouped, False)
        replay.replay_program(nv_grouped, False)
        ref_nv = _to_f32_bf16(replay.read_buffer(5, 0, m_batch * h_dim * 2))
        grp_nv = _to_f32_bf16(replay.read_buffer(6, 0, m_batch * h_dim * 2))
        nv_diff = float(np.max(np.abs(ref_nv - grp_nv)))
        nv_mean = float(np.mean(np.abs(ref_nv - grp_nv)))
        assert nv_diff <= 2e-3 and nv_mean < 1e-5, (
            f"NVFP4 grouped MoE ({tag}) parity failed: max_abs_diff={nv_diff}, mean_abs_diff={nv_mean}"
        )

        replay.replay_program(mx_ungrouped, False)
        replay.replay_program(mx_grouped, False)
        mx_diff = float(np.max(np.abs(_to_f32_bf16(replay.read_buffer(5, 0, m_batch * h_dim * 2)) - _to_f32_bf16(replay.read_buffer(6, 0, m_batch * h_dim * 2)))))
        assert mx_diff < 1e-3, f"MXFP8 grouped MoE ({tag}) parity failed: max_abs_diff={mx_diff}"

    # Benchmark speedup on shared-expert routing (M=8 tokens sharing experts) vs 8x M=1 AND ungrouped M=8
    replay.write_buffer(2, eids_shared.tobytes(), 0)
    replay.register_program("nv_m1", nv_m1)
    replay.register_program("nv_old", nv_ungrouped)
    replay.register_program("nv_grp", nv_grouped)
    nv_m1_ms = float(dict(replay.benchmark_registered_program("nv_m1", 250, 3, 12, False))["gpu_median_us"]) / 1000.0
    nv_old_ms = float(dict(replay.benchmark_registered_program("nv_old", 250, 3, 12, False))["gpu_median_us"]) / 1000.0
    nv_grp_ms = float(dict(replay.benchmark_registered_program("nv_grp", 250, 3, 12, False))["gpu_median_us"]) / 1000.0
    nv_vs_8xm1 = (8.0 * nv_m1_ms) / max(nv_grp_ms, 1e-6)
    nv_vs_old = nv_old_ms / max(nv_grp_ms, 1e-6)
    print(f"[Small-M NVFP4 MoE M=8 shared] 8xM1={8*nv_m1_ms:.3f} ms, oldM8={nv_old_ms:.3f} ms, grpM8={nv_grp_ms:.3f} ms (vs 8xM1={nv_vs_8xm1:.2f}x, vs oldM8={nv_vs_old:.2f}x)")
    assert nv_vs_8xm1 > 1.5 and nv_vs_old > 1.3, f"NVFP4 grouped MoE speedup too low: vs_8xM1={nv_vs_8xm1:.2f}x, vs_oldM8={nv_vs_old:.2f}x"

    replay.register_program("mx_m1", mx_m1)
    replay.register_program("mx_old", mx_ungrouped)
    replay.register_program("mx_grp", mx_grouped)
    mx_m1_ms = float(dict(replay.benchmark_registered_program("mx_m1", 250, 3, 12, False))["gpu_median_us"]) / 1000.0
    mx_old_ms = float(dict(replay.benchmark_registered_program("mx_old", 250, 3, 12, False))["gpu_median_us"]) / 1000.0
    mx_grp_ms = float(dict(replay.benchmark_registered_program("mx_grp", 250, 3, 12, False))["gpu_median_us"]) / 1000.0
    mx_vs_8xm1 = (8.0 * mx_m1_ms) / max(mx_grp_ms, 1e-6)
    mx_vs_old = mx_old_ms / max(mx_grp_ms, 1e-6)
    print(f"[Small-M MXFP8 MoE M=8 shared] 8xM1={8*mx_m1_ms:.3f} ms, oldM8={mx_old_ms:.3f} ms, grpM8={mx_grp_ms:.3f} ms (vs 8xM1={mx_vs_8xm1:.2f}x, vs oldM8={mx_vs_old:.2f}x)")
    assert mx_vs_8xm1 > 1.5 and mx_vs_old > 1.3, f"MXFP8 grouped MoE speedup too low: vs_8xM1={mx_vs_8xm1:.2f}x, vs_oldM8={mx_vs_old:.2f}x"


def test_inkling2_real_mtp_safetensors_dspark_gpu_parity(tmp_path: Path) -> None:
    """Real ``Inkling-2-Mini/mtp.safetensors`` (606 MiB) 1:1 PyTorch Hyperflare ``dspark.py`` vs Metal 4 GPU parity.

    Memory-capped (<= 4 GiB): loads ONLY ``mtp.safetensors`` + ``embed.w`` + ``embed_norm`` + ``unembed.w``,
    verifies our Metal 4 DSpark + folded Markov head logits match Hyperflare's exact ``dspark.py`` +
    ``recurrent_proposal.py`` FP32 reference (cosine_sim > 0.999 and 7/7 matching top-1 draft tokens)!
    """
    ckpt_dir = Path("/Users/jg/.cache/superalloy/models/Inkling-2-Mini")
    mtp_path = ckpt_dir / "mtp.safetensors"
    if not mtp_path.is_file():
        pytest.skip("Real Inkling-2-Mini/mtp.safetensors not cached locally")

    import torch.nn.functional as F
    from safetensors import safe_open
    import grain
    import superalloy_crucible as crucible
    from alloys.recipes.inkling2_mini.exporter import (
        _ParamArena,
        _build_inkling2_draft_ctx_write_ops,
        _build_inkling2_kernel_specs,
        _build_inkling2_mtp_draft_ops,
        _bundle_op_to_replay_op,
        _compute_inkling2_scratch_layout,
        _stream_real_mtp_weights,
        _tensor_to_bf16_bytes,
        _tensor_to_f32_bytes,
    )
    from alloys.recipes.inkling2_mini.spec import INKLING2_MINI_GEOMETRY

    cfg = INKLING2_MINI_GEOMETRY
    mtp_cfg = cfg.mtp_config
    h = cfg.hidden_size
    hq = mtp_cfg.num_attention_heads
    hkv = mtp_cfg.num_key_value_heads
    hd = mtp_cfg.head_dim
    gqa = hq // hkv
    num_taps = len(mtp_cfg.target_layer_ids)
    blk = mtp_cfg.block_size
    k_drafts = blk - 1
    ctx_len = 4
    anchor_tok = 42
    anchor_pos = ctx_len

    # Deterministic realistic target taps [C_ctx, num_taps, H] (BF16)
    gen = torch.Generator().manual_seed(20261216)
    ctx_taps_bf16 = (torch.randn((ctx_len, num_taps, h), generator=gen, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    ctx_pos = torch.arange(ctx_len, dtype=torch.long)

    # 1. Exact PyTorch FP32 reference directly matching Hyperflare dspark.py + dspark_weights.py + recurrent_proposal.py
    idx = json.loads((ckpt_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    model_shard = ckpt_dir / idx["weight_map"]["model.llm.embed.weight"]
    with safe_open(str(model_shard), framework="pt", device="cpu") as msf:
        embed_w = msf.get_tensor("model.llm.embed.weight")
        embed_norm = msf.get_tensor("model.llm.embed_norm.weight")
        unembed_w = msf.get_tensor("model.llm.unembed.weight")

    def _rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * w.float()).to(torch.bfloat16)

    def _rotary(vals: torch.Tensor, pos: torch.Tensor, inv: torch.Tensor) -> torch.Tensor:
        ang = pos.float()[:, None] * inv[None]
        c, s = ang.cos()[:, None], ang.sin()[:, None]
        l, r = vals.float().chunk(2, -1)
        return torch.cat((l * c - r * s, r * c + l * s), -1).to(vals.dtype)

    inv_freq = 1.0 / (mtp_cfg.rope_theta ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
    with safe_open(str(mtp_path), framework="pt", device="cpu") as dsf:
        alpha = dsf.get_tensor("fuse_weight").float().softmax(-1).to(torch.bfloat16)
        anchor_emb = _rmsnorm(embed_w[anchor_tok : anchor_tok + 1], embed_norm, mtp_cfg.rms_norm_eps)
        mask_emb = dsf.get_tensor("mask_embed").unsqueeze(0).expand(k_drafts, -1)
        hidden = torch.cat((anchor_emb, mask_emb), dim=0)
        blk_pos = torch.arange(anchor_pos, anchor_pos + blk, dtype=torch.long)

        for l_idx in range(mtp_cfg.num_hidden_layers):
            sp = f"layers.{l_idx}"
            mixed = torch.einsum("tnh,n->th", ctx_taps_bf16.float(), alpha[l_idx].float())
            ctx_feat = _rmsnorm(mixed, dsf.get_tensor(f"{sp}.dflare_norm.weight"), mtp_cfg.rms_norm_eps)
            k_ctx = F.linear(ctx_feat.float(), dsf.get_tensor(f"{sp}.self_attn.k_proj_ctx.weight").float()).to(torch.bfloat16).reshape(ctx_len, hkv, hd)
            v_ctx = F.linear(ctx_feat.float(), dsf.get_tensor(f"{sp}.self_attn.v_proj_ctx.weight").float()).to(torch.bfloat16).reshape(ctx_len, hkv, hd)
            k_ctx = _rotary(_rmsnorm(k_ctx, dsf.get_tensor(f"{sp}.self_attn.k_norm_ctx.weight"), mtp_cfg.rms_norm_eps), ctx_pos, inv_freq)

            hn = _rmsnorm(hidden, dsf.get_tensor(f"{sp}.input_layernorm.weight"), mtp_cfg.rms_norm_eps)
            q = _rotary(_rmsnorm(F.linear(hn.float(), dsf.get_tensor(f"{sp}.self_attn.q_proj.weight").float()).to(torch.bfloat16).reshape(blk, hq, hd), dsf.get_tensor(f"{sp}.self_attn.q_norm.weight"), mtp_cfg.rms_norm_eps), blk_pos, inv_freq)
            k_blk = _rotary(_rmsnorm(F.linear(hn.float(), dsf.get_tensor(f"{sp}.self_attn.k_proj.weight").float()).to(torch.bfloat16).reshape(blk, hkv, hd), dsf.get_tensor(f"{sp}.self_attn.k_norm.weight"), mtp_cfg.rms_norm_eps), blk_pos, inv_freq)
            v_blk = F.linear(hn.float(), dsf.get_tensor(f"{sp}.self_attn.v_proj.weight").float()).to(torch.bfloat16).reshape(blk, hkv, hd)

            k_all = torch.cat((k_ctx, k_blk), dim=0).repeat_interleave(gqa, dim=1).float()
            v_all = torch.cat((v_ctx, v_blk), dim=0).repeat_interleave(gqa, dim=1).float()
            probs = torch.softmax(torch.einsum("thd,khd->thk", q.float(), k_all) * (hd ** -0.5), dim=-1)
            attn_out = torch.einsum("thk,khd->thd", probs, v_all).reshape(blk, hq * hd).to(torch.bfloat16)
            hidden = (hidden.float() + F.linear(attn_out.float(), dsf.get_tensor(f"{sp}.self_attn.o_proj.weight").float())).to(torch.bfloat16)

            hp = _rmsnorm(hidden, dsf.get_tensor(f"{sp}.post_attention_layernorm.weight"), mtp_cfg.rms_norm_eps)
            g_act = F.silu(F.linear(hp.float(), dsf.get_tensor(f"{sp}.mlp.gate_proj.weight").float())) * F.linear(hp.float(), dsf.get_tensor(f"{sp}.mlp.up_proj.weight").float())
            hidden = (hidden.float() + F.linear(g_act.to(torch.bfloat16).float(), dsf.get_tensor(f"{sp}.mlp.down_proj.weight").float())).to(torch.bfloat16)

        draft_h = _rmsnorm(hidden, dsf.get_tensor("norm.weight"), mtp_cfg.rms_norm_eps)
        base_logits = F.linear(draft_h[1:].float(), unembed_w.float())

        rnn_mixed = torch.einsum("tnh,n->th", ctx_taps_bf16[-1:].float(), alpha[-1].float())
        rnn_ctx = _rmsnorm(rnn_mixed, dsf.get_tensor("markov_head.dflare_norm.weight"), mtp_cfg.rms_norm_eps)[0]
        markov_w1 = dsf.get_tensor("markov_head.markov_w1.weight")
        rnn_proj_w = dsf.get_tensor("markov_head.rnn_proj.weight").float()
        rnn_proj_b = dsf.get_tensor("markov_head.rnn_proj.bias").float()
        hid_out_w = dsf.get_tensor("markov_head.hidden_out.weight").float()
        hid_out_b = dsf.get_tensor("markov_head.hidden_out.bias").float()

        rnn_state = torch.zeros((mtp_cfg.markov_rank,), dtype=torch.float32)
        prev_tok = anchor_tok
        ref_tokens: list[int] = []
        ref_logits_list: list[np.ndarray] = []
        for s in range(k_drafts):
            # Exact Hyperflare dspark_weights.py column order: [state, prev_emb, draft_h[s+1], rnn_ctx]
            inp = torch.cat((rnn_state, markov_w1[prev_tok].float(), draft_h[s + 1].float(), rnn_ctx.float()), dim=-1)
            raw = F.linear(inp, rnn_proj_w, rnn_proj_b)
            g_r, c_r, o_r = raw.chunk(3, dim=-1)
            gate = torch.sigmoid(g_r)
            rnn_state = gate * rnn_state + (1.0 - gate) * torch.tanh(c_r)
            latent = torch.tanh(o_r).to(torch.bfloat16)
            delta_h = F.linear(latent.float(), hid_out_w, hid_out_b)
            corr = F.linear(delta_h, unembed_w.float())
            comb = base_logits[s] + corr
            capped = 30.0 * torch.tanh(comb / 30.0)
            valid = capped[: cfg.unpadded_vocab_size].numpy()
            prev_tok = int(np.argmax(valid))
            ref_tokens.append(prev_tok)
            ref_logits_list.append(valid)

    # 2. Metal 4 GPU execution using our EXACT exporter pipeline (_stream_real_mtp_weights + draft_ctx_write + mtp_draft_ops)
    compile_specs, pipeline_specs = _build_inkling2_kernel_specs(include_m3_grain=False)
    archive_path = tmp_path / "real_mtp_dspark.mtl4archive"
    crucible.compile_mtl4_archive(compile_specs, str(archive_path))
    replay = crucible.QualificationReplay.from_archive(str(archive_path))
    pso_map = {
        s["archive_label"]: int(replay.load_pipeline(s["fn_name"], s["archive_label"], int(s["req_threads_x"]), False)["pipeline_idx"])
        for s in pipeline_specs
    }

    alloc_ids: dict[str, int] = {}
    next_id = 1

    def _alloc(name: str, data: bytes) -> int:
        nonlocal next_id
        aid = next_id
        next_id += 1
        alloc_ids[name] = aid
        replay.allocate_buffer(aid, max(len(data), 256), False)
        replay.write_buffer(aid, data, 0)
        return aid

    _alloc("embed.w", _tensor_to_bf16_bytes(embed_w))
    _alloc("embed_norm", _tensor_to_f32_bytes(embed_norm))
    _alloc("unembed.w", _tensor_to_bf16_bytes(unembed_w))
    del embed_w, embed_norm, unembed_w

    _stream_real_mtp_weights(ckpt_dir, cfg, _alloc)

    draft_kv_caps = [64, 64, 64]
    for l_idx, dcap in enumerate(draft_kv_caps):
        dbytes = dcap * hkv * hd * 2
        _alloc(f"draft.kv.L{l_idx}.k", bytes(dbytes))
        _alloc(f"draft.kv.L{l_idx}.v", bytes(dbytes))

    scratch_layout, scratch_bytes = _compute_inkling2_scratch_layout(cfg, max_m=8, speculative_method="mtp")
    _alloc("scratch_arena", bytes(scratch_bytes))
    _alloc("abi.input_token_ids", np.array([anchor_tok] + [0] * 7, dtype=np.int32).tobytes())
    _alloc("abi.input_positions", np.array([0, 1, 2, 3, -1, -1, -1, -1], dtype=np.int32).tobytes())
    _alloc("ring.accepted_count", np.array([ctx_len], dtype=np.uint32).tobytes())
    _alloc("ring.draft_counts", np.array([k_drafts], dtype=np.uint32).tobytes())
    _alloc("ring.base_positions", np.array([anchor_pos], dtype=np.int32).tobytes())
    _alloc("ring.draft_tokens", bytes(k_drafts * 4))
    _alloc("ring.draft_probs", bytes(k_drafts * 4))
    _alloc(
        "ring.verify_params",
        grain.pack_ring_verify_params(1, k_drafts, cfg.ring_entries, cfg.vocab_size, cfg.unpadded_vocab_size, 0.0, 0, 1.0, 0, cfg.vocab_size, 4),
    )

    # Write spec_cand_taps [num_taps, ctx_len, H] and draft_ctx_taps [num_taps, H] (last committed token)
    cand_taps = ctx_taps_bf16.permute(1, 0, 2).contiguous()  # [num_taps, ctx_len, H]
    replay.write_buffer(alloc_ids["scratch_arena"], _tensor_to_bf16_bytes(cand_taps), scratch_layout["spec_cand_taps"])
    replay.write_buffer(alloc_ids["scratch_arena"], _tensor_to_bf16_bytes(ctx_taps_bf16[-1]), scratch_layout["draft_ctx_taps"])

    param_arena = _ParamArena()
    param_aid = next_id
    next_id += 1
    alloc_ids["params.table"] = param_aid

    ctx_write_ops = _build_inkling2_draft_ctx_write_ops(
        spec_mode="mtp",
        m=ctx_len,
        cfg=cfg,
        alloc_ids=alloc_ids,
        param_arena=param_arena,
        pso_map=pso_map,
        scratch_layout=scratch_layout,
        draft_kv_caps=draft_kv_caps,
        use_accepted_count=False,
    )
    draft_ops = _build_inkling2_mtp_draft_ops(
        cfg=cfg,
        alloc_ids=alloc_ids,
        param_arena=param_arena,
        pso_map=pso_map,
        scratch_layout=scratch_layout,
        draft_kv_caps=draft_kv_caps,
    )
    param_bytes = param_arena.finish_16k()
    replay.allocate_buffer(param_aid, len(param_bytes), False)
    replay.write_buffer(param_aid, param_bytes, 0)

    replay.replay_program([_bundle_op_to_replay_op(op) for op in ctx_write_ops], False)
    draft_replay_ops = [_bundle_op_to_replay_op(op) for op in draft_ops]
    replay.replay_program(draft_replay_ops, False)

    gpu_tokens = np.frombuffer(replay.read_buffer(alloc_ids["ring.draft_tokens"], 0, k_drafts * 4), dtype=np.int32).tolist()
    gpu_logits = np.frombuffer(
        replay.read_buffer(alloc_ids["scratch_arena"], scratch_layout["draft_logits_f32"], k_drafts * cfg.vocab_size * 4),
        dtype=np.float32,
    ).reshape(k_drafts, cfg.vocab_size)

    cos_sims: list[float] = []
    for s in range(k_drafts):
        r = ref_logits_list[s].astype(np.float64)
        g = gpu_logits[s, : cfg.unpadded_vocab_size].astype(np.float64)
        cos = float(np.dot(r, g) / (np.linalg.norm(r) * np.linalg.norm(g)))
        cos_sims.append(cos)

    replay.register_program("real_mtp_draft", draft_replay_ops)
    bench = dict(replay.benchmark_registered_program("real_mtp_draft", 250, 2, 5, False))
    draft_ms = float(bench["gpu_median_us"]) / 1000.0
    print(
        f"\n[Real mtp.safetensors DSpark GPU Parity] min_cos={min(cos_sims):.6f} "
        f"ref_toks={ref_tokens} gpu_toks={gpu_tokens} draft_p50={draft_ms:.2f} ms"
    )
    assert min(cos_sims) > 0.999, f"Real mtp.safetensors cosine_sim below 0.999: {cos_sims}"
    assert gpu_tokens == ref_tokens, f"Real mtp.safetensors top-1 mismatch: gpu={gpu_tokens} vs ref={ref_tokens}"


def test_inkling2_grammar_mask_gpu_enforcement(tmp_path: Path) -> None:
    """Verify ``abi.grammar_mask`` strictly constrains ``philox_sample_f32`` in ``terminal_prefill`` & ``decode_b1``."""
    cfg = make_seeded_inkling2_smoke_config()
    ref = make_seeded_inkling2_reference(cfg, seed=20261216, dtype=torch.float32)
    bundle = export_inkling2_mini_ingot(
        output_path=tmp_path / "ink2_grammar_test.safetensors",
        arm_name="bf16",
        speculative_method="none",
        config=cfg,
        reference_model=ref,
        max_active=2,
        kv_cap=64,
        num_state_rows=6,
        max_scratch_tokens=16,
    )
    runner = Inkling2MiniMetalRunner(bundle)
    aid = runner.alloc_ids
    mask_words = (cfg.vocab_size + 31) // 32

    def _build_mask(allowed_ids: list[int]) -> bytes:
        words = np.zeros((mask_words,), dtype=np.uint32)
        for tid in allowed_ids:
            words[tid >> 5] |= np.uint32(1 << (tid & 31))
        return words.tobytes()

    # 1. Run unconstrained terminal_prefill to find raw argmax token
    runner.replay.write_buffer(aid["abi.request_slots"], np.array([1, 0], dtype=np.int32).tobytes(), 0)
    runner.replay.write_buffer(aid["abi.request_gens"], np.array([1, 0], dtype=np.int64).tobytes(), 0)
    runner.replay.write_buffer(aid["abi.query_lengths"], np.array([4, 0], dtype=np.int32).tobytes(), 0)
    runner.replay.write_buffer(aid["abi.prompt_tokens"], np.array([3, 7, 11, 5] + [0] * 12, dtype=np.int32).tobytes(), 0)
    runner.replay.write_buffer(aid["abi.prompt_positions"], np.array([0, 1, 2, 3] + [-1] * 12, dtype=np.int32).tobytes(), 0)
    runner.replay.write_buffer(aid["abi.consumed_tokens"], np.array([0, 0], dtype=np.int64).tobytes(), 0)
    runner.replay.write_buffer(aid["abi.sampling_params"], struct.pack("<6f2I", 0.01, 1.0, 0.0, 1.0, 0.0, 0.0, 0, 24), 0)
    runner.replay.replay_program(runner._prog_ops["terminal_prefill_16"], True)
    unconstrained_tok = int(np.frombuffer(runner.replay.read_buffer(aid["abi.sampled_tokens"], 0, 4), dtype=np.int32)[0])
    prefill_logits = np.frombuffer(runner.replay.read_buffer(aid["abi.logits_out"], 0, cfg.vocab_size * 4), dtype=np.float32).copy()

    # 2. Pick 3 allowed tokens strictly excluding unconstrained_tok and re-run terminal_prefill
    allowed = [t for t in (17, 42, 99, 123) if t != unconstrained_tok][:3]
    expected_tok = max(allowed, key=lambda t: float(prefill_logits[t]))
    runner.clear_kv_and_state()
    runner.replay.write_buffer(aid["abi.grammar_mask"], _build_mask(allowed), 0)
    runner.replay.replay_program(runner._prog_ops["terminal_prefill_16"], True)
    masked_pre_tok = int(np.frombuffer(runner.replay.read_buffer(aid["abi.sampled_tokens"], 0, 4), dtype=np.int32)[0])
    assert masked_pre_tok in allowed and masked_pre_tok == expected_tok, (
        f"terminal_prefill grammar mask violation: got {masked_pre_tok}, expected {expected_tok} from {allowed}"
    )

    # 3. Verify decode_b1 strictly enforces a different grammar mask (disallowing unconstrained decode argmax)
    runner.replay.write_buffer(aid["abi.decode_tokens"], np.array([masked_pre_tok, 0], dtype=np.int32).tobytes(), 0)
    runner.replay.write_buffer(aid["abi.decode_positions"], np.array([4, -1], dtype=np.int32).tobytes(), 0)
    runner.replay.write_buffer(aid["abi.consumed_tokens"], np.array([4, 0], dtype=np.int64).tobytes(), 0)
    runner.replay.write_buffer(aid["abi.grammar_mask"], bytes([0xFF] * (mask_words * 4)), 0)
    runner.replay.replay_program(runner._prog_ops["decode_b1"], True)
    unconstrained_dec = int(np.frombuffer(runner.replay.read_buffer(aid["abi.sampled_tokens"], 0, 4), dtype=np.int32)[0])
    dec_logits = np.frombuffer(runner.replay.read_buffer(aid["abi.logits_out"], 0, cfg.vocab_size * 4), dtype=np.float32).copy()

    allowed_dec = [t for t in (13, 55, 88, 150) if t != unconstrained_dec][:3]
    expected_dec = max(allowed_dec, key=lambda t: float(dec_logits[t]))
    # Replay same decode step from clean prefix with strict grammar mask
    runner.clear_kv_and_state()
    runner.replay.write_buffer(aid["abi.grammar_mask"], _build_mask(allowed), 0)
    runner.replay.replay_program(runner._prog_ops["terminal_prefill_16"], True)
    runner.replay.write_buffer(aid["abi.grammar_mask"], _build_mask(allowed_dec), 0)
    runner.replay.replay_program(runner._prog_ops["decode_b1"], True)
    masked_dec_tok = int(np.frombuffer(runner.replay.read_buffer(aid["abi.sampled_tokens"], 0, 4), dtype=np.int32)[0])
    assert masked_dec_tok in allowed_dec and masked_dec_tok == expected_dec, (
        f"decode_b1 grammar mask violation: got {masked_dec_tok}, expected {expected_dec} from {allowed_dec}"
    )


def test_inkling2_m35_fused_qgrkv_nvfp4_e128_and_op_count_gate(tmp_path: Path) -> None:
    """M3.5 real-shape Apple M5 Pro GPU parity, roofline bandwidth, and op-count gate:
    1. Canonical 24-physical / 48-logical layer ``decode_b1`` forward op count <= 850 (down from 1,548).
    2. Fused Q+gate+rel+K+V BF16 GEMV (8576x2304): < 1e-4 parity vs separate projections at M=1 & M=8,
       M=8 <= 1.25x of M=1, and >= 250 GB/s cold DRAM bandwidth.
    3. Real-shape NVFP4 SiTU MoE (H=2304, I=1152, E=128, top_k=8): < 1e-3 parity vs FP64 at M=1 & M=8
       grouped (32 unique experts), w2 M=1 >= 230 GB/s, and M=8 grouped 32u >= 210 GB/s (fast vs 8xM1 & old M=8).
    """
    import superalloy_crucible as crucible
    from alloys.recipes.inkling2_mini.exporter import (
        INKLING2_GLUE_MSL,
        _ParamArena,
        _build_inkling2_forward_ops,
        _build_inkling2_kernel_specs,
        _bundle_op_to_replay_op,
        _compute_inkling2_scratch_layout,
        _dispatch_op,
        _pack_ink2_fused_qgrkv_params,
        _pack_ink2_gemm_params,
        _pack_ink2_situ_params,
        _pack_nvfp4_experts_3d,
        _preprocess_msl_source,
    )
    from alloys.recipes.inkling2_mini.spec import INKLING2_MINI_GEOMETRY, Inkling2MiniConfig
    from alloys.recipes.qwen3_dense.exporter import f32_to_bf16_u16

    # --- 1. Canonical 48-visit decode_b1 op-count gate (<= 850 vs 1,548 baseline) ---
    cfg_real = INKLING2_MINI_GEOMETRY
    _, pipe_specs = _build_inkling2_kernel_specs(include_m3_grain=False)
    pso_dummy = {s["archive_label"]: idx for idx, s in enumerate(pipe_specs)}

    class _DummyAlloc(dict[str, int]):
        def __missing__(self, key: str) -> int:
            v = len(self) + 1
            self[key] = v
            return v

    alloc_dummy = _DummyAlloc()
    for l_idx in range(cfg_real.num_hidden_layers):
        _ = alloc_dummy[f"L{l_idx}.w13.p" if l_idx in cfg_real.nvfp4_expert_layers else f"L{l_idx}.w13.fp8"]
    sl_real, _ = _compute_inkling2_scratch_layout(cfg_real, max_m=8, speculative_method="dflash2")
    dec_ops = _build_inkling2_forward_ops(
        cfg=cfg_real,
        m=1,
        alloc_ids=alloc_dummy,
        param_arena=_ParamArena(),
        pso_map=pso_dummy,
        scratch_layout=sl_real,
        kv_cap=2048,
        cont_row_bytes=16384,
        num_state_rows=4,
        expert_mode="nvfp4",
        expert_meta={},
        spec_sconv_mode=False,
    )
    dec_bar2 = sum(1 for op in dec_ops if op["barrier_before"] == 2)
    print(f"\n[M3.5 Canonical decode_b1] total_ops={len(dec_ops)} (was 1,548), bar2={dec_bar2} (was 1,139)")
    assert len(dec_ops) <= 850, f"Canonical decode_b1 op count too high: {len(dec_ops)} > 850"

    # Compile minimal kernel set for Part 2 & Part 3
    glue_src = _preprocess_msl_source(INKLING2_GLUE_MSL)
    kernels = [
        ("ink2_gemv_bf16_bf16", 128),
        ("ink2_gemm_smallm_bf16_bf16", 128),
        ("ink2_fused_qgrkv_bf16", 128),
        ("ink2_fused_qgrkv_smallm_bf16", 128),
        ("ink2_moe_group_smallm", 128),
        ("ink2_situ_moe_w13_nvfp4", 128),
        ("ink2_situ_moe_w2_nvfp4", 128),
        ("ink2_situ_moe_w13_nvfp4_grouped", 128),
        ("ink2_situ_moe_w2_nvfp4_grouped", 128),
        ("ink2_situ_moe_w2_reduce_bf16", 0),
    ]
    archive_path = tmp_path / "m35_gate.mtl4archive"
    crucible.compile_mtl4_archive(
        [
            {"name": fn, "label": fn, "source_utf8": glue_src, "include_dir": None, "req_threads_x": tx, "support_icb": False}
            for fn, tx in kernels
        ],
        str(archive_path),
    )

    def _to_f32_bf16(raw: bytes) -> np.ndarray:
        return (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)

    rng = np.random.default_rng(20261217)

    # --- 2. Fused Q+gate+rel+K+V BF16 GEMV (8576x2304, M=1 & M=8) ---
    replay = crucible.QualificationReplay.from_archive(str(archive_path))
    pso = {fn: int(replay.load_pipeline(fn, fn, tx, False)["pipeline_idx"]) for fn, tx in kernels}

    k_in, m_batch = 2304, 8
    nq, ng, nr, nk, nv = 3072, 3072, 384, 1024, 1024
    n_tot = nq + ng + nr + nk + nv  # 8576
    aq = f32_to_bf16_u16(rng.normal(0.0, 0.25, size=(m_batch, k_in)).astype(np.float32))
    ak = f32_to_bf16_u16(rng.normal(0.0, 0.25, size=(m_batch, k_in)).astype(np.float32))
    av = f32_to_bf16_u16(rng.normal(0.0, 0.25, size=(m_batch, k_in)).astype(np.float32))
    w_qgrkv = f32_to_bf16_u16(rng.normal(0.0, 0.03, size=(n_tot, k_in)).astype(np.float32))
    w_qgrkv_bytes = w_qgrkv.tobytes()
    # 4 distinct weight buffers (4 * 39.5 MB = 158 MB > 48 MB SLC) for true cold-DRAM BW!
    for i in range(4):
        replay.allocate_buffer(100 + i, len(w_qgrkv_bytes), False)
        replay.write_buffer(100 + i, w_qgrkv_bytes, 0)

    q_bufs = {
        1: aq.tobytes(),
        2: ak.tobytes(),
        3: av.tobytes(),
        4: bytes(m_batch * nq * 2),
        5: bytes(m_batch * ng * 2),
        6: bytes(m_batch * nr * 2),
        7: bytes(m_batch * nk * 2),
        8: bytes(m_batch * nv * 2),
        9: bytes(256),
        10: _pack_ink2_fused_qgrkv_params(1, k_in, nq, ng, nr, nk, nv, 0),
        11: _pack_ink2_fused_qgrkv_params(m_batch, k_in, nq, ng, nr, nk, nv, 0),
        12: bytes(m_batch * nq * 2),
        13: bytes(m_batch * ng * 2),
        14: bytes(m_batch * nr * 2),
        15: bytes(m_batch * nk * 2),
        16: bytes(m_batch * nv * 2),
        17: _pack_ink2_gemm_params(1, nq, k_in, k_in, k_in, nq),
        18: _pack_ink2_gemm_params(1, nr, k_in, k_in, k_in, nr),
        19: _pack_ink2_gemm_params(1, nk, k_in, k_in, k_in, nk),
        20: _pack_ink2_gemm_params(m_batch, nq, k_in, k_in, k_in, nq),
        21: _pack_ink2_gemm_params(m_batch, nr, k_in, k_in, k_in, nr),
        22: _pack_ink2_gemm_params(m_batch, nk, k_in, k_in, k_in, nk),
    }
    for bid, data in q_bufs.items():
        replay.allocate_buffer(bid, max(len(data), 256), False)
        replay.write_buffer(bid, data, 0)

    def _fused_qgrkv_op(w_bid: int, is_m8: bool, bar: int) -> dict[str, Any]:
        fn = "ink2_fused_qgrkv_smallm_bf16" if is_m8 else "ink2_fused_qgrkv_bf16"
        return _bundle_op_to_replay_op(
            _dispatch_op(
                pso[fn],
                ((n_tot + 3) // 4, 1, 1),
                (128, 1, 1),
                [
                    (0, 1, 0),
                    (1, 2, 0),
                    (2, 3, 0),
                    (3, w_bid, 0),
                    (4, 4, 0),
                    (5, 5, 0),
                    (6, 6, 0),
                    (7, 7, 0),
                    (8, 8, 0),
                    (9, 9, 0),
                    (10, 11 if is_m8 else 10, 0),
                ],
                barrier_before=bar,
            )
        )

    def _sep_qgrkv_ops(is_m8: bool) -> list[dict[str, Any]]:
        fn = "ink2_gemm_smallm_bf16_bf16" if is_m8 else "ink2_gemv_bf16_bf16"
        pq, pr, pk = (20, 21, 22) if is_m8 else (17, 18, 19)
        return [
            _bundle_op_to_replay_op(_dispatch_op(pso[fn], ((nq + 3) // 4, 1, 1), (128, 1, 1), [(0, 1, 0), (1, 100, 0), (2, 12, 0), (3, pq, 0)], barrier_before=0)),
            _bundle_op_to_replay_op(_dispatch_op(pso[fn], ((ng + 3) // 4, 1, 1), (128, 1, 1), [(0, 1, 0), (1, 100, nq * k_in * 2), (2, 13, 0), (3, pq, 0)], barrier_before=0)),
            _bundle_op_to_replay_op(_dispatch_op(pso[fn], ((nr + 3) // 4, 1, 1), (128, 1, 1), [(0, 1, 0), (1, 100, (nq + ng) * k_in * 2), (2, 14, 0), (3, pr, 0)], barrier_before=0)),
            _bundle_op_to_replay_op(_dispatch_op(pso[fn], ((nk + 3) // 4, 1, 1), (128, 1, 1), [(0, 2, 0), (1, 100, (nq + ng + nr) * k_in * 2), (2, 15, 0), (3, pk, 0)], barrier_before=0)),
            _bundle_op_to_replay_op(_dispatch_op(pso[fn], ((nv + 3) // 4, 1, 1), (128, 1, 1), [(0, 3, 0), (1, 100, (nq + ng + nr + nk) * k_in * 2), (2, 16, 0), (3, pk, 0)], barrier_before=0)),
        ]

    for tag, is_m8, rows in (("M=1", False, 1), ("M=8", True, m_batch)):
        replay.replay_program([_fused_qgrkv_op(100, is_m8, 0)], False)
        replay.replay_program(_sep_qgrkv_ops(is_m8), False)
        max_d = 0.0
        for f_id, s_id, dim in ((4, 12, nq), (5, 13, ng), (6, 14, nr), (7, 15, nk), (8, 16, nv)):
            sz = rows * dim * 2
            max_d = max(max_d, float(np.max(np.abs(_to_f32_bf16(replay.read_buffer(f_id, 0, sz)) - _to_f32_bf16(replay.read_buffer(s_id, 0, sz))))))
        assert max_d < 1e-4, f"Fused QGRKV ({tag}) parity failed: max_abs_diff={max_d}"

    replay.register_program("qgrkv_m1_4x", [_fused_qgrkv_op(100 + i, False, 0 if i == 0 else 2) for i in range(4)])
    replay.register_program("qgrkv_m8_4x", [_fused_qgrkv_op(100 + i, True, 0 if i == 0 else 2) for i in range(4)])
    replay.benchmark_registered_program("qgrkv_m1_4x", 250, 4, 8, False)
    q_m1_us = float(dict(replay.benchmark_registered_program("qgrkv_m1_4x", 250, 4, 16, False))["gpu_median_us"]) / 4.0
    q_m8_us = float(dict(replay.benchmark_registered_program("qgrkv_m8_4x", 250, 4, 16, False))["gpu_median_us"]) / 4.0
    q_bytes = n_tot * k_in * 2
    q_m1_gbs = q_bytes / (q_m1_us * 1e3)
    q_m8_gbs = q_bytes / (q_m8_us * 1e3)
    q_ratio = q_m8_us / max(q_m1_us, 1e-6)
    print(f"[M3.5 Fused QGRKV 8576x2304] M=1={q_m1_us:.1f} us ({q_m1_gbs:.1f} GB/s), M=8={q_m8_us:.1f} us ({q_m8_gbs:.1f} GB/s), ratio={q_ratio:.2f}x")
    assert q_m1_gbs >= 250.0 and q_m8_gbs >= 250.0, f"Fused QGRKV BW too low: M=1={q_m1_gbs:.1f}, M=8={q_m8_gbs:.1f} GB/s"
    assert q_ratio <= 1.25, f"Fused QGRKV M=8/M=1 ratio too high: {q_ratio:.2f}x"

    del replay, w_qgrkv, w_qgrkv_bytes

    # --- 3. Real-shape NVFP4 MoE (H=2304, I=1152, E=128, top_k=8) FP64 parity + cold BW ---
    e2m1_lut = np.array(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float64
    )

    def _dequant_nvfp4(packed_e: np.ndarray, scales_e: np.ndarray, outer_e: float, k_real: int) -> np.ndarray:
        u8 = scales_e
        e = ((u8 >> 3) & 0xF).astype(np.int32)
        m_bits = (u8 & 0x7).astype(np.float64)
        sc = np.where(e == 0, (m_bits / 8.0) * (2.0 ** -6), (1.0 + m_bits / 8.0) * (2.0 ** (e - 7)))
        sc = np.where(((u8 >> 7) & 1) > 0, -sc, sc)[:, :, None]
        unp = np.empty((packed_e.shape[0], packed_e.shape[1] * 2), dtype=np.float64)
        unp[:, 0::2] = e2m1_lut[packed_e & 0xF]
        unp[:, 1::2] = e2m1_lut[(packed_e >> 4) & 0xF]
        return (unp.reshape(packed_e.shape[0], -1, 16) * sc).reshape(packed_e.shape[0], -1)[:, :k_real] * float(outer_e)

    replay = crucible.QualificationReplay.from_archive(str(archive_path))
    pso = {fn: int(replay.load_pipeline(fn, fn, tx, False)["pipeline_idx"]) for fn, tx in kernels}

    h_dim, i_dim, e_cnt, top_k = 2304, 1152, 128, 8
    moe_cfg = Inkling2MiniConfig(hidden_size=h_dim, intermediate_size=i_dim, n_routed_experts=e_cnt, num_experts_per_tok=top_k)
    x_bf16 = f32_to_bf16_u16(rng.normal(0.0, 0.15, size=(m_batch, h_dim)).astype(np.float32))
    x_f64 = ((x_bf16.astype(np.uint32) << np.uint32(16)).view(np.float32)).astype(np.float64)
    ew = rng.uniform(0.5, 1.5, size=(m_batch, top_k)).astype(np.float32)

    p13_32, s13_32, o13_32 = _pack_nvfp4_experts_3d(rng.normal(0.0, 0.025, size=(32, 2 * i_dim, h_dim)).astype(np.float32))
    p2_32, s2_32, o2_32 = _pack_nvfp4_experts_3d(rng.normal(0.0, 0.025, size=(32, h_dim, i_dim)).astype(np.float32))
    p13 = np.ascontiguousarray(np.tile(p13_32, (4, 1, 1)))
    s13 = np.ascontiguousarray(np.tile(s13_32, (4, 1, 1)))
    o13 = np.ascontiguousarray(np.tile(o13_32, (4,)))
    p2 = np.ascontiguousarray(np.tile(p2_32, (4, 1, 1)))
    s2 = np.ascontiguousarray(np.tile(s2_32, (4, 1, 1)))
    o2 = np.ascontiguousarray(np.tile(o2_32, (4,)))
    k13_pad, k2_pad = p13.shape[2] * 2, p2.shape[2] * 2

    eids_32u = np.array([[((m_i * 4 + s_i) % 32) * 3 + 1 for s_i in range(top_k)] for m_i in range(m_batch)], dtype=np.int32)
    assert len(np.unique(eids_32u)) == 32
    eids_m1_sets = [np.array([[(k * 8 + s_i) for s_i in range(top_k)]], dtype=np.int32) for k in range(4)]

    # Exact FP64 reference for M=0..7
    ref_m = np.zeros((m_batch, h_dim), dtype=np.float64)
    for m_i in range(m_batch):
        for s_i in range(top_k):
            eid = int(eids_32u[m_i, s_i])
            w13_d = _dequant_nvfp4(p13[eid], s13[eid], float(o13[eid]), h_dim)
            g = w13_d[0::2] @ x_f64[m_i]
            u = w13_d[1::2] @ x_f64[m_i]
            g_cap = moe_cfg.mlp_gate_softcap * np.tanh(g / moe_cfg.mlp_gate_softcap)
            u_cap = moe_cfg.mlp_up_softcap * np.tanh(u / moe_cfg.mlp_up_softcap)
            act = ((g_cap / (1.0 + np.exp(-g))) * u_cap) * float(ew[m_i, s_i])
            act_bf16 = ((f32_to_bf16_u16(act.astype(np.float32)).astype(np.uint32) << np.uint32(16)).view(np.float32)).astype(np.float64)
            w2_d = _dequant_nvfp4(p2[eid], s2[eid], float(o2[eid]), i_dim)
            ref_m[m_i] += w2_d @ act_bf16

    m_bufs = {
        1: x_bf16.tobytes(),
        2: eids_32u.tobytes(),
        3: ew.tobytes(),
        4: bytes(m_batch * top_k * i_dim * 2),
        5: bytes(m_batch * h_dim * 2),
        6: bytes(m_batch * h_dim * 2),
        7: bytes(m_batch * top_k * 4),
        8: bytes(m_batch * top_k * 4),
        9: bytes(m_batch * top_k * 8 * 4),
        10: bytes(256),
        11: bytes(m_batch * top_k * h_dim * 4),
        12: p13.tobytes(),
        13: s13.tobytes(),
        14: o13.tobytes(),
        15: p2.tobytes(),
        16: s2.tobytes(),
        17: o2.tobytes(),
        18: _pack_ink2_situ_params(m_batch, moe_cfg, k_padded=k13_pad, scale_stride=k13_pad // 16),
        19: _pack_ink2_situ_params(m_batch, moe_cfg, k_padded=k2_pad, scale_stride=k2_pad // 16),
        20: _pack_ink2_situ_params(1, moe_cfg, k_padded=k13_pad, scale_stride=k13_pad // 16),
        21: _pack_ink2_situ_params(1, moe_cfg, k_padded=k2_pad, scale_stride=k2_pad // 16),
    }
    for k in range(4):
        m_bufs[30 + k] = eids_m1_sets[k].tobytes()
    for bid, data in m_bufs.items():
        replay.allocate_buffer(bid, max(len(data), 256), False)
        replay.write_buffer(bid, data, 0)

    nv_m1_ref = [
        _bundle_op_to_replay_op(_dispatch_op(pso["ink2_situ_moe_w13_nvfp4"], ((i_dim + 1) // 2, top_k, 1), (128, 1, 1), [(0, 1, 0), (1, 12, 0), (2, 13, 0), (3, 14, 0), (4, 2, 0), (5, 3, 0), (6, 4, 0), (7, 20, 0)], barrier_before=0)),
        _bundle_op_to_replay_op(_dispatch_op(pso["ink2_situ_moe_w2_nvfp4"], ((h_dim + 3) // 4, 1, 1), (128, 1, 1), [(0, 4, 0), (1, 15, 0), (2, 16, 0), (3, 17, 0), (4, 2, 0), (5, 5, 0), (6, 21, 0)], barrier_before=2)),
    ]
    nv_grp_32u = [
        _bundle_op_to_replay_op(_dispatch_op(pso["ink2_moe_group_smallm"], (1, 1, 1), (128, 1, 1), [(0, 2, 0), (1, 7, 0), (2, 8, 0), (3, 9, 0), (4, 10, 0), (5, 18, 0)], barrier_before=0)),
        _bundle_op_to_replay_op(_dispatch_op(pso["ink2_situ_moe_w13_nvfp4_grouped"], ((i_dim + 3) // 4, m_batch * top_k, 1), (128, 1, 1), [(0, 1, 0), (1, 12, 0), (2, 13, 0), (3, 14, 0), (4, 7, 0), (5, 8, 0), (6, 9, 0), (7, 10, 0), (8, 3, 0), (9, 4, 0), (10, 18, 0)], barrier_before=2)),
        _bundle_op_to_replay_op(_dispatch_op(pso["ink2_situ_moe_w2_nvfp4_grouped"], ((h_dim + 7) // 8, m_batch * top_k, 1), (128, 1, 1), [(0, 4, 0), (1, 15, 0), (2, 16, 0), (3, 17, 0), (4, 7, 0), (5, 8, 0), (6, 9, 0), (7, 10, 0), (8, 11, 0), (9, 19, 0)], barrier_before=2)),
        _bundle_op_to_replay_op(_dispatch_op(pso["ink2_situ_moe_w2_reduce_bf16"], ((h_dim + 255) // 256, m_batch, 1), (256, 1, 1), [(0, 11, 0), (1, 2, 0), (2, 6, 0), (3, 19, 0)], barrier_before=2)),
    ]
    nv_old_32u = [
        _bundle_op_to_replay_op(_dispatch_op(pso["ink2_situ_moe_w13_nvfp4"], ((i_dim + 1) // 2, m_batch * top_k, 1), (128, 1, 1), [(0, 1, 0), (1, 12, 0), (2, 13, 0), (3, 14, 0), (4, 2, 0), (5, 3, 0), (6, 4, 0), (7, 18, 0)], barrier_before=0)),
        _bundle_op_to_replay_op(_dispatch_op(pso["ink2_situ_moe_w2_nvfp4"], ((h_dim + 3) // 4, m_batch, 1), (128, 1, 1), [(0, 4, 0), (1, 15, 0), (2, 16, 0), (3, 17, 0), (4, 2, 0), (5, 5, 0), (6, 19, 0)], barrier_before=2)),
    ]
    replay.replay_program(nv_m1_ref, False)
    replay.replay_program(nv_grp_32u, False)
    g_m1 = _to_f32_bf16(replay.read_buffer(5, 0, h_dim * 2))
    g_m8 = _to_f32_bf16(replay.read_buffer(6, 0, m_batch * h_dim * 2)).reshape(m_batch, h_dim)
    m1_fp64_diff = float(np.max(np.abs(g_m1 - ref_m[0])))
    m8_fp64_diff = float(np.max(np.abs(g_m8 - ref_m)))
    assert m1_fp64_diff < 1e-3, f"NVFP4 E=128 M=1 vs FP64 parity failed: {m1_fp64_diff}"
    assert m8_fp64_diff < 1e-3, f"NVFP4 E=128 M=8 grouped vs FP64 parity failed: {m8_fp64_diff}"

    # SLC-busted cold DRAM benchmarks (4 disjoint 8-expert sets = 143 MB > 48 MB SLC!)
    nv_m1_cold4: list[dict[str, Any]] = []
    nv_w2_cold4: list[dict[str, Any]] = []
    for k in range(4):
        nv_m1_cold4.append(_bundle_op_to_replay_op(_dispatch_op(pso["ink2_situ_moe_w13_nvfp4"], ((i_dim + 1) // 2, top_k, 1), (128, 1, 1), [(0, 1, 0), (1, 12, 0), (2, 13, 0), (3, 14, 0), (4, 30 + k, 0), (5, 3, 0), (6, 4, 0), (7, 20, 0)], barrier_before=0 if k == 0 else 2)))
        nv_m1_cold4.append(_bundle_op_to_replay_op(_dispatch_op(pso["ink2_situ_moe_w2_nvfp4"], ((h_dim + 3) // 4, 1, 1), (128, 1, 1), [(0, 4, 0), (1, 15, 0), (2, 16, 0), (3, 17, 0), (4, 30 + k, 0), (5, 5, 0), (6, 21, 0)], barrier_before=2)))
        nv_w2_cold4.append(_bundle_op_to_replay_op(_dispatch_op(pso["ink2_situ_moe_w2_nvfp4"], ((h_dim + 3) // 4, 1, 1), (128, 1, 1), [(0, 4, 0), (1, 15, 0), (2, 16, 0), (3, 17, 0), (4, 30 + k, 0), (5, 5, 0), (6, 21, 0)], barrier_before=0 if k == 0 else 2)))

    replay.register_program("nv_m1_cold4", nv_m1_cold4)
    replay.register_program("nv_w2_cold4", nv_w2_cold4)
    replay.register_program("nv_old_32u", nv_old_32u)
    replay.register_program("nv_grp_32u", nv_grp_32u)
    replay.benchmark_registered_program("nv_grp_32u", 250, 4, 8, False)
    w2_m1_us = float(dict(replay.benchmark_registered_program("nv_w2_cold4", 250, 4, 16, False))["gpu_median_us"]) / 4.0
    m1_cold_us = float(dict(replay.benchmark_registered_program("nv_m1_cold4", 250, 4, 16, False))["gpu_median_us"]) / 4.0
    old_32u_us = float(dict(replay.benchmark_registered_program("nv_old_32u", 250, 4, 16, False))["gpu_median_us"])
    grp_32u_us = float(dict(replay.benchmark_registered_program("nv_grp_32u", 250, 4, 16, False))["gpu_median_us"])

    true_w2_bytes = top_k * h_dim * (i_dim // 2 + i_dim // 16)
    true_m1_bytes = top_k * (2 * i_dim * (h_dim // 2 + h_dim // 16) + h_dim * (i_dim // 2 + i_dim // 16))
    w2_m1_gbs = true_w2_bytes / (w2_m1_us * 1e3)
    m1_gbs = true_m1_bytes / (m1_cold_us * 1e3)
    grp_32u_gbs = (4.0 * true_m1_bytes) / (grp_32u_us * 1e3)
    print(
        f"[M3.5 NVFP4 E=128] FP64 max_diff=(M1={m1_fp64_diff:.2e}, M8={m8_fp64_diff:.2e}) "
        f"w2_M1={w2_m1_us:.1f} us ({w2_m1_gbs:.1f} GB/s), M1={m1_cold_us:.1f} us ({m1_gbs:.1f} GB/s), "
        f"M8_32u={grp_32u_us:.1f} us ({grp_32u_gbs:.1f} GB/s, vs_8xM1={(8*m1_cold_us)/grp_32u_us:.2f}x, vs_old={old_32u_us/grp_32u_us:.2f}x)"
    )
    assert w2_m1_gbs >= 230.0, f"w2 M=1 cold DRAM BW below 230 GB/s: {w2_m1_gbs:.1f} GB/s"
    assert grp_32u_gbs >= 210.0, f"M=8 grouped 32u cold DRAM BW below 210 GB/s: {grp_32u_gbs:.1f} GB/s"
    assert grp_32u_us < old_32u_us * 0.85, f"M=8 grouped 32u not significantly faster than ungrouped: {grp_32u_us:.1f} vs {old_32u_us:.1f} us"


def test_inkling2_m35b_dflash2_2stage_selector_bf16_mma_and_nvfp4_moe_gate(tmp_path: Path) -> None:
    """M3.5b Turbo real-shape Apple M5 Pro GPU gate:
    1. 2-stage parallel DFlash2 selector (K=7, V=201088, valid_V=201024, top_k=32, rank=256):
       100% bit-exact CPU-vs-GPU token parity across edge cases (exact cross-tile & intra-thread ties,
       40 clustered top elements in 1 thread, NaNs, padded vocab masking, active_k clamp, temperature > 0)
       AND warmed GPU time strictly < 120 us (vs 42,436 us before!).
    2. Hardware simdgroup_bfloat8x8 MMA small-M BF16 kernels (`ink2_gemm_smallm_bf16_mma_f32/bf16`):
       parity across M=2,7,8,13 & unaligned N=1031, plus real lm_head (201024x2304) M=8/M=7 vs M=1 speed.
    3. Hybrid MMA + pair-LUT grouped NVFP4 SiTU MoE (H=2304, I=1152, E=128, top_k=8, M=8):
       parity across shared-8u (cnt=8), mixed (cnt=1..8), diverse-32u (cnt=2), diverse-64u (cnt=1),
       plus warmed cold-DRAM timings for shared-8u and diverse-32u (>= 245 GB/s!).
    """
    import struct

    import grain
    import superalloy_crucible as crucible
    from alloys.recipes.inkling2_mini.exporter import (
        INKLING2_GLUE_MSL,
        _bundle_op_to_replay_op,
        _dispatch_op,
        _pack_ink2_df2_select_params,
        _pack_ink2_gemm_params,
        _pack_ink2_situ_params,
        _pack_nvfp4_experts_3d,
        _preprocess_msl_source,
        _select_ink2_bf16_gemm_dispatch,
    )
    from alloys.recipes.inkling2_mini.spec import Inkling2MiniConfig
    from alloys.recipes.qwen3_dense.exporter import f32_to_bf16_u16

    glue_src = _preprocess_msl_source(INKLING2_GLUE_MSL)
    kernels = [
        ("ink2_dflash2_selector_topk_tile_f32", 128),
        ("ink2_dflash2_selector_chain_f32", 256),
        ("ink2_gemv_bf16_f32", 128),
        ("ink2_gemm_smallm_bf16_f32", 128),
        ("ink2_gemm_smallm_bf16_bf16", 128),
        ("ink2_gemm_smallm_bf16_mma_f32", 128),
        ("ink2_gemm_smallm_bf16_mma_bf16", 128),
        ("ink2_moe_group_smallm", 128),
        ("ink2_situ_moe_w13_nvfp4", 128),
        ("ink2_situ_moe_w2_nvfp4", 128),
        ("ink2_situ_moe_w13_nvfp4_grouped", 128),
        ("ink2_situ_moe_w2_nvfp4_grouped", 128),
        ("ink2_situ_moe_w2_reduce_bf16", 0),
    ]
    archive_path = tmp_path / "m35b_gate.mtl4archive"
    crucible.compile_mtl4_archive(
        [
            {"name": fn, "label": fn, "source_utf8": glue_src, "include_dir": None, "req_threads_x": tx, "support_icb": False}
            for fn, tx in kernels
        ],
        str(archive_path),
    )

    def _to_f32_bf16(raw: bytes) -> np.ndarray:
        return (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)

    rng = np.random.default_rng(20261218)

    # --- Part 1: 2-stage DFlash2 selector bit-exact parity + < 120 us speed ---
    replay = crucible.QualificationReplay.from_archive(str(archive_path))
    pso = {fn: int(replay.load_pipeline(fn, fn, tx, False)["pipeline_idx"]) for fn, tx in kernels}

    k_draft, v_pad, valid_v, rank, top_k_sel, num_tiles = 7, 201088, 201024, 256, 32, 16
    logits_real = rng.normal(0.0, 4.0, size=(k_draft, v_pad)).astype(np.float32)
    logits_edge = logits_real.copy()
    logits_edge[0, 100] = 50.0
    logits_edge[0, 104] = 50.0
    logits_edge[0, 108] = 50.0
    logits_edge[0, 100000] = 50.0
    for j in range(40):
        logits_edge[1, j * 512] = 40.0 + j * 0.1
    logits_edge[2, valid_v:] = 1000.0
    logits_edge[3, :1000] = np.nan

    sel_feats = rng.normal(0.0, 0.5, size=(k_draft, rank)).astype(np.float32)
    pred_bf16 = f32_to_bf16_u16(rng.normal(0.0, 0.2, size=(v_pad, rank)).astype(np.float32))
    succ_bf16 = f32_to_bf16_u16(rng.normal(0.0, 0.2, size=(v_pad, rank)).astype(np.float32))
    pred_f32 = (pred_bf16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    succ_f32 = (succ_bf16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    softcap, temp, anchor_tok, base_pos, active_k = 30.0, 0.7, 42, 100, 5

    def _cpu_select(logits_in: np.ndarray) -> tuple[list[int], list[float]]:
        prev_tok = anchor_tok
        toks: list[int] = []
        probs: list[float] = []
        for s in range(k_draft):
            row = logits_in[s, :valid_v]
            valid_idx = np.flatnonzero(~np.isnan(row))
            order = sorted(valid_idx.tolist(), key=lambda i: (-float(row[i]), i))[:top_k_sel]
            coded = pred_f32[prev_tok] * sel_feats[s]
            scores: list[float] = []
            for cid in order:
                u = float(row[cid])
                corr = float(np.dot(succ_f32[cid].astype(np.float64), coded.astype(np.float64)))
                s0 = u + corr if np.isfinite(u) else u
                sc = softcap * float(np.tanh(np.clip(s0 / softcap, -20.0, 20.0))) if np.isfinite(s0) else s0
                scores.append(sc)
            best_c = min(range(len(order)), key=lambda c: (-scores[c] if not np.isnan(scores[c]) else float("inf"), order[c]))
            best_s, best_tok = scores[best_c], order[best_c]
            z = sum(float(np.exp((sc - best_s) / temp)) for sc in scores if np.isfinite(sc))
            toks.append(best_tok)
            probs.append(1.0 / z)
            prev_tok = best_tok
        return toks, probs

    rv_bytes = grain.pack_ring_verify_params(10, k_draft, v_pad, temperature=temp, top_p=1.0, top_k=0)
    p_sel = _pack_ink2_df2_select_params(
        k=k_draft, v=v_pad, valid_v=valid_v, selector_rank=rank, selector_top_k=top_k_sel,
        softcap=softcap, softcap_after_corr=1, num_tiles=num_tiles,
    )
    sel_bufs = {
        1: logits_edge.tobytes(),
        2: bytes(k_draft * 64 * 32 * 4),
        3: bytes(k_draft * 64 * 32 * 4),
        4: sel_feats.tobytes(),
        5: pred_bf16.tobytes(),
        6: succ_bf16.tobytes(),
        7: struct.pack("<I", active_k),
        8: struct.pack("<i", base_pos),
        9: rv_bytes,
        10: np.array([anchor_tok] + [0] * 7, dtype=np.int32).tobytes(),
        11: np.array([base_pos] + [-1] * 7, dtype=np.int32).tobytes(),
        12: bytes(256),
        13: bytes(256),
        14: p_sel,
    }
    for bid, data in sel_bufs.items():
        replay.allocate_buffer(bid, max(len(data), 256), False)
        replay.write_buffer(bid, data, 0)

    op_sel1 = _bundle_op_to_replay_op(
        _dispatch_op(pso["ink2_dflash2_selector_topk_tile_f32"], (num_tiles, k_draft, 1), (128, 1, 1), [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 14, 0)], barrier_before=0)
    )
    op_sel2 = _bundle_op_to_replay_op(
        _dispatch_op(
            pso["ink2_dflash2_selector_chain_f32"],
            (1, 1, 1),
            (256, 1, 1),
            [(0, 2, 0), (1, 3, 0), (2, 4, 0), (3, 5, 0), (4, 6, 0), (5, 7, 0), (6, 8, 0), (7, 9, 0), (8, 10, 0), (9, 11, 0), (10, 12, 0), (11, 13, 0), (12, 14, 0)],
            barrier_before=2,
        )
    )

    for tag, lmat in (("edge_cases", logits_edge), ("realistic", logits_real)):
        cpu_toks, cpu_probs = _cpu_select(lmat)
        replay.write_buffer(1, lmat.tobytes(), 0)
        replay.write_buffer(10, np.array([anchor_tok] + [0] * 7, dtype=np.int32).tobytes(), 0)
        replay.write_buffer(11, np.array([base_pos] + [-1] * 7, dtype=np.int32).tobytes(), 0)
        replay.replay_program([op_sel1, op_sel2], False)
        gpu_toks = np.frombuffer(replay.read_buffer(12, 0, k_draft * 4), dtype=np.int32).tolist()
        gpu_probs = np.frombuffer(replay.read_buffer(13, 0, k_draft * 4), dtype=np.float32).tolist()
        gpu_in_toks = np.frombuffer(replay.read_buffer(10, 0, 8 * 4), dtype=np.int32).tolist()
        gpu_in_pos = np.frombuffer(replay.read_buffer(11, 0, 8 * 4), dtype=np.int32).tolist()
        prob_diff = max(abs(a - b) for a, b in zip(cpu_probs, gpu_probs))
        assert gpu_toks == cpu_toks, f"DFlash2 2-stage selector token mismatch ({tag}): {gpu_toks} vs {cpu_toks}"
        assert prob_diff < 1e-5, f"DFlash2 2-stage selector prob mismatch ({tag}): {prob_diff}"
        assert gpu_in_toks == [anchor_tok] + cpu_toks[:active_k] + [0] * (k_draft - active_k)
        assert gpu_in_pos == [base_pos] + [base_pos + i + 1 for i in range(active_k)] + [-1] * (k_draft - active_k)

    # Warmed GPU timing (20x back-to-back inside 1 CB to measure true GPU execution without idle DVFS ramp)
    batch_all, batch_s1, batch_s2 = [], [], []
    for i in range(20):
        batch_all.append(dict(op_sel1, barrier_before=0 if i == 0 else 2))
        batch_all.append(dict(op_sel2, barrier_before=2))
        batch_s1.append(dict(op_sel1, barrier_before=0 if i == 0 else 2))
        batch_s2.append(dict(op_sel2, barrier_before=0 if i == 0 else 2))
    replay.register_program("sel_all_20x", batch_all)
    replay.register_program("sel_s1_20x", batch_s1)
    replay.register_program("sel_s2_20x", batch_s2)
    replay.benchmark_registered_program("sel_all_20x", 250, 4, 8, False)
    sel_tot_us = float(dict(replay.benchmark_registered_program("sel_all_20x", 250, 5, 20, False))["gpu_median_us"]) / 20.0
    sel_s1_us = float(dict(replay.benchmark_registered_program("sel_s1_20x", 250, 5, 20, False))["gpu_median_us"]) / 20.0
    sel_s2_us = float(dict(replay.benchmark_registered_program("sel_s2_20x", 250, 5, 20, False))["gpu_median_us"]) / 20.0
    print(f"\n[M3.5b 2-Stage DFlash2 Selector K={k_draft} V={valid_v} topK={top_k_sel} R={rank}] TOTAL={sel_tot_us:.1f} us (S1={sel_s1_us:.1f} us, S2={sel_s2_us:.1f} us, was 42,436 us!)")
    assert sel_tot_us < 120.0, f"2-stage DFlash2 selector too slow: {sel_tot_us:.1f} us >= 120 us"

    del replay, logits_real, logits_edge, pred_bf16, succ_bf16, pred_f32, succ_f32

    # --- Part 2: BF16 small-M hardware MMA parity + lm_head (201024x2304) M=8/M=7 vs M=1 ---
    replay = crucible.QualificationReplay.from_archive(str(archive_path))
    pso = {fn: int(replay.load_pipeline(fn, fn, tx, False)["pipeline_idx"]) for fn, tx in kernels}

    for m_chk in (2, 7, 8, 13):
        for n_chk, k_chk in ((1031, 192), (2304, 256), (8200, 128)):
            a_u16 = f32_to_bf16_u16(rng.normal(0.0, 0.25, size=(m_chk, k_chk)).astype(np.float32))
            b_u16 = f32_to_bf16_u16(rng.normal(0.0, 0.1, size=(n_chk, k_chk)).astype(np.float32))
            ref_m = ((a_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)) @ ((b_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)).T
            replay.allocate_buffer(1, a_u16.nbytes, False)
            replay.write_buffer(1, a_u16.tobytes(), 0)
            replay.allocate_buffer(2, b_u16.nbytes, False)
            replay.write_buffer(2, b_u16.tobytes(), 0)
            replay.allocate_buffer(3, m_chk * n_chk * 4, False)
            replay.allocate_buffer(4, m_chk * n_chk * 2, False)
            for out_bf16 in (False, True):
                fn, grid, mode = _select_ink2_bf16_gemm_dispatch(m_chk, n_chk, k_chk, out_bf16=out_bf16)
                replay.allocate_buffer(5, 256, False)
                replay.write_buffer(5, _pack_ink2_gemm_params(m_chk, n_chk, k_chk, k_chk, k_chk, n_chk, mode=mode), 0)
                op = _bundle_op_to_replay_op(_dispatch_op(pso[fn], grid, (128, 1, 1), [(0, 1, 0), (1, 2, 0), (2, 4 if out_bf16 else 3, 0), (3, 5, 0)], barrier_before=0))
                replay.replay_program([op], False)
                if out_bf16:
                    got = _to_f32_bf16(replay.read_buffer(4, 0, m_chk * n_chk * 2)).reshape(m_chk, n_chk)
                    ref_bf = ((f32_to_bf16_u16(ref_m).astype(np.uint32) << np.uint32(16)).view(np.float32))
                    assert float(np.max(np.abs(got - ref_bf))) < 1e-2
                else:
                    got = np.frombuffer(replay.read_buffer(3, 0, m_chk * n_chk * 4), dtype=np.float32).reshape(m_chk, n_chk)
                    assert float(np.max(np.abs(got - ref_m))) < 1e-4

    n_lm, k_lm = 201024, 2304
    a_lm = f32_to_bf16_u16(rng.normal(0.0, 0.2, size=(8, k_lm)).astype(np.float32))
    bt_lm = f32_to_bf16_u16(rng.normal(0.0, 0.02, size=(1024, k_lm)).astype(np.float32))
    b_lm = np.ascontiguousarray(np.tile(bt_lm, ((n_lm + 1023) // 1024, 1))[:n_lm])
    replay.allocate_buffer(1, a_lm.nbytes, False)
    replay.write_buffer(1, a_lm.tobytes(), 0)
    replay.allocate_buffer(2, b_lm.nbytes, False)
    replay.write_buffer(2, b_lm.tobytes(), 0)
    replay.allocate_buffer(3, 8 * n_lm * 4, False)
    replay.allocate_buffer(4, 8 * n_lm * 4, False)
    replay.allocate_buffer(10, 256, False)
    replay.write_buffer(10, _pack_ink2_gemm_params(1, n_lm, k_lm, k_lm, k_lm, n_lm, mode=0), 0)
    replay.allocate_buffer(11, 256, False)
    replay.write_buffer(11, _pack_ink2_gemm_params(8, n_lm, k_lm, k_lm, k_lm, n_lm, mode=0), 0)
    replay.allocate_buffer(12, 256, False)
    replay.write_buffer(12, _pack_ink2_gemm_params(7, n_lm, k_lm, k_lm, k_lm, n_lm, mode=0), 0)

    op_lm_m1 = _bundle_op_to_replay_op(_dispatch_op(pso["ink2_gemv_bf16_f32"], ((n_lm + 3) // 4, 1, 1), (128, 1, 1), [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 10, 0)], barrier_before=0))
    op_lm_m8_ref = _bundle_op_to_replay_op(_dispatch_op(pso["ink2_gemm_smallm_bf16_f32"], ((n_lm + 3) // 4, 1, 1), (128, 1, 1), [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 11, 0)], barrier_before=0))
    op_lm_m8_mma = _bundle_op_to_replay_op(_dispatch_op(pso["ink2_gemm_smallm_bf16_mma_f32"], ((n_lm + 31) // 32, 1, 1), (128, 1, 1), [(0, 1, 0), (1, 2, 0), (2, 4, 0), (3, 11, 0)], barrier_before=0))
    op_lm_m7_mma = _bundle_op_to_replay_op(_dispatch_op(pso["ink2_gemm_smallm_bf16_mma_f32"], ((n_lm + 31) // 32, 1, 1), (128, 1, 1), [(0, 1, 0), (1, 2, 0), (2, 4, 0), (3, 12, 0)], barrier_before=0))

    replay.replay_program([op_lm_m8_ref], False)
    replay.replay_program([op_lm_m8_mma], False)
    lm_diff = float(np.max(np.abs(
        np.frombuffer(replay.read_buffer(3, 0, 8 * n_lm * 4), dtype=np.float32)
        - np.frombuffer(replay.read_buffer(4, 0, 8 * n_lm * 4), dtype=np.float32)
    )))
    assert lm_diff < 1e-4, f"lm_head M=8 MMA parity failed: {lm_diff}"

    replay.register_program("lm_m1", [op_lm_m1])
    replay.register_program("lm_m8_mma", [op_lm_m8_mma])
    replay.register_program("lm_m7_mma", [op_lm_m7_mma])
    replay.benchmark_registered_program("lm_m8_mma", 250, 3, 6, False)
    lm_m1_ms = float(dict(replay.benchmark_registered_program("lm_m1", 250, 3, 12, False))["gpu_median_us"]) / 1000.0
    lm_m8_ms = float(dict(replay.benchmark_registered_program("lm_m8_mma", 250, 3, 12, False))["gpu_median_us"]) / 1000.0
    lm_m7_ms = float(dict(replay.benchmark_registered_program("lm_m7_mma", 250, 3, 12, False))["gpu_median_us"]) / 1000.0
    lm_bytes = n_lm * k_lm * 2
    print(
        f"[M3.5b BF16 MMA lm_head {n_lm}x{k_lm}] M=1={lm_m1_ms:.3f} ms ({lm_bytes/(lm_m1_ms*1e6):.1f} GB/s), "
        f"M=8_MMA={lm_m8_ms:.3f} ms ({lm_bytes/(lm_m8_ms*1e6):.1f} GB/s, ratio={lm_m8_ms/lm_m1_ms:.2f}x), "
        f"M=7_MMA={lm_m7_ms:.3f} ms ({lm_bytes/(lm_m7_ms*1e6):.1f} GB/s), max_diff={lm_diff:.2e}"
    )
    assert lm_m8_ms <= lm_m1_ms * 1.15, f"M=8 MMA lm_head slower than expected vs M=1: {lm_m8_ms:.3f} vs {lm_m1_ms:.3f} ms"

    del replay, b_lm, bt_lm

    # --- Part 3: Hybrid MMA + pair-LUT grouped NVFP4 MoE (H=2304, I=1152, E=128, top_k=8, M=8) ---
    replay = crucible.QualificationReplay.from_archive(str(archive_path))
    pso = {fn: int(replay.load_pipeline(fn, fn, tx, False)["pipeline_idx"]) for fn, tx in kernels}

    h_dim, i_dim, e_cnt, top_k, m_batch = 2304, 1152, 128, 8, 8
    moe_cfg = Inkling2MiniConfig(hidden_size=h_dim, intermediate_size=i_dim, n_routed_experts=e_cnt, num_experts_per_tok=top_k)
    x_bf16 = f32_to_bf16_u16(rng.normal(0.0, 0.15, size=(m_batch, h_dim)).astype(np.float32))
    ew = rng.uniform(0.5, 1.5, size=(m_batch, top_k)).astype(np.float32)

    p13_32, s13_32, o13_32 = _pack_nvfp4_experts_3d(rng.normal(0.0, 0.025, size=(32, 2 * i_dim, h_dim)).astype(np.float32))
    p2_32, s2_32, o2_32 = _pack_nvfp4_experts_3d(rng.normal(0.0, 0.025, size=(32, h_dim, i_dim)).astype(np.float32))
    p13 = np.ascontiguousarray(np.tile(p13_32, (4, 1, 1)))
    s13 = np.ascontiguousarray(np.tile(s13_32, (4, 1, 1)))
    o13 = np.ascontiguousarray(np.tile(o13_32, (4,)))
    p2 = np.ascontiguousarray(np.tile(p2_32, (4, 1, 1)))
    s2 = np.ascontiguousarray(np.tile(s2_32, (4, 1, 1)))
    o2 = np.ascontiguousarray(np.tile(o2_32, (4,)))
    k13_pad, k2_pad = p13.shape[2] * 2, p2.shape[2] * 2

    eids_8u_sets = [np.tile(np.arange(k * 8, (k + 1) * 8, dtype=np.int32), (m_batch, 1)) for k in range(4)]
    eids_32u = np.array([[((m_i * 4 + s_i) % 32) * 3 + 1 for s_i in range(top_k)] for m_i in range(m_batch)], dtype=np.int32)
    eids_64u = np.arange(64, dtype=np.int32).reshape(m_batch, top_k)
    eids_mix = np.array([[0, 1, 2, 3 + (m_i % 2), 10 + (m_i % 3), 20 + (m_i % 4), 40 + m_i, 60 + m_i] for m_i in range(m_batch)], dtype=np.int32)

    moe_bufs = {
        1: x_bf16.tobytes(),
        2: eids_8u_sets[0].tobytes(),
        3: ew.tobytes(),
        4: bytes(m_batch * top_k * i_dim * 2),
        5: bytes(m_batch * h_dim * 2),
        6: bytes(m_batch * h_dim * 2),
        7: bytes(m_batch * top_k * 4),
        8: bytes(m_batch * top_k * 4),
        9: bytes(m_batch * top_k * 8 * 4),
        10: bytes(256),
        11: bytes(m_batch * top_k * h_dim * 4),
        12: p13.tobytes(),
        13: s13.tobytes(),
        14: o13.tobytes(),
        15: p2.tobytes(),
        16: s2.tobytes(),
        17: o2.tobytes(),
        18: _pack_ink2_situ_params(m_batch, moe_cfg, k_padded=k13_pad, scale_stride=k13_pad // 16),
        19: _pack_ink2_situ_params(m_batch, moe_cfg, k_padded=k2_pad, scale_stride=k2_pad // 16),
        20: _pack_ink2_situ_params(1, moe_cfg, k_padded=k13_pad, scale_stride=k13_pad // 16),
        21: _pack_ink2_situ_params(1, moe_cfg, k_padded=k2_pad, scale_stride=k2_pad // 16),
    }
    for k in range(4):
        moe_bufs[30 + k] = eids_8u_sets[k].tobytes()
    for bid, data in moe_bufs.items():
        replay.allocate_buffer(bid, max(len(data), 256), False)
        replay.write_buffer(bid, data, 0)

    def _ungrouped_ops(eid_bid: int) -> list[dict[str, Any]]:
        return [
            _bundle_op_to_replay_op(_dispatch_op(pso["ink2_situ_moe_w13_nvfp4"], ((i_dim + 1) // 2, m_batch * top_k, 1), (128, 1, 1), [(0, 1, 0), (1, 12, 0), (2, 13, 0), (3, 14, 0), (4, eid_bid, 0), (5, 3, 0), (6, 4, 0), (7, 18, 0)], barrier_before=0)),
            _bundle_op_to_replay_op(_dispatch_op(pso["ink2_situ_moe_w2_nvfp4"], ((h_dim + 3) // 4, m_batch, 1), (128, 1, 1), [(0, 4, 0), (1, 15, 0), (2, 16, 0), (3, 17, 0), (4, eid_bid, 0), (5, 5, 0), (6, 19, 0)], barrier_before=2)),
        ]

    def _grouped_ops(eid_bid: int, bar0: int = 0) -> list[dict[str, Any]]:
        return [
            _bundle_op_to_replay_op(_dispatch_op(pso["ink2_moe_group_smallm"], (1, 1, 1), (128, 1, 1), [(0, eid_bid, 0), (1, 7, 0), (2, 8, 0), (3, 9, 0), (4, 10, 0), (5, 18, 0)], barrier_before=bar0)),
            _bundle_op_to_replay_op(_dispatch_op(pso["ink2_situ_moe_w13_nvfp4_grouped"], ((i_dim + 3) // 4, m_batch * top_k, 1), (128, 1, 1), [(0, 1, 0), (1, 12, 0), (2, 13, 0), (3, 14, 0), (4, 7, 0), (5, 8, 0), (6, 9, 0), (7, 10, 0), (8, 3, 0), (9, 4, 0), (10, 18, 0)], barrier_before=2)),
            _bundle_op_to_replay_op(_dispatch_op(pso["ink2_situ_moe_w2_nvfp4_grouped"], ((h_dim + 7) // 8, m_batch * top_k, 1), (128, 1, 1), [(0, 4, 0), (1, 15, 0), (2, 16, 0), (3, 17, 0), (4, 7, 0), (5, 8, 0), (6, 9, 0), (7, 10, 0), (8, 11, 0), (9, 19, 0)], barrier_before=2)),
            _bundle_op_to_replay_op(_dispatch_op(pso["ink2_situ_moe_w2_reduce_bf16"], ((h_dim + 255) // 256, m_batch, 1), (256, 1, 1), [(0, 11, 0), (1, eid_bid, 0), (2, 6, 0), (3, 19, 0)], barrier_before=2)),
        ]

    for tag, arr in (("shared_8u", eids_8u_sets[0]), ("mixed", eids_mix), ("diverse_32u", eids_32u), ("diverse_64u", eids_64u)):
        replay.write_buffer(2, arr.tobytes(), 0)
        replay.replay_program(_ungrouped_ops(2), False)
        replay.replay_program(_grouped_ops(2), False)
        diff = float(np.max(np.abs(_to_f32_bf16(replay.read_buffer(5, 0, m_batch * h_dim * 2)) - _to_f32_bf16(replay.read_buffer(6, 0, m_batch * h_dim * 2)))))
        assert diff < 1e-3, f"M3.5b grouped NVFP4 MoE ({tag}) parity failed: {diff}"

    s8_cold4: list[dict[str, Any]] = []
    for k in range(4):
        s8_cold4.extend(_grouped_ops(30 + k, bar0=0 if k == 0 else 2))
    replay.register_program("moe_8u_cold4", s8_cold4)
    replay.write_buffer(2, eids_32u.tobytes(), 0)
    replay.register_program("moe_32u", _grouped_ops(2))
    replay.benchmark_registered_program("moe_8u_cold4", 250, 3, 6, False)
    s8_us = float(dict(replay.benchmark_registered_program("moe_8u_cold4", 250, 4, 16, False))["gpu_median_us"]) / 4.0
    s32_us = float(dict(replay.benchmark_registered_program("moe_32u", 250, 4, 16, False))["gpu_median_us"])
    bytes_8u = top_k * (2 * i_dim * (h_dim // 2 + h_dim // 16) + h_dim * (i_dim // 2 + i_dim // 16))
    s8_gbs = bytes_8u / (s8_us * 1e3)
    s32_gbs = (4.0 * bytes_8u) / (s32_us * 1e3)
    print(
        f"[M3.5b NVFP4 Grouped MoE M=8] shared_8u={s8_us:.1f} us ({s8_gbs:.1f} GB/s, 44L={44*s8_us/1000:.2f} ms), "
        f"diverse_32u={s32_us:.1f} us ({s32_gbs:.1f} GB/s)"
    )
    assert s8_us < 320.0, f"M=8 shared-8u grouped NVFP4 MoE too slow: {s8_us:.1f} us >= 320 us"
    assert s32_gbs >= 240.0, f"M=8 diverse-32u grouped NVFP4 MoE BW below 240 GB/s: {s32_gbs:.1f} GB/s"


def test_inkling2_1m_context_uncapped_kv_pages_and_gpu_exec(tmp_path: Path) -> None:
    """Verify Inkling-2-Mini exports cleanly at full 1M (1,048,576) context with uncapped KV_PAGES
    (maximum=0), constant-memory local sliding-window rings, paged 64-bit global KV, and executes
    cleanly on Metal 4 GPU all the way to pos = 1,048,575 (page 8,191)."""
    from dataclasses import replace
    import importlib.util
    import superalloy_crucible as crucible
    from alloys.recipes.inkling2_mini.exporter import (
        Inkling2MiniMetalRunner,
        export_inkling2_mini_ingot,
    )
    from alloys.recipes.inkling2_mini.reference import make_seeded_inkling2_smoke_config
    from alloys.recipes.inkling2_mini.validation import validate_inkling2_mini_config

    qual_path = Path(__file__).resolve().parent.parent / "qualify" / "qualify_rung3_inkling2.py"
    spec_q = importlib.util.spec_from_file_location("_qual_ink2_1m", qual_path)
    assert spec_q is not None and spec_q.loader is not None
    qual_mod = importlib.util.module_from_spec(spec_q)
    spec_q.loader.exec_module(qual_mod)
    _parse_ink2_args = qual_mod._parse_args

    # 1. Verify config validator defaults context_limit=None -> native model_max_length (1M)
    smoke_cfg = make_seeded_inkling2_smoke_config()
    raw_1m = {
        "model_type": "inkling2_loop",
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "eos_token_id": smoke_cfg.eos_token_id,
        "text_config": {
            "num_hidden_layers": smoke_cfg.num_hidden_layers,
            "hidden_size": smoke_cfg.hidden_size,
            "num_attention_heads": smoke_cfg.num_attention_heads,
            "num_key_value_heads": smoke_cfg.num_key_value_heads,
            "head_dim": smoke_cfg.head_dim,
            "d_rel": smoke_cfg.d_rel,
            "rel_extent": smoke_cfg.rel_extent,
            "sliding_window_size": smoke_cfg.sliding_window_size,
            "local_layer_ids": list(smoke_cfg.local_layer_ids),
            "sconv_kernel_size": smoke_cfg.sconv_kernel_size,
            "n_layers_per_attn_res_block": smoke_cfg.n_layers_per_attn_res_block,
            "attn_res_normalize_values": True,
            "n_routed_experts": smoke_cfg.n_routed_experts,
            "num_experts_per_tok": smoke_cfg.num_experts_per_tok,
            "n_shared_experts": 0,
            "intermediate_size": smoke_cfg.intermediate_size,
            "mlp_gate_softcap": smoke_cfg.mlp_gate_softcap,
            "mlp_up_softcap": smoke_cfg.mlp_up_softcap,
            "route_scale": smoke_cfg.route_scale,
            "use_gate_bias": True,
            "vocab_size": smoke_cfg.vocab_size,
            "unpadded_vocab_size": smoke_cfg.unpadded_vocab_size,
            "final_logit_softcapping": smoke_cfg.final_logit_softcapping,
            "qk_l2_clip_threshold": smoke_cfg.qk_l2_clip_threshold,
            "rel_l2_clip_threshold": smoke_cfg.rel_l2_clip_threshold,
            "use_value_norm_no_gamma": True,
            "log_scaling_n_floor": smoke_cfg.log_scaling_n_floor,
            "log_scaling_alpha": smoke_cfg.log_scaling_alpha,
            "rms_norm_eps": smoke_cfg.rms_norm_eps,
            "model_max_length": 1_048_576,
            "loop_config": {
                "core_start": smoke_cfg.loop_config.core_start,
                "core_end": smoke_cfg.loop_config.core_end,
                "num_passes": smoke_cfg.loop_config.num_passes,
                "gate_rank": smoke_cfg.loop_config.gate_rank,
                "is_varloop": False,
            },
        },
        "mtp_config": {
            "hidden_size": smoke_cfg.mtp_config.hidden_size,
            "num_hidden_layers": smoke_cfg.mtp_config.num_hidden_layers,
            "num_attention_heads": smoke_cfg.mtp_config.num_attention_heads,
            "num_key_value_heads": smoke_cfg.mtp_config.num_key_value_heads,
            "head_dim": smoke_cfg.mtp_config.head_dim,
            "intermediate_size": smoke_cfg.mtp_config.intermediate_size,
            "block_size": smoke_cfg.mtp_config.block_size,
            "markov_rank": smoke_cfg.mtp_config.markov_rank,
            "markov_head_type": "rnn_hidden",
            "target_layer_ids": list(smoke_cfg.mtp_config.target_layer_ids),
        },
    }
    cfg_val = validate_inkling2_mini_config(raw_1m, context_limit=None)
    assert cfg_val.context_limit == 1_048_576
    assert cfg_val.page_tokens == 128

    # 2. Verify CLI --context-limit parsing
    ns_default = _parse_ink2_args(["--synthetic-smoke"])
    assert ns_default.context_limit is None
    ns_explicit = _parse_ink2_args(["--checkpoint-dir", "/tmp/x", "--context-limit", "1048576"])
    assert ns_explicit.context_limit == 1_048_576

    # 3. Export synthetic micro-model at full 1M context (page_tokens=128 -> max_pages_per_seq=8192)
    cfg_1m = replace(
        smoke_cfg,
        context_limit=1_048_576,
        model_max_length=1_048_576,
        page_tokens=128,
    )
    ingot_path = tmp_path / "inkling2_1m.safetensors"
    bundle = export_inkling2_mini_ingot(
        output_path=ingot_path,
        arm_name="bf16",
        speculative_method="none",
        config=cfg_1m,
        max_active=4,
        kv_cap=128,
        num_state_rows=8,
        max_scratch_tokens=16,
    )
    assert bundle.config.context_limit == 1_048_576
    assert bundle.extra_metadata["max_pages_per_seq"] == 8_192

    # Local visits only exist as static circular ring kv.V*; global visits ONLY live in dynamic kv.global.V*
    for lv in cfg_1m.local_visit_indices:
        assert f"kv.V{lv}.k" in bundle.alloc_ids
        assert f"kv.global.V{lv}.k" not in bundle.alloc_ids
    for gv in cfg_1m.global_visit_indices:
        assert f"kv.global.V{gv}.k" in bundle.alloc_ids
        assert f"kv.V{gv}.k" not in bundle.alloc_ids

    # Verify signed ingot contract via crucible.verify_ingot (PreparedContract::validate())
    ver = dict(crucible.verify_ingot(str(bundle.ingot_path), bundle.public_key_hex))
    assert ver.get("signature_verified") is True
    assert ver.get("contract_verified") is True
    assert ver.get("alignment_verified") is True

    deployments = ver.get("deployments") or []
    assert deployments
    dep0 = deployments[0]
    assert int(dep0["max_sequence_tokens"]) == 1_048_576
    assert int(dep0["page_tokens"]) == 128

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
    assert len(kv_max_by_name) == 2 * cfg_1m.num_global_visits
    assert all(v == 0 for v in kv_max_by_name.values()), f"Expected uncapped maximum=0, got {kv_max_by_name}"
    assert bt_nbytes_pb == 4 * 8_192 * 4 == 131_072
    assert bt_nbytes_pb % 16_384 == 0

    # 4. Execute on real Metal 4 GPU at low positions AND 1M ceiling pos=1,048,572..1,048,575 (page 8,191!)
    runner = Inkling2MiniMetalRunner(bundle)
    assert runner.max_pages_per_seq == 8_192
    assert len(runner.replay.read_buffer(runner.alloc_ids["abi.page_block_table"], 0, 131_072)) == 131_072
    lg_low, _ = runner.run_prefill([3, 7, 11, 5], [0, 1, 2, 3], state_slot=1)
    assert np.all(np.isfinite(lg_low[:, : cfg_1m.unpadded_vocab_size]))
    assert np.all(np.isneginf(lg_low[:, cfg_1m.unpadded_vocab_size :]))

    # Map logical page 8,191 (tokens 1,048,448..1,048,575) -> physical page 0, rest -1
    bt_1m = [-1] * 8_191 + [0]
    runner.clear_kv_and_state()
    lg_1m_pre, _ = runner.run_prefill(
        [3, 7, 11],
        [1_048_572, 1_048_573, 1_048_574],
        state_slot=1,
        block_table=bt_1m,
    )
    assert np.all(np.isfinite(lg_1m_pre[:, : cfg_1m.unpadded_vocab_size]))
    assert np.all(np.isneginf(lg_1m_pre[:, cfg_1m.unpadded_vocab_size :]))

    lg_1m_dec, _ = runner.run_decode(
        9,
        1_048_575,
        state_slot=1,
        block_table=bt_1m,
    )
    assert np.all(np.isfinite(lg_1m_dec[:, : cfg_1m.unpadded_vocab_size]))
    assert np.all(np.isneginf(lg_1m_dec[:, cfg_1m.unpadded_vocab_size :]))
    assert runner.verify_null_row_zero()


def test_inkling2_w2b_nax_prefill_m32_m128_nvfp4_mxfp8_parity_and_chunked_sconv(tmp_path: Path) -> None:
    """Wave 2B GPU parity for M=32 & M=128 NAX prefill (BF16 NAX linears, grouped NAX NVFP4+MXFP8
    SiTU MoE, flash_prefill_nax_rel_sink_bf16 local+global, parallel sconv, padded tail & chunked prefill).
    """
    from dataclasses import replace

    base_cfg = make_seeded_inkling2_smoke_config()
    cfg = replace(
        base_cfg,
        nvfp4_expert_layers=(0, 1, 2, 3),
        mxfp8_expert_layers=(4, 5),
        sliding_window_size=64,
        context_limit=1024,
        page_tokens=16,
    )
    ref = make_seeded_inkling2_reference(cfg, seed=20261217, dtype=torch.float64)
    rng = np.random.default_rng(20261217)
    prompt_95 = [int(x) for x in rng.integers(1, cfg.unpadded_vocab_size - 1, size=95)]
    next_tok = int(rng.integers(1, cfg.unpadded_vocab_size - 1))

    with torch.no_grad():
        rl_95, _, _, kv_ref_95, sc_ref_95 = ref.forward(
            torch.tensor(prompt_95, dtype=torch.long),
            torch.arange(len(prompt_95), dtype=torch.long),
        )
        rl_dec95, _, _, _, _ = ref.forward(
            torch.tensor([next_tok], dtype=torch.long),
            torch.tensor([len(prompt_95)], dtype=torch.long),
            kv_cache_in=kv_ref_95,
            sconv_histories_in=sc_ref_95,
        )
        rl_25 = rl_95[:25]

    # 1. BF16 arm at M=128 (exercises gemm_bf16_out_{64x64,128x64}, flash_prefill_nax_rel_sink_bf16
    #    local+global, parallel sconv, padded router mask, chunked prefill & poisoned scratch!)
    b_bf16 = export_inkling2_mini_ingot(
        output_path=tmp_path / "ink2_w2b_bf16_m128.safetensors",
        arm_name="bf16",
        speculative_method="none",
        config=cfg,
        reference_model=ref,
        max_active=2,
        kv_cap=160,
        num_state_rows=6,
        max_scratch_tokens=128,
    )
    runner_bf16 = Inkling2MiniMetalRunner(b_bf16)
    gl_95, _ = runner_bf16.run_prefill(prompt_95, list(range(len(prompt_95))), state_slot=1)
    gl_dec95, _ = runner_bf16.run_decode(next_tok, len(prompt_95), state_slot=1)

    r95 = rl_95.numpy()[:, : cfg.unpadded_vocab_size]
    g95 = gl_95[:, : cfg.unpadded_vocab_size]
    cos_bf16_95 = float(np.dot(r95.ravel(), g95.ravel()) / (np.linalg.norm(r95) * np.linalg.norm(g95) + 1e-12))
    assert cos_bf16_95 > 0.999, f"BF16 M=128 NAX prefill cos={cos_bf16_95:.6f}"
    r95_sorted = np.sort(r95, axis=-1)
    r95_margin = r95_sorted[:, -1] - r95_sorted[:, -2]
    clear_r95 = r95_margin > 0.05
    bf16_top1_matches = int(np.sum(np.argmax(r95, axis=-1) == np.argmax(g95, axis=-1)))
    assert bf16_top1_matches >= int(0.95 * len(prompt_95)), (
        f"BF16 M=128 top-1 match too low: {bf16_top1_matches}/{len(prompt_95)}"
    )
    assert np.array_equal(np.argmax(r95[clear_r95], axis=-1), np.argmax(g95[clear_r95], axis=-1)), (
        "BF16 M=128 top-1 mismatch on clear-margin rows (>0.05) vs FP64"
    )
    assert int(np.argmax(r95[-1])) == int(np.argmax(g95[-1])), "BF16 M=128 last-token top-1 mismatch vs FP64"

    rd95 = rl_dec95.numpy()[:, : cfg.unpadded_vocab_size]
    gd95 = gl_dec95[:, : cfg.unpadded_vocab_size]
    cos_bf16_dec = float(np.dot(rd95.ravel(), gd95.ravel()) / (np.linalg.norm(rd95) * np.linalg.norm(gd95) + 1e-12))
    assert cos_bf16_dec > 0.999, f"BF16 post-M128-prefill decode cos={cos_bf16_dec:.6f}"
    assert int(np.argmax(rd95)) == int(np.argmax(gd95)), "BF16 post-M128-prefill decode top-1 mismatch"
    assert runner_bf16.verify_null_row_zero()

    # Chunked prefill (chunk 1 = 40 tokens, chunk 2 = 55 tokens -> total 95, followed by decode at pos 95)
    runner_bf16.clear_kv_and_state()
    gl_c1, _ = runner_bf16.run_prefill(prompt_95[:40], list(range(40)), state_slot=1)
    gl_c2, _ = runner_bf16.run_prefill(prompt_95[40:], list(range(40, 95)), state_slot=1)
    gl_c_dec, _ = runner_bf16.run_decode(next_tok, 95, state_slot=1)
    g_chunked = np.concatenate([gl_c1[:, : cfg.unpadded_vocab_size], gl_c2[:, : cfg.unpadded_vocab_size]], axis=0)
    cos_chunked = float(np.dot(r95.ravel(), g_chunked.ravel()) / (np.linalg.norm(r95) * np.linalg.norm(g_chunked) + 1e-12))
    cos_chunk_vs_single = float(
        np.dot(g95.ravel(), g_chunked.ravel()) / (np.linalg.norm(g95) * np.linalg.norm(g_chunked) + 1e-12)
    )
    assert cos_chunked > 0.999, f"Chunked NAX prefill cos={cos_chunked:.6f}"
    assert cos_chunk_vs_single > 0.999, f"Chunked vs single NAX prefill cos={cos_chunk_vs_single:.6f}"
    assert np.array_equal(np.argmax(r95[clear_r95], axis=-1), np.argmax(g_chunked[clear_r95], axis=-1)), (
        "Chunked prefill top-1 mismatch on clear-margin rows"
    )
    assert int(np.argmax(r95[-1])) == int(np.argmax(g_chunked[-1]))
    assert int(np.argmax(rd95)) == int(np.argmax(gl_c_dec[:, : cfg.unpadded_vocab_size]))

    poison_ok, poison_diff = runner_bf16.verify_poisoned_scratch_bit_exact(prompt_95[:25], list(range(25)), state_slot=1)
    assert poison_ok and poison_diff == 0.0, f"M=128 NAX poisoned scratch diff={poison_diff}"
    print(
        f"\n[Wave 2B Parity BF16 M=128] cos_fp64={cos_bf16_95:.6f} top1={bf16_top1_matches}/95 "
        f"post_dec_cos={cos_bf16_dec:.6f} chunked_cos={cos_chunked:.6f} "
        f"chunk_vs_single={cos_chunk_vs_single:.6f} poison_diff={poison_diff}"
    )

    # 2. NVFP4 (layers 0..3) + MXFP8 (layers 4..5) arm at BOTH M=32 and M=128!
    for bucket_m, sub_prompt, r_sub in (
        (32, prompt_95[:25], rl_25.numpy()[:, : cfg.unpadded_vocab_size]),
        (128, prompt_95, r95),
    ):
        b_q = export_inkling2_mini_ingot(
            output_path=tmp_path / f"ink2_w2b_nvfp4_mxfp8_m{bucket_m}.safetensors",
            arm_name="nvfp4",
            speculative_method="dflash2",
            config=cfg,
            reference_model=ref,
            max_active=2,
            kv_cap=160,
            num_state_rows=6,
            max_scratch_tokens=bucket_m,
        )
        # Verify exact Wave 2A NAX PSOs are wired in prefill_{bucket_m} and NOT in decode_b1 / speculative!
        idx_to_lbl = {idx: spec["archive_label"] for idx, spec in enumerate(b_q.pipelines)}
        progs_by_name = {p["name"]: p["ops"] for p in b_q.program_bundle["programs"]}
        pre_lbls = {idx_to_lbl[op["pipeline_idx"]] for op in progs_by_name[f"prefill_{bucket_m}"]}
        dec_lbls = {idx_to_lbl[op["pipeline_idx"]] for op in progs_by_name["decode_b1"]}
        spec_lbls = {idx_to_lbl[op["pipeline_idx"]] for op in progs_by_name["speculative_dflash2_b1_d7"]}

        expected_gemm = "gemm_bf16_out_128x64" if bucket_m >= 128 else "gemm_bf16_out_64x64"
        expected_gemm_f32 = "gemm_bf16_128x64" if bucket_m >= 128 else "gemm_bf16_64x64"
        for req_lbl in (
            expected_gemm,
            expected_gemm_f32,
            "moe_sort_tokens_by_expert",
            "moe_gather_sorted_a_bf16",
            "moe_weighted_scatter_reduce_bf16",
            "moe_mxfp8_w8a16_grouped_nax_w13_swiglu_bf16",
            "moe_mxfp8_w8a16_grouped_nax_bf16",
            "flash_prefill_nax_rel_sink_bf16",
            "ink2_sconv_prefill_bf16",
            "ink2_sconv_add_prefill_bf16",
            "ink2_sconv_prefill_kv_bf16",
            "ink2_sconv_commit_hist_bf16",
            "ink2_sconv_commit_hist_kv_bf16",
        ):
            assert req_lbl in pre_lbls, f"Missing Wave 2A/2B kernel {req_lbl} in prefill_{bucket_m}"
        assert any(l.startswith("moe_nvfp4_w4a16_grouped_nax_w13_swiglu") for l in pre_lbls)
        assert any(l.startswith("moe_nvfp4_w4a16_grouped_nax") and "w13" not in l for l in pre_lbls)
        # Decode & speculative paths MUST stay 100% untouched!
        for nax_lbl in ("flash_prefill_nax_rel_sink_bf16", "moe_sort_tokens_by_expert", "gemm_bf16_out_128x64"):
            assert nax_lbl not in dec_lbls
            assert nax_lbl not in spec_lbls

        runner_q = Inkling2MiniMetalRunner(b_q)
        gl_q_pre, _ = runner_q.run_prefill(sub_prompt, list(range(len(sub_prompt))), state_slot=1)
        gl_q_dec_after, _ = runner_q.run_decode(next_tok, len(sub_prompt), state_slot=1)

        # Token-by-token GPU decode reference on the EXACT same NVFP4+MXFP8 quantized weights
        runner_q.clear_kv_and_state()
        dec_rows = []
        for pos_i, tok_i in enumerate(sub_prompt):
            row_lg, _ = runner_q.run_decode(tok_i, pos_i, state_slot=1)
            dec_rows.append(row_lg[0])
        dec_next, _ = runner_q.run_decode(next_tok, len(sub_prompt), state_slot=1)
        g_dec_ref = np.stack(dec_rows, axis=0)[:, : cfg.unpadded_vocab_size]
        g_pre_q = gl_q_pre[:, : cfg.unpadded_vocab_size]

        cos_vs_dec = float(
            np.dot(g_dec_ref.ravel(), g_pre_q.ravel())
            / (np.linalg.norm(g_dec_ref) * np.linalg.norm(g_pre_q) + 1e-12)
        )
        cos_vs_fp64 = float(
            np.dot(r_sub.ravel(), g_pre_q.ravel())
            / (np.linalg.norm(r_sub) * np.linalg.norm(g_pre_q) + 1e-12)
        )
        cos_next = float(
            np.dot(dec_next[:, : cfg.unpadded_vocab_size].ravel(), gl_q_dec_after[:, : cfg.unpadded_vocab_size].ravel())
            / (
                np.linalg.norm(dec_next[:, : cfg.unpadded_vocab_size])
                * np.linalg.norm(gl_q_dec_after[:, : cfg.unpadded_vocab_size])
                + 1e-12
            )
        )
        dec_sorted = np.sort(g_dec_ref, axis=-1)
        dec_clear = (dec_sorted[:, -1] - dec_sorted[:, -2]) > 0.05
        q_top1_matches = int(np.sum(np.argmax(g_dec_ref, axis=-1) == np.argmax(g_pre_q, axis=-1)))
        print(
            f"[Wave 2B Parity NVFP4+MXFP8 M={bucket_m}] cos_vs_dec={cos_vs_dec:.6f} "
            f"top1_vs_dec={q_top1_matches}/{len(sub_prompt)} post_dec_cos={cos_next:.6f} cos_vs_fp64={cos_vs_fp64:.6f}"
        )
        assert cos_vs_dec > 0.999, f"M={bucket_m} NVFP4+MXFP8 NAX prefill vs decode cos={cos_vs_dec:.6f}"
        assert q_top1_matches >= int(0.95 * len(sub_prompt)), (
            f"M={bucket_m} NVFP4+MXFP8 NAX prefill top-1 vs decode too low: {q_top1_matches}/{len(sub_prompt)}"
        )
        assert np.array_equal(np.argmax(g_dec_ref[dec_clear], axis=-1), np.argmax(g_pre_q[dec_clear], axis=-1)), (
            f"M={bucket_m} NVFP4+MXFP8 NAX prefill top-1 mismatch on clear-margin rows vs decode"
        )
        assert int(np.argmax(g_dec_ref[-1])) == int(np.argmax(g_pre_q[-1]))
        assert cos_next > 0.999, f"M={bucket_m} post-prefill decode vs sequential decode cos={cos_next:.6f}"
        assert int(np.argmax(dec_next[:, : cfg.unpadded_vocab_size])) == int(
            np.argmax(gl_q_dec_after[:, : cfg.unpadded_vocab_size])
        )
        assert cos_vs_fp64 > 0.985, f"M={bucket_m} NVFP4+MXFP8 NAX prefill vs FP64 cos={cos_vs_fp64:.6f}"
        assert np.all(np.isneginf(gl_q_pre[:, cfg.unpadded_vocab_size :]))
        assert runner_q.verify_null_row_zero()


def test_inkling2_w2b_multibucket_contract_tmlv0_and_scratch_budget(tmp_path: Path) -> None:
    """Verify multi-bucket 32/128/512/2048 export, TMLv0 FrontendContract, DynamicSizing.maximum==0,
    crucible.verify_ingot, speculative taps across all buckets, and canonical M=2048 scratch <= 450 MiB.
    """
    from safetensors import safe_open
    import superalloy_crucible as crucible

    from alloys.recipes.inkling2_mini.exporter import _compute_inkling2_scratch_layout

    # 1. Canonical Inkling-2-Mini ScratchArena budget at M=2048 MUST stay <= 450 MiB across all modes
    for mode in ("none", "mtp", "dflash2"):
        _, s_bytes = _compute_inkling2_scratch_layout(
            INKLING2_MINI_GEOMETRY, 2048, speculative_method=mode, expert_mode="nvfp4"
        )
        s_mib = s_bytes / (1024**2)
        assert s_mib <= 450.0, f"Canonical M=2048 scratch ({mode}) exceeded 450 MiB: {s_mib:.2f} MiB"

    # 2. Plan artifacts (`spec.py`) declare exact TMLv0 FrontendContract
    artifacts = build_prepared_artifacts(arm_name="nvfp4")
    fe = artifacts.contract.frontend
    assert fe.reasoning is not None
    assert int(fe.reasoning.kind) == 6
    assert fe.reasoning.open_tag == "<|content_thinking|>"
    assert fe.reasoning.close_tag == "<|end_message|>"
    assert fe.assistant_marker == "<|message_model|>"
    assert fe.message_end_markers == ("<|end_message|>",)

    # 3. Export multi-bucket 32/128/512/2048 signed ingot and verify Protobuf wire bytes + Ed25519 signature
    cfg = make_seeded_inkling2_smoke_config()
    bundle = export_inkling2_mini_ingot(
        output_path=tmp_path / "ink2_w2b_multibucket.safetensors",
        arm_name="nvfp4",
        speculative_method="dflash2",
        config=cfg,
        max_active=2,
        kv_cap=128,
        num_state_rows=6,
        max_scratch_tokens=2048,
    )
    ver = dict(crucible.verify_ingot(str(bundle.ingot_path), bundle.public_key_hex))
    assert ver.get("verified", True) is True
    assert bundle.extra_metadata["prefill_buckets"] == [32, 128, 512, 2048]

    idx_to_lbl = {idx: spec["archive_label"] for idx, spec in enumerate(bundle.pipelines)}
    progs_by_name = {p["name"]: p["ops"] for p in bundle.program_bundle["programs"]}
    for b_m in (32, 128, 512, 2048):
        assert f"prefill_{b_m}" in progs_by_name
        assert f"terminal_prefill_{b_m}" in progs_by_name
        t_lbls = {idx_to_lbl[op["pipeline_idx"]] for op in progs_by_name[f"terminal_prefill_{b_m}"]}
        assert "ink2_copy_tap_all_rows_bf16" in t_lbls
        assert "ink2_capture_tap_row_bf16" in t_lbls
        assert "ink2_draft_kv_write_bf16" in t_lbls
        assert "flash_prefill_nax_rel_sink_bf16" in t_lbls
        assert "moe_sort_tokens_by_expert" in t_lbls

    # Decode Protobuf `ingot.manifest` to verify ServingContract frontend, prefill_chunk_size, graphs, and KV sizing
    def _pb_fields(buf: bytes) -> list[tuple[int, int, int | bytes]]:
        out: list[tuple[int, int, int | bytes]] = []
        i, n = 0, len(buf)
        while i < n:
            tag, shift = 0, 0
            while True:
                b = buf[i]
                i += 1
                tag |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            fnum, wtype = tag >> 3, tag & 7
            if wtype == 0:
                val, shift = 0, 0
                while True:
                    b = buf[i]
                    i += 1
                    val |= (b & 0x7F) << shift
                    if not (b & 0x80):
                        break
                    shift += 7
                out.append((fnum, wtype, val))
            elif wtype == 2:
                ln, shift = 0, 0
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
                raise AssertionError(f"Unsupported wire type {wtype}")
        return out

    with safe_open(str(bundle.ingot_path), framework="numpy") as sf:
        pc_raw = sf.get_tensor("ingot.manifest").tobytes()

    contract_graphs: list[str] = []
    prefill_chunk_pb = 0
    fe_reason_kind = 0
    fe_reason_open = ""
    fe_reason_close = ""
    fe_assistant = ""
    fe_msg_ends: list[str] = []
    kv_max_by_name: dict[str, int] = {}

    for fnum, wtype, fval in _pb_fields(pc_raw):
        if fnum == 6 and wtype == 2 and isinstance(fval, bytes):  # ProtectedCore.deployments (SignedDeployment)
            for df, dw, dv in _pb_fields(fval):
                if df == 2 and dw == 2 and isinstance(dv, bytes):  # SignedDeployment.body (DeploymentBody)
                    for dbf, dbw, dbv in _pb_fields(dv):
                        if dbf == 3 and dbw == 2 and isinstance(dbv, bytes):  # DeploymentBody.contract (ServingContract)
                            for cf, cw, cv in _pb_fields(dbv):
                                if cf == 9 and cw == 2 and isinstance(cv, bytes):  # FrontendContract
                                    for ff, fw, fv in _pb_fields(cv):
                                        if ff == 2 and fw == 2 and isinstance(fv, bytes):  # ReasoningParser
                                            for rf, _, rv in _pb_fields(fv):
                                                if rf == 1 and isinstance(rv, int):
                                                    fe_reason_kind = rv
                                                elif rf == 2 and isinstance(rv, bytes):
                                                    fe_reason_open = rv.decode("utf-8")
                                                elif rf == 3 and isinstance(rv, bytes):
                                                    fe_reason_close = rv.decode("utf-8")
                                        elif ff == 6 and isinstance(fv, bytes):
                                            fe_assistant = fv.decode("utf-8")
                                        elif ff == 7 and isinstance(fv, bytes):
                                            fe_msg_ends.append(fv.decode("utf-8"))
                                elif cf == 14 and isinstance(cv, int):
                                    prefill_chunk_pb = cv
                                elif cf == 19 and cw == 2 and isinstance(cv, bytes):  # GraphContract
                                    for gf, _, gv in _pb_fields(cv):
                                        if gf == 1 and isinstance(gv, bytes):
                                            contract_graphs.append(gv.decode("utf-8"))
        elif fnum == 7 and wtype == 2 and isinstance(fval, bytes):  # ProtectedCore.ranks (SignedRank)
            for rf, rw, rv in _pb_fields(fval):
                if rf == 3 and rw == 2 and isinstance(rv, bytes):  # SignedRank.body (RankBody)
                    for bf, bw, bv in _pb_fields(rv):
                        if bf == 3 and bw == 2 and isinstance(bv, bytes):  # RankBody.allocations
                            aname, dyn_grp, dyn_max = "", 0, 0
                            for af, _, av in _pb_fields(bv):
                                if af == 2 and isinstance(av, bytes):
                                    aname = av.decode("utf-8")
                                elif af == 6 and isinstance(av, bytes):
                                    for sf_n, _, sf_v in _pb_fields(av):
                                        if sf_n == 1 and isinstance(sf_v, int):
                                            dyn_grp = sf_v
                                        elif sf_n == 3 and isinstance(sf_v, int):
                                            dyn_max = sf_v
                            if dyn_grp == 2:
                                kv_max_by_name[aname] = dyn_max

    assert prefill_chunk_pb == 2048
    assert fe_reason_kind == 6
    assert fe_reason_open == "<|content_thinking|>"
    assert fe_reason_close == "<|end_message|>"
    assert fe_assistant == "<|message_model|>"
    assert fe_msg_ends == ["<|end_message|>"]
    for b_m in (32, 128, 512, 2048):
        assert f"prefill_{b_m}" in contract_graphs
        assert f"terminal_prefill_{b_m}" in contract_graphs
    assert "decode_b1" in contract_graphs
    assert "speculative_dflash2_b1_d7" in contract_graphs
    assert len(kv_max_by_name) == 2 * cfg.num_global_visits
    assert all(v == 0 for v in kv_max_by_name.values())


def test_inkling2_w2b_nax_prefill_speedup_and_live_superalloy_multibucket_e2e(tmp_path: Path) -> None:
    """Measure real M=128 canonical-width GPU prefill speedup (scalar vs Wave 2A NAX) AND verify
    live ``superalloy run`` E2E greedy parity across ``none``, ``mtp``, and ``dflash2`` on NAX prefill buckets.
    """
    import grain
    import superalloy_crucible as crucible

    from alloys.recipes.inkling2_mini.exporter import (
        INKLING2_GLUE_MSL,
        _pack_ink2_clip_attn_params,
        _pack_ink2_fused_qgrkv_params,
        _pack_ink2_gemm_params,
        _pack_ink2_situ_params,
    )
    from alloys.recipes.qwen3_dense.exporter import (
        _bundle_op_to_replay_op,
        _dispatch_op,
        _preprocess_msl_source,
        f32_to_bf16_u16,
    )

    # 1. Canonical-width M=128 & M=512 1-layer GPU prefill benchmark: Old scalar vs Wave 2A NAX
    h, hq, hkv, hd, d_rel, rel_ext = 2304, 24, 8, 128, 16, 1024
    q_dim, kv_dim, rel_dim = hq * hd, hkv * hd, hq * d_rel
    e_cnt, top_k, i_dim = 128, 8, 1152
    n_tot = 2 * q_dim + rel_dim + 2 * kv_dim + hq
    max_m_b = 512
    max_tiles_cap = ((max_m_b * top_k + 15) // 16) + e_cnt

    glue_src = _preprocess_msl_source(INKLING2_GLUE_MSL)
    gemm_src = grain.preprocess_msl(grain.kernel_path("gemm_bf16"))
    flash_src = grain.preprocess_msl(grain.kernel_path("flash_prefill_nax"))
    moe_src = grain.preprocess_msl(grain.kernel_path("moe_grouped_nax"))

    bench_kernels = [
        ("ink2_fused_qgrkv_smallm_bf16", glue_src, 128),
        ("ink2_rel_sink_attn_bf16", glue_src, 64),
        ("ink2_moe_group_smallm", glue_src, 128),
        ("ink2_situ_moe_w13_nvfp4_grouped", glue_src, 128),
        ("ink2_situ_moe_w2_nvfp4_grouped", glue_src, 128),
        ("ink2_situ_moe_w2_reduce_bf16", glue_src, 0),
        ("gemm_bf16_out_128x64", gemm_src, 128),
        ("gemm_bf16_128x64", gemm_src, 128),
        ("flash_prefill_nax_rel_sink_bf16", flash_src, 128),
        ("moe_sort_tokens_by_expert", moe_src, 256),
        ("moe_gather_sorted_a_bf16", moe_src, 256),
        ("moe_nvfp4_w4a16_grouped_nax_w13_swiglu_tm16_bf16", moe_src, 128),
        ("moe_nvfp4_w4a16_grouped_nax_tm16_bf16", moe_src, 128),
        ("moe_nvfp4_w4a16_grouped_nax_w13_swiglu_tm32_bf16", moe_src, 128),
        ("moe_nvfp4_w4a16_grouped_nax_tm32_bf16", moe_src, 128),
        ("moe_weighted_scatter_reduce_bf16", moe_src, 256),
    ]
    cspecs = [
        {"name": fn, "label": fn, "source_utf8": src, "include_dir": None, "req_threads_x": tx, "support_icb": False}
        for fn, src, tx in bench_kernels
    ]
    arch = tmp_path / "w2b_speed_bench.mtl4archive"
    crucible.compile_mtl4_archive(cspecs, str(arch))
    replay = crucible.QualificationReplay.from_archive(str(arch))
    pso = {fn: int(replay.load_pipeline(fn, fn, tx, False)["pipeline_idx"]) for fn, _, tx in bench_kernels}

    rng = np.random.default_rng(20261217)
    x_bf = f32_to_bf16_u16(rng.normal(0.0, 0.2, size=(max_m_b, h)).astype(np.float32))
    w_qgrkv = f32_to_bf16_u16(rng.normal(0.0, 0.02, size=(n_tot, h)).astype(np.float32))
    k_cache = f32_to_bf16_u16(rng.normal(0.0, 0.2, size=(1280, kv_dim)).astype(np.float32))
    v_cache = f32_to_bf16_u16(rng.normal(0.0, 0.2, size=(1280, kv_dim)).astype(np.float32))
    rel_proj = f32_to_bf16_u16(rng.normal(0.0, 0.05, size=(d_rel, rel_ext)).astype(np.float32))
    pos_arr = np.arange(max_m_b, dtype=np.int32)
    bt_arr = np.arange(64, dtype=np.int32)
    eids_arr = rng.integers(0, e_cnt, size=(max_m_b, top_k), dtype=np.int32)
    ewts_arr = np.full((max_m_b, top_k), 1.0, dtype=np.float32)

    # Compact packed NVFP4 expert buffers (4-bit tile repeated across 128 experts -> realistic DRAM footprint)
    k13_pad = ((h + 255) // 256) * 256
    k2_pad = ((i_dim + 255) // 256) * 256
    w13_p = np.full((e_cnt, 2 * i_dim, k13_pad // 2), 0x22, dtype=np.uint8)
    w13_s = np.full((e_cnt, 2 * i_dim, k13_pad // 16), 0x38, dtype=np.uint8)
    w13_o = np.full((e_cnt,), 0.05, dtype=np.float32)
    w2_p = np.full((e_cnt, h, k2_pad // 2), 0x22, dtype=np.uint8)
    w2_s = np.full((e_cnt, h, k2_pad // 16), 0x38, dtype=np.uint8)
    w2_o = np.full((e_cnt,), 0.05, dtype=np.float32)

    buf_sizes = {
        1: x_bf.nbytes,
        2: w_qgrkv.nbytes,
        3: max_m_b * q_dim * 2,
        4: max_m_b * q_dim * 2,
        5: max_m_b * rel_dim * 2,
        6: max_m_b * kv_dim * 2,
        7: max_m_b * kv_dim * 2,
        8: max_m_b * hq * 4,
        9: k_cache.nbytes,
        10: v_cache.nbytes,
        11: rel_proj.nbytes,
        12: pos_arr.nbytes,
        13: bt_arr.nbytes,
        14: max_m_b * q_dim * 2,
        15: w13_p.nbytes,
        16: w13_s.nbytes,
        17: w13_o.nbytes,
        18: w2_p.nbytes,
        19: w2_s.nbytes,
        20: w2_o.nbytes,
        21: eids_arr.nbytes,
        22: ewts_arr.nbytes,
        23: max_m_b * top_k * i_dim * 2,
        24: max_m_b * top_k * h * 4,
        25: max_m_b * h * 2,
        26: max_m_b * top_k * 4,
        27: max_m_b * top_k * 4,
        28: max_m_b * top_k * 8 * 4,
        29: 256,
        30: e_cnt * 4,
        31: max_tiles_cap * 4,
        32: max_tiles_cap * 4,
        33: max_tiles_cap * 4,
    }
    for bid, nbytes in buf_sizes.items():
        replay.allocate_buffer(bid, max(nbytes, 256), False)
    for bid, arr in (
        (1, x_bf), (2, w_qgrkv), (9, k_cache), (10, v_cache), (11, rel_proj),
        (12, pos_arr), (13, bt_arr), (15, w13_p), (16, w13_s), (17, w13_o),
        (18, w2_p), (19, w2_s), (20, w2_o), (21, eids_arr), (22, ewts_arr),
    ):
        replay.write_buffer(bid, arr.tobytes(), 0)
    for pid in range(40, 53):
        replay.allocate_buffer(pid, 256, False)

    def _bench_ms(ops: list[dict[str, Any]]) -> float:
        for _ in range(2):
            replay.replay_program(ops, False)
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            replay.replay_program(ops, False)
            ts.append((time.perf_counter() - t0) * 1000.0)
        return float(np.median(ts))

    for m_b, tile_m, min_speedup in ((128, 16, 1.5), (512, 32, 3.0)):
        max_tiles = ((m_b * top_k + tile_m - 1) // tile_m) + e_cnt
        w13_lbl = f"moe_nvfp4_w4a16_grouped_nax_w13_swiglu_tm{tile_m}_bf16"
        w2_lbl = f"moe_nvfp4_w4a16_grouped_nax_tm{tile_m}_bf16"
        params_map = {
            40: _pack_ink2_fused_qgrkv_params(m_b, h, q_dim, q_dim, rel_dim, kv_dim, kv_dim, hq),
            41: _pack_ink2_clip_attn_params(m_b, INKLING2_MINI_GEOMETRY, is_local=True, kv_cap=1280, max_pages_per_seq=64),
            42: _pack_ink2_situ_params(m_b, INKLING2_MINI_GEOMETRY, k_padded=k13_pad, scale_stride=k13_pad // 16),
            43: _pack_ink2_situ_params(m_b, INKLING2_MINI_GEOMETRY, k_padded=k2_pad, scale_stride=k2_pad // 16),
            44: _pack_ink2_gemm_params(m_b, q_dim, h, h, h, q_dim),
            45: _pack_ink2_gemm_params(m_b, rel_dim, h, h, h, rel_dim),
            46: _pack_ink2_gemm_params(m_b, kv_dim, h, h, h, kv_dim),
            47: _pack_ink2_gemm_params(m_b, hq, h, h, h, hq),
            48: grain.pack_flash_prefill_rel_sink_params(
                m=m_b, num_q_heads=hq, num_kv_heads=hkv, head_dim=hd, d_rel=d_rel, rel_extent=rel_ext,
                is_local=1, window_size=1024, kv_cap=1280, page_tokens=128, max_pages_per_seq=64,
                num_pages=0x7FFF_FFFF, sm_scale=hd**-0.5, log_alpha=0.0, log_floor=8192, flags=5,
            ),
            49: grain.pack_moe_grouped_nax_params(
                m=m_b, n=2 * i_dim, k=h, num_experts=e_cnt, top_k=top_k, tile_m=tile_m, max_tiles=max_tiles,
                a_stride=h, b_stride=k13_pad, b_scale_stride=k13_pad // 16, c_stride=i_dim,
                a_indexed_by_token=1, s2_per_half=0, act_mode=2, gate_softcap=4.0, up_softcap=25.0, bits=4,
            ),
            50: grain.pack_moe_grouped_nax_params(
                m=m_b, n=2 * i_dim, k=h, num_experts=e_cnt, top_k=top_k, tile_m=tile_m, max_tiles=max_tiles,
                a_stride=h, b_stride=k13_pad, b_scale_stride=k13_pad // 16, c_stride=i_dim,
                a_indexed_by_token=3, s2_per_half=0, act_mode=2, gate_softcap=4.0, up_softcap=25.0, bits=4,
            ),
            51: grain.pack_moe_grouped_nax_params(
                m=m_b, n=h, k=i_dim, num_experts=e_cnt, top_k=top_k, tile_m=tile_m, max_tiles=max_tiles,
                a_stride=i_dim, b_stride=k2_pad, b_scale_stride=k2_pad // 16, c_stride=h,
                a_indexed_by_token=2, s2_per_half=0, act_mode=0, bits=4,
            ),
            52: grain.pack_moe_grouped_nax_params(
                m=m_b, n=h, k=i_dim, num_experts=e_cnt, top_k=top_k, tile_m=tile_m, max_tiles=max_tiles,
                a_stride=h, b_stride=k2_pad, b_scale_stride=k2_pad // 16, c_stride=h,
                a_indexed_by_token=0, s2_per_half=0, act_mode=0, bits=4,
            ),
        }
        for pid, praw in params_map.items():
            replay.write_buffer(pid, praw, 0)

        m_tiles = (m_b + 127) // 128
        old_qgrkv = [
            _bundle_op_to_replay_op(_dispatch_op(pso["ink2_fused_qgrkv_smallm_bf16"], ((n_tot + 3) // 4, (m_b + 7) // 8, 1), (128, 1, 1), [(0, 1, 0), (1, 1, 0), (2, 1, 0), (3, 2, 0), (4, 3, 0), (5, 4, 0), (6, 5, 0), (7, 6, 0), (8, 7, 0), (9, 8, 0), (10, 40, 0)], barrier_before=0)),
        ]
        old_attn = [
            _bundle_op_to_replay_op(_dispatch_op(pso["ink2_rel_sink_attn_bf16"], (hq, m_b, 1), (64, 1, 1), [(0, 3, 0), (1, 9, 0), (2, 10, 0), (3, 5, 0), (4, 11, 0), (5, 8, 0), (6, 4, 0), (7, 12, 0), (8, 14, 0), (9, 41, 0), (10, 13, 0)], barrier_before=0)),
        ]
        old_moe = [
            _bundle_op_to_replay_op(_dispatch_op(pso["ink2_moe_group_smallm"], (1, 1, 1), (128, 1, 1), [(0, 21, 0), (1, 26, 0), (2, 27, 0), (3, 28, 0), (4, 29, 0), (5, 42, 0)], barrier_before=0)),
            _bundle_op_to_replay_op(_dispatch_op(pso["ink2_situ_moe_w13_nvfp4_grouped"], ((i_dim + 3) // 4, m_b * top_k, 1), (128, 1, 1), [(0, 1, 0), (1, 15, 0), (2, 16, 0), (3, 17, 0), (4, 26, 0), (5, 27, 0), (6, 28, 0), (7, 29, 0), (8, 22, 0), (9, 23, 0), (10, 42, 0)], barrier_before=2)),
            _bundle_op_to_replay_op(_dispatch_op(pso["ink2_situ_moe_w2_nvfp4_grouped"], ((h + 7) // 8, m_b * top_k, 1), (128, 1, 1), [(0, 23, 0), (1, 18, 0), (2, 19, 0), (3, 20, 0), (4, 26, 0), (5, 27, 0), (6, 28, 0), (7, 29, 0), (8, 24, 0), (9, 43, 0)], barrier_before=2)),
            _bundle_op_to_replay_op(_dispatch_op(pso["ink2_situ_moe_w2_reduce_bf16"], ((h + 255) // 256, m_b, 1), (256, 1, 1), [(0, 24, 0), (1, 21, 0), (2, 25, 0), (3, 43, 0)], barrier_before=2)),
        ]
        new_qgrkv = [
            _bundle_op_to_replay_op(_dispatch_op(pso["gemm_bf16_out_128x64"], ((q_dim + 63) // 64, m_tiles, 1), (128, 1, 1), [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 44, 0)], barrier_before=0)),
            _bundle_op_to_replay_op(_dispatch_op(pso["gemm_bf16_out_128x64"], ((q_dim + 63) // 64, m_tiles, 1), (128, 1, 1), [(0, 1, 0), (1, 2, q_dim * h * 2), (2, 4, 0), (3, 44, 0)], barrier_before=0)),
            _bundle_op_to_replay_op(_dispatch_op(pso["gemm_bf16_out_128x64"], ((rel_dim + 63) // 64, m_tiles, 1), (128, 1, 1), [(0, 1, 0), (1, 2, 2 * q_dim * h * 2), (2, 5, 0), (3, 45, 0)], barrier_before=0)),
            _bundle_op_to_replay_op(_dispatch_op(pso["gemm_bf16_out_128x64"], ((kv_dim + 63) // 64, m_tiles, 1), (128, 1, 1), [(0, 1, 0), (1, 2, (2 * q_dim + rel_dim) * h * 2), (2, 6, 0), (3, 46, 0)], barrier_before=0)),
            _bundle_op_to_replay_op(_dispatch_op(pso["gemm_bf16_out_128x64"], ((kv_dim + 63) // 64, m_tiles, 1), (128, 1, 1), [(0, 1, 0), (1, 2, (2 * q_dim + rel_dim + kv_dim) * h * 2), (2, 7, 0), (3, 46, 0)], barrier_before=0)),
            _bundle_op_to_replay_op(_dispatch_op(pso["gemm_bf16_128x64"], ((hq + 63) // 64, m_tiles, 1), (128, 1, 1), [(0, 1, 0), (1, 2, (2 * q_dim + rel_dim + 2 * kv_dim) * h * 2), (2, 8, 0), (3, 47, 0)], barrier_before=0)),
        ]
        new_attn = [
            _bundle_op_to_replay_op(_dispatch_op(pso["flash_prefill_nax_rel_sink_bf16"], (m_b // 32, hq, 1), (128, 1, 1), [(0, 3, 0), (1, 9, 0), (2, 10, 0), (3, 5, 0), (4, 11, 0), (5, 8, 0), (6, 4, 0), (7, 12, 0), (8, 13, 0), (9, 14, 0), (10, 48, 0)], barrier_before=0)),
        ]
        new_moe = [
            _bundle_op_to_replay_op(_dispatch_op(pso["moe_sort_tokens_by_expert"], (1, 1, 1), (256, 1, 1), [(0, 21, 0), (1, 30, 0), (2, 27, 0), (3, 26, 0), (4, 31, 0), (5, 32, 0), (6, 33, 0), (7, 29, 0), (8, 49, 0)], barrier_before=0)),
            _bundle_op_to_replay_op(_dispatch_op(pso["moe_gather_sorted_a_bf16"], ((h + 1023) // 1024, m_b * top_k, 1), (256, 1, 1), [(0, 1, 0), (1, 26, 0), (2, 27, 0), (3, 24, 0), (4, 49, 0)], barrier_before=2)),
            _bundle_op_to_replay_op(_dispatch_op(pso[w13_lbl], ((2 * i_dim + 63) // 64, max_tiles, 1), (128, 1, 1), [(0, 24, 0), (1, 15, 0), (2, 16, 0), (3, 17, 0), (4, 26, 0), (5, 27, 0), (6, 31, 0), (7, 32, 0), (8, 33, 0), (9, 29, 0), (10, 23, 0), (11, 50, 0)], barrier_before=2)),
            _bundle_op_to_replay_op(_dispatch_op(pso[w2_lbl], ((h + 63) // 64, max_tiles, 1), (128, 1, 1), [(0, 23, 0), (1, 18, 0), (2, 19, 0), (3, 20, 0), (4, 26, 0), (5, 27, 0), (6, 31, 0), (7, 32, 0), (8, 33, 0), (9, 29, 0), (10, 24, 0), (11, 51, 0)], barrier_before=2)),
            _bundle_op_to_replay_op(_dispatch_op(pso["moe_weighted_scatter_reduce_bf16"], ((h + 255) // 256, m_b, 1), (256, 1, 1), [(0, 24, 0), (1, 21, 0), (2, 22, 0), (3, 25, 0), (4, 52, 0)], barrier_before=2)),
        ]
        oq, oa, om = _bench_ms(old_qgrkv), _bench_ms(old_attn), _bench_ms(old_moe)
        nq, na, nm = _bench_ms(new_qgrkv), _bench_ms(new_attn), _bench_ms(new_moe)
        old_tot, new_tot = oq + oa + om, nq + na + nm
        speedup = old_tot / max(new_tot, 1e-6)
        print(
            f"\n[Wave 2B Inkling-2-Mini M={m_b} 1L Prefill] "
            f"QGRKV {oq:.3f}->{nq:.3f}ms ({oq/nq:.2f}x) | "
            f"Attn {oa:.3f}->{na:.3f}ms ({oa/na:.2f}x) | "
            f"MoE {om:.3f}->{nm:.3f}ms ({om/nm:.2f}x) | "
            f"TOTAL {old_tot:.3f}->{new_tot:.3f}ms ({speedup:.2f}x speedup)"
        )
        assert speedup >= min_speedup, (
            f"Expected >= {min_speedup}x M={m_b} NAX prefill speedup, got {speedup:.2f}x ({old_tot:.2f} -> {new_tot:.2f} ms)"
        )

    # 2. Live `superalloy run` E2E greedy parity across none / mtp / dflash2 on NAX multi-bucket prefill (32/128)!
    cfg = make_seeded_inkling2_smoke_config()
    ref_e2e = make_seeded_inkling2_reference(cfg, seed=20261219, dtype=torch.float32)
    cycle = list(range(65, 73))  # 'A'..'H' printable ASCII cycle for crisp greedy verification
    with torch.no_grad():
        e = ref_e2e.weights.embed_weight
        u = ref_e2e.weights.unembed_weight
        e.mul_(0.05)
        u.mul_(0.05)
        e[:, 12] = 0.6
        for i, tok in enumerate(cycle):
            e[tok, i] = 2.5
            nxt = cycle[(i + 1) % len(cycle)]
            u[nxt, i] = 4.0
            u[nxt, 12] = 1.5
        for lw in ref_e2e.weights.layers:
            lw.wo_ud.mul_(0.05)
            lw.w2_down.mul_(0.05)
    mtp_w = make_seeded_inkling2_mtp_reference(ref_e2e, seed=20261220).weights
    df_w = make_seeded_inkling2_dflash2_reference(ref_e2e, seed=20261221).weights

    long_prompt = "Wave 2B NAX prefill bucket parity check over forty bytes"  # > 32 tokens (< 128) -> terminal_prefill_128!
    req_payload = [
        {
            "model": "thinkingmachines/Inkling-2-Mini",
            "messages": [{"role": "user", "content": long_prompt}],
            "max_tokens": 16,
            "temperature": 0.01,
        }
    ]
    outputs_by_mode: dict[str, str] = {}
    for mode in ("none", "mtp", "dflash2"):
        b_e2e = export_inkling2_mini_ingot(
            output_path=tmp_path / f"live_w2b_{mode}.safetensors",
            arm_name="nvfp4",
            speculative_method=mode,
            config=cfg,
            reference_model=ref_e2e,
            mtp_weights=mtp_w if mode == "mtp" else None,
            dflash2_weights=df_w if mode == "dflash2" else None,
            max_active=2,
            kv_cap=160,
            num_state_rows=6,
            max_scratch_tokens=128,
        )
        resps, metrics = _serve_and_query_live(b_e2e.ingot_path, req_payload)
        assert resps[0]["usage"]["prompt_tokens"] > 32, f"Expected prompt_tokens > 32, got {resps[0]['usage']}"
        msg = resps[0]["choices"][0]["message"]
        text = str(msg.get("content") or "") + str(msg.get("reasoning_content") or "")
        assert len(text) == 16, f"Expected 16 chars for mode={mode}, got {text!r}"
        outputs_by_mode[mode] = text
        if mode in ("mtp", "dflash2"):
            assert metrics.get("superalloy_speculative_steps_total", 0.0) >= 1.0, (
                f"Expected speculative steps >= 1 for {mode}, got {metrics}"
            )
    print(f"\n[Wave 2B Live E2E NAX Prefill] prompt_tokens={resps[0]['usage']['prompt_tokens']} outputs={outputs_by_mode}")
    assert outputs_by_mode["mtp"] == outputs_by_mode["none"], (
        f"MTP vs none greedy mismatch: {outputs_by_mode['mtp']!r} != {outputs_by_mode['none']!r}"
    )
    assert outputs_by_mode["dflash2"] == outputs_by_mode["none"], (
        f"DFlash2 vs none greedy mismatch: {outputs_by_mode['dflash2']!r} != {outputs_by_mode['none']!r}"
    )


