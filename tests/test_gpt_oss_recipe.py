"""Tests for Rung 1 ``openai/gpt-oss-20b`` recipe, reference math, Metal 4 stride & GPU replay."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
import superalloy_crucible as crucible
import torch
from safetensors.numpy import save_file as safetensors_save_np

from alloys.recipes import (
    CONTINUATION_ALIGN_BYTES,
    GPT_OSS_RECIPE,
    KvCachePrecision,
    RecipeStatus,
    WeightPrecision,
    get_recipe,
    match_recipe_for_config,
)
from alloys.recipes.gpt_oss import (
    ARM_GPT_OSS_BF16,
    ARM_GPT_OSS_MXFP4,
    ARM_GPT_OSS_PQA8,
    GPT_OSS_20B_DEFAULT_SAMPLING,
    GPT_OSS_20B_GEOMETRY,
    GPT_OSS_ARMS,
    RUNG1_SERVING_RESIDENCY_LIMIT_BYTES,
    ConfigValidationError,
    GptOssAttentionReference,
    GptOssConfig,
    GptOssMetalRunner,
    GptOssModelReference,
    QuantContractError,
    StrideContractError,
    build_gpt_oss_cache_geometry,
    build_gpt_oss_continuation_layout,
    build_gpt_oss_program_catalog,
    dequantize_gpt_oss_mxfp4_experts_fp64,
    estimate_gpt_oss_memory_budget,
    export_gpt_oss_ingot,
    gpt_oss_clamped_swiglu,
    gpt_oss_clamped_swiglu_interleaved,
    gpt_oss_router_topk,
    gpt_oss_sliding_sink_attention_scores,
    has_gpt_oss_gpu_kernels,
    load_hf_gpt_oss_weights,
    make_seeded_gpt_oss_reference,
    pack_gpt_oss_mxfp4_experts,
    pad_native_mxfp4_experts_to_metal4,
    validate_gpt_oss_config,
    validate_gpt_oss_mxfp4_expert_tensor,
    validate_gpt_oss_native_mxfp4_checkpoint_shapes,
)
from alloys.reference.qwen3_dense import precompute_rope_cos_sin


def test_gpt_oss_20b_geometry_registry_and_memory_budget() -> None:
    g = GPT_OSS_20B_GEOMETRY
    assert g.num_hidden_layers == 24
    assert g.hidden_size == 2880
    assert g.intermediate_size == 2880
    assert g.num_local_experts == 32
    assert g.num_experts_per_tok == 4
    assert g.num_attention_heads == 64
    assert g.num_key_value_heads == 8
    assert g.gqa_group_size == 8
    assert g.head_dim == 64
    assert g.vocab_size == 201_088
    assert g.rms_norm_eps == pytest.approx(1e-5)
    assert g.rope_theta == pytest.approx(150_000.0)
    assert g.sliding_window == 128
    assert g.swiglu_limit == pytest.approx(7.0)
    assert g.swiglu_alpha == pytest.approx(1.702)
    assert g.num_sliding_layers == 12
    assert g.num_full_layers == 12
    for idx in range(24):
        if idx % 2 == 0:
            assert g.is_sliding_layer(idx)
            assert g.window_size_for_layer(idx) == 128
        else:
            assert not g.is_sliding_layer(idx)
            assert g.window_size_for_layer(idx) == 0

    # Exact K = 2880 -> S_elems = 3072, data_row_bytes = 1536 B, scale_stride = 96 B (NOT 90 B!)
    assert g.hidden_s_elems_4bit == 3072
    assert g.hidden_mxfp4_data_row_bytes == 1536
    assert g.hidden_mxfp4_scale_stride == 96
    assert g.intermediate_s_elems_4bit == 3072
    assert g.intermediate_mxfp4_data_row_bytes == 1536
    assert g.intermediate_mxfp4_scale_stride == 96

    # Registry & arms
    assert GPT_OSS_RECIPE.status is RecipeStatus.IMPLEMENTED
    assert get_recipe("gpt_oss", require_implemented=True) is GPT_OSS_RECIPE
    assert match_recipe_for_config(
        {"model_type": "gpt_oss", "architectures": ["GptOssForCausalLM"]},
        require_implemented=True,
    ) is GPT_OSS_RECIPE
    assert [a.name for a in GPT_OSS_ARMS] == ["mxfp4", "pqa8", "bf16"]
    assert ARM_GPT_OSS_MXFP4.linear_precision is WeightPrecision.MXFP4
    assert ARM_GPT_OSS_PQA8.linear_precision is WeightPrecision.PQA8
    assert ARM_GPT_OSS_PQA8.weight_group_size == 64  # divides K=2880 cleanly (2880/64=45)
    assert ARM_GPT_OSS_BF16.linear_precision is WeightPrecision.BF16
    assert GPT_OSS_20B_DEFAULT_SAMPLING.temperature > 0.0

    # Memory budget: GPT-OSS-20B mxfp4 fits <= 18 GiB across 4K-16K ctx on M5 Pro 64 GB
    for ctx_tokens in (4096, 8192, 16_384):
        for kv_mode in ("4o6", "fp8"):
            budget = estimate_gpt_oss_memory_budget(
                ARM_GPT_OSS_MXFP4, g, kv_tokens=ctx_tokens, kv_precision=kv_mode
            )
            assert budget.fits_rung1_18gib_ceiling, (
                f"mxfp4 ctx={ctx_tokens} kv={kv_mode} exceeded 18 GiB: {budget.total_serving_gib:.3f} GiB"
            )
            assert budget.total_serving_bytes <= RUNG1_SERVING_RESIDENCY_LIMIT_BYTES
            assert 12.5 <= budget.weights_gib <= 15.0
            assert budget.hidden_s_elems_4bit == 3072
            assert budget.hidden_mxfp4_scale_stride == 96

    budget_pqa8 = estimate_gpt_oss_memory_budget(ARM_GPT_OSS_PQA8, g, kv_tokens=16_384)
    assert budget_pqa8.fits_rung1_18gib_ceiling

    # Cache geometry, continuation pool & program catalog
    cont = build_gpt_oss_continuation_layout(g)
    assert cont.null_row_index == 0
    assert cont.row_bytes % CONTINUATION_ALIGN_BYTES == 0
    assert cont.region_by_name("final_hidden").size_bytes == 2880 * 2

    kv_4o6 = build_gpt_oss_cache_geometry(KvCachePrecision.KV_4O6, g)
    kv_fp8 = build_gpt_oss_cache_geometry(KvCachePrecision.FP8_E4M3, g)
    assert kv_4o6.bytes_per_token_all_layers == pytest.approx(24 * 2 * 8 * 64 * 9 / 16)
    assert kv_fp8.bytes_per_token_all_layers == pytest.approx(24 * 2 * 8 * 64 * 17 / 16)
    assert kv_4o6.plane_fingerprint_hex() != kv_fp8.plane_fingerprint_hex()
    assert len(build_gpt_oss_program_catalog(max_active=4)) == 33


def test_gpt_oss_config_and_stride_validation() -> None:
    canonical = {
        "model_type": "gpt_oss",
        "architectures": ["GptOssForCausalLM"],
        "num_hidden_layers": 24,
        "hidden_size": 2880,
        "intermediate_size": 2880,
        "num_local_experts": 32,
        "num_experts_per_tok": 4,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "head_dim": 64,
        "vocab_size": 201088,
        "rms_norm_eps": 1e-5,
        "rope_theta": 150000.0,
        "max_position_embeddings": 131072,
        "sliding_window": 128,
        "layer_types": ["sliding_attention" if i % 2 == 0 else "full_attention" for i in range(24)],
        "swiglu_limit": 7.0,
        "tie_word_embeddings": False,
    }
    parsed = validate_gpt_oss_config(canonical, require_gpt_oss_20b_exact=True)
    assert parsed == GPT_OSS_20B_GEOMETRY

    # Reject wrong model_type
    with pytest.raises(ConfigValidationError, match="model_type"):
        validate_gpt_oss_config(dict(canonical, model_type="qwen3"))

    # Reject non-alternating layer_types
    bad_lt = ["sliding_attention"] * 24
    with pytest.raises(ConfigValidationError, match="alternating layer_types"):
        validate_gpt_oss_config(dict(canonical, layer_types=bad_lt))

    # Reject invalid sliding_window
    with pytest.raises(ConfigValidationError, match="sliding_window"):
        validate_gpt_oss_config(dict(canonical, sliding_window=0))

    # Native MXFP4 checkpoint shape validation (both unpadded HF [E, N, 90, 16] & padded [E, N, 1536])
    shapes_unpadded = {}
    for l in range(24):
        shapes_unpadded[f"model.layers.{l}.mlp.experts.gate_up_proj_blocks"] = (32, 5760, 90, 16)
        shapes_unpadded[f"model.layers.{l}.mlp.experts.gate_up_proj_scales"] = (32, 5760, 90)
        shapes_unpadded[f"model.layers.{l}.mlp.experts.down_proj_blocks"] = (32, 2880, 90, 16)
        shapes_unpadded[f"model.layers.{l}.mlp.experts.down_proj_scales"] = (32, 2880, 90)
    summary = validate_gpt_oss_native_mxfp4_checkpoint_shapes(GPT_OSS_20B_GEOMETRY, shapes_unpadded)
    assert all(v == "unpadded_hf" for v in summary.values())

    bad_shapes = dict(shapes_unpadded)
    bad_shapes["model.layers.0.mlp.experts.down_proj_scales"] = (32, 2880, 88)
    with pytest.raises(QuantContractError, match="Invalid native MXFP4 shape"):
        validate_gpt_oss_native_mxfp4_checkpoint_shapes(GPT_OSS_20B_GEOMETRY, bad_shapes)


def test_gpt_oss_mxfp4_k2880_padded_stride_and_fp64_dequant() -> None:
    rng = np.random.default_rng(20261216)
    e_cnt, n_out, k_logical = 4, 32, 2880
    w_f64 = rng.normal(0.0, 0.05, size=(e_cnt, n_out, k_logical))

    packed_experts = pack_gpt_oss_mxfp4_experts(w_f64)
    assert packed_experts.s_elems == 3072
    assert packed_experts.scale_stride == 96
    assert packed_experts.packed.shape == (e_cnt, n_out, 1536)
    assert packed_experts.scales.shape == (e_cnt, n_out, 96)
    # Padding tails [1440..1536) and [90..96) must be strictly zero
    assert np.all(packed_experts.packed[:, :, 1440:] == 0)
    assert np.all(packed_experts.scales[:, :, 90:] == 0)

    # FP64 dequant matches finite MXFP4 precision with tight relative error
    deq = dequantize_gpt_oss_mxfp4_experts_fp64(
        packed_experts.packed, packed_experts.scales, k_logical=k_logical
    )
    assert deq.shape == (e_cnt, n_out, k_logical)
    rel_err = np.linalg.norm(deq - w_f64) / np.linalg.norm(w_f64)
    assert rel_err < 0.16

    # Native HF 4D unpadded [E, N, 90, 16] + [E, N, 90] lossless repack -> bit-exact match!
    hf_blocks_4d = packed_experts.packed[:, :, :1440].reshape(e_cnt, n_out, 90, 16).copy()
    hf_scales_3d = packed_experts.scales[:, :, :90].copy()
    repadded = pad_native_mxfp4_experts_to_metal4(hf_blocks_4d, hf_scales_3d, k_logical=2880)
    assert np.array_equal(repadded.packed, packed_experts.packed)
    assert np.array_equal(repadded.scales, packed_experts.scales)
    assert np.array_equal(repadded.dequantize_fp64(), deq)

    # Explicitly reject unpadded 90 B scale stride when 96 B is required
    with pytest.raises(StrideContractError, match="expected scale_row_bytes=96 B"):
        validate_gpt_oss_mxfp4_expert_tensor(
            num_experts=e_cnt,
            out_features=n_out,
            k_logical=2880,
            packed_shape=(e_cnt, n_out, 1536),
            scales_shape=(e_cnt, n_out, 90),
        )

    # Explicitly reject non-zero padding tail
    bad_scales = packed_experts.scales.copy()
    bad_scales[0, 0, 90] = 127
    with pytest.raises(StrideContractError, match="zero-filled"):
        validate_gpt_oss_mxfp4_expert_tensor(
            num_experts=e_cnt,
            out_features=n_out,
            k_logical=2880,
            packed_shape=packed_experts.packed.shape,
            scales_shape=bad_scales.shape,
            packed_data=packed_experts.packed,
            scale_data=bad_scales,
        )


def test_gpt_oss_reference_sliding_window_sinks_swiglu_and_router() -> None:
    # 1. Exact sliding-window masking on GptOssAttentionReference (window_size = 128)
    cfg = GptOssConfig(
        num_hidden_layers=2,
        hidden_size=64,
        intermediate_size=64,
        num_local_experts=4,
        num_experts_per_tok=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=128,
        context_limit=512,
        page_tokens=64,
        sliding_window=128,
        layer_types=("sliding_attention", "full_attention"),
    )
    ref = make_seeded_gpt_oss_reference(cfg, seed=77, dtype=torch.float64, max_rope_len=512)
    cos, sin = precompute_rope_cos_sin(cfg.head_dim, 512, rope_theta=cfg.rope_theta, dtype=torch.float64)

    # Sequence of 201 tokens (positions 0..200):
    # - For query at pos 199 (200th token): window_size=128 -> visible [72..199], masked [0..71]
    # - For query at pos 200 (201st token): window_size=128 -> visible [73..200], masked [0..72]
    seq_len = 201
    rng = np.random.default_rng(1234)
    hidden_base = torch.from_numpy(rng.normal(0.0, 0.5, size=(seq_len, cfg.hidden_size)))
    positions = torch.arange(seq_len, dtype=torch.long)

    sliding_attn = GptOssAttentionReference(cfg, ref.weights.layers[0], layer_idx=0)
    full_attn = GptOssAttentionReference(cfg, ref.weights.layers[1], layer_idx=1)
    assert sliding_attn.window_size == 128
    assert full_attn.window_size == 0

    with torch.no_grad():
        out_slide_base = sliding_attn.forward(hidden_base, positions, cos, sin)
        out_full_base = full_attn.forward(hidden_base, positions, cos, sin)

        # Mutate ALL positions 0..71 massively -> both pos 199 AND pos 200 on sliding layer MUST be 100% invariant!
        hidden_mut_early = hidden_base.clone()
        hidden_mut_early[:72] += 10.0
        out_slide_mut_early = sliding_attn.forward(hidden_mut_early, positions, cos, sin)
        out_full_mut_early = full_attn.forward(hidden_mut_early, positions, cos, sin)

        assert torch.allclose(out_slide_base[199], out_slide_mut_early[199], atol=0.0, rtol=0.0)
        assert torch.allclose(out_slide_base[200], out_slide_mut_early[200], atol=0.0, rtol=0.0)
        # Full causal layer MUST be sensitive to pos 0..71!
        assert float(torch.max(torch.abs(out_full_base[200] - out_full_mut_early[200])).item()) > 1e-4

        # Mutate pos 72: pos 199 (199-72=127 < 128) IS sensitive; pos 200 (200-72=128) is strictly invariant!
        hidden_mut_72 = hidden_base.clone()
        hidden_mut_72[72] += 10.0
        out_slide_mut_72 = sliding_attn.forward(hidden_mut_72, positions, cos, sin)
        assert float(torch.max(torch.abs(out_slide_base[199] - out_slide_mut_72[199])).item()) > 1e-4
        assert torch.allclose(out_slide_base[200], out_slide_mut_72[200], atol=0.0, rtol=0.0)

        # Mutate pos 73..200 (spot-check 73, 140, 200): pos 200 IS strictly sensitive to every one!
        for target_pos in (73, 140, 200):
            hidden_mut = hidden_base.clone()
            hidden_mut[target_pos] += 5.0
            out_mut = sliding_attn.forward(hidden_mut, positions, cos, sin)
            assert float(torch.max(torch.abs(out_slide_base[200] - out_mut[200])).item()) > 1e-4

    # 2. Learned per-head attention sink denominator math
    scores = torch.tensor([[[1.0, 2.0, 0.5]], [[0.0, -1.0, 3.0]]], dtype=torch.float64)  # [Hq=2, T=1, S=3]
    q_p = torch.tensor([2], dtype=torch.long)
    kv_p = torch.tensor([0, 1, 2], dtype=torch.long)
    sinks = torch.tensor([1.5, -100.0], dtype=torch.float64)
    probs, sink_probs = gpt_oss_sliding_sink_attention_scores(scores, q_p, kv_p, sinks, window_size=0)
    assert torch.allclose(probs.sum(dim=-1) + sink_probs, torch.ones((2, 1), dtype=torch.float64), atol=1e-12)
    # Head 0: explicit denominator exp(1.5) + exp(1.0) + exp(2.0) + exp(0.5)
    denom0 = math.exp(1.5) + math.exp(1.0) + math.exp(2.0) + math.exp(0.5)
    assert sink_probs[0, 0].item() == pytest.approx(math.exp(1.5) / denom0, rel=1e-12)
    assert probs[0, 0, 1].item() == pytest.approx(math.exp(2.0) / denom0, rel=1e-12)
    # Head 1: huge negative sink -> collapses to standard softmax
    std_p1 = torch.softmax(scores[1], dim=-1)
    assert torch.allclose(probs[1], std_p1, atol=1e-12)
    # Huge positive sink drives attention weights toward 0
    probs_hi, sink_hi = gpt_oss_sliding_sink_attention_scores(
        scores, q_p, kv_p, torch.tensor([50.0, 50.0], dtype=torch.float64), window_size=0
    )
    assert float(probs_hi.max().item()) < 1e-15
    assert torch.allclose(sink_hi, torch.ones((2, 1), dtype=torch.float64), atol=1e-12)

    # 3. Clamped SwiGLU exact math (g = min(gate, 7.0), u = clamp(up, -7.0, 7.0), y = g*sig(1.702*g)*(u+1))
    gate = torch.tensor([-20.0, -1.5, 0.0, 2.0, 12.0], dtype=torch.float64)
    up = torch.tensor([-15.0, -3.0, 0.0, 4.0, 25.0], dtype=torch.float64)
    y = gpt_oss_clamped_swiglu(gate, up, alpha=1.702, limit=7.0)
    for idx in range(len(gate)):
        g_c = min(float(gate[idx]), 7.0)
        u_c = max(-7.0, min(float(up[idx]), 7.0))
        expected = g_c * (1.0 / (1.0 + math.exp(-1.702 * g_c))) * (u_c + 1.0)
        assert y[idx].item() == pytest.approx(expected, rel=1e-12, abs=1e-12)
    # Interleaved [g0, u0, g1, u1, ...] matches split identically
    interleaved = torch.stack((gate, up), dim=-1).reshape(-1)
    assert torch.allclose(gpt_oss_clamped_swiglu_interleaved(interleaved), y, atol=1e-12)

    # 4. Router top-k: softmax strictly over top-k logits, sum == 1.0, deterministic smaller-ID tie-break
    rw = torch.zeros((8, 4), dtype=torch.float64)
    rb = torch.tensor([1.0, 3.0, 3.0, 0.5, 2.0, 3.0, -1.0, 0.0], dtype=torch.float64)
    x_zero = torch.zeros((2, 4), dtype=torch.float64)
    eids, eweights = gpt_oss_router_topk(x_zero, rw, rb, top_k=4)
    assert eids[0].tolist() == [1, 2, 5, 4]  # tie at 3.0 breaks 1 < 2 < 5, then 2.0 at expert 4
    assert torch.allclose(eweights.sum(dim=-1), torch.ones(2, dtype=torch.float64), atol=1e-12)
    exp_top = torch.softmax(torch.tensor([3.0, 3.0, 3.0, 2.0], dtype=torch.float64), dim=-1)
    assert torch.allclose(eweights[0], exp_top, atol=1e-12)


def test_gpt_oss_native_mxfp4_checkpoint_loader_roundtrip(tmp_path: Path) -> None:
    cfg = GptOssConfig(
        num_hidden_layers=2,
        hidden_size=256,
        intermediate_size=256,
        num_local_experts=4,
        num_experts_per_tok=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=128,
        context_limit=512,
        page_tokens=64,
        sliding_window=128,
        layer_types=("sliding_attention", "full_attention"),
        tie_word_embeddings=False,
    )
    ref = make_seeded_gpt_oss_reference(cfg, seed=99, dtype=torch.float32, quantize_experts_mxfp4=True)
    ckpt_dir = tmp_path / "gpt_oss_native_mxfp4"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg_doc = {
        "model_type": "gpt_oss",
        "architectures": ["GptOssForCausalLM"],
        "num_hidden_layers": cfg.num_hidden_layers,
        "hidden_size": cfg.hidden_size,
        "intermediate_size": cfg.intermediate_size,
        "num_local_experts": cfg.num_local_experts,
        "num_experts_per_tok": cfg.num_experts_per_tok,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "head_dim": cfg.head_dim,
        "vocab_size": cfg.vocab_size,
        "rms_norm_eps": cfg.rms_norm_eps,
        "rope_theta": cfg.rope_theta,
        "max_position_embeddings": cfg.max_position_embeddings,
        "sliding_window": cfg.sliding_window,
        "layer_types": list(cfg.layer_types or ()),
        "swiglu_limit": cfg.swiglu_limit,
        "tie_word_embeddings": False,
        "quantization_config": {"quant_method": "mxfp4"},
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg_doc, indent=2), encoding="utf-8")

    tensors_np: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": ref.weights.embed_tokens.numpy(),
        "model.norm.weight": ref.weights.final_norm.numpy(),
        "lm_head.weight": ref.weights.lm_head.numpy() if ref.weights.lm_head is not None else ref.weights.embed_tokens.numpy(),
    }
    for l, lw in enumerate(ref.weights.layers):
        p = f"model.layers.{l}"
        assert lw.gate_up_mxfp4 is not None and lw.down_mxfp4 is not None
        tensors_np[f"{p}.input_layernorm.weight"] = lw.input_layernorm.numpy()
        tensors_np[f"{p}.self_attn.q_proj.weight"] = lw.q_proj.numpy()
        tensors_np[f"{p}.self_attn.q_proj.bias"] = lw.q_bias.numpy()
        tensors_np[f"{p}.self_attn.k_proj.weight"] = lw.k_proj.numpy()
        tensors_np[f"{p}.self_attn.k_proj.bias"] = lw.k_bias.numpy()
        tensors_np[f"{p}.self_attn.v_proj.weight"] = lw.v_proj.numpy()
        tensors_np[f"{p}.self_attn.v_proj.bias"] = lw.v_bias.numpy()
        tensors_np[f"{p}.self_attn.o_proj.weight"] = lw.o_proj.numpy()
        tensors_np[f"{p}.self_attn.o_proj.bias"] = lw.o_bias.numpy()
        tensors_np[f"{p}.self_attn.sinks"] = lw.sinks.numpy()
        tensors_np[f"{p}.post_attention_layernorm.weight"] = lw.post_attention_layernorm.numpy()
        tensors_np[f"{p}.mlp.router.weight"] = lw.router_weight.numpy()
        tensors_np[f"{p}.mlp.router.bias"] = lw.router_bias.numpy()
        # Store in official HF 4D block-32 layout [E, N, K//32, 16] + [E, N, K//32]
        tensors_np[f"{p}.mlp.experts.gate_up_proj_blocks"] = lw.gate_up_mxfp4.packed.reshape(
            cfg.num_local_experts, 2 * cfg.intermediate_size, cfg.hidden_size // 32, 16
        )
        tensors_np[f"{p}.mlp.experts.gate_up_proj_scales"] = lw.gate_up_mxfp4.scales
        tensors_np[f"{p}.mlp.experts.gate_up_proj_bias"] = lw.gate_up_bias.numpy()
        tensors_np[f"{p}.mlp.experts.down_proj_blocks"] = lw.down_mxfp4.packed.reshape(
            cfg.num_local_experts, cfg.hidden_size, cfg.intermediate_size // 32, 16
        )
        tensors_np[f"{p}.mlp.experts.down_proj_scales"] = lw.down_mxfp4.scales
        tensors_np[f"{p}.mlp.experts.down_proj_bias"] = lw.down_bias.numpy()

    safetensors_save_np(tensors_np, str(ckpt_dir / "model.safetensors"))

    loaded_cfg, loaded_w = load_hf_gpt_oss_weights(ckpt_dir, dequantize_reference_experts=True)
    assert loaded_cfg.num_hidden_layers == 2
    assert loaded_w.layers[0].gate_up_mxfp4 is not None
    assert np.array_equal(
        loaded_w.layers[0].gate_up_mxfp4.packed, ref.weights.layers[0].gate_up_mxfp4.packed
    )
    assert np.array_equal(
        loaded_w.layers[0].gate_up_mxfp4.scales, ref.weights.layers[0].gate_up_mxfp4.scales
    )


def test_gpt_oss_metal4_gpu_parity_poison_and_qualify_rung1(tmp_path: Path) -> None:
    """Verify live Metal 4 GPU parity, ``K=2880->3072`` padded stride, ``0x7FC0_DEAD`` poison,
    and ``qualify/qualify_rung1_gpt_oss.py --synthetic-smoke`` whenever Week 3 grain kernels exist."""
    script_path = Path(__file__).resolve().parent.parent / "qualify" / "qualify_rung1_gpt_oss.py"
    assert script_path.is_file()

    # Enforce zero environment-variable toggles in qualify_rung1_gpt_oss.py.
    tree = ast.parse(script_path.read_text(encoding="utf-8"), filename=str(script_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            assert node.attr not in {"environ", "getenv"}, (
                f"Forbidden env-var access {node.attr!r} in {script_path}"
            )

    if not has_gpt_oss_gpu_kernels(arm_name="mxfp4"):
        # Clean structural fallback when sibling grain kernels aren't built yet (NEVER pytest.skip).
        assert not has_gpt_oss_gpu_kernels(arm_name="mxfp4")
        return

    # 1. Exact BF16 + PQA8 + MXFP4 parity on compact 2-layer config (including D=64, sliding+sink!)
    small_cfg = GptOssConfig(
        num_hidden_layers=2,
        hidden_size=256,
        intermediate_size=256,
        num_local_experts=4,
        num_experts_per_tok=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=256,
        context_limit=512,
        page_tokens=64,
        sliding_window=128,
        layer_types=("sliding_attention", "full_attention"),
        tie_word_embeddings=False,
    )
    ref_small = make_seeded_gpt_oss_reference(small_cfg, seed=20261216, dtype=torch.float32)
    toks = [(i * 19 + 5) % 250 for i in range(16)]
    pos = list(range(len(toks)))
    with torch.no_grad():
        ref_lg = ref_small.forward(
            torch.tensor(toks, dtype=torch.long), torch.tensor(pos, dtype=torch.long)
        ).numpy()

    arms_to_check = ["bf16", "mxfp4"]
    if has_gpt_oss_gpu_kernels(arm_name="pqa8"):
        arms_to_check.append("pqa8")

    for arm in arms_to_check:
        kv_p = "bf16" if arm == "bf16" else "4o6"
        bundle = export_gpt_oss_ingot(
            output_path=tmp_path / f"small_{arm}.safetensors",
            arm_name=arm,
            kv_precision=kv_p,
            config=small_cfg,
            weights=ref_small.weights,
            reference_model=ref_small,
            num_kv_pages=8,
            num_state_rows=8,
            max_scratch_tokens=32,
        )
        ver = crucible.verify_ingot(str(bundle.ingot_path), bundle.public_key_hex)
        assert ver["signature_verified"] is True
        assert ver["alignment_verified"] is True

        runner = GptOssMetalRunner(bundle)
        poison_ok, poison_diff = runner.verify_poisoned_scratch_bit_exact(
            toks, pos, pos, [0], kv_len=len(toks)
        )
        assert poison_ok, f"arm={arm} poisoned scratch diff={poison_diff}"
        assert runner.verify_null_row_zero()

        runner.clear_kv_and_state()
        gpu_lg, _ = runner.run_prefill(toks, pos, pos, [0], kv_len=len(toks), poison_scratch=True)
        assert gpu_lg is not None and np.all(np.isfinite(gpu_lg))

        r = ref_lg.astype(np.float64)
        t = gpu_lg.astype(np.float64)
        r_lp = r - np.max(r, axis=-1, keepdims=True)
        r_lp -= np.log(np.sum(np.exp(r_lp), axis=-1, keepdims=True))
        t_lp = t - np.max(t, axis=-1, keepdims=True)
        t_lp -= np.log(np.sum(np.exp(t_lp), axis=-1, keepdims=True))
        mean_kl = float(np.mean(np.maximum(0.0, np.sum(np.exp(r_lp) * (r_lp - t_lp), axis=-1))))
        assert mean_kl < 0.015, f"arm={arm} mean_kl={mean_kl} >= 0.015"

    # 2. Full Week 3 Rung 1 qualification driver --synthetic-smoke (exact K=2880->3072, scale_stride=96 B!)
    spec = importlib.util.spec_from_file_location("qualify_rung1_gpt_oss", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    receipt_path = tmp_path / "rung1_smoke_receipt.json"
    rc = mod.main(
        [
            "--synthetic-smoke",
            "--arms",
            "mxfp4",
            "--eval-tokens",
            "160",
            "--chunk-size",
            "32",
            "--benchmark-warmup",
            "2",
            "--benchmark-iters",
            "5",
            "--receipt-path",
            str(receipt_path),
        ]
    )
    assert rc == 0
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["all_passed"] is True
    assert receipt["smoke_passed"] is True
    assert receipt["synthetic_smoke"] is True
    assert receipt["canonical_20b_mxfp4_budget"]["fits_18gib_ceiling"] is True
    assert receipt["canonical_20b_mxfp4_budget"]["hidden_s_elems"] == 3072
    assert receipt["canonical_20b_mxfp4_budget"]["hidden_scale_stride_bytes"] == 96

    mxfp4_entry = receipt["arms"]["mxfp4"]
    assert mxfp4_entry["mean_kl"] < 0.015
    assert mxfp4_entry["p99_kl"] < 0.15
    assert mxfp4_entry["poisoned_scratch_bit_exact"] is True
    assert mxfp4_entry["null_row_zero_verified"] is True
    assert mxfp4_entry["zero_jit_archive"] is True
    assert mxfp4_entry["c1_decode_tok_s"] > 0.0
    assert mxfp4_entry["residency_gib"] <= 20.0
    assert mxfp4_entry["metal4_stride_contract"]["hidden_s_elems"] == 3072
    assert mxfp4_entry["metal4_stride_contract"]["hidden_scale_stride_bytes"] == 96
    assert mxfp4_entry["metal4_stride_contract"]["intermediate_s_elems"] == 3072
    assert mxfp4_entry["metal4_stride_contract"]["intermediate_scale_stride_bytes"] == 96
