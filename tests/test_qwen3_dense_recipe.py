"""Tests for Stage 0 ``qwen3_dense`` recipe declaration, memory budgets, and validators."""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest
from safetensors.numpy import save as safetensors_save

from alloys.recipes import (
    CONTINUATION_ALIGN_BYTES,
    DefaultSamplingParameters,
    KvCachePrecision,
    ProgramKind,
    SamplingBound,
    WeightPrecision,
)
from alloys.recipes.qwen3_dense import (
    ARM_BF16,
    ARM_MXFP4,
    ARM_MXFP8,
    ARM_PQA8,
    ARM_QA8,
    ARM_W8A8_INT8,
    QWEN3_1_7B_GEOMETRY,
    QWEN3_4B_DEFAULT_SAMPLING,
    QWEN3_4B_GEOMETRY,
    QWEN3_DENSE_ARMS,
    QWEN3_DENSE_RECIPE,
    STAGE0_SERVING_RESIDENCY_LIMIT_BYTES,
    ConfigValidationError,
    QuantContractError,
    SafetensorsHeaderError,
    StrideContractError,
    build_qwen3_cache_geometry,
    build_qwen3_continuation_layout,
    build_qwen3_program_catalog,
    checkpoint_tensor_map,
    estimate_qwen3_memory_budget,
    validate_mxfp_padded_stride,
    validate_qwen3_config,
    validate_safetensors_header_bounds,
    validate_safetensors_quant_contract,
)


def test_qwen3_4b_exact_geometry() -> None:
    g = QWEN3_4B_GEOMETRY
    assert g.num_hidden_layers == 36
    assert g.hidden_size == 2560
    assert g.intermediate_size == 9728
    assert g.num_attention_heads == 32
    assert g.num_key_value_heads == 8
    assert g.gqa_group_size == 4
    assert g.head_dim == 128
    assert g.vocab_size == 151_936
    assert g.page_tokens == 64
    assert g.context_limit == 32_768
    assert g.qk_norm is True
    assert g.hidden_act == "silu"
    assert g.attention_bias is False


def test_qwen3_three_export_arms() -> None:
    assert [arm.name for arm in QWEN3_DENSE_ARMS] == [
        "bf16",
        "mxfp4",
        "qa8",
        "w8a8_int8",
        "pqa8",
        "mxfp8",
    ]

    # Arm A: exact BF16 weights + BF16 KV
    assert ARM_BF16.linear_precision is WeightPrecision.BF16
    assert ARM_BF16.kv_cache_precision is KvCachePrecision.BF16

    # Arm B: OCP MXFP4 g32 linear + exact BF16 K/V, norms & lm_head + FP8 KV
    assert ARM_MXFP4.linear_precision is WeightPrecision.MXFP4
    assert ARM_MXFP4.weight_group_size == 32
    assert ARM_MXFP4.scale_dtype == "ue8m0"
    assert ARM_MXFP4.kv_proj_precision is WeightPrecision.BF16
    assert ARM_MXFP4.norm_precision is WeightPrecision.BF16
    assert ARM_MXFP4.lm_head_precision is WeightPrecision.BF16
    assert ARM_MXFP4.kv_cache_precision is KvCachePrecision.FP8_E4M3
    assert ARM_MXFP4.requires_bfloat_to_half_pow2_prescale is True

    # Arm C: signed INT4 g64 QA8 linear + exact BF16 K/V, norms & lm_head + FP8 KV
    assert ARM_QA8.linear_precision is WeightPrecision.INT4_QA8
    assert ARM_QA8.weight_group_size == 64
    assert ARM_QA8.kv_proj_precision is WeightPrecision.BF16
    assert ARM_QA8.norm_precision is WeightPrecision.BF16
    assert ARM_QA8.lm_head_precision is WeightPrecision.BF16
    assert ARM_QA8.kv_cache_precision is KvCachePrecision.FP8_E4M3
    assert ARM_QA8.requires_int8_act_quant_dispatch is True

    # Arm D: long-K W8A8 INT8 linear + exact BF16 K/V, norms & lm_head + FP8 KV
    assert ARM_W8A8_INT8.linear_precision is WeightPrecision.W8A8_INT8
    assert ARM_W8A8_INT8.weight_group_size is None
    assert ARM_W8A8_INT8.kv_proj_precision is WeightPrecision.BF16
    assert ARM_W8A8_INT8.norm_precision is WeightPrecision.BF16
    assert ARM_W8A8_INT8.lm_head_precision is WeightPrecision.BF16
    assert ARM_W8A8_INT8.kv_cache_precision is KvCachePrecision.FP8_E4M3
    assert ARM_W8A8_INT8.requires_int8_act_quant_dispatch is True

    # Arm E: progressive W4A8 PQA8 linear + exact BF16 K/V, norms & lm_head + FP8 KV
    assert ARM_PQA8.linear_precision is WeightPrecision.PQA8
    assert ARM_PQA8.weight_group_size == 128
    assert ARM_PQA8.kv_proj_precision is WeightPrecision.BF16
    assert ARM_PQA8.norm_precision is WeightPrecision.BF16
    assert ARM_PQA8.lm_head_precision is WeightPrecision.BF16
    assert ARM_PQA8.kv_cache_precision is KvCachePrecision.FP8_E4M3
    assert ARM_PQA8.requires_int8_act_quant_dispatch is True

    # Arm A2 (negative control): OCP MXFP8 g32 linear + exact BF16 K/V, norms & lm_head + FP8 KV
    assert ARM_MXFP8.linear_precision is WeightPrecision.MXFP8
    assert ARM_MXFP8.weight_group_size == 32
    assert ARM_MXFP8.scale_dtype == "ue8m0"
    assert ARM_MXFP8.kv_proj_precision is WeightPrecision.BF16
    assert ARM_MXFP8.norm_precision is WeightPrecision.BF16
    assert ARM_MXFP8.lm_head_precision is WeightPrecision.BF16
    assert ARM_MXFP8.kv_cache_precision is KvCachePrecision.FP8_E4M3

    # Verify tensor map preserves exact BF16 on k_proj, v_proj, norms, and embed_tokens for all quantized arms.
    for arm in (ARM_MXFP4, ARM_QA8, ARM_W8A8_INT8, ARM_PQA8, ARM_MXFP8):
        tensors = {t.hf_name: t for t in checkpoint_tensor_map(arm)}
        assert tensors["model.embed_tokens.weight"].precision is WeightPrecision.BF16
        assert tensors["model.norm.weight"].precision is WeightPrecision.BF16
        assert tensors["model.layers.0.self_attn.k_proj.weight"].precision is WeightPrecision.BF16
        assert tensors["model.layers.0.self_attn.v_proj.weight"].precision is WeightPrecision.BF16
        assert tensors["model.layers.0.self_attn.q_norm.weight"].precision is WeightPrecision.BF16
        assert tensors["model.layers.0.self_attn.k_norm.weight"].precision is WeightPrecision.BF16
        assert tensors["model.layers.0.self_attn.q_proj.weight"].precision is arm.linear_precision
        assert tensors["model.layers.0.mlp.gate_proj.weight"].precision is arm.linear_precision


def test_default_sampling_parameters_contract() -> None:
    s = QWEN3_4B_DEFAULT_SAMPLING
    assert s.temperature > 0.0
    assert 0.0 < s.top_p <= 1.0
    assert s.top_k >= 1
    assert s.temperature_bounds is not None and s.temperature_bounds.contains(s.temperature)
    assert s.top_p_bounds is not None and s.top_p_bounds.contains(s.top_p)
    assert s.top_k_bounds is not None and s.top_k_bounds.contains(float(s.top_k))

    # temperature == 0 must be rejected (PLAN.md §4.C).
    with pytest.raises(ValueError, match="temperature"):
        DefaultSamplingParameters(
            temperature=0.0, top_p=0.95, top_k=20, source="Model card test"
        )

    # Bound violation must be rejected.
    with pytest.raises(ValueError, match="outside inclusive bounds"):
        DefaultSamplingParameters(
            temperature=2.5,
            top_p=0.95,
            top_k=20,
            temperature_bounds=SamplingBound(0.01, 2.0),
            source="Model card test",
        )

    # Sourced from generation_config.json must be rejected.
    with pytest.raises(ValueError, match="generation_config.json"):
        DefaultSamplingParameters(
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            source="Loaded from generation_config.json",
        )


def test_continuation_pool_layout_invariants() -> None:
    layout = build_qwen3_continuation_layout(max_active=4, state_rows_per_request=1, snapshot_rows=64)
    assert layout.null_row_index == 0
    assert layout.row_bytes % CONTINUATION_ALIGN_BYTES == 0
    assert layout.execution_row_range == range(1, 5)
    assert layout.snapshot_row_range == range(5, 69)
    assert layout.total_rows == 69
    assert layout.total_bytes == 69 * layout.row_bytes
    assert layout.row_byte_offset(0) == 0
    assert layout.row_byte_offset(1) == layout.row_bytes

    for region in layout.regions:
        assert region.offset_bytes % CONTINUATION_ALIGN_BYTES == 0
        assert region.end_bytes <= layout.row_bytes

    final_hidden = layout.region_by_name("final_hidden")
    assert final_hidden.size_bytes == 2560 * 2


def test_page_id_plane_byte_math_and_domain_separation() -> None:
    bf16_geom = build_qwen3_cache_geometry(KvCachePrecision.BF16)
    fp8_geom = build_qwen3_cache_geometry(KvCachePrecision.FP8_E4M3)
    kv4o6_geom = build_qwen3_cache_geometry(KvCachePrecision.KV_4O6)

    # Exact bytes per token across all 36 layers, 2 (K+V), 8 KV heads, 128 head_dim:
    # BF16: 36 * 2 * 8 * 128 * 2 = 147,456 B/token
    assert bf16_geom.bytes_per_token_all_layers == pytest.approx(147_456.0)
    assert bf16_geom.bytes_per_page_total == 147_456 * 64

    # FP8 (8.5 bpw = 1 B data + 2 B FP16 scale / 32 elems = 17/16 B/elem):
    # 36 * 2 * 8 * 128 * 17/16 = 78,336 B/token
    assert fp8_geom.bytes_per_token_all_layers == pytest.approx(78_336.0)

    # 4o6kv (4.5 bpw = 0.5 B E2M1 + 1 B E4M3 / 16 elems = 9/16 B/elem):
    # 36 * 2 * 8 * 128 * 9/16 = 41,472 B/token (43.75% smaller than unscaled 8-bit 73,728 B/tok)
    assert kv4o6_geom.bytes_per_token_all_layers == pytest.approx(41_472.0)
    assert (73_728.0 - kv4o6_geom.bytes_per_token_all_layers) / 73_728.0 == pytest.approx(0.4375)

    # Domain separation: different precisions & state modes yield distinct offload identities.
    assert bf16_geom.plane_fingerprint_hex() != fp8_geom.plane_fingerprint_hex()
    assert fp8_geom.plane_fingerprint_hex() != kv4o6_geom.plane_fingerprint_hex()
    id_std = fp8_geom.offload_identity_hex("Qwen/Qwen3-4B", state_mode="standard")
    id_spec = fp8_geom.offload_identity_hex("Qwen/Qwen3-4B", state_mode="speculative")
    assert len(id_std) == 32  # 16-byte BLAKE2b hex
    assert id_std != id_spec


def test_stage0_program_catalog_matches_plan_7_4() -> None:
    catalog = build_qwen3_program_catalog(max_active=4)
    assert len(catalog) == 33

    by_kind: dict[ProgramKind, list] = {}
    for prog in catalog:
        by_kind.setdefault(prog.kind, []).append(prog)

    for kind in (
        ProgramKind.INIT,
        ProgramKind.RESTORE,
        ProgramKind.SNAPSHOT,
        ProgramKind.DECODE,
        ProgramKind.RESUME,
    ):
        assert [p.batch_size for p in by_kind[kind]] == [1, 2, 4]

    expected_prefill_tokens = [128, 256, 512, 1024, 1536, 2048]
    assert [p.prefill_tokens for p in by_kind[ProgramKind.PREFILL]] == expected_prefill_tokens
    assert all(p.batch_size == 1 and p.skips_lm_head for p in by_kind[ProgramKind.PREFILL])

    assert [
        p.prefill_tokens for p in by_kind[ProgramKind.TERMINAL_PREFILL]
    ] == expected_prefill_tokens
    assert all(
        p.batch_size == 1 and not p.skips_lm_head for p in by_kind[ProgramKind.TERMINAL_PREFILL]
    )

    mixed_pairs = [(p.batch_size, p.decode_width, p.prefill_tokens) for p in by_kind[ProgramKind.MIXED]]
    assert mixed_pairs == [
        (2, 1, 128),
        (2, 1, 256),
        (2, 1, 512),
        (4, 1, 128),
        (4, 1, 256),
        (4, 1, 512),
    ]
    assert all(p.binds_prefill_row for p in by_kind[ProgramKind.MIXED])

    # Only DECODE (and SPECULATIVE when present) may enable dual-frame pipelining.
    for prog in catalog:
        if prog.kind is ProgramKind.DECODE:
            assert prog.allows_dual_frame_pipeline is True
        else:
            assert prog.allows_dual_frame_pipeline is False


def test_all_three_qwen3_4b_arms_fit_8_gib_serving_ceiling() -> None:
    for arm in QWEN3_DENSE_RECIPE.quant_arms:
        budget = estimate_qwen3_memory_budget(arm)
        assert budget.fits_stage0_ceiling, (
            f"Arm {arm.name} exceeded 8 GiB ceiling: {budget.total_serving_gib:.3f} GiB"
        )
        assert budget.total_serving_bytes <= STAGE0_SERVING_RESIDENCY_LIMIT_BYTES

    # Verify realistic weight footprints: Arm A ~7.5 GiB, Arms B & C ~2.8-2.9 GiB.
    b_bf16 = estimate_qwen3_memory_budget(ARM_BF16)
    b_mxfp4 = estimate_qwen3_memory_budget(ARM_MXFP4)
    b_qa8 = estimate_qwen3_memory_budget(ARM_QA8)

    assert 7.4 <= b_bf16.weights_gib <= 7.65
    assert 2.6 <= b_mxfp4.weights_gib <= 3.0
    assert 2.7 <= b_qa8.weights_gib <= 3.1
    assert b_mxfp4.kv_tokens_capacity == 32_768
    assert b_qa8.kv_tokens_capacity == 32_768


def test_validate_qwen3_config_accepts_and_rejects() -> None:
    valid_cfg = {
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "num_hidden_layers": 36,
        "hidden_size": 2560,
        "intermediate_size": 9728,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 151936,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "max_position_embeddings": 40960,
        "tie_word_embeddings": True,
        "attention_bias": False,
        "hidden_act": "silu",
    }
    parsed = validate_qwen3_config(valid_cfg, require_qwen3_4b_exact=True)
    assert parsed == QWEN3_4B_GEOMETRY

    bad_type = dict(valid_cfg, model_type="llama")
    with pytest.raises(ConfigValidationError, match="model_type"):
        validate_qwen3_config(bad_type)

    bad_bias = dict(valid_cfg, attention_bias=True)
    with pytest.raises(ConfigValidationError, match="attention_bias"):
        validate_qwen3_config(bad_bias)

    bad_k = dict(valid_cfg, hidden_size=2570)
    with pytest.raises(ConfigValidationError, match="% 32 == 0"):
        validate_qwen3_config(bad_k)


def test_safetensors_quant_contract_shape_refutation() -> None:
    # Valid 4-bit group 64 for K=2560: w_cols = 2560*4/32 = 320, scales_cols = 2560/64 = 40.
    ok = validate_safetensors_quant_contract(
        bits=4,
        group_size=64,
        weight_shape=(4096, 320),
        scales_shape=(4096, 40),
        biases_shape=(4096, 40),
        in_features=2560,
        scale_dtype="bf16",
    )
    assert ok.in_features == 2560

    # Valid 4-bit group 128 for K=2560: w_cols = 320, scales_cols = 20.
    ok_g128 = validate_safetensors_quant_contract(
        bits=4,
        group_size=128,
        weight_shape=(4096, 320),
        scales_shape=(4096, 20),
        in_features=2560,
    )
    assert ok_g128.group_size == 128

    # Catch group-128 checkpoint misdeclared as group-64 (bits*group=256 != 32*320/20=512).
    with pytest.raises(QuantContractError, match="shape refutation failed"):
        validate_safetensors_quant_contract(
            bits=4,
            group_size=64,
            weight_shape=(4096, 320),
            scales_shape=(4096, 20),
        )

    # Disambiguate 4-bit/g128 vs 8-bit/g64 (same bits*group=512!) via config.json in_features.
    with pytest.raises(QuantContractError, match="4-bit/g128 vs 8-bit/g64"):
        validate_safetensors_quant_contract(
            bits=8,
            group_size=64,
            weight_shape=(4096, 320),
            scales_shape=(4096, 20),
            in_features=2560,
        )

    # Reject GPTQ .g_idx tensors.
    with pytest.raises(QuantContractError, match="g_idx"):
        validate_safetensors_quant_contract(
            bits=4,
            group_size=64,
            weight_shape=(4096, 320),
            scales_shape=(4096, 40),
            tensor_names=("model.layers.0.self_attn.q_proj.g_idx",),
        )


def test_metal4_padded_stride_and_scale_stride_validation() -> None:
    # GPT-OSS-20B K = 2880 -> S_elems = 3072 -> data_row_bytes = 1536 B, scale_row_bytes = 96 B.
    packed = np.zeros((16, 1536), dtype=np.uint8)
    scales = np.zeros((16, 96), dtype=np.uint8)
    ok = validate_mxfp_padded_stride(
        k_logical=2880,
        bits=4,
        data_row_bytes=1536,
        scale_row_bytes=96,
        packed_data=packed,
        scale_data=scales,
    )
    assert ok.s_elems == 3072
    assert ok.scale_row_bytes == 96

    # Reject K/32 = 90 B scale stride when S_elems/32 = 96 B is required!
    with pytest.raises(StrideContractError, match="expected scale_row_bytes=96 B"):
        validate_mxfp_padded_stride(
            k_logical=2880,
            bits=4,
            data_row_bytes=1536,
            scale_row_bytes=90,
        )

    # Reject pre-transposed [K, N] MXFP4 weights.
    with pytest.raises(StrideContractError, match="transpose_right=True"):
        validate_mxfp_padded_stride(
            k_logical=2880,
            bits=4,
            data_row_bytes=1536,
            scale_row_bytes=96,
            transpose_right=False,
        )

    # Reject non-zero padding bytes in [K..S_elems).
    bad_packed = packed.copy()
    bad_packed[0, 1440] = 0x11
    with pytest.raises(StrideContractError, match="zero-filled"):
        validate_mxfp_padded_stride(
            k_logical=2880,
            bits=4,
            data_row_bytes=1536,
            scale_row_bytes=96,
            packed_data=bad_packed,
            scale_data=scales,
        )


def test_safetensors_header_bounds_validation() -> None:
    raw = safetensors_save(
        {
            "a": np.zeros((4, 8), dtype=np.float32),
            "b": np.ones((2, 16), dtype=np.uint8),
        }
    )
    parsed = validate_safetensors_header_bounds(raw)
    assert set(parsed.keys()) == {"a", "b"}

    # Fabricate overlapping spans -> must raise.
    bad_header = json.dumps(
        {
            "x": {"dtype": "U8", "shape": [8], "data_offsets": [0, 8]},
            "y": {"dtype": "U8", "shape": [8], "data_offsets": [4, 12]},
        }
    ).encode("utf-8")
    bad_blob = struct.pack("<Q", len(bad_header)) + bad_header + bytes(12)
    with pytest.raises(SafetensorsHeaderError, match="Overlapping"):
        validate_safetensors_header_bounds(bad_blob)

    # Fabricate unaligned ingot -> must fail when require_16k_alignment=True.
    with pytest.raises(SafetensorsHeaderError, match="16384-byte aligned"):
        validate_safetensors_header_bounds(raw, is_ingot_core=True, require_16k_alignment=True)


def test_qwen3_1_7b_geometry_residency_program_catalog_and_validation() -> None:
    g = QWEN3_1_7B_GEOMETRY
    assert g.num_hidden_layers == 28
    assert g.hidden_size == 2048
    assert g.intermediate_size == 6144
    assert g.num_attention_heads == 16
    assert g.num_key_value_heads == 8
    assert g.gqa_group_size == 2
    assert g.head_dim == 128
    assert g.vocab_size == 151_936
    assert g.tie_word_embeddings is True
    assert g.rms_norm_eps == 1e-6
    assert g.rope_theta == 1_000_000.0

    # All 5 arms must fit strictly <= 8 GiB on BOTH Qwen3-1.7B and Qwen3-4B.
    for cfg in (QWEN3_1_7B_GEOMETRY, QWEN3_4B_GEOMETRY):
        for arm in QWEN3_DENSE_ARMS:
            budget = estimate_qwen3_memory_budget(arm, cfg)
            assert budget.fits_stage0_ceiling, (
                f"L={cfg.num_hidden_layers} arm={arm.name} exceeded 8 GiB: {budget.total_serving_gib:.3f} GiB"
            )
            assert budget.total_serving_bytes <= STAGE0_SERVING_RESIDENCY_LIMIT_BYTES

    # Verify Qwen3-4B w8a8_int8 & pqa8 weight footprints sit in expected ranges.
    b4_i8 = estimate_qwen3_memory_budget(ARM_W8A8_INT8, QWEN3_4B_GEOMETRY)
    b4_pqa8 = estimate_qwen3_memory_budget(ARM_PQA8, QWEN3_4B_GEOMETRY)
    assert 4.0 <= b4_i8.weights_gib <= 4.7
    assert 2.5 <= b4_pqa8.weights_gib <= 3.1

    # Program catalog stays 33 entries.
    assert len(build_qwen3_program_catalog(max_active=4)) == 33

    # validate_qwen3_config accepts both Qwen3-1.7B and Qwen3-4B cleanly.
    cfg_1_7b = {
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "num_hidden_layers": 28,
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 151936,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "max_position_embeddings": 40960,
        "tie_word_embeddings": True,
        "attention_bias": False,
        "hidden_act": "silu",
    }
    parsed = validate_qwen3_config(cfg_1_7b, require_known_geometry=True)
    assert parsed == QWEN3_1_7B_GEOMETRY

    unknown_cfg = dict(cfg_1_7b, num_hidden_layers=24)
    assert validate_qwen3_config(unknown_cfg).num_hidden_layers == 24
    with pytest.raises(ConfigValidationError, match="canonical Qwen3-1.7B or Qwen3-4B"):
        validate_qwen3_config(unknown_cfg, require_known_geometry=True)
