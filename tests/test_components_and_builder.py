"""Tests for ``alloys/components/`` and Stage 0 ``Qwen3DenseProgramBuilder`` (33 programs x 3 arms)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from alloys import cli
from alloys.components import (
    PreparedEmbedding,
    PreparedLinear,
    PreparedPagedGQA,
    PreparedRMSNorm,
    PreparedRoPE,
    PreparedSamplingHead,
    PreparedSwiGLU,
)
from alloys.recipes import KvCachePrecision, WeightPrecision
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
    Qwen3DenseProgramBuilder,
    build_prepared_artifacts,
)
from smelt.components.capacity import ProgramKind
from smelt.direct import DirectRequest, DirectRunner
from smelt.preparation import (
    ArgBindingKind,
    CoreStorage,
    DirectWeightLoader,
    IngotOutputFormat,
    KernelTacticSelector,
    M5_PRO_ROOFLINE_PROFILE,
    ProgramCatalog,
    ProgramRecorder,
    ProgramSignature,
    RuntimeCoreExporter,
    SymbolicArgBinding,
    ValueSourceKind,
)


def test_prepared_linear_bf16_mxfp4_qa8_and_padded_stride() -> None:
    storage = CoreStorage()
    catalog = ProgramCatalog()
    selector = KernelTacticSelector(M5_PRO_ROOFLINE_PROFILE)

    # 1. MXFP4 with K=2880 (GPT-OSS-20B non-256-aligned stride law: S_elems=3072, scale_stride=96 B)
    lin_mx = PreparedLinear.allocate(
        storage=storage,
        catalog=catalog,
        name="test.mxfp4_k2880",
        in_features=2880,
        out_features=64,
        precision=WeightPrecision.MXFP4,
    )
    assert lin_mx.s_elems == 3072
    assert lin_mx.scale_handle is not None
    assert lin_mx.tensor_desc is not None
    assert lin_mx.tensor_desc.scale_plane is not None
    assert lin_mx.tensor_desc.scale_plane.scale_row_stride_bytes == 96

    rng = np.random.default_rng(7)
    w_f64 = rng.standard_normal((64, 2880))
    packed_mx = lin_mx.pack_weights_from_float(w_f64)
    assert len(packed_mx[lin_mx.weight_handle.name]) == 64 * (3072 // 2)
    assert len(packed_mx[lin_mx.scale_handle.name]) == 64 * 96

    # 2. QA8 signed INT4 g64 (q^0x8, B'=B+8*S)
    lin_qa = PreparedLinear.allocate(
        storage=storage,
        catalog=catalog,
        name="test.qa8_k256",
        in_features=256,
        out_features=32,
        precision=WeightPrecision.INT4_QA8,
        group_size=64,
    )
    assert lin_qa.s_elems == 256
    assert lin_qa.scale_handle is not None and lin_qa.bias_handle is not None
    packed_qa = lin_qa.pack_weights_from_float(rng.standard_normal((32, 256)))
    assert len(packed_qa[lin_qa.weight_handle.name]) == 32 * 128
    assert len(packed_qa[lin_qa.scale_handle.name]) == 32 * 4 * 2
    assert len(packed_qa[lin_qa.bias_handle.name]) == 32 * 4 * 2

    # 3. Verify decode (M=1 -> qmv4) vs prefill (M=256 -> prescale+mxfp4_a16_inline / bf16_int4_tgd)
    x_buf = storage.allocate_retained("x_buf", 256 * 2880 * 2)
    y_buf = storage.allocate_retained("y_buf", 256 * 64 * 2)
    pre_buf = storage.allocate_retained("pre_buf", lin_mx.prepass_scratch_bytes(256, selector))

    rec_dec = ProgramRecorder(
        ProgramSignature("dec", ProgramKind.DECODE, batch_capacity=1, token_capacity=1)
    )
    info_dec_mx = lin_mx.record(
        recorder=rec_dec,
        selector=selector,
        m=1,
        input_binding=SymbolicArgBinding.buffer(0, x_buf.id),
        output_binding=SymbolicArgBinding.buffer(0, y_buf.id),
    )
    assert info_dec_mx.prepass_op_index is None
    assert info_dec_mx.tactic.entry_point == "qmv4_mxfp4_bm1"

    info_dec_qa = lin_qa.record(
        recorder=rec_dec,
        selector=selector,
        m=1,
        input_binding=SymbolicArgBinding.buffer(0, x_buf.id),
        output_binding=SymbolicArgBinding.buffer(0, y_buf.id),
    )
    assert info_dec_qa.prepass_op_index is None
    assert info_dec_qa.tactic.entry_point == "qmv4_qa8_bm1"

    rec_pre = ProgramRecorder(
        ProgramSignature(
            "pre", ProgramKind.PREFILL, batch_capacity=1, prefill_capacity=256, skips_lm_head=True
        )
    )
    info_pre_mx = lin_mx.record(
        recorder=rec_pre,
        selector=selector,
        m=256,
        input_binding=SymbolicArgBinding.buffer(0, x_buf.id),
        output_binding=SymbolicArgBinding.buffer(0, y_buf.id),
        prepass_scratch_binding=SymbolicArgBinding.buffer(0, pre_buf.id),
    )
    assert info_pre_mx.prepass_op_index is not None
    assert info_pre_mx.tactic.entry_point == "gemm_mxfp4_a16_inline_64x64"

    info_pre_qa = lin_qa.record(
        recorder=rec_pre,
        selector=selector,
        m=256,
        input_binding=SymbolicArgBinding.buffer(0, x_buf.id),
        output_binding=SymbolicArgBinding.buffer(0, y_buf.id),
    )
    assert info_pre_qa.tactic.entry_point == "gemm_bf16_int4_tgdequant_64x64"


def test_components_rmsnorm_rope_paged_gqa_embedding_and_sampling_head() -> None:
    storage = CoreStorage()
    catalog = ProgramCatalog()
    selector = KernelTacticSelector(M5_PRO_ROOFLINE_PROFILE)

    rope = PreparedRoPE.allocate(storage=storage, head_dim=128, context_limit=1024)
    cos, sin = rope.build_host_tables()
    assert cos.shape == (1024, 64) and sin.shape == (1024, 64)
    assert cos.dtype == np.float32

    embed = PreparedEmbedding.allocate(storage=storage, vocab_size=1024, hidden_size=256)
    norm = PreparedRMSNorm.allocate(storage=storage, name="norm0", hidden_size=256)
    swiglu = PreparedSwiGLU(intermediate_size=512)
    gqa = PreparedPagedGQA.allocate(
        storage=storage,
        layer_idx=0,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=64,
        page_tokens=64,
        rms_norm_eps=1e-6,
        kv_precision=KvCachePrecision.FP8_E4M3,
        rope=rope,
    )
    head = PreparedSamplingHead.allocate(
        storage=storage,
        catalog=catalog,
        vocab_size=1024,
        hidden_size=256,
        max_active=4,
        prompt_token_capacity=128,
        tied_embedding_handle=embed.weight_handle,
    )
    assert head.lm_head.weight_handle.allocation_id == embed.weight_handle.allocation_id
    assert head.completion_layout.shape == (2, 4, 24)

    # Verify separate paged_kv_write + adaptive attention dispatch
    buf = storage.allocate_retained("scratch_sim", 65_536)
    kv_plane = storage.allocate_retained("kv_plane0", 65_536)
    rec = ProgramRecorder(
        ProgramSignature("decode_b1", ProgramKind.DECODE, batch_capacity=1, token_capacity=1)
    )
    rec.bind_input(head.frame_index_alloc.id, ValueSourceKind.FRAME_INDEX)
    rec.bind_input(head.submission_seq_alloc.id, ValueSourceKind.SUBMISSION_SEQUENCE)
    norm.record(
        recorder=rec,
        num_tokens=1,
        input_binding=SymbolicArgBinding.buffer(0, buf.id),
        output_binding=SymbolicArgBinding.buffer(0, buf.id),
    )
    norm.record_fused_residual(
        recorder=rec,
        num_tokens=1,
        residual_binding=SymbolicArgBinding.buffer(0, buf.id),
        delta_binding=SymbolicArgBinding.buffer(0, buf.id),
        normed_output_binding=SymbolicArgBinding.buffer(0, buf.id),
    )
    swiglu.record(
        recorder=rec,
        num_tokens=1,
        gate_binding=SymbolicArgBinding.buffer(0, buf.id),
        up_binding=SymbolicArgBinding.buffer(0, buf.id),
        output_binding=SymbolicArgBinding.buffer(0, buf.id),
    )
    op_qk, op_kvw, op_attn = gqa.record(
        recorder=rec,
        selector=selector,
        num_tokens=1,
        is_mixed=False,
        q_binding=SymbolicArgBinding.buffer(0, buf.id),
        k_binding=SymbolicArgBinding.buffer(0, buf.id),
        v_binding=SymbolicArgBinding.buffer(0, buf.id),
        attn_out_binding=SymbolicArgBinding.buffer(0, buf.id),
        positions_alloc=buf,
        kv_write_slots_alloc=buf,
        block_table_alloc=buf,
        seq_lens_alloc=buf,
        kv_plane_allocs=(kv_plane,),
    )
    prog = rec.finalize()
    assert prog.ops[op_qk].kernel_name == "qk_rmsnorm_rope"
    assert prog.ops[op_kvw].kernel_name == "paged_kv_write"
    assert prog.ops[op_attn].kernel_name == "paged_decode"


@pytest.mark.parametrize("arm", QWEN3_DENSE_ARMS, ids=[a.name for a in QWEN3_DENSE_ARMS])
def test_qwen3_dense_builder_all_three_arms_33_programs_and_8gib_ceiling(arm) -> None:
    storage = CoreStorage(rank=0)
    catalog = ProgramCatalog()
    builder = Qwen3DenseProgramBuilder(
        config=QWEN3_4B_GEOMETRY,
        arm=arm,
        storage=storage,
        catalog=catalog,
        device=M5_PRO_ROOFLINE_PROFILE,
    )
    builder.build_all_programs()
    contract = builder.build_contract(reproduction_args=("plan", "--recipe", "qwen3_dense", "--arm", arm.name))

    # Exact 33-program catalog
    assert len(catalog) == 33
    assert len(catalog.by_kind(ProgramKind.INIT)) == 3
    assert len(catalog.by_kind(ProgramKind.RESTORE)) == 3
    assert len(catalog.by_kind(ProgramKind.SNAPSHOT)) == 3
    assert len(catalog.by_kind(ProgramKind.DECODE)) == 3
    assert len(catalog.by_kind(ProgramKind.RESUME)) == 3
    assert len(catalog.by_kind(ProgramKind.PREFILL)) == 6
    assert len(catalog.by_kind(ProgramKind.TERMINAL_PREFILL)) == 6
    assert len(catalog.by_kind(ProgramKind.MIXED)) == 6

    # <= 8 GiB serving residency ceiling across ALL 3 arms!
    summary = storage.summary()
    assert summary.active_transient_bytes == 0
    assert summary.total_serving_bytes <= STAGE0_SERVING_RESIDENCY_LIMIT_BYTES, (
        f"Arm {arm.name} exceeded 8 GiB ceiling: {summary.total_serving_bytes / (1024**3):.3f} GiB"
    )

    # 100% symbolic bindings, zero raw pointers, zero overlapping scratch, valid offsets
    arena = storage.scratch_arena_allocation
    assert arena is not None and arena.nbytes > 0
    for prog in catalog.programs:
        if prog.scratch_plan is not None:
            prog.scratch_plan.verify_non_overlapping()
            assert prog.scratch_plan.peak_bytes <= arena.nbytes
            if prog.kind in (ProgramKind.PREFILL, ProgramKind.TERMINAL_PREFILL):
                # Strip-packing must dramatically compact 36 layers of temporaries!
                assert prog.scratch_plan.compression_ratio > 20.0
        for op in prog.ops:
            for b in op.bindings:
                if b.kind is ArgBindingKind.BUFFER_OFFSET:
                    assert b.allocation_id is not None and b.allocation_id > 0
                    rec = storage.get(b.allocation_id)
                    if rec.sizing is None and rec.nbytes > 0:
                        assert 0 <= b.byte_offset < rec.nbytes
                else:
                    assert b.tensor_desc_id is not None and b.tensor_desc_id > 0

    # Arm-specific kernel tactics verified
    breakdown = catalog.kernel_dispatch_breakdown()
    if arm is ARM_MXFP4:
        assert "act_prescale_half" in breakdown
        assert "gemm_mxfp4_a16_inline_64x64" in breakdown
        assert "qmv4_mxfp4_bm1" in breakdown
        assert "paged_kv_write_fp8_e4m3" in breakdown
    elif arm is ARM_QA8:
        assert "gemm_bf16_int4_tgdequant_128x64" in breakdown
        assert "qmv4_qa8_bm1" in breakdown
        assert "paged_kv_write_fp8_e4m3" in breakdown
    elif arm is ARM_BF16:
        assert "gemm_bf16_128x64" in breakdown
        assert "paged_kv_write_bf16" in breakdown
    elif arm is ARM_W8A8_INT8:
        assert "act_quant_int8_per_row" in breakdown
        assert "gemm_w8a8_int8_128x64" in breakdown
        assert "qmv8_int8_bm1" in breakdown
        assert "paged_kv_write_fp8_e4m3" in breakdown
    elif arm is ARM_PQA8:
        assert "act_quant_int8_per_row" in breakdown
        assert "gemm_w4a8_longk_128x64" in breakdown
        assert "qmv4_pqa8_bm1" in breakdown
        assert "paged_kv_write_fp8_e4m3" in breakdown
    elif arm is ARM_MXFP8:
        assert "act_pack_mxfp8" in breakdown
        assert "gemm_mxfp8_a8_64x64" in breakdown
        assert "paged_kv_write_fp8_e4m3" in breakdown

    # Contract validates & serializes cleanly to Protobuf wire bytes
    pb = contract.to_protobuf_bytes()
    assert len(pb) > 2000


def test_qwen3_dense_builder_with_poison_guards_export_and_direct_runner(tmp_path: Path) -> None:
    artifacts = build_prepared_artifacts(arm_name="mxfp4", poison_guard_bytes=256)
    assert len(artifacts.catalog) == 33
    assert artifacts.inspection_summary["fits_stage0_ceiling"] is True

    # 9-stage packed 16 KiB .safetensors ingot export
    exporter = RuntimeCoreExporter(device=M5_PRO_ROOFLINE_PROFILE, poison_guard_bytes=256)
    res = exporter.export(
        recipe_name="qwen3_dense",
        arm_name="mxfp4",
        build_fn=lambda _loader, _dev: artifacts,
        output_path=tmp_path / "qwen3_mxfp4.safetensors",
        output_format=IngotOutputFormat.PACKED,
    )
    assert res.program_count == 33
    with DirectWeightLoader(
        res.output_path, is_ingot_core=True, require_16k_alignment=True
    ) as loader:
        assert loader.has_tensor("ingot.contract.pb")
        assert loader.has_tensor("ingot.archive.mtl4")

    # DirectRunner --direct --eager + poisoned scratch over full Qwen3-4B 33-program catalog
    runner = DirectRunner(
        contract=artifacts.contract,
        storage=artifacts.storage,
        catalog=artifacts.catalog,
        eager=True,
        poison_scratch=True,
    )
    req = DirectRequest(
        request_id="qwen3-smoke",
        prompt_tokens=tuple(range(1, 200)),
        max_new_tokens=4,
        seed=2026,
    )
    runner.admit(req)
    steps = runner.run_until_complete()
    assert len(req.emitted_tokens) == 4
    assert all(s.null_row_intact and s.inactive_lanes_intact for s in steps)


@pytest.mark.parametrize("arm_name", ("bf16", "mxfp4", "qa8"))
def test_alloys_cli_plan_all_three_arms(
    arm_name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = cli.main(["plan", "--recipe", "qwen3_dense", "--arm", arm_name])
    assert rc == 0
    text = capsys.readouterr().out
    assert "33 programs" in text
    assert "[PASS]" in text
    assert "Kernel Dispatch Breakdown" in text

    rc_json = cli.main(["plan", "--recipe", "qwen3_dense", "--arm", arm_name, "--json"])
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["program_count"] == 33
    assert payload["inspection"]["fits_stage0_ceiling"] is True
    assert payload["storage_summary"]["total_serving_bytes"] <= STAGE0_SERVING_RESIDENCY_LIMIT_BYTES


def test_prepared_linear_w8a8_int8_and_pqa8_abi_bindings() -> None:
    storage = CoreStorage()
    catalog = ProgramCatalog()
    selector = KernelTacticSelector(M5_PRO_ROOFLINE_PROFILE)
    rng = np.random.default_rng(42)

    lin_i8 = PreparedLinear.allocate(
        storage=storage,
        catalog=catalog,
        name="test.w8a8",
        in_features=2880,
        out_features=64,
        precision=WeightPrecision.W8A8_INT8,
    )
    assert lin_i8.s_elems == 2944
    packed_i8 = lin_i8.pack_weights_from_float(rng.standard_normal((64, 2880)))
    assert len(packed_i8[lin_i8.weight_handle.name]) == 64 * 2944
    assert lin_i8.scale_handle is not None
    assert len(packed_i8[lin_i8.scale_handle.name]) == 64 * 4

    lin_pqa8 = PreparedLinear.allocate(
        storage=storage,
        catalog=catalog,
        name="test.pqa8",
        in_features=2880,
        out_features=64,
        precision=WeightPrecision.PQA8,
        group_size=64,
    )
    assert lin_pqa8.s_elems == 3072
    packed_pqa8 = lin_pqa8.pack_weights_from_float(rng.standard_normal((64, 2880)))
    assert len(packed_pqa8[lin_pqa8.weight_handle.name]) == 64 * 1536
    assert lin_pqa8.scale_handle is not None and lin_pqa8.s2_handle is not None and lin_pqa8.z2_handle is not None
    assert len(packed_pqa8[lin_pqa8.scale_handle.name]) == 64 * 4
    assert len(packed_pqa8[lin_pqa8.s2_handle.name]) == 64 * 45
    assert len(packed_pqa8[lin_pqa8.z2_handle.name]) == 64 * 45

    x_buf = storage.allocate_retained("x_buf", 256 * 2880 * 2)
    y_buf = storage.allocate_retained("y_buf", 256 * 64 * 4)
    pre_buf = storage.allocate_retained("pre_buf", lin_pqa8.prepass_scratch_bytes(256, selector))

    rec_dec = ProgramRecorder(
        ProgramSignature("dec_i8", ProgramKind.DECODE, batch_capacity=1, token_capacity=1)
    )
    info_dec_i8 = lin_i8.record(
        recorder=rec_dec,
        selector=selector,
        m=1,
        input_binding=SymbolicArgBinding.buffer(0, x_buf.id),
        output_binding=SymbolicArgBinding.buffer(0, y_buf.id),
    )
    assert info_dec_i8.prepass_op_index is None
    assert info_dec_i8.tactic.entry_point == "qmv8_int8_bm1"

    info_dec_pqa8 = lin_pqa8.record(
        recorder=rec_dec,
        selector=selector,
        m=1,
        input_binding=SymbolicArgBinding.buffer(0, x_buf.id),
        output_binding=SymbolicArgBinding.buffer(0, y_buf.id),
    )
    assert info_dec_pqa8.prepass_op_index is None
    assert info_dec_pqa8.tactic.entry_point == "qmv4_pqa8_bm1"

    rec_pre = ProgramRecorder(
        ProgramSignature(
            "pre_i8", ProgramKind.PREFILL, batch_capacity=1, prefill_capacity=256, skips_lm_head=True
        )
    )
    info_pre_i8 = lin_i8.record(
        recorder=rec_pre,
        selector=selector,
        m=256,
        input_binding=SymbolicArgBinding.buffer(0, x_buf.id),
        output_binding=SymbolicArgBinding.buffer(0, y_buf.id),
        prepass_scratch_binding=SymbolicArgBinding.buffer(0, pre_buf.id),
    )
    assert info_pre_i8.prepass_op_index is not None
    assert info_pre_i8.tactic.entry_point == "gemm_w8a8_int8_64x64"

    info_pre_pqa8 = lin_pqa8.record(
        recorder=rec_pre,
        selector=selector,
        m=256,
        input_binding=SymbolicArgBinding.buffer(0, x_buf.id),
        output_binding=SymbolicArgBinding.buffer(0, y_buf.id),
        prepass_scratch_binding=SymbolicArgBinding.buffer(0, pre_buf.id),
    )
    assert info_pre_pqa8.prepass_op_index is not None
    assert info_pre_pqa8.tactic.entry_point == "gemm_w4a8_longk_64x64"


@pytest.mark.parametrize("arm_name", ("bf16", "mxfp4", "qa8", "w8a8_int8", "pqa8"))
def test_qwen3_1_7b_builder_all_five_arms_fit_8gib(arm_name: str) -> None:
    artifacts = build_prepared_artifacts(arm_name=arm_name, config=QWEN3_1_7B_GEOMETRY)
    assert len(artifacts.catalog) == 33
    assert artifacts.contract.model_id == "Qwen/Qwen3-1.7B"
    assert artifacts.inspection_summary["fits_stage0_ceiling"] is True
    assert artifacts.inspection_summary["total_serving_bytes"] <= STAGE0_SERVING_RESIDENCY_LIMIT_BYTES
