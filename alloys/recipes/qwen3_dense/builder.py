"""Complete Stage 0 ``Qwen3DenseProgramBuilder`` emitting the validated 33-program catalog.

Constructs for any ``Qwen3DenseConfig`` and ``QuantArmSpec`` (``bf16``, ``mxfp4``, ``qa8``):
- All 16 KiB-aligned ``PersistentWeights`` (respecting exact BF16 exemptions on K/V
  projections, norms, embeddings & tied ``lm_head``).
- Runtime-sized ``STATE_ROWS`` (``ContinuationPool``) and ``KV_PAGES`` (unified
  ``PageId`` planes) dynamic allocations inside ``CoreStorage``.
- All 33 static Metal 4 ``Program``s specified in ``PLAN.md §7.4``:
  - ``Init``, ``Restore``, ``Snapshot``, ``Decode``, ``Resume`` at ``B in {1, 2, 4}``
  - ``Prefill`` (encoder-only) & ``TerminalPrefill`` at ``B = 1``,
    ``tokens in {128, 256, 512, 1024, 1536, 2048}``
  - ``Mixed`` at ``B in {2, 4}``, ``W = 1``, ``prefill_tokens in {128, 256, 512}``
- Exact 1D strip-packing over every layer's logical scratch lifetimes, patching
  every op's symbolic ``ScratchArena`` binding to its exact 256 B-aligned offset
  and verifying zero overlap, zero raw pointers, and ``<= 8 GiB`` serving residency.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import struct
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from alloys.components import (
    PreparedEmbedding,
    PreparedLinear,
    PreparedPagedGQA,
    PreparedRMSNorm,
    PreparedRoPE,
    PreparedSamplingHead,
    PreparedSwiGLU,
)
from alloys.recipes._types import (
    INGOT_PAGE_ALIGN_BYTES,
    KvCachePrecision,
    ProgramKind as RecipeProgramKind,
    ProgramSpec,
    QuantArmSpec,
    align_up,
)
from alloys.recipes.qwen3_dense.spec import (
    QWEN3_1_7B_GEOMETRY,
    QWEN3_4B_DEFAULT_SAMPLING,
    QWEN3_4B_GEOMETRY,
    QWEN3_DENSE_RECIPE,
    STAGE0_COMPLETION_TOKEN_CAPACITY_T,
    STAGE0_DEFAULT_SNAPSHOT_ROWS,
    STAGE0_MAX_ACTIVE,
    STAGE0_PREFILL_CHUNK_SIZE,
    STAGE0_SERVING_RESIDENCY_LIMIT_BYTES,
    Qwen3DenseConfig,
    build_qwen3_cache_geometry,
    build_qwen3_continuation_layout,
    build_qwen3_program_catalog,
    default_kv_tokens_for_arm,
    resolve_kv_cache_precision,
)
from alloys.recipes.qwen3_dense.validation import validate_qwen3_config
from smelt.components.capacity import ProgramKind, VisionCapacity
from smelt.components.sampling import DefaultSamplingParameters, ParameterBounds
from smelt.components.state import ContinuationPoolLayout, StateRegion
from smelt.preparation.contract import (
    CacheGeometryContract,
    FrontendContract,
    PagePlaneContract,
    ReasoningParserContract,
    ReasoningParserKind,
    RebuildManifest,
    ServingContractSpec,
    ToolParserContract,
    ToolParserKind,
    VocabContract,
)
from smelt.preparation.core_storage import (
    STATE_ALIGN_BYTES,
    AllocationRecord,
    CoreStorage,
    DynamicCapacityGroup,
    Sizing,
)
from smelt.preparation.programs import (
    ArgBindingKind,
    BarrierKind,
    InputIndexingKind,
    OpRecord,
    ProgramCatalog,
    ProgramRecorder,
    ProgramSignature,
    RecordedProgram,
    StateAccessKind,
    SymbolicArgBinding,
    ValueSourceKind,
)
from smelt.preparation.runtime_core import PreparedBuildArtifacts
from smelt.preparation.scratch import ScratchArenaPlanner, ScratchPlan
from smelt.preparation.tuning import (
    M5_PRO_ROOFLINE_PROFILE,
    DeviceProfile,
    KernelTacticSelector,
)


@dataclass(frozen=True, slots=True)
class PreparedQwen3Layer:
    """All symbolic Metal 4 operators for one ``Qwen3-4B`` transformer block."""

    layer_idx: int
    input_layernorm: PreparedRMSNorm
    q_proj: PreparedLinear
    k_proj: PreparedLinear
    v_proj: PreparedLinear
    o_proj: PreparedLinear
    attention: PreparedPagedGQA
    post_attention_layernorm: PreparedRMSNorm
    gate_proj: PreparedLinear
    up_proj: PreparedLinear
    swiglu: PreparedSwiGLU
    down_proj: PreparedLinear


_TAG_SHIFT: int = 32
_TAG_DELTA_MASK: int = (1 << _TAG_SHIFT) - 1


class _SymbolicScratchScope:
    """Tracks logical temporary tensors during one program build, then 1D strip-packs them."""

    def __init__(self, program_name: str, scratch_alloc_id: int) -> None:
        self.program_name = program_name
        self.scratch_alloc_id = scratch_alloc_id
        self._sizes: dict[str, int] = {}
        self._first_op: dict[str, int] = {}
        self._last_op: dict[str, int] = {}
        self._placeholder_offset: dict[str, int] = {}
        self._offset_to_name: dict[int, str] = {}
        self._next_tag: int = 1

    def reserve(self, name: str, nbytes: int) -> SymbolicArgBinding:
        if name in self._sizes:
            raise ValueError(f"Duplicate logical scratch buffer {name!r} in {self.program_name!r}")
        if nbytes <= 0 or nbytes > _TAG_DELTA_MASK:
            raise ValueError(f"Scratch buffer {name!r} invalid nbytes={nbytes}")
        # Encode an unambiguous synthetic tag in the upper bits so sub-offsets
        # (e.g. prepass row_scale = base + half_bytes) decode in O(1) without collision.
        tag_offset = self._next_tag << _TAG_SHIFT
        self._next_tag += 1
        self._sizes[name] = nbytes
        self._placeholder_offset[name] = tag_offset
        self._offset_to_name[tag_offset] = name
        return SymbolicArgBinding.buffer(0, self.scratch_alloc_id, tag_offset, label=name)

    def touch(self, name: str, op_index: int) -> None:
        if name not in self._sizes:
            raise KeyError(f"Unknown logical scratch buffer {name!r}")
        if name not in self._first_op or op_index < self._first_op[name]:
            self._first_op[name] = op_index
        if name not in self._last_op or op_index > self._last_op[name]:
            self._last_op[name] = op_index

    def strip_pack_and_patch(
        self,
        recorder: ProgramRecorder,
        *,
        poison_guard_bytes: int = 0,
    ) -> RecordedProgram:
        """Compute exact 1D strip-packed offsets and rewrite all scratch bindings."""
        planner = ScratchArenaPlanner(program_name=self.program_name)
        for name, nbytes in self._sizes.items():
            if name not in self._first_op:
                continue
            first = self._first_op[name]
            last = self._last_op[name]
            planner.add(name, nbytes, first, last, alignment=STATE_ALIGN_BYTES)
            recorder.register_scratch_interval(name, nbytes, first, last, alignment=STATE_ALIGN_BYTES)

        plan: ScratchPlan = planner.plan(
            allocation_id=self.scratch_alloc_id,
            poison_guard_bytes=poison_guard_bytes,
            align_peak_to=STATE_ALIGN_BYTES,
        )
        tag_to_real: dict[int, int] = {}
        for b in plan.bindings:
            tag_to_real[self._placeholder_offset[b.name]] = b.byte_offset

        # Rewrite every op's ScratchArena bindings to resolved strip-packed byte offsets.
        raw_prog = recorder.finalize(scratch_plan=plan)
        patched_ops: list[OpRecord] = []
        for op in raw_prog.ops:
            new_bindings: list[SymbolicArgBinding] = []
            for binding in op.bindings:
                if (
                    binding.kind is ArgBindingKind.BUFFER_OFFSET
                    and binding.allocation_id == self.scratch_alloc_id
                ):
                    base_tag = binding.byte_offset & ~_TAG_DELTA_MASK
                    delta = binding.byte_offset & _TAG_DELTA_MASK
                    if base_tag not in tag_to_real:
                        raise ValueError(
                            f"Unresolved scratch binding tag in {self.program_name!r}: "
                            f"{binding.label!r} (offset={binding.byte_offset})"
                        )
                    buf_name = self._offset_to_name[base_tag]
                    if delta >= align_up(self._sizes[buf_name], STATE_ALIGN_BYTES):
                        raise ValueError(
                            f"Scratch sub-offset {delta} exceeds buffer {buf_name!r} size {self._sizes[buf_name]}"
                        )
                    real_offset = tag_to_real[base_tag] + delta
                    if real_offset >= plan.peak_bytes:
                        raise ValueError(
                            f"Resolved scratch offset {real_offset} >= peak_bytes {plan.peak_bytes}"
                        )
                    new_bindings.append(
                        SymbolicArgBinding.buffer(
                            binding.slot,
                            self.scratch_alloc_id,
                            real_offset,
                            label=binding.label,
                        )
                    )
                else:
                    new_bindings.append(binding)
            patched_ops.append(replace(op, bindings=tuple(new_bindings)))

        return RecordedProgram(
            signature=raw_prog.signature,
            ops=tuple(patched_ops),
            inputs=raw_prog.inputs,
            state_accesses=raw_prog.state_accesses,
            embedding_tables=raw_prog.embedding_tables,
            scratch_requests=raw_prog.scratch_requests,
            scratch_plan=plan,
        )


def _program_name_for_spec(spec: ProgramSpec) -> str:
    if spec.kind in (
        RecipeProgramKind.INIT,
        RecipeProgramKind.RESTORE,
        RecipeProgramKind.SNAPSHOT,
        RecipeProgramKind.DECODE,
        RecipeProgramKind.RESUME,
    ):
        return f"{spec.kind.value}_b{spec.batch_size}"
    if spec.kind in (RecipeProgramKind.PREFILL, RecipeProgramKind.TERMINAL_PREFILL):
        return f"{spec.kind.value}_{spec.prefill_tokens}"
    if spec.kind is RecipeProgramKind.MIXED:
        return f"mixed_b{spec.batch_size}_p{spec.prefill_tokens}"
    return f"{spec.kind.value}_b{spec.batch_size}_p{spec.prefill_tokens}"


class Qwen3DenseProgramBuilder:
    """Builds the complete 33-program symbolic Metal 4 catalog for Stage 0 ``qwen3_dense``."""

    def __init__(
        self,
        config: Qwen3DenseConfig,
        arm: QuantArmSpec,
        storage: CoreStorage,
        catalog: ProgramCatalog,
        *,
        device: DeviceProfile = M5_PRO_ROOFLINE_PROFILE,
        max_active: int = STAGE0_MAX_ACTIVE,
        snapshot_rows: int = STAGE0_DEFAULT_SNAPSHOT_ROWS,
        kv_tokens: int | None = None,
        kv_precision: KvCachePrecision | str = "auto",
        poison_guard_bytes: int = 0,
    ) -> None:
        self.config = config
        self.arm = arm
        self.storage = storage
        self.catalog = catalog
        self.device = device
        self.selector = KernelTacticSelector(profile=device)
        self.max_active = max_active
        self.snapshot_rows = snapshot_rows
        self.kv_precision = resolve_kv_cache_precision(arm, kv_precision)
        self.kv_tokens = (
            default_kv_tokens_for_arm(arm, kv_precision=self.kv_precision)
            if kv_tokens is None
            else kv_tokens
        )
        self.poison_guard_bytes = poison_guard_bytes

        # 1. Dynamic Cache Groups: ContinuationPool (STATE_ROWS) & Unified PageId Planes (KV_PAGES)
        self.cont_spec = build_qwen3_continuation_layout(
            config, max_active=max_active, snapshot_rows=snapshot_rows
        )
        self.cache_geom_spec = build_qwen3_cache_geometry(self.kv_precision, config)

        self.continuation_pool_alloc = storage.allocate_dynamic(
            name="state.continuation_pool",
            sizing=Sizing(
                group=DynamicCapacityGroup.STATE_ROWS,
                unit_bytes=self.cont_spec.row_bytes,
                maximum=self.cont_spec.total_rows,
            ),
            planned_units=self.cont_spec.total_rows,
            alignment=INGOT_PAGE_ALIGN_BYTES,
            dtype="u8",
        )

        planned_kv_pages = self.cache_geom_spec.pages_for_tokens(
            self.kv_tokens, align_contiguous_runs=True
        )
        self.kv_plane_allocs: tuple[AllocationRecord, ...] = tuple(
            storage.allocate_dynamic(
                name=f"kv_plane.{plane.name}",
                sizing=Sizing(
                    group=DynamicCapacityGroup.KV_PAGES,
                    unit_bytes=plane.total_bytes_per_page,
                    maximum=self.cache_geom_spec.pages_for_tokens(
                        config.context_limit, align_contiguous_runs=True
                    ),
                ),
                planned_units=planned_kv_pages,
                alignment=INGOT_PAGE_ALIGN_BYTES,
                dtype=plane.dtype,
            )
            for plane in self.cache_geom_spec.planes
        )

        # 2. ScratchArena placeholder (updated to exact strip-packed peak after building all 33 programs)
        self.scratch_arena_alloc = storage.allocate_scratch_arena(
            name="scratch_arena",
            nbytes=0,
            alignment=STATE_ALIGN_BYTES,
        )

        # 3. Shared RetainedStorage step-input / metadata buffers (256 B aligned)
        lane_cap = 1 << (max_active - 1).bit_length()
        max_pages_per_seq = config.context_limit // config.page_tokens
        self.token_ids_alloc = storage.allocate_retained(
            name="abi.input_token_ids",
            nbytes=align_up(STAGE0_PREFILL_CHUNK_SIZE * 4, STATE_ALIGN_BYTES),
            dtype="i32",
        )
        self.positions_alloc = storage.allocate_retained(
            name="abi.input_positions",
            nbytes=align_up(STAGE0_PREFILL_CHUNK_SIZE * 4, STATE_ALIGN_BYTES),
            dtype="i32",
        )
        self.kv_write_slots_alloc = storage.allocate_retained(
            name="abi.kv_write_slots",
            nbytes=align_up(STAGE0_PREFILL_CHUNK_SIZE * 4, STATE_ALIGN_BYTES),
            dtype="i32",
        )
        self.block_table_alloc = storage.allocate_retained(
            name="abi.page_block_table",
            nbytes=align_up(lane_cap * max_pages_per_seq * 4, STATE_ALIGN_BYTES),
            dtype="i32",
        )
        self.seq_lens_alloc = storage.allocate_retained(
            name="abi.seq_lens",
            nbytes=align_up(lane_cap * 4, STATE_ALIGN_BYTES),
            dtype="i32",
        )
        self.request_slots_alloc = storage.allocate_retained(
            name="abi.request_slots",
            nbytes=align_up(lane_cap * 4, STATE_ALIGN_BYTES),
            dtype="i32",
        )
        self.live_state_rows_alloc = storage.allocate_retained(
            name="abi.live_state_rows",
            nbytes=align_up(lane_cap * 4, STATE_ALIGN_BYTES),
            dtype="i32",
        )
        self.src_state_rows_alloc = storage.allocate_retained(
            name="abi.src_state_rows",
            nbytes=align_up(lane_cap * 4, STATE_ALIGN_BYTES),
            dtype="i32",
        )
        self.dst_state_rows_alloc = storage.allocate_retained(
            name="abi.dst_state_rows",
            nbytes=align_up(lane_cap * 4, STATE_ALIGN_BYTES),
            dtype="i32",
        )
        self.prefill_row_alloc = storage.allocate_retained(
            name="abi.prefill_row",
            nbytes=STATE_ALIGN_BYTES,
            dtype="i32",
        )

        # 4. Persistent Weights & Reusable Operator Components
        self.embedding = PreparedEmbedding.allocate(
            storage=storage,
            vocab_size=config.vocab_size,
            hidden_size=config.hidden_size,
            precision=arm.embedding_precision,
        )
        self.rope = PreparedRoPE.allocate(
            storage=storage,
            head_dim=config.head_dim,
            context_limit=config.context_limit,
            rope_theta=config.rope_theta,
        )

        layers: list[PreparedQwen3Layer] = []
        for idx in range(config.num_hidden_layers):
            prefix = f"model.layers.{idx}"
            layers.append(
                PreparedQwen3Layer(
                    layer_idx=idx,
                    input_layernorm=PreparedRMSNorm.allocate(
                        storage=storage,
                        name=f"{prefix}.input_layernorm",
                        hidden_size=config.hidden_size,
                        eps=config.rms_norm_eps,
                    ),
                    q_proj=PreparedLinear.allocate(
                        storage=storage,
                        catalog=catalog,
                        name=f"{prefix}.self_attn.q_proj",
                        in_features=config.hidden_size,
                        out_features=config.q_proj_out_features,
                        precision=arm.linear_precision,
                        group_size=arm.weight_group_size,
                    ),
                    k_proj=PreparedLinear.allocate(
                        storage=storage,
                        catalog=catalog,
                        name=f"{prefix}.self_attn.k_proj",
                        in_features=config.hidden_size,
                        out_features=config.kv_proj_out_features,
                        precision=arm.kv_proj_precision,
                    ),
                    v_proj=PreparedLinear.allocate(
                        storage=storage,
                        catalog=catalog,
                        name=f"{prefix}.self_attn.v_proj",
                        in_features=config.hidden_size,
                        out_features=config.kv_proj_out_features,
                        precision=arm.kv_proj_precision,
                    ),
                    o_proj=PreparedLinear.allocate(
                        storage=storage,
                        catalog=catalog,
                        name=f"{prefix}.self_attn.o_proj",
                        in_features=config.q_proj_out_features,
                        out_features=config.hidden_size,
                        precision=arm.linear_precision,
                        group_size=arm.weight_group_size,
                    ),
                    attention=PreparedPagedGQA.allocate(
                        storage=storage,
                        layer_idx=idx,
                        num_q_heads=config.num_attention_heads,
                        num_kv_heads=config.num_key_value_heads,
                        head_dim=config.head_dim,
                        page_tokens=config.page_tokens,
                        rms_norm_eps=config.rms_norm_eps,
                        kv_precision=self.kv_precision,
                        rope=self.rope,
                    ),
                    post_attention_layernorm=PreparedRMSNorm.allocate(
                        storage=storage,
                        name=f"{prefix}.post_attention_layernorm",
                        hidden_size=config.hidden_size,
                        eps=config.rms_norm_eps,
                    ),
                    gate_proj=PreparedLinear.allocate(
                        storage=storage,
                        catalog=catalog,
                        name=f"{prefix}.mlp.gate_proj",
                        in_features=config.hidden_size,
                        out_features=config.intermediate_size,
                        precision=arm.linear_precision,
                        group_size=arm.weight_group_size,
                    ),
                    up_proj=PreparedLinear.allocate(
                        storage=storage,
                        catalog=catalog,
                        name=f"{prefix}.mlp.up_proj",
                        in_features=config.hidden_size,
                        out_features=config.intermediate_size,
                        precision=arm.linear_precision,
                        group_size=arm.weight_group_size,
                    ),
                    swiglu=PreparedSwiGLU(intermediate_size=config.intermediate_size),
                    down_proj=PreparedLinear.allocate(
                        storage=storage,
                        catalog=catalog,
                        name=f"{prefix}.mlp.down_proj",
                        in_features=config.intermediate_size,
                        out_features=config.hidden_size,
                        precision=arm.linear_precision,
                        group_size=arm.weight_group_size,
                    ),
                )
            )
        self.layers: tuple[PreparedQwen3Layer, ...] = tuple(layers)
        self.final_norm = PreparedRMSNorm.allocate(
            storage=storage,
            name="model.norm",
            hidden_size=config.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.sampling_head = PreparedSamplingHead.allocate(
            storage=storage,
            catalog=catalog,
            vocab_size=config.vocab_size,
            hidden_size=config.hidden_size,
            max_active=max_active,
            prompt_token_capacity=STAGE0_PREFILL_CHUNK_SIZE,
            completion_token_capacity=STAGE0_COMPLETION_TOKEN_CAPACITY_T,
            lm_head_precision=arm.lm_head_precision,
            tied_embedding_handle=(
                self.embedding.weight_handle if config.tie_word_embeddings else None
            ),
        )

    def _bind_common_abi_inputs(self, recorder: ProgramRecorder, *, is_mixed: bool = False) -> None:
        recorder.bind_input(
            self.sampling_head.frame_index_alloc.id,
            ValueSourceKind.FRAME_INDEX,
            indexing=InputIndexingKind.SCALAR,
        )
        recorder.bind_input(
            self.sampling_head.submission_seq_alloc.id,
            ValueSourceKind.SUBMISSION_SEQUENCE,
            indexing=InputIndexingKind.SCALAR,
        )
        recorder.bind_input(
            self.request_slots_alloc.id,
            ValueSourceKind.REQUEST_SLOT,
            indexing=InputIndexingKind.SUBMISSION_ROW,
        )
        recorder.bind_input(
            self.live_state_rows_alloc.id,
            ValueSourceKind.LIVE_STATE_ROWS,
            indexing=InputIndexingKind.SUBMISSION_ROW,
        )
        if is_mixed:
            recorder.bind_input(
                self.prefill_row_alloc.id,
                ValueSourceKind.PREFILL_ROW,
                indexing=InputIndexingKind.SCALAR,
            )

    def _record_state_transfer_program(self, spec: ProgramSpec) -> RecordedProgram:
        kind = ProgramKind(spec.kind.value)
        sig = ProgramSignature(
            name=_program_name_for_spec(spec),
            kind=kind,
            batch_capacity=spec.batch_size,
            token_capacity=0,
            prefill_capacity=0,
            state_rows_per_request=1,
            allows_dual_frame_pipeline=False,
        )
        rec = ProgramRecorder(sig)
        self._bind_common_abi_inputs(rec)
        row_bytes = self.cont_spec.row_bytes

        if kind is ProgramKind.INIT:
            op_code = 0
            access = StateAccessKind.WRITE
            entry = "state_copy_init_rows"
            # Initialize per-slot penalty histogram on admission as well.
            hist_params = struct.pack(
                "<4I", spec.batch_size, self.config.vocab_size, self.sampling_head.lane_capacity, 0
            )
            rec.dispatch(
                kernel_name="penalty_hist_init",
                entry_point="penalty_hist_init_zeros",
                grid=(spec.batch_size, (self.config.vocab_size + 255) // 256, 1),
                tg=(256, 1, 1),
                bindings=(
                    SymbolicArgBinding.buffer(0, self.sampling_head.penalty_hist_alloc.id, 0, label="penalty_hist"),
                    SymbolicArgBinding.buffer(1, self.request_slots_alloc.id, 0, label="request_slots"),
                ),
                barrier_before=BarrierKind.NONE,
                params_bytes=hist_params,
                label="init.penalty_hist",
            )
        elif kind is ProgramKind.SNAPSHOT:
            op_code = 1
            access = StateAccessKind.READ_WRITE
            entry = "state_copy_snapshot_rows"
            rec.bind_input(
                self.dst_state_rows_alloc.id,
                ValueSourceKind.SNAPSHOT_STATE_ROW,
                indexing=InputIndexingKind.SUBMISSION_ROW,
            )
        else:  # RESTORE
            op_code = 2
            access = StateAccessKind.READ_WRITE
            entry = "state_copy_restore_rows"
            rec.bind_input(
                self.src_state_rows_alloc.id,
                ValueSourceKind.PREFIX_STATE_ROW,
                indexing=InputIndexingKind.SUBMISSION_ROW,
            )

        params = struct.pack("<4I", spec.batch_size, row_bytes, op_code, 0)
        rec.dispatch(
            kernel_name="state_copy",
            entry_point=entry,
            grid=(spec.batch_size, (row_bytes + 255) // 256, 1),
            tg=(256, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, self.continuation_pool_alloc.id, 0, label="continuation_pool"),
                SymbolicArgBinding.buffer(1, self.src_state_rows_alloc.id, 0, label="src_rows"),
                SymbolicArgBinding.buffer(2, self.dst_state_rows_alloc.id, 0, label="dst_rows"),
                SymbolicArgBinding.buffer(3, self.live_state_rows_alloc.id, 0, label="live_rows"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH if kind is ProgramKind.INIT else BarrierKind.NONE,
            params_bytes=params,
            label=f"{sig.name}.state_copy",
        )
        rec.record_state_access(
            allocation_id=self.continuation_pool_alloc.id,
            offset_bytes=0,
            stride_bytes=row_bytes,
            nbytes=row_bytes,
            access=access,
        )
        return rec.finalize()

    def _record_resume_program(self, spec: ProgramSpec) -> RecordedProgram:
        """Sample directly from checkpoint's saved ``final_hidden`` vector on exact prompt hit."""
        b = spec.batch_size
        sig = ProgramSignature(
            name=_program_name_for_spec(spec),
            kind=ProgramKind.RESUME,
            batch_capacity=b,
            token_capacity=b,
            prefill_capacity=0,
            state_rows_per_request=1,
            allows_dual_frame_pipeline=False,
        )
        rec = ProgramRecorder(sig)
        self._bind_common_abi_inputs(rec)
        scratch = _SymbolicScratchScope(sig.name, self.scratch_arena_alloc.id)

        hidden_bytes = b * self.config.hidden_size * 2
        logits_bytes = b * self.config.vocab_size * 4
        sampled_bytes = align_up(b * 4, STATE_ALIGN_BYTES)

        hidden_b = scratch.reserve("resume.hidden", hidden_bytes)
        logits_b = scratch.reserve("resume.logits", logits_bytes)
        sampled_b = scratch.reserve("resume.sampled_tokens", sampled_bytes)

        final_hidden_region = self.cont_spec.region_by_name("final_hidden")
        gather_params = struct.pack(
            "<4I",
            b,
            self.config.hidden_size,
            self.cont_spec.row_bytes,
            final_hidden_region.offset_bytes,
        )
        op_load = rec.dispatch(
            kernel_name="gather_rows",
            entry_point="gather_continuation_hidden_bf16",
            grid=(b, (self.config.hidden_size + 255) // 256, 1),
            tg=(256, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, self.continuation_pool_alloc.id, 0, label="continuation_pool"),
                SymbolicArgBinding.buffer(1, self.live_state_rows_alloc.id, 0, label="live_state_rows"),
                SymbolicArgBinding.buffer(2, hidden_b.allocation_id or 0, hidden_b.byte_offset, label="hidden_out"),
            ),
            barrier_before=BarrierKind.NONE,
            params_bytes=gather_params,
            label="resume.load_saved_hidden",
        )
        scratch.touch("resume.hidden", op_load)

        op_lm, op_lp, op_sample, op_hist, op_fin = self.sampling_head.record_sample_and_finalize(
            recorder=rec,
            selector=self.selector,
            batch_size=b,
            hidden_binding=hidden_b,
            logits_scratch_binding=logits_b,
            sampled_tokens_scratch_binding=sampled_b,
            continuation_pool_alloc=self.continuation_pool_alloc,
            state_rows_alloc=self.live_state_rows_alloc,
            request_slots_alloc=self.request_slots_alloc,
            row_stride_bytes=self.cont_spec.row_bytes,
            barrier_before=BarrierKind.DEVICE_FLUSH,
        )
        scratch.touch("resume.hidden", op_lm)
        scratch.touch("resume.logits", op_lm)
        scratch.touch("resume.logits", op_lp)
        scratch.touch("resume.logits", op_sample)
        scratch.touch("resume.sampled_tokens", op_sample)
        scratch.touch("resume.sampled_tokens", op_hist)
        scratch.touch("resume.sampled_tokens", op_fin)

        rec.record_state_access(
            allocation_id=self.continuation_pool_alloc.id,
            offset_bytes=final_hidden_region.offset_bytes,
            stride_bytes=self.cont_spec.row_bytes,
            nbytes=final_hidden_region.size_bytes,
            access=StateAccessKind.READ,
        )
        return scratch.strip_pack_and_patch(rec, poison_guard_bytes=self.poison_guard_bytes)

    def _record_transformer_program(self, spec: ProgramSpec) -> RecordedProgram:
        """Record a full 36-layer ``Prefill``, ``TerminalPrefill``, ``Decode``, or ``Mixed`` program."""
        kind = ProgramKind(spec.kind.value)
        is_mixed = kind is ProgramKind.MIXED
        if kind in (ProgramKind.PREFILL, ProgramKind.TERMINAL_PREFILL):
            total_tokens = spec.prefill_tokens
            sample_rows = 0 if spec.skips_lm_head else 1
        elif kind is ProgramKind.DECODE:
            total_tokens = spec.batch_size
            sample_rows = spec.batch_size
        elif kind is ProgramKind.MIXED:
            # 1 prefill stream (prefill_tokens) + (B - 1) decode streams (1 token each).
            total_tokens = spec.prefill_tokens + (spec.batch_size - 1) * spec.decode_width
            sample_rows = spec.batch_size
        else:
            raise ValueError(f"Unexpected transformer program kind: {kind}")

        sig = ProgramSignature(
            name=_program_name_for_spec(spec),
            kind=kind,
            batch_capacity=spec.batch_size,
            token_capacity=total_tokens,
            prefill_capacity=spec.prefill_tokens,
            packed_token_capacity=total_tokens,
            state_rows_per_request=1,
            skips_lm_head=spec.skips_lm_head,
            allows_dual_frame_pipeline=spec.allows_dual_frame_pipeline,
            binds_prefill_row=spec.binds_prefill_row,
        )
        rec = ProgramRecorder(sig)
        self._bind_common_abi_inputs(rec, is_mixed=is_mixed)
        rec.bind_input(
            self.token_ids_alloc.id,
            ValueSourceKind.PROMPT_TOKEN if spec.prefill_tokens > 0 else ValueSourceKind.PENDING_TOKEN,
            indexing=InputIndexingKind.PACKED_TOKEN,
        )
        rec.bind_input(
            self.positions_alloc.id,
            ValueSourceKind.PROMPT_POSITION,
            indexing=InputIndexingKind.PACKED_TOKEN,
        )
        rec.bind_input(
            self.block_table_alloc.id,
            ValueSourceKind.PAGE_TABLE,
            indexing=InputIndexingKind.REQUEST_ROW,
        )
        rec.bind_input(
            self.seq_lens_alloc.id,
            ValueSourceKind.CONSUMED_TOKENS,
            indexing=InputIndexingKind.SUBMISSION_ROW,
        )

        scratch = _SymbolicScratchScope(sig.name, self.scratch_arena_alloc.id)
        cfg = self.config
        m = total_tokens
        hidden_bytes = m * cfg.hidden_size * 2
        q_bytes = m * cfg.q_proj_out_features * 2
        kv_bytes = m * cfg.kv_proj_out_features * 2
        mlp_bytes = m * cfg.intermediate_size * 2

        # Persistent residual stream across all 36 layers.
        residual_b = scratch.reserve("residual", hidden_bytes)
        op_embed = self.embedding.record(
            recorder=rec,
            num_tokens=m,
            token_ids_alloc=self.token_ids_alloc,
            output_binding=residual_b,
            barrier_before=BarrierKind.NONE,
            label="embed_tokens",
        )
        scratch.touch("residual", op_embed)

        for layer in self.layers:
            lp = f"L{layer.layer_idx}"
            # --- Attention sub-block ---
            normed_name = f"{lp}.attn_normed"
            normed_b = scratch.reserve(normed_name, hidden_bytes)
            op_in_norm = layer.input_layernorm.record(
                recorder=rec,
                num_tokens=m,
                input_binding=residual_b,
                output_binding=normed_b,
                barrier_before=BarrierKind.DEVICE_FLUSH,
                label=f"{lp}.input_layernorm",
            )
            scratch.touch("residual", op_in_norm)
            scratch.touch(normed_name, op_in_norm)

            q_name, k_name, v_name = f"{lp}.Q", f"{lp}.K", f"{lp}.V"
            q_b = scratch.reserve(q_name, q_bytes)
            k_b = scratch.reserve(k_name, kv_bytes)
            v_b = scratch.reserve(v_name, kv_bytes)

            q_pre_bytes = layer.q_proj.prepass_scratch_bytes(m, self.selector)
            q_pre_name = f"{lp}.q_prescale"
            q_pre_b = scratch.reserve(q_pre_name, q_pre_bytes) if q_pre_bytes > 0 else None

            q_info = layer.q_proj.record(
                recorder=rec,
                selector=self.selector,
                m=m,
                input_binding=normed_b,
                output_binding=q_b,
                prepass_scratch_binding=q_pre_b,
                barrier_before=BarrierKind.DEVICE_FLUSH,
                label_prefix=f"{lp}.",
            )
            if q_info.prepass_op_index is not None:
                scratch.touch(normed_name, q_info.prepass_op_index)
                scratch.touch(q_pre_name, q_info.prepass_op_index)
                scratch.touch(q_pre_name, q_info.matmul_op_index)
            else:
                scratch.touch(normed_name, q_info.matmul_op_index)
            scratch.touch(q_name, q_info.matmul_op_index)

            k_info = layer.k_proj.record(
                recorder=rec,
                selector=self.selector,
                m=m,
                input_binding=normed_b,
                output_binding=k_b,
                barrier_before=BarrierKind.NONE,
                label_prefix=f"{lp}.",
            )
            scratch.touch(normed_name, k_info.matmul_op_index)
            scratch.touch(k_name, k_info.matmul_op_index)

            v_info = layer.v_proj.record(
                recorder=rec,
                selector=self.selector,
                m=m,
                input_binding=normed_b,
                output_binding=v_b,
                barrier_before=BarrierKind.NONE,
                label_prefix=f"{lp}.",
            )
            scratch.touch(normed_name, v_info.matmul_op_index)
            scratch.touch(v_name, v_info.matmul_op_index)

            attn_out_name = f"{lp}.attn_out"
            attn_out_b = scratch.reserve(attn_out_name, q_bytes)
            op_qk, op_kvw, op_attn = layer.attention.record(
                recorder=rec,
                selector=self.selector,
                num_tokens=m,
                is_mixed=is_mixed,
                q_binding=q_b,
                k_binding=k_b,
                v_binding=v_b,
                attn_out_binding=attn_out_b,
                positions_alloc=self.positions_alloc,
                kv_write_slots_alloc=self.kv_write_slots_alloc,
                block_table_alloc=self.block_table_alloc,
                seq_lens_alloc=self.seq_lens_alloc,
                kv_plane_allocs=self.kv_plane_allocs,
                barrier_before=BarrierKind.DEVICE_FLUSH,
            )
            scratch.touch(q_name, op_qk)
            scratch.touch(k_name, op_qk)
            scratch.touch(k_name, op_kvw)
            scratch.touch(v_name, op_kvw)
            scratch.touch(q_name, op_attn)
            scratch.touch(attn_out_name, op_attn)

            o_out_name = f"{lp}.o_out"
            o_out_b = scratch.reserve(o_out_name, hidden_bytes)
            o_pre_bytes = layer.o_proj.prepass_scratch_bytes(m, self.selector)
            o_pre_name = f"{lp}.o_prescale"
            o_pre_b = scratch.reserve(o_pre_name, o_pre_bytes) if o_pre_bytes > 0 else None

            o_info = layer.o_proj.record(
                recorder=rec,
                selector=self.selector,
                m=m,
                input_binding=attn_out_b,
                output_binding=o_out_b,
                prepass_scratch_binding=o_pre_b,
                barrier_before=BarrierKind.DEVICE_FLUSH,
                label_prefix=f"{lp}.",
            )
            if o_info.prepass_op_index is not None:
                scratch.touch(attn_out_name, o_info.prepass_op_index)
                scratch.touch(o_pre_name, o_info.prepass_op_index)
                scratch.touch(o_pre_name, o_info.matmul_op_index)
            else:
                scratch.touch(attn_out_name, o_info.matmul_op_index)
            scratch.touch(o_out_name, o_info.matmul_op_index)

            # --- Fused Residual Add + Post-Attention RMSNorm ---
            mlp_norm_name = f"{lp}.mlp_normed"
            mlp_norm_b = scratch.reserve(mlp_norm_name, hidden_bytes)
            op_post_norm = layer.post_attention_layernorm.record_fused_residual(
                recorder=rec,
                num_tokens=m,
                residual_binding=residual_b,
                delta_binding=o_out_b,
                normed_output_binding=mlp_norm_b,
                barrier_before=BarrierKind.DEVICE_FLUSH,
                label=f"{lp}.post_attn_residual_rmsnorm",
            )
            scratch.touch("residual", op_post_norm)
            scratch.touch(o_out_name, op_post_norm)
            scratch.touch(mlp_norm_name, op_post_norm)

            # --- SwiGLU MLP sub-block ---
            gate_name, up_name = f"{lp}.gate", f"{lp}.up"
            gate_b = scratch.reserve(gate_name, mlp_bytes)
            up_b = scratch.reserve(up_name, mlp_bytes)

            gate_pre_bytes = layer.gate_proj.prepass_scratch_bytes(m, self.selector)
            gate_pre_name = f"{lp}.gate_prescale"
            gate_pre_b = scratch.reserve(gate_pre_name, gate_pre_bytes) if gate_pre_bytes > 0 else None

            gate_info = layer.gate_proj.record(
                recorder=rec,
                selector=self.selector,
                m=m,
                input_binding=mlp_norm_b,
                output_binding=gate_b,
                prepass_scratch_binding=gate_pre_b,
                barrier_before=BarrierKind.DEVICE_FLUSH,
                label_prefix=f"{lp}.",
            )
            if gate_info.prepass_op_index is not None:
                scratch.touch(mlp_norm_name, gate_info.prepass_op_index)
                scratch.touch(gate_pre_name, gate_info.prepass_op_index)
                scratch.touch(gate_pre_name, gate_info.matmul_op_index)
            else:
                scratch.touch(mlp_norm_name, gate_info.matmul_op_index)
            scratch.touch(gate_name, gate_info.matmul_op_index)

            up_pre_bytes = layer.up_proj.prepass_scratch_bytes(m, self.selector)
            up_pre_name = f"{lp}.up_prescale"
            up_pre_b = scratch.reserve(up_pre_name, up_pre_bytes) if up_pre_bytes > 0 else None

            up_info = layer.up_proj.record(
                recorder=rec,
                selector=self.selector,
                m=m,
                input_binding=mlp_norm_b,
                output_binding=up_b,
                prepass_scratch_binding=up_pre_b,
                barrier_before=BarrierKind.NONE,
                label_prefix=f"{lp}.",
            )
            if up_info.prepass_op_index is not None:
                scratch.touch(mlp_norm_name, up_info.prepass_op_index)
                scratch.touch(up_pre_name, up_info.prepass_op_index)
                scratch.touch(up_pre_name, up_info.matmul_op_index)
            else:
                scratch.touch(mlp_norm_name, up_info.matmul_op_index)
            scratch.touch(up_name, up_info.matmul_op_index)

            # In-place SwiGLU writes silu(gate) * up back into gate_b so peak MLP scratch stays tight!
            op_swiglu = layer.swiglu.record(
                recorder=rec,
                num_tokens=m,
                gate_binding=gate_b,
                up_binding=up_b,
                output_binding=gate_b,
                barrier_before=BarrierKind.DEVICE_FLUSH,
                label=f"{lp}.swiglu",
            )
            scratch.touch(gate_name, op_swiglu)
            scratch.touch(up_name, op_swiglu)

            down_out_name = f"{lp}.down_out"
            down_out_b = scratch.reserve(down_out_name, hidden_bytes)
            down_pre_bytes = layer.down_proj.prepass_scratch_bytes(m, self.selector)
            down_pre_name = f"{lp}.down_prescale"
            down_pre_b = scratch.reserve(down_pre_name, down_pre_bytes) if down_pre_bytes > 0 else None

            down_info = layer.down_proj.record(
                recorder=rec,
                selector=self.selector,
                m=m,
                input_binding=gate_b,
                output_binding=down_out_b,
                prepass_scratch_binding=down_pre_b,
                barrier_before=BarrierKind.DEVICE_FLUSH,
                label_prefix=f"{lp}.",
            )
            if down_info.prepass_op_index is not None:
                scratch.touch(gate_name, down_info.prepass_op_index)
                scratch.touch(down_pre_name, down_info.prepass_op_index)
                scratch.touch(down_pre_name, down_info.matmul_op_index)
            else:
                scratch.touch(gate_name, down_info.matmul_op_index)
            scratch.touch(down_out_name, down_info.matmul_op_index)

            # Residual add after MLP down_proj.
            res_add_params = struct.pack("<4I", m, cfg.hidden_size, m * cfg.hidden_size, 0)
            op_res_add = rec.dispatch(
                kernel_name="residual_add",
                entry_point="residual_add_bf16",
                grid=((m * cfg.hidden_size + 255) // 256, 1, 1),
                tg=(256, 1, 1),
                bindings=(
                    SymbolicArgBinding.buffer(0, residual_b.allocation_id or 0, residual_b.byte_offset, label="residual_io"),
                    SymbolicArgBinding.buffer(1, down_out_b.allocation_id or 0, down_out_b.byte_offset, label="down_out"),
                ),
                barrier_before=BarrierKind.DEVICE_FLUSH,
                params_bytes=res_add_params,
                label=f"{lp}.mlp_residual_add",
            )
            scratch.touch("residual", op_res_add)
            scratch.touch(down_out_name, op_res_add)

        # --- Final RMSNorm + Save Final Hidden + Optional Sampling Head ---
        final_hidden_region = self.cont_spec.region_by_name("final_hidden")
        if spec.skips_lm_head:
            # Encoder-only PREFILL skips lm_head, saves final normed hidden for checkpoint/continuation.
            final_norm_b = scratch.reserve("prefill.final_hidden", cfg.hidden_size * 2)
            op_fn = self.final_norm.record(
                recorder=rec,
                num_tokens=1,
                input_binding=residual_b,
                output_binding=final_norm_b,
                barrier_before=BarrierKind.DEVICE_FLUSH,
                label="model.final_norm_last_token",
            )
            scratch.touch("residual", op_fn)
            scratch.touch("prefill.final_hidden", op_fn)
            op_save = self.sampling_head.record_save_hidden(
                recorder=rec,
                batch_size=1,
                hidden_binding=final_norm_b,
                continuation_pool_alloc=self.continuation_pool_alloc,
                state_rows_alloc=self.live_state_rows_alloc,
                row_stride_bytes=self.cont_spec.row_bytes,
                final_hidden_offset_bytes=final_hidden_region.offset_bytes,
                barrier_before=BarrierKind.DEVICE_FLUSH,
            )
            scratch.touch("prefill.final_hidden", op_save)
            rec.record_state_access(
                allocation_id=self.continuation_pool_alloc.id,
                offset_bytes=final_hidden_region.offset_bytes,
                stride_bytes=self.cont_spec.row_bytes,
                nbytes=final_hidden_region.size_bytes,
                access=StateAccessKind.WRITE,
            )
        else:
            final_hidden_bytes = sample_rows * cfg.hidden_size * 2
            logits_bytes = sample_rows * cfg.vocab_size * 4
            sampled_bytes = align_up(sample_rows * 4, STATE_ALIGN_BYTES)

            final_norm_b = scratch.reserve("final_normed", final_hidden_bytes)
            logits_b = scratch.reserve("logits", logits_bytes)
            sampled_b = scratch.reserve("sampled_tokens", sampled_bytes)

            op_fn = self.final_norm.record(
                recorder=rec,
                num_tokens=sample_rows,
                input_binding=residual_b,
                output_binding=final_norm_b,
                barrier_before=BarrierKind.DEVICE_FLUSH,
                label="model.final_norm",
            )
            scratch.touch("residual", op_fn)
            scratch.touch("final_normed", op_fn)

            op_save = self.sampling_head.record_save_hidden(
                recorder=rec,
                batch_size=sample_rows,
                hidden_binding=final_norm_b,
                continuation_pool_alloc=self.continuation_pool_alloc,
                state_rows_alloc=self.live_state_rows_alloc,
                row_stride_bytes=self.cont_spec.row_bytes,
                final_hidden_offset_bytes=final_hidden_region.offset_bytes,
                barrier_before=BarrierKind.DEVICE_FLUSH,
            )
            scratch.touch("final_normed", op_save)

            op_lm, op_lp, op_sample, op_hist, op_fin = self.sampling_head.record_sample_and_finalize(
                recorder=rec,
                selector=self.selector,
                batch_size=sample_rows,
                hidden_binding=final_norm_b,
                logits_scratch_binding=logits_b,
                sampled_tokens_scratch_binding=sampled_b,
                continuation_pool_alloc=self.continuation_pool_alloc,
                state_rows_alloc=self.live_state_rows_alloc,
                request_slots_alloc=self.request_slots_alloc,
                row_stride_bytes=self.cont_spec.row_bytes,
                barrier_before=BarrierKind.NONE,
            )
            scratch.touch("final_normed", op_lm)
            scratch.touch("logits", op_lm)
            scratch.touch("logits", op_lp)
            scratch.touch("logits", op_sample)
            scratch.touch("sampled_tokens", op_sample)
            scratch.touch("sampled_tokens", op_hist)
            scratch.touch("sampled_tokens", op_fin)

            rec.record_state_access(
                allocation_id=self.continuation_pool_alloc.id,
                offset_bytes=final_hidden_region.offset_bytes,
                stride_bytes=self.cont_spec.row_bytes,
                nbytes=final_hidden_region.size_bytes,
                access=StateAccessKind.WRITE,
            )

        return scratch.strip_pack_and_patch(rec, poison_guard_bytes=self.poison_guard_bytes)

    def build_all_programs(self) -> ProgramCatalog:
        """Emit, strip-pack, and validate all 33 Stage 0 programs into ``self.catalog``."""
        specs = build_qwen3_program_catalog(max_active=self.max_active)
        peak_scratch = 0

        for spec in specs:
            if spec.kind in (
                RecipeProgramKind.INIT,
                RecipeProgramKind.RESTORE,
                RecipeProgramKind.SNAPSHOT,
            ):
                prog = self._record_state_transfer_program(spec)
            elif spec.kind is RecipeProgramKind.RESUME:
                prog = self._record_resume_program(spec)
            else:
                prog = self._record_transformer_program(spec)

            if prog.scratch_plan is not None and prog.scratch_plan.peak_bytes > peak_scratch:
                peak_scratch = prog.scratch_plan.peak_bytes
            self.catalog.add_program(prog)

        self.storage.update_scratch_arena_bytes(
            align_up(peak_scratch, INGOT_PAGE_ALIGN_BYTES) if peak_scratch > 0 else 0
        )
        self.catalog.validate(self.storage, embedding_table_count=0)
        return self.catalog

    def build_contract(
        self,
        *,
        reproduction_args: tuple[str, ...] = (),
        model_id: str | None = None,
    ) -> ServingContractSpec:
        """Assemble and validate the complete ``ServingContractSpec`` for this build."""
        smelt_cont = ContinuationPoolLayout(
            total_rows=self.cont_spec.total_rows,
            execution_rows=self.cont_spec.execution_rows,
            row_bytes=self.cont_spec.row_bytes,
            regions=tuple(
                StateRegion(r.name, r.offset_bytes, r.size_bytes)
                for r in self.cont_spec.regions
            ),
        )
        smelt_cache = CacheGeometryContract(
            page_tokens=self.cache_geom_spec.page_tokens,
            planes=tuple(
                PagePlaneContract(p.name, p.total_bytes_per_page)
                for p in self.cache_geom_spec.planes
            ),
            row_plane_name="state.continuation_pool",
            row_bytes=self.cont_spec.row_bytes,
        )
        s_def = QWEN3_4B_DEFAULT_SAMPLING
        smelt_sampling = DefaultSamplingParameters(
            temperature=s_def.temperature,
            top_p=s_def.top_p,
            top_k=s_def.top_k,
            min_p=s_def.min_p,
            repetition_penalty=s_def.repetition_penalty,
            presence_penalty=s_def.presence_penalty,
            frequency_penalty=0.0,
            temperature_bounds=(
                ParameterBounds(
                    s_def.temperature_bounds.min_value,
                    s_def.temperature_bounds.max_value,
                )
                if s_def.temperature_bounds is not None
                else None
            ),
        )
        frontend = FrontendContract(
            tools=ToolParserContract(kind=ToolParserKind.XML_FUNCTION_CALL),
            reasoning=ReasoningParserContract(
                kind=ReasoningParserKind.THINK_TAGS,
                open_tag="<think>",
                close_tag="</think>",
            ),
            image_preprocessor=None,
            image_layout=None,
            position_dimensions=1,
            assistant_marker="<|im_start|>assistant\n",
            message_end_markers=("<|im_end|>",),
        )
        resolved_model_id = model_id
        if resolved_model_id is None:
            if (
                self.config.num_hidden_layers == QWEN3_1_7B_GEOMETRY.num_hidden_layers
                and self.config.hidden_size == QWEN3_1_7B_GEOMETRY.hidden_size
                and self.config.intermediate_size == QWEN3_1_7B_GEOMETRY.intermediate_size
            ):
                resolved_model_id = "Qwen/Qwen3-1.7B"
            else:
                resolved_model_id = QWEN3_DENSE_RECIPE.canonical_model_id

        identity_hash = hashlib.blake2b(
            f"{resolved_model_id}|{self.arm.name}|{self.kv_precision.value}|{self.device.hardware_identity}".encode(
                "utf-8"
            ),
            digest_size=16,
        ).hexdigest()

        contract = ServingContractSpec(
            model_id=resolved_model_id,
            identity=f"qwen3_dense:{self.arm.name}:{identity_hash}",
            vocab=VocabContract(
                vocabulary=self.config.vocab_size,
                input_vocabulary=self.config.vocab_size,
                eos_token_ids=(151643, 151645),
            ),
            sampling_defaults=smelt_sampling,
            vision=VisionCapacity(),  # Mandatory explicit all-zeros for text-only cores!
            frontend=frontend,
            cache_geometry=smelt_cache,
            continuation=smelt_cont,
            max_active=self.max_active,
            max_sequence_tokens=self.config.context_limit,
            prefill_chunk_size=STAGE0_PREFILL_CHUNK_SIZE,
            page_tokens=self.config.page_tokens,
            catalog=self.catalog,
            rebuild_manifest=RebuildManifest(
                reproduction_args=reproduction_args,
                recipe_name=QWEN3_DENSE_RECIPE.name,
                arm_name=self.arm.name,
                model_id=resolved_model_id,
                hardware_identity=self.device.hardware_identity,
            ),
            completion_token_capacity=STAGE0_COMPLETION_TOKEN_CAPACITY_T,
            state_rows_per_request=1,
        )
        contract.validate(self.storage)
        return contract


VALID_SOURCE_FORMATS: frozenset[str] = frozenset({"hf", "mlx_affine", "gguf"})


def _validate_external_source_loader(
    checkpoint_path: Path,
    source_format: str,
) -> Any:
    """Delegate MLX affine / GGUF checkpoint opening to ``smelt.preparation.loaders``."""
    try:
        loaders_mod = importlib.import_module("smelt.preparation.loaders")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"source_format={source_format!r} requires smelt.preparation.loaders "
            "(open_mlx_affine / open_gguf), which is not installed in this environment yet."
        ) from exc

    fn_name = "open_mlx_affine" if source_format == "mlx_affine" else "open_gguf"
    loader_fn = getattr(loaders_mod, fn_name, None)
    if loader_fn is None:
        raise RuntimeError(
            f"smelt.preparation.loaders is missing expected entrypoint {fn_name!r} "
            f"for source_format={source_format!r}"
        )
    return loader_fn(checkpoint_path)


def build_prepared_artifacts(
    *,
    arm_name: str = "mxfp4",
    kv_precision: KvCachePrecision | str = "auto",
    device: DeviceProfile = M5_PRO_ROOFLINE_PROFILE,
    config: Qwen3DenseConfig | None = None,
    context_limit: int | None = None,
    max_active: int | None = None,
    snapshot_rows: int | None = None,
    checkpoint_path: str | Path | None = None,
    source_format: str = "hf",
    model_id: str | None = None,
    reproduction_args: tuple[str, ...] = (),
    poison_guard_bytes: int = 0,
) -> PreparedBuildArtifacts:
    """Explicit preparation entrypoint invoked by ``smelt.cli`` for ``qwen3_dense``."""
    if source_format not in VALID_SOURCE_FORMATS:
        raise ValueError(
            f"Unsupported source_format {source_format!r}; expected one of {sorted(VALID_SOURCE_FORMATS)}"
        )
    arm = QWEN3_DENSE_RECIPE.get_arm(arm_name)

    resolved_cfg = config
    if checkpoint_path is not None:
        ckpt = Path(checkpoint_path)
        if source_format in ("mlx_affine", "gguf"):
            loader = _validate_external_source_loader(ckpt, source_format)
            if resolved_cfg is None and hasattr(loader, "config") and isinstance(loader.config, dict):
                raw_cfg = loader.config
                max_pos = int(raw_cfg.get("max_position_embeddings", 40_960))
                eff_ctx = min(32_768 if context_limit is None else context_limit, max_pos)
                eff_ctx = (eff_ctx // 64) * 64
                resolved_cfg = validate_qwen3_config(raw_cfg, context_limit=eff_ctx)
        elif resolved_cfg is None and ckpt.is_dir() and (ckpt / "config.json").is_file():
            raw_cfg = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
            max_pos = int(raw_cfg.get("max_position_embeddings", 40_960))
            eff_ctx = min(32_768 if context_limit is None else context_limit, max_pos)
            eff_ctx = (eff_ctx // 64) * 64
            resolved_cfg = validate_qwen3_config(raw_cfg, context_limit=eff_ctx)

    cfg = QWEN3_4B_GEOMETRY if resolved_cfg is None else resolved_cfg
    if context_limit is not None and cfg.context_limit != context_limit:
        cfg = replace(cfg, context_limit=context_limit)

    resolved_max_active = STAGE0_MAX_ACTIVE if max_active is None else max_active
    resolved_snapshots = STAGE0_DEFAULT_SNAPSHOT_ROWS if snapshot_rows is None else snapshot_rows

    storage = CoreStorage(rank=0)
    catalog = ProgramCatalog()
    builder = Qwen3DenseProgramBuilder(
        config=cfg,
        arm=arm,
        storage=storage,
        catalog=catalog,
        device=device,
        max_active=resolved_max_active,
        snapshot_rows=resolved_snapshots,
        kv_precision=kv_precision,
        poison_guard_bytes=poison_guard_bytes,
    )
    builder.build_all_programs()
    contract = builder.build_contract(reproduction_args=reproduction_args, model_id=model_id)
    summary = storage.summary()

    inspection_summary: dict[str, Any] = {
        "recipe": QWEN3_DENSE_RECIPE.name,
        "model_id": contract.model_id,
        "arm": arm.name,
        "kv_precision": builder.kv_precision.value,
        "source_format": source_format,
        "kv_tokens_planned": builder.kv_tokens,
        "serving_residency_limit_bytes": STAGE0_SERVING_RESIDENCY_LIMIT_BYTES,
        "total_serving_bytes": summary.total_serving_bytes,
        "fits_stage0_ceiling": summary.total_serving_bytes <= STAGE0_SERVING_RESIDENCY_LIMIT_BYTES,
        "program_count": len(catalog),
        "checkpoint_path": str(checkpoint_path) if checkpoint_path is not None else None,
    }
    return PreparedBuildArtifacts(
        storage=storage,
        catalog=catalog,
        contract=contract,
        weight_payloads={},
        inspection_summary=inspection_summary,
    )


__all__ = [
    "PreparedQwen3Layer",
    "Qwen3DenseProgramBuilder",
    "build_prepared_artifacts",
]
