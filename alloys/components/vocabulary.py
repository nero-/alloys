"""Reusable Metal 4 ``PreparedSamplingHead`` and ``ContinuationPool`` state-transfer ops.

Wires all ``smelt.components.*`` forge-ABI contracts directly:
- ``CompletionRecordLayout`` (`int64[2, C, 16 + T]`)
- ``GrainSamplingKernelSpec`` / ``PhiloxRngLayout`` (``subsequence=0``) / ``PenaltyHistogramSpec``
- ``LogprobsSpec`` (raw pre-filter FP32 top-20 / top-128)
- ``ContinuationPoolLayout`` (row 0 = immutable null row, 256 B aligned regions)
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

from alloys.components.linear import PreparedLinear
from alloys.recipes._types import WeightPrecision
from smelt.components.completion import CompletionRecordLayout
from smelt.components.grain_sampling import (
    GrainSamplingKernelSpec,
    PenaltyHistogramSpec,
    PhiloxRngLayout,
    SamplingKernelMode,
)
from smelt.components.logprobs import LogprobsSpec
from smelt.preparation.core_storage import (
    STATE_ALIGN_BYTES,
    AllocationRecord,
    CoreStorage,
    align_up,
)
from smelt.preparation.persistent import WeightTensorHandle
from smelt.preparation.programs import (
    BarrierKind,
    ProgramCatalog,
    ProgramRecorder,
    SymbolicArgBinding,
)
from smelt.preparation.tuning import KernelTacticSelector


@dataclass(frozen=True, slots=True)
class PreparedSamplingHead:
    """Complete vocabulary projection + GPU sampling + logprobs + completion record head."""

    vocab_size: int
    hidden_size: int
    lane_capacity: int
    completion_token_capacity: int
    lm_head: PreparedLinear
    sampling_spec: GrainSamplingKernelSpec
    logprobs_spec: LogprobsSpec
    completion_layout: CompletionRecordLayout
    penalty_hist_alloc: AllocationRecord
    philox_rng_alloc: AllocationRecord
    completion_records_alloc: AllocationRecord
    completion_logprobs_alloc: AllocationRecord
    sampling_params_alloc: AllocationRecord
    grammar_mask_alloc: AllocationRecord
    frame_index_alloc: AllocationRecord
    submission_seq_alloc: AllocationRecord

    @classmethod
    def allocate(
        cls,
        *,
        storage: CoreStorage,
        catalog: ProgramCatalog,
        vocab_size: int,
        hidden_size: int,
        max_active: int,
        prompt_token_capacity: int,
        completion_token_capacity: int = 8,
        lm_head_precision: WeightPrecision = WeightPrecision.BF16,
        tied_embedding_handle: WeightTensorHandle | None = None,
    ) -> PreparedSamplingHead:
        lane_capacity = 1 << (max_active - 1).bit_length()
        rng = PhiloxRngLayout(lane_capacity=lane_capacity, subsequence=0)
        penalties = PenaltyHistogramSpec(lane_capacity=lane_capacity, vocab_size=vocab_size)
        sampling_spec = GrainSamplingKernelSpec(
            mode=SamplingKernelMode.GENERAL,
            vocab_size=vocab_size,
            rng=rng,
            penalties=penalties,
        )
        sampling_spec.validate()

        logprobs_spec = LogprobsSpec(
            lane_capacity=lane_capacity,
            completion_token_capacity=completion_token_capacity,
            prompt_token_capacity=prompt_token_capacity,
            completion_top_k=20,
        )
        logprobs_spec.validate()

        completion_layout = CompletionRecordLayout(
            lane_capacity=lane_capacity,
            token_capacity=completion_token_capacity,
        )

        lm_head = PreparedLinear.allocate(
            storage=storage,
            catalog=catalog,
            name="lm_head",
            in_features=hidden_size,
            out_features=vocab_size,
            precision=lm_head_precision,
            shared_weight_handle=tied_embedding_handle,
        )

        penalty_hist_alloc = storage.allocate_retained(
            name="sampling.penalty_histogram",
            nbytes=align_up(lane_capacity * penalties.bytes_per_slot, STATE_ALIGN_BYTES),
            alignment=STATE_ALIGN_BYTES,
            dtype="u32",
            shape=(lane_capacity, vocab_size),
        )
        philox_rng_alloc = storage.allocate_retained(
            name="sampling.philox_rng_state",
            nbytes=align_up(lane_capacity * 64, STATE_ALIGN_BYTES),
            alignment=STATE_ALIGN_BYTES,
            dtype="u32",
            shape=(lane_capacity, 16),
        )
        completion_records_alloc = storage.allocate_retained(
            name="abi.completion_records",
            nbytes=align_up(completion_layout.total_bytes, STATE_ALIGN_BYTES),
            alignment=STATE_ALIGN_BYTES,
            dtype="i64",
            shape=completion_layout.shape,
        )
        comp_lp_bytes = (
            logprobs_spec.completion_shape[0]
            * logprobs_spec.completion_shape[1]
            * logprobs_spec.completion_shape[2]
            * logprobs_spec.completion_shape[3]
            * 4
        )
        completion_logprobs_alloc = storage.allocate_retained(
            name="abi.completion_logprobs",
            nbytes=align_up(comp_lp_bytes, STATE_ALIGN_BYTES),
            alignment=STATE_ALIGN_BYTES,
            dtype="i32",
            shape=logprobs_spec.completion_shape,
        )
        sampling_params_alloc = storage.allocate_retained(
            name="abi.sampling_parameters",
            nbytes=align_up(lane_capacity * 64, STATE_ALIGN_BYTES),
            alignment=STATE_ALIGN_BYTES,
            dtype="fp32",
            shape=(lane_capacity, 16),
        )
        grammar_mask_words = (vocab_size + 31) // 32
        grammar_mask_alloc = storage.allocate_retained(
            name="abi.grammar_mask",
            nbytes=align_up(lane_capacity * grammar_mask_words * 4, STATE_ALIGN_BYTES),
            alignment=STATE_ALIGN_BYTES,
            dtype="u32",
            shape=(lane_capacity, grammar_mask_words),
        )
        frame_index_alloc = storage.allocate_retained(
            name="abi.frame_index",
            nbytes=STATE_ALIGN_BYTES,
            alignment=STATE_ALIGN_BYTES,
            dtype="i32",
            shape=(1,),
        )
        submission_seq_alloc = storage.allocate_retained(
            name="abi.submission_sequence",
            nbytes=STATE_ALIGN_BYTES,
            alignment=STATE_ALIGN_BYTES,
            dtype="i64",
            shape=(1,),
        )

        return cls(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            lane_capacity=lane_capacity,
            completion_token_capacity=completion_layout.resolved_token_capacity,
            lm_head=lm_head,
            sampling_spec=sampling_spec,
            logprobs_spec=logprobs_spec,
            completion_layout=completion_layout,
            penalty_hist_alloc=penalty_hist_alloc,
            philox_rng_alloc=philox_rng_alloc,
            completion_records_alloc=completion_records_alloc,
            completion_logprobs_alloc=completion_logprobs_alloc,
            sampling_params_alloc=sampling_params_alloc,
            grammar_mask_alloc=grammar_mask_alloc,
            frame_index_alloc=frame_index_alloc,
            submission_seq_alloc=submission_seq_alloc,
        )

    def record_save_hidden(
        self,
        *,
        recorder: ProgramRecorder,
        batch_size: int,
        hidden_binding: SymbolicArgBinding,
        continuation_pool_alloc: AllocationRecord,
        state_rows_alloc: AllocationRecord,
        row_stride_bytes: int,
        final_hidden_offset_bytes: int,
        barrier_before: BarrierKind = BarrierKind.DEVICE_FLUSH,
    ) -> int:
        """Persist final hidden vector into ``ContinuationPool`` (row 0 guarded)."""
        params = struct.pack(
            "<4I",
            batch_size,
            self.hidden_size,
            row_stride_bytes,
            final_hidden_offset_bytes,
        )
        return recorder.dispatch(
            kernel_name="save_hidden",
            entry_point="save_hidden_bf16",
            grid=(batch_size, (self.hidden_size + 255) // 256, 1),
            tg=(256, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, hidden_binding.allocation_id or 0, hidden_binding.byte_offset, label="hidden_in"),
                SymbolicArgBinding.buffer(1, continuation_pool_alloc.id, 0, label="continuation_pool"),
                SymbolicArgBinding.buffer(2, state_rows_alloc.id, 0, label="live_state_rows"),
            ),
            barrier_before=barrier_before,
            params_bytes=params,
            label="save_final_hidden",
        )

    def record_sample_and_finalize(
        self,
        *,
        recorder: ProgramRecorder,
        selector: KernelTacticSelector,
        batch_size: int,
        hidden_binding: SymbolicArgBinding,
        logits_scratch_binding: SymbolicArgBinding,
        sampled_tokens_scratch_binding: SymbolicArgBinding,
        continuation_pool_alloc: AllocationRecord,
        state_rows_alloc: AllocationRecord,
        request_slots_alloc: AllocationRecord,
        row_stride_bytes: int,
        barrier_before: BarrierKind = BarrierKind.DEVICE_FLUSH,
    ) -> tuple[int, int, int, int, int]:
        """Record ``lm_head -> logprobs_topk -> philox_sample -> penalty_hist -> completion_finalize``."""
        lm_info = self.lm_head.record(
            recorder=recorder,
            selector=selector,
            m=batch_size,
            input_binding=hidden_binding,
            output_binding=logits_scratch_binding,
            barrier_before=barrier_before,
            label_prefix="vocab.",
        )

        # Raw pre-filter FP32 top-k logprobs.
        lp_params = struct.pack(
            "<4I",
            batch_size,
            self.vocab_size,
            self.logprobs_spec.completion_top_k,
            self.logprobs_spec.completion_record_width,
        )
        op_lp = recorder.dispatch(
            kernel_name="logprobs_topk",
            entry_point="logprobs_topk_f32",
            grid=(batch_size, 1, 1),
            tg=(256, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, logits_scratch_binding.allocation_id or 0, logits_scratch_binding.byte_offset, label="logits"),
                SymbolicArgBinding.buffer(1, self.completion_logprobs_alloc.id, 0, label="completion_logprobs"),
                SymbolicArgBinding.buffer(2, self.frame_index_alloc.id, 0, label="frame_index"),
                SymbolicArgBinding.buffer(3, request_slots_alloc.id, 0, label="request_slots"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            params_bytes=lp_params,
            label="vocab.logprobs_topk",
        )

        # Stochastic GPU sampling with batch-invariant Philox-4x32-10 + penalty histogram + grammar mask.
        sample_params = struct.pack("<4I", batch_size, self.vocab_size, self.lane_capacity, 0)
        op_sample = recorder.dispatch(
            kernel_name="philox_sample",
            entry_point="philox_sample_general",
            grid=(batch_size, 1, 1),
            tg=(256, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, logits_scratch_binding.allocation_id or 0, logits_scratch_binding.byte_offset, label="logits"),
                SymbolicArgBinding.buffer(1, self.sampling_params_alloc.id, 0, label="sampling_params"),
                SymbolicArgBinding.buffer(2, self.penalty_hist_alloc.id, 0, label="penalty_hist"),
                SymbolicArgBinding.buffer(3, self.grammar_mask_alloc.id, 0, label="grammar_mask"),
                SymbolicArgBinding.buffer(4, self.philox_rng_alloc.id, 0, label="philox_rng"),
                SymbolicArgBinding.buffer(5, request_slots_alloc.id, 0, label="request_slots"),
                SymbolicArgBinding.buffer(6, sampled_tokens_scratch_binding.allocation_id or 0, sampled_tokens_scratch_binding.byte_offset, label="sampled_tokens"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            params_bytes=sample_params,
            label="vocab.philox_sample",
        )

        # Increment per-slot vocabulary penalty histogram once per committed token.
        hist_params = struct.pack("<4I", batch_size, self.vocab_size, self.lane_capacity, 0)
        op_hist = recorder.dispatch(
            kernel_name="penalty_hist",
            entry_point="penalty_hist_increment",
            grid=(batch_size, 1, 1),
            tg=(32, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, self.penalty_hist_alloc.id, 0, label="penalty_hist"),
                SymbolicArgBinding.buffer(1, sampled_tokens_scratch_binding.allocation_id or 0, sampled_tokens_scratch_binding.byte_offset, label="sampled_tokens"),
                SymbolicArgBinding.buffer(2, request_slots_alloc.id, 0, label="request_slots"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            params_bytes=hist_params,
            label="vocab.penalty_hist_update",
        )

        # Write Execution ABI 6 (16 + T) completion records.
        fin_params = struct.pack(
            "<4I",
            batch_size,
            self.lane_capacity,
            self.completion_token_capacity,
            row_stride_bytes,
        )
        op_fin = recorder.dispatch(
            kernel_name="completion_finalize",
            entry_point="completion_finalize_abi6",
            grid=(batch_size, 1, 1),
            tg=(32, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, self.completion_records_alloc.id, 0, label="completion_records"),
                SymbolicArgBinding.buffer(1, sampled_tokens_scratch_binding.allocation_id or 0, sampled_tokens_scratch_binding.byte_offset, label="sampled_tokens"),
                SymbolicArgBinding.buffer(2, self.frame_index_alloc.id, 0, label="frame_index"),
                SymbolicArgBinding.buffer(3, self.submission_seq_alloc.id, 0, label="submission_sequence"),
                SymbolicArgBinding.buffer(4, request_slots_alloc.id, 0, label="request_slots"),
                SymbolicArgBinding.buffer(5, continuation_pool_alloc.id, 0, label="continuation_pool"),
                SymbolicArgBinding.buffer(6, state_rows_alloc.id, 0, label="live_state_rows"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            params_bytes=fin_params,
            label="vocab.completion_finalize",
        )
        return lm_info.matmul_op_index, op_lp, op_sample, op_hist, op_fin


__all__ = ["PreparedSamplingHead"]
