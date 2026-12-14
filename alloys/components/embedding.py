"""Reusable Metal 4 ``PreparedEmbedding`` token lookup operator."""

from __future__ import annotations

import struct
from dataclasses import dataclass

from alloys.recipes._types import INGOT_PAGE_ALIGN_BYTES, WeightPrecision
from smelt.preparation.core_storage import AllocationRecord, CoreStorage
from smelt.preparation.persistent import WeightTensorHandle, persistent_empty
from smelt.preparation.programs import BarrierKind, ProgramRecorder, SymbolicArgBinding


@dataclass(frozen=True, slots=True)
class PreparedEmbedding:
    """16 KiB-aligned token embedding table supporting tied ``lm_head`` sharing."""

    name: str
    vocab_size: int
    hidden_size: int
    precision: WeightPrecision
    weight_handle: WeightTensorHandle

    @classmethod
    def allocate(
        cls,
        *,
        storage: CoreStorage,
        vocab_size: int,
        hidden_size: int,
        precision: WeightPrecision = WeightPrecision.BF16,
        name: str = "model.embed_tokens",
    ) -> PreparedEmbedding:
        dtype = "bf16" if precision is WeightPrecision.BF16 else "fp16"
        w = persistent_empty(
            storage,
            name=f"{name}.weight",
            shape=(vocab_size, hidden_size),
            dtype=dtype,
            alignment=INGOT_PAGE_ALIGN_BYTES,
        )
        return cls(
            name=name,
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            precision=precision,
            weight_handle=w,
        )

    def record(
        self,
        *,
        recorder: ProgramRecorder,
        num_tokens: int,
        token_ids_alloc: AllocationRecord,
        output_binding: SymbolicArgBinding,
        barrier_before: BarrierKind = BarrierKind.NONE,
        label: str = "embed_gather",
    ) -> int:
        params = struct.pack("<4I", num_tokens, self.hidden_size, self.vocab_size, 0)
        return recorder.dispatch(
            kernel_name="gather_rows",
            entry_point="gather_rows_bf16",
            grid=(num_tokens, (self.hidden_size + 255) // 256, 1),
            tg=(256, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, self.weight_handle.allocation_id, 0, label="embed_table"),
                SymbolicArgBinding.buffer(1, token_ids_alloc.id, 0, label="token_ids"),
                SymbolicArgBinding.buffer(2, output_binding.allocation_id or 0, output_binding.byte_offset, label="hidden_out"),
            ),
            barrier_before=barrier_before,
            params_bytes=params,
            label=label,
        )


__all__ = ["PreparedEmbedding"]
