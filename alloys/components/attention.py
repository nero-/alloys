"""Reusable Metal 4 ``PreparedPagedGQA`` attention wrapper.

Strictly enforces PLAN.md §4.D:
1. Fused ``qk_rmsnorm_rope`` (per-head Q/K RMSNorm + NeoX RoPE).
2. Separate capture-safe ``paged_kv_write`` using ``slot = page * page_tokens + offset``
   with negative-slot write suppression on padded rows (required because Metal has no
   grid-wide barrier).
3. Zero-gather adaptive paged/flash GQA attention:
   - ``M == 1`` decode: ``paged_decode`` (split-KV)
   - ``2 <= M < 256`` or ``Mixed``: ``paged_extend`` (zero KV gather)
   - ``M >= 256`` prefill: ``flash_prefill_nax``
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

from alloys.components.rope import PreparedRoPE
from alloys.recipes._types import INGOT_PAGE_ALIGN_BYTES, KvCachePrecision
from smelt.preparation.core_storage import AllocationRecord, CoreStorage
from smelt.preparation.persistent import WeightTensorHandle, persistent_empty
from smelt.preparation.programs import BarrierKind, ProgramRecorder, SymbolicArgBinding
from smelt.preparation.tuning import KernelTacticSelector


@dataclass(frozen=True, slots=True)
class PreparedPagedGQA:
    """Layer-level QK-Norm + RoPE + separate ``paged_kv_write`` + adaptive GQA attention."""

    layer_idx: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    page_tokens: int
    rms_norm_eps: float
    kv_precision: KvCachePrecision
    rope: PreparedRoPE
    q_norm_handle: WeightTensorHandle
    k_norm_handle: WeightTensorHandle

    @classmethod
    def allocate(
        cls,
        *,
        storage: CoreStorage,
        layer_idx: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_tokens: int,
        rms_norm_eps: float,
        kv_precision: KvCachePrecision,
        rope: PreparedRoPE,
    ) -> PreparedPagedGQA:
        prefix = f"model.layers.{layer_idx}.self_attn"
        q_norm = persistent_empty(
            storage,
            name=f"{prefix}.q_norm.weight",
            shape=(head_dim,),
            dtype="bf16",
            alignment=INGOT_PAGE_ALIGN_BYTES,
        )
        k_norm = persistent_empty(
            storage,
            name=f"{prefix}.k_norm.weight",
            shape=(head_dim,),
            dtype="bf16",
            alignment=INGOT_PAGE_ALIGN_BYTES,
        )
        return cls(
            layer_idx=layer_idx,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            page_tokens=page_tokens,
            rms_norm_eps=rms_norm_eps,
            kv_precision=kv_precision,
            rope=rope,
            q_norm_handle=q_norm,
            k_norm_handle=k_norm,
        )

    def record(
        self,
        *,
        recorder: ProgramRecorder,
        selector: KernelTacticSelector,
        num_tokens: int,
        is_mixed: bool,
        q_binding: SymbolicArgBinding,
        k_binding: SymbolicArgBinding,
        v_binding: SymbolicArgBinding,
        attn_out_binding: SymbolicArgBinding,
        positions_alloc: AllocationRecord,
        kv_write_slots_alloc: AllocationRecord,
        block_table_alloc: AllocationRecord,
        seq_lens_alloc: AllocationRecord,
        kv_plane_allocs: tuple[AllocationRecord, ...],
        barrier_before: BarrierKind = BarrierKind.DEVICE_FLUSH,
    ) -> tuple[int, int, int]:
        """Record ``(qk_rmsnorm_rope, paged_kv_write, paged_attention)`` op indices."""
        if not kv_plane_allocs:
            raise ValueError("PreparedPagedGQA requires at least one KV_PAGES plane allocation")

        # 1. Fused QK-RMSNorm + RoPE (in-place on Q and K scratch).
        qk_params = struct.pack(
            "<4IfI",
            num_tokens,
            self.num_q_heads,
            self.num_kv_heads,
            self.head_dim,
            float(self.rms_norm_eps),
            0,
        )
        op_qk = recorder.dispatch(
            kernel_name="qk_rmsnorm_rope",
            entry_point="qk_rmsnorm_rope_bf16",
            grid=(num_tokens, self.num_q_heads + self.num_kv_heads, 1),
            tg=(128, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, q_binding.allocation_id or 0, q_binding.byte_offset, label="Q_io"),
                SymbolicArgBinding.buffer(1, k_binding.allocation_id or 0, k_binding.byte_offset, label="K_io"),
                SymbolicArgBinding.buffer(2, self.q_norm_handle.allocation_id, 0, label="q_norm_w"),
                SymbolicArgBinding.buffer(3, self.k_norm_handle.allocation_id, 0, label="k_norm_w"),
                SymbolicArgBinding.buffer(4, self.rope.table_allocation.id, self.rope.cos_byte_offset, label="rope_cos"),
                SymbolicArgBinding.buffer(5, self.rope.table_allocation.id, self.rope.sin_byte_offset, label="rope_sin"),
                SymbolicArgBinding.buffer(6, positions_alloc.id, 0, label="positions"),
            ),
            barrier_before=barrier_before,
            params_bytes=qk_params,
            label=f"L{self.layer_idx}.qk_rmsnorm_rope",
        )

        # 2. Separate capture-safe paged_kv_write (negative slot suppresses writes on padded rows).
        kv_write_params = struct.pack(
            "<6I",
            num_tokens,
            self.layer_idx,
            self.num_kv_heads,
            self.head_dim,
            self.page_tokens,
            1,  # negative_slot_mask_enabled = 1
        )
        write_bindings: list[SymbolicArgBinding] = [
            SymbolicArgBinding.buffer(0, k_binding.allocation_id or 0, k_binding.byte_offset, label="K_in"),
            SymbolicArgBinding.buffer(1, v_binding.allocation_id or 0, v_binding.byte_offset, label="V_in"),
            SymbolicArgBinding.buffer(2, kv_write_slots_alloc.id, 0, label="write_slots_i32_neg_masked"),
        ]
        for plane_idx, plane_alloc in enumerate(kv_plane_allocs):
            write_bindings.append(
                SymbolicArgBinding.buffer(
                    3 + plane_idx,
                    plane_alloc.id,
                    0,
                    label=f"kv_plane_{plane_alloc.name}",
                )
            )
        kv_write_suffix = (
            "4o6" if self.kv_precision is KvCachePrecision.KV_4O6 else self.kv_precision.value
        )
        attn_kv_prec = (
            "fp8"
            if self.kv_precision is KvCachePrecision.FP8_E4M3
            else ("4o6" if self.kv_precision is KvCachePrecision.KV_4O6 else self.kv_precision.value)
        )
        op_kv_write = recorder.dispatch(
            kernel_name="paged_kv_write",
            entry_point=f"paged_kv_write_{kv_write_suffix}",
            grid=(num_tokens, self.num_kv_heads, 1),
            tg=(128, 1, 1),
            bindings=tuple(write_bindings),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            params_bytes=kv_write_params,
            label=f"L{self.layer_idx}.paged_kv_write",
        )

        # 3. Adaptive zero-gather paged/flash GQA attention (with device-flush barrier after kv_write).
        attn_tactic = selector.select_attention(
            total_query_tokens=num_tokens,
            num_q_heads=self.num_q_heads,
            head_dim=self.head_dim,
            kv_precision=attn_kv_prec,
            is_mixed=is_mixed,
        )
        attn_params = struct.pack(
            "<6IfI",
            num_tokens,
            self.layer_idx,
            self.num_q_heads,
            self.num_kv_heads,
            self.head_dim,
            self.page_tokens,
            float(self.head_dim**-0.5),
            1 if is_mixed else 0,
        )
        attn_bindings: list[SymbolicArgBinding] = [
            SymbolicArgBinding.buffer(0, q_binding.allocation_id or 0, q_binding.byte_offset, label="Q"),
            SymbolicArgBinding.buffer(1, attn_out_binding.allocation_id or 0, attn_out_binding.byte_offset, label="O"),
            SymbolicArgBinding.buffer(2, block_table_alloc.id, 0, label="block_table"),
            SymbolicArgBinding.buffer(3, seq_lens_alloc.id, 0, label="seq_lens"),
        ]
        for plane_idx, plane_alloc in enumerate(kv_plane_allocs):
            attn_bindings.append(
                SymbolicArgBinding.buffer(
                    4 + plane_idx,
                    plane_alloc.id,
                    0,
                    label=f"kv_plane_{plane_alloc.name}",
                )
            )
        op_attn = recorder.dispatch(
            kernel_name=attn_tactic.kernel_name,
            entry_point=attn_tactic.entry_point,
            grid=attn_tactic.grid,
            tg=attn_tactic.tg,
            bindings=tuple(attn_bindings),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            params_bytes=attn_params,
            label=f"L{self.layer_idx}.{attn_tactic.kernel_name}",
        )
        return op_qk, op_kv_write, op_attn


__all__ = ["PreparedPagedGQA"]
