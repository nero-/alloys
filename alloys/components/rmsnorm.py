"""Reusable Metal 4 ``PreparedRMSNorm`` and ``PreparedSwiGLU`` operator wrappers."""

from __future__ import annotations

import struct
from dataclasses import dataclass

from alloys.recipes._types import INGOT_PAGE_ALIGN_BYTES
from smelt.preparation.core_storage import CoreStorage
from smelt.preparation.persistent import WeightTensorHandle, persistent_empty
from smelt.preparation.programs import BarrierKind, ProgramRecorder, SymbolicArgBinding


@dataclass(frozen=True, slots=True)
class PreparedRMSNorm:
    """Exact BF16 gain / FP32 variance RMSNorm and fused ``residual_rmsnorm``."""

    name: str
    hidden_size: int
    eps: float
    weight_handle: WeightTensorHandle

    @classmethod
    def allocate(
        cls,
        *,
        storage: CoreStorage,
        name: str,
        hidden_size: int,
        eps: float = 1e-6,
    ) -> PreparedRMSNorm:
        if hidden_size <= 0:
            raise ValueError(f"RMSNorm hidden_size must be positive, got {hidden_size}")
        if eps <= 0.0:
            raise ValueError(f"RMSNorm eps must be positive, got {eps}")
        w = persistent_empty(
            storage,
            name=f"{name}.weight",
            shape=(hidden_size,),
            dtype="bf16",
            alignment=INGOT_PAGE_ALIGN_BYTES,
        )
        return cls(name=name, hidden_size=hidden_size, eps=eps, weight_handle=w)

    def record(
        self,
        *,
        recorder: ProgramRecorder,
        num_tokens: int,
        input_binding: SymbolicArgBinding,
        output_binding: SymbolicArgBinding,
        barrier_before: BarrierKind = BarrierKind.DEVICE_FLUSH,
        label: str = "",
    ) -> int:
        params = struct.pack("<IIfI", num_tokens, self.hidden_size, float(self.eps), 0)
        return recorder.dispatch(
            kernel_name="rmsnorm",
            entry_point="rmsnorm_bf16_f32",
            grid=(num_tokens, 1, 1),
            tg=(256, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, input_binding.allocation_id or 0, input_binding.byte_offset, label="x"),
                SymbolicArgBinding.buffer(1, self.weight_handle.allocation_id, 0, label="gamma"),
                SymbolicArgBinding.buffer(2, output_binding.allocation_id or 0, output_binding.byte_offset, label="y"),
            ),
            barrier_before=barrier_before,
            params_bytes=params,
            label=label or self.name,
        )

    def record_fused_residual(
        self,
        *,
        recorder: ProgramRecorder,
        num_tokens: int,
        residual_binding: SymbolicArgBinding,
        delta_binding: SymbolicArgBinding,
        normed_output_binding: SymbolicArgBinding,
        barrier_before: BarrierKind = BarrierKind.DEVICE_FLUSH,
        label: str = "",
    ) -> int:
        """Fused ``residual += delta; normed = rmsnorm(residual, gamma)``."""
        params = struct.pack("<IIfI", num_tokens, self.hidden_size, float(self.eps), 0)
        return recorder.dispatch(
            kernel_name="residual_rmsnorm",
            entry_point="residual_rmsnorm_bf16_f32",
            grid=(num_tokens, 1, 1),
            tg=(256, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, residual_binding.allocation_id or 0, residual_binding.byte_offset, label="residual_io"),
                SymbolicArgBinding.buffer(1, delta_binding.allocation_id or 0, delta_binding.byte_offset, label="delta"),
                SymbolicArgBinding.buffer(2, self.weight_handle.allocation_id, 0, label="gamma"),
                SymbolicArgBinding.buffer(3, normed_output_binding.allocation_id or 0, normed_output_binding.byte_offset, label="y"),
            ),
            barrier_before=barrier_before,
            params_bytes=params,
            label=label or f"{self.name}.fused_residual",
        )


@dataclass(frozen=True, slots=True)
class PreparedSwiGLU:
    """Elementwise SwiGLU activation: ``out = silu(gate) * up``."""

    intermediate_size: int

    def record(
        self,
        *,
        recorder: ProgramRecorder,
        num_tokens: int,
        gate_binding: SymbolicArgBinding,
        up_binding: SymbolicArgBinding,
        output_binding: SymbolicArgBinding,
        barrier_before: BarrierKind = BarrierKind.DEVICE_FLUSH,
        label: str = "swiglu",
    ) -> int:
        total = num_tokens * self.intermediate_size
        params = struct.pack("<4I", num_tokens, self.intermediate_size, total, 0)
        grid_x = (total + 255) // 256
        return recorder.dispatch(
            kernel_name="swiglu",
            entry_point="swiglu_bf16",
            grid=(grid_x, 1, 1),
            tg=(256, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, gate_binding.allocation_id or 0, gate_binding.byte_offset, label="gate"),
                SymbolicArgBinding.buffer(1, up_binding.allocation_id or 0, up_binding.byte_offset, label="up"),
                SymbolicArgBinding.buffer(2, output_binding.allocation_id or 0, output_binding.byte_offset, label="out"),
            ),
            barrier_before=barrier_before,
            params_bytes=params,
            label=label,
        )


__all__ = ["PreparedRMSNorm", "PreparedSwiGLU"]
