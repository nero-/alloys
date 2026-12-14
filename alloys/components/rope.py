"""Reusable Metal 4 ``PreparedRoPE`` rotary table contract."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from smelt.preparation.core_storage import (
    STATE_ALIGN_BYTES,
    AllocationRecord,
    CoreStorage,
    align_up,
)


@dataclass(frozen=True, slots=True)
class PreparedRoPE:
    """Precomputed NeoX ``cos`` / ``sin`` FP32 tables held in ``RetainedStorage``."""

    head_dim: int
    context_limit: int
    rope_theta: float
    table_allocation: AllocationRecord
    cos_byte_offset: int
    sin_byte_offset: int

    @classmethod
    def allocate(
        cls,
        *,
        storage: CoreStorage,
        head_dim: int,
        context_limit: int,
        rope_theta: float = 1_000_000.0,
        name: str = "rope_cos_sin_table",
    ) -> PreparedRoPE:
        if head_dim <= 0 or (head_dim % 2) != 0:
            raise ValueError(f"RoPE head_dim must be a positive even int, got {head_dim}")
        if context_limit <= 0:
            raise ValueError(f"RoPE context_limit must be positive, got {context_limit}")
        half = head_dim // 2
        # Store [context_limit, head_dim/2] FP32 cos + [context_limit, head_dim/2] FP32 sin.
        half_table_bytes = align_up(context_limit * half * 4, STATE_ALIGN_BYTES)
        total_bytes = half_table_bytes * 2
        rec = storage.allocate_retained(
            name=name,
            nbytes=total_bytes,
            alignment=STATE_ALIGN_BYTES,
            dtype="fp32",
            shape=(2, context_limit, half),
        )
        return cls(
            head_dim=head_dim,
            context_limit=context_limit,
            rope_theta=rope_theta,
            table_allocation=rec,
            cos_byte_offset=0,
            sin_byte_offset=half_table_bytes,
        )

    def build_host_tables(self) -> tuple[np.ndarray, np.ndarray]:
        """Compute exact FP32 NeoX ``(cos, sin)`` tables of shape ``[context_limit, head_dim // 2]``."""
        inv_freq = 1.0 / (
            self.rope_theta
            ** (np.arange(0, self.head_dim, 2, dtype=np.float64) / float(self.head_dim))
        )
        positions = np.arange(self.context_limit, dtype=np.float64)
        freqs = np.outer(positions, inv_freq)
        return np.cos(freqs).astype(np.float32), np.sin(freqs).astype(np.float32)


__all__ = ["PreparedRoPE"]
