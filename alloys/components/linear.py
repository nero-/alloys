"""Reusable Metal 4 ``PreparedLinear`` operator supporting BF16, OCP MXFP4, and signed INT4 QA8.

Enforces silicon-verified macOS 27.2.1 Metal 4 stride & numerical safety laws:
- ``BF16``: NT ``[N, K]`` exact 16-bit weights -> ``gemm_bf16``.
- ``MXFP4``: OCP ``E2M1`` g32 + ``UE8M0`` scale plane, ``S_elems = align_up(K, 256)``,
  ``scale_row_bytes = S_elems // 32``, NT ``[N, K]`` (``transpose_right=True``):
  - ``M <= M_cross``: ``qmv4_mxfp4`` directly on ``bfloat`` activations.
  - ``M > M_cross``: per-row 2^e ``act_prescale_half`` (``bfloat -> half``) +
    ``gemm_mxfp4_a16_inline`` (zero FP16 overflow even at ``|x|=1e5``).
- ``QA8`` (``INT4_QA8``): signed ``q_s = q ^ 0x8``, shifted bias ``B' = B + 8*S``,
  g64, ``S_elems = align_up(K, 256)``:
  - ``M <= M_cross``: ``qmv4_qa8`` (275.1 GB/s M0 peak).
  - ``M > M_cross``: ``gemm_bf16_int4_tgdequant`` (25.58 net TF M0 winner).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

from alloys.recipes._types import (
    INGOT_PAGE_ALIGN_BYTES,
    WeightPrecision,
    align_up,
)
from alloys.recipes.qwen3_dense.validation import validate_mxfp_padded_stride
from alloys.reference.quant_math import (
    MXFP4Tensor,
    QA8Tensor,
    bf16_round,
    quantize_int4_qa8,
    quantize_mxfp4,
)
from smelt.preparation.core_storage import CoreStorage
from smelt.preparation.persistent import WeightTensorHandle, persistent_empty
from smelt.preparation.programs import (
    BarrierKind,
    ProgramCatalog,
    ProgramRecorder,
    ScalePlaneDescRecord,
    SymbolicArgBinding,
    TensorDescRecord,
)
from smelt.preparation.tuning import KernelTacticSelector, TacticSelection


def _pack_gemm_params(
    m: int,
    n: int,
    k: int,
    a_stride: int,
    b_stride: int,
    c_stride: int,
    a_scale_stride: int = 0,
    b_scale_stride: int = 0,
) -> bytes:
    return struct.pack(
        "<8I", m, n, k, a_stride, b_stride, c_stride, a_scale_stride, b_scale_stride
    )


def _pack_qa8_params(
    m: int,
    n: int,
    k: int,
    a_stride: int,
    b_stride: int,
    c_stride: int,
    group_size: int = 64,
) -> bytes:
    return struct.pack(
        "<8I", m, n, k, a_stride, b_stride, c_stride, group_size, k // group_size
    )


def _pack_act_prep_params(
    m: int,
    k: int,
    in_stride: int,
    out_stride: int,
    scale_stride: int,
    group_size: int,
) -> bytes:
    return struct.pack(
        "<8I", m, k, in_stride, out_stride, scale_stride, group_size, 0, 0
    )


def _pack_qmv_params(
    m: int,
    n: int,
    k: int,
    a_stride: int,
    b_stride: int,
    c_stride: int,
    b_scale_stride: int,
    group_size: int,
) -> bytes:
    return struct.pack(
        "<8I", m, n, k, a_stride, b_stride, c_stride, b_scale_stride, group_size
    )


@dataclass(frozen=True, slots=True)
class LinearDispatchInfo:
    """Recorded op indices and scratch requirements produced by ``PreparedLinear.record()``."""

    prepass_op_index: int | None
    matmul_op_index: int
    tactic: TacticSelection
    scratch_bytes_needed: int


@dataclass(frozen=True, slots=True)
class PreparedLinear:
    """Symbolic Metal 4 linear projection bound to 16 KiB-aligned ``PersistentWeights``."""

    name: str
    in_features: int
    out_features: int
    precision: WeightPrecision
    group_size: int | None
    s_elems: int
    weight_handle: WeightTensorHandle
    scale_handle: WeightTensorHandle | None = None
    bias_handle: WeightTensorHandle | None = None
    tensor_desc: TensorDescRecord | None = None

    @classmethod
    def allocate(
        cls,
        *,
        storage: CoreStorage,
        catalog: ProgramCatalog,
        name: str,
        in_features: int,
        out_features: int,
        precision: WeightPrecision,
        group_size: int | None = None,
        shared_weight_handle: WeightTensorHandle | None = None,
    ) -> PreparedLinear:
        """Reserve symbolic 16 KiB-aligned weight (and scale/bias) allocations."""
        if in_features <= 0 or out_features <= 0:
            raise ValueError(f"Linear {name!r} dims must be positive: ({out_features}, {in_features})")

        if precision in (WeightPrecision.BF16, WeightPrecision.FP16):
            dtype = "bf16" if precision is WeightPrecision.BF16 else "fp16"
            w_handle = shared_weight_handle or persistent_empty(
                storage,
                name=f"{name}.weight",
                shape=(out_features, in_features),
                dtype=dtype,
                alignment=INGOT_PAGE_ALIGN_BYTES,
            )
            return cls(
                name=name,
                in_features=in_features,
                out_features=out_features,
                precision=precision,
                group_size=None,
                s_elems=in_features,
                weight_handle=w_handle,
            )

        if precision is WeightPrecision.MXFP4:
            if in_features % 32 != 0:
                raise ValueError(f"MXFP4 linear {name!r} requires K % 32 == 0, got K={in_features}")
            s_elems = align_up(in_features, 256)
            data_row_bytes = s_elems // 2
            scale_row_bytes = s_elems // 32
            validate_mxfp_padded_stride(
                k_logical=in_features,
                bits=4,
                data_row_bytes=data_row_bytes,
                scale_row_bytes=scale_row_bytes,
                has_ue8m0_scale_plane=True,
                transpose_right=True,
            )
            w_handle = persistent_empty(
                storage,
                name=f"{name}.weight_mxfp4",
                shape=(out_features, s_elems),
                dtype="fp4_e2m1",
                alignment=INGOT_PAGE_ALIGN_BYTES,
            )
            s_handle = persistent_empty(
                storage,
                name=f"{name}.scales_ue8m0",
                shape=(out_features, scale_row_bytes),
                dtype="ue8m0",
                alignment=INGOT_PAGE_ALIGN_BYTES,
            )
            td = catalog.register_tensor_desc(
                name=f"{name}.tensor_mxfp4",
                dtype="fp4_e2m1",
                dimensions=(in_features, out_features),
                strides=(1, s_elems),
                data_allocation_id=w_handle.allocation_id,
                data_byte_offset=0,
                scale_plane=ScalePlaneDescRecord(
                    scale_allocation_id=s_handle.allocation_id,
                    scale_byte_offset=0,
                    scale_row_stride_bytes=scale_row_bytes,
                    block_size=32,
                ),
            )
            return cls(
                name=name,
                in_features=in_features,
                out_features=out_features,
                precision=precision,
                group_size=32,
                s_elems=s_elems,
                weight_handle=w_handle,
                scale_handle=s_handle,
                tensor_desc=td,
            )

        if precision is WeightPrecision.INT4_QA8:
            g = 64 if group_size is None else group_size
            if g not in (32, 64):
                raise ValueError(f"QA8 linear {name!r} requires group_size in {{32, 64}}, got {g}")
            if in_features % g != 0:
                raise ValueError(f"QA8 linear {name!r} requires K % {g} == 0, got K={in_features}")
            s_elems = align_up(in_features, 256)
            groups_per_row = s_elems // g
            w_handle = persistent_empty(
                storage,
                name=f"{name}.weight_qa8",
                shape=(out_features, s_elems),
                dtype="int4",
                alignment=INGOT_PAGE_ALIGN_BYTES,
            )
            s_handle = persistent_empty(
                storage,
                name=f"{name}.scales_qa8",
                shape=(out_features, groups_per_row),
                dtype="bf16",
                alignment=INGOT_PAGE_ALIGN_BYTES,
            )
            b_handle = persistent_empty(
                storage,
                name=f"{name}.biases_qa8",
                shape=(out_features, groups_per_row),
                dtype="bf16",
                alignment=INGOT_PAGE_ALIGN_BYTES,
            )
            return cls(
                name=name,
                in_features=in_features,
                out_features=out_features,
                precision=precision,
                group_size=g,
                s_elems=s_elems,
                weight_handle=w_handle,
                scale_handle=s_handle,
                bias_handle=b_handle,
            )

        raise ValueError(f"Unsupported PreparedLinear precision: {precision}")

    def pack_weights_from_float(self, w_float: np.ndarray) -> dict[str, bytes]:
        """Pack an FP32/FP64 NT ``[N, K]`` matrix into exact Metal 4 payload bytes."""
        arr = np.asarray(w_float, dtype=np.float64)
        if arr.shape != (self.out_features, self.in_features):
            raise ValueError(
                f"Weight {self.name!r} shape {arr.shape} != expected {(self.out_features, self.in_features)}"
            )
        if self.precision is WeightPrecision.BF16:
            bf_f32 = bf16_round(arr.astype(np.float32))
            u16 = (bf_f32.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
            return {self.weight_handle.name: u16.tobytes()}
        if self.precision is WeightPrecision.FP16:
            return {self.weight_handle.name: arr.astype(np.float16).tobytes()}
        if self.precision is WeightPrecision.MXFP4:
            q: MXFP4Tensor = quantize_mxfp4(arr)
            validate_mxfp_padded_stride(
                k_logical=self.in_features,
                bits=4,
                data_row_bytes=q.packed.shape[1],
                scale_row_bytes=q.scales.shape[1],
                has_ue8m0_scale_plane=True,
                transpose_right=True,
                packed_data=q.packed,
                scale_data=q.scales,
            )
            assert self.scale_handle is not None
            return {
                self.weight_handle.name: q.packed.tobytes(),
                self.scale_handle.name: q.scales.tobytes(),
            }
        if self.precision is WeightPrecision.INT4_QA8:
            g = self.group_size or 64
            q_qa8: QA8Tensor = quantize_int4_qa8(arr, group_size=g)
            s_u16 = (bf16_round(q_qa8.scales.astype(np.float32)).view(np.uint32) >> np.uint32(16)).astype(np.uint16)
            b_u16 = (bf16_round(q_qa8.biases.astype(np.float32)).view(np.uint32) >> np.uint32(16)).astype(np.uint16)
            assert self.scale_handle is not None and self.bias_handle is not None
            return {
                self.weight_handle.name: q_qa8.packed.tobytes(),
                self.scale_handle.name: s_u16.tobytes(),
                self.bias_handle.name: b_u16.tobytes(),
            }
        raise ValueError(f"Unsupported pack precision: {self.precision}")

    def prepass_scratch_bytes(self, m: int, selector: KernelTacticSelector) -> int:
        """Bytes of temporary scratch needed if the selected tactic requires an activation prepass."""
        tactic = selector.select_linear(
            precision=self.precision.value,
            m=m,
            n=self.out_features,
            k=self.in_features,
        )
        if tactic.prepass_kernel == "act_prescale_half":
            # half[M, K] + float32[M] per-row 2^e scale
            half_bytes = align_up(m * self.in_features * 2, 256)
            scale_bytes = align_up(m * 4, 256)
            return half_bytes + scale_bytes
        if tactic.prepass_kernel == "act_quant_int8_g64":
            a_stride = align_up(self.in_features, 128)
            i8_bytes = align_up(m * a_stride, 256)
            scale_bytes = align_up(m * (self.in_features // 64) * 2, 256)
            return i8_bytes + scale_bytes
        return 0

    def record(
        self,
        *,
        recorder: ProgramRecorder,
        selector: KernelTacticSelector,
        m: int,
        input_binding: SymbolicArgBinding,
        output_binding: SymbolicArgBinding,
        prepass_scratch_binding: SymbolicArgBinding | None = None,
        barrier_before: BarrierKind = BarrierKind.DEVICE_FLUSH,
        label_prefix: str = "",
    ) -> LinearDispatchInfo:
        """Record symbolic Metal 4 dispatch(es) for ``Y[M, N] = X[M, K] @ W[N, K]^T``."""
        tactic = selector.select_linear(
            precision=self.precision.value,
            m=m,
            n=self.out_features,
            k=self.in_features,
        )
        lbl = f"{label_prefix}{self.name}"
        prepass_op: int | None = None
        needed_scratch = self.prepass_scratch_bytes(m, selector)

        # Optional activation pre-pass (e.g. per-row 2^e bfloat -> half for MXFP4 prefill).
        if tactic.prepass_kernel is not None:
            if prepass_scratch_binding is None or prepass_scratch_binding.allocation_id is None:
                raise ValueError(
                    f"Linear {lbl!r} tactic {tactic.entry_point!r} requires prepass_scratch_binding"
                )
            assert tactic.prepass_entry_point is not None
            assert tactic.prepass_grid is not None and tactic.prepass_tg is not None

            half_bytes = align_up(m * self.in_features * 2, 256)
            act_out_b = SymbolicArgBinding.buffer(
                1,
                prepass_scratch_binding.allocation_id,
                prepass_scratch_binding.byte_offset,
                label=f"{lbl}.prepass_act",
            )
            scale_out_b = SymbolicArgBinding.buffer(
                2,
                prepass_scratch_binding.allocation_id,
                prepass_scratch_binding.byte_offset + half_bytes,
                label=f"{lbl}.prepass_row_scale",
            )
            prepass_params = _pack_act_prep_params(
                m=m,
                k=self.in_features,
                in_stride=self.in_features,
                out_stride=self.in_features,
                scale_stride=1,
                group_size=0,
            )
            prepass_op = recorder.dispatch(
                kernel_name=tactic.prepass_kernel,
                entry_point=tactic.prepass_entry_point,
                grid=tactic.prepass_grid,
                tg=tactic.prepass_tg,
                bindings=(
                    SymbolicArgBinding.buffer(
                        0,
                        input_binding.allocation_id or 0,
                        input_binding.byte_offset,
                        label=input_binding.label or "x_bf16",
                    ),
                    act_out_b,
                    scale_out_b,
                ),
                barrier_before=barrier_before,
                params_bytes=prepass_params,
                label=f"{lbl}.prescale",
            )
            mm_barrier = BarrierKind.DEVICE_FLUSH
        else:
            mm_barrier = barrier_before

        # Primary GEMM / QMV dispatch.
        if self.precision in (WeightPrecision.BF16, WeightPrecision.FP16):
            params = _pack_gemm_params(
                m=m,
                n=self.out_features,
                k=self.in_features,
                a_stride=self.in_features,
                b_stride=self.s_elems,
                c_stride=self.out_features,
            )
            bindings = (
                SymbolicArgBinding.buffer(0, input_binding.allocation_id or 0, input_binding.byte_offset, label="A"),
                SymbolicArgBinding.buffer(1, self.weight_handle.allocation_id, 0, label="B"),
                SymbolicArgBinding.buffer(2, output_binding.allocation_id or 0, output_binding.byte_offset, label="C"),
            )
        elif self.precision is WeightPrecision.MXFP4:
            assert self.scale_handle is not None
            scale_stride = self.s_elems // 32
            if tactic.kernel_name == "qmv4_mxfp4":
                params = _pack_qmv_params(
                    m=m,
                    n=self.out_features,
                    k=self.in_features,
                    a_stride=self.in_features,
                    b_stride=self.s_elems,
                    c_stride=self.out_features,
                    b_scale_stride=scale_stride,
                    group_size=32,
                )
                bindings = (
                    SymbolicArgBinding.buffer(0, input_binding.allocation_id or 0, input_binding.byte_offset, label="A_bf16"),
                    SymbolicArgBinding.buffer(1, self.weight_handle.allocation_id, 0, label="B_mxfp4"),
                    SymbolicArgBinding.buffer(2, self.scale_handle.allocation_id, 0, label="B_ue8m0"),
                    SymbolicArgBinding.buffer(3, output_binding.allocation_id or 0, output_binding.byte_offset, label="C_bf16"),
                )
            else:
                assert prepass_scratch_binding is not None and prepass_scratch_binding.allocation_id is not None
                half_bytes = align_up(m * self.in_features * 2, 256)
                params = _pack_gemm_params(
                    m=m,
                    n=self.out_features,
                    k=self.in_features,
                    a_stride=self.in_features,
                    b_stride=self.s_elems,
                    c_stride=self.out_features,
                    a_scale_stride=1,
                    b_scale_stride=scale_stride,
                )
                bindings = (
                    SymbolicArgBinding.buffer(
                        0,
                        prepass_scratch_binding.allocation_id,
                        prepass_scratch_binding.byte_offset,
                        label="A_half_prescaled",
                    ),
                    SymbolicArgBinding.buffer(
                        1,
                        prepass_scratch_binding.allocation_id,
                        prepass_scratch_binding.byte_offset + half_bytes,
                        label="A_row_scale_f32",
                    ),
                    SymbolicArgBinding.buffer(2, self.weight_handle.allocation_id, 0, label="B_mxfp4"),
                    SymbolicArgBinding.buffer(3, self.scale_handle.allocation_id, 0, label="B_ue8m0"),
                    SymbolicArgBinding.buffer(4, output_binding.allocation_id or 0, output_binding.byte_offset, label="C_bf16"),
                )
        elif self.precision is WeightPrecision.INT4_QA8:
            assert self.scale_handle is not None and self.bias_handle is not None
            g = self.group_size or 64
            groups_per_row = self.s_elems // g
            if tactic.kernel_name == "qmv4_qa8":
                params = _pack_qmv_params(
                    m=m,
                    n=self.out_features,
                    k=self.in_features,
                    a_stride=self.in_features,
                    b_stride=self.s_elems,
                    c_stride=self.out_features,
                    b_scale_stride=groups_per_row,
                    group_size=g,
                )
            else:
                params = _pack_qa8_params(
                    m=m,
                    n=self.out_features,
                    k=self.in_features,
                    a_stride=self.in_features,
                    b_stride=self.s_elems,
                    c_stride=self.out_features,
                    group_size=g,
                )
            bindings = (
                SymbolicArgBinding.buffer(0, input_binding.allocation_id or 0, input_binding.byte_offset, label="A_bf16"),
                SymbolicArgBinding.buffer(1, self.weight_handle.allocation_id, 0, label="B_qa8"),
                SymbolicArgBinding.buffer(2, self.scale_handle.allocation_id, 0, label="B_scales"),
                SymbolicArgBinding.buffer(3, self.bias_handle.allocation_id, 0, label="B_biases_shifted"),
                SymbolicArgBinding.buffer(4, output_binding.allocation_id or 0, output_binding.byte_offset, label="C_bf16"),
            )
        else:
            raise ValueError(f"Unsupported precision: {self.precision}")

        mm_op = recorder.dispatch(
            kernel_name=tactic.kernel_name,
            entry_point=tactic.entry_point,
            grid=tactic.grid,
            tg=tactic.tg,
            bindings=bindings,
            barrier_before=mm_barrier,
            params_bytes=params,
            label=lbl,
        )
        return LinearDispatchInfo(
            prepass_op_index=prepass_op,
            matmul_op_index=mm_op,
            tactic=tactic,
            scratch_bytes_needed=needed_scratch,
        )


__all__ = ["LinearDispatchInfo", "PreparedLinear"]
