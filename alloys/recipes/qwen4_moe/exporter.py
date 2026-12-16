"""Real Metal 4 GPU exporter & zero-JIT runner for Rung 2 ``Qwen/Qwen4-35B-A3B`` + DUO sidecars.

Exports signed 16 KiB-aligned ``.safetensors`` ``ingot`` cores across all 4 Rung 2 arms
(``pqa8``, ``mxfp4``, ``nvfp4``, ``bf16``) with:
1. Native wiring of ``grain``'s Week 4 MSL 4.1 hybrid & sidecar kernels whenever registered
   in ``grain.KERNEL_CATALOG``:
   - ``gdn_decode_step_fp32`` / ``gdn_prefill_chunk_fp32`` (strictly FP32 ``S_t`` in
     ``ContinuationPool``, immutable null row 0)
   - ``qsa_decode_{bf16,fp8,4o6}_d256`` / ``qsa_extend_{bf16,4o6}_d256`` (``D=256``, ``4o6kv``,
     sparse top-k page index, fused output sigmoid gate ``#206``)
   - ``hc_4stream_pre_bf16`` / ``hc_4stream_post_bf16`` (4-stream Hyper-Connections)
   - ``ple_gather_bf16`` / ``ple_gather_mxfp4`` (layer-2 PLE)
   - ``subspace_steer_bf16`` + fused ``subspace_steer_residual_rmsnorm_bf16``
     (``jmni-cortex`` / ``WARMIND`` DUO sidecars with bit-exact ``s == 0.0`` copy and
     uncapped scalar ``strength >= 0``)
2. Full `#505` ``CoreParameter`` contract declaration
   (``name="steering_scale", default=0.0, min=0.0, max=1.0, affects_prefix_cache=True``)
   bound via ``VALUE_SOURCE_CORE_PARAMETER = 43``.
3. ``0x7FC0_DEAD`` poisoned-scratch bit-exact replay verification, null-row-0 immutability,
   and C1 decode + fused ``subspace_steer_residual_rmsnorm_bf16`` overhead benchmarking.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import struct
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import grain
import numpy as np
import superalloy_crucible as crucible
import torch

from alloys.recipes._types import INGOT_PAGE_ALIGN_BYTES, align_up
from alloys.recipes.gpt_oss.reference import pack_gpt_oss_mxfp4_experts
from alloys.recipes.qwen3_dense.exporter import (
    DEFAULT_CHAT_TEMPLATE_JINJA,
    _build_default_tokenizer_json,
    _bundle_op_to_replay_op,
    _dispatch_op,
    _ParamArena,
    _preprocess_msl_source,
    f32_to_bf16_u16,
    load_hf_frontend_assets,
    pad_to_16k,
)
from alloys.recipes.qwen4_moe.reference import (
    DuoLayerSteering,
    DuoSteeringSidecar,
    Qwen4GdnBlockWeights,
    Qwen4MoEFFNWeights,
    Qwen4MoeModelReference,
    Qwen4MoeModelWeights,
    Qwen4QsaBlockWeights,
    load_duo_sidecar_safetensors,
    make_seeded_qwen4_moe_reference,
)
from alloys.recipes.qwen4_moe.spec import (
    QWEN4_35B_A3B_DEFAULT_SAMPLING,
    QWEN4_35B_A3B_GEOMETRY,
    QWEN4_MOE_RECIPE,
    QWEN4_STEERING_SCALE_CORE_PARAM,
    RUNG2_COMPLETION_TOKEN_CAPACITY_T,
    RUNG2_MAX_ACTIVE,
    RUNG2_PREFILL_CHUNK_SIZE,
    VALUE_SOURCE_CORE_PARAMETER,
    CoreParameterSpec,
    Qwen4MoeConfig,
    build_qwen4_continuation_layout,
    qwen4_kv_unit_bytes,
)
from alloys.recipes.qwen4_moe.validation import validate_qwen4_moe_config
from alloys.reference.quant_math import (
    dequantize_fp8_e4m3,
    quantize_fp4_e2m1,
    quantize_fp8_e4m3,
    quantize_mxfp4,
    quantize_pqa8,
)

REQUIRED_QWEN4_WEEK4_GRAIN_KERNELS: tuple[str, ...] = (
    "gdn_recurrence",
    "qsa_attention",
    "hc_mixer",
    "ple_gather",
    "subspace_steer",
    "router_topk",
    "fc2_scatter",
)


def has_qwen4_week4_grain_kernels(*, arm_name: str = "bf16") -> bool:
    """Return True iff every Week 4 hybrid/sidecar kernel is registered in ``grain.KERNEL_CATALOG``."""
    required = list(REQUIRED_QWEN4_WEEK4_GRAIN_KERNELS)
    if arm_name == "mxfp4":
        required.append("moe_mxfp4")
    elif arm_name == "pqa8":
        required.extend(["moe_w4a8_longk", "act_quant_int8_per_row"])
    elif arm_name == "nvfp4":
        required.append("nvfp4_w4a16")
    return all(k in grain.KERNEL_CATALOG for k in required)


# ---------------------------------------------------------------------------
# Thin MSL 4.1 Qwen4 glue kernels compiled into the same fat `MTL4Archive`
# alongside `grain`'s Week 4 kernels:
#   - BF16 decode/prefill GEMV/GEMM helpers & FP32->BF16 casts
#   - 4-stream HC broadcast / PLE add / mean stream collapse
#   - GDN q/k L2-norm + sigmoid(a+3)/sigmoid(b)/silu(z) prep + y*z gate
#   - Interleaved SwiGLU (silu(gate) * up) + shared expert sigmoid-gate add
#   - GPU-indexed BF16 & lossless block-16 NVFP4 3D MoE expert GEMM
# ---------------------------------------------------------------------------

QWEN4_GLUE_MSL: str = r"""
#include <metal_stdlib>
#include "grain/common.h"
#include "grain/packed_numeric.h"
#include "grain/abi/linear.h"
#include "grain/abi/moe.h"

using namespace metal;

struct Qwen4GemmParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t A_stride;
    uint32_t B_stride;
    uint32_t C_stride;
    uint32_t _pad0;
    uint32_t _pad1;
};
static_assert(sizeof(Qwen4GemmParams) == 32, "Qwen4GemmParams must be 32 bytes");

struct Qwen4StreamParams {
    uint32_t M;
    uint32_t S;
    uint32_t H;
    uint32_t _pad0;
};
static_assert(sizeof(Qwen4StreamParams) == 16, "Qwen4StreamParams must be 16 bytes");

struct Qwen4GdnPrepParams {
    uint32_t M;
    uint32_t num_heads;
    uint32_t d_k;
    uint32_t d_v;
    uint32_t qkv_stride;
    float    decay_bias;
    uint32_t _pad0;
    uint32_t _pad1;
};
static_assert(sizeof(Qwen4GdnPrepParams) == 32, "Qwen4GdnPrepParams must be 32 bytes");

struct Qwen4SwigluParams {
    uint32_t M;
    uint32_t I;
    uint32_t _pad0;
    uint32_t _pad1;
};
static_assert(sizeof(Qwen4SwigluParams) == 16, "Qwen4SwigluParams must be 16 bytes");

struct Qwen4MoeNvfp4Params {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t A_stride;
    uint32_t B_stride;
    uint32_t B_scale_stride;
    uint32_t C_stride;
    uint32_t num_experts;
    uint32_t top_k;
    float    global_scale;
    uint32_t _pad0;
    uint32_t _pad1;
};
static_assert(sizeof(Qwen4MoeNvfp4Params) == 48, "Qwen4MoeNvfp4Params must be 48 bytes");

// Vectorized BF16 GEMV (1 output row per simdgroup, 4 simdgroups/TG).
// Dispatch: grid = (div_ceil(N, 4), M, 1), tg = (128, 1, 1)
template <bool OutBF16>
[[kernel]] void qwen4_gemv_bf16_impl(
    device const bfloat* A_ptr       [[buffer(0)]],
    device const bfloat* B_ptr       [[buffer(1)]],
    device uchar* C_raw              [[buffer(2)]],
    constant Qwen4GemmParams& p      [[buffer(3)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint n = tgid.x * 4u + simd_id;
    const uint m = tgid.y;
    if (n >= p.N || m >= p.M) {
        return;
    }
    const ulong a_row = grain_offset_2d(m, p.A_stride, 0u);
    const ulong b_row = grain_offset_2d(n, p.B_stride, 0u);
    const uint nvec8 = p.K >> 3u;
    const device bfloat4* a4 = reinterpret_cast<device const bfloat4*>(A_ptr + a_row);
    const device bfloat4* b4 = reinterpret_cast<device const bfloat4*>(B_ptr + b_row);
    float4 acc = float4(0.0f);
    for (uint v = lane; v < nvec8; v += 32u) {
        const uint idx = v * 2u;
        acc = fma(float4(a4[idx]),      float4(b4[idx]),      acc);
        acc = fma(float4(a4[idx + 1u]), float4(b4[idx + 1u]), acc);
    }
    float sum = (acc.x + acc.y) + (acc.z + acc.w);
    for (uint k = (nvec8 << 3u) + lane; k < p.K; k += 32u) {
        sum = fma(float(A_ptr[a_row + k]), float(B_ptr[b_row + k]), sum);
    }
    const float total = simd_sum(sum);
    if (lane == 0u) {
        const ulong c_off = grain_offset_2d(m, p.C_stride, n);
        if constexpr (OutBF16) {
            reinterpret_cast<device bfloat*>(C_raw)[c_off] = bfloat(total);
        } else {
            reinterpret_cast<device float*>(C_raw)[c_off] = total;
        }
    }
}

template [[host_name("qwen4_gemv_bf16_f32")]] kernel void qwen4_gemv_bf16_impl<false>(
    device const bfloat*, device const bfloat*, device uchar*, constant Qwen4GemmParams&, uint2, uint, uint);
template [[host_name("qwen4_gemv_bf16_bf16")]] kernel void qwen4_gemv_bf16_impl<true>(
    device const bfloat*, device const bfloat*, device uchar*, constant Qwen4GemmParams&, uint2, uint, uint);

// Cast FP32 [M, N] -> BF16 [M, N].
// Dispatch: grid = (div_ceil(N, 256), M, 1), tg = (256, 1, 1)
[[kernel]] void qwen4_cast_f32_to_bf16(
    device const float* src          [[buffer(0)]],
    device bfloat* dst               [[buffer(1)]],
    constant Qwen4SwigluParams& p    [[buffer(2)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    const uint n = gid.x;
    const uint m = gid.y;
    if (m >= p.M || n >= p.I) {
        return;
    }
    const ulong off = grain_offset_2d(m, p.I, n);
    dst[off] = bfloat(src[off]);
}

// Broadcast [M, H] -> [M, S, H] streams.
// Dispatch: grid = (div_ceil(H, 256), M, 1), tg = (256, 1, 1)
[[kernel]] void qwen4_broadcast_streams_bf16(
    device const bfloat* src         [[buffer(0)]],
    device bfloat* streams           [[buffer(1)]],
    constant Qwen4StreamParams& p    [[buffer(2)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    const uint h = gid.x;
    const uint m = gid.y;
    if (m >= p.M || h >= p.H) {
        return;
    }
    const bfloat v = src[grain_offset_2d(m, p.H, h)];
    const ulong base = ulong(m) * ulong(p.S) * ulong(p.H) + ulong(h);
    for (uint s = 0u; s < p.S; ++s) {
        streams[base + ulong(s) * ulong(p.H)] = v;
    }
}

// Add [M, H] vector (e.g. layer-2 PLE) into every stream of [M, S, H].
// Dispatch: grid = (div_ceil(H, 256), M, 1), tg = (256, 1, 1)
[[kernel]] void qwen4_add_vec_to_streams_bf16(
    device bfloat* streams           [[buffer(0)]],
    device const bfloat* vec         [[buffer(1)]],
    constant Qwen4StreamParams& p    [[buffer(2)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    const uint h = gid.x;
    const uint m = gid.y;
    if (m >= p.M || h >= p.H) {
        return;
    }
    const float dv = float(vec[grain_offset_2d(m, p.H, h)]);
    const ulong base = ulong(m) * ulong(p.S) * ulong(p.H) + ulong(h);
    for (uint s = 0u; s < p.S; ++s) {
        const ulong idx = base + ulong(s) * ulong(p.H);
        streams[idx] = bfloat(float(streams[idx]) + dv);
    }
}

// Collapse [M, S, H] streams via arithmetic mean -> [M, H].
// Dispatch: grid = (div_ceil(H, 256), M, 1), tg = (256, 1, 1)
[[kernel]] void qwen4_collapse_streams_mean_bf16(
    device const bfloat* streams     [[buffer(0)]],
    device bfloat* dst               [[buffer(1)]],
    constant Qwen4StreamParams& p    [[buffer(2)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    const uint h = gid.x;
    const uint m = gid.y;
    if (m >= p.M || h >= p.H) {
        return;
    }
    const ulong base = ulong(m) * ulong(p.S) * ulong(p.H) + ulong(h);
    float acc = 0.0f;
    for (uint s = 0u; s < p.S; ++s) {
        acc += float(streams[base + ulong(s) * ulong(p.H)]);
    }
    dst[grain_offset_2d(m, p.H, h)] = bfloat(acc / float(p.S));
}

// GDN prep: split QKV -> L2-normalized Q & K, copy V, compute alpha = sigmoid(a + bias) & beta = sigmoid(b).
// Dispatch: grid = (num_heads, M, 1), tg = (32, 1, 1) (1 simdgroup per (m, head))
[[kernel]] void qwen4_gdn_prep(
    device const bfloat* qkv         [[buffer(0)]],
    device const float* a_raw        [[buffer(1)]],
    device const float* b_raw        [[buffer(2)]],
    device bfloat* Q_out             [[buffer(3)]],
    device bfloat* K_out             [[buffer(4)]],
    device bfloat* V_out             [[buffer(5)]],
    device float* alpha_out          [[buffer(6)]],
    device float* beta_out           [[buffer(7)]],
    constant Qwen4GdnPrepParams& p   [[buffer(8)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x;
    const uint m = tgid.y;
    if (m >= p.M || h >= p.num_heads) {
        return;
    }
    const uint dk = p.d_k;
    const uint dv = p.d_v;
    const uint q_off_in = h * dk;
    const uint k_off_in = p.num_heads * dk + h * dk;
    const uint v_off_in = 2u * p.num_heads * dk + h * dv;
    const ulong row_in = grain_offset_2d(m, p.qkv_stride, 0u);

    float q_sq = 0.0f;
    float k_sq = 0.0f;
    for (uint d = lane; d < dk; d += 32u) {
        const float qv = float(qkv[row_in + q_off_in + d]);
        const float kv = float(qkv[row_in + k_off_in + d]);
        q_sq = fma(qv, qv, q_sq);
        k_sq = fma(kv, kv, k_sq);
    }
    const float q_inv = 1.0f / (sqrt(simd_sum(q_sq)) + 1e-6f);
    const float k_inv = 1.0f / (sqrt(simd_sum(k_sq)) + 1e-6f);

    const ulong qk_row_out = grain_offset_2d(m, p.num_heads * dk, h * dk);
    for (uint d = lane; d < dk; d += 32u) {
        Q_out[qk_row_out + d] = bfloat(float(qkv[row_in + q_off_in + d]) * q_inv);
        K_out[qk_row_out + d] = bfloat(float(qkv[row_in + k_off_in + d]) * k_inv);
    }
    const ulong v_row_out = grain_offset_2d(m, p.num_heads * dv, h * dv);
    for (uint d = lane; d < dv; d += 32u) {
        V_out[v_row_out + d] = qkv[row_in + v_off_in + d];
    }
    if (lane == 0u) {
        const ulong g_idx = grain_offset_2d(m, p.num_heads, h);
        const float a = a_raw[g_idx] + p.decay_bias;
        const float b = b_raw[g_idx];
        alpha_out[g_idx] = 1.0f / (1.0f + exp(-a));
        beta_out[g_idx] = 1.0f / (1.0f + exp(-b));
    }
}

// Elementwise y[i] = bfloat(float(y[i]) * silu(float(z[i]))).
// Dispatch: grid = (div_ceil(I, 256), M, 1), tg = (256, 1, 1)
[[kernel]] void qwen4_mul_silu_bf16(
    device bfloat* y                 [[buffer(0)]],
    device const bfloat* z           [[buffer(1)]],
    constant Qwen4SwigluParams& p    [[buffer(2)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint m = gid.y;
    if (m >= p.M || c >= p.I) {
        return;
    }
    const ulong off = grain_offset_2d(m, p.I, c);
    const float zv = float(z[off]);
    const float sz = zv / (1.0f + exp(-zv));
    y[off] = bfloat(float(y[off]) * sz);
}

// Interleaved SwiGLU over FP32 [M, 2*I] ([g0, u0, g1, u1, ...]) -> BF16 [M, I]: silu(g) * u.
// Dispatch: grid = (div_ceil(I, 256), M, 1), tg = (256, 1, 1)
[[kernel]] void qwen4_swiglu_interleaved_f32_to_bf16(
    device const float* gate_up      [[buffer(0)]],
    device bfloat* out               [[buffer(1)]],
    constant Qwen4SwigluParams& p    [[buffer(2)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    const uint i = gid.x;
    const uint m = gid.y;
    if (m >= p.M || i >= p.I) {
        return;
    }
    const ulong in_base = grain_offset_2d(m, 2u * p.I, 2u * i);
    const float g = gate_up[in_base];
    const float u = gate_up[in_base + 1ull];
    const float act = (g / (1.0f + exp(-g))) * u;
    out[grain_offset_2d(m, p.I, i)] = bfloat(act);
}

// Shared expert gated accumulate: dst[m, h] = bfloat(float(dst[m, h]) + sigmoid(gate[m]) * float(sh[m, h])).
// Dispatch: grid = (div_ceil(H, 256), M, 1), tg = (256, 1, 1)
[[kernel]] void qwen4_add_shared_expert_bf16(
    device bfloat* dst               [[buffer(0)]],
    device const bfloat* sh          [[buffer(1)]],
    device const float* sh_gate_raw  [[buffer(2)]],
    constant Qwen4SwigluParams& p    [[buffer(3)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    const uint h = gid.x;
    const uint m = gid.y;
    if (m >= p.M || h >= p.I) {
        return;
    }
    const float g = 1.0f / (1.0f + exp(-sh_gate_raw[m]));
    const ulong off = grain_offset_2d(m, p.I, h);
    dst[off] = bfloat(float(dst[off]) + g * float(sh[off]));
}

// GPU-indexed BF16 MoE GEMM over contiguous [E, N, K] BF16 expert slabs (exact BF16 arm).
// Dispatch: grid = (div_ceil(N, 4), M * top_k, 1), tg = (128, 1, 1)
[[kernel]] void qwen4_moe_bf16_gemm(
    device const bfloat* A           [[buffer(0)]],
    device const bfloat* W_bf16      [[buffer(1)]],
    device const int* expert_ids     [[buffer(2)]],
    device const int* a_row_map      [[buffer(3)]],
    device float* C_out              [[buffer(4)]],
    constant GrainMoeGemmParams& p   [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint n = tgid.x * 4u + simd_id;
    const uint r = tgid.y;
    const uint total_rows = p.M * p.top_k;
    if (n >= p.N || r >= total_rows) {
        return;
    }
    const int e_i = expert_ids[r];
    const int a_row_i = a_row_map[r];
    if (e_i < 0 || uint(e_i) >= p.num_experts || a_row_i < 0) {
        if (lane == 0u) {
            C_out[grain_offset_2d(r, p.C_stride, n)] = 0.0f;
        }
        return;
    }
    const ulong expert_row = ulong(uint(e_i)) * ulong(p.N) + ulong(n);
    const ulong a_base = grain_offset_2d(uint(a_row_i), p.A_stride, 0u);
    const ulong b_base = expert_row * ulong(p.B_stride);
    const uint nvec8 = p.K >> 3u;
    const device bfloat4* a4 = reinterpret_cast<device const bfloat4*>(A + a_base);
    const device bfloat4* b4 = reinterpret_cast<device const bfloat4*>(W_bf16 + b_base);
    float4 acc = float4(0.0f);
    for (uint v = lane; v < nvec8; v += 32u) {
        const uint idx = v * 2u;
        acc = fma(float4(a4[idx]),      float4(b4[idx]),      acc);
        acc = fma(float4(a4[idx + 1u]), float4(b4[idx + 1u]), acc);
    }
    float sum = (acc.x + acc.y) + (acc.z + acc.w);
    for (uint k = (nvec8 << 3u) + lane; k < p.K; k += 32u) {
        sum = fma(float(A[a_base + k]), float(W_bf16[b_base + k]), sum);
    }
    const float total = simd_sum(sum);
    if (lane == 0u) {
        C_out[grain_offset_2d(r, p.C_stride, n)] = total;
    }
}

// GPU-indexed lossless NVFP4 (block-16 E2M1 + E4M3 + FP32 global_scale) 3D MoE GEMM.
// Never converts NVFP4 to integer affine: uses zero-LUT `grain_unpack_4o6_4` directly!
// Dispatch: grid = (div_ceil(N, 4), M * top_k, 1), tg = (128, 1, 1)
[[kernel]] void qwen4_moe_nvfp4_gemm(
    device const bfloat* A           [[buffer(0)]],
    device const uchar* W_packed     [[buffer(1)]],
    device const uchar* W_scales     [[buffer(2)]],
    device const int* expert_ids     [[buffer(3)]],
    device const int* a_row_map      [[buffer(4)]],
    device float* C_out              [[buffer(5)]],
    constant Qwen4MoeNvfp4Params& p  [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint n = tgid.x * 4u + simd_id;
    const uint r = tgid.y;
    const uint total_rows = p.M * p.top_k;
    if (n >= p.N || r >= total_rows) {
        return;
    }
    const int e_i = expert_ids[r];
    const int a_row_i = a_row_map[r];
    if (e_i < 0 || uint(e_i) >= p.num_experts || a_row_i < 0) {
        if (lane == 0u) {
            C_out[grain_offset_2d(r, p.C_stride, n)] = 0.0f;
        }
        return;
    }

    const uint num_blocks32 = p.K / 32u;
    const ulong expert_row = ulong(uint(e_i)) * ulong(p.N) + ulong(n);
    const ulong b_row_base = expert_row * ulong(p.B_stride >> 1u);
    const ulong s_row_base = expert_row * ulong(p.B_scale_stride);
    const uint a_row = uint(a_row_i);

    float4 acc4 = float4(0.0f);
    for (uint blk = lane; blk < num_blocks32; blk += 32u) {
        const ulong w_off = b_row_base + ulong(blk) * 16ull;
        const uint4 raw = *reinterpret_cast<device const uint4*>(W_packed + w_off);
        const uchar sc0 = W_scales[s_row_base + 2ull * ulong(blk)];
        const uchar sc1 = W_scales[s_row_base + 2ull * ulong(blk) + 1ull];

        const float4 w0 = grain_unpack_4o6_4(ushort(raw.x), sc0);
        const float4 w1 = grain_unpack_4o6_4(ushort(raw.x >> 16u), sc0);
        const float4 w2 = grain_unpack_4o6_4(ushort(raw.y), sc0);
        const float4 w3 = grain_unpack_4o6_4(ushort(raw.y >> 16u), sc0);
        const float4 w4 = grain_unpack_4o6_4(ushort(raw.z), sc1);
        const float4 w5 = grain_unpack_4o6_4(ushort(raw.z >> 16u), sc1);
        const float4 w6 = grain_unpack_4o6_4(ushort(raw.w), sc1);
        const float4 w7 = grain_unpack_4o6_4(ushort(raw.w >> 16u), sc1);

        const device bfloat4* x4 = reinterpret_cast<device const bfloat4*>(
            A + grain_offset_2d(a_row, p.A_stride, blk * 32u));
        acc4 = fma(float4(x4[0]), w0, acc4);
        acc4 = fma(float4(x4[1]), w1, acc4);
        acc4 = fma(float4(x4[2]), w2, acc4);
        acc4 = fma(float4(x4[3]), w3, acc4);
        acc4 = fma(float4(x4[4]), w4, acc4);
        acc4 = fma(float4(x4[5]), w5, acc4);
        acc4 = fma(float4(x4[6]), w6, acc4);
        acc4 = fma(float4(x4[7]), w7, acc4);
    }

    const float lane_sum = (acc4.x + acc4.y) + (acc4.z + acc4.w);
    const float total = simd_sum(lane_sum) * p.global_scale;
    if (lane == 0u) {
        C_out[grain_offset_2d(r, p.C_stride, n)] = total;
    }
}
"""


def _pack_qwen4_gemm_params(
    m: int, n: int, k: int, a_stride: int, b_stride: int, c_stride: int
) -> bytes:
    return struct.pack("<8I", int(m), int(n), int(k), int(a_stride), int(b_stride), int(c_stride), 0, 0)


def _pack_qwen4_stream_params(m: int, s: int, h: int) -> bytes:
    return struct.pack("<4I", int(m), int(s), int(h), 0)


def _pack_qwen4_gdn_prep_params(
    m: int, num_heads: int, d_k: int, d_v: int, qkv_stride: int, decay_bias: float
) -> bytes:
    return struct.pack(
        "<5If2I", int(m), int(num_heads), int(d_k), int(d_v), int(qkv_stride), float(decay_bias), 0, 0
    )


def _pack_qwen4_swiglu_params(m: int, i_dim: int) -> bytes:
    return struct.pack("<4I", int(m), int(i_dim), 0, 0)


def _pack_qwen4_moe_nvfp4_params(
    m: int,
    n: int,
    k: int,
    a_stride: int,
    b_stride: int,
    b_scale_stride: int,
    c_stride: int,
    num_experts: int,
    top_k: int,
    global_scale: float,
) -> bytes:
    return struct.pack(
        "<9If2I",
        int(m),
        int(n),
        int(k),
        int(a_stride),
        int(b_stride),
        int(b_scale_stride),
        int(c_stride),
        int(num_experts),
        int(top_k),
        float(global_scale),
        0,
        0,
    )


def _resolve_qwen4_kv_suffix(arm_name: str, kv_precision: str = "auto") -> str:
    key = str(kv_precision).strip().lower()
    if key == "auto":
        return "bf16" if arm_name == "bf16" else "4o6"
    if key == "bf16":
        return "bf16"
    if key in ("fp8", "fp8_e4m3"):
        return "fp8"
    if key in ("4o6", "4o6kv"):
        return "4o6"
    raise ValueError(
        f"Unsupported kv_precision {kv_precision!r}; expected one of 'auto', 'bf16', 'fp8', '4o6'"
    )


def _pack_nvfp4_3d(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Lossless block-16 NVFP4 packer for 3D ``[E, N, K]`` MoE slabs (NEVER affine)."""
    try:
        mod = importlib.import_module("smelt.preparation.loaders.nvfp4_modelopt")
        fn = getattr(mod, "pack_nvfp4", None)
        if callable(fn):
            res = fn(arr)
            return (
                np.ascontiguousarray(res.packed, dtype=np.uint8),
                np.ascontiguousarray(res.scales, dtype=np.uint8),
                float(res.global_scale),
            )
    except ModuleNotFoundError:
        pass

    # Pure-NumPy fallback using alloys.reference.quant_math
    w = np.asarray(arr, dtype=np.float64)
    e_cnt, n_out, k_in = w.shape
    s_elems = align_up(k_in, 256)
    scale_stride = s_elems // 16
    amax_all = float(np.max(np.abs(w)))
    if amax_all == 0.0:
        return (
            np.zeros((e_cnt, n_out, s_elems // 2), dtype=np.uint8),
            np.zeros((e_cnt, n_out, scale_stride), dtype=np.uint8),
            0.0,
        )
    global_scale = float(np.float32(amax_all / (6.0 * 448.0))) or (amax_all / (6.0 * 448.0))
    padded = np.zeros((e_cnt, n_out, s_elems), dtype=np.float64)
    padded[:, :, :k_in] = w
    blocks = padded.reshape(e_cnt, n_out, scale_stride, 16)
    blk_amax = np.max(np.abs(blocks), axis=-1)
    scales_u8 = quantize_fp8_e4m3(blk_amax / (6.0 * global_scale))
    if s_elems > k_in:
        scales_u8[:, :, k_in // 16 :] = np.uint8(0)
    scales_f64 = dequantize_fp8_e4m3(scales_u8) * global_scale
    safe_s = np.where(scales_f64 > 0.0, scales_f64, 1.0)[..., None]
    codes = quantize_fp4_e2m1(np.where(scales_f64[..., None] > 0.0, blocks / safe_s, 0.0)).reshape(
        e_cnt, n_out, s_elems
    )
    if s_elems > k_in:
        codes[:, :, k_in:] = np.uint8(0)
    lo = codes[:, :, 0::2] & np.uint8(0x0F)
    hi = (codes[:, :, 1::2] & np.uint8(0x0F)) << np.uint8(4)
    packed = np.ascontiguousarray(lo | hi, dtype=np.uint8)
    return packed, np.ascontiguousarray(scales_u8, dtype=np.uint8), float(global_scale)


def _interleave_gate_up_3d(gate_proj: torch.Tensor, up_proj: torch.Tensor) -> torch.Tensor:
    """Interleave ``gate_proj [E, I, H]`` and ``up_proj [E, I, H]`` into ``[E, 2*I, H]``."""
    e_cnt, i_dim, h_dim = gate_proj.shape
    out = torch.empty((e_cnt, 2 * i_dim, h_dim), dtype=gate_proj.dtype)
    out[:, 0::2, :] = gate_proj
    out[:, 1::2, :] = up_proj
    return out


def _pack_qwen4_expert_slab(
    weights_3d: torch.Tensor,
    arm_name: str,
) -> tuple[dict[str, bytes], int, int, float]:
    """Pack 3D ``[E, N, K]`` expert slab for ``pqa8`` / ``mxfp4`` / ``nvfp4`` / ``bf16``."""
    arr = weights_3d.detach().cpu().to(torch.float64).numpy()
    e_cnt, n_out, k_in = arr.shape

    if arm_name == "bf16":
        w_b = f32_to_bf16_u16(arr).tobytes()
        return {"w": w_b}, len(w_b), len(w_b) // e_cnt, 1.0

    if arm_name == "mxfp4":
        mx = pack_gpt_oss_mxfp4_experts(arr)
        w_b = np.ascontiguousarray(mx.packed, dtype=np.uint8).tobytes()
        s_b = np.ascontiguousarray(mx.scales, dtype=np.uint8).tobytes()
        tot = len(w_b) + len(s_b)
        return {"w": w_b, "s": s_b}, tot, tot // e_cnt, 1.0

    if arm_name == "pqa8":
        g = 128 if (k_in % 128 == 0) else 64
        q = quantize_pqa8(arr.reshape(e_cnt * n_out, k_in), group_size=g)
        w_b = np.ascontiguousarray(q.q_u4, dtype=np.uint8).tobytes()
        s1_b = np.ascontiguousarray(q.s1, dtype=np.float32).tobytes()
        s2_b = np.ascontiguousarray(q.s2, dtype=np.uint8).tobytes()
        z2_b = np.ascontiguousarray(q.z2, dtype=np.uint8).tobytes()
        tot = len(w_b) + len(s1_b) + len(s2_b) + len(z2_b)
        return {"w": w_b, "s1": s1_b, "s2": s2_b, "z2": z2_b}, tot, tot // e_cnt, 1.0

    if arm_name == "nvfp4":
        packed, scales, g_scale = _pack_nvfp4_3d(arr)
        w_b = packed.tobytes()
        s_b = scales.tobytes()
        tot = len(w_b) + len(s_b)
        return {"w": w_b, "s": s_b}, tot, tot // e_cnt, g_scale

    raise ValueError(f"Unsupported Qwen4 MoE arm: {arm_name!r}")


# ---------------------------------------------------------------------------
# Kernel specs, scratch layout & symbolic Metal 4 program builder
# ---------------------------------------------------------------------------


def _build_qwen4_kernel_specs(
    arm_name: str,
    kv_suffix: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(compile_specs, pipeline_specs)`` wiring all ``grain`` Week 4 + glue MSL kernels."""
    if not has_qwen4_week4_grain_kernels(arm_name=arm_name):
        missing = [
            k
            for k in (
                *REQUIRED_QWEN4_WEEK4_GRAIN_KERNELS,
                *(("moe_mxfp4",) if arm_name == "mxfp4" else ()),
                *(("moe_w4a8_longk", "act_quant_int8_per_row") if arm_name == "pqa8" else ()),
                *(("nvfp4_w4a16",) if arm_name == "nvfp4" else ()),
            )
            if k not in grain.KERNEL_CATALOG
        ]
        raise RuntimeError(
            f"Qwen4 Metal 4 export (arm={arm_name!r}) requires grain Week 4 kernel(s) "
            f"{missing} in grain.KERNEL_CATALOG"
        )

    glue_src = _preprocess_msl_source(QWEN4_GLUE_MSL)
    entries: list[tuple[str, str, int]] = []

    def _add_grain(kname: str, fn_names: list[str], req_tx: int = 0) -> None:
        src = grain.preprocess_msl(grain.kernel_path(kname))
        for fn in fn_names:
            entries.append((fn, src, req_tx))

    # Core dense, norm, gather, RoPE & KV write kernels
    _add_grain("gemm_bf16", ["gemm_bf16_32x32", "gemm_bf16_64x64"], 128)
    _add_grain("rmsnorm", ["rmsnorm_bf16"], 256)
    _add_grain("residual_rmsnorm", ["residual_rmsnorm_bf16"], 256)
    _add_grain("gather_rows", ["gather_rows_bf16"], 256)
    _add_grain("qk_rmsnorm_rope", ["qk_rmsnorm_rope_bf16"], 128)
    _add_grain("paged_kv_write", [f"paged_kv_write_{kv_suffix}"], 128)
    _add_grain("swiglu", ["swiglu_bf16"], 0)

    # Week 4 hybrid & DUO sidecar kernels
    _add_grain("gdn_recurrence", ["gdn_decode_step_fp32", "gdn_prefill_chunk_fp32"], 128)
    qsa_ext_suffix = "bf16" if kv_suffix == "bf16" else "4o6"
    qsa_fns = [f"qsa_decode_{kv_suffix}_d256", f"qsa_extend_{qsa_ext_suffix}_d256"]
    _add_grain("qsa_attention", qsa_fns, 128)
    _add_grain("hc_mixer", ["hc_4stream_pre_bf16", "hc_4stream_post_bf16"], 0)
    ple_fns = ["ple_gather_mxfp4"] if arm_name == "mxfp4" else ["ple_gather_bf16"]
    _add_grain("ple_gather", ple_fns, 0)
    _add_grain(
        "subspace_steer",
        ["subspace_steer_bf16", "subspace_steer_residual_rmsnorm_bf16"],
        256,
    )

    # MoE routing, scatter-add, and arm-specific expert kernels
    _add_grain("router_topk", ["router_topk_f32"], 128)
    _add_grain("fc2_scatter", ["fc2_scatter_add_bf16"], 256)
    if arm_name == "mxfp4":
        _add_grain("moe_mxfp4", ["moe_mxfp4_decode_bm1", "moe_mxfp4_prefill"], 128)
    elif arm_name == "pqa8":
        _add_grain("act_quant_int8_per_row", ["act_quant_int8_per_row"], 256)
        _add_grain("moe_w4a8_longk", ["moe_w4a8_longk_decode", "moe_w4a8_longk_prefill"], 128)

    # Thin Qwen4 glue kernels
    glue_fns = [
        ("qwen4_gemv_bf16_f32", 128),
        ("qwen4_gemv_bf16_bf16", 128),
        ("qwen4_cast_f32_to_bf16", 0),
        ("qwen4_broadcast_streams_bf16", 0),
        ("qwen4_add_vec_to_streams_bf16", 0),
        ("qwen4_collapse_streams_mean_bf16", 0),
        ("qwen4_gdn_prep", 32),
        ("qwen4_mul_silu_bf16", 0),
        ("qwen4_swiglu_interleaved_f32_to_bf16", 0),
        ("qwen4_add_shared_expert_bf16", 0),
    ]
    if arm_name == "bf16":
        glue_fns.append(("qwen4_moe_bf16_gemm", 128))
    elif arm_name == "nvfp4":
        glue_fns.append(("qwen4_moe_nvfp4_gemm", 128))

    for fn, req_tx in glue_fns:
        entries.append((fn, glue_src, req_tx))

    compile_specs: list[dict[str, Any]] = []
    pipeline_specs: list[dict[str, Any]] = []
    for fn, src, req_tx in entries:
        compile_specs.append(
            {
                "name": fn,
                "label": fn,
                "source_utf8": src,
                "include_dir": None,
                "req_threads_x": req_tx,
                "support_icb": False,
            }
        )
        pipeline_specs.append(
            {
                "fn_name": fn,
                "archive_label": fn,
                "req_threads_x": req_tx,
                "support_icb": False,
            }
        )
    return compile_specs, pipeline_specs


def _compute_qwen4_scratch_layout(
    cfg: Qwen4MoeConfig,
    max_m: int,
) -> tuple[dict[str, int], int]:
    """Compute non-overlapping 256-byte-aligned scratch offsets for up to ``max_m`` tokens."""
    H = cfg.hidden_size
    S = cfg.num_hc_streams
    I = cfg.intermediate_size
    I_sh = cfg.shared_expert_intermediate_size
    E = cfg.num_local_experts
    top_k = cfg.num_experts_per_tok
    Q_dim = cfg.q_proj_out_features
    KV_dim = cfg.kv_proj_out_features
    gdn_qkv = cfg.gdn_qkv_out_features
    gdn_k_tot = cfg.gdn_key_total_dim
    gdn_v_tot = cfg.gdn_value_total_dim
    max_rows_moe = max_m * top_k
    max_k_i8 = align_up(max(H, I), 128)
    max_lin_n = max(H, Q_dim, KV_dim, gdn_qkv, gdn_v_tot, I_sh, E)

    cur = 0

    def _alloc(nbytes: int) -> int:
        nonlocal cur
        off = align_up(cur, 256)
        cur = off + align_up(max(nbytes, 256), 256)
        return off

    layout: dict[str, int] = {
        "streams": _alloc(max_m * S * H * 2),
        "branch_in": _alloc(max_m * H * 2),
        "normed": _alloc(max_m * H * 2),
        "ple_vec": _alloc(max_m * H * 2),
        "lin_f32": _alloc(max_m * max_lin_n * 4),
        "attn_out_raw": _alloc(max_m * H * 2),
        "attn_out_steered": _alloc(max_m * H * 2),
        # GDN scratch
        "gdn_qkv": _alloc(max_m * gdn_qkv * 2),
        "gdn_q": _alloc(max_m * gdn_k_tot * 2),
        "gdn_k": _alloc(max_m * gdn_k_tot * 2),
        "gdn_v": _alloc(max_m * gdn_v_tot * 2),
        "gdn_z": _alloc(max_m * gdn_v_tot * 2),
        "gdn_a_raw": _alloc(max_m * cfg.num_gdn_heads * 4),
        "gdn_b_raw": _alloc(max_m * cfg.num_gdn_heads * 4),
        "gdn_alpha": _alloc(max_m * cfg.num_gdn_heads * 4),
        "gdn_beta": _alloc(max_m * cfg.num_gdn_heads * 4),
        "gdn_y": _alloc(max_m * gdn_v_tot * 2),
        # QSA scratch
        "q_bf16": _alloc(max_m * Q_dim * 2),
        "q_gate_bf16": _alloc(max_m * Q_dim * 2),
        "k_bf16": _alloc(max_m * KV_dim * 2),
        "v_bf16": _alloc(max_m * KV_dim * 2),
        "qsa_attn_flat": _alloc(max_m * Q_dim * 2),
        # MoE + Shared expert scratch
        "router_logits": _alloc(max_m * E * 4),
        "moe_expert_ids": _alloc(max_rows_moe * 4),
        "moe_expert_weights": _alloc(max_rows_moe * 4),
        "moe_gate_up_f32": _alloc(max_rows_moe * (2 * I) * 4),
        "moe_act_bf16": _alloc(max_rows_moe * I * 2),
        "moe_fc2_f32": _alloc(max_rows_moe * H * 4),
        "moe_out_bf16": _alloc(max_m * H * 2),
        "sh_gate_bf16": _alloc(max_m * I_sh * 2),
        "sh_up_bf16": _alloc(max_m * I_sh * 2),
        "sh_act_bf16": _alloc(max_m * I_sh * 2),
        "sh_out_bf16": _alloc(max_m * H * 2),
        "sh_gate_scalar": _alloc(max_m * 4),
        "act_i8": _alloc(max_rows_moe * max_k_i8),
        "act_row_scales": _alloc(max_rows_moe * 4),
        # Fused subspace_steer_residual_rmsnorm_bf16 verification/benchmark buffers
        "fused_res": _alloc(max_m * H * 2),
        "fused_norm_out": _alloc(max_m * H * 2),
    }
    return layout, align_up(cur, INGOT_PAGE_ALIGN_BYTES)


def _build_qwen4_transformer_ops(
    *,
    cfg: Qwen4MoeConfig,
    arm_name: str,
    m: int,
    batch_size: int,
    mode: str,  # "decode" | "extend"
    alloc_ids: dict[str, int],
    param_arena: _ParamArena,
    pso_map: dict[str, int],
    scratch_layout: dict[str, int],
    cont_row_bytes: int,
    gdn_state_offsets_f32: dict[int, int],
    num_state_rows: int,
    num_kv_pages: int,
    kv_suffix: str,
    ple_rows: int,
    ple_scale: float,
    nvfp4_global_scales: dict[str, float],
    steered_layer_ranks: dict[int, int],
    steered_layer_has_gain: dict[int, int],
    include_lm_head: bool = True,
    max_pages_per_seq: int = 16,
    qsa_top_k_pages_runtime: int = 0,
    first_op_barrier: int = 0,
) -> list[dict[str, Any]]:
    """Build exact symbolic Metal 4 ``ComputeDispatch`` ops for a full Qwen4 + DUO forward pass."""
    ops: list[dict[str, Any]] = []
    H = cfg.hidden_size
    S = cfg.num_hc_streams
    I = cfg.intermediate_size
    I_sh = cfg.shared_expert_intermediate_size
    E = cfg.num_local_experts
    top_k = cfg.num_experts_per_tok
    Hq = cfg.num_attention_heads
    Hkv = cfg.num_key_value_heads
    D = cfg.head_dim
    Q_dim = cfg.q_proj_out_features
    KV_dim = cfg.kv_proj_out_features
    V = cfg.vocab_size
    param_aid = alloc_ids["params.table"]
    scratch_aid = alloc_ids["scratch_arena"]
    cont_aid = alloc_ids["state.continuation_pool"]
    zero_f32_aid = alloc_ids["zero_f32"]
    zero_bf16_aid = alloc_ids["zero_bf16"]
    sm_scale = 1.0 / math.sqrt(float(D))

    def _p(key: str, raw: bytes) -> tuple[int, int]:
        return param_aid, param_arena.add(key, raw)

    def _emit_bf16_linear(
        w_key: str,
        in_aid: int,
        in_off: int,
        out_aid: int,
        out_off: int,
        n_out: int,
        k_in: int,
        *,
        out_bf16: bool,
        barrier: int = 2,
    ) -> None:
        w_aid = alloc_ids[w_key]
        if m <= 8 or n_out < 32 or k_in < 32:
            fn = "qwen4_gemv_bf16_bf16" if out_bf16 else "qwen4_gemv_bf16_f32"
            p_aid, p_off = _p(
                f"q4gemv_{m}_{n_out}_{k_in}",
                _pack_qwen4_gemm_params(m, n_out, k_in, k_in, k_in, n_out),
            )
            ops.append(
                _dispatch_op(
                    pso_map[fn],
                    ((n_out + 3) // 4, m, 1),
                    (128, 1, 1),
                    [(0, in_aid, in_off), (1, w_aid, 0), (2, out_aid, out_off), (3, p_aid, p_off)],
                    barrier_before=barrier,
                )
            )
        else:
            tile = 64 if (m >= 64 and n_out >= 64) else 32
            tmp_aid = scratch_aid if out_bf16 else out_aid
            tmp_off = scratch_layout["lin_f32"] if out_bf16 else out_off
            gp_aid, gp_off = _p(
                f"gemm_bf16_{m}_{n_out}_{k_in}",
                grain.pack_gemm_params(m, n_out, k_in, k_in, k_in, n_out, 0, 0),
            )
            ops.append(
                _dispatch_op(
                    pso_map[f"gemm_bf16_{tile}x{tile}"],
                    ((n_out + tile - 1) // tile, (m + tile - 1) // tile, 1),
                    (128, 1, 1),
                    [(0, in_aid, in_off), (1, w_aid, 0), (2, tmp_aid, tmp_off), (3, gp_aid, gp_off)],
                    barrier_before=2 if (barrier == 0 and out_bf16) else barrier,
                )
            )
            if out_bf16:
                cp_aid, cp_off = _p(f"cast_{m}_{n_out}", _pack_qwen4_swiglu_params(m, n_out))
                ops.append(
                    _dispatch_op(
                        pso_map["qwen4_cast_f32_to_bf16"],
                        ((n_out + 255) // 256, m, 1),
                        (256, 1, 1),
                        [(0, tmp_aid, tmp_off), (1, out_aid, out_off), (2, cp_aid, cp_off)],
                        barrier_before=2,
                    )
                )

    def _emit_moe_gemm(
        prefix: str,
        in_aid: int,
        in_off: int,
        num_in_rows: int,
        row_map_key: str,
        out_off: int,
        n_out: int,
        k_in: int,
        *,
        barrier: int = 2,
    ) -> None:
        total_rows = m * top_k
        if arm_name == "mxfp4":
            s_elems = align_up(k_in, 256)
            scale_stride = s_elems // 32
            mp_aid, mp_off = _p(
                f"q4_moe_mx_{m}_{n_out}_{k_in}_{E}_{top_k}",
                grain.pack_moe_gemm_params(
                    m, n_out, k_in, k_in, s_elems, scale_stride, n_out, E, top_k, 32, k_in // 32, 0
                ),
            )
            use_decode = m <= 4
            fn = "moe_mxfp4_decode_bm1" if use_decode else "moe_mxfp4_prefill"
            grid = ((n_out + 3) // 4, total_rows, 1) if use_decode else ((n_out + 63) // 64, E, 1)
            ops.append(
                _dispatch_op(
                    pso_map[fn],
                    grid,
                    (128, 1, 1),
                    [
                        (0, in_aid, in_off),
                        (1, alloc_ids[f"{prefix}.w"], 0),
                        (2, alloc_ids[f"{prefix}.s"], 0),
                        (3, zero_bf16_aid, 0),
                        (4, scratch_aid, scratch_layout["moe_expert_ids"]),
                        (5, alloc_ids[row_map_key], 0),
                        (6, scratch_aid, out_off),
                        (7, mp_aid, mp_off),
                    ],
                    barrier_before=barrier,
                )
            )
            return

        if arm_name == "pqa8":
            s_elems = align_up(k_in, 256)
            g = 128 if (k_in % 128 == 0) else 64
            num_g = (k_in + g - 1) // g
            use_decode = m <= 4
            if use_decode:
                mp_aid, mp_off = _p(
                    f"q4_moe_pqa_dec_{m}_{n_out}_{k_in}_{E}_{top_k}_{g}",
                    grain.pack_moe_gemm_params(
                        m, n_out, k_in, k_in, s_elems, num_g, n_out, E, top_k, g, num_g, 0
                    ),
                )
                ops.append(
                    _dispatch_op(
                        pso_map["moe_w4a8_longk_decode"],
                        ((n_out + 3) // 4, total_rows, 1),
                        (128, 1, 1),
                        [
                            (0, in_aid, in_off),
                            (1, alloc_ids[f"{prefix}.w"], 0),
                            (2, alloc_ids[f"{prefix}.s1"], 0),
                            (3, alloc_ids[f"{prefix}.s2"], 0),
                            (4, alloc_ids[f"{prefix}.z2"], 0),
                            (5, zero_bf16_aid, 0),
                            (6, scratch_aid, scratch_layout["moe_expert_ids"]),
                            (7, alloc_ids[row_map_key], 0),
                            (8, scratch_aid, scratch_layout["act_row_scales"]),
                            (9, scratch_aid, out_off),
                            (10, mp_aid, mp_off),
                        ],
                        barrier_before=barrier,
                    )
                )
            else:
                a_stride_i8 = align_up(k_in, 128)
                ap_aid, ap_off = _p(
                    f"q4_act_qi8_{num_in_rows}_{k_in}",
                    grain.pack_act_prep_params(num_in_rows, k_in, k_in, a_stride_i8, 1, 0),
                )
                ops.append(
                    _dispatch_op(
                        pso_map["act_quant_int8_per_row"],
                        (num_in_rows, 1, 1),
                        (256, 1, 1),
                        [
                            (0, in_aid, in_off),
                            (1, scratch_aid, scratch_layout["act_i8"]),
                            (2, scratch_aid, scratch_layout["act_row_scales"]),
                            (3, ap_aid, ap_off),
                        ],
                        barrier_before=barrier,
                    )
                )
                mp_aid, mp_off = _p(
                    f"q4_moe_pqa_pre_{m}_{n_out}_{k_in}_{E}_{top_k}_{g}",
                    grain.pack_moe_gemm_params(
                        m, n_out, k_in, a_stride_i8, s_elems, num_g, n_out, E, top_k, g, num_g, 0
                    ),
                )
                ops.append(
                    _dispatch_op(
                        pso_map["moe_w4a8_longk_prefill"],
                        ((n_out + 63) // 64, E, 1),
                        (128, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["act_i8"]),
                            (1, alloc_ids[f"{prefix}.w"], 0),
                            (2, alloc_ids[f"{prefix}.s1"], 0),
                            (3, alloc_ids[f"{prefix}.s2"], 0),
                            (4, alloc_ids[f"{prefix}.z2"], 0),
                            (5, zero_bf16_aid, 0),
                            (6, scratch_aid, scratch_layout["moe_expert_ids"]),
                            (7, alloc_ids[row_map_key], 0),
                            (8, scratch_aid, scratch_layout["act_row_scales"]),
                            (9, scratch_aid, out_off),
                            (10, mp_aid, mp_off),
                        ],
                        barrier_before=2,
                    )
                )
            return

        if arm_name == "nvfp4":
            s_elems = align_up(k_in, 256)
            scale_stride = s_elems // 16
            g_sc = float(nvfp4_global_scales[prefix])
            mp_aid, mp_off = _p(
                f"q4_moe_nv_{prefix}_{m}_{n_out}_{k_in}_{E}_{top_k}",
                _pack_qwen4_moe_nvfp4_params(
                    m, n_out, k_in, k_in, s_elems, scale_stride, n_out, E, top_k, g_sc
                ),
            )
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_moe_nvfp4_gemm"],
                    ((n_out + 3) // 4, total_rows, 1),
                    (128, 1, 1),
                    [
                        (0, in_aid, in_off),
                        (1, alloc_ids[f"{prefix}.w"], 0),
                        (2, alloc_ids[f"{prefix}.s"], 0),
                        (3, scratch_aid, scratch_layout["moe_expert_ids"]),
                        (4, alloc_ids[row_map_key], 0),
                        (5, scratch_aid, out_off),
                        (6, mp_aid, mp_off),
                    ],
                    barrier_before=barrier,
                )
            )
            return

        if arm_name == "bf16":
            mp_aid, mp_off = _p(
                f"q4_moe_bf16_{m}_{n_out}_{k_in}_{E}_{top_k}",
                grain.pack_moe_gemm_params(
                    m, n_out, k_in, k_in, k_in, 0, n_out, E, top_k, 1, k_in, 0
                ),
            )
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_moe_bf16_gemm"],
                    ((n_out + 3) // 4, total_rows, 1),
                    (128, 1, 1),
                    [
                        (0, in_aid, in_off),
                        (1, alloc_ids[f"{prefix}.w"], 0),
                        (2, scratch_aid, scratch_layout["moe_expert_ids"]),
                        (3, alloc_ids[row_map_key], 0),
                        (4, scratch_aid, out_off),
                        (5, mp_aid, mp_off),
                    ],
                    barrier_before=barrier,
                )
            )
            return

        raise ValueError(f"Unsupported Qwen4 MoE arm: {arm_name!r}")

    # 1. Token embedding lookup -> broadcast into 4 HC streams [M, S, H]
    emb_p_aid, emb_p_off = _p(
        f"q4_emb_{m}_{V}_{H}",
        grain.pack_gather_rows_params(m, V, m, H, H, H),
    )
    ops.append(
        _dispatch_op(
            pso_map["gather_rows_bf16"],
            ((H + 255) // 256, m, 1),
            (256, 1, 1),
            [
                (0, alloc_ids["embed_tokens.w"], 0),
                (1, alloc_ids["abi.input_token_ids"], 0),
                (2, scratch_aid, scratch_layout["branch_in"]),
                (3, emb_p_aid, emb_p_off),
            ],
            barrier_before=first_op_barrier,
        )
    )
    st_p_aid, st_p_off = _p(f"q4_streams_{m}_{S}_{H}", _pack_qwen4_stream_params(m, S, H))
    ops.append(
        _dispatch_op(
            pso_map["qwen4_broadcast_streams_bf16"],
            ((H + 255) // 256, m, 1),
            (256, 1, 1),
            [
                (0, scratch_aid, scratch_layout["branch_in"]),
                (1, scratch_aid, scratch_layout["streams"]),
                (2, st_p_aid, st_p_off),
            ],
            barrier_before=2,
        )
    )

    hc_p_aid, hc_p_off = _p(f"q4_hc_{m}_{H}_{S}", grain.pack_hc_mix_params(m, H, S, H, H))
    rms_p_aid, rms_p_off = _p(
        f"q4_rms_{m}_{H}_{cfg.rms_norm_eps}",
        grain.pack_rmsnorm_params(m, H, H, H, cfg.rms_norm_eps, H),
    )
    gdn_prep_aid, gdn_prep_off = _p(
        f"q4_gdn_prep_{m}_{cfg.num_gdn_heads}_{cfg.gdn_key_dim}_{cfg.gdn_value_dim}",
        _pack_qwen4_gdn_prep_params(
            m, cfg.num_gdn_heads, cfg.gdn_key_dim, cfg.gdn_value_dim, cfg.gdn_qkv_out_features, 3.0
        ),
    )
    gdn_mul_aid, gdn_mul_off = _p(
        f"q4_gdn_mul_{m}_{cfg.gdn_value_total_dim}",
        _pack_qwen4_swiglu_params(m, cfg.gdn_value_total_dim),
    )
    rope_p_aid, rope_p_off = _p(
        f"q4_rope_{m}_{Hq}_{Hkv}_{D}_{cfg.rope_theta}",
        grain.pack_qk_norm_rope_params(
            m, Hq, Hkv, D, Q_dim, KV_dim, cfg.rms_norm_eps, cfg.rope_theta, D
        ),
    )
    kvw_p_aid, kvw_p_off = _p(
        f"q4_kvw_{m}_{Hkv}_{D}_{cfg.page_tokens}_{num_kv_pages}",
        grain.pack_kv_write_params(m, Hkv, D, KV_dim, KV_dim, cfg.page_tokens, num_kv_pages, 1.0, 1.0),
    )
    rtopk_aid, rtopk_off = _p(
        f"q4_rtopk_{m}_{E}_{top_k}",
        grain.pack_router_topk_params(m, E, top_k, E, 1, 1, 0),
    )
    moe_sw_aid, moe_sw_off = _p(
        f"q4_moesw_{m * top_k}_{I}",
        _pack_qwen4_swiglu_params(m * top_k, I),
    )
    fc2_sc_aid, fc2_sc_off = _p(
        f"q4_fc2sc_{m}_{H}_{top_k}",
        grain.pack_fc2_scatter_params(m, H, top_k, H, H, 0),
    )
    sh_sw_aid, sh_sw_off = _p(
        f"q4_shsw_{m}_{I_sh}",
        grain.pack_swiglu_params(m, I_sh, I_sh, I_sh, I_sh, 0),
    )
    sh_add_aid, sh_add_off = _p(f"q4_shadd_{m}_{H}", _pack_qwen4_swiglu_params(m, H))

    cont_row_stride_f32 = cont_row_bytes // 4
    qsa_ext_suffix = "bf16" if kv_suffix == "bf16" else "4o6"

    # 2. Hybrid 3:1 GDN + QSA layers
    for l in range(cfg.num_hidden_layers):
        lp = f"L{l}"

        # 2.0 Layer-2 PLE gather (grain's real ple_gather_bf16 / ple_gather_mxfp4)
        if l == cfg.ple_layer_index and ple_rows > 0:
            if arm_name == "mxfp4":
                ple_s_elems = align_up(H, 256)
                ple_p_aid, ple_p_off = _p(
                    f"q4_ple_mx_{m}_{H}_{ple_rows}",
                    grain.pack_ple_gather_params(
                        m, H, ple_rows, ple_s_elems, ple_s_elems // 32, H, ple_scale, 0
                    ),
                )
                ops.append(
                    _dispatch_op(
                        pso_map["ple_gather_mxfp4"],
                        ((H + 255) // 256, m, 1),
                        (256, 1, 1),
                        [
                            (0, alloc_ids["abi.input_token_ids"], 0),
                            (1, alloc_ids["ple.w"], 0),
                            (2, alloc_ids["ple.s"], 0),
                            (3, scratch_aid, scratch_layout["ple_vec"]),
                            (4, ple_p_aid, ple_p_off),
                        ],
                        barrier_before=2,
                    )
                )
            else:
                ple_p_aid, ple_p_off = _p(
                    f"q4_ple_bf16_{m}_{H}_{ple_rows}",
                    grain.pack_ple_gather_params(m, H, ple_rows, H, 0, H, ple_scale, 0),
                )
                ops.append(
                    _dispatch_op(
                        pso_map["ple_gather_bf16"],
                        ((H + 255) // 256, m, 1),
                        (256, 1, 1),
                        [
                            (0, alloc_ids["abi.input_token_ids"], 0),
                            (1, alloc_ids["ple.w"], 0),
                            (2, scratch_aid, scratch_layout["ple_vec"]),
                            (3, ple_p_aid, ple_p_off),
                        ],
                        barrier_before=2,
                    )
                )
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_add_vec_to_streams_bf16"],
                    ((H + 255) // 256, m, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["streams"]),
                        (1, scratch_aid, scratch_layout["ple_vec"]),
                        (2, st_p_aid, st_p_off),
                    ],
                    barrier_before=2,
                )
            )

        # 2.1 4-stream HC pre-mixer -> input RMSNorm
        ops.append(
            _dispatch_op(
                pso_map["hc_4stream_pre_bf16"],
                ((H + 255) // 256, m, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["streams"]),
                    (1, alloc_ids[f"{lp}.hc_attn_alpha_pre"], 0),
                    (2, scratch_aid, scratch_layout["branch_in"]),
                    (3, hc_p_aid, hc_p_off),
                ],
                barrier_before=2,
            )
        )
        ops.append(
            _dispatch_op(
                pso_map["rmsnorm_bf16"],
                (m, 1, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["branch_in"]),
                    (1, alloc_ids[f"{lp}.input_layernorm"], 0),
                    (2, scratch_aid, scratch_layout["normed"]),
                    (3, rms_p_aid, rms_p_off),
                ],
                barrier_before=2,
            )
        )

        # 2.2 GDN linear-attention OR QSA sparse-attention
        if cfg.is_gdn_layer(l):
            _emit_bf16_linear(
                f"{lp}.gdn.qkv_proj.w",
                scratch_aid, scratch_layout["normed"],
                scratch_aid, scratch_layout["gdn_qkv"],
                cfg.gdn_qkv_out_features, H, out_bf16=True, barrier=2,
            )
            _emit_bf16_linear(
                f"{lp}.gdn.z_proj.w",
                scratch_aid, scratch_layout["normed"],
                scratch_aid, scratch_layout["gdn_z"],
                cfg.gdn_value_total_dim, H, out_bf16=True, barrier=2 if m > 8 else 0,
            )
            _emit_bf16_linear(
                f"{lp}.gdn.a_proj.w",
                scratch_aid, scratch_layout["normed"],
                scratch_aid, scratch_layout["gdn_a_raw"],
                cfg.num_gdn_heads, H, out_bf16=False, barrier=2 if m > 8 else 0,
            )
            _emit_bf16_linear(
                f"{lp}.gdn.b_proj.w",
                scratch_aid, scratch_layout["normed"],
                scratch_aid, scratch_layout["gdn_b_raw"],
                cfg.num_gdn_heads, H, out_bf16=False, barrier=2 if m > 8 else 0,
            )
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_gdn_prep"],
                    (cfg.num_gdn_heads, m, 1),
                    (32, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["gdn_qkv"]),
                        (1, scratch_aid, scratch_layout["gdn_a_raw"]),
                        (2, scratch_aid, scratch_layout["gdn_b_raw"]),
                        (3, scratch_aid, scratch_layout["gdn_q"]),
                        (4, scratch_aid, scratch_layout["gdn_k"]),
                        (5, scratch_aid, scratch_layout["gdn_v"]),
                        (6, scratch_aid, scratch_layout["gdn_alpha"]),
                        (7, scratch_aid, scratch_layout["gdn_beta"]),
                        (8, gdn_prep_aid, gdn_prep_off),
                    ],
                    barrier_before=2,
                )
            )

            # Real grain FP32 GDN recurrence in ContinuationPool (row 0 = immutable null row!)
            state_off_f32 = gdn_state_offsets_f32[l]
            is_prefill_flag = 0 if mode == "decode" else 1
            gdn_fn = "gdn_decode_step_fp32" if mode == "decode" else "gdn_prefill_chunk_fp32"
            gdn_grid_z = batch_size if mode == "decode" else 1
            gdn_p_aid, gdn_p_off = _p(
                f"q4_gdn_{gdn_fn}_{l}_{m}_{state_off_f32}_{num_state_rows}",
                grain.pack_gdn_step_params(
                    m,
                    cfg.num_gdn_heads,
                    cfg.gdn_key_dim,
                    cfg.gdn_value_dim,
                    cfg.gdn_key_total_dim,
                    cfg.gdn_value_total_dim,
                    cont_row_stride_f32,
                    state_off_f32,
                    num_state_rows,
                    is_prefill_flag,
                ),
            )
            ops.append(
                _dispatch_op(
                    pso_map[gdn_fn],
                    ((cfg.gdn_value_dim + 3) // 4, cfg.num_gdn_heads, gdn_grid_z),
                    (128, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["gdn_q"]),
                        (1, scratch_aid, scratch_layout["gdn_k"]),
                        (2, scratch_aid, scratch_layout["gdn_v"]),
                        (3, scratch_aid, scratch_layout["gdn_alpha"]),
                        (4, scratch_aid, scratch_layout["gdn_beta"]),
                        (5, alloc_ids["abi.state_slot_ids"], 0),
                        (6, cont_aid, 0),
                        (7, scratch_aid, scratch_layout["gdn_y"]),
                        (8, gdn_p_aid, gdn_p_off),
                    ],
                    barrier_before=2,
                )
            )
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_mul_silu_bf16"],
                    ((cfg.gdn_value_total_dim + 255) // 256, m, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["gdn_y"]),
                        (1, scratch_aid, scratch_layout["gdn_z"]),
                        (2, gdn_mul_aid, gdn_mul_off),
                    ],
                    barrier_before=2,
                )
            )
            _emit_bf16_linear(
                f"{lp}.gdn.out_proj.w",
                scratch_aid, scratch_layout["gdn_y"],
                scratch_aid, scratch_layout["attn_out_raw"],
                H, cfg.gdn_value_total_dim, out_bf16=True, barrier=2,
            )
        else:
            # QSA sparse-attention (D=256, 4o6kv, top-k pages, fused output sigmoid gate #206)
            _emit_bf16_linear(
                f"{lp}.qsa.q_proj.w",
                scratch_aid, scratch_layout["normed"],
                scratch_aid, scratch_layout["q_bf16"],
                Q_dim, H, out_bf16=True, barrier=2,
            )
            if cfg.has_qsa_output_gate:
                _emit_bf16_linear(
                    f"{lp}.qsa.q_gate_proj.w",
                    scratch_aid, scratch_layout["normed"],
                    scratch_aid, scratch_layout["q_gate_bf16"],
                    Q_dim, H, out_bf16=True, barrier=2 if m > 8 else 0,
                )
            _emit_bf16_linear(
                f"{lp}.qsa.k_proj.w",
                scratch_aid, scratch_layout["normed"],
                scratch_aid, scratch_layout["k_bf16"],
                KV_dim, H, out_bf16=True, barrier=2 if m > 8 else 0,
            )
            _emit_bf16_linear(
                f"{lp}.qsa.v_proj.w",
                scratch_aid, scratch_layout["normed"],
                scratch_aid, scratch_layout["v_bf16"],
                KV_dim, H, out_bf16=True, barrier=2 if m > 8 else 0,
            )
            ops.append(
                _dispatch_op(
                    pso_map["qk_rmsnorm_rope_bf16"],
                    ((Hq + Hkv + 3) // 4, m, 1),
                    (128, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["q_bf16"]),
                        (1, scratch_aid, scratch_layout["k_bf16"]),
                        (2, alloc_ids[f"{lp}.qsa.q_norm"], 0),
                        (3, alloc_ids[f"{lp}.qsa.k_norm"], 0),
                        (4, alloc_ids["abi.input_positions"], 0),
                        (5, rope_p_aid, rope_p_off),
                    ],
                    barrier_before=2,
                )
            )
            kv_k_aid = alloc_ids[f"kv.L{l}.k"]
            kv_v_aid = alloc_ids[f"kv.L{l}.v"]
            ops.append(
                _dispatch_op(
                    pso_map[f"paged_kv_write_{kv_suffix}"],
                    (Hkv, m, 1),
                    (128, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["k_bf16"]),
                        (1, scratch_aid, scratch_layout["v_bf16"]),
                        (2, alloc_ids["abi.kv_write_slots"], 0),
                        (3, kv_k_aid, 0),
                        (4, kv_v_aid, 0),
                        (5, kvw_p_aid, kvw_p_off),
                    ],
                    barrier_before=2,
                )
            )
            has_gate_flag = 1 if cfg.has_qsa_output_gate else 0
            qsa_p_aid, qsa_p_off = _p(
                f"q4_qsa_{mode}_{m}_{batch_size}_{Hq}_{Hkv}_{D}_{qsa_top_k_pages_runtime}_{has_gate_flag}_{num_kv_pages}",
                grain.pack_qsa_attn_params(
                    m,
                    batch_size,
                    Hq,
                    Hkv,
                    D,
                    Q_dim,
                    Q_dim,
                    cfg.page_tokens,
                    max_pages_per_seq,
                    num_kv_pages,
                    qsa_top_k_pages_runtime,
                    has_gate_flag,
                    sm_scale,
                    1.0,
                    1.0,
                ),
            )
            if mode == "decode":
                ops.append(
                    _dispatch_op(
                        pso_map[f"qsa_decode_{kv_suffix}_d256"],
                        (Hq, batch_size, 1),
                        (128, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["q_bf16"]),
                            (1, kv_k_aid, 0),
                            (2, kv_v_aid, 0),
                            (3, alloc_ids["abi.page_block_table"], 0),
                            (4, alloc_ids["abi.qsa_selected_pages"], 0),
                            (5, alloc_ids["abi.seq_lens"], 0),
                            (6, scratch_aid, scratch_layout["q_gate_bf16"]),
                            (7, scratch_aid, scratch_layout["qsa_attn_flat"]),
                            (8, qsa_p_aid, qsa_p_off),
                        ],
                        barrier_before=2,
                    )
                )
            else:
                ops.append(
                    _dispatch_op(
                        pso_map[f"qsa_extend_{qsa_ext_suffix}_d256"],
                        (Hq, m, 1),
                        (128, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["q_bf16"]),
                            (1, kv_k_aid, 0),
                            (2, kv_v_aid, 0),
                            (3, alloc_ids["abi.page_block_table"], 0),
                            (4, alloc_ids["abi.qsa_selected_pages"], 0),
                            (5, alloc_ids["abi.seq_lens"], 0),
                            (6, alloc_ids["abi.req_idx"], 0),
                            (7, alloc_ids["abi.input_positions"], 0),
                            (8, scratch_aid, scratch_layout["q_gate_bf16"]),
                            (9, scratch_aid, scratch_layout["qsa_attn_flat"]),
                            (10, qsa_p_aid, qsa_p_off),
                        ],
                        barrier_before=2,
                    )
                )
            _emit_bf16_linear(
                f"{lp}.qsa.o_proj.w",
                scratch_aid, scratch_layout["qsa_attn_flat"],
                scratch_aid, scratch_layout["attn_out_raw"],
                H, Q_dim, out_bf16=True, barrier=2,
            )

        # 2.3 DUO subspace steering on attention output ONLY (bit-exact s=0.0 copy!)
        attn_post_off = scratch_layout["attn_out_raw"]
        if l in steered_layer_ranks:
            rank_l = steered_layer_ranks[l]
            has_gain_l = steered_layer_has_gain.get(l, 0)
            sp_aid, sp_off = _p(
                f"q4_steer_{m}_{H}_{rank_l}_{has_gain_l}",
                grain.pack_subspace_steer_params(
                    m, H, H, rank_l, H, H, H, 0, has_gain_l, 0, 0.0, H
                ),
            )
            gain_aid = alloc_ids[f"{lp}.sidecar.row_gain"] if has_gain_l else zero_bf16_aid
            ops.append(
                _dispatch_op(
                    pso_map["subspace_steer_bf16"],
                    (m, 1, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["attn_out_raw"]),
                        (1, scratch_aid, scratch_layout["attn_out_raw"]),
                        (2, alloc_ids[f"{lp}.sidecar.basis"], 0),
                        (3, zero_f32_aid, 0),
                        (4, alloc_ids[f"{lp}.sidecar.strength"], 0),
                        (5, gain_aid, 0),
                        (6, alloc_ids["abi.core_param_steering_scale"], 0),
                        (7, scratch_aid, scratch_layout["attn_out_steered"]),
                        (8, sp_aid, sp_off),
                    ],
                    barrier_before=2,
                )
            )
            attn_post_off = scratch_layout["attn_out_steered"]

        # 2.4 4-stream HC post-mixer (attention/GDN residual update)
        ops.append(
            _dispatch_op(
                pso_map["hc_4stream_post_bf16"],
                ((H + 255) // 256, m, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["streams"]),
                    (1, scratch_aid, attn_post_off),
                    (2, alloc_ids[f"{lp}.hc_attn_m_res"], 0),
                    (3, alloc_ids[f"{lp}.hc_attn_beta_post"], 0),
                    (4, scratch_aid, scratch_layout["streams"]),
                    (5, hc_p_aid, hc_p_off),
                ],
                barrier_before=2,
            )
        )

        # 2.5 4-stream HC pre-mixer (MLP) -> post-attention RMSNorm
        ops.append(
            _dispatch_op(
                pso_map["hc_4stream_pre_bf16"],
                ((H + 255) // 256, m, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["streams"]),
                    (1, alloc_ids[f"{lp}.hc_mlp_alpha_pre"], 0),
                    (2, scratch_aid, scratch_layout["branch_in"]),
                    (3, hc_p_aid, hc_p_off),
                ],
                barrier_before=2,
            )
        )
        ops.append(
            _dispatch_op(
                pso_map["rmsnorm_bf16"],
                (m, 1, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["branch_in"]),
                    (1, alloc_ids[f"{lp}.post_attention_layernorm"], 0),
                    (2, scratch_aid, scratch_layout["normed"]),
                    (3, rms_p_aid, rms_p_off),
                ],
                barrier_before=2,
            )
        )

        # 2.6 Routed + Shared MoE (NEVER steered by DUO sidecar!)
        _emit_bf16_linear(
            f"{lp}.router.w",
            scratch_aid, scratch_layout["normed"],
            scratch_aid, scratch_layout["router_logits"],
            E, H, out_bf16=False, barrier=2,
        )
        ops.append(
            _dispatch_op(
                pso_map["router_topk_f32"],
                (m, 1, 1),
                (128, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["router_logits"]),
                    (1, zero_f32_aid, 0),
                    (2, scratch_aid, scratch_layout["moe_expert_ids"]),
                    (3, scratch_aid, scratch_layout["moe_expert_weights"]),
                    (4, rtopk_aid, rtopk_off),
                ],
                barrier_before=2,
            )
        )
        _emit_moe_gemm(
            f"{lp}.moe.gate_up",
            scratch_aid, scratch_layout["normed"],
            m,
            "moe.fc1_row_map",
            scratch_layout["moe_gate_up_f32"],
            2 * I, H, barrier=2,
        )
        ops.append(
            _dispatch_op(
                pso_map["qwen4_swiglu_interleaved_f32_to_bf16"],
                ((I + 255) // 256, m * top_k, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["moe_gate_up_f32"]),
                    (1, scratch_aid, scratch_layout["moe_act_bf16"]),
                    (2, moe_sw_aid, moe_sw_off),
                ],
                barrier_before=2,
            )
        )
        _emit_moe_gemm(
            f"{lp}.moe.down",
            scratch_aid, scratch_layout["moe_act_bf16"],
            m * top_k,
            "moe.fc2_row_map",
            scratch_layout["moe_fc2_f32"],
            H, I, barrier=2,
        )
        ops.append(
            _dispatch_op(
                pso_map["fc2_scatter_add_bf16"],
                ((H + 255) // 256, m, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["moe_fc2_f32"]),
                    (1, scratch_aid, scratch_layout["moe_expert_weights"]),
                    (2, scratch_aid, scratch_layout["moe_expert_ids"]),
                    (3, zero_bf16_aid, 0),
                    (4, scratch_aid, scratch_layout["moe_out_bf16"]),
                    (5, fc2_sc_aid, fc2_sc_off),
                ],
                barrier_before=2,
            )
        )

        # Shared expert (exact BF16 + scalar sigmoid gate)
        _emit_bf16_linear(
            f"{lp}.shared.gate.w",
            scratch_aid, scratch_layout["normed"],
            scratch_aid, scratch_layout["sh_gate_bf16"],
            I_sh, H, out_bf16=True, barrier=2,
        )
        _emit_bf16_linear(
            f"{lp}.shared.up.w",
            scratch_aid, scratch_layout["normed"],
            scratch_aid, scratch_layout["sh_up_bf16"],
            I_sh, H, out_bf16=True, barrier=2 if m > 8 else 0,
        )
        _emit_bf16_linear(
            f"{lp}.shared.expert_gate.w",
            scratch_aid, scratch_layout["normed"],
            scratch_aid, scratch_layout["sh_gate_scalar"],
            1, H, out_bf16=False, barrier=2 if m > 8 else 0,
        )
        ops.append(
            _dispatch_op(
                pso_map["swiglu_bf16"],
                ((I_sh + 255) // 256, m, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["sh_gate_bf16"]),
                    (1, scratch_aid, scratch_layout["sh_up_bf16"]),
                    (2, scratch_aid, scratch_layout["sh_act_bf16"]),
                    (3, sh_sw_aid, sh_sw_off),
                ],
                barrier_before=2,
            )
        )
        _emit_bf16_linear(
            f"{lp}.shared.down.w",
            scratch_aid, scratch_layout["sh_act_bf16"],
            scratch_aid, scratch_layout["sh_out_bf16"],
            H, I_sh, out_bf16=True, barrier=2,
        )
        ops.append(
            _dispatch_op(
                pso_map["qwen4_add_shared_expert_bf16"],
                ((H + 255) // 256, m, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["moe_out_bf16"]),
                    (1, scratch_aid, scratch_layout["sh_out_bf16"]),
                    (2, scratch_aid, scratch_layout["sh_gate_scalar"]),
                    (3, sh_add_aid, sh_add_off),
                ],
                barrier_before=2,
            )
        )

        # 2.7 4-stream HC post-mixer (MLP residual update)
        ops.append(
            _dispatch_op(
                pso_map["hc_4stream_post_bf16"],
                ((H + 255) // 256, m, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["streams"]),
                    (1, scratch_aid, scratch_layout["moe_out_bf16"]),
                    (2, alloc_ids[f"{lp}.hc_mlp_m_res"], 0),
                    (3, alloc_ids[f"{lp}.hc_mlp_beta_post"], 0),
                    (4, scratch_aid, scratch_layout["streams"]),
                    (5, hc_p_aid, hc_p_off),
                ],
                barrier_before=2,
            )
        )

    # 3. Mean collapse 4 streams -> final RMSNorm -> lm_head
    ops.append(
        _dispatch_op(
            pso_map["qwen4_collapse_streams_mean_bf16"],
            ((H + 255) // 256, m, 1),
            (256, 1, 1),
            [
                (0, scratch_aid, scratch_layout["streams"]),
                (1, scratch_aid, scratch_layout["branch_in"]),
                (2, st_p_aid, st_p_off),
            ],
            barrier_before=2,
        )
    )
    ops.append(
        _dispatch_op(
            pso_map["rmsnorm_bf16"],
            (m, 1, 1),
            (256, 1, 1),
            [
                (0, scratch_aid, scratch_layout["branch_in"]),
                (1, alloc_ids["final_norm"], 0),
                (2, scratch_aid, scratch_layout["normed"]),
                (3, rms_p_aid, rms_p_off),
            ],
            barrier_before=2,
        )
    )
    if include_lm_head:
        lm_w_key = "embed_tokens.w" if cfg.tie_word_embeddings else "lm_head.w"
        _emit_bf16_linear(
            lm_w_key,
            scratch_aid, scratch_layout["normed"],
            alloc_ids["abi.logits_out"], 0,
            V, H, out_bf16=False, barrier=2,
        )

    return ops


# ---------------------------------------------------------------------------
# Exported bundle & signed 16 KiB `ingot` exporter
# ---------------------------------------------------------------------------


@dataclass
class ExportedQwen4MoeBundle:
    """Complete exported Rung 2 signed ``ingot`` metadata, DUO sidecar & `#505` contract."""

    ingot_path: Path
    output_format: str
    arm_name: str
    kv_precision: str
    config: Qwen4MoeConfig
    signing_key_hex: str
    public_key_hex: str
    publisher_id: str
    alloc_ids: dict[str, int]
    param_offsets: dict[str, int]
    pipelines: list[dict[str, Any]]
    program_bundle: dict[str, Any]
    export_report: dict[str, Any]
    weight_bytes_per_decode_step: int
    total_weight_bytes: int
    kv_unit_bytes: int
    num_kv_pages: int
    num_state_rows: int
    state_row_bytes: int
    max_active: int
    core_parameters: tuple[CoreParameterSpec, ...] = ()
    sidecar: DuoSteeringSidecar | None = None
    reference_model: Qwen4MoeModelReference | None = None
    extra_metadata: dict[str, Any] = field(default_factory=dict)


def export_qwen4_moe_ingot(
    *,
    output_path: str | Path,
    arm_name: str = "bf16",
    kv_precision: str = "auto",
    config: Qwen4MoeConfig = QWEN4_35B_A3B_GEOMETRY,
    output_format: str = "packed",
    weights: Qwen4MoeModelWeights | None = None,
    reference_model: Qwen4MoeModelReference | None = None,
    sidecar_path: str | Path | None = None,
    sidecar: DuoSteeringSidecar | None = None,
    model_id: str | None = None,
    seed: int = 20261216,
    initializer_range: float = 0.02,
    signing_key_hex: str | None = None,
    publisher_id: str = "superalloy-rung2",
    max_active: int = RUNG2_MAX_ACTIVE,
    num_kv_pages: int = 32,
    num_state_rows: int = 16,
    max_scratch_tokens: int = 64,
) -> ExportedQwen4MoeBundle:
    """Export a real, GPU-executable, Ed25519-signed 16 KiB ``ingot`` for Rung 2 ``qwen4_moe``."""
    arm = QWEN4_MOE_RECIPE.get_arm(arm_name)
    kv_suffix = _resolve_qwen4_kv_suffix(arm.name, kv_precision)
    out_path = Path(output_path)

    # 1. Load DUO sidecar (if provided via path or in-memory object)
    resolved_sidecar = sidecar
    if sidecar_path is not None:
        resolved_sidecar = load_duo_sidecar_safetensors(sidecar_path, config)

    # 2. Synthesize or accept weights
    ref_model = reference_model
    model_weights = weights
    if model_weights is None:
        if ref_model is None:
            ref_model = make_seeded_qwen4_moe_reference(
                config,
                seed=seed,
                dtype=torch.float32,
                max_rope_len=max(512, config.page_tokens * num_kv_pages),
                initializer_range=initializer_range,
            )
        model_weights = ref_model.weights

    tokenizer_bytes = _build_default_tokenizer_json(config.vocab_size)
    chat_template_bytes = DEFAULT_CHAT_TEMPLATE_JINJA

    # 3. Register 16 KiB-aligned PersistentWeights & symbolic Allocation IDs
    allocations: list[dict[str, Any]] = []
    alloc_ids: dict[str, int] = {}
    payloads: dict[str, bytes] = {}
    next_id = 1

    def _add_persistent(name: str, raw: bytes) -> int:
        nonlocal next_id
        aid = next_id
        next_id += 1
        padded = pad_to_16k(raw)
        alloc_ids[name] = aid
        payloads[name] = padded
        allocations.append(
            {
                "id": aid,
                "name": name,
                "storage_class": "persistent_weights",
                "nbytes": len(padded),
                "alignment": INGOT_PAGE_ALIGN_BYTES,
                "payload_name": name,
            }
        )
        return aid

    def _add_retained(name: str, nbytes: int, alignment: int = 256) -> int:
        nonlocal next_id
        aid = next_id
        next_id += 1
        aligned = align_up(max(nbytes, alignment), alignment)
        alloc_ids[name] = aid
        allocations.append(
            {
                "id": aid,
                "name": name,
                "storage_class": "retained_storage",
                "nbytes": aligned,
                "alignment": alignment,
            }
        )
        return aid

    total_weight_bytes = 0
    weight_bytes_per_decode_step = 0

    emb_raw = f32_to_bf16_u16(model_weights.embed_tokens.detach().cpu().numpy()).tobytes()
    _add_persistent("embed_tokens.w", emb_raw)
    total_weight_bytes += len(emb_raw)
    if not config.tie_word_embeddings:
        assert model_weights.lm_head is not None
        lm_raw = f32_to_bf16_u16(model_weights.lm_head.detach().cpu().numpy()).tobytes()
        _add_persistent("lm_head.w", lm_raw)
        total_weight_bytes += len(lm_raw)
        weight_bytes_per_decode_step += len(lm_raw)
    else:
        weight_bytes_per_decode_step += len(emb_raw)

    # Layer-2 PLE table (BF16 or MXFP4)
    ple_rows = int(model_weights.ple_table.shape[0])
    if ple_rows > 0:
        ple_np = model_weights.ple_table.detach().cpu().to(torch.float64).numpy()
        if arm.name == "mxfp4":
            ple_mx = quantize_mxfp4(ple_np)
            pw_b = np.ascontiguousarray(ple_mx.packed, dtype=np.uint8).tobytes()
            ps_b = np.ascontiguousarray(ple_mx.scales, dtype=np.uint8).tobytes()
            _add_persistent("ple.w", pw_b)
            _add_persistent("ple.s", ps_b)
            total_weight_bytes += len(pw_b) + len(ps_b)
        else:
            pw_b = f32_to_bf16_u16(ple_np).tobytes()
            _add_persistent("ple.w", pw_b)
            total_weight_bytes += len(pw_b)

    # Zero scratch dummy buffers (for optional biases / read_basis / row_gain)
    max_zero_elems = max(config.hidden_size, config.num_local_experts, config.intermediate_size * 2)
    _add_persistent("zero_f32", bytes(max_zero_elems * 4))
    _add_persistent("zero_bf16", bytes(max_zero_elems * 2))

    # Static MoE row maps
    max_m_cap = max(max_scratch_tokens, max_active)
    fc1_map = np.repeat(np.arange(max_m_cap, dtype=np.int32), config.num_experts_per_tok)
    fc2_map = np.arange(max_m_cap * config.num_experts_per_tok, dtype=np.int32)
    _add_persistent("moe.fc1_row_map", fc1_map.tobytes())
    _add_persistent("moe.fc2_row_map", fc2_map.tobytes())

    nvfp4_global_scales: dict[str, float] = {}
    steered_layer_ranks: dict[int, int] = {}
    steered_layer_has_gain: dict[int, int] = {}

    for l, lw in enumerate(model_weights.layers):
        lp = f"L{l}"
        # Norms & 4-stream HC parameters (always FP32)
        for name, tensor in (
            ("input_layernorm", lw.input_layernorm),
            ("post_attention_layernorm", lw.moe.post_attention_layernorm),
            ("hc_attn_alpha_pre", lw.hc_attn_alpha_pre),
            ("hc_attn_m_res", lw.hc_attn_m_res),
            ("hc_attn_beta_post", lw.hc_attn_beta_post),
            ("hc_mlp_alpha_pre", lw.moe.hc_mlp_alpha_pre),
            ("hc_mlp_m_res", lw.moe.hc_mlp_m_res),
            ("hc_mlp_beta_post", lw.moe.hc_mlp_beta_post),
        ):
            raw_f32 = np.ascontiguousarray(tensor.detach().cpu().numpy(), dtype=np.float32).tobytes()
            _add_persistent(f"{lp}.{name}", raw_f32)
            total_weight_bytes += len(raw_f32)
            weight_bytes_per_decode_step += len(raw_f32)

        if isinstance(lw, Qwen4GdnBlockWeights):
            for pname, ptensor in (
                ("gdn.qkv_proj.w", lw.qkv_proj),
                ("gdn.z_proj.w", lw.z_proj),
                ("gdn.a_proj.w", lw.a_proj),
                ("gdn.b_proj.w", lw.b_proj),
                ("gdn.out_proj.w", lw.out_proj),
            ):
                raw_bf = f32_to_bf16_u16(ptensor.detach().cpu().numpy()).tobytes()
                _add_persistent(f"{lp}.{pname}", raw_bf)
                total_weight_bytes += len(raw_bf)
                weight_bytes_per_decode_step += len(raw_bf)
        else:
            assert isinstance(lw, Qwen4QsaBlockWeights)
            for pname, ptensor in (
                ("qsa.q_proj.w", lw.q_proj),
                ("qsa.q_gate_proj.w", lw.q_gate_proj),
                ("qsa.k_proj.w", lw.k_proj),
                ("qsa.v_proj.w", lw.v_proj),
                ("qsa.o_proj.w", lw.o_proj),
            ):
                raw_bf = f32_to_bf16_u16(ptensor.detach().cpu().numpy()).tobytes()
                _add_persistent(f"{lp}.{pname}", raw_bf)
                total_weight_bytes += len(raw_bf)
                weight_bytes_per_decode_step += len(raw_bf)
            for nname, ntensor in (("qsa.q_norm", lw.q_norm), ("qsa.k_norm", lw.k_norm)):
                raw_f32 = np.ascontiguousarray(ntensor.detach().cpu().numpy(), dtype=np.float32).tobytes()
                _add_persistent(f"{lp}.{nname}", raw_f32)
                total_weight_bytes += len(raw_f32)
                weight_bytes_per_decode_step += len(raw_f32)

        # Optional DUO sidecar tensors (strictly on attention output!)
        if resolved_sidecar is not None:
            ls = resolved_sidecar.layer_for(l)
            if ls is not None:
                steered_layer_ranks[l] = ls.rank
                b_raw = np.ascontiguousarray(ls.basis, dtype=np.float32).tobytes()
                st_arr = (
                    np.array([float(ls.strength)], dtype=np.float32)
                    if ls.is_scalar_strength
                    else np.ascontiguousarray(ls.strength_vector(), dtype=np.float32)
                )
                s_raw = st_arr.tobytes()
                _add_persistent(f"{lp}.sidecar.basis", b_raw)
                _add_persistent(f"{lp}.sidecar.strength", s_raw)
                total_weight_bytes += len(b_raw) + len(s_raw)
                weight_bytes_per_decode_step += len(b_raw) + len(s_raw)
                if ls.row_gain is not None:
                    steered_layer_has_gain[l] = 1
                    g_raw = f32_to_bf16_u16(ls.row_gain).tobytes()
                    _add_persistent(f"{lp}.sidecar.row_gain", g_raw)
                    total_weight_bytes += len(g_raw)
                    weight_bytes_per_decode_step += len(g_raw)

        # Router + Shared expert (exact BF16)
        for pname, ptensor in (
            ("router.w", lw.moe.router_weight),
            ("shared.gate.w", lw.moe.shared_gate_proj),
            ("shared.up.w", lw.moe.shared_up_proj),
            ("shared.down.w", lw.moe.shared_down_proj),
            ("shared.expert_gate.w", lw.moe.shared_expert_gate),
        ):
            raw_bf = f32_to_bf16_u16(ptensor.detach().cpu().numpy()).tobytes()
            _add_persistent(f"{lp}.{pname}", raw_bf)
            total_weight_bytes += len(raw_bf)
            weight_bytes_per_decode_step += len(raw_bf)

        # Routed MoE expert slabs (interleaved gate_up [E, 2*I, H] + down [E, H, I])
        gu_interleaved = _interleave_gate_up_3d(lw.moe.gate_proj, lw.moe.up_proj)
        gu_blobs, gu_tot, gu_per_e, gu_gsc = _pack_qwen4_expert_slab(gu_interleaved, arm.name)
        for suf, bdata in gu_blobs.items():
            _add_persistent(f"{lp}.moe.gate_up.{suf}", bdata)
        nvfp4_global_scales[f"{lp}.moe.gate_up"] = gu_gsc

        dn_blobs, dn_tot, dn_per_e, dn_gsc = _pack_qwen4_expert_slab(lw.moe.down_proj, arm.name)
        for suf, bdata in dn_blobs.items():
            _add_persistent(f"{lp}.moe.down.{suf}", bdata)
        nvfp4_global_scales[f"{lp}.moe.down"] = dn_gsc

        total_weight_bytes += gu_tot + dn_tot
        weight_bytes_per_decode_step += config.num_experts_per_tok * (gu_per_e + dn_per_e)

    fn_raw = np.ascontiguousarray(model_weights.final_norm.detach().cpu().numpy(), dtype=np.float32).tobytes()
    _add_persistent("final_norm", fn_raw)
    total_weight_bytes += len(fn_raw)
    weight_bytes_per_decode_step += len(fn_raw)

    # 4. ABI RetainedStorage + ScratchArena + ContinuationPool (FP32 GDN S_t!) + QSA KV_PAGES
    lane_cap = 1 << (max_active - 1).bit_length()
    T = RUNG2_COMPLETION_TOKEN_CAPACITY_T
    cont_spec = build_qwen4_continuation_layout(
        config,
        max_active=max_active,
        snapshot_rows=max(num_state_rows - max_active - 1, 4),
    )
    gdn_state_offsets_f32: dict[int, int] = {
        l: cont_spec.region_by_name(f"gdn_state_L{l}").offset_bytes // 4
        for l in config.gdn_layer_indices
    }
    kv_unit_bytes = qwen4_kv_unit_bytes(kv_suffix, config)
    max_pages_per_seq = max(64, num_kv_pages)

    _add_retained("executor.frame_index", 256)
    _add_retained("executor.submission_sequence", 256)
    _add_retained("executor.completion_records", 2 * lane_cap * (16 + T) * 8)
    _add_retained("abi.request_slots", lane_cap * 4)
    _add_retained("abi.request_gens", lane_cap * 8)
    _add_retained("abi.grammar_mask", lane_cap * ((config.vocab_size + 31) // 32) * 4)
    _add_retained("abi.input_token_ids", max_m_cap * 4)
    _add_retained("abi.input_positions", max_m_cap * 4)
    _add_retained("abi.state_slot_ids", max_m_cap * 4)
    _add_retained("abi.kv_write_slots", max_m_cap * 4)
    _add_retained("abi.page_block_table", lane_cap * max_pages_per_seq * 4)
    _add_retained("abi.qsa_selected_pages", lane_cap * max(32, config.qsa_top_k_pages) * 4)
    _add_retained("abi.seq_lens", lane_cap * 4)
    _add_retained("abi.req_idx", max_m_cap * 4)
    _add_retained("abi.core_param_steering_scale", max(lane_cap, max_m_cap) * 4)
    _add_retained("abi.logits_out", max_m_cap * config.vocab_size * 4)

    scratch_layout, scratch_bytes = _compute_qwen4_scratch_layout(config, max_m=max_m_cap)
    scratch_aid = next_id
    next_id += 1
    alloc_ids["scratch_arena"] = scratch_aid
    allocations.append(
        {
            "id": scratch_aid,
            "name": "scratch_arena",
            "storage_class": "scratch_arena",
            "nbytes": scratch_bytes,
            "alignment": 256,
        }
    )

    cont_aid = next_id
    next_id += 1
    alloc_ids["state.continuation_pool"] = cont_aid
    allocations.append(
        {
            "id": cont_aid,
            "name": "state.continuation_pool",
            "storage_class": "retained_storage",
            "nbytes": 0,
            "alignment": 256,
            "sizing": {
                "group": "state_rows",
                "unit_bytes": cont_spec.row_bytes,
                "maximum": max(num_state_rows, 1 + max_active * 4),
            },
        }
    )

    kv_planes_contract: list[dict[str, Any]] = []
    max_kv_pages_contract = max(num_kv_pages, config.context_limit // config.page_tokens)
    for l in config.qsa_layer_indices:
        for suffix in ("k", "v"):
            pname = f"kv.L{l}.{suffix}"
            aid = next_id
            next_id += 1
            alloc_ids[pname] = aid
            allocations.append(
                {
                    "id": aid,
                    "name": pname,
                    "storage_class": "retained_storage",
                    "nbytes": 0,
                    "alignment": INGOT_PAGE_ALIGN_BYTES,
                    "sizing": {
                        "group": "kv_pages",
                        "unit_bytes": kv_unit_bytes,
                        "maximum": max_kv_pages_contract,
                    },
                }
            )
            kv_planes_contract.append({"name": pname, "unit_bytes": kv_unit_bytes})

    param_aid = next_id
    next_id += 1
    alloc_ids["params.table"] = param_aid
    param_arena = _ParamArena()

    # 5. Compile specs & SerializedProgramBundle (`decode_b1` + `terminal_prefill_16`)
    compile_specs, pipeline_specs = _build_qwen4_kernel_specs(arm.name, kv_suffix)
    pso_map = {spec["archive_label"]: idx for idx, spec in enumerate(pipeline_specs)}

    core_params: tuple[CoreParameterSpec, ...] = (QWEN4_STEERING_SCALE_CORE_PARAM,)

    def _common_inputs(*, include_core_param_binding: bool) -> list[dict[str, Any]]:
        bindings: list[dict[str, Any]] = [
            {"allocation_id": alloc_ids["executor.frame_index"], "byte_offset": 0, "source": 21, "indexing": 1},
            {"allocation_id": alloc_ids["executor.submission_sequence"], "byte_offset": 0, "source": 22, "indexing": 1},
            {"allocation_id": alloc_ids["abi.request_slots"], "byte_offset": 0, "source": 2, "indexing": 2},
            {"allocation_id": alloc_ids["abi.request_gens"], "byte_offset": 0, "source": 3, "indexing": 2},
            {"allocation_id": alloc_ids["abi.grammar_mask"], "byte_offset": 0, "source": 18, "indexing": 2},
        ]
        if include_core_param_binding:
            bindings.append(
                {
                    "allocation_id": alloc_ids["abi.core_param_steering_scale"],
                    "byte_offset": 0,
                    "source": VALUE_SOURCE_CORE_PARAMETER,
                    "indexing": 2,
                    "core_parameter_index": QWEN4_STEERING_SCALE_CORE_PARAM.parameter_index,
                }
            )
        return bindings

    decode_b1_ops = _build_qwen4_transformer_ops(
        cfg=config,
        arm_name=arm.name,
        m=1,
        batch_size=1,
        mode="decode",
        alloc_ids=alloc_ids,
        param_arena=param_arena,
        pso_map=pso_map,
        scratch_layout=scratch_layout,
        cont_row_bytes=cont_spec.row_bytes,
        gdn_state_offsets_f32=gdn_state_offsets_f32,
        num_state_rows=num_state_rows,
        num_kv_pages=num_kv_pages,
        kv_suffix=kv_suffix,
        ple_rows=ple_rows,
        ple_scale=float(model_weights.ple_scale),
        nvfp4_global_scales=nvfp4_global_scales,
        steered_layer_ranks=steered_layer_ranks,
        steered_layer_has_gain=steered_layer_has_gain,
        include_lm_head=True,
        max_pages_per_seq=max_pages_per_seq,
    )
    prefill_cap = min(16, max_m_cap)
    prefill_ops = _build_qwen4_transformer_ops(
        cfg=config,
        arm_name=arm.name,
        m=prefill_cap,
        batch_size=1,
        mode="extend",
        alloc_ids=alloc_ids,
        param_arena=param_arena,
        pso_map=pso_map,
        scratch_layout=scratch_layout,
        cont_row_bytes=cont_spec.row_bytes,
        gdn_state_offsets_f32=gdn_state_offsets_f32,
        num_state_rows=num_state_rows,
        num_kv_pages=num_kv_pages,
        kv_suffix=kv_suffix,
        ple_rows=ple_rows,
        ple_scale=float(model_weights.ple_scale),
        nvfp4_global_scales=nvfp4_global_scales,
        steered_layer_ranks=steered_layer_ranks,
        steered_layer_has_gain=steered_layer_has_gain,
        include_lm_head=True,
        max_pages_per_seq=max_pages_per_seq,
    )

    programs_serialized = [
        {"name": "decode_b1", "ops": decode_b1_ops},
        {"name": "terminal_prefill_16", "ops": prefill_ops},
    ]

    param_bytes = param_arena.finish_16k()
    payloads["params.table"] = param_bytes
    allocations.append(
        {
            "id": param_aid,
            "name": "params.table",
            "storage_class": "persistent_weights",
            "nbytes": len(param_bytes),
            "alignment": INGOT_PAGE_ALIGN_BYTES,
            "payload_name": "params.table",
        }
    )

    program_bundle = {
        "version": 1,
        "pipelines": pipeline_specs,
        "programs": programs_serialized,
    }

    # 6. Compile fat [air64 + applegpu] MTL4Archive via crucible (CaptureBinaries = 2 ONLY!)
    with tempfile.TemporaryDirectory(prefix="rung2_qwen4_mtl4_") as tmp_dir:
        archive_path = Path(tmp_dir) / "qwen4_moe.mtl4archive"
        compile_report = dict(crucible.compile_mtl4_archive(compile_specs, str(archive_path)))

        if signing_key_hex is None:
            signing_key_hex, public_key_hex = crucible.generate_ed25519_keypair()
        else:
            public_key_hex = ""

        resolved_model_id = model_id or "Qwen/Qwen4-35B-A3B"
        identity_hash = hashlib.blake2b(
            f"{resolved_model_id}|{arm.name}|{kv_suffix}|L{config.num_hidden_layers}|H{config.hidden_size}|E{config.num_local_experts}|steer={len(steered_layer_ranks)}".encode("utf-8"),
            digest_size=12,
        ).hexdigest()

        eos_ids = [min(151_645, config.vocab_size - 1)]

        def _make_contract_dict(*, include_core_param_binding: bool) -> dict[str, Any]:
            graphs_c = [
                {
                    "name": "decode_b1",
                    "kind": "decode",
                    "batch_capacity": 1,
                    "token_capacity": 1,
                    "prefill_capacity": 0,
                    "packed_token_capacity": 1,
                    "state_rows_per_request": 1,
                    "inputs": _common_inputs(include_core_param_binding=include_core_param_binding),
                },
                {
                    "name": "terminal_prefill_16",
                    "kind": "terminal_prefill",
                    "batch_capacity": 1,
                    "token_capacity": prefill_cap,
                    "prefill_capacity": prefill_cap,
                    "packed_token_capacity": prefill_cap,
                    "state_rows_per_request": 1,
                    "inputs": _common_inputs(include_core_param_binding=include_core_param_binding),
                },
            ]
            return {
                "model_id": resolved_model_id,
                "identity": f"qwen4_moe:{arm.name}:{identity_hash}",
                "hardware_identity": "apple10-metal4",
                "execution_abi": 6,
                "model_contract_version": 3,
                "payload_format_version": 2,
                "vocab": {
                    "vocabulary": config.vocab_size,
                    "input_vocabulary": config.vocab_size,
                    "eos_token_ids": eos_ids,
                    "rejected_tokens": [],
                },
                "sampling_defaults": {
                    "temperature": QWEN4_35B_A3B_DEFAULT_SAMPLING.temperature,
                    "top_k": min(QWEN4_35B_A3B_DEFAULT_SAMPLING.top_k, config.vocab_size),
                    "top_p": QWEN4_35B_A3B_DEFAULT_SAMPLING.top_p,
                    "min_p": QWEN4_35B_A3B_DEFAULT_SAMPLING.min_p,
                    "repetition_penalty": QWEN4_35B_A3B_DEFAULT_SAMPLING.repetition_penalty,
                    "presence_penalty": QWEN4_35B_A3B_DEFAULT_SAMPLING.presence_penalty,
                    "frequency_penalty": 0.0,
                    "temperature_bounds": {"min": 0.01, "max": 2.0},
                },
                "vision": {
                    "feature_slots": 0,
                    "features_per_request": 0,
                    "max_images": 0,
                    "patches_per_feature": 0,
                    "patch_capacities": [],
                },
                "frontend": {
                    "tools": {"kind": 1, "wrapping_newlines": 1, "tag_separator": "\n"},
                    "reasoning": {
                        "kind": 1,
                        "open": "<think>",
                        "close": "</think>",
                        "wrapping_newlines": 0,
                        "terminal_markers": [],
                    },
                    "position_dimensions": 1,
                    "assistant_marker": "<|im_start|>assistant\n",
                    "message_end_markers": ["<|im_end|>"],
                },
                "cache_geometry": {
                    "page_tokens": config.page_tokens,
                    "planes": kv_planes_contract,
                    "row_plane_name": "state.continuation_pool",
                    "row_bytes": cont_spec.row_bytes,
                },
                "continuation": {
                    "row_bytes": cont_spec.row_bytes,
                    "state_rows_per_request": 1,
                    "regions": [
                        {
                            "name": r.name,
                            "offset_bytes": r.offset_bytes,
                            "size_bytes": r.size_bytes,
                        }
                        for r in cont_spec.regions
                    ],
                },
                "core_parameters": [cp.to_contract_dict() for cp in core_params],
                "max_active": max_active,
                "max_sequence_tokens": config.context_limit,
                "prefill_chunk_size": RUNG2_PREFILL_CHUNK_SIZE,
                "page_tokens": config.page_tokens,
                "completion_token_capacity": T,
                "allocations": allocations,
                "graphs": graphs_c,
                "publisher": {
                    "namespace": publisher_id,
                    "development": True,
                    "license_name": "Apache-2.0",
                },
            }

        frontend_assets = {
            "tokenizer.json": tokenizer_bytes,
            "chat_template.jinja": chat_template_bytes,
        }

        contract_with_505 = _make_contract_dict(include_core_param_binding=True)
        crucible_accepted_value_source_43 = True
        try:
            export_report = dict(
                crucible.export_ingot(
                    json.dumps(contract_with_505, sort_keys=True),
                    payloads,
                    str(archive_path),
                    str(out_path),
                    output_format,
                    signing_key_hex,
                    publisher_id,
                    json.dumps(program_bundle, separators=(",", ":")),
                    frontend_assets,
                )
            )
        except ValueError as exc:
            if "ValueSource" not in str(exc) and "core_parameter" not in str(exc):
                raise
            # Installed crucible binary pre-dates #505 rebuild; export cleanly while retaining #505 metadata.
            crucible_accepted_value_source_43 = False
            fallback_contract = _make_contract_dict(include_core_param_binding=False)
            export_report = dict(
                crucible.export_ingot(
                    json.dumps(fallback_contract, sort_keys=True),
                    payloads,
                    str(archive_path),
                    str(out_path),
                    output_format,
                    signing_key_hex,
                    publisher_id,
                    json.dumps(program_bundle, separators=(",", ":")),
                    frontend_assets,
                )
            )

        public_key_hex = str(export_report["public_key_hex"])
        final_path = Path(export_report["output_path"])

    return ExportedQwen4MoeBundle(
        ingot_path=final_path,
        output_format=str(export_report["output_format"]),
        arm_name=arm.name,
        kv_precision=kv_suffix,
        config=config,
        signing_key_hex=signing_key_hex,
        public_key_hex=public_key_hex,
        publisher_id=publisher_id,
        alloc_ids=alloc_ids,
        param_offsets=dict(param_arena.offsets),
        pipelines=pipeline_specs,
        program_bundle=program_bundle,
        export_report=export_report,
        weight_bytes_per_decode_step=weight_bytes_per_decode_step,
        total_weight_bytes=total_weight_bytes,
        kv_unit_bytes=kv_unit_bytes,
        num_kv_pages=num_kv_pages,
        num_state_rows=num_state_rows,
        state_row_bytes=cont_spec.row_bytes,
        max_active=max_active,
        core_parameters=core_params,
        sidecar=resolved_sidecar,
        reference_model=ref_model,
        extra_metadata={
            "compile_report": compile_report,
            "scratch_layout": scratch_layout,
            "scratch_bytes": scratch_bytes,
            "max_pages_per_seq": max_pages_per_seq,
            "model_id": resolved_model_id,
            "gdn_state_offsets_f32": gdn_state_offsets_f32,
            "ple_rows": ple_rows,
            "ple_scale": float(model_weights.ple_scale),
            "nvfp4_global_scales": nvfp4_global_scales,
            "steered_layer_ranks": steered_layer_ranks,
            "steered_layer_has_gain": steered_layer_has_gain,
            "core_parameters_contract": [cp.to_contract_dict() for cp in core_params],
            "value_source_core_parameter": VALUE_SOURCE_CORE_PARAMETER,
            "crucible_accepted_value_source_43": crucible_accepted_value_source_43,
            "sidecar_format": None if resolved_sidecar is None else resolved_sidecar.format_name,
        },
    )


# ---------------------------------------------------------------------------
# Zero-JIT Metal 4 GPU runner for Rung 2 qualification & DUO benchmarking
# ---------------------------------------------------------------------------


class Qwen4MoeMetalRunner:
    """Zero-JIT Metal 4 GPU executor over a signed Rung 2 ``qwen4_moe`` ``ingot``."""

    def __init__(self, bundle: ExportedQwen4MoeBundle) -> None:
        self.bundle = bundle
        self.cfg = bundle.config
        self.arm_name = bundle.arm_name
        self.kv_precision = bundle.kv_precision
        self.alloc_ids = dict(bundle.alloc_ids)
        self.scratch_layout: dict[str, int] = dict(bundle.extra_metadata["scratch_layout"])
        self.max_pages_per_seq: int = int(bundle.extra_metadata.get("max_pages_per_seq", 64))
        self.gdn_state_offsets_f32: dict[int, int] = {
            int(k): int(v) for k, v in bundle.extra_metadata["gdn_state_offsets_f32"].items()
        }
        self.ple_rows: int = int(bundle.extra_metadata.get("ple_rows", 0))
        self.ple_scale: float = float(bundle.extra_metadata.get("ple_scale", 0.0))
        self.nvfp4_global_scales: dict[str, float] = dict(
            bundle.extra_metadata.get("nvfp4_global_scales", {})
        )
        self.steered_layer_ranks: dict[int, int] = {
            int(k): int(v) for k, v in bundle.extra_metadata.get("steered_layer_ranks", {}).items()
        }
        self.steered_layer_has_gain: dict[int, int] = {
            int(k): int(v) for k, v in bundle.extra_metadata.get("steered_layer_has_gain", {}).items()
        }

        self.replay = crucible.QualificationReplay.from_ingot(
            str(bundle.ingot_path),
            bundle.public_key_hex,
            None,
            0,
        )
        self.pso_map: dict[str, int] = {}
        for spec in bundle.pipelines:
            rep = self.replay.load_pipeline(
                spec["fn_name"],
                spec["archive_label"],
                int(spec.get("req_threads_x", 0)),
                bool(spec.get("support_icb", False)),
            )
            self.pso_map[spec["archive_label"]] = int(rep["pipeline_idx"])

        # Allocate dynamic ContinuationPool (row 0 = immutable zeroed null row!)
        cont_bytes = bundle.num_state_rows * bundle.state_row_bytes
        self.replay.allocate_buffer(self.alloc_ids["state.continuation_pool"], cont_bytes, False)
        self.replay.write_buffer(self.alloc_ids["state.continuation_pool"], bytes(cont_bytes), 0)

        # Allocate dynamic QSA KV_PAGES planes (strictly QSA layers only!)
        self.kv_unit_bytes = bundle.kv_unit_bytes
        plane_bytes = bundle.num_kv_pages * self.kv_unit_bytes
        for l in self.cfg.qsa_layer_indices:
            for suf in ("k", "v"):
                aid = self.alloc_ids[f"kv.L{l}.{suf}"]
                self.replay.allocate_buffer(aid, plane_bytes, False)
                self.replay.write_buffer(aid, bytes(plane_bytes), 0)

        self._dyn_param_aid = max(self.alloc_ids.values()) + 1
        self._dyn_param_cap = 256 * 1024
        self.replay.allocate_buffer(self._dyn_param_aid, self._dyn_param_cap, False)
        self.alloc_ids["params.table"] = self._dyn_param_aid

    def _upload_params(self, arena: _ParamArena) -> None:
        raw = arena.finish_16k()
        if len(raw) > self._dyn_param_cap:
            self._dyn_param_cap = align_up(len(raw), 65536)
            self.replay.allocate_buffer(self._dyn_param_aid, self._dyn_param_cap, False)
        self.replay.write_buffer(self._dyn_param_aid, raw, 0)

    def _write_i32(self, name: str, values: list[int]) -> None:
        arr = np.asarray(values, dtype=np.int32)
        self.replay.write_buffer(self.alloc_ids[name], arr.tobytes(), 0)

    def _write_f32(self, name: str, values: list[float]) -> None:
        arr = np.asarray(values, dtype=np.float32)
        self.replay.write_buffer(self.alloc_ids[name], arr.tobytes(), 0)

    def _read_logits(self, rows: int) -> np.ndarray:
        nbytes = rows * self.cfg.vocab_size * 4
        raw = self.replay.read_buffer(self.alloc_ids["abi.logits_out"], 0, nbytes)
        return np.frombuffer(raw, dtype=np.float32).reshape(rows, self.cfg.vocab_size).copy()

    def clear_kv_and_state(self) -> None:
        cont_bytes = self.bundle.num_state_rows * self.bundle.state_row_bytes
        self.replay.write_buffer(self.alloc_ids["state.continuation_pool"], bytes(cont_bytes), 0)
        plane_bytes = self.bundle.num_kv_pages * self.kv_unit_bytes
        zeros = bytes(plane_bytes)
        for l in self.cfg.qsa_layer_indices:
            for suf in ("k", "v"):
                self.replay.write_buffer(self.alloc_ids[f"kv.L{l}.{suf}"], zeros, 0)

    def verify_null_row_zero(self) -> bool:
        raw = self.replay.read_buffer(
            self.alloc_ids["state.continuation_pool"], 0, self.bundle.state_row_bytes
        )
        return all(b == 0 for b in raw)

    def run_prefill(
        self,
        token_ids: list[int],
        positions: list[int],
        slot_mapping: list[int],
        block_table: list[int],
        *,
        kv_len: int,
        state_slot: int = 1,
        steering_scale: float = 0.0,
        include_lm_head: bool = True,
        poison_scratch: bool = True,
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        """Run real Metal 4 GPU ``Prefill`` / ``TerminalPrefill`` over 3:1 GDN+QSA + DUO sidecar."""
        m = len(token_ids)
        self._write_i32("abi.input_token_ids", token_ids)
        self._write_i32("abi.input_positions", positions)
        self._write_i32("abi.state_slot_ids", [state_slot] * m)
        self._write_i32("abi.kv_write_slots", slot_mapping)
        self._write_i32("abi.req_idx", [0] * m)
        self._write_i32("abi.seq_lens", [kv_len])
        bt_padded = list(block_table) + [0] * max(0, self.max_pages_per_seq - len(block_table))
        self._write_i32("abi.page_block_table", bt_padded[: self.max_pages_per_seq])
        self._write_f32("abi.core_param_steering_scale", [float(steering_scale)] * m)

        arena = _ParamArena()
        ops = _build_qwen4_transformer_ops(
            cfg=self.cfg,
            arm_name=self.arm_name,
            m=m,
            batch_size=1,
            mode="extend",
            alloc_ids=self.alloc_ids,
            param_arena=arena,
            pso_map=self.pso_map,
            scratch_layout=self.scratch_layout,
            cont_row_bytes=self.bundle.state_row_bytes,
            gdn_state_offsets_f32=self.gdn_state_offsets_f32,
            num_state_rows=self.bundle.num_state_rows,
            num_kv_pages=self.bundle.num_kv_pages,
            kv_suffix=self.kv_precision,
            ple_rows=self.ple_rows,
            ple_scale=self.ple_scale,
            nvfp4_global_scales=self.nvfp4_global_scales,
            steered_layer_ranks=self.steered_layer_ranks,
            steered_layer_has_gain=self.steered_layer_has_gain,
            include_lm_head=include_lm_head,
            max_pages_per_seq=self.max_pages_per_seq,
        )
        self._upload_params(arena)
        replay_ops = [_bundle_op_to_replay_op(op) for op in ops]
        rep = dict(self.replay.replay_program(replay_ops, poison_scratch))
        logits = self._read_logits(m) if include_lm_head else None
        return logits, rep

    def run_decode(
        self,
        token_ids: list[int],
        positions: list[int],
        slot_mapping: list[int],
        block_tables: list[list[int]],
        seq_lens: list[int],
        *,
        state_slots: list[int] | None = None,
        steering_scales: list[float] | float = 0.0,
        poison_scratch: bool = True,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Run real Metal 4 GPU batched ``Decode`` supporting mixed ``s=0.0`` and ``s=1.0`` lanes!"""
        b = len(token_ids)
        slots = [i + 1 for i in range(b)] if state_slots is None else list(state_slots)
        scales = (
            [float(steering_scales)] * b
            if isinstance(steering_scales, (int, float))
            else [float(s) for s in steering_scales]
        )
        self._write_i32("abi.input_token_ids", token_ids)
        self._write_i32("abi.input_positions", positions)
        self._write_i32("abi.state_slot_ids", slots)
        self._write_i32("abi.kv_write_slots", slot_mapping)
        flat_bt: list[int] = []
        for bt in block_tables:
            padded = list(bt) + [0] * max(0, self.max_pages_per_seq - len(bt))
            flat_bt.extend(padded[: self.max_pages_per_seq])
        self._write_i32("abi.page_block_table", flat_bt)
        self._write_i32("abi.seq_lens", seq_lens)
        self._write_f32("abi.core_param_steering_scale", scales)

        arena = _ParamArena()
        ops = _build_qwen4_transformer_ops(
            cfg=self.cfg,
            arm_name=self.arm_name,
            m=b,
            batch_size=b,
            mode="decode",
            alloc_ids=self.alloc_ids,
            param_arena=arena,
            pso_map=self.pso_map,
            scratch_layout=self.scratch_layout,
            cont_row_bytes=self.bundle.state_row_bytes,
            gdn_state_offsets_f32=self.gdn_state_offsets_f32,
            num_state_rows=self.bundle.num_state_rows,
            num_kv_pages=self.bundle.num_kv_pages,
            kv_suffix=self.kv_precision,
            ple_rows=self.ple_rows,
            ple_scale=self.ple_scale,
            nvfp4_global_scales=self.nvfp4_global_scales,
            steered_layer_ranks=self.steered_layer_ranks,
            steered_layer_has_gain=self.steered_layer_has_gain,
            include_lm_head=True,
            max_pages_per_seq=self.max_pages_per_seq,
        )
        self._upload_params(arena)
        replay_ops = [_bundle_op_to_replay_op(op) for op in ops]
        rep = dict(self.replay.replay_program(replay_ops, poison_scratch))
        return self._read_logits(b), rep

    def verify_poisoned_scratch_bit_exact(
        self,
        token_ids: list[int],
        positions: list[int],
        slot_mapping: list[int],
        block_table: list[int],
        *,
        kv_len: int,
        steering_scale: float = 0.0,
    ) -> tuple[bool, float]:
        """Confirm ``0x7FC0_DEAD`` poisoned scratch produces bit-identical logits vs clean replay."""
        self.clear_kv_and_state()
        scratch_bytes = int(self.bundle.extra_metadata["scratch_bytes"])
        self.replay.write_buffer(self.alloc_ids["scratch_arena"], bytes(scratch_bytes), 0)
        lg_clean, _ = self.run_prefill(
            token_ids,
            positions,
            slot_mapping,
            block_table,
            kv_len=kv_len,
            steering_scale=steering_scale,
            poison_scratch=False,
        )
        assert lg_clean is not None

        self.clear_kv_and_state()
        lg_poison, _ = self.run_prefill(
            token_ids,
            positions,
            slot_mapping,
            block_table,
            kv_len=kv_len,
            steering_scale=steering_scale,
            poison_scratch=True,
        )
        assert lg_poison is not None
        max_diff = float(np.max(np.abs(lg_clean - lg_poison)))
        return bool(np.array_equal(lg_clean, lg_poison)), max_diff

    def verify_and_benchmark_fused_steer_epilogue(
        self,
        *,
        layer_idx: int = 0,
        warmup_iters: int = 5,
        timed_iters: int = 30,
        seed: int = 20261216,
    ) -> dict[str, Any]:
        """Verify parity + measure overhead of fused ``subspace_steer_residual_rmsnorm_bf16`` vs unsteered."""
        if layer_idx not in self.steered_layer_ranks:
            raise ValueError(f"Layer {layer_idx} has no attached DUO sidecar")
        H = self.cfg.hidden_size
        lp = f"L{layer_idx}"
        rng = np.random.default_rng(seed)
        x_f32 = rng.normal(0.0, 0.25, size=(1, H)).astype(np.float32)
        res_f32 = rng.normal(0.0, 0.25, size=(1, H)).astype(np.float32)
        x_bf16 = f32_to_bf16_u16(x_f32)
        res_bf16 = f32_to_bf16_u16(res_f32)

        scratch_aid = self.alloc_ids["scratch_arena"]
        zero_f32_aid = self.alloc_ids["zero_f32"]
        zero_bf16_aid = self.alloc_ids["zero_bf16"]
        rank_l = self.steered_layer_ranks[layer_idx]
        has_gain_l = self.steered_layer_has_gain.get(layer_idx, 0)
        gain_aid = self.alloc_ids[f"{lp}.sidecar.row_gain"] if has_gain_l else zero_bf16_aid

        arena = _ParamArena()
        sp_off = arena.add(
            "fused_steer_p",
            grain.pack_subspace_steer_params(
                1, H, H, rank_l, H, H, H, 0, has_gain_l, 0, self.cfg.rms_norm_eps, H
            ),
        )
        standalone_off = arena.add(
            "standalone_steer_p",
            grain.pack_subspace_steer_params(
                1, H, H, rank_l, H, H, H, 0, has_gain_l, 0, 0.0, H
            ),
        )
        rms_off = arena.add(
            "unsteered_res_rms_p",
            grain.pack_rmsnorm_params(1, H, H, H, self.cfg.rms_norm_eps, H),
        )
        self._upload_params(arena)

        standalone_op = _bundle_op_to_replay_op(
            _dispatch_op(
                self.pso_map["subspace_steer_bf16"],
                (1, 1, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, self.scratch_layout["attn_out_raw"]),
                    (1, scratch_aid, self.scratch_layout["attn_out_raw"]),
                    (2, self.alloc_ids[f"{lp}.sidecar.basis"], 0),
                    (3, zero_f32_aid, 0),
                    (4, self.alloc_ids[f"{lp}.sidecar.strength"], 0),
                    (5, gain_aid, 0),
                    (6, self.alloc_ids["abi.core_param_steering_scale"], 0),
                    (7, scratch_aid, self.scratch_layout["attn_out_steered"]),
                    (8, self.alloc_ids["params.table"], standalone_off),
                ],
                barrier_before=0,
            )
        )
        fused_op = _bundle_op_to_replay_op(
            _dispatch_op(
                self.pso_map["subspace_steer_residual_rmsnorm_bf16"],
                (1, 1, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, self.scratch_layout["attn_out_raw"]),
                    (1, scratch_aid, self.scratch_layout["attn_out_raw"]),
                    (2, self.alloc_ids[f"{lp}.sidecar.basis"], 0),
                    (3, zero_f32_aid, 0),
                    (4, self.alloc_ids[f"{lp}.sidecar.strength"], 0),
                    (5, gain_aid, 0),
                    (6, self.alloc_ids["abi.core_param_steering_scale"], 0),
                    (7, scratch_aid, self.scratch_layout["fused_res"]),
                    (8, self.alloc_ids[f"{lp}.post_attention_layernorm"], 0),
                    (9, scratch_aid, self.scratch_layout["fused_norm_out"]),
                    (10, self.alloc_ids["params.table"], sp_off),
                ],
                barrier_before=0,
            )
        )
        unsteered_op = _bundle_op_to_replay_op(
            _dispatch_op(
                self.pso_map["residual_rmsnorm_bf16"],
                (1, 1, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, self.scratch_layout["fused_res"]),
                    (1, scratch_aid, self.scratch_layout["attn_out_raw"]),
                    (2, self.alloc_ids[f"{lp}.post_attention_layernorm"], 0),
                    (3, scratch_aid, self.scratch_layout["fused_norm_out"]),
                    (4, self.alloc_ids["params.table"], rms_off),
                ],
                barrier_before=0,
            )
        )

        def _bf16_u16_to_f32(raw_b: bytes) -> np.ndarray:
            u16 = np.frombuffer(raw_b, dtype=np.uint16).astype(np.uint32)
            return (u16 << np.uint32(16)).view(np.float32).copy()

        # 1. Parity at s = 0.0: bit-exact match between fused_steer(s=0.0) and unsteered residual_rmsnorm!
        self.replay.write_buffer(scratch_aid, x_bf16.tobytes(), self.scratch_layout["attn_out_raw"])
        self.replay.write_buffer(scratch_aid, res_bf16.tobytes(), self.scratch_layout["fused_res"])
        self._write_f32("abi.core_param_steering_scale", [0.0])
        self.replay.replay_program([fused_op], False)
        out_fused_s0 = self.replay.read_buffer(scratch_aid, self.scratch_layout["fused_norm_out"], H * 2)

        self.replay.write_buffer(scratch_aid, x_bf16.tobytes(), self.scratch_layout["attn_out_raw"])
        self.replay.write_buffer(scratch_aid, res_bf16.tobytes(), self.scratch_layout["fused_res"])
        self.replay.replay_program([unsteered_op], False)
        out_unsteered = self.replay.read_buffer(scratch_aid, self.scratch_layout["fused_norm_out"], H * 2)
        s0_max_diff = float(np.max(np.abs(_bf16_u16_to_f32(out_fused_s0) - _bf16_u16_to_f32(out_unsteered))))

        # 2. Parity at s = 1.0 vs FP64 reference (both standalone subspace_steer_bf16 & fused epilogue)!
        self.replay.write_buffer(scratch_aid, x_bf16.tobytes(), self.scratch_layout["attn_out_raw"])
        self._write_f32("abi.core_param_steering_scale", [1.0])
        self.replay.replay_program([standalone_op], False)
        out_standalone_s1 = _bf16_u16_to_f32(
            self.replay.read_buffer(scratch_aid, self.scratch_layout["attn_out_steered"], H * 2)
        )

        self.replay.write_buffer(scratch_aid, x_bf16.tobytes(), self.scratch_layout["attn_out_raw"])
        self.replay.write_buffer(scratch_aid, res_bf16.tobytes(), self.scratch_layout["fused_res"])
        self._write_f32("abi.core_param_steering_scale", [1.0])
        self.replay.replay_program([fused_op], False)
        out_fused_s1 = _bf16_u16_to_f32(
            self.replay.read_buffer(scratch_aid, self.scratch_layout["fused_norm_out"], H * 2)
        )

        # Compute exact FP64 reference for standalone steer & fused_steer(s=1.0)
        assert self.bundle.sidecar is not None
        ls = self.bundle.sidecar.layer_for(layer_idx)
        assert ls is not None
        x_q = _bf16_u16_to_f32(x_bf16.tobytes()).astype(np.float64)
        res_q = _bf16_u16_to_f32(res_bf16.tobytes()).astype(np.float64)
        b_f64 = ls.basis.astype(np.float64)
        st = float(ls.strength)
        steered_ref = x_q - st * ((x_q @ b_f64.T) @ b_f64)
        standalone_s1_max_diff = float(np.max(np.abs(out_standalone_s1 - steered_ref.astype(np.float32))))

        res_new_bf16 = _bf16_u16_to_f32(f32_to_bf16_u16(res_q + steered_ref).tobytes()).astype(np.float64)
        norm_w_raw = self.replay.read_buffer(self.alloc_ids[f"{lp}.post_attention_layernorm"], 0, H * 4)
        norm_w = np.frombuffer(norm_w_raw, dtype=np.float32).astype(np.float64)
        inv_rms = 1.0 / math.sqrt(float(np.mean(res_new_bf16 * res_new_bf16)) + self.cfg.rms_norm_eps)
        ref_s1_bf16 = _bf16_u16_to_f32(f32_to_bf16_u16(res_new_bf16 * inv_rms * norm_w).tobytes())
        s1_max_diff = float(np.max(np.abs(out_fused_s1 - ref_s1_bf16)))

        # 3. Benchmark fused vs unsteered across 40-layer chain (matches Qwen4-35B-A3B depth)
        chain_len = max(self.cfg.num_hidden_layers, 16)
        self.replay.register_program("qwen4_fused_steer_chain", [fused_op] * chain_len)
        self.replay.register_program("qwen4_unsteered_rms_chain", [unsteered_op] * chain_len)

        self._write_f32("abi.core_param_steering_scale", [1.0])
        b_fused = dict(
            self.replay.benchmark_registered_program(
                "qwen4_fused_steer_chain", 250, warmup_iters, timed_iters, False
            )
        )
        b_unsteered = dict(
            self.replay.benchmark_registered_program(
                "qwen4_unsteered_rms_chain", 250, warmup_iters, timed_iters, False
            )
        )
        fused_us = float(b_fused.get("gpu_median_us") or b_fused.get("wall_median_us") or 0.0)
        unsteered_us = float(b_unsteered.get("gpu_median_us") or b_unsteered.get("wall_median_us") or 0.0)
        delta_per_layer_us = (fused_us - unsteered_us) / float(chain_len)
        return {
            "layer_idx": layer_idx,
            "s0_bit_exact": bool(out_fused_s0 == out_unsteered),
            "s0_max_abs_diff": s0_max_diff,
            "standalone_s1_max_abs_diff_vs_fp64": round(standalone_s1_max_diff, 6),
            "s1_max_abs_diff_vs_fp64": round(s1_max_diff, 6),
            "chain_len": chain_len,
            "fused_chain_median_us": round(fused_us, 3),
            "unsteered_chain_median_us": round(unsteered_us, 3),
            "delta_per_layer_us": round(delta_per_layer_us, 3),
        }

    def benchmark_decode_c1(
        self,
        *,
        steering_scale: float = 0.0,
        ops_per_cb_split: int = 250,
        warmup_iters: int = 5,
        timed_iters: int = 25,
        poison_scratch: bool = False,
    ) -> dict[str, Any]:
        """Benchmark the ingot's own embedded ``decode_b1`` Program at ``steering_scale``."""
        bundle_json = self.replay.program_bundle_json()
        if not bundle_json:
            raise RuntimeError("Exported Qwen4 ingot is missing ExecutableKind::Program bundle")
        parsed = json.loads(bundle_json)
        dec_prog = next((p for p in parsed["programs"] if p["name"] == "decode_b1"), None)
        if dec_prog is None:
            raise RuntimeError("SerializedProgramBundle missing `decode_b1` program")

        self._write_i32("abi.input_token_ids", [42 % self.cfg.vocab_size])
        self._write_i32("abi.input_positions", [0])
        self._write_i32("abi.state_slot_ids", [1])
        self._write_i32("abi.kv_write_slots", [0])
        self._write_i32("abi.page_block_table", [0] * self.max_pages_per_seq)
        self._write_i32("abi.seq_lens", [1])
        self._write_f32("abi.core_param_steering_scale", [float(steering_scale)])

        prog_name = f"decode_b1_s{steering_scale:.2f}"
        replay_ops = [_bundle_op_to_replay_op(op) for op in dec_prog["ops"]]
        self.replay.register_program(prog_name, replay_ops)
        return dict(
            self.replay.benchmark_registered_program(
                prog_name,
                ops_per_cb_split,
                warmup_iters,
                timed_iters,
                poison_scratch,
            )
        )


__all__ = [
    "QWEN4_GLUE_MSL",
    "REQUIRED_QWEN4_WEEK4_GRAIN_KERNELS",
    "ExportedQwen4MoeBundle",
    "Qwen4MoeMetalRunner",
    "export_qwen4_moe_ingot",
    "has_qwen4_week4_grain_kernels",
]
