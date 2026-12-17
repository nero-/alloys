"""Real Metal 4 GPU exporter & zero-JIT runner for Rung 3 ``thinkingmachines/Inkling-2-Mini``.

Supports BOTH deterministic synthetic-smoke AND real ``--checkpoint-dir``
(``thinkingmachines/Inkling-2-Mini``) across ``--speculative-method {none,mtp,dflash2}``
(with optional ``--draft-checkpoint-dir`` for ``incoai/Inkling-2-Mini-DFlash2``):
- Streams real checkpoints tensor-by-tensor via ``safetensors.safe_open`` keeping NVFP4
  experts (layers 0..19) natively packed in 4-bit FP4 + E4M3 scales and MXFP8 experts
  (layers 20..23) natively packed in 8-bit FP8 + UE8M0 scales so host RAM stays strictly
  ``<= 32 GiB`` on a 64 GB Apple M5 Pro.
- Compiles ``grain``'s core + M3 MSL 4.1 kernels (``attn_res``, ``sconv``, ``loop_controller``,
  ``situ_moe``, ``ring_verify``, ``dflash2_draft``, ``mtp_dspark`` when registered) plus
  thin Inkling-2-Mini glue kernels into a fat ``[air64 + applegpu]`` ``MTL4Archive``
  (``CaptureBinaries = 2`` only; zero runtime shader JIT).
- Emits live-serving ``Prefill``, ``TerminalPrefill``, ``Decode``, and (for ``mtp`` / ``dflash2``)
  ``Speculative`` (``PROGRAM_KIND_SPECULATIVE = 8``, ``draft_tokens = 7``, ``verify_tokens = 8``,
  ``ring_entries = 10``) programs wired to real ``ValueSource`` bindings so
  ``superalloy run <ingot>`` serves coherent tokens over HTTP.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import struct
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import grain
import numpy as np
import superalloy_crucible as crucible
import torch
from safetensors import safe_open

from alloys.recipes._types import INGOT_PAGE_ALIGN_BYTES, align_up
from alloys.recipes.inkling2_mini.reference import (
    DFlash2Weights,
    Inkling2MiniReference,
    Inkling2MiniWeights,
    Inkling2MtpWeights,
    make_seeded_inkling2_dflash2_reference,
    make_seeded_inkling2_mtp_reference,
    make_seeded_inkling2_reference,
    make_seeded_inkling2_smoke_config,
)
from alloys.recipes.inkling2_mini.spec import (
    INKLING2_MINI_DEFAULT_SAMPLING,
    INKLING2_MINI_GEOMETRY,
    INKLING2_MINI_RECIPE,
    PROGRAM_KIND_SPECULATIVE,
    RUNG3_COMPLETION_TOKEN_CAPACITY_T,
    RUNG3_MAX_ACTIVE,
    RUNG3_MAX_DRAFT_TOKENS,
    RUNG3_PREFILL_CHUNK_SIZE,
    RUNG3_RING_VERIFY_ENTRIES,
    RUNG3_VERIFY_WIDTH,
    VALID_SPECULATIVE_METHODS,
    Inkling2MiniConfig,
    build_inkling2_continuation_layout,
    inkling2_kv_unit_bytes,
)
from alloys.recipes.inkling2_mini.validation import (
    validate_inkling2_dflash2_checkpoint,
    validate_inkling2_mini_checkpoint,
)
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
from alloys.reference.quant_math import (
    dequantize_fp8_e4m3,
    quantize_fp4_e2m1,
    quantize_fp8_e4m3,
    quantize_mxfp8,
)

REQUIRED_INKLING2_M3_GRAIN_KERNELS: tuple[str, ...] = (
    "attn_res",
    "sconv",
    "loop_controller",
    "situ_moe",
    "ring_verify",
    "dflash2_draft",
    "mtp_dspark",
)


def has_inkling2_m3_grain_kernels() -> bool:
    """Return True iff every M3 Inkling-2-Mini & speculator kernel is registered in ``grain``."""
    return all(k in grain.KERNEL_CATALOG for k in REQUIRED_INKLING2_M3_GRAIN_KERNELS)


# ---------------------------------------------------------------------------
# Thin MSL 4.1 Inkling-2-Mini glue kernels (exact looped-core forward,
# relative-bias + sink attention, static/dynamic sconv, SiTU MoE BF16/NVFP4/MXFP8,
# and live-serving ABI 6 ValueSource preparation & finalization).
# ---------------------------------------------------------------------------

INKLING2_GLUE_MSL: str = r"""
#include <metal_stdlib>
#include "grain/common.h"
#include "grain/packed_numeric.h"
#include "grain/abi/sampling.h"
#include "grain/abi/m3_spec_loop.h"

using namespace metal;

struct Ink2GemmParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t A_stride;
    uint32_t B_stride;
    uint32_t C_stride;
    uint32_t _pad0;
    uint32_t _pad1;
};
static_assert(sizeof(Ink2GemmParams) == 32, "Ink2GemmParams must be 32 bytes");

struct Ink2AttnResParams {
    uint32_t M;
    uint32_t H;
    uint32_t num_sources;
    uint32_t has_addend;
    uint32_t has_norm;
    float    eps;
    uint32_t _pad0;
    uint32_t _pad1;
};
static_assert(sizeof(Ink2AttnResParams) == 32, "Ink2AttnResParams must be 32 bytes");

struct Ink2CrossPassParams {
    uint32_t M;
    uint32_t H;
    uint32_t num_streams;
    uint32_t stream_idx;
    uint32_t rank;
    float    eps;
    uint32_t _pad0;
    uint32_t _pad1;
};
static_assert(sizeof(Ink2CrossPassParams) == 32, "Ink2CrossPassParams must be 32 bytes");

struct Ink2SconvParams {
    uint32_t M;
    uint32_t C;
    uint32_t W;
    uint32_t is_dynamic;
    uint32_t kv_heads;
    uint32_t state_row_bytes;
    uint32_t hist_region_off;
    uint32_t num_state_rows;
};
static_assert(sizeof(Ink2SconvParams) == 32, "Ink2SconvParams must be 32 bytes");

struct Ink2ClipAttnParams {
    uint32_t M;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t D;
    uint32_t d_rel;
    uint32_t rel_extent;
    uint32_t window;
    uint32_t is_local;
    float    qk_clip;
    float    rel_clip;
    float    eps;
    float    log_alpha;
    uint32_t log_floor;
    uint32_t kv_cap;
    uint32_t _pad0;
    uint32_t _pad1;
};
static_assert(sizeof(Ink2ClipAttnParams) == 64, "Ink2ClipAttnParams must be 64 bytes");

struct Ink2SituParams {
    uint32_t M;
    uint32_t H;
    uint32_t I;
    uint32_t E;
    uint32_t top_k;
    float    gate_softcap;
    float    up_softcap;
    float    route_scale;
    uint32_t k_padded;
    uint32_t scale_stride;
    float    global_scale_w13;
    float    global_scale_w2;
};
static_assert(sizeof(Ink2SituParams) == 48, "Ink2SituParams must be 48 bytes");

struct Ink2SoftcapParams {
    uint32_t M;
    uint32_t V;
    uint32_t valid_V;
    float    softcap;
};
static_assert(sizeof(Ink2SoftcapParams) == 16, "Ink2SoftcapParams must be 16 bytes");

struct Ink2SamplingParams {
    float    temperature;
    float    top_p;
    float    min_p;
    float    repetition_penalty;
    float    presence_penalty;
    float    frequency_penalty;
    uint32_t top_k;
    uint32_t max_output_tokens;
};
static_assert(sizeof(Ink2SamplingParams) == 32, "Ink2SamplingParams must be 32 bytes");

struct Ink2ForgeStepParams {
    uint32_t B;
    uint32_t C;
    uint32_t T;
    uint32_t vocab_size;
    uint32_t valid_vocab_size;
    uint32_t page_tokens;
    uint32_t max_pages_per_seq;
    uint32_t token_cap;
    uint32_t max_generated;
    int32_t  eos_token_id;
    uint32_t draft_tokens;
    uint32_t ring_entries;
    float    temperature;
    float    top_p;
    uint32_t top_k;
    uint32_t _pad0;
};
static_assert(sizeof(Ink2ForgeStepParams) == 64, "Ink2ForgeStepParams must be 64 bytes");

// Vectorized BF16 GEMV (4 simdgroups/TG, 1 row/simdgroup).
// Dispatch: grid = (div_ceil(N, 4), M, 1), tg = (128, 1, 1)
template <bool OutBF16>
[[kernel]] void ink2_gemv_bf16_impl(
    device const bfloat* A_ptr       [[buffer(0)]],
    device const bfloat* B_ptr       [[buffer(1)]],
    device uchar* C_raw              [[buffer(2)]],
    constant Ink2GemmParams& p       [[buffer(3)]],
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

template [[host_name("ink2_gemv_bf16_f32")]] kernel void ink2_gemv_bf16_impl<false>(
    device const bfloat*, device const bfloat*, device uchar*, constant Ink2GemmParams&, uint2, uint, uint);
template [[host_name("ink2_gemv_bf16_bf16")]] kernel void ink2_gemv_bf16_impl<true>(
    device const bfloat*, device const bfloat*, device uchar*, constant Ink2GemmParams&, uint2, uint, uint);

// Weight-reusing batched BF16 GEMV for M >= 2 (tiles M in chunks of up to 8 rows).
// Reads each BF16 weight element ONCE from DRAM per 8-row tile and accumulates 8 rows in registers!
// Dispatch: grid = (div_ceil(N, 4), div_ceil(M, 8), 1), tg = (128, 1, 1)
template <bool OutBF16>
[[kernel]] void ink2_gemm_smallm_bf16_impl(
    device const bfloat* A_ptr       [[buffer(0)]],
    device const bfloat* B_ptr       [[buffer(1)]],
    device uchar* C_raw              [[buffer(2)]],
    constant Ink2GemmParams& p       [[buffer(3)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint n = tgid.x * 4u + simd_id;
    const uint m_base = tgid.y * 8u;
    if (n >= p.N || m_base >= p.M) {
        return;
    }
    const uint m_cnt = min(8u, p.M - m_base);
    const ulong b_row = grain_offset_2d(n, p.B_stride, 0u);

    const ulong ar0 = grain_offset_2d(m_base, p.A_stride, 0u);
    const ulong ar1 = grain_offset_2d(min(m_base + 1u, p.M - 1u), p.A_stride, 0u);
    const ulong ar2 = grain_offset_2d(min(m_base + 2u, p.M - 1u), p.A_stride, 0u);
    const ulong ar3 = grain_offset_2d(min(m_base + 3u, p.M - 1u), p.A_stride, 0u);
    const ulong ar4 = grain_offset_2d(min(m_base + 4u, p.M - 1u), p.A_stride, 0u);
    const ulong ar5 = grain_offset_2d(min(m_base + 5u, p.M - 1u), p.A_stride, 0u);
    const ulong ar6 = grain_offset_2d(min(m_base + 6u, p.M - 1u), p.A_stride, 0u);
    const ulong ar7 = grain_offset_2d(min(m_base + 7u, p.M - 1u), p.A_stride, 0u);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    const bool aligned4 = ((p.A_stride & 3u) == 0u) && ((p.B_stride & 3u) == 0u);
    uint k_tail = 0u;
    if (aligned4) {
        const uint nvec8 = p.K >> 3u;
        const device bfloat4* b4 = reinterpret_cast<device const bfloat4*>(B_ptr + b_row);
        const device bfloat4* a0 = reinterpret_cast<device const bfloat4*>(A_ptr + ar0);
        const device bfloat4* a1 = reinterpret_cast<device const bfloat4*>(A_ptr + ar1);
        const device bfloat4* a2 = reinterpret_cast<device const bfloat4*>(A_ptr + ar2);
        const device bfloat4* a3 = reinterpret_cast<device const bfloat4*>(A_ptr + ar3);
        const device bfloat4* a4 = reinterpret_cast<device const bfloat4*>(A_ptr + ar4);
        const device bfloat4* a5 = reinterpret_cast<device const bfloat4*>(A_ptr + ar5);
        const device bfloat4* a6 = reinterpret_cast<device const bfloat4*>(A_ptr + ar6);
        const device bfloat4* a7 = reinterpret_cast<device const bfloat4*>(A_ptr + ar7);

        if (m_cnt == 8u) {
            for (uint v = lane; v < nvec8; v += 32u) {
                const uint idx = v * 2u;
                const float4 bv0 = float4(b4[idx]);
                const float4 bv1 = float4(b4[idx + 1u]);
                acc0 += dot(float4(a0[idx]), bv0) + dot(float4(a0[idx + 1u]), bv1);
                acc1 += dot(float4(a1[idx]), bv0) + dot(float4(a1[idx + 1u]), bv1);
                acc2 += dot(float4(a2[idx]), bv0) + dot(float4(a2[idx + 1u]), bv1);
                acc3 += dot(float4(a3[idx]), bv0) + dot(float4(a3[idx + 1u]), bv1);
                acc4 += dot(float4(a4[idx]), bv0) + dot(float4(a4[idx + 1u]), bv1);
                acc5 += dot(float4(a5[idx]), bv0) + dot(float4(a5[idx + 1u]), bv1);
                acc6 += dot(float4(a6[idx]), bv0) + dot(float4(a6[idx + 1u]), bv1);
                acc7 += dot(float4(a7[idx]), bv0) + dot(float4(a7[idx + 1u]), bv1);
            }
        } else if (m_cnt == 7u) {
            for (uint v = lane; v < nvec8; v += 32u) {
                const uint idx = v * 2u;
                const float4 bv0 = float4(b4[idx]);
                const float4 bv1 = float4(b4[idx + 1u]);
                acc0 += dot(float4(a0[idx]), bv0) + dot(float4(a0[idx + 1u]), bv1);
                acc1 += dot(float4(a1[idx]), bv0) + dot(float4(a1[idx + 1u]), bv1);
                acc2 += dot(float4(a2[idx]), bv0) + dot(float4(a2[idx + 1u]), bv1);
                acc3 += dot(float4(a3[idx]), bv0) + dot(float4(a3[idx + 1u]), bv1);
                acc4 += dot(float4(a4[idx]), bv0) + dot(float4(a4[idx + 1u]), bv1);
                acc5 += dot(float4(a5[idx]), bv0) + dot(float4(a5[idx + 1u]), bv1);
                acc6 += dot(float4(a6[idx]), bv0) + dot(float4(a6[idx + 1u]), bv1);
            }
        } else {
            for (uint v = lane; v < nvec8; v += 32u) {
                const uint idx = v * 2u;
                const float4 bv0 = float4(b4[idx]);
                const float4 bv1 = float4(b4[idx + 1u]);
                acc0 += dot(float4(a0[idx]), bv0) + dot(float4(a0[idx + 1u]), bv1);
                if (m_cnt > 1u) acc1 += dot(float4(a1[idx]), bv0) + dot(float4(a1[idx + 1u]), bv1);
                if (m_cnt > 2u) acc2 += dot(float4(a2[idx]), bv0) + dot(float4(a2[idx + 1u]), bv1);
                if (m_cnt > 3u) acc3 += dot(float4(a3[idx]), bv0) + dot(float4(a3[idx + 1u]), bv1);
                if (m_cnt > 4u) acc4 += dot(float4(a4[idx]), bv0) + dot(float4(a4[idx + 1u]), bv1);
                if (m_cnt > 5u) acc5 += dot(float4(a5[idx]), bv0) + dot(float4(a5[idx + 1u]), bv1);
            }
        }
        k_tail = nvec8 << 3u;
    }

    for (uint k = k_tail + lane; k < p.K; k += 32u) {
        const float bk = float(B_ptr[b_row + k]);
        acc0 = fma(float(A_ptr[ar0 + k]), bk, acc0);
        if (m_cnt > 1u) acc1 = fma(float(A_ptr[ar1 + k]), bk, acc1);
        if (m_cnt > 2u) acc2 = fma(float(A_ptr[ar2 + k]), bk, acc2);
        if (m_cnt > 3u) acc3 = fma(float(A_ptr[ar3 + k]), bk, acc3);
        if (m_cnt > 4u) acc4 = fma(float(A_ptr[ar4 + k]), bk, acc4);
        if (m_cnt > 5u) acc5 = fma(float(A_ptr[ar5 + k]), bk, acc5);
        if (m_cnt > 6u) acc6 = fma(float(A_ptr[ar6 + k]), bk, acc6);
        if (m_cnt > 7u) acc7 = fma(float(A_ptr[ar7 + k]), bk, acc7);
    }

    const float tot0 = simd_sum(acc0);
    const float tot1 = (m_cnt > 1u) ? simd_sum(acc1) : 0.0f;
    const float tot2 = (m_cnt > 2u) ? simd_sum(acc2) : 0.0f;
    const float tot3 = (m_cnt > 3u) ? simd_sum(acc3) : 0.0f;
    const float tot4 = (m_cnt > 4u) ? simd_sum(acc4) : 0.0f;
    const float tot5 = (m_cnt > 5u) ? simd_sum(acc5) : 0.0f;
    const float tot6 = (m_cnt > 6u) ? simd_sum(acc6) : 0.0f;
    const float tot7 = (m_cnt > 7u) ? simd_sum(acc7) : 0.0f;

    if (lane == 0u) {
        if constexpr (OutBF16) {
            device bfloat* C = reinterpret_cast<device bfloat*>(C_raw);
            C[grain_offset_2d(m_base, p.C_stride, n)] = bfloat(tot0);
            if (m_cnt > 1u) C[grain_offset_2d(m_base + 1u, p.C_stride, n)] = bfloat(tot1);
            if (m_cnt > 2u) C[grain_offset_2d(m_base + 2u, p.C_stride, n)] = bfloat(tot2);
            if (m_cnt > 3u) C[grain_offset_2d(m_base + 3u, p.C_stride, n)] = bfloat(tot3);
            if (m_cnt > 4u) C[grain_offset_2d(m_base + 4u, p.C_stride, n)] = bfloat(tot4);
            if (m_cnt > 5u) C[grain_offset_2d(m_base + 5u, p.C_stride, n)] = bfloat(tot5);
            if (m_cnt > 6u) C[grain_offset_2d(m_base + 6u, p.C_stride, n)] = bfloat(tot6);
            if (m_cnt > 7u) C[grain_offset_2d(m_base + 7u, p.C_stride, n)] = bfloat(tot7);
        } else {
            device float* C = reinterpret_cast<device float*>(C_raw);
            C[grain_offset_2d(m_base, p.C_stride, n)] = tot0;
            if (m_cnt > 1u) C[grain_offset_2d(m_base + 1u, p.C_stride, n)] = tot1;
            if (m_cnt > 2u) C[grain_offset_2d(m_base + 2u, p.C_stride, n)] = tot2;
            if (m_cnt > 3u) C[grain_offset_2d(m_base + 3u, p.C_stride, n)] = tot3;
            if (m_cnt > 4u) C[grain_offset_2d(m_base + 4u, p.C_stride, n)] = tot4;
            if (m_cnt > 5u) C[grain_offset_2d(m_base + 5u, p.C_stride, n)] = tot5;
            if (m_cnt > 6u) C[grain_offset_2d(m_base + 6u, p.C_stride, n)] = tot6;
            if (m_cnt > 7u) C[grain_offset_2d(m_base + 7u, p.C_stride, n)] = tot7;
        }
    }
}

template [[host_name("ink2_gemm_smallm_bf16_f32")]] kernel void ink2_gemm_smallm_bf16_impl<false>(
    device const bfloat*, device const bfloat*, device uchar*, constant Ink2GemmParams&, uint2, uint, uint);
template [[host_name("ink2_gemm_smallm_bf16_bf16")]] kernel void ink2_gemm_smallm_bf16_impl<true>(
    device const bfloat*, device const bfloat*, device uchar*, constant Ink2GemmParams&, uint2, uint, uint);

// Mask padded token rows (pos < 0 -> zero hidden) + copy into block_bank[0].
// Dispatch: grid = (div_ceil(H, 256), M, 1), tg = (256, 1, 1)
[[kernel]] void ink2_mask_hidden_bf16(
    device bfloat* hidden            [[buffer(0)]],
    device const int* positions      [[buffer(1)]],
    constant Ink2GemmParams& p       [[buffer(2)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    const uint h = gid.x;
    const uint m = gid.y;
    if (m >= p.M || h >= p.K) {
        return;
    }
    if (positions[m] < 0) {
        hidden[grain_offset_2d(m, p.K, h)] = bfloat(0.0f);
    }
}

// Elementwise BF16 copy or residual update: dst = a + b (or dst = a when N==0).
// Dispatch: grid = (div_ceil(K, 256), M, 1), tg = (256, 1, 1)
[[kernel]] void ink2_add3_bf16(
    device const bfloat* a           [[buffer(0)]],
    device const bfloat* b           [[buffer(1)]],
    device const bfloat* c           [[buffer(2)]],
    device bfloat* dst               [[buffer(3)]],
    constant Ink2GemmParams& p       [[buffer(4)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    const uint h = gid.x;
    const uint m = gid.y;
    if (m >= p.M || h >= p.K) {
        return;
    }
    const ulong off = grain_offset_2d(m, p.K, h);
    float s = float(a[off]);
    if (p.N >= 2u) {
        s += float(b[off]);
    }
    if (p.N >= 3u) {
        s += float(c[off]);
    }
    dst[off] = bfloat(s);
}

// Exact attention-residual mixing over stacked sources [num_sources, M, H] (with optional addend on last source).
// Dispatch: grid = (M, 1, 1), tg = (256, 1, 1)
[[kernel]] void ink2_attn_res_mix_bf16(
    device const bfloat* sources     [[buffer(0)]], // [num_sources, M, H]
    device const bfloat* addend      [[buffer(1)]], // [M, H] (when has_addend == 1)
    device const float* query        [[buffer(2)]], // [H] (raw query; scaled by rsqrt(H) here)
    device const float* norm_w       [[buffer(3)]], // [H] (when has_norm == 1)
    device bfloat* out               [[buffer(4)]], // [M, H]
    constant Ink2AttnResParams& p    [[buffer(5)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint m = tgid;
    if (m >= p.M || p.H == 0u || p.num_sources == 0u) {
        return;
    }
    const uint H = p.H;
    const uint S = min(p.num_sources, 16u);
    const float q_scale = rsqrt(float(H));
    const ulong src_stride_rows = ulong(p.M) * ulong(H);

    threadgroup float tg_red[8];
    threadgroup float tg_inv[16];
    threadgroup float tg_score[16];
    threadgroup float tg_prob[16];

    for (uint s = 0u; s < S; ++s) {
        const ulong base = ulong(s) * src_stride_rows + grain_offset_2d(m, H, 0u);
        const bool do_add = (p.has_addend != 0u) && (s + 1u == S);
        float sum_sq = 0.0f;
        float dot_q = 0.0f;
        for (uint h = tid; h < H; h += 256u) {
            float v = float(sources[base + h]);
            if (do_add) {
                v += float(addend[grain_offset_2d(m, H, h)]);
            }
            sum_sq = fma(v, v, sum_sq);
            dot_q = fma(v, query[h] * q_scale, dot_q);
        }
        float sg_sq = simd_sum(sum_sq);
        if (lane == 0u) tg_red[simd_id] = sg_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float tot_sq = simd_sum((lane < 8u) ? tg_red[lane] : 0.0f);
            if (lane == 0u) {
                tg_inv[s] = rsqrt(tot_sq / float(H) + p.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float sg_dot = simd_sum(dot_q);
        if (lane == 0u) tg_red[simd_id] = sg_dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float tot_dot = simd_sum((lane < 8u) ? tg_red[lane] : 0.0f);
            if (lane == 0u) {
                tg_score[s] = tot_dot * tg_inv[s];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float mx = tg_score[0];
        for (uint s = 1u; s < S; ++s) mx = max(mx, tg_score[s]);
        float denom = 0.0f;
        for (uint s = 0u; s < S; ++s) {
            float e = exp(tg_score[s] - mx);
            tg_prob[s] = e;
            denom += e;
        }
        float inv_d = (denom > 0.0f) ? (1.0f / denom) : (1.0f / float(S));
        for (uint s = 0u; s < S; ++s) {
            tg_prob[s] *= inv_d;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compute mixed vector and optional RMSNorm
    float out_sq = 0.0f;
    for (uint h = tid; h < H; h += 256u) {
        float acc = 0.0f;
        for (uint s = 0u; s < S; ++s) {
            const ulong base = ulong(s) * src_stride_rows + grain_offset_2d(m, H, 0u);
            float v = float(sources[base + h]);
            if ((p.has_addend != 0u) && (s + 1u == S)) {
                v += float(addend[grain_offset_2d(m, H, h)]);
            }
            acc = fma(v, tg_prob[s] * tg_inv[s], acc);
        }
        out[grain_offset_2d(m, H, h)] = bfloat(acc);
        out_sq = fma(acc, acc, out_sq);
    }

    if (p.has_norm != 0u) {
        float sg_osq = simd_sum(out_sq);
        if (lane == 0u) tg_red[simd_id] = sg_osq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float tot_osq = simd_sum((lane < 8u) ? tg_red[lane] : 0.0f);
            if (lane == 0u) {
                tg_red[0] = rsqrt(tot_osq / float(H) + p.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float out_inv = tg_red[0];
        for (uint h = tid; h < H; h += 256u) {
            const ulong off = grain_offset_2d(m, H, h);
            out[off] = bfloat(float(out[off]) * out_inv * norm_w[h]);
        }
    }
}

// Cross-pass router prep: normalize s0, s1 -> n0, n1 and compute probs[M, num_streams] = sigmoid((n1-n0) @ q^T).
// Dispatch: grid = (M, 1, 1), tg = (256, 1, 1)
[[kernel]] void ink2_cross_pass_route(
    device const bfloat* s0          [[buffer(0)]],
    device const bfloat* s1          [[buffer(1)]],
    device const float* queries      [[buffer(2)]], // [num_streams, H] (prescaled by rsqrt(H))
    device bfloat* n0_out            [[buffer(3)]],
    device bfloat* n1_out            [[buffer(4)]],
    device float* probs_out          [[buffer(5)]], // [M, num_streams]
    constant Ink2CrossPassParams& p  [[buffer(6)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint m = tgid;
    if (m >= p.M || p.H == 0u) return;
    const uint H = p.H;
    const ulong base = grain_offset_2d(m, H, 0u);
    threadgroup float tg_red[8];

    float sq0 = 0.0f, sq1 = 0.0f;
    for (uint h = tid; h < H; h += 256u) {
        float v0 = float(s0[base + h]);
        float v1 = float(s1[base + h]);
        sq0 = fma(v0, v0, sq0);
        sq1 = fma(v1, v1, sq1);
    }
    float sg0 = simd_sum(sq0);
    if (lane == 0u) tg_red[simd_id] = sg0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float t0 = simd_sum((lane < 8u) ? tg_red[lane] : 0.0f);
        if (lane == 0u) tg_red[0] = rsqrt(t0 / float(H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv0 = tg_red[0];

    float sg1 = simd_sum(sq1);
    if (lane == 0u) tg_red[simd_id] = sg1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float t1 = simd_sum((lane < 8u) ? tg_red[lane] : 0.0f);
        if (lane == 0u) tg_red[0] = rsqrt(t1 / float(H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv1 = tg_red[0];

    for (uint h = tid; h < H; h += 256u) {
        n0_out[base + h] = bfloat(float(s0[base + h]) * inv0);
        n1_out[base + h] = bfloat(float(s1[base + h]) * inv1);
    }
    threadgroup_barrier(mem_flags::mem_device);

    for (uint s = 0u; s < p.num_streams; ++s) {
        float dot = 0.0f;
        const ulong q_base = grain_offset_2d(s, H, 0u);
        for (uint h = tid; h < H; h += 256u) {
            const float diff = float(n1_out[base + h]) - float(n0_out[base + h]);
            dot = fma(diff, queries[q_base + h], dot);
        }
        float sgd = simd_sum(dot);
        if (lane == 0u) tg_red[simd_id] = sgd;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float tot = simd_sum((lane < 8u) ? tg_red[lane] : 0.0f);
            if (lane == 0u) {
                probs_out[grain_offset_2d(m, p.num_streams, s)] = 1.0f / (1.0f + exp(-tot));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Build [norm(h), norm(msg)] -> cat[M, 2H] for cross-pass gate.
// Dispatch: grid = (M, 1, 1), tg = (256, 1, 1)
[[kernel]] void ink2_cross_pass_norm_cat(
    device const bfloat* hidden      [[buffer(0)]],
    device const bfloat* n0          [[buffer(1)]],
    device const bfloat* n1          [[buffer(2)]],
    device const float* probs        [[buffer(3)]],
    device bfloat* cat_out           [[buffer(4)]], // [M, 2H]
    constant Ink2CrossPassParams& p  [[buffer(5)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint m = tgid;
    if (m >= p.M || p.H == 0u) return;
    const uint H = p.H;
    const ulong base = grain_offset_2d(m, H, 0u);
    const float p1 = probs[grain_offset_2d(m, p.num_streams, p.stream_idx)];
    threadgroup float tg_red[8];

    float sq_h = 0.0f, sq_m = 0.0f;
    for (uint h = tid; h < H; h += 256u) {
        float hv = float(hidden[base + h]);
        float mv = (1.0f - p1) * float(n0[base + h]) + p1 * float(n1[base + h]);
        sq_h = fma(hv, hv, sq_h);
        sq_m = fma(mv, mv, sq_m);
    }
    float sg_h = simd_sum(sq_h);
    if (lane == 0u) tg_red[simd_id] = sg_h;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float th = simd_sum((lane < 8u) ? tg_red[lane] : 0.0f);
        if (lane == 0u) tg_red[0] = rsqrt(th / float(H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_h = tg_red[0];

    float sg_m = simd_sum(sq_m);
    if (lane == 0u) tg_red[simd_id] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float tm = simd_sum((lane < 8u) ? tg_red[lane] : 0.0f);
        if (lane == 0u) tg_red[0] = rsqrt(tm / float(H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_m = tg_red[0];

    const ulong cbase = grain_offset_2d(m, 2u * H, 0u);
    for (uint h = tid; h < H; h += 256u) {
        float hv = float(hidden[base + h]);
        float mv = (1.0f - p1) * float(n0[base + h]) + p1 * float(n1[base + h]);
        cat_out[cbase + h] = bfloat(hv * inv_h);
        cat_out[cbase + H + h] = bfloat(mv * inv_m);
    }
}

GRAIN_INLINE float ink2_clamp_tanh(float z) {
    if (z >= 20.0f) return 1.0f;
    if (z <= -20.0f) return -1.0f;
    return tanh(z);
}

// Apply (1 - tanh(forget)) * hidden + tanh(gain) * msg -> weighted RMSNorm.
// Dispatch: grid = (M, 1, 1), tg = (256, 1, 1)
[[kernel]] void ink2_cross_pass_mix_norm(
    device const bfloat* hidden      [[buffer(0)]],
    device const bfloat* n0          [[buffer(1)]],
    device const bfloat* n1          [[buffer(2)]],
    device const float* probs        [[buffer(3)]],
    device const float* forget_raw   [[buffer(4)]], // [M, H]
    device const float* gain_raw     [[buffer(5)]], // [M, H]
    device const float* norm_w       [[buffer(6)]], // [H]
    device bfloat* out               [[buffer(7)]], // [M, H]
    constant Ink2CrossPassParams& p  [[buffer(8)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint m = tgid;
    if (m >= p.M || p.H == 0u) return;
    const uint H = p.H;
    const ulong base = grain_offset_2d(m, H, 0u);
    const float p1 = probs[grain_offset_2d(m, p.num_streams, p.stream_idx)];
    threadgroup float tg_red[8];

    float sq = 0.0f;
    for (uint h = tid; h < H; h += 256u) {
        float hv = float(hidden[base + h]);
        float mv = (1.0f - p1) * float(n0[base + h]) + p1 * float(n1[base + h]);
        float f = ink2_clamp_tanh(forget_raw[base + h]);
        float g = ink2_clamp_tanh(gain_raw[base + h]);
        float mx = (1.0f - f) * hv + g * mv;
        out[base + h] = bfloat(mx);
        sq = fma(mx, mx, sq);
    }
    float sg = simd_sum(sq);
    if (lane == 0u) tg_red[simd_id] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float tot = simd_sum((lane < 8u) ? tg_red[lane] : 0.0f);
        if (lane == 0u) tg_red[0] = rsqrt(tot / float(H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = tg_red[0];
    for (uint h = tid; h < H; h += 256u) {
        out[base + h] = bfloat(float(out[base + h]) * inv * norm_w[h]);
    }
}

// Causal static or dynamic short conv over [M, C] with ContinuationPool history (null-row-0 immutable!).
// Dispatch: grid = (div_ceil(C, 256), 1, 1), tg = (256, 1, 1)
[[kernel]] void ink2_sconv_bf16(
    device const bfloat* x           [[buffer(0)]], // [M, C]
    device const bfloat* static_w    [[buffer(1)]], // static: [C, W]; dynamic: [W, C]
    device const bfloat* dyn_w       [[buffer(2)]], // dynamic: [M, kv_heads, W]
    device const int* positions      [[buffer(3)]], // [M]
    device const int* state_slots    [[buffer(4)]], // [1] (slot 0 = immutable null row!)
    device uchar* cont_pool          [[buffer(5)]], // ContinuationPool
    device bfloat* out               [[buffer(6)]], // [M, C]
    constant Ink2SconvParams& p      [[buffer(7)]],
    uint c                           [[thread_position_in_grid]])
{
    if (c >= p.C || p.M == 0u || p.W < 2u) return;
    const uint W = p.W;
    const uint hist_len = W - 1u;
    const int slot_i = state_slots[0];
    const bool valid_slot = (slot_i > 0) && (uint(slot_i) < p.num_state_rows);
    device bfloat* hist = valid_slot
        ? reinterpret_cast<device bfloat*>(cont_pool + ulong(uint(slot_i)) * ulong(p.state_row_bytes) + ulong(p.hist_region_off))
        : nullptr;

    float hbuf[8];
    for (uint k = 0u; k < hist_len && k < 8u; ++k) {
        hbuf[k] = (hist != nullptr) ? float(hist[grain_offset_2d(k, p.C, c)]) : 0.0f;
    }

    const float norm_scale = (p.is_dynamic != 0u) ? rsqrt(float(2u * W + 1u)) : rsqrt(float(W + 1u));
    const uint head_dim = (p.kv_heads > 0u) ? (p.C / p.kv_heads) : p.C;
    const uint h_idx = (head_dim > 0u) ? (c / head_dim) : 0u;

    for (uint m = 0u; m < p.M; ++m) {
        const int pos = positions[m];
        if (pos < 0) {
            out[grain_offset_2d(m, p.C, c)] = bfloat(0.0f);
            continue;
        }
        const float x_cur = float(x[grain_offset_2d(m, p.C, c)]);
        float acc = x_cur;
        for (uint lag = 0u; lag < W; ++lag) {
            float xv = 0.0f;
            if (int(lag) <= pos) {
                if (lag == 0u) {
                    xv = x_cur;
                } else {
                    // hbuf shifts by 1 after every active m, so hbuf[hist_len - lag]
                    // is ALWAYS exact lag positions prior for both m == 0 and m > 0.
                    const uint hi = hist_len - lag;
                    xv = (hi < 8u) ? hbuf[hi] : 0.0f;
                }
            }
            float wv = 0.0f;
            if (p.is_dynamic != 0u) {
                wv = float(static_w[grain_offset_2d(lag, p.C, c)])
                   + float(dyn_w[ulong(m) * ulong(p.kv_heads * W) + ulong(h_idx * W + lag)]);
            } else {
                const uint tap = W - 1u - lag;
                wv = float(static_w[grain_offset_2d(c, W, tap)]);
            }
            acc = fma(wv, xv, acc);
        }
        out[grain_offset_2d(m, p.C, c)] = bfloat(acc * norm_scale);

        // Shift tail history
        for (uint k = 0u; k + 1u < hist_len && k + 1u < 8u; ++k) {
            hbuf[k] = hbuf[k + 1u];
        }
        if (hist_len > 0u) {
            hbuf[hist_len - 1u] = x_cur;
        }
    }

    if (hist != nullptr) {
        for (uint k = 0u; k < hist_len && k < 8u; ++k) {
            hist[grain_offset_2d(k, p.C, c)] = bfloat(hbuf[k]);
        }
    }
}

// Q/K/Rel L2 clip + gainless Value RMSNorm + KV cache write (single-sequence contiguous cache [kv_cap, Hkv, D]).
// Dispatch: grid = (Hq, M, 1), tg = (64, 1, 1)
[[kernel]] void ink2_qk_clip_vnorm_kvwrite(
    device bfloat* Q                 [[buffer(0)]], // [M, Hq * D] (in-place clipped)
    device const bfloat* K_in        [[buffer(1)]], // [M, Hkv * D]
    device const bfloat* V_in        [[buffer(2)]], // [M, Hkv * D]
    device bfloat* Rel               [[buffer(3)]], // [M, Hq * d_rel] (in-place clipped)
    device const float* q_scale      [[buffer(4)]], // [Hq]
    device const float* rel_scale    [[buffer(5)]], // [Hq]
    device const int* positions      [[buffer(6)]], // [M]
    device bfloat* K_cache           [[buffer(7)]], // [kv_cap, Hkv * D]
    device bfloat* V_cache           [[buffer(8)]], // [kv_cap, Hkv * D]
    constant Ink2ClipAttnParams& p   [[buffer(9)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    const uint h = tgid.x;
    const uint m = tgid.y;
    if (m >= p.M || h >= p.Hq) return;
    const int pos = positions[m];
    float tau = 1.0f;
    if (p.is_local == 0u && pos >= 0) {
        float ratio = max(float(pos + 1) / float(p.log_floor), 1.0f);
        tau = 1.0f + p.log_alpha * log(ratio);
    }

    // 1. Q L2 clip + learned per-element [Hq, D] scale + tau
    threadgroup float tg_sq[64];
    const ulong q_base = ulong(m) * ulong(p.Hq * p.D) + ulong(h * p.D);
    const ulong qs_base = ulong(h) * ulong(p.D);
    float sq = 0.0f;
    for (uint d = tid; d < p.D; d += 64u) {
        float v = float(Q[q_base + d]) * q_scale[qs_base + d];
        sq = fma(v, v, sq);
    }
    tg_sq[tid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 32u; st > 0u; st >>= 1u) {
        if (tid < st) tg_sq[tid] += tg_sq[tid + st];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float q_clip_mul = min(1.0f, p.qk_clip / (sqrt(tg_sq[0]) + p.eps)) * tau;
    for (uint d = tid; d < p.D; d += 64u) {
        Q[q_base + d] = bfloat(float(Q[q_base + d]) * q_scale[qs_base + d] * q_clip_mul);
    }

    // 2. Rel L2 clip + learned per-element [Hq, d_rel] scale + tau
    const ulong r_base = ulong(m) * ulong(p.Hq * p.d_rel) + ulong(h * p.d_rel);
    const ulong rs_base = ulong(h) * ulong(p.d_rel);
    float rsq = 0.0f;
    for (uint d = tid; d < p.d_rel; d += 64u) {
        float v = float(Rel[r_base + d]) * rel_scale[rs_base + d];
        rsq = fma(v, v, rsq);
    }
    tg_sq[tid] = rsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 32u; st > 0u; st >>= 1u) {
        if (tid < st) tg_sq[tid] += tg_sq[tid + st];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float r_clip_mul = min(1.0f, p.rel_clip / (sqrt(tg_sq[0]) + p.eps)) * tau;
    for (uint d = tid; d < p.d_rel; d += 64u) {
        Rel[r_base + d] = bfloat(float(Rel[r_base + d]) * rel_scale[rs_base + d] * r_clip_mul);
    }

    // 3. K L2 clip & V gainless RMSNorm -> write to KV cache at slot `pos`
    if (h < p.Hkv && pos >= 0 && uint(pos) < p.kv_cap) {
        const ulong kv_in_base = ulong(m) * ulong(p.Hkv * p.D) + ulong(h * p.D);
        const ulong kv_out_base = ulong(uint(pos)) * ulong(p.Hkv * p.D) + ulong(h * p.D);
        float ksq = 0.0f, vsq = 0.0f;
        for (uint d = tid; d < p.D; d += 64u) {
            float kv = float(K_in[kv_in_base + d]);
            float vv = float(V_in[kv_in_base + d]);
            ksq = fma(kv, kv, ksq);
            vsq = fma(vv, vv, vsq);
        }
        tg_sq[tid] = ksq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = 32u; st > 0u; st >>= 1u) {
            if (tid < st) tg_sq[tid] += tg_sq[tid + st];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float k_mul = min(1.0f, p.qk_clip / (sqrt(tg_sq[0]) + p.eps));

        tg_sq[tid] = vsq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = 32u; st > 0u; st >>= 1u) {
            if (tid < st) tg_sq[tid] += tg_sq[tid + st];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float v_inv = rsqrt(tg_sq[0] / float(p.D) + p.eps);

        for (uint d = tid; d < p.D; d += 64u) {
            K_cache[kv_out_base + d] = bfloat(float(K_in[kv_in_base + d]) * k_mul);
            V_cache[kv_out_base + d] = bfloat(float(V_in[kv_in_base + d]) * v_inv);
        }
    }
}

// Causal sliding-window / global GQA with relative distance bias + attention sink + head output gate.
// Dispatch: grid = (Hq, M, 1), tg = (64, 1, 1)
[[kernel]] void ink2_rel_sink_attn_bf16(
    device const bfloat* Q           [[buffer(0)]], // [M, Hq * D]
    device const bfloat* K_cache     [[buffer(1)]], // [kv_cap, Hkv * D]
    device const bfloat* V_cache     [[buffer(2)]], // [kv_cap, Hkv * D]
    device const bfloat* Rel         [[buffer(3)]], // [M, Hq * d_rel]
    device const bfloat* rel_proj    [[buffer(4)]], // [d_rel, rel_extent]
    device const float* sink         [[buffer(5)]], // [M, Hq]
    device const bfloat* gate        [[buffer(6)]], // [M, Hq * D]
    device const int* positions      [[buffer(7)]], // [M]
    device bfloat* out               [[buffer(8)]], // [M, Hq * D]
    constant Ink2ClipAttnParams& p   [[buffer(9)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    const uint h = tgid.x;
    const uint m = tgid.y;
    if (m >= p.M || h >= p.Hq) return;
    const int q_pos = positions[m];
    const ulong q_base = ulong(m) * ulong(p.Hq * p.D) + ulong(h * p.D);
    if (q_pos < 0) {
        for (uint d = tid; d < p.D; d += 64u) {
            out[q_base + d] = bfloat(0.0f);
        }
        return;
    }

    const uint gqa = p.Hq / p.Hkv;
    const uint kvh = h / gqa;
    const uint first_k = (p.is_local != 0u && uint(q_pos) + 1u > p.window)
        ? (uint(q_pos) + 1u - p.window)
        : 0u;
    const uint end_k = min(uint(q_pos) + 1u, p.kv_cap);
    const float sm_scale = rsqrt(float(p.D));
    const ulong r_base = ulong(m) * ulong(p.Hq * p.d_rel) + ulong(h * p.d_rel);

    // Online softmax seeded with attention sink (virtual key with value = 0)
    float m_max = sink[ulong(m) * ulong(p.Hq) + ulong(h)];
    float l_sum = 1.0f;
    float acc_d[4] = {0.0f, 0.0f, 0.0f, 0.0f}; // supports D up to 256 (4 elems/thread @ tg=64)
    threadgroup float tg_dot[64];

    for (uint kpos = first_k; kpos < end_k; ++kpos) {
        const ulong kv_base = ulong(kpos) * ulong(p.Hkv * p.D) + ulong(kvh * p.D);
        float p_dot = 0.0f;
        for (uint d = tid; d < p.D; d += 64u) {
            p_dot = fma(float(Q[q_base + d]), float(K_cache[kv_base + d]), p_dot);
        }
        tg_dot[tid] = p_dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = 32u; st > 0u; st >>= 1u) {
            if (tid < st) tg_dot[tid] += tg_dot[tid + st];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float score = tg_dot[0] * sm_scale;
        // Add relative bias for dist = clamp(q_pos - kpos, 0, rel_extent - 1)
        const uint dist = min(uint(q_pos) - kpos, p.rel_extent - 1u);
        float rb = 0.0f;
        for (uint r = 0u; r < p.d_rel; ++r) {
            rb = fma(float(Rel[r_base + r]), float(rel_proj[ulong(r) * ulong(p.rel_extent) + ulong(dist)]), rb);
        }
        score += rb;

        const float new_max = max(m_max, score);
        const float rescale = exp(m_max - new_max);
        const float w_k = exp(score - new_max);
        l_sum = l_sum * rescale + w_k;
        m_max = new_max;
        for (uint i = 0u; i < 4u; ++i) {
            const uint d = tid + i * 64u;
            if (d < p.D) {
                acc_d[i] = acc_d[i] * rescale + w_k * float(V_cache[kv_base + d]);
            }
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint i = 0u; i < 4u; ++i) {
        const uint d = tid + i * 64u;
        if (d < p.D) {
            const float g = 1.0f / (1.0f + exp(-float(gate[q_base + d])));
            out[q_base + d] = bfloat((acc_d[i] * inv_l) * g);
        }
    }
}

// Inkling-2-Mini sigmoid + gate.bias top-k router with route_scale.
// Dispatch: grid = (M, 1, 1), tg = (128, 1, 1)
[[kernel]] void ink2_router_situ_topk_f32(
    device const float* logits       [[buffer(0)]], // [M, E]
    device const float* bias         [[buffer(1)]], // [E]
    device int* out_ids              [[buffer(2)]], // [M, top_k]
    device float* out_weights        [[buffer(3)]], // [M, top_k]
    constant Ink2SituParams& p       [[buffer(4)]],
    uint m                           [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    if (m >= p.M || tid != 0u) return;
    const uint E = p.E;
    const uint K = p.top_k;
    const ulong l_base = grain_offset_2d(m, E, 0u);
    const ulong o_base = grain_offset_2d(m, K, 0u);

    int sel_ids[16];
    float sel_scores[16];
    float sel_biased[16];
    for (uint k = 0u; k < K && k < 16u; ++k) {
        sel_ids[k] = -1;
        sel_scores[k] = 0.0f;
        sel_biased[k] = -INFINITY;
    }

    for (uint e = 0u; e < E; ++e) {
        const float s = 1.0f / (1.0f + exp(-logits[l_base + e]));
        const float b = s + bias[e];
        // Find worst among current top-K
        uint worst = 0u;
        for (uint k = 1u; k < K; ++k) {
            if (sel_biased[k] < sel_biased[worst] ||
                (sel_biased[k] == sel_biased[worst] && sel_ids[k] > sel_ids[worst])) {
                worst = k;
            }
        }
        if (b > sel_biased[worst] || (b == sel_biased[worst] && int(e) < sel_ids[worst])) {
            sel_ids[worst] = int(e);
            sel_scores[worst] = s;
            sel_biased[worst] = b;
        }
    }

    float denom = 0.0f;
    for (uint k = 0u; k < K; ++k) denom += sel_scores[k];
    const float scale = (denom > 0.0f) ? (p.route_scale / denom) : (p.route_scale / float(K));
    for (uint k = 0u; k < K; ++k) {
        out_ids[o_base + k] = sel_ids[k];
        out_weights[o_base + k] = sel_scores[k] * scale;
    }
}

// GPU-indexed BF16 SiTU MoE FFN (gate + up -> SiTU * weight -> down -> accumulate across top_k).
// Dispatch: grid = (div_ceil(I, 4), M * top_k, 1), tg = (128, 1, 1)
[[kernel]] void ink2_situ_moe_w13_bf16(
    device const bfloat* A           [[buffer(0)]], // [M, H]
    device const bfloat* W_gate      [[buffer(1)]], // [E, I, H]
    device const bfloat* W_up        [[buffer(2)]], // [E, I, H]
    device const int* expert_ids     [[buffer(3)]], // [M * top_k]
    device const float* expert_w     [[buffer(4)]], // [M * top_k]
    device bfloat* act_out           [[buffer(5)]], // [M * top_k, I]
    constant Ink2SituParams& p       [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint i = tgid.x * 4u + simd_id;
    const uint r = tgid.y;
    if (i >= p.I || r >= p.M * p.top_k) return;
    const int eid = expert_ids[r];
    if (eid < 0 || uint(eid) >= p.E) {
        if (lane == 0u) act_out[grain_offset_2d(r, p.I, i)] = bfloat(0.0f);
        return;
    }
    const uint m = r / p.top_k;
    const ulong a_base = grain_offset_2d(m, p.H, 0u);
    const ulong w_base = (ulong(uint(eid)) * ulong(p.I) + ulong(i)) * ulong(p.H);
    float sg = 0.0f, su = 0.0f;
    for (uint k = lane; k < p.H; k += 32u) {
        const float x = float(A[a_base + k]);
        sg = fma(x, float(W_gate[w_base + k]), sg);
        su = fma(x, float(W_up[w_base + k]), su);
    }
    const float g = simd_sum(sg);
    const float u = simd_sum(su);
    if (lane == 0u) {
        const float sig_g = 1.0f / (1.0f + exp(-g));
        const float g_cap = p.gate_softcap * ink2_clamp_tanh(g / p.gate_softcap);
        const float u_cap = p.up_softcap * ink2_clamp_tanh(u / p.up_softcap);
        act_out[grain_offset_2d(r, p.I, i)] = bfloat(((g_cap * sig_g) * u_cap) * expert_w[r]);
    }
}

// GPU-indexed BF16 MoE down_proj + top_k reduction -> [M, H].
// Dispatch: grid = (div_ceil(H, 4), M, 1), tg = (128, 1, 1)
[[kernel]] void ink2_situ_moe_w2_bf16(
    device const bfloat* act         [[buffer(0)]], // [M * top_k, I]
    device const bfloat* W_down      [[buffer(1)]], // [E, H, I]
    device const int* expert_ids     [[buffer(2)]], // [M * top_k]
    device bfloat* out               [[buffer(3)]], // [M, H]
    constant Ink2SituParams& p       [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x * 4u + simd_id;
    const uint m = tgid.y;
    if (h >= p.H || m >= p.M) return;
    float total = 0.0f;
    for (uint slot = 0u; slot < p.top_k; ++slot) {
        const uint r = m * p.top_k + slot;
        const int eid = expert_ids[r];
        if (eid < 0 || uint(eid) >= p.E) continue;
        const ulong a_base = grain_offset_2d(r, p.I, 0u);
        const ulong w_base = (ulong(uint(eid)) * ulong(p.H) + ulong(h)) * ulong(p.I);
        float s = 0.0f;
        for (uint k = lane; k < p.I; k += 32u) {
            s = fma(float(act[a_base + k]), float(W_down[w_base + k]), s);
        }
        total += simd_sum(s);
    }
    if (lane == 0u) {
        out[grain_offset_2d(m, p.H, h)] = bfloat(total);
    }
}

// Lossless NVFP4 (block-16 E2M1 + E4M3 + per-expert outer scale) SiTU MoE w13 (interleaved/split).
// Dispatch: grid = (div_ceil(I, 4), M * top_k, 1), tg = (128, 1, 1)
[[kernel]] void ink2_situ_moe_w13_nvfp4(
    device const bfloat* A           [[buffer(0)]], // [M, H]
    device const uchar* W_packed     [[buffer(1)]], // [E, 2*I, k_padded/2] (row 0..I-1 = gate, I..2I-1 = up)
    device const uchar* W_scales     [[buffer(2)]], // [E, 2*I, k_padded/16]
    device const float* W_outer      [[buffer(3)]], // [E] per-expert outer scale
    device const int* expert_ids     [[buffer(4)]], // [M * top_k]
    device const float* expert_w     [[buffer(5)]], // [M * top_k]
    device bfloat* act_out           [[buffer(6)]], // [M * top_k, I]
    constant Ink2SituParams& p       [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint i = tgid.x * 4u + simd_id;
    const uint r = tgid.y;
    if (i >= p.I || r >= p.M * p.top_k) return;
    const int eid = expert_ids[r];
    if (eid < 0 || uint(eid) >= p.E) {
        if (lane == 0u) act_out[grain_offset_2d(r, p.I, i)] = bfloat(0.0f);
        return;
    }
    const uint m = r / p.top_k;
    const uint nblk32 = p.H / 32u;
    const ulong row_bytes = ulong(p.k_padded >> 1u);
    const ulong s_stride = ulong(p.scale_stride);
    const ulong g_row = ulong(uint(eid)) * ulong(2u * p.I) + ulong(2u * i);
    const ulong u_row = g_row + 1ull;

    float4 ag = float4(0.0f), au = float4(0.0f);
    for (uint blk = lane; blk < nblk32; blk += 32u) {
        const device bfloat4* x4 = reinterpret_cast<device const bfloat4*>(
            A + grain_offset_2d(m, p.H, blk * 32u));
        const uint4 rg = *reinterpret_cast<device const uint4*>(W_packed + g_row * row_bytes + ulong(blk) * 16ull);
        const uchar sg0 = W_scales[g_row * s_stride + 2ull * ulong(blk)];
        const uchar sg1 = W_scales[g_row * s_stride + 2ull * ulong(blk) + 1ull];
        ag = fma(float4(x4[0]), grain_unpack_4o6_4(ushort(rg.x), sg0), ag);
        ag = fma(float4(x4[1]), grain_unpack_4o6_4(ushort(rg.x >> 16u), sg0), ag);
        ag = fma(float4(x4[2]), grain_unpack_4o6_4(ushort(rg.y), sg0), ag);
        ag = fma(float4(x4[3]), grain_unpack_4o6_4(ushort(rg.y >> 16u), sg0), ag);
        ag = fma(float4(x4[4]), grain_unpack_4o6_4(ushort(rg.z), sg1), ag);
        ag = fma(float4(x4[5]), grain_unpack_4o6_4(ushort(rg.z >> 16u), sg1), ag);
        ag = fma(float4(x4[6]), grain_unpack_4o6_4(ushort(rg.w), sg1), ag);
        ag = fma(float4(x4[7]), grain_unpack_4o6_4(ushort(rg.w >> 16u), sg1), ag);

        const uint4 ru = *reinterpret_cast<device const uint4*>(W_packed + u_row * row_bytes + ulong(blk) * 16ull);
        const uchar su0 = W_scales[u_row * s_stride + 2ull * ulong(blk)];
        const uchar su1 = W_scales[u_row * s_stride + 2ull * ulong(blk) + 1ull];
        au = fma(float4(x4[0]), grain_unpack_4o6_4(ushort(ru.x), su0), au);
        au = fma(float4(x4[1]), grain_unpack_4o6_4(ushort(ru.x >> 16u), su0), au);
        au = fma(float4(x4[2]), grain_unpack_4o6_4(ushort(ru.y), su0), au);
        au = fma(float4(x4[3]), grain_unpack_4o6_4(ushort(ru.y >> 16u), su0), au);
        au = fma(float4(x4[4]), grain_unpack_4o6_4(ushort(ru.z), su1), au);
        au = fma(float4(x4[5]), grain_unpack_4o6_4(ushort(ru.z >> 16u), su1), au);
        au = fma(float4(x4[6]), grain_unpack_4o6_4(ushort(ru.w), su1), au);
        au = fma(float4(x4[7]), grain_unpack_4o6_4(ushort(ru.w >> 16u), su1), au);
    }
    const float osc = W_outer[uint(eid)];
    const float g = simd_sum((ag.x + ag.y) + (ag.z + ag.w)) * osc;
    const float u = simd_sum((au.x + au.y) + (au.z + au.w)) * osc;
    if (lane == 0u) {
        const float sig_g = 1.0f / (1.0f + exp(-g));
        const float g_cap = p.gate_softcap * ink2_clamp_tanh(g / p.gate_softcap);
        const float u_cap = p.up_softcap * ink2_clamp_tanh(u / p.up_softcap);
        act_out[grain_offset_2d(r, p.I, i)] = bfloat(((g_cap * sig_g) * u_cap) * expert_w[r]);
    }
}

// Lossless NVFP4 SiTU MoE w2 + top_k reduction -> [M, H].
// Dispatch: grid = (div_ceil(H, 4), M, 1), tg = (128, 1, 1)
[[kernel]] void ink2_situ_moe_w2_nvfp4(
    device const bfloat* act         [[buffer(0)]], // [M * top_k, I]
    device const uchar* W_packed     [[buffer(1)]], // [E, H, k_padded/2]
    device const uchar* W_scales     [[buffer(2)]], // [E, H, k_padded/16]
    device const float* W_outer      [[buffer(3)]], // [E]
    device const int* expert_ids     [[buffer(4)]], // [M * top_k]
    device bfloat* out               [[buffer(5)]], // [M, H]
    constant Ink2SituParams& p       [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x * 4u + simd_id;
    const uint m = tgid.y;
    if (h >= p.H || m >= p.M) return;
    const uint nblk32 = p.I / 32u;
    const ulong row_bytes = ulong(p.k_padded >> 1u);
    const ulong s_stride = ulong(p.scale_stride);
    float total = 0.0f;
    for (uint slot = 0u; slot < p.top_k; ++slot) {
        const uint r = m * p.top_k + slot;
        const int eid = expert_ids[r];
        if (eid < 0 || uint(eid) >= p.E) continue;
        const ulong w_row = ulong(uint(eid)) * ulong(p.H) + ulong(h);
        float4 acc = float4(0.0f);
        for (uint blk = lane; blk < nblk32; blk += 32u) {
            const device bfloat4* x4 = reinterpret_cast<device const bfloat4*>(
                act + grain_offset_2d(r, p.I, blk * 32u));
            const uint4 rw = *reinterpret_cast<device const uint4*>(W_packed + w_row * row_bytes + ulong(blk) * 16ull);
            const uchar s0 = W_scales[w_row * s_stride + 2ull * ulong(blk)];
            const uchar s1 = W_scales[w_row * s_stride + 2ull * ulong(blk) + 1ull];
            acc = fma(float4(x4[0]), grain_unpack_4o6_4(ushort(rw.x), s0), acc);
            acc = fma(float4(x4[1]), grain_unpack_4o6_4(ushort(rw.x >> 16u), s0), acc);
            acc = fma(float4(x4[2]), grain_unpack_4o6_4(ushort(rw.y), s0), acc);
            acc = fma(float4(x4[3]), grain_unpack_4o6_4(ushort(rw.y >> 16u), s0), acc);
            acc = fma(float4(x4[4]), grain_unpack_4o6_4(ushort(rw.z), s1), acc);
            acc = fma(float4(x4[5]), grain_unpack_4o6_4(ushort(rw.z >> 16u), s1), acc);
            acc = fma(float4(x4[6]), grain_unpack_4o6_4(ushort(rw.w), s1), acc);
            acc = fma(float4(x4[7]), grain_unpack_4o6_4(ushort(rw.w >> 16u), s1), acc);
        }
        total += simd_sum((acc.x + acc.y) + (acc.z + acc.w)) * W_outer[uint(eid)];
    }
    if (lane == 0u) {
        out[grain_offset_2d(m, p.H, h)] = bfloat(total);
    }
}

GRAIN_INLINE float4 ink2_unpack_fp8x4(uint word) {
    return float4(
        grain_fp8_e4m3_finite_to_float(uchar(word & 0xFFu)),
        grain_fp8_e4m3_finite_to_float(uchar((word >> 8u) & 0xFFu)),
        grain_fp8_e4m3_finite_to_float(uchar((word >> 16u) & 0xFFu)),
        grain_fp8_e4m3_finite_to_float(uchar((word >> 24u) & 0xFFu)));
}

GRAIN_INLINE void ink2_acc_4x4_dual(
    device const bfloat4* x4,
    float4 wg0, float4 wg1, float4 wg2, float4 wg3,
    float4 wu0, float4 wu1, float4 wu2, float4 wu3,
    thread float& ag, thread float& au)
{
    const float4 xv0 = float4(x4[0]);
    const float4 xv1 = float4(x4[1]);
    const float4 xv2 = float4(x4[2]);
    const float4 xv3 = float4(x4[3]);
    ag += dot(xv0, wg0) + dot(xv1, wg1) + dot(xv2, wg2) + dot(xv3, wg3);
    au += dot(xv0, wu0) + dot(xv1, wu1) + dot(xv2, wu2) + dot(xv3, wu3);
}

GRAIN_INLINE void ink2_acc_4x4_single(
    device const bfloat4* x4,
    float4 w0, float4 w1, float4 w2, float4 w3,
    thread float& acc)
{
    acc += dot(float4(x4[0]), w0) + dot(float4(x4[1]), w1)
         + dot(float4(x4[2]), w2) + dot(float4(x4[3]), w3);
}

// Native MXFP8 (FP8 E4M3 + block-32 UE8M0) SiTU w13 + w2 for real Inkling-2-Mini layers 20..23.
// Vectorized uint4 + bfloat4 loads.
// Dispatch: grid = (div_ceil(I, 4), M * top_k, 1), tg = (128, 1, 1)
[[kernel]] void ink2_situ_moe_w13_mxfp8(
    device const bfloat* x           [[buffer(0)]], // [M, H]
    device const uchar* W13_fp8      [[buffer(1)]], // [E, 2*I, k_padded]
    device const uchar* W13_ue8m0    [[buffer(2)]], // [E, 2*I, k_padded/32]
    device const int* expert_ids     [[buffer(3)]], // [M * top_k]
    device const float* expert_w     [[buffer(4)]], // [M * top_k]
    device bfloat* act_out           [[buffer(5)]], // [M * top_k, I]
    constant Ink2SituParams& p       [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint idx_i = tgid.x * 4u + simd_id;
    const uint r = tgid.y;
    if (idx_i >= p.I || r >= p.M * p.top_k) return;
    const uint m = r / p.top_k;
    const int eid = expert_ids[r];
    if (eid < 0 || uint(eid) >= p.E) {
        if (lane == 0u) act_out[grain_offset_2d(r, p.I, idx_i)] = bfloat(0.0f);
        return;
    }
    const uint nblk32 = p.H / 32u;
    const ulong row_bytes = ulong(p.k_padded);
    const ulong s_stride = ulong(p.scale_stride);
    const ulong gate_row = (ulong(uint(eid)) * ulong(2u * p.I) + ulong(2u * idx_i));
    const ulong up_row   = gate_row + 1ull;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (uint blk = lane; blk < nblk32; blk += 32u) {
        const float sg = grain_ue8m0_to_float(W13_ue8m0[gate_row * s_stride + ulong(blk)]);
        const float su = grain_ue8m0_to_float(W13_ue8m0[up_row * s_stride + ulong(blk)]);
        const device bfloat4* x4 = reinterpret_cast<device const bfloat4*>(
            x + grain_offset_2d(m, p.H, blk * 32u));
        const ulong g_base = gate_row * row_bytes + ulong(blk) * 32ull;
        const ulong u_base = up_row * row_bytes + ulong(blk) * 32ull;
        const uint4 gw0 = *reinterpret_cast<device const uint4*>(W13_fp8 + g_base);
        const uint4 gw1 = *reinterpret_cast<device const uint4*>(W13_fp8 + g_base + 16ull);
        const uint4 uw0 = *reinterpret_cast<device const uint4*>(W13_fp8 + u_base);
        const uint4 uw1 = *reinterpret_cast<device const uint4*>(W13_fp8 + u_base + 16ull);
        float bg = 0.0f, bu = 0.0f;
        ink2_acc_4x4_dual(x4, ink2_unpack_fp8x4(gw0.x), ink2_unpack_fp8x4(gw0.y),
                          ink2_unpack_fp8x4(gw0.z), ink2_unpack_fp8x4(gw0.w),
                          ink2_unpack_fp8x4(uw0.x), ink2_unpack_fp8x4(uw0.y),
                          ink2_unpack_fp8x4(uw0.z), ink2_unpack_fp8x4(uw0.w), bg, bu);
        ink2_acc_4x4_dual(x4 + 4, ink2_unpack_fp8x4(gw1.x), ink2_unpack_fp8x4(gw1.y),
                          ink2_unpack_fp8x4(gw1.z), ink2_unpack_fp8x4(gw1.w),
                          ink2_unpack_fp8x4(uw1.x), ink2_unpack_fp8x4(uw1.y),
                          ink2_unpack_fp8x4(uw1.z), ink2_unpack_fp8x4(uw1.w), bg, bu);
        g_acc = fma(bg, sg, g_acc);
        u_acc = fma(bu, su, u_acc);
    }
    const float g_tot = simd_sum(g_acc);
    const float u_tot = simd_sum(u_acc);
    if (lane == 0u) {
        const float sig_g = 1.0f / (1.0f + exp(-g_tot));
        const float g_cap = p.gate_softcap * ink2_clamp_tanh(g_tot / p.gate_softcap);
        const float u_cap = p.up_softcap * ink2_clamp_tanh(u_tot / p.up_softcap);
        act_out[grain_offset_2d(r, p.I, idx_i)] = bfloat(((g_cap * sig_g) * u_cap) * expert_w[r]);
    }
}

// Dispatch: grid = (div_ceil(H, 4), M, 1), tg = (128, 1, 1)
[[kernel]] void ink2_situ_moe_w2_mxfp8(
    device const bfloat* act         [[buffer(0)]], // [M * top_k, I]
    device const uchar* W2_fp8       [[buffer(1)]], // [E, H, k_padded]
    device const uchar* W2_ue8m0     [[buffer(2)]], // [E, H, k_padded/32]
    device const int* expert_ids     [[buffer(3)]], // [M * top_k]
    device bfloat* out               [[buffer(4)]], // [M, H]
    constant Ink2SituParams& p       [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x * 4u + simd_id;
    const uint m = tgid.y;
    if (h >= p.H || m >= p.M) return;
    const uint nblk32 = p.I / 32u;
    const ulong row_bytes = ulong(p.k_padded);
    const ulong s_stride = ulong(p.scale_stride);
    float total = 0.0f;
    for (uint slot = 0u; slot < p.top_k; ++slot) {
        const uint r = m * p.top_k + slot;
        const int eid = expert_ids[r];
        if (eid < 0 || uint(eid) >= p.E) continue;
        const ulong w_row = ulong(uint(eid)) * ulong(p.H) + ulong(h);
        float acc = 0.0f;
        for (uint blk = lane; blk < nblk32; blk += 32u) {
            const float sw = grain_ue8m0_to_float(W2_ue8m0[w_row * s_stride + ulong(blk)]);
            const device bfloat4* x4 = reinterpret_cast<device const bfloat4*>(
                act + grain_offset_2d(r, p.I, blk * 32u));
            const ulong w_base = w_row * row_bytes + ulong(blk) * 32ull;
            const uint4 ww0 = *reinterpret_cast<device const uint4*>(W2_fp8 + w_base);
            const uint4 ww1 = *reinterpret_cast<device const uint4*>(W2_fp8 + w_base + 16ull);
            float bsum = 0.0f;
            ink2_acc_4x4_single(x4, ink2_unpack_fp8x4(ww0.x), ink2_unpack_fp8x4(ww0.y),
                                ink2_unpack_fp8x4(ww0.z), ink2_unpack_fp8x4(ww0.w), bsum);
            ink2_acc_4x4_single(x4 + 4, ink2_unpack_fp8x4(ww1.x), ink2_unpack_fp8x4(ww1.y),
                                ink2_unpack_fp8x4(ww1.z), ink2_unpack_fp8x4(ww1.w), bsum);
            acc = fma(bsum, sw, acc);
        }
        total += simd_sum(acc);
    }
    if (lane == 0u) {
        out[grain_offset_2d(m, p.H, h)] = bfloat(total);
    }
}

// ===========================================================================
// Expert-Grouped Small-M (M >= 2) Weight-Reusing SiTU MoE Kernels
// ===========================================================================
// Groups (m, slot) assignments by unique expert ID into buckets of <= 8 tokens.
// Zero atomics, 100% deterministic, skips inactive experts in 2 cycles!
// Dispatch: grid = (1, 1, 1), tg = (128, 1, 1)
[[kernel]] void ink2_moe_group_smallm(
    device const int* expert_ids     [[buffer(0)]], // [M * top_k]
    device int* grp_eids             [[buffer(1)]], // [M * top_k]
    device uint* grp_cnts            [[buffer(2)]], // [M * top_k]
    device uint* grp_pairs           [[buffer(3)]], // [M * top_k * 8]
    device uint* grp_num             [[buffer(4)]], // [1]
    constant Ink2SituParams& p       [[buffer(5)]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    threadgroup int tg_last_grp[256];
    for (uint e = tid; e < 256u; e += 128u) {
        tg_last_grp[e] = -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0u) return;

    const uint total_r = p.M * p.top_k;
    uint num_u = 0u;
    for (uint r = 0u; r < total_r; ++r) {
        const int eid = expert_ids[r];
        if (eid < 0 || uint(eid) >= p.E) continue;
        int g = -1;
        if (uint(eid) < 256u) {
            g = tg_last_grp[uint(eid)];
        } else {
            for (int cand = int(num_u) - 1; cand >= 0; --cand) {
                if (grp_eids[uint(cand)] == eid) {
                    g = cand;
                    break;
                }
            }
        }
        if (g >= 0 && grp_cnts[uint(g)] < 8u) {
            const uint c = grp_cnts[uint(g)];
            grp_pairs[uint(g) * 8u + c] = r;
            grp_cnts[uint(g)] = c + 1u;
        } else {
            const uint ng = num_u++;
            grp_eids[ng] = eid;
            grp_cnts[ng] = 1u;
            grp_pairs[ng * 8u] = r;
            if (uint(eid) < 256u) {
                tg_last_grp[uint(eid)] = int(ng);
            }
        }
    }
    grp_num[0] = num_u;
}

GRAIN_INLINE void ink2_store_situ_slot(
    device bfloat* act_out,
    device const float* expert_w,
    uint r,
    uint idx_i,
    uint I,
    float g,
    float u,
    float gate_softcap,
    float up_softcap)
{
    const float sig_g = 1.0f / (1.0f + exp(-g));
    const float g_cap = gate_softcap * ink2_clamp_tanh(g / gate_softcap);
    const float u_cap = up_softcap * ink2_clamp_tanh(u / up_softcap);
    act_out[grain_offset_2d(r, I, idx_i)] = bfloat(((g_cap * sig_g) * u_cap) * expert_w[r]);
}

// Grouped BF16 SiTU MoE w13: reads each active expert's gate+up row ONCE for up to 8 tokens!
// Dispatch: grid = (div_ceil(I, 4), M * top_k, 1), tg = (128, 1, 1)
[[kernel]] void ink2_situ_moe_w13_bf16_grouped(
    device const bfloat* A           [[buffer(0)]], // [M, H]
    device const bfloat* W_gate      [[buffer(1)]], // [E, I, H]
    device const bfloat* W_up        [[buffer(2)]], // [E, I, H]
    device const int* grp_eids       [[buffer(3)]],
    device const uint* grp_cnts      [[buffer(4)]],
    device const uint* grp_pairs     [[buffer(5)]],
    device const uint* grp_num       [[buffer(6)]],
    device const float* expert_w     [[buffer(7)]], // [M * top_k]
    device bfloat* act_out           [[buffer(8)]], // [M * top_k, I]
    constant Ink2SituParams& p       [[buffer(9)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint u = tgid.y;
    if (u >= grp_num[0]) return;
    const uint i = tgid.x * 4u + simd_id;
    if (i >= p.I) return;
    const uint eid = uint(grp_eids[u]);
    const uint cnt = grp_cnts[u];
    const uint pb = u * 8u;
    const uint r0 = grp_pairs[pb];
    const uint r1 = (cnt > 1u) ? grp_pairs[pb + 1u] : r0;
    const uint r2 = (cnt > 2u) ? grp_pairs[pb + 2u] : r0;
    const uint r3 = (cnt > 3u) ? grp_pairs[pb + 3u] : r0;
    const uint r4 = (cnt > 4u) ? grp_pairs[pb + 4u] : r0;
    const uint r5 = (cnt > 5u) ? grp_pairs[pb + 5u] : r0;
    const uint r6 = (cnt > 6u) ? grp_pairs[pb + 6u] : r0;
    const uint r7 = (cnt > 7u) ? grp_pairs[pb + 7u] : r0;

    const ulong a0 = grain_offset_2d(r0 / p.top_k, p.H, 0u);
    const ulong a1 = grain_offset_2d(r1 / p.top_k, p.H, 0u);
    const ulong a2 = grain_offset_2d(r2 / p.top_k, p.H, 0u);
    const ulong a3 = grain_offset_2d(r3 / p.top_k, p.H, 0u);
    const ulong a4 = grain_offset_2d(r4 / p.top_k, p.H, 0u);
    const ulong a5 = grain_offset_2d(r5 / p.top_k, p.H, 0u);
    const ulong a6 = grain_offset_2d(r6 / p.top_k, p.H, 0u);
    const ulong a7 = grain_offset_2d(r7 / p.top_k, p.H, 0u);
    const ulong w_base = (ulong(eid) * ulong(p.I) + ulong(i)) * ulong(p.H);

    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f, ag4 = 0.0f, ag5 = 0.0f, ag6 = 0.0f, ag7 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f, au4 = 0.0f, au5 = 0.0f, au6 = 0.0f, au7 = 0.0f;
    const uint nvec4 = p.H >> 2u;
    const device bfloat4* wg4 = reinterpret_cast<device const bfloat4*>(W_gate + w_base);
    const device bfloat4* wu4 = reinterpret_cast<device const bfloat4*>(W_up + w_base);
    for (uint v = lane; v < nvec4; v += 32u) {
        const float4 vg = float4(wg4[v]);
        const float4 vu = float4(wu4[v]);
        { const float4 x = float4(reinterpret_cast<device const bfloat4*>(A + a0)[v]); ag0 += dot(x, vg); au0 += dot(x, vu); }
        if (cnt > 1u) { const float4 x = float4(reinterpret_cast<device const bfloat4*>(A + a1)[v]); ag1 += dot(x, vg); au1 += dot(x, vu); }
        if (cnt > 2u) { const float4 x = float4(reinterpret_cast<device const bfloat4*>(A + a2)[v]); ag2 += dot(x, vg); au2 += dot(x, vu); }
        if (cnt > 3u) { const float4 x = float4(reinterpret_cast<device const bfloat4*>(A + a3)[v]); ag3 += dot(x, vg); au3 += dot(x, vu); }
        if (cnt > 4u) { const float4 x = float4(reinterpret_cast<device const bfloat4*>(A + a4)[v]); ag4 += dot(x, vg); au4 += dot(x, vu); }
        if (cnt > 5u) { const float4 x = float4(reinterpret_cast<device const bfloat4*>(A + a5)[v]); ag5 += dot(x, vg); au5 += dot(x, vu); }
        if (cnt > 6u) { const float4 x = float4(reinterpret_cast<device const bfloat4*>(A + a6)[v]); ag6 += dot(x, vg); au6 += dot(x, vu); }
        if (cnt > 7u) { const float4 x = float4(reinterpret_cast<device const bfloat4*>(A + a7)[v]); ag7 += dot(x, vg); au7 += dot(x, vu); }
    }
    const float g0 = simd_sum(ag0), u0 = simd_sum(au0);
    const float g1 = (cnt > 1u) ? simd_sum(ag1) : 0.0f, u1 = (cnt > 1u) ? simd_sum(au1) : 0.0f;
    const float g2 = (cnt > 2u) ? simd_sum(ag2) : 0.0f, u2 = (cnt > 2u) ? simd_sum(au2) : 0.0f;
    const float g3 = (cnt > 3u) ? simd_sum(ag3) : 0.0f, u3 = (cnt > 3u) ? simd_sum(au3) : 0.0f;
    const float g4 = (cnt > 4u) ? simd_sum(ag4) : 0.0f, u4 = (cnt > 4u) ? simd_sum(au4) : 0.0f;
    const float g5 = (cnt > 5u) ? simd_sum(ag5) : 0.0f, u5 = (cnt > 5u) ? simd_sum(au5) : 0.0f;
    const float g6 = (cnt > 6u) ? simd_sum(ag6) : 0.0f, u6 = (cnt > 6u) ? simd_sum(au6) : 0.0f;
    const float g7 = (cnt > 7u) ? simd_sum(ag7) : 0.0f, u7 = (cnt > 7u) ? simd_sum(au7) : 0.0f;
    if (lane == 0u) {
        ink2_store_situ_slot(act_out, expert_w, r0, i, p.I, g0, u0, p.gate_softcap, p.up_softcap);
        if (cnt > 1u) ink2_store_situ_slot(act_out, expert_w, r1, i, p.I, g1, u1, p.gate_softcap, p.up_softcap);
        if (cnt > 2u) ink2_store_situ_slot(act_out, expert_w, r2, i, p.I, g2, u2, p.gate_softcap, p.up_softcap);
        if (cnt > 3u) ink2_store_situ_slot(act_out, expert_w, r3, i, p.I, g3, u3, p.gate_softcap, p.up_softcap);
        if (cnt > 4u) ink2_store_situ_slot(act_out, expert_w, r4, i, p.I, g4, u4, p.gate_softcap, p.up_softcap);
        if (cnt > 5u) ink2_store_situ_slot(act_out, expert_w, r5, i, p.I, g5, u5, p.gate_softcap, p.up_softcap);
        if (cnt > 6u) ink2_store_situ_slot(act_out, expert_w, r6, i, p.I, g6, u6, p.gate_softcap, p.up_softcap);
        if (cnt > 7u) ink2_store_situ_slot(act_out, expert_w, r7, i, p.I, g7, u7, p.gate_softcap, p.up_softcap);
    }
}

// Grouped BF16 SiTU MoE w2 -> FP32 w2_partial[M * top_k, H].
// Dispatch: grid = (div_ceil(H, 4), M * top_k, 1), tg = (128, 1, 1)
[[kernel]] void ink2_situ_moe_w2_bf16_grouped(
    device const bfloat* act         [[buffer(0)]], // [M * top_k, I]
    device const bfloat* W_down      [[buffer(1)]], // [E, H, I]
    device const int* grp_eids       [[buffer(2)]],
    device const uint* grp_cnts      [[buffer(3)]],
    device const uint* grp_pairs     [[buffer(4)]],
    device const uint* grp_num       [[buffer(5)]],
    device float* w2_partial         [[buffer(6)]], // [M * top_k, H]
    constant Ink2SituParams& p       [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint u = tgid.y;
    if (u >= grp_num[0]) return;
    const uint h = tgid.x * 4u + simd_id;
    if (h >= p.H) return;
    const uint eid = uint(grp_eids[u]);
    const uint cnt = grp_cnts[u];
    const uint pb = u * 8u;
    const uint r0 = grp_pairs[pb];
    const uint r1 = (cnt > 1u) ? grp_pairs[pb + 1u] : r0;
    const uint r2 = (cnt > 2u) ? grp_pairs[pb + 2u] : r0;
    const uint r3 = (cnt > 3u) ? grp_pairs[pb + 3u] : r0;
    const uint r4 = (cnt > 4u) ? grp_pairs[pb + 4u] : r0;
    const uint r5 = (cnt > 5u) ? grp_pairs[pb + 5u] : r0;
    const uint r6 = (cnt > 6u) ? grp_pairs[pb + 6u] : r0;
    const uint r7 = (cnt > 7u) ? grp_pairs[pb + 7u] : r0;

    const ulong w_base = (ulong(eid) * ulong(p.H) + ulong(h)) * ulong(p.I);
    const uint nvec4 = p.I >> 2u;
    const device bfloat4* w4 = reinterpret_cast<device const bfloat4*>(W_down + w_base);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f, acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    for (uint v = lane; v < nvec4; v += 32u) {
        const float4 wv = float4(w4[v]);
        acc0 += dot(float4(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r0, p.I, 0u))[v]), wv);
        if (cnt > 1u) acc1 += dot(float4(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r1, p.I, 0u))[v]), wv);
        if (cnt > 2u) acc2 += dot(float4(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r2, p.I, 0u))[v]), wv);
        if (cnt > 3u) acc3 += dot(float4(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r3, p.I, 0u))[v]), wv);
        if (cnt > 4u) acc4 += dot(float4(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r4, p.I, 0u))[v]), wv);
        if (cnt > 5u) acc5 += dot(float4(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r5, p.I, 0u))[v]), wv);
        if (cnt > 6u) acc6 += dot(float4(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r6, p.I, 0u))[v]), wv);
        if (cnt > 7u) acc7 += dot(float4(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r7, p.I, 0u))[v]), wv);
    }
    const float t0 = simd_sum(acc0);
    const float t1 = (cnt > 1u) ? simd_sum(acc1) : 0.0f;
    const float t2 = (cnt > 2u) ? simd_sum(acc2) : 0.0f;
    const float t3 = (cnt > 3u) ? simd_sum(acc3) : 0.0f;
    const float t4 = (cnt > 4u) ? simd_sum(acc4) : 0.0f;
    const float t5 = (cnt > 5u) ? simd_sum(acc5) : 0.0f;
    const float t6 = (cnt > 6u) ? simd_sum(acc6) : 0.0f;
    const float t7 = (cnt > 7u) ? simd_sum(acc7) : 0.0f;
    if (lane == 0u) {
        w2_partial[grain_offset_2d(r0, p.H, h)] = t0;
        if (cnt > 1u) w2_partial[grain_offset_2d(r1, p.H, h)] = t1;
        if (cnt > 2u) w2_partial[grain_offset_2d(r2, p.H, h)] = t2;
        if (cnt > 3u) w2_partial[grain_offset_2d(r3, p.H, h)] = t3;
        if (cnt > 4u) w2_partial[grain_offset_2d(r4, p.H, h)] = t4;
        if (cnt > 5u) w2_partial[grain_offset_2d(r5, p.H, h)] = t5;
        if (cnt > 6u) w2_partial[grain_offset_2d(r6, p.H, h)] = t6;
        if (cnt > 7u) w2_partial[grain_offset_2d(r7, p.H, h)] = t7;
    }
}

// Grouped NVFP4 SiTU MoE w13: reads & unpacks each active expert's gate+up ONCE for up to 8 tokens!
// Dispatch: grid = (div_ceil(I, 4), M * top_k, 1), tg = (128, 1, 1)
[[kernel]] void ink2_situ_moe_w13_nvfp4_grouped(
    device const bfloat* A           [[buffer(0)]], // [M, H]
    device const uchar* W_packed     [[buffer(1)]], // [E, 2*I, k_padded/2]
    device const uchar* W_scales     [[buffer(2)]], // [E, 2*I, k_padded/16]
    device const float* W_outer      [[buffer(3)]], // [E]
    device const int* grp_eids       [[buffer(4)]],
    device const uint* grp_cnts      [[buffer(5)]],
    device const uint* grp_pairs     [[buffer(6)]],
    device const uint* grp_num       [[buffer(7)]],
    device const float* expert_w     [[buffer(8)]], // [M * top_k]
    device bfloat* act_out           [[buffer(9)]], // [M * top_k, I]
    constant Ink2SituParams& p       [[buffer(10)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint u = tgid.y;
    if (u >= grp_num[0]) return;
    const uint i = tgid.x * 4u + simd_id;
    if (i >= p.I) return;
    const uint eid = uint(grp_eids[u]);
    const uint cnt = grp_cnts[u];
    const uint pb = u * 8u;
    const uint r0 = grp_pairs[pb];
    const uint r1 = (cnt > 1u) ? grp_pairs[pb + 1u] : r0;
    const uint r2 = (cnt > 2u) ? grp_pairs[pb + 2u] : r0;
    const uint r3 = (cnt > 3u) ? grp_pairs[pb + 3u] : r0;
    const uint r4 = (cnt > 4u) ? grp_pairs[pb + 4u] : r0;
    const uint r5 = (cnt > 5u) ? grp_pairs[pb + 5u] : r0;
    const uint r6 = (cnt > 6u) ? grp_pairs[pb + 6u] : r0;
    const uint r7 = (cnt > 7u) ? grp_pairs[pb + 7u] : r0;

    const uint m0 = r0 / p.top_k, m1 = r1 / p.top_k, m2 = r2 / p.top_k, m3 = r3 / p.top_k;
    const uint m4 = r4 / p.top_k, m5 = r5 / p.top_k, m6 = r6 / p.top_k, m7 = r7 / p.top_k;

    const uint nblk32 = p.H / 32u;
    const ulong row_bytes = ulong(p.k_padded >> 1u);
    const ulong s_stride = ulong(p.scale_stride);
    const ulong g_row = ulong(eid) * ulong(2u * p.I) + ulong(2u * i);
    const ulong u_row = g_row + 1ull;

    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f, ag4 = 0.0f, ag5 = 0.0f, ag6 = 0.0f, ag7 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f, au4 = 0.0f, au5 = 0.0f, au6 = 0.0f, au7 = 0.0f;

    for (uint blk = lane; blk < nblk32; blk += 32u) {
        const uint4 rg = *reinterpret_cast<device const uint4*>(W_packed + g_row * row_bytes + ulong(blk) * 16ull);
        const uchar sg0 = W_scales[g_row * s_stride + 2ull * ulong(blk)];
        const uchar sg1 = W_scales[g_row * s_stride + 2ull * ulong(blk) + 1ull];
        const uint4 ru = *reinterpret_cast<device const uint4*>(W_packed + u_row * row_bytes + ulong(blk) * 16ull);
        const uchar su0 = W_scales[u_row * s_stride + 2ull * ulong(blk)];
        const uchar su1 = W_scales[u_row * s_stride + 2ull * ulong(blk) + 1ull];

        {
            const float4 wg0 = grain_unpack_4o6_4(ushort(rg.x), sg0);
            const float4 wg1 = grain_unpack_4o6_4(ushort(rg.x >> 16u), sg0);
            const float4 wg2 = grain_unpack_4o6_4(ushort(rg.y), sg0);
            const float4 wg3 = grain_unpack_4o6_4(ushort(rg.y >> 16u), sg0);
            const float4 wu0 = grain_unpack_4o6_4(ushort(ru.x), su0);
            const float4 wu1 = grain_unpack_4o6_4(ushort(ru.x >> 16u), su0);
            const float4 wu2 = grain_unpack_4o6_4(ushort(ru.y), su0);
            const float4 wu3 = grain_unpack_4o6_4(ushort(ru.y >> 16u), su0);
            const uint k0 = blk * 32u;
            ink2_acc_4x4_dual(reinterpret_cast<device const bfloat4*>(A + grain_offset_2d(m0, p.H, k0)), wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, ag0, au0);
            if (cnt > 1u) ink2_acc_4x4_dual(reinterpret_cast<device const bfloat4*>(A + grain_offset_2d(m1, p.H, k0)), wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, ag1, au1);
            if (cnt > 2u) ink2_acc_4x4_dual(reinterpret_cast<device const bfloat4*>(A + grain_offset_2d(m2, p.H, k0)), wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, ag2, au2);
            if (cnt > 3u) ink2_acc_4x4_dual(reinterpret_cast<device const bfloat4*>(A + grain_offset_2d(m3, p.H, k0)), wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, ag3, au3);
            if (cnt > 4u) ink2_acc_4x4_dual(reinterpret_cast<device const bfloat4*>(A + grain_offset_2d(m4, p.H, k0)), wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, ag4, au4);
            if (cnt > 5u) ink2_acc_4x4_dual(reinterpret_cast<device const bfloat4*>(A + grain_offset_2d(m5, p.H, k0)), wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, ag5, au5);
            if (cnt > 6u) ink2_acc_4x4_dual(reinterpret_cast<device const bfloat4*>(A + grain_offset_2d(m6, p.H, k0)), wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, ag6, au6);
            if (cnt > 7u) ink2_acc_4x4_dual(reinterpret_cast<device const bfloat4*>(A + grain_offset_2d(m7, p.H, k0)), wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, ag7, au7);
        }
        {
            const float4 wg0 = grain_unpack_4o6_4(ushort(rg.z), sg1);
            const float4 wg1 = grain_unpack_4o6_4(ushort(rg.z >> 16u), sg1);
            const float4 wg2 = grain_unpack_4o6_4(ushort(rg.w), sg1);
            const float4 wg3 = grain_unpack_4o6_4(ushort(rg.w >> 16u), sg1);
            const float4 wu0 = grain_unpack_4o6_4(ushort(ru.z), su1);
            const float4 wu1 = grain_unpack_4o6_4(ushort(ru.z >> 16u), su1);
            const float4 wu2 = grain_unpack_4o6_4(ushort(ru.w), su1);
            const float4 wu3 = grain_unpack_4o6_4(ushort(ru.w >> 16u), su1);
            const uint k1 = blk * 32u + 16u;
            ink2_acc_4x4_dual(reinterpret_cast<device const bfloat4*>(A + grain_offset_2d(m0, p.H, k1)), wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, ag0, au0);
            if (cnt > 1u) ink2_acc_4x4_dual(reinterpret_cast<device const bfloat4*>(A + grain_offset_2d(m1, p.H, k1)), wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, ag1, au1);
            if (cnt > 2u) ink2_acc_4x4_dual(reinterpret_cast<device const bfloat4*>(A + grain_offset_2d(m2, p.H, k1)), wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, ag2, au2);
            if (cnt > 3u) ink2_acc_4x4_dual(reinterpret_cast<device const bfloat4*>(A + grain_offset_2d(m3, p.H, k1)), wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, ag3, au3);
            if (cnt > 4u) ink2_acc_4x4_dual(reinterpret_cast<device const bfloat4*>(A + grain_offset_2d(m4, p.H, k1)), wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, ag4, au4);
            if (cnt > 5u) ink2_acc_4x4_dual(reinterpret_cast<device const bfloat4*>(A + grain_offset_2d(m5, p.H, k1)), wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, ag5, au5);
            if (cnt > 6u) ink2_acc_4x4_dual(reinterpret_cast<device const bfloat4*>(A + grain_offset_2d(m6, p.H, k1)), wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, ag6, au6);
            if (cnt > 7u) ink2_acc_4x4_dual(reinterpret_cast<device const bfloat4*>(A + grain_offset_2d(m7, p.H, k1)), wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, ag7, au7);
        }
    }

    const float osc = W_outer[eid];
    const float g0 = simd_sum(ag0) * osc, u0 = simd_sum(au0) * osc;
    const float g1 = (cnt > 1u) ? (simd_sum(ag1) * osc) : 0.0f, u1 = (cnt > 1u) ? (simd_sum(au1) * osc) : 0.0f;
    const float g2 = (cnt > 2u) ? (simd_sum(ag2) * osc) : 0.0f, u2 = (cnt > 2u) ? (simd_sum(au2) * osc) : 0.0f;
    const float g3 = (cnt > 3u) ? (simd_sum(ag3) * osc) : 0.0f, u3 = (cnt > 3u) ? (simd_sum(au3) * osc) : 0.0f;
    const float g4 = (cnt > 4u) ? (simd_sum(ag4) * osc) : 0.0f, u4 = (cnt > 4u) ? (simd_sum(au4) * osc) : 0.0f;
    const float g5 = (cnt > 5u) ? (simd_sum(ag5) * osc) : 0.0f, u5 = (cnt > 5u) ? (simd_sum(au5) * osc) : 0.0f;
    const float g6 = (cnt > 6u) ? (simd_sum(ag6) * osc) : 0.0f, u6 = (cnt > 6u) ? (simd_sum(au6) * osc) : 0.0f;
    const float g7 = (cnt > 7u) ? (simd_sum(ag7) * osc) : 0.0f, u7 = (cnt > 7u) ? (simd_sum(au7) * osc) : 0.0f;
    if (lane == 0u) {
        ink2_store_situ_slot(act_out, expert_w, r0, i, p.I, g0, u0, p.gate_softcap, p.up_softcap);
        if (cnt > 1u) ink2_store_situ_slot(act_out, expert_w, r1, i, p.I, g1, u1, p.gate_softcap, p.up_softcap);
        if (cnt > 2u) ink2_store_situ_slot(act_out, expert_w, r2, i, p.I, g2, u2, p.gate_softcap, p.up_softcap);
        if (cnt > 3u) ink2_store_situ_slot(act_out, expert_w, r3, i, p.I, g3, u3, p.gate_softcap, p.up_softcap);
        if (cnt > 4u) ink2_store_situ_slot(act_out, expert_w, r4, i, p.I, g4, u4, p.gate_softcap, p.up_softcap);
        if (cnt > 5u) ink2_store_situ_slot(act_out, expert_w, r5, i, p.I, g5, u5, p.gate_softcap, p.up_softcap);
        if (cnt > 6u) ink2_store_situ_slot(act_out, expert_w, r6, i, p.I, g6, u6, p.gate_softcap, p.up_softcap);
        if (cnt > 7u) ink2_store_situ_slot(act_out, expert_w, r7, i, p.I, g7, u7, p.gate_softcap, p.up_softcap);
    }
}

// Grouped NVFP4 SiTU MoE w2 -> FP32 w2_partial[M * top_k, H].
// Dispatch: grid = (div_ceil(H, 4), M * top_k, 1), tg = (128, 1, 1)
[[kernel]] void ink2_situ_moe_w2_nvfp4_grouped(
    device const bfloat* act         [[buffer(0)]], // [M * top_k, I]
    device const uchar* W_packed     [[buffer(1)]], // [E, H, k_padded/2]
    device const uchar* W_scales     [[buffer(2)]], // [E, H, k_padded/16]
    device const float* W_outer      [[buffer(3)]], // [E]
    device const int* grp_eids       [[buffer(4)]],
    device const uint* grp_cnts      [[buffer(5)]],
    device const uint* grp_pairs     [[buffer(6)]],
    device const uint* grp_num       [[buffer(7)]],
    device float* w2_partial         [[buffer(8)]], // [M * top_k, H]
    constant Ink2SituParams& p       [[buffer(9)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint u = tgid.y;
    if (u >= grp_num[0]) return;
    const uint h = tgid.x * 4u + simd_id;
    if (h >= p.H) return;
    const uint eid = uint(grp_eids[u]);
    const uint cnt = grp_cnts[u];
    const uint pb = u * 8u;
    const uint r0 = grp_pairs[pb];
    const uint r1 = (cnt > 1u) ? grp_pairs[pb + 1u] : r0;
    const uint r2 = (cnt > 2u) ? grp_pairs[pb + 2u] : r0;
    const uint r3 = (cnt > 3u) ? grp_pairs[pb + 3u] : r0;
    const uint r4 = (cnt > 4u) ? grp_pairs[pb + 4u] : r0;
    const uint r5 = (cnt > 5u) ? grp_pairs[pb + 5u] : r0;
    const uint r6 = (cnt > 6u) ? grp_pairs[pb + 6u] : r0;
    const uint r7 = (cnt > 7u) ? grp_pairs[pb + 7u] : r0;

    const uint nblk32 = p.I / 32u;
    const ulong row_bytes = ulong(p.k_padded >> 1u);
    const ulong s_stride = ulong(p.scale_stride);
    const ulong w_row = ulong(eid) * ulong(p.H) + ulong(h);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    for (uint blk = lane; blk < nblk32; blk += 32u) {
        const uint4 rw = *reinterpret_cast<device const uint4*>(W_packed + w_row * row_bytes + ulong(blk) * 16ull);
        const uchar s0 = W_scales[w_row * s_stride + 2ull * ulong(blk)];
        const uchar s1 = W_scales[w_row * s_stride + 2ull * ulong(blk) + 1ull];
        {
            const float4 w0 = grain_unpack_4o6_4(ushort(rw.x), s0);
            const float4 w1 = grain_unpack_4o6_4(ushort(rw.x >> 16u), s0);
            const float4 w2 = grain_unpack_4o6_4(ushort(rw.y), s0);
            const float4 w3 = grain_unpack_4o6_4(ushort(rw.y >> 16u), s0);
            const uint k0 = blk * 32u;
            ink2_acc_4x4_single(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r0, p.I, k0)), w0, w1, w2, w3, acc0);
            if (cnt > 1u) ink2_acc_4x4_single(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r1, p.I, k0)), w0, w1, w2, w3, acc1);
            if (cnt > 2u) ink2_acc_4x4_single(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r2, p.I, k0)), w0, w1, w2, w3, acc2);
            if (cnt > 3u) ink2_acc_4x4_single(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r3, p.I, k0)), w0, w1, w2, w3, acc3);
            if (cnt > 4u) ink2_acc_4x4_single(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r4, p.I, k0)), w0, w1, w2, w3, acc4);
            if (cnt > 5u) ink2_acc_4x4_single(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r5, p.I, k0)), w0, w1, w2, w3, acc5);
            if (cnt > 6u) ink2_acc_4x4_single(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r6, p.I, k0)), w0, w1, w2, w3, acc6);
            if (cnt > 7u) ink2_acc_4x4_single(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r7, p.I, k0)), w0, w1, w2, w3, acc7);
        }
        {
            const float4 w0 = grain_unpack_4o6_4(ushort(rw.z), s1);
            const float4 w1 = grain_unpack_4o6_4(ushort(rw.z >> 16u), s1);
            const float4 w2 = grain_unpack_4o6_4(ushort(rw.w), s1);
            const float4 w3 = grain_unpack_4o6_4(ushort(rw.w >> 16u), s1);
            const uint k1 = blk * 32u + 16u;
            ink2_acc_4x4_single(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r0, p.I, k1)), w0, w1, w2, w3, acc0);
            if (cnt > 1u) ink2_acc_4x4_single(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r1, p.I, k1)), w0, w1, w2, w3, acc1);
            if (cnt > 2u) ink2_acc_4x4_single(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r2, p.I, k1)), w0, w1, w2, w3, acc2);
            if (cnt > 3u) ink2_acc_4x4_single(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r3, p.I, k1)), w0, w1, w2, w3, acc3);
            if (cnt > 4u) ink2_acc_4x4_single(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r4, p.I, k1)), w0, w1, w2, w3, acc4);
            if (cnt > 5u) ink2_acc_4x4_single(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r5, p.I, k1)), w0, w1, w2, w3, acc5);
            if (cnt > 6u) ink2_acc_4x4_single(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r6, p.I, k1)), w0, w1, w2, w3, acc6);
            if (cnt > 7u) ink2_acc_4x4_single(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r7, p.I, k1)), w0, w1, w2, w3, acc7);
        }
    }
    const float osc = W_outer[eid];
    const float t0 = simd_sum(acc0) * osc;
    const float t1 = (cnt > 1u) ? (simd_sum(acc1) * osc) : 0.0f;
    const float t2 = (cnt > 2u) ? (simd_sum(acc2) * osc) : 0.0f;
    const float t3 = (cnt > 3u) ? (simd_sum(acc3) * osc) : 0.0f;
    const float t4 = (cnt > 4u) ? (simd_sum(acc4) * osc) : 0.0f;
    const float t5 = (cnt > 5u) ? (simd_sum(acc5) * osc) : 0.0f;
    const float t6 = (cnt > 6u) ? (simd_sum(acc6) * osc) : 0.0f;
    const float t7 = (cnt > 7u) ? (simd_sum(acc7) * osc) : 0.0f;
    if (lane == 0u) {
        w2_partial[grain_offset_2d(r0, p.H, h)] = t0;
        if (cnt > 1u) w2_partial[grain_offset_2d(r1, p.H, h)] = t1;
        if (cnt > 2u) w2_partial[grain_offset_2d(r2, p.H, h)] = t2;
        if (cnt > 3u) w2_partial[grain_offset_2d(r3, p.H, h)] = t3;
        if (cnt > 4u) w2_partial[grain_offset_2d(r4, p.H, h)] = t4;
        if (cnt > 5u) w2_partial[grain_offset_2d(r5, p.H, h)] = t5;
        if (cnt > 6u) w2_partial[grain_offset_2d(r6, p.H, h)] = t6;
        if (cnt > 7u) w2_partial[grain_offset_2d(r7, p.H, h)] = t7;
    }
}

// Grouped MXFP8 SiTU MoE w13: reads & unpacks each active expert's gate+up ONCE for up to 8 tokens!
// Dispatch: grid = (div_ceil(I, 4), M * top_k, 1), tg = (128, 1, 1)
[[kernel]] void ink2_situ_moe_w13_mxfp8_grouped(
    device const bfloat* x           [[buffer(0)]], // [M, H]
    device const uchar* W13_fp8      [[buffer(1)]], // [E, 2*I, k_padded]
    device const uchar* W13_ue8m0    [[buffer(2)]], // [E, 2*I, k_padded/32]
    device const int* grp_eids       [[buffer(3)]],
    device const uint* grp_cnts      [[buffer(4)]],
    device const uint* grp_pairs     [[buffer(5)]],
    device const uint* grp_num       [[buffer(6)]],
    device const float* expert_w     [[buffer(7)]], // [M * top_k]
    device bfloat* act_out           [[buffer(8)]], // [M * top_k, I]
    constant Ink2SituParams& p       [[buffer(9)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint u = tgid.y;
    if (u >= grp_num[0]) return;
    const uint idx_i = tgid.x * 4u + simd_id;
    if (idx_i >= p.I) return;
    const uint eid = uint(grp_eids[u]);
    const uint cnt = grp_cnts[u];
    const uint pb = u * 8u;
    const uint r0 = grp_pairs[pb];
    const uint r1 = (cnt > 1u) ? grp_pairs[pb + 1u] : r0;
    const uint r2 = (cnt > 2u) ? grp_pairs[pb + 2u] : r0;
    const uint r3 = (cnt > 3u) ? grp_pairs[pb + 3u] : r0;
    const uint r4 = (cnt > 4u) ? grp_pairs[pb + 4u] : r0;
    const uint r5 = (cnt > 5u) ? grp_pairs[pb + 5u] : r0;
    const uint r6 = (cnt > 6u) ? grp_pairs[pb + 6u] : r0;
    const uint r7 = (cnt > 7u) ? grp_pairs[pb + 7u] : r0;

    const uint m0 = r0 / p.top_k, m1 = r1 / p.top_k, m2 = r2 / p.top_k, m3 = r3 / p.top_k;
    const uint m4 = r4 / p.top_k, m5 = r5 / p.top_k, m6 = r6 / p.top_k, m7 = r7 / p.top_k;

    const uint nblk32 = p.H / 32u;
    const ulong row_bytes = ulong(p.k_padded);
    const ulong s_stride = ulong(p.scale_stride);
    const ulong gate_row = ulong(eid) * ulong(2u * p.I) + ulong(2u * idx_i);
    const ulong up_row = gate_row + 1ull;

    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f, ag4 = 0.0f, ag5 = 0.0f, ag6 = 0.0f, ag7 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f, au4 = 0.0f, au5 = 0.0f, au6 = 0.0f, au7 = 0.0f;

    for (uint blk = lane; blk < nblk32; blk += 32u) {
        const float sg = grain_ue8m0_to_float(W13_ue8m0[gate_row * s_stride + ulong(blk)]);
        const float su = grain_ue8m0_to_float(W13_ue8m0[up_row * s_stride + ulong(blk)]);
        const ulong g_base = gate_row * row_bytes + ulong(blk) * 32ull;
        const ulong u_base = up_row * row_bytes + ulong(blk) * 32ull;
        const uint4 gw0 = *reinterpret_cast<device const uint4*>(W13_fp8 + g_base);
        const uint4 gw1 = *reinterpret_cast<device const uint4*>(W13_fp8 + g_base + 16ull);
        const uint4 uw0 = *reinterpret_cast<device const uint4*>(W13_fp8 + u_base);
        const uint4 uw1 = *reinterpret_cast<device const uint4*>(W13_fp8 + u_base + 16ull);

        float bg0 = 0.0f, bg1 = 0.0f, bg2 = 0.0f, bg3 = 0.0f, bg4 = 0.0f, bg5 = 0.0f, bg6 = 0.0f, bg7 = 0.0f;
        float bu0 = 0.0f, bu1 = 0.0f, bu2 = 0.0f, bu3 = 0.0f, bu4 = 0.0f, bu5 = 0.0f, bu6 = 0.0f, bu7 = 0.0f;
        {
            const float4 wg0 = ink2_unpack_fp8x4(gw0.x), wg1 = ink2_unpack_fp8x4(gw0.y);
            const float4 wg2 = ink2_unpack_fp8x4(gw0.z), wg3 = ink2_unpack_fp8x4(gw0.w);
            const float4 wu0 = ink2_unpack_fp8x4(uw0.x), wu1 = ink2_unpack_fp8x4(uw0.y);
            const float4 wu2 = ink2_unpack_fp8x4(uw0.z), wu3 = ink2_unpack_fp8x4(uw0.w);
            const uint k0 = blk * 32u;
            ink2_acc_4x4_dual(reinterpret_cast<device const bfloat4*>(x + grain_offset_2d(m0, p.H, k0)), wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, bg0, bu0);
            if (cnt > 1u) ink2_acc_4x4_dual(reinterpret_cast<device const bfloat4*>(x + grain_offset_2d(m1, p.H, k0)), wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, bg1, bu1);
            if (cnt > 2u) ink2_acc_4x4_dual(reinterpret_cast<device const bfloat4*>(x + grain_offset_2d(m2, p.H, k0)), wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, bg2, bu2);
            if (cnt > 3u) ink2_acc_4x4_dual(reinterpret_cast<device const bfloat4*>(x + grain_offset_2d(m3, p.H, k0)), wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, bg3, bu3);
            if (cnt > 4u) ink2_acc_4x4_dual(reinterpret_cast<device const bfloat4*>(x + grain_offset_2d(m4, p.H, k0)), wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, bg4, bu4);
            if (cnt > 5u) ink2_acc_4x4_dual(reinterpret_cast<device const bfloat4*>(x + grain_offset_2d(m5, p.H, k0)), wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, bg5, bu5);
            if (cnt > 6u) ink2_acc_4x4_dual(reinterpret_cast<device const bfloat4*>(x + grain_offset_2d(m6, p.H, k0)), wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, bg6, bu6);
            if (cnt > 7u) ink2_acc_4x4_dual(reinterpret_cast<device const bfloat4*>(x + grain_offset_2d(m7, p.H, k0)), wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, bg7, bu7);
        }
        {
            const float4 wg0 = ink2_unpack_fp8x4(gw1.x), wg1 = ink2_unpack_fp8x4(gw1.y);
            const float4 wg2 = ink2_unpack_fp8x4(gw1.z), wg3 = ink2_unpack_fp8x4(gw1.w);
            const float4 wu0 = ink2_unpack_fp8x4(uw1.x), wu1 = ink2_unpack_fp8x4(uw1.y);
            const float4 wu2 = ink2_unpack_fp8x4(uw1.z), wu3 = ink2_unpack_fp8x4(uw1.w);
            const uint k1 = blk * 32u + 16u;
            ink2_acc_4x4_dual(reinterpret_cast<device const bfloat4*>(x + grain_offset_2d(m0, p.H, k1)), wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, bg0, bu0);
            if (cnt > 1u) ink2_acc_4x4_dual(reinterpret_cast<device const bfloat4*>(x + grain_offset_2d(m1, p.H, k1)), wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, bg1, bu1);
            if (cnt > 2u) ink2_acc_4x4_dual(reinterpret_cast<device const bfloat4*>(x + grain_offset_2d(m2, p.H, k1)), wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, bg2, bu2);
            if (cnt > 3u) ink2_acc_4x4_dual(reinterpret_cast<device const bfloat4*>(x + grain_offset_2d(m3, p.H, k1)), wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, bg3, bu3);
            if (cnt > 4u) ink2_acc_4x4_dual(reinterpret_cast<device const bfloat4*>(x + grain_offset_2d(m4, p.H, k1)), wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, bg4, bu4);
            if (cnt > 5u) ink2_acc_4x4_dual(reinterpret_cast<device const bfloat4*>(x + grain_offset_2d(m5, p.H, k1)), wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, bg5, bu5);
            if (cnt > 6u) ink2_acc_4x4_dual(reinterpret_cast<device const bfloat4*>(x + grain_offset_2d(m6, p.H, k1)), wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, bg6, bu6);
            if (cnt > 7u) ink2_acc_4x4_dual(reinterpret_cast<device const bfloat4*>(x + grain_offset_2d(m7, p.H, k1)), wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, bg7, bu7);
        }
        ag0 = fma(bg0, sg, ag0); au0 = fma(bu0, su, au0);
        if (cnt > 1u) { ag1 = fma(bg1, sg, ag1); au1 = fma(bu1, su, au1); }
        if (cnt > 2u) { ag2 = fma(bg2, sg, ag2); au2 = fma(bu2, su, au2); }
        if (cnt > 3u) { ag3 = fma(bg3, sg, ag3); au3 = fma(bu3, su, au3); }
        if (cnt > 4u) { ag4 = fma(bg4, sg, ag4); au4 = fma(bu4, su, au4); }
        if (cnt > 5u) { ag5 = fma(bg5, sg, ag5); au5 = fma(bu5, su, au5); }
        if (cnt > 6u) { ag6 = fma(bg6, sg, ag6); au6 = fma(bu6, su, au6); }
        if (cnt > 7u) { ag7 = fma(bg7, sg, ag7); au7 = fma(bu7, su, au7); }
    }

    const float g0 = simd_sum(ag0), u0 = simd_sum(au0);
    const float g1 = (cnt > 1u) ? simd_sum(ag1) : 0.0f, u1 = (cnt > 1u) ? simd_sum(au1) : 0.0f;
    const float g2 = (cnt > 2u) ? simd_sum(ag2) : 0.0f, u2 = (cnt > 2u) ? simd_sum(au2) : 0.0f;
    const float g3 = (cnt > 3u) ? simd_sum(ag3) : 0.0f, u3 = (cnt > 3u) ? simd_sum(au3) : 0.0f;
    const float g4 = (cnt > 4u) ? simd_sum(ag4) : 0.0f, u4 = (cnt > 4u) ? simd_sum(au4) : 0.0f;
    const float g5 = (cnt > 5u) ? simd_sum(ag5) : 0.0f, u5 = (cnt > 5u) ? simd_sum(au5) : 0.0f;
    const float g6 = (cnt > 6u) ? simd_sum(ag6) : 0.0f, u6 = (cnt > 6u) ? simd_sum(au6) : 0.0f;
    const float g7 = (cnt > 7u) ? simd_sum(ag7) : 0.0f, u7 = (cnt > 7u) ? simd_sum(au7) : 0.0f;
    if (lane == 0u) {
        ink2_store_situ_slot(act_out, expert_w, r0, idx_i, p.I, g0, u0, p.gate_softcap, p.up_softcap);
        if (cnt > 1u) ink2_store_situ_slot(act_out, expert_w, r1, idx_i, p.I, g1, u1, p.gate_softcap, p.up_softcap);
        if (cnt > 2u) ink2_store_situ_slot(act_out, expert_w, r2, idx_i, p.I, g2, u2, p.gate_softcap, p.up_softcap);
        if (cnt > 3u) ink2_store_situ_slot(act_out, expert_w, r3, idx_i, p.I, g3, u3, p.gate_softcap, p.up_softcap);
        if (cnt > 4u) ink2_store_situ_slot(act_out, expert_w, r4, idx_i, p.I, g4, u4, p.gate_softcap, p.up_softcap);
        if (cnt > 5u) ink2_store_situ_slot(act_out, expert_w, r5, idx_i, p.I, g5, u5, p.gate_softcap, p.up_softcap);
        if (cnt > 6u) ink2_store_situ_slot(act_out, expert_w, r6, idx_i, p.I, g6, u6, p.gate_softcap, p.up_softcap);
        if (cnt > 7u) ink2_store_situ_slot(act_out, expert_w, r7, idx_i, p.I, g7, u7, p.gate_softcap, p.up_softcap);
    }
}

// Grouped MXFP8 SiTU MoE w2 -> FP32 w2_partial[M * top_k, H].
// Dispatch: grid = (div_ceil(H, 4), M * top_k, 1), tg = (128, 1, 1)
[[kernel]] void ink2_situ_moe_w2_mxfp8_grouped(
    device const bfloat* act         [[buffer(0)]], // [M * top_k, I]
    device const uchar* W2_fp8       [[buffer(1)]], // [E, H, k_padded]
    device const uchar* W2_ue8m0     [[buffer(2)]], // [E, H, k_padded/32]
    device const int* grp_eids       [[buffer(3)]],
    device const uint* grp_cnts      [[buffer(4)]],
    device const uint* grp_pairs     [[buffer(5)]],
    device const uint* grp_num       [[buffer(6)]],
    device float* w2_partial         [[buffer(7)]], // [M * top_k, H]
    constant Ink2SituParams& p       [[buffer(8)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint u = tgid.y;
    if (u >= grp_num[0]) return;
    const uint h = tgid.x * 4u + simd_id;
    if (h >= p.H) return;
    const uint eid = uint(grp_eids[u]);
    const uint cnt = grp_cnts[u];
    const uint pb = u * 8u;
    const uint r0 = grp_pairs[pb];
    const uint r1 = (cnt > 1u) ? grp_pairs[pb + 1u] : r0;
    const uint r2 = (cnt > 2u) ? grp_pairs[pb + 2u] : r0;
    const uint r3 = (cnt > 3u) ? grp_pairs[pb + 3u] : r0;
    const uint r4 = (cnt > 4u) ? grp_pairs[pb + 4u] : r0;
    const uint r5 = (cnt > 5u) ? grp_pairs[pb + 5u] : r0;
    const uint r6 = (cnt > 6u) ? grp_pairs[pb + 6u] : r0;
    const uint r7 = (cnt > 7u) ? grp_pairs[pb + 7u] : r0;

    const uint nblk32 = p.I / 32u;
    const ulong row_bytes = ulong(p.k_padded);
    const ulong s_stride = ulong(p.scale_stride);
    const ulong w_row = ulong(eid) * ulong(p.H) + ulong(h);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    for (uint blk = lane; blk < nblk32; blk += 32u) {
        const float sw = grain_ue8m0_to_float(W2_ue8m0[w_row * s_stride + ulong(blk)]);
        const ulong w_base = w_row * row_bytes + ulong(blk) * 32ull;
        const uint4 ww0 = *reinterpret_cast<device const uint4*>(W2_fp8 + w_base);
        const uint4 ww1 = *reinterpret_cast<device const uint4*>(W2_fp8 + w_base + 16ull);
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
        {
            const float4 w0 = ink2_unpack_fp8x4(ww0.x), w1 = ink2_unpack_fp8x4(ww0.y);
            const float4 w2 = ink2_unpack_fp8x4(ww0.z), w3 = ink2_unpack_fp8x4(ww0.w);
            const uint k0 = blk * 32u;
            ink2_acc_4x4_single(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r0, p.I, k0)), w0, w1, w2, w3, b0);
            if (cnt > 1u) ink2_acc_4x4_single(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r1, p.I, k0)), w0, w1, w2, w3, b1);
            if (cnt > 2u) ink2_acc_4x4_single(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r2, p.I, k0)), w0, w1, w2, w3, b2);
            if (cnt > 3u) ink2_acc_4x4_single(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r3, p.I, k0)), w0, w1, w2, w3, b3);
            if (cnt > 4u) ink2_acc_4x4_single(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r4, p.I, k0)), w0, w1, w2, w3, b4);
            if (cnt > 5u) ink2_acc_4x4_single(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r5, p.I, k0)), w0, w1, w2, w3, b5);
            if (cnt > 6u) ink2_acc_4x4_single(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r6, p.I, k0)), w0, w1, w2, w3, b6);
            if (cnt > 7u) ink2_acc_4x4_single(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r7, p.I, k0)), w0, w1, w2, w3, b7);
        }
        {
            const float4 w0 = ink2_unpack_fp8x4(ww1.x), w1 = ink2_unpack_fp8x4(ww1.y);
            const float4 w2 = ink2_unpack_fp8x4(ww1.z), w3 = ink2_unpack_fp8x4(ww1.w);
            const uint k1 = blk * 32u + 16u;
            ink2_acc_4x4_single(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r0, p.I, k1)), w0, w1, w2, w3, b0);
            if (cnt > 1u) ink2_acc_4x4_single(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r1, p.I, k1)), w0, w1, w2, w3, b1);
            if (cnt > 2u) ink2_acc_4x4_single(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r2, p.I, k1)), w0, w1, w2, w3, b2);
            if (cnt > 3u) ink2_acc_4x4_single(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r3, p.I, k1)), w0, w1, w2, w3, b3);
            if (cnt > 4u) ink2_acc_4x4_single(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r4, p.I, k1)), w0, w1, w2, w3, b4);
            if (cnt > 5u) ink2_acc_4x4_single(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r5, p.I, k1)), w0, w1, w2, w3, b5);
            if (cnt > 6u) ink2_acc_4x4_single(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r6, p.I, k1)), w0, w1, w2, w3, b6);
            if (cnt > 7u) ink2_acc_4x4_single(reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r7, p.I, k1)), w0, w1, w2, w3, b7);
        }
        acc0 = fma(b0, sw, acc0);
        if (cnt > 1u) acc1 = fma(b1, sw, acc1);
        if (cnt > 2u) acc2 = fma(b2, sw, acc2);
        if (cnt > 3u) acc3 = fma(b3, sw, acc3);
        if (cnt > 4u) acc4 = fma(b4, sw, acc4);
        if (cnt > 5u) acc5 = fma(b5, sw, acc5);
        if (cnt > 6u) acc6 = fma(b6, sw, acc6);
        if (cnt > 7u) acc7 = fma(b7, sw, acc7);
    }
    const float t0 = simd_sum(acc0);
    const float t1 = (cnt > 1u) ? simd_sum(acc1) : 0.0f;
    const float t2 = (cnt > 2u) ? simd_sum(acc2) : 0.0f;
    const float t3 = (cnt > 3u) ? simd_sum(acc3) : 0.0f;
    const float t4 = (cnt > 4u) ? simd_sum(acc4) : 0.0f;
    const float t5 = (cnt > 5u) ? simd_sum(acc5) : 0.0f;
    const float t6 = (cnt > 6u) ? simd_sum(acc6) : 0.0f;
    const float t7 = (cnt > 7u) ? simd_sum(acc7) : 0.0f;
    if (lane == 0u) {
        w2_partial[grain_offset_2d(r0, p.H, h)] = t0;
        if (cnt > 1u) w2_partial[grain_offset_2d(r1, p.H, h)] = t1;
        if (cnt > 2u) w2_partial[grain_offset_2d(r2, p.H, h)] = t2;
        if (cnt > 3u) w2_partial[grain_offset_2d(r3, p.H, h)] = t3;
        if (cnt > 4u) w2_partial[grain_offset_2d(r4, p.H, h)] = t4;
        if (cnt > 5u) w2_partial[grain_offset_2d(r5, p.H, h)] = t5;
        if (cnt > 6u) w2_partial[grain_offset_2d(r6, p.H, h)] = t6;
        if (cnt > 7u) w2_partial[grain_offset_2d(r7, p.H, h)] = t7;
    }
}

// Reduce FP32 w2_partial[M * top_k, H] across top_k slots -> BF16 out[M, H].
// Dispatch: grid = (div_ceil(H, 256), M, 1), tg = (256, 1, 1)
[[kernel]] void ink2_situ_moe_w2_reduce_bf16(
    device const float* w2_partial   [[buffer(0)]], // [M * top_k, H]
    device const int* expert_ids     [[buffer(1)]], // [M * top_k]
    device bfloat* out               [[buffer(2)]], // [M, H]
    constant Ink2SituParams& p       [[buffer(3)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    const uint h = gid.x;
    const uint m = gid.y;
    if (h >= p.H || m >= p.M) return;
    float total = 0.0f;
    for (uint slot = 0u; slot < p.top_k; ++slot) {
        const uint r = m * p.top_k + slot;
        const int eid = expert_ids[r];
        if (eid < 0 || uint(eid) >= p.E) continue;
        total += w2_partial[grain_offset_2d(r, p.H, h)];
    }
    out[grain_offset_2d(m, p.H, h)] = bfloat(total);
}

// Final logit softcap (30.0 * tanh(x / 30.0)) + unpadded_vocab_size -inf masking (preserving -inf!).
// Dispatch: grid = (div_ceil(V, 256), M, 1), tg = (256, 1, 1)
[[kernel]] void ink2_logit_softcap_mask_f32(
    device float* logits             [[buffer(0)]], // [M, V]
    constant Ink2SoftcapParams& p    [[buffer(1)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    const uint v = gid.x;
    const uint m = gid.y;
    if (m >= p.M || v >= p.V) return;
    const ulong off = grain_offset_2d(m, p.V, v);
    if (v >= p.valid_V) {
        logits[off] = -INFINITY;
        return;
    }
    const float x = logits[off];
    if (isfinite(x) && p.softcap > 0.0f) {
        const float z = x / p.softcap;
        const float t = (z >= 20.0f) ? 1.0f : ((z <= -20.0f) ? -1.0f : tanh(z));
        logits[off] = p.softcap * t;
    }
}

// Live-serving ABI 6 helpers mirroring qwen3_dense stage0_prepare_{prefill,decode}_step
GRAIN_INLINE GrainLaneSamplingConfig ink2_build_sampling_cfg(
    const Ink2SamplingParams sp,
    constant Ink2ForgeStepParams& p,
    uint lane_id,
    bool active)
{
    const bool uninit = (sp.temperature == 0.0f) && (sp.top_p == 0.0f) && (sp.repetition_penalty == 0.0f);
    GrainLaneSamplingConfig sc;
    sc.temperature = uninit ? max(p.temperature, 1e-5f) : max(isfinite(sp.temperature) ? sp.temperature : p.temperature, 1e-5f);
    sc.top_p = uninit ? clamp(p.top_p, 1e-5f, 1.0f) : clamp((isfinite(sp.top_p) && sp.top_p > 0.0f) ? sp.top_p : 1.0f, 1e-5f, 1.0f);
    sc.min_p = uninit ? 0.0f : clamp(isfinite(sp.min_p) ? sp.min_p : 0.0f, 0.0f, 1.0f);
    sc.repetition_penalty = uninit ? 1.0f : ((isfinite(sp.repetition_penalty) && sp.repetition_penalty > 0.0f) ? sp.repetition_penalty : 1.0f);
    sc.presence_penalty = uninit ? 0.0f : (isfinite(sp.presence_penalty) ? sp.presence_penalty : 0.0f);
    sc.frequency_penalty = uninit ? 0.0f : (isfinite(sp.frequency_penalty) ? sp.frequency_penalty : 0.0f);
    sc.top_k = uninit ? p.top_k : sp.top_k;
    // Match ring_verify_accept exact greedy argmax when temperature <= 0.01 (100% lossless equivalence!).
    if (!uninit && sc.temperature <= 0.010001f) {
        sc.top_k = 1u;
    }
    sc.slot_id = lane_id;
    sc.active = active ? 1u : 0u;
    sc.use_grammar_mask = (active && lane_id == 0u) ? 1u : 0u;
    sc._pad0 = 0u;
    sc._pad1 = 0u;
    return sc;
}

[[kernel]] void ink2_prepare_prefill_step(
    device const int* request_slots                  [[buffer(0)]],
    device const long* request_gens                  [[buffer(1)]],
    device const int* query_lengths                  [[buffer(2)]],
    device const int* prompt_tokens                  [[buffer(3)]],
    device const int* prompt_positions               [[buffer(4)]],
    device const long* consumed_tokens               [[buffer(5)]],
    device const Ink2SamplingParams* samp_params     [[buffer(6)]],
    device ulong* step_state                         [[buffer(7)]],
    device int* token_ids                            [[buffer(8)]],
    device int* positions                            [[buffer(9)]],
    device int* state_slot_out                       [[buffer(10)]],
    device int* save_token_rows                      [[buffer(11)]],
    device GrainLaneSamplingConfig* scfgs            [[buffer(12)]],
    device GrainLaneCompletionInput* cinps           [[buffer(13)]],
    device ulong* rng_counters                       [[buffer(14)]],
    constant Ink2ForgeStepParams& p                  [[buffer(15)]],
    uint m                                           [[thread_position_in_grid]])
{
    if (m >= p.token_cap) return;
    const int rslot = request_slots[0];
    const long rgen = request_gens[0];
    const int raw_q = query_lengths[0];
    const uint q_len = (raw_q > 0) ? min(uint(raw_q), p.token_cap) : 0u;
    const bool active = (rslot > 0) && (q_len > 0u);
    if (active && m < q_len) {
        const int tok = prompt_tokens[m];
        token_ids[m] = (tok >= 0 && uint(tok) < p.vocab_size) ? tok : 0;
        positions[m] = prompt_positions[m];
    } else {
        token_ids[m] = 0;
        positions[m] = -1;
    }
    if (m == 0u) {
        state_slot_out[0] = active ? rslot : 0;
        save_token_rows[0] = active ? int(q_len - 1u) : -1;
        if (active) {
            const uint idx = uint(rslot - 1) % p.C;
            const ulong sb = ulong(idx) * 4ull;
            if (step_state[sb + 3ull] == 0ull || step_state[sb + 0ull] != ulong(rgen)) {
                step_state[sb + 0ull] = ulong(rgen);
                step_state[sb + 1ull] = 0ull;
                step_state[sb + 2ull] = 0ull;
                step_state[sb + 3ull] = 1ull;
            }
            rng_counters[0] = step_state[sb + 2ull];
        } else {
            rng_counters[0] = 0ull;
        }
        const Ink2SamplingParams sp = samp_params[0];
        scfgs[0] = ink2_build_sampling_cfg(sp, p, 0u, active);
        const bool uninit = (sp.temperature == 0.0f) && (sp.top_p == 0.0f) && (sp.repetition_penalty == 0.0f);
        GrainLaneCompletionInput ci;
        ci.generation = rgen;
        ci.prev_consumed_tokens = active ? max(0l, consumed_tokens[0]) : 0l;
        ci.prev_generated_tokens = 0l;
        ci.step_consumed_tokens = active ? int(q_len) : 0;
        ci.max_generated_tokens = uninit ? int(p.max_generated) : int(sp.max_output_tokens);
        ci.eos_token_id = p.eos_token_id;
        ci.slot_id = 0u;
        ci.active = active ? 1u : 0u;
        ci._pad0 = 0u;
        cinps[0] = ci;
    }
}

[[kernel]] void ink2_prepare_decode_step(
    device const int* request_slots                  [[buffer(0)]],
    device const long* request_gens                  [[buffer(1)]],
    device const int* decode_tokens                  [[buffer(2)]],
    device const int* decode_positions               [[buffer(3)]],
    device const long* consumed_tokens               [[buffer(4)]],
    device const Ink2SamplingParams* samp_params     [[buffer(5)]],
    device ulong* step_state                         [[buffer(6)]],
    device int* token_ids                            [[buffer(7)]],
    device int* positions                            [[buffer(8)]],
    device int* state_slot_out                       [[buffer(9)]],
    device GrainLaneSamplingConfig* scfgs            [[buffer(10)]],
    device GrainLaneCompletionInput* cinps           [[buffer(11)]],
    device ulong* rng_counters                       [[buffer(12)]],
    constant Ink2ForgeStepParams& p                  [[buffer(13)]],
    uint tid                                         [[thread_position_in_grid]])
{
    if (tid >= p.B) return;
    const int rslot = request_slots[tid];
    const long rgen = request_gens[tid];
    const int tok = decode_tokens[tid];
    const int pos = decode_positions[tid];
    const bool active = (rslot > 0) && (pos >= 0);
    ulong prev_gen = 0ull;
    if (active) {
        const uint idx = uint(rslot - 1) % p.C;
        const ulong sb = ulong(idx) * 4ull;
        if (step_state[sb + 3ull] == 0ull || step_state[sb + 0ull] != ulong(rgen)) {
            step_state[sb + 0ull] = ulong(rgen);
            step_state[sb + 1ull] = 0ull;
            step_state[sb + 2ull] = 0ull;
            step_state[sb + 3ull] = 1ull;
        }
        prev_gen = step_state[sb + 1ull];
        rng_counters[tid] = step_state[sb + 2ull];
    } else {
        rng_counters[tid] = 0ull;
    }
    token_ids[tid] = (active && tok >= 0 && uint(tok) < p.vocab_size) ? tok : 0;
    positions[tid] = active ? pos : -1;
    state_slot_out[tid] = active ? rslot : 0;
    const Ink2SamplingParams sp = samp_params[tid];
    scfgs[tid] = ink2_build_sampling_cfg(sp, p, tid, active);
    const bool uninit = (sp.temperature == 0.0f) && (sp.top_p == 0.0f) && (sp.repetition_penalty == 0.0f);
    GrainLaneCompletionInput ci;
    ci.generation = rgen;
    ci.prev_consumed_tokens = active ? max(0l, consumed_tokens[tid]) : 0l;
    ci.prev_generated_tokens = long(prev_gen);
    ci.step_consumed_tokens = 0;
    ci.max_generated_tokens = uninit ? int(p.max_generated) : int(sp.max_output_tokens);
    ci.eos_token_id = p.eos_token_id;
    ci.slot_id = tid;
    ci.active = active ? 1u : 0u;
    ci._pad0 = 0u;
    cinps[tid] = ci;
}

[[kernel]] void ink2_finalize_prefill_only(
    device const int* request_slots         [[buffer(0)]],
    device const long* request_gens         [[buffer(1)]],
    device const int* query_lengths         [[buffer(2)]],
    device const long* consumed_tokens      [[buffer(3)]],
    device const int* frame_index           [[buffer(4)]],
    device const long* submission_seq       [[buffer(5)]],
    device long* completion_records         [[buffer(6)]],
    constant Ink2ForgeStepParams& p         [[buffer(7)]],
    uint tid                                [[thread_position_in_grid]])
{
    if (tid >= p.C) return;
    const uint frame = uint(frame_index[0]) & 1u;
    const long sub_seq = submission_seq[0];
    const uint stride = GRAIN_CR_HEADER_FIELDS + p.T;
    device long* rec = completion_records + (ulong(frame) * ulong(p.C) + ulong(tid)) * ulong(stride);
    const int raw_q = query_lengths[0];
    const uint q_len = (raw_q > 0) ? min(uint(raw_q), p.token_cap) : 0u;
    const bool active = (tid == 0u) && (request_slots[0] > 0) && (q_len > 0u);
    for (uint t = 0u; t < p.T; ++t) rec[GRAIN_CR_HEADER_FIELDS + t] = -1l;
    rec[GRAIN_CR_GENERATION]           = active ? request_gens[0] : 0l;
    rec[GRAIN_CR_SUBMISSION_SEQ]       = sub_seq;
    rec[GRAIN_CR_CONSUMED_TOKENS]      = active ? (max(0l, consumed_tokens[0]) + long(q_len)) : 0l;
    rec[GRAIN_CR_GENERATED_TOKENS]     = 0l;
    rec[GRAIN_CR_TOKEN_ID]             = -1l;
    rec[GRAIN_CR_STATUS]               = active ? GRAIN_COMPLETION_STATUS_ACTIVE : GRAIN_COMPLETION_STATUS_INACTIVE;
    rec[GRAIN_CR_ERROR_CODE]           = 0l;
    rec[GRAIN_CR_RESERVED0]            = 0l;
    rec[GRAIN_CR_EMITTED_COUNT]        = 0l;
    rec[GRAIN_CR_OFFERED_DRAFTS]       = 0l;
    rec[GRAIN_CR_ACCEPTED_DRAFTS]      = 0l;
    rec[GRAIN_CR_COPY_OFFERED_MASK]    = 0l;
    rec[GRAIN_CR_CONTRACT_RESERVED]    = -1l;
    rec[GRAIN_CR_DRAFT_CACHE_CONSUMED] = -1l;
    rec[GRAIN_CR_RESERVED1]            = 0l;
    rec[GRAIN_CR_VERIFICATION_WIDTH]   = 0l;
}

// Clear all C lanes of completion_records[frame] to INACTIVE before completion_finalize_abi6.
[[kernel]] void ink2_clear_completion_frame(
    device const int* frame_index           [[buffer(0)]],
    device const long* submission_seq       [[buffer(1)]],
    device long* completion_records         [[buffer(2)]],
    constant Ink2ForgeStepParams& p         [[buffer(3)]],
    uint tid                                [[thread_position_in_grid]])
{
    if (tid >= p.C) return;
    const uint frame = uint(frame_index[0]) & 1u;
    const uint stride = GRAIN_CR_HEADER_FIELDS + p.T;
    const ulong base = (ulong(frame) * ulong(p.C) + ulong(tid)) * ulong(stride);
    for (uint i = 0u; i < stride; ++i) {
        completion_records[base + i] = 0l;
    }
    completion_records[base + GRAIN_CR_SUBMISSION_SEQ] = submission_seq[0];
    completion_records[base + GRAIN_CR_TOKEN_ID] = -1l;
    completion_records[base + GRAIN_CR_STATUS] = GRAIN_COMPLETION_STATUS_INACTIVE;
    completion_records[base + GRAIN_CR_CONTRACT_RESERVED] = -1l;
    completion_records[base + GRAIN_CR_DRAFT_CACHE_CONSUMED] = -1l;
    for (uint t = 0u; t < p.T; ++t) {
        completion_records[base + GRAIN_CR_HEADER_FIELDS + t] = -1l;
    }
}

// Persist per-slot generated_count & rng_counter after valid sample (mirrors stage0_commit_forge_step).
[[kernel]] void ink2_commit_forge_step(
    device const int* request_slots         [[buffer(0)]],
    device const int* sampled_tokens        [[buffer(1)]],
    device const ulong* rng_counters        [[buffer(2)]],
    device ulong* step_state                [[buffer(3)]],
    constant Ink2ForgeStepParams& p         [[buffer(4)]],
    uint tid                                [[thread_position_in_grid]])
{
    if (tid >= p.B) return;
    const int rslot = request_slots[tid];
    if (rslot > 0 && sampled_tokens[tid] >= 0) {
        const uint idx = uint(rslot - 1) % p.C;
        const ulong sb = ulong(idx) * 4ull;
        step_state[sb + 1ull] += 1ull;
        step_state[sb + 2ull] = rng_counters[tid];
    }
}

// ===========================================================================
// Speculative Decode (DFlash2 & MTP/DSpark) State Capture, Rollback & Draft
// ===========================================================================

struct Ink2SpecTapParams {
    uint32_t M;
    uint32_t H;
    uint32_t num_taps;
    uint32_t tap_idx;
    uint32_t num_state_rows;
    uint32_t use_save_row;
    uint32_t max_draft_k;
    uint32_t _pad0;
};
static_assert(sizeof(Ink2SpecTapParams) == 32, "Ink2SpecTapParams must be 32 bytes");

struct Ink2SconvSpecParams {
    uint32_t M;
    uint32_t C;
    uint32_t W;
    uint32_t is_dynamic;
    uint32_t kv_heads;
    uint32_t state_row_bytes;
    uint32_t hist_region_off;
    uint32_t num_state_rows;
    uint32_t log_elem_off;
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};
static_assert(sizeof(Ink2SconvSpecParams) == 48, "Ink2SconvSpecParams must be 48 bytes");

struct Ink2SconvCommitParams {
    uint32_t num_logical_layers;
    uint32_t kv_dim;
    uint32_t H;
    uint32_t hist_len;
    uint32_t state_row_bytes;
    uint32_t kv_region_off;
    uint32_t st_region_off;
    uint32_t num_state_rows;
};
static_assert(sizeof(Ink2SconvCommitParams) == 32, "Ink2SconvCommitParams must be 32 bytes");

struct Ink2SpecPrepParams {
    uint32_t B;
    uint32_t C;
    uint32_t T;
    uint32_t vocab_size;
    uint32_t valid_vocab_size;
    uint32_t page_tokens;
    uint32_t max_pages_per_seq;
    uint32_t token_cap;
    uint32_t max_generated;
    int32_t  eos_token_id;
    uint32_t draft_tokens;
    uint32_t ring_entries;
    float    temperature;
    float    top_p;
    uint32_t top_k;
    uint32_t H;
    uint32_t num_taps;
    uint32_t num_state_rows;
    uint32_t _pad0;
    uint32_t _pad1;
};
static_assert(sizeof(Ink2SpecPrepParams) == 80, "Ink2SpecPrepParams must be 80 bytes");

struct Ink2DraftAttnParams {
    uint32_t blk;
    uint32_t ctx_len;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t D;
    float    eps;
    float    rope_theta;
    uint32_t H;
    uint32_t conv_k;
    uint32_t conv_g;
    uint32_t side;
    uint32_t kv_cap;
    uint32_t window;
    uint32_t use_accepted_count;
    uint32_t num_taps;
    uint32_t _pad0;
};
static_assert(sizeof(Ink2DraftAttnParams) == 64, "Ink2DraftAttnParams must be 64 bytes");

struct Ink2Df2SelectParams {
    uint32_t K;
    uint32_t V;
    uint32_t valid_V;
    uint32_t selector_rank;
    uint32_t selector_top_k;
    float    softcap;
    uint32_t softcap_after_corr;
    uint32_t _pad0;
};
static_assert(sizeof(Ink2Df2SelectParams) == 32, "Ink2Df2SelectParams must be 32 bytes");

struct Ink2MtpMixParams {
    uint32_t H;
    uint32_t num_taps;
    uint32_t fuse_row;
    uint32_t blk;
    float    eps;
    uint32_t vocab_size;
    uint32_t _pad0;
    uint32_t _pad1;
};
static_assert(sizeof(Ink2MtpMixParams) == 32, "Ink2MtpMixParams must be 32 bytes");

struct Ink2MtpMarkovParams {
    uint32_t step_s;
    uint32_t H;
    uint32_t R;
    uint32_t V;
    uint32_t valid_V;
    float    softcap;
    uint32_t _pad0;
    uint32_t _pad1;
};
static_assert(sizeof(Ink2MtpMarkovParams) == 32, "Ink2MtpMarkovParams must be 32 bytes");

GRAIN_INLINE float ink2_safe_tanh_f32(float z) {
    if (z >= 20.0f) return 1.0f;
    if (z <= -20.0f) return -1.0f;
    return tanh(z);
}

// Capture a single target hidden row (last prompt row or decode row 0) into persistent
// state.spec_target_hidden[slot, tap_idx, 0..H] (strictly null-row-0 immutable!).
// Dispatch: grid = (div_ceil(H, 256), 1, 1), tg = (256, 1, 1)
[[kernel]] void ink2_capture_tap_row_bf16(
    device const bfloat* src            [[buffer(0)]], // [M, H]
    device const int* state_slot_ids    [[buffer(1)]], // [1]
    device const int* save_token_rows   [[buffer(2)]], // [1]
    device bfloat* spec_target_hidden   [[buffer(3)]], // [num_state_rows, num_taps, H]
    constant Ink2SpecTapParams& p       [[buffer(4)]],
    uint h                              [[thread_position_in_grid]])
{
    if (h >= p.H) return;
    const int slot_i = state_slot_ids[0];
    if (slot_i <= 0 || uint(slot_i) >= p.num_state_rows) return;
    const int row_i = (p.use_save_row != 0u) ? save_token_rows[0] : 0;
    if (row_i < 0 || uint(row_i) >= p.M) return;
    const ulong dst_off = (ulong(uint(slot_i)) * ulong(p.num_taps) + ulong(p.tap_idx)) * ulong(p.H) + ulong(h);
    spec_target_hidden[dst_off] = src[grain_offset_2d(uint(row_i), p.H, h)];
}

// Capture all M=8 candidate rows at tap_idx into scratch cand_taps[tap_idx, 0..M-1, 0..H].
// Dispatch: grid = (div_ceil(H, 256), M, 1), tg = (256, 1, 1)
[[kernel]] void ink2_copy_tap_all_rows_bf16(
    device const bfloat* src            [[buffer(0)]], // [M, H]
    device bfloat* cand_taps            [[buffer(1)]], // [num_taps, M, H]
    constant Ink2SpecTapParams& p       [[buffer(2)]],
    uint2 gid                           [[thread_position_in_grid]])
{
    const uint h = gid.x;
    const uint m = gid.y;
    if (h >= p.H || m >= p.M) return;
    const ulong dst_off = (ulong(p.tap_idx) * ulong(p.M) + ulong(m)) * ulong(p.H) + ulong(h);
    cand_taps[dst_off] = src[grain_offset_2d(m, p.H, h)];
}

// Commit accepted_count-1 candidate tap rows from scratch into persistent state.spec_target_hidden[slot].
// Dispatch: grid = (div_ceil(H, 256), num_taps, 1), tg = (256, 1, 1)
[[kernel]] void ink2_commit_spec_tap_bf16(
    device const bfloat* cand_taps      [[buffer(0)]], // [num_taps, M, H]
    device const int* state_slot_ids    [[buffer(1)]], // [1]
    device const uint* accepted_count   [[buffer(2)]], // [1]
    device bfloat* spec_target_hidden   [[buffer(3)]], // [num_state_rows, num_taps, H]
    constant Ink2SpecTapParams& p       [[buffer(4)]],
    uint2 gid                           [[thread_position_in_grid]])
{
    const uint h = gid.x;
    const uint t_idx = gid.y;
    if (h >= p.H || t_idx >= p.num_taps) return;
    const int slot_i = state_slot_ids[0];
    if (slot_i <= 0 || uint(slot_i) >= p.num_state_rows) return;
    const uint acc = clamp(accepted_count[0], 1u, p.M);
    const uint src_m = acc - 1u;
    const ulong src_off = (ulong(t_idx) * ulong(p.M) + ulong(src_m)) * ulong(p.H) + ulong(h);
    const ulong dst_off = (ulong(uint(slot_i)) * ulong(p.num_taps) + ulong(t_idx)) * ulong(p.H) + ulong(h);
    spec_target_hidden[dst_off] = cand_taps[src_off];
}

// Non-mutating speculative sconv: reads pre-step history from ContinuationPool, computes causal
// conv over M=8 verify tokens, and logs [hbuf[0..hist_len-1], x[0..M-1]] into sconv_log so
// Stage C can commit exact post-acceptance history [acc..acc+hist_len-1] with zero corruption!
// Dispatch: grid = (div_ceil(C, 256), 1, 1), tg = (256, 1, 1)
[[kernel]] void ink2_sconv_spec_bf16(
    device const bfloat* x              [[buffer(0)]], // [M, C]
    device const bfloat* static_w       [[buffer(1)]], // static: [C, W]; dynamic: [W, C]
    device const bfloat* dyn_w          [[buffer(2)]], // dynamic: [M, kv_heads, W]
    device const int* positions         [[buffer(3)]], // [M]
    device const int* state_slots       [[buffer(4)]], // [1]
    device const uchar* cont_pool       [[buffer(5)]], // ContinuationPool (READ-ONLY!)
    device bfloat* out                  [[buffer(6)]], // [M, C]
    device bfloat* sconv_log            [[buffer(7)]], // scratch log [(hist_len + M), C] at log_elem_off
    constant Ink2SconvSpecParams& p     [[buffer(8)]],
    uint c                              [[thread_position_in_grid]])
{
    if (c >= p.C || p.M == 0u || p.W < 2u) return;
    const uint W = p.W;
    const uint hist_len = W - 1u;
    const int slot_i = state_slots[0];
    const bool valid_slot = (slot_i > 0) && (uint(slot_i) < p.num_state_rows);
    device const bfloat* hist = valid_slot
        ? reinterpret_cast<device const bfloat*>(cont_pool + ulong(uint(slot_i)) * ulong(p.state_row_bytes) + ulong(p.hist_region_off))
        : nullptr;

    float hbuf[8];
    const ulong log_base = ulong(p.log_elem_off);
    for (uint k = 0u; k < hist_len && k < 8u; ++k) {
        const float hv = (hist != nullptr) ? float(hist[grain_offset_2d(k, p.C, c)]) : 0.0f;
        hbuf[k] = hv;
        sconv_log[log_base + ulong(k) * ulong(p.C) + ulong(c)] = bfloat(hv);
    }

    const float norm_scale = (p.is_dynamic != 0u) ? rsqrt(float(2u * W + 1u)) : rsqrt(float(W + 1u));
    const uint head_dim = (p.kv_heads > 0u) ? (p.C / p.kv_heads) : p.C;
    const uint h_idx = (head_dim > 0u) ? (c / head_dim) : 0u;

    for (uint m = 0u; m < p.M; ++m) {
        const int pos = positions[m];
        if (pos < 0) {
            out[grain_offset_2d(m, p.C, c)] = bfloat(0.0f);
            sconv_log[log_base + ulong(hist_len + m) * ulong(p.C) + ulong(c)] = bfloat(0.0f);
            continue;
        }
        const float x_cur = float(x[grain_offset_2d(m, p.C, c)]);
        sconv_log[log_base + ulong(hist_len + m) * ulong(p.C) + ulong(c)] = bfloat(x_cur);
        float acc = x_cur;
        for (uint lag = 0u; lag < W; ++lag) {
            float xv = 0.0f;
            if (int(lag) <= pos) {
                if (lag == 0u) {
                    xv = x_cur;
                } else {
                    // hbuf shifts by 1 after every active m, so hbuf[hist_len - lag]
                    // is ALWAYS exact lag positions prior for both m == 0 and m > 0.
                    const uint hi = hist_len - lag;
                    xv = (hi < 8u) ? hbuf[hi] : 0.0f;
                }
            }
            float wv = 0.0f;
            if (p.is_dynamic != 0u) {
                wv = float(static_w[grain_offset_2d(lag, p.C, c)])
                   + float(dyn_w[ulong(m) * ulong(p.kv_heads * W) + ulong(h_idx * W + lag)]);
            } else {
                const uint tap = W - 1u - lag;
                wv = float(static_w[grain_offset_2d(c, W, tap)]);
            }
            acc = fma(wv, xv, acc);
        }
        out[grain_offset_2d(m, p.C, c)] = bfloat(acc * norm_scale);

        // Shift tail history so subsequent verified tokens m = 1..7 see exact causal history!
        for (uint k = 0u; k + 1u < hist_len && k + 1u < 8u; ++k) {
            hbuf[k] = hbuf[k + 1u];
        }
        if (hist_len > 0u) {
            hbuf[hist_len - 1u] = x_cur;
        }
    }
}

// Atomic rollback/commit of ALL 4*L sconv histories from sconv_log[acc .. acc+hist_len-1]
// into ContinuationPool[slot] (strictly null-row-0 immutable!).
// Dispatch: grid = (div_ceil(max(kv_dim, H), 256), 4 * num_logical_layers, 1), tg = (256, 1, 1)
[[kernel]] void ink2_commit_spec_sconv_bf16(
    device const bfloat* sconv_log      [[buffer(0)]],
    device const int* state_slots       [[buffer(1)]], // [1]
    device const uint* accepted_count   [[buffer(2)]], // [1]
    device uchar* cont_pool             [[buffer(3)]],
    constant Ink2SconvCommitParams& p   [[buffer(4)]],
    uint2 gid                           [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint stream_y = gid.y;
    const uint total_streams = 4u * p.num_logical_layers;
    if (stream_y >= total_streams) return;
    const int slot_i = state_slots[0];
    if (slot_i <= 0 || uint(slot_i) >= p.num_state_rows) return;
    const uint acc = clamp(accepted_count[0], 1u, 8u);
    const uint hist_len = p.hist_len;
    const uint log_rows = hist_len + 8u;
    const uint kv_streams = 2u * p.num_logical_layers;
    const ulong kv_log_elems = ulong(kv_streams) * ulong(log_rows) * ulong(p.kv_dim);

    uint width = 0u;
    ulong dst_byte_off = 0ull;
    ulong src_elem_off = 0ull;
    if (stream_y < kv_streams) {
        width = p.kv_dim;
        if (c >= width) return;
        dst_byte_off = ulong(uint(slot_i)) * ulong(p.state_row_bytes)
                     + ulong(p.kv_region_off)
                     + ulong(stream_y) * ulong(hist_len) * ulong(width) * 2ull;
        src_elem_off = ulong(stream_y) * ulong(log_rows) * ulong(width);
    } else {
        const uint idx = stream_y - kv_streams;
        width = p.H;
        if (c >= width) return;
        dst_byte_off = ulong(uint(slot_i)) * ulong(p.state_row_bytes)
                     + ulong(p.st_region_off)
                     + ulong(idx) * ulong(hist_len) * ulong(width) * 2ull;
        src_elem_off = kv_log_elems + ulong(idx) * ulong(log_rows) * ulong(width);
    }
    device bfloat* dst = reinterpret_cast<device bfloat*>(cont_pool + dst_byte_off);
    for (uint k = 0u; k < hist_len; ++k) {
        dst[ulong(k) * ulong(width) + ulong(c)] = sconv_log[src_elem_off + ulong(acc + k) * ulong(width) + ulong(c)];
    }
}

// Stage A prepare for speculative_{mtp,dflash2}_b1_d7:
// Loads anchor tok_0 + pos_0 + speculative_prefix_limit (ValueSource=19), clamps
// active_draft_k = min(K, remaining_tokens - 1), builds dynamic GrainRingVerifyParams
// (greedy when temperature <= 0.01, Philox rejection sampling when > 0.01), and copies
// persistent state.spec_target_hidden[rslot] -> scratch ctx_taps_out[num_taps * H].
// Dispatch: grid = (1, 1, 1), tg = (256, 1, 1)
[[kernel]] void ink2_prepare_spec_step(
    device const int* request_slots                  [[buffer(0)]],
    device const long* request_gens                  [[buffer(1)]],
    device const int* decode_tokens                  [[buffer(2)]],
    device const int* decode_positions               [[buffer(3)]],
    device const long* consumed_tokens               [[buffer(4)]],
    device const Ink2SamplingParams* samp_params     [[buffer(5)]],
    device const int* spec_prefix_limit              [[buffer(6)]],
    device const ulong* rng_seeds_in                 [[buffer(7)]],
    device const bfloat* spec_target_hidden          [[buffer(8)]],
    device ulong* step_state                         [[buffer(9)]],
    device int* token_ids                            [[buffer(10)]],
    device int* positions                            [[buffer(11)]],
    device int* state_slot_out                       [[buffer(12)]],
    device GrainLaneCompletionInput* cinps           [[buffer(13)]],
    device uint* ring_draft_counts                   [[buffer(14)]],
    device int* ring_base_positions                  [[buffer(15)]],
    device ulong* ring_rng_seeds                     [[buffer(16)]],
    device ulong* ring_rng_counters                  [[buffer(17)]],
    device GrainRingVerifyParams* out_rv_params      [[buffer(18)]],
    device bfloat* ctx_taps_out                      [[buffer(19)]],
    constant Ink2SpecPrepParams& p                   [[buffer(20)]],
    uint tid                                         [[thread_index_in_threadgroup]])
{
    const int rslot = request_slots[0];
    const long rgen = request_gens[0];
    const int tok = decode_tokens[0];
    const int pos = decode_positions[0];
    const bool active = (rslot > 0) && (pos >= 0);

    // Cooperatively copy [num_taps * H] target hidden taps from state.spec_target_hidden[rslot]
    const uint total_tap_elems = p.num_taps * p.H;
    const bool valid_slot = active && (uint(rslot) < p.num_state_rows);
    const ulong tap_base = valid_slot ? (ulong(uint(rslot)) * ulong(total_tap_elems)) : 0ull;
    for (uint idx = tid; idx < total_tap_elems; idx += 256u) {
        ctx_taps_out[idx] = valid_slot ? spec_target_hidden[tap_base + idx] : bfloat(0.0f);
    }

    if (tid != 0u) return;

    ulong prev_gen = 0ull;
    ulong rng_ctr = 0ull;
    if (active) {
        const uint idx = uint(rslot - 1) % p.C;
        const ulong sb = ulong(idx) * 4ull;
        if (step_state[sb + 3ull] == 0ull || step_state[sb + 0ull] != ulong(rgen)) {
            step_state[sb + 0ull] = ulong(rgen);
            step_state[sb + 1ull] = 0ull;
            step_state[sb + 2ull] = 0ull;
            step_state[sb + 3ull] = 1ull;
        }
        prev_gen = step_state[sb + 1ull];
        rng_ctr = step_state[sb + 2ull];
    }

    const Ink2SamplingParams sp = samp_params[0];
    const bool uninit = (sp.temperature == 0.0f) && (sp.top_p == 0.0f) && (sp.repetition_penalty == 0.0f);
    const int max_gen = uninit ? int(p.max_generated) : int(sp.max_output_tokens);
    const float raw_temp = uninit ? p.temperature : (isfinite(sp.temperature) ? sp.temperature : p.temperature);
    const float eff_top_p = uninit ? clamp(p.top_p, 1e-5f, 1.0f) : clamp((isfinite(sp.top_p) && sp.top_p > 0.0f) ? sp.top_p : 1.0f, 1e-5f, 1.0f);
    const uint eff_top_k = uninit ? p.top_k : sp.top_k;

    const uint max_w = p.draft_tokens + 1u;
    const int raw_lim = spec_prefix_limit[0];
    uint active_w = (raw_lim > 0) ? min(uint(raw_lim), max_w) : max_w;
    if (max_gen > 0) {
        const long rem = max(1l, long(max_gen) - long(prev_gen));
        active_w = min(active_w, uint(rem));
    }
    const uint active_k = active ? ((active_w > 0u) ? (active_w - 1u) : 0u) : 0u;

    token_ids[0] = (active && tok >= 0 && uint(tok) < p.vocab_size) ? tok : 0;
    positions[0] = active ? pos : -1;
    for (uint s = 1u; s < max_w; ++s) {
        token_ids[s] = 0;
        positions[s] = -1;
    }

    state_slot_out[0] = active ? rslot : 0;
    ring_draft_counts[0] = active_k;
    ring_base_positions[0] = active ? pos : 0;
    if (valid_slot) {
        ring_rng_seeds[uint(rslot)] = rng_seeds_in[0];
        ring_rng_counters[uint(rslot)] = rng_ctr;
    }

    GrainRingVerifyParams rv;
    rv.B = 1u;
    rv.max_draft_tokens = p.draft_tokens;
    rv.ring_capacity = p.ring_entries;
    rv.vocab_size = p.vocab_size;
    rv.valid_vocab_size = p.valid_vocab_size;
    rv.temperature = (raw_temp <= 0.010001f) ? 0.0f : raw_temp;
    rv.top_k = eff_top_k;
    rv.top_p = eff_top_p;
    rv.null_row_index = 0u;
    rv.logits_stride = p.vocab_size;
    rv.num_state_rows = p.num_state_rows;
    rv._pad0 = 0u;
    out_rv_params[0] = rv;

    GrainLaneCompletionInput ci;
    ci.generation = rgen;
    ci.prev_consumed_tokens = active ? max(0l, consumed_tokens[0]) : 0l;
    ci.prev_generated_tokens = long(prev_gen);
    ci.step_consumed_tokens = 0;
    ci.max_generated_tokens = max_gen;
    ci.eos_token_id = p.eos_token_id;
    ci.slot_id = 0u;
    ci.active = active ? 1u : 0u;
    ci._pad0 = 0u;
    cinps[0] = ci;
}

// Multi-token ABI 6 completion finalizer for speculative_{mtp,dflash2}_b1_d7:
// Writes all emitted_count in [1..8] accepted tokens into completion_records[frame, 0, 16..],
// trims cleanly on EOS or max_generated_tokens, stamps OFFERED_DRAFTS / ACCEPTED_DRAFTS /
// VERIFICATION_WIDTH, clears inactive lanes 1..C-1, and persists step_state!
// Dispatch: grid = (1, 1, 1), tg = (C, 1, 1)
[[kernel]] void ink2_finalize_speculative_abi6(
    device const GrainLaneCompletionInput* cinps     [[buffer(0)]],
    device const int* request_slots                  [[buffer(1)]],
    device const uint* ring_draft_counts             [[buffer(2)]],
    device const uint* ring_accepted_count           [[buffer(3)]],
    device const int* ring_emitted_tokens            [[buffer(4)]],
    device const ulong* ring_rng_counters            [[buffer(5)]],
    device const int* frame_index                    [[buffer(6)]],
    device const long* submission_seq                [[buffer(7)]],
    device long* completion_records                  [[buffer(8)]],
    device ulong* step_state                         [[buffer(9)]],
    constant Ink2ForgeStepParams& p                  [[buffer(10)]],
    uint tid                                         [[thread_position_in_grid]])
{
    if (tid >= p.C) return;
    const uint frame = uint(frame_index[0]) & 1u;
    const long sub_seq = submission_seq[0];
    const uint stride = GRAIN_CR_HEADER_FIELDS + p.T;
    device long* rec = completion_records + (ulong(frame) * ulong(p.C) + ulong(tid)) * ulong(stride);

    for (uint t = 0u; t < p.T; ++t) {
        rec[GRAIN_CR_HEADER_FIELDS + t] = -1l;
    }

    const GrainLaneCompletionInput in = cinps[0];
    if (tid != 0u || in.active == 0u) {
        rec[GRAIN_CR_GENERATION]           = 0l;
        rec[GRAIN_CR_SUBMISSION_SEQ]       = sub_seq;
        rec[GRAIN_CR_CONSUMED_TOKENS]      = 0l;
        rec[GRAIN_CR_GENERATED_TOKENS]     = 0l;
        rec[GRAIN_CR_TOKEN_ID]             = -1l;
        rec[GRAIN_CR_STATUS]               = GRAIN_COMPLETION_STATUS_INACTIVE;
        rec[GRAIN_CR_ERROR_CODE]           = 0l;
        rec[GRAIN_CR_RESERVED0]            = 0l;
        rec[GRAIN_CR_EMITTED_COUNT]        = 0l;
        rec[GRAIN_CR_OFFERED_DRAFTS]       = 0l;
        rec[GRAIN_CR_ACCEPTED_DRAFTS]      = 0l;
        rec[GRAIN_CR_COPY_OFFERED_MASK]    = 0l;
        rec[GRAIN_CR_CONTRACT_RESERVED]    = -1l;
        rec[GRAIN_CR_DRAFT_CACHE_CONSUMED] = -1l;
        rec[GRAIN_CR_RESERVED1]            = 0l;
        rec[GRAIN_CR_VERIFICATION_WIDTH]   = 0l;
        return;
    }

    const uint offered = min(ring_draft_counts[0], min(p.draft_tokens, p.T - 1u));
    const uint verify_w = offered + 1u;
    uint emit_n = clamp(ring_accepted_count[0], 1u, verify_w);
    bool hit_eos = false;
    for (uint t = 0u; t < emit_n; ++t) {
        const int tk = ring_emitted_tokens[t];
        if (in.eos_token_id >= 0 && tk == in.eos_token_id) {
            emit_n = t + 1u;
            hit_eos = true;
            break;
        }
    }

    long status = hit_eos ? GRAIN_COMPLETION_STATUS_FINISHED_EOS : GRAIN_COMPLETION_STATUS_ACTIVE;
    if (in.max_generated_tokens > 0) {
        const long rem = max(0l, long(in.max_generated_tokens) - in.prev_generated_tokens);
        if (long(emit_n) > rem) {
            emit_n = uint(rem);
            hit_eos = false;
            status = GRAIN_COMPLETION_STATUS_FINISHED_LENGTH;
        } else if (long(emit_n) == rem && !hit_eos) {
            status = GRAIN_COMPLETION_STATUS_FINISHED_LENGTH;
        }
    }

    const uint acc_drafts = (emit_n > 0u) ? min(offered, emit_n - 1u) : 0u;
    const long new_generated = in.prev_generated_tokens + long(emit_n);
    const long first_tok = (emit_n > 0u) ? long(ring_emitted_tokens[0]) : -1l;

    rec[GRAIN_CR_GENERATION]           = in.generation;
    rec[GRAIN_CR_SUBMISSION_SEQ]       = sub_seq;
    rec[GRAIN_CR_CONSUMED_TOKENS]      = in.prev_consumed_tokens + long(in.step_consumed_tokens);
    rec[GRAIN_CR_GENERATED_TOKENS]     = new_generated;
    rec[GRAIN_CR_TOKEN_ID]             = first_tok;
    rec[GRAIN_CR_STATUS]               = status;
    rec[GRAIN_CR_ERROR_CODE]           = 0l;
    rec[GRAIN_CR_RESERVED0]            = 0l;
    rec[GRAIN_CR_EMITTED_COUNT]        = long(emit_n);
    rec[GRAIN_CR_OFFERED_DRAFTS]       = long(offered);
    rec[GRAIN_CR_ACCEPTED_DRAFTS]      = long(acc_drafts);
    rec[GRAIN_CR_COPY_OFFERED_MASK]    = 0l;
    rec[GRAIN_CR_CONTRACT_RESERVED]    = -1l;
    rec[GRAIN_CR_DRAFT_CACHE_CONSUMED] = -1l;
    rec[GRAIN_CR_RESERVED1]            = 0l;
    rec[GRAIN_CR_VERIFICATION_WIDTH]   = long(verify_w);

    for (uint t = 0u; t < emit_n && t < p.T; ++t) {
        rec[GRAIN_CR_HEADER_FIELDS + t] = long(ring_emitted_tokens[t]);
    }

    const int rslot = request_slots[0];
    if (rslot > 0) {
        const uint idx = uint(rslot - 1) % p.C;
        const ulong sb = ulong(idx) * 4ull;
        step_state[sb + 1ull] += ulong(emit_n);
        step_state[sb + 2ull] = ring_rng_counters[uint(rslot)];
    }
}

// ===========================================================================
// Shared Draft Transformer Kernels (DFlash2 5-layer & MTP/DSpark 3-layer)
// ===========================================================================

GRAIN_INLINE void ink2_head_rmsnorm_rope(
    device bfloat* head_ptr,
    device const float* norm_w,
    uint D,
    float eps,
    float rope_theta,
    int pos,
    uint tid,
    threadgroup float* tg_sq)
{
    float sq = 0.0f;
    for (uint d = tid; d < D; d += 64u) {
        const float v = float(head_ptr[d]);
        sq = fma(v, v, sq);
    }
    tg_sq[tid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 32u; st > 0u; st >>= 1u) {
        if (tid < st) tg_sq[tid] += tg_sq[tid + st];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv = rsqrt(tg_sq[0] / float(D) + eps);
    const uint half_d = D >> 1u;
    for (uint d = tid; d < half_d; d += 64u) {
        const float x0 = float(head_ptr[d]) * inv * norm_w[d];
        const float x1 = float(head_ptr[half_d + d]) * inv * norm_w[half_d + d];
        const float freq = pow(rope_theta, -2.0f * float(d) / float(D));
        const float angle = float(pos) * freq;
        const float c = cos(angle);
        const float s = sin(angle);
        head_ptr[d]          = bfloat(x0 * c - x1 * s);
        head_ptr[half_d + d] = bfloat(x1 * c + x0 * s);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Transpose spec_cand_taps[num_taps, M, H] -> flat[M, num_taps * H] for DFlash2 batch fc().
// Dispatch: grid = (div_ceil(num_taps * H, 256), M, 1), tg = (256, 1, 1)
[[kernel]] void ink2_df2_concat_taps_batch_bf16(
    device const bfloat* cand_taps   [[buffer(0)]], // [num_taps, M, H]
    device bfloat* flat_out          [[buffer(1)]], // [M, num_taps * H]
    constant Ink2DraftAttnParams& p  [[buffer(2)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    const uint idx = gid.x;
    const uint m = gid.y;
    const uint total_c = p.num_taps * p.H;
    if (m >= p.blk || idx >= total_c || p.H == 0u) return;
    const uint t = idx / p.H;
    const uint h = idx - t * p.H;
    flat_out[ulong(m) * ulong(total_c) + ulong(idx)] =
        cand_taps[(ulong(t) * ulong(p.blk) + ulong(m)) * ulong(p.H) + ulong(h)];
}

// Write committed context K/V rows (with per-head k_norm + NeoX RoPE) into persistent draft KV cache.
// Dispatch: grid = (Hkv, M, 1), tg = (64, 1, 1)
[[kernel]] void ink2_draft_kv_write_bf16(
    device const bfloat* K_in        [[buffer(0)]], // [M, Hkv * D]
    device const bfloat* V_in        [[buffer(1)]], // [M, Hkv * D]
    device const float* k_norm       [[buffer(2)]], // [D]
    device const int* positions      [[buffer(3)]], // [M]
    device const uint* accepted_cnt  [[buffer(4)]], // [1] (used when p.use_accepted_count != 0)
    device bfloat* K_cache           [[buffer(5)]], // [kv_cap, Hkv * D]
    device bfloat* V_cache           [[buffer(6)]], // [kv_cap, Hkv * D]
    constant Ink2DraftAttnParams& p  [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    const uint h = tgid.x;
    const uint m = tgid.y;
    if (h >= p.Hkv || m >= p.blk || p.kv_cap == 0u) return;
    if (p.use_accepted_count != 0u) {
        const uint acc = clamp(accepted_cnt[0], 1u, p.blk);
        if (m >= acc) return;
    }
    const int pos = positions[m];
    if (pos < 0) return;

    const ulong src_off = (ulong(m) * ulong(p.Hkv) + ulong(h)) * ulong(p.D);
    const uint slot = uint(pos) % p.kv_cap;
    const ulong dst_off = (ulong(slot) * ulong(p.Hkv) + ulong(h)) * ulong(p.D);

    threadgroup float tg_sq[64];
    float sq = 0.0f;
    for (uint d = tid; d < p.D; d += 64u) {
        const float v = float(K_in[src_off + d]);
        sq = fma(v, v, sq);
    }
    tg_sq[tid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 32u; st > 0u; st >>= 1u) {
        if (tid < st) tg_sq[tid] += tg_sq[tid + st];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv = rsqrt(tg_sq[0] / float(p.D) + p.eps);
    const uint half_d = p.D >> 1u;
    for (uint d = tid; d < half_d; d += 64u) {
        const float x0 = float(K_in[src_off + d]) * inv * k_norm[d];
        const float x1 = float(K_in[src_off + half_d + d]) * inv * k_norm[half_d + d];
        const float freq = pow(p.rope_theta, -2.0f * float(d) / float(p.D));
        const float angle = float(pos) * freq;
        const float c = cos(angle);
        const float s = sin(angle);
        K_cache[dst_off + d]          = bfloat(x0 * c - x1 * s);
        K_cache[dst_off + half_d + d] = bfloat(x1 * c + x0 * s);
    }
    for (uint d = tid; d < p.D; d += 64u) {
        V_cache[dst_off + d] = V_in[src_off + d];
    }
}

// Per-head QK RMSNorm + NeoX RoPE for draft block Q[blk, Hq, D] and K_blk[blk, Hkv, D].
// Dispatch: grid = (Hq, blk, 1), tg = (64, 1, 1)
[[kernel]] void ink2_draft_qk_norm_rope_blk_bf16(
    device bfloat* Q                 [[buffer(0)]],
    device bfloat* K_blk             [[buffer(1)]],
    device const float* q_norm       [[buffer(2)]],
    device const float* k_norm       [[buffer(3)]],
    device const int* base_positions [[buffer(4)]],
    constant Ink2DraftAttnParams& p  [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    const uint h = tgid.x;
    const uint m = tgid.y;
    if (h >= p.Hq || m >= p.blk) return;
    const int pos0 = max(0, base_positions[0]);
    threadgroup float tg_sq[64];

    const ulong q_off = (ulong(m) * ulong(p.Hq) + ulong(h)) * ulong(p.D);
    ink2_head_rmsnorm_rope(Q + q_off, q_norm, p.D, p.eps, p.rope_theta, pos0 + int(m), tid, tg_sq);

    if (h < p.Hkv) {
        const ulong kb_off = (ulong(m) * ulong(p.Hkv) + ulong(h)) * ulong(p.D);
        ink2_head_rmsnorm_rope(K_blk + kb_off, k_norm, p.D, p.eps, p.rope_theta, pos0 + int(m), tid, tg_sq);
    }
}

// Non-causal block GQA attention over full committed draft KV cache [first_ctx..pos0-1] + K_blk[0..blk-1].
// Matches Hyperflare dspark.py (local window=1024 / global) and SGLang DFlash2 (window=2048) 1:1!
// Dispatch: grid = (Hq, blk, 1), tg = (64, 1, 1)
[[kernel]] void ink2_draft_block_attn_cached_bf16(
    device const bfloat* Q           [[buffer(0)]],
    device const bfloat* K_cache     [[buffer(1)]], // [kv_cap, Hkv * D]
    device const bfloat* V_cache     [[buffer(2)]], // [kv_cap, Hkv * D]
    device const bfloat* K_blk       [[buffer(3)]], // [blk, Hkv * D]
    device const bfloat* V_blk       [[buffer(4)]], // [blk, Hkv * D]
    device const int* base_positions [[buffer(5)]], // [1]
    device bfloat* out               [[buffer(6)]], // [blk, Hq * D]
    constant Ink2DraftAttnParams& p  [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    const uint h = tgid.x;
    const uint m = tgid.y;
    if (h >= p.Hq || m >= p.blk) return;
    const uint gqa = p.Hq / p.Hkv;
    const uint kvh = h / gqa;
    const float sm_scale = rsqrt(float(p.D));
    const ulong q_base = (ulong(m) * ulong(p.Hq) + ulong(h)) * ulong(p.D);

    const uint end_ctx = uint(max(0, base_positions[0]));
    uint first_ctx = 0u;
    if (p.window > 0u && end_ctx > p.window) {
        first_ctx = end_ctx - p.window;
    }
    if (p.kv_cap > 0u && end_ctx > p.kv_cap) {
        first_ctx = max(first_ctx, end_ctx - p.kv_cap);
    }
    const uint ctx_cnt = (p.kv_cap > 0u && end_ctx > first_ctx) ? (end_ctx - first_ctx) : 0u;
    const uint total_k = ctx_cnt + p.blk;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc_d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    threadgroup float tg_dot[64];

    for (uint ki = 0u; ki < total_k; ++ki) {
        device const bfloat* k_ptr;
        device const bfloat* v_ptr;
        if (ki < ctx_cnt) {
            const uint slot = (first_ctx + ki) % p.kv_cap;
            const ulong c_off = (ulong(slot) * ulong(p.Hkv) + ulong(kvh)) * ulong(p.D);
            k_ptr = K_cache + c_off;
            v_ptr = V_cache + c_off;
        } else {
            const ulong b_off = (ulong(ki - ctx_cnt) * ulong(p.Hkv) + ulong(kvh)) * ulong(p.D);
            k_ptr = K_blk + b_off;
            v_ptr = V_blk + b_off;
        }

        float p_dot = 0.0f;
        for (uint d = tid; d < p.D; d += 64u) {
            p_dot = fma(float(Q[q_base + d]), float(k_ptr[d]), p_dot);
        }
        tg_dot[tid] = p_dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = 32u; st > 0u; st >>= 1u) {
            if (tid < st) tg_dot[tid] += tg_dot[tid + st];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float score = tg_dot[0] * sm_scale;
        const float new_max = max(m_max, score);
        const float rescale = (l_sum > 0.0f) ? exp(m_max - new_max) : 0.0f;
        const float w_k = exp(score - new_max);
        l_sum = l_sum * rescale + w_k;
        m_max = new_max;
        for (uint i = 0u; i < 4u; ++i) {
            const uint d = tid + i * 64u;
            if (d < p.D) {
                acc_d[i] = acc_d[i] * rescale + w_k * float(v_ptr[d]);
            }
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint i = 0u; i < 4u; ++i) {
        const uint d = tid + i * 64u;
        if (d < p.D) {
            out[q_base + d] = bfloat(acc_d[i] * inv_l);
        }
    }
}

// Per-head QK RMSNorm + NeoX RoPE for draft Q[blk, Hq, D], K_blk[blk, Hkv, D], K_ctx[1, Hkv, D].
// Dispatch: grid = (Hq, blk, 1), tg = (64, 1, 1)
[[kernel]] void ink2_draft_qk_norm_rope_bf16(
    device bfloat* Q                 [[buffer(0)]],
    device bfloat* K_blk             [[buffer(1)]],
    device bfloat* K_ctx             [[buffer(2)]],
    device const float* q_norm       [[buffer(3)]],
    device const float* k_norm       [[buffer(4)]],
    device const float* k_ctx_norm   [[buffer(5)]],
    device const int* base_positions [[buffer(6)]],
    constant Ink2DraftAttnParams& p  [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    const uint h = tgid.x;
    const uint m = tgid.y;
    if (h >= p.Hq || m >= p.blk) return;
    const int pos0 = max(0, base_positions[0]);
    threadgroup float tg_sq[64];

    const ulong q_off = (ulong(m) * ulong(p.Hq) + ulong(h)) * ulong(p.D);
    ink2_head_rmsnorm_rope(Q + q_off, q_norm, p.D, p.eps, p.rope_theta, pos0 + int(m), tid, tg_sq);

    if (h < p.Hkv) {
        const ulong kb_off = (ulong(m) * ulong(p.Hkv) + ulong(h)) * ulong(p.D);
        ink2_head_rmsnorm_rope(K_blk + kb_off, k_norm, p.D, p.eps, p.rope_theta, pos0 + int(m), tid, tg_sq);
        if (m == 0u) {
            const ulong kc_off = ulong(h) * ulong(p.D);
            ink2_head_rmsnorm_rope(K_ctx + kc_off, k_ctx_norm, p.D, p.eps, p.rope_theta, max(0, pos0 - 1), tid, tg_sq);
        }
    }
}

// Non-causal block GQA attention over [K_ctx (ctx_len), K_blk (blk)] -> out[blk, Hq * D].
// Dispatch: grid = (Hq, blk, 1), tg = (64, 1, 1)
[[kernel]] void ink2_draft_block_attn_bf16(
    device const bfloat* Q           [[buffer(0)]],
    device const bfloat* K_ctx       [[buffer(1)]],
    device const bfloat* V_ctx       [[buffer(2)]],
    device const bfloat* K_blk       [[buffer(3)]],
    device const bfloat* V_blk       [[buffer(4)]],
    device bfloat* out               [[buffer(5)]],
    constant Ink2DraftAttnParams& p  [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    const uint h = tgid.x;
    const uint m = tgid.y;
    if (h >= p.Hq || m >= p.blk) return;
    const uint gqa = p.Hq / p.Hkv;
    const uint kvh = h / gqa;
    const float sm_scale = rsqrt(float(p.D));
    const ulong q_base = (ulong(m) * ulong(p.Hq) + ulong(h)) * ulong(p.D);
    const uint total_k = p.ctx_len + p.blk;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc_d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    threadgroup float tg_dot[64];

    for (uint ki = 0u; ki < total_k; ++ki) {
        device const bfloat* k_ptr = (ki < p.ctx_len)
            ? (K_ctx + (ulong(ki) * ulong(p.Hkv) + ulong(kvh)) * ulong(p.D))
            : (K_blk + (ulong(ki - p.ctx_len) * ulong(p.Hkv) + ulong(kvh)) * ulong(p.D));
        device const bfloat* v_ptr = (ki < p.ctx_len)
            ? (V_ctx + (ulong(ki) * ulong(p.Hkv) + ulong(kvh)) * ulong(p.D))
            : (V_blk + (ulong(ki - p.ctx_len) * ulong(p.Hkv) + ulong(kvh)) * ulong(p.D));

        float p_dot = 0.0f;
        for (uint d = tid; d < p.D; d += 64u) {
            p_dot = fma(float(Q[q_base + d]), float(k_ptr[d]), p_dot);
        }
        tg_dot[tid] = p_dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = 32u; st > 0u; st >>= 1u) {
            if (tid < st) tg_dot[tid] += tg_dot[tid + st];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float score = tg_dot[0] * sm_scale;
        const float new_max = max(m_max, score);
        const float rescale = (l_sum > 0.0f) ? exp(m_max - new_max) : 0.0f;
        const float w_k = exp(score - new_max);
        l_sum = l_sum * rescale + w_k;
        m_max = new_max;
        for (uint i = 0u; i < 4u; ++i) {
            const uint d = tid + i * 64u;
            if (d < p.D) {
                acc_d[i] = acc_d[i] * rescale + w_k * float(v_ptr[d]);
            }
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint i = 0u; i < 4u; ++i) {
        const uint d = tid + i * 64u;
        if (d < p.D) {
            out[q_base + d] = bfloat(acc_d[i] * inv_l);
        }
    }
}

// SwiGLU FP32 gate/up -> BF16 out for draft MLP layers.
// Dispatch: grid = (div_ceil(I, 256), M, 1), tg = (256, 1, 1)
[[kernel]] void ink2_swiglu_f32_to_bf16(
    device const float* gate         [[buffer(0)]],
    device const float* up           [[buffer(1)]],
    device bfloat* out               [[buffer(2)]],
    constant Ink2GemmParams& p       [[buffer(3)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    const uint i = gid.x;
    const uint m = gid.y;
    if (m >= p.M || i >= p.K) return;
    const ulong off = grain_offset_2d(m, p.K, i);
    const float g = gate[off];
    const float u = up[off];
    const float silu_g = g / (1.0f + exp(-g));
    out[off] = bfloat(silu_g * u);
}

// Block-local DFlash2 grouped dynamic convolution (side 0 = pre, side 1 = post).
// Dispatch: grid = (div_ceil(H, 256), blk, 1), tg = (256, 1, 1)
[[kernel]] void ink2_df2_grouped_conv_bf16(
    device const bfloat* x           [[buffer(0)]], // [blk, H]
    device const bfloat* base_kernel [[buffer(1)]], // [2, conv_k, H]
    device const bfloat* coeffs      [[buffer(2)]], // [blk, 2, conv_k, H / conv_g]
    device bfloat* out               [[buffer(3)]], // [blk, H]
    constant Ink2DraftAttnParams& p  [[buffer(4)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    const uint h = gid.x;
    const uint r = gid.y;
    if (h >= p.H || r >= p.blk) return;
    const uint groups = p.H / p.conv_g;
    const uint g = h / p.conv_g;
    const uint proj_stride = 2u * p.conv_k * groups;
    float acc = 0.0f;
    for (uint tap = 0u; tap < p.conv_k; ++tap) {
        if (r >= tap) {
            const ulong b_off = (ulong(p.side) * ulong(p.conv_k) + ulong(tap)) * ulong(p.H) + ulong(h);
            const ulong c_off = ulong(r) * ulong(proj_stride)
                              + (ulong(p.side) * ulong(p.conv_k) + ulong(tap)) * ulong(groups)
                              + ulong(g);
            const float coeff = float(base_kernel[b_off]) + float(coeffs[c_off]);
            acc = fma(coeff, float(x[grain_offset_2d(r - tap, p.H, h)]), acc);
        }
    }
    out[grain_offset_2d(r, p.H, h)] = bfloat(acc);
}

// DFlash2 sequential shortlist selector with predecessor/successor codebooks & isfinite-guarded
// after_correction softcap (30.0) over [0, valid_V). Writes K=7 draft tokens into ring buffers
// and [token_ids[1..7], positions[1..7]] clamped to active_draft_k!
// Dispatch: grid = (1, 1, 1), tg = (256, 1, 1)
[[kernel]] void ink2_dflash2_select_drafts_f32(
    device const float* draft_logits          [[buffer(0)]],  // [K, V]
    device const float* sel_feats             [[buffer(1)]],  // [K, selector_rank]
    device const bfloat* pred_cb              [[buffer(2)]],  // [V, selector_rank]
    device const bfloat* succ_cb              [[buffer(3)]],  // [V, selector_rank]
    device const uint* ring_draft_counts      [[buffer(4)]],  // [1]
    device const int* ring_base_positions     [[buffer(5)]],  // [1]
    device const GrainRingVerifyParams* rv_p  [[buffer(6)]],  // [1]
    device int* token_ids                     [[buffer(7)]],  // [8]
    device int* positions                     [[buffer(8)]],  // [8]
    device int* ring_draft_tokens             [[buffer(9)]],  // [K]
    device float* ring_draft_probs            [[buffer(10)]], // [K]
    constant Ink2Df2SelectParams& p           [[buffer(11)]],
    uint tid                                  [[thread_index_in_threadgroup]],
    uint simd_id                              [[simdgroup_index_in_threadgroup]],
    uint lane                                 [[thread_index_in_simdgroup]])
{
    threadgroup float tg_sg_val[8];
    threadgroup uint  tg_sg_id[8];
    threadgroup uint  tg_cand_id[32];
    threadgroup float tg_cand_unary[32];
    threadgroup float tg_cand_score[32];
    threadgroup float tg_coded[512];
    threadgroup int   tg_prev_tok;

    const uint valid_V = min(p.valid_V, p.V);
    const uint K_sel = min(p.selector_top_k, min(valid_V, 32u));
    const uint R = min(p.selector_rank, 512u);
    const uint active_k = min(ring_draft_counts[0], p.K);
    const int pos_0 = ring_base_positions[0];
    const float temp = rv_p[0].temperature;

    if (tid == 0u) {
        tg_prev_tok = token_ids[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 0u; s < p.K; ++s) {
        const ulong l_base = ulong(s) * ulong(p.V);
        for (uint k = 0u; k < K_sel; ++k) {
            float best_v = -INFINITY;
            uint best_id = 0xFFFFFFFFu;
            for (uint v = tid; v < valid_V; v += 256u) {
                bool already = false;
                for (uint j = 0u; j < k; ++j) {
                    if (v == tg_cand_id[j]) {
                        already = true;
                        break;
                    }
                }
                if (already) continue;
                const float x = draft_logits[l_base + ulong(v)];
                if (!isnan(x) && (best_id == 0xFFFFFFFFu || x > best_v || (x == best_v && v < best_id))) {
                    best_v = x;
                    best_id = v;
                }
            }
            const float sg_max = simd_max(best_v);
            const uint cand_id = (best_id != 0xFFFFFFFFu && best_v == sg_max) ? best_id : 0xFFFFFFFFu;
            const uint sg_min_id = simd_min(cand_id);
            if (lane == 0u) {
                tg_sg_val[simd_id] = (sg_min_id != 0xFFFFFFFFu) ? sg_max : -INFINITY;
                tg_sg_id[simd_id] = sg_min_id;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float wv = -INFINITY;
                uint wid = 0xFFFFFFFFu;
                for (uint sg = 0u; sg < 8u; ++sg) {
                    const uint sid = tg_sg_id[sg];
                    const float sv = tg_sg_val[sg];
                    if (sid != 0xFFFFFFFFu && (wid == 0xFFFFFFFFu || sv > wv || (sv == wv && sid < wid))) {
                        wv = sv;
                        wid = sid;
                    }
                }
                tg_cand_id[k] = (wid != 0xFFFFFFFFu) ? wid : 0u;
                tg_cand_unary[k] = wv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint prev_u = (tg_prev_tok >= 0 && uint(tg_prev_tok) < p.V) ? uint(tg_prev_tok) : 0u;
        const ulong pred_base = ulong(prev_u) * ulong(p.selector_rank);
        const ulong feat_base = ulong(s) * ulong(p.selector_rank);
        for (uint r = tid; r < R; r += 256u) {
            tg_coded[r] = float(pred_cb[pred_base + r]) * sel_feats[feat_base + r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint c = tid; c < K_sel; c += 256u) {
            const uint cid = tg_cand_id[c];
            const float u = tg_cand_unary[c];
            float score = -INFINITY;
            if (cid < valid_V) {
                const ulong succ_base = ulong(cid) * ulong(p.selector_rank);
                float corr = 0.0f;
                for (uint r = 0u; r < R; ++r) {
                    corr = fma(float(succ_cb[succ_base + r]), tg_coded[r], corr);
                }
                if (p.softcap_after_corr != 0u) {
                    const float s0 = isfinite(u) ? (u + corr) : u;
                    if (isfinite(s0) && p.softcap > 0.0f) {
                        score = p.softcap * ink2_safe_tanh_f32(s0 / p.softcap);
                    } else {
                        score = s0;
                    }
                } else {
                    float s0 = u;
                    if (isfinite(s0) && p.softcap > 0.0f) {
                        s0 = p.softcap * ink2_safe_tanh_f32(s0 / p.softcap);
                    }
                    score = isfinite(s0) ? (s0 + corr) : s0;
                }
            }
            tg_cand_score[c] = score;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float best_s = -INFINITY;
            uint best_tok = 0u;
            for (uint c = 0u; c < K_sel; ++c) {
                const float sc = tg_cand_score[c];
                const uint cid = tg_cand_id[c];
                if (!isnan(sc) && (c == 0u || sc > best_s || (sc == best_s && cid < best_tok))) {
                    best_s = sc;
                    best_tok = cid;
                }
            }
            float q_prob = 1.0f;
            if (temp > 0.0f && isfinite(best_s)) {
                const float inv_t = 1.0f / temp;
                float z_sum = 0.0f;
                for (uint c = 0u; c < K_sel; ++c) {
                    const float sc = tg_cand_score[c];
                    if (isfinite(sc)) {
                        z_sum += exp((sc - best_s) * inv_t);
                    }
                }
                q_prob = (z_sum > 0.0f) ? (1.0f / z_sum) : 1.0f;
            }
            tg_prev_tok = int(best_tok);
            ring_draft_tokens[s] = int(best_tok);
            ring_draft_probs[s] = q_prob;
            if (s < active_k) {
                token_ids[s + 1u] = int(best_tok);
                positions[s + 1u] = (pos_0 >= 0) ? (pos_0 + int(s) + 1) : -1;
            } else {
                token_ids[s + 1u] = 0;
                positions[s + 1u] = -1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// MTP / DSpark block init: slot 0 = embed_norm(embed[tok_0]), slots 1..blk-1 = mask_embed.
// Dispatch: grid = (blk, 1, 1), tg = (256, 1, 1)
[[kernel]] void ink2_mtp_init_block_bf16(
    device const bfloat* embed_table  [[buffer(0)]],
    device const float* embed_norm    [[buffer(1)]],
    device const bfloat* mask_embed   [[buffer(2)]],
    device const int* token_ids       [[buffer(3)]],
    device bfloat* out                [[buffer(4)]],
    constant Ink2MtpMixParams& p      [[buffer(5)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    if (tgid >= p.blk || p.H == 0u) return;
    const ulong out_base = ulong(tgid) * ulong(p.H);
    if (tgid > 0u) {
        for (uint h = tid; h < p.H; h += 256u) {
            out[out_base + h] = mask_embed[h];
        }
        return;
    }
    const int tok = token_ids[0];
    if (tok < 0 || uint(tok) >= p.vocab_size) {
        for (uint h = tid; h < p.H; h += 256u) out[out_base + h] = bfloat(0.0f);
        return;
    }
    const ulong emb_base = ulong(uint(tok)) * ulong(p.H);
    threadgroup float tg_sq[8];
    float sq = 0.0f;
    for (uint h = tid; h < p.H; h += 256u) {
        const float v = float(embed_table[emb_base + h]);
        sq = fma(v, v, sq);
    }
    const float sg = simd_sum(sq);
    if (lane == 0u) tg_sq[simd_id] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        const float tot = simd_sum((lane < 8u) ? tg_sq[lane] : 0.0f);
        if (lane == 0u) tg_sq[0] = rsqrt(tot / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = tg_sq[0];
    for (uint h = tid; h < p.H; h += 256u) {
        out[out_base + h] = bfloat(float(embed_table[emb_base + h]) * inv * embed_norm[h]);
    }
}

// MTP / DSpark context feature mixer: rmsnorm(sum_t alpha[row, t] * ctx_taps[t, m], dflare_norm).
// Handles both single-row (blk=1, ctx_taps[num_taps, H]) and batched (blk=M, ctx_taps[num_taps, M, H]).
// Dispatch: grid = (blk, 1, 1), tg = (256, 1, 1)
[[kernel]] void ink2_mtp_mix_taps_bf16(
    device const bfloat* ctx_taps     [[buffer(0)]], // [num_taps, blk, H]
    device const float* fuse_alpha    [[buffer(1)]], // [num_rows, num_taps] (softmax-normalized!)
    device const float* dflare_norm   [[buffer(2)]], // [H]
    device bfloat* out                [[buffer(3)]], // [blk, H]
    constant Ink2MtpMixParams& p      [[buffer(4)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    const uint m = tgid;
    if (m >= p.blk || p.H == 0u || p.num_taps == 0u) return;
    threadgroup float tg_sq[8];
    const ulong f_base = ulong(p.fuse_row) * ulong(p.num_taps);
    const ulong out_base = ulong(m) * ulong(p.H);
    float sq = 0.0f;
    for (uint h = tid; h < p.H; h += 256u) {
        float acc = 0.0f;
        for (uint t = 0u; t < p.num_taps; ++t) {
            const ulong tap_off = (ulong(t) * ulong(p.blk) + ulong(m)) * ulong(p.H) + ulong(h);
            acc = fma(fuse_alpha[f_base + t], float(ctx_taps[tap_off]), acc);
        }
        out[out_base + h] = bfloat(acc);
        sq = fma(acc, acc, sq);
    }
    const float sg = simd_sum(sq);
    if (lane == 0u) tg_sq[simd_id] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        const float tot = simd_sum((lane < 8u) ? tg_sq[lane] : 0.0f);
        if (lane == 0u) tg_sq[0] = rsqrt(tot / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = tg_sq[0];
    for (uint h = tid; h < p.H; h += 256u) {
        out[out_base + h] = bfloat(float(out[out_base + h]) * inv * dflare_norm[h]);
    }
}

// MTP Markov head step helper 1: pack EXACT Hyperflare column order
// [rnn_state (R), markov_w1[prev_tok] (R), draft_h[s+1] (H), rnn_ctx (H)].
// Matches dspark_weights.py:168-183 & recurrent_proposal.py:56-59 1:1!
// Dispatch: grid = (div_ceil(2*R + 2*H, 256), 1, 1), tg = (256, 1, 1)
[[kernel]] void ink2_mtp_markov_pack_inp_bf16(
    device const bfloat* draft_h          [[buffer(0)]], // [blk, H]
    device const bfloat* rnn_ctx          [[buffer(1)]], // [H]
    device const bfloat* markov_w1        [[buffer(2)]], // [V, R]
    device const int* token_ids           [[buffer(3)]], // [8]
    device const int* ring_draft_tokens   [[buffer(4)]], // [K]
    device float* rnn_state               [[buffer(5)]], // [R]
    device bfloat* inp_out                [[buffer(6)]], // [2*R + 2*H]
    constant Ink2MtpMarkovParams& p       [[buffer(7)]],
    uint idx                              [[thread_position_in_grid]])
{
    const uint H = p.H;
    const uint R = p.R;
    const uint total = 2u * R + 2u * H;
    if (idx >= total) return;
    if (idx < R) {
        if (p.step_s == 0u) {
            rnn_state[idx] = 0.0f;
            inp_out[idx] = bfloat(0.0f);
        } else {
            inp_out[idx] = bfloat(rnn_state[idx]);
        }
    } else if (idx < 2u * R) {
        const uint r = idx - R;
        const int prev = (p.step_s == 0u) ? token_ids[0] : ring_draft_tokens[p.step_s - 1u];
        inp_out[idx] = (prev >= 0 && uint(prev) < p.V)
            ? markov_w1[ulong(uint(prev)) * ulong(R) + ulong(r)]
            : bfloat(0.0f);
    } else if (idx < 2u * R + H) {
        const uint h = idx - 2u * R;
        inp_out[idx] = draft_h[ulong(p.step_s + 1u) * ulong(H) + ulong(h)];
    } else {
        const uint h = idx - (2u * R + H);
        inp_out[idx] = rnn_ctx[h];
    }
}

// MTP Markov head step helper 2: gate update + latent tanh -> BF16.
// Dispatch: grid = (div_ceil(R, 256), 1, 1), tg = (256, 1, 1)
[[kernel]] void ink2_mtp_markov_gate_bf16(
    device const float* rnn_raw           [[buffer(0)]], // [3*R]
    device const float* rnn_proj_b        [[buffer(1)]], // [3*R]
    device float* rnn_state               [[buffer(2)]], // [R]
    device bfloat* latent_out             [[buffer(3)]], // [R]
    constant Ink2MtpMarkovParams& p       [[buffer(4)]],
    uint r                                [[thread_position_in_grid]])
{
    const uint R = p.R;
    if (r >= R) return;
    const float g_in = rnn_raw[r] + rnn_proj_b[r];
    const float c_in = rnn_raw[R + r] + rnn_proj_b[R + r];
    const float o_in = rnn_raw[2u * R + r] + rnn_proj_b[2u * R + r];
    const float gate = 1.0f / (1.0f + exp(-g_in));
    const float cand = ink2_safe_tanh_f32(c_in);
    const float lat  = ink2_safe_tanh_f32(o_in);
    rnn_state[r] = gate * rnn_state[r] + (1.0f - gate) * cand;
    latent_out[r] = bfloat(lat);
}

// Add FP32 bias and cast FP32 -> BF16 (used for hidden_out_bias).
// Dispatch: grid = (div_ceil(H, 256), 1, 1), tg = (256, 1, 1)
[[kernel]] void ink2_add_bias_f32_to_bf16(
    device const float* x                 [[buffer(0)]],
    device const float* bias              [[buffer(1)]],
    device bfloat* out                    [[buffer(2)]],
    constant Ink2MtpMarkovParams& p       [[buffer(3)]],
    uint h                                [[thread_position_in_grid]])
{
    if (h >= p.H) return;
    out[h] = bfloat(x[h] + bias[h]);
}

// MTP Markov head step helper 3: combine base_logits[s] + corr_logits + folded_bias, apply softcap & valid_V,
// write final capped logits back into base_logits[s] (for zero-copy parity inspection),
// exact argmax (+ softmax draft prob for rejection sampling), and write draft token[s] + target slot[s+1].
// Dispatch: grid = (1, 1, 1), tg = (256, 1, 1)
[[kernel]] void ink2_mtp_combine_argmax_f32(
    device float* base_logits                 [[buffer(0)]], // [K, V] (in: base, out: softcapped)
    device const float* corr_logits           [[buffer(1)]], // [V]
    device const float* folded_bias           [[buffer(2)]], // [V]
    device const uint* ring_draft_counts      [[buffer(3)]], // [1]
    device const int* ring_base_positions     [[buffer(4)]], // [1]
    device const GrainRingVerifyParams* rv_p  [[buffer(5)]], // [1]
    device int* token_ids                     [[buffer(6)]], // [8]
    device int* positions                     [[buffer(7)]], // [8]
    device int* ring_draft_tokens             [[buffer(8)]], // [K]
    device float* ring_draft_probs            [[buffer(9)]], // [K]
    constant Ink2MtpMarkovParams& p           [[buffer(10)]],
    uint tid                                  [[thread_index_in_threadgroup]],
    uint simd_id                              [[simdgroup_index_in_threadgroup]],
    uint lane                                 [[thread_index_in_simdgroup]])
{
    threadgroup float tg_sg_val[8];
    threadgroup uint  tg_sg_id[8];
    threadgroup float tg_z_sum[8];

    const uint valid_V = min(p.valid_V, p.V);
    const ulong b_base = ulong(p.step_s) * ulong(p.V);

    float best_v = -INFINITY;
    uint best_id = 0xFFFFFFFFu;
    for (uint v = tid; v < p.V; v += 256u) {
        if (v >= valid_V) {
            base_logits[b_base + ulong(v)] = -INFINITY;
            continue;
        }
        const float raw = base_logits[b_base + ulong(v)] + corr_logits[v] + folded_bias[v];
        float sc = raw;
        if (isfinite(raw) && p.softcap > 0.0f) {
            sc = p.softcap * ink2_safe_tanh_f32(raw / p.softcap);
        }
        base_logits[b_base + ulong(v)] = sc;
        if (!isnan(sc) && (best_id == 0xFFFFFFFFu || sc > best_v || (sc == best_v && v < best_id))) {
            best_v = sc;
            best_id = v;
        }
    }
    const float sg_max = simd_max(best_v);
    const uint cand_id = (best_id != 0xFFFFFFFFu && best_v == sg_max) ? best_id : 0xFFFFFFFFu;
    const uint sg_min_id = simd_min(cand_id);
    if (lane == 0u) {
        tg_sg_val[simd_id] = (sg_min_id != 0xFFFFFFFFu) ? sg_max : -INFINITY;
        tg_sg_id[simd_id] = sg_min_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float wv = -INFINITY;
        uint wid = 0u;
        bool has_w = false;
        for (uint sg = 0u; sg < 8u; ++sg) {
            const uint sid = tg_sg_id[sg];
            const float sv = tg_sg_val[sg];
            if (sid != 0xFFFFFFFFu && (!has_w || sv > wv || (sv == wv && sid < wid))) {
                wv = sv;
                wid = sid;
                has_w = true;
            }
        }
        tg_sg_val[0] = wv;
        tg_sg_id[0] = wid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float max_s = tg_sg_val[0];
    const uint best_tok = tg_sg_id[0];
    const float temp = rv_p[0].temperature;

    float q_prob = 1.0f;
    if (temp > 0.0f && isfinite(max_s)) {
        const float inv_t = 1.0f / temp;
        float local_z = 0.0f;
        for (uint v = tid; v < valid_V; v += 256u) {
            const float sc = base_logits[b_base + ulong(v)];
            if (isfinite(sc)) {
                local_z += exp((sc - max_s) * inv_t);
            }
        }
        const float sgz = simd_sum(local_z);
        if (lane == 0u) tg_z_sum[simd_id] = sgz;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot_z = 0.0f;
            for (uint sg = 0u; sg < 8u; ++sg) tot_z += tg_z_sum[sg];
            q_prob = (tot_z > 0.0f) ? (1.0f / tot_z) : 1.0f;
        }
    }

    if (tid == 0u) {
        const uint active_k = ring_draft_counts[0];
        const int pos_0 = ring_base_positions[0];
        ring_draft_tokens[p.step_s] = int(best_tok);
        ring_draft_probs[p.step_s] = q_prob;
        if (p.step_s < active_k) {
            token_ids[p.step_s + 1u] = int(best_tok);
            positions[p.step_s + 1u] = (pos_0 >= 0) ? (pos_0 + int(p.step_s) + 1) : -1;
        } else {
            token_ids[p.step_s + 1u] = 0;
            positions[p.step_s + 1u] = -1;
        }
    }
}
"""


def _pack_ink2_gemm_params(m: int, n: int, k: int, a_s: int, b_s: int, c_s: int) -> bytes:
    return struct.pack("<8I", int(m), int(n), int(k), int(a_s), int(b_s), int(c_s), 0, 0)


def _pack_ink2_attn_res_params(
    m: int, h: int, num_sources: int, has_addend: int, has_norm: int, eps: float
) -> bytes:
    return struct.pack("<5If2I", int(m), int(h), int(num_sources), int(has_addend), int(has_norm), float(eps), 0, 0)


def _pack_ink2_cross_pass_params(
    m: int, h: int, num_streams: int, stream_idx: int, rank: int, eps: float
) -> bytes:
    return struct.pack("<5If2I", int(m), int(h), int(num_streams), int(stream_idx), int(rank), float(eps), 0, 0)


def _pack_ink2_sconv_params(
    m: int, c: int, w: int, is_dynamic: int, kv_heads: int, state_row_bytes: int, hist_off: int, num_state_rows: int
) -> bytes:
    return struct.pack(
        "<8I", int(m), int(c), int(w), int(is_dynamic), int(kv_heads), int(state_row_bytes), int(hist_off), int(num_state_rows)
    )


def _pack_ink2_clip_attn_params(
    m: int, cfg: Inkling2MiniConfig, *, is_local: bool, kv_cap: int
) -> bytes:
    return struct.pack(
        "<8I4f4I",
        int(m),
        int(cfg.num_attention_heads),
        int(cfg.num_key_value_heads),
        int(cfg.head_dim),
        int(cfg.d_rel),
        int(cfg.rel_extent),
        int(cfg.sliding_window_size),
        1 if is_local else 0,
        float(cfg.qk_l2_clip_threshold),
        float(cfg.rel_l2_clip_threshold),
        float(cfg.rms_norm_eps),
        float(cfg.log_scaling_alpha),
        int(cfg.log_scaling_n_floor),
        int(kv_cap),
        0,
        0,
    )


def _pack_ink2_situ_params(
    m: int,
    cfg: Inkling2MiniConfig,
    *,
    k_padded: int = 0,
    scale_stride: int = 0,
    global_scale_w13: float = 1.0,
    global_scale_w2: float = 1.0,
) -> bytes:
    return struct.pack(
        "<5I3f2I2f",
        int(m),
        int(cfg.hidden_size),
        int(cfg.intermediate_size),
        int(cfg.n_routed_experts),
        int(cfg.num_experts_per_tok),
        float(cfg.mlp_gate_softcap),
        float(cfg.mlp_up_softcap),
        float(cfg.route_scale),
        int(k_padded),
        int(scale_stride),
        float(global_scale_w13),
        float(global_scale_w2),
    )


def _pack_ink2_softcap_params(m: int, v: int, valid_v: int, softcap: float) -> bytes:
    return struct.pack("<3If", int(m), int(v), int(valid_v), float(softcap))


def _pack_ink2_forge_step_params(
    *,
    b: int,
    c: int,
    t: int,
    vocab_size: int,
    valid_vocab_size: int,
    page_tokens: int,
    max_pages_per_seq: int,
    token_cap: int,
    max_generated: int,
    eos_token_id: int,
    draft_tokens: int,
    ring_entries: int,
    temperature: float,
    top_p: float,
    top_k: int,
) -> bytes:
    return struct.pack(
        "<9Ii2I2f2I",
        int(b),
        int(c),
        int(t),
        int(vocab_size),
        int(valid_vocab_size),
        int(page_tokens),
        int(max_pages_per_seq),
        int(token_cap),
        int(max_generated),
        int(eos_token_id),
        int(draft_tokens),
        int(ring_entries),
        float(temperature),
        float(top_p),
        int(top_k),
        0,
    )


def _pack_ink2_spec_tap_params(
    m: int,
    h: int,
    num_taps: int,
    tap_idx: int,
    num_state_rows: int,
    use_save_row: int,
    max_draft_k: int,
) -> bytes:
    return struct.pack(
        "<8I",
        int(m),
        int(h),
        int(num_taps),
        int(tap_idx),
        int(num_state_rows),
        int(use_save_row),
        int(max_draft_k),
        0,
    )


def _pack_ink2_sconv_spec_params(
    m: int,
    c: int,
    w: int,
    is_dynamic: int,
    kv_heads: int,
    state_row_bytes: int,
    hist_off: int,
    num_state_rows: int,
    log_elem_off: int,
) -> bytes:
    return struct.pack(
        "<12I",
        int(m),
        int(c),
        int(w),
        int(is_dynamic),
        int(kv_heads),
        int(state_row_bytes),
        int(hist_off),
        int(num_state_rows),
        int(log_elem_off),
        0,
        0,
        0,
    )


def _pack_ink2_sconv_commit_params(
    num_logical_layers: int,
    kv_dim: int,
    h: int,
    hist_len: int,
    state_row_bytes: int,
    kv_region_off: int,
    st_region_off: int,
    num_state_rows: int,
) -> bytes:
    return struct.pack(
        "<8I",
        int(num_logical_layers),
        int(kv_dim),
        int(h),
        int(hist_len),
        int(state_row_bytes),
        int(kv_region_off),
        int(st_region_off),
        int(num_state_rows),
    )


def _pack_ink2_spec_prep_params(
    *,
    b: int,
    c: int,
    t: int,
    vocab_size: int,
    valid_vocab_size: int,
    page_tokens: int,
    max_pages_per_seq: int,
    token_cap: int,
    max_generated: int,
    eos_token_id: int,
    draft_tokens: int,
    ring_entries: int,
    temperature: float,
    top_p: float,
    top_k: int,
    h: int,
    num_taps: int,
    num_state_rows: int,
) -> bytes:
    return struct.pack(
        "<9Ii2I2f6I",
        int(b),
        int(c),
        int(t),
        int(vocab_size),
        int(valid_vocab_size),
        int(page_tokens),
        int(max_pages_per_seq),
        int(token_cap),
        int(max_generated),
        int(eos_token_id),
        int(draft_tokens),
        int(ring_entries),
        float(temperature),
        float(top_p),
        int(top_k),
        int(h),
        int(num_taps),
        int(num_state_rows),
        0,
        0,
    )


def _pack_ink2_draft_attn_params(
    *,
    blk: int,
    ctx_len: int,
    hq: int,
    hkv: int,
    d: int,
    eps: float,
    rope_theta: float,
    h: int,
    conv_k: int = 2,
    conv_g: int = 16,
    side: int = 0,
    kv_cap: int = 0,
    window: int = 0,
    use_accepted_count: int = 0,
    num_taps: int = 4,
) -> bytes:
    return struct.pack(
        "<5I2f9I",
        int(blk),
        int(ctx_len),
        int(hq),
        int(hkv),
        int(d),
        float(eps),
        float(rope_theta),
        int(h),
        int(conv_k),
        int(conv_g),
        int(side),
        int(kv_cap),
        int(window),
        int(use_accepted_count),
        int(num_taps),
        0,
    )


def _pack_ink2_df2_select_params(
    *,
    k: int,
    v: int,
    valid_v: int,
    selector_rank: int,
    selector_top_k: int,
    softcap: float,
    softcap_after_corr: int,
) -> bytes:
    return struct.pack(
        "<5If2I",
        int(k),
        int(v),
        int(valid_v),
        int(selector_rank),
        int(selector_top_k),
        float(softcap),
        int(softcap_after_corr),
        0,
    )


def _pack_ink2_mtp_mix_params(
    *,
    h: int,
    num_taps: int,
    fuse_row: int,
    blk: int,
    eps: float,
    vocab_size: int,
) -> bytes:
    return struct.pack(
        "<4If3I",
        int(h),
        int(num_taps),
        int(fuse_row),
        int(blk),
        float(eps),
        int(vocab_size),
        0,
        0,
    )


def _pack_ink2_mtp_markov_params(
    *,
    step_s: int,
    h: int,
    r: int,
    v: int,
    valid_v: int,
    softcap: float,
) -> bytes:
    return struct.pack(
        "<5If2I",
        int(step_s),
        int(h),
        int(r),
        int(v),
        int(valid_v),
        float(softcap),
        0,
        0,
    )


def _pack_nvfp4_experts_3d(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack 3D ``[E, N, K]`` FP64/FP32 weights into lossless block-16 NVFP4 + per-expert outer scales."""
    w = np.asarray(arr, dtype=np.float64)
    e_cnt, n_out, k_in = w.shape
    k_pad = align_up(k_in, 256)
    s_stride = k_pad // 16
    packed = np.zeros((e_cnt, n_out, k_pad // 2), dtype=np.uint8)
    scales = np.zeros((e_cnt, n_out, s_stride), dtype=np.uint8)
    outer = np.ones((e_cnt,), dtype=np.float32)
    for e in range(e_cnt):
        we = w[e]
        amax = float(np.max(np.abs(we)))
        if amax == 0.0:
            outer[e] = 0.0
            continue
        gs = float(np.float32(amax / (6.0 * 448.0))) or (amax / (6.0 * 448.0))
        outer[e] = np.float32(gs)
        pad_e = np.zeros((n_out, k_pad), dtype=np.float64)
        pad_e[:, :k_in] = we
        blks = pad_e.reshape(n_out, s_stride, 16)
        b_amax = np.max(np.abs(blks), axis=-1)
        sc_u8 = quantize_fp8_e4m3(b_amax / (6.0 * gs))
        if k_pad > k_in:
            sc_u8[:, k_in // 16 :] = np.uint8(0)
        sc_f64 = dequantize_fp8_e4m3(sc_u8) * gs
        safe_s = np.where(sc_f64 > 0.0, sc_f64, 1.0)[..., None]
        codes = quantize_fp4_e2m1(np.where(sc_f64[..., None] > 0.0, blks / safe_s, 0.0)).reshape(n_out, k_pad)
        if k_pad > k_in:
            codes[:, k_in:] = np.uint8(0)
        lo = codes[:, 0::2] & np.uint8(0x0F)
        hi = (codes[:, 1::2] & np.uint8(0x0F)) << np.uint8(4)
        packed[e] = lo | hi
        scales[e] = sc_u8
    return packed, scales, outer


def _pad_nvfp4_packed_u8(raw_u8: np.ndarray, raw_scales_u8: np.ndarray, k_in: int) -> tuple[bytes, bytes, int, int]:
    """Zero-dequantization stride padding of native NVFP4 ``[E, N, K/2]`` U8 + ``[E, N, K/16]`` E4M3."""
    e_cnt, n_out, half_k = raw_u8.shape
    k_pad = align_up(k_in, 256)
    s_stride = k_pad // 16
    if k_pad == k_in and half_k == k_pad // 2 and raw_scales_u8.shape[-1] == s_stride:
        return (
            np.ascontiguousarray(raw_u8, dtype=np.uint8).tobytes(),
            np.ascontiguousarray(raw_scales_u8, dtype=np.uint8).tobytes(),
            k_pad,
            s_stride,
        )
    out_w = np.zeros((e_cnt, n_out, k_pad // 2), dtype=np.uint8)
    out_w[:, :, :half_k] = raw_u8
    out_s = np.zeros((e_cnt, n_out, s_stride), dtype=np.uint8)
    out_s[:, :, : raw_scales_u8.shape[-1]] = raw_scales_u8
    return out_w.tobytes(), out_s.tobytes(), k_pad, s_stride


def _build_inkling2_kernel_specs(*, include_m3_grain: bool = True) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(compile_specs, pipeline_specs)`` compiling ``grain`` core + M3 + Inkling-2-Mini glue."""
    glue_src = _preprocess_msl_source(INKLING2_GLUE_MSL)
    entries: list[tuple[str, str, int]] = []

    def _add_grain(kname: str, fn_names: list[str], req_tx: int = 0) -> None:
        src = grain.preprocess_msl(grain.kernel_path(kname))
        for fn in fn_names:
            entries.append((fn, src, req_tx))

    _add_grain("rmsnorm", ["rmsnorm_bf16"], 256)
    _add_grain("gather_rows", ["gather_rows_bf16"], 256)
    _add_grain("philox_sample", ["philox_sample_f32"], 256)
    _add_grain("completion_finalize", ["completion_finalize_abi6"], 0)

    if include_m3_grain and has_inkling2_m3_grain_kernels():
        _add_grain("attn_res", ["attn_res_mix_bf16"], 256)
        _add_grain("sconv", ["sconv_step_bf16", "sconv_prefill_bf16"], 256)
        _add_grain("loop_controller", ["loop_controller_gate_bf16", "qk_l2_clip_value_norm_bf16", "logit_softcap_bf16_to_f32"], 0)
        _add_grain("situ_moe", ["router_topk_bias_bf16", "situ_activation_bf16"], 128)
        _add_grain("ring_verify", ["ring_verify_accept", "ring_commit_advance", "ring_rollback_discard"], 0)
        _add_grain("dflash2_draft", ["dflash2_context_fuse_bf16", "dflash2_embed_norm_mask_bf16", "dflash2_shortlist_select_f32"], 256)
        _add_grain("mtp_dspark", ["mtp_fuse_embed_hidden_bf16", "dspark_markov_step_bf16"], 0)

    for fn, req_tx in (
        ("ink2_gemv_bf16_f32", 128),
        ("ink2_gemv_bf16_bf16", 128),
        ("ink2_gemm_smallm_bf16_f32", 128),
        ("ink2_gemm_smallm_bf16_bf16", 128),
        ("ink2_mask_hidden_bf16", 0),
        ("ink2_add3_bf16", 0),
        ("ink2_attn_res_mix_bf16", 256),
        ("ink2_cross_pass_route", 256),
        ("ink2_cross_pass_norm_cat", 256),
        ("ink2_cross_pass_mix_norm", 256),
        ("ink2_sconv_bf16", 0),
        ("ink2_qk_clip_vnorm_kvwrite", 64),
        ("ink2_rel_sink_attn_bf16", 64),
        ("ink2_router_situ_topk_f32", 128),
        ("ink2_situ_moe_w13_bf16", 128),
        ("ink2_situ_moe_w2_bf16", 128),
        ("ink2_situ_moe_w13_nvfp4", 128),
        ("ink2_situ_moe_w2_nvfp4", 128),
        ("ink2_situ_moe_w13_mxfp8", 128),
        ("ink2_situ_moe_w2_mxfp8", 128),
        ("ink2_moe_group_smallm", 128),
        ("ink2_situ_moe_w13_bf16_grouped", 128),
        ("ink2_situ_moe_w2_bf16_grouped", 128),
        ("ink2_situ_moe_w13_nvfp4_grouped", 128),
        ("ink2_situ_moe_w2_nvfp4_grouped", 128),
        ("ink2_situ_moe_w13_mxfp8_grouped", 128),
        ("ink2_situ_moe_w2_mxfp8_grouped", 128),
        ("ink2_situ_moe_w2_reduce_bf16", 0),
        ("ink2_logit_softcap_mask_f32", 0),
        ("ink2_prepare_prefill_step", 0),
        ("ink2_prepare_decode_step", 0),
        ("ink2_finalize_prefill_only", 0),
        ("ink2_clear_completion_frame", 0),
        ("ink2_commit_forge_step", 0),
        ("ink2_capture_tap_row_bf16", 0),
        ("ink2_copy_tap_all_rows_bf16", 0),
        ("ink2_commit_spec_tap_bf16", 0),
        ("ink2_sconv_spec_bf16", 0),
        ("ink2_commit_spec_sconv_bf16", 0),
        ("ink2_prepare_spec_step", 256),
        ("ink2_finalize_speculative_abi6", 0),
        ("ink2_df2_concat_taps_batch_bf16", 0),
        ("ink2_draft_kv_write_bf16", 64),
        ("ink2_draft_qk_norm_rope_blk_bf16", 64),
        ("ink2_draft_block_attn_cached_bf16", 64),
        ("ink2_draft_qk_norm_rope_bf16", 64),
        ("ink2_draft_block_attn_bf16", 64),
        ("ink2_swiglu_f32_to_bf16", 0),
        ("ink2_df2_grouped_conv_bf16", 0),
        ("ink2_dflash2_select_drafts_f32", 256),
        ("ink2_mtp_init_block_bf16", 256),
        ("ink2_mtp_mix_taps_bf16", 256),
        ("ink2_mtp_markov_pack_inp_bf16", 0),
        ("ink2_mtp_markov_gate_bf16", 0),
        ("ink2_add_bias_f32_to_bf16", 0),
        ("ink2_mtp_combine_argmax_f32", 256),
    ):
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


def _compute_inkling2_scratch_layout(
    cfg: Inkling2MiniConfig,
    max_m: int,
    *,
    speculative_method: str = "none",
) -> tuple[dict[str, int], int]:
    """Compute non-overlapping 256-byte-aligned scratch offsets for up to ``max_m`` tokens."""
    h = cfg.hidden_size
    hq = cfg.num_attention_heads
    hkv = cfg.num_key_value_heads
    hd = cfg.head_dim
    i_dim = cfg.intermediate_size
    e_cnt = cfg.n_routed_experts
    top_k = cfg.num_experts_per_tok
    q_dim = hq * hd
    kv_dim = hkv * hd
    rel_dim = hq * cfg.d_rel
    max_blocks = (cfg.num_hidden_layers + cfg.n_layers_per_attn_res_block - 1) // cfg.n_layers_per_attn_res_block + 2
    num_cp_streams = 4 * cfg.loop_config.core_physical_layers

    cur = 0

    def _alloc(nbytes: int) -> int:
        nonlocal cur
        off = align_up(cur, 256)
        cur = off + align_up(max(nbytes, 256), 256)
        return off

    layout = {
        # Residual block bank: [max_blocks + 2, max_m, H] BF16 + prelude backup
        "block_bank": _alloc((max_blocks + 2) * max_m * h * 2),
        "prelude_bank": _alloc((max_blocks + 2) * max_m * h * 2),
        "partial": _alloc(max_m * h * 2),
        "prelude_partial": _alloc(max_m * h * 2),
        # Cross-pass router scratch
        "cp_n0": _alloc(max_m * h * 2),
        "cp_n1": _alloc(max_m * h * 2),
        "cp_probs": _alloc(max_m * max(1, num_cp_streams) * 4),
        "cp_cat": _alloc(max_m * 2 * h * 2),
        "cp_z": _alloc(max_m * cfg.loop_config.gate_rank * 2),
        "cp_forget": _alloc(max_m * h * 4),
        "cp_gain": _alloc(max_m * h * 4),
        # Attention streams
        "stream_q": _alloc(max_m * h * 2),
        "stream_k": _alloc(max_m * h * 2),
        "stream_v": _alloc(max_m * h * 2),
        "q_bf16": _alloc(max_m * q_dim * 2),
        "gate_bf16": _alloc(max_m * q_dim * 2),
        "k_raw": _alloc(max_m * kv_dim * 2),
        "v_raw": _alloc(max_m * kv_dim * 2),
        "k_conv": _alloc(max_m * kv_dim * 2),
        "v_conv": _alloc(max_m * kv_dim * 2),
        "k_dyn_w": _alloc(max_m * hkv * cfg.sconv_kernel_size * 2),
        "v_dyn_w": _alloc(max_m * hkv * cfg.sconv_kernel_size * 2),
        "rel_bf16": _alloc(max_m * rel_dim * 2),
        "sink_f32": _alloc(max_m * hq * 4),
        "attn_gated": _alloc(max_m * q_dim * 2),
        "attn_raw": _alloc(max_m * h * 2),
        "attn_out": _alloc(max_m * h * 2),
        # MLP / SiTU MoE (+ expert-grouped small-M buffers)
        "mlp_in": _alloc(max_m * h * 2),
        "router_logits": _alloc(max_m * e_cnt * 4),
        "moe_ids": _alloc(max_m * top_k * 4),
        "moe_weights": _alloc(max_m * top_k * 4),
        "moe_act": _alloc(max_m * top_k * i_dim * 2),
        "moe_grp_eids": _alloc(max_m * top_k * 4),
        "moe_grp_cnts": _alloc(max_m * top_k * 4),
        "moe_grp_pairs": _alloc(max_m * top_k * 8 * 4),
        "moe_grp_num": _alloc(256),
        "moe_w2_partial": _alloc(max_m * top_k * h * 4),
        "mlp_raw": _alloc(max_m * h * 2),
        "mlp_out": _alloc(max_m * h * 2),
        # Final norm + last-row gather
        "final_normed": _alloc(max_m * h * 2),
        "h_last": _alloc(h * 2),
    }

    if speculative_method in ("mtp", "dflash2"):
        df_cfg = cfg.dflash2_config
        mtp_cfg = cfg.mtp_config
        blk = RUNG3_VERIFY_WIDTH
        num_taps = max(len(df_cfg.target_layer_ids), len(mtp_cfg.target_layer_ids))
        tail = cfg.sconv_kernel_size - 1
        log_rows = tail + blk
        sconv_log_elems = (
            2 * cfg.num_logical_layers * log_rows * kv_dim
            + 2 * cfg.num_logical_layers * log_rows * h
        )
        max_dq = max(df_cfg.num_attention_heads * df_cfg.head_dim, mtp_cfg.num_attention_heads * mtp_cfg.head_dim)
        max_dkv = max(df_cfg.num_key_value_heads * df_cfg.head_dim, mtp_cfg.num_key_value_heads * mtp_cfg.head_dim)
        max_di = max(df_cfg.intermediate_size, mtp_cfg.intermediate_size)
        conv_proj = 2 * df_cfg.conv_kernel_size * (h // df_cfg.conv_group_size)
        m_rank = max(mtp_cfg.markov_rank, 32)
        s_rank = max(df_cfg.selector_rank, 32)
        ctx_m = max(max_m, blk)

        layout.update(
            {
                "spec_cand_taps": _alloc(num_taps * ctx_m * h * 2),
                "spec_sconv_log": _alloc(sconv_log_elems * 2),
                "draft_ctx_taps": _alloc(num_taps * h * 2),
                "draft_ctx_taps_flat": _alloc(ctx_m * num_taps * h * 2),
                "draft_ctx_raw": _alloc(ctx_m * h * 2),
                "draft_ctx_proj": _alloc(ctx_m * h * 2),
                "draft_hidden": _alloc(blk * h * 2),
                "draft_normed": _alloc(blk * h * 2),
                "draft_conv_in": _alloc(blk * h * 2),
                "draft_conv_coeffs": _alloc(blk * max(conv_proj, h) * 2),
                "draft_q": _alloc(blk * max_dq * 2),
                "draft_k_blk": _alloc(blk * max_dkv * 2),
                "draft_v_blk": _alloc(blk * max_dkv * 2),
                "draft_k_ctx": _alloc(ctx_m * max_dkv * 2),
                "draft_v_ctx": _alloc(ctx_m * max_dkv * 2),
                "draft_attn_out": _alloc(blk * max_dq * 2),
                "draft_proj_out": _alloc(blk * h * 2),
                "draft_conv_out": _alloc(blk * h * 2),
                "draft_gate_f32": _alloc(blk * max_di * 4),
                "draft_up_f32": _alloc(blk * max_di * 4),
                "draft_mlp_act": _alloc(blk * max_di * 2),
                "draft_logits_f32": _alloc(RUNG3_MAX_DRAFT_TOKENS * cfg.vocab_size * 4),
                "draft_sel_feats_f32": _alloc(RUNG3_MAX_DRAFT_TOKENS * s_rank * 4),
                "draft_corr_logits_f32": _alloc(cfg.vocab_size * 4),
                "draft_rnn_ctx": _alloc(h * 2),
                "draft_rnn_state_f32": _alloc(m_rank * 4),
                "draft_rnn_inp": _alloc((2 * h + 2 * m_rank) * 2),
                "draft_rnn_raw_f32": _alloc(3 * m_rank * 4),
                "draft_rnn_latent": _alloc(m_rank * 2),
                "draft_delta_h_f32": _alloc(h * 4),
                "draft_delta_h_bf16": _alloc(h * 2),
            }
        )

    return layout, align_up(cur, INGOT_PAGE_ALIGN_BYTES)


def _build_inkling2_forward_ops(
    *,
    cfg: Inkling2MiniConfig,
    m: int,
    alloc_ids: dict[str, int],
    param_arena: _ParamArena,
    pso_map: dict[str, int],
    scratch_layout: dict[str, int],
    cont_row_bytes: int,
    num_state_rows: int,
    kv_cap: int,
    expert_mode: str,  # "bf16" or "nvfp4"
    expert_meta: dict[str, tuple[int, int]],  # layer -> (k_pad_w13, k_pad_w2)
    include_lm_head: bool = True,
    terminal_gather_last_row: bool = False,
    first_op_barrier: int = 0,
    tap_layer_ids: tuple[int, ...] = (),
    tap_capture_mode: str = "none",  # "none", "last_row", "row0", "all_rows"
    spec_sconv_mode: bool = False,
) -> list[dict[str, Any]]:
    """Build exact symbolic Metal 4 ops for Inkling-2-Mini's full 48-visit looped forward pass."""
    ops: list[dict[str, Any]] = []
    h = cfg.hidden_size
    hq = cfg.num_attention_heads
    hkv = cfg.num_key_value_heads
    hd = cfg.head_dim
    q_dim = hq * hd
    kv_dim = hkv * hd
    rel_dim = hq * cfg.d_rel
    e_cnt = cfg.n_routed_experts
    top_k = cfg.num_experts_per_tok
    i_dim = cfg.intermediate_size
    v_size = cfg.vocab_size
    lc = cfg.loop_config
    num_cp_streams = 4 * lc.core_physical_layers

    param_aid = alloc_ids["params.table"]
    scratch_aid = alloc_ids["scratch_arena"]
    cont_aid = alloc_ids["state.continuation_pool"]
    zero_bf16_aid = alloc_ids["zero_bf16"]
    zero_f32_aid = alloc_ids["zero_f32"]

    def _p(key: str, raw: bytes) -> tuple[int, int]:
        return param_aid, param_arena.add(key, raw)

    def _gemv(
        w_key: str,
        a_aid: int,
        a_off: int,
        c_aid: int,
        c_off: int,
        n_out: int,
        k_in: int,
        *,
        rows: int = m,
        out_bf16: bool = True,
        barrier: int = 2,
    ) -> None:
        gp_aid, gp_off = _p(f"g_{rows}_{n_out}_{k_in}", _pack_ink2_gemm_params(rows, n_out, k_in, k_in, k_in, n_out))
        if rows >= 2:
            pso_name = "ink2_gemm_smallm_bf16_bf16" if out_bf16 else "ink2_gemm_smallm_bf16_f32"
            grid = ((n_out + 3) // 4, (rows + 7) // 8, 1)
        else:
            pso_name = "ink2_gemv_bf16_bf16" if out_bf16 else "ink2_gemv_bf16_f32"
            grid = ((n_out + 3) // 4, rows, 1)
        ops.append(
            _dispatch_op(
                pso_map[pso_name],
                grid,
                (128, 1, 1),
                [
                    (0, a_aid, a_off),
                    (1, alloc_ids[w_key], 0),
                    (2, c_aid, c_off),
                    (3, gp_aid, gp_off),
                ],
                barrier_before=barrier,
            )
        )

    def _copy_rows(src_off: int, dst_off: int, barrier: int = 2) -> None:
        cp_aid, cp_off = _p(f"copy1_{m}_{h}", _pack_ink2_gemm_params(m, 1, h, h, h, h))
        ops.append(
            _dispatch_op(
                pso_map["ink2_add3_bf16"],
                ((h + 255) // 256, m, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, src_off),
                    (1, scratch_aid, src_off),
                    (2, scratch_aid, src_off),
                    (3, scratch_aid, dst_off),
                    (4, cp_aid, cp_off),
                ],
                barrier_before=barrier,
            )
        )

    def _add_rows(a_off: int, b_off: int, c_off: int | None, dst_off: int, barrier: int = 2) -> None:
        n_terms = 3 if c_off is not None else 2
        ap_aid, ap_off = _p(f"add{n_terms}_{m}_{h}", _pack_ink2_gemm_params(m, n_terms, h, h, h, h))
        ops.append(
            _dispatch_op(
                pso_map["ink2_add3_bf16"],
                ((h + 255) // 256, m, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, a_off),
                    (1, scratch_aid, b_off),
                    (2, scratch_aid, b_off if c_off is None else c_off),
                    (3, scratch_aid, dst_off),
                    (4, ap_aid, ap_off),
                ],
                barrier_before=barrier,
            )
        )

    # 1. Token embedding + mandatory embed_norm + position mask
    g_emb_aid, g_emb_off = _p(f"gemb_{m}_{v_size}_{h}", grain.pack_gather_rows_params(m, v_size, m, h, h, h))
    ops.append(
        _dispatch_op(
            pso_map["gather_rows_bf16"],
            ((h + 255) // 256, m, 1),
            (256, 1, 1),
            [
                (0, alloc_ids["embed.w"], 0),
                (1, alloc_ids["abi.input_token_ids"], 0),
                (2, scratch_aid, scratch_layout["mlp_raw"]),
                (3, g_emb_aid, g_emb_off),
            ],
            barrier_before=first_op_barrier,
        )
    )
    rms_aid, rms_off = _p(f"rms_{m}_{h}", grain.pack_rmsnorm_params(m, h, h, h, cfg.rms_norm_eps, h))
    ops.append(
        _dispatch_op(
            pso_map["rmsnorm_bf16"],
            (m, 1, 1),
            (256, 1, 1),
            [
                (0, scratch_aid, scratch_layout["mlp_raw"]),
                (1, alloc_ids["embed_norm"], 0),
                (2, scratch_aid, scratch_layout["partial"]),
                (3, rms_aid, rms_off),
            ],
            barrier_before=2,
        )
    )
    mk_aid, mk_off = _p(f"mask_{m}_{h}", _pack_ink2_gemm_params(m, 1, h, h, h, h))
    ops.append(
        _dispatch_op(
            pso_map["ink2_mask_hidden_bf16"],
            ((h + 255) // 256, m, 1),
            (256, 1, 1),
            [
                (0, scratch_aid, scratch_layout["partial"]),
                (1, alloc_ids["abi.input_positions"], 0),
                (2, mk_aid, mk_off),
            ],
            barrier_before=2,
        )
    )

    slot_bytes = m * h * 2
    bank_base = scratch_layout["block_bank"]
    prelude_bank_base = scratch_layout["prelude_bank"]
    num_blocks = 0
    prelude_num_blocks = 0

    cont_spec = build_inkling2_continuation_layout(cfg, speculative_method="none", max_active=1, snapshot_rows=1)
    sconv_kv_base = cont_spec.region_by_name("sconv_kv_history").offset_bytes
    sconv_st_base = cont_spec.region_by_name("sconv_stream_history").offset_bytes
    tail = cfg.sconv_kernel_size - 1
    per_visit_kv_hist = tail * kv_dim * 2
    per_visit_st_hist = tail * h * 2
    log_rows = tail + RUNG3_VERIFY_WIDTH
    kv_log_total_elems = 2 * cfg.num_logical_layers * log_rows * kv_dim
    tap_idx_map: dict[int, int] = {int(lid): idx for idx, lid in enumerate(tap_layer_ids)}
    num_taps = len(tap_layer_ids)

    def _emit_tap_capture(src_off: int, tap_idx: int) -> None:
        if tap_capture_mode == "none" or num_taps == 0:
            return
        if tap_capture_mode in ("all_rows", "all_rows_and_last", "all_rows_and_row0"):
            tp_aid, tp_off = _p(
                f"tap_all_{m}_{h}_{num_taps}_{tap_idx}",
                _pack_ink2_spec_tap_params(m, h, num_taps, tap_idx, num_state_rows, 0, RUNG3_MAX_DRAFT_TOKENS),
            )
            ops.append(
                _dispatch_op(
                    pso_map["ink2_copy_tap_all_rows_bf16"],
                    ((h + 255) // 256, m, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, src_off),
                        (1, scratch_aid, scratch_layout["spec_cand_taps"]),
                        (2, tp_aid, tp_off),
                    ],
                    barrier_before=2,
                )
            )
        if tap_capture_mode in ("last_row", "row0", "all_rows_and_last", "all_rows_and_row0"):
            use_save = 1 if tap_capture_mode in ("last_row", "all_rows_and_last") else 0
            tp_aid, tp_off = _p(
                f"tap_row_{m}_{h}_{num_taps}_{tap_idx}_{num_state_rows}_{use_save}",
                _pack_ink2_spec_tap_params(m, h, num_taps, tap_idx, num_state_rows, use_save, RUNG3_MAX_DRAFT_TOKENS),
            )
            ops.append(
                _dispatch_op(
                    pso_map["ink2_capture_tap_row_bf16"],
                    ((h + 255) // 256, 1, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, src_off),
                        (1, alloc_ids["abi.state_slot_ids"], 0),
                        (2, alloc_ids["abi.save_token_rows"], 0),
                        (3, alloc_ids["state.spec_target_hidden"], 0),
                        (4, tp_aid, tp_off),
                    ],
                    barrier_before=0 if tap_capture_mode.startswith("all_rows_") else 2,
                )
            )

    def _emit_sconv(
        *,
        tag: str,
        x_off: int,
        static_w_key: str,
        dyn_w_aid: int,
        dyn_w_off: int,
        out_off: int,
        channels: int,
        is_dyn: int,
        kv_heads: int,
        hist_off: int,
        log_elem_off: int,
        barrier: int,
    ) -> None:
        if spec_sconv_mode:
            sc_aid, sc_off = _p(
                f"scs_{tag}_{m}_{channels}_{is_dyn}_{hist_off}_{log_elem_off}",
                _pack_ink2_sconv_spec_params(
                    m,
                    channels,
                    cfg.sconv_kernel_size,
                    is_dyn,
                    kv_heads,
                    cont_row_bytes,
                    hist_off,
                    num_state_rows,
                    log_elem_off,
                ),
            )
            ops.append(
                _dispatch_op(
                    pso_map["ink2_sconv_spec_bf16"],
                    ((channels + 255) // 256, 1, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, x_off),
                        (1, alloc_ids[static_w_key], 0),
                        (2, dyn_w_aid, dyn_w_off),
                        (3, alloc_ids["abi.input_positions"], 0),
                        (4, alloc_ids["abi.state_slot_ids"], 0),
                        (5, cont_aid, 0),
                        (6, scratch_aid, out_off),
                        (7, scratch_aid, scratch_layout["spec_sconv_log"]),
                        (8, sc_aid, sc_off),
                    ],
                    barrier_before=barrier,
                )
            )
        else:
            sc_aid, sc_off = _p(
                f"sc_{tag}_{m}_{channels}_{is_dyn}_{hist_off}",
                _pack_ink2_sconv_params(
                    m, channels, cfg.sconv_kernel_size, is_dyn, kv_heads, cont_row_bytes, hist_off, num_state_rows
                ),
            )
            ops.append(
                _dispatch_op(
                    pso_map["ink2_sconv_bf16"],
                    ((channels + 255) // 256, 1, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, x_off),
                        (1, alloc_ids[static_w_key], 0),
                        (2, dyn_w_aid, dyn_w_off),
                        (3, alloc_ids["abi.input_positions"], 0),
                        (4, alloc_ids["abi.state_slot_ids"], 0),
                        (5, cont_aid, 0),
                        (6, scratch_aid, out_off),
                        (7, sc_aid, sc_off),
                    ],
                    barrier_before=barrier,
                )
            )

    for visit, (phys, pass_idx) in enumerate(cfg.visits):
        lp = f"L{phys}"
        is_local = cfg.is_local_physical(phys)

        # Loop core transition at core_start
        if phys == lc.core_start:
            if pass_idx == 0:
                prelude_num_blocks = num_blocks
                for bi in range(num_blocks):
                    _copy_rows(bank_base + bi * slot_bytes, prelude_bank_base + bi * slot_bytes, barrier=2)
                _copy_rows(scratch_layout["partial"], scratch_layout["prelude_partial"], barrier=2)
            else:
                # Extract (s0, s1) from previous pass's last block + partial, route cross-pass, restore prelude
                s0_off = bank_base + (num_blocks - 1) * slot_bytes
                s1_off = scratch_layout["partial"]
                cp_r_aid, cp_r_off = _p(
                    f"cpr_{m}_{h}_{num_cp_streams}",
                    _pack_ink2_cross_pass_params(m, h, num_cp_streams, 0, lc.gate_rank, cfg.rms_norm_eps),
                )
                ops.append(
                    _dispatch_op(
                        pso_map["ink2_cross_pass_route"],
                        (m, 1, 1),
                        (256, 1, 1),
                        [
                            (0, scratch_aid, s0_off),
                            (1, scratch_aid, s1_off),
                            (2, alloc_ids["cross_pass_queries_all"], 0),
                            (3, scratch_aid, scratch_layout["cp_n0"]),
                            (4, scratch_aid, scratch_layout["cp_n1"]),
                            (5, scratch_aid, scratch_layout["cp_probs"]),
                            (6, cp_r_aid, cp_r_off),
                        ],
                        barrier_before=2,
                    )
                )
                num_blocks = prelude_num_blocks
                for bi in range(num_blocks):
                    _copy_rows(prelude_bank_base + bi * slot_bytes, bank_base + bi * slot_bytes, barrier=2)
                _copy_rows(scratch_layout["prelude_partial"], scratch_layout["partial"], barrier=2)

        if visit in tap_idx_map:
            _emit_tap_capture(scratch_layout["partial"], tap_idx_map[visit])

        # Copy current `partial` into block_bank[num_blocks] so (*blocks, partial) is contiguous!
        _copy_rows(scratch_layout["partial"], bank_base + num_blocks * slot_bytes, barrier=2)
        n_src_attn = num_blocks + 1

        def _emit_cross_pass_gate(
            src_off: int,
            dst_off: int,
            stream_idx: int,
            ctrl_prefix: str,
            norm_key: str,
        ) -> None:
            cg_aid, cg_off = _p(
                f"cpg_{m}_{h}_{num_cp_streams}_{stream_idx}_{lc.gate_rank}",
                _pack_ink2_cross_pass_params(m, h, num_cp_streams, stream_idx, lc.gate_rank, cfg.rms_norm_eps),
            )
            ops.append(
                _dispatch_op(
                    pso_map["ink2_cross_pass_norm_cat"],
                    (m, 1, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, src_off),
                        (1, scratch_aid, scratch_layout["cp_n0"]),
                        (2, scratch_aid, scratch_layout["cp_n1"]),
                        (3, scratch_aid, scratch_layout["cp_probs"]),
                        (4, scratch_aid, scratch_layout["cp_cat"]),
                        (5, cg_aid, cg_off),
                    ],
                    barrier_before=2,
                )
            )
            _gemv(f"{ctrl_prefix}.down", scratch_aid, scratch_layout["cp_cat"], scratch_aid, scratch_layout["cp_z"], lc.gate_rank, 2 * h, out_bf16=True, barrier=2)
            _gemv(f"{ctrl_prefix}.forget", scratch_aid, scratch_layout["cp_z"], scratch_aid, scratch_layout["cp_forget"], h, lc.gate_rank, out_bf16=False, barrier=2)
            _gemv(f"{ctrl_prefix}.gain", scratch_aid, scratch_layout["cp_z"], scratch_aid, scratch_layout["cp_gain"], h, lc.gate_rank, out_bf16=False, barrier=0)
            ops.append(
                _dispatch_op(
                    pso_map["ink2_cross_pass_mix_norm"],
                    (m, 1, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, src_off),
                        (1, scratch_aid, scratch_layout["cp_n0"]),
                        (2, scratch_aid, scratch_layout["cp_n1"]),
                        (3, scratch_aid, scratch_layout["cp_probs"]),
                        (4, scratch_aid, scratch_layout["cp_forget"]),
                        (5, scratch_aid, scratch_layout["cp_gain"]),
                        (6, alloc_ids[norm_key], 0),
                        (7, scratch_aid, dst_off),
                        (8, cg_aid, cg_off),
                    ],
                    barrier_before=2,
                )
            )

        # 2. Input streams via attn_res (+ cross-pass controllers on pass_idx > 0)
        if pass_idx == 0:
            if phys == 0:
                ops.append(
                    _dispatch_op(
                        pso_map["rmsnorm_bf16"],
                        (m, 1, 1),
                        (256, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["partial"]),
                            (1, alloc_ids[f"{lp}.in_norm.0"], 0),
                            (2, scratch_aid, scratch_layout["stream_q"]),
                            (3, rms_aid, rms_off),
                        ],
                        barrier_before=2,
                    )
                )
                q_in_off = k_in_off = v_in_off = scratch_layout["stream_q"]
            elif is_local:
                ar_aid, ar_off = _p(f"ar_{m}_{h}_{n_src_attn}_0_1", _pack_ink2_attn_res_params(m, h, n_src_attn, 0, 1, cfg.rms_norm_eps))
                ops.append(
                    _dispatch_op(
                        pso_map["ink2_attn_res_mix_bf16"],
                        (m, 1, 1),
                        (256, 1, 1),
                        [
                            (0, scratch_aid, bank_base),
                            (1, zero_bf16_aid, 0),
                            (2, alloc_ids[f"{lp}.attn_res_q.0"], 0),
                            (3, alloc_ids[f"{lp}.in_norm.0"], 0),
                            (4, scratch_aid, scratch_layout["stream_q"]),
                            (5, ar_aid, ar_off),
                        ],
                        barrier_before=2,
                    )
                )
                q_in_off = k_in_off = v_in_off = scratch_layout["stream_q"]
            else:
                ar_aid, ar_off = _p(f"ar_{m}_{h}_{n_src_attn}_0_1", _pack_ink2_attn_res_params(m, h, n_src_attn, 0, 1, cfg.rms_norm_eps))
                for si, sname in enumerate(("stream_q", "stream_k", "stream_v")):
                    ops.append(
                        _dispatch_op(
                            pso_map["ink2_attn_res_mix_bf16"],
                            (m, 1, 1),
                            (256, 1, 1),
                            [
                                (0, scratch_aid, bank_base),
                                (1, zero_bf16_aid, 0),
                                (2, alloc_ids[f"{lp}.attn_res_q.{si}"], 0),
                                (3, alloc_ids[f"{lp}.in_norm.{si}"], 0),
                                (4, scratch_aid, scratch_layout[sname]),
                                (5, ar_aid, ar_off),
                            ],
                            barrier_before=2 if si == 0 else 0,
                        )
                    )
                q_in_off, k_in_off, v_in_off = scratch_layout["stream_q"], scratch_layout["stream_k"], scratch_layout["stream_v"]
        else:
            ar_nn_aid, ar_nn_off = _p(f"ar_{m}_{h}_{n_src_attn}_0_0", _pack_ink2_attn_res_params(m, h, n_src_attn, 0, 0, cfg.rms_norm_eps))
            base_s = 4 * (phys - lc.core_start)
            if is_local:
                ops.append(
                    _dispatch_op(
                        pso_map["ink2_attn_res_mix_bf16"],
                        (m, 1, 1),
                        (256, 1, 1),
                        [
                            (0, scratch_aid, bank_base),
                            (1, zero_bf16_aid, 0),
                            (2, alloc_ids[f"{lp}.attn_res_q.0"], 0),
                            (3, zero_f32_aid, 0),
                            (4, scratch_aid, scratch_layout["mlp_raw"]),
                            (5, ar_nn_aid, ar_nn_off),
                        ],
                        barrier_before=2,
                    )
                )
                for si, (cname, sname) in enumerate((("attn", "stream_q"), ("k", "stream_k"), ("v", "stream_v"))):
                    _emit_cross_pass_gate(
                        scratch_layout["mlp_raw"], scratch_layout[sname], base_s + si, f"{lp}.ctrl.{cname}", f"{lp}.in_norm.0"
                    )
            else:
                for si, (cname, sname) in enumerate((("attn", "stream_q"), ("k", "stream_k"), ("v", "stream_v"))):
                    ops.append(
                        _dispatch_op(
                            pso_map["ink2_attn_res_mix_bf16"],
                            (m, 1, 1),
                            (256, 1, 1),
                            [
                                (0, scratch_aid, bank_base),
                                (1, zero_bf16_aid, 0),
                                (2, alloc_ids[f"{lp}.attn_res_q.{si}"], 0),
                                (3, zero_f32_aid, 0),
                                (4, scratch_aid, scratch_layout["mlp_raw"]),
                                (5, ar_nn_aid, ar_nn_off),
                            ],
                            barrier_before=2,
                        )
                    )
                    _emit_cross_pass_gate(
                        scratch_layout["mlp_raw"], scratch_layout[sname], base_s + si, f"{lp}.ctrl.{cname}", f"{lp}.in_norm.{si}"
                    )
            q_in_off, k_in_off, v_in_off = scratch_layout["stream_q"], scratch_layout["stream_k"], scratch_layout["stream_v"]

        # 3. Attention projections + K/V sconv + Q/K/Rel L2 clip + gainless V norm + KV write + rel/sink attn
        _gemv(f"{lp}.wq_du", scratch_aid, q_in_off, scratch_aid, scratch_layout["q_bf16"], q_dim, h, barrier=2)
        _gemv(f"{lp}.gate_attn", scratch_aid, q_in_off, scratch_aid, scratch_layout["gate_bf16"], q_dim, h, barrier=0)
        _gemv(f"{lp}.wr_du", scratch_aid, q_in_off, scratch_aid, scratch_layout["rel_bf16"], rel_dim, h, barrier=0)
        _gemv(f"{lp}.attn_sink", scratch_aid, q_in_off, scratch_aid, scratch_layout["sink_f32"], hq, h, out_bf16=False, barrier=0)
        _gemv(f"{lp}.wk_dv", scratch_aid, k_in_off, scratch_aid, scratch_layout["k_raw"], kv_dim, h, barrier=0)
        _gemv(f"{lp}.wv_dv", scratch_aid, v_in_off, scratch_aid, scratch_layout["v_raw"], kv_dim, h, barrier=0)

        if not is_local:
            _gemv(f"{lp}.k_sconv_dyn", scratch_aid, k_in_off, scratch_aid, scratch_layout["k_dyn_w"], hkv * cfg.sconv_kernel_size, h, barrier=0)
            _gemv(f"{lp}.v_sconv_dyn", scratch_aid, v_in_off, scratch_aid, scratch_layout["v_dyn_w"], hkv * cfg.sconv_kernel_size, h, barrier=0)

        k_hist_off = sconv_kv_base + visit * per_visit_kv_hist
        v_hist_off = sconv_kv_base + (cfg.num_logical_layers + visit) * per_visit_kv_hist
        _emit_sconv(
            tag="k",
            x_off=scratch_layout["k_raw"],
            static_w_key=f"{lp}.k_sconv_st",
            dyn_w_aid=scratch_aid,
            dyn_w_off=scratch_layout["k_dyn_w"],
            out_off=scratch_layout["k_conv"],
            channels=kv_dim,
            is_dyn=0 if is_local else 1,
            kv_heads=hkv,
            hist_off=k_hist_off,
            log_elem_off=visit * log_rows * kv_dim,
            barrier=2,
        )
        _emit_sconv(
            tag="v",
            x_off=scratch_layout["v_raw"],
            static_w_key=f"{lp}.v_sconv_st",
            dyn_w_aid=scratch_aid,
            dyn_w_off=scratch_layout["v_dyn_w"],
            out_off=scratch_layout["v_conv"],
            channels=kv_dim,
            is_dyn=0 if is_local else 1,
            kv_heads=hkv,
            hist_off=v_hist_off,
            log_elem_off=(cfg.num_logical_layers + visit) * log_rows * kv_dim,
            barrier=0,
        )

        ca_aid, ca_off = _p(f"ca_{m}_{is_local}_{kv_cap}", _pack_ink2_clip_attn_params(m, cfg, is_local=is_local, kv_cap=kv_cap))
        kv_k_aid = alloc_ids[f"kv.V{visit}.k"]
        kv_v_aid = alloc_ids[f"kv.V{visit}.v"]
        ops.append(
            _dispatch_op(
                pso_map["ink2_qk_clip_vnorm_kvwrite"],
                (hq, m, 1),
                (64, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["q_bf16"]),
                    (1, scratch_aid, scratch_layout["k_conv"]),
                    (2, scratch_aid, scratch_layout["v_conv"]),
                    (3, scratch_aid, scratch_layout["rel_bf16"]),
                    (4, alloc_ids[f"{lp}.q_clip_scale"], 0),
                    (5, alloc_ids[f"{lp}.rel_clip_scale"], 0),
                    (6, alloc_ids["abi.input_positions"], 0),
                    (7, kv_k_aid, 0),
                    (8, kv_v_aid, 0),
                    (9, ca_aid, ca_off),
                ],
                barrier_before=2,
            )
        )
        ops.append(
            _dispatch_op(
                pso_map["ink2_rel_sink_attn_bf16"],
                (hq, m, 1),
                (64, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["q_bf16"]),
                    (1, kv_k_aid, 0),
                    (2, kv_v_aid, 0),
                    (3, scratch_aid, scratch_layout["rel_bf16"]),
                    (4, alloc_ids[f"{lp}.rel_proj"], 0),
                    (5, scratch_aid, scratch_layout["sink_f32"]),
                    (6, scratch_aid, scratch_layout["gate_bf16"]),
                    (7, alloc_ids["abi.input_positions"], 0),
                    (8, scratch_aid, scratch_layout["attn_gated"]),
                    (9, ca_aid, ca_off),
                ],
                barrier_before=2,
            )
        )
        _gemv(f"{lp}.wo_ud", scratch_aid, scratch_layout["attn_gated"], scratch_aid, scratch_layout["attn_raw"], h, q_dim, barrier=2)

        attn_hist_off = sconv_st_base + visit * per_visit_st_hist
        _emit_sconv(
            tag="a",
            x_off=scratch_layout["attn_raw"],
            static_w_key=f"{lp}.attn_sconv",
            dyn_w_aid=zero_bf16_aid,
            dyn_w_off=0,
            out_off=scratch_layout["attn_out"],
            channels=h,
            is_dyn=0,
            kv_heads=1,
            hist_off=attn_hist_off,
            log_elem_off=kv_log_total_elems + visit * log_rows * h,
            barrier=2,
        )

        # 4. MLP input via attn_res (+ cross-pass mlp gate on pass_idx > 0)
        at_boundary = (phys % cfg.n_layers_per_attn_res_block) == 0
        if at_boundary:
            _copy_rows(scratch_layout["attn_out"], bank_base + (num_blocks + 1) * slot_bytes, barrier=2)
            n_src_mlp = num_blocks + 2
            has_add = 0
        else:
            n_src_mlp = num_blocks + 1
            has_add = 1

        if pass_idx == 0:
            ar_m_aid, ar_m_off = _p(
                f"arm_{m}_{h}_{n_src_mlp}_{has_add}_1",
                _pack_ink2_attn_res_params(m, h, n_src_mlp, has_add, 1, cfg.rms_norm_eps),
            )
            ops.append(
                _dispatch_op(
                    pso_map["ink2_attn_res_mix_bf16"],
                    (m, 1, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, bank_base),
                        (1, scratch_aid, scratch_layout["attn_out"]),
                        (2, alloc_ids[f"{lp}.mlp_res_q"], 0),
                        (3, alloc_ids[f"{lp}.mlp_norm"], 0),
                        (4, scratch_aid, scratch_layout["mlp_in"]),
                        (5, ar_m_aid, ar_m_off),
                    ],
                    barrier_before=2,
                )
            )
        else:
            ar_m0_aid, ar_m0_off = _p(
                f"arm_{m}_{h}_{n_src_mlp}_{has_add}_0",
                _pack_ink2_attn_res_params(m, h, n_src_mlp, has_add, 0, cfg.rms_norm_eps),
            )
            ops.append(
                _dispatch_op(
                    pso_map["ink2_attn_res_mix_bf16"],
                    (m, 1, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, bank_base),
                        (1, scratch_aid, scratch_layout["attn_out"]),
                        (2, alloc_ids[f"{lp}.mlp_res_q"], 0),
                        (3, zero_f32_aid, 0),
                        (4, scratch_aid, scratch_layout["mlp_raw"]),
                        (5, ar_m0_aid, ar_m0_off),
                    ],
                    barrier_before=2,
                )
            )
            _emit_cross_pass_gate(
                scratch_layout["mlp_raw"],
                scratch_layout["mlp_in"],
                4 * (phys - lc.core_start) + 3,
                f"{lp}.ctrl.mlp",
                f"{lp}.mlp_norm",
            )

        # 5. SiTU MoE (router + gate.bias + SiTU w13 + w2) + mlp_sconv
        _gemv(f"{lp}.router.w", scratch_aid, scratch_layout["mlp_in"], scratch_aid, scratch_layout["router_logits"], e_cnt, h, out_bf16=False, barrier=2)
        k_pad_w13, k_pad_w2 = expert_meta.get(lp, (align_up(h, 256), align_up(i_dim, 256)))
        st_w13_aid, st_w13_off = _p(
            f"situ13_{m}_{h}_{i_dim}_{e_cnt}_{top_k}_{k_pad_w13}",
            _pack_ink2_situ_params(m, cfg, k_padded=k_pad_w13, scale_stride=k_pad_w13 // 16),
        )
        st_w2_aid, st_w2_off = _p(
            f"situ2_{m}_{h}_{i_dim}_{e_cnt}_{top_k}_{k_pad_w2}",
            _pack_ink2_situ_params(m, cfg, k_padded=k_pad_w2, scale_stride=k_pad_w2 // 16),
        )
        ops.append(
            _dispatch_op(
                pso_map["ink2_router_situ_topk_f32"],
                (m, 1, 1),
                (128, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["router_logits"]),
                    (1, alloc_ids[f"{lp}.router.b"], 0),
                    (2, scratch_aid, scratch_layout["moe_ids"]),
                    (3, scratch_aid, scratch_layout["moe_weights"]),
                    (4, st_w13_aid, st_w13_off),
                ],
                barrier_before=2,
            )
        )
        use_grouped_moe = m >= 2
        if use_grouped_moe:
            ops.append(
                _dispatch_op(
                    pso_map["ink2_moe_group_smallm"],
                    (1, 1, 1),
                    (128, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["moe_ids"]),
                        (1, scratch_aid, scratch_layout["moe_grp_eids"]),
                        (2, scratch_aid, scratch_layout["moe_grp_cnts"]),
                        (3, scratch_aid, scratch_layout["moe_grp_pairs"]),
                        (4, scratch_aid, scratch_layout["moe_grp_num"]),
                        (5, st_w13_aid, st_w13_off),
                    ],
                    barrier_before=2,
                )
            )
        if expert_mode == "nvfp4" and f"{lp}.w13.p" in alloc_ids:
            if use_grouped_moe:
                ops.append(
                    _dispatch_op(
                        pso_map["ink2_situ_moe_w13_nvfp4_grouped"],
                        ((i_dim + 3) // 4, m * top_k, 1),
                        (128, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["mlp_in"]),
                            (1, alloc_ids[f"{lp}.w13.p"], 0),
                            (2, alloc_ids[f"{lp}.w13.s"], 0),
                            (3, alloc_ids[f"{lp}.w13.o"], 0),
                            (4, scratch_aid, scratch_layout["moe_grp_eids"]),
                            (5, scratch_aid, scratch_layout["moe_grp_cnts"]),
                            (6, scratch_aid, scratch_layout["moe_grp_pairs"]),
                            (7, scratch_aid, scratch_layout["moe_grp_num"]),
                            (8, scratch_aid, scratch_layout["moe_weights"]),
                            (9, scratch_aid, scratch_layout["moe_act"]),
                            (10, st_w13_aid, st_w13_off),
                        ],
                        barrier_before=2,
                    )
                )
                ops.append(
                    _dispatch_op(
                        pso_map["ink2_situ_moe_w2_nvfp4_grouped"],
                        ((h + 3) // 4, m * top_k, 1),
                        (128, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["moe_act"]),
                            (1, alloc_ids[f"{lp}.w2.p"], 0),
                            (2, alloc_ids[f"{lp}.w2.s"], 0),
                            (3, alloc_ids[f"{lp}.w2.o"], 0),
                            (4, scratch_aid, scratch_layout["moe_grp_eids"]),
                            (5, scratch_aid, scratch_layout["moe_grp_cnts"]),
                            (6, scratch_aid, scratch_layout["moe_grp_pairs"]),
                            (7, scratch_aid, scratch_layout["moe_grp_num"]),
                            (8, scratch_aid, scratch_layout["moe_w2_partial"]),
                            (9, st_w2_aid, st_w2_off),
                        ],
                        barrier_before=2,
                    )
                )
                ops.append(
                    _dispatch_op(
                        pso_map["ink2_situ_moe_w2_reduce_bf16"],
                        ((h + 255) // 256, m, 1),
                        (256, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["moe_w2_partial"]),
                            (1, scratch_aid, scratch_layout["moe_ids"]),
                            (2, scratch_aid, scratch_layout["mlp_raw"]),
                            (3, st_w2_aid, st_w2_off),
                        ],
                        barrier_before=2,
                    )
                )
            else:
                ops.append(
                    _dispatch_op(
                        pso_map["ink2_situ_moe_w13_nvfp4"],
                        ((i_dim + 3) // 4, m * top_k, 1),
                        (128, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["mlp_in"]),
                            (1, alloc_ids[f"{lp}.w13.p"], 0),
                            (2, alloc_ids[f"{lp}.w13.s"], 0),
                            (3, alloc_ids[f"{lp}.w13.o"], 0),
                            (4, scratch_aid, scratch_layout["moe_ids"]),
                            (5, scratch_aid, scratch_layout["moe_weights"]),
                            (6, scratch_aid, scratch_layout["moe_act"]),
                            (7, st_w13_aid, st_w13_off),
                        ],
                        barrier_before=2,
                    )
                )
                ops.append(
                    _dispatch_op(
                        pso_map["ink2_situ_moe_w2_nvfp4"],
                        ((h + 3) // 4, m, 1),
                        (128, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["moe_act"]),
                            (1, alloc_ids[f"{lp}.w2.p"], 0),
                            (2, alloc_ids[f"{lp}.w2.s"], 0),
                            (3, alloc_ids[f"{lp}.w2.o"], 0),
                            (4, scratch_aid, scratch_layout["moe_ids"]),
                            (5, scratch_aid, scratch_layout["mlp_raw"]),
                            (6, st_w2_aid, st_w2_off),
                        ],
                        barrier_before=2,
                    )
                )
        elif f"{lp}.w13.fp8" in alloc_ids:
            mx13_aid, mx13_off = _p(
                f"situ13_mx_{m}_{h}_{i_dim}_{e_cnt}_{top_k}_{k_pad_w13}",
                _pack_ink2_situ_params(m, cfg, k_padded=k_pad_w13, scale_stride=k_pad_w13 // 32),
            )
            mx2_aid, mx2_off = _p(
                f"situ2_mx_{m}_{h}_{i_dim}_{e_cnt}_{top_k}_{k_pad_w2}",
                _pack_ink2_situ_params(m, cfg, k_padded=k_pad_w2, scale_stride=k_pad_w2 // 32),
            )
            if use_grouped_moe:
                ops.append(
                    _dispatch_op(
                        pso_map["ink2_situ_moe_w13_mxfp8_grouped"],
                        ((i_dim + 3) // 4, m * top_k, 1),
                        (128, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["mlp_in"]),
                            (1, alloc_ids[f"{lp}.w13.fp8"], 0),
                            (2, alloc_ids[f"{lp}.w13.ue8m0"], 0),
                            (3, scratch_aid, scratch_layout["moe_grp_eids"]),
                            (4, scratch_aid, scratch_layout["moe_grp_cnts"]),
                            (5, scratch_aid, scratch_layout["moe_grp_pairs"]),
                            (6, scratch_aid, scratch_layout["moe_grp_num"]),
                            (7, scratch_aid, scratch_layout["moe_weights"]),
                            (8, scratch_aid, scratch_layout["moe_act"]),
                            (9, mx13_aid, mx13_off),
                        ],
                        barrier_before=2,
                    )
                )
                ops.append(
                    _dispatch_op(
                        pso_map["ink2_situ_moe_w2_mxfp8_grouped"],
                        ((h + 3) // 4, m * top_k, 1),
                        (128, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["moe_act"]),
                            (1, alloc_ids[f"{lp}.w2.fp8"], 0),
                            (2, alloc_ids[f"{lp}.w2.ue8m0"], 0),
                            (3, scratch_aid, scratch_layout["moe_grp_eids"]),
                            (4, scratch_aid, scratch_layout["moe_grp_cnts"]),
                            (5, scratch_aid, scratch_layout["moe_grp_pairs"]),
                            (6, scratch_aid, scratch_layout["moe_grp_num"]),
                            (7, scratch_aid, scratch_layout["moe_w2_partial"]),
                            (8, mx2_aid, mx2_off),
                        ],
                        barrier_before=2,
                    )
                )
                ops.append(
                    _dispatch_op(
                        pso_map["ink2_situ_moe_w2_reduce_bf16"],
                        ((h + 255) // 256, m, 1),
                        (256, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["moe_w2_partial"]),
                            (1, scratch_aid, scratch_layout["moe_ids"]),
                            (2, scratch_aid, scratch_layout["mlp_raw"]),
                            (3, mx2_aid, mx2_off),
                        ],
                        barrier_before=2,
                    )
                )
            else:
                ops.append(
                    _dispatch_op(
                        pso_map["ink2_situ_moe_w13_mxfp8"],
                        ((i_dim + 3) // 4, m * top_k, 1),
                        (128, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["mlp_in"]),
                            (1, alloc_ids[f"{lp}.w13.fp8"], 0),
                            (2, alloc_ids[f"{lp}.w13.ue8m0"], 0),
                            (3, scratch_aid, scratch_layout["moe_ids"]),
                            (4, scratch_aid, scratch_layout["moe_weights"]),
                            (5, scratch_aid, scratch_layout["moe_act"]),
                            (6, mx13_aid, mx13_off),
                        ],
                        barrier_before=2,
                    )
                )
                ops.append(
                    _dispatch_op(
                        pso_map["ink2_situ_moe_w2_mxfp8"],
                        ((h + 3) // 4, m, 1),
                        (128, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["moe_act"]),
                            (1, alloc_ids[f"{lp}.w2.fp8"], 0),
                            (2, alloc_ids[f"{lp}.w2.ue8m0"], 0),
                            (3, scratch_aid, scratch_layout["moe_ids"]),
                            (4, scratch_aid, scratch_layout["mlp_raw"]),
                            (5, mx2_aid, mx2_off),
                        ],
                        barrier_before=2,
                    )
                )
        else:
            if use_grouped_moe:
                ops.append(
                    _dispatch_op(
                        pso_map["ink2_situ_moe_w13_bf16_grouped"],
                        ((i_dim + 3) // 4, m * top_k, 1),
                        (128, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["mlp_in"]),
                            (1, alloc_ids[f"{lp}.w13_gate"], 0),
                            (2, alloc_ids[f"{lp}.w13_up"], 0),
                            (3, scratch_aid, scratch_layout["moe_grp_eids"]),
                            (4, scratch_aid, scratch_layout["moe_grp_cnts"]),
                            (5, scratch_aid, scratch_layout["moe_grp_pairs"]),
                            (6, scratch_aid, scratch_layout["moe_grp_num"]),
                            (7, scratch_aid, scratch_layout["moe_weights"]),
                            (8, scratch_aid, scratch_layout["moe_act"]),
                            (9, st_w13_aid, st_w13_off),
                        ],
                        barrier_before=2,
                    )
                )
                ops.append(
                    _dispatch_op(
                        pso_map["ink2_situ_moe_w2_bf16_grouped"],
                        ((h + 3) // 4, m * top_k, 1),
                        (128, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["moe_act"]),
                            (1, alloc_ids[f"{lp}.w2_down"], 0),
                            (2, scratch_aid, scratch_layout["moe_grp_eids"]),
                            (3, scratch_aid, scratch_layout["moe_grp_cnts"]),
                            (4, scratch_aid, scratch_layout["moe_grp_pairs"]),
                            (5, scratch_aid, scratch_layout["moe_grp_num"]),
                            (6, scratch_aid, scratch_layout["moe_w2_partial"]),
                            (7, st_w2_aid, st_w2_off),
                        ],
                        barrier_before=2,
                    )
                )
                ops.append(
                    _dispatch_op(
                        pso_map["ink2_situ_moe_w2_reduce_bf16"],
                        ((h + 255) // 256, m, 1),
                        (256, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["moe_w2_partial"]),
                            (1, scratch_aid, scratch_layout["moe_ids"]),
                            (2, scratch_aid, scratch_layout["mlp_raw"]),
                            (3, st_w2_aid, st_w2_off),
                        ],
                        barrier_before=2,
                    )
                )
            else:
                ops.append(
                    _dispatch_op(
                        pso_map["ink2_situ_moe_w13_bf16"],
                        ((i_dim + 3) // 4, m * top_k, 1),
                        (128, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["mlp_in"]),
                            (1, alloc_ids[f"{lp}.w13_gate"], 0),
                            (2, alloc_ids[f"{lp}.w13_up"], 0),
                            (3, scratch_aid, scratch_layout["moe_ids"]),
                            (4, scratch_aid, scratch_layout["moe_weights"]),
                            (5, scratch_aid, scratch_layout["moe_act"]),
                            (6, st_w13_aid, st_w13_off),
                        ],
                        barrier_before=2,
                    )
                )
                ops.append(
                    _dispatch_op(
                        pso_map["ink2_situ_moe_w2_bf16"],
                        ((h + 3) // 4, m, 1),
                        (128, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["moe_act"]),
                            (1, alloc_ids[f"{lp}.w2_down"], 0),
                            (2, scratch_aid, scratch_layout["moe_ids"]),
                            (3, scratch_aid, scratch_layout["mlp_raw"]),
                            (4, st_w2_aid, st_w2_off),
                        ],
                        barrier_before=2,
                    )
                )

        mlp_hist_off = sconv_st_base + (cfg.num_logical_layers + visit) * per_visit_st_hist
        _emit_sconv(
            tag="m",
            x_off=scratch_layout["mlp_raw"],
            static_w_key=f"{lp}.mlp_sconv",
            dyn_w_aid=zero_bf16_aid,
            dyn_w_off=0,
            out_off=scratch_layout["mlp_out"],
            channels=h,
            is_dyn=0,
            kv_heads=1,
            hist_off=mlp_hist_off,
            log_elem_off=kv_log_total_elems + (cfg.num_logical_layers + visit) * log_rows * h,
            barrier=2,
        )

        # 6. Residual block update
        if at_boundary:
            # block_bank[num_blocks] already holds `partial` from start of visit!
            num_blocks += 1
            _add_rows(scratch_layout["attn_out"], scratch_layout["mlp_out"], None, scratch_layout["partial"], barrier=2)
        else:
            _add_rows(scratch_layout["partial"], scratch_layout["attn_out"], scratch_layout["mlp_out"], scratch_layout["partial"], barrier=2)

    # 7. Final output attn_res + final_norm + unembed + softcap(30.0) + unpadded_vocab mask
    _copy_rows(scratch_layout["partial"], bank_base + num_blocks * slot_bytes, barrier=2)
    n_src_out = num_blocks + 1
    ar_out_aid, ar_out_off = _p(f"arout_{m}_{h}_{n_src_out}", _pack_ink2_attn_res_params(m, h, n_src_out, 0, 1, cfg.rms_norm_eps))
    ops.append(
        _dispatch_op(
            pso_map["ink2_attn_res_mix_bf16"],
            (m, 1, 1),
            (256, 1, 1),
            [
                (0, scratch_aid, bank_base),
                (1, zero_bf16_aid, 0),
                (2, alloc_ids["output_query"], 0),
                (3, alloc_ids["final_norm"], 0),
                (4, scratch_aid, scratch_layout["final_normed"]),
                (5, ar_out_aid, ar_out_off),
            ],
            barrier_before=2,
        )
    )

    if cfg.num_logical_layers in tap_idx_map:
        _emit_tap_capture(scratch_layout["final_normed"], tap_idx_map[cfg.num_logical_layers])

    if include_lm_head:
        if terminal_gather_last_row:
            gl_aid, gl_off = _p(f"glast_{m}_{h}", grain.pack_gather_rows_params(1, m, 1, h, h, h))
            ops.append(
                _dispatch_op(
                    pso_map["gather_rows_bf16"],
                    ((h + 255) // 256, 1, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["final_normed"]),
                        (1, alloc_ids["abi.save_token_rows"], 0),
                        (2, scratch_aid, scratch_layout["h_last"]),
                        (3, gl_aid, gl_off),
                    ],
                    barrier_before=2,
                )
            )
            _gemv("unembed.w", scratch_aid, scratch_layout["h_last"], alloc_ids["abi.logits_out"], 0, v_size, h, rows=1, out_bf16=False, barrier=2)
            sc_aid, sc_off = _p(f"softcap_1_{v_size}_{cfg.unpadded_vocab_size}", _pack_ink2_softcap_params(1, v_size, cfg.unpadded_vocab_size, cfg.final_logit_softcapping))
            ops.append(
                _dispatch_op(
                    pso_map["ink2_logit_softcap_mask_f32"],
                    ((v_size + 255) // 256, 1, 1),
                    (256, 1, 1),
                    [
                        (0, alloc_ids["abi.logits_out"], 0),
                        (1, sc_aid, sc_off),
                    ],
                    barrier_before=2,
                )
            )
        else:
            _gemv("unembed.w", scratch_aid, scratch_layout["final_normed"], alloc_ids["abi.logits_out"], 0, v_size, h, rows=m, out_bf16=False, barrier=2)
            sc_aid, sc_off = _p(f"softcap_{m}_{v_size}_{cfg.unpadded_vocab_size}", _pack_ink2_softcap_params(m, v_size, cfg.unpadded_vocab_size, cfg.final_logit_softcapping))
            ops.append(
                _dispatch_op(
                    pso_map["ink2_logit_softcap_mask_f32"],
                    ((v_size + 255) // 256, m, 1),
                    (256, 1, 1),
                    [
                        (0, alloc_ids["abi.logits_out"], 0),
                        (1, sc_aid, sc_off),
                    ],
                    barrier_before=2,
                )
            )

    return ops


@dataclass
class ExportedInkling2MiniBundle:
    """Complete exported Rung 3 signed ``ingot`` metadata for ``Inkling-2-Mini``."""

    ingot_path: Path
    output_format: str
    arm_name: str
    speculative_method: str
    config: Inkling2MiniConfig
    signing_key_hex: str
    public_key_hex: str
    publisher_id: str
    alloc_ids: dict[str, int]
    pipelines: list[dict[str, Any]]
    program_bundle: dict[str, Any]
    export_report: dict[str, Any]
    total_weight_bytes: int
    kv_unit_bytes: int
    kv_cap: int
    num_state_rows: int
    state_row_bytes: int
    max_active: int
    ring_entries: int = RUNG3_RING_VERIFY_ENTRIES
    reference_model: Inkling2MiniReference | None = None
    extra_metadata: dict[str, Any] = field(default_factory=dict)


def _stream_real_inkling2_weights(
    checkpoint_dir: Path,
    cfg: Inkling2MiniConfig,
    add_persistent_fn: Any,
    expert_meta: dict[str, tuple[int, int]],
) -> int:
    """Stream real ``thinkingmachines/Inkling-2-Mini`` checkpoint tensor-by-tensor (host RAM <= 32 GiB).

    Keeps NVFP4 experts natively packed in 4-bit FP4 + E4M3 scales without ever materializing
    BF16 copies of all 24 expert stacks simultaneously.
    """
    idx = json.loads((checkpoint_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap: dict[str, str] = idx["weight_map"]
    shard_handles: dict[str, Any] = {}
    total_bytes = 0

    def _get_np(key: str) -> np.ndarray:
        shard = wmap[key]
        if shard not in shard_handles:
            shard_handles[shard] = safe_open(str(checkpoint_dir / shard), framework="pt", device="cpu")
        t = shard_handles[shard].get_tensor(key)
        if t.dtype == torch.bfloat16:
            return t.view(torch.uint16).numpy()
        if t.dtype == torch.float8_e4m3fn:
            return t.view(torch.uint8).numpy()
        return t.numpy()

    def _put_bf16(dst: str, key: str) -> None:
        nonlocal total_bytes
        arr = _get_np(key)
        raw = np.ascontiguousarray(arr, dtype=np.uint16).tobytes() if arr.dtype == np.uint16 else f32_to_bf16_u16(arr).tobytes()
        add_persistent_fn(dst, raw)
        total_bytes += len(raw)

    def _put_f32(dst: str, key: str) -> None:
        nonlocal total_bytes
        arr = _get_np(key)
        if arr.dtype == np.uint16:
            # Convert bf16 u16 -> f32
            u32 = arr.astype(np.uint32) << np.uint32(16)
            f32 = u32.view(np.float32)
        else:
            f32 = arr.astype(np.float32, copy=False)
        raw = np.ascontiguousarray(f32, dtype=np.float32).tobytes()
        add_persistent_fn(dst, raw)
        total_bytes += len(raw)

    try:
        _put_bf16("embed.w", "model.llm.embed.weight")
        _put_f32("embed_norm", "model.llm.embed_norm.weight")
        _put_f32("final_norm", "model.llm.norm.weight")
        _put_bf16("unembed.w", "model.llm.unembed.weight")
        _put_f32("output_query", "model.llm.attn_res.output_query")

        # Cross-pass queries packed [4*core_layers, H] prescaled by H^-0.5
        lc = cfg.loop_config
        q_cp = _get_np("model.llm.middle_cycle_cross_pass_queries").astype(np.float32)
        kv_cp = _get_np("model.llm.middle_cycle_cross_pass_kv_queries").astype(np.float32)
        rows_cp: list[np.ndarray] = []
        scale_h = float(cfg.hidden_size) ** -0.5
        for off in range(lc.core_physical_layers):
            rows_cp.extend([q_cp[2 * off] * scale_h, kv_cp[2 * off] * scale_h, kv_cp[2 * off + 1] * scale_h, q_cp[2 * off + 1] * scale_h])
        cp_raw = np.ascontiguousarray(np.stack(rows_cp, axis=0), dtype=np.float32).tobytes()
        add_persistent_fn("cross_pass_queries_all", cp_raw)
        total_bytes += len(cp_raw)

        for l_idx in range(cfg.num_hidden_layers):
            lp = f"L{l_idx}"
            sp = f"model.llm.layers.{l_idx}"
            is_local = cfg.is_local_physical(l_idx)

            if is_local:
                _put_f32(f"{lp}.in_norm.0", f"{sp}.attn_norm.weight")
                if l_idx > 0:
                    _put_f32(f"{lp}.attn_res_q.0", f"model.llm.attn_res.attn_queries.{l_idx - 1}")
            else:
                for si, nname in enumerate(("q_input_norm", "k_input_norm", "v_input_norm")):
                    _put_f32(f"{lp}.in_norm.{si}", f"{sp}.{nname}.weight")
                if l_idx > 0:
                    q_arr = _get_np(f"model.llm.attn_res.attn_queries.{l_idx - 1}").astype(np.float32)
                    q_mat = q_arr.reshape(-1, cfg.hidden_size)
                    for si in range(3):
                        row = q_mat[si if si < q_mat.shape[0] else 0]
                        raw = np.ascontiguousarray(row, dtype=np.float32).tobytes()
                        add_persistent_fn(f"{lp}.attn_res_q.{si}", raw)
                        total_bytes += len(raw)

            _put_f32(f"{lp}.mlp_norm", f"{sp}.mlp_norm.weight")
            _put_f32(f"{lp}.mlp_res_q", f"model.llm.attn_res.mlp_queries.{l_idx}")

            for dst_n, src_n in (
                ("wq_du", "attn.wq_du.weight"),
                ("gate_attn", "attn.gate_attn.weight"),
                ("wk_dv", "attn.wk_dv.weight"),
                ("wv_dv", "attn.wv_dv.weight"),
                ("wo_ud", "attn.wo_ud.weight"),
                ("wr_du", "attn.wr_du.weight"),
                ("attn_sink", "attn.attn_sink_proj.weight"),
                ("rel_proj", "attn.rel_logits_proj.proj"),
                ("attn_sconv", "attn_sconv.weight"),
                ("mlp_sconv", "mlp_sconv.weight"),
                ("router.w", "mlp.gate.weight"),
            ):
                _put_bf16(f"{lp}.{dst_n}", f"{sp}.{src_n}")
            _put_f32(f"{lp}.q_clip_scale", f"{sp}.attn.q_l2_clip.scale")
            _put_f32(f"{lp}.rel_clip_scale", f"{sp}.attn.rel_l2_clip.scale")
            _put_f32(f"{lp}.router.b", f"{sp}.mlp.gate.bias")

            if is_local:
                _put_bf16(f"{lp}.k_sconv_st", f"{sp}.attn.k_sconv.weight")
                _put_bf16(f"{lp}.v_sconv_st", f"{sp}.attn.v_sconv.weight")
            else:
                _put_bf16(f"{lp}.k_sconv_st", f"{sp}.attn.k_sconv.static_w")
                _put_bf16(f"{lp}.v_sconv_st", f"{sp}.attn.v_sconv.static_w")
                _put_bf16(f"{lp}.k_sconv_dyn", f"{sp}.attn.k_sconv.weight_proj")
                _put_bf16(f"{lp}.v_sconv_dyn", f"{sp}.attn.v_sconv.weight_proj")

            if lc.core_start <= l_idx < lc.core_end:
                for stream in ("attn", "k", "v", "mlp"):
                    _put_bf16(f"{lp}.ctrl.{stream}.down", f"{sp}.controllers.{stream}.down_weight")
                    _put_bf16(f"{lp}.ctrl.{stream}.forget", f"{sp}.controllers.{stream}.forget_weight")
                    _put_bf16(f"{lp}.ctrl.{stream}.gain", f"{sp}.controllers.{stream}.gain_weight")

            # Stream experts natively in packed 4-bit NVFP4 or 8-bit MXFP8 (NEVER expand to BF16!)
            w13_key = f"{sp}.mlp.experts.w13_weight"
            w2_key = f"{sp}.mlp.experts.w2_weight"
            w13_np = _get_np(w13_key)
            w13_sc = _get_np(f"{sp}.mlp.experts.w13_weight_scale")
            w2_np = _get_np(w2_key)
            w2_sc = _get_np(f"{sp}.mlp.experts.w2_weight_scale")

            if l_idx in cfg.nvfp4_expert_layers:
                w13_b, w13s_b, k13_pad, _ = _pad_nvfp4_packed_u8(w13_np, w13_sc, cfg.hidden_size)
                w2_b, w2s_b, k2_pad, _ = _pad_nvfp4_packed_u8(w2_np, w2_sc, cfg.intermediate_size)
                w13_amax = _get_np(f"{sp}.mlp.experts.w13_weight_amax").astype(np.float32)
                w13_den = _get_np(f"{sp}.mlp.experts.w13_weight_outer_scale_denominator").astype(np.float32)
                w2_amax = _get_np(f"{sp}.mlp.experts.w2_weight_amax").astype(np.float32)
                w2_den = _get_np(f"{sp}.mlp.experts.w2_weight_outer_scale_denominator").astype(np.float32)
                o13 = np.ascontiguousarray(w13_amax / np.where(w13_den != 0.0, w13_den, 1.0), dtype=np.float32).tobytes()
                o2 = np.ascontiguousarray(w2_amax / np.where(w2_den != 0.0, w2_den, 1.0), dtype=np.float32).tobytes()
                add_persistent_fn(f"{lp}.w13.p", w13_b)
                add_persistent_fn(f"{lp}.w13.s", w13s_b)
                add_persistent_fn(f"{lp}.w13.o", o13)
                add_persistent_fn(f"{lp}.w2.p", w2_b)
                add_persistent_fn(f"{lp}.w2.s", w2s_b)
                add_persistent_fn(f"{lp}.w2.o", o2)
                expert_meta[lp] = (k13_pad, k2_pad)
                total_bytes += len(w13_b) + len(w13s_b) + len(o13) + len(w2_b) + len(w2s_b) + len(o2)
            else:
                # Native MXFP8 layers 20..23 stored cleanly in 8-bit FP8 + UE8M0 scales
                w13_b = np.ascontiguousarray(w13_np, dtype=np.uint8).tobytes()
                w13s_b = np.ascontiguousarray(w13_sc, dtype=np.uint8).tobytes()
                w2_b = np.ascontiguousarray(w2_np, dtype=np.uint8).tobytes()
                w2s_b = np.ascontiguousarray(w2_sc, dtype=np.uint8).tobytes()
                add_persistent_fn(f"{lp}.w13.fp8", w13_b)
                add_persistent_fn(f"{lp}.w13.ue8m0", w13s_b)
                add_persistent_fn(f"{lp}.w2.fp8", w2_b)
                add_persistent_fn(f"{lp}.w2.ue8m0", w2s_b)
                expert_meta[lp] = (align_up(cfg.hidden_size, 128), align_up(cfg.intermediate_size, 128))
                total_bytes += len(w13_b) + len(w13s_b) + len(w2_b) + len(w2s_b)

            del w13_np, w13_sc, w2_np, w2_sc
            gc.collect()
    finally:
        shard_handles.clear()

    return total_bytes


def _tensor_to_bf16_bytes(t: torch.Tensor) -> bytes:
    if t.dtype == torch.bfloat16:
        return np.ascontiguousarray(t.view(torch.uint16).detach().cpu().numpy(), dtype=np.uint16).tobytes()
    return f32_to_bf16_u16(t.detach().cpu().numpy()).tobytes()


def _tensor_to_f32_bytes(t: torch.Tensor) -> bytes:
    if t.dtype == torch.bfloat16:
        arr_u16 = t.view(torch.uint16).detach().cpu().numpy()
        f32 = (arr_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
        return np.ascontiguousarray(f32, dtype=np.float32).tobytes()
    return np.ascontiguousarray(t.detach().cpu().numpy(), dtype=np.float32).tobytes()


def _stream_real_dflash2_weights(
    draft_ckpt: Path,
    cfg: Inkling2MiniConfig,
    add_persistent_fn: Any,
) -> int:
    """Stream all 81 real ``Inkling-2-Mini-DFlash2`` tensors into persistent ``ingot`` allocations."""
    st_path = draft_ckpt / "model.safetensors"
    if not st_path.is_file():
        raise FileNotFoundError(f"DFlash2 checkpoint missing model.safetensors: {st_path}")
    df_cfg = cfg.dflash2_config
    total = 0
    with safe_open(str(st_path), framework="pt", device="cpu") as sf:
        def _bf16(dst: str, key: str) -> None:
            nonlocal total
            raw = _tensor_to_bf16_bytes(sf.get_tensor(key))
            add_persistent_fn(dst, raw)
            total += len(raw)

        def _f32(dst: str, key: str) -> None:
            nonlocal total
            raw = _tensor_to_f32_bytes(sf.get_tensor(key))
            add_persistent_fn(dst, raw)
            total += len(raw)

        _bf16("draft.df.fc", "fc.weight")
        _f32("draft.df.hidden_norm", "hidden_norm.weight")
        _f32("draft.df.norm", "norm.weight")
        _bf16("draft.df.sel_hidden_proj", "candidate_selector.hidden_projection.weight")
        _bf16("draft.df.pred_cb", "candidate_selector.predecessor_codebook")
        _bf16("draft.df.succ_cb", "candidate_selector.successor_codebook")

        for l_idx in range(df_cfg.num_hidden_layers):
            sp = f"layers.{l_idx}"
            dp = f"draft.df.L{l_idx}"
            _f32(f"{dp}.in_norm", f"{sp}.input_layernorm.weight")
            _f32(f"{dp}.post_norm", f"{sp}.post_attention_layernorm.weight")
            _f32(f"{dp}.q_norm", f"{sp}.self_attn.q_norm.weight")
            _f32(f"{dp}.k_norm", f"{sp}.self_attn.k_norm.weight")
            _bf16(f"{dp}.attn_conv.base", f"{sp}.attention_conv.base_kernel")
            _bf16(f"{dp}.attn_conv.proj", f"{sp}.attention_conv.kernel_projection.weight")
            _bf16(f"{dp}.mlp_conv.base", f"{sp}.mlp_conv.base_kernel")
            _bf16(f"{dp}.mlp_conv.proj", f"{sp}.mlp_conv.kernel_projection.weight")
            _bf16(f"{dp}.q_proj", f"{sp}.self_attn.q_proj.weight")
            _bf16(f"{dp}.k_proj", f"{sp}.self_attn.k_proj.weight")
            _bf16(f"{dp}.v_proj", f"{sp}.self_attn.v_proj.weight")
            _bf16(f"{dp}.o_proj", f"{sp}.self_attn.o_proj.weight")
            _bf16(f"{dp}.gate_proj", f"{sp}.mlp.gate_proj.weight")
            _bf16(f"{dp}.up_proj", f"{sp}.mlp.up_proj.weight")
            _bf16(f"{dp}.down_proj", f"{sp}.mlp.down_proj.weight")
    return total


def _fold_mtp_recurrent_head(
    unembed_w: torch.Tensor,      # [V, H]
    hidden_out_w: torch.Tensor,   # [H, R]
    hidden_out_b: torch.Tensor,   # [H]
    *,
    chunk: int = 8192,
) -> tuple[bytes, bytes]:
    """Fold ``unembed @ hidden_out`` in FP64 -> BF16 ``[V, R]`` + FP32 bias ``[V]``.

    Matches Hyperflare ``dspark_weights.py:fold_recurrent_head`` 1:1 while cutting
    Markov step DRAM reads by 9x (103 MB vs 926 MB per step on Inkling-2-Mini).
    """
    v_size = int(unembed_w.shape[0])
    m_rank = int(hidden_out_w.shape[1])
    folded_w = torch.empty((v_size, m_rank), dtype=torch.bfloat16)
    folded_b = torch.empty((v_size,), dtype=torch.float32)
    proj64 = hidden_out_w.detach().cpu().to(torch.float64)
    bias64 = hidden_out_b.detach().cpu().to(torch.float64)
    for start in range(0, v_size, chunk):
        end = min(start + chunk, v_size)
        u_chunk = unembed_w[start:end].detach().cpu().to(torch.float64)
        folded_w[start:end] = (u_chunk @ proj64).to(torch.bfloat16)
        folded_b[start:end] = (u_chunk @ bias64).to(torch.bfloat16).to(torch.float32)
    return _tensor_to_bf16_bytes(folded_w), _tensor_to_f32_bytes(folded_b)


def _stream_real_mtp_weights(
    checkpoint_dir: Path,
    cfg: Inkling2MiniConfig,
    add_persistent_fn: Any,
) -> int:
    """Stream all 54 real ``mtp.safetensors`` (3-layer DSpark + Markov head) tensors.

    Applies Hyperflare ``dspark_weights.py`` exact preprocessing:
    - ``alpha = fuse_weight.float().softmax(-1).bfloat16()``
    - ``folded_head, folded_bias = fold_recurrent_head(unembed, hidden_out.weight, hidden_out.bias)``
    """
    st_path = checkpoint_dir / "mtp.safetensors"
    if not st_path.is_file():
        raise FileNotFoundError(f"Inkling-2-Mini checkpoint missing mtp.safetensors: {st_path}")
    mtp_cfg = cfg.mtp_config
    total = 0

    idx = json.loads((checkpoint_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    unembed_shard = idx["weight_map"]["model.llm.unembed.weight"]
    with safe_open(str(checkpoint_dir / unembed_shard), framework="pt", device="cpu") as u_sf:
        unembed_t = u_sf.get_tensor("model.llm.unembed.weight")

    with safe_open(str(st_path), framework="pt", device="cpu") as sf:
        def _bf16(dst: str, key: str) -> None:
            nonlocal total
            raw = _tensor_to_bf16_bytes(sf.get_tensor(key))
            add_persistent_fn(dst, raw)
            total += len(raw)

        def _f32(dst: str, key: str) -> None:
            nonlocal total
            raw = _tensor_to_f32_bytes(sf.get_tensor(key))
            add_persistent_fn(dst, raw)
            total += len(raw)

        # Hyperflare dspark_weights.py:165: alpha = fuse.float().softmax(-1).bfloat16()
        fuse_raw = sf.get_tensor("fuse_weight")
        fuse_alpha = torch.softmax(fuse_raw.float(), dim=-1).to(torch.bfloat16)
        alpha_bytes = _tensor_to_f32_bytes(fuse_alpha)
        add_persistent_fn("draft.mtp.fuse_weight", alpha_bytes)
        total += len(alpha_bytes)

        _bf16("draft.mtp.mask_embed", "mask_embed")
        _f32("draft.mtp.norm", "norm.weight")
        _f32("draft.mtp.markov_dflare_norm", "markov_head.dflare_norm.weight")
        _bf16("draft.mtp.markov_w1", "markov_head.markov_w1.weight")
        _bf16("draft.mtp.rnn_proj_w", "markov_head.rnn_proj.weight")
        _f32("draft.mtp.rnn_proj_b", "markov_head.rnn_proj.bias")

        folded_w_bytes, folded_b_bytes = _fold_mtp_recurrent_head(
            unembed_t,
            sf.get_tensor("markov_head.hidden_out.weight"),
            sf.get_tensor("markov_head.hidden_out.bias"),
        )
        add_persistent_fn("draft.mtp.folded_head", folded_w_bytes)
        add_persistent_fn("draft.mtp.folded_bias", folded_b_bytes)
        total += len(folded_w_bytes) + len(folded_b_bytes)

        for l_idx in range(mtp_cfg.num_hidden_layers):
            sp = f"layers.{l_idx}"
            dp = f"draft.mtp.L{l_idx}"
            _f32(f"{dp}.dflare_norm", f"{sp}.dflare_norm.weight")
            _f32(f"{dp}.in_norm", f"{sp}.input_layernorm.weight")
            _f32(f"{dp}.post_norm", f"{sp}.post_attention_layernorm.weight")
            _f32(f"{dp}.q_norm", f"{sp}.self_attn.q_norm.weight")
            _f32(f"{dp}.k_norm", f"{sp}.self_attn.k_norm.weight")
            _f32(f"{dp}.k_norm_ctx", f"{sp}.self_attn.k_norm_ctx.weight")
            _bf16(f"{dp}.q_proj", f"{sp}.self_attn.q_proj.weight")
            _bf16(f"{dp}.k_proj", f"{sp}.self_attn.k_proj.weight")
            _bf16(f"{dp}.v_proj", f"{sp}.self_attn.v_proj.weight")
            _bf16(f"{dp}.k_proj_ctx", f"{sp}.self_attn.k_proj_ctx.weight")
            _bf16(f"{dp}.v_proj_ctx", f"{sp}.self_attn.v_proj_ctx.weight")
            _bf16(f"{dp}.o_proj", f"{sp}.self_attn.o_proj.weight")
            _bf16(f"{dp}.gate_proj", f"{sp}.mlp.gate_proj.weight")
            _bf16(f"{dp}.up_proj", f"{sp}.mlp.up_proj.weight")
            _bf16(f"{dp}.down_proj", f"{sp}.mlp.down_proj.weight")
    del unembed_t
    return total


def _pack_synthetic_dflash2_weights(
    w: DFlash2Weights,
    add_persistent_fn: Any,
) -> int:
    total = 0

    def _bf16(dst: str, t: torch.Tensor) -> None:
        nonlocal total
        raw = _tensor_to_bf16_bytes(t)
        add_persistent_fn(dst, raw)
        total += len(raw)

    def _f32(dst: str, t: torch.Tensor) -> None:
        nonlocal total
        raw = _tensor_to_f32_bytes(t)
        add_persistent_fn(dst, raw)
        total += len(raw)

    _bf16("draft.df.fc", w.fc_weight)
    _f32("draft.df.hidden_norm", w.hidden_norm)
    _f32("draft.df.norm", w.norm)
    _bf16("draft.df.sel_hidden_proj", w.selector_hidden_proj)
    _bf16("draft.df.pred_cb", w.predecessor_codebook)
    _bf16("draft.df.succ_cb", w.successor_codebook)

    for l_idx, lw in enumerate(w.layers):
        dp = f"draft.df.L{l_idx}"
        _f32(f"{dp}.in_norm", lw.input_layernorm)
        _f32(f"{dp}.post_norm", lw.post_attention_layernorm)
        _f32(f"{dp}.q_norm", lw.q_norm)
        _f32(f"{dp}.k_norm", lw.k_norm)
        _bf16(f"{dp}.attn_conv.base", lw.attention_conv.base_kernel)
        _bf16(f"{dp}.attn_conv.proj", lw.attention_conv.kernel_projection)
        _bf16(f"{dp}.mlp_conv.base", lw.mlp_conv.base_kernel)
        _bf16(f"{dp}.mlp_conv.proj", lw.mlp_conv.kernel_projection)
        _bf16(f"{dp}.q_proj", lw.q_proj)
        _bf16(f"{dp}.k_proj", lw.k_proj)
        _bf16(f"{dp}.v_proj", lw.v_proj)
        _bf16(f"{dp}.o_proj", lw.o_proj)
        _bf16(f"{dp}.gate_proj", lw.gate_proj)
        _bf16(f"{dp}.up_proj", lw.up_proj)
        _bf16(f"{dp}.down_proj", lw.down_proj)
    return total


def _pack_synthetic_mtp_weights(
    w: Inkling2MtpWeights,
    unembed_w: torch.Tensor,
    add_persistent_fn: Any,
) -> int:
    total = 0

    def _bf16(dst: str, t: torch.Tensor) -> None:
        nonlocal total
        raw = _tensor_to_bf16_bytes(t)
        add_persistent_fn(dst, raw)
        total += len(raw)

    def _f32(dst: str, t: torch.Tensor) -> None:
        nonlocal total
        raw = _tensor_to_f32_bytes(t)
        add_persistent_fn(dst, raw)
        total += len(raw)

    fuse_alpha = torch.softmax(w.fuse_weight.float(), dim=-1).to(torch.bfloat16)
    _f32("draft.mtp.fuse_weight", fuse_alpha)
    _bf16("draft.mtp.mask_embed", w.mask_embed)
    _f32("draft.mtp.norm", w.norm)
    _f32("draft.mtp.markov_dflare_norm", w.markov_dflare_norm)
    _bf16("draft.mtp.markov_w1", w.markov_w1)
    _bf16("draft.mtp.rnn_proj_w", w.rnn_proj_weight)
    _f32("draft.mtp.rnn_proj_b", w.rnn_proj_bias)

    folded_w_bytes, folded_b_bytes = _fold_mtp_recurrent_head(
        unembed_w, w.hidden_out_weight, w.hidden_out_bias
    )
    add_persistent_fn("draft.mtp.folded_head", folded_w_bytes)
    add_persistent_fn("draft.mtp.folded_bias", folded_b_bytes)
    total += len(folded_w_bytes) + len(folded_b_bytes)

    for l_idx, lw in enumerate(w.layers):
        dp = f"draft.mtp.L{l_idx}"
        _f32(f"{dp}.dflare_norm", lw.dflare_norm)
        _f32(f"{dp}.in_norm", lw.input_layernorm)
        _f32(f"{dp}.post_norm", lw.post_attention_layernorm)
        _f32(f"{dp}.q_norm", lw.q_norm)
        _f32(f"{dp}.k_norm", lw.k_norm)
        _f32(f"{dp}.k_norm_ctx", lw.k_norm_ctx)
        _bf16(f"{dp}.q_proj", lw.q_proj)
        _bf16(f"{dp}.k_proj", lw.k_proj)
        _bf16(f"{dp}.v_proj", lw.v_proj)
        _bf16(f"{dp}.k_proj_ctx", lw.k_proj_ctx)
        _bf16(f"{dp}.v_proj_ctx", lw.v_proj_ctx)
        _bf16(f"{dp}.o_proj", lw.o_proj)
        _bf16(f"{dp}.gate_proj", lw.gate_proj)
        _bf16(f"{dp}.up_proj", lw.up_proj)
        _bf16(f"{dp}.down_proj", lw.down_proj)
    return total


def _build_inkling2_draft_ctx_write_ops(
    *,
    spec_mode: str,
    m: int,
    cfg: Inkling2MiniConfig,
    alloc_ids: dict[str, int],
    param_arena: _ParamArena,
    pso_map: dict[str, int],
    scratch_layout: dict[str, int],
    draft_kv_caps: list[int],
    use_accepted_count: bool = False,
) -> list[dict[str, Any]]:
    """Write committed target tap features into persistent per-layer draft KV caches.

    Mirrors Hyperflare ``PreparedContext`` (``dspark.py:33-78``) for MTP and SGLang
    DFlash2 sliding-window context caching so draft attention sees full committed history.
    """
    ops: list[dict[str, Any]] = []
    h = cfg.hidden_size
    param_aid = alloc_ids["params.table"]
    scratch_aid = alloc_ids["scratch_arena"]

    def _p(key: str, raw: bytes) -> tuple[int, int]:
        return param_aid, param_arena.add(key, raw)

    def _gemv(
        w_key: str,
        a_off: int,
        c_off: int,
        n_out: int,
        k_in: int,
        rows: int,
        *,
        barrier: int = 2,
    ) -> None:
        gp_aid, gp_off = _p(f"dctx_{rows}_{n_out}_{k_in}", _pack_ink2_gemm_params(rows, n_out, k_in, k_in, k_in, n_out))
        if rows >= 2:
            pso_name = "ink2_gemm_smallm_bf16_bf16"
            grid = ((n_out + 3) // 4, (rows + 7) // 8, 1)
        else:
            pso_name = "ink2_gemv_bf16_bf16"
            grid = ((n_out + 3) // 4, rows, 1)
        ops.append(
            _dispatch_op(
                pso_map[pso_name],
                grid,
                (128, 1, 1),
                [
                    (0, scratch_aid, a_off),
                    (1, alloc_ids[w_key], 0),
                    (2, scratch_aid, c_off),
                    (3, gp_aid, gp_off),
                ],
                barrier_before=barrier,
            )
        )

    use_acc_i = 1 if use_accepted_count else 0
    if spec_mode == "mtp":
        mtp_cfg = cfg.mtp_config
        hkv = mtp_cfg.num_key_value_heads
        hd = mtp_cfg.head_dim
        kv_dim = hkv * hd
        num_taps = len(mtp_cfg.target_layer_ids)
        for l_idx in range(mtp_cfg.num_hidden_layers):
            dp = f"draft.mtp.L{l_idx}"
            mix_aid, mix_off = _p(
                f"mtp_ctxmix_{l_idx}_{m}_{h}_{num_taps}",
                _pack_ink2_mtp_mix_params(
                    h=h, num_taps=num_taps, fuse_row=l_idx, blk=m, eps=mtp_cfg.rms_norm_eps, vocab_size=cfg.vocab_size
                ),
            )
            ops.append(
                _dispatch_op(
                    pso_map["ink2_mtp_mix_taps_bf16"],
                    (m, 1, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["spec_cand_taps"]),
                        (1, alloc_ids["draft.mtp.fuse_weight"], 0),
                        (2, alloc_ids[f"{dp}.dflare_norm"], 0),
                        (3, scratch_aid, scratch_layout["draft_ctx_proj"]),
                        (4, mix_aid, mix_off),
                    ],
                    barrier_before=2,
                )
            )
            _gemv(f"{dp}.k_proj_ctx", scratch_layout["draft_ctx_proj"], scratch_layout["draft_k_ctx"], kv_dim, h, m, barrier=2)
            _gemv(f"{dp}.v_proj_ctx", scratch_layout["draft_ctx_proj"], scratch_layout["draft_v_ctx"], kv_dim, h, m, barrier=0)
            kw_aid, kw_off = _p(
                f"mtp_kvw_{l_idx}_{m}_{hkv}_{hd}_{draft_kv_caps[l_idx]}_{use_acc_i}",
                _pack_ink2_draft_attn_params(
                    blk=m,
                    ctx_len=0,
                    hq=mtp_cfg.num_attention_heads,
                    hkv=hkv,
                    d=hd,
                    eps=mtp_cfg.rms_norm_eps,
                    rope_theta=mtp_cfg.rope_theta,
                    h=h,
                    kv_cap=draft_kv_caps[l_idx],
                    window=mtp_cfg.sliding_window_size if l_idx in mtp_cfg.local_layer_ids else 0,
                    use_accepted_count=use_acc_i,
                    num_taps=num_taps,
                ),
            )
            ops.append(
                _dispatch_op(
                    pso_map["ink2_draft_kv_write_bf16"],
                    (hkv, m, 1),
                    (64, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["draft_k_ctx"]),
                        (1, scratch_aid, scratch_layout["draft_v_ctx"]),
                        (2, alloc_ids[f"{dp}.k_norm_ctx"], 0),
                        (3, alloc_ids["abi.input_positions"], 0),
                        (4, alloc_ids["ring.accepted_count"], 0),
                        (5, alloc_ids[f"draft.kv.L{l_idx}.k"], 0),
                        (6, alloc_ids[f"draft.kv.L{l_idx}.v"], 0),
                        (7, kw_aid, kw_off),
                    ],
                    barrier_before=2,
                )
            )
    elif spec_mode == "dflash2":
        df_cfg = cfg.dflash2_config
        hkv = df_cfg.num_key_value_heads
        hd = df_cfg.head_dim
        kv_dim = hkv * hd
        num_taps = len(df_cfg.target_layer_ids)
        cat_aid, cat_off = _p(
            f"df2_cat_{m}_{h}_{num_taps}",
            _pack_ink2_draft_attn_params(
                blk=m,
                ctx_len=0,
                hq=df_cfg.num_attention_heads,
                hkv=hkv,
                d=hd,
                eps=df_cfg.rms_norm_eps,
                rope_theta=df_cfg.rope_theta,
                h=h,
                num_taps=num_taps,
            ),
        )
        ops.append(
            _dispatch_op(
                pso_map["ink2_df2_concat_taps_batch_bf16"],
                ((num_taps * h + 255) // 256, m, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["spec_cand_taps"]),
                    (1, scratch_aid, scratch_layout["draft_ctx_taps_flat"]),
                    (2, cat_aid, cat_off),
                ],
                barrier_before=2,
            )
        )
        _gemv("draft.df.fc", scratch_layout["draft_ctx_taps_flat"], scratch_layout["draft_ctx_raw"], h, num_taps * h, m, barrier=2)
        rms_m_aid, rms_m_off = _p(f"df_ctx_rms_{m}_{h}", grain.pack_rmsnorm_params(m, h, h, h, df_cfg.rms_norm_eps, h))
        ops.append(
            _dispatch_op(
                pso_map["rmsnorm_bf16"],
                (m, 1, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["draft_ctx_raw"]),
                    (1, alloc_ids["draft.df.hidden_norm"], 0),
                    (2, scratch_aid, scratch_layout["draft_ctx_proj"]),
                    (3, rms_m_aid, rms_m_off),
                ],
                barrier_before=2,
            )
        )
        for l_idx in range(df_cfg.num_hidden_layers):
            dp = f"draft.df.L{l_idx}"
            _gemv(f"{dp}.k_proj", scratch_layout["draft_ctx_proj"], scratch_layout["draft_k_ctx"], kv_dim, h, m, barrier=2)
            _gemv(f"{dp}.v_proj", scratch_layout["draft_ctx_proj"], scratch_layout["draft_v_ctx"], kv_dim, h, m, barrier=0)
            kw_aid, kw_off = _p(
                f"df2_kvw_{l_idx}_{m}_{hkv}_{hd}_{draft_kv_caps[l_idx]}_{use_acc_i}",
                _pack_ink2_draft_attn_params(
                    blk=m,
                    ctx_len=0,
                    hq=df_cfg.num_attention_heads,
                    hkv=hkv,
                    d=hd,
                    eps=df_cfg.rms_norm_eps,
                    rope_theta=df_cfg.rope_theta,
                    h=h,
                    kv_cap=draft_kv_caps[l_idx],
                    window=df_cfg.sliding_window,
                    use_accepted_count=use_acc_i,
                    num_taps=num_taps,
                ),
            )
            ops.append(
                _dispatch_op(
                    pso_map["ink2_draft_kv_write_bf16"],
                    (hkv, m, 1),
                    (64, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["draft_k_ctx"]),
                        (1, scratch_aid, scratch_layout["draft_v_ctx"]),
                        (2, alloc_ids[f"{dp}.k_norm"], 0),
                        (3, alloc_ids["abi.input_positions"], 0),
                        (4, alloc_ids["ring.accepted_count"], 0),
                        (5, alloc_ids[f"draft.kv.L{l_idx}.k"], 0),
                        (6, alloc_ids[f"draft.kv.L{l_idx}.v"], 0),
                        (7, kw_aid, kw_off),
                    ],
                    barrier_before=2,
                )
            )
    return ops


def _build_inkling2_dflash2_draft_ops(
    *,
    cfg: Inkling2MiniConfig,
    alloc_ids: dict[str, int],
    param_arena: _ParamArena,
    pso_map: dict[str, int],
    scratch_layout: dict[str, int],
    draft_kv_caps: list[int],
) -> list[dict[str, Any]]:
    """Build real GPU DFlash2 forward ops (embed_norm_mask + 5 full-context layers + selector)."""
    ops: list[dict[str, Any]] = []
    df_cfg = cfg.dflash2_config
    blk = RUNG3_VERIFY_WIDTH
    k_drafts = RUNG3_MAX_DRAFT_TOKENS
    h = cfg.hidden_size
    hq = df_cfg.num_attention_heads
    hkv = df_cfg.num_key_value_heads
    hd = df_cfg.head_dim
    q_dim = hq * hd
    kv_dim = hkv * hd
    i_dim = df_cfg.intermediate_size
    conv_proj_dim = 2 * df_cfg.conv_kernel_size * (h // df_cfg.conv_group_size)
    v_size = cfg.vocab_size

    param_aid = alloc_ids["params.table"]
    scratch_aid = alloc_ids["scratch_arena"]

    def _p(key: str, raw: bytes) -> tuple[int, int]:
        return param_aid, param_arena.add(key, raw)

    def _gemv(
        w_key: str,
        a_off: int,
        c_off: int,
        n_out: int,
        k_in: int,
        rows: int,
        *,
        out_bf16: bool = True,
        barrier: int = 2,
    ) -> None:
        gp_aid, gp_off = _p(f"dfg_{rows}_{n_out}_{k_in}", _pack_ink2_gemm_params(rows, n_out, k_in, k_in, k_in, n_out))
        if rows >= 2:
            pso_name = "ink2_gemm_smallm_bf16_bf16" if out_bf16 else "ink2_gemm_smallm_bf16_f32"
            grid = ((n_out + 3) // 4, (rows + 7) // 8, 1)
        else:
            pso_name = "ink2_gemv_bf16_bf16" if out_bf16 else "ink2_gemv_bf16_f32"
            grid = ((n_out + 3) // 4, rows, 1)
        ops.append(
            _dispatch_op(
                pso_map[pso_name],
                grid,
                (128, 1, 1),
                [
                    (0, scratch_aid, a_off),
                    (1, alloc_ids[w_key], 0),
                    (2, scratch_aid, c_off),
                    (3, gp_aid, gp_off),
                ],
                barrier_before=barrier,
            )
        )

    df_p_aid, df_p_off = _p(
        f"df2_p_{h}_{v_size}_{df_cfg.mask_token_id}",
        grain.pack_dflash2_params(
            1,
            block_size=blk,
            h=h,
            num_target_layers=1,
            vocab_size=v_size,
            valid_vocab_size=cfg.unpadded_vocab_size,
            selector_rank=df_cfg.selector_rank,
            selector_top_k=df_cfg.selector_top_k,
            final_logit_softcapping=df_cfg.final_logit_softcapping,
            softcap_after_correction=1 if df_cfg.selector_softcap_mode == "after_correction" else 0,
            mask_token_id=df_cfg.mask_token_id,
            eps=df_cfg.rms_norm_eps,
            in_stride=h,
            out_stride=h,
            logits_stride=v_size,
        ),
    )

    # 1. Draft block embeddings [tok_0, MASK, ..., MASK] + MANDATORY target embed_norm!
    ops.append(
        _dispatch_op(
            pso_map["dflash2_embed_norm_mask_bf16"],
            (blk, 1, 1),
            (256, 1, 1),
            [
                (0, alloc_ids["embed.w"], 0),
                (1, alloc_ids["abi.input_token_ids"], 0),
                (2, alloc_ids["embed_norm"], 0),
                (3, scratch_aid, scratch_layout["draft_hidden"]),
                (4, df_p_aid, df_p_off),
            ],
            barrier_before=2,
        )
    )

    rms_blk_aid, rms_blk_off = _p(f"df_rms_{blk}_{h}", grain.pack_rmsnorm_params(blk, h, h, h, df_cfg.rms_norm_eps, h))
    add2_aid, add2_off = _p(f"df_add2_{blk}_{h}", _pack_ink2_gemm_params(blk, 2, h, h, h, h))
    swiglu_aid, swiglu_off = _p(f"df_swi_{blk}_{i_dim}", _pack_ink2_gemm_params(blk, 1, i_dim, i_dim, i_dim, i_dim))

    # 2. 5 real DFlash2 sliding-window transformer layers attending to full committed draft KV cache + block
    for l_idx in range(df_cfg.num_hidden_layers):
        dp = f"draft.df.L{l_idx}"
        da_s0_aid, da_s0_off = _p(
            f"df_da_s0_{l_idx}_{blk}_{hq}_{hkv}_{hd}_{h}_{df_cfg.conv_kernel_size}_{df_cfg.conv_group_size}_{draft_kv_caps[l_idx]}",
            _pack_ink2_draft_attn_params(
                blk=blk, ctx_len=0, hq=hq, hkv=hkv, d=hd, eps=df_cfg.rms_norm_eps,
                rope_theta=df_cfg.rope_theta, h=h, conv_k=df_cfg.conv_kernel_size, conv_g=df_cfg.conv_group_size,
                side=0, kv_cap=draft_kv_caps[l_idx], window=df_cfg.sliding_window,
            ),
        )
        da_s1_aid, da_s1_off = _p(
            f"df_da_s1_{l_idx}_{blk}_{hq}_{hkv}_{hd}_{h}_{df_cfg.conv_kernel_size}_{df_cfg.conv_group_size}_{draft_kv_caps[l_idx]}",
            _pack_ink2_draft_attn_params(
                blk=blk, ctx_len=0, hq=hq, hkv=hkv, d=hd, eps=df_cfg.rms_norm_eps,
                rope_theta=df_cfg.rope_theta, h=h, conv_k=df_cfg.conv_kernel_size, conv_g=df_cfg.conv_group_size,
                side=1, kv_cap=draft_kv_caps[l_idx], window=df_cfg.sliding_window,
            ),
        )
        ops.append(
            _dispatch_op(
                pso_map["rmsnorm_bf16"],
                (blk, 1, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["draft_hidden"]),
                    (1, alloc_ids[f"{dp}.in_norm"], 0),
                    (2, scratch_aid, scratch_layout["draft_normed"]),
                    (3, rms_blk_aid, rms_blk_off),
                ],
                barrier_before=2,
            )
        )
        _gemv(f"{dp}.attn_conv.proj", scratch_layout["draft_normed"], scratch_layout["draft_conv_coeffs"], conv_proj_dim, h, blk, barrier=2)
        ops.append(
            _dispatch_op(
                pso_map["ink2_df2_grouped_conv_bf16"],
                ((h + 255) // 256, blk, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["draft_normed"]),
                    (1, alloc_ids[f"{dp}.attn_conv.base"], 0),
                    (2, scratch_aid, scratch_layout["draft_conv_coeffs"]),
                    (3, scratch_aid, scratch_layout["draft_conv_in"]),
                    (4, da_s0_aid, da_s0_off),
                ],
                barrier_before=2,
            )
        )
        _gemv(f"{dp}.q_proj", scratch_layout["draft_conv_in"], scratch_layout["draft_q"], q_dim, h, blk, barrier=2)
        _gemv(f"{dp}.k_proj", scratch_layout["draft_conv_in"], scratch_layout["draft_k_blk"], kv_dim, h, blk, barrier=0)
        _gemv(f"{dp}.v_proj", scratch_layout["draft_conv_in"], scratch_layout["draft_v_blk"], kv_dim, h, blk, barrier=0)

        ops.append(
            _dispatch_op(
                pso_map["ink2_draft_qk_norm_rope_blk_bf16"],
                (hq, blk, 1),
                (64, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["draft_q"]),
                    (1, scratch_aid, scratch_layout["draft_k_blk"]),
                    (2, alloc_ids[f"{dp}.q_norm"], 0),
                    (3, alloc_ids[f"{dp}.k_norm"], 0),
                    (4, alloc_ids["ring.base_positions"], 0),
                    (5, da_s0_aid, da_s0_off),
                ],
                barrier_before=2,
            )
        )
        ops.append(
            _dispatch_op(
                pso_map["ink2_draft_block_attn_cached_bf16"],
                (hq, blk, 1),
                (64, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["draft_q"]),
                    (1, alloc_ids[f"draft.kv.L{l_idx}.k"], 0),
                    (2, alloc_ids[f"draft.kv.L{l_idx}.v"], 0),
                    (3, scratch_aid, scratch_layout["draft_k_blk"]),
                    (4, scratch_aid, scratch_layout["draft_v_blk"]),
                    (5, alloc_ids["ring.base_positions"], 0),
                    (6, scratch_aid, scratch_layout["draft_attn_out"]),
                    (7, da_s0_aid, da_s0_off),
                ],
                barrier_before=2,
            )
        )
        _gemv(f"{dp}.o_proj", scratch_layout["draft_attn_out"], scratch_layout["draft_proj_out"], h, q_dim, blk, barrier=2)
        ops.append(
            _dispatch_op(
                pso_map["ink2_df2_grouped_conv_bf16"],
                ((h + 255) // 256, blk, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["draft_proj_out"]),
                    (1, alloc_ids[f"{dp}.attn_conv.base"], 0),
                    (2, scratch_aid, scratch_layout["draft_conv_coeffs"]),
                    (3, scratch_aid, scratch_layout["draft_conv_out"]),
                    (4, da_s1_aid, da_s1_off),
                ],
                barrier_before=2,
            )
        )
        ops.append(
            _dispatch_op(
                pso_map["ink2_add3_bf16"],
                ((h + 255) // 256, blk, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["draft_hidden"]),
                    (1, scratch_aid, scratch_layout["draft_conv_out"]),
                    (2, scratch_aid, scratch_layout["draft_conv_out"]),
                    (3, scratch_aid, scratch_layout["draft_hidden"]),
                    (4, add2_aid, add2_off),
                ],
                barrier_before=2,
            )
        )

        # Post-attention norm + grouped conv + SwiGLU MLP + post grouped conv + residual
        ops.append(
            _dispatch_op(
                pso_map["rmsnorm_bf16"],
                (blk, 1, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["draft_hidden"]),
                    (1, alloc_ids[f"{dp}.post_norm"], 0),
                    (2, scratch_aid, scratch_layout["draft_normed"]),
                    (3, rms_blk_aid, rms_blk_off),
                ],
                barrier_before=2,
            )
        )
        _gemv(f"{dp}.mlp_conv.proj", scratch_layout["draft_normed"], scratch_layout["draft_conv_coeffs"], conv_proj_dim, h, blk, barrier=2)
        ops.append(
            _dispatch_op(
                pso_map["ink2_df2_grouped_conv_bf16"],
                ((h + 255) // 256, blk, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["draft_normed"]),
                    (1, alloc_ids[f"{dp}.mlp_conv.base"], 0),
                    (2, scratch_aid, scratch_layout["draft_conv_coeffs"]),
                    (3, scratch_aid, scratch_layout["draft_conv_in"]),
                    (4, da_s0_aid, da_s0_off),
                ],
                barrier_before=2,
            )
        )
        _gemv(f"{dp}.gate_proj", scratch_layout["draft_conv_in"], scratch_layout["draft_gate_f32"], i_dim, h, blk, out_bf16=False, barrier=2)
        _gemv(f"{dp}.up_proj", scratch_layout["draft_conv_in"], scratch_layout["draft_up_f32"], i_dim, h, blk, out_bf16=False, barrier=0)
        ops.append(
            _dispatch_op(
                pso_map["ink2_swiglu_f32_to_bf16"],
                ((i_dim + 255) // 256, blk, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["draft_gate_f32"]),
                    (1, scratch_aid, scratch_layout["draft_up_f32"]),
                    (2, scratch_aid, scratch_layout["draft_mlp_act"]),
                    (3, swiglu_aid, swiglu_off),
                ],
                barrier_before=2,
            )
        )
        _gemv(f"{dp}.down_proj", scratch_layout["draft_mlp_act"], scratch_layout["draft_proj_out"], h, i_dim, blk, barrier=2)
        ops.append(
            _dispatch_op(
                pso_map["ink2_df2_grouped_conv_bf16"],
                ((h + 255) // 256, blk, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["draft_proj_out"]),
                    (1, alloc_ids[f"{dp}.mlp_conv.base"], 0),
                    (2, scratch_aid, scratch_layout["draft_conv_coeffs"]),
                    (3, scratch_aid, scratch_layout["draft_conv_out"]),
                    (4, da_s1_aid, da_s1_off),
                ],
                barrier_before=2,
            )
        )
        ops.append(
            _dispatch_op(
                pso_map["ink2_add3_bf16"],
                ((h + 255) // 256, blk, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["draft_hidden"]),
                    (1, scratch_aid, scratch_layout["draft_conv_out"]),
                    (2, scratch_aid, scratch_layout["draft_conv_out"]),
                    (3, scratch_aid, scratch_layout["draft_hidden"]),
                    (4, add2_aid, add2_off),
                ],
                barrier_before=2,
            )
        )

    # 3. Final norm + shared target lm_head + shortlist selector with after_correction softcap(30) & valid_vocab
    ops.append(
        _dispatch_op(
            pso_map["rmsnorm_bf16"],
            (blk, 1, 1),
            (256, 1, 1),
            [
                (0, scratch_aid, scratch_layout["draft_hidden"]),
                (1, alloc_ids["draft.df.norm"], 0),
                (2, scratch_aid, scratch_layout["draft_normed"]),
                (3, rms_blk_aid, rms_blk_off),
            ],
            barrier_before=2,
        )
    )
    row1_off = scratch_layout["draft_normed"] + h * 2
    _gemv("unembed.w", row1_off, scratch_layout["draft_logits_f32"], v_size, h, k_drafts, out_bf16=False, barrier=2)
    _gemv("draft.df.sel_hidden_proj", row1_off, scratch_layout["draft_sel_feats_f32"], df_cfg.selector_rank, h, k_drafts, out_bf16=False, barrier=0)

    sel_aid, sel_off = _p(
        f"df2_sel_{k_drafts}_{v_size}_{cfg.unpadded_vocab_size}_{df_cfg.selector_rank}_{df_cfg.selector_top_k}",
        _pack_ink2_df2_select_params(
            k=k_drafts,
            v=v_size,
            valid_v=cfg.unpadded_vocab_size,
            selector_rank=df_cfg.selector_rank,
            selector_top_k=df_cfg.selector_top_k,
            softcap=df_cfg.final_logit_softcapping,
            softcap_after_corr=1 if df_cfg.selector_softcap_mode == "after_correction" else 0,
        ),
    )
    ops.append(
        _dispatch_op(
            pso_map["ink2_dflash2_select_drafts_f32"],
            (1, 1, 1),
            (256, 1, 1),
            [
                (0, scratch_aid, scratch_layout["draft_logits_f32"]),
                (1, scratch_aid, scratch_layout["draft_sel_feats_f32"]),
                (2, alloc_ids["draft.df.pred_cb"], 0),
                (3, alloc_ids["draft.df.succ_cb"], 0),
                (4, alloc_ids["ring.draft_counts"], 0),
                (5, alloc_ids["ring.base_positions"], 0),
                (6, alloc_ids["ring.verify_params"], 0),
                (7, alloc_ids["abi.input_token_ids"], 0),
                (8, alloc_ids["abi.input_positions"], 0),
                (9, alloc_ids["ring.draft_tokens"], 0),
                (10, alloc_ids["ring.draft_probs"], 0),
                (11, sel_aid, sel_off),
            ],
            barrier_before=2,
        )
    )
    return ops


def _build_inkling2_mtp_draft_ops(
    *,
    cfg: Inkling2MiniConfig,
    alloc_ids: dict[str, int],
    param_arena: _ParamArena,
    pso_map: dict[str, int],
    scratch_layout: dict[str, int],
    draft_kv_caps: list[int],
) -> list[dict[str, Any]]:
    """Build real GPU 3-layer DSpark/MTP forward + folded Markov rnn_hidden head ops (K = 7)."""
    ops: list[dict[str, Any]] = []
    mtp_cfg = cfg.mtp_config
    blk = RUNG3_VERIFY_WIDTH
    k_drafts = RUNG3_MAX_DRAFT_TOKENS
    h = cfg.hidden_size
    hq = mtp_cfg.num_attention_heads
    hkv = mtp_cfg.num_key_value_heads
    hd = mtp_cfg.head_dim
    q_dim = hq * hd
    kv_dim = hkv * hd
    i_dim = mtp_cfg.intermediate_size
    m_rank = mtp_cfg.markov_rank
    num_taps = len(mtp_cfg.target_layer_ids)
    v_size = cfg.vocab_size

    param_aid = alloc_ids["params.table"]
    scratch_aid = alloc_ids["scratch_arena"]

    def _p(key: str, raw: bytes) -> tuple[int, int]:
        return param_aid, param_arena.add(key, raw)

    def _gemv(
        w_key: str,
        a_off: int,
        c_off: int,
        n_out: int,
        k_in: int,
        rows: int,
        *,
        out_bf16: bool = True,
        barrier: int = 2,
    ) -> None:
        gp_aid, gp_off = _p(f"mtpg_{rows}_{n_out}_{k_in}", _pack_ink2_gemm_params(rows, n_out, k_in, k_in, k_in, n_out))
        if rows >= 2:
            pso_name = "ink2_gemm_smallm_bf16_bf16" if out_bf16 else "ink2_gemm_smallm_bf16_f32"
            grid = ((n_out + 3) // 4, (rows + 7) // 8, 1)
        else:
            pso_name = "ink2_gemv_bf16_bf16" if out_bf16 else "ink2_gemv_bf16_f32"
            grid = ((n_out + 3) // 4, rows, 1)
        ops.append(
            _dispatch_op(
                pso_map[pso_name],
                grid,
                (128, 1, 1),
                [
                    (0, scratch_aid, a_off),
                    (1, alloc_ids[w_key], 0),
                    (2, scratch_aid, c_off),
                    (3, gp_aid, gp_off),
                ],
                barrier_before=barrier,
            )
        )

    # 1. Init draft block: slot 0 = embed_norm(embed[tok_0]), slots 1..7 = mask_embed
    init_aid, init_off = _p(
        f"mtp_init_{h}_{num_taps}_{blk}_{v_size}",
        _pack_ink2_mtp_mix_params(h=h, num_taps=num_taps, fuse_row=0, blk=blk, eps=mtp_cfg.rms_norm_eps, vocab_size=v_size),
    )
    ops.append(
        _dispatch_op(
            pso_map["ink2_mtp_init_block_bf16"],
            (blk, 1, 1),
            (256, 1, 1),
            [
                (0, alloc_ids["embed.w"], 0),
                (1, alloc_ids["embed_norm"], 0),
                (2, alloc_ids["draft.mtp.mask_embed"], 0),
                (3, alloc_ids["abi.input_token_ids"], 0),
                (4, scratch_aid, scratch_layout["draft_hidden"]),
                (5, init_aid, init_off),
            ],
            barrier_before=2,
        )
    )

    rms_blk_aid, rms_blk_off = _p(f"mtp_rms_{blk}_{h}", grain.pack_rmsnorm_params(blk, h, h, h, mtp_cfg.rms_norm_eps, h))
    add2_aid, add2_off = _p(f"mtp_add2_{blk}_{h}", _pack_ink2_gemm_params(blk, 2, h, h, h, h))
    swiglu_aid, swiglu_off = _p(f"mtp_swi_{blk}_{i_dim}", _pack_ink2_gemm_params(blk, 1, i_dim, i_dim, i_dim, i_dim))

    # 2. 3 real DSpark/MTP transformer layers attending to full committed draft KV cache + block
    for l_idx in range(mtp_cfg.num_hidden_layers):
        dp = f"draft.mtp.L{l_idx}"
        is_local = l_idx in mtp_cfg.local_layer_ids
        da_aid, da_off = _p(
            f"mtp_da_{l_idx}_{blk}_{hq}_{hkv}_{hd}_{h}_{draft_kv_caps[l_idx]}",
            _pack_ink2_draft_attn_params(
                blk=blk,
                ctx_len=0,
                hq=hq,
                hkv=hkv,
                d=hd,
                eps=mtp_cfg.rms_norm_eps,
                rope_theta=mtp_cfg.rope_theta,
                h=h,
                kv_cap=draft_kv_caps[l_idx],
                window=mtp_cfg.sliding_window_size if is_local else 0,
            ),
        )
        ops.append(
            _dispatch_op(
                pso_map["rmsnorm_bf16"],
                (blk, 1, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["draft_hidden"]),
                    (1, alloc_ids[f"{dp}.in_norm"], 0),
                    (2, scratch_aid, scratch_layout["draft_normed"]),
                    (3, rms_blk_aid, rms_blk_off),
                ],
                barrier_before=2,
            )
        )
        _gemv(f"{dp}.q_proj", scratch_layout["draft_normed"], scratch_layout["draft_q"], q_dim, h, blk, barrier=2)
        _gemv(f"{dp}.k_proj", scratch_layout["draft_normed"], scratch_layout["draft_k_blk"], kv_dim, h, blk, barrier=0)
        _gemv(f"{dp}.v_proj", scratch_layout["draft_normed"], scratch_layout["draft_v_blk"], kv_dim, h, blk, barrier=0)

        ops.append(
            _dispatch_op(
                pso_map["ink2_draft_qk_norm_rope_blk_bf16"],
                (hq, blk, 1),
                (64, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["draft_q"]),
                    (1, scratch_aid, scratch_layout["draft_k_blk"]),
                    (2, alloc_ids[f"{dp}.q_norm"], 0),
                    (3, alloc_ids[f"{dp}.k_norm"], 0),
                    (4, alloc_ids["ring.base_positions"], 0),
                    (5, da_aid, da_off),
                ],
                barrier_before=2,
            )
        )
        ops.append(
            _dispatch_op(
                pso_map["ink2_draft_block_attn_cached_bf16"],
                (hq, blk, 1),
                (64, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["draft_q"]),
                    (1, alloc_ids[f"draft.kv.L{l_idx}.k"], 0),
                    (2, alloc_ids[f"draft.kv.L{l_idx}.v"], 0),
                    (3, scratch_aid, scratch_layout["draft_k_blk"]),
                    (4, scratch_aid, scratch_layout["draft_v_blk"]),
                    (5, alloc_ids["ring.base_positions"], 0),
                    (6, scratch_aid, scratch_layout["draft_attn_out"]),
                    (7, da_aid, da_off),
                ],
                barrier_before=2,
            )
        )
        _gemv(f"{dp}.o_proj", scratch_layout["draft_attn_out"], scratch_layout["draft_proj_out"], h, q_dim, blk, barrier=2)
        ops.append(
            _dispatch_op(
                pso_map["ink2_add3_bf16"],
                ((h + 255) // 256, blk, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["draft_hidden"]),
                    (1, scratch_aid, scratch_layout["draft_proj_out"]),
                    (2, scratch_aid, scratch_layout["draft_proj_out"]),
                    (3, scratch_aid, scratch_layout["draft_hidden"]),
                    (4, add2_aid, add2_off),
                ],
                barrier_before=2,
            )
        )
        ops.append(
            _dispatch_op(
                pso_map["rmsnorm_bf16"],
                (blk, 1, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["draft_hidden"]),
                    (1, alloc_ids[f"{dp}.post_norm"], 0),
                    (2, scratch_aid, scratch_layout["draft_normed"]),
                    (3, rms_blk_aid, rms_blk_off),
                ],
                barrier_before=2,
            )
        )
        _gemv(f"{dp}.gate_proj", scratch_layout["draft_normed"], scratch_layout["draft_gate_f32"], i_dim, h, blk, out_bf16=False, barrier=2)
        _gemv(f"{dp}.up_proj", scratch_layout["draft_normed"], scratch_layout["draft_up_f32"], i_dim, h, blk, out_bf16=False, barrier=0)
        ops.append(
            _dispatch_op(
                pso_map["ink2_swiglu_f32_to_bf16"],
                ((i_dim + 255) // 256, blk, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["draft_gate_f32"]),
                    (1, scratch_aid, scratch_layout["draft_up_f32"]),
                    (2, scratch_aid, scratch_layout["draft_mlp_act"]),
                    (3, swiglu_aid, swiglu_off),
                ],
                barrier_before=2,
            )
        )
        _gemv(f"{dp}.down_proj", scratch_layout["draft_mlp_act"], scratch_layout["draft_proj_out"], h, i_dim, blk, barrier=2)
        ops.append(
            _dispatch_op(
                pso_map["ink2_add3_bf16"],
                ((h + 255) // 256, blk, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["draft_hidden"]),
                    (1, scratch_aid, scratch_layout["draft_proj_out"]),
                    (2, scratch_aid, scratch_layout["draft_proj_out"]),
                    (3, scratch_aid, scratch_layout["draft_hidden"]),
                    (4, add2_aid, add2_off),
                ],
                barrier_before=2,
            )
        )

    # 3. Final norm + weight-reusing M=7 base logits + Markov rnn_hidden context (blk=1 over last committed taps)
    ops.append(
        _dispatch_op(
            pso_map["rmsnorm_bf16"],
            (blk, 1, 1),
            (256, 1, 1),
            [
                (0, scratch_aid, scratch_layout["draft_hidden"]),
                (1, alloc_ids["draft.mtp.norm"], 0),
                (2, scratch_aid, scratch_layout["draft_normed"]),
                (3, rms_blk_aid, rms_blk_off),
            ],
            barrier_before=2,
        )
    )
    row1_off = scratch_layout["draft_normed"] + h * 2
    _gemv("unembed.w", row1_off, scratch_layout["draft_logits_f32"], v_size, h, k_drafts, out_bf16=False, barrier=2)

    mix_mk_aid, mix_mk_off = _p(
        f"mtp_mix_mk_{mtp_cfg.num_hidden_layers}_{h}_{num_taps}",
        _pack_ink2_mtp_mix_params(
            h=h, num_taps=num_taps, fuse_row=mtp_cfg.num_hidden_layers, blk=1, eps=mtp_cfg.rms_norm_eps, vocab_size=v_size
        ),
    )
    ops.append(
        _dispatch_op(
            pso_map["ink2_mtp_mix_taps_bf16"],
            (1, 1, 1),
            (256, 1, 1),
            [
                (0, scratch_aid, scratch_layout["draft_ctx_taps"]),
                (1, alloc_ids["draft.mtp.fuse_weight"], 0),
                (2, alloc_ids["draft.mtp.markov_dflare_norm"], 0),
                (3, scratch_aid, scratch_layout["draft_rnn_ctx"]),
                (4, mix_mk_aid, mix_mk_off),
            ],
            barrier_before=0,
        )
    )

    # 4. Sequential 7-step folded Markov rnn_hidden head -> K=7 draft tokens [d_1..d_7]
    inp_dim = 2 * h + 2 * m_rank
    for step_s in range(k_drafts):
        mk_aid, mk_off = _p(
            f"mtp_mk_{step_s}_{h}_{m_rank}_{v_size}_{cfg.unpadded_vocab_size}",
            _pack_ink2_mtp_markov_params(
                step_s=step_s, h=h, r=m_rank, v=v_size, valid_v=cfg.unpadded_vocab_size, softcap=cfg.final_logit_softcapping
            ),
        )
        ops.append(
            _dispatch_op(
                pso_map["ink2_mtp_markov_pack_inp_bf16"],
                ((inp_dim + 255) // 256, 1, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["draft_normed"]),
                    (1, scratch_aid, scratch_layout["draft_rnn_ctx"]),
                    (2, alloc_ids["draft.mtp.markov_w1"], 0),
                    (3, alloc_ids["abi.input_token_ids"], 0),
                    (4, alloc_ids["ring.draft_tokens"], 0),
                    (5, scratch_aid, scratch_layout["draft_rnn_state_f32"]),
                    (6, scratch_aid, scratch_layout["draft_rnn_inp"]),
                    (7, mk_aid, mk_off),
                ],
                barrier_before=2,
            )
        )
        _gemv("draft.mtp.rnn_proj_w", scratch_layout["draft_rnn_inp"], scratch_layout["draft_rnn_raw_f32"], 3 * m_rank, inp_dim, 1, out_bf16=False, barrier=2)
        ops.append(
            _dispatch_op(
                pso_map["ink2_mtp_markov_gate_bf16"],
                ((m_rank + 255) // 256, 1, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["draft_rnn_raw_f32"]),
                    (1, alloc_ids["draft.mtp.rnn_proj_b"], 0),
                    (2, scratch_aid, scratch_layout["draft_rnn_state_f32"]),
                    (3, scratch_aid, scratch_layout["draft_rnn_latent"]),
                    (4, mk_aid, mk_off),
                ],
                barrier_before=2,
            )
        )
        # Folded Markov output projection: [V, R] @ [R] (9x smaller than unembed.w!)
        _gemv("draft.mtp.folded_head", scratch_layout["draft_rnn_latent"], scratch_layout["draft_corr_logits_f32"], v_size, m_rank, 1, out_bf16=False, barrier=2)
        ops.append(
            _dispatch_op(
                pso_map["ink2_mtp_combine_argmax_f32"],
                (1, 1, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["draft_logits_f32"]),
                    (1, scratch_aid, scratch_layout["draft_corr_logits_f32"]),
                    (2, alloc_ids["draft.mtp.folded_bias"], 0),
                    (3, alloc_ids["ring.draft_counts"], 0),
                    (4, alloc_ids["ring.base_positions"], 0),
                    (5, alloc_ids["ring.verify_params"], 0),
                    (6, alloc_ids["abi.input_token_ids"], 0),
                    (7, alloc_ids["abi.input_positions"], 0),
                    (8, alloc_ids["ring.draft_tokens"], 0),
                    (9, alloc_ids["ring.draft_probs"], 0),
                    (10, mk_aid, mk_off),
                ],
                barrier_before=2,
            )
        )

    return ops


def _build_inkling2_speculative_program_ops(
    *,
    spec_mode: str,
    cfg: Inkling2MiniConfig,
    alloc_ids: dict[str, int],
    param_arena: _ParamArena,
    pso_map: dict[str, int],
    scratch_layout: dict[str, int],
    cont_row_bytes: int,
    num_state_rows: int,
    kv_cap: int,
    lane_cap: int,
    t_cap: int,
    max_pages_per_seq: int,
    expert_mode: str,
    expert_meta: dict[str, tuple[int, int]],
    fsp_decode_off: int,
    draft_kv_caps: list[int],
) -> list[dict[str, Any]]:
    """Build complete real GPU 3-stage speculative program (Prepare+Draft -> M=8 Verify -> Ring+Commit)."""
    ops: list[dict[str, Any]] = []
    param_aid = alloc_ids["params.table"]
    scratch_aid = alloc_ids["scratch_arena"]
    cont_aid = alloc_ids["state.continuation_pool"]
    h = cfg.hidden_size
    kv_dim = cfg.kv_proj_out_features
    tap_ids = cfg.dflash2_config.target_layer_ids if spec_mode == "dflash2" else cfg.mtp_config.target_layer_ids
    num_taps = len(tap_ids)

    # Stage A.1: Prepare speculative step + clamp active_draft_k + copy persistent target hidden taps
    sprep_off = param_arena.add(
        f"sprep_{spec_mode}_{lane_cap}_{h}_{num_taps}_{num_state_rows}",
        _pack_ink2_spec_prep_params(
            b=1,
            c=lane_cap,
            t=t_cap,
            vocab_size=cfg.vocab_size,
            valid_vocab_size=cfg.unpadded_vocab_size,
            page_tokens=cfg.page_tokens,
            max_pages_per_seq=max_pages_per_seq,
            token_cap=RUNG3_VERIFY_WIDTH,
            max_generated=64,
            eos_token_id=cfg.eos_token_id,
            draft_tokens=RUNG3_MAX_DRAFT_TOKENS,
            ring_entries=cfg.ring_entries,
            temperature=INKLING2_MINI_DEFAULT_SAMPLING.temperature,
            top_p=INKLING2_MINI_DEFAULT_SAMPLING.top_p,
            top_k=min(INKLING2_MINI_DEFAULT_SAMPLING.top_k, cfg.unpadded_vocab_size),
            h=h,
            num_taps=num_taps,
            num_state_rows=num_state_rows,
        ),
    )
    ops.append(
        _dispatch_op(
            pso_map["ink2_prepare_spec_step"],
            (1, 1, 1),
            (256, 1, 1),
            [
                (0, alloc_ids["abi.request_slots"], 0),
                (1, alloc_ids["abi.request_gens"], 0),
                (2, alloc_ids["abi.decode_tokens"], 0),
                (3, alloc_ids["abi.decode_positions"], 0),
                (4, alloc_ids["abi.consumed_tokens"], 0),
                (5, alloc_ids["abi.sampling_params"], 0),
                (6, alloc_ids["abi.spec_prefix_limit"], 0),
                (7, alloc_ids["abi.rng_seeds"], 0),
                (8, alloc_ids["state.spec_target_hidden"], 0),
                (9, alloc_ids["abi.step_state"], 0),
                (10, alloc_ids["abi.input_token_ids"], 0),
                (11, alloc_ids["abi.input_positions"], 0),
                (12, alloc_ids["abi.state_slot_ids"], 0),
                (13, alloc_ids["abi.completion_inputs"], 0),
                (14, alloc_ids["ring.draft_counts"], 0),
                (15, alloc_ids["ring.base_positions"], 0),
                (16, alloc_ids["ring.rng_seeds"], 0),
                (17, alloc_ids["ring.rng_counters"], 0),
                (18, alloc_ids["ring.verify_params"], 0),
                (19, scratch_aid, scratch_layout["draft_ctx_taps"]),
                (20, param_aid, sprep_off),
            ],
            barrier_before=0,
        )
    )

    # Stage A.2: Real GPU draft model (DFlash2 or MTP/DSpark) -> K=7 draft tokens [d_1..d_7]
    if spec_mode == "dflash2":
        ops.extend(
            _build_inkling2_dflash2_draft_ops(
                cfg=cfg,
                alloc_ids=alloc_ids,
                param_arena=param_arena,
                pso_map=pso_map,
                scratch_layout=scratch_layout,
                draft_kv_caps=draft_kv_caps,
            )
        )
    else:
        ops.extend(
            _build_inkling2_mtp_draft_ops(
                cfg=cfg,
                alloc_ids=alloc_ids,
                param_arena=param_arena,
                pso_map=pso_map,
                scratch_layout=scratch_layout,
                draft_kv_caps=draft_kv_caps,
            )
        )

    # Stage B: Batched M=8 target verification with non-mutating sconv log & all-row tap capture
    ops.extend(
        _build_inkling2_forward_ops(
            cfg=cfg,
            m=RUNG3_VERIFY_WIDTH,
            alloc_ids=alloc_ids,
            param_arena=param_arena,
            pso_map=pso_map,
            scratch_layout=scratch_layout,
            cont_row_bytes=cont_row_bytes,
            num_state_rows=num_state_rows,
            kv_cap=kv_cap,
            expert_mode=expert_mode,
            expert_meta=expert_meta,
            include_lm_head=True,
            terminal_gather_last_row=False,
            first_op_barrier=2,
            tap_layer_ids=tap_ids,
            tap_capture_mode="all_rows",
            spec_sconv_mode=True,
        )
    )

    # Stage C.1: Zero-copy 10-entry rotated ring verify (#120) 3-launch commit/rollback
    ops.append(
        _dispatch_op(
            pso_map["ring_verify_accept"],
            (1, 1, 1),
            (256, 1, 1),
            [
                (0, alloc_ids["abi.logits_out"], 0),
                (1, alloc_ids["ring.draft_tokens"], 0),
                (2, alloc_ids["ring.draft_probs"], 0),
                (3, alloc_ids["ring.draft_counts"], 0),
                (4, alloc_ids["abi.state_slot_ids"], 0),
                (5, alloc_ids["ring.rng_seeds"], 0),
                (6, alloc_ids["ring.rng_counters"], 0),
                (7, alloc_ids["ring.accepted_count"], 0),
                (8, alloc_ids["ring.emitted_tokens"], 0),
                (9, alloc_ids["ring.verify_params"], 0),
            ],
            barrier_before=2,
        )
    )
    ops.append(
        _dispatch_op(
            pso_map["ring_commit_advance"],
            (1, 1, 1),
            (32, 1, 1),
            [
                (0, alloc_ids["abi.state_slot_ids"], 0),
                (1, alloc_ids["ring.accepted_count"], 0),
                (2, alloc_ids["ring.emitted_tokens"], 0),
                (3, alloc_ids["ring.base_positions"], 0),
                (4, alloc_ids["ring.head"], 0),
                (5, alloc_ids["ring.count"], 0),
                (6, alloc_ids["ring.token_pos"], 0),
                (7, alloc_ids["ring.token_ids"], 0),
                (8, alloc_ids["ring.valid"], 0),
                (9, alloc_ids["ring.verify_params"], 0),
            ],
            barrier_before=2,
        )
    )
    ops.append(
        _dispatch_op(
            pso_map["ring_rollback_discard"],
            (1, 1, 1),
            (32, 1, 1),
            [
                (0, alloc_ids["abi.state_slot_ids"], 0),
                (1, alloc_ids["ring.accepted_count"], 0),
                (2, alloc_ids["ring.draft_counts"], 0),
                (3, alloc_ids["ring.head"], 0),
                (4, alloc_ids["ring.token_pos"], 0),
                (5, alloc_ids["ring.token_ids"], 0),
                (6, alloc_ids["ring.valid"], 0),
                (7, alloc_ids["ring.verify_params"], 0),
            ],
            barrier_before=2,
        )
    )

    # Stage C.2: Commit accepted_count-1 target hidden taps + exact post-acceptance sconv rollback
    tap_commit_off = param_arena.add(
        f"tap_commit_{RUNG3_VERIFY_WIDTH}_{h}_{num_taps}_{num_state_rows}",
        _pack_ink2_spec_tap_params(RUNG3_VERIFY_WIDTH, h, num_taps, 0, num_state_rows, 0, RUNG3_MAX_DRAFT_TOKENS),
    )
    ops.append(
        _dispatch_op(
            pso_map["ink2_commit_spec_tap_bf16"],
            ((h + 255) // 256, num_taps, 1),
            (256, 1, 1),
            [
                (0, scratch_aid, scratch_layout["spec_cand_taps"]),
                (1, alloc_ids["abi.state_slot_ids"], 0),
                (2, alloc_ids["ring.accepted_count"], 0),
                (3, alloc_ids["state.spec_target_hidden"], 0),
                (4, param_aid, tap_commit_off),
            ],
            barrier_before=2,
        )
    )

    cont_spec = build_inkling2_continuation_layout(cfg, speculative_method="none", max_active=1, snapshot_rows=1)
    sconv_kv_base = cont_spec.region_by_name("sconv_kv_history").offset_bytes
    sconv_st_base = cont_spec.region_by_name("sconv_stream_history").offset_bytes
    sconv_commit_off = param_arena.add(
        f"sconv_commit_{cfg.num_logical_layers}_{kv_dim}_{h}_{num_state_rows}",
        _pack_ink2_sconv_commit_params(
            cfg.num_logical_layers,
            kv_dim,
            h,
            cfg.sconv_kernel_size - 1,
            cont_row_bytes,
            sconv_kv_base,
            sconv_st_base,
            num_state_rows,
        ),
    )
    ops.append(
        _dispatch_op(
            pso_map["ink2_commit_spec_sconv_bf16"],
            ((max(kv_dim, h) + 255) // 256, 4 * cfg.num_logical_layers, 1),
            (256, 1, 1),
            [
                (0, scratch_aid, scratch_layout["spec_sconv_log"]),
                (1, alloc_ids["abi.state_slot_ids"], 0),
                (2, alloc_ids["ring.accepted_count"], 0),
                (3, cont_aid, 0),
                (4, param_aid, sconv_commit_off),
            ],
            barrier_before=0,
        )
    )
    # Commit accepted target taps [0..accepted_count-1] into persistent per-layer draft KV cache!
    ops.extend(
        _build_inkling2_draft_ctx_write_ops(
            spec_mode=spec_mode,
            m=RUNG3_VERIFY_WIDTH,
            cfg=cfg,
            alloc_ids=alloc_ids,
            param_arena=param_arena,
            pso_map=pso_map,
            scratch_layout=scratch_layout,
            draft_kv_caps=draft_kv_caps,
            use_accepted_count=True,
        )
    )

    # Stage C.3: Multi-token ABI 6 completion finalization + step_state update
    ops.append(
        _dispatch_op(
            pso_map["ink2_finalize_speculative_abi6"],
            (1, 1, 1),
            (lane_cap, 1, 1),
            [
                (0, alloc_ids["abi.completion_inputs"], 0),
                (1, alloc_ids["abi.request_slots"], 0),
                (2, alloc_ids["ring.draft_counts"], 0),
                (3, alloc_ids["ring.accepted_count"], 0),
                (4, alloc_ids["ring.emitted_tokens"], 0),
                (5, alloc_ids["ring.rng_counters"], 0),
                (6, alloc_ids["executor.frame_index"], 0),
                (7, alloc_ids["executor.submission_sequence"], 0),
                (8, alloc_ids["executor.completion_records"], 0),
                (9, alloc_ids["abi.step_state"], 0),
                (10, param_aid, fsp_decode_off),
            ],
            barrier_before=2,
        )
    )
    return ops


def export_inkling2_mini_ingot(
    *,
    output_path: str | Path,
    arm_name: str = "bf16",
    speculative_method: str = "dflash2",
    config: Inkling2MiniConfig | None = None,
    checkpoint_dir: str | Path | None = None,
    draft_checkpoint_dir: str | Path | None = None,
    output_format: str = "packed",
    weights: Inkling2MiniWeights | None = None,
    reference_model: Inkling2MiniReference | None = None,
    mtp_weights: Inkling2MtpWeights | None = None,
    dflash2_weights: DFlash2Weights | None = None,
    model_id: str | None = None,
    seed: int = 20261216,
    signing_key_hex: str | None = None,
    publisher_id: str = "superalloy-rung3",
    max_active: int = RUNG3_MAX_ACTIVE,
    kv_cap: int | None = None,
    num_state_rows: int = 16,
    max_scratch_tokens: int | None = None,
) -> ExportedInkling2MiniBundle:
    """Export a GPU-executable, Ed25519-signed 16 KiB ``ingot`` for Rung 3 ``Inkling-2-Mini``."""
    spec_mode = speculative_method.strip().lower()
    if spec_mode not in VALID_SPECULATIVE_METHODS:
        raise ValueError(
            f"Unsupported speculative_method {speculative_method!r}; expected {sorted(VALID_SPECULATIVE_METHODS)}"
        )
    arm = INKLING2_MINI_RECIPE.get_arm(arm_name)
    out_path = Path(output_path)

    real_ckpt: Path | None = Path(checkpoint_dir) if checkpoint_dir is not None else None
    draft_ckpt: Path | None = Path(draft_checkpoint_dir) if draft_checkpoint_dir is not None else None

    if real_ckpt is not None:
        v_ckpt = validate_inkling2_mini_checkpoint(real_ckpt, require_shards_present=True)
        cfg = v_ckpt.config if config is None else config
        if spec_mode == "dflash2":
            if draft_ckpt is None:
                raise ValueError(
                    "speculative_method='dflash2' with checkpoint_dir requires draft_checkpoint_dir"
                )
            validate_inkling2_dflash2_checkpoint(draft_ckpt, target_config=cfg)
        tokenizer_bytes, chat_template_bytes = load_hf_frontend_assets(real_ckpt, cfg.vocab_size)
    else:
        cfg = make_seeded_inkling2_smoke_config() if config is None else config
        tokenizer_bytes = _build_default_tokenizer_json(cfg.vocab_size)
        chat_template_bytes = DEFAULT_CHAT_TEMPLATE_JINJA

    resolved_kv_cap = (2048 if real_ckpt is not None else 128) if kv_cap is None else int(kv_cap)
    resolved_max_scratch = (128 if real_ckpt is not None else 16) if max_scratch_tokens is None else int(max_scratch_tokens)

    ref_model = reference_model
    model_weights = weights
    if real_ckpt is None and model_weights is None:
        if ref_model is None:
            ref_model = make_seeded_inkling2_reference(cfg, seed=seed, dtype=torch.float32)
        model_weights = ref_model.weights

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

    max_zero = max(cfg.hidden_size, cfg.n_routed_experts, cfg.intermediate_size * 2)
    _add_persistent("zero_f32", bytes(max_zero * 4))
    _add_persistent("zero_bf16", bytes(max_zero * 2))

    expert_meta: dict[str, tuple[int, int]] = {}
    expert_mode = "nvfp4" if arm.name in ("nvfp4", "mxfp4") else "bf16"
    total_weight_bytes = 0

    if real_ckpt is not None:
        total_weight_bytes = _stream_real_inkling2_weights(real_ckpt, cfg, _add_persistent, expert_meta)
        if spec_mode == "mtp":
            total_weight_bytes += _stream_real_mtp_weights(real_ckpt, cfg, _add_persistent)
        elif spec_mode == "dflash2":
            assert draft_ckpt is not None
            total_weight_bytes += _stream_real_dflash2_weights(draft_ckpt, cfg, _add_persistent)
    else:
        assert model_weights is not None
        for dst_n, t in (
            ("embed.w", model_weights.embed_weight),
            ("unembed.w", model_weights.unembed_weight),
        ):
            raw = f32_to_bf16_u16(t.detach().cpu().numpy()).tobytes()
            _add_persistent(dst_n, raw)
            total_weight_bytes += len(raw)
        for dst_n, t in (
            ("embed_norm", model_weights.embed_norm),
            ("final_norm", model_weights.final_norm),
            ("output_query", model_weights.output_query),
        ):
            raw = np.ascontiguousarray(t.detach().cpu().numpy(), dtype=np.float32).tobytes()
            _add_persistent(dst_n, raw)
            total_weight_bytes += len(raw)

        lc = cfg.loop_config
        q_cp = model_weights.cross_pass_queries.detach().cpu().numpy().astype(np.float32)
        kv_cp = model_weights.cross_pass_kv_queries.detach().cpu().numpy().astype(np.float32)
        scale_h = float(cfg.hidden_size) ** -0.5
        cp_rows = []
        for off in range(lc.core_physical_layers):
            cp_rows.extend([q_cp[2 * off] * scale_h, kv_cp[2 * off] * scale_h, kv_cp[2 * off + 1] * scale_h, q_cp[2 * off + 1] * scale_h])
        cp_raw = np.ascontiguousarray(np.stack(cp_rows, axis=0), dtype=np.float32).tobytes()
        _add_persistent("cross_pass_queries_all", cp_raw)
        total_weight_bytes += len(cp_raw)

        for l_idx, lw in enumerate(model_weights.layers):
            lp = f"L{l_idx}"
            for si, nt in enumerate(lw.input_norms):
                raw = np.ascontiguousarray(nt.detach().cpu().numpy(), dtype=np.float32).tobytes()
                _add_persistent(f"{lp}.in_norm.{si}", raw)
                total_weight_bytes += len(raw)
            if lw.attn_res_query is not None:
                aq = lw.attn_res_query.detach().cpu().numpy().astype(np.float32).reshape(-1, cfg.hidden_size)
                for si in range(aq.shape[0]):
                    raw = np.ascontiguousarray(aq[si], dtype=np.float32).tobytes()
                    _add_persistent(f"{lp}.attn_res_q.{si}", raw)
                    total_weight_bytes += len(raw)
            q_cs = lw.q_l2_clip_scale
            if q_cs.ndim == 1:
                q_cs = q_cs[:, None].expand(cfg.num_attention_heads, cfg.head_dim).contiguous()
            rel_cs = lw.rel_l2_clip_scale
            if rel_cs.ndim == 1:
                rel_cs = rel_cs[:, None].expand(cfg.num_attention_heads, cfg.d_rel).contiguous()
            for dst_n, t in (
                ("mlp_norm", lw.mlp_norm),
                ("mlp_res_q", lw.mlp_res_query.reshape(cfg.hidden_size)),
                ("q_clip_scale", q_cs),
                ("rel_clip_scale", rel_cs),
                ("router.b", lw.router_bias),
            ):
                raw = np.ascontiguousarray(t.detach().cpu().numpy(), dtype=np.float32).tobytes()
                _add_persistent(f"{lp}.{dst_n}", raw)
                total_weight_bytes += len(raw)
            for dst_n, t in (
                ("wq_du", lw.wq_du),
                ("gate_attn", lw.gate_attn),
                ("wk_dv", lw.wk_dv),
                ("wv_dv", lw.wv_dv),
                ("wo_ud", lw.wo_ud),
                ("wr_du", lw.wr_du),
                ("attn_sink", lw.attn_sink_proj),
                ("rel_proj", lw.rel_logits_proj),
                ("k_sconv_st", lw.k_sconv_static),
                ("v_sconv_st", lw.v_sconv_static),
                ("attn_sconv", lw.attn_sconv),
                ("mlp_sconv", lw.mlp_sconv),
                ("router.w", lw.router_weight),
            ):
                raw = f32_to_bf16_u16(t.detach().cpu().numpy()).tobytes()
                _add_persistent(f"{lp}.{dst_n}", raw)
                total_weight_bytes += len(raw)
            if lw.k_sconv_dyn_proj is not None and lw.v_sconv_dyn_proj is not None:
                for dst_n, t in (("k_sconv_dyn", lw.k_sconv_dyn_proj), ("v_sconv_dyn", lw.v_sconv_dyn_proj)):
                    raw = f32_to_bf16_u16(t.detach().cpu().numpy()).tobytes()
                    _add_persistent(f"{lp}.{dst_n}", raw)
                    total_weight_bytes += len(raw)
            if lw.controllers is not None:
                for cname, g_obj in (
                    ("attn", lw.controllers.attn),
                    ("k", lw.controllers.k),
                    ("v", lw.controllers.v),
                    ("mlp", lw.controllers.mlp),
                ):
                    for gname, gt in (("down", g_obj.down_weight), ("forget", g_obj.forget_weight), ("gain", g_obj.gain_weight)):
                        raw = f32_to_bf16_u16(gt.detach().cpu().numpy()).tobytes()
                        _add_persistent(f"{lp}.ctrl.{cname}.{gname}", raw)
                        total_weight_bytes += len(raw)

            if expert_mode == "nvfp4":
                w13_cat = (
                    torch.stack((lw.w13_gate, lw.w13_up), dim=2)
                    .reshape(cfg.n_routed_experts, 2 * cfg.intermediate_size, cfg.hidden_size)
                    .detach()
                    .cpu()
                    .numpy()
                )
                p13, s13, o13 = _pack_nvfp4_experts_3d(w13_cat)
                p2, s2, o2 = _pack_nvfp4_experts_3d(lw.w2_down.detach().cpu().numpy())
                _add_persistent(f"{lp}.w13.p", p13.tobytes())
                _add_persistent(f"{lp}.w13.s", s13.tobytes())
                _add_persistent(f"{lp}.w13.o", o13.tobytes())
                _add_persistent(f"{lp}.w2.p", p2.tobytes())
                _add_persistent(f"{lp}.w2.s", s2.tobytes())
                _add_persistent(f"{lp}.w2.o", o2.tobytes())
                expert_meta[lp] = (p13.shape[2] * 2, p2.shape[2] * 2)
                total_weight_bytes += p13.nbytes + s13.nbytes + o13.nbytes + p2.nbytes + s2.nbytes + o2.nbytes
            else:
                for dst_n, t in (("w13_gate", lw.w13_gate), ("w13_up", lw.w13_up), ("w2_down", lw.w2_down)):
                    raw = f32_to_bf16_u16(t.detach().cpu().numpy()).tobytes()
                    _add_persistent(f"{lp}.{dst_n}", raw)
                    total_weight_bytes += len(raw)
                expert_meta[lp] = (align_up(cfg.hidden_size, 256), align_up(cfg.intermediate_size, 256))

        if spec_mode == "mtp":
            syn_mtp = mtp_weights
            if syn_mtp is None:
                tmp_ref = ref_model if ref_model is not None else Inkling2MiniReference(cfg, model_weights)
                syn_mtp = make_seeded_inkling2_mtp_reference(tmp_ref, seed=seed + 1).weights
            total_weight_bytes += _pack_synthetic_mtp_weights(syn_mtp, model_weights.unembed_weight, _add_persistent)
        elif spec_mode == "dflash2":
            syn_df = dflash2_weights
            if syn_df is None:
                tmp_ref = ref_model if ref_model is not None else Inkling2MiniReference(cfg, model_weights)
                syn_df = make_seeded_inkling2_dflash2_reference(tmp_ref, seed=seed + 2).weights
            total_weight_bytes += _pack_synthetic_dflash2_weights(syn_df, _add_persistent)

    # Retained ABI buffers + ContinuationPool + per-visit KV caches + 10-entry ring verify buffers
    lane_cap = 1 << (max_active - 1).bit_length()
    t_cap = RUNG3_COMPLETION_TOKEN_CAPACITY_T
    max_m_cap = max(resolved_max_scratch, max_active, RUNG3_VERIFY_WIDTH)
    cont_spec = build_inkling2_continuation_layout(
        cfg,
        speculative_method=spec_mode,
        max_active=max_active,
        snapshot_rows=max(num_state_rows - max_active - 1, 4),
    )
    kv_unit_bytes = inkling2_kv_unit_bytes("bf16", cfg)
    max_pages_per_seq = max(64, (resolved_kv_cap + cfg.page_tokens - 1) // cfg.page_tokens)

    _add_retained("executor.frame_index", 256)
    _add_retained("executor.submission_sequence", 256)
    _add_retained("executor.completion_records", 2 * lane_cap * (16 + t_cap) * 8)
    _add_retained("abi.request_slots", lane_cap * 4)
    _add_retained("abi.request_gens", lane_cap * 8)
    _add_retained("abi.query_lengths", lane_cap * 4)
    _add_retained("abi.prompt_tokens", max_m_cap * 4)
    _add_retained("abi.prompt_positions", max_m_cap * 4)
    _add_retained("abi.decode_tokens", lane_cap * 4)
    _add_retained("abi.decode_positions", lane_cap * 4)
    _add_retained("abi.page_block_table", lane_cap * max_pages_per_seq * 4)
    _add_retained("abi.consumed_tokens", lane_cap * 8)
    _add_retained("abi.rng_seeds", max(lane_cap, num_state_rows) * 8)
    _add_retained("abi.rng_counters", max(lane_cap, num_state_rows) * 8)
    _add_retained("abi.sampling_params", lane_cap * 32)
    _add_retained("abi.grammar_mask", lane_cap * ((cfg.vocab_size + 31) // 32) * 4)
    _add_retained("abi.step_state", lane_cap * 32)
    _add_retained("abi.input_token_ids", max_m_cap * 4)
    _add_retained("abi.input_positions", max_m_cap * 4)
    _add_retained("abi.state_slot_ids", max_m_cap * 4)
    _add_retained("abi.save_token_rows", lane_cap * 4)
    _add_retained("abi.sampling_cfgs", lane_cap * 48)
    _add_retained("abi.completion_inputs", lane_cap * 48)
    _add_retained("abi.sampled_tokens", lane_cap * 4)
    _add_retained("abi.sample_errors", lane_cap * 4)
    _add_retained("abi.penalty_hist", lane_cap * cfg.vocab_size * 4)
    _add_retained("abi.logits_out", max_m_cap * cfg.vocab_size * 4)
    _add_retained("abi.spec_prefix_limit", lane_cap * 4)

    # Zero-copy 10-entry rotated ring verify (#120) buffers + persistent speculative target taps
    num_taps_max = max(len(cfg.dflash2_config.target_layer_ids), len(cfg.mtp_config.target_layer_ids))
    _add_retained("state.spec_target_hidden", num_state_rows * num_taps_max * cfg.hidden_size * 2)
    _add_retained("ring.draft_tokens", lane_cap * RUNG3_MAX_DRAFT_TOKENS * 4)
    _add_retained("ring.draft_probs", lane_cap * RUNG3_MAX_DRAFT_TOKENS * 4)
    _add_retained("ring.draft_counts", lane_cap * 4)
    _add_retained("ring.accepted_count", lane_cap * 4)
    _add_retained("ring.emitted_tokens", lane_cap * RUNG3_VERIFY_WIDTH * 4)
    _add_retained("ring.base_positions", lane_cap * 4)
    _add_retained("ring.rng_seeds", num_state_rows * 8)
    _add_retained("ring.rng_counters", num_state_rows * 8)
    _add_retained("ring.verify_params", 256)
    _add_retained("ring.head", num_state_rows * 4)
    _add_retained("ring.count", num_state_rows * 4)
    _add_retained("ring.token_pos", num_state_rows * cfg.ring_entries * 4)
    _add_retained("ring.token_ids", num_state_rows * cfg.ring_entries * 4)
    _add_retained("ring.valid", num_state_rows * cfg.ring_entries * 4)

    scratch_layout, scratch_bytes = _compute_inkling2_scratch_layout(
        cfg, max_m=max_m_cap, speculative_method=spec_mode
    )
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

    # Per-visit KV caches for exact GPU replay + dynamic KV_PAGES contract
    kv_visit_bytes = align_up(resolved_kv_cap * cfg.kv_proj_out_features * 2, INGOT_PAGE_ALIGN_BYTES)
    for v_idx in range(cfg.num_logical_layers):
        _add_retained(f"kv.V{v_idx}.k", kv_visit_bytes, alignment=INGOT_PAGE_ALIGN_BYTES)
        _add_retained(f"kv.V{v_idx}.v", kv_visit_bytes, alignment=INGOT_PAGE_ALIGN_BYTES)

    # Persistent per-layer draft KV caches for full-context MTP/DSpark & DFlash2 attention
    draft_kv_caps: list[int] = []
    draft_kv_byte_sizes: dict[str, int] = {}
    if spec_mode == "mtp":
        mtp_cfg = cfg.mtp_config
        d_kv_dim = mtp_cfg.num_key_value_heads * mtp_cfg.head_dim
        for l_idx in range(mtp_cfg.num_hidden_layers):
            is_loc = l_idx in mtp_cfg.local_layer_ids
            dcap = min(resolved_kv_cap, mtp_cfg.sliding_window_size) if is_loc else resolved_kv_cap
            draft_kv_caps.append(dcap)
            dbytes = align_up(dcap * d_kv_dim * 2, INGOT_PAGE_ALIGN_BYTES)
            for suf in ("k", "v"):
                dname = f"draft.kv.L{l_idx}.{suf}"
                _add_retained(dname, dbytes, alignment=INGOT_PAGE_ALIGN_BYTES)
                draft_kv_byte_sizes[dname] = dbytes
    elif spec_mode == "dflash2":
        df_cfg = cfg.dflash2_config
        d_kv_dim = df_cfg.num_key_value_heads * df_cfg.head_dim
        for l_idx in range(df_cfg.num_hidden_layers):
            dcap = min(resolved_kv_cap, df_cfg.sliding_window)
            draft_kv_caps.append(dcap)
            dbytes = align_up(dcap * d_kv_dim * 2, INGOT_PAGE_ALIGN_BYTES)
            for suf in ("k", "v"):
                dname = f"draft.kv.L{l_idx}.{suf}"
                _add_retained(dname, dbytes, alignment=INGOT_PAGE_ALIGN_BYTES)
                draft_kv_byte_sizes[dname] = dbytes

    kv_planes_contract: list[dict[str, Any]] = []
    max_kv_pages_contract = max(16, cfg.context_limit // cfg.page_tokens)
    for gv in cfg.global_visit_indices:
        for suf in ("k", "v"):
            pname = f"kv.global.V{gv}.{suf}"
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

    m3_available = has_inkling2_m3_grain_kernels()
    compile_specs, pipeline_specs = _build_inkling2_kernel_specs(include_m3_grain=m3_available)
    pso_map = {spec["archive_label"]: idx for idx, spec in enumerate(pipeline_specs)}

    def _live_inputs(is_prefill: bool, *, is_speculative: bool = False) -> list[dict[str, Any]]:
        tok_alloc = alloc_ids["abi.prompt_tokens" if is_prefill else "abi.decode_tokens"]
        pos_alloc = alloc_ids["abi.prompt_positions" if is_prefill else "abi.decode_positions"]
        tok_idx = 4 if is_prefill else 2
        inputs = [
            {"allocation_id": alloc_ids["executor.frame_index"], "byte_offset": 0, "source": 21, "indexing": 1},
            {"allocation_id": alloc_ids["executor.submission_sequence"], "byte_offset": 0, "source": 22, "indexing": 1},
            {"allocation_id": alloc_ids["abi.request_slots"], "byte_offset": 0, "source": 2, "indexing": 2},
            {"allocation_id": alloc_ids["abi.request_gens"], "byte_offset": 0, "source": 3, "indexing": 2},
            {"allocation_id": alloc_ids["abi.query_lengths"], "byte_offset": 0, "source": 5, "indexing": 2},
            {"allocation_id": tok_alloc, "byte_offset": 0, "source": 7, "indexing": tok_idx},
            {"allocation_id": pos_alloc, "byte_offset": 0, "source": 9, "indexing": tok_idx},
            {"allocation_id": alloc_ids["abi.page_block_table"], "byte_offset": 0, "source": 10, "indexing": 2},
            {"allocation_id": alloc_ids["abi.consumed_tokens"], "byte_offset": 0, "source": 14, "indexing": 2},
            {"allocation_id": alloc_ids["abi.rng_seeds"], "byte_offset": 0, "source": 16, "indexing": 2},
            {"allocation_id": alloc_ids["abi.sampling_params"], "byte_offset": 0, "source": 17, "indexing": 2},
            {"allocation_id": alloc_ids["abi.grammar_mask"], "byte_offset": 0, "source": 18, "indexing": 2},
        ]
        if is_speculative:
            inputs.append(
                {"allocation_id": alloc_ids["abi.spec_prefix_limit"], "byte_offset": 0, "source": 19, "indexing": 2}
            )
        return inputs

    prefill_cap = min(resolved_max_scratch, max_m_cap)
    tap_ids: tuple[int, ...] = (
        cfg.dflash2_config.target_layer_ids
        if spec_mode == "dflash2"
        else (cfg.mtp_config.target_layer_ids if spec_mode == "mtp" else ())
    )
    fsp_prefill_off = param_arena.add(
        f"fsp_pre_{prefill_cap}",
        _pack_ink2_forge_step_params(
            b=1, c=lane_cap, t=t_cap, vocab_size=cfg.vocab_size, valid_vocab_size=cfg.unpadded_vocab_size,
            page_tokens=cfg.page_tokens, max_pages_per_seq=max_pages_per_seq, token_cap=prefill_cap,
            max_generated=64, eos_token_id=cfg.eos_token_id, draft_tokens=0, ring_entries=cfg.ring_entries,
            temperature=INKLING2_MINI_DEFAULT_SAMPLING.temperature, top_p=INKLING2_MINI_DEFAULT_SAMPLING.top_p,
            top_k=min(INKLING2_MINI_DEFAULT_SAMPLING.top_k, cfg.unpadded_vocab_size),
        ),
    )
    fsp_decode_off = param_arena.add(
        "fsp_dec_b1",
        _pack_ink2_forge_step_params(
            b=1, c=lane_cap, t=t_cap, vocab_size=cfg.vocab_size, valid_vocab_size=cfg.unpadded_vocab_size,
            page_tokens=cfg.page_tokens, max_pages_per_seq=max_pages_per_seq, token_cap=1,
            max_generated=64, eos_token_id=cfg.eos_token_id,
            draft_tokens=RUNG3_MAX_DRAFT_TOKENS if spec_mode != "none" else 0,
            ring_entries=cfg.ring_entries,
            temperature=INKLING2_MINI_DEFAULT_SAMPLING.temperature, top_p=INKLING2_MINI_DEFAULT_SAMPLING.top_p,
            top_k=min(INKLING2_MINI_DEFAULT_SAMPLING.top_k, cfg.unpadded_vocab_size),
        ),
    )
    psamp_off = param_arena.add(
        "psamp_b1",
        grain.pack_philox_sample_params(
            1,
            lane_cap,
            cfg.unpadded_vocab_size,
            cfg.vocab_size,
            0,
            (cfg.vocab_size + 31) // 32,
        ),
    )
    cfin_off = param_arena.add(
        "cfin_b1",
        grain.pack_completion_finalize_params(1, lane_cap, t_cap, 1, -1),
    )

    def _emit_sample_and_finalize(ops_list: list[dict[str, Any]], fsp_off: int) -> None:
        ops_list.append(
            _dispatch_op(
                pso_map["philox_sample_f32"],
                (1, 1, 1),
                (256, 1, 1),
                [
                    (0, alloc_ids["abi.logits_out"], 0),
                    (1, alloc_ids["abi.penalty_hist"], 0),
                    (2, alloc_ids["abi.grammar_mask"], 0),
                    (3, alloc_ids["abi.sampling_cfgs"], 0),
                    (4, alloc_ids["abi.rng_seeds"], 0),
                    (5, alloc_ids["abi.rng_counters"], 0),
                    (6, alloc_ids["abi.sampled_tokens"], 0),
                    (7, alloc_ids["abi.sample_errors"], 0),
                    (8, param_aid, psamp_off),
                ],
                barrier_before=2,
            )
        )
        ops_list.append(
            _dispatch_op(
                pso_map["ink2_clear_completion_frame"],
                (1, 1, 1),
                (lane_cap, 1, 1),
                [
                    (0, alloc_ids["executor.frame_index"], 0),
                    (1, alloc_ids["executor.submission_sequence"], 0),
                    (2, alloc_ids["executor.completion_records"], 0),
                    (3, param_aid, fsp_off),
                ],
                barrier_before=2,
            )
        )
        ops_list.append(
            _dispatch_op(
                pso_map["completion_finalize_abi6"],
                (1, 1, 1),
                (32, 1, 1),
                [
                    (0, alloc_ids["abi.completion_inputs"], 0),
                    (1, alloc_ids["abi.sampled_tokens"], 0),
                    (2, alloc_ids["abi.sample_errors"], 0),
                    (3, alloc_ids["executor.frame_index"], 0),
                    (4, alloc_ids["executor.submission_sequence"], 0),
                    (5, alloc_ids["executor.completion_records"], 0),
                    (6, param_aid, cfin_off),
                ],
                barrier_before=2,
            )
        )
        ops_list.append(
            _dispatch_op(
                pso_map["ink2_commit_forge_step"],
                (1, 1, 1),
                (1, 1, 1),
                [
                    (0, alloc_ids["abi.request_slots"], 0),
                    (1, alloc_ids["abi.sampled_tokens"], 0),
                    (2, alloc_ids["abi.rng_counters"], 0),
                    (3, alloc_ids["abi.step_state"], 0),
                    (4, param_aid, fsp_off),
                ],
                barrier_before=2,
            )
        )

    # 1. Encoder-only Prefill
    prefill_only_ops: list[dict[str, Any]] = [
        _dispatch_op(
            pso_map["ink2_prepare_prefill_step"],
            ((prefill_cap + 255) // 256, 1, 1),
            (min(prefill_cap, 256), 1, 1),
            [
                (0, alloc_ids["abi.request_slots"], 0),
                (1, alloc_ids["abi.request_gens"], 0),
                (2, alloc_ids["abi.query_lengths"], 0),
                (3, alloc_ids["abi.prompt_tokens"], 0),
                (4, alloc_ids["abi.prompt_positions"], 0),
                (5, alloc_ids["abi.consumed_tokens"], 0),
                (6, alloc_ids["abi.sampling_params"], 0),
                (7, alloc_ids["abi.step_state"], 0),
                (8, alloc_ids["abi.input_token_ids"], 0),
                (9, alloc_ids["abi.input_positions"], 0),
                (10, alloc_ids["abi.state_slot_ids"], 0),
                (11, alloc_ids["abi.save_token_rows"], 0),
                (12, alloc_ids["abi.sampling_cfgs"], 0),
                (13, alloc_ids["abi.completion_inputs"], 0),
                (14, alloc_ids["abi.rng_counters"], 0),
                (15, param_aid, fsp_prefill_off),
            ],
            barrier_before=0,
        )
    ]
    prefill_only_ops.extend(
        _build_inkling2_forward_ops(
            cfg=cfg, m=prefill_cap, alloc_ids=alloc_ids, param_arena=param_arena, pso_map=pso_map,
            scratch_layout=scratch_layout, cont_row_bytes=cont_spec.row_bytes, num_state_rows=num_state_rows,
            kv_cap=resolved_kv_cap, expert_mode=expert_mode, expert_meta=expert_meta, include_lm_head=False, first_op_barrier=2,
            tap_layer_ids=tap_ids, tap_capture_mode="all_rows_and_last" if tap_ids else "none",
        )
    )
    if spec_mode in ("mtp", "dflash2"):
        prefill_only_ops.extend(
            _build_inkling2_draft_ctx_write_ops(
                spec_mode=spec_mode,
                m=prefill_cap,
                cfg=cfg,
                alloc_ids=alloc_ids,
                param_arena=param_arena,
                pso_map=pso_map,
                scratch_layout=scratch_layout,
                draft_kv_caps=draft_kv_caps,
                use_accepted_count=False,
            )
        )
    prefill_only_ops.append(
        _dispatch_op(
            pso_map["ink2_finalize_prefill_only"],
            (1, 1, 1),
            (lane_cap, 1, 1),
            [
                (0, alloc_ids["abi.request_slots"], 0),
                (1, alloc_ids["abi.request_gens"], 0),
                (2, alloc_ids["abi.query_lengths"], 0),
                (3, alloc_ids["abi.consumed_tokens"], 0),
                (4, alloc_ids["executor.frame_index"], 0),
                (5, alloc_ids["executor.submission_sequence"], 0),
                (6, alloc_ids["executor.completion_records"], 0),
                (7, param_aid, fsp_prefill_off),
            ],
            barrier_before=2,
        )
    )

    # 2. TerminalPrefill
    term_prefill_ops: list[dict[str, Any]] = [prefill_only_ops[0]]
    term_prefill_ops.extend(
        _build_inkling2_forward_ops(
            cfg=cfg, m=prefill_cap, alloc_ids=alloc_ids, param_arena=param_arena, pso_map=pso_map,
            scratch_layout=scratch_layout, cont_row_bytes=cont_spec.row_bytes, num_state_rows=num_state_rows,
            kv_cap=resolved_kv_cap, expert_mode=expert_mode, expert_meta=expert_meta, include_lm_head=True,
            terminal_gather_last_row=True, first_op_barrier=2,
            tap_layer_ids=tap_ids, tap_capture_mode="all_rows_and_last" if tap_ids else "none",
        )
    )
    if spec_mode in ("mtp", "dflash2"):
        term_prefill_ops.extend(
            _build_inkling2_draft_ctx_write_ops(
                spec_mode=spec_mode,
                m=prefill_cap,
                cfg=cfg,
                alloc_ids=alloc_ids,
                param_arena=param_arena,
                pso_map=pso_map,
                scratch_layout=scratch_layout,
                draft_kv_caps=draft_kv_caps,
                use_accepted_count=False,
            )
        )
    _emit_sample_and_finalize(term_prefill_ops, fsp_prefill_off)

    # 3. Decode (b=1)
    decode_b1_ops: list[dict[str, Any]] = [
        _dispatch_op(
            pso_map["ink2_prepare_decode_step"],
            (1, 1, 1),
            (1, 1, 1),
            [
                (0, alloc_ids["abi.request_slots"], 0),
                (1, alloc_ids["abi.request_gens"], 0),
                (2, alloc_ids["abi.decode_tokens"], 0),
                (3, alloc_ids["abi.decode_positions"], 0),
                (4, alloc_ids["abi.consumed_tokens"], 0),
                (5, alloc_ids["abi.sampling_params"], 0),
                (6, alloc_ids["abi.step_state"], 0),
                (7, alloc_ids["abi.input_token_ids"], 0),
                (8, alloc_ids["abi.input_positions"], 0),
                (9, alloc_ids["abi.state_slot_ids"], 0),
                (10, alloc_ids["abi.sampling_cfgs"], 0),
                (11, alloc_ids["abi.completion_inputs"], 0),
                (12, alloc_ids["abi.rng_counters"], 0),
                (13, param_aid, fsp_decode_off),
            ],
            barrier_before=0,
        )
    ]
    decode_b1_ops.extend(
        _build_inkling2_forward_ops(
            cfg=cfg, m=1, alloc_ids=alloc_ids, param_arena=param_arena, pso_map=pso_map,
            scratch_layout=scratch_layout, cont_row_bytes=cont_spec.row_bytes, num_state_rows=num_state_rows,
            kv_cap=resolved_kv_cap, expert_mode=expert_mode, expert_meta=expert_meta, include_lm_head=True, first_op_barrier=2,
            tap_layer_ids=tap_ids, tap_capture_mode="all_rows_and_row0" if tap_ids else "none",
        )
    )
    if spec_mode in ("mtp", "dflash2"):
        decode_b1_ops.extend(
            _build_inkling2_draft_ctx_write_ops(
                spec_mode=spec_mode,
                m=1,
                cfg=cfg,
                alloc_ids=alloc_ids,
                param_arena=param_arena,
                pso_map=pso_map,
                scratch_layout=scratch_layout,
                draft_kv_caps=draft_kv_caps,
                use_accepted_count=False,
            )
        )
    _emit_sample_and_finalize(decode_b1_ops, fsp_decode_off)

    # Direct replay programs for parity testing (`direct_prefill` & `direct_decode`)
    direct_prefill_ops = _build_inkling2_forward_ops(
        cfg=cfg, m=prefill_cap, alloc_ids=alloc_ids, param_arena=param_arena, pso_map=pso_map,
        scratch_layout=scratch_layout, cont_row_bytes=cont_spec.row_bytes, num_state_rows=num_state_rows,
        kv_cap=resolved_kv_cap, expert_mode=expert_mode, expert_meta=expert_meta, include_lm_head=True, first_op_barrier=0,
    )
    direct_decode_ops = _build_inkling2_forward_ops(
        cfg=cfg, m=1, alloc_ids=alloc_ids, param_arena=param_arena, pso_map=pso_map,
        scratch_layout=scratch_layout, cont_row_bytes=cont_spec.row_bytes, num_state_rows=num_state_rows,
        kv_cap=resolved_kv_cap, expert_mode=expert_mode, expert_meta=expert_meta, include_lm_head=True, first_op_barrier=0,
    )

    programs_serialized: list[dict[str, Any]] = [
        {"name": f"prefill_{prefill_cap}", "ops": prefill_only_ops},
        {"name": f"terminal_prefill_{prefill_cap}", "ops": term_prefill_ops},
        {"name": "decode_b1", "ops": decode_b1_ops},
        {"name": "direct_prefill", "ops": direct_prefill_ops},
        {"name": "direct_decode", "ops": direct_decode_ops},
    ]

    graphs_contract: list[dict[str, Any]] = [
        {
            "name": f"prefill_{prefill_cap}",
            "kind": "prefill",
            "batch_capacity": 1,
            "token_capacity": prefill_cap,
            "prefill_capacity": prefill_cap,
            "packed_token_capacity": prefill_cap,
            "state_rows_per_request": 1,
            "inputs": _live_inputs(is_prefill=True),
        },
        {
            "name": f"terminal_prefill_{prefill_cap}",
            "kind": "terminal_prefill",
            "batch_capacity": 1,
            "token_capacity": prefill_cap,
            "prefill_capacity": prefill_cap,
            "packed_token_capacity": prefill_cap,
            "state_rows_per_request": 1,
            "inputs": _live_inputs(is_prefill=True),
        },
        {
            "name": "decode_b1",
            "kind": "decode",
            "batch_capacity": 1,
            "token_capacity": 1,
            "prefill_capacity": 0,
            "packed_token_capacity": 1,
            "state_rows_per_request": 1,
            "inputs": _live_inputs(is_prefill=False),
        },
    ]

    # 4. Speculative (PROGRAM_KIND_SPECULATIVE = 8, draft_tokens = 7, verify_tokens = 8, ring_entries = 10)
    if spec_mode in ("mtp", "dflash2"):
        if not m3_available:
            raise RuntimeError(
                f"Real GPU speculative_{spec_mode}_b1_d7 requires M3 grain kernels "
                "(ring_verify, dflash2_draft, mtp_dspark) to be registered in grain"
            )
        rv_p_off = param_arena.add(
            f"rv_b1_{cfg.vocab_size}_{cfg.unpadded_vocab_size}",
            grain.pack_ring_verify_params(
                1,
                RUNG3_MAX_DRAFT_TOKENS,
                cfg.ring_entries,
                cfg.vocab_size,
                cfg.unpadded_vocab_size,
                0.0,
                0,
                1.0,
                0,
                cfg.vocab_size,
                num_state_rows,
            ),
        )
        ring_ops = [
            _dispatch_op(
                pso_map["ring_verify_accept"],
                (1, 1, 1),
                (256, 1, 1),
                [
                    (0, alloc_ids["abi.logits_out"], 0),
                    (1, alloc_ids["ring.draft_tokens"], 0),
                    (2, alloc_ids["ring.draft_probs"], 0),
                    (3, alloc_ids["ring.draft_counts"], 0),
                    (4, alloc_ids["abi.state_slot_ids"], 0),
                    (5, alloc_ids["abi.rng_seeds"], 0),
                    (6, alloc_ids["abi.rng_counters"], 0),
                    (7, alloc_ids["ring.accepted_count"], 0),
                    (8, alloc_ids["ring.emitted_tokens"], 0),
                    (9, param_aid, rv_p_off),
                ],
                barrier_before=0,
            ),
            _dispatch_op(
                pso_map["ring_commit_advance"],
                (1, 1, 1),
                (32, 1, 1),
                [
                    (0, alloc_ids["abi.state_slot_ids"], 0),
                    (1, alloc_ids["ring.accepted_count"], 0),
                    (2, alloc_ids["ring.emitted_tokens"], 0),
                    (3, alloc_ids["ring.base_positions"], 0),
                    (4, alloc_ids["ring.head"], 0),
                    (5, alloc_ids["ring.count"], 0),
                    (6, alloc_ids["ring.token_pos"], 0),
                    (7, alloc_ids["ring.token_ids"], 0),
                    (8, alloc_ids["ring.valid"], 0),
                    (9, param_aid, rv_p_off),
                ],
                barrier_before=2,
            ),
            _dispatch_op(
                pso_map["ring_rollback_discard"],
                (1, 1, 1),
                (32, 1, 1),
                [
                    (0, alloc_ids["abi.state_slot_ids"], 0),
                    (1, alloc_ids["ring.accepted_count"], 0),
                    (2, alloc_ids["ring.draft_counts"], 0),
                    (3, alloc_ids["ring.head"], 0),
                    (4, alloc_ids["ring.token_pos"], 0),
                    (5, alloc_ids["ring.token_ids"], 0),
                    (6, alloc_ids["ring.valid"], 0),
                    (7, param_aid, rv_p_off),
                ],
                barrier_before=2,
            ),
        ]
        programs_serialized.append({"name": "ring_verify_10entry", "ops": ring_ops})

        spec_ops = _build_inkling2_speculative_program_ops(
            spec_mode=spec_mode,
            cfg=cfg,
            alloc_ids=alloc_ids,
            param_arena=param_arena,
            pso_map=pso_map,
            scratch_layout=scratch_layout,
            cont_row_bytes=cont_spec.row_bytes,
            num_state_rows=num_state_rows,
            kv_cap=resolved_kv_cap,
            lane_cap=lane_cap,
            t_cap=t_cap,
            max_pages_per_seq=max_pages_per_seq,
            expert_mode=expert_mode,
            expert_meta=expert_meta,
            fsp_decode_off=fsp_decode_off,
            draft_kv_caps=draft_kv_caps,
        )

        spec_prog_name = f"speculative_{spec_mode}_b1_d{RUNG3_MAX_DRAFT_TOKENS}"
        programs_serialized.append({"name": spec_prog_name, "ops": spec_ops})
        graphs_contract.append(
            {
                "name": spec_prog_name,
                "kind": PROGRAM_KIND_SPECULATIVE,
                "batch_capacity": 1,
                "token_capacity": RUNG3_VERIFY_WIDTH,
                "prefill_capacity": 0,
                "draft_tokens": RUNG3_MAX_DRAFT_TOKENS,
                "verify_tokens": RUNG3_VERIFY_WIDTH,
                "packed_token_capacity": RUNG3_VERIFY_WIDTH,
                "state_rows_per_request": 1,
                "inputs": _live_inputs(is_prefill=False, is_speculative=True),
            }
        )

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

    with tempfile.TemporaryDirectory(prefix="rung3_inkling2_mtl4_") as tmp_dir:
        archive_path = Path(tmp_dir) / "inkling2_mini.mtl4archive"
        compile_report = dict(crucible.compile_mtl4_archive(compile_specs, str(archive_path)))

        if signing_key_hex is None:
            signing_key_hex, public_key_hex = crucible.generate_ed25519_keypair()
        else:
            public_key_hex = ""

        resolved_model_id = model_id or "thinkingmachines/Inkling-2-Mini"
        identity_hash = hashlib.blake2b(
            f"{resolved_model_id}|{arm.name}|{spec_mode}|L{cfg.num_hidden_layers}->{cfg.num_logical_layers}|H{cfg.hidden_size}|ring{cfg.ring_entries}".encode("utf-8"),
            digest_size=12,
        ).hexdigest()

        contract_dict: dict[str, Any] = {
            "model_id": resolved_model_id,
            "identity": f"inkling2_mini:{arm.name}:{spec_mode}:{identity_hash}",
            "hardware_identity": "apple10-metal4",
            "execution_abi": 6,
            "model_contract_version": 3,
            "payload_format_version": 2,
            "vocab": {
                "vocabulary": cfg.unpadded_vocab_size,
                "input_vocabulary": cfg.vocab_size,
                "eos_token_ids": [cfg.eos_token_id],
                "rejected_tokens": [],
            },
            "sampling_defaults": {
                "temperature": INKLING2_MINI_DEFAULT_SAMPLING.temperature,
                "top_k": min(INKLING2_MINI_DEFAULT_SAMPLING.top_k, cfg.unpadded_vocab_size),
                "top_p": INKLING2_MINI_DEFAULT_SAMPLING.top_p,
                "min_p": INKLING2_MINI_DEFAULT_SAMPLING.min_p,
                "repetition_penalty": INKLING2_MINI_DEFAULT_SAMPLING.repetition_penalty,
                "presence_penalty": INKLING2_MINI_DEFAULT_SAMPLING.presence_penalty,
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
                "tools": {"kind": 8, "wrapping_newlines": 1, "tag_separator": "\n"},
                "reasoning": {
                    "kind": 1,
                    "open": "<think>",
                    "close": "</think>",
                    "wrapping_newlines": 0,
                    "terminal_markers": [],
                },
                "position_dimensions": 1,
                "assistant_marker": "assistant",
                "message_end_markers": ["<|im_end|>"],
            },
            "cache_geometry": {
                "page_tokens": cfg.page_tokens,
                "planes": kv_planes_contract,
                "row_plane_name": "state.continuation_pool",
                "row_bytes": cont_spec.row_bytes,
            },
            "continuation": {
                "row_bytes": cont_spec.row_bytes,
                "state_rows_per_request": 1,
                "regions": [
                    {"name": r.name, "offset_bytes": r.offset_bytes, "size_bytes": r.size_bytes}
                    for r in cont_spec.regions
                ],
            },
            "max_active": max_active,
            "max_sequence_tokens": cfg.context_limit,
            "prefill_chunk_size": RUNG3_PREFILL_CHUNK_SIZE,
            "page_tokens": cfg.page_tokens,
            "completion_token_capacity": t_cap,
            "speculative": {
                "method": spec_mode,
                "draft_tokens": RUNG3_MAX_DRAFT_TOKENS if spec_mode != "none" else 0,
                "ring_entries": cfg.ring_entries if spec_mode != "none" else 0,
                "target_layer_ids": [5, 23, 41, 48] if spec_mode != "none" else [],
                "ple_storage": "none",
                "valid_vocabulary": cfg.unpadded_vocab_size,
            },
            "graphs": graphs_contract,
            "allocations": allocations,
            "deployment_id": f"apple10-tp1-{arm.name}-{spec_mode}",
            "tensor_parallel": 1,
            "rank": 0,
            "publisher_namespace": publisher_id,
            "publisher": {
                "namespace": publisher_id,
                "development": True,
                "license_name": "Apache-2.0",
            },
        }

        export_report = dict(
            crucible.export_ingot(
                json.dumps(contract_dict),
                payloads,
                str(archive_path),
                str(out_path),
                output_format,
                signing_key_hex,
                publisher_id,
                json.dumps(program_bundle),
                {
                    "tokenizer.json": tokenizer_bytes,
                    "chat_template.jinja": chat_template_bytes,
                },
            )
        )
        public_key_hex = str(export_report.get("public_key_hex", public_key_hex))
        if public_key_hex:
            trust_obj = {
                "publishers": [
                    {
                        "name": publisher_id,
                        "namespace": publisher_id,
                        "public_key": list(bytes.fromhex(public_key_hex)),
                        "development": True,
                    }
                ],
                "revoked_fingerprints": [],
            }
            trust_path = (
                out_path / "publisher.json"
                if out_path.is_dir()
                else out_path.with_suffix(".publisher.json")
            )
            trust_path.write_text(json.dumps(trust_obj, indent=2) + "\n", encoding="utf-8")

    return ExportedInkling2MiniBundle(
        ingot_path=out_path,
        output_format=output_format,
        arm_name=arm.name,
        speculative_method=spec_mode,
        config=cfg,
        signing_key_hex=signing_key_hex,
        public_key_hex=public_key_hex,
        publisher_id=publisher_id,
        alloc_ids=alloc_ids,
        pipelines=pipeline_specs,
        program_bundle=program_bundle,
        export_report=export_report,
        total_weight_bytes=total_weight_bytes,
        kv_unit_bytes=kv_unit_bytes,
        kv_cap=resolved_kv_cap,
        num_state_rows=num_state_rows,
        state_row_bytes=cont_spec.row_bytes,
        max_active=max_active,
        ring_entries=cfg.ring_entries,
        reference_model=ref_model,
        extra_metadata={
            "compile_report": compile_report,
            "m3_grain_kernels_wired": m3_available,
            "speculative_method": spec_mode,
            "program_kind_speculative": PROGRAM_KIND_SPECULATIVE,
            "draft_tokens": RUNG3_MAX_DRAFT_TOKENS if spec_mode != "none" else 0,
            "ring_entries": cfg.ring_entries,
            "prefill_cap": prefill_cap,
            "scratch_bytes": scratch_bytes,
            "draft_kv_byte_sizes": draft_kv_byte_sizes,
            "grammar_mask_bytes": align_up(lane_cap * ((cfg.vocab_size + 31) // 32) * 4, 256),
        },
    )


class Inkling2MiniMetalRunner:
    """Zero-JIT Metal 4 replay runner for exported Rung 3 ``Inkling-2-Mini`` ingots."""

    def __init__(self, bundle: ExportedInkling2MiniBundle) -> None:
        self.bundle = bundle
        self.cfg = bundle.config
        self.alloc_ids = dict(bundle.alloc_ids)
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

        # Allocate dynamic ContinuationPool (row 0 = immutable zeroed null row)
        self._cont_bytes = bundle.num_state_rows * bundle.state_row_bytes
        self.replay.allocate_buffer(self.alloc_ids["state.continuation_pool"], self._cont_bytes, False)

        # Allocate dynamic KV planes (one K and one V plane per logical visit)
        self._kv_plane_bytes = max(
            bundle.kv_cap * self.cfg.num_key_value_heads * self.cfg.head_dim * 2,
            ((bundle.kv_cap + self.cfg.page_tokens - 1) // self.cfg.page_tokens) * bundle.kv_unit_bytes,
        )
        for v_idx in range(self.cfg.num_logical_layers):
            self.replay.allocate_buffer(self.alloc_ids[f"kv.V{v_idx}.k"], self._kv_plane_bytes, False)
            self.replay.allocate_buffer(self.alloc_ids[f"kv.V{v_idx}.v"], self._kv_plane_bytes, False)

        self._ring_buf_sizes = {
            "ring.head": align_up(bundle.num_state_rows * 4, 256),
            "ring.count": align_up(bundle.num_state_rows * 4, 256),
            "ring.token_pos": align_up(bundle.num_state_rows * self.cfg.ring_entries * 4, 256),
            "ring.token_ids": align_up(bundle.num_state_rows * self.cfg.ring_entries * 4, 256),
            "ring.valid": align_up(bundle.num_state_rows * self.cfg.ring_entries * 4, 256),
        }
        if "state.spec_target_hidden" in self.alloc_ids:
            num_taps_max = max(len(self.cfg.dflash2_config.target_layer_ids), len(self.cfg.mtp_config.target_layer_ids))
            self._ring_buf_sizes["state.spec_target_hidden"] = align_up(
                bundle.num_state_rows * num_taps_max * self.cfg.hidden_size * 2, 256
            )
        self._draft_kv_sizes: dict[str, int] = dict(bundle.extra_metadata.get("draft_kv_byte_sizes", {}))
        self._grammar_mask_bytes: int = int(
            bundle.extra_metadata.get(
                "grammar_mask_bytes",
                align_up(((self.cfg.vocab_size + 31) // 32) * 4, 256),
            )
        )
        self._prog_ops: dict[str, list[dict[str, Any]]] = {}
        for prog in bundle.program_bundle["programs"]:
            self._prog_ops[prog["name"]] = [_bundle_op_to_replay_op(op) for op in prog["ops"]]
        self.clear_kv_and_state()

    def clear_kv_and_state(self) -> None:
        self.replay.write_buffer(self.alloc_ids["state.continuation_pool"], bytes(self._cont_bytes), 0)
        kv_zeros = bytes(self._kv_plane_bytes)
        for v_idx in range(self.cfg.num_logical_layers):
            self.replay.write_buffer(self.alloc_ids[f"kv.V{v_idx}.k"], kv_zeros, 0)
            self.replay.write_buffer(self.alloc_ids[f"kv.V{v_idx}.v"], kv_zeros, 0)
        for name, nbytes in self._draft_kv_sizes.items():
            if name in self.alloc_ids:
                self.replay.write_buffer(self.alloc_ids[name], bytes(nbytes), 0)
        for name, nbytes in self._ring_buf_sizes.items():
            self.replay.write_buffer(self.alloc_ids[name], bytes(nbytes), 0)
        if "abi.grammar_mask" in self.alloc_ids:
            self.replay.write_buffer(self.alloc_ids["abi.grammar_mask"], bytes([0xFF]) * self._grammar_mask_bytes, 0)

    def verify_null_row_zero(self) -> bool:
        row0 = self.replay.read_buffer(self.alloc_ids["state.continuation_pool"], 0, self.bundle.state_row_bytes)
        if any(b != 0 for b in row0):
            return False
        if "state.spec_target_hidden" in self.alloc_ids:
            num_taps_max = max(len(self.cfg.dflash2_config.target_layer_ids), len(self.cfg.mtp_config.target_layer_ids))
            tap_row0 = self.replay.read_buffer(
                self.alloc_ids["state.spec_target_hidden"], 0, num_taps_max * self.cfg.hidden_size * 2
            )
            if any(b != 0 for b in tap_row0):
                return False
        head0 = np.frombuffer(self.replay.read_buffer(self.alloc_ids["ring.head"], 0, 4), dtype=np.uint32)[0]
        cnt0 = np.frombuffer(self.replay.read_buffer(self.alloc_ids["ring.count"], 0, 4), dtype=np.uint32)[0]
        return int(head0) == 0 and int(cnt0) == 0

    def run_prefill(
        self,
        token_ids: list[int],
        positions: list[int],
        *,
        state_slot: int = 1,
        poison_scratch: bool = True,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Execute direct looped-core prefill on Metal 4 GPU and return FP32 logits ``[T, V]``."""
        m_cap = int(self.bundle.extra_metadata.get("prefill_cap", 16))
        t_pad = np.zeros((m_cap,), dtype=np.int32)
        p_pad = np.full((m_cap,), -1, dtype=np.int32)
        n = min(len(token_ids), m_cap)
        t_pad[:n] = np.asarray(token_ids[:n], dtype=np.int32)
        p_pad[:n] = np.asarray(positions[:n], dtype=np.int32)
        self.replay.write_buffer(self.alloc_ids["abi.input_token_ids"], t_pad.tobytes(), 0)
        self.replay.write_buffer(self.alloc_ids["abi.input_positions"], p_pad.tobytes(), 0)
        self.replay.write_buffer(self.alloc_ids["abi.state_slot_ids"], np.array([state_slot], dtype=np.int32).tobytes(), 0)
        report = dict(self.replay.replay_program(self._prog_ops["direct_prefill"], poison_scratch))
        raw = self.replay.read_buffer(self.alloc_ids["abi.logits_out"], 0, n * self.cfg.vocab_size * 4)
        logits = np.frombuffer(raw, dtype=np.float32).reshape(n, self.cfg.vocab_size).copy()
        return logits, report

    def run_decode(
        self,
        token_id: int,
        position: int,
        *,
        state_slot: int = 1,
        poison_scratch: bool = True,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Execute single-token looped-core decode on Metal 4 GPU and return FP32 logits ``[1, V]``."""
        self.replay.write_buffer(self.alloc_ids["abi.input_token_ids"], np.array([token_id], dtype=np.int32).tobytes(), 0)
        self.replay.write_buffer(self.alloc_ids["abi.input_positions"], np.array([position], dtype=np.int32).tobytes(), 0)
        self.replay.write_buffer(self.alloc_ids["abi.state_slot_ids"], np.array([state_slot], dtype=np.int32).tobytes(), 0)
        report = dict(self.replay.replay_program(self._prog_ops["direct_decode"], poison_scratch))
        raw = self.replay.read_buffer(self.alloc_ids["abi.logits_out"], 0, self.cfg.vocab_size * 4)
        logits = np.frombuffer(raw, dtype=np.float32).reshape(1, self.cfg.vocab_size).copy()
        return logits, report

    def verify_poisoned_scratch_bit_exact(
        self,
        token_ids: list[int],
        positions: list[int],
        *,
        state_slot: int = 1,
    ) -> tuple[bool, float]:
        """Prove ``0x7FC0_DEAD`` poisoned scratch produces ``0.0`` diff vs zeroed scratch."""
        self.clear_kv_and_state()
        scratch_bytes = int(self.bundle.extra_metadata.get("scratch_bytes", 0))
        if scratch_bytes > 0:
            self.replay.write_buffer(self.alloc_ids["scratch_arena"], bytes(scratch_bytes), 0)
        lg_zero, _ = self.run_prefill(token_ids, positions, state_slot=state_slot, poison_scratch=False)
        self.clear_kv_and_state()
        lg_poison, _ = self.run_prefill(token_ids, positions, state_slot=state_slot, poison_scratch=True)
        # Mask out -inf padded vocab entries identically before diff
        both_inf = np.isneginf(lg_zero) & np.isneginf(lg_poison)
        if not np.array_equal(np.isneginf(lg_zero), np.isneginf(lg_poison)):
            return False, float("inf")
        z_clean = np.where(both_inf, 0.0, lg_zero)
        p_clean = np.where(both_inf, 0.0, lg_poison)
        max_diff = float(np.max(np.abs(z_clean - p_clean)))
        return max_diff == 0.0, max_diff

    def run_ring_verify_10entry_gpu(
        self,
        target_logits: np.ndarray,  # [K + 1, V]
        draft_tokens: list[int],
        *,
        initial_head: int = 8,
        base_position: int = 100,
        state_slot: int = 1,
    ) -> dict[str, Any]:
        """Execute ``grain``'s 3-launch 10-entry rotated ring verify (``#120``) on Metal 4 GPU."""
        if "ring_verify_10entry" not in self._prog_ops:
            raise RuntimeError("ring_verify_10entry program requires M3 grain kernels + speculative mode")
        k_drafts = len(draft_tokens)
        padded_logits = np.zeros((RUNG3_VERIFY_WIDTH, self.cfg.vocab_size), dtype=np.float32)
        padded_logits[: k_drafts + 1, : target_logits.shape[1]] = target_logits.astype(np.float32)
        d_pad = np.zeros((RUNG3_MAX_DRAFT_TOKENS,), dtype=np.int32)
        d_pad[:k_drafts] = np.asarray(draft_tokens, dtype=np.int32)

        self.replay.write_buffer(self.alloc_ids["abi.logits_out"], padded_logits.tobytes(), 0)
        self.replay.write_buffer(self.alloc_ids["ring.draft_tokens"], d_pad.tobytes(), 0)
        self.replay.write_buffer(self.alloc_ids["ring.draft_probs"], np.ones((RUNG3_MAX_DRAFT_TOKENS,), dtype=np.float32).tobytes(), 0)
        self.replay.write_buffer(self.alloc_ids["ring.draft_counts"], np.array([k_drafts], dtype=np.uint32).tobytes(), 0)
        self.replay.write_buffer(self.alloc_ids["abi.state_slot_ids"], np.array([state_slot], dtype=np.int32).tobytes(), 0)
        self.replay.write_buffer(self.alloc_ids["ring.base_positions"], np.array([base_position], dtype=np.int32).tobytes(), 0)
        self.replay.write_buffer(self.alloc_ids["ring.head"], np.array([initial_head], dtype=np.uint32).tobytes(), state_slot * 4)

        self.replay.replay_program(self._prog_ops["ring_verify_10entry"], True)

        acc = int(np.frombuffer(self.replay.read_buffer(self.alloc_ids["ring.accepted_count"], 0, 4), dtype=np.uint32)[0])
        emitted = np.frombuffer(
            self.replay.read_buffer(self.alloc_ids["ring.emitted_tokens"], 0, RUNG3_VERIFY_WIDTH * 4), dtype=np.int32
        )[:acc].tolist()
        new_head = int(np.frombuffer(self.replay.read_buffer(self.alloc_ids["ring.head"], state_slot * 4, 4), dtype=np.uint32)[0])
        return {
            "old_head": initial_head,
            "accepted_emitted_count": acc,
            "emitted_tokens": emitted,
            "new_head": new_head,
            "null_row_zero": self.verify_null_row_zero(),
        }

    def benchmark_ssd_prefix_restore(self, snapshot_dir: Path, *, state_slot: int = 1) -> dict[str, Any]:
        """Snapshot a live continuation row to disk and restore it, verifying ``< 0.5 s`` & bit-exactness."""
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        snap_file = snapshot_dir / "inkling2_prefix_snapshot.bin"
        row_off = state_slot * self.bundle.state_row_bytes
        row_bytes = self.replay.read_buffer(self.alloc_ids["state.continuation_pool"], row_off, self.bundle.state_row_bytes)
        expected_sha = hashlib.sha256(row_bytes).hexdigest()
        snap_file.write_bytes(row_bytes)

        self.replay.write_buffer(self.alloc_ids["state.continuation_pool"], bytes(self._cont_bytes), 0)
        t0 = time.perf_counter()
        restored = snap_file.read_bytes()
        self.replay.write_buffer(self.alloc_ids["state.continuation_pool"], restored, row_off)
        restore_s = time.perf_counter() - t0
        actual = self.replay.read_buffer(self.alloc_ids["state.continuation_pool"], row_off, self.bundle.state_row_bytes)
        return {
            "snapshot_bytes": len(row_bytes),
            "restore_seconds": round(restore_s, 6),
            "bit_exact": hashlib.sha256(actual).hexdigest() == expected_sha,
            "under_500ms": restore_s < 0.5,
        }


__all__ = [
    "INKLING2_GLUE_MSL",
    "REQUIRED_INKLING2_M3_GRAIN_KERNELS",
    "ExportedInkling2MiniBundle",
    "Inkling2MiniMetalRunner",
    "export_inkling2_mini_ingot",
    "has_inkling2_m3_grain_kernels",
]
