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
from dataclasses import dataclass, field, replace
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

struct Ink2FusedQgrkvParams {
    uint32_t M;
    uint32_t K;
    uint32_t n_q;
    uint32_t n_gate;
    uint32_t n_rel;
    uint32_t n_k;
    uint32_t n_v;
    uint32_t n_sink;
};
static_assert(sizeof(Ink2FusedQgrkvParams) == 32, "Ink2FusedQgrkvParams must be 32 bytes");

struct Ink2CrossPassMultiParams {
    uint32_t M;
    uint32_t H;
    uint32_t num_streams;
    uint32_t base_stream_idx;
    uint32_t gate_rank;
    uint32_t num_gates;
    uint32_t src_multi;
    float    eps;
};
static_assert(sizeof(Ink2CrossPassMultiParams) == 32, "Ink2CrossPassMultiParams must be 32 bytes");

struct Ink2FusedKvClipParams {
    uint32_t M;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t D;
    uint32_t d_rel;
    uint32_t is_local;
    uint32_t log_floor;
    uint32_t kv_cap;
    float    qk_clip;
    float    rel_clip;
    float    eps;
    float    log_alpha;
    uint32_t W;
    uint32_t is_dynamic;
    uint32_t state_row_bytes;
    uint32_t k_hist_off;
    uint32_t v_hist_off;
    uint32_t num_state_rows;
    uint32_t k_log_elem_off;
    uint32_t v_log_elem_off;
    uint32_t page_tokens;
    uint32_t max_pages_per_seq;
    uint32_t _pad2;
    uint32_t _pad3;
};
static_assert(sizeof(Ink2FusedKvClipParams) == 96, "Ink2FusedKvClipParams must be 96 bytes");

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
    uint32_t page_tokens;
    uint32_t max_pages_per_seq;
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
    float4 acc = float4(0.0f);
    uint k_tail = 0u;
    if (((p.A_stride & 7u) == 0u) && ((p.B_stride & 7u) == 0u)) {
        const uint nvec8 = p.K >> 3u;
        const device uint4* a8 = reinterpret_cast<device const uint4*>(A_ptr + a_row);
        const device uint4* b8 = reinterpret_cast<device const uint4*>(B_ptr + b_row);
        for (uint v = lane; v < nvec8; v += 32u) {
            const uint4 av = a8[v];
            const uint4 bv = b8[v];
            acc = fma(float4(as_type<bfloat4>(av.xy)), float4(as_type<bfloat4>(bv.xy)), acc);
            acc = fma(float4(as_type<bfloat4>(av.zw)), float4(as_type<bfloat4>(bv.zw)), acc);
        }
        k_tail = nvec8 << 3u;
    } else if (((p.A_stride & 3u) == 0u) && ((p.B_stride & 3u) == 0u)) {
        const uint nvec8 = p.K >> 3u;
        const device bfloat4* a4 = reinterpret_cast<device const bfloat4*>(A_ptr + a_row);
        const device bfloat4* b4 = reinterpret_cast<device const bfloat4*>(B_ptr + b_row);
        for (uint v = lane; v < nvec8; v += 32u) {
            const uint idx = v * 2u;
            acc = fma(float4(a4[idx]),      float4(b4[idx]),      acc);
            acc = fma(float4(a4[idx + 1u]), float4(b4[idx + 1u]), acc);
        }
        k_tail = nvec8 << 3u;
    }
    float sum = (acc.x + acc.y) + (acc.z + acc.w);
    for (uint k = k_tail + lane; k < p.K; k += 32u) {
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

    const bool aligned8 = ((p.A_stride & 7u) == 0u) && ((p.B_stride & 7u) == 0u);
    const bool aligned4 = ((p.A_stride & 3u) == 0u) && ((p.B_stride & 3u) == 0u);
    uint k_tail = 0u;
    if (aligned8) {
        const uint nvec8 = p.K >> 3u;
        const device uint4* b8 = reinterpret_cast<device const uint4*>(B_ptr + b_row);
        const device uint4* a0 = reinterpret_cast<device const uint4*>(A_ptr + ar0);
        const device uint4* a1 = reinterpret_cast<device const uint4*>(A_ptr + ar1);
        const device uint4* a2 = reinterpret_cast<device const uint4*>(A_ptr + ar2);
        const device uint4* a3 = reinterpret_cast<device const uint4*>(A_ptr + ar3);
        const device uint4* a4 = reinterpret_cast<device const uint4*>(A_ptr + ar4);
        const device uint4* a5 = reinterpret_cast<device const uint4*>(A_ptr + ar5);
        const device uint4* a6 = reinterpret_cast<device const uint4*>(A_ptr + ar6);
        const device uint4* a7 = reinterpret_cast<device const uint4*>(A_ptr + ar7);

        if (m_cnt == 8u) {
            for (uint v = lane; v < nvec8; v += 32u) {
                const uint4 wv = b8[v];
                const float4 bv0 = float4(as_type<bfloat4>(wv.xy));
                const float4 bv1 = float4(as_type<bfloat4>(wv.zw));
                { const uint4 av = a0[v]; acc0 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
                { const uint4 av = a1[v]; acc1 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
                { const uint4 av = a2[v]; acc2 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
                { const uint4 av = a3[v]; acc3 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
                { const uint4 av = a4[v]; acc4 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
                { const uint4 av = a5[v]; acc5 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
                { const uint4 av = a6[v]; acc6 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
                { const uint4 av = a7[v]; acc7 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
            }
        } else if (m_cnt == 7u) {
            for (uint v = lane; v < nvec8; v += 32u) {
                const uint4 wv = b8[v];
                const float4 bv0 = float4(as_type<bfloat4>(wv.xy));
                const float4 bv1 = float4(as_type<bfloat4>(wv.zw));
                { const uint4 av = a0[v]; acc0 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
                { const uint4 av = a1[v]; acc1 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
                { const uint4 av = a2[v]; acc2 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
                { const uint4 av = a3[v]; acc3 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
                { const uint4 av = a4[v]; acc4 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
                { const uint4 av = a5[v]; acc5 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
                { const uint4 av = a6[v]; acc6 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
            }
        } else {
            for (uint v = lane; v < nvec8; v += 32u) {
                const uint4 wv = b8[v];
                const float4 bv0 = float4(as_type<bfloat4>(wv.xy));
                const float4 bv1 = float4(as_type<bfloat4>(wv.zw));
                { const uint4 av = a0[v]; acc0 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
                if (m_cnt > 1u) { const uint4 av = a1[v]; acc1 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
                if (m_cnt > 2u) { const uint4 av = a2[v]; acc2 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
                if (m_cnt > 3u) { const uint4 av = a3[v]; acc3 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
                if (m_cnt > 4u) { const uint4 av = a4[v]; acc4 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
                if (m_cnt > 5u) { const uint4 av = a5[v]; acc5 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
            }
        }
        k_tail = nvec8 << 3u;
    } else if (aligned4) {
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

// Hardware simdgroup_bfloat8x8 MMA BF16 small-M GEMM (M >= 2, K % 64 == 0).
// Coalesced 32-byte uint4 weight staging (stride 72, zero bank conflicts) + zero-barrier direct-A K-loop
// for M=8 (and shared double-buffered tg_Ab for M < 8 such as draft M=7 -> ~271-275 GB/s on lm_head!).
// p._pad0 selects N-tile mode (all tg = (128, 1, 1), 6.9 KiB shared tg_pool -> max occupancy!):
//   mode 0: N_tile = 32 (4 sg x 8 rows, K_tile = 64), grid = (div_ceil(N, 32), div_ceil(M, 8), 1)
//   mode 1: N_tile = 16 (2 N-slices x 2-way split-K, K_tile = 64), grid = (div_ceil(N, 16), div_ceil(M, 8), 1)
template <bool OutBF16>
[[kernel]] void ink2_gemm_smallm_bf16_mma_impl(
    device const bfloat* A_ptr       [[buffer(0)]],
    device const bfloat* B_ptr       [[buffer(1)]],
    device uchar* C_raw              [[buffer(2)]],
    constant Ink2GemmParams& p       [[buffer(3)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint m0 = tgid.y * 8u;
    if (m0 >= p.M) return;
    const uint m_cnt = min(8u, p.M - m0);
    const uint mode = p._pad0;

    threadgroup bfloat tg_pool[3456]; // 6.9 KiB shared across both modes!

    if (mode == 1u) {
        // Mode 1: N_tile = 16 (2 N-slices x 2-way split-K, K_tile = 64)
        const uint n_tg = tgid.x * 16u;
        if (n_tg >= p.N) return;
        const uint n_slice = simd_id & 1u;
        const uint k_split = simd_id >> 1u;
        const uint n_sg = n_tg + n_slice * 8u;
        const uint num_k64 = p.K >> 6u;
        const uint half_k = (num_k64 + 1u) >> 1u;
        const uint ks = k_split * half_k;
        const uint ke = min(ks + half_k, num_k64);

        threadgroup bfloat* tg_Wb = &tg_pool[simd_id * (8u * 72u)];
        threadgroup bfloat* tg_Ab_ks = &tg_pool[2304u + k_split * (8u * 72u)];
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        const uint w_r = lane >> 2u;         // 0..7
        const uint w_c16 = (lane & 3u) * 16u; // 0, 16, 32, 48
        const uint w_n = n_sg + w_r;
        const bool w_valid = (w_n < p.N);
        const ulong b_row = w_valid ? grain_offset_2d(w_n, p.B_stride, 0u) : 0ull;
        threadgroup uint4* w_dst = reinterpret_cast<threadgroup uint4*>(&tg_Wb[w_r * 72u + w_c16]);

        if (m_cnt == 8u) {
            const device bfloat* a_base = A_ptr + grain_offset_2d(m0, p.A_stride, 0u);
            for (uint b64 = ks; b64 < ke; ++b64) {
                const ulong k0 = ulong(b64) * 64ull;
                if (w_valid) {
                    const device uint4* bsrc = reinterpret_cast<device const uint4*>(B_ptr + b_row + k0 + ulong(w_c16));
                    w_dst[0] = bsrc[0];
                    w_dst[1] = bsrc[1];
                } else {
                    w_dst[0] = uint4(0u);
                    w_dst[1] = uint4(0u);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                GRAIN_UNROLL_FULL
                for (uint kk = 0u; kk < 64u; kk += 8u) {
                    simdgroup_bfloat8x8 ma, mb;
                    simdgroup_load(ma, a_base + k0 + kk, p.A_stride);
                    simdgroup_load(mb, &tg_Wb[kk], 72u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc, ma, mb, acc);
                }
            }
        } else {
            const bool a_valid = (w_r < m_cnt);
            const ulong a_row = a_valid ? grain_offset_2d(m0 + w_r, p.A_stride, 0u) : 0ull;
            threadgroup uint4* a_dst = reinterpret_cast<threadgroup uint4*>(&tg_Ab_ks[w_r * 72u + w_c16]);
            for (uint it = 0u; it < half_k; ++it) {
                const uint b64 = ks + it;
                const bool active = (b64 < ke);
                if (active) {
                    const ulong k0 = ulong(b64) * 64ull;
                    if (n_slice == 0u) {
                        if (a_valid) {
                            const device uint4* asrc = reinterpret_cast<device const uint4*>(A_ptr + a_row + k0 + ulong(w_c16));
                            a_dst[0] = asrc[0];
                            a_dst[1] = asrc[1];
                        } else {
                            a_dst[0] = uint4(0u);
                            a_dst[1] = uint4(0u);
                        }
                    }
                    if (w_valid) {
                        const device uint4* bsrc = reinterpret_cast<device const uint4*>(B_ptr + b_row + k0 + ulong(w_c16));
                        w_dst[0] = bsrc[0];
                        w_dst[1] = bsrc[1];
                    } else {
                        w_dst[0] = uint4(0u);
                        w_dst[1] = uint4(0u);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (active) {
                    GRAIN_UNROLL_FULL
                    for (uint kk = 0u; kk < 64u; kk += 8u) {
                        simdgroup_bfloat8x8 ma, mb;
                        simdgroup_load(ma, &tg_Ab_ks[kk], 72u);
                        simdgroup_load(mb, &tg_Wb[kk], 72u, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(acc, ma, mb, acc);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        threadgroup float* tg_C = reinterpret_cast<threadgroup float*>(&tg_pool[simd_id * 128u]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(acc, tg_C, 8u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k_split == 0u && n_sg < p.N) {
            threadgroup float* tg_C1 = reinterpret_cast<threadgroup float*>(&tg_pool[(simd_id + 2u) * 128u]);
            for (uint idx = lane; idx < 64u; idx += 32u) {
                const uint r = idx >> 3u, c = idx & 7u;
                if (r < m_cnt && (n_sg + c) < p.N) {
                    const float v = tg_C[idx] + tg_C1[idx];
                    const ulong c_off = grain_offset_2d(m0 + r, p.C_stride, n_sg + c);
                    if constexpr (OutBF16) {
                        reinterpret_cast<device bfloat*>(C_raw)[c_off] = bfloat(v);
                    } else {
                        reinterpret_cast<device float*>(C_raw)[c_off] = v;
                    }
                }
            }
        }
        return;
    }

    // Mode 0: N_tile = 32 (4 sg x 8 rows, K_tile = 64)
    const uint n_tg = tgid.x * 32u;
    if (n_tg >= p.N) return;
    const uint n_sg = n_tg + simd_id * 8u;

    threadgroup bfloat* tg_Wb = &tg_pool[simd_id * (8u * 72u)];
    threadgroup bfloat* tg_Ab0 = &tg_pool[2304u];
    threadgroup bfloat* tg_Ab1 = &tg_pool[2304u + 8u * 72u];
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint w_r = lane >> 2u;         // 0..7
    const uint w_c16 = (lane & 3u) * 16u; // 0, 16, 32, 48
    const uint w_n = n_sg + w_r;
    const bool w_valid = (w_n < p.N);
    const ulong b_row = w_valid ? grain_offset_2d(w_n, p.B_stride, 0u) : 0ull;
    threadgroup uint4* w_dst = reinterpret_cast<threadgroup uint4*>(&tg_Wb[w_r * 72u + w_c16]);

    if (m_cnt == 8u) {
        if (n_sg < p.N) {
            const device bfloat* a_base = A_ptr + grain_offset_2d(m0, p.A_stride, 0u);
            for (uint k = 0u; k < p.K; k += 64u) {
                if (w_valid) {
                    const device uint4* bsrc = reinterpret_cast<device const uint4*>(B_ptr + b_row + ulong(k + w_c16));
                    w_dst[0] = bsrc[0];
                    w_dst[1] = bsrc[1];
                } else {
                    w_dst[0] = uint4(0u);
                    w_dst[1] = uint4(0u);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                GRAIN_UNROLL_FULL
                for (uint kk = 0u; kk < 64u; kk += 8u) {
                    simdgroup_bfloat8x8 ma, mb;
                    simdgroup_load(ma, a_base + k + kk, p.A_stride);
                    simdgroup_load(mb, &tg_Wb[kk], 72u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc, ma, mb, acc);
                }
            }
            threadgroup float* tg_C = reinterpret_cast<threadgroup float*>(&tg_Wb[0]);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_store(acc, tg_C, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = lane; idx < 64u; idx += 32u) {
                const uint r = idx >> 3u, c = idx & 7u;
                if ((n_sg + c) < p.N) {
                    const ulong c_off = grain_offset_2d(m0 + r, p.C_stride, n_sg + c);
                    if constexpr (OutBF16) {
                        reinterpret_cast<device bfloat*>(C_raw)[c_off] = bfloat(tg_C[idx]);
                    } else {
                        reinterpret_cast<device float*>(C_raw)[c_off] = tg_C[idx];
                    }
                }
            }
        }
        return;
    }

    // m_cnt < 8 (e.g. M=7 draft lm_head): double-buffered shared tg_Ab across all 4 simdgroups!
    const uint a_r = tid >> 4u;
    const uint a_c = (tid & 15u) * 4u;
    const bool a_valid = (a_r < m_cnt);
    const ulong a_row = a_valid ? grain_offset_2d(m0 + a_r, p.A_stride, 0u) : 0ull;
    for (uint k = 0u; k < p.K; k += 64u) {
        threadgroup bfloat* tg_Ab_cur = (((k >> 6u) & 1u) == 0u) ? tg_Ab0 : tg_Ab1;
        *reinterpret_cast<threadgroup bfloat4*>(&tg_Ab_cur[a_r * 72u + a_c]) = a_valid
            ? *reinterpret_cast<device const bfloat4*>(A_ptr + a_row + ulong(k + a_c))
            : bfloat4(bfloat(0.0f));
        if (w_valid) {
            const device uint4* bsrc = reinterpret_cast<device const uint4*>(B_ptr + b_row + ulong(k + w_c16));
            w_dst[0] = bsrc[0];
            w_dst[1] = bsrc[1];
        } else {
            w_dst[0] = uint4(0u);
            w_dst[1] = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (n_sg < p.N) {
            GRAIN_UNROLL_FULL
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_bfloat8x8 ma, mb;
                simdgroup_load(ma, &tg_Ab_cur[kk], 72u);
                simdgroup_load(mb, &tg_Wb[kk], 72u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, ma, mb, acc);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (n_sg < p.N) {
        threadgroup float* tg_C = reinterpret_cast<threadgroup float*>(&tg_Wb[0]);
        simdgroup_store(acc, tg_C, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 64u; idx += 32u) {
            const uint r = idx >> 3u, c = idx & 7u;
            if (r < m_cnt && (n_sg + c) < p.N) {
                const ulong c_off = grain_offset_2d(m0 + r, p.C_stride, n_sg + c);
                if constexpr (OutBF16) {
                    reinterpret_cast<device bfloat*>(C_raw)[c_off] = bfloat(tg_C[idx]);
                } else {
                    reinterpret_cast<device float*>(C_raw)[c_off] = tg_C[idx];
                }
            }
        }
    }
}

template [[host_name("ink2_gemm_smallm_bf16_mma_f32")]] kernel void ink2_gemm_smallm_bf16_mma_impl<false>(
    device const bfloat*, device const bfloat*, device uchar*, constant Ink2GemmParams&, uint2, uint, uint, uint);
template [[host_name("ink2_gemm_smallm_bf16_mma_bf16")]] kernel void ink2_gemm_smallm_bf16_mma_impl<true>(
    device const bfloat*, device const bfloat*, device uchar*, constant Ink2GemmParams&, uint2, uint, uint, uint);

// Fused 6-projection BF16 attention GEMV (Q, gate, rel, K, V, optional sink) for M=1.
// Reads A_q/A_k/A_v per simdgroup (0 divergence!) with 16-byte uint4 coalesced loads.
// Cuts 288 dispatches -> 48 dispatches across all 48 Inkling-2-Mini visits!
// Dispatch: grid = (div_ceil(N_tot, 4), M, 1), tg = (128, 1, 1)
[[kernel]] void ink2_fused_qgrkv_bf16(
    device const bfloat* A_q          [[buffer(0)]],
    device const bfloat* A_k          [[buffer(1)]],
    device const bfloat* A_v          [[buffer(2)]],
    device const bfloat* W_qgrkv      [[buffer(3)]],
    device bfloat* Q_out              [[buffer(4)]],
    device bfloat* Gate_out           [[buffer(5)]],
    device bfloat* Rel_out            [[buffer(6)]],
    device bfloat* K_out              [[buffer(7)]],
    device bfloat* V_out              [[buffer(8)]],
    device float* Sink_out            [[buffer(9)]],
    constant Ink2FusedQgrkvParams& p  [[buffer(10)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    const uint n = tgid.x * 4u + simd_id;
    const uint m = tgid.y;
    const uint off0 = p.n_q;
    const uint off1 = off0 + p.n_gate;
    const uint off2 = off1 + p.n_rel;
    const uint off3 = off2 + p.n_k;
    const uint off4 = off3 + p.n_v;
    const uint n_tot = off4 + p.n_sink;
    if (n >= n_tot || m >= p.M) return;

    device const bfloat* A_ptr = A_q;
    device bfloat* dst_bf16 = Q_out;
    uint out_col = n;
    uint out_stride = p.n_q;
    bool is_f32 = false;
    if (n < off0) {
        A_ptr = A_q; dst_bf16 = Q_out; out_col = n; out_stride = p.n_q;
    } else if (n < off1) {
        A_ptr = A_q; dst_bf16 = Gate_out; out_col = n - off0; out_stride = p.n_gate;
    } else if (n < off2) {
        A_ptr = A_q; dst_bf16 = Rel_out; out_col = n - off1; out_stride = p.n_rel;
    } else if (n < off3) {
        A_ptr = A_k; dst_bf16 = K_out; out_col = n - off2; out_stride = p.n_k;
    } else if (n < off4) {
        A_ptr = A_v; dst_bf16 = V_out; out_col = n - off3; out_stride = p.n_v;
    } else {
        A_ptr = A_q; out_col = n - off4; out_stride = p.n_sink; is_f32 = true;
    }

    const ulong a_row = grain_offset_2d(m, p.K, 0u);
    const ulong w_row = grain_offset_2d(n, p.K, 0u);
    float4 acc = float4(0.0f);
    uint k_tail = 0u;
    if ((p.K & 7u) == 0u) {
        const uint nvec8 = p.K >> 3u;
        const device uint4* a8 = reinterpret_cast<device const uint4*>(A_ptr + a_row);
        const device uint4* w8 = reinterpret_cast<device const uint4*>(W_qgrkv + w_row);
        for (uint v = lane; v < nvec8; v += 32u) {
            const uint4 av = a8[v];
            const uint4 wv = w8[v];
            acc = fma(float4(as_type<bfloat4>(av.xy)), float4(as_type<bfloat4>(wv.xy)), acc);
            acc = fma(float4(as_type<bfloat4>(av.zw)), float4(as_type<bfloat4>(wv.zw)), acc);
        }
        k_tail = nvec8 << 3u;
    }
    float sum = (acc.x + acc.y) + (acc.z + acc.w);
    for (uint k = k_tail + lane; k < p.K; k += 32u) {
        sum = fma(float(A_ptr[a_row + k]), float(W_qgrkv[w_row + k]), sum);
    }
    const float total = simd_sum(sum);
    if (lane == 0u) {
        const ulong c_off = grain_offset_2d(m, out_stride, out_col);
        if (is_f32) {
            Sink_out[c_off] = total;
        } else {
            dst_bf16[c_off] = bfloat(total);
        }
    }
}

// Weight-reusing small-M fused 6-projection BF16 GEMV (tiles M in chunks of up to 8 rows).
// Dispatch: grid = (div_ceil(N_tot, 4), div_ceil(M, 8), 1), tg = (128, 1, 1)
[[kernel]] void ink2_fused_qgrkv_smallm_bf16(
    device const bfloat* A_q          [[buffer(0)]],
    device const bfloat* A_k          [[buffer(1)]],
    device const bfloat* A_v          [[buffer(2)]],
    device const bfloat* W_qgrkv      [[buffer(3)]],
    device bfloat* Q_out              [[buffer(4)]],
    device bfloat* Gate_out           [[buffer(5)]],
    device bfloat* Rel_out            [[buffer(6)]],
    device bfloat* K_out              [[buffer(7)]],
    device bfloat* V_out              [[buffer(8)]],
    device float* Sink_out            [[buffer(9)]],
    constant Ink2FusedQgrkvParams& p  [[buffer(10)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    const uint n = tgid.x * 4u + simd_id;
    const uint m_base = tgid.y * 8u;
    const uint off0 = p.n_q;
    const uint off1 = off0 + p.n_gate;
    const uint off2 = off1 + p.n_rel;
    const uint off3 = off2 + p.n_k;
    const uint off4 = off3 + p.n_v;
    const uint n_tot = off4 + p.n_sink;
    if (n >= n_tot || m_base >= p.M) return;

    device const bfloat* A_ptr = A_q;
    device bfloat* dst_bf16 = Q_out;
    uint out_col = n;
    uint out_stride = p.n_q;
    bool is_f32 = false;
    if (n < off0) {
        A_ptr = A_q; dst_bf16 = Q_out; out_col = n; out_stride = p.n_q;
    } else if (n < off1) {
        A_ptr = A_q; dst_bf16 = Gate_out; out_col = n - off0; out_stride = p.n_gate;
    } else if (n < off2) {
        A_ptr = A_q; dst_bf16 = Rel_out; out_col = n - off1; out_stride = p.n_rel;
    } else if (n < off3) {
        A_ptr = A_k; dst_bf16 = K_out; out_col = n - off2; out_stride = p.n_k;
    } else if (n < off4) {
        A_ptr = A_v; dst_bf16 = V_out; out_col = n - off3; out_stride = p.n_v;
    } else {
        A_ptr = A_q; out_col = n - off4; out_stride = p.n_sink; is_f32 = true;
    }

    const uint m_cnt = min(8u, p.M - m_base);
    const ulong w_row = grain_offset_2d(n, p.K, 0u);
    const ulong ar0 = grain_offset_2d(m_base, p.K, 0u);
    const ulong ar1 = grain_offset_2d(min(m_base + 1u, p.M - 1u), p.K, 0u);
    const ulong ar2 = grain_offset_2d(min(m_base + 2u, p.M - 1u), p.K, 0u);
    const ulong ar3 = grain_offset_2d(min(m_base + 3u, p.M - 1u), p.K, 0u);
    const ulong ar4 = grain_offset_2d(min(m_base + 4u, p.M - 1u), p.K, 0u);
    const ulong ar5 = grain_offset_2d(min(m_base + 5u, p.M - 1u), p.K, 0u);
    const ulong ar6 = grain_offset_2d(min(m_base + 6u, p.M - 1u), p.K, 0u);
    const ulong ar7 = grain_offset_2d(min(m_base + 7u, p.M - 1u), p.K, 0u);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    uint k_tail = 0u;
    if ((p.K & 7u) == 0u) {
        const uint nvec8 = p.K >> 3u;
        const device uint4* w8 = reinterpret_cast<device const uint4*>(W_qgrkv + w_row);
        const device uint4* a0 = reinterpret_cast<device const uint4*>(A_ptr + ar0);
        const device uint4* a1 = reinterpret_cast<device const uint4*>(A_ptr + ar1);
        const device uint4* a2 = reinterpret_cast<device const uint4*>(A_ptr + ar2);
        const device uint4* a3 = reinterpret_cast<device const uint4*>(A_ptr + ar3);
        const device uint4* a4 = reinterpret_cast<device const uint4*>(A_ptr + ar4);
        const device uint4* a5 = reinterpret_cast<device const uint4*>(A_ptr + ar5);
        const device uint4* a6 = reinterpret_cast<device const uint4*>(A_ptr + ar6);
        const device uint4* a7 = reinterpret_cast<device const uint4*>(A_ptr + ar7);
        if (m_cnt == 8u) {
            for (uint v = lane; v < nvec8; v += 32u) {
                const uint4 wv = w8[v];
                const float4 bv0 = float4(as_type<bfloat4>(wv.xy));
                const float4 bv1 = float4(as_type<bfloat4>(wv.zw));
                { const uint4 av = a0[v]; acc0 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
                { const uint4 av = a1[v]; acc1 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
                { const uint4 av = a2[v]; acc2 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
                { const uint4 av = a3[v]; acc3 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
                { const uint4 av = a4[v]; acc4 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
                { const uint4 av = a5[v]; acc5 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
                { const uint4 av = a6[v]; acc6 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
                { const uint4 av = a7[v]; acc7 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
            }
        } else {
            for (uint v = lane; v < nvec8; v += 32u) {
                const uint4 wv = w8[v];
                const float4 bv0 = float4(as_type<bfloat4>(wv.xy));
                const float4 bv1 = float4(as_type<bfloat4>(wv.zw));
                { const uint4 av = a0[v]; acc0 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
                if (m_cnt > 1u) { const uint4 av = a1[v]; acc1 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
                if (m_cnt > 2u) { const uint4 av = a2[v]; acc2 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
                if (m_cnt > 3u) { const uint4 av = a3[v]; acc3 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
                if (m_cnt > 4u) { const uint4 av = a4[v]; acc4 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
                if (m_cnt > 5u) { const uint4 av = a5[v]; acc5 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
                if (m_cnt > 6u) { const uint4 av = a6[v]; acc6 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
            }
        }
        k_tail = nvec8 << 3u;
    }
    for (uint k = k_tail + lane; k < p.K; k += 32u) {
        const float bk = float(W_qgrkv[w_row + k]);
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
        if (is_f32) {
            Sink_out[grain_offset_2d(m_base, out_stride, out_col)] = tot0;
            if (m_cnt > 1u) Sink_out[grain_offset_2d(m_base + 1u, out_stride, out_col)] = tot1;
            if (m_cnt > 2u) Sink_out[grain_offset_2d(m_base + 2u, out_stride, out_col)] = tot2;
            if (m_cnt > 3u) Sink_out[grain_offset_2d(m_base + 3u, out_stride, out_col)] = tot3;
            if (m_cnt > 4u) Sink_out[grain_offset_2d(m_base + 4u, out_stride, out_col)] = tot4;
            if (m_cnt > 5u) Sink_out[grain_offset_2d(m_base + 5u, out_stride, out_col)] = tot5;
            if (m_cnt > 6u) Sink_out[grain_offset_2d(m_base + 6u, out_stride, out_col)] = tot6;
            if (m_cnt > 7u) Sink_out[grain_offset_2d(m_base + 7u, out_stride, out_col)] = tot7;
        } else {
            dst_bf16[grain_offset_2d(m_base, out_stride, out_col)] = bfloat(tot0);
            if (m_cnt > 1u) dst_bf16[grain_offset_2d(m_base + 1u, out_stride, out_col)] = bfloat(tot1);
            if (m_cnt > 2u) dst_bf16[grain_offset_2d(m_base + 2u, out_stride, out_col)] = bfloat(tot2);
            if (m_cnt > 3u) dst_bf16[grain_offset_2d(m_base + 3u, out_stride, out_col)] = bfloat(tot3);
            if (m_cnt > 4u) dst_bf16[grain_offset_2d(m_base + 4u, out_stride, out_col)] = bfloat(tot4);
            if (m_cnt > 5u) dst_bf16[grain_offset_2d(m_base + 5u, out_stride, out_col)] = bfloat(tot5);
            if (m_cnt > 6u) dst_bf16[grain_offset_2d(m_base + 6u, out_stride, out_col)] = bfloat(tot6);
            if (m_cnt > 7u) dst_bf16[grain_offset_2d(m_base + 7u, out_stride, out_col)] = bfloat(tot7);
        }
    }
}

// Fast flat BF16 copy (e.g. 1-op prelude bank save/restore).
// Dispatch: grid = (div_ceil(total_elems, 256), 1, 1), tg = (256, 1, 1)
[[kernel]] void ink2_copy_bf16(
    device const bfloat* src         [[buffer(0)]],
    device bfloat* dst               [[buffer(1)]],
    constant Ink2GemmParams& p       [[buffer(2)]],
    uint idx                         [[thread_position_in_grid]])
{
    if (idx < p.K) {
        dst[idx] = src[idx];
    }
}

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
    threadgroup float tg_red0[8];
    threadgroup float tg_red1[8];

    float sq0 = 0.0f, sq1 = 0.0f;
    for (uint h = tid; h < H; h += 256u) {
        float v0 = float(s0[base + h]);
        float v1 = float(s1[base + h]);
        sq0 = fma(v0, v0, sq0);
        sq1 = fma(v1, v1, sq1);
    }
    const float sg0 = simd_sum(sq0);
    const float sg1 = simd_sum(sq1);
    if (lane == 0u) {
        tg_red0[simd_id] = sg0;
        tg_red1[simd_id] = sg1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        const float t0 = simd_sum((lane < 8u) ? tg_red0[lane] : 0.0f);
        const float t1 = simd_sum((lane < 8u) ? tg_red1[lane] : 0.0f);
        if (lane == 0u) {
            tg_red0[0] = rsqrt(t0 / float(H) + p.eps);
            tg_red1[0] = rsqrt(t1 / float(H) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv0 = tg_red0[0];
    const float inv1 = tg_red1[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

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
        if (lane == 0u) tg_red0[simd_id] = sgd;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float tot = simd_sum((lane < 8u) ? tg_red0[lane] : 0.0f);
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
    threadgroup float tg_red_h[8];
    threadgroup float tg_red_m[8];

    float sq_h = 0.0f, sq_m = 0.0f;
    for (uint h = tid; h < H; h += 256u) {
        float hv = float(hidden[base + h]);
        float mv = (1.0f - p1) * float(n0[base + h]) + p1 * float(n1[base + h]);
        sq_h = fma(hv, hv, sq_h);
        sq_m = fma(mv, mv, sq_m);
    }
    const float sg_h = simd_sum(sq_h);
    const float sg_m = simd_sum(sq_m);
    if (lane == 0u) {
        tg_red_h[simd_id] = sg_h;
        tg_red_m[simd_id] = sg_m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        const float th = simd_sum((lane < 8u) ? tg_red_h[lane] : 0.0f);
        const float tm = simd_sum((lane < 8u) ? tg_red_m[lane] : 0.0f);
        if (lane == 0u) {
            tg_red_h[0] = rsqrt(th / float(H) + p.eps);
            tg_red_m[0] = rsqrt(tm / float(H) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_h = tg_red_h[0];
    const float inv_m = tg_red_m[0];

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

// Multi-gate cross-pass norm_cat (num_gates = 1 for mlp, 3 for attn+k+v!).
// Dispatch: grid = (M, num_gates, 1), tg = (256, 1, 1)
[[kernel]] void ink2_cross_pass_norm_cat_multi(
    device const bfloat* hidden            [[buffer(0)]], // [M, H] (src_multi==0) or [num_gates, M, H] (src_multi==1)
    device const bfloat* n0                [[buffer(1)]], // [M, H]
    device const bfloat* n1                [[buffer(2)]], // [M, H]
    device const float* probs              [[buffer(3)]], // [M, num_streams]
    device bfloat* cat_out                 [[buffer(4)]], // [num_gates, M, 2H]
    constant Ink2CrossPassMultiParams& p   [[buffer(5)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint simd_id                           [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    const uint m = tgid.x;
    const uint g = tgid.y;
    if (m >= p.M || g >= p.num_gates || p.H == 0u) return;
    const uint H = p.H;
    const ulong n_base = grain_offset_2d(m, H, 0u);
    const ulong src_base = (p.src_multi != 0u)
        ? ((ulong(g) * ulong(p.M) + ulong(m)) * ulong(H))
        : n_base;
    const float p1 = probs[grain_offset_2d(m, p.num_streams, p.base_stream_idx + g)];
    threadgroup float tg_red_h[8];
    threadgroup float tg_red_m[8];

    float sq_h = 0.0f, sq_m = 0.0f;
    for (uint h = tid; h < H; h += 256u) {
        const float hv = float(hidden[src_base + h]);
        const float mv = (1.0f - p1) * float(n0[n_base + h]) + p1 * float(n1[n_base + h]);
        sq_h = fma(hv, hv, sq_h);
        sq_m = fma(mv, mv, sq_m);
    }
    const float sg_h = simd_sum(sq_h);
    const float sg_m = simd_sum(sq_m);
    if (lane == 0u) {
        tg_red_h[simd_id] = sg_h;
        tg_red_m[simd_id] = sg_m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        const float th = simd_sum((lane < 8u) ? tg_red_h[lane] : 0.0f);
        const float tm = simd_sum((lane < 8u) ? tg_red_m[lane] : 0.0f);
        if (lane == 0u) {
            tg_red_h[0] = rsqrt(th / float(H) + p.eps);
            tg_red_m[0] = rsqrt(tm / float(H) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_h = tg_red_h[0];
    const float inv_m = tg_red_m[0];

    const ulong cbase = (ulong(g) * ulong(p.M) + ulong(m)) * ulong(2u * H);
    for (uint h = tid; h < H; h += 256u) {
        const float hv = float(hidden[src_base + h]);
        const float mv = (1.0f - p1) * float(n0[n_base + h]) + p1 * float(n1[n_base + h]);
        cat_out[cbase + h] = bfloat(hv * inv_h);
        cat_out[cbase + H + h] = bfloat(mv * inv_m);
    }
}

// Multi-gate cross-pass down projection [num_gates, gate_rank, 2H] x [num_gates, M, 2H] -> [num_gates, M, gate_rank].
// Reuses W_down across up to 8 rows per tile!
// Dispatch: grid = (div_ceil(gate_rank, 4), div_ceil(M, 8), num_gates), tg = (128, 1, 1)
[[kernel]] void ink2_cross_pass_down_multi(
    device const bfloat* cat_in            [[buffer(0)]], // [num_gates, M, 2H]
    device const bfloat* W_down            [[buffer(1)]], // [num_gates, gate_rank, 2H]
    device bfloat* z_out                   [[buffer(2)]], // [num_gates, M, gate_rank]
    constant Ink2CrossPassMultiParams& p   [[buffer(3)]],
    uint3 tgid                             [[threadgroup_position_in_grid]],
    uint simd_id                           [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    const uint r = tgid.x * 4u + simd_id;
    const uint m_base = tgid.y * 8u;
    const uint g = tgid.z;
    if (r >= p.gate_rank || m_base >= p.M || g >= p.num_gates) return;
    const uint K2 = 2u * p.H;
    const uint m_cnt = min(8u, p.M - m_base);
    const ulong w_row = (ulong(g) * ulong(p.gate_rank) + ulong(r)) * ulong(K2);
    const ulong g_a_base = ulong(g) * ulong(p.M) * ulong(K2);
    const ulong ar0 = g_a_base + grain_offset_2d(m_base, K2, 0u);
    const ulong ar1 = g_a_base + grain_offset_2d(min(m_base + 1u, p.M - 1u), K2, 0u);
    const ulong ar2 = g_a_base + grain_offset_2d(min(m_base + 2u, p.M - 1u), K2, 0u);
    const ulong ar3 = g_a_base + grain_offset_2d(min(m_base + 3u, p.M - 1u), K2, 0u);
    const ulong ar4 = g_a_base + grain_offset_2d(min(m_base + 4u, p.M - 1u), K2, 0u);
    const ulong ar5 = g_a_base + grain_offset_2d(min(m_base + 5u, p.M - 1u), K2, 0u);
    const ulong ar6 = g_a_base + grain_offset_2d(min(m_base + 6u, p.M - 1u), K2, 0u);
    const ulong ar7 = g_a_base + grain_offset_2d(min(m_base + 7u, p.M - 1u), K2, 0u);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    uint k_tail = 0u;
    if ((K2 & 7u) == 0u) {
        const uint nvec8 = K2 >> 3u;
        const device uint4* w8 = reinterpret_cast<device const uint4*>(W_down + w_row);
        const device uint4* a0 = reinterpret_cast<device const uint4*>(cat_in + ar0);
        const device uint4* a1 = reinterpret_cast<device const uint4*>(cat_in + ar1);
        const device uint4* a2 = reinterpret_cast<device const uint4*>(cat_in + ar2);
        const device uint4* a3 = reinterpret_cast<device const uint4*>(cat_in + ar3);
        const device uint4* a4 = reinterpret_cast<device const uint4*>(cat_in + ar4);
        const device uint4* a5 = reinterpret_cast<device const uint4*>(cat_in + ar5);
        const device uint4* a6 = reinterpret_cast<device const uint4*>(cat_in + ar6);
        const device uint4* a7 = reinterpret_cast<device const uint4*>(cat_in + ar7);
        for (uint v = lane; v < nvec8; v += 32u) {
            const uint4 wv = w8[v];
            const float4 bv0 = float4(as_type<bfloat4>(wv.xy));
            const float4 bv1 = float4(as_type<bfloat4>(wv.zw));
            { const uint4 av = a0[v]; acc0 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
            if (m_cnt > 1u) { const uint4 av = a1[v]; acc1 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
            if (m_cnt > 2u) { const uint4 av = a2[v]; acc2 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
            if (m_cnt > 3u) { const uint4 av = a3[v]; acc3 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
            if (m_cnt > 4u) { const uint4 av = a4[v]; acc4 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
            if (m_cnt > 5u) { const uint4 av = a5[v]; acc5 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
            if (m_cnt > 6u) { const uint4 av = a6[v]; acc6 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
            if (m_cnt > 7u) { const uint4 av = a7[v]; acc7 += dot(float4(as_type<bfloat4>(av.xy)), bv0) + dot(float4(as_type<bfloat4>(av.zw)), bv1); }
        }
        k_tail = nvec8 << 3u;
    }
    for (uint k = k_tail + lane; k < K2; k += 32u) {
        const float bk = float(W_down[w_row + k]);
        acc0 = fma(float(cat_in[ar0 + k]), bk, acc0);
        if (m_cnt > 1u) acc1 = fma(float(cat_in[ar1 + k]), bk, acc1);
        if (m_cnt > 2u) acc2 = fma(float(cat_in[ar2 + k]), bk, acc2);
        if (m_cnt > 3u) acc3 = fma(float(cat_in[ar3 + k]), bk, acc3);
        if (m_cnt > 4u) acc4 = fma(float(cat_in[ar4 + k]), bk, acc4);
        if (m_cnt > 5u) acc5 = fma(float(cat_in[ar5 + k]), bk, acc5);
        if (m_cnt > 6u) acc6 = fma(float(cat_in[ar6 + k]), bk, acc6);
        if (m_cnt > 7u) acc7 = fma(float(cat_in[ar7 + k]), bk, acc7);
    }
    const float t0 = simd_sum(acc0);
    const float t1 = (m_cnt > 1u) ? simd_sum(acc1) : 0.0f;
    const float t2 = (m_cnt > 2u) ? simd_sum(acc2) : 0.0f;
    const float t3 = (m_cnt > 3u) ? simd_sum(acc3) : 0.0f;
    const float t4 = (m_cnt > 4u) ? simd_sum(acc4) : 0.0f;
    const float t5 = (m_cnt > 5u) ? simd_sum(acc5) : 0.0f;
    const float t6 = (m_cnt > 6u) ? simd_sum(acc6) : 0.0f;
    const float t7 = (m_cnt > 7u) ? simd_sum(acc7) : 0.0f;
    if (lane == 0u) {
        const ulong g_z_base = ulong(g) * ulong(p.M) * ulong(p.gate_rank);
        z_out[g_z_base + grain_offset_2d(m_base, p.gate_rank, r)] = bfloat(t0);
        if (m_cnt > 1u) z_out[g_z_base + grain_offset_2d(m_base + 1u, p.gate_rank, r)] = bfloat(t1);
        if (m_cnt > 2u) z_out[g_z_base + grain_offset_2d(m_base + 2u, p.gate_rank, r)] = bfloat(t2);
        if (m_cnt > 3u) z_out[g_z_base + grain_offset_2d(m_base + 3u, p.gate_rank, r)] = bfloat(t3);
        if (m_cnt > 4u) z_out[g_z_base + grain_offset_2d(m_base + 4u, p.gate_rank, r)] = bfloat(t4);
        if (m_cnt > 5u) z_out[g_z_base + grain_offset_2d(m_base + 5u, p.gate_rank, r)] = bfloat(t5);
        if (m_cnt > 6u) z_out[g_z_base + grain_offset_2d(m_base + 6u, p.gate_rank, r)] = bfloat(t6);
        if (m_cnt > 7u) z_out[g_z_base + grain_offset_2d(m_base + 7u, p.gate_rank, r)] = bfloat(t7);
    }
}

// Fused multi-gate forget + gain GEMV + cross-pass mix + weighted RMSNorm!
// Eliminates forget GEMV, gain GEMV, cp_forget, cp_gain DRAM roundtrips (3 ops -> 1 op per gate!).
// Dispatch: grid = (M, num_gates, 1), tg = (256, 1, 1)
[[kernel]] void ink2_cross_pass_fg_mix_norm_multi(
    device const bfloat* hidden            [[buffer(0)]], // [M, H] (src_multi==0) or [num_gates, M, H] (src_multi==1)
    device const bfloat* n0                [[buffer(1)]], // [M, H]
    device const bfloat* n1                [[buffer(2)]], // [M, H]
    device const float* probs              [[buffer(3)]], // [M, num_streams]
    device const bfloat* z_in              [[buffer(4)]], // [num_gates, M, gate_rank]
    device const bfloat* W_fg              [[buffer(5)]], // [num_gates, 2, H, gate_rank]
    device const float* norm_w             [[buffer(6)]], // [H] (src_multi==0) or [num_gates, H] (src_multi==1)
    device bfloat* out                     [[buffer(7)]], // [num_gates, M, H]
    constant Ink2CrossPassMultiParams& p   [[buffer(8)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint simd_id                           [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    const uint m = tgid.x;
    const uint g = tgid.y;
    if (m >= p.M || g >= p.num_gates || p.H == 0u) return;
    const uint H = p.H;
    const uint R = p.gate_rank;
    const ulong n_base = grain_offset_2d(m, H, 0u);
    const ulong src_base = (p.src_multi != 0u)
        ? ((ulong(g) * ulong(p.M) + ulong(m)) * ulong(H))
        : n_base;
    const ulong dst_base = (ulong(g) * ulong(p.M) + ulong(m)) * ulong(H);
    const ulong z_row = (ulong(g) * ulong(p.M) + ulong(m)) * ulong(R);
    const ulong wf_base = ulong(g * 2u) * ulong(H) * ulong(R);
    const ulong wg_base = ulong(g * 2u + 1u) * ulong(H) * ulong(R);
    const ulong norm_base = (p.src_multi != 0u) ? (ulong(g) * ulong(H)) : 0ull;
    const float p1 = probs[grain_offset_2d(m, p.num_streams, p.base_stream_idx + g)];

    threadgroup float tg_z[128];
    threadgroup float tg_red[8];
    for (uint r = tid; r < R && r < 128u; r += 256u) {
        tg_z[r] = float(z_in[z_row + r]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sq = 0.0f;
    const bool r_vec4 = ((R & 3u) == 0u) && (R <= 128u);
    for (uint h = tid; h < H; h += 256u) {
        float f_raw = 0.0f, g_raw = 0.0f;
        if (r_vec4) {
            const device bfloat4* wf4 = reinterpret_cast<device const bfloat4*>(W_fg + wf_base + ulong(h) * ulong(R));
            const device bfloat4* wg4 = reinterpret_cast<device const bfloat4*>(W_fg + wg_base + ulong(h) * ulong(R));
            float4 fa = float4(0.0f), ga = float4(0.0f);
            for (uint r4 = 0u; r4 < (R >> 2u); ++r4) {
                const float4 zv = float4(tg_z[r4 * 4u], tg_z[r4 * 4u + 1u], tg_z[r4 * 4u + 2u], tg_z[r4 * 4u + 3u]);
                fa = fma(zv, float4(wf4[r4]), fa);
                ga = fma(zv, float4(wg4[r4]), ga);
            }
            f_raw = (fa.x + fa.y) + (fa.z + fa.w);
            g_raw = (ga.x + ga.y) + (ga.z + ga.w);
        } else {
            const ulong hr = ulong(h) * ulong(R);
            for (uint r = 0u; r < R; ++r) {
                const float zv = (r < 128u) ? tg_z[r] : float(z_in[z_row + r]);
                f_raw = fma(zv, float(W_fg[wf_base + hr + r]), f_raw);
                g_raw = fma(zv, float(W_fg[wg_base + hr + r]), g_raw);
            }
        }
        const float hv = float(hidden[src_base + h]);
        const float mv = (1.0f - p1) * float(n0[n_base + h]) + p1 * float(n1[n_base + h]);
        const float f = ink2_clamp_tanh(f_raw);
        const float gn = ink2_clamp_tanh(g_raw);
        const float mx = (1.0f - f) * hv + gn * mv;
        out[dst_base + h] = bfloat(mx);
        sq = fma(mx, mx, sq);
    }
    const float sg = simd_sum(sq);
    if (lane == 0u) tg_red[simd_id] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        const float tot = simd_sum((lane < 8u) ? tg_red[lane] : 0.0f);
        if (lane == 0u) tg_red[0] = rsqrt(tot / float(H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = tg_red[0];
    for (uint h = tid; h < H; h += 256u) {
        out[dst_base + h] = bfloat(float(out[dst_base + h]) * inv * norm_w[norm_base + h]);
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

// Fused static mlp_sconv + residual add (p.kv_heads==1: dst=add0+sconv; p.kv_heads==2: dst=add0+add1+sconv).
// Safe for add0 == dst in-place update! Eliminates 48 ink2_add3_bf16 ops + 48 barriers.
// Dispatch: grid = (div_ceil(C, 256), 1, 1), tg = (256, 1, 1)
[[kernel]] void ink2_sconv_add_bf16(
    device const bfloat* x           [[buffer(0)]], // [M, C]
    device const bfloat* static_w    [[buffer(1)]], // [C, W]
    device const bfloat* add0        [[buffer(2)]], // [M, C]
    device const bfloat* add1        [[buffer(3)]], // [M, C] (used when p.kv_heads >= 2)
    device const int* positions      [[buffer(4)]], // [M]
    device const int* state_slots    [[buffer(5)]], // [1]
    device uchar* cont_pool          [[buffer(6)]], // ContinuationPool
    device bfloat* dst               [[buffer(7)]], // [M, C]
    constant Ink2SconvParams& p      [[buffer(8)]],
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
    const float norm_scale = rsqrt(float(W + 1u));

    for (uint m = 0u; m < p.M; ++m) {
        const int pos = positions[m];
        const ulong off = grain_offset_2d(m, p.C, c);
        float sc_val = 0.0f;
        if (pos >= 0) {
            const float x_cur = float(x[off]);
            float acc = x_cur;
            for (uint lag = 0u; lag < W; ++lag) {
                float xv = 0.0f;
                if (int(lag) <= pos) {
                    if (lag == 0u) {
                        xv = x_cur;
                    } else {
                        const uint hi = hist_len - lag;
                        xv = (hi < 8u) ? hbuf[hi] : 0.0f;
                    }
                }
                const uint tap = W - 1u - lag;
                acc = fma(float(static_w[grain_offset_2d(c, W, tap)]), xv, acc);
            }
            sc_val = float(bfloat(acc * norm_scale));
            for (uint k = 0u; k + 1u < hist_len && k + 1u < 8u; ++k) {
                hbuf[k] = hbuf[k + 1u];
            }
            if (hist_len > 0u) {
                hbuf[hist_len - 1u] = x_cur;
            }
        }
        float res = float(add0[off]) + sc_val;
        if (p.kv_heads >= 2u) {
            res = float(add0[off]) + float(add1[off]) + sc_val;
        }
        dst[off] = bfloat(res);
    }

    if (hist != nullptr) {
        for (uint k = 0u; k < hist_len && k < 8u; ++k) {
            hist[grain_offset_2d(k, p.C, c)] = bfloat(hbuf[k]);
        }
    }
}

// Parallel time-tiled prefill sconv (M >= 32, read-only on ContinuationPool history!).
// Matches grain's sconv_prefill_bf16 (div_ceil(C, 256), div_ceil(M, 16), 1) parallelism while
// preserving exact Inkling-2-Mini (+ x_cur) * norm_scale, dynamic head-broadcast weights,
// prior ContinuationPool history for chunked prefill (positions[0] > 0), and positions[m] < 0 mask.
// Dispatch: grid = (div_ceil(C, 256), div_ceil(M, 16), 1), tg = (256, 1, 1)
[[kernel]] void ink2_sconv_prefill_bf16(
    device const bfloat* x           [[buffer(0)]], // [M, C]
    device const bfloat* static_w    [[buffer(1)]], // static: [C, W]; dynamic: [W, C]
    device const bfloat* dyn_w       [[buffer(2)]], // dynamic: [M, kv_heads, W]
    device const int* positions      [[buffer(3)]], // [M]
    device const int* state_slots    [[buffer(4)]], // [1]
    device const uchar* cont_pool    [[buffer(5)]], // ContinuationPool (READ-ONLY)
    device bfloat* out               [[buffer(6)]], // [M, C]
    constant Ink2SconvParams& p      [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    const uint c = tgid.x * 256u + tid;
    const uint t_start = tgid.y * 16u;
    if (c >= p.C || t_start >= p.M || p.W < 2u) return;

    const uint W = p.W;
    const uint hist_len = W - 1u;
    const uint t_end = min(t_start + 16u, p.M);
    const int slot_i = state_slots[0];
    const bool valid_slot = (slot_i > 0) && (uint(slot_i) < p.num_state_rows);
    device const bfloat* hist = valid_slot
        ? reinterpret_cast<device const bfloat*>(cont_pool + ulong(uint(slot_i)) * ulong(p.state_row_bytes) + ulong(p.hist_region_off))
        : nullptr;

    float sw[8];
    for (uint lag = 0u; lag < W && lag < 8u; ++lag) {
        if (p.is_dynamic != 0u) {
            sw[lag] = float(static_w[grain_offset_2d(lag, p.C, c)]);
        } else {
            sw[lag] = float(static_w[grain_offset_2d(c, W, W - 1u - lag)]);
        }
    }

    float hbuf[8];
    for (uint r = 0u; r < hist_len && r < 8u; ++r) {
        const int prev_m = int(t_start) - int(hist_len) + int(r);
        if (prev_m >= 0) {
            hbuf[r] = (positions[uint(prev_m)] >= 0) ? float(x[grain_offset_2d(uint(prev_m), p.C, c)]) : 0.0f;
        } else {
            const int hi = int(hist_len) + prev_m;
            hbuf[r] = (hist != nullptr && hi >= 0 && uint(hi) < hist_len)
                ? float(hist[grain_offset_2d(uint(hi), p.C, c)])
                : 0.0f;
        }
    }

    const float norm_scale = (p.is_dynamic != 0u) ? rsqrt(float(2u * W + 1u)) : rsqrt(float(W + 1u));
    const uint head_dim = (p.kv_heads > 0u) ? (p.C / p.kv_heads) : p.C;
    const uint h_idx = (head_dim > 0u) ? (c / head_dim) : 0u;

    for (uint m = t_start; m < t_end; ++m) {
        const int pos = positions[m];
        if (pos < 0) {
            out[grain_offset_2d(m, p.C, c)] = bfloat(0.0f);
            continue;
        }
        const float x_cur = float(x[grain_offset_2d(m, p.C, c)]);
        float acc = x_cur;
        for (uint lag = 0u; lag < W && lag < 8u; ++lag) {
            float xv = 0.0f;
            if (int(lag) <= pos) {
                xv = (lag == 0u) ? x_cur : hbuf[hist_len - lag];
            }
            float wv = sw[lag];
            if (p.is_dynamic != 0u) {
                wv += float(dyn_w[ulong(m) * ulong(p.kv_heads * W) + ulong(h_idx * W + lag)]);
            }
            acc = fma(wv, xv, acc);
        }
        out[grain_offset_2d(m, p.C, c)] = bfloat(acc * norm_scale);
        for (uint k = 0u; k + 1u < hist_len && k + 1u < 8u; ++k) {
            hbuf[k] = hbuf[k + 1u];
        }
        if (hist_len > 0u) {
            hbuf[hist_len - 1u] = x_cur;
        }
    }
}

// Parallel time-tiled fused static mlp_sconv + residual add (M >= 32, read-only on ContinuationPool!).
// Safe for add0 == dst in-place because each tgid.y owns disjoint time rows and x != dst.
// Dispatch: grid = (div_ceil(C, 256), div_ceil(M, 16), 1), tg = (256, 1, 1)
[[kernel]] void ink2_sconv_add_prefill_bf16(
    device const bfloat* x           [[buffer(0)]], // [M, C]
    device const bfloat* static_w    [[buffer(1)]], // [C, W]
    device const bfloat* add0        [[buffer(2)]], // [M, C]
    device const bfloat* add1        [[buffer(3)]], // [M, C] (used when p.kv_heads >= 2)
    device const int* positions      [[buffer(4)]], // [M]
    device const int* state_slots    [[buffer(5)]], // [1]
    device const uchar* cont_pool    [[buffer(6)]], // ContinuationPool (READ-ONLY)
    device bfloat* dst               [[buffer(7)]], // [M, C]
    constant Ink2SconvParams& p      [[buffer(8)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    const uint c = tgid.x * 256u + tid;
    const uint t_start = tgid.y * 16u;
    if (c >= p.C || t_start >= p.M || p.W < 2u) return;

    const uint W = p.W;
    const uint hist_len = W - 1u;
    const uint t_end = min(t_start + 16u, p.M);
    const int slot_i = state_slots[0];
    const bool valid_slot = (slot_i > 0) && (uint(slot_i) < p.num_state_rows);
    device const bfloat* hist = valid_slot
        ? reinterpret_cast<device const bfloat*>(cont_pool + ulong(uint(slot_i)) * ulong(p.state_row_bytes) + ulong(p.hist_region_off))
        : nullptr;

    float sw[8];
    for (uint lag = 0u; lag < W && lag < 8u; ++lag) {
        sw[lag] = float(static_w[grain_offset_2d(c, W, W - 1u - lag)]);
    }

    float hbuf[8];
    for (uint r = 0u; r < hist_len && r < 8u; ++r) {
        const int prev_m = int(t_start) - int(hist_len) + int(r);
        if (prev_m >= 0) {
            hbuf[r] = (positions[uint(prev_m)] >= 0) ? float(x[grain_offset_2d(uint(prev_m), p.C, c)]) : 0.0f;
        } else {
            const int hi = int(hist_len) + prev_m;
            hbuf[r] = (hist != nullptr && hi >= 0 && uint(hi) < hist_len)
                ? float(hist[grain_offset_2d(uint(hi), p.C, c)])
                : 0.0f;
        }
    }

    const float norm_scale = rsqrt(float(W + 1u));
    for (uint m = t_start; m < t_end; ++m) {
        const int pos = positions[m];
        const ulong off = grain_offset_2d(m, p.C, c);
        float sc_val = 0.0f;
        if (pos >= 0) {
            const float x_cur = float(x[off]);
            float acc = x_cur;
            for (uint lag = 0u; lag < W && lag < 8u; ++lag) {
                float xv = 0.0f;
                if (int(lag) <= pos) {
                    xv = (lag == 0u) ? x_cur : hbuf[hist_len - lag];
                }
                acc = fma(sw[lag], xv, acc);
            }
            sc_val = float(bfloat(acc * norm_scale));
            for (uint k = 0u; k + 1u < hist_len && k + 1u < 8u; ++k) {
                hbuf[k] = hbuf[k + 1u];
            }
            if (hist_len > 0u) {
                hbuf[hist_len - 1u] = x_cur;
            }
        }
        float res = float(add0[off]) + sc_val;
        if (p.kv_heads >= 2u) {
            res = float(add0[off]) + float(add1[off]) + sc_val;
        }
        dst[off] = bfloat(res);
    }
}

// Race-free tail-history commit for parallel time-tiled sconv (O(log M) binary search over positions,
// strict null-row-0 immutability, handles valid_len < hist_len & padded tail identically to ink2_sconv_bf16!).
// Dispatch: grid = (div_ceil(C, 256), 1, 1), tg = (256, 1, 1)
[[kernel]] void ink2_sconv_commit_hist_bf16(
    device const bfloat* x           [[buffer(0)]], // [M, C]
    device const int* positions      [[buffer(1)]], // [M]
    device const int* state_slots    [[buffer(2)]], // [1]
    device uchar* cont_pool          [[buffer(3)]], // ContinuationPool
    constant Ink2SconvParams& p      [[buffer(4)]],
    uint c                           [[thread_position_in_grid]])
{
    if (c >= p.C || p.M == 0u || p.W < 2u) return;
    const int slot_i = state_slots[0];
    if (slot_i <= 0 || uint(slot_i) >= p.num_state_rows) return;

    uint lo = 0u, hi = p.M;
    while (lo < hi) {
        const uint mid = (lo + hi) >> 1u;
        if (positions[mid] >= 0) lo = mid + 1u;
        else hi = mid;
    }
    const uint valid_len = lo;
    if (valid_len == 0u) return;

    const uint hist_len = p.W - 1u;
    device bfloat* hist = reinterpret_cast<device bfloat*>(
        cont_pool + ulong(uint(slot_i)) * ulong(p.state_row_bytes) + ulong(p.hist_region_off));

    bfloat new_h[8];
    if (valid_len >= hist_len) {
        for (uint k = 0u; k < hist_len && k < 8u; ++k) {
            new_h[k] = x[grain_offset_2d(valid_len - hist_len + k, p.C, c)];
        }
    } else {
        const uint keep = hist_len - valid_len;
        for (uint k = 0u; k < keep && k < 8u; ++k) {
            new_h[k] = hist[grain_offset_2d(k + valid_len, p.C, c)];
        }
        for (uint k = 0u; k < valid_len && (keep + k) < 8u; ++k) {
            new_h[keep + k] = x[grain_offset_2d(k, p.C, c)];
        }
    }
    for (uint k = 0u; k < hist_len && k < 8u; ++k) {
        hist[grain_offset_2d(k, p.C, c)] = new_h[k];
    }
}

// Parallel time-tiled fused K+V prefill sconv (M >= 32, read-only on ContinuationPool!).
// Dispatch: grid = (div_ceil(Hkv * D, 256), div_ceil(M, 16), 2), tg = (256, 1, 1)
[[kernel]] void ink2_sconv_prefill_kv_bf16(
    device const bfloat* K_raw           [[buffer(0)]],
    device const bfloat* V_raw           [[buffer(1)]],
    device const bfloat* k_static_w      [[buffer(2)]],
    device const bfloat* v_static_w      [[buffer(3)]],
    device const bfloat* k_dyn_w         [[buffer(4)]],
    device const bfloat* v_dyn_w         [[buffer(5)]],
    device const int* positions          [[buffer(6)]],
    device const int* state_slots        [[buffer(7)]],
    device const uchar* cont_pool        [[buffer(8)]],
    device bfloat* K_conv                [[buffer(9)]],
    device bfloat* V_conv                [[buffer(10)]],
    constant Ink2FusedKvClipParams& p    [[buffer(11)]],
    uint3 tgid                           [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]])
{
    const uint kv_dim = p.Hkv * p.D;
    const uint c = tgid.x * 256u + tid;
    const uint t_start = tgid.y * 16u;
    const uint is_v = tgid.z;
    if (c >= kv_dim || t_start >= p.M || is_v >= 2u || p.W < 2u) return;

    device const bfloat* x = (is_v == 0u) ? K_raw : V_raw;
    device const bfloat* static_w = (is_v == 0u) ? k_static_w : v_static_w;
    device const bfloat* dyn_w = (is_v == 0u) ? k_dyn_w : v_dyn_w;
    device bfloat* out = (is_v == 0u) ? K_conv : V_conv;
    const uint hist_off = (is_v == 0u) ? p.k_hist_off : p.v_hist_off;

    const uint W = p.W;
    const uint hist_len = W - 1u;
    const uint t_end = min(t_start + 16u, p.M);
    const int slot_i = state_slots[0];
    const bool valid_slot = (slot_i > 0) && (uint(slot_i) < p.num_state_rows);
    device const bfloat* hist = valid_slot
        ? reinterpret_cast<device const bfloat*>(cont_pool + ulong(uint(slot_i)) * ulong(p.state_row_bytes) + ulong(hist_off))
        : nullptr;

    float sw[8];
    for (uint lag = 0u; lag < W && lag < 8u; ++lag) {
        if (p.is_dynamic != 0u) {
            sw[lag] = float(static_w[grain_offset_2d(lag, kv_dim, c)]);
        } else {
            sw[lag] = float(static_w[grain_offset_2d(c, W, W - 1u - lag)]);
        }
    }

    float hbuf[8];
    for (uint r = 0u; r < hist_len && r < 8u; ++r) {
        const int prev_m = int(t_start) - int(hist_len) + int(r);
        if (prev_m >= 0) {
            hbuf[r] = (positions[uint(prev_m)] >= 0) ? float(x[grain_offset_2d(uint(prev_m), kv_dim, c)]) : 0.0f;
        } else {
            const int hi = int(hist_len) + prev_m;
            hbuf[r] = (hist != nullptr && hi >= 0 && uint(hi) < hist_len)
                ? float(hist[grain_offset_2d(uint(hi), kv_dim, c)])
                : 0.0f;
        }
    }

    const float norm_scale = (p.is_dynamic != 0u) ? rsqrt(float(2u * W + 1u)) : rsqrt(float(W + 1u));
    const uint h_idx = (p.D > 0u) ? (c / p.D) : 0u;

    for (uint m = t_start; m < t_end; ++m) {
        const int pos = positions[m];
        if (pos < 0) {
            out[grain_offset_2d(m, kv_dim, c)] = bfloat(0.0f);
            continue;
        }
        const float x_cur = float(x[grain_offset_2d(m, kv_dim, c)]);
        float acc = x_cur;
        for (uint lag = 0u; lag < W && lag < 8u; ++lag) {
            float xv = 0.0f;
            if (int(lag) <= pos) {
                xv = (lag == 0u) ? x_cur : hbuf[hist_len - lag];
            }
            float wv = sw[lag];
            if (p.is_dynamic != 0u) {
                wv += float(dyn_w[ulong(m) * ulong(p.Hkv * W) + ulong(h_idx * W + lag)]);
            }
            acc = fma(wv, xv, acc);
        }
        out[grain_offset_2d(m, kv_dim, c)] = bfloat(acc * norm_scale);
        for (uint k = 0u; k + 1u < hist_len && k + 1u < 8u; ++k) {
            hbuf[k] = hbuf[k + 1u];
        }
        if (hist_len > 0u) {
            hbuf[hist_len - 1u] = x_cur;
        }
    }
}

// Race-free K+V tail-history commit for parallel prefill sconv (strict null-row-0 immutability).
// Dispatch: grid = (div_ceil(Hkv * D, 256), 2, 1), tg = (256, 1, 1)
[[kernel]] void ink2_sconv_commit_hist_kv_bf16(
    device const bfloat* K_raw           [[buffer(0)]],
    device const bfloat* V_raw           [[buffer(1)]],
    device const int* positions          [[buffer(2)]],
    device const int* state_slots        [[buffer(3)]],
    device uchar* cont_pool              [[buffer(4)]],
    constant Ink2FusedKvClipParams& p    [[buffer(5)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]])
{
    const uint kv_dim = p.Hkv * p.D;
    const uint c = tgid.x * 256u + tid;
    const uint is_v = tgid.y;
    if (c >= kv_dim || is_v >= 2u || p.M == 0u || p.W < 2u) return;
    const int slot_i = state_slots[0];
    if (slot_i <= 0 || uint(slot_i) >= p.num_state_rows) return;

    uint lo = 0u, hi = p.M;
    while (lo < hi) {
        const uint mid = (lo + hi) >> 1u;
        if (positions[mid] >= 0) lo = mid + 1u;
        else hi = mid;
    }
    const uint valid_len = lo;
    if (valid_len == 0u) return;

    device const bfloat* x = (is_v == 0u) ? K_raw : V_raw;
    const uint hist_off = (is_v == 0u) ? p.k_hist_off : p.v_hist_off;
    const uint hist_len = p.W - 1u;
    device bfloat* hist = reinterpret_cast<device bfloat*>(
        cont_pool + ulong(uint(slot_i)) * ulong(p.state_row_bytes) + ulong(hist_off));

    bfloat new_h[8];
    if (valid_len >= hist_len) {
        for (uint k = 0u; k < hist_len && k < 8u; ++k) {
            new_h[k] = x[grain_offset_2d(valid_len - hist_len + k, kv_dim, c)];
        }
    } else {
        const uint keep = hist_len - valid_len;
        for (uint k = 0u; k < keep && k < 8u; ++k) {
            new_h[k] = hist[grain_offset_2d(k + valid_len, kv_dim, c)];
        }
        for (uint k = 0u; k < valid_len && (keep + k) < 8u; ++k) {
            new_h[keep + k] = x[grain_offset_2d(k, kv_dim, c)];
        }
    }
    for (uint k = 0u; k < hist_len && k < 8u; ++k) {
        hist[grain_offset_2d(k, kv_dim, c)] = new_h[k];
    }
}

// Fused K/V sconv (regular or non-mutating spec) + Q/K/Rel L2 clip + V RMSNorm + KV cache write!
// Eliminates 96 sconv dispatches + 48 barriers + k_conv/v_conv DRAM roundtrips across 48 visits.
// Dispatch: grid = (Hq, 1, 1), tg = (64, 1, 1)
template <bool SpecMode>
[[kernel]] void ink2_sconv_qk_clip_vnorm_kvwrite_impl(
    device bfloat* Q                     [[buffer(0)]],  // [M, Hq * D]
    device const bfloat* K_raw           [[buffer(1)]],  // [M, Hkv * D]
    device const bfloat* V_raw           [[buffer(2)]],  // [M, Hkv * D]
    device bfloat* Rel                   [[buffer(3)]],  // [M, Hq * d_rel]
    device const float* q_scale          [[buffer(4)]],  // [Hq * D]
    device const float* rel_scale        [[buffer(5)]],  // [Hq * d_rel]
    device const bfloat* k_static_w      [[buffer(6)]],
    device const bfloat* v_static_w      [[buffer(7)]],
    device const bfloat* k_dyn_w         [[buffer(8)]],
    device const bfloat* v_dyn_w         [[buffer(9)]],
    device const int* positions          [[buffer(10)]], // [M]
    device const int* state_slots        [[buffer(11)]], // [1]
    device uchar* cont_pool              [[buffer(12)]],
    device bfloat* sconv_log             [[buffer(13)]], // used when SpecMode
    device bfloat* K_cache               [[buffer(14)]], // local: [kv_cap, Hkv*D]; global: paged [num_pages, pt, Hkv*D]
    device bfloat* V_cache               [[buffer(15)]], // local: [kv_cap, Hkv*D]; global: paged [num_pages, pt, Hkv*D]
    constant Ink2FusedKvClipParams& p    [[buffer(16)]],
    device const int* page_block_table   [[buffer(17)]],
    uint tgid                            [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint simd_id                         [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]])
{
    const uint h = tgid;
    if (h >= p.Hq || p.M == 0u || p.W < 2u) return;

    threadgroup float tg_sg[4];
    threadgroup float tg_kh[8 * 128];
    threadgroup float tg_vh[8 * 128];

    const uint W = p.W;
    const uint hist_len = W - 1u;
    const uint kv_dim = p.Hkv * p.D;
    const float norm_scale = (p.is_dynamic != 0u) ? rsqrt(float(2u * W + 1u)) : rsqrt(float(W + 1u));
    const int slot_i = state_slots[0];
    const bool valid_slot = (slot_i > 0) && (uint(slot_i) < p.num_state_rows);
    device bfloat* k_hist = valid_slot
        ? reinterpret_cast<device bfloat*>(cont_pool + ulong(uint(slot_i)) * ulong(p.state_row_bytes) + ulong(p.k_hist_off))
        : nullptr;
    device bfloat* v_hist = valid_slot
        ? reinterpret_cast<device bfloat*>(cont_pool + ulong(uint(slot_i)) * ulong(p.state_row_bytes) + ulong(p.v_hist_off))
        : nullptr;

    if (h < p.Hkv) {
        for (uint d = tid; d < p.D && d < 128u; d += 64u) {
            const uint c = h * p.D + d;
            for (uint k = 0u; k < hist_len && k < 8u; ++k) {
                const float khv = (k_hist != nullptr) ? float(k_hist[grain_offset_2d(k, kv_dim, c)]) : 0.0f;
                const float vhv = (v_hist != nullptr) ? float(v_hist[grain_offset_2d(k, kv_dim, c)]) : 0.0f;
                tg_kh[k * 128u + d] = khv;
                tg_vh[k * 128u + d] = vhv;
                if constexpr (SpecMode) {
                    sconv_log[ulong(p.k_log_elem_off) + ulong(k) * ulong(kv_dim) + ulong(c)] = bfloat(khv);
                    sconv_log[ulong(p.v_log_elem_off) + ulong(k) * ulong(kv_dim) + ulong(c)] = bfloat(vhv);
                }
            }
        }
    }

    const ulong qs_base = ulong(h) * ulong(p.D);
    const ulong rs_base = ulong(h) * ulong(p.d_rel);

    for (uint m = 0u; m < p.M; ++m) {
        const int pos = positions[m];
        float tau = 1.0f;
        if (p.is_local == 0u && pos >= 0) {
            const float ratio = max(float(pos + 1) / float(p.log_floor), 1.0f);
            tau = 1.0f + p.log_alpha * log(ratio);
        }

        // 1. Q L2 clip + learned scale + tau (fast 2-simdgroup simd_sum!)
        const ulong q_base = ulong(m) * ulong(p.Hq * p.D) + ulong(h * p.D);
        float qsq = 0.0f;
        for (uint d = tid; d < p.D; d += 64u) {
            const float v = float(Q[q_base + d]) * q_scale[qs_base + d];
            qsq = fma(v, v, qsq);
        }
        const float sg_q = simd_sum(qsq);
        if (lane == 0u) tg_sg[simd_id] = sg_q;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float q_clip_mul = min(1.0f, p.qk_clip / (sqrt(tg_sg[0] + tg_sg[1]) + p.eps)) * tau;
        for (uint d = tid; d < p.D; d += 64u) {
            Q[q_base + d] = bfloat(float(Q[q_base + d]) * q_scale[qs_base + d] * q_clip_mul);
        }

        // 2. Rel L2 clip + learned scale + tau
        const ulong r_base = ulong(m) * ulong(p.Hq * p.d_rel) + ulong(h * p.d_rel);
        float rsq = 0.0f;
        for (uint d = tid; d < p.d_rel; d += 64u) {
            const float v = float(Rel[r_base + d]) * rel_scale[rs_base + d];
            rsq = fma(v, v, rsq);
        }
        const float sg_r = simd_sum(rsq);
        if (lane == 0u) tg_sg[simd_id] = sg_r;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float r_clip_mul = min(1.0f, p.rel_clip / (sqrt(tg_sg[0] + tg_sg[1]) + p.eps)) * tau;
        for (uint d = tid; d < p.d_rel; d += 64u) {
            Rel[r_base + d] = bfloat(float(Rel[r_base + d]) * rel_scale[rs_base + d] * r_clip_mul);
        }

        // 3. Fused K/V sconv + K L2 clip + V gainless RMSNorm -> KV cache write
        if (h < p.Hkv) {
            if (pos < 0) {
                if constexpr (SpecMode) {
                    for (uint d = tid; d < p.D; d += 64u) {
                        const uint c = h * p.D + d;
                        sconv_log[ulong(p.k_log_elem_off) + ulong(hist_len + m) * ulong(kv_dim) + ulong(c)] = bfloat(0.0f);
                        sconv_log[ulong(p.v_log_elem_off) + ulong(hist_len + m) * ulong(kv_dim) + ulong(c)] = bfloat(0.0f);
                    }
                }
            } else {
                const ulong kv_in_base = ulong(m) * ulong(kv_dim) + ulong(h * p.D);
                float kc_r[2] = {0.0f, 0.0f};
                float vc_r[2] = {0.0f, 0.0f};
                float ksq = 0.0f, vsq = 0.0f;
                for (uint i = 0u; i < 2u; ++i) {
                    const uint d = tid + i * 64u;
                    if (d >= p.D) break;
                    const uint c = h * p.D + d;
                    const float xk = float(K_raw[kv_in_base + d]);
                    const float xv = float(V_raw[kv_in_base + d]);
                    if constexpr (SpecMode) {
                        sconv_log[ulong(p.k_log_elem_off) + ulong(hist_len + m) * ulong(kv_dim) + ulong(c)] = bfloat(xk);
                        sconv_log[ulong(p.v_log_elem_off) + ulong(hist_len + m) * ulong(kv_dim) + ulong(c)] = bfloat(xv);
                    }
                    float kacc = xk, vacc = xv;
                    for (uint lag = 0u; lag < W; ++lag) {
                        float k_in = 0.0f, v_in = 0.0f;
                        if (int(lag) <= pos) {
                            if (lag == 0u) {
                                k_in = xk;
                                v_in = xv;
                            } else {
                                const uint hi = hist_len - lag;
                                k_in = (hi < 8u) ? tg_kh[hi * 128u + d] : 0.0f;
                                v_in = (hi < 8u) ? tg_vh[hi * 128u + d] : 0.0f;
                            }
                        }
                        float kw = 0.0f, vw = 0.0f;
                        if (p.is_dynamic != 0u) {
                            const ulong doff = ulong(m) * ulong(p.Hkv * W) + ulong(h * W + lag);
                            kw = float(k_static_w[grain_offset_2d(lag, kv_dim, c)]) + float(k_dyn_w[doff]);
                            vw = float(v_static_w[grain_offset_2d(lag, kv_dim, c)]) + float(v_dyn_w[doff]);
                        } else {
                            const uint tap = W - 1u - lag;
                            kw = float(k_static_w[grain_offset_2d(c, W, tap)]);
                            vw = float(v_static_w[grain_offset_2d(c, W, tap)]);
                        }
                        kacc = fma(kw, k_in, kacc);
                        vacc = fma(vw, v_in, vacc);
                    }
                    const float kc = float(bfloat(kacc * norm_scale));
                    const float vc = float(bfloat(vacc * norm_scale));
                    kc_r[i] = kc;
                    vc_r[i] = vc;
                    ksq = fma(kc, kc, ksq);
                    vsq = fma(vc, vc, vsq);
                    for (uint k = 0u; k + 1u < hist_len && k + 1u < 8u; ++k) {
                        tg_kh[k * 128u + d] = tg_kh[(k + 1u) * 128u + d];
                        tg_vh[k * 128u + d] = tg_vh[(k + 1u) * 128u + d];
                    }
                    if (hist_len > 0u) {
                        tg_kh[(hist_len - 1u) * 128u + d] = xk;
                        tg_vh[(hist_len - 1u) * 128u + d] = xv;
                    }
                }
                const float sg_k = simd_sum(ksq);
                const float sg_v = simd_sum(vsq);
                if (lane == 0u) {
                    tg_sg[simd_id] = sg_k;
                    tg_sg[2u + simd_id] = sg_v;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const float k_mul = min(1.0f, p.qk_clip / (sqrt(tg_sg[0] + tg_sg[1]) + p.eps));
                const float v_inv = rsqrt((tg_sg[2] + tg_sg[3]) / float(p.D) + p.eps);
                bool write_ok = false;
                ulong kv_out_base = 0ull;
                if (p.is_local != 0u) {
                    if (p.kv_cap > 0u) {
                        const uint slot = uint(pos) % p.kv_cap;
                        kv_out_base = ulong(slot) * ulong(kv_dim) + ulong(h * p.D);
                        write_ok = true;
                    }
                } else if (p.page_tokens > 0u) {
                    const uint pg_idx = uint(pos) / p.page_tokens;
                    const uint pg_off = uint(pos) % p.page_tokens;
                    const int phys_pg = (pg_idx < p.max_pages_per_seq) ? page_block_table[pg_idx] : -1;
                    if (phys_pg >= 0) {
                        kv_out_base = (ulong(uint(phys_pg)) * ulong(p.page_tokens) + ulong(pg_off)) * ulong(kv_dim)
                                    + ulong(h * p.D);
                        write_ok = true;
                    }
                }
                if (write_ok) {
                    for (uint i = 0u; i < 2u; ++i) {
                        const uint d = tid + i * 64u;
                        if (d < p.D) {
                            K_cache[kv_out_base + d] = bfloat(kc_r[i] * k_mul);
                            V_cache[kv_out_base + d] = bfloat(vc_r[i] * v_inv);
                        }
                    }
                }
            }
        }
    }

    if constexpr (!SpecMode) {
        if (h < p.Hkv && valid_slot) {
            for (uint d = tid; d < p.D && d < 128u; d += 64u) {
                const uint c = h * p.D + d;
                for (uint k = 0u; k < hist_len && k < 8u; ++k) {
                    k_hist[grain_offset_2d(k, kv_dim, c)] = bfloat(tg_kh[k * 128u + d]);
                    v_hist[grain_offset_2d(k, kv_dim, c)] = bfloat(tg_vh[k * 128u + d]);
                }
            }
        }
    }
}

template [[host_name("ink2_sconv_qk_clip_vnorm_kvwrite")]] kernel void ink2_sconv_qk_clip_vnorm_kvwrite_impl<false>(
    device bfloat*, device const bfloat*, device const bfloat*, device bfloat*,
    device const float*, device const float*, device const bfloat*, device const bfloat*,
    device const bfloat*, device const bfloat*, device const int*, device const int*,
    device uchar*, device bfloat*, device bfloat*, device bfloat*,
    constant Ink2FusedKvClipParams&, device const int*, uint, uint, uint, uint);
template [[host_name("ink2_sconv_spec_qk_clip_vnorm_kvwrite")]] kernel void ink2_sconv_qk_clip_vnorm_kvwrite_impl<true>(
    device bfloat*, device const bfloat*, device const bfloat*, device bfloat*,
    device const float*, device const float*, device const bfloat*, device const bfloat*,
    device const bfloat*, device const bfloat*, device const int*, device const int*,
    device uchar*, device bfloat*, device bfloat*, device bfloat*,
    constant Ink2FusedKvClipParams&, device const int*, uint, uint, uint, uint);

// Q/K/Rel L2 clip + gainless Value RMSNorm + KV cache write (local ring or paged global KV).
// Uses 2-simdgroup simd_sum (6x fewer barriers!) and fast padded-row exit (pos < 0).
// Dispatch: grid = (Hq, M, 1), tg = (64, 1, 1)
[[kernel]] void ink2_qk_clip_vnorm_kvwrite(
    device bfloat* Q                 [[buffer(0)]], // [M, Hq * D] (in-place clipped)
    device const bfloat* K_in        [[buffer(1)]], // [M, Hkv * D]
    device const bfloat* V_in        [[buffer(2)]], // [M, Hkv * D]
    device bfloat* Rel               [[buffer(3)]], // [M, Hq * d_rel] (in-place clipped)
    device const float* q_scale      [[buffer(4)]], // [Hq, D]
    device const float* rel_scale    [[buffer(5)]], // [Hq, d_rel]
    device const int* positions      [[buffer(6)]], // [M]
    device bfloat* K_cache           [[buffer(7)]], // local: [kv_cap, Hkv*D]; global: paged [num_pages, pt, Hkv*D]
    device bfloat* V_cache           [[buffer(8)]], // local: [kv_cap, Hkv*D]; global: paged [num_pages, pt, Hkv*D]
    constant Ink2ClipAttnParams& p   [[buffer(9)]],
    device const int* page_block_table [[buffer(10)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x;
    const uint m = tgid.y;
    if (m >= p.M || h >= p.Hq) return;
    const int pos = positions[m];
    const ulong q_base = ulong(m) * ulong(p.Hq * p.D) + ulong(h * p.D);
    const ulong r_base = ulong(m) * ulong(p.Hq * p.d_rel) + ulong(h * p.d_rel);
    if (pos < 0) {
        for (uint d = tid; d < p.D; d += 64u) Q[q_base + d] = bfloat(0.0f);
        for (uint d = tid; d < p.d_rel; d += 64u) Rel[r_base + d] = bfloat(0.0f);
        return;
    }

    float tau = 1.0f;
    if (p.is_local == 0u) {
        float ratio = max(float(pos + 1) / float(p.log_floor), 1.0f);
        tau = 1.0f + p.log_alpha * log(ratio);
    }

    // 1. Q L2 clip + learned per-element [Hq, D] scale + tau
    threadgroup float tg_sg[4];
    const ulong qs_base = ulong(h) * ulong(p.D);
    float sq = 0.0f;
    for (uint d = tid; d < p.D; d += 64u) {
        float v = float(Q[q_base + d]) * q_scale[qs_base + d];
        sq = fma(v, v, sq);
    }
    const float sg_q = simd_sum(sq);
    if (lane == 0u) tg_sg[simd_id] = sg_q;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float q_clip_mul = min(1.0f, p.qk_clip / (sqrt(tg_sg[0] + tg_sg[1]) + p.eps)) * tau;
    for (uint d = tid; d < p.D; d += 64u) {
        Q[q_base + d] = bfloat(float(Q[q_base + d]) * q_scale[qs_base + d] * q_clip_mul);
    }

    // 2. Rel L2 clip + learned per-element [Hq, d_rel] scale + tau
    const ulong rs_base = ulong(h) * ulong(p.d_rel);
    float rsq = 0.0f;
    for (uint d = tid; d < p.d_rel; d += 64u) {
        float v = float(Rel[r_base + d]) * rel_scale[rs_base + d];
        rsq = fma(v, v, rsq);
    }
    const float sg_r = simd_sum(rsq);
    if (lane == 0u) tg_sg[simd_id] = sg_r;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float r_clip_mul = min(1.0f, p.rel_clip / (sqrt(tg_sg[0] + tg_sg[1]) + p.eps)) * tau;
    for (uint d = tid; d < p.d_rel; d += 64u) {
        Rel[r_base + d] = bfloat(float(Rel[r_base + d]) * rel_scale[rs_base + d] * r_clip_mul);
    }

    // 3. K L2 clip & V gainless RMSNorm -> write to local ring or paged global KV cache
    if (h < p.Hkv) {
        const ulong kv_dim_u = ulong(p.Hkv) * ulong(p.D);
        bool write_ok = false;
        ulong kv_out_base = 0ull;
        if (p.is_local != 0u) {
            if (p.kv_cap > 0u) {
                const uint slot = uint(pos) % p.kv_cap;
                kv_out_base = ulong(slot) * kv_dim_u + ulong(h * p.D);
                write_ok = true;
            }
        } else if (p.page_tokens > 0u) {
            const uint pg_idx = uint(pos) / p.page_tokens;
            const uint pg_off = uint(pos) % p.page_tokens;
            const int phys_pg = (pg_idx < p.max_pages_per_seq) ? page_block_table[pg_idx] : -1;
            if (phys_pg >= 0) {
                kv_out_base = (ulong(uint(phys_pg)) * ulong(p.page_tokens) + ulong(pg_off)) * kv_dim_u
                            + ulong(h * p.D);
                write_ok = true;
            }
        }
        if (write_ok) {
            const ulong kv_in_base = ulong(m) * kv_dim_u + ulong(h * p.D);
            float ksq = 0.0f, vsq = 0.0f;
            for (uint d = tid; d < p.D; d += 64u) {
                float kv = float(K_in[kv_in_base + d]);
                float vv = float(V_in[kv_in_base + d]);
                ksq = fma(kv, kv, ksq);
                vsq = fma(vv, vv, vsq);
            }
            const float sg_k = simd_sum(ksq);
            const float sg_v = simd_sum(vsq);
            if (lane == 0u) {
                tg_sg[simd_id] = sg_k;
                tg_sg[2u + simd_id] = sg_v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float k_mul = min(1.0f, p.qk_clip / (sqrt(tg_sg[0] + tg_sg[1]) + p.eps));
            const float v_inv = rsqrt((tg_sg[2] + tg_sg[3]) / float(p.D) + p.eps);

            for (uint d = tid; d < p.D; d += 64u) {
                K_cache[kv_out_base + d] = bfloat(float(K_in[kv_in_base + d]) * k_mul);
                V_cache[kv_out_base + d] = bfloat(float(V_in[kv_in_base + d]) * v_inv);
            }
        }
    }
}

GRAIN_INLINE void ink2_rel_sink_accum_tok(
    device const bfloat* k_ptr,
    device const bfloat* v_ptr,
    device const bfloat* rel_proj,
    threadgroup const float* tg_rel,
    threadgroup float* tg_sg,
    const thread float (&q_reg)[4],
    thread float (&acc_d)[4],
    thread float& m_max,
    thread float& l_sum,
    uint dist,
    uint D,
    uint d_rel,
    uint rel_extent,
    float sm_scale,
    uint tid,
    uint simd_id,
    uint lane)
{
    float p_dot = 0.0f;
    for (uint i = 0u; i < 4u; ++i) {
        const uint d = tid + i * 64u;
        if (d < D) {
            p_dot = fma(q_reg[i], float(k_ptr[d]), p_dot);
        }
    }
    const float rb_lane = (tid < d_rel)
        ? (tg_rel[tid] * float(rel_proj[ulong(tid) * ulong(rel_extent) + ulong(dist)]))
        : 0.0f;
    const float sg_dot = simd_sum(p_dot);
    const float sg_rb = simd_sum(rb_lane);
    if (lane == 0u) {
        tg_sg[simd_id] = sg_dot;
        tg_sg[2u + simd_id] = sg_rb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float score = (tg_sg[0] + tg_sg[1]) * sm_scale + (tg_sg[2] + tg_sg[3]);

    const float new_max = max(m_max, score);
    const float rescale = exp(m_max - new_max);
    const float w_k = exp(score - new_max);
    l_sum = l_sum * rescale + w_k;
    m_max = new_max;
    for (uint i = 0u; i < 4u; ++i) {
        const uint d = tid + i * 64u;
        if (d < D) {
            acc_d[i] = acc_d[i] * rescale + w_k * float(v_ptr[d]);
        }
    }
}

// Causal sliding-window (local circular ring) / global (paged KV_PAGES, 64-bit ulong indexing)
// GQA with relative distance bias + attention sink + head output gate.
// Register-cached Q + threadgroup-cached Rel + 1-barrier 2-simdgroup simd_sum (7x fewer barriers!).
// Dispatch: grid = (Hq, M, 1), tg = (64, 1, 1)
[[kernel]] void ink2_rel_sink_attn_bf16(
    device const bfloat* Q           [[buffer(0)]], // [M, Hq * D]
    device const bfloat* K_cache     [[buffer(1)]], // local: [kv_cap, Hkv*D]; global: paged [num_pages, pt, Hkv*D]
    device const bfloat* V_cache     [[buffer(2)]], // local: [kv_cap, Hkv*D]; global: paged [num_pages, pt, Hkv*D]
    device const bfloat* Rel         [[buffer(3)]], // [M, Hq * d_rel]
    device const bfloat* rel_proj    [[buffer(4)]], // [d_rel, rel_extent]
    device const float* sink         [[buffer(5)]], // [M, Hq]
    device const bfloat* gate        [[buffer(6)]], // [M, Hq * D]
    device const int* positions      [[buffer(7)]], // [M]
    device bfloat* out               [[buffer(8)]], // [M, Hq * D]
    constant Ink2ClipAttnParams& p   [[buffer(9)]],
    device const int* page_block_table [[buffer(10)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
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
    const float sm_scale = rsqrt(float(p.D));
    const ulong r_base = ulong(m) * ulong(p.Hq * p.d_rel) + ulong(h * p.d_rel);

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint i = 0u; i < 4u; ++i) {
        const uint d = tid + i * 64u;
        if (d < p.D) q_reg[i] = float(Q[q_base + d]);
    }
    threadgroup float tg_rel[64];
    if (tid < p.d_rel) {
        tg_rel[tid] = float(Rel[r_base + tid]);
    }
    threadgroup float tg_sg[4];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Online softmax seeded with attention sink (virtual key with value = 0)
    float m_max = sink[ulong(m) * ulong(p.Hq) + ulong(h)];
    float l_sum = 1.0f;
    float acc_d[4] = {0.0f, 0.0f, 0.0f, 0.0f}; // supports D up to 256 (4 elems/thread @ tg=64)

    const ulong kv_tok_elems = ulong(p.Hkv) * ulong(p.D);
    if (p.is_local != 0u) {
        if (p.kv_cap > 0u) {
            const uint end_k = uint(q_pos) + 1u;
            uint first_k = (end_k > p.window) ? (end_k - p.window) : 0u;
            if (end_k > p.kv_cap) {
                first_k = max(first_k, end_k - p.kv_cap);
            }
            for (uint kpos = first_k; kpos < end_k; ++kpos) {
                const uint slot = kpos % p.kv_cap;
                const ulong kv_base = ulong(slot) * kv_tok_elems + ulong(kvh * p.D);
                const uint dist = min(uint(q_pos) - kpos, p.rel_extent - 1u);
                ink2_rel_sink_accum_tok(
                    K_cache + kv_base, V_cache + kv_base, rel_proj, tg_rel, tg_sg,
                    q_reg, acc_d, m_max, l_sum, dist, p.D, p.d_rel, p.rel_extent,
                    sm_scale, tid, simd_id, lane);
            }
        }
    } else if (p.page_tokens > 0u) {
        const ulong max_tok64 = ulong(p.max_pages_per_seq) * ulong(p.page_tokens);
        const uint end_k = uint(min(ulong(uint(q_pos)) + 1ull, max_tok64));
        const uint num_pgs = (end_k + p.page_tokens - 1u) / p.page_tokens;
        const ulong page_elems = ulong(p.page_tokens) * kv_tok_elems;
        for (uint pg = 0u; pg < num_pgs; ++pg) {
            const int phys_pg = page_block_table[pg];
            if (phys_pg < 0) continue;
            const uint tok_base = pg * p.page_tokens;
            const uint off_end = min(p.page_tokens, end_k - tok_base);
            const ulong page_head_base = ulong(uint(phys_pg)) * page_elems + ulong(kvh) * ulong(p.D);
            for (uint off = 0u; off < off_end; ++off) {
                const uint kpos = tok_base + off;
                const ulong kv_base = page_head_base + ulong(off) * kv_tok_elems;
                const uint dist = min(uint(q_pos) - kpos, p.rel_extent - 1u);
                ink2_rel_sink_accum_tok(
                    K_cache + kv_base, V_cache + kv_base, rel_proj, tg_rel, tg_sg,
                    q_reg, acc_d, m_max, l_sum, dist, p.D, p.d_rel, p.rel_extent,
                    sm_scale, tid, simd_id, lane);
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

// Inkling-2-Mini sigmoid + gate.bias top-k router with route_scale & padded-row masking.
// Masks padded rows (positions[m] < 0 -> expert_ids = -1, weights = 0) so moe_sort_tokens_by_expert
// skips padded tail tokens cleanly! Parallel 128-thread sigmoid + simdgroup top-k reduction.
// Dispatch: grid = (M, 1, 1), tg = (128, 1, 1)
[[kernel]] void ink2_router_situ_topk_f32(
    device const float* logits       [[buffer(0)]], // [M, E]
    device const float* bias         [[buffer(1)]], // [E]
    device int* out_ids              [[buffer(2)]], // [M, top_k]
    device float* out_weights        [[buffer(3)]], // [M, top_k]
    constant Ink2SituParams& p       [[buffer(4)]],
    device const int* positions      [[buffer(5)]], // [M] (< 0 => padded)
    uint m                           [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    if (m >= p.M) return;
    const uint E = p.E;
    const uint K = p.top_k;
    const ulong o_base = grain_offset_2d(m, K, 0u);
    if (positions[m] < 0) {
        if (tid < K) {
            out_ids[o_base + tid] = -1;
            out_weights[o_base + tid] = 0.0f;
        }
        return;
    }

    const ulong l_base = grain_offset_2d(m, E, 0u);
    const uint E_cap = min(E, 512u);

    threadgroup float tg_s[512];
    threadgroup float tg_b[512];
    threadgroup float tg_sg_max[4];
    threadgroup uint  tg_sg_eid[4];
    threadgroup float tg_sel_s[16];
    threadgroup int   tg_sel_e[16];

    for (uint e = tid; e < E_cap; e += 128u) {
        const float s = 1.0f / (1.0f + exp(-logits[l_base + e]));
        tg_s[e] = s;
        tg_b[e] = s + bias[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u; k < K && k < 16u; ++k) {
        float loc_b = -INFINITY;
        uint  loc_e = 0xFFFFFFFFu;
        for (uint e = tid; e < E_cap; e += 128u) {
            const float bv = tg_b[e];
            if (bv > loc_b || (bv == loc_b && e < loc_e)) {
                loc_b = bv;
                loc_e = e;
            }
        }
        const float sg_b = simd_max(loc_b);
        const uint  sg_e = simd_min((loc_b == sg_b) ? loc_e : 0xFFFFFFFFu);
        if (lane == 0u) {
            tg_sg_max[simd_id] = sg_b;
            tg_sg_eid[simd_id] = sg_e;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float best_b = -INFINITY;
            uint  best_e = 0xFFFFFFFFu;
            for (uint sg = 0u; sg < 4u; ++sg) {
                const float bv = tg_sg_max[sg];
                const uint  ev = tg_sg_eid[sg];
                if (ev < E_cap && (bv > best_b || (bv == best_b && ev < best_e))) {
                    best_b = bv;
                    best_e = ev;
                }
            }
            if (best_e < E_cap) {
                tg_sel_e[k] = int(best_e);
                tg_sel_s[k] = tg_s[best_e];
                tg_b[best_e] = -INFINITY;
            } else {
                tg_sel_e[k] = -1;
                tg_sel_s[k] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float denom = 0.0f;
        for (uint k = 0u; k < K && k < 16u; ++k) denom += tg_sel_s[k];
        const float scale = (denom > 0.0f) ? (p.route_scale / denom) : (p.route_scale / float(K));
        for (uint k = 0u; k < K && k < 16u; ++k) {
            out_ids[o_base + k] = tg_sel_e[k];
            out_weights[o_base + k] = tg_sel_s[k] * scale;
        }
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

// ===========================================================================
// Fast Zero-LUT Bit-Identity FP4 E2M1 / FP8 E4M3 / UE8M0 Helpers
// (Zero constant-cache bank conflicts across divergent SIMD lanes on Apple GPU!)
// ===========================================================================
GRAIN_INLINE float ink2_ue8m0_fast(uchar s) {
    return select(as_type<float>(uint(s) << 23u), as_type<float>(0x00400000u), s == 0u);
}

// Branch-free SIMD half2 decode of 4 signed FP8 E4M3 bytes (scaled by 2^-8; fold 256.0f into UE8M0!).
GRAIN_INLINE float4 ink2_fp8_4_scaled_f32(uint word) {
    const uint h01 = ((word & 0x007Fu) << 7u)  | ((word & 0x0080u) << 8u)
                   | ((word & 0x7F00u) << 15u) | ((word & 0x8000u) << 16u);
    const uint w23 = word >> 16u;
    const uint h23 = ((w23  & 0x007Fu) << 7u)  | ((w23  & 0x0080u) << 8u)
                   | ((w23  & 0x7F00u) << 15u) | ((w23  & 0x8000u) << 16u);
    const half2 v01 = as_type<half2>(h01);
    const half2 v23 = as_type<half2>(h23);
    return float4(float(v01.x), float(v01.y), float(v23.x), float(v23.y));
}

GRAIN_INLINE float4 ink2_unpack_fp8x4(uint word) {
    return ink2_fp8_4_scaled_f32(word) * 256.0f;
}

// 512-byte constant-cache FP8 E4M3FN -> half LUT (100% bit-exact for all 256 values; NaN 0x7F/0xFF -> 0.0h).
constant half INK2_E4M3_LUT[256] = {
    0.0h, 0.001953125h, 0.00390625h, 0.005859375h, 0.0078125h, 0.009765625h, 0.01171875h, 0.013671875h,
    0.015625h, 0.017578125h, 0.01953125h, 0.021484375h, 0.0234375h, 0.025390625h, 0.02734375h, 0.029296875h,
    0.03125h, 0.03515625h, 0.0390625h, 0.04296875h, 0.046875h, 0.05078125h, 0.0546875h, 0.05859375h,
    0.0625h, 0.0703125h, 0.078125h, 0.0859375h, 0.09375h, 0.1015625h, 0.109375h, 0.1171875h,
    0.125h, 0.140625h, 0.15625h, 0.171875h, 0.1875h, 0.203125h, 0.21875h, 0.234375h,
    0.25h, 0.28125h, 0.3125h, 0.34375h, 0.375h, 0.40625h, 0.4375h, 0.46875h,
    0.5h, 0.5625h, 0.625h, 0.6875h, 0.75h, 0.8125h, 0.875h, 0.9375h,
    1.0h, 1.125h, 1.25h, 1.375h, 1.5h, 1.625h, 1.75h, 1.875h,
    2.0h, 2.25h, 2.5h, 2.75h, 3.0h, 3.25h, 3.5h, 3.75h,
    4.0h, 4.5h, 5.0h, 5.5h, 6.0h, 6.5h, 7.0h, 7.5h,
    8.0h, 9.0h, 10.0h, 11.0h, 12.0h, 13.0h, 14.0h, 15.0h,
    16.0h, 18.0h, 20.0h, 22.0h, 24.0h, 26.0h, 28.0h, 30.0h,
    32.0h, 36.0h, 40.0h, 44.0h, 48.0h, 52.0h, 56.0h, 60.0h,
    64.0h, 72.0h, 80.0h, 88.0h, 96.0h, 104.0h, 112.0h, 120.0h,
    128.0h, 144.0h, 160.0h, 176.0h, 192.0h, 208.0h, 224.0h, 240.0h,
    256.0h, 288.0h, 320.0h, 352.0h, 384.0h, 416.0h, 448.0h, 0.0h,
    -0.0h, -0.001953125h, -0.00390625h, -0.005859375h, -0.0078125h, -0.009765625h, -0.01171875h, -0.013671875h,
    -0.015625h, -0.017578125h, -0.01953125h, -0.021484375h, -0.0234375h, -0.025390625h, -0.02734375h, -0.029296875h,
    -0.03125h, -0.03515625h, -0.0390625h, -0.04296875h, -0.046875h, -0.05078125h, -0.0546875h, -0.05859375h,
    -0.0625h, -0.0703125h, -0.078125h, -0.0859375h, -0.09375h, -0.1015625h, -0.109375h, -0.1171875h,
    -0.125h, -0.140625h, -0.15625h, -0.171875h, -0.1875h, -0.203125h, -0.21875h, -0.234375h,
    -0.25h, -0.28125h, -0.3125h, -0.34375h, -0.375h, -0.40625h, -0.4375h, -0.46875h,
    -0.5h, -0.5625h, -0.625h, -0.6875h, -0.75h, -0.8125h, -0.875h, -0.9375h,
    -1.0h, -1.125h, -1.25h, -1.375h, -1.5h, -1.625h, -1.75h, -1.875h,
    -2.0h, -2.25h, -2.5h, -2.75h, -3.0h, -3.25h, -3.5h, -3.75h,
    -4.0h, -4.5h, -5.0h, -5.5h, -6.0h, -6.5h, -7.0h, -7.5h,
    -8.0h, -9.0h, -10.0h, -11.0h, -12.0h, -13.0h, -14.0h, -15.0h,
    -16.0h, -18.0h, -20.0h, -22.0h, -24.0h, -26.0h, -28.0h, -30.0h,
    -32.0h, -36.0h, -40.0h, -44.0h, -48.0h, -52.0h, -56.0h, -60.0h,
    -64.0h, -72.0h, -80.0h, -88.0h, -96.0h, -104.0h, -112.0h, -120.0h,
    -128.0h, -144.0h, -160.0h, -176.0h, -192.0h, -208.0h, -224.0h, -240.0h,
    -256.0h, -288.0h, -320.0h, -352.0h, -384.0h, -416.0h, -448.0h, 0.0h
};

// 1 KiB constant-cache 2-nibble FP4 E2M1 pair -> half2 LUT (100% bit-exact!).
constant half2 INK2_E2M1_PAIR_LUT[256] = {
    half2(0.0h, 0.0h), half2(0.5h, 0.0h), half2(1.0h, 0.0h), half2(1.5h, 0.0h), half2(2.0h, 0.0h), half2(3.0h, 0.0h), half2(4.0h, 0.0h), half2(6.0h, 0.0h),
    half2(-0.0h, 0.0h), half2(-0.5h, 0.0h), half2(-1.0h, 0.0h), half2(-1.5h, 0.0h), half2(-2.0h, 0.0h), half2(-3.0h, 0.0h), half2(-4.0h, 0.0h), half2(-6.0h, 0.0h),
    half2(0.0h, 0.5h), half2(0.5h, 0.5h), half2(1.0h, 0.5h), half2(1.5h, 0.5h), half2(2.0h, 0.5h), half2(3.0h, 0.5h), half2(4.0h, 0.5h), half2(6.0h, 0.5h),
    half2(-0.0h, 0.5h), half2(-0.5h, 0.5h), half2(-1.0h, 0.5h), half2(-1.5h, 0.5h), half2(-2.0h, 0.5h), half2(-3.0h, 0.5h), half2(-4.0h, 0.5h), half2(-6.0h, 0.5h),
    half2(0.0h, 1.0h), half2(0.5h, 1.0h), half2(1.0h, 1.0h), half2(1.5h, 1.0h), half2(2.0h, 1.0h), half2(3.0h, 1.0h), half2(4.0h, 1.0h), half2(6.0h, 1.0h),
    half2(-0.0h, 1.0h), half2(-0.5h, 1.0h), half2(-1.0h, 1.0h), half2(-1.5h, 1.0h), half2(-2.0h, 1.0h), half2(-3.0h, 1.0h), half2(-4.0h, 1.0h), half2(-6.0h, 1.0h),
    half2(0.0h, 1.5h), half2(0.5h, 1.5h), half2(1.0h, 1.5h), half2(1.5h, 1.5h), half2(2.0h, 1.5h), half2(3.0h, 1.5h), half2(4.0h, 1.5h), half2(6.0h, 1.5h),
    half2(-0.0h, 1.5h), half2(-0.5h, 1.5h), half2(-1.0h, 1.5h), half2(-1.5h, 1.5h), half2(-2.0h, 1.5h), half2(-3.0h, 1.5h), half2(-4.0h, 1.5h), half2(-6.0h, 1.5h),
    half2(0.0h, 2.0h), half2(0.5h, 2.0h), half2(1.0h, 2.0h), half2(1.5h, 2.0h), half2(2.0h, 2.0h), half2(3.0h, 2.0h), half2(4.0h, 2.0h), half2(6.0h, 2.0h),
    half2(-0.0h, 2.0h), half2(-0.5h, 2.0h), half2(-1.0h, 2.0h), half2(-1.5h, 2.0h), half2(-2.0h, 2.0h), half2(-3.0h, 2.0h), half2(-4.0h, 2.0h), half2(-6.0h, 2.0h),
    half2(0.0h, 3.0h), half2(0.5h, 3.0h), half2(1.0h, 3.0h), half2(1.5h, 3.0h), half2(2.0h, 3.0h), half2(3.0h, 3.0h), half2(4.0h, 3.0h), half2(6.0h, 3.0h),
    half2(-0.0h, 3.0h), half2(-0.5h, 3.0h), half2(-1.0h, 3.0h), half2(-1.5h, 3.0h), half2(-2.0h, 3.0h), half2(-3.0h, 3.0h), half2(-4.0h, 3.0h), half2(-6.0h, 3.0h),
    half2(0.0h, 4.0h), half2(0.5h, 4.0h), half2(1.0h, 4.0h), half2(1.5h, 4.0h), half2(2.0h, 4.0h), half2(3.0h, 4.0h), half2(4.0h, 4.0h), half2(6.0h, 4.0h),
    half2(-0.0h, 4.0h), half2(-0.5h, 4.0h), half2(-1.0h, 4.0h), half2(-1.5h, 4.0h), half2(-2.0h, 4.0h), half2(-3.0h, 4.0h), half2(-4.0h, 4.0h), half2(-6.0h, 4.0h),
    half2(0.0h, 6.0h), half2(0.5h, 6.0h), half2(1.0h, 6.0h), half2(1.5h, 6.0h), half2(2.0h, 6.0h), half2(3.0h, 6.0h), half2(4.0h, 6.0h), half2(6.0h, 6.0h),
    half2(-0.0h, 6.0h), half2(-0.5h, 6.0h), half2(-1.0h, 6.0h), half2(-1.5h, 6.0h), half2(-2.0h, 6.0h), half2(-3.0h, 6.0h), half2(-4.0h, 6.0h), half2(-6.0h, 6.0h),
    half2(0.0h, -0.0h), half2(0.5h, -0.0h), half2(1.0h, -0.0h), half2(1.5h, -0.0h), half2(2.0h, -0.0h), half2(3.0h, -0.0h), half2(4.0h, -0.0h), half2(6.0h, -0.0h),
    half2(-0.0h, -0.0h), half2(-0.5h, -0.0h), half2(-1.0h, -0.0h), half2(-1.5h, -0.0h), half2(-2.0h, -0.0h), half2(-3.0h, -0.0h), half2(-4.0h, -0.0h), half2(-6.0h, -0.0h),
    half2(0.0h, -0.5h), half2(0.5h, -0.5h), half2(1.0h, -0.5h), half2(1.5h, -0.5h), half2(2.0h, -0.5h), half2(3.0h, -0.5h), half2(4.0h, -0.5h), half2(6.0h, -0.5h),
    half2(-0.0h, -0.5h), half2(-0.5h, -0.5h), half2(-1.0h, -0.5h), half2(-1.5h, -0.5h), half2(-2.0h, -0.5h), half2(-3.0h, -0.5h), half2(-4.0h, -0.5h), half2(-6.0h, -0.5h),
    half2(0.0h, -1.0h), half2(0.5h, -1.0h), half2(1.0h, -1.0h), half2(1.5h, -1.0h), half2(2.0h, -1.0h), half2(3.0h, -1.0h), half2(4.0h, -1.0h), half2(6.0h, -1.0h),
    half2(-0.0h, -1.0h), half2(-0.5h, -1.0h), half2(-1.0h, -1.0h), half2(-1.5h, -1.0h), half2(-2.0h, -1.0h), half2(-3.0h, -1.0h), half2(-4.0h, -1.0h), half2(-6.0h, -1.0h),
    half2(0.0h, -1.5h), half2(0.5h, -1.5h), half2(1.0h, -1.5h), half2(1.5h, -1.5h), half2(2.0h, -1.5h), half2(3.0h, -1.5h), half2(4.0h, -1.5h), half2(6.0h, -1.5h),
    half2(-0.0h, -1.5h), half2(-0.5h, -1.5h), half2(-1.0h, -1.5h), half2(-1.5h, -1.5h), half2(-2.0h, -1.5h), half2(-3.0h, -1.5h), half2(-4.0h, -1.5h), half2(-6.0h, -1.5h),
    half2(0.0h, -2.0h), half2(0.5h, -2.0h), half2(1.0h, -2.0h), half2(1.5h, -2.0h), half2(2.0h, -2.0h), half2(3.0h, -2.0h), half2(4.0h, -2.0h), half2(6.0h, -2.0h),
    half2(-0.0h, -2.0h), half2(-0.5h, -2.0h), half2(-1.0h, -2.0h), half2(-1.5h, -2.0h), half2(-2.0h, -2.0h), half2(-3.0h, -2.0h), half2(-4.0h, -2.0h), half2(-6.0h, -2.0h),
    half2(0.0h, -3.0h), half2(0.5h, -3.0h), half2(1.0h, -3.0h), half2(1.5h, -3.0h), half2(2.0h, -3.0h), half2(3.0h, -3.0h), half2(4.0h, -3.0h), half2(6.0h, -3.0h),
    half2(-0.0h, -3.0h), half2(-0.5h, -3.0h), half2(-1.0h, -3.0h), half2(-1.5h, -3.0h), half2(-2.0h, -3.0h), half2(-3.0h, -3.0h), half2(-4.0h, -3.0h), half2(-6.0h, -3.0h),
    half2(0.0h, -4.0h), half2(0.5h, -4.0h), half2(1.0h, -4.0h), half2(1.5h, -4.0h), half2(2.0h, -4.0h), half2(3.0h, -4.0h), half2(4.0h, -4.0h), half2(6.0h, -4.0h),
    half2(-0.0h, -4.0h), half2(-0.5h, -4.0h), half2(-1.0h, -4.0h), half2(-1.5h, -4.0h), half2(-2.0h, -4.0h), half2(-3.0h, -4.0h), half2(-4.0h, -4.0h), half2(-6.0h, -4.0h),
    half2(0.0h, -6.0h), half2(0.5h, -6.0h), half2(1.0h, -6.0h), half2(1.5h, -6.0h), half2(2.0h, -6.0h), half2(3.0h, -6.0h), half2(4.0h, -6.0h), half2(6.0h, -6.0h),
    half2(-0.0h, -6.0h), half2(-0.5h, -6.0h), half2(-1.0h, -6.0h), half2(-1.5h, -6.0h), half2(-2.0h, -6.0h), half2(-3.0h, -6.0h), half2(-4.0h, -6.0h), half2(-6.0h, -6.0h)
};

GRAIN_INLINE float4 ink2_lut_fp4_x4_f32(ushort packed4) {
    const half2 p0 = INK2_E2M1_PAIR_LUT[packed4 & 0xFFu];
    const half2 p1 = INK2_E2M1_PAIR_LUT[(packed4 >> 8u) & 0xFFu];
    return float4(float(p0.x), float(p0.y), float(p1.x), float(p1.y));
}

GRAIN_INLINE bfloat4 ink2_lut_fp4_x4_bf(ushort packed4, half sc) {
    const half2 p0 = INK2_E2M1_PAIR_LUT[packed4 & 0xFFu] * sc;
    const half2 p1 = INK2_E2M1_PAIR_LUT[(packed4 >> 8u) & 0xFFu] * sc;
    return bfloat4(bfloat(p0.x), bfloat(p0.y), bfloat(p1.x), bfloat(p1.y));
}

GRAIN_INLINE float ink2_dot16_fp4_raw(device const bfloat4* x4, uint2 rw) {
    float4 d = float4(x4[0]) * grain_fp4_4_scaled_f32(rw.x);
    d = fma(float4(x4[1]), grain_fp4_4_scaled_f32(rw.x >> 16u), d);
    d = fma(float4(x4[2]), grain_fp4_4_scaled_f32(rw.y), d);
    d = fma(float4(x4[3]), grain_fp4_4_scaled_f32(rw.y >> 16u), d);
    return (d.x + d.y) + (d.z + d.w);
}

GRAIN_INLINE float ink2_dot16_fp8_raw(device const bfloat4* x4, uint4 ww) {
    float4 d = float4(x4[0]) * ink2_fp8_4_scaled_f32(ww.x);
    d = fma(float4(x4[1]), ink2_fp8_4_scaled_f32(ww.y), d);
    d = fma(float4(x4[2]), ink2_fp8_4_scaled_f32(ww.z), d);
    d = fma(float4(x4[3]), ink2_fp8_4_scaled_f32(ww.w), d);
    return (d.x + d.y) + (d.z + d.w);
}

// Lossless NVFP4 (block-16 E2M1 + E4M3 + per-expert outer scale) SiTU MoE w13.
// 1 row per simdgroup (sid 0/1 = gate/up of pair 0, sid 2/3 = gate/up of pair 1) -> half live regs,
// simd_broadcast_first uniform pointers, uint4 + ushort scale loads, factored scale -> ~261 GB/s!
// Dispatch: grid = (div_ceil(I, 2), M * top_k, 1), tg = (128, 1, 1)
[[kernel]] void ink2_situ_moe_w13_nvfp4(
    device const bfloat* A           [[buffer(0)]], // [M, H]
    device const uchar* W_packed     [[buffer(1)]], // [E, 2*I, k_padded/2]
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
    const uint pair_idx = tgid.x * 2u + (simd_id >> 1u);
    const uint is_up = simd_id & 1u;
    const uint r = tgid.y;
    const bool valid = (pair_idx < p.I) && (r < p.M * p.top_k);
    threadgroup float tg_gu[4];
    float val = 0.0f;
    int eid = -1;
    if (valid) {
        eid = simd_broadcast_first(expert_ids[r]);
        if (eid >= 0 && uint(eid) < p.E) {
            const uint m = r / p.top_k;
            const uint nblk16 = p.H >> 4u;
            const ulong row_bytes = ulong(p.k_padded >> 1u);
            const ulong s_stride = ulong(p.scale_stride);
            const ulong row = ulong(uint(eid)) * ulong(2u * p.I) + ulong(2u * pair_idx + is_up);
            const device uint2* wp = reinterpret_cast<device const uint2*>(W_packed + row * row_bytes);
            const device uchar* ws = W_scales + row * s_stride;
            const device bfloat4* a4 = reinterpret_cast<device const bfloat4*>(A + grain_offset_2d(m, p.H, 0u));
            float acc = 0.0f;
            for (uint blk = lane; blk < nblk16; blk += 32u) {
                const uint2 rw = wp[blk];
                const float sw = grain_fp8_e4m3_nonneg_to_float_x16384(ws[blk]);
                acc = fma(ink2_dot16_fp4_raw(a4 + (blk << 2u), rw), sw, acc);
            }
            val = simd_sum(acc) * W_outer[uint(eid)];
        }
    }
    if (lane == 0u) {
        tg_gu[simd_id] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (valid && lane == 0u && is_up == 0u) {
        if (eid < 0 || uint(eid) >= p.E) {
            act_out[grain_offset_2d(r, p.I, pair_idx)] = bfloat(0.0f);
        } else {
            const float g = tg_gu[simd_id];
            const float u = tg_gu[simd_id + 1u];
            const float sig_g = 1.0f / (1.0f + exp(-g));
            const float g_cap = p.gate_softcap * ink2_clamp_tanh(g / p.gate_softcap);
            const float u_cap = p.up_softcap * ink2_clamp_tanh(u / p.up_softcap);
            act_out[grain_offset_2d(r, p.I, pair_idx)] = bfloat(((g_cap * sig_g) * u_cap) * expert_w[r]);
        }
    }
}

// Lossless NVFP4 SiTU MoE w2 + top_k reduction -> [M, H].
// Uses 16-weight blocks (72 iters / 32 lanes -> zero idle-lane cliff), simd_broadcast_first,
// factored E4M3 scale, float4 FMA, and ONE single simd_sum at the end (~287 GB/s on M5 Pro!).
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
    const uint nblk16 = p.I >> 4u;
    const ulong row_bytes = ulong(p.k_padded >> 1u);
    const ulong s_stride = ulong(p.scale_stride);
    float total = 0.0f;
    for (uint slot = 0u; slot < p.top_k; ++slot) {
        const uint r = m * p.top_k + slot;
        const int eid = simd_broadcast_first(expert_ids[r]);
        if (eid < 0 || uint(eid) >= p.E) continue;
        const ulong w_row = ulong(uint(eid)) * ulong(p.H) + ulong(h);
        const device uint2* wp = reinterpret_cast<device const uint2*>(W_packed + w_row * row_bytes);
        const device uchar* ws = W_scales + w_row * s_stride;
        const device bfloat4* x0 = reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r, p.I, 0u));
        float acc = 0.0f;
        for (uint blk = lane; blk < nblk16; blk += 32u) {
            const uint2 rw = wp[blk];
            const float sw = grain_fp8_e4m3_nonneg_to_float_x16384(ws[blk]);
            acc = fma(ink2_dot16_fp4_raw(x0 + (blk << 2u), rw), sw, acc);
        }
        total += simd_sum(acc) * W_outer[uint(eid)];
    }
    if (lane == 0u) {
        out[grain_offset_2d(m, p.H, h)] = bfloat(total);
    }
}

// Native MXFP8 (FP8 E4M3 + block-32 UE8M0) SiTU w13 (1 row per simdgroup -> ~289 GB/s!).
// Dispatch: grid = (div_ceil(I, 2), M * top_k, 1), tg = (128, 1, 1)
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
    const uint pair_idx = tgid.x * 2u + (simd_id >> 1u);
    const uint is_up = simd_id & 1u;
    const uint r = tgid.y;
    const bool valid = (pair_idx < p.I) && (r < p.M * p.top_k);
    threadgroup float tg_gu[4];
    float val = 0.0f;
    int eid = -1;
    if (valid) {
        eid = simd_broadcast_first(expert_ids[r]);
        if (eid >= 0 && uint(eid) < p.E) {
            const uint m = r / p.top_k;
            const uint nblk16 = p.H >> 4u;
            const ulong row_bytes = ulong(p.k_padded);
            const ulong s_stride = ulong(p.scale_stride);
            const ulong row = ulong(uint(eid)) * ulong(2u * p.I) + ulong(2u * pair_idx + is_up);
            const device uint4* wp = reinterpret_cast<device const uint4*>(W13_fp8 + row * row_bytes);
            const device uchar* ws = W13_ue8m0 + row * s_stride;
            const device bfloat4* a4 = reinterpret_cast<device const bfloat4*>(x + grain_offset_2d(m, p.H, 0u));
            float acc = 0.0f;
            for (uint blk = lane; blk < nblk16; blk += 32u) {
                const uint4 ww = wp[blk];
                const float sc = ink2_ue8m0_fast(ws[blk >> 1u]) * 256.0f;
                acc = fma(ink2_dot16_fp8_raw(a4 + (blk << 2u), ww), sc, acc);
            }
            val = simd_sum(acc);
        }
    }
    if (lane == 0u) {
        tg_gu[simd_id] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (valid && lane == 0u && is_up == 0u) {
        if (eid < 0 || uint(eid) >= p.E) {
            act_out[grain_offset_2d(r, p.I, pair_idx)] = bfloat(0.0f);
        } else {
            const float g = tg_gu[simd_id];
            const float u = tg_gu[simd_id + 1u];
            const float sig_g = 1.0f / (1.0f + exp(-g));
            const float g_cap = p.gate_softcap * ink2_clamp_tanh(g / p.gate_softcap);
            const float u_cap = p.up_softcap * ink2_clamp_tanh(u / p.up_softcap);
            act_out[grain_offset_2d(r, p.I, pair_idx)] = bfloat(((g_cap * sig_g) * u_cap) * expert_w[r]);
        }
    }
}

// Native MXFP8 SiTU w2: 16-weight half-blocks (72 iters/32 lanes) + simd_broadcast_first + ONE simd_sum!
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
    const uint nblk16 = p.I >> 4u;
    const ulong row_bytes = ulong(p.k_padded);
    const ulong s_stride = ulong(p.scale_stride);
    float total = 0.0f;
    for (uint slot = 0u; slot < p.top_k; ++slot) {
        const uint r = m * p.top_k + slot;
        const int eid = simd_broadcast_first(expert_ids[r]);
        if (eid < 0 || uint(eid) >= p.E) continue;
        const ulong w_row = ulong(uint(eid)) * ulong(p.H) + ulong(h);
        const device uint4* wp = reinterpret_cast<device const uint4*>(W2_fp8 + w_row * row_bytes);
        const device uchar* ws = W2_ue8m0 + w_row * s_stride;
        const device bfloat4* x0 = reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(r, p.I, 0u));
        float acc = 0.0f;
        for (uint blk = lane; blk < nblk16; blk += 32u) {
            const uint4 ww = wp[blk];
            const float sw = ink2_ue8m0_fast(ws[blk >> 1u]) * 256.0f;
            acc = fma(ink2_dot16_fp8_raw(x0 + (blk << 2u), ww), sw, acc);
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

// M3.5b Turbo Hybrid Grouped NVFP4 SiTU MoE w13:
//   - cnt <= 2 (or H % 64 != 0): low-register 0-barrier 2-nibble pair-LUT scalar dot (256-273 GB/s!).
//   - cnt >= 3 && H % 64 == 0: 4-way split-K hardware simdgroup_bfloat8x8 MMA (K_tile=64, 8.0 KiB TG mem ->
//     4 TGs/core, direct-A fast-path for contiguous 8-token groups, ZERO barriers in K-loop!).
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
    if (u >= simd_broadcast_first(grp_num[0])) return;
    const uint i_tg = tgid.x * 4u;
    if (i_tg >= p.I) return;

    const uint eid = uint(simd_broadcast_first(grp_eids[u]));
    const uint cnt = min(simd_broadcast_first(grp_cnts[u]), 8u);
    if (cnt == 0u || eid >= p.E) return;

    const uint pb = u * 8u;
    const ulong row_bytes = ulong(p.k_padded >> 1u);
    const ulong s_stride = ulong(p.scale_stride);
    const float osc = W_outer[eid];

    // Fast 0-barrier pair-LUT scalar path for cnt <= 2 (or non-64-aligned synthetic H)
    if (cnt <= 2u || (p.H & 63u) != 0u) {
        const uint i = i_tg + simd_id;
        if (i >= p.I) return;
        const uint nblk16 = p.H >> 4u;
        const ulong base_row = ulong(eid) * ulong(2u * p.I) + ulong(2u * i);
        const device uint2* w_g = reinterpret_cast<device const uint2*>(W_packed + base_row * row_bytes);
        const device uint2* w_u = reinterpret_cast<device const uint2*>(W_packed + (base_row + 1ull) * row_bytes);
        const device uchar* s_g = W_scales + base_row * s_stride;
        const device uchar* s_u = W_scales + (base_row + 1ull) * s_stride;

        if (cnt == 1u) {
            const uint r0 = simd_broadcast_first(grp_pairs[pb]);
            const device uint4* x0 = reinterpret_cast<device const uint4*>(A + grain_offset_2d(r0 / p.top_k, p.H, 0u));
            float g0 = 0.0f, u0 = 0.0f;
            for (uint blk = lane; blk < nblk16; blk += 32u) {
                const uint k8 = blk << 1u;
                const uint2 rg = w_g[blk], ru = w_u[blk];
                const float sg = float(INK2_E4M3_LUT[s_g[blk]]);
                const float su = float(INK2_E4M3_LUT[s_u[blk]]);
                const uint4 a0 = x0[k8], a1 = x0[k8 + 1u];
                const float4 xv0 = float4(as_type<bfloat4>(a0.xy)), xv1 = float4(as_type<bfloat4>(a0.zw));
                const float4 xv2 = float4(as_type<bfloat4>(a1.xy)), xv3 = float4(as_type<bfloat4>(a1.zw));
                g0 = fma(dot(xv0, ink2_lut_fp4_x4_f32(ushort(rg.x))) + dot(xv1, ink2_lut_fp4_x4_f32(ushort(rg.x >> 16u)))
                       + dot(xv2, ink2_lut_fp4_x4_f32(ushort(rg.y))) + dot(xv3, ink2_lut_fp4_x4_f32(ushort(rg.y >> 16u))), sg, g0);
                u0 = fma(dot(xv0, ink2_lut_fp4_x4_f32(ushort(ru.x))) + dot(xv1, ink2_lut_fp4_x4_f32(ushort(ru.x >> 16u)))
                       + dot(xv2, ink2_lut_fp4_x4_f32(ushort(ru.y))) + dot(xv3, ink2_lut_fp4_x4_f32(ushort(ru.y >> 16u))), su, u0);
            }
            const float fg0 = simd_sum(g0) * osc, fu0 = simd_sum(u0) * osc;
            if (lane == 0u) {
                ink2_store_situ_slot(act_out, expert_w, r0, i, p.I, fg0, fu0, p.gate_softcap, p.up_softcap);
            }
        } else if (cnt == 2u) {
            const uint r0 = simd_broadcast_first(grp_pairs[pb]);
            const uint r1 = simd_broadcast_first(grp_pairs[pb + 1u]);
            const device uint4* x0 = reinterpret_cast<device const uint4*>(A + grain_offset_2d(r0 / p.top_k, p.H, 0u));
            const device uint4* x1 = reinterpret_cast<device const uint4*>(A + grain_offset_2d(r1 / p.top_k, p.H, 0u));
            float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
            for (uint blk = lane; blk < nblk16; blk += 32u) {
                const uint k8 = blk << 1u;
                const uint2 rg = w_g[blk], ru = w_u[blk];
                const float sg = float(INK2_E4M3_LUT[s_g[blk]]);
                const float su = float(INK2_E4M3_LUT[s_u[blk]]);
                const uint4 a00 = x0[k8], a01 = x0[k8 + 1u];
                const uint4 a10 = x1[k8], a11 = x1[k8 + 1u];
                const float4 wg0 = ink2_lut_fp4_x4_f32(ushort(rg.x)), wg1 = ink2_lut_fp4_x4_f32(ushort(rg.x >> 16u));
                const float4 wg2 = ink2_lut_fp4_x4_f32(ushort(rg.y)), wg3 = ink2_lut_fp4_x4_f32(ushort(rg.y >> 16u));
                const float4 wu0 = ink2_lut_fp4_x4_f32(ushort(ru.x)), wu1 = ink2_lut_fp4_x4_f32(ushort(ru.x >> 16u));
                const float4 wu2 = ink2_lut_fp4_x4_f32(ushort(ru.y)), wu3 = ink2_lut_fp4_x4_f32(ushort(ru.y >> 16u));
                { const float4 v0 = float4(as_type<bfloat4>(a00.xy)), v1 = float4(as_type<bfloat4>(a00.zw));
                  const float4 v2 = float4(as_type<bfloat4>(a01.xy)), v3 = float4(as_type<bfloat4>(a01.zw));
                  g0 = fma(dot(v0, wg0) + dot(v1, wg1) + dot(v2, wg2) + dot(v3, wg3), sg, g0);
                  u0 = fma(dot(v0, wu0) + dot(v1, wu1) + dot(v2, wu2) + dot(v3, wu3), su, u0); }
                { const float4 v0 = float4(as_type<bfloat4>(a10.xy)), v1 = float4(as_type<bfloat4>(a10.zw));
                  const float4 v2 = float4(as_type<bfloat4>(a11.xy)), v3 = float4(as_type<bfloat4>(a11.zw));
                  g1 = fma(dot(v0, wg0) + dot(v1, wg1) + dot(v2, wg2) + dot(v3, wg3), sg, g1);
                  u1 = fma(dot(v0, wu0) + dot(v1, wu1) + dot(v2, wu2) + dot(v3, wu3), su, u1); }
            }
            const float fg0 = simd_sum(g0) * osc, fu0 = simd_sum(u0) * osc;
            const float fg1 = simd_sum(g1) * osc, fu1 = simd_sum(u1) * osc;
            if (lane == 0u) {
                ink2_store_situ_slot(act_out, expert_w, r0, i, p.I, fg0, fu0, p.gate_softcap, p.up_softcap);
                ink2_store_situ_slot(act_out, expert_w, r1, i, p.I, fg1, fu1, p.gate_softcap, p.up_softcap);
            }
        } else {
            // Tiny synthetic fallback (H % 64 != 0 && cnt >= 3)
            for (uint c = 0u; c < cnt; ++c) {
                const uint rc = simd_broadcast_first(grp_pairs[pb + c]);
                const device bfloat4* xc = reinterpret_cast<device const bfloat4*>(A + grain_offset_2d(rc / p.top_k, p.H, 0u));
                float gc = 0.0f, uc = 0.0f;
                for (uint blk = lane; blk < nblk16; blk += 32u) {
                    const uint2 rg = w_g[blk], ru = w_u[blk];
                    const float sg = float(INK2_E4M3_LUT[s_g[blk]]);
                    const float su = float(INK2_E4M3_LUT[s_u[blk]]);
                    gc = fma(dot(float4(xc[(blk << 2u) + 0u]), ink2_lut_fp4_x4_f32(ushort(rg.x)))
                           + dot(float4(xc[(blk << 2u) + 1u]), ink2_lut_fp4_x4_f32(ushort(rg.x >> 16u)))
                           + dot(float4(xc[(blk << 2u) + 2u]), ink2_lut_fp4_x4_f32(ushort(rg.y)))
                           + dot(float4(xc[(blk << 2u) + 3u]), ink2_lut_fp4_x4_f32(ushort(rg.y >> 16u))), sg, gc);
                    uc = fma(dot(float4(xc[(blk << 2u) + 0u]), ink2_lut_fp4_x4_f32(ushort(ru.x)))
                           + dot(float4(xc[(blk << 2u) + 1u]), ink2_lut_fp4_x4_f32(ushort(ru.x >> 16u)))
                           + dot(float4(xc[(blk << 2u) + 2u]), ink2_lut_fp4_x4_f32(ushort(ru.y)))
                           + dot(float4(xc[(blk << 2u) + 3u]), ink2_lut_fp4_x4_f32(ushort(ru.y >> 16u))), su, uc);
                }
                const float fgc = simd_sum(gc) * osc, fuc = simd_sum(uc) * osc;
                if (lane == 0u) {
                    ink2_store_situ_slot(act_out, expert_w, rc, i, p.I, fgc, fuc, p.gate_softcap, p.up_softcap);
                }
            }
        }
        return;
    }

    // 4-way split-K hardware simdgroup_bfloat8x8 MMA (cnt >= 3, H % 64 == 0):
    // 8.0 KiB total TG mem (4 TGs/core), ZERO threadgroup_barriers in K-loop!
    threadgroup bfloat tg_Ab[4][8 * 64];
    threadgroup bfloat tg_Wb[4][8 * 64];
    const uint w_r = lane >> 2u;         // 0..7 (tokens 0..7 for A; interleaved gate/up rows for W)
    const uint blk_in_t = lane & 3u;     // 0..3 (1 exact NVFP4 block of 16 weights = uint2!)
    const bool a_valid = (w_r < cnt);
    const uint r_mine = a_valid ? grp_pairs[pb + w_r] : 0u;
    const uint m_mine = a_valid ? (r_mine / p.top_k) : 0u;
    const ulong a_row = a_valid ? grain_offset_2d(m_mine, p.H, 0u) : 0ull;
    const uint m0_grp = simd_broadcast_first(m_mine);
    const bool direct_a = (cnt == 8u) && simd_all(m_mine == (m0_grp + w_r));
    const bool w_valid = ((i_tg + (w_r >> 1u)) < p.I);
    const ulong erow = w_valid ? (ulong(eid) * ulong(2u * p.I) + ulong(2u * i_tg + w_r)) : 0ull;
    const ulong w_base = erow * row_bytes;
    const ulong s_base = erow * s_stride;
    threadgroup uint4* a_dst = reinterpret_cast<threadgroup uint4*>(&tg_Ab[simd_id][w_r * 64u + blk_in_t * 16u]);
    threadgroup bfloat4* w_dst4 = reinterpret_cast<threadgroup bfloat4*>(&tg_Wb[simd_id][w_r * 64u + blk_in_t * 16u]);

    const uint num_k64 = p.H >> 6u;
    const uint k_per_sg = (num_k64 + 3u) >> 2u;
    const uint ks = simd_id * k_per_sg;
    const uint ke = min(ks + k_per_sg, num_k64);
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    if (direct_a) {
        const device bfloat* a_base = A + grain_offset_2d(m0_grp, p.H, 0u);
        for (uint b64 = ks; b64 < ke; ++b64) {
            const ulong k0 = ulong(b64) * 64ull;
            if (w_valid) {
                const uint blk16 = b64 * 4u + blk_in_t;
                const uint2 raw = *reinterpret_cast<device const uint2*>(W_packed + w_base + ulong(blk16) * 8ull);
                const half sc = INK2_E4M3_LUT[W_scales[s_base + ulong(blk16)]];
                w_dst4[0] = ink2_lut_fp4_x4_bf(ushort(raw.x), sc);
                w_dst4[1] = ink2_lut_fp4_x4_bf(ushort(raw.x >> 16u), sc);
                w_dst4[2] = ink2_lut_fp4_x4_bf(ushort(raw.y), sc);
                w_dst4[3] = ink2_lut_fp4_x4_bf(ushort(raw.y >> 16u), sc);
            } else {
                w_dst4[0] = bfloat4(bfloat(0.0f)); w_dst4[1] = bfloat4(bfloat(0.0f));
                w_dst4[2] = bfloat4(bfloat(0.0f)); w_dst4[3] = bfloat4(bfloat(0.0f));
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            GRAIN_UNROLL_FULL
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_bfloat8x8 ma, mb;
                simdgroup_load(ma, a_base + k0 + kk, p.H);
                simdgroup_load(mb, &tg_Wb[simd_id][kk], 64u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, ma, mb, acc);
            }
        }
    } else {
        for (uint b64 = ks; b64 < ke; ++b64) {
            const ulong k0 = ulong(b64) * 64ull;
            if (a_valid) {
                const device uint4* asrc = reinterpret_cast<device const uint4*>(A + a_row + k0 + ulong(blk_in_t * 16u));
                a_dst[0] = asrc[0];
                a_dst[1] = asrc[1];
            } else {
                a_dst[0] = uint4(0u);
                a_dst[1] = uint4(0u);
            }
            if (w_valid) {
                const uint blk16 = b64 * 4u + blk_in_t;
                const uint2 raw = *reinterpret_cast<device const uint2*>(W_packed + w_base + ulong(blk16) * 8ull);
                const half sc = INK2_E4M3_LUT[W_scales[s_base + ulong(blk16)]];
                w_dst4[0] = ink2_lut_fp4_x4_bf(ushort(raw.x), sc);
                w_dst4[1] = ink2_lut_fp4_x4_bf(ushort(raw.x >> 16u), sc);
                w_dst4[2] = ink2_lut_fp4_x4_bf(ushort(raw.y), sc);
                w_dst4[3] = ink2_lut_fp4_x4_bf(ushort(raw.y >> 16u), sc);
            } else {
                w_dst4[0] = bfloat4(bfloat(0.0f)); w_dst4[1] = bfloat4(bfloat(0.0f));
                w_dst4[2] = bfloat4(bfloat(0.0f)); w_dst4[3] = bfloat4(bfloat(0.0f));
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            GRAIN_UNROLL_FULL
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_bfloat8x8 ma, mb;
                simdgroup_load(ma, &tg_Ab[simd_id][kk], 64u);
                simdgroup_load(mb, &tg_Wb[simd_id][kk], 64u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, ma, mb, acc);
            }
        }
    }

    threadgroup float* tg_C = reinterpret_cast<threadgroup float*>(&tg_Wb[simd_id][0]);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(acc, tg_C, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        const uint tok = lane >> 2u;
        const uint ch = lane & 3u;
        if (tok < cnt && (i_tg + ch) < p.I) {
            const uint gi = tok * 8u + ch * 2u;
            const uint ui = gi + 1u;
            const float gv = (reinterpret_cast<threadgroup float*>(&tg_Wb[0][0])[gi]
                            + reinterpret_cast<threadgroup float*>(&tg_Wb[1][0])[gi]
                            + reinterpret_cast<threadgroup float*>(&tg_Wb[2][0])[gi]
                            + reinterpret_cast<threadgroup float*>(&tg_Wb[3][0])[gi]) * osc;
            const float uv = (reinterpret_cast<threadgroup float*>(&tg_Wb[0][0])[ui]
                            + reinterpret_cast<threadgroup float*>(&tg_Wb[1][0])[ui]
                            + reinterpret_cast<threadgroup float*>(&tg_Wb[2][0])[ui]
                            + reinterpret_cast<threadgroup float*>(&tg_Wb[3][0])[ui]) * osc;
            const uint r_slot = grp_pairs[pb + tok];
            ink2_store_situ_slot(act_out, expert_w, r_slot, i_tg + ch, p.I, gv, uv, p.gate_softcap, p.up_softcap);
        }
    }
}

// M3.5b Turbo Hybrid Grouped NVFP4 SiTU MoE w2 -> FP32 w2_partial[M * top_k, H]:
//   - cnt <= 2 (or I % 64 != 0): low-register 0-barrier 2-nibble pair-LUT scalar dot (256-273 GB/s!).
//   - cnt >= 3 && I % 64 == 0: 4-way split-K hardware simdgroup_bfloat8x8 MMA (K_tile=64, 8.0 KiB TG mem ->
//     4 TGs/core, ZERO barriers in K-loop!).
// Dispatch: grid = (div_ceil(H, 8), M * top_k, 1), tg = (128, 1, 1)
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
    if (u >= simd_broadcast_first(grp_num[0])) return;
    const uint h_tg = tgid.x * 8u;
    if (h_tg >= p.H) return;

    const uint eid = uint(simd_broadcast_first(grp_eids[u]));
    const uint cnt = min(simd_broadcast_first(grp_cnts[u]), 8u);
    if (cnt == 0u || eid >= p.E) return;

    const uint pb = u * 8u;
    const ulong row_bytes = ulong(p.k_padded >> 1u);
    const ulong s_stride = ulong(p.scale_stride);
    const float osc = W_outer[eid];

    // Fast 0-barrier pair-LUT scalar path for cnt <= 2 (or non-64-aligned synthetic I)
    if (cnt <= 2u || (p.I & 63u) != 0u) {
        const uint h0 = h_tg + simd_id * 2u;
        if (h0 >= p.H) return;
        const bool h1ok = (h0 + 1u) < p.H;
        const uint nblk16 = p.I >> 4u;
        const ulong base_row = ulong(eid) * ulong(p.H) + ulong(h0);
        const device uint2* wp0 = reinterpret_cast<device const uint2*>(W_packed + base_row * row_bytes);
        const device uint2* wp1 = reinterpret_cast<device const uint2*>(W_packed + (base_row + (h1ok ? 1ull : 0ull)) * row_bytes);
        const device uchar* ws0 = W_scales + base_row * s_stride;
        const device uchar* ws1 = W_scales + (base_row + (h1ok ? 1ull : 0ull)) * s_stride;

        if (cnt == 1u) {
            const uint r0 = simd_broadcast_first(grp_pairs[pb]);
            const device uint4* x0 = reinterpret_cast<device const uint4*>(act + grain_offset_2d(r0, p.I, 0u));
            float a00 = 0.0f, a10 = 0.0f;
            for (uint blk = lane; blk < nblk16; blk += 32u) {
                const uint k8 = blk << 1u;
                const uint2 r0w = wp0[blk], r1w = wp1[blk];
                const float s0w = float(INK2_E4M3_LUT[ws0[blk]]);
                const float s1w = float(INK2_E4M3_LUT[ws1[blk]]);
                const uint4 a0 = x0[k8], a1 = x0[k8 + 1u];
                const float4 xv0 = float4(as_type<bfloat4>(a0.xy)), xv1 = float4(as_type<bfloat4>(a0.zw));
                const float4 xv2 = float4(as_type<bfloat4>(a1.xy)), xv3 = float4(as_type<bfloat4>(a1.zw));
                a00 = fma(dot(xv0, ink2_lut_fp4_x4_f32(ushort(r0w.x))) + dot(xv1, ink2_lut_fp4_x4_f32(ushort(r0w.x >> 16u)))
                        + dot(xv2, ink2_lut_fp4_x4_f32(ushort(r0w.y))) + dot(xv3, ink2_lut_fp4_x4_f32(ushort(r0w.y >> 16u))), s0w, a00);
                a10 = fma(dot(xv0, ink2_lut_fp4_x4_f32(ushort(r1w.x))) + dot(xv1, ink2_lut_fp4_x4_f32(ushort(r1w.x >> 16u)))
                        + dot(xv2, ink2_lut_fp4_x4_f32(ushort(r1w.y))) + dot(xv3, ink2_lut_fp4_x4_f32(ushort(r1w.y >> 16u))), s1w, a10);
            }
            const float f00 = simd_sum(a00) * osc, f10 = simd_sum(a10) * osc;
            if (lane == 0u) {
                const ulong dst0 = grain_offset_2d(r0, p.H, h0);
                w2_partial[dst0] = f00;
                if (h1ok) w2_partial[dst0 + 1ull] = f10;
            }
        } else if (cnt == 2u) {
            const uint r0 = simd_broadcast_first(grp_pairs[pb]);
            const uint r1 = simd_broadcast_first(grp_pairs[pb + 1u]);
            const device uint4* x0 = reinterpret_cast<device const uint4*>(act + grain_offset_2d(r0, p.I, 0u));
            const device uint4* x1 = reinterpret_cast<device const uint4*>(act + grain_offset_2d(r1, p.I, 0u));
            float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
            for (uint blk = lane; blk < nblk16; blk += 32u) {
                const uint k8 = blk << 1u;
                const uint2 r0w = wp0[blk], r1w = wp1[blk];
                const float s0w = float(INK2_E4M3_LUT[ws0[blk]]);
                const float s1w = float(INK2_E4M3_LUT[ws1[blk]]);
                const uint4 a00u = x0[k8], a01u = x0[k8 + 1u];
                const uint4 a10u = x1[k8], a11u = x1[k8 + 1u];
                const float4 q00 = ink2_lut_fp4_x4_f32(ushort(r0w.x)), q01 = ink2_lut_fp4_x4_f32(ushort(r0w.x >> 16u));
                const float4 q02 = ink2_lut_fp4_x4_f32(ushort(r0w.y)), q03 = ink2_lut_fp4_x4_f32(ushort(r0w.y >> 16u));
                const float4 q10 = ink2_lut_fp4_x4_f32(ushort(r1w.x)), q11 = ink2_lut_fp4_x4_f32(ushort(r1w.x >> 16u));
                const float4 q12 = ink2_lut_fp4_x4_f32(ushort(r1w.y)), q13 = ink2_lut_fp4_x4_f32(ushort(r1w.y >> 16u));
                { const float4 v0 = float4(as_type<bfloat4>(a00u.xy)), v1 = float4(as_type<bfloat4>(a00u.zw));
                  const float4 v2 = float4(as_type<bfloat4>(a01u.xy)), v3 = float4(as_type<bfloat4>(a01u.zw));
                  a00 = fma(dot(v0, q00) + dot(v1, q01) + dot(v2, q02) + dot(v3, q03), s0w, a00);
                  a10 = fma(dot(v0, q10) + dot(v1, q11) + dot(v2, q12) + dot(v3, q13), s1w, a10); }
                { const float4 v0 = float4(as_type<bfloat4>(a10u.xy)), v1 = float4(as_type<bfloat4>(a10u.zw));
                  const float4 v2 = float4(as_type<bfloat4>(a11u.xy)), v3 = float4(as_type<bfloat4>(a11u.zw));
                  a01 = fma(dot(v0, q00) + dot(v1, q01) + dot(v2, q02) + dot(v3, q03), s0w, a01);
                  a11 = fma(dot(v0, q10) + dot(v1, q11) + dot(v2, q12) + dot(v3, q13), s1w, a11); }
            }
            const float f00 = simd_sum(a00) * osc, f10 = simd_sum(a10) * osc;
            const float f01 = simd_sum(a01) * osc, f11 = simd_sum(a11) * osc;
            if (lane == 0u) {
                const ulong d0 = grain_offset_2d(r0, p.H, h0);
                w2_partial[d0] = f00; if (h1ok) w2_partial[d0 + 1ull] = f10;
                const ulong d1 = grain_offset_2d(r1, p.H, h0);
                w2_partial[d1] = f01; if (h1ok) w2_partial[d1 + 1ull] = f11;
            }
        } else {
            // Tiny synthetic fallback (I % 64 != 0 && cnt >= 3)
            for (uint c = 0u; c < cnt; ++c) {
                const uint rc = simd_broadcast_first(grp_pairs[pb + c]);
                const device bfloat4* xc = reinterpret_cast<device const bfloat4*>(act + grain_offset_2d(rc, p.I, 0u));
                float a0c = 0.0f, a1c = 0.0f;
                for (uint blk = lane; blk < nblk16; blk += 32u) {
                    const uint2 r0w = wp0[blk], r1w = wp1[blk];
                    const float s0w = float(INK2_E4M3_LUT[ws0[blk]]);
                    const float s1w = float(INK2_E4M3_LUT[ws1[blk]]);
                    a0c = fma(dot(float4(xc[(blk << 2u) + 0u]), ink2_lut_fp4_x4_f32(ushort(r0w.x)))
                            + dot(float4(xc[(blk << 2u) + 1u]), ink2_lut_fp4_x4_f32(ushort(r0w.x >> 16u)))
                            + dot(float4(xc[(blk << 2u) + 2u]), ink2_lut_fp4_x4_f32(ushort(r0w.y)))
                            + dot(float4(xc[(blk << 2u) + 3u]), ink2_lut_fp4_x4_f32(ushort(r0w.y >> 16u))), s0w, a0c);
                    a1c = fma(dot(float4(xc[(blk << 2u) + 0u]), ink2_lut_fp4_x4_f32(ushort(r1w.x)))
                            + dot(float4(xc[(blk << 2u) + 1u]), ink2_lut_fp4_x4_f32(ushort(r1w.x >> 16u)))
                            + dot(float4(xc[(blk << 2u) + 2u]), ink2_lut_fp4_x4_f32(ushort(r1w.y)))
                            + dot(float4(xc[(blk << 2u) + 3u]), ink2_lut_fp4_x4_f32(ushort(r1w.y >> 16u))), s1w, a1c);
                }
                const float f0c = simd_sum(a0c) * osc, f1c = simd_sum(a1c) * osc;
                if (lane == 0u) {
                    const ulong dc = grain_offset_2d(rc, p.H, h0);
                    w2_partial[dc] = f0c; if (h1ok) w2_partial[dc + 1ull] = f1c;
                }
            }
        }
        return;
    }

    // 4-way split-K hardware simdgroup_bfloat8x8 MMA (cnt >= 3, I % 64 == 0):
    // 8.0 KiB total TG mem (4 TGs/core), ZERO threadgroup_barriers in K-loop!
    threadgroup bfloat tg_Ab[4][8 * 64];
    threadgroup bfloat tg_Wb[4][8 * 64];
    const uint w_r = lane >> 2u;         // 0..7 (tokens 0..7 for A; output rows h_tg + 0..7 for W)
    const uint blk_in_t = lane & 3u;     // 0..3 (1 exact NVFP4 block of 16 weights = uint2!)
    const bool a_valid = (w_r < cnt);
    const uint r_mine = a_valid ? grp_pairs[pb + w_r] : 0u;
    const ulong a_row = a_valid ? grain_offset_2d(r_mine, p.I, 0u) : 0ull;
    const bool w_valid = ((h_tg + w_r) < p.H);
    const ulong erow = w_valid ? (ulong(eid) * ulong(p.H) + ulong(h_tg + w_r)) : 0ull;
    const ulong w_base = erow * row_bytes;
    const ulong s_base = erow * s_stride;
    threadgroup uint4* a_dst = reinterpret_cast<threadgroup uint4*>(&tg_Ab[simd_id][w_r * 64u + blk_in_t * 16u]);
    threadgroup bfloat4* w_dst4 = reinterpret_cast<threadgroup bfloat4*>(&tg_Wb[simd_id][w_r * 64u + blk_in_t * 16u]);

    const uint num_k64 = p.I >> 6u;
    const uint k_per_sg = (num_k64 + 3u) >> 2u;
    const uint ks = simd_id * k_per_sg;
    const uint ke = min(ks + k_per_sg, num_k64);
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint b64 = ks; b64 < ke; ++b64) {
        const ulong k0 = ulong(b64) * 64ull;
        if (a_valid) {
            const device uint4* asrc = reinterpret_cast<device const uint4*>(act + a_row + k0 + ulong(blk_in_t * 16u));
            a_dst[0] = asrc[0];
            a_dst[1] = asrc[1];
        } else {
            a_dst[0] = uint4(0u);
            a_dst[1] = uint4(0u);
        }
        if (w_valid) {
            const uint blk16 = b64 * 4u + blk_in_t;
            const uint2 raw = *reinterpret_cast<device const uint2*>(W_packed + w_base + ulong(blk16) * 8ull);
            const half sc = INK2_E4M3_LUT[W_scales[s_base + ulong(blk16)]];
            w_dst4[0] = ink2_lut_fp4_x4_bf(ushort(raw.x), sc);
            w_dst4[1] = ink2_lut_fp4_x4_bf(ushort(raw.x >> 16u), sc);
            w_dst4[2] = ink2_lut_fp4_x4_bf(ushort(raw.y), sc);
            w_dst4[3] = ink2_lut_fp4_x4_bf(ushort(raw.y >> 16u), sc);
        } else {
            w_dst4[0] = bfloat4(bfloat(0.0f)); w_dst4[1] = bfloat4(bfloat(0.0f));
            w_dst4[2] = bfloat4(bfloat(0.0f)); w_dst4[3] = bfloat4(bfloat(0.0f));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        GRAIN_UNROLL_FULL
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_bfloat8x8 ma, mb;
            simdgroup_load(ma, &tg_Ab[simd_id][kk], 64u);
            simdgroup_load(mb, &tg_Wb[simd_id][kk], 64u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
    }

    threadgroup float* tg_C = reinterpret_cast<threadgroup float*>(&tg_Wb[simd_id][0]);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(acc, tg_C, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id < 2u) {
        const uint idx = simd_id * 32u + lane; // 0..63
        const uint tok = idx >> 3u;
        const uint col = idx & 7u;
        if (tok < cnt && (h_tg + col) < p.H) {
            const float fv = (reinterpret_cast<threadgroup float*>(&tg_Wb[0][0])[idx]
                            + reinterpret_cast<threadgroup float*>(&tg_Wb[1][0])[idx]
                            + reinterpret_cast<threadgroup float*>(&tg_Wb[2][0])[idx]
                            + reinterpret_cast<threadgroup float*>(&tg_Wb[3][0])[idx]) * osc;
            const uint r_slot = grp_pairs[pb + tok];
            w2_partial[grain_offset_2d(r_slot, p.H, h_tg + col)] = fv;
        }
    }
}

// Grouped MXFP8 SiTU MoE w13: 2-row-per-simdgroup (gate+up sharing x loads!) x 4-token tile!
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
    if (u >= simd_broadcast_first(grp_num[0])) return;
    const uint idx_i = tgid.x * 4u + simd_id;
    if (idx_i >= p.I) return;

    const uint eid = uint(simd_broadcast_first(grp_eids[u]));
    const uint cnt = simd_broadcast_first(grp_cnts[u]);
    const uint pb = u * 8u;
    const uint nblk16 = p.H >> 4u;
    const ulong row_bytes = ulong(p.k_padded);
    const ulong s_stride = ulong(p.scale_stride);
    const ulong base_row = ulong(eid) * ulong(2u * p.I) + ulong(2u * idx_i);
    const device uint4* w_g = reinterpret_cast<device const uint4*>(W13_fp8 + base_row * row_bytes);
    const device uint4* w_u = reinterpret_cast<device const uint4*>(W13_fp8 + (base_row + 1ull) * row_bytes);
    const device uchar* s_g = W13_ue8m0 + base_row * s_stride;
    const device uchar* s_u = W13_ue8m0 + (base_row + 1ull) * s_stride;

    for (uint c0 = 0u; c0 < cnt; c0 += 4u) {
        const uint rem = min(4u, cnt - c0);
        const uint r0 = simd_broadcast_first(grp_pairs[pb + c0]);
        const uint r1 = (rem > 1u) ? simd_broadcast_first(grp_pairs[pb + c0 + 1u]) : r0;
        const uint r2 = (rem > 2u) ? simd_broadcast_first(grp_pairs[pb + c0 + 2u]) : r0;
        const uint r3 = (rem > 3u) ? simd_broadcast_first(grp_pairs[pb + c0 + 3u]) : r0;
        const device uint4* x0 = reinterpret_cast<device const uint4*>(x + grain_offset_2d(r0 / p.top_k, p.H, 0u));
        const device uint4* x1 = reinterpret_cast<device const uint4*>(x + grain_offset_2d(r1 / p.top_k, p.H, 0u));
        const device uint4* x2 = reinterpret_cast<device const uint4*>(x + grain_offset_2d(r2 / p.top_k, p.H, 0u));
        const device uint4* x3 = reinterpret_cast<device const uint4*>(x + grain_offset_2d(r3 / p.top_k, p.H, 0u));

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

        if (rem == 1u) {
            for (uint blk = lane; blk < nblk16; blk += 32u) {
                const uint k8 = blk << 1u;
                const uint4 gw = w_g[blk], uw = w_u[blk];
                const float sg = ink2_ue8m0_fast(s_g[blk >> 1u]) * 256.0f;
                const float su = ink2_ue8m0_fast(s_u[blk >> 1u]) * 256.0f;
                const uint4 a0 = x0[k8], a1 = x0[k8 + 1u];
                const float4 xv0 = float4(as_type<bfloat4>(a0.xy)), xv1 = float4(as_type<bfloat4>(a0.zw));
                const float4 xv2 = float4(as_type<bfloat4>(a1.xy)), xv3 = float4(as_type<bfloat4>(a1.zw));
                float4 dg = fma(xv3, ink2_fp8_4_scaled_f32(gw.w), fma(xv2, ink2_fp8_4_scaled_f32(gw.z), fma(xv1, ink2_fp8_4_scaled_f32(gw.y), xv0 * ink2_fp8_4_scaled_f32(gw.x))));
                float4 du = fma(xv3, ink2_fp8_4_scaled_f32(uw.w), fma(xv2, ink2_fp8_4_scaled_f32(uw.z), fma(xv1, ink2_fp8_4_scaled_f32(uw.y), xv0 * ink2_fp8_4_scaled_f32(uw.x))));
                g0 = fma((dg.x + dg.y) + (dg.z + dg.w), sg, g0);
                u0 = fma((du.x + du.y) + (du.z + du.w), su, u0);
            }
        } else if (rem == 2u) {
            for (uint blk = lane; blk < nblk16; blk += 32u) {
                const uint k8 = blk << 1u;
                const uint4 gw = w_g[blk], uw = w_u[blk];
                const float sg = ink2_ue8m0_fast(s_g[blk >> 1u]) * 256.0f;
                const float su = ink2_ue8m0_fast(s_u[blk >> 1u]) * 256.0f;
                const uint4 a00 = x0[k8], a01 = x0[k8 + 1u];
                const uint4 a10 = x1[k8], a11 = x1[k8 + 1u];
                float4 dg0, dg1, du0, du1;
                { const float4 wg = ink2_fp8_4_scaled_f32(gw.x), wu = ink2_fp8_4_scaled_f32(uw.x);
                  const float4 v0 = float4(as_type<bfloat4>(a00.xy)), v1 = float4(as_type<bfloat4>(a10.xy));
                  dg0 = v0 * wg; du0 = v0 * wu; dg1 = v1 * wg; du1 = v1 * wu; }
                { const float4 wg = ink2_fp8_4_scaled_f32(gw.y), wu = ink2_fp8_4_scaled_f32(uw.y);
                  const float4 v0 = float4(as_type<bfloat4>(a00.zw)), v1 = float4(as_type<bfloat4>(a10.zw));
                  dg0 = fma(v0, wg, dg0); du0 = fma(v0, wu, du0); dg1 = fma(v1, wg, dg1); du1 = fma(v1, wu, du1); }
                { const float4 wg = ink2_fp8_4_scaled_f32(gw.z), wu = ink2_fp8_4_scaled_f32(uw.z);
                  const float4 v0 = float4(as_type<bfloat4>(a01.xy)), v1 = float4(as_type<bfloat4>(a11.xy));
                  dg0 = fma(v0, wg, dg0); du0 = fma(v0, wu, du0); dg1 = fma(v1, wg, dg1); du1 = fma(v1, wu, du1); }
                { const float4 wg = ink2_fp8_4_scaled_f32(gw.w), wu = ink2_fp8_4_scaled_f32(uw.w);
                  const float4 v0 = float4(as_type<bfloat4>(a01.zw)), v1 = float4(as_type<bfloat4>(a11.zw));
                  dg0 = fma(v0, wg, dg0); du0 = fma(v0, wu, du0); dg1 = fma(v1, wg, dg1); du1 = fma(v1, wu, du1); }
                g0 = fma((dg0.x + dg0.y) + (dg0.z + dg0.w), sg, g0);
                g1 = fma((dg1.x + dg1.y) + (dg1.z + dg1.w), sg, g1);
                u0 = fma((du0.x + du0.y) + (du0.z + du0.w), su, u0);
                u1 = fma((du1.x + du1.y) + (du1.z + du1.w), su, u1);
            }
        } else {
            for (uint blk = lane; blk < nblk16; blk += 32u) {
                const uint k8 = blk << 1u;
                const uint4 gw = w_g[blk], uw = w_u[blk];
                const float sg = ink2_ue8m0_fast(s_g[blk >> 1u]) * 256.0f;
                const float su = ink2_ue8m0_fast(s_u[blk >> 1u]) * 256.0f;
                float4 dg0 = float4(0.0f), dg1 = float4(0.0f), dg2 = float4(0.0f), dg3 = float4(0.0f);
                float4 du0 = float4(0.0f), du1 = float4(0.0f), du2 = float4(0.0f), du3 = float4(0.0f);
                { const float4 wg0 = ink2_fp8_4_scaled_f32(gw.x), wu0 = ink2_fp8_4_scaled_f32(uw.x);
                  const float4 wg1 = ink2_fp8_4_scaled_f32(gw.y), wu1 = ink2_fp8_4_scaled_f32(uw.y);
                  { const uint4 av = x0[k8]; const float4 lo = float4(as_type<bfloat4>(av.xy)), hi = float4(as_type<bfloat4>(av.zw)); dg0 = fma(hi, wg1, lo * wg0); du0 = fma(hi, wu1, lo * wu0); }
                  { const uint4 av = x1[k8]; const float4 lo = float4(as_type<bfloat4>(av.xy)), hi = float4(as_type<bfloat4>(av.zw)); dg1 = fma(hi, wg1, lo * wg0); du1 = fma(hi, wu1, lo * wu0); }
                  { const uint4 av = x2[k8]; const float4 lo = float4(as_type<bfloat4>(av.xy)), hi = float4(as_type<bfloat4>(av.zw)); dg2 = fma(hi, wg1, lo * wg0); du2 = fma(hi, wu1, lo * wu0); }
                  { const uint4 av = x3[k8]; const float4 lo = float4(as_type<bfloat4>(av.xy)), hi = float4(as_type<bfloat4>(av.zw)); dg3 = fma(hi, wg1, lo * wg0); du3 = fma(hi, wu1, lo * wu0); } }
                { const float4 wg0 = ink2_fp8_4_scaled_f32(gw.z), wu0 = ink2_fp8_4_scaled_f32(uw.z);
                  const float4 wg1 = ink2_fp8_4_scaled_f32(gw.w), wu1 = ink2_fp8_4_scaled_f32(uw.w);
                  { const uint4 av = x0[k8 + 1u]; const float4 lo = float4(as_type<bfloat4>(av.xy)), hi = float4(as_type<bfloat4>(av.zw)); dg0 = fma(hi, wg1, fma(lo, wg0, dg0)); du0 = fma(hi, wu1, fma(lo, wu0, du0)); }
                  { const uint4 av = x1[k8 + 1u]; const float4 lo = float4(as_type<bfloat4>(av.xy)), hi = float4(as_type<bfloat4>(av.zw)); dg1 = fma(hi, wg1, fma(lo, wg0, dg1)); du1 = fma(hi, wu1, fma(lo, wu0, du1)); }
                  { const uint4 av = x2[k8 + 1u]; const float4 lo = float4(as_type<bfloat4>(av.xy)), hi = float4(as_type<bfloat4>(av.zw)); dg2 = fma(hi, wg1, fma(lo, wg0, dg2)); du2 = fma(hi, wu1, fma(lo, wu0, du2)); }
                  { const uint4 av = x3[k8 + 1u]; const float4 lo = float4(as_type<bfloat4>(av.xy)), hi = float4(as_type<bfloat4>(av.zw)); dg3 = fma(hi, wg1, fma(lo, wg0, dg3)); du3 = fma(hi, wu1, fma(lo, wu0, du3)); } }
                g0 = fma((dg0.x + dg0.y) + (dg0.z + dg0.w), sg, g0);
                g1 = fma((dg1.x + dg1.y) + (dg1.z + dg1.w), sg, g1);
                g2 = fma((dg2.x + dg2.y) + (dg2.z + dg2.w), sg, g2);
                g3 = fma((dg3.x + dg3.y) + (dg3.z + dg3.w), sg, g3);
                u0 = fma((du0.x + du0.y) + (du0.z + du0.w), su, u0);
                u1 = fma((du1.x + du1.y) + (du1.z + du1.w), su, u1);
                u2 = fma((du2.x + du2.y) + (du2.z + du2.w), su, u2);
                u3 = fma((du3.x + du3.y) + (du3.z + du3.w), su, u3);
            }
        }
        const float fg0 = simd_sum(g0), fu0 = simd_sum(u0);
        const float fg1 = (rem > 1u) ? simd_sum(g1) : 0.0f, fu1 = (rem > 1u) ? simd_sum(u1) : 0.0f;
        const float fg2 = (rem > 2u) ? simd_sum(g2) : 0.0f, fu2 = (rem > 2u) ? simd_sum(u2) : 0.0f;
        const float fg3 = (rem > 3u) ? simd_sum(g3) : 0.0f, fu3 = (rem > 3u) ? simd_sum(u3) : 0.0f;
        if (lane == 0u) {
            ink2_store_situ_slot(act_out, expert_w, r0, idx_i, p.I, fg0, fu0, p.gate_softcap, p.up_softcap);
            if (rem > 1u) ink2_store_situ_slot(act_out, expert_w, r1, idx_i, p.I, fg1, fu1, p.gate_softcap, p.up_softcap);
            if (rem > 2u) ink2_store_situ_slot(act_out, expert_w, r2, idx_i, p.I, fg2, fu2, p.gate_softcap, p.up_softcap);
            if (rem > 3u) ink2_store_situ_slot(act_out, expert_w, r3, idx_i, p.I, fg3, fu3, p.gate_softcap, p.up_softcap);
        }
    }
}

// Grouped MXFP8 SiTU MoE w2 -> FP32 w2_partial[M * top_k, H].
// 2-row-per-simdgroup (h0, h1 sharing x loads!) x 4-token tile, 16-weight half-blocks!
// Dispatch: grid = (div_ceil(H, 8), M * top_k, 1), tg = (128, 1, 1)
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
    if (u >= simd_broadcast_first(grp_num[0])) return;
    const uint h0 = (tgid.x * 4u + simd_id) * 2u;
    if (h0 >= p.H) return;
    const bool h1ok = (h0 + 1u) < p.H;

    const uint eid = uint(simd_broadcast_first(grp_eids[u]));
    const uint cnt = simd_broadcast_first(grp_cnts[u]);
    const uint pb = u * 8u;
    const uint nblk16 = p.I >> 4u;
    const ulong row_bytes = ulong(p.k_padded);
    const ulong s_stride = ulong(p.scale_stride);
    const ulong base_row = ulong(eid) * ulong(p.H) + ulong(h0);
    const device uint4* wp0 = reinterpret_cast<device const uint4*>(W2_fp8 + base_row * row_bytes);
    const device uint4* wp1 = reinterpret_cast<device const uint4*>(W2_fp8 + (base_row + (h1ok ? 1ull : 0ull)) * row_bytes);
    const device uchar* ws0 = W2_ue8m0 + base_row * s_stride;
    const device uchar* ws1 = W2_ue8m0 + (base_row + (h1ok ? 1ull : 0ull)) * s_stride;

    for (uint c0 = 0u; c0 < cnt; c0 += 4u) {
        const uint rem = min(4u, cnt - c0);
        const uint r0 = simd_broadcast_first(grp_pairs[pb + c0]);
        const uint r1 = (rem > 1u) ? simd_broadcast_first(grp_pairs[pb + c0 + 1u]) : r0;
        const uint r2 = (rem > 2u) ? simd_broadcast_first(grp_pairs[pb + c0 + 2u]) : r0;
        const uint r3 = (rem > 3u) ? simd_broadcast_first(grp_pairs[pb + c0 + 3u]) : r0;
        const device uint4* x0 = reinterpret_cast<device const uint4*>(act + grain_offset_2d(r0, p.I, 0u));
        const device uint4* x1 = reinterpret_cast<device const uint4*>(act + grain_offset_2d(r1, p.I, 0u));
        const device uint4* x2 = reinterpret_cast<device const uint4*>(act + grain_offset_2d(r2, p.I, 0u));
        const device uint4* x3 = reinterpret_cast<device const uint4*>(act + grain_offset_2d(r3, p.I, 0u));

        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
        float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

        if (rem == 1u) {
            for (uint blk = lane; blk < nblk16; blk += 32u) {
                const uint k8 = blk << 1u;
                const uint4 w0v = wp0[blk], w1v = wp1[blk];
                const float s0w = ink2_ue8m0_fast(ws0[blk >> 1u]) * 256.0f;
                const float s1w = ink2_ue8m0_fast(ws1[blk >> 1u]) * 256.0f;
                const uint4 a0 = x0[k8], a1 = x0[k8 + 1u];
                const float4 xv0 = float4(as_type<bfloat4>(a0.xy)), xv1 = float4(as_type<bfloat4>(a0.zw));
                const float4 xv2 = float4(as_type<bfloat4>(a1.xy)), xv3 = float4(as_type<bfloat4>(a1.zw));
                float4 d0 = fma(xv3, ink2_fp8_4_scaled_f32(w0v.w), fma(xv2, ink2_fp8_4_scaled_f32(w0v.z), fma(xv1, ink2_fp8_4_scaled_f32(w0v.y), xv0 * ink2_fp8_4_scaled_f32(w0v.x))));
                float4 d1 = fma(xv3, ink2_fp8_4_scaled_f32(w1v.w), fma(xv2, ink2_fp8_4_scaled_f32(w1v.z), fma(xv1, ink2_fp8_4_scaled_f32(w1v.y), xv0 * ink2_fp8_4_scaled_f32(w1v.x))));
                a00 = fma((d0.x + d0.y) + (d0.z + d0.w), s0w, a00);
                a10 = fma((d1.x + d1.y) + (d1.z + d1.w), s1w, a10);
            }
        } else if (rem == 2u) {
            for (uint blk = lane; blk < nblk16; blk += 32u) {
                const uint k8 = blk << 1u;
                const uint4 w0v = wp0[blk], w1v = wp1[blk];
                const float s0w = ink2_ue8m0_fast(ws0[blk >> 1u]) * 256.0f;
                const float s1w = ink2_ue8m0_fast(ws1[blk >> 1u]) * 256.0f;
                const uint4 a00u = x0[k8], a01u = x0[k8 + 1u];
                const uint4 a10u = x1[k8], a11u = x1[k8 + 1u];
                float4 d00, d01, d10, d11;
                { const float4 q0 = ink2_fp8_4_scaled_f32(w0v.x), q1 = ink2_fp8_4_scaled_f32(w1v.x);
                  const float4 v0 = float4(as_type<bfloat4>(a00u.xy)), v1 = float4(as_type<bfloat4>(a10u.xy));
                  d00 = v0 * q0; d10 = v0 * q1; d01 = v1 * q0; d11 = v1 * q1; }
                { const float4 q0 = ink2_fp8_4_scaled_f32(w0v.y), q1 = ink2_fp8_4_scaled_f32(w1v.y);
                  const float4 v0 = float4(as_type<bfloat4>(a00u.zw)), v1 = float4(as_type<bfloat4>(a10u.zw));
                  d00 = fma(v0, q0, d00); d10 = fma(v0, q1, d10); d01 = fma(v1, q0, d01); d11 = fma(v1, q1, d11); }
                { const float4 q0 = ink2_fp8_4_scaled_f32(w0v.z), q1 = ink2_fp8_4_scaled_f32(w1v.z);
                  const float4 v0 = float4(as_type<bfloat4>(a01u.xy)), v1 = float4(as_type<bfloat4>(a11u.xy));
                  d00 = fma(v0, q0, d00); d10 = fma(v0, q1, d10); d01 = fma(v1, q0, d01); d11 = fma(v1, q1, d11); }
                { const float4 q0 = ink2_fp8_4_scaled_f32(w0v.w), q1 = ink2_fp8_4_scaled_f32(w1v.w);
                  const float4 v0 = float4(as_type<bfloat4>(a01u.zw)), v1 = float4(as_type<bfloat4>(a11u.zw));
                  d00 = fma(v0, q0, d00); d10 = fma(v0, q1, d10); d01 = fma(v1, q0, d01); d11 = fma(v1, q1, d11); }
                a00 = fma((d00.x + d00.y) + (d00.z + d00.w), s0w, a00);
                a01 = fma((d01.x + d01.y) + (d01.z + d01.w), s0w, a01);
                a10 = fma((d10.x + d10.y) + (d10.z + d10.w), s1w, a10);
                a11 = fma((d11.x + d11.y) + (d11.z + d11.w), s1w, a11);
            }
        } else {
            for (uint blk = lane; blk < nblk16; blk += 32u) {
                const uint k8 = blk << 1u;
                const uint4 w0v = wp0[blk], w1v = wp1[blk];
                const float s0w = ink2_ue8m0_fast(ws0[blk >> 1u]) * 256.0f;
                const float s1w = ink2_ue8m0_fast(ws1[blk >> 1u]) * 256.0f;
                float4 d00 = float4(0.0f), d01 = float4(0.0f), d02 = float4(0.0f), d03 = float4(0.0f);
                float4 d10 = float4(0.0f), d11 = float4(0.0f), d12 = float4(0.0f), d13 = float4(0.0f);
                { const float4 q00 = ink2_fp8_4_scaled_f32(w0v.x), q10 = ink2_fp8_4_scaled_f32(w1v.x);
                  const float4 q01 = ink2_fp8_4_scaled_f32(w0v.y), q11 = ink2_fp8_4_scaled_f32(w1v.y);
                  { const uint4 av = x0[k8]; const float4 lo = float4(as_type<bfloat4>(av.xy)), hi = float4(as_type<bfloat4>(av.zw)); d00 = fma(hi, q01, lo * q00); d10 = fma(hi, q11, lo * q10); }
                  { const uint4 av = x1[k8]; const float4 lo = float4(as_type<bfloat4>(av.xy)), hi = float4(as_type<bfloat4>(av.zw)); d01 = fma(hi, q01, lo * q00); d11 = fma(hi, q11, lo * q10); }
                  { const uint4 av = x2[k8]; const float4 lo = float4(as_type<bfloat4>(av.xy)), hi = float4(as_type<bfloat4>(av.zw)); d02 = fma(hi, q01, lo * q00); d12 = fma(hi, q11, lo * q10); }
                  { const uint4 av = x3[k8]; const float4 lo = float4(as_type<bfloat4>(av.xy)), hi = float4(as_type<bfloat4>(av.zw)); d03 = fma(hi, q01, lo * q00); d13 = fma(hi, q11, lo * q10); } }
                { const float4 q00 = ink2_fp8_4_scaled_f32(w0v.z), q10 = ink2_fp8_4_scaled_f32(w1v.z);
                  const float4 q01 = ink2_fp8_4_scaled_f32(w0v.w), q11 = ink2_fp8_4_scaled_f32(w1v.w);
                  { const uint4 av = x0[k8 + 1u]; const float4 lo = float4(as_type<bfloat4>(av.xy)), hi = float4(as_type<bfloat4>(av.zw)); d00 = fma(hi, q01, fma(lo, q00, d00)); d10 = fma(hi, q11, fma(lo, q10, d10)); }
                  { const uint4 av = x1[k8 + 1u]; const float4 lo = float4(as_type<bfloat4>(av.xy)), hi = float4(as_type<bfloat4>(av.zw)); d01 = fma(hi, q01, fma(lo, q00, d01)); d11 = fma(hi, q11, fma(lo, q10, d11)); }
                  { const uint4 av = x2[k8 + 1u]; const float4 lo = float4(as_type<bfloat4>(av.xy)), hi = float4(as_type<bfloat4>(av.zw)); d02 = fma(hi, q01, fma(lo, q00, d02)); d12 = fma(hi, q11, fma(lo, q10, d12)); }
                  { const uint4 av = x3[k8 + 1u]; const float4 lo = float4(as_type<bfloat4>(av.xy)), hi = float4(as_type<bfloat4>(av.zw)); d03 = fma(hi, q01, fma(lo, q00, d03)); d13 = fma(hi, q11, fma(lo, q10, d13)); } }
                a00 = fma((d00.x + d00.y) + (d00.z + d00.w), s0w, a00);
                a01 = fma((d01.x + d01.y) + (d01.z + d01.w), s0w, a01);
                a02 = fma((d02.x + d02.y) + (d02.z + d02.w), s0w, a02);
                a03 = fma((d03.x + d03.y) + (d03.z + d03.w), s0w, a03);
                a10 = fma((d10.x + d10.y) + (d10.z + d10.w), s1w, a10);
                a11 = fma((d11.x + d11.y) + (d11.z + d11.w), s1w, a11);
                a12 = fma((d12.x + d12.y) + (d12.z + d12.w), s1w, a12);
                a13 = fma((d13.x + d13.y) + (d13.z + d13.w), s1w, a13);
            }
        }
        const float f00 = simd_sum(a00), f10 = simd_sum(a10);
        const float f01 = (rem > 1u) ? simd_sum(a01) : 0.0f, f11 = (rem > 1u) ? simd_sum(a11) : 0.0f;
        const float f02 = (rem > 2u) ? simd_sum(a02) : 0.0f, f12 = (rem > 2u) ? simd_sum(a12) : 0.0f;
        const float f03 = (rem > 3u) ? simd_sum(a03) : 0.0f, f13 = (rem > 3u) ? simd_sum(a13) : 0.0f;
        if (lane == 0u) {
            const ulong dst0 = grain_offset_2d(r0, p.H, h0);
            w2_partial[dst0] = f00; if (h1ok) w2_partial[dst0 + 1ull] = f10;
            if (rem > 1u) { const ulong d = grain_offset_2d(r1, p.H, h0); w2_partial[d] = f01; if (h1ok) w2_partial[d + 1ull] = f11; }
            if (rem > 2u) { const ulong d = grain_offset_2d(r2, p.H, h0); w2_partial[d] = f02; if (h1ok) w2_partial[d + 1ull] = f12; }
            if (rem > 3u) { const ulong d = grain_offset_2d(r3, p.H, h0); w2_partial[d] = f03; if (h1ok) w2_partial[d + 1ull] = f13; }
        }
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
    uint32_t num_tiles;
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

// Non-mutating speculative static mlp_sconv + residual add (exact sconv_log + 0 extra add3 op!).
// Dispatch: grid = (div_ceil(C, 256), 1, 1), tg = (256, 1, 1)
[[kernel]] void ink2_sconv_spec_add_bf16(
    device const bfloat* x              [[buffer(0)]], // [M, C]
    device const bfloat* static_w       [[buffer(1)]], // [C, W]
    device const bfloat* add0           [[buffer(2)]], // [M, C]
    device const bfloat* add1           [[buffer(3)]], // [M, C] (used when p.kv_heads >= 2)
    device const int* positions         [[buffer(4)]], // [M]
    device const int* state_slots       [[buffer(5)]], // [1]
    device const uchar* cont_pool       [[buffer(6)]], // ContinuationPool (READ-ONLY!)
    device bfloat* dst                  [[buffer(7)]], // [M, C]
    device bfloat* sconv_log            [[buffer(8)]], // scratch log [(hist_len + M), C] at log_elem_off
    constant Ink2SconvSpecParams& p     [[buffer(9)]],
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
    const float norm_scale = rsqrt(float(W + 1u));

    for (uint m = 0u; m < p.M; ++m) {
        const int pos = positions[m];
        const ulong off = grain_offset_2d(m, p.C, c);
        float sc_val = 0.0f;
        if (pos < 0) {
            sconv_log[log_base + ulong(hist_len + m) * ulong(p.C) + ulong(c)] = bfloat(0.0f);
        } else {
            const float x_cur = float(x[off]);
            sconv_log[log_base + ulong(hist_len + m) * ulong(p.C) + ulong(c)] = bfloat(x_cur);
            float acc = x_cur;
            for (uint lag = 0u; lag < W; ++lag) {
                float xv = 0.0f;
                if (int(lag) <= pos) {
                    if (lag == 0u) {
                        xv = x_cur;
                    } else {
                        const uint hi = hist_len - lag;
                        xv = (hi < 8u) ? hbuf[hi] : 0.0f;
                    }
                }
                const uint tap = W - 1u - lag;
                acc = fma(float(static_w[grain_offset_2d(c, W, tap)]), xv, acc);
            }
            sc_val = float(bfloat(acc * norm_scale));
            for (uint k = 0u; k + 1u < hist_len && k + 1u < 8u; ++k) {
                hbuf[k] = hbuf[k + 1u];
            }
            if (hist_len > 0u) {
                hbuf[hist_len - 1u] = x_cur;
            }
        }
        float res = float(add0[off]) + sc_val;
        if (p.kv_heads >= 2u) {
            res = float(add0[off]) + float(add1[off]) + sc_val;
        }
        dst[off] = bfloat(res);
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
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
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

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint i = 0u; i < 4u; ++i) {
        const uint d = tid + i * 64u;
        if (d < p.D) q_reg[i] = float(Q[q_base + d]);
    }
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc_d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    threadgroup float tg_sg[2];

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
        for (uint i = 0u; i < 4u; ++i) {
            const uint d = tid + i * 64u;
            if (d < p.D) {
                p_dot = fma(q_reg[i], float(k_ptr[d]), p_dot);
            }
        }
        const float sg_dot = simd_sum(p_dot);
        if (lane == 0u) tg_sg[simd_id] = sg_dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float score = (tg_sg[0] + tg_sg[1]) * sm_scale;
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

// Helper: compare (v_a, id_a) strictly better than (v_b, id_b) in top-K order (val desc, id asc).
GRAIN_INLINE bool ink2_topk_better(float va, uint ida, float vb, uint idb) {
    return (ida != 0xFFFFFFFFu) && (idb == 0xFFFFFFFFu || va > vb || (va == vb && ida < idb));
}

// 32-lane register-only Bitonic Sort descending by (val, -id): 15 simd_shuffle_xor ops, ZERO barriers!
GRAIN_INLINE void ink2_simd32_bitonic_sort_desc(thread float& v, thread uint& id, uint lane) {
    GRAIN_UNROLL_FULL
    for (uint k = 2u; k <= 32u; k <<= 1u) {
        const bool asc = ((lane & k) != 0u);
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            const float ov = simd_shuffle_xor(v, j);
            const uint oid = simd_shuffle_xor(id, j);
            const bool is_hi = ((lane & j) != 0u);
            const bool want_better = (asc == is_hi);
            const bool other_better = ink2_topk_better(ov, oid, v, id);
            if (want_better ? other_better : (!other_better && (oid != id || ov != v))) {
                v = ov;
                id = oid;
            }
        }
    }
}

// Stage 1 of 2-stage DFlash2 shortlist selector: exact tiled parallel top-K (K_sel <= 32) over [K, valid_V).
// Pass 1: 128 threads scan coalesced float4s keeping per-thread top-1 in 2 registers (zero SRAM writes!).
// Filter: 4x32-lane register bitonic sort + 4-way merge -> exact K_sel-th threshold across all 128 lanes.
// Pass 2: ONLY the <= K_sel winning threads rescan their L1-hot slice for any 2nd+ element better than threshold.
// Dispatch: grid = (num_tiles, K, 1), tg = (128, 1, 1) (num_tiles in 1..64 -> up to 448 TGs across all 20 cores!)
[[kernel]] void ink2_dflash2_selector_topk_tile_f32(
    device const float* draft_logits          [[buffer(0)]],  // [K, V]
    device float* stage1_vals                 [[buffer(1)]],  // [K, num_tiles, K_sel]
    device uint* stage1_ids                   [[buffer(2)]],  // [K, num_tiles, K_sel]
    constant Ink2Df2SelectParams& p           [[buffer(3)]],
    uint2 tgid                                [[threadgroup_position_in_grid]],
    uint tid                                  [[thread_index_in_threadgroup]],
    uint simd_id                              [[simdgroup_index_in_threadgroup]],
    uint lane                                 [[thread_index_in_simdgroup]])
{
    const uint num_tiles = clamp((p.num_tiles > 0u) ? p.num_tiles : 64u, 1u, 64u);
    const uint tile = tgid.x;
    const uint s = tgid.y;
    if (s >= p.K || tile >= num_tiles) return;

    const uint valid_V = min(p.valid_V, p.V);
    const uint K_sel = min(p.selector_top_k, min(valid_V, 32u));
    if (K_sel == 0u) return;

    const uint tile_raw = grain_div_ceil_u32(valid_V, num_tiles);
    const uint tile_aligned = (tile_raw + 3u) & ~3u;
    const uint c_start = min(tile * tile_aligned, valid_V);
    const uint c_end = min(c_start + tile_aligned, valid_V);
    const ulong dst_base = (ulong(s) * ulong(num_tiles) + ulong(tile)) * ulong(K_sel);

    if (c_start >= c_end) {
        if (tid < K_sel) {
            stage1_vals[dst_base + ulong(tid)] = -INFINITY;
            stage1_ids[dst_base + ulong(tid)] = 0xFFFFFFFFu;
        }
        return;
    }

    const device float* row_ptr = draft_logits + ulong(s) * ulong(p.V);
    const bool aligned4 = ((p.V & 3u) == 0u);
    const uint v4_end = c_end & ~3u;

    // Pass 1: Coalesced float4 scan with fmax fast-skip (v increases strictly per thread -> tie never beats best_id)
    float best_v = -INFINITY;
    uint best_id = 0xFFFFFFFFu;
    if (aligned4) {
        for (uint v = c_start + tid * 4u; v < v4_end; v += 512u) {
            const float4 fv = *reinterpret_cast<device const float4*>(row_ptr + ulong(v));
            const float m4 = fmax(fmax(fv.x, fv.y), fmax(fv.z, fv.w));
            if (best_id == 0xFFFFFFFFu || m4 > best_v) {
                if (!isnan(fv.x) && (best_id == 0xFFFFFFFFu || fv.x > best_v)) { best_v = fv.x; best_id = v + 0u; }
                if (!isnan(fv.y) && (best_id == 0xFFFFFFFFu || fv.y > best_v)) { best_v = fv.y; best_id = v + 1u; }
                if (!isnan(fv.z) && (best_id == 0xFFFFFFFFu || fv.z > best_v)) { best_v = fv.z; best_id = v + 2u; }
                if (!isnan(fv.w) && (best_id == 0xFFFFFFFFu || fv.w > best_v)) { best_v = fv.w; best_id = v + 3u; }
            }
        }
        if (v4_end + tid < c_end) {
            const uint v = v4_end + tid;
            const float x = row_ptr[v];
            if (!isnan(x) && (best_id == 0xFFFFFFFFu || x > best_v)) {
                best_v = x;
                best_id = v;
            }
        }
    } else {
        for (uint v = c_start + tid; v < c_end; v += 128u) {
            const float x = row_ptr[v];
            if (!isnan(x) && (best_id == 0xFFFFFFFFu || x > best_v)) {
                best_v = x;
                best_id = v;
            }
        }
    }

    // Sort 32 maxima per simdgroup in registers, then merge 4 sorted lists -> exact K_sel-th threshold
    threadgroup float tg_sg_v[4][32];
    threadgroup uint  tg_sg_id[4][32];
    threadgroup float tg_top_v[32];
    threadgroup uint  tg_top_id[32];
    threadgroup uint  tg_sg_meta[4];

    float sv = best_v;
    uint sid = best_id;
    ink2_simd32_bitonic_sort_desc(sv, sid, lane);
    tg_sg_v[simd_id][lane] = sv;
    tg_sg_id[simd_id][lane] = sid;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        uint cur = 0u;
        float mv = (lane < 4u) ? tg_sg_v[lane][0] : -INFINITY;
        uint mid = (lane < 4u) ? tg_sg_id[lane][0] : 0xFFFFFFFFu;
        for (uint k = 0u; k < K_sel; ++k) {
            float cv = mv;
            uint cid = mid;
            uint ct = lane;
            GRAIN_UNROLL_FULL
            for (uint off = 2u; off > 0u; off >>= 1u) {
                const float ov = simd_shuffle_down(cv, off);
                const uint oid = simd_shuffle_down(cid, off);
                const uint ot = simd_shuffle_down(ct, off);
                if (ink2_topk_better(ov, oid, cv, cid)) {
                    cv = ov; cid = oid; ct = ot;
                }
            }
            const uint win_sg = simd_broadcast(ct, 0u);
            const uint win_id = simd_broadcast(cid, 0u);
            if (lane == 0u) {
                tg_top_v[k] = cv;
                tg_top_id[k] = win_id;
            }
            if (win_id != 0xFFFFFFFFu && lane == win_sg) {
                cur += 1u;
                if (cur < 32u) {
                    mv = tg_sg_v[lane][cur];
                    mid = tg_sg_id[lane][cur];
                } else {
                    mv = -INFINITY;
                    mid = 0xFFFFFFFFu;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float thresh_v = tg_top_v[K_sel - 1u];
    const uint thresh_id = tg_top_id[K_sel - 1u];
    const bool is_winner = (best_id != 0xFFFFFFFFu)
        && (thresh_id == 0xFFFFFFFFu || best_v > thresh_v || (best_v == thresh_v && best_id <= thresh_id));

    const uint sg_rank = simd_prefix_exclusive_sum(uint(is_winner));
    const uint sg_cnt = simd_sum(uint(is_winner));
    if (lane == 0u) tg_sg_meta[simd_id] = sg_cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_off = 0u;
    for (uint g = 0u; g < simd_id; ++g) sg_off += tg_sg_meta[g];
    const uint my_rank = sg_off + sg_rank;
    const uint total_winners = tg_sg_meta[0] + tg_sg_meta[1] + tg_sg_meta[2] + tg_sg_meta[3];

    // Pass 2: ONLY the <= K_sel winning threads check their L1-hot slice for any OTHER element >= threshold
    threadgroup float tg_cand_v[32 * 32];
    threadgroup uint  tg_cand_id[32 * 32];
    threadgroup uint  tg_cand_len[32];

    bool has_extra = false;
    if (is_winner && my_rank < K_sel) {
        const uint base = my_rank * 32u;
        tg_cand_v[base] = best_v;
        tg_cand_id[base] = best_id;
        uint local_cnt = 1u;
        float cur_min = thresh_v;
        uint cur_min_id = thresh_id;

        #define INK2_P2_INS(val_x, vid_v) do { \
            const float _x = (val_x); \
            const uint _v = (vid_v); \
            if (_v != best_id && !isnan(_x) && (cur_min_id == 0xFFFFFFFFu || _x > cur_min || (_x == cur_min && _v < cur_min_id))) { \
                has_extra = true; \
                uint pos = (local_cnt < K_sel) ? local_cnt : (K_sel - 1u); \
                if (local_cnt < K_sel) local_cnt += 1u; \
                while (pos > 0u) { \
                    const float pv = tg_cand_v[base + pos - 1u]; \
                    const uint pid = tg_cand_id[base + pos - 1u]; \
                    if (_x > pv || (_x == pv && _v < pid)) { \
                        tg_cand_v[base + pos] = pv; \
                        tg_cand_id[base + pos] = pid; \
                        --pos; \
                    } else { \
                        break; \
                    } \
                } \
                tg_cand_v[base + pos] = _x; \
                tg_cand_id[base + pos] = _v; \
                if (local_cnt == K_sel) { \
                    cur_min = tg_cand_v[base + K_sel - 1u]; \
                    cur_min_id = tg_cand_id[base + K_sel - 1u]; \
                } \
            } \
        } while (0)

        if (aligned4) {
            for (uint v = c_start + tid * 4u; v < v4_end; v += 512u) {
                const float4 fv = *reinterpret_cast<device const float4*>(row_ptr + ulong(v));
                const float m4 = fmax(fmax(fv.x, fv.y), fmax(fv.z, fv.w));
                if (cur_min_id == 0xFFFFFFFFu || m4 >= cur_min) {
                    INK2_P2_INS(fv.x, v + 0u);
                    INK2_P2_INS(fv.y, v + 1u);
                    INK2_P2_INS(fv.z, v + 2u);
                    INK2_P2_INS(fv.w, v + 3u);
                }
            }
            if (v4_end + tid < c_end) {
                const uint v = v4_end + tid;
                INK2_P2_INS(row_ptr[v], v);
            }
        } else {
            for (uint v = c_start + tid; v < c_end; v += 128u) {
                INK2_P2_INS(row_ptr[v], v);
            }
        }
        #undef INK2_P2_INS

        tg_cand_len[my_rank] = local_cnt;
    }

    const uint sg_ex = simd_any(has_extra) ? 1u : 0u;
    if (lane == 0u) tg_sg_meta[simd_id] = sg_ex;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((tg_sg_meta[0] | tg_sg_meta[1] | tg_sg_meta[2] | tg_sg_meta[3]) == 0u) {
        if (tid < K_sel) {
            stage1_vals[dst_base + ulong(tid)] = tg_top_v[tid];
            stage1_ids[dst_base + ulong(tid)] = tg_top_id[tid];
        }
        return;
    }

    // Exact SIMD-only merge of up to 32 sorted winner lists (ZERO barriers inside loop!)
    if (simd_id == 0u) {
        uint my_cur = 0u;
        const uint my_len = (lane < total_winners) ? tg_cand_len[lane] : 0u;
        float my_v = (my_len > 0u) ? tg_cand_v[lane * 32u] : -INFINITY;
        uint my_id = (my_len > 0u) ? tg_cand_id[lane * 32u] : 0xFFFFFFFFu;
        for (uint out_k = 0u; out_k < K_sel; ++out_k) {
            float cv = my_v;
            uint cid = my_id;
            uint ct = lane;
            GRAIN_UNROLL_FULL
            for (uint off = 16u; off > 0u; off >>= 1u) {
                const float ov = simd_shuffle_down(cv, off);
                const uint oid = simd_shuffle_down(cid, off);
                const uint ot = simd_shuffle_down(ct, off);
                if (ink2_topk_better(ov, oid, cv, cid)) {
                    cv = ov; cid = oid; ct = ot;
                }
            }
            const uint win_lane = simd_broadcast(ct, 0u);
            const uint win_id = simd_broadcast(cid, 0u);
            if (lane == 0u) {
                stage1_vals[dst_base + ulong(out_k)] = cv;
                stage1_ids[dst_base + ulong(out_k)] = win_id;
            }
            if (win_id != 0xFFFFFFFFu && lane == win_lane) {
                my_cur += 1u;
                if (my_cur < my_len) {
                    my_v = tg_cand_v[lane * 32u + my_cur];
                    my_id = tg_cand_id[lane * 32u + my_cur];
                } else {
                    my_v = -INFINITY;
                    my_id = 0xFFFFFFFFu;
                }
            }
        }
    }
}

// Stage 2 of 2-stage DFlash2 shortlist selector:
// 1. Parallel across simdgroups s = 0..K-1 (<= 8): merges num_tiles (<= 64) Stage-1 sorted lists
//    with 2 cursors/lane + 32-lane simd_shuffle_down (ZERO vocab DRAM reads, ZERO barriers in merge!).
// 2. Sequential Markov codebook rescoring chain across s = 0..K-1 with exact isfinite-guarded
//    after_correction softcap (30.0) and smaller-ID tie-breaking (100% bit-exact!).
// Dispatch: grid = (1, 1, 1), tg = (256, 1, 1)
template <bool _Alias>
[[kernel]] void ink2_dflash2_selector_chain_impl(
    device const float* stage1_vals           [[buffer(0)]],  // [K, num_tiles, K_sel]
    device const uint* stage1_ids             [[buffer(1)]],  // [K, num_tiles, K_sel]
    device const float* sel_feats             [[buffer(2)]],  // [K, selector_rank]
    device const bfloat* pred_cb              [[buffer(3)]],  // [V, selector_rank]
    device const bfloat* succ_cb              [[buffer(4)]],  // [V, selector_rank]
    device const uint* ring_draft_counts      [[buffer(5)]],  // [1]
    device const int* ring_base_positions     [[buffer(6)]],  // [1]
    device const GrainRingVerifyParams* rv_p  [[buffer(7)]],  // [1]
    device int* token_ids                     [[buffer(8)]],  // [8]
    device int* positions                     [[buffer(9)]],  // [8]
    device int* ring_draft_tokens             [[buffer(10)]], // [K]
    device float* ring_draft_probs            [[buffer(11)]], // [K]
    constant Ink2Df2SelectParams& p           [[buffer(12)]],
    uint tid                                  [[thread_index_in_threadgroup]],
    uint simd_id                              [[simdgroup_index_in_threadgroup]],
    uint lane                                 [[thread_index_in_simdgroup]])
{
    threadgroup uint  tg_all_id[8][32];
    threadgroup float tg_all_unary[8][32];
    threadgroup float tg_cand_score[32];
    threadgroup float tg_coded[512];
    threadgroup int   tg_prev_tok;

    const uint valid_V = min(p.valid_V, p.V);
    const uint K_sel = min(p.selector_top_k, min(valid_V, 32u));
    const uint R = min(p.selector_rank, 512u);
    const uint num_tiles = clamp((p.num_tiles > 0u) ? p.num_tiles : 64u, 1u, 64u);
    const uint active_k = min(ring_draft_counts[0], p.K);
    const int pos_0 = ring_base_positions[0];
    const float temp = rv_p[0].temperature;

    if (tid == 0u) {
        tg_prev_tok = token_ids[0];
    }

    // Parallel SIMD merge for up to 8 draft positions simultaneously (each lane owns up to 2 tiles!)
    if (K_sel > 0u && simd_id < min(p.K, 8u)) {
        const uint s = simd_id;
        const ulong row_base = ulong(s) * ulong(num_tiles) * ulong(K_sel);
        const uint t0 = lane;
        const uint t1 = lane + 32u;
        uint cur0 = 0u, cur1 = 0u;
        float v0 = -INFINITY, v1 = -INFINITY;
        uint id0 = 0xFFFFFFFFu, id1 = 0xFFFFFFFFu;
        if (t0 < num_tiles) {
            const ulong idx = row_base + ulong(t0 * K_sel);
            id0 = stage1_ids[idx];
            v0 = (id0 != 0xFFFFFFFFu) ? stage1_vals[idx] : -INFINITY;
        }
        if (t1 < num_tiles) {
            const ulong idx = row_base + ulong(t1 * K_sel);
            id1 = stage1_ids[idx];
            v1 = (id1 != 0xFFFFFFFFu) ? stage1_vals[idx] : -INFINITY;
        }
        for (uint k = 0u; k < K_sel; ++k) {
            const bool use1 = ink2_topk_better(v1, id1, v0, id0);
            float cv = use1 ? v1 : v0;
            uint cid = use1 ? id1 : id0;
            uint ct = use1 ? t1 : t0;
            GRAIN_UNROLL_FULL
            for (uint off = 16u; off > 0u; off >>= 1u) {
                const float ov = simd_shuffle_down(cv, off);
                const uint oid = simd_shuffle_down(cid, off);
                const uint ot = simd_shuffle_down(ct, off);
                if (ink2_topk_better(ov, oid, cv, cid)) {
                    cv = ov; cid = oid; ct = ot;
                }
            }
            const uint win_tile = simd_broadcast(ct, 0u);
            const uint win_id = simd_broadcast(cid, 0u);
            if (lane == 0u) {
                tg_all_id[s][k] = (win_id != 0xFFFFFFFFu) ? win_id : 0u;
                tg_all_unary[s][k] = cv;
            }
            if (win_id != 0xFFFFFFFFu) {
                if (win_tile == t0) {
                    cur0 += 1u;
                    if (cur0 < K_sel) {
                        const ulong idx = row_base + ulong(t0 * K_sel + cur0);
                        id0 = stage1_ids[idx];
                        v0 = (id0 != 0xFFFFFFFFu) ? stage1_vals[idx] : -INFINITY;
                    } else {
                        id0 = 0xFFFFFFFFu;
                        v0 = -INFINITY;
                    }
                } else if (win_tile == t1) {
                    cur1 += 1u;
                    if (cur1 < K_sel) {
                        const ulong idx = row_base + ulong(t1 * K_sel + cur1);
                        id1 = stage1_ids[idx];
                        v1 = (id1 != 0xFFFFFFFFu) ? stage1_vals[idx] : -INFINITY;
                    } else {
                        id1 = 0xFFFFFFFFu;
                        v1 = -INFINITY;
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 0u; s < p.K; ++s) {
        const uint slot = (s < 8u) ? s : 0u;
        if (s >= 8u) {
            if (K_sel > 0u && simd_id == 0u) {
                const ulong row_base = ulong(s) * ulong(num_tiles) * ulong(K_sel);
                const uint t0 = lane;
                const uint t1 = lane + 32u;
                uint cur0 = 0u, cur1 = 0u;
                float v0 = -INFINITY, v1 = -INFINITY;
                uint id0 = 0xFFFFFFFFu, id1 = 0xFFFFFFFFu;
                if (t0 < num_tiles) {
                    const ulong idx = row_base + ulong(t0 * K_sel);
                    id0 = stage1_ids[idx];
                    v0 = (id0 != 0xFFFFFFFFu) ? stage1_vals[idx] : -INFINITY;
                }
                if (t1 < num_tiles) {
                    const ulong idx = row_base + ulong(t1 * K_sel);
                    id1 = stage1_ids[idx];
                    v1 = (id1 != 0xFFFFFFFFu) ? stage1_vals[idx] : -INFINITY;
                }
                for (uint k = 0u; k < K_sel; ++k) {
                    const bool use1 = ink2_topk_better(v1, id1, v0, id0);
                    float cv = use1 ? v1 : v0;
                    uint cid = use1 ? id1 : id0;
                    uint ct = use1 ? t1 : t0;
                    GRAIN_UNROLL_FULL
                    for (uint off = 16u; off > 0u; off >>= 1u) {
                        const float ov = simd_shuffle_down(cv, off);
                        const uint oid = simd_shuffle_down(cid, off);
                        const uint ot = simd_shuffle_down(ct, off);
                        if (ink2_topk_better(ov, oid, cv, cid)) {
                            cv = ov; cid = oid; ct = ot;
                        }
                    }
                    const uint win_tile = simd_broadcast(ct, 0u);
                    const uint win_id = simd_broadcast(cid, 0u);
                    if (lane == 0u) {
                        tg_all_id[0][k] = (win_id != 0xFFFFFFFFu) ? win_id : 0u;
                        tg_all_unary[0][k] = cv;
                    }
                    if (win_id != 0xFFFFFFFFu) {
                        if (win_tile == t0) {
                            cur0 += 1u;
                            if (cur0 < K_sel) {
                                const ulong idx = row_base + ulong(t0 * K_sel + cur0);
                                id0 = stage1_ids[idx];
                                v0 = (id0 != 0xFFFFFFFFu) ? stage1_vals[idx] : -INFINITY;
                            } else {
                                id0 = 0xFFFFFFFFu; v0 = -INFINITY;
                            }
                        } else if (win_tile == t1) {
                            cur1 += 1u;
                            if (cur1 < K_sel) {
                                const ulong idx = row_base + ulong(t1 * K_sel + cur1);
                                id1 = stage1_ids[idx];
                                v1 = (id1 != 0xFFFFFFFFu) ? stage1_vals[idx] : -INFINITY;
                            } else {
                                id1 = 0xFFFFFFFFu; v1 = -INFINITY;
                            }
                        }
                    }
                }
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

        // Coalesced 8-thread-per-candidate scoring (256 threads = 32 candidates x 8 threads in parallel!).
        // Each 8-lane sub-group reads one candidate's contiguous succ_cb row via 16B uint4 coalesced loads!
        const uint c_idx = tid >> 3u;     // 0..31
        const uint sub_lane = tid & 7u;   // 0..7
        if (c_idx < K_sel) {
            const uint cid = tg_all_id[slot][c_idx];
            const float u = tg_all_unary[slot][c_idx];
            float part = 0.0f;
            if (cid < valid_V) {
                const ulong succ_base = ulong(cid) * ulong(p.selector_rank);
                if ((p.selector_rank & 7u) == 0u && (R & 7u) == 0u) {
                    const device uint4* s8 = reinterpret_cast<device const uint4*>(succ_cb + succ_base);
                    const uint nvec8 = R >> 3u;
                    for (uint v = sub_lane; v < nvec8; v += 8u) {
                        const uint4 sv = s8[v];
                        const uint r0 = v << 3u;
                        const float4 c0 = *reinterpret_cast<threadgroup const float4*>(&tg_coded[r0]);
                        const float4 c1 = *reinterpret_cast<threadgroup const float4*>(&tg_coded[r0 + 4u]);
                        part += dot(float4(as_type<bfloat4>(sv.xy)), c0)
                              + dot(float4(as_type<bfloat4>(sv.zw)), c1);
                    }
                } else {
                    for (uint r = sub_lane; r < R; r += 8u) {
                        part = fma(float(succ_cb[succ_base + r]), tg_coded[r], part);
                    }
                }
            }
            // Exact 8-lane subgroup reduction (3 shuffles, ZERO barriers!)
            part += simd_shuffle_down(part, 4u);
            part += simd_shuffle_down(part, 2u);
            part += simd_shuffle_down(part, 1u);
            if (sub_lane == 0u) {
                float score = -INFINITY;
                if (cid < valid_V) {
                    const float corr = part;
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
                tg_cand_score[c_idx] = score;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float best_s = -INFINITY;
            uint best_tok = 0u;
            for (uint c = 0u; c < K_sel; ++c) {
                const float sc = tg_cand_score[c];
                const uint cid = tg_all_id[slot][c];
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

template [[host_name("ink2_dflash2_selector_chain_f32")]] kernel void ink2_dflash2_selector_chain_impl<false>(
    device const float*, device const uint*, device const float*, device const bfloat*, device const bfloat*,
    device const uint*, device const int*, device const GrainRingVerifyParams*, device int*, device int*,
    device int*, device float*, constant Ink2Df2SelectParams&, uint, uint, uint);
template [[host_name("ink2_dflash2_select_drafts_f32")]] kernel void ink2_dflash2_selector_chain_impl<true>(
    device const float*, device const uint*, device const float*, device const bfloat*, device const bfloat*,
    device const uint*, device const int*, device const GrainRingVerifyParams*, device int*, device int*,
    device int*, device float*, constant Ink2Df2SelectParams&, uint, uint, uint);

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


def _pack_ink2_gemm_params(
    m: int, n: int, k: int, a_s: int, b_s: int, c_s: int, *, mode: int = 0
) -> bytes:
    return struct.pack("<8I", int(m), int(n), int(k), int(a_s), int(b_s), int(c_s), int(mode), 0)


def _select_ink2_bf16_gemm_dispatch(
    rows: int, n_out: int, k_in: int, *, out_bf16: bool
) -> tuple[str, tuple[int, int, int], int]:
    """Select fastest BF16 GEMV / small-M MMA / Apple10 NAX GEMM dispatch for ``[rows, K] @ [N, K]^T``."""
    if rows >= 32:
        if out_bf16:
            if rows >= 128:
                return "gemm_bf16_out_128x64", ((n_out + 63) // 64, (rows + 127) // 128, 1), 0
            return "gemm_bf16_out_64x64", ((n_out + 63) // 64, (rows + 63) // 64, 1), 0
        if rows >= 128:
            return "gemm_bf16_128x64", ((n_out + 63) // 64, (rows + 127) // 128, 1), 0
        return "gemm_bf16_64x64", ((n_out + 63) // 64, (rows + 63) // 64, 1), 0
    if rows <= 1:
        pso_name = "ink2_gemv_bf16_bf16" if out_bf16 else "ink2_gemv_bf16_f32"
        return pso_name, ((n_out + 3) // 4, rows, 1), 0
    if k_in >= 64 and (k_in % 64) == 0 and n_out >= 1024:
        pso_name = "ink2_gemm_smallm_bf16_mma_bf16" if out_bf16 else "ink2_gemm_smallm_bf16_mma_f32"
        if n_out >= 8192:
            return pso_name, ((n_out + 31) // 32, (rows + 7) // 8, 1), 0
        return pso_name, ((n_out + 15) // 16, (rows + 7) // 8, 1), 1
    pso_name = "ink2_gemm_smallm_bf16_bf16" if out_bf16 else "ink2_gemm_smallm_bf16_f32"
    return pso_name, ((n_out + 3) // 4, (rows + 7) // 8, 1), 0


def _pack_ink2_fused_qgrkv_params(
    m: int, k: int, n_q: int, n_gate: int, n_rel: int, n_k: int, n_v: int, n_sink: int
) -> bytes:
    return struct.pack("<8I", int(m), int(k), int(n_q), int(n_gate), int(n_rel), int(n_k), int(n_v), int(n_sink))


def _pack_ink2_cross_pass_multi_params(
    m: int, h: int, num_streams: int, base_stream_idx: int, gate_rank: int, num_gates: int, src_multi: int, eps: float
) -> bytes:
    return struct.pack(
        "<7If",
        int(m),
        int(h),
        int(num_streams),
        int(base_stream_idx),
        int(gate_rank),
        int(num_gates),
        int(src_multi),
        float(eps),
    )


def _pack_ink2_fused_kv_clip_params(
    m: int,
    cfg: Inkling2MiniConfig,
    *,
    is_local: bool,
    kv_cap: int,
    is_dynamic: int,
    state_row_bytes: int,
    k_hist_off: int,
    v_hist_off: int,
    num_state_rows: int,
    k_log_elem_off: int,
    v_log_elem_off: int,
    max_pages_per_seq: int | None = None,
) -> bytes:
    resolved_max_pages = (
        max(64, math.ceil(cfg.context_limit / cfg.page_tokens))
        if max_pages_per_seq is None
        else int(max_pages_per_seq)
    )
    return struct.pack(
        "<8I4f12I",
        int(m),
        int(cfg.num_attention_heads),
        int(cfg.num_key_value_heads),
        int(cfg.head_dim),
        int(cfg.d_rel),
        1 if is_local else 0,
        int(cfg.log_scaling_n_floor),
        int(kv_cap),
        float(cfg.qk_l2_clip_threshold),
        float(cfg.rel_l2_clip_threshold),
        float(cfg.rms_norm_eps),
        float(cfg.log_scaling_alpha),
        int(cfg.sconv_kernel_size),
        int(is_dynamic),
        int(state_row_bytes),
        int(k_hist_off),
        int(v_hist_off),
        int(num_state_rows),
        int(k_log_elem_off),
        int(v_log_elem_off),
        int(cfg.page_tokens),
        resolved_max_pages,
        0,
        0,
    )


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
    m: int,
    cfg: Inkling2MiniConfig,
    *,
    is_local: bool,
    kv_cap: int,
    max_pages_per_seq: int | None = None,
) -> bytes:
    resolved_max_pages = (
        max(64, math.ceil(cfg.context_limit / cfg.page_tokens))
        if max_pages_per_seq is None
        else int(max_pages_per_seq)
    )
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
        int(cfg.page_tokens),
        resolved_max_pages,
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
    num_tiles: int = 64,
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
        int(num_tiles),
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


def _pack_mxfp8_experts_3d(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Pack 3D ``[E, N, K]`` weights into Metal 4 OCP MXFP8 (FP8 E4M3 + UE8M0, 128-B row stride)."""
    w = np.asarray(arr, dtype=np.float64)
    e_cnt, n_out, k_in = w.shape
    mx = quantize_mxfp8(w.reshape(e_cnt * n_out, k_in))
    packed = np.ascontiguousarray(mx.packed.reshape(e_cnt, n_out, mx.s_elems), dtype=np.uint8)
    scales = np.ascontiguousarray(mx.scales.reshape(e_cnt, n_out, mx.s_elems // 32), dtype=np.uint8)
    return packed, scales, int(mx.s_elems)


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
    _add_grain(
        "gemm_bf16",
        ["gemm_bf16_64x64", "gemm_bf16_128x64", "gemm_bf16_out_64x64", "gemm_bf16_out_128x64"],
        128,
    )
    _add_grain(
        "moe_grouped_nax",
        ["moe_sort_tokens_by_expert", "moe_gather_sorted_a_bf16", "moe_weighted_scatter_reduce_bf16"],
        256,
    )
    _add_grain(
        "moe_grouped_nax",
        [
            "moe_nvfp4_w4a16_grouped_nax_bf16",
            "moe_nvfp4_w4a16_grouped_nax_w13_swiglu_bf16",
            "moe_nvfp4_w4a16_grouped_nax_tm32_bf16",
            "moe_nvfp4_w4a16_grouped_nax_w13_swiglu_tm32_bf16",
            "moe_nvfp4_w4a16_grouped_nax_tm16_bf16",
            "moe_nvfp4_w4a16_grouped_nax_w13_swiglu_tm16_bf16",
            "moe_mxfp8_w8a16_grouped_nax_bf16",
            "moe_mxfp8_w8a16_grouped_nax_w13_swiglu_bf16",
        ],
        128,
    )
    _add_grain("flash_prefill_nax", ["flash_prefill_nax_rel_sink_bf16"], 128)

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
        ("ink2_gemm_smallm_bf16_mma_f32", 128),
        ("ink2_gemm_smallm_bf16_mma_bf16", 128),
        ("ink2_fused_qgrkv_bf16", 128),
        ("ink2_fused_qgrkv_smallm_bf16", 128),
        ("ink2_copy_bf16", 0),
        ("ink2_mask_hidden_bf16", 0),
        ("ink2_add3_bf16", 0),
        ("ink2_attn_res_mix_bf16", 256),
        ("ink2_cross_pass_route", 256),
        ("ink2_cross_pass_norm_cat", 256),
        ("ink2_cross_pass_mix_norm", 256),
        ("ink2_cross_pass_norm_cat_multi", 256),
        ("ink2_cross_pass_down_multi", 128),
        ("ink2_cross_pass_fg_mix_norm_multi", 256),
        ("ink2_sconv_bf16", 0),
        ("ink2_sconv_add_bf16", 0),
        ("ink2_sconv_prefill_bf16", 256),
        ("ink2_sconv_add_prefill_bf16", 256),
        ("ink2_sconv_commit_hist_bf16", 256),
        ("ink2_sconv_prefill_kv_bf16", 256),
        ("ink2_sconv_commit_hist_kv_bf16", 256),
        ("ink2_sconv_qk_clip_vnorm_kvwrite", 64),
        ("ink2_sconv_spec_qk_clip_vnorm_kvwrite", 64),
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
        ("ink2_sconv_spec_add_bf16", 0),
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
        ("ink2_dflash2_selector_topk_tile_f32", 128),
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
    expert_mode: str = "nvfp4",
) -> tuple[dict[str, int], int]:
    """Compute strip-packed, lifetime-disjoint 256-byte-aligned scratch offsets for up to ``max_m`` tokens.

    Keeps canonical ``Inkling-2-Mini`` at ``M = 2048`` strictly ``<= 320 MiB`` (well under the
    450 MiB Wave 2B ceiling on Apple M5 Pro 64 GB) while preserving 0.0-diff poisoned-scratch
    determinism across every forward, draft-ctx, and speculative verify phase.
    """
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
    prelude_slots = (cfg.loop_config.core_start // cfg.n_layers_per_attn_res_block) + 2
    num_cp_streams = 4 * cfg.loop_config.core_physical_layers
    max_tiles_cap = ((max_m * top_k + 15) // 16) + e_cnt

    cur = 0

    def _alloc(nbytes: int) -> int:
        nonlocal cur
        off = align_up(cur, 256)
        cur = off + align_up(max(nbytes, 256), 256)
        return off

    # 1. Persistent across the full 48-visit forward pass (never aliased with phase-transient buffers)
    layout: dict[str, int] = {
        "block_bank": _alloc((max_blocks + 2) * max_m * h * 2),
        "prelude_bank": _alloc(prelude_slots * max_m * h * 2),
        "cp_n0": _alloc(max_m * h * 2),
        "cp_n1": _alloc(max_m * h * 2),
        "cp_probs": _alloc(max_m * max(1, num_cp_streams) * 4),
        "attn_out": _alloc(max_m * h * 2),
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
        ctx_m = max(max_m, blk)
        layout["spec_cand_taps"] = _alloc(num_taps * ctx_m * h * 2)
        layout["spec_sconv_log"] = _alloc(sconv_log_elems * 2)

    # 2. Disjoint-lifetime transient union:
    #    - Phase A/B base (streams_akv for Attention vs mlp_in + mlp_raw for MLP)
    #    - Phase A/B sub-union (Cross-pass temp vs Attention QGRKV/Flash vs MoE Grouped NAX)
    #    - Phase C (Post-forward / pre-verify Draft context write & draft execution)
    union_base = align_up(cur, 256)

    # Branch 1 (Attention input streams) vs Branch 2 (MLP input + output accum)
    cur = union_base
    layout["streams_akv"] = _alloc(3 * max_m * h * 2)
    streams_end = cur

    cur = union_base
    layout["mlp_in"] = _alloc(max_m * h * 2)
    layout["mlp_raw"] = _alloc(max_m * h * 2)
    mlp_io_end = cur

    sub_base = align_up(max(streams_end, mlp_io_end), 256)

    # Sub-branch 1: Cross-pass controller temporaries (never live with Attention QGRKV or MoE)
    cur = sub_base
    layout["cp_src_akv"] = _alloc(3 * max_m * h * 2)
    layout["cp_cat"] = _alloc(3 * max_m * 2 * h * 2)
    layout["cp_z"] = _alloc(3 * max_m * cfg.loop_config.gate_rank * 2)
    cp_sub_end = cur

    # Sub-branch 2: Attention projections, K/V sconv, and FlashAttention output
    cur = sub_base
    layout["q_bf16"] = _alloc(max_m * q_dim * 2)
    layout["gate_bf16"] = _alloc(max_m * q_dim * 2)
    layout["k_raw"] = _alloc(max_m * kv_dim * 2)
    layout["v_raw"] = _alloc(max_m * kv_dim * 2)
    layout["k_conv"] = _alloc(max_m * kv_dim * 2)
    layout["v_conv"] = _alloc(max_m * kv_dim * 2)
    layout["k_dyn_w"] = _alloc(max_m * hkv * cfg.sconv_kernel_size * 2)
    layout["v_dyn_w"] = _alloc(max_m * hkv * cfg.sconv_kernel_size * 2)
    layout["rel_bf16"] = _alloc(max_m * rel_dim * 2)
    layout["sink_f32"] = _alloc(max_m * hq * 4)
    layout["attn_gated"] = _alloc(max_m * q_dim * 2)
    layout["attn_raw"] = _alloc(max_m * h * 2)
    attn_sub_end = cur

    # Sub-branch 3: SiTU MoE (router + Wave 2A sorted grouped NAX for M >= 32, or small-M for M < 32)
    cur = sub_base
    layout["router_logits"] = _alloc(max_m * e_cnt * 4)
    layout["moe_ids"] = _alloc(max_m * top_k * 4)
    layout["moe_weights"] = _alloc(max_m * top_k * 4)
    layout["moe_act"] = _alloc(max_m * top_k * i_dim * 2)
    moe_dyn_base = cur

    # Wave 2A grouped NAX MoE (w2 output aliases moe_a_sorted since w13 already consumed moe_a_sorted!)
    cur = moe_dyn_base
    layout["moe_sort_counts"] = _alloc(e_cnt * 4)
    layout["moe_sort_offsets"] = _alloc((e_cnt + 1) * 4)
    layout["moe_sorted_slots"] = _alloc(max_m * top_k * 4)
    layout["moe_tile_eid"] = _alloc(max_tiles_cap * 4)
    layout["moe_tile_start"] = _alloc(max_tiles_cap * 4)
    layout["moe_tile_cnt"] = _alloc(max_tiles_cap * 4)
    layout["moe_num_active_tiles"] = _alloc(256)
    layout["moe_a_sorted"] = _alloc(max_m * top_k * h * 2)
    layout["moe_w2_out"] = layout["moe_a_sorted"]
    moe_nax_end = cur

    # Legacy small-M grouped MoE (used only for M < 32, or BF16 synthetic experts):
    # aliases moe_dyn_base cleanly since small-M & Wave 2A NAX MoE never execute in the same program!
    small_m_cap = max_m if expert_mode == "bf16" else min(max_m, 31)
    cur = moe_dyn_base
    layout["moe_grp_eids"] = _alloc(small_m_cap * top_k * 4)
    layout["moe_grp_cnts"] = _alloc(small_m_cap * top_k * 4)
    layout["moe_grp_pairs"] = _alloc(small_m_cap * top_k * 8 * 4)
    layout["moe_grp_num"] = _alloc(256)
    layout["moe_w2_partial"] = _alloc(small_m_cap * top_k * h * 4)
    moe_smallm_end = cur

    phase_ab_end = max(cp_sub_end, attn_sub_end, moe_nax_end, moe_smallm_end)

    # Phase C: Draft context write & draft execution (completely disjoint from target forward Phase A/B)
    phase_c_end = union_base
    if speculative_method in ("mtp", "dflash2"):
        df_cfg = cfg.dflash2_config
        mtp_cfg = cfg.mtp_config
        blk = RUNG3_VERIFY_WIDTH
        num_taps = max(len(df_cfg.target_layer_ids), len(mtp_cfg.target_layer_ids))
        max_dq = max(df_cfg.num_attention_heads * df_cfg.head_dim, mtp_cfg.num_attention_heads * mtp_cfg.head_dim)
        max_dkv = max(df_cfg.num_key_value_heads * df_cfg.head_dim, mtp_cfg.num_key_value_heads * mtp_cfg.head_dim)
        max_di = max(df_cfg.intermediate_size, mtp_cfg.intermediate_size)
        conv_proj = 2 * df_cfg.conv_kernel_size * (h // df_cfg.conv_group_size)
        m_rank = max(mtp_cfg.markov_rank, 32)
        s_rank = max(df_cfg.selector_rank, 32)
        ctx_m = max(max_m, blk)

        cur = union_base
        layout.update(
            {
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
                "draft_sel_stage1_vals": _alloc(RUNG3_MAX_DRAFT_TOKENS * 64 * 32 * 4),
                "draft_sel_stage1_ids": _alloc(RUNG3_MAX_DRAFT_TOKENS * 64 * 32 * 4),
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
        phase_c_end = cur

    total_bytes = align_up(max(phase_ab_end, phase_c_end), INGOT_PAGE_ALIGN_BYTES)
    return layout, total_bytes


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
    max_pages_per_seq: int | None = None,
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
        w_off: int = 0,
        rows: int = m,
        out_bf16: bool = True,
        barrier: int = 2,
    ) -> None:
        pso_name, grid, g_mode = _select_ink2_bf16_gemm_dispatch(rows, n_out, k_in, out_bf16=out_bf16)
        gp_aid, gp_off = _p(
            f"g_{rows}_{n_out}_{k_in}_{g_mode}",
            _pack_ink2_gemm_params(rows, n_out, k_in, k_in, k_in, n_out, mode=g_mode),
        )
        ops.append(
            _dispatch_op(
                pso_map[pso_name],
                grid,
                (128, 1, 1),
                [
                    (0, a_aid, a_off),
                    (1, alloc_ids[w_key], w_off),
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

    # 1. Token embedding + mandatory embed_norm + position mask directly into block_bank[0]!
    slot_bytes = m * h * 2
    bank_base = scratch_layout["block_bank"]
    prelude_bank_base = scratch_layout["prelude_bank"]
    streams_base = scratch_layout["streams_akv"]
    cp_src_base = scratch_layout["cp_src_akv"]
    num_blocks = 0
    prelude_num_blocks = 0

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
                (2, scratch_aid, bank_base),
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
                (0, scratch_aid, bank_base),
                (1, alloc_ids["abi.input_positions"], 0),
                (2, mk_aid, mk_off),
            ],
            barrier_before=2,
        )
    )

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
        elif m >= 32:
            sc_aid, sc_off = _p(
                f"sc_{tag}_{m}_{channels}_{is_dyn}_{hist_off}",
                _pack_ink2_sconv_params(
                    m, channels, cfg.sconv_kernel_size, is_dyn, kv_heads, cont_row_bytes, hist_off, num_state_rows
                ),
            )
            ops.append(
                _dispatch_op(
                    pso_map["ink2_sconv_prefill_bf16"],
                    ((channels + 255) // 256, (m + 15) // 16, 1),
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
            ops.append(
                _dispatch_op(
                    pso_map["ink2_sconv_commit_hist_bf16"],
                    ((channels + 255) // 256, 1, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, x_off),
                        (1, alloc_ids["abi.input_positions"], 0),
                        (2, alloc_ids["abi.state_slot_ids"], 0),
                        (3, cont_aid, 0),
                        (4, sc_aid, sc_off),
                    ],
                    barrier_before=2,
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

    def _emit_sconv_add(
        *,
        x_off: int,
        static_w_key: str,
        add0_off: int,
        add1_off: int,
        n_add: int,
        dst_off: int,
        hist_off: int,
        log_elem_off: int,
        barrier: int,
    ) -> None:
        if spec_sconv_mode:
            sc_aid, sc_off = _p(
                f"scsa_m_{m}_{h}_{n_add}_{hist_off}_{log_elem_off}",
                _pack_ink2_sconv_spec_params(
                    m,
                    h,
                    cfg.sconv_kernel_size,
                    0,
                    n_add,
                    cont_row_bytes,
                    hist_off,
                    num_state_rows,
                    log_elem_off,
                ),
            )
            ops.append(
                _dispatch_op(
                    pso_map["ink2_sconv_spec_add_bf16"],
                    ((h + 255) // 256, 1, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, x_off),
                        (1, alloc_ids[static_w_key], 0),
                        (2, scratch_aid, add0_off),
                        (3, scratch_aid, add1_off),
                        (4, alloc_ids["abi.input_positions"], 0),
                        (5, alloc_ids["abi.state_slot_ids"], 0),
                        (6, cont_aid, 0),
                        (7, scratch_aid, dst_off),
                        (8, scratch_aid, scratch_layout["spec_sconv_log"]),
                        (9, sc_aid, sc_off),
                    ],
                    barrier_before=barrier,
                )
            )
        elif m >= 32:
            sc_aid, sc_off = _p(
                f"sca_m_{m}_{h}_{n_add}_{hist_off}",
                _pack_ink2_sconv_params(m, h, cfg.sconv_kernel_size, 0, n_add, cont_row_bytes, hist_off, num_state_rows),
            )
            ops.append(
                _dispatch_op(
                    pso_map["ink2_sconv_add_prefill_bf16"],
                    ((h + 255) // 256, (m + 15) // 16, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, x_off),
                        (1, alloc_ids[static_w_key], 0),
                        (2, scratch_aid, add0_off),
                        (3, scratch_aid, add1_off),
                        (4, alloc_ids["abi.input_positions"], 0),
                        (5, alloc_ids["abi.state_slot_ids"], 0),
                        (6, cont_aid, 0),
                        (7, scratch_aid, dst_off),
                        (8, sc_aid, sc_off),
                    ],
                    barrier_before=barrier,
                )
            )
            ops.append(
                _dispatch_op(
                    pso_map["ink2_sconv_commit_hist_bf16"],
                    ((h + 255) // 256, 1, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, x_off),
                        (1, alloc_ids["abi.input_positions"], 0),
                        (2, alloc_ids["abi.state_slot_ids"], 0),
                        (3, cont_aid, 0),
                        (4, sc_aid, sc_off),
                    ],
                    barrier_before=2,
                )
            )
        else:
            sc_aid, sc_off = _p(
                f"sca_m_{m}_{h}_{n_add}_{hist_off}",
                _pack_ink2_sconv_params(m, h, cfg.sconv_kernel_size, 0, n_add, cont_row_bytes, hist_off, num_state_rows),
            )
            ops.append(
                _dispatch_op(
                    pso_map["ink2_sconv_add_bf16"],
                    ((h + 255) // 256, 1, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, x_off),
                        (1, alloc_ids[static_w_key], 0),
                        (2, scratch_aid, add0_off),
                        (3, scratch_aid, add1_off),
                        (4, alloc_ids["abi.input_positions"], 0),
                        (5, alloc_ids["abi.state_slot_ids"], 0),
                        (6, cont_aid, 0),
                        (7, scratch_aid, dst_off),
                        (8, sc_aid, sc_off),
                    ],
                    barrier_before=barrier,
                )
            )

    def _emit_copy_bank(src_off: int, dst_off: int, n_slots: int, barrier: int = 2) -> None:
        total_elems = n_slots * m * h
        cp_aid, cp_off = _p(f"cpb_{total_elems}", _pack_ink2_gemm_params(1, 1, total_elems, 1, 1, 1))
        ops.append(
            _dispatch_op(
                pso_map["ink2_copy_bf16"],
                ((total_elems + 255) // 256, 1, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, src_off),
                    (1, scratch_aid, dst_off),
                    (2, cp_aid, cp_off),
                ],
                barrier_before=barrier,
            )
        )

    def _emit_cross_pass_multi(
        src_off: int,
        dst_off: int,
        base_stream_idx: int,
        num_gates: int,
        src_multi: int,
        down_key: str,
        fg_key: str,
        norm_key: str,
    ) -> None:
        cm_aid, cm_off = _p(
            f"cpm_{m}_{h}_{num_cp_streams}_{base_stream_idx}_{lc.gate_rank}_{num_gates}_{src_multi}",
            _pack_ink2_cross_pass_multi_params(
                m, h, num_cp_streams, base_stream_idx, lc.gate_rank, num_gates, src_multi, cfg.rms_norm_eps
            ),
        )
        ops.append(
            _dispatch_op(
                pso_map["ink2_cross_pass_norm_cat_multi"],
                (m, num_gates, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, src_off),
                    (1, scratch_aid, scratch_layout["cp_n0"]),
                    (2, scratch_aid, scratch_layout["cp_n1"]),
                    (3, scratch_aid, scratch_layout["cp_probs"]),
                    (4, scratch_aid, scratch_layout["cp_cat"]),
                    (5, cm_aid, cm_off),
                ],
                barrier_before=2,
            )
        )
        if m >= 32:
            for g in range(num_gates):
                _gemv(
                    down_key,
                    scratch_aid,
                    scratch_layout["cp_cat"] + g * m * (2 * h) * 2,
                    scratch_aid,
                    scratch_layout["cp_z"] + g * m * lc.gate_rank * 2,
                    lc.gate_rank,
                    2 * h,
                    w_off=g * lc.gate_rank * (2 * h) * 2,
                    out_bf16=True,
                    barrier=2 if g == 0 else 0,
                )
        else:
            ops.append(
                _dispatch_op(
                    pso_map["ink2_cross_pass_down_multi"],
                    ((lc.gate_rank + 3) // 4, (m + 7) // 8, num_gates),
                    (128, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["cp_cat"]),
                        (1, alloc_ids[down_key], 0),
                        (2, scratch_aid, scratch_layout["cp_z"]),
                        (3, cm_aid, cm_off),
                    ],
                    barrier_before=2,
                )
            )
        ops.append(
            _dispatch_op(
                pso_map["ink2_cross_pass_fg_mix_norm_multi"],
                (m, num_gates, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, src_off),
                    (1, scratch_aid, scratch_layout["cp_n0"]),
                    (2, scratch_aid, scratch_layout["cp_n1"]),
                    (3, scratch_aid, scratch_layout["cp_probs"]),
                    (4, scratch_aid, scratch_layout["cp_z"]),
                    (5, alloc_ids[fg_key], 0),
                    (6, alloc_ids[norm_key], 0),
                    (7, scratch_aid, dst_off),
                    (8, cm_aid, cm_off),
                ],
                barrier_before=2,
            )
        )

    for visit, (phys, pass_idx) in enumerate(cfg.visits):
        lp = f"L{phys}"
        is_local = cfg.is_local_physical(phys)

        # Loop core transition at core_start (partial ALWAYS lives in block_bank[num_blocks]!)
        if phys == lc.core_start:
            if pass_idx == 0:
                prelude_num_blocks = num_blocks
                _emit_copy_bank(bank_base, prelude_bank_base, num_blocks + 1, barrier=2)
            else:
                # Extract (s0, s1) from previous pass's last block + partial, route cross-pass, restore prelude
                s0_off = bank_base + (num_blocks - 1) * slot_bytes
                s1_off = bank_base + num_blocks * slot_bytes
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
                _emit_copy_bank(prelude_bank_base, bank_base, num_blocks + 1, barrier=2)

        partial_off = bank_base + num_blocks * slot_bytes
        if visit in tap_idx_map:
            _emit_tap_capture(partial_off, tap_idx_map[visit])

        # block_bank[0..num_blocks] is ALREADY contiguous (*blocks, partial) — zero copy!
        n_src_attn = num_blocks + 1

        # 2. Input streams via attn_res (+ fused 3-gate cross-pass controllers on pass_idx > 0)
        if pass_idx == 0:
            if phys == 0:
                ops.append(
                    _dispatch_op(
                        pso_map["rmsnorm_bf16"],
                        (m, 1, 1),
                        (256, 1, 1),
                        [
                            (0, scratch_aid, partial_off),
                            (1, alloc_ids[f"{lp}.in_norm.0" if is_local else f"{lp}.in_norm.all"], 0),
                            (2, scratch_aid, streams_base),
                            (3, rms_aid, rms_off),
                        ],
                        barrier_before=2,
                    )
                )
                q_in_off = k_in_off = v_in_off = streams_base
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
                            (4, scratch_aid, streams_base),
                            (5, ar_aid, ar_off),
                        ],
                        barrier_before=2,
                    )
                )
                q_in_off = k_in_off = v_in_off = streams_base
            else:
                ar_aid, ar_off = _p(f"ar_{m}_{h}_{n_src_attn}_0_1", _pack_ink2_attn_res_params(m, h, n_src_attn, 0, 1, cfg.rms_norm_eps))
                for si in range(3):
                    ops.append(
                        _dispatch_op(
                            pso_map["ink2_attn_res_mix_bf16"],
                            (m, 1, 1),
                            (256, 1, 1),
                            [
                                (0, scratch_aid, bank_base),
                                (1, zero_bf16_aid, 0),
                                (2, alloc_ids[f"{lp}.attn_res_q.{si}"], 0),
                                (3, alloc_ids[f"{lp}.in_norm.all"], si * h * 4),
                                (4, scratch_aid, streams_base + si * slot_bytes),
                                (5, ar_aid, ar_off),
                            ],
                            barrier_before=2 if si == 0 else 0,
                        )
                    )
                q_in_off, k_in_off, v_in_off = streams_base, streams_base + slot_bytes, streams_base + 2 * slot_bytes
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
                            (4, scratch_aid, cp_src_base),
                            (5, ar_nn_aid, ar_nn_off),
                        ],
                        barrier_before=2,
                    )
                )
                _emit_cross_pass_multi(
                    cp_src_base,
                    streams_base,
                    base_s,
                    3,
                    0,
                    f"{lp}.ctrl.akv.down",
                    f"{lp}.ctrl.akv.fg",
                    f"{lp}.in_norm.0",
                )
            else:
                for si in range(3):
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
                                (4, scratch_aid, cp_src_base + si * slot_bytes),
                                (5, ar_nn_aid, ar_nn_off),
                            ],
                            barrier_before=2 if si == 0 else 0,
                        )
                    )
                _emit_cross_pass_multi(
                    cp_src_base,
                    streams_base,
                    base_s,
                    3,
                    1,
                    f"{lp}.ctrl.akv.down",
                    f"{lp}.ctrl.akv.fg",
                    f"{lp}.in_norm.all",
                )
            q_in_off, k_in_off, v_in_off = streams_base, streams_base + slot_bytes, streams_base + 2 * slot_bytes

        # 3. Attention Q, gate, rel, K, V, sink projections:
        #    - M >= 32: 6 concurrent Apple10 NAX BF16 GEMMs reading from {lp}.attn_qgrkv slices!
        #    - M < 32: fused 6-projection GEMV / small-M kernel (zero decode/spec change!)
        if m >= 32:
            w_qgrkv_key = f"{lp}.attn_qgrkv"
            off_gate_w = q_dim * h * 2
            off_rel_w = (2 * q_dim) * h * 2
            off_k_w = (2 * q_dim + rel_dim) * h * 2
            off_v_w = (2 * q_dim + rel_dim + kv_dim) * h * 2
            off_sink_w = (2 * q_dim + rel_dim + 2 * kv_dim) * h * 2
            _gemv(w_qgrkv_key, scratch_aid, q_in_off, scratch_aid, scratch_layout["q_bf16"], q_dim, h, w_off=0, out_bf16=True, barrier=2)
            _gemv(w_qgrkv_key, scratch_aid, q_in_off, scratch_aid, scratch_layout["gate_bf16"], q_dim, h, w_off=off_gate_w, out_bf16=True, barrier=0)
            _gemv(w_qgrkv_key, scratch_aid, q_in_off, scratch_aid, scratch_layout["rel_bf16"], rel_dim, h, w_off=off_rel_w, out_bf16=True, barrier=0)
            _gemv(w_qgrkv_key, scratch_aid, k_in_off, scratch_aid, scratch_layout["k_raw"], kv_dim, h, w_off=off_k_w, out_bf16=True, barrier=0)
            _gemv(w_qgrkv_key, scratch_aid, v_in_off, scratch_aid, scratch_layout["v_raw"], kv_dim, h, w_off=off_v_w, out_bf16=True, barrier=0)
            _gemv(w_qgrkv_key, scratch_aid, q_in_off, scratch_aid, scratch_layout["sink_f32"], hq, h, w_off=off_sink_w, out_bf16=False, barrier=0)
        else:
            fq_n_tot = 2 * q_dim + rel_dim + 2 * kv_dim + hq
            fq_aid, fq_off = _p(
                f"fqgrkv_{m}_{h}_{q_dim}_{rel_dim}_{kv_dim}_{hq}",
                _pack_ink2_fused_qgrkv_params(m, h, q_dim, q_dim, rel_dim, kv_dim, kv_dim, hq),
            )
            ops.append(
                _dispatch_op(
                    pso_map["ink2_fused_qgrkv_smallm_bf16" if m >= 2 else "ink2_fused_qgrkv_bf16"],
                    ((fq_n_tot + 3) // 4, (m + 7) // 8 if m >= 2 else m, 1),
                    (128, 1, 1),
                    [
                        (0, scratch_aid, q_in_off),
                        (1, scratch_aid, k_in_off),
                        (2, scratch_aid, v_in_off),
                        (3, alloc_ids[f"{lp}.attn_qgrkv"], 0),
                        (4, scratch_aid, scratch_layout["q_bf16"]),
                        (5, scratch_aid, scratch_layout["gate_bf16"]),
                        (6, scratch_aid, scratch_layout["rel_bf16"]),
                        (7, scratch_aid, scratch_layout["k_raw"]),
                        (8, scratch_aid, scratch_layout["v_raw"]),
                        (9, scratch_aid, scratch_layout["sink_f32"]),
                        (10, fq_aid, fq_off),
                    ],
                    barrier_before=2,
                )
            )

        if not is_local:
            _gemv(f"{lp}.k_sconv_dyn", scratch_aid, k_in_off, scratch_aid, scratch_layout["k_dyn_w"], hkv * cfg.sconv_kernel_size, h, barrier=0)
            _gemv(f"{lp}.v_sconv_dyn", scratch_aid, v_in_off, scratch_aid, scratch_layout["v_dyn_w"], hkv * cfg.sconv_kernel_size, h, barrier=0)

        # Fused K/V sconv + Q/K/Rel L2 clip + gainless V norm + KV write (3 ops -> 1 op!)
        # Local visits write to constant circular sliding-window ring `kv.V{visit}.{k,v}`;
        # Global visits write to dynamic paged `KV_PAGES` `kv.global.V{visit}.{k,v}` via `abi.page_block_table`!
        resolved_max_pgs = (
            max(64, math.ceil(cfg.context_limit / cfg.page_tokens))
            if max_pages_per_seq is None
            else int(max_pages_per_seq)
        )
        k_hist_off = sconv_kv_base + visit * per_visit_kv_hist
        v_hist_off = sconv_kv_base + (cfg.num_logical_layers + visit) * per_visit_kv_hist
        k_log_off = visit * log_rows * kv_dim
        v_log_off = (cfg.num_logical_layers + visit) * log_rows * kv_dim
        fkv_aid, fkv_off = _p(
            f"fkv_{m}_{is_local}_{kv_cap}_{resolved_max_pgs}_{k_hist_off}_{v_hist_off}_{k_log_off}_{spec_sconv_mode}",
            _pack_ink2_fused_kv_clip_params(
                m,
                cfg,
                is_local=is_local,
                kv_cap=kv_cap,
                is_dynamic=0 if is_local else 1,
                state_row_bytes=cont_row_bytes,
                k_hist_off=k_hist_off,
                v_hist_off=v_hist_off,
                num_state_rows=num_state_rows,
                k_log_elem_off=k_log_off,
                v_log_elem_off=v_log_off,
                max_pages_per_seq=resolved_max_pgs,
            ),
        )
        ca_aid, ca_off = _p(
            f"ca_{m}_{is_local}_{kv_cap}_{resolved_max_pgs}",
            _pack_ink2_clip_attn_params(
                m,
                cfg,
                is_local=is_local,
                kv_cap=kv_cap,
                max_pages_per_seq=resolved_max_pgs,
            ),
        )
        kv_prefix = f"kv.V{visit}" if is_local else f"kv.global.V{visit}"
        kv_k_aid = alloc_ids[f"{kv_prefix}.k"]
        kv_v_aid = alloc_ids[f"{kv_prefix}.v"]
        if m >= 32 and not spec_sconv_mode:
            # Wave 2B parallel prefill path:
            # 1) Parallel time-tiled K+V sconv (read-only on ContinuationPool)
            # 2) Parallel (Hq, M) Q/K/Rel L2 clip + gainless V norm + KV write
            #    concurrently with race-free K+V ContinuationPool tail-history commit
            # 3) Apple10 NAX FlashAttention (flash_prefill_nax_rel_sink_bf16)
            ops.append(
                _dispatch_op(
                    pso_map["ink2_sconv_prefill_kv_bf16"],
                    ((kv_dim + 255) // 256, (m + 15) // 16, 2),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["k_raw"]),
                        (1, scratch_aid, scratch_layout["v_raw"]),
                        (2, alloc_ids[f"{lp}.k_sconv_st"], 0),
                        (3, alloc_ids[f"{lp}.v_sconv_st"], 0),
                        (4, scratch_aid, scratch_layout["k_dyn_w"]),
                        (5, scratch_aid, scratch_layout["v_dyn_w"]),
                        (6, alloc_ids["abi.input_positions"], 0),
                        (7, alloc_ids["abi.state_slot_ids"], 0),
                        (8, cont_aid, 0),
                        (9, scratch_aid, scratch_layout["k_conv"]),
                        (10, scratch_aid, scratch_layout["v_conv"]),
                        (11, fkv_aid, fkv_off),
                    ],
                    barrier_before=2,
                )
            )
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
                        (10, alloc_ids["abi.page_block_table"], 0),
                    ],
                    barrier_before=2,
                )
            )
            ops.append(
                _dispatch_op(
                    pso_map["ink2_sconv_commit_hist_kv_bf16"],
                    ((kv_dim + 255) // 256, 2, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["k_raw"]),
                        (1, scratch_aid, scratch_layout["v_raw"]),
                        (2, alloc_ids["abi.input_positions"], 0),
                        (3, alloc_ids["abi.state_slot_ids"], 0),
                        (4, cont_aid, 0),
                        (5, fkv_aid, fkv_off),
                    ],
                    barrier_before=0,
                )
            )
            # NOTE: tau log_scaling is ALREADY folded into Q and Rel by ink2_qk_clip_vnorm_kvwrite,
            # so flags = 5 (has_output_gate=1, apply_log_scaling=0, sink_per_token=1) avoids double-tau!
            # num_pages = 0x7FFF_FFFF keeps bounds guard compatible with DynamicSizing.maximum == 0.
            rs_aid, rs_off = _p(
                f"rsnax_{m}_{hq}_{hkv}_{hd}_{cfg.d_rel}_{cfg.rel_extent}_{is_local}_{kv_cap}_{resolved_max_pgs}",
                grain.pack_flash_prefill_rel_sink_params(
                    m=m,
                    num_q_heads=hq,
                    num_kv_heads=hkv,
                    head_dim=hd,
                    d_rel=cfg.d_rel,
                    rel_extent=cfg.rel_extent,
                    is_local=1 if is_local else 0,
                    window_size=cfg.sliding_window_size,
                    kv_cap=kv_cap,
                    page_tokens=cfg.page_tokens,
                    max_pages_per_seq=resolved_max_pgs,
                    num_pages=0x7FFF_FFFF,
                    sm_scale=hd**-0.5,
                    log_alpha=0.0,
                    log_floor=cfg.log_scaling_n_floor,
                    flags=5,
                ),
            )
            ops.append(
                _dispatch_op(
                    pso_map["flash_prefill_nax_rel_sink_bf16"],
                    ((m + 31) // 32, hq, 1),
                    (128, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["q_bf16"]),
                        (1, kv_k_aid, 0),
                        (2, kv_v_aid, 0),
                        (3, scratch_aid, scratch_layout["rel_bf16"]),
                        (4, alloc_ids[f"{lp}.rel_proj"], 0),
                        (5, scratch_aid, scratch_layout["sink_f32"]),
                        (6, scratch_aid, scratch_layout["gate_bf16"]),
                        (7, alloc_ids["abi.input_positions"], 0),
                        (8, alloc_ids["abi.page_block_table"], 0),
                        (9, scratch_aid, scratch_layout["attn_gated"]),
                        (10, rs_aid, rs_off),
                    ],
                    barrier_before=2,
                )
            )
        else:
            ops.append(
                _dispatch_op(
                    pso_map["ink2_sconv_spec_qk_clip_vnorm_kvwrite" if spec_sconv_mode else "ink2_sconv_qk_clip_vnorm_kvwrite"],
                    (hq, 1, 1),
                    (64, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["q_bf16"]),
                        (1, scratch_aid, scratch_layout["k_raw"]),
                        (2, scratch_aid, scratch_layout["v_raw"]),
                        (3, scratch_aid, scratch_layout["rel_bf16"]),
                        (4, alloc_ids[f"{lp}.q_clip_scale"], 0),
                        (5, alloc_ids[f"{lp}.rel_clip_scale"], 0),
                        (6, alloc_ids[f"{lp}.k_sconv_st"], 0),
                        (7, alloc_ids[f"{lp}.v_sconv_st"], 0),
                        (8, scratch_aid, scratch_layout["k_dyn_w"]),
                        (9, scratch_aid, scratch_layout["v_dyn_w"]),
                        (10, alloc_ids["abi.input_positions"], 0),
                        (11, alloc_ids["abi.state_slot_ids"], 0),
                        (12, cont_aid, 0),
                        (13, scratch_aid if spec_sconv_mode else zero_bf16_aid, scratch_layout["spec_sconv_log"] if spec_sconv_mode else 0),
                        (14, kv_k_aid, 0),
                        (15, kv_v_aid, 0),
                        (16, fkv_aid, fkv_off),
                        (17, alloc_ids["abi.page_block_table"], 0),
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
                        (10, alloc_ids["abi.page_block_table"], 0),
                    ],
                    barrier_before=2,
                )
            )
        _gemv(f"{lp}.wo_ud", scratch_aid, scratch_layout["attn_gated"], scratch_aid, scratch_layout["attn_raw"], h, q_dim, barrier=2)

        # On boundary visits, write attn_sconv DIRECTLY to block_bank[num_blocks + 1] (zero copy!)
        at_boundary = (phys % cfg.n_layers_per_attn_res_block) == 0
        attn_out_off = (bank_base + (num_blocks + 1) * slot_bytes) if at_boundary else scratch_layout["attn_out"]
        attn_hist_off = sconv_st_base + visit * per_visit_st_hist
        _emit_sconv(
            tag="a",
            x_off=scratch_layout["attn_raw"],
            static_w_key=f"{lp}.attn_sconv",
            dyn_w_aid=zero_bf16_aid,
            dyn_w_off=0,
            out_off=attn_out_off,
            channels=h,
            is_dyn=0,
            kv_heads=1,
            hist_off=attn_hist_off,
            log_elem_off=kv_log_total_elems + visit * log_rows * h,
            barrier=2,
        )

        # 4. MLP input via attn_res (+ fused cross-pass mlp gate on pass_idx > 0)
        if at_boundary:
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
                        (1, scratch_aid, attn_out_off),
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
                        (1, scratch_aid, attn_out_off),
                        (2, alloc_ids[f"{lp}.mlp_res_q"], 0),
                        (3, zero_f32_aid, 0),
                        (4, scratch_aid, scratch_layout["mlp_raw"]),
                        (5, ar_m0_aid, ar_m0_off),
                    ],
                    barrier_before=2,
                )
            )
            _emit_cross_pass_multi(
                scratch_layout["mlp_raw"],
                scratch_layout["mlp_in"],
                4 * (phys - lc.core_start) + 3,
                1,
                0,
                f"{lp}.ctrl.mlp.down",
                f"{lp}.ctrl.mlp.fg",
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
                    (5, alloc_ids["abi.input_positions"], 0),
                ],
                barrier_before=2,
            )
        )
        is_nvfp4_layer = expert_mode == "nvfp4" and f"{lp}.w13.p" in alloc_ids
        is_mxfp8_layer = (not is_nvfp4_layer) and (f"{lp}.w13.fp8" in alloc_ids)
        use_w2a_grouped_nax = (m >= 32) and (is_nvfp4_layer or is_mxfp8_layer)
        use_grouped_moe = (m >= 2) and (not use_w2a_grouped_nax)
        if use_w2a_grouped_nax:
            avg_tok = (m * top_k) // max(1, e_cnt)
            if is_mxfp8_layer:
                tile_m = 64
                bits_w = 8
                sc13 = k_pad_w13 // 32
                sc2 = k_pad_w2 // 32
                ep_w13 = "moe_mxfp8_w8a16_grouped_nax_w13_swiglu_bf16"
                ep_w2 = "moe_mxfp8_w8a16_grouped_nax_bf16"
            else:
                tile_m = 16 if avg_tok <= 8 else (32 if avg_tok <= 24 else 64)
                bits_w = 4
                sc13 = k_pad_w13 // 16
                sc2 = k_pad_w2 // 16
                if tile_m <= 16:
                    ep_w13 = "moe_nvfp4_w4a16_grouped_nax_w13_swiglu_tm16_bf16"
                    ep_w2 = "moe_nvfp4_w4a16_grouped_nax_tm16_bf16"
                elif tile_m <= 32:
                    ep_w13 = "moe_nvfp4_w4a16_grouped_nax_w13_swiglu_tm32_bf16"
                    ep_w2 = "moe_nvfp4_w4a16_grouped_nax_tm32_bf16"
                else:
                    ep_w13 = "moe_nvfp4_w4a16_grouped_nax_w13_swiglu_bf16"
                    ep_w2 = "moe_nvfp4_w4a16_grouped_nax_bf16"
            max_tiles = ((m * top_k + tile_m - 1) // tile_m) + e_cnt
            psort_aid, psort_off = _p(
                f"mg_sort_{m}_{i_dim}_{h}_{e_cnt}_{top_k}_{tile_m}_{k_pad_w13}_{bits_w}",
                grain.pack_moe_grouped_nax_params(
                    m=m,
                    n=2 * i_dim,
                    k=h,
                    num_experts=e_cnt,
                    top_k=top_k,
                    tile_m=tile_m,
                    max_tiles=max_tiles,
                    a_stride=h,
                    b_stride=k_pad_w13,
                    b_scale_stride=sc13,
                    c_stride=i_dim,
                    a_indexed_by_token=1,
                    s2_per_half=0,
                    act_mode=2,
                    gate_softcap=cfg.mlp_gate_softcap,
                    up_softcap=cfg.mlp_up_softcap,
                    bits=bits_w,
                ),
            )
            pw13_aid, pw13_off = _p(
                f"mg_w13_{m}_{i_dim}_{h}_{e_cnt}_{top_k}_{tile_m}_{k_pad_w13}_{bits_w}",
                grain.pack_moe_grouped_nax_params(
                    m=m,
                    n=2 * i_dim,
                    k=h,
                    num_experts=e_cnt,
                    top_k=top_k,
                    tile_m=tile_m,
                    max_tiles=max_tiles,
                    a_stride=h,
                    b_stride=k_pad_w13,
                    b_scale_stride=sc13,
                    c_stride=i_dim,
                    a_indexed_by_token=3,  # write-sorted contiguous Mid (zero gather for w2!)
                    s2_per_half=0,
                    act_mode=2,  # Inkling-2 SiTU with gate/up softcaps!
                    gate_softcap=cfg.mlp_gate_softcap,
                    up_softcap=cfg.mlp_up_softcap,
                    bits=bits_w,
                ),
            )
            pw2_aid, pw2_off = _p(
                f"mg_w2_{m}_{h}_{i_dim}_{e_cnt}_{top_k}_{tile_m}_{k_pad_w2}_{bits_w}",
                grain.pack_moe_grouped_nax_params(
                    m=m,
                    n=h,
                    k=i_dim,
                    num_experts=e_cnt,
                    top_k=top_k,
                    tile_m=tile_m,
                    max_tiles=max_tiles,
                    a_stride=i_dim,
                    b_stride=k_pad_w2,
                    b_scale_stride=sc2,
                    c_stride=h,
                    a_indexed_by_token=2,  # read presorted Mid -> scatter C_out[slot]
                    s2_per_half=0,
                    act_mode=0,
                    gate_softcap=0.0,
                    up_softcap=0.0,
                    bits=bits_w,
                ),
            )
            pred_aid, pred_off = _p(
                f"mg_red_{m}_{h}_{i_dim}_{e_cnt}_{top_k}_{tile_m}_{k_pad_w2}_{bits_w}",
                grain.pack_moe_grouped_nax_params(
                    m=m,
                    n=h,
                    k=i_dim,
                    num_experts=e_cnt,
                    top_k=top_k,
                    tile_m=tile_m,
                    max_tiles=max_tiles,
                    a_stride=h,
                    b_stride=k_pad_w2,
                    b_scale_stride=sc2,
                    c_stride=h,
                    a_indexed_by_token=0,
                    s2_per_half=0,
                    act_mode=0,  # weighted by topk_weights[slot]
                    gate_softcap=0.0,
                    up_softcap=0.0,
                    bits=bits_w,
                ),
            )
            ops.append(
                _dispatch_op(
                    pso_map["moe_sort_tokens_by_expert"],
                    (1, 1, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["moe_ids"]),
                        (1, scratch_aid, scratch_layout["moe_sort_counts"]),
                        (2, scratch_aid, scratch_layout["moe_sort_offsets"]),
                        (3, scratch_aid, scratch_layout["moe_sorted_slots"]),
                        (4, scratch_aid, scratch_layout["moe_tile_eid"]),
                        (5, scratch_aid, scratch_layout["moe_tile_start"]),
                        (6, scratch_aid, scratch_layout["moe_tile_cnt"]),
                        (7, scratch_aid, scratch_layout["moe_num_active_tiles"]),
                        (8, psort_aid, psort_off),
                    ],
                    barrier_before=2,
                )
            )
            ops.append(
                _dispatch_op(
                    pso_map["moe_gather_sorted_a_bf16"],
                    ((h + 1023) // 1024, m * top_k, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["mlp_in"]),
                        (1, scratch_aid, scratch_layout["moe_sorted_slots"]),
                        (2, scratch_aid, scratch_layout["moe_sort_offsets"]),
                        (3, scratch_aid, scratch_layout["moe_a_sorted"]),
                        (4, psort_aid, psort_off),
                    ],
                    barrier_before=2,
                )
            )
            if is_mxfp8_layer:
                ops.append(
                    _dispatch_op(
                        pso_map[ep_w13],
                        ((2 * i_dim + 63) // 64, max_tiles, 1),
                        (128, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["moe_a_sorted"]),
                            (1, alloc_ids[f"{lp}.w13.fp8"], 0),
                            (2, alloc_ids[f"{lp}.w13.ue8m0"], 0),
                            (3, scratch_aid, scratch_layout["moe_sorted_slots"]),
                            (4, scratch_aid, scratch_layout["moe_sort_offsets"]),
                            (5, scratch_aid, scratch_layout["moe_tile_eid"]),
                            (6, scratch_aid, scratch_layout["moe_tile_start"]),
                            (7, scratch_aid, scratch_layout["moe_tile_cnt"]),
                            (8, scratch_aid, scratch_layout["moe_num_active_tiles"]),
                            (9, scratch_aid, scratch_layout["moe_act"]),
                            (10, pw13_aid, pw13_off),
                        ],
                        barrier_before=2,
                    )
                )
                ops.append(
                    _dispatch_op(
                        pso_map[ep_w2],
                        ((h + 63) // 64, max_tiles, 1),
                        (128, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["moe_act"]),
                            (1, alloc_ids[f"{lp}.w2.fp8"], 0),
                            (2, alloc_ids[f"{lp}.w2.ue8m0"], 0),
                            (3, scratch_aid, scratch_layout["moe_sorted_slots"]),
                            (4, scratch_aid, scratch_layout["moe_sort_offsets"]),
                            (5, scratch_aid, scratch_layout["moe_tile_eid"]),
                            (6, scratch_aid, scratch_layout["moe_tile_start"]),
                            (7, scratch_aid, scratch_layout["moe_tile_cnt"]),
                            (8, scratch_aid, scratch_layout["moe_num_active_tiles"]),
                            (9, scratch_aid, scratch_layout["moe_w2_out"]),
                            (10, pw2_aid, pw2_off),
                        ],
                        barrier_before=2,
                    )
                )
            else:
                ops.append(
                    _dispatch_op(
                        pso_map[ep_w13],
                        ((2 * i_dim + 63) // 64, max_tiles, 1),
                        (128, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["moe_a_sorted"]),
                            (1, alloc_ids[f"{lp}.w13.p"], 0),
                            (2, alloc_ids[f"{lp}.w13.s"], 0),
                            (3, alloc_ids[f"{lp}.w13.o"], 0),
                            (4, scratch_aid, scratch_layout["moe_sorted_slots"]),
                            (5, scratch_aid, scratch_layout["moe_sort_offsets"]),
                            (6, scratch_aid, scratch_layout["moe_tile_eid"]),
                            (7, scratch_aid, scratch_layout["moe_tile_start"]),
                            (8, scratch_aid, scratch_layout["moe_tile_cnt"]),
                            (9, scratch_aid, scratch_layout["moe_num_active_tiles"]),
                            (10, scratch_aid, scratch_layout["moe_act"]),
                            (11, pw13_aid, pw13_off),
                        ],
                        barrier_before=2,
                    )
                )
                ops.append(
                    _dispatch_op(
                        pso_map[ep_w2],
                        ((h + 63) // 64, max_tiles, 1),
                        (128, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["moe_act"]),
                            (1, alloc_ids[f"{lp}.w2.p"], 0),
                            (2, alloc_ids[f"{lp}.w2.s"], 0),
                            (3, alloc_ids[f"{lp}.w2.o"], 0),
                            (4, scratch_aid, scratch_layout["moe_sorted_slots"]),
                            (5, scratch_aid, scratch_layout["moe_sort_offsets"]),
                            (6, scratch_aid, scratch_layout["moe_tile_eid"]),
                            (7, scratch_aid, scratch_layout["moe_tile_start"]),
                            (8, scratch_aid, scratch_layout["moe_tile_cnt"]),
                            (9, scratch_aid, scratch_layout["moe_num_active_tiles"]),
                            (10, scratch_aid, scratch_layout["moe_w2_out"]),
                            (11, pw2_aid, pw2_off),
                        ],
                        barrier_before=2,
                    )
                )
            ops.append(
                _dispatch_op(
                    pso_map["moe_weighted_scatter_reduce_bf16"],
                    ((h + 255) // 256, m, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["moe_w2_out"]),
                        (1, scratch_aid, scratch_layout["moe_ids"]),
                        (2, scratch_aid, scratch_layout["moe_weights"]),
                        (3, scratch_aid, scratch_layout["mlp_raw"]),
                        (4, pred_aid, pred_off),
                    ],
                    barrier_before=2,
                )
            )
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
        if use_w2a_grouped_nax:
            pass
        elif expert_mode == "nvfp4" and f"{lp}.w13.p" in alloc_ids:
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
                        ((h + 7) // 8, m * top_k, 1),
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
                        ((i_dim + 1) // 2, m * top_k, 1),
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
                        ((h + 7) // 8, m * top_k, 1),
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
                        ((i_dim + 1) // 2, m * top_k, 1),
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

        # 6. Fused post-MoE mlp_sconv + residual block update directly into block_bank[new_num_blocks]!
        mlp_hist_off = sconv_st_base + (cfg.num_logical_layers + visit) * per_visit_st_hist
        mlp_log_off = kv_log_total_elems + (cfg.num_logical_layers + visit) * log_rows * h
        if at_boundary:
            # block_bank[num_blocks] already holds old `partial`; block_bank[num_blocks + 1] holds `attn_out`!
            next_partial_off = bank_base + (num_blocks + 1) * slot_bytes
            _emit_sconv_add(
                x_off=scratch_layout["mlp_raw"],
                static_w_key=f"{lp}.mlp_sconv",
                add0_off=next_partial_off,
                add1_off=next_partial_off,
                n_add=1,
                dst_off=next_partial_off,
                hist_off=mlp_hist_off,
                log_elem_off=mlp_log_off,
                barrier=2,
            )
            num_blocks += 1
        else:
            _emit_sconv_add(
                x_off=scratch_layout["mlp_raw"],
                static_w_key=f"{lp}.mlp_sconv",
                add0_off=partial_off,
                add1_off=attn_out_off,
                n_add=2,
                dst_off=partial_off,
                hist_off=mlp_hist_off,
                log_elem_off=mlp_log_off,
                barrier=2,
            )

    # 7. Final output attn_res + final_norm + unembed + softcap(30.0) + unpadded_vocab mask
    # block_bank[0..num_blocks] ALREADY holds (*blocks, partial) — zero copy!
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
                norm_chunks: list[bytes] = []
                for nname in ("q_input_norm", "k_input_norm", "v_input_norm"):
                    arr = _get_np(f"{sp}.{nname}.weight")
                    f32 = (arr.astype(np.uint32) << np.uint32(16)).view(np.float32) if arr.dtype == np.uint16 else arr.astype(np.float32, copy=False)
                    norm_chunks.append(np.ascontiguousarray(f32, dtype=np.float32).tobytes())
                norm_all_raw = b"".join(norm_chunks)
                add_persistent_fn(f"{lp}.in_norm.all", norm_all_raw)
                total_bytes += len(norm_all_raw)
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

            # Concatenate (wq_du, gate_attn, wr_du, wk_dv, wv_dv, attn_sink) -> single fused attn_qgrkv!
            qgrkv_chunks: list[bytes] = []
            for src_n in (
                "attn.wq_du.weight",
                "attn.gate_attn.weight",
                "attn.wr_du.weight",
                "attn.wk_dv.weight",
                "attn.wv_dv.weight",
                "attn.attn_sink_proj.weight",
            ):
                arr = _get_np(f"{sp}.{src_n}")
                qgrkv_chunks.append(
                    np.ascontiguousarray(arr, dtype=np.uint16).tobytes() if arr.dtype == np.uint16 else f32_to_bf16_u16(arr).tobytes()
                )
            qgrkv_raw = b"".join(qgrkv_chunks)
            add_persistent_fn(f"{lp}.attn_qgrkv", qgrkv_raw)
            total_bytes += len(qgrkv_raw)
            del qgrkv_chunks, qgrkv_raw

            for dst_n, src_n in (
                ("wo_ud", "attn.wo_ud.weight"),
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
                def _bf16_bytes(k_str: str) -> bytes:
                    a = _get_np(k_str)
                    return np.ascontiguousarray(a, dtype=np.uint16).tobytes() if a.dtype == np.uint16 else f32_to_bf16_u16(a).tobytes()

                akv_down_raw = b"".join(_bf16_bytes(f"{sp}.controllers.{s}.down_weight") for s in ("attn", "k", "v"))
                akv_fg_raw = b"".join(
                    _bf16_bytes(f"{sp}.controllers.{s}.{w}_weight") for s in ("attn", "k", "v") for w in ("forget", "gain")
                )
                mlp_down_raw = _bf16_bytes(f"{sp}.controllers.mlp.down_weight")
                mlp_fg_raw = _bf16_bytes(f"{sp}.controllers.mlp.forget_weight") + _bf16_bytes(f"{sp}.controllers.mlp.gain_weight")
                for cname_k, raw_c in (
                    (f"{lp}.ctrl.akv.down", akv_down_raw),
                    (f"{lp}.ctrl.akv.fg", akv_fg_raw),
                    (f"{lp}.ctrl.mlp.down", mlp_down_raw),
                    (f"{lp}.ctrl.mlp.fg", mlp_fg_raw),
                ):
                    add_persistent_fn(cname_k, raw_c)
                    total_bytes += len(raw_c)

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
        pso_name, grid, g_mode = _select_ink2_bf16_gemm_dispatch(rows, n_out, k_in, out_bf16=True)
        gp_aid, gp_off = _p(
            f"dctx_{rows}_{n_out}_{k_in}_{g_mode}",
            _pack_ink2_gemm_params(rows, n_out, k_in, k_in, k_in, n_out, mode=g_mode),
        )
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
        pso_name, grid, g_mode = _select_ink2_bf16_gemm_dispatch(rows, n_out, k_in, out_bf16=out_bf16)
        gp_aid, gp_off = _p(
            f"dfg_{rows}_{n_out}_{k_in}_{g_mode}",
            _pack_ink2_gemm_params(rows, n_out, k_in, k_in, k_in, n_out, mode=g_mode),
        )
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

    sel_num_tiles = 16
    sel_aid, sel_off = _p(
        f"df2_sel_{k_drafts}_{v_size}_{cfg.unpadded_vocab_size}_{df_cfg.selector_rank}_{df_cfg.selector_top_k}_{sel_num_tiles}",
        _pack_ink2_df2_select_params(
            k=k_drafts,
            v=v_size,
            valid_v=cfg.unpadded_vocab_size,
            selector_rank=df_cfg.selector_rank,
            selector_top_k=df_cfg.selector_top_k,
            softcap=df_cfg.final_logit_softcapping,
            softcap_after_corr=1 if df_cfg.selector_softcap_mode == "after_correction" else 0,
            num_tiles=sel_num_tiles,
        ),
    )
    ops.append(
        _dispatch_op(
            pso_map["ink2_dflash2_selector_topk_tile_f32"],
            (sel_num_tiles, k_drafts, 1),
            (128, 1, 1),
            [
                (0, scratch_aid, scratch_layout["draft_logits_f32"]),
                (1, scratch_aid, scratch_layout["draft_sel_stage1_vals"]),
                (2, scratch_aid, scratch_layout["draft_sel_stage1_ids"]),
                (3, sel_aid, sel_off),
            ],
            barrier_before=2,
        )
    )
    ops.append(
        _dispatch_op(
            pso_map["ink2_dflash2_select_drafts_f32"],
            (1, 1, 1),
            (256, 1, 1),
            [
                (0, scratch_aid, scratch_layout["draft_sel_stage1_vals"]),
                (1, scratch_aid, scratch_layout["draft_sel_stage1_ids"]),
                (2, scratch_aid, scratch_layout["draft_sel_feats_f32"]),
                (3, alloc_ids["draft.df.pred_cb"], 0),
                (4, alloc_ids["draft.df.succ_cb"], 0),
                (5, alloc_ids["ring.draft_counts"], 0),
                (6, alloc_ids["ring.base_positions"], 0),
                (7, alloc_ids["ring.verify_params"], 0),
                (8, alloc_ids["abi.input_token_ids"], 0),
                (9, alloc_ids["abi.input_positions"], 0),
                (10, alloc_ids["ring.draft_tokens"], 0),
                (11, alloc_ids["ring.draft_probs"], 0),
                (12, sel_aid, sel_off),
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
        pso_name, grid, g_mode = _select_ink2_bf16_gemm_dispatch(rows, n_out, k_in, out_bf16=out_bf16)
        gp_aid, gp_off = _p(
            f"mtpg_{rows}_{n_out}_{k_in}_{g_mode}",
            _pack_ink2_gemm_params(rows, n_out, k_in, k_in, k_in, n_out, mode=g_mode),
        )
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
            max_pages_per_seq=max_pages_per_seq,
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
    prefill_buckets: tuple[int, ...] | None = None,
    context_limit: int | None = None,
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
        resolved_ckpt_ctx = (
            int(context_limit)
            if context_limit is not None
            else (config.context_limit if config is not None else None)
        )
        v_ckpt = validate_inkling2_mini_checkpoint(
            real_ckpt,
            require_shards_present=True,
            context_limit=resolved_ckpt_ctx,
        )
        cfg = v_ckpt.config if config is None else (
            replace(config, context_limit=int(context_limit))
            if (context_limit is not None and int(context_limit) != config.context_limit)
            else config
        )
        if spec_mode == "dflash2":
            if draft_ckpt is None:
                raise ValueError(
                    "speculative_method='dflash2' with checkpoint_dir requires draft_checkpoint_dir"
                )
            validate_inkling2_dflash2_checkpoint(draft_ckpt, target_config=cfg)
        tokenizer_bytes, chat_template_bytes = load_hf_frontend_assets(real_ckpt, cfg.vocab_size)
    else:
        cfg = make_seeded_inkling2_smoke_config() if config is None else config
        if context_limit is not None and int(context_limit) != cfg.context_limit:
            cfg = replace(
                cfg,
                context_limit=int(context_limit),
                model_max_length=max(cfg.model_max_length, int(context_limit)),
            )
        tokenizer_bytes = _build_default_tokenizer_json(cfg.vocab_size)
        chat_template_bytes = DEFAULT_CHAT_TEMPLATE_JINJA

    # Local sliding-window layers stay constant-memory regardless of context_limit (circular ring).
    # Global layers (visits 5, 11, 17, 23, 29, 35, 41, 47) use dynamic paged KV_PAGES (maximum=0).
    if kv_cap is not None:
        local_kv_cap = int(kv_cap)
        resolved_kv_cap = int(kv_cap)
    elif real_ckpt is not None:
        local_kv_cap = max(cfg.sliding_window_size + RUNG3_VERIFY_WIDTH, cfg.ring_verify_layout.local_ring_tokens)
        resolved_kv_cap = 2048
    else:
        local_kv_cap = max(cfg.sliding_window_size + RUNG3_VERIFY_WIDTH, 128)
        resolved_kv_cap = local_kv_cap
    resolved_max_scratch = (2048 if real_ckpt is not None else 16) if max_scratch_tokens is None else int(max_scratch_tokens)
    if prefill_buckets is not None:
        resolved_prefill_buckets = tuple(sorted({int(b) for b in prefill_buckets if int(b) > 0}))
        if not resolved_prefill_buckets:
            raise ValueError("prefill_buckets must contain at least one positive integer")
        resolved_max_scratch = max(resolved_max_scratch, max(resolved_prefill_buckets))
    elif resolved_max_scratch >= 32:
        ladder = [b for b in (32, 128, 512, 2048) if b <= resolved_max_scratch]
        if resolved_max_scratch not in ladder:
            ladder.append(resolved_max_scratch)
        resolved_prefill_buckets = tuple(ladder)
    else:
        resolved_prefill_buckets = (resolved_max_scratch,)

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
            if cfg.is_local_physical(l_idx):
                raw = np.ascontiguousarray(lw.input_norms[0].detach().cpu().numpy(), dtype=np.float32).tobytes()
                _add_persistent(f"{lp}.in_norm.0", raw)
                total_weight_bytes += len(raw)
            else:
                norm_all_raw = b"".join(
                    np.ascontiguousarray(nt.detach().cpu().numpy(), dtype=np.float32).tobytes()
                    for nt in lw.input_norms[:3]
                )
                _add_persistent(f"{lp}.in_norm.all", norm_all_raw)
                total_weight_bytes += len(norm_all_raw)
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
            qgrkv_raw = b"".join(
                f32_to_bf16_u16(t.detach().cpu().numpy()).tobytes()
                for t in (lw.wq_du, lw.gate_attn, lw.wr_du, lw.wk_dv, lw.wv_dv, lw.attn_sink_proj)
            )
            _add_persistent(f"{lp}.attn_qgrkv", qgrkv_raw)
            total_weight_bytes += len(qgrkv_raw)
            for dst_n, t in (
                ("wo_ud", lw.wo_ud),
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
                c_akv = (lw.controllers.attn, lw.controllers.k, lw.controllers.v)
                akv_down_raw = b"".join(f32_to_bf16_u16(g_obj.down_weight.detach().cpu().numpy()).tobytes() for g_obj in c_akv)
                akv_fg_raw = b"".join(
                    f32_to_bf16_u16(gt.detach().cpu().numpy()).tobytes()
                    for g_obj in c_akv
                    for gt in (g_obj.forget_weight, g_obj.gain_weight)
                )
                mlp_down_raw = f32_to_bf16_u16(lw.controllers.mlp.down_weight.detach().cpu().numpy()).tobytes()
                mlp_fg_raw = (
                    f32_to_bf16_u16(lw.controllers.mlp.forget_weight.detach().cpu().numpy()).tobytes()
                    + f32_to_bf16_u16(lw.controllers.mlp.gain_weight.detach().cpu().numpy()).tobytes()
                )
                for cname_k, raw_c in (
                    (f"{lp}.ctrl.akv.down", akv_down_raw),
                    (f"{lp}.ctrl.akv.fg", akv_fg_raw),
                    (f"{lp}.ctrl.mlp.down", mlp_down_raw),
                    (f"{lp}.ctrl.mlp.fg", mlp_fg_raw),
                ):
                    _add_persistent(cname_k, raw_c)
                    total_weight_bytes += len(raw_c)

            if expert_mode == "nvfp4":
                w13_cat = (
                    torch.stack((lw.w13_gate, lw.w13_up), dim=2)
                    .reshape(cfg.n_routed_experts, 2 * cfg.intermediate_size, cfg.hidden_size)
                    .detach()
                    .cpu()
                    .numpy()
                )
                if l_idx in cfg.mxfp8_expert_layers:
                    p13, s13, k13_pad = _pack_mxfp8_experts_3d(w13_cat)
                    p2, s2, k2_pad = _pack_mxfp8_experts_3d(lw.w2_down.detach().cpu().numpy())
                    _add_persistent(f"{lp}.w13.fp8", p13.tobytes())
                    _add_persistent(f"{lp}.w13.ue8m0", s13.tobytes())
                    _add_persistent(f"{lp}.w2.fp8", p2.tobytes())
                    _add_persistent(f"{lp}.w2.ue8m0", s2.tobytes())
                    expert_meta[lp] = (k13_pad, k2_pad)
                    total_weight_bytes += p13.nbytes + s13.nbytes + p2.nbytes + s2.nbytes
                else:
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
    stride_quantum = max(16, 64 // min(lane_cap, 64))
    req_pages = math.ceil(cfg.context_limit / cfg.page_tokens)
    max_pages_per_seq = align_up(max(64, req_pages), stride_quantum)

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
    prefill_cap = min(resolved_max_scratch, max_m_cap)
    direct_prefill_m = min(prefill_cap, 32) if real_ckpt is not None else prefill_cap
    logits_rows = max(direct_prefill_m, RUNG3_VERIFY_WIDTH, lane_cap)
    _add_retained("abi.logits_out", logits_rows * cfg.vocab_size * 4)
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
        cfg, max_m=max_m_cap, speculative_method=spec_mode, expert_mode=expert_mode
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

    # Local sliding-window circular ring KV caches (constant memory regardless of context_limit!).
    # Global visits use dynamic paged KV_PAGES (`kv.global.V{gv}.{k,v}`) directly — zero duplicate storage!
    kv_local_visit_bytes = align_up(local_kv_cap * cfg.kv_proj_out_features * 2, INGOT_PAGE_ALIGN_BYTES)
    for v_idx in cfg.local_visit_indices:
        _add_retained(f"kv.V{v_idx}.k", kv_local_visit_bytes, alignment=INGOT_PAGE_ALIGN_BYTES)
        _add_retained(f"kv.V{v_idx}.v", kv_local_visit_bytes, alignment=INGOT_PAGE_ALIGN_BYTES)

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
                        "maximum": 0,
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

    tap_ids: tuple[int, ...] = (
        cfg.dflash2_config.target_layer_ids
        if spec_mode == "dflash2"
        else (cfg.mtp_config.target_layer_ids if spec_mode == "mtp" else ())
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

    # 1 & 2. Multi-bucket Encoder-only Prefill & TerminalPrefill (e.g. 32 / 128 / 512 / 2048)
    programs_serialized: list[dict[str, Any]] = []
    graphs_contract: list[dict[str, Any]] = []

    for bucket_m in resolved_prefill_buckets:
        fsp_b_off = param_arena.add(
            f"fsp_pre_{bucket_m}",
            _pack_ink2_forge_step_params(
                b=1, c=lane_cap, t=t_cap, vocab_size=cfg.vocab_size, valid_vocab_size=cfg.unpadded_vocab_size,
                page_tokens=cfg.page_tokens, max_pages_per_seq=max_pages_per_seq, token_cap=bucket_m,
                max_generated=64, eos_token_id=cfg.eos_token_id, draft_tokens=0, ring_entries=cfg.ring_entries,
                temperature=INKLING2_MINI_DEFAULT_SAMPLING.temperature, top_p=INKLING2_MINI_DEFAULT_SAMPLING.top_p,
                top_k=min(INKLING2_MINI_DEFAULT_SAMPLING.top_k, cfg.unpadded_vocab_size),
            ),
        )
        prep_b_op = _dispatch_op(
            pso_map["ink2_prepare_prefill_step"],
            ((bucket_m + 255) // 256, 1, 1),
            (min(bucket_m, 256), 1, 1),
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
                (15, param_aid, fsp_b_off),
            ],
            barrier_before=0,
        )
        prefill_b_ops: list[dict[str, Any]] = [prep_b_op]
        prefill_b_ops.extend(
            _build_inkling2_forward_ops(
                cfg=cfg, m=bucket_m, alloc_ids=alloc_ids, param_arena=param_arena, pso_map=pso_map,
                scratch_layout=scratch_layout, cont_row_bytes=cont_spec.row_bytes, num_state_rows=num_state_rows,
                kv_cap=local_kv_cap, max_pages_per_seq=max_pages_per_seq, expert_mode=expert_mode,
                expert_meta=expert_meta, include_lm_head=False, first_op_barrier=2,
                tap_layer_ids=tap_ids, tap_capture_mode="all_rows_and_last" if tap_ids else "none",
            )
        )
        if spec_mode in ("mtp", "dflash2"):
            prefill_b_ops.extend(
                _build_inkling2_draft_ctx_write_ops(
                    spec_mode=spec_mode,
                    m=bucket_m,
                    cfg=cfg,
                    alloc_ids=alloc_ids,
                    param_arena=param_arena,
                    pso_map=pso_map,
                    scratch_layout=scratch_layout,
                    draft_kv_caps=draft_kv_caps,
                    use_accepted_count=False,
                )
            )
        prefill_b_ops.append(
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
                    (7, param_aid, fsp_b_off),
                ],
                barrier_before=2,
            )
        )

        term_b_ops: list[dict[str, Any]] = [prep_b_op]
        term_b_ops.extend(
            _build_inkling2_forward_ops(
                cfg=cfg, m=bucket_m, alloc_ids=alloc_ids, param_arena=param_arena, pso_map=pso_map,
                scratch_layout=scratch_layout, cont_row_bytes=cont_spec.row_bytes, num_state_rows=num_state_rows,
                kv_cap=local_kv_cap, max_pages_per_seq=max_pages_per_seq, expert_mode=expert_mode,
                expert_meta=expert_meta, include_lm_head=True,
                terminal_gather_last_row=True, first_op_barrier=2,
                tap_layer_ids=tap_ids, tap_capture_mode="all_rows_and_last" if tap_ids else "none",
            )
        )
        if spec_mode in ("mtp", "dflash2"):
            term_b_ops.extend(
                _build_inkling2_draft_ctx_write_ops(
                    spec_mode=spec_mode,
                    m=bucket_m,
                    cfg=cfg,
                    alloc_ids=alloc_ids,
                    param_arena=param_arena,
                    pso_map=pso_map,
                    scratch_layout=scratch_layout,
                    draft_kv_caps=draft_kv_caps,
                    use_accepted_count=False,
                )
            )
        _emit_sample_and_finalize(term_b_ops, fsp_b_off)

        programs_serialized.append({"name": f"prefill_{bucket_m}", "ops": prefill_b_ops})
        programs_serialized.append({"name": f"terminal_prefill_{bucket_m}", "ops": term_b_ops})
        graphs_contract.append(
            {
                "name": f"prefill_{bucket_m}",
                "kind": "prefill",
                "batch_capacity": 1,
                "token_capacity": bucket_m,
                "prefill_capacity": bucket_m,
                "packed_token_capacity": bucket_m,
                "state_rows_per_request": 1,
                "inputs": _live_inputs(is_prefill=True),
            }
        )
        graphs_contract.append(
            {
                "name": f"terminal_prefill_{bucket_m}",
                "kind": "terminal_prefill",
                "batch_capacity": 1,
                "token_capacity": bucket_m,
                "prefill_capacity": bucket_m,
                "packed_token_capacity": bucket_m,
                "state_rows_per_request": 1,
                "inputs": _live_inputs(is_prefill=True),
            }
        )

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
            kv_cap=local_kv_cap, max_pages_per_seq=max_pages_per_seq, expert_mode=expert_mode,
            expert_meta=expert_meta, include_lm_head=True, first_op_barrier=2,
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
        cfg=cfg, m=direct_prefill_m, alloc_ids=alloc_ids, param_arena=param_arena, pso_map=pso_map,
        scratch_layout=scratch_layout, cont_row_bytes=cont_spec.row_bytes, num_state_rows=num_state_rows,
        kv_cap=local_kv_cap, max_pages_per_seq=max_pages_per_seq, expert_mode=expert_mode,
        expert_meta=expert_meta, include_lm_head=True, first_op_barrier=0,
    )
    direct_decode_ops = _build_inkling2_forward_ops(
        cfg=cfg, m=1, alloc_ids=alloc_ids, param_arena=param_arena, pso_map=pso_map,
        scratch_layout=scratch_layout, cont_row_bytes=cont_spec.row_bytes, num_state_rows=num_state_rows,
        kv_cap=local_kv_cap, max_pages_per_seq=max_pages_per_seq, expert_mode=expert_mode,
        expert_meta=expert_meta, include_lm_head=True, first_op_barrier=0,
    )

    programs_serialized.extend(
        [
            {"name": "decode_b1", "ops": decode_b1_ops},
            {"name": "direct_prefill", "ops": direct_prefill_ops},
            {"name": "direct_decode", "ops": direct_decode_ops},
        ]
    )
    graphs_contract.append(
        {
            "name": "decode_b1",
            "kind": "decode",
            "batch_capacity": 1,
            "token_capacity": 1,
            "prefill_capacity": 0,
            "packed_token_capacity": 1,
            "state_rows_per_request": 1,
            "inputs": _live_inputs(is_prefill=False),
        }
    )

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
            kv_cap=local_kv_cap,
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
                    "kind": 6,
                    "open": "<|content_thinking|>",
                    "close": "<|end_message|>",
                    "wrapping_newlines": 0,
                    "terminal_markers": [],
                },
                "position_dimensions": 1,
                "assistant_marker": "<|message_model|>",
                "message_end_markers": ["<|end_message|>"],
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
            "prefill_chunk_size": max(resolved_prefill_buckets),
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
            "prefill_cap": direct_prefill_m,
            "prefill_buckets": list(resolved_prefill_buckets),
            "scratch_bytes": scratch_bytes,
            "max_pages_per_seq": max_pages_per_seq,
            "local_kv_cap": local_kv_cap,
            "local_kv_bytes": kv_local_visit_bytes,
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

        # Allocate dynamic global KV_PAGES planes (one K and one V plane per global logical visit).
        # Local sliding-window circular rings `kv.V{v}.{k,v}` are static retained_storage already allocated.
        self.max_pages_per_seq = int(bundle.extra_metadata.get("max_pages_per_seq", 64))
        self._local_kv_bytes = int(
            bundle.extra_metadata.get(
                "local_kv_bytes",
                align_up(bundle.kv_cap * self.cfg.kv_proj_out_features * 2, INGOT_PAGE_ALIGN_BYTES),
            )
        )
        self._num_global_kv_pages = max(1, (bundle.kv_cap + self.cfg.page_tokens - 1) // self.cfg.page_tokens)
        self._global_kv_plane_bytes = self._num_global_kv_pages * bundle.kv_unit_bytes
        for gv in self.cfg.global_visit_indices:
            self.replay.allocate_buffer(self.alloc_ids[f"kv.global.V{gv}.k"], self._global_kv_plane_bytes, False)
            self.replay.allocate_buffer(self.alloc_ids[f"kv.global.V{gv}.v"], self._global_kv_plane_bytes, False)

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

    def set_page_block_table(self, block_table: list[int] | np.ndarray) -> None:
        bt = np.full((self.max_pages_per_seq,), -1, dtype=np.int32)
        src = np.asarray(block_table, dtype=np.int32).ravel()
        n = min(len(src), self.max_pages_per_seq)
        if n > 0:
            bt[:n] = src[:n]
        self.replay.write_buffer(self.alloc_ids["abi.page_block_table"], bt.tobytes(), 0)

    def clear_kv_and_state(self) -> None:
        self.replay.write_buffer(self.alloc_ids["state.continuation_pool"], bytes(self._cont_bytes), 0)
        local_zeros = bytes(self._local_kv_bytes)
        for v_idx in self.cfg.local_visit_indices:
            self.replay.write_buffer(self.alloc_ids[f"kv.V{v_idx}.k"], local_zeros, 0)
            self.replay.write_buffer(self.alloc_ids[f"kv.V{v_idx}.v"], local_zeros, 0)
        global_zeros = bytes(self._global_kv_plane_bytes)
        for gv in self.cfg.global_visit_indices:
            self.replay.write_buffer(self.alloc_ids[f"kv.global.V{gv}.k"], global_zeros, 0)
            self.replay.write_buffer(self.alloc_ids[f"kv.global.V{gv}.v"], global_zeros, 0)
        self.set_page_block_table(list(range(self._num_global_kv_pages)))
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
        block_table: list[int] | None = None,
        poison_scratch: bool = True,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Execute direct looped-core prefill on Metal 4 GPU and return FP32 logits ``[T, V]``."""
        if block_table is not None:
            self.set_page_block_table(block_table)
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
        block_table: list[int] | None = None,
        poison_scratch: bool = True,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Execute single-token looped-core decode on Metal 4 GPU and return FP32 logits ``[1, V]``."""
        if block_table is not None:
            self.set_page_block_table(block_table)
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
