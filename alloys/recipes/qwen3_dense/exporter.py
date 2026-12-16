"""Real GPU-executable Stage 0 ``Qwen3Dense`` exporter and zero-JIT Metal 4 runner.

Exports signed 16 KiB-aligned ``.safetensors`` ``ingot`` cores (``packed`` and ``directory``
forms) across all 3 Stage 0 arms (``bf16``, ``mxfp4``, ``qa8``) for:
- Configurable deterministic seeded checkpoints (e.g. 2-layer exact FP64/PyTorch parity
  geometry with ``D=128, GQA=4``),
- Full 36-layer exact ``Qwen3-4B`` geometry (``H=2560, I=9728, 32Q/8KV, D=128, V=151936``)
  under the ``<= 8 GiB`` serving residency ceiling, and
- Real HuggingFace ``Qwen/Qwen3-4B`` safetensors checkpoints via ``checkpoint_dir``.

Every exported ``ingot`` contains:
1. 16 KiB-aligned persistent weights & ``#[repr(C)]`` ``grain/abi/*.h`` parameter tables,
2. A fat ``[air64 + applegpu]`` ``MTL4Archive`` compiled from ``grain``'s real MSL 4.1
   kernels via ``superalloy_crucible.compile_mtl4_archive`` (``CaptureBinaries = 2`` only),
3. A ``SerializedProgramBundle`` (``ExecutableKind::Program``) matching
   ``forge::program_format::SerializedProgramBundle`` 1:1,
4. SHA-256 authenticated ``FrontendAsset``s (``tokenizer.json``, ``chat_template.jinja``)
   so ``superalloy run <INGOT>`` boots zero-Python and zero-JIT directly from the core.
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
from alloys.recipes.qwen3_dense.calibration import (
    VALID_CALIBRATION_PRESETS,
    _rescale_hessian,
    apply_smoothquant_to_block,
    forward_one_layer_collect_stats,
    quantize_mxfp4_calibrated_bridge,
    quantize_pqa8_calibrated_bridge,
    tokenize_calibration_corpus,
)
from alloys.recipes.qwen3_dense.spec import (
    QWEN3_1_7B_GEOMETRY,
    QWEN3_4B_DEFAULT_SAMPLING,
    QWEN3_4B_GEOMETRY,
    QWEN3_DENSE_RECIPE,
    STAGE0_COMPLETION_TOKEN_CAPACITY_T,
    STAGE0_MAX_ACTIVE,
    STAGE0_PREFILL_CHUNK_SIZE,
    Qwen3DenseConfig,
    build_qwen3_cache_geometry,
    build_qwen3_continuation_layout,
    kv_unit_bytes_for_precision,
)
from alloys.recipes.qwen3_dense.validation import validate_qwen3_config
from alloys.reference.quant_math import (
    quantize_int4_qa8,
    quantize_mxfp4,
    quantize_mxfp8,
    quantize_pqa8,
    quantize_w8a8_int8,
)
from alloys.reference.qwen3_dense import (
    Qwen3BlockWeights,
    Qwen3ModelReference,
    Qwen3ModelWeights,
    make_seeded_qwen3_reference,
    precompute_rope_cos_sin,
)

# ---------------------------------------------------------------------------
# Minimal MSL 4.1 stage-0 glue module compiled alongside `grain`'s kernels
# into the same fat `MTL4Archive`. Bridges `grain`'s FP32-output linear
# kernels to BF16 consumers, provides bandwidth-optimal BF16 GEMV for M<=8
# (exact BF16 k_proj/v_proj/lm_head at C1 decode), and wires `forge`'s
# staged inputs into `grain`'s `philox_sample_f32` & `completion_finalize_abi6`.
# ---------------------------------------------------------------------------

STAGE0_GLUE_MSL: str = r"""
#include <metal_stdlib>
#include "grain/common.h"
#include "grain/abi/linear.h"
#include "grain/abi/norm_rope.h"
#include "grain/abi/state.h"
#include "grain/abi/sampling.h"

using namespace metal;

struct Stage0ElemParams {
    uint32_t count;
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};

struct Stage0SamplingParams {
    float    temperature;
    float    top_p;
    float    min_p;
    float    repetition_penalty;
    float    presence_penalty;
    float    frequency_penalty;
    uint32_t top_k;
    uint32_t max_output_tokens;
};
static_assert(sizeof(Stage0SamplingParams) == 32, "Stage0SamplingParams must be 32 bytes");

struct Stage0ForgeStepParams {
    uint32_t B;
    uint32_t C;
    uint32_t T;
    uint32_t vocab_size;
    uint32_t page_tokens;
    uint32_t max_pages_per_seq;
    uint32_t token_cap;
    uint32_t max_generated;
    int32_t  eos_token_id;
    uint32_t is_decode;
    float    temperature;
    float    top_p;
    uint32_t top_k;
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};
static_assert(sizeof(Stage0ForgeStepParams) == 64, "Stage0ForgeStepParams must be 64 bytes");

// Vectorized FP32 -> BF16 cast (bridges grain linear FP32 outputs to BF16 consumers).
[[kernel]] void stage0_f32_to_bf16(
    device const float* src          [[buffer(0)]],
    device bfloat* dst               [[buffer(1)]],
    constant Stage0ElemParams& p     [[buffer(2)]],
    uint gid                         [[thread_position_in_grid]])
{
    const uint base = gid * 4u;
    if (base + 3u < p.count) {
        const float4 v = *reinterpret_cast<device const float4*>(src + base);
        *reinterpret_cast<device bfloat4*>(dst + base) = bfloat4(v);
    } else {
        for (uint i = base; i < p.count && i < base + 4u; ++i) {
            dst[i] = bfloat(src[i]);
        }
    }
}

// Fused residual add: h[i] = bfloat(float(h[i]) + x_f32[i])
[[kernel]] void stage0_residual_add_f32_bf16(
    device bfloat* h                 [[buffer(0)]],
    device const float* x            [[buffer(1)]],
    constant Stage0ElemParams& p     [[buffer(2)]],
    uint gid                         [[thread_position_in_grid]])
{
    const uint base = gid * 4u;
    if (base + 3u < p.count) {
        device bfloat4* h4 = reinterpret_cast<device bfloat4*>(h + base);
        const float4 xv = *reinterpret_cast<device const float4*>(x + base);
        *h4 = bfloat4(float4(*h4) + xv);
    } else {
        for (uint i = base; i < p.count && i < base + 4u; ++i) {
            h[i] = bfloat(float(h[i]) + x[i]);
        }
    }
}

// Fused Residual-Add (FP32 delta) + RMSNorm (BF16 residual & output, FP32 weights).
[[kernel]] void stage0_residual_rmsnorm_f32_bf16(
    device bfloat* h                 [[buffer(0)]],
    device const float* x            [[buffer(1)]],
    device const float* weight       [[buffer(2)]],
    device bfloat* y                 [[buffer(3)]],
    constant GrainRmsNormParams& p   [[buffer(4)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    if (tgid >= p.M || p.H == 0u) {
        return;
    }
    const uint r_stride = (p.res_stride > 0u) ? p.res_stride : p.in_stride;
    const ulong h_base = grain_offset_2d(tgid, r_stride, 0u);
    const ulong x_base = grain_offset_2d(tgid, p.in_stride, 0u);
    const ulong y_base = grain_offset_2d(tgid, p.out_stride, 0u);
    const uint H = p.H;
    const uint vec_H = H & ~3u;

    float partial = 0.0f;
    if (((h_base & 3ull) == 0ull) && ((x_base & 3ull) == 0ull) && vec_H > 0u) {
        device bfloat4* h4 = reinterpret_cast<device bfloat4*>(h + h_base);
        const device float4* x4 = reinterpret_cast<device const float4*>(x + x_base);
        const uint nvec = vec_H >> 2u;
        for (uint v = tid; v < nvec; v += 256u) {
            const bfloat4 sum_bf = bfloat4(float4(h4[v]) + x4[v]);
            h4[v] = sum_bf;
            const float4 hf = float4(sum_bf);
            partial = fma(hf.x, hf.x, partial);
            partial = fma(hf.y, hf.y, partial);
            partial = fma(hf.z, hf.z, partial);
            partial = fma(hf.w, hf.w, partial);
        }
        for (uint i = vec_H + tid; i < H; i += 256u) {
            const bfloat sum_bf = bfloat(float(h[h_base + i]) + x[x_base + i]);
            h[h_base + i] = sum_bf;
            const float hf = float(sum_bf);
            partial = fma(hf, hf, partial);
        }
    } else {
        for (uint i = tid; i < H; i += 256u) {
            const bfloat sum_bf = bfloat(float(h[h_base + i]) + x[x_base + i]);
            h[h_base + i] = sum_bf;
            const float hf = float(sum_bf);
            partial = fma(hf, hf, partial);
        }
    }

    threadgroup float tg_sum[8];
    const float sg_sum = simd_sum(partial);
    if (lane == 0u) {
        tg_sum[simd_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        const float v = (lane < 8u) ? tg_sum[lane] : 0.0f;
        const float total = simd_sum(v);
        if (lane == 0u) {
            tg_sum[0] = 1.0f / sqrt(total / float(H) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = tg_sum[0];

    if (((h_base & 3ull) == 0ull) && ((y_base & 3ull) == 0ull) && vec_H > 0u) {
        const device bfloat4* h4 = reinterpret_cast<device const bfloat4*>(h + h_base);
        const device float4* w4 = reinterpret_cast<device const float4*>(weight);
        device bfloat4* y4 = reinterpret_cast<device bfloat4*>(y + y_base);
        const uint nvec = vec_H >> 2u;
        for (uint v = tid; v < nvec; v += 256u) {
            y4[v] = bfloat4(float4(h4[v]) * inv_rms * w4[v]);
        }
        for (uint i = vec_H + tid; i < H; i += 256u) {
            y[y_base + i] = bfloat(float(h[h_base + i]) * inv_rms * weight[i]);
        }
    } else {
        for (uint i = tid; i < H; i += 256u) {
            y[y_base + i] = bfloat(float(h[h_base + i]) * inv_rms * weight[i]);
        }
    }
}

// Fused SwiGLU consuming FP32 gate/up directly -> BF16 out (saves 2 cast dispatches/layer).
[[kernel]] void stage0_swiglu_f32_to_bf16(
    device const float* gate         [[buffer(0)]],
    device const float* up           [[buffer(1)]],
    device bfloat* out               [[buffer(2)]],
    constant GrainSwigluParams& p    [[buffer(3)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    const uint i = gid.x;
    const uint m = gid.y;
    if (m >= p.M || i >= p.I) {
        return;
    }
    const float g = gate[grain_offset_2d(m, p.gate_stride, i)];
    const float u = up[grain_offset_2d(m, p.up_stride, i)];
    const float silu_g = g / (1.0f + exp(-g));
    out[grain_offset_2d(m, p.out_stride, i)] = bfloat(silu_g * u);
}

// Coalesced uint4 (8-bfloat) decode GEMV for BF16 weights (k_proj, v_proj, lm_head, Arm A).
// Dispatch: grid = (div_ceil(N, 4), M, 1), tg = (128, 1, 1) (4 simdgroups, 1 row/simdgroup).
template <bool OutBF16>
[[kernel]] void stage0_gemv_bf16_impl(
    device const bfloat* A_ptr       [[buffer(0)]],
    device const bfloat* B_ptr       [[buffer(1)]],
    device uchar* C_raw              [[buffer(2)]],
    constant GrainGemmParams& p      [[buffer(3)]],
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

template [[host_name("stage0_gemv_bf16_f32")]] kernel void stage0_gemv_bf16_impl<false>(
    device const bfloat*, device const bfloat*, device uchar*, constant GrainGemmParams&, uint2, uint, uint);
template [[host_name("stage0_gemv_bf16_bf16")]] kernel void stage0_gemv_bf16_impl<true>(
    device const bfloat*, device const bfloat*, device uchar*, constant GrainGemmParams&, uint2, uint, uint);

// Extract saved final_hidden from ContinuationPool[live_rows[b]] into BF16 hidden[B, H] for Resume.
[[kernel]] void stage0_load_saved_hidden_bf16(
    device const uchar* pool          [[buffer(0)]],
    device const uint* src_rows       [[buffer(1)]],
    device const uint* active_mask    [[buffer(2)]],
    device bfloat* out_hidden         [[buffer(3)]],
    constant GrainSaveHiddenParams& p [[buffer(4)]],
    uint2 gid                         [[thread_position_in_grid]])
{
    const uint h = gid.x;
    const uint b = gid.y;
    if (b >= p.B || h >= p.H) {
        return;
    }
    const ulong dst_off = grain_offset_2d(b, p.hidden_stride, h);
    const uint row = src_rows[b];
    if (active_mask[b] == 0u || row >= p.total_rows) {
        out_hidden[dst_off] = bfloat(0.0f);
        return;
    }
    const ulong src_byte_off =
        grain_offset_2d_u64(ulong(row), ulong(p.row_stride), ulong(p.region_off));
    const device bfloat* src_bf = reinterpret_cast<device const bfloat*>(pool + src_byte_off);
    out_hidden[dst_off] = src_bf[h];
}

// Build a validated `GrainLaneSamplingConfig` from `forge`-staged `Stage0SamplingParams`
// (falling back to contract defaults only when the 32-byte struct is zero-initialized).
GRAIN_INLINE GrainLaneSamplingConfig stage0_build_sampling_cfg(
    const Stage0SamplingParams sp,
    constant Stage0ForgeStepParams& p,
    uint lane_id,
    bool active)
{
    const bool uninit_sp =
        (sp.temperature == 0.0f) && (sp.top_p == 0.0f) && (sp.repetition_penalty == 0.0f);

    GrainLaneSamplingConfig sc;
    if (uninit_sp) {
        sc.temperature = max(p.temperature, 1e-5f);
        sc.top_p = clamp(p.top_p, 1e-5f, 1.0f);
        sc.min_p = 0.0f;
        sc.repetition_penalty = 1.0f;
        sc.presence_penalty = 0.0f;
        sc.frequency_penalty = 0.0f;
        sc.top_k = p.top_k;
    } else {
        const float raw_temp = isfinite(sp.temperature) ? sp.temperature : p.temperature;
        sc.temperature = max(raw_temp, 1e-5f);

        const float raw_top_p = (isfinite(sp.top_p) && sp.top_p > 0.0f) ? sp.top_p : 1.0f;
        sc.top_p = clamp(raw_top_p, 1e-5f, 1.0f);

        const float raw_min_p = isfinite(sp.min_p) ? sp.min_p : 0.0f;
        sc.min_p = clamp(raw_min_p, 0.0f, 1.0f);

        const float raw_rep =
            (isfinite(sp.repetition_penalty) && sp.repetition_penalty > 0.0f)
                ? sp.repetition_penalty
                : 1.0f;
        sc.repetition_penalty = raw_rep;

        sc.presence_penalty = isfinite(sp.presence_penalty) ? sp.presence_penalty : 0.0f;
        sc.frequency_penalty = isfinite(sp.frequency_penalty) ? sp.frequency_penalty : 0.0f;
        sc.top_k = sp.top_k;
    }
    sc.slot_id = lane_id;
    sc.active = active ? 1u : 0u;
    sc.use_grammar_mask = (active && lane_id == 0u) ? 1u : 0u;
    sc._pad0 = 0u;
    sc._pad1 = 0u;
    return sc;
}

// Prepare dynamic chunked/full prefill inputs from `forge`'s staged `ValueSource` buffers
// (`request_slots`, `request_gens`, `query_lengths`, `prompt_tokens`, `prompt_positions`,
// `page_block_table`, `consumed_tokens`, `sampling_params`) for `paged_extend` + optional
// last-row `lm_head` + `philox_sample_f32` + `completion_finalize_abi6`.
[[kernel]] void stage0_prepare_prefill_step(
    device const int* request_slots                  [[buffer(0)]],  // [C]
    device const long* request_gens                  [[buffer(1)]],  // [C]
    device const int* query_lengths                  [[buffer(2)]],  // [C]
    device const int* prompt_tokens                  [[buffer(3)]],  // [token_cap]
    device const int* prompt_positions               [[buffer(4)]],  // [token_cap]
    device const int* page_block_table               [[buffer(5)]],  // [C * max_pages_per_seq]
    device const long* consumed_tokens               [[buffer(6)]],  // [C]
    device const Stage0SamplingParams* samp_params   [[buffer(7)]],  // [C]
    device ulong* step_state                         [[buffer(8)]],  // [C, 4]: last_gen, gen_cnt, rng_ctr, init_flag
    device int* token_ids                            [[buffer(9)]],  // [token_cap]
    device int* positions                            [[buffer(10)]], // [token_cap]
    device int* kv_write_slots                       [[buffer(11)]], // [token_cap]
    device int* req_idx                              [[buffer(12)]], // [token_cap]
    device int* seq_lens                             [[buffer(13)]], // [C]
    device int* save_token_rows                      [[buffer(14)]], // [C]
    device GrainLaneSamplingConfig* scfgs            [[buffer(15)]], // [C]
    device GrainLaneCompletionInput* cinps           [[buffer(16)]], // [C]
    device ulong* rng_counters                       [[buffer(17)]], // [C]
    constant Stage0ForgeStepParams& p                [[buffer(18)]],
    uint m                                           [[thread_position_in_grid]])
{
    if (m >= p.token_cap) {
        return;
    }

    const int rslot = request_slots[0];
    const long rgen = request_gens[0];
    const int raw_q_len = query_lengths[0];
    const uint q_len = (raw_q_len > 0) ? min(uint(raw_q_len), p.token_cap) : 0u;
    const bool active = (rslot > 0) && (q_len > 0u);

    if (active && m < q_len) {
        const int tok = prompt_tokens[m];
        const int pos = prompt_positions[m];
        token_ids[m] = (tok >= 0 && uint(tok) < p.vocab_size) ? tok : 0;
        positions[m] = pos;
        if (pos >= 0 && p.page_tokens > 0u) {
            const uint page_idx = uint(pos) / p.page_tokens;
            const uint page_off = uint(pos) % p.page_tokens;
            const int phys_page = (page_idx < p.max_pages_per_seq)
                ? page_block_table[page_idx]
                : -1;
            kv_write_slots[m] = (phys_page >= 0)
                ? int(uint(phys_page) * p.page_tokens + page_off)
                : -1;
            req_idx[m] = 0;
        } else {
            kv_write_slots[m] = -1;
            req_idx[m] = -1;
        }
    } else {
        token_ids[m] = 0;
        positions[m] = -1;
        kv_write_slots[m] = -1;
        req_idx[m] = -1;
    }

    if (m == 0u) {
        const long prev_consumed = active ? max(0l, consumed_tokens[0]) : 0l;
        seq_lens[0] = active ? int(prev_consumed + long(q_len)) : 0;
        save_token_rows[0] = active ? int(q_len - 1u) : -1;

        if (active) {
            const uint req_slot_idx = uint(rslot - 1) % p.C;
            const ulong st_base = ulong(req_slot_idx) * 4ull;
            if (step_state[st_base + 3ull] == 0ull || step_state[st_base + 0ull] != ulong(rgen)) {
                step_state[st_base + 0ull] = ulong(rgen);
                step_state[st_base + 1ull] = 0ull;
                step_state[st_base + 2ull] = 0ull;
                step_state[st_base + 3ull] = 1ull;
            }
            rng_counters[0] = step_state[st_base + 2ull];
        } else {
            rng_counters[0] = 0ull;
        }

        const Stage0SamplingParams sp = samp_params[0];
        scfgs[0] = stage0_build_sampling_cfg(sp, p, 0u, active);

        const bool uninit_sp =
            (sp.temperature == 0.0f) && (sp.top_p == 0.0f) && (sp.repetition_penalty == 0.0f);
        const int max_gen = uninit_sp ? int(p.max_generated) : int(sp.max_output_tokens);

        GrainLaneCompletionInput ci;
        ci.generation = rgen;
        ci.prev_consumed_tokens = prev_consumed;
        ci.prev_generated_tokens = 0l;
        ci.step_consumed_tokens = active ? int(q_len) : 0;
        ci.max_generated_tokens = max_gen;
        ci.eos_token_id = p.eos_token_id;
        ci.slot_id = 0u;
        ci.active = active ? 1u : 0u;
        ci._pad0 = 0u;
        cinps[0] = ci;
    }
}

// Prepare batched autoregressive decode inputs from `forge`'s staged `ValueSource` buffers
// (`request_slots`, `request_gens`, `decode_tokens`, `decode_positions`, `page_block_table`,
// `consumed_tokens`, `sampling_params`) for `paged_decode` + `philox_sample_f32` +
// `completion_finalize_abi6`.
[[kernel]] void stage0_prepare_decode_step(
    device const int* request_slots                  [[buffer(0)]],  // [C]
    device const long* request_gens                  [[buffer(1)]],  // [C]
    device const int* decode_tokens                  [[buffer(2)]],  // [C]
    device const int* decode_positions               [[buffer(3)]],  // [C]
    device const int* page_block_table               [[buffer(4)]],  // [C * max_pages_per_seq]
    device const long* consumed_tokens               [[buffer(5)]],  // [C]
    device const Stage0SamplingParams* samp_params   [[buffer(6)]],  // [C]
    device ulong* step_state                         [[buffer(7)]],  // [C, 4]: last_gen, gen_cnt, rng_ctr, init_flag
    device int* token_ids                            [[buffer(8)]],  // [B]
    device int* positions                            [[buffer(9)]],  // [B]
    device int* kv_write_slots                       [[buffer(10)]], // [B]
    device int* seq_lens                             [[buffer(11)]], // [B]
    device GrainLaneSamplingConfig* scfgs            [[buffer(12)]], // [B]
    device GrainLaneCompletionInput* cinps           [[buffer(13)]], // [B]
    device ulong* rng_counters                       [[buffer(14)]], // [C]
    constant Stage0ForgeStepParams& p                [[buffer(15)]],
    uint tid                                         [[thread_position_in_grid]])
{
    if (tid >= p.B) {
        return;
    }

    const int rslot = request_slots[tid];
    const long rgen = request_gens[tid];
    const int tok = decode_tokens[tid];
    const int pos = decode_positions[tid];
    const bool active = (rslot > 0) && (pos >= 0);

    ulong prev_gen_cnt = 0ull;
    if (active) {
        const uint req_slot_idx = uint(rslot - 1) % p.C;
        const ulong st_base = ulong(req_slot_idx) * 4ull;
        if (step_state[st_base + 3ull] == 0ull || step_state[st_base + 0ull] != ulong(rgen)) {
            step_state[st_base + 0ull] = ulong(rgen);
            step_state[st_base + 1ull] = 0ull;
            step_state[st_base + 2ull] = 0ull;
            step_state[st_base + 3ull] = 1ull;
        }
        prev_gen_cnt = step_state[st_base + 1ull];
        rng_counters[tid] = step_state[st_base + 2ull];
    } else {
        rng_counters[tid] = 0ull;
    }

    token_ids[tid] = (active && tok >= 0 && uint(tok) < p.vocab_size) ? tok : 0;
    positions[tid] = active ? pos : -1;

    if (active && p.page_tokens > 0u) {
        const uint page_idx = uint(pos) / p.page_tokens;
        const uint page_off = uint(pos) % p.page_tokens;
        const ulong bt_off = ulong(tid) * ulong(p.max_pages_per_seq) + ulong(page_idx);
        const int phys_page = (page_idx < p.max_pages_per_seq)
            ? page_block_table[bt_off]
            : -1;
        kv_write_slots[tid] = (phys_page >= 0)
            ? int(uint(phys_page) * p.page_tokens + page_off)
            : -1;
        seq_lens[tid] = pos + 1;
    } else {
        kv_write_slots[tid] = -1;
        seq_lens[tid] = 0;
    }

    const Stage0SamplingParams sp = samp_params[tid];
    scfgs[tid] = stage0_build_sampling_cfg(sp, p, tid, active);

    const bool uninit_sp =
        (sp.temperature == 0.0f) && (sp.top_p == 0.0f) && (sp.repetition_penalty == 0.0f);
    const int max_gen = uninit_sp ? int(p.max_generated) : int(sp.max_output_tokens);

    GrainLaneCompletionInput ci;
    ci.generation = rgen;
    ci.prev_consumed_tokens = active ? max(0l, consumed_tokens[tid]) : 0l;
    ci.prev_generated_tokens = long(prev_gen_cnt);
    ci.step_consumed_tokens = 0;
    ci.max_generated_tokens = max_gen;
    ci.eos_token_id = p.eos_token_id;
    ci.slot_id = tid;
    ci.active = active ? 1u : 0u;
    ci._pad0 = 0u;
    cinps[tid] = ci;
}

// Finalize ABI 6 `(16 + T)` completion frame for non-terminal encoder-only `Prefill`
// (no lm_head / sampling; records `consumed_tokens = prev_consumed + q_len`, `emitted_count = 0`).
[[kernel]] void stage0_finalize_prefill_only(
    device const int* request_slots         [[buffer(0)]], // [C]
    device const long* request_gens         [[buffer(1)]], // [C]
    device const int* query_lengths         [[buffer(2)]], // [C]
    device const long* consumed_tokens      [[buffer(3)]], // [C]
    device const int* frame_index           [[buffer(4)]], // [1]
    device const long* submission_seq       [[buffer(5)]], // [1]
    device long* completion_records         [[buffer(6)]], // [2, C, 16 + T]
    constant Stage0ForgeStepParams& p       [[buffer(7)]],
    uint tid                                [[thread_position_in_grid]])
{
    if (tid >= p.C) {
        return;
    }
    const uint frame = uint(frame_index[0]) & 1u;
    const long sub_seq = submission_seq[0];
    const uint stride = GRAIN_CR_HEADER_FIELDS + p.T;
    const ulong base = (ulong(frame) * ulong(p.C) + ulong(tid)) * ulong(stride);
    device long* rec = completion_records + base;

    const int raw_q_len = query_lengths[0];
    const uint q_len = (raw_q_len > 0) ? min(uint(raw_q_len), p.token_cap) : 0u;
    const bool active = (tid == 0u) && (request_slots[0] > 0) && (q_len > 0u);
    if (!active) {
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
        for (uint t = 0u; t < p.T; ++t) {
            rec[GRAIN_CR_HEADER_FIELDS + t] = -1l;
        }
        return;
    }

    const long prev_c = max(0l, consumed_tokens[0]);
    rec[GRAIN_CR_GENERATION]           = request_gens[0];
    rec[GRAIN_CR_SUBMISSION_SEQ]       = sub_seq;
    rec[GRAIN_CR_CONSUMED_TOKENS]      = prev_c + long(q_len);
    rec[GRAIN_CR_GENERATED_TOKENS]     = 0l;
    rec[GRAIN_CR_TOKEN_ID]             = -1l;
    rec[GRAIN_CR_STATUS]               = GRAIN_COMPLETION_STATUS_ACTIVE;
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
    for (uint t = 0u; t < p.T; ++t) {
        rec[GRAIN_CR_HEADER_FIELDS + t] = -1l;
    }
}

[[kernel]] void stage0_commit_forge_step(
    device const int* request_slots         [[buffer(0)]],
    device const int* sampled_tokens        [[buffer(1)]],
    device const ulong* rng_counters        [[buffer(2)]],
    device ulong* step_state                [[buffer(3)]],
    constant Stage0ForgeStepParams& p       [[buffer(4)]],
    uint tid                                [[thread_position_in_grid]])
{
    if (tid >= p.B) {
        return;
    }
    const int rslot = request_slots[tid];
    if (rslot > 0 && sampled_tokens[tid] >= 0) {
        const uint req_slot_idx = uint(rslot - 1) % p.C;
        const ulong st_base = ulong(req_slot_idx) * 4ull;
        step_state[st_base + 1ull] += 1ull;
        step_state[st_base + 2ull] = rng_counters[tid];
    }
}

[[kernel]] void stage0_clear_completion_frame(
    device const int* frame_index           [[buffer(0)]],
    device const long* submission_seq       [[buffer(1)]],
    device long* completion_records         [[buffer(2)]],
    constant Stage0ForgeStepParams& p       [[buffer(3)]],
    uint tid                                [[thread_position_in_grid]])
{
    if (tid >= p.C) {
        return;
    }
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
"""


# ---------------------------------------------------------------------------
# Exact BF16 & quantization packing helpers
# ---------------------------------------------------------------------------


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Convert float32/float64 array to IEEE-754 RNE BF16 ``uint16``."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    return (rounded >> np.uint32(16)).astype(np.uint16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Convert BF16 ``uint16`` array to float32."""
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def pad_to_16k(raw: bytes) -> bytes:
    """Pad raw bytes to a non-empty 16 KiB multiple for zero-copy Metal mmap."""
    target = align_up(max(len(raw), 1), INGOT_PAGE_ALIGN_BYTES)
    if len(raw) == target:
        return raw
    return raw + bytes(target - len(raw))


def _pack_elem_params(count: int) -> bytes:
    return struct.pack("<4I", int(count), 0, 0, 0)


def _pack_pqa8_params(
    m: int,
    n: int,
    k: int,
    a_stride: int,
    b_stride: int,
    c_stride: int,
    group_size: int,
    num_groups: int,
) -> bytes:
    """Pack exact 32-byte ``GrainPqa8Params`` struct (``8 * uint32_t``)."""
    return struct.pack(
        "<8I",
        int(m),
        int(n),
        int(k),
        int(a_stride),
        int(b_stride),
        int(c_stride),
        int(group_size),
        int(num_groups),
    )


def _pack_forge_step_params(
    *,
    b: int,
    c: int,
    t: int,
    vocab_size: int,
    page_tokens: int,
    max_pages_per_seq: int,
    token_cap: int,
    max_generated: int,
    eos_token_id: int,
    is_decode: int,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
) -> bytes:
    return struct.pack(
        "<8IiI2f4I",
        int(b),
        int(c),
        int(t),
        int(vocab_size),
        int(page_tokens),
        int(max_pages_per_seq),
        int(token_cap),
        int(max_generated),
        int(eos_token_id),
        int(is_decode),
        float(temperature),
        float(top_p),
        int(top_k),
        0,
        0,
        0,
    )


def _resolve_eos_token_ids(checkpoint_dir: Path | None, vocab_size: int) -> tuple[int, list[int]]:
    """Resolve primary EOS token ID and full EOS list from checkpoint metadata (or Qwen3 defaults)."""
    candidates: list[int] = []

    def _collect(val: Any) -> None:
        if isinstance(val, int) and not isinstance(val, bool):
            if 0 <= val < vocab_size and val not in candidates:
                candidates.append(val)
        elif isinstance(val, list):
            for item in val:
                _collect(item)

    if checkpoint_dir is not None and checkpoint_dir.is_dir():
        for fname in ("generation_config.json", "config.json"):
            fpath = checkpoint_dir / fname
            if fpath.is_file():
                try:
                    raw = json.loads(fpath.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if isinstance(raw, dict) and "eos_token_id" in raw:
                    _collect(raw["eos_token_id"])

    if not candidates:
        for tid in (151645, 151643):
            if tid < vocab_size:
                candidates.append(tid)
    if not candidates:
        candidates.append(vocab_size - 1)
    return candidates[0], candidates


def _build_default_tokenizer_json(vocab_size: int) -> bytes:
    """Build a valid ByteLevel-compatible HF ``tokenizer.json`` for Stage 0 serving."""
    vocab: dict[str, int] = {}
    # Single-byte lossless vocabulary for 0..255 + Qwen3 special tokens + common UTF-8/JSON pieces.
    for b in range(256):
        ch = chr(b) if 32 <= b < 127 else f"<0x{b:02X}>"
        vocab[ch] = b
    # Reserve explicit useful ASCII + JSON + multi-byte UTF-8 tokens for G6 streaming/grammar checks.
    extras = [
        (256, '{"'),
        (257, '":'),
        (258, '"}'),
        (259, 'status'),
        (260, 'ok'),
        (261, 'hello'),
        (262, ' world'),
        (263, '🚀'),
        (264, '日本語'),
        (265, '<|im_start|>'),
        (266, '<|im_end|>'),
        (267, '<think>'),
        (268, '</think>'),
    ]
    added_tokens = []
    for tid, content in extras:
        if tid < vocab_size:
            vocab[content] = tid
            added_tokens.append({"id": tid, "content": content, "special": tid >= 265})
    if 151643 < vocab_size:
        added_tokens.append({"id": 151643, "content": "<|endoftext|>", "special": True})
    if 151645 < vocab_size:
        added_tokens.append({"id": 151645, "content": "<|im_end|>", "special": True})

    doc = {
        "version": "1.0",
        "added_tokens": added_tokens,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": []},
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": [],
        },
    }
    return json.dumps(doc, separators=(",", ":")).encode("utf-8")


DEFAULT_CHAT_TEMPLATE_JINJA: bytes = (
    b"{% for message in messages %}<|im_start|>{{ message.role }}\n"
    b"{{ message.content }}<|im_end|>\n"
    b"{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


# ---------------------------------------------------------------------------
# Checkpoint loading (HF safetensors OR seeded OR fast 36-layer full scale)
# ---------------------------------------------------------------------------


def load_hf_frontend_assets(checkpoint_dir: Path, vocab_size: int) -> tuple[bytes, bytes]:
    """Extract ``(tokenizer_json_bytes, chat_template_jinja_bytes)`` from an HF checkpoint dir."""
    tok_path = checkpoint_dir / "tokenizer.json"
    if tok_path.is_file():
        tokenizer_bytes = tok_path.read_bytes()
    else:
        tokenizer_bytes = _build_default_tokenizer_json(vocab_size)

    chat_template_bytes = DEFAULT_CHAT_TEMPLATE_JINJA
    ct_path = checkpoint_dir / "chat_template.jinja"
    if ct_path.is_file():
        chat_template_bytes = ct_path.read_bytes()
    else:
        tcfg_path = checkpoint_dir / "tokenizer_config.json"
        if tcfg_path.is_file():
            tcfg = json.loads(tcfg_path.read_text(encoding="utf-8"))
            ct = tcfg.get("chat_template")
            if isinstance(ct, str) and ct.strip():
                chat_template_bytes = ct.encode("utf-8")
            elif isinstance(ct, list) and ct:
                chosen: str | None = None
                for entry in ct:
                    if isinstance(entry, dict) and entry.get("name") == "default":
                        tmpl = entry.get("template")
                        if isinstance(tmpl, str) and tmpl.strip():
                            chosen = tmpl
                            break
                if chosen is None and isinstance(ct[0], dict):
                    tmpl = ct[0].get("template")
                    if isinstance(tmpl, str) and tmpl.strip():
                        chosen = tmpl
                if chosen is not None:
                    chat_template_bytes = chosen.encode("utf-8")

    return tokenizer_bytes, chat_template_bytes


def load_hf_qwen3_weights(checkpoint_dir: Path) -> tuple[Qwen3DenseConfig, Qwen3ModelWeights]:
    """Load a HuggingFace ``Qwen3-1.7B`` / ``Qwen3-4B`` safetensors checkpoint into ``Qwen3ModelWeights``."""
    cfg_path = checkpoint_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {checkpoint_dir}")
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    max_pos = int(raw_cfg.get("max_position_embeddings", 40_960))
    page_tokens = 64
    ctx_limit = min(32_768, max_pos)
    if ctx_limit >= page_tokens:
        ctx_limit = (ctx_limit // page_tokens) * page_tokens
    else:
        page_tokens = 16
        ctx_limit = max(page_tokens, (ctx_limit // page_tokens) * page_tokens)
    cfg = validate_qwen3_config(raw_cfg, context_limit=ctx_limit, page_tokens=page_tokens)

    # Prefer model.safetensors.index.json when present so stray non-model .safetensors files are ignored.
    index_path = checkpoint_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index_data.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Invalid or empty weight_map in {index_path}")
        shard_names = sorted({str(v) for v in weight_map.values()})
        shard_paths = [checkpoint_dir / s for s in shard_names]
        for sp in shard_paths:
            if not sp.is_file():
                raise FileNotFoundError(f"Shard {sp} referenced by {index_path} does not exist")
    else:
        single_shard = checkpoint_dir / "model.safetensors"
        if single_shard.is_file():
            shard_paths = [single_shard]
        else:
            shard_paths = sorted(checkpoint_dir.glob("*.safetensors"))

    if not shard_paths:
        raise FileNotFoundError(f"No .safetensors files found in {checkpoint_dir}")

    tensors: dict[str, torch.Tensor] = {}
    from safetensors import safe_open

    for sp in shard_paths:
        with safe_open(str(sp), framework="pt", device="cpu") as f:
            for key in f.keys():
                tensors[key] = f.get_tensor(key)

    def _get(name: str) -> torch.Tensor:
        if name not in tensors:
            raise KeyError(f"Checkpoint {checkpoint_dir} missing tensor {name!r}")
        return tensors[name].to(torch.float32)

    layers: list[Qwen3BlockWeights] = []
    for idx in range(cfg.num_hidden_layers):
        p = f"model.layers.{idx}"
        layers.append(
            Qwen3BlockWeights(
                input_layernorm=_get(f"{p}.input_layernorm.weight"),
                q_proj=_get(f"{p}.self_attn.q_proj.weight"),
                k_proj=_get(f"{p}.self_attn.k_proj.weight"),
                v_proj=_get(f"{p}.self_attn.v_proj.weight"),
                o_proj=_get(f"{p}.self_attn.o_proj.weight"),
                q_norm=_get(f"{p}.self_attn.q_norm.weight"),
                k_norm=_get(f"{p}.self_attn.k_norm.weight"),
                post_attention_layernorm=_get(f"{p}.post_attention_layernorm.weight"),
                gate_proj=_get(f"{p}.mlp.gate_proj.weight"),
                up_proj=_get(f"{p}.mlp.up_proj.weight"),
                down_proj=_get(f"{p}.mlp.down_proj.weight"),
            )
        )
    lm_head = None if cfg.tie_word_embeddings else _get("lm_head.weight")
    weights = Qwen3ModelWeights(
        embed_tokens=_get("model.embed_tokens.weight"),
        layers=tuple(layers),
        final_norm=_get("model.norm.weight"),
        lm_head=lm_head,
    )
    return cfg, weights


def load_external_qwen3_weights(
    checkpoint_dir: Path,
    source_format: str,
) -> tuple[Qwen3DenseConfig, Qwen3ModelWeights]:
    """Load MLX affine or GGUF checkpoints via ``smelt.preparation.loaders``."""
    if source_format not in ("mlx_affine", "gguf"):
        raise ValueError(f"Expected source_format in ('mlx_affine', 'gguf'), got {source_format!r}")
    try:
        loaders_mod = importlib.import_module("smelt.preparation.loaders")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"source_format={source_format!r} requires smelt.preparation.loaders "
            "(open_mlx_affine / open_gguf), which is not installed in this environment yet."
        ) from exc

    fn_name = "open_mlx_affine" if source_format == "mlx_affine" else "open_gguf"
    open_fn = getattr(loaders_mod, fn_name, None)
    if open_fn is None:
        raise RuntimeError(
            f"smelt.preparation.loaders is missing expected entrypoint {fn_name!r} "
            f"for source_format={source_format!r}"
        )

    loader = open_fn(checkpoint_dir)

    raw_cfg: dict[str, Any] | None = None
    if hasattr(loader, "config") and isinstance(loader.config, dict):
        raw_cfg = loader.config
    elif checkpoint_dir.is_dir() and (checkpoint_dir / "config.json").is_file():
        raw_cfg = json.loads((checkpoint_dir / "config.json").read_text(encoding="utf-8"))
    if raw_cfg is None:
        raise RuntimeError(
            f"External {source_format!r} loader for {checkpoint_dir} did not provide a Qwen3 config mapping"
        )
    max_pos = int(raw_cfg.get("max_position_embeddings", 40_960))
    ctx_limit = (min(32_768, max_pos) // 64) * 64
    cfg = validate_qwen3_config(raw_cfg, context_limit=ctx_limit)

    def _get(name: str) -> torch.Tensor:
        if hasattr(loader, "get_float_tensor"):
            arr = loader.get_float_tensor(name)
        elif hasattr(loader, "dequantize_tensor"):
            arr = loader.dequantize_tensor(name)
        elif hasattr(loader, "get_tensor"):
            arr = loader.get_tensor(name)
        elif isinstance(loader, dict):
            arr = loader[name]
        else:
            raise RuntimeError(
                f"External loader returned by {fn_name} does not expose get_float_tensor/get_tensor"
            )
        if isinstance(arr, torch.Tensor):
            return arr.to(torch.float32)
        return torch.from_numpy(np.asarray(arr, dtype=np.float32))

    layers: list[Qwen3BlockWeights] = []
    for idx in range(cfg.num_hidden_layers):
        p = f"model.layers.{idx}"
        layers.append(
            Qwen3BlockWeights(
                input_layernorm=_get(f"{p}.input_layernorm.weight"),
                q_proj=_get(f"{p}.self_attn.q_proj.weight"),
                k_proj=_get(f"{p}.self_attn.k_proj.weight"),
                v_proj=_get(f"{p}.self_attn.v_proj.weight"),
                o_proj=_get(f"{p}.self_attn.o_proj.weight"),
                q_norm=_get(f"{p}.self_attn.q_norm.weight"),
                k_norm=_get(f"{p}.self_attn.k_norm.weight"),
                post_attention_layernorm=_get(f"{p}.post_attention_layernorm.weight"),
                gate_proj=_get(f"{p}.mlp.gate_proj.weight"),
                up_proj=_get(f"{p}.mlp.up_proj.weight"),
                down_proj=_get(f"{p}.mlp.down_proj.weight"),
            )
        )
    lm_head = None if cfg.tie_word_embeddings else _get("lm_head.weight")
    weights = Qwen3ModelWeights(
        embed_tokens=_get("model.embed_tokens.weight"),
        layers=tuple(layers),
        final_norm=_get("model.norm.weight"),
        lm_head=lm_head,
    )
    return cfg, weights


# ---------------------------------------------------------------------------
# Exported bundle metadata & Stage 0 GPU exporter
# ---------------------------------------------------------------------------


@dataclass
class ExportedStage0Bundle:
    """Complete exported Stage 0 signed ``ingot`` metadata & symbolic layout."""

    ingot_path: Path
    output_format: str
    arm_name: str
    config: Qwen3DenseConfig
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
    kv_elem_bytes: int
    num_kv_pages: int
    num_state_rows: int
    state_row_bytes: int
    max_active: int
    reference_model: Qwen3ModelReference | None = None
    extra_metadata: dict[str, Any] = field(default_factory=dict)
    kv_precision: str = "fp8"
    kv_unit_bytes: int = 0
    calibration_preset: str | None = None


def _resolve_exporter_kv_precision(arm_name: str, kv_precision: str = "auto") -> str:
    """Resolve ``kv_precision`` to exact grain kernel suffix: ``'bf16'``, ``'fp8'``, or ``'4o6'``."""
    key = str(kv_precision).strip().lower()
    if key == "auto":
        return "bf16" if arm_name == "bf16" else "fp8"
    if key == "bf16":
        return "bf16"
    if key in ("fp8", "fp8_e4m3"):
        return "fp8"
    if key in ("4o6", "4o6kv"):
        return "4o6"
    raise ValueError(
        f"Unsupported kv_precision {kv_precision!r}; expected one of 'auto', 'bf16', 'fp8', '4o6'"
    )


def _preprocess_msl_source(source: str) -> str:
    """Recursively inline ``#include "grain/..."`` directives using ``grain.include_dir()``."""
    inc_root = grain.include_dir()
    seen: set[Path] = set()

    def _expand(text: str) -> str:
        out_lines: list[str] = []
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith('#include "grain/') and stripped.endswith('"'):
                rel = stripped[len('#include "') : -1]
                hdr = (inc_root / rel).resolve()
                if hdr not in seen:
                    seen.add(hdr)
                    out_lines.append(_expand(hdr.read_text(encoding="utf-8")))
            else:
                out_lines.append(line)
        return "\n".join(out_lines) + "\n"

    return _expand(source)


def _build_kernel_source_specs(
    arm_name: str | None = None,
    kv_precision: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(compile_specs, pipeline_specs)`` for all real ``grain`` + glue MSL 4.1 kernels."""
    glue_src = _preprocess_msl_source(STAGE0_GLUE_MSL)

    # Each entry: (fn_name, source_utf8, req_threads_x)
    entries: list[tuple[str, str, int]] = []

    def _add_grain(kname: str, fn_names: list[str], req_tx: int = 0) -> None:
        src = grain.preprocess_msl(grain.kernel_path(kname))
        for fn in fn_names:
            entries.append((fn, src, req_tx))

    def _add_grain_if_present(kname: str, fn_names: list[str], req_tx: int = 0) -> bool:
        if kname not in grain.KERNEL_CATALOG:
            return False
        spec = grain.KERNEL_CATALOG[kname]
        spec_fns = getattr(spec, "entry_" + "points", ())
        available = [fn for fn in fn_names if fn in spec_fns]
        if not available:
            return False
        _add_grain(kname, available, req_tx)
        return True

    # Linear family (grain real MSL 4.1 kernels)
    _add_grain("gemm_bf16", ["gemm_bf16_32x32", "gemm_bf16_64x64"], 128)
    _add_grain("act_prescale_half", ["act_prescale_half"], 256)
    _add_grain("gemm_mxfp4_a16", ["gemm_mxfp4_a16_inline_32x32", "gemm_mxfp4_a16_inline_64x64"], 128)
    _add_grain("gemm_bf16_int4", ["gemm_bf16_int4_tgdequant_32x32", "gemm_bf16_int4_tgdequant_64x64"], 128)
    _add_grain("qmv4_mxfp4", ["qmv4_mxfp4_bm1", "qmv4_mxfp4_bm4"], 128)
    _add_grain("qmv4_qa8", ["qmv4_qa8_bm1", "qmv4_qa8_bm4"], 128)

    # Week-1 long-K INT8 (`w8a8_int8`) and progressive W4A8 (`pqa8`) kernels (included whenever present)
    has_act_q_i8 = _add_grain_if_present("act_quant_int8_per_row", ["act_quant_int8_per_row"], 256)
    has_gemm_w8a8 = _add_grain_if_present(
        "gemm_w8a8_int8",
        ["gemm_w8a8_int8_32x32", "gemm_w8a8_int8_64x32", "gemm_w8a8_int8_64x64", "gemm_w8a8_int8_128x64"],
        128,
    )
    has_qmv8 = _add_grain_if_present(
        "qmv8_int8",
        ["qmv8_int8_bm1", "qmv8_int8_bm2", "qmv8_int8_bm4", "qmv8_int8_bm8"],
        128,
    )
    has_gemm_pqa8 = _add_grain_if_present(
        "gemm_w4a8_longk",
        ["gemm_w4a8_longk_32x32", "gemm_w4a8_longk_64x32", "gemm_w4a8_longk_64x64", "gemm_w4a8_longk_128x64"],
        128,
    )
    has_qmv4_pqa8 = _add_grain_if_present(
        "qmv4_pqa8",
        ["qmv4_pqa8_bm1", "qmv4_pqa8_bm2", "qmv4_pqa8_bm4", "qmv4_pqa8_bm8"],
        128,
    )
    has_act_pack_mxfp8 = _add_grain_if_present("act_pack_mxfp8", ["act_pack_mxfp8"], 128)
    has_gemm_mxfp8 = _add_grain_if_present(
        "gemm_mxfp8_a8",
        ["gemm_mxfp8_a8_32x32", "gemm_mxfp8_a8_64x32", "gemm_mxfp8_a8_64x64", "gemm_mxfp8_a8_128x64"],
        128,
    )

    if arm_name == "w8a8_int8":
        missing = [
            k
            for k, ok in [
                ("act_quant_int8_per_row", has_act_q_i8),
                ("gemm_w8a8_int8", has_gemm_w8a8),
                ("qmv8_int8", has_qmv8),
            ]
            if not ok
        ]
        if missing:
            raise RuntimeError(
                f"Arm 'w8a8_int8' requires grain Week-1 kernel(s) {missing} in grain.KERNEL_CATALOG"
            )
    elif arm_name == "pqa8":
        missing = [
            k
            for k, ok in [
                ("act_quant_int8_per_row", has_act_q_i8),
                ("gemm_w4a8_longk", has_gemm_pqa8),
                ("qmv4_pqa8", has_qmv4_pqa8),
            ]
            if not ok
        ]
        if missing:
            raise RuntimeError(
                f"Arm 'pqa8' requires grain Week-1 kernel(s) {missing} in grain.KERNEL_CATALOG"
            )
    elif arm_name == "mxfp8":
        missing = [
            k
            for k, ok in [
                ("act_pack_mxfp8", has_act_pack_mxfp8),
                ("gemm_mxfp8_a8", has_gemm_mxfp8),
            ]
            if not ok
        ]
        if missing:
            raise RuntimeError(
                f"Arm 'mxfp8' requires grain kernel(s) {missing} in grain.KERNEL_CATALOG"
            )

    # Norm, RoPE & SwiGLU (grain real MSL 4.1 kernels)
    _add_grain("rmsnorm", ["rmsnorm_bf16"], 256)
    _add_grain("residual_rmsnorm", ["residual_rmsnorm_bf16"], 256)
    _add_grain("qk_rmsnorm_rope", ["qk_rmsnorm_rope_bf16"], 128)
    _add_grain("swiglu", ["swiglu_bf16"], 256)

    # Attention (grain real MSL 4.1 kernels)
    _add_grain("paged_kv_write", ["paged_kv_write_bf16", "paged_kv_write_fp8"], 128)
    _add_grain("paged_decode", ["paged_decode_bf16", "paged_decode_fp8", "paged_decode_combine"], 128)
    _add_grain("paged_extend", ["paged_extend_bf16", "paged_extend_fp8"], 128)
    _add_grain("flash_prefill_nax", ["flash_prefill_nax_bf16", "flash_prefill_nax_fp8"], 128)

    # Week-2 native 4-bit 4o6kv attention entry points (included whenever present in grain)
    has_kvw_4o6 = _add_grain_if_present("paged_kv_write", ["paged_kv_write_4o6"], 128)
    has_dec_4o6 = _add_grain_if_present("paged_decode", ["paged_decode_4o6"], 128)
    has_ext_4o6 = _add_grain_if_present("paged_extend", ["paged_extend_4o6"], 128)
    has_fp_4o6 = _add_grain_if_present("flash_prefill_nax", ["flash_prefill_nax_4o6"], 128)
    if kv_precision == "4o6":
        missing_4o6 = [
            fn
            for fn, ok in [
                ("paged_kv_write_4o6", has_kvw_4o6),
                ("paged_decode_4o6", has_dec_4o6),
                ("paged_extend_4o6", has_ext_4o6),
                ("flash_prefill_nax_4o6", has_fp_4o6),
            ]
            if not ok
        ]
        if missing_4o6:
            raise RuntimeError(
                f"kv_precision='4o6' requires grain Week-2 4o6kv kernel(s) {missing_4o6} in grain.KERNEL_CATALOG"
            )

    # State & Sampling (grain real MSL 4.1 kernels)
    _add_grain("state_copy", ["state_copy_bytes"], 256)
    _add_grain("save_hidden", ["save_hidden_bf16"], 256)
    _add_grain("gather_rows", ["gather_rows_bf16"], 256)
    _add_grain("penalty_hist", ["penalty_hist_init", "penalty_hist_increment"], 0)
    _add_grain("philox_sample", ["philox_sample_f32"], 256)
    _add_grain("logprobs_topk", ["logprobs_topk_f32"], 256)
    _add_grain("completion_finalize", ["completion_finalize_abi6"], 32)

    # Stage-0 thin MSL 4.1 glue kernels
    for fn, req_tx in [
        ("stage0_f32_to_bf16", 0),
        ("stage0_residual_add_f32_bf16", 0),
        ("stage0_residual_rmsnorm_f32_bf16", 256),
        ("stage0_swiglu_f32_to_bf16", 0),
        ("stage0_gemv_bf16_f32", 128),
        ("stage0_gemv_bf16_bf16", 128),
        ("stage0_load_saved_hidden_bf16", 0),
        ("stage0_prepare_prefill_step", 0),
        ("stage0_prepare_decode_step", 0),
        ("stage0_finalize_prefill_only", 0),
        ("stage0_commit_forge_step", 0),
        ("stage0_clear_completion_frame", 0),
    ]:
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


class _ParamArena:
    """Packs 256-byte-aligned ``#[repr(C)]`` parameter structs into one persistent buffer."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self.offsets: dict[str, int] = {}

    def add(self, key: str, raw: bytes) -> int:
        if key in self.offsets:
            return self.offsets[key]
        off = align_up(len(self._buf), 256)
        if off > len(self._buf):
            self._buf.extend(bytes(off - len(self._buf)))
        self._buf.extend(raw)
        self.offsets[key] = off
        return off

    def finish_16k(self) -> bytes:
        return pad_to_16k(bytes(self._buf))


def _dispatch_op(
    pso_idx: int,
    grid: tuple[int, int, int],
    tg: tuple[int, int, int],
    bindings: list[tuple[int, int, int]],
    barrier_before: int = 2,
) -> dict[str, Any]:
    return {
        "op": "compute_dispatch",
        "pipeline_idx": pso_idx,
        "grid": [int(grid[0]), int(grid[1]), int(grid[2])],
        "tg": [int(tg[0]), int(tg[1]), int(tg[2])],
        "tg_mem_bytes": 0,
        "barrier_before": int(barrier_before),
        "bindings": [
            {
                "kind": "buffer_offset",
                "slot": int(slot),
                "allocation_id": int(alloc_id),
                "byte_offset": int(byte_off),
            }
            for slot, alloc_id, byte_off in bindings
        ],
    }


def _pack_linear_weight(
    mat_f64: np.ndarray,
    arm_name: str,
    *,
    is_bf16_exempt: bool,
    hessian: np.ndarray | None = None,
    calibration_preset: str | None = None,
) -> tuple[dict[str, bytes], int]:
    """Pack a 2D NT weight ``[N, K]`` according to arm; return ``(blobs, raw_read_bytes)``."""
    n_rows, k_cols = mat_f64.shape
    if is_bf16_exempt or arm_name == "bf16":
        bf16_bytes = f32_to_bf16_u16(mat_f64).tobytes()
        return {"w": bf16_bytes}, len(bf16_bytes)
    if arm_name == "mxfp4":
        if calibration_preset == "superalloy-mxfp4":
            q = quantize_mxfp4_calibrated_bridge(mat_f64, hessian)
        else:
            q = quantize_mxfp4(mat_f64)
        w_b = np.ascontiguousarray(q.packed, dtype=np.uint8).tobytes()
        s_b = np.ascontiguousarray(q.scales, dtype=np.uint8).tobytes()
        return {"w": w_b, "s": s_b}, len(w_b) + len(s_b)
    if arm_name == "mxfp8":
        q_fp8 = quantize_mxfp8(mat_f64)
        w_b = np.ascontiguousarray(q_fp8.packed, dtype=np.uint8).tobytes()
        s_b = np.ascontiguousarray(q_fp8.scales, dtype=np.uint8).tobytes()
        return {"w": w_b, "s": s_b}, len(w_b) + len(s_b)
    if arm_name == "qa8":
        q = quantize_int4_qa8(mat_f64, group_size=64)
        num_g = k_cols // 64
        w_b = np.ascontiguousarray(q.packed, dtype=np.uint8).tobytes()
        s_b = np.ascontiguousarray(q.scales[:, :num_g], dtype=np.float16).tobytes()
        b_b = np.ascontiguousarray(q.biases[:, :num_g], dtype=np.float16).tobytes()
        return {"w": w_b, "s": s_b, "b": b_b}, len(w_b) + len(s_b) + len(b_b)
    if arm_name == "w8a8_int8":
        q = quantize_w8a8_int8(mat_f64)
        w_b = np.ascontiguousarray(q.q_i8, dtype=np.int8).tobytes()
        s_b = np.ascontiguousarray(q.scales, dtype=np.float32).tobytes()
        return {"w": w_b, "s": s_b}, len(w_b) + len(s_b)
    if arm_name == "pqa8":
        g = 128 if k_cols % 128 == 0 else 64
        if calibration_preset == "superalloy-w4a8":
            q = quantize_pqa8_calibrated_bridge(mat_f64, hessian, group_size=g)
        else:
            q = quantize_pqa8(mat_f64, group_size=g)
        w_b = np.ascontiguousarray(q.q_u4, dtype=np.uint8).tobytes()
        s1_b = np.ascontiguousarray(q.s1, dtype=np.float32).tobytes()
        s2_b = np.ascontiguousarray(q.s2, dtype=np.uint8).tobytes()
        z2_b = np.ascontiguousarray(q.z2, dtype=np.uint8).tobytes()
        return {"w": w_b, "s1": s1_b, "s2": s2_b, "z2": z2_b}, len(w_b) + len(s1_b) + len(s2_b) + len(z2_b)
    raise ValueError(f"Unsupported Stage 0 arm: {arm_name!r}")


def _make_fast_full_scale_blobs(
    n_rows: int,
    k_cols: int,
    arm_name: str,
    layer_idx: int,
    salt: int,
    *,
    is_bf16_exempt: bool,
) -> tuple[dict[str, bytes], int]:
    """Generate distinct finite quantized/BF16 weights fast for 36-layer G8 bandwidth benchmarks.

    Produces distinct, finite, well-scaled per-layer payloads without materializing 25 GB of
    FP64 arrays on the host, ensuring every layer streams unique pages from unified DRAM.
    """
    seed = (layer_idx + 1) * 1009 + salt * 37
    rng = np.random.default_rng(seed)

    if is_bf16_exempt or arm_name == "bf16":
        # Generate a 1-row BF16 prototype and vary per row using uint16 bit-safe exponent range (~0.01)
        proto_f32 = rng.normal(0.0, 1.0 / math.sqrt(float(k_cols)), size=(64, k_cols)).astype(np.float32)
        proto_u16 = f32_to_bf16_u16(proto_f32)
        reps = (n_rows + 63) // 64
        full = np.tile(proto_u16, (reps, 1))[:n_rows].copy()
        # Flip sign bit deterministically by layer so every layer's buffer bytes are unique.
        full ^= np.uint16((layer_idx & 1) << 15)
        raw = full.tobytes()
        return {"w": raw}, len(raw)

    s_elems = align_up(k_cols, 256)
    if arm_name == "mxfp4":
        # Random valid FP4 E2M1 nibbles (every 4-bit value 0..15 is finite in E2M1!)
        proto_w = rng.integers(0, 256, size=(64, s_elems // 2), dtype=np.uint8)
        reps = (n_rows + 63) // 64
        full_w = np.tile(proto_w, (reps, 1))[:n_rows].copy()
        if s_elems > k_cols:
            full_w[:, k_cols // 2 :] = 0
        # Valid UE8M0 scales around 2^-7 (code 120)
        full_s = np.full((n_rows, s_elems // 32), 120 + (layer_idx % 3), dtype=np.uint8)
        if s_elems > k_cols:
            full_s[:, k_cols // 32 :] = 0
        w_b = full_w.tobytes()
        s_b = full_s.tobytes()
        return {"w": w_b, "s": s_b}, len(w_b) + len(s_b)

    if arm_name == "qa8":
        num_g = k_cols // 64
        proto_w = rng.integers(0, 256, size=(64, s_elems // 2), dtype=np.uint8)
        reps = (n_rows + 63) // 64
        full_w = np.tile(proto_w, (reps, 1))[:n_rows].copy()
        if s_elems > k_cols:
            full_w[:, k_cols // 2 :] = 0
        scale_val = np.float16(0.005 * (1.0 + 0.01 * (layer_idx % 7)))
        bias_val = np.float16(0.001 * ((layer_idx % 5) - 2))
        full_s = np.full((n_rows, num_g), scale_val, dtype=np.float16)
        full_b = np.full((n_rows, num_g), bias_val, dtype=np.float16)
        w_b = full_w.tobytes()
        s_b = full_s.tobytes()
        b_b = full_b.tobytes()
        return {"w": w_b, "s": s_b, "b": b_b}, len(w_b) + len(s_b) + len(b_b)

    if arm_name == "w8a8_int8":
        s_elems_i8 = align_up(k_cols, 128)
        proto_w = rng.integers(-127, 128, size=(64, s_elems_i8), dtype=np.int8)
        reps = (n_rows + 63) // 64
        full_w = np.tile(proto_w, (reps, 1))[:n_rows].copy()
        if s_elems_i8 > k_cols:
            full_w[:, k_cols:] = 0
        full_s = np.full((n_rows,), np.float32(0.0004 * (1.0 + 0.01 * (layer_idx % 7))), dtype=np.float32)
        w_b = full_w.tobytes()
        s_b = full_s.tobytes()
        return {"w": w_b, "s": s_b}, len(w_b) + len(s_b)

    if arm_name == "pqa8":
        g = 128 if k_cols % 128 == 0 else 64
        num_g = (k_cols + g - 1) // g
        proto_w = rng.integers(0, 256, size=(64, s_elems // 2), dtype=np.uint8)
        reps = (n_rows + 63) // 64
        full_w = np.tile(proto_w, (reps, 1))[:n_rows].copy()
        if s_elems > k_cols:
            full_w[:, k_cols // 2 :] = 0
        full_s1 = np.full((n_rows,), np.float32(0.0005 * (1.0 + 0.01 * (layer_idx % 7))), dtype=np.float32)
        full_s2 = np.full((n_rows, num_g), np.uint8(8), dtype=np.uint8)
        full_z2 = np.full((n_rows, num_g), np.uint8(7), dtype=np.uint8)
        w_b = full_w.tobytes()
        s1_b = full_s1.tobytes()
        s2_b = full_s2.tobytes()
        z2_b = full_z2.tobytes()
        return {"w": w_b, "s1": s1_b, "s2": s2_b, "z2": z2_b}, len(w_b) + len(s1_b) + len(s2_b) + len(z2_b)

    if arm_name == "mxfp8":
        s_elems_fp8 = align_up(k_cols, 128)
        proto_w = rng.integers(0, 120, size=(64, s_elems_fp8), dtype=np.uint8)
        proto_sign = rng.integers(0, 2, size=(64, s_elems_fp8), dtype=np.uint8) << np.uint8(7)
        proto_w = proto_w | proto_sign
        reps = (n_rows + 63) // 64
        full_w = np.tile(proto_w, (reps, 1))[:n_rows].copy()
        if s_elems_fp8 > k_cols:
            full_w[:, k_cols:] = 0
        full_s = np.full((n_rows, s_elems_fp8 // 32), 118 + (layer_idx % 3), dtype=np.uint8)
        if s_elems_fp8 > k_cols:
            full_s[:, k_cols // 32 :] = 0
        w_b = full_w.tobytes()
        s_b = full_s.tobytes()
        return {"w": w_b, "s": s_b}, len(w_b) + len(s_b)

    raise ValueError(f"Unsupported Stage 0 arm: {arm_name!r}")


def _build_transformer_ops(
    *,
    cfg: Qwen3DenseConfig,
    arm_name: str,
    m: int,
    batch_size: int,
    mode: str,  # "decode", "prefill_flash", "prefill_paged", "extend"
    alloc_ids: dict[str, int],
    param_arena: _ParamArena,
    pso_map: dict[str, int],
    scratch_layout: dict[str, int],
    num_kv_pages: int,
    kv_precision: str = "auto",
    proj_arm_overrides: dict[str, str] | None = None,
    kv_len_for_flash: int = 0,
    q_offset_for_flash: int = 0,
    num_splits: int = 1,
    include_lm_head: bool = True,
    include_final_norm: bool = True,
    terminal_gather_last_row: bool = False,
    include_save_hidden: bool = False,
    state_row_bytes: int = 0,
    num_state_rows: int = 16,
    first_op_barrier: int = 0,
    max_pages_per_seq: int = 16,
) -> list[dict[str, Any]]:
    """Build exact symbolic Metal 4 ``ComputeDispatch`` ops for a full Qwen3 forward pass."""
    ops: list[dict[str, Any]] = []
    H = cfg.hidden_size
    I = cfg.intermediate_size
    Hq = cfg.num_attention_heads
    Hkv = cfg.num_key_value_heads
    D = cfg.head_dim
    Q_dim = Hq * D
    KV_dim = Hkv * D
    V = cfg.vocab_size
    kv_suffix = _resolve_exporter_kv_precision(arm_name, kv_precision)
    overrides = proj_arm_overrides or {}
    param_aid = alloc_ids["params.table"]
    scratch_aid = alloc_ids["scratch_arena"]

    def _p(key: str, raw: bytes) -> tuple[int, int]:
        return param_aid, param_arena.add(key, raw)

    def _emit_linear(
        prefix: str,
        in_aid: int,
        in_off: int,
        out_aid: int,
        out_off: int,
        n_out: int,
        k_in: int,
        *,
        is_bf16_exempt: bool,
        out_bf16_direct: bool = False,
        barrier: int = 2,
    ) -> None:
        """Emit linear projection: writes FP32 to ``(out_aid, out_off)`` (or BF16 if ``out_bf16_direct``)."""
        eff_arm = overrides.get(prefix, arm_name)
        if is_bf16_exempt or eff_arm == "bf16":
            w_aid = alloc_ids[f"{prefix}.w"]
            p_aid, p_off = _p(
                f"gemm_{m}_{n_out}_{k_in}",
                grain.pack_gemm_params(m, n_out, k_in, k_in, k_in, n_out, 0, 0),
            )
            if m <= 8:
                fn = "stage0_gemv_bf16_bf16" if out_bf16_direct else "stage0_gemv_bf16_f32"
                ops.append(
                    _dispatch_op(
                        pso_map[fn],
                        ((n_out + 3) // 4, m, 1),
                        (128, 1, 1),
                        [
                            (0, in_aid, in_off),
                            (1, w_aid, 0),
                            (2, out_aid, out_off),
                            (3, p_aid, p_off),
                        ],
                        barrier_before=barrier,
                    )
                )
            else:
                tile = 64 if (m >= 64 and n_out >= 64) else 32
                fn = f"gemm_bf16_{tile}x{tile}"
                tmp_aid = scratch_aid if out_bf16_direct else out_aid
                tmp_off = scratch_layout["lin_f32_tmp"] if out_bf16_direct else out_off
                ops.append(
                    _dispatch_op(
                        pso_map[fn],
                        ((n_out + tile - 1) // tile, (m + tile - 1) // tile, 1),
                        (128, 1, 1),
                        [
                            (0, in_aid, in_off),
                            (1, w_aid, 0),
                            (2, tmp_aid, tmp_off),
                            (3, p_aid, p_off),
                        ],
                        barrier_before=2 if (barrier == 0 and out_bf16_direct) else barrier,
                    )
                )
                if out_bf16_direct:
                    cnt = m * n_out
                    ep_aid, ep_off = _p(f"elem_{cnt}", _pack_elem_params(cnt))
                    ops.append(
                        _dispatch_op(
                            pso_map["stage0_f32_to_bf16"],
                            ((cnt + 1023) // 1024, 1, 1),
                            (256, 1, 1),
                            [(0, tmp_aid, tmp_off), (1, out_aid, out_off), (2, ep_aid, ep_off)],
                            barrier_before=2,
                        )
                    )
            return

        if eff_arm == "w8a8_int8":
            s_elems_i8 = align_up(k_in, 128)
            w_aid = alloc_ids[f"{prefix}.w"]
            s_aid = alloc_ids[f"{prefix}.s"]
            if m <= 8:
                bm = 1 if m == 1 else (2 if m == 2 else (4 if m <= 4 else 8))
                fn = f"qmv8_int8_bm{bm}"
                p_aid, p_off = _p(
                    f"qmv8_int8_{m}_{n_out}_{k_in}",
                    grain.pack_qmv_params(m, n_out, k_in, k_in, s_elems_i8, n_out, 1, 0),
                )
                ops.append(
                    _dispatch_op(
                        pso_map[fn],
                        ((n_out + 3) // 4, (m + bm - 1) // bm, 1),
                        (128, 1, 1),
                        [
                            (0, in_aid, in_off),
                            (1, w_aid, 0),
                            (2, s_aid, 0),
                            (3, out_aid, out_off),
                            (4, p_aid, p_off),
                        ],
                        barrier_before=barrier,
                    )
                )
            else:
                ap_aid, ap_off = _p(
                    f"act_q_i8_{m}_{k_in}",
                    grain.pack_act_prep_params(m, k_in, k_in, s_elems_i8, 1, 0),
                )
                ops.append(
                    _dispatch_op(
                        pso_map["act_quant_int8_per_row"],
                        (m, 1, 1),
                        (256, 1, 1),
                        [
                            (0, in_aid, in_off),
                            (1, scratch_aid, scratch_layout["act_i8"]),
                            (2, scratch_aid, scratch_layout["act_row_scales"]),
                            (3, ap_aid, ap_off),
                        ],
                        barrier_before=2 if barrier == 0 else barrier,
                    )
                )
                if m <= 32:
                    tm, tn = 32, 32
                elif m <= 64 and n_out < 64:
                    tm, tn = 64, 32
                elif m <= 256:
                    tm, tn = 64, 64
                else:
                    tm, tn = 128, 64
                fn = f"gemm_w8a8_int8_{tm}x{tn}"
                if fn not in pso_map:
                    tm, tn = (64, 64) if (m >= 64 and n_out >= 64 and "gemm_w8a8_int8_64x64" in pso_map) else (32, 32)
                    fn = f"gemm_w8a8_int8_{tm}x{tn}"
                gp_aid, gp_off = _p(
                    f"gemm_w8a8_{m}_{n_out}_{k_in}",
                    grain.pack_gemm_params(m, n_out, k_in, s_elems_i8, s_elems_i8, n_out, 0, 0),
                )
                ops.append(
                    _dispatch_op(
                        pso_map[fn],
                        ((n_out + tn - 1) // tn, (m + tm - 1) // tm, 1),
                        (128, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["act_i8"]),
                            (1, w_aid, 0),
                            (2, scratch_aid, scratch_layout["act_row_scales"]),
                            (3, s_aid, 0),
                            (4, out_aid, out_off),
                            (5, gp_aid, gp_off),
                        ],
                        barrier_before=2,
                    )
                )
            return

        if eff_arm == "pqa8":
            s_elems_pqa8 = align_up(k_in, 256)
            a_stride_i8 = align_up(k_in, 128)
            g = 128 if k_in % 128 == 0 else 64
            num_groups = (k_in + g - 1) // g
            w_aid = alloc_ids[f"{prefix}.w"]
            s1_aid = alloc_ids[f"{prefix}.s1"]
            s2_aid = alloc_ids[f"{prefix}.s2"]
            z2_aid = alloc_ids[f"{prefix}.z2"]
            if m <= 8:
                bm = 1 if m == 1 else (2 if m == 2 else (4 if m <= 4 else 8))
                fn = f"qmv4_pqa8_bm{bm}"
                p_aid, p_off = _p(
                    f"qmv4_pqa8_{m}_{n_out}_{k_in}_{g}",
                    _pack_pqa8_params(m, n_out, k_in, k_in, s_elems_pqa8, n_out, g, num_groups),
                )
                ops.append(
                    _dispatch_op(
                        pso_map[fn],
                        ((n_out + 3) // 4, (m + bm - 1) // bm, 1),
                        (128, 1, 1),
                        [
                            (0, in_aid, in_off),
                            (1, w_aid, 0),
                            (2, s1_aid, 0),
                            (3, s2_aid, 0),
                            (4, z2_aid, 0),
                            (5, out_aid, out_off),
                            (6, p_aid, p_off),
                        ],
                        barrier_before=barrier,
                    )
                )
            else:
                ap_aid, ap_off = _p(
                    f"act_q_i8_{m}_{k_in}",
                    grain.pack_act_prep_params(m, k_in, k_in, a_stride_i8, 1, 0),
                )
                ops.append(
                    _dispatch_op(
                        pso_map["act_quant_int8_per_row"],
                        (m, 1, 1),
                        (256, 1, 1),
                        [
                            (0, in_aid, in_off),
                            (1, scratch_aid, scratch_layout["act_i8"]),
                            (2, scratch_aid, scratch_layout["act_row_scales"]),
                            (3, ap_aid, ap_off),
                        ],
                        barrier_before=2 if barrier == 0 else barrier,
                    )
                )
                if m <= 32:
                    tm, tn = 32, 32
                elif m <= 64 and n_out < 64:
                    tm, tn = 64, 32
                elif m <= 256:
                    tm, tn = 64, 64
                else:
                    tm, tn = 128, 64
                fn = f"gemm_w4a8_longk_{tm}x{tn}"
                if fn not in pso_map:
                    tm, tn = (64, 64) if (m >= 64 and n_out >= 64 and "gemm_w4a8_longk_64x64" in pso_map) else (32, 32)
                    fn = f"gemm_w4a8_longk_{tm}x{tn}"
                gp_aid, gp_off = _p(
                    f"gemm_pqa8_{m}_{n_out}_{k_in}_{g}",
                    _pack_pqa8_params(m, n_out, k_in, a_stride_i8, s_elems_pqa8, n_out, g, num_groups),
                )
                ops.append(
                    _dispatch_op(
                        pso_map[fn],
                        ((n_out + tn - 1) // tn, (m + tm - 1) // tm, 1),
                        (128, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["act_i8"]),
                            (1, w_aid, 0),
                            (2, scratch_aid, scratch_layout["act_row_scales"]),
                            (3, s1_aid, 0),
                            (4, s2_aid, 0),
                            (5, z2_aid, 0),
                            (6, out_aid, out_off),
                            (7, gp_aid, gp_off),
                        ],
                        barrier_before=2,
                    )
                )
            return

        if eff_arm == "mxfp8":
            s_elems_fp8 = align_up(k_in, 128)
            scale_stride = s_elems_fp8 // 32
            w_aid = alloc_ids[f"{prefix}.w"]
            s_aid = alloc_ids[f"{prefix}.s"]
            ap_aid, ap_off = _p(
                f"act_mxfp8_{m}_{k_in}",
                grain.pack_act_prep_params(m, k_in, k_in, s_elems_fp8, scale_stride, 32),
            )
            ops.append(
                _dispatch_op(
                    pso_map["act_pack_mxfp8"],
                    ((scale_stride + 127) // 128, m, 1),
                    (128, 1, 1),
                    [
                        (0, in_aid, in_off),
                        (1, scratch_aid, scratch_layout["act_i8"]),
                        (2, scratch_aid, scratch_layout["act_mxfp8_scales"]),
                        (3, ap_aid, ap_off),
                    ],
                    barrier_before=2 if barrier == 0 else barrier,
                )
            )
            if m <= 32:
                tm, tn = 32, 32
            elif m <= 64 and n_out < 64:
                tm, tn = 64, 32
            elif m <= 256:
                tm, tn = 64, 64
            else:
                tm, tn = 128, 64
            fn = f"gemm_mxfp8_a8_{tm}x{tn}"
            if fn not in pso_map:
                tm, tn = (64, 64) if (m >= 64 and n_out >= 64 and "gemm_mxfp8_a8_64x64" in pso_map) else (32, 32)
                fn = f"gemm_mxfp8_a8_{tm}x{tn}"
            gp_aid, gp_off = _p(
                f"gemm_mxfp8_{m}_{n_out}_{k_in}",
                grain.pack_gemm_params(
                    m, n_out, k_in, s_elems_fp8, s_elems_fp8, n_out, scale_stride, scale_stride
                ),
            )
            ops.append(
                _dispatch_op(
                    pso_map[fn],
                    ((n_out + tn - 1) // tn, (m + tm - 1) // tm, 1),
                    (128, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["act_i8"]),
                        (1, scratch_aid, scratch_layout["act_mxfp8_scales"]),
                        (2, w_aid, 0),
                        (3, s_aid, 0),
                        (4, out_aid, out_off),
                        (5, gp_aid, gp_off),
                    ],
                    barrier_before=2,
                )
            )
            return

        s_elems = align_up(k_in, 256)
        w_aid = alloc_ids[f"{prefix}.w"]
        s_aid = alloc_ids[f"{prefix}.s"]
        if eff_arm == "mxfp4":
            if m <= 8:
                bm = 1 if m == 1 else 4
                fn = f"qmv4_mxfp4_bm{bm}"
                p_aid, p_off = _p(
                    f"qmv_mxfp4_{m}_{n_out}_{k_in}",
                    grain.pack_qmv_params(m, n_out, k_in, k_in, s_elems, n_out, s_elems // 32, 32),
                )
                ops.append(
                    _dispatch_op(
                        pso_map[fn],
                        ((n_out + 3) // 4, (m + bm - 1) // bm, 1),
                        (128, 1, 1),
                        [
                            (0, in_aid, in_off),
                            (1, w_aid, 0),
                            (2, s_aid, 0),
                            (3, out_aid, out_off),
                            (4, p_aid, p_off),
                        ],
                        barrier_before=barrier,
                    )
                )
            else:
                # 1) act_prescale_half (per-row 2^e bfloat -> half)
                ap_aid, ap_off = _p(
                    f"act_prescale_{m}_{k_in}",
                    grain.pack_act_prep_params(m, k_in, k_in, s_elems, 1, 0),
                )
                ops.append(
                    _dispatch_op(
                        pso_map["act_prescale_half"],
                        (m, 1, 1),
                        (256, 1, 1),
                        [
                            (0, in_aid, in_off),
                            (1, scratch_aid, scratch_layout["act_half"]),
                            (2, scratch_aid, scratch_layout["act_row_scales"]),
                            (3, ap_aid, ap_off),
                        ],
                        barrier_before=2 if barrier == 0 else barrier,
                    )
                )
                # 2) gemm_mxfp4_a16_inline
                tile = 64 if (m >= 64 and n_out >= 64) else 32
                gp_aid, gp_off = _p(
                    f"gemm_mxfp4_{m}_{n_out}_{k_in}",
                    grain.pack_gemm_params(m, n_out, k_in, s_elems, s_elems, n_out, 0, s_elems // 32),
                )
                ops.append(
                    _dispatch_op(
                        pso_map[f"gemm_mxfp4_a16_inline_{tile}x{tile}"],
                        ((n_out + tile - 1) // tile, (m + tile - 1) // tile, 1),
                        (128, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["act_half"]),
                            (1, w_aid, 0),
                            (2, s_aid, 0),
                            (3, scratch_aid, scratch_layout["act_row_scales"]),
                            (4, out_aid, out_off),
                            (5, gp_aid, gp_off),
                        ],
                        barrier_before=2,
                    )
                )
            return

        if eff_arm == "qa8":
            b_aid = alloc_ids[f"{prefix}.b"]
            if m <= 8:
                bm = 1 if m == 1 else 4
                fn = f"qmv4_qa8_bm{bm}"
                p_aid, p_off = _p(
                    f"qmv_qa8_{m}_{n_out}_{k_in}",
                    grain.pack_qmv_params(m, n_out, k_in, k_in, s_elems, n_out, k_in // 64, 64),
                )
                ops.append(
                    _dispatch_op(
                        pso_map[fn],
                        ((n_out + 3) // 4, (m + bm - 1) // bm, 1),
                        (128, 1, 1),
                        [
                            (0, in_aid, in_off),
                            (1, w_aid, 0),
                            (2, s_aid, 0),
                            (3, b_aid, 0),
                            (4, out_aid, out_off),
                            (5, p_aid, p_off),
                        ],
                        barrier_before=barrier,
                    )
                )
            else:
                tile = 64 if (m >= 64 and n_out >= 64) else 32
                qp_aid, qp_off = _p(
                    f"qa8_{m}_{n_out}_{k_in}",
                    grain.pack_qa8_params(m, n_out, k_in, k_in, s_elems, n_out, 64),
                )
                ops.append(
                    _dispatch_op(
                        pso_map[f"gemm_bf16_int4_tgdequant_{tile}x{tile}"],
                        ((n_out + tile - 1) // tile, (m + tile - 1) // tile, 1),
                        (128, 1, 1),
                        [
                            (0, in_aid, in_off),
                            (1, w_aid, 0),
                            (2, s_aid, 0),
                            (3, b_aid, 0),
                            (4, out_aid, out_off),
                            (5, qp_aid, qp_off),
                        ],
                        barrier_before=barrier,
                    )
                )
            return

        raise ValueError(f"Unsupported arm {eff_arm!r}")

    # 1. Embedding lookup: token_ids[M] -> residual[M, H] (BF16)
    emb_p_aid, emb_p_off = _p(
        f"gather_emb_{m}_{V}_{H}",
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
                (2, scratch_aid, scratch_layout["residual"]),
                (3, emb_p_aid, emb_p_off),
            ],
            barrier_before=first_op_barrier,
        )
    )

    rms_p_aid, rms_p_off = _p(
        f"rmsnorm_{m}_{H}",
        grain.pack_rmsnorm_params(m, H, H, H, cfg.rms_norm_eps, H),
    )
    qkr_p_aid, qkr_p_off = _p(
        f"qk_rope_{m}_{Hq}_{Hkv}_{D}",
        grain.pack_qk_norm_rope_params(m, Hq, Hkv, D, Q_dim, KV_dim, cfg.rms_norm_eps, cfg.rope_theta, D),
    )
    kvw_p_aid, kvw_p_off = _p(
        f"kv_write_{m}_{Hkv}_{D}_{cfg.page_tokens}_{num_kv_pages}",
        grain.pack_kv_write_params(m, Hkv, D, KV_dim, KV_dim, cfg.page_tokens, num_kv_pages, 1.0, 1.0),
    )
    swiglu_p_aid, swiglu_p_off = _p(
        f"swiglu_{m}_{I}",
        grain.pack_swiglu_params(m, I, I, I, I, 0),
    )
    q_elem_aid, q_elem_off = _p(f"elem_{m * Q_dim}", _pack_elem_params(m * Q_dim))
    h_elem_aid, h_elem_off = _p(f"elem_{m * H}", _pack_elem_params(m * H))

    sm_scale = 1.0 / math.sqrt(float(D))

    if mode == "decode":
        dec_p_aid, dec_p_off = _p(
            f"paged_dec_{batch_size}_{Hq}_{Hkv}_{D}_{num_splits}_{num_kv_pages}",
            grain.pack_paged_decode_params(
                batch_size, Hq, Hkv, D, Q_dim, Q_dim, cfg.page_tokens,
                max_pages_per_seq, num_splits, num_kv_pages, sm_scale, 1.0, 1.0,
            ),
        )
    elif mode == "extend":
        ext_p_aid, ext_p_off = _p(
            f"paged_ext_{m}_{batch_size}_{Hq}_{Hkv}_{D}_{num_kv_pages}",
            grain.pack_paged_extend_params(
                m, batch_size, Hq, Hkv, D, Q_dim, Q_dim, cfg.page_tokens,
                max_pages_per_seq, num_kv_pages, sm_scale, 1.0, 1.0,
            ),
        )
    elif mode in ("prefill_flash", "prefill_paged"):
        is_paged = 1 if mode == "prefill_paged" else 0
        fp_p_aid, fp_p_off = _p(
            f"flash_{m}_{kv_len_for_flash}_{q_offset_for_flash}_{is_paged}_{num_kv_pages}",
            grain.pack_flash_prefill_params(
                m, kv_len_for_flash, q_offset_for_flash, Hq, Hkv, D,
                Q_dim, KV_dim, KV_dim, Q_dim, cfg.page_tokens, is_paged,
                sm_scale, 1.0, 1.0, num_kv_pages,
            ),
        )

    # 2. Transformer blocks 0 .. L-1
    for l in range(cfg.num_hidden_layers):
        lp = f"L{l}"
        # 2a. Input RMSNorm -> normed_bf16
        ops.append(
            _dispatch_op(
                pso_map["rmsnorm_bf16"],
                (m, 1, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["residual"]),
                    (1, alloc_ids[f"{lp}.input_layernorm"], 0),
                    (2, scratch_aid, scratch_layout["normed"]),
                    (3, rms_p_aid, rms_p_off),
                ],
                barrier_before=2,
            )
        )

        # 2b. Q, K, V projections
        # Q -> q_f32 -> cast to q_bf16
        _emit_linear(
            f"{lp}.q_proj",
            scratch_aid, scratch_layout["normed"],
            scratch_aid, scratch_layout["q_f32"],
            Q_dim, H,
            is_bf16_exempt=False,
            out_bf16_direct=False,
            barrier=2,
        )
        ops.append(
            _dispatch_op(
                pso_map["stage0_f32_to_bf16"],
                ((m * Q_dim + 1023) // 1024, 1, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["q_f32"]),
                    (1, scratch_aid, scratch_layout["q_bf16"]),
                    (2, q_elem_aid, q_elem_off),
                ],
                barrier_before=2,
            )
        )
        # K, V (BF16 exempt) -> k_bf16, v_bf16 directly
        _emit_linear(
            f"{lp}.k_proj",
            scratch_aid, scratch_layout["normed"],
            scratch_aid, scratch_layout["k_bf16"],
            KV_dim, H,
            is_bf16_exempt=True,
            out_bf16_direct=True,
            barrier=0,
        )
        _emit_linear(
            f"{lp}.v_proj",
            scratch_aid, scratch_layout["normed"],
            scratch_aid, scratch_layout["v_bf16"],
            KV_dim, H,
            is_bf16_exempt=True,
            out_bf16_direct=True,
            barrier=0,
        )

        # 2c. Fused QK-RMSNorm + NeoX RoPE in-place on q_bf16, k_bf16
        ops.append(
            _dispatch_op(
                pso_map["qk_rmsnorm_rope_bf16"],
                ((Hq + Hkv + 3) // 4, m, 1),
                (128, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["q_bf16"]),
                    (1, scratch_aid, scratch_layout["k_bf16"]),
                    (2, alloc_ids[f"{lp}.q_norm"], 0),
                    (3, alloc_ids[f"{lp}.k_norm"], 0),
                    (4, alloc_ids["abi.input_positions"], 0),
                    (5, qkr_p_aid, qkr_p_off),
                ],
                barrier_before=2,
            )
        )

        # 2d. Separate capture-safe paged_kv_write (writes into layer l's K & V planes)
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

        # 2e. Attention -> attn_out_bf16
        if mode == "decode":
            ops.append(
                _dispatch_op(
                    pso_map[f"paged_decode_{kv_suffix}"],
                    ((Hq + 3) // 4, num_splits, batch_size),
                    (128, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["q_bf16"]),
                        (1, kv_k_aid, 0),
                        (2, kv_v_aid, 0),
                        (3, alloc_ids["abi.page_block_table"], 0),
                        (4, alloc_ids["abi.seq_lens"], 0),
                        (5, scratch_aid, scratch_layout["partial_o"]),
                        (6, scratch_aid, scratch_layout["partial_lse"]),
                        (7, dec_p_aid, dec_p_off),
                    ],
                    barrier_before=2,
                )
            )
            ops.append(
                _dispatch_op(
                    pso_map["paged_decode_combine"],
                    (Hq, batch_size, 1),
                    (128, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["partial_o"]),
                        (1, scratch_aid, scratch_layout["partial_lse"]),
                        (2, scratch_aid, scratch_layout["attn_out"]),
                        (3, dec_p_aid, dec_p_off),
                    ],
                    barrier_before=2,
                )
            )
        elif mode == "extend":
            ops.append(
                _dispatch_op(
                    pso_map[f"paged_extend_{kv_suffix}"],
                    ((Hq + 3) // 4, m, 1),
                    (128, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["q_bf16"]),
                        (1, kv_k_aid, 0),
                        (2, kv_v_aid, 0),
                        (3, alloc_ids["abi.page_block_table"], 0),
                        (4, alloc_ids["abi.seq_lens"], 0),
                        (5, alloc_ids["abi.req_idx"], 0),
                        (6, alloc_ids["abi.input_positions"], 0),
                        (7, scratch_aid, scratch_layout["attn_out"]),
                        (8, ext_p_aid, ext_p_off),
                    ],
                    barrier_before=2,
                )
            )
        elif mode == "prefill_flash":
            # Contiguous BF16 flash_prefill_nax when BF16 KV, or paged quantized KV
            # (fp8 / 4o6) so quantized KV round-trip is exact.
            if kv_suffix == "bf16":
                ops.append(
                    _dispatch_op(
                        pso_map["flash_prefill_nax_bf16"],
                        ((m + 31) // 32, Hq, 1),
                        (128, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["q_bf16"]),
                            (1, scratch_aid, scratch_layout["k_bf16"]),
                            (2, scratch_aid, scratch_layout["v_bf16"]),
                            (3, alloc_ids["abi.page_block_table"], 0),
                            (4, scratch_aid, scratch_layout["attn_out"]),
                            (5, fp_p_aid, fp_p_off),
                        ],
                        barrier_before=2,
                    )
                )
            else:
                fp_paged_aid, fp_paged_off = _p(
                    f"flash_{kv_suffix}_{m}_{kv_len_for_flash}_{q_offset_for_flash}_{num_kv_pages}",
                    grain.pack_flash_prefill_params(
                        m, kv_len_for_flash, q_offset_for_flash, Hq, Hkv, D,
                        Q_dim, KV_dim, KV_dim, Q_dim, cfg.page_tokens, 1,
                        sm_scale, 1.0, 1.0, num_kv_pages,
                    ),
                )
                ops.append(
                    _dispatch_op(
                        pso_map[f"flash_prefill_nax_{kv_suffix}"],
                        ((m + 31) // 32, Hq, 1),
                        (128, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["q_bf16"]),
                            (1, kv_k_aid, 0),
                            (2, kv_v_aid, 0),
                            (3, alloc_ids["abi.page_block_table"], 0),
                            (4, scratch_aid, scratch_layout["attn_out"]),
                            (5, fp_paged_aid, fp_paged_off),
                        ],
                        barrier_before=2,
                    )
                )
        elif mode == "prefill_paged":
            ops.append(
                _dispatch_op(
                    pso_map[f"flash_prefill_nax_{kv_suffix}"],
                    ((m + 31) // 32, Hq, 1),
                    (128, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["q_bf16"]),
                        (1, kv_k_aid, 0),
                        (2, kv_v_aid, 0),
                        (3, alloc_ids["abi.page_block_table"], 0),
                        (4, scratch_aid, scratch_layout["attn_out"]),
                        (5, fp_p_aid, fp_p_off),
                    ],
                    barrier_before=2,
                )
            )

        # 2f. O projection -> o_f32
        _emit_linear(
            f"{lp}.o_proj",
            scratch_aid, scratch_layout["attn_out"],
            scratch_aid, scratch_layout["o_f32"],
            H, Q_dim,
            is_bf16_exempt=False,
            out_bf16_direct=False,
            barrier=2,
        )

        # 2g. Fused residual += o_f32 + post_attention_layernorm -> normed
        ops.append(
            _dispatch_op(
                pso_map["stage0_residual_rmsnorm_f32_bf16"],
                (m, 1, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["residual"]),
                    (1, scratch_aid, scratch_layout["o_f32"]),
                    (2, alloc_ids[f"{lp}.post_attention_layernorm"], 0),
                    (3, scratch_aid, scratch_layout["normed"]),
                    (4, rms_p_aid, rms_p_off),
                ],
                barrier_before=2,
            )
        )

        # 2h. SwiGLU MLP: gate_proj & up_proj -> gate_f32, up_f32 -> swiglu -> mlp_act_bf16
        _emit_linear(
            f"{lp}.gate_proj",
            scratch_aid, scratch_layout["normed"],
            scratch_aid, scratch_layout["gate_f32"],
            I, H,
            is_bf16_exempt=False,
            out_bf16_direct=False,
            barrier=2,
        )
        _emit_linear(
            f"{lp}.up_proj",
            scratch_aid, scratch_layout["normed"],
            scratch_aid, scratch_layout["up_f32"],
            I, H,
            is_bf16_exempt=False,
            out_bf16_direct=False,
            barrier=0,
        )
        ops.append(
            _dispatch_op(
                pso_map["stage0_swiglu_f32_to_bf16"],
                ((I + 255) // 256, m, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["gate_f32"]),
                    (1, scratch_aid, scratch_layout["up_f32"]),
                    (2, scratch_aid, scratch_layout["mlp_act"]),
                    (3, swiglu_p_aid, swiglu_p_off),
                ],
                barrier_before=2,
            )
        )

        # 2i. down_proj -> o_f32, then fused residual += o_f32
        _emit_linear(
            f"{lp}.down_proj",
            scratch_aid, scratch_layout["mlp_act"],
            scratch_aid, scratch_layout["o_f32"],
            H, I,
            is_bf16_exempt=False,
            out_bf16_direct=False,
            barrier=2,
        )
        ops.append(
            _dispatch_op(
                pso_map["stage0_residual_add_f32_bf16"],
                ((m * H + 1023) // 1024, 1, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["residual"]),
                    (1, scratch_aid, scratch_layout["o_f32"]),
                    (2, h_elem_aid, h_elem_off),
                ],
                barrier_before=2,
            )
        )

    # 3. Final RMSNorm & LM head
    if terminal_gather_last_row:
        # Gather single final prompt row (`abi.save_token_rows[0] = max(q_len - 1, 0)`) into h_last[1, H],
        # run M=1 final_rmsnorm -> normed[1, H], and M=1 exact BF16 lm_head -> abi.logits_out[1, V].
        last_g_aid, last_g_off = _p(
            f"gather_last_{m}_{H}",
            grain.pack_gather_rows_params(1, m, 1, H, H, H),
        )
        ops.append(
            _dispatch_op(
                pso_map["gather_rows_bf16"],
                ((H + 255) // 256, 1, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["residual"]),
                    (1, alloc_ids["abi.save_token_rows"], 0),
                    (2, scratch_aid, scratch_layout["h_last"]),
                    (3, last_g_aid, last_g_off),
                ],
                barrier_before=2,
            )
        )
        if include_final_norm:
            rms1_aid, rms1_off = _p(
                f"rmsnorm_1_{H}",
                grain.pack_rmsnorm_params(1, H, H, H, cfg.rms_norm_eps, H),
            )
            ops.append(
                _dispatch_op(
                    pso_map["rmsnorm_bf16"],
                    (1, 1, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["h_last"]),
                        (1, alloc_ids["final_norm"], 0),
                        (2, scratch_aid, scratch_layout["normed"]),
                        (3, rms1_aid, rms1_off),
                    ],
                    barrier_before=2,
                )
            )
        if include_lm_head:
            lm_prefix = "embed_tokens" if cfg.tie_word_embeddings else "lm_head"
            lm_w_aid = alloc_ids[f"{lm_prefix}.w"]
            lm1_aid, lm1_off = _p(
                f"gemm_1_{V}_{H}",
                grain.pack_gemm_params(1, V, H, H, H, V, 0, 0),
            )
            ops.append(
                _dispatch_op(
                    pso_map["stage0_gemv_bf16_f32"],
                    ((V + 3) // 4, 1, 1),
                    (128, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["normed"] if include_final_norm else scratch_layout["h_last"]),
                        (1, lm_w_aid, 0),
                        (2, alloc_ids["abi.logits_out"], 0),
                        (3, lm1_aid, lm1_off),
                    ],
                    barrier_before=2,
                )
            )
    else:
        if include_final_norm:
            ops.append(
                _dispatch_op(
                    pso_map["rmsnorm_bf16"],
                    (m, 1, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["residual"]),
                        (1, alloc_ids["final_norm"], 0),
                        (2, scratch_aid, scratch_layout["normed"]),
                        (3, rms_p_aid, rms_p_off),
                    ],
                    barrier_before=2,
                )
            )

        if include_save_hidden and state_row_bytes > 0:
            sh_aid, sh_off = _p(
                f"save_hid_{batch_size}_{m}_{H}_{num_state_rows}_{state_row_bytes}",
                grain.pack_save_hidden_params(batch_size, m, H, H, num_state_rows, state_row_bytes, 0),
            )
            ops.append(
                _dispatch_op(
                    pso_map["save_hidden_bf16"],
                    ((H + 255) // 256, batch_size, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["normed"]),
                        (1, alloc_ids["abi.save_token_rows"], 0),
                        (2, alloc_ids["abi.live_state_rows"], 0),
                        (3, alloc_ids["abi.active_mask"], 0),
                        (4, alloc_ids["state.continuation_pool"], 0),
                        (5, sh_aid, sh_off),
                    ],
                    barrier_before=2,
                )
            )

        # 4. LM head (exact BF16 tied or untied) -> abi.logits_out (FP32)
        if include_lm_head:
            lm_prefix = "embed_tokens" if cfg.tie_word_embeddings else "lm_head"
            _emit_linear(
                lm_prefix,
                scratch_aid, scratch_layout["normed"],
                alloc_ids["abi.logits_out"], 0,
                V, H,
                is_bf16_exempt=True,
                out_bf16_direct=False,
                barrier=2,
            )

    return ops


def _compute_scratch_layout(cfg: Qwen3DenseConfig, max_m: int, max_splits: int = 4) -> tuple[dict[str, int], int]:
    """Compute non-overlapping 256 B-aligned scratch offsets for up to ``max_m`` tokens."""
    H = cfg.hidden_size
    I = cfg.intermediate_size
    Q_dim = cfg.num_attention_heads * cfg.head_dim
    KV_dim = cfg.num_key_value_heads * cfg.head_dim
    max_k_pad = align_up(max(H, Q_dim, I), 256)

    cur = 0

    def _alloc(nbytes: int) -> int:
        nonlocal cur
        off = align_up(cur, 256)
        cur = off + align_up(max(nbytes, 256), 256)
        return off

    layout: dict[str, int] = {
        "residual": _alloc(max_m * H * 2),
        "normed": _alloc(max_m * H * 2),
        "h_last": _alloc(H * 2),
        "q_f32": _alloc(max_m * Q_dim * 4),
        "q_bf16": _alloc(max_m * Q_dim * 2),
        "k_bf16": _alloc(max_m * KV_dim * 2),
        "v_bf16": _alloc(max_m * KV_dim * 2),
        "attn_out": _alloc(max_m * Q_dim * 2),
        "o_f32": _alloc(max_m * H * 4),
        "gate_f32": _alloc(max_m * I * 4),
        "up_f32": _alloc(max_m * I * 4),
        "mlp_act": _alloc(max_m * I * 2),
        "partial_o": _alloc(max_m * max_splits * Q_dim * 4),
        "partial_lse": _alloc(max_m * max_splits * cfg.num_attention_heads * 4),
        "act_half": _alloc(max_m * max_k_pad * 2),
        "act_i8": _alloc(max_m * max_k_pad),
        "act_mxfp8_scales": _alloc(max_m * (max_k_pad // 32)),
        "act_row_scales": _alloc(max_m * 4),
        "lin_f32_tmp": _alloc(max_m * max(Q_dim, KV_dim, H) * 4),
    }
    return layout, align_up(cur, INGOT_PAGE_ALIGN_BYTES)


def export_stage0_ingot(
    *,
    output_path: str | Path,
    arm_name: str = "mxfp4",
    kv_precision: str = "auto",
    calibration_preset: str | None = None,
    calibration_tokens: list[int] | None = None,
    promote_layers_to_int8: tuple[int, ...] | list[int] = (),
    config: Qwen3DenseConfig = QWEN3_4B_GEOMETRY,
    output_format: str = "packed",
    checkpoint_dir: str | Path | None = None,
    source_format: str = "hf",
    model_id: str | None = None,
    seed: int = 20261214,
    initializer_range: float | None = None,
    residual_scale: float = 1.0,
    fast_synthetic_full_scale: bool = False,
    signing_key_hex: str | None = None,
    publisher_id: str = "superalloy-stage0",
    max_active: int = STAGE0_MAX_ACTIVE,
    num_kv_pages: int = 64,
    num_state_rows: int = 16,
    max_scratch_tokens: int = 64,
    for_live_serving: bool = False,
) -> ExportedStage0Bundle:
    """Export a real, GPU-executable, Ed25519-signed 16 KiB ``ingot`` for Stage 0 / Rung 0 ``Qwen3Dense``."""
    if source_format not in ("hf", "mlx_affine", "gguf"):
        raise ValueError(
            f"Unsupported source_format {source_format!r}; expected 'hf', 'mlx_affine', or 'gguf'"
        )
    if calibration_preset is not None and calibration_preset not in VALID_CALIBRATION_PRESETS:
        raise ValueError(
            f"Unsupported calibration_preset {calibration_preset!r}; expected None or one of "
            f"{sorted(VALID_CALIBRATION_PRESETS)}"
        )
    arm = QWEN3_DENSE_RECIPE.get_arm(arm_name)
    resolved_kv = _resolve_exporter_kv_precision(arm_name, kv_precision)
    out_path = Path(output_path)

    # 1. Load or synthesize weights
    ref_model: Qwen3ModelReference | None = None
    hf_weights: Qwen3ModelWeights | None = None
    tokenizer_bytes: bytes | None = None
    chat_template_bytes: bytes = DEFAULT_CHAT_TEMPLATE_JINJA

    if checkpoint_dir is not None:
        ckpt = Path(checkpoint_dir)
        if source_format == "hf":
            config, hf_weights = load_hf_qwen3_weights(ckpt)
        else:
            config, hf_weights = load_external_qwen3_weights(ckpt, source_format)
        if ckpt.is_dir():
            tokenizer_bytes, chat_template_bytes = load_hf_frontend_assets(ckpt, config.vocab_size)
    elif not fast_synthetic_full_scale:
        ref_model = make_seeded_qwen3_reference(
            config,
            seed=seed,
            dtype=torch.float64,
            max_rope_len=max(256, config.page_tokens * num_kv_pages),
            initializer_range=initializer_range,
            residual_scale=residual_scale,
        )
        hf_weights = ref_model.weights

    if tokenizer_bytes is None:
        tokenizer_bytes = _build_default_tokenizer_json(config.vocab_size)

    # 2. Pack all 16 KiB-aligned PersistentWeights payloads & register symbolic Allocation IDs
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

    # Embedding (and tied/untied lm_head)
    if hf_weights is not None:
        emb_np = hf_weights.embed_tokens.detach().cpu().numpy()
        emb_blobs, emb_raw_n = _pack_linear_weight(emb_np, arm_name, is_bf16_exempt=True)
    else:
        emb_blobs, emb_raw_n = _make_fast_full_scale_blobs(
            config.vocab_size, config.hidden_size, arm_name, 0, 1, is_bf16_exempt=True
        )
    _add_persistent("embed_tokens.w", emb_blobs["w"])
    total_weight_bytes += emb_raw_n
    # lm_head is always read on C1 decode (either tied embed_tokens or separate lm_head)
    if not config.tie_word_embeddings:
        if hf_weights is not None and hf_weights.lm_head is not None:
            lm_blobs, lm_raw_n = _pack_linear_weight(
                hf_weights.lm_head.detach().cpu().numpy(), arm_name, is_bf16_exempt=True
            )
        else:
            lm_blobs, lm_raw_n = _make_fast_full_scale_blobs(
                config.vocab_size, config.hidden_size, arm_name, 0, 2, is_bf16_exempt=True
            )
        _add_persistent("lm_head.w", lm_blobs["w"])
        total_weight_bytes += lm_raw_n
        weight_bytes_per_decode_step += lm_raw_n
    else:
        weight_bytes_per_decode_step += emb_raw_n

    # Optional streaming layer-by-layer calibration state (processes 1 layer at a time -> <12 GiB RAM)
    promoted_layer_set = {int(idx) for idx in promote_layers_to_int8}
    proj_arm_overrides: dict[str, str] = {}
    calib_hidden: torch.Tensor | None = None
    calib_pos: torch.Tensor | None = None
    calib_cos: torch.Tensor | None = None
    calib_sin: torch.Tensor | None = None
    calib_num_tokens = 0
    need_hessians = calibration_preset in ("superalloy-mxfp4", "superalloy-w4a8")

    if calibration_preset is not None and hf_weights is not None:
        if calibration_tokens is not None:
            calib_toks = [int(t) for t in calibration_tokens]
        else:
            calib_toks = tokenize_calibration_corpus(
                tokenizer_bytes,
                config.vocab_size,
                num_tokens=min(512, config.context_limit),
                synthetic=(checkpoint_dir is None),
            )
        calib_num_tokens = len(calib_toks)
        c_dtype = hf_weights.embed_tokens.dtype
        c_device = hf_weights.embed_tokens.device
        tok_t = torch.tensor(calib_toks, dtype=torch.long, device=c_device)
        calib_pos = torch.arange(calib_num_tokens, dtype=torch.long, device=c_device)
        calib_cos, calib_sin = precompute_rope_cos_sin(
            config.head_dim,
            max(calib_num_tokens + 16, 64),
            rope_theta=config.rope_theta,
            dtype=c_dtype,
            device=c_device,
        )
        with torch.no_grad():
            calib_hidden = torch.nn.functional.embedding(tok_t, hf_weights.embed_tokens)

    # Per-layer weights
    for l in range(config.num_hidden_layers):
        lp = f"L{l}"
        if hf_weights is not None:
            lw = hf_weights.layers[l]
            h_in: np.ndarray | None = None
            h_o: np.ndarray | None = None
            h_post: np.ndarray | None = None
            h_down: np.ndarray | None = None
            lw_eff = lw

            if calibration_preset is not None and calib_hidden is not None:
                assert calib_pos is not None and calib_cos is not None and calib_sin is not None
                calib_hidden, layer_stats = forward_one_layer_collect_stats(
                    config,
                    lw,
                    calib_hidden,
                    calib_pos,
                    calib_cos,
                    calib_sin,
                    collect_hessians=need_hessians,
                )
                if calibration_preset in ("superalloy-int8", "superalloy-w4a8"):
                    lw_eff, sq_scales = apply_smoothquant_to_block(
                        lw,
                        act_absmax_in=layer_stats.act_absmax_in,
                        act_absmax_post=layer_stats.act_absmax_post,
                        act_absmax_down=layer_stats.act_absmax_down,
                        alpha=0.5,
                    )
                    h_in = _rescale_hessian(layer_stats.h_in, sq_scales["s_in"])
                    h_o = layer_stats.h_o
                    h_post = _rescale_hessian(layer_stats.h_post, sq_scales["s_post"])
                    h_down = _rescale_hessian(layer_stats.h_down, sq_scales["s_down"])
                else:
                    h_in = layer_stats.h_in
                    h_o = layer_stats.h_o
                    h_post = layer_stats.h_post
                    h_down = layer_stats.h_down
                del layer_stats

            norm_items = [
                ("input_layernorm", lw_eff.input_layernorm),
                ("q_norm", lw_eff.q_norm),
                ("k_norm", lw_eff.k_norm),
                ("post_attention_layernorm", lw_eff.post_attention_layernorm),
            ]
            for nname, ntensor in norm_items:
                raw_n = np.ascontiguousarray(ntensor.detach().cpu().numpy(), dtype=np.float32).tobytes()
                _add_persistent(f"{lp}.{nname}", raw_n)
                total_weight_bytes += len(raw_n)
                weight_bytes_per_decode_step += len(raw_n)

            proj_items = [
                ("q_proj", lw_eff.q_proj, False, h_in),
                ("k_proj", lw_eff.k_proj, True, None),
                ("v_proj", lw_eff.v_proj, True, None),
                ("o_proj", lw_eff.o_proj, False, h_o),
                ("gate_proj", lw_eff.gate_proj, False, h_post),
                ("up_proj", lw_eff.up_proj, False, h_post),
                ("down_proj", lw_eff.down_proj, False, h_down),
            ]
            for pname, ptensor, exempt, proj_h in proj_items:
                proj_key = f"{lp}.{pname}"
                eff_arm = arm_name
                if not exempt and l in promoted_layer_set and arm_name == "pqa8":
                    eff_arm = "w8a8_int8"
                    proj_arm_overrides[proj_key] = eff_arm
                blobs, raw_n = _pack_linear_weight(
                    ptensor.detach().cpu().numpy(),
                    eff_arm,
                    is_bf16_exempt=exempt,
                    hessian=proj_h,
                    calibration_preset=calibration_preset,
                )
                for suf, bdata in blobs.items():
                    _add_persistent(f"{proj_key}.{suf}", bdata)
                total_weight_bytes += raw_n
                weight_bytes_per_decode_step += raw_n

            # Free per-layer Hessians immediately so peak calibration RAM stays < 12 GiB.
            del h_in, h_o, h_post, h_down, lw_eff
        else:
            for nname, dim in [
                ("input_layernorm", config.hidden_size),
                ("q_norm", config.head_dim),
                ("k_norm", config.head_dim),
                ("post_attention_layernorm", config.hidden_size),
            ]:
                raw_n = np.ones(dim, dtype=np.float32).tobytes()
                _add_persistent(f"{lp}.{nname}", raw_n)
                total_weight_bytes += len(raw_n)
                weight_bytes_per_decode_step += len(raw_n)

            proj_specs = [
                ("q_proj", config.q_proj_out_features, config.hidden_size, False, 10),
                ("k_proj", config.kv_proj_out_features, config.hidden_size, True, 11),
                ("v_proj", config.kv_proj_out_features, config.hidden_size, True, 12),
                ("o_proj", config.hidden_size, config.q_proj_out_features, False, 13),
                ("gate_proj", config.intermediate_size, config.hidden_size, False, 14),
                ("up_proj", config.intermediate_size, config.hidden_size, False, 15),
                ("down_proj", config.hidden_size, config.intermediate_size, False, 16),
            ]
            for pname, n_out, k_in, exempt, salt in proj_specs:
                blobs, raw_n = _make_fast_full_scale_blobs(
                    n_out, k_in, arm_name, l, salt, is_bf16_exempt=exempt
                )
                for suf, bdata in blobs.items():
                    _add_persistent(f"{lp}.{pname}.{suf}", bdata)
                total_weight_bytes += raw_n
                weight_bytes_per_decode_step += raw_n

    # Final norm weight (FP32)
    if hf_weights is not None:
        fn_raw = np.ascontiguousarray(hf_weights.final_norm.detach().cpu().numpy(), dtype=np.float32).tobytes()
    else:
        fn_raw = np.ones(config.hidden_size, dtype=np.float32).tobytes()
    _add_persistent("final_norm", fn_raw)
    total_weight_bytes += len(fn_raw)
    weight_bytes_per_decode_step += len(fn_raw)

    # 3. ABI 6 & Step Runtime RetainedStorage + ScratchArena + Dynamic STATE_ROWS / KV_PAGES
    lane_cap = 1 << (max_active - 1).bit_length()
    if for_live_serving:
        max_scratch_tokens = max(max_scratch_tokens, 256)
    T = STAGE0_COMPLETION_TOKEN_CAPACITY_T
    cont_spec = build_qwen3_continuation_layout(config, max_active=max_active, snapshot_rows=max(num_state_rows - max_active - 1, 4))
    kv_elem_bytes = 2 if resolved_kv == "bf16" else 1
    kv_unit_bytes = kv_unit_bytes_for_precision(resolved_kv, config)
    eos_id, eos_ids = _resolve_eos_token_ids(
        Path(checkpoint_dir) if checkpoint_dir is not None else None,
        config.vocab_size,
    )

    _add_retained("executor.frame_index", 256)
    _add_retained("executor.submission_sequence", 256)
    _add_retained("executor.completion_records", 2 * lane_cap * (16 + T) * 8)
    _add_retained("abi.request_slots", lane_cap * 4)
    _add_retained("abi.request_gens", lane_cap * 8)
    _add_retained("abi.query_lengths", lane_cap * 4)
    _add_retained("abi.prompt_tokens", max(max_scratch_tokens, lane_cap) * 4)
    _add_retained("abi.prompt_positions", max(max_scratch_tokens, lane_cap) * 4)
    _add_retained("abi.decode_tokens", lane_cap * 4)
    _add_retained("abi.decode_positions", lane_cap * 4)
    _add_retained("abi.consumed_tokens", lane_cap * 8)
    _add_retained("abi.sampling_params", lane_cap * 32)
    _add_retained("abi.prefill_row", 256)
    _add_retained("abi.grammar_mask", lane_cap * ((config.vocab_size + 31) // 32) * 4)
    _add_retained("abi.step_state", lane_cap * 4 * 8)
    _add_retained("abi.input_token_ids", max(max_scratch_tokens, lane_cap) * 4)
    _add_retained("abi.input_positions", max(max_scratch_tokens, lane_cap) * 4)
    _add_retained("abi.kv_write_slots", max(max_scratch_tokens, lane_cap) * 4)
    if for_live_serving:
        req_pages = math.ceil(config.context_limit / config.page_tokens)
        # Keep `lane_cap * max_pages_per_seq * 4` an exact multiple of 256 B so
        # `alloc.buffer.len() // (lane_cap * 4) == max_pages_per_seq` with zero padding skew.
        stride_quantum = max(16, 64 // min(lane_cap, 64))
        max_pages_per_seq = min(64, align_up(max(16, req_pages), stride_quantum))
    else:
        max_pages_per_seq = max(64, num_kv_pages)
    _add_retained("abi.page_block_table", lane_cap * max_pages_per_seq * 4)
    _add_retained("abi.seq_lens", lane_cap * 4)
    _add_retained("abi.req_idx", max(max_scratch_tokens, lane_cap) * 4)
    _add_retained("abi.live_state_rows", lane_cap * 4)
    _add_retained("abi.src_state_rows", lane_cap * 4)
    _add_retained("abi.dst_state_rows", lane_cap * 4)
    _add_retained("abi.active_mask", lane_cap * 4)
    _add_retained("abi.save_token_rows", lane_cap * 4)
    _add_retained("abi.sampling_cfgs", lane_cap * 48)
    _add_retained("abi.completion_inputs", lane_cap * 48)
    _add_retained("abi.rng_seeds", lane_cap * 8)
    _add_retained("abi.rng_counters", lane_cap * 8)
    _add_retained("abi.sampled_tokens", lane_cap * 4)
    _add_retained("abi.sampled_errors", lane_cap * 4)
    _add_retained("abi.penalty_hist", lane_cap * config.vocab_size * 4)
    _add_retained("abi.completion_logprobs", 2 * lane_cap * T * 42 * 4)
    logits_rows = lane_cap if for_live_serving else max(max_scratch_tokens, lane_cap)
    _add_retained("abi.logits_out", logits_rows * config.vocab_size * 4)

    scratch_layout, scratch_bytes = _compute_scratch_layout(config, max_m=max(max_scratch_tokens, lane_cap))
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

    # Dynamic STATE_ROWS (ContinuationPool)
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
                "maximum": max(num_state_rows, 1 + max_active * 8),
            },
        }
    )

    # Dynamic KV_PAGES (one K plane + one V plane per layer, indexed by unified PageId!)
    kv_planes_contract: list[dict[str, Any]] = []
    max_kv_pages_contract = max(num_kv_pages, (config.context_limit // config.page_tokens))
    for l in range(config.num_hidden_layers):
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

    # Reserve params.table allocation ID now; populate payload bytes after building programs
    param_aid = next_id
    next_id += 1
    alloc_ids["params.table"] = param_aid
    param_arena = _ParamArena()

    # 4. Build compile specs & SerializedProgramBundle
    compile_specs, pipeline_specs = _build_kernel_source_specs(
        arm_name=arm_name, kv_precision=resolved_kv
    )
    pso_map = {spec["archive_label"]: idx for idx, spec in enumerate(pipeline_specs)}

    programs_serialized: list[dict[str, Any]] = []
    graphs_contract: list[dict[str, Any]] = []

    def _common_forge_inputs() -> list[dict[str, Any]]:
        return [
            {"allocation_id": alloc_ids["executor.frame_index"], "byte_offset": 0, "source": 21, "indexing": 1},
            {"allocation_id": alloc_ids["executor.submission_sequence"], "byte_offset": 0, "source": 22, "indexing": 1},
            {"allocation_id": alloc_ids["abi.request_slots"], "byte_offset": 0, "source": 2, "indexing": 2},
            {"allocation_id": alloc_ids["abi.request_gens"], "byte_offset": 0, "source": 3, "indexing": 2},
            {"allocation_id": alloc_ids["abi.grammar_mask"], "byte_offset": 0, "source": 18, "indexing": 2},
        ]

    def _live_forge_inputs(is_prefill: bool) -> list[dict[str, Any]]:
        tok_alloc = alloc_ids["abi.prompt_tokens" if is_prefill else "abi.decode_tokens"]
        pos_alloc = alloc_ids["abi.prompt_positions" if is_prefill else "abi.decode_positions"]
        tok_indexing = 4 if is_prefill else 2
        return [
            {"allocation_id": alloc_ids["executor.frame_index"], "byte_offset": 0, "source": 21, "indexing": 1},
            {"allocation_id": alloc_ids["executor.submission_sequence"], "byte_offset": 0, "source": 22, "indexing": 1},
            {"allocation_id": alloc_ids["abi.request_slots"], "byte_offset": 0, "source": 2, "indexing": 2},
            {"allocation_id": alloc_ids["abi.request_gens"], "byte_offset": 0, "source": 3, "indexing": 2},
            {"allocation_id": alloc_ids["abi.query_lengths"], "byte_offset": 0, "source": 5, "indexing": 2},
            {"allocation_id": tok_alloc, "byte_offset": 0, "source": 7, "indexing": tok_indexing},
            {"allocation_id": pos_alloc, "byte_offset": 0, "source": 9, "indexing": tok_indexing},
            {"allocation_id": alloc_ids["abi.page_block_table"], "byte_offset": 0, "source": 10, "indexing": 2},
            {"allocation_id": alloc_ids["abi.consumed_tokens"], "byte_offset": 0, "source": 14, "indexing": 2},
            {"allocation_id": alloc_ids["abi.rng_seeds"], "byte_offset": 0, "source": 16, "indexing": 2},
            {"allocation_id": alloc_ids["abi.sampling_params"], "byte_offset": 0, "source": 17, "indexing": 2},
            {"allocation_id": alloc_ids["abi.grammar_mask"], "byte_offset": 0, "source": 18, "indexing": 2},
        ]

    def _build_live_serving_program(
        prog_name: str,
        prog_kind: str,
        batch_cap: int,
        token_cap: int,
        prefill_cap: int,
    ) -> None:
        is_prefill = prog_kind in ("prefill", "terminal_prefill")
        is_terminal_prefill = prog_kind == "terminal_prefill"
        is_decode = prog_kind == "decode"
        fsp_off = param_arena.add(
            f"fsp_{batch_cap}_{lane_cap}_{T}_{config.vocab_size}_{max_pages_per_seq}_{token_cap}_{prog_kind}",
            _pack_forge_step_params(
                b=batch_cap,
                c=lane_cap,
                t=T,
                vocab_size=config.vocab_size,
                page_tokens=config.page_tokens,
                max_pages_per_seq=max_pages_per_seq,
                token_cap=token_cap,
                max_generated=64,
                eos_token_id=eos_id,
                is_decode=1 if is_decode else 0,
                temperature=QWEN3_4B_DEFAULT_SAMPLING.temperature,
                top_p=QWEN3_4B_DEFAULT_SAMPLING.top_p,
                top_k=min(QWEN3_4B_DEFAULT_SAMPLING.top_k, config.vocab_size),
            ),
        )
        ops: list[dict[str, Any]] = []
        if is_prefill:
            # Step 0: prepare dynamic chunked/full prefill inputs from forge's staged ValueSource buffers
            ops.append(
                _dispatch_op(
                    pso_map["stage0_prepare_prefill_step"],
                    ((token_cap + 255) // 256, 1, 1),
                    (min(token_cap, 256), 1, 1),
                    [
                        (0, alloc_ids["abi.request_slots"], 0),
                        (1, alloc_ids["abi.request_gens"], 0),
                        (2, alloc_ids["abi.query_lengths"], 0),
                        (3, alloc_ids["abi.prompt_tokens"], 0),
                        (4, alloc_ids["abi.prompt_positions"], 0),
                        (5, alloc_ids["abi.page_block_table"], 0),
                        (6, alloc_ids["abi.consumed_tokens"], 0),
                        (7, alloc_ids["abi.sampling_params"], 0),
                        (8, alloc_ids["abi.step_state"], 0),
                        (9, alloc_ids["abi.input_token_ids"], 0),
                        (10, alloc_ids["abi.input_positions"], 0),
                        (11, alloc_ids["abi.kv_write_slots"], 0),
                        (12, alloc_ids["abi.req_idx"], 0),
                        (13, alloc_ids["abi.seq_lens"], 0),
                        (14, alloc_ids["abi.save_token_rows"], 0),
                        (15, alloc_ids["abi.sampling_cfgs"], 0),
                        (16, alloc_ids["abi.completion_inputs"], 0),
                        (17, alloc_ids["abi.rng_counters"], 0),
                        (18, param_aid, fsp_off),
                    ],
                    barrier_before=0,
                )
            )
            # Step 1: Real grain transformer forward pass via dynamic paged_extend (exact causal masking
            # for both single-chunk and multi-chunk dynamic q_len <= token_cap with zero padding leak!)
            ops.extend(
                _build_transformer_ops(
                    cfg=config,
                    arm_name=arm_name,
                    m=token_cap,
                    batch_size=1,
                    mode="extend",
                    alloc_ids=alloc_ids,
                    param_arena=param_arena,
                    pso_map=pso_map,
                    scratch_layout=scratch_layout,
                    num_kv_pages=max_kv_pages_contract,
                    kv_precision=resolved_kv,
                    proj_arm_overrides=proj_arm_overrides,
                    num_splits=1,
                    include_lm_head=is_terminal_prefill,
                    include_final_norm=is_terminal_prefill,
                    terminal_gather_last_row=is_terminal_prefill,
                    include_save_hidden=False,
                    first_op_barrier=2,
                    max_pages_per_seq=max_pages_per_seq,
                )
            )
            if not is_terminal_prefill:
                # Encoder-only Prefill: skip lm_head & sampling, write ABI 6 completion frame directly
                ops.append(
                    _dispatch_op(
                        pso_map["stage0_finalize_prefill_only"],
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
                            (7, param_aid, fsp_off),
                        ],
                        barrier_before=2,
                    )
                )
        else:
            # Step 0: prepare per-lane autoregressive decode inputs from forge's staged ValueSource buffers
            ops.append(
                _dispatch_op(
                    pso_map["stage0_prepare_decode_step"],
                    (1, 1, 1),
                    (max(batch_cap, 1), 1, 1),
                    [
                        (0, alloc_ids["abi.request_slots"], 0),
                        (1, alloc_ids["abi.request_gens"], 0),
                        (2, alloc_ids["abi.decode_tokens"], 0),
                        (3, alloc_ids["abi.decode_positions"], 0),
                        (4, alloc_ids["abi.page_block_table"], 0),
                        (5, alloc_ids["abi.consumed_tokens"], 0),
                        (6, alloc_ids["abi.sampling_params"], 0),
                        (7, alloc_ids["abi.step_state"], 0),
                        (8, alloc_ids["abi.input_token_ids"], 0),
                        (9, alloc_ids["abi.input_positions"], 0),
                        (10, alloc_ids["abi.kv_write_slots"], 0),
                        (11, alloc_ids["abi.seq_lens"], 0),
                        (12, alloc_ids["abi.sampling_cfgs"], 0),
                        (13, alloc_ids["abi.completion_inputs"], 0),
                        (14, alloc_ids["abi.rng_counters"], 0),
                        (15, param_aid, fsp_off),
                    ],
                    barrier_before=0,
                )
            )
            # Step 1: Real grain transformer forward pass on GPU (batch_cap tokens, decode mode)
            ops.extend(
                _build_transformer_ops(
                    cfg=config,
                    arm_name=arm_name,
                    m=batch_cap,
                    batch_size=batch_cap,
                    mode="decode",
                    alloc_ids=alloc_ids,
                    param_arena=param_arena,
                    pso_map=pso_map,
                    scratch_layout=scratch_layout,
                    num_kv_pages=max_kv_pages_contract,
                    kv_precision=resolved_kv,
                    proj_arm_overrides=proj_arm_overrides,
                    num_splits=1,
                    include_lm_head=True,
                    include_save_hidden=False,
                    first_op_barrier=2,
                    max_pages_per_seq=max_pages_per_seq,
                )
            )

        if is_terminal_prefill or is_decode:
            # Step 2: Real grain Philox GPU sampler (honoring sampling_params & grammar_mask!)
            mask_words = (config.vocab_size + 31) // 32
            ps_off = param_arena.add(
                f"philox_{batch_cap}_{lane_cap}_{config.vocab_size}",
                grain.pack_philox_sample_params(batch_cap, lane_cap, config.vocab_size, config.vocab_size, 0, mask_words),
            )
            ops.append(
                _dispatch_op(
                    pso_map["philox_sample_f32"],
                    (batch_cap, 1, 1),
                    (256, 1, 1),
                    [
                        (0, alloc_ids["abi.logits_out"], 0),
                        (1, alloc_ids["abi.penalty_hist"], 0),
                        (2, alloc_ids["abi.grammar_mask"], 0),
                        (3, alloc_ids["abi.sampling_cfgs"], 0),
                        (4, alloc_ids["abi.rng_seeds"], 0),
                        (5, alloc_ids["abi.rng_counters"], 0),
                        (6, alloc_ids["abi.sampled_tokens"], 0),
                        (7, alloc_ids["abi.sampled_errors"], 0),
                        (8, param_aid, ps_off),
                    ],
                    barrier_before=2,
                )
            )
            # Step 3: Clear unused lanes then finalize ABI 6 (16 + T) completion records
            ops.append(
                _dispatch_op(
                    pso_map["stage0_clear_completion_frame"],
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
            cf_off = param_arena.add(
                f"cfin_{batch_cap}_{lane_cap}_{T}",
                grain.pack_completion_finalize_params(batch_cap, lane_cap, T, 1, -1),
            )
            ops.append(
                _dispatch_op(
                    pso_map["completion_finalize_abi6"],
                    ((batch_cap + 31) // 32, 1, 1),
                    (32, 1, 1),
                    [
                        (0, alloc_ids["abi.completion_inputs"], 0),
                        (1, alloc_ids["abi.sampled_tokens"], 0),
                        (2, alloc_ids["abi.sampled_errors"], 0),
                        (3, alloc_ids["executor.frame_index"], 0),
                        (4, alloc_ids["executor.submission_sequence"], 0),
                        (5, alloc_ids["executor.completion_records"], 0),
                        (6, param_aid, cf_off),
                    ],
                    barrier_before=2,
                )
            )
            # Step 4: Persist per-slot generated_count & rng_counter after valid sample
            ops.append(
                _dispatch_op(
                    pso_map["stage0_commit_forge_step"],
                    (1, 1, 1),
                    (max(batch_cap, 1), 1, 1),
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

        programs_serialized.append({"name": prog_name, "ops": ops})
        graphs_contract.append(
            {
                "name": prog_name,
                "kind": prog_kind,
                "batch_capacity": batch_cap,
                "token_capacity": token_cap,
                "prefill_capacity": prefill_cap,
                "packed_token_capacity": token_cap,
                "state_rows_per_request": 1,
                "inputs": _live_forge_inputs(is_prefill=is_prefill),
            }
        )

    if for_live_serving:
        _build_live_serving_program("prefill_128", "prefill", 1, 128, 128)
        _build_live_serving_program("terminal_prefill_128", "terminal_prefill", 1, 128, 128)
        _build_live_serving_program("prefill_256", "prefill", 1, 256, 256)
        _build_live_serving_program("terminal_prefill_256", "terminal_prefill", 1, 256, 256)
        _build_live_serving_program("decode_b1", "decode", 1, 1, 0)
        _build_live_serving_program("decode_b4", "decode", lane_cap, lane_cap, 0)
    else:
        # Build canonical C1 decode program (and B=4 decode) directly in SerializedProgramBundle
        dec_b1_ops = _build_transformer_ops(
            cfg=config,
            arm_name=arm_name,
            m=1,
            batch_size=1,
            mode="decode",
            alloc_ids=alloc_ids,
            param_arena=param_arena,
            pso_map=pso_map,
            scratch_layout=scratch_layout,
            num_kv_pages=num_kv_pages,
            kv_precision=resolved_kv,
            proj_arm_overrides=proj_arm_overrides,
            num_splits=1,
            include_lm_head=True,
            include_save_hidden=False,
            max_pages_per_seq=max_pages_per_seq,
        )
        programs_serialized.append({"name": "decode_b1", "ops": dec_b1_ops})
        graphs_contract.append(
            {
                "name": "decode_b1",
                "kind": "decode",
                "batch_capacity": 1,
                "token_capacity": 1,
                "prefill_capacity": 0,
                "packed_token_capacity": 1,
                "state_rows_per_request": 1,
                "inputs": _common_forge_inputs(),
            }
        )
        tp_ops = _build_transformer_ops(
            cfg=config,
            arm_name=arm_name,
            m=min(16, max_scratch_tokens),
            batch_size=1,
            mode="prefill_flash",
            alloc_ids=alloc_ids,
            param_arena=param_arena,
            pso_map=pso_map,
            scratch_layout=scratch_layout,
            num_kv_pages=num_kv_pages,
            kv_precision=resolved_kv,
            proj_arm_overrides=proj_arm_overrides,
            kv_len_for_flash=min(16, max_scratch_tokens),
            q_offset_for_flash=0,
            include_lm_head=True,
            include_save_hidden=True,
            state_row_bytes=cont_spec.row_bytes,
            num_state_rows=num_state_rows,
            max_pages_per_seq=max_pages_per_seq,
        )
        programs_serialized.append({"name": "terminal_prefill_16", "ops": tp_ops})
        graphs_contract.append(
            {
                "name": "terminal_prefill_16",
                "kind": "terminal_prefill",
                "batch_capacity": 1,
                "token_capacity": min(16, max_scratch_tokens),
                "prefill_capacity": min(16, max_scratch_tokens),
                "packed_token_capacity": min(16, max_scratch_tokens),
                "state_rows_per_request": 1,
                "inputs": _common_forge_inputs(),
            }
        )

    # Finalize params.table payload and allocation descriptor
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

    # 5. Compile real fat [air64 + applegpu] MTL4Archive via crucible (CaptureBinaries = 2 ONLY!)
    with tempfile.TemporaryDirectory(prefix="stage0_mtl4_") as tmp_dir:
        archive_path = Path(tmp_dir) / "stage0.mtl4archive"
        compile_report = dict(crucible.compile_mtl4_archive(compile_specs, str(archive_path)))

        # 6. Build validated ServingContract JSON for crucible.export_ingot
        if signing_key_hex is None:
            signing_key_hex, public_key_hex = crucible.generate_ed25519_keypair()
        else:
            public_key_hex = ""

        resolved_model_id = model_id
        if resolved_model_id is None:
            if (
                config.num_hidden_layers == QWEN3_1_7B_GEOMETRY.num_hidden_layers
                and config.hidden_size == QWEN3_1_7B_GEOMETRY.hidden_size
                and config.intermediate_size == QWEN3_1_7B_GEOMETRY.intermediate_size
            ):
                resolved_model_id = "Qwen/Qwen3-1.7B"
            else:
                resolved_model_id = "Qwen/Qwen3-4B"

        identity_hash = hashlib.blake2b(
            f"{resolved_model_id}|{arm.name}|{resolved_kv}|{calibration_preset or 'rtn'}|L{config.num_hidden_layers}|H{config.hidden_size}".encode("utf-8"),
            digest_size=12,
        ).hexdigest()

        contract_dict: dict[str, Any] = {
            "model_id": resolved_model_id,
            "identity": f"qwen3_dense:{arm.name}:{identity_hash}",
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
                "temperature": QWEN3_4B_DEFAULT_SAMPLING.temperature,
                "top_k": min(QWEN3_4B_DEFAULT_SAMPLING.top_k, config.vocab_size),
                "top_p": QWEN3_4B_DEFAULT_SAMPLING.top_p,
                "min_p": QWEN3_4B_DEFAULT_SAMPLING.min_p,
                "repetition_penalty": QWEN3_4B_DEFAULT_SAMPLING.repetition_penalty,
                "presence_penalty": QWEN3_4B_DEFAULT_SAMPLING.presence_penalty,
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
            "max_active": max_active,
            "max_sequence_tokens": config.context_limit,
            "prefill_chunk_size": STAGE0_PREFILL_CHUNK_SIZE,
            "page_tokens": config.page_tokens,
            "completion_token_capacity": T,
            "allocations": allocations,
            "graphs": graphs_contract,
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

        export_report = dict(
            crucible.export_ingot(
                json.dumps(contract_dict, sort_keys=True),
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

    return ExportedStage0Bundle(
        ingot_path=final_path,
        output_format=str(export_report["output_format"]),
        arm_name=arm_name,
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
        kv_elem_bytes=kv_elem_bytes,
        num_kv_pages=num_kv_pages,
        num_state_rows=num_state_rows,
        state_row_bytes=cont_spec.row_bytes,
        max_active=max_active,
        reference_model=ref_model,
        extra_metadata={
            "compile_report": compile_report,
            "scratch_layout": scratch_layout,
            "max_pages_per_seq": max_pages_per_seq,
            "graphs_contract": graphs_contract,
            "eos_token_ids": eos_ids,
            "source_format": source_format,
            "model_id": resolved_model_id,
            "tokenizer_json_bytes": len(tokenizer_bytes),
            "chat_template_bytes": len(chat_template_bytes),
            "kv_precision": resolved_kv,
            "kv_unit_bytes": kv_unit_bytes,
            "calibration_preset": calibration_preset,
            "calibration_tokens": calib_num_tokens,
            "proj_arm_overrides": proj_arm_overrides,
        },
        kv_precision=resolved_kv,
        kv_unit_bytes=kv_unit_bytes,
        calibration_preset=calibration_preset,
    )


# ---------------------------------------------------------------------------
# Zero-JIT Metal 4 GPU runner for G4 / G5 / G8 qualification
# ---------------------------------------------------------------------------


def _bundle_op_to_replay_op(op: dict[str, Any]) -> dict[str, Any]:
    """Convert a ``SerializedProgramBundle`` op dict into a ``QualificationReplay`` op dict."""
    kind = op["op"]
    if kind == "compute_dispatch":
        return {
            "op_type": "compute_dispatch",
            "pipeline_idx": int(op["pipeline_idx"]),
            "grid": list(op["grid"]),
            "tg": list(op["tg"]),
            "tg_mem_bytes": int(op.get("tg_mem_bytes", 0)),
            "barrier_before": int(op.get("barrier_before", 0)),
            "bindings": [
                {
                    "slot": int(b["slot"]),
                    "allocation_id": int(b["allocation_id"]),
                    "byte_offset": int(b["byte_offset"]),
                }
                for b in op["bindings"]
            ],
        }
    raise ValueError(f"Unsupported op kind in Stage0MetalRunner: {kind!r}")


class Stage0MetalRunner:
    """Zero-JIT Metal 4 GPU executor over a signed Stage 0 ``ingot`` via ``QualificationReplay``."""

    def __init__(self, bundle: ExportedStage0Bundle) -> None:
        self.bundle = bundle
        self.cfg = bundle.config
        self.arm_name = bundle.arm_name
        self.kv_precision = bundle.kv_precision
        self.proj_arm_overrides: dict[str, str] = dict(
            bundle.extra_metadata.get("proj_arm_overrides", {})
        )
        self.alloc_ids = dict(bundle.alloc_ids)
        self.scratch_layout: dict[str, int] = dict(bundle.extra_metadata["scratch_layout"])
        self.max_pages_per_seq: int = int(bundle.extra_metadata.get("max_pages_per_seq", 16))

        # Open exported ingot strictly zero-JIT (authenticates Ed25519 signature + MTL4Archive!)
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

        # Allocate dynamic ContinuationPool (zero-initialized, row 0 = immutable null row!)
        cont_bytes = bundle.num_state_rows * bundle.state_row_bytes
        self.replay.allocate_buffer(self.alloc_ids["state.continuation_pool"], cont_bytes, False)
        self.replay.write_buffer(self.alloc_ids["state.continuation_pool"], bytes(cont_bytes), 0)

        # Allocate dynamic KV_PAGES planes (one K + one V per layer)
        self.kv_unit_bytes = (
            bundle.kv_unit_bytes
            if bundle.kv_unit_bytes > 0
            else (
                self.cfg.page_tokens
                * self.cfg.num_key_value_heads
                * self.cfg.head_dim
                * bundle.kv_elem_bytes
            )
        )
        plane_bytes = bundle.num_kv_pages * self.kv_unit_bytes
        for l in range(self.cfg.num_hidden_layers):
            for suf in ("k", "v"):
                aid = self.alloc_ids[f"kv.L{l}.{suf}"]
                self.replay.allocate_buffer(aid, plane_bytes, False)
                self.replay.write_buffer(aid, bytes(plane_bytes), 0)

        # Allocate dynamic parameter buffer for ad-hoc qualification shapes (reuses a dedicated ID)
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

    def _write_u32(self, name: str, values: list[int]) -> None:
        arr = np.asarray(values, dtype=np.uint32)
        self.replay.write_buffer(self.alloc_ids[name], arr.tobytes(), 0)

    def _write_u64(self, name: str, values: list[int]) -> None:
        arr = np.asarray(values, dtype=np.uint64)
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
        for l in range(self.cfg.num_hidden_layers):
            for suf in ("k", "v"):
                self.replay.write_buffer(self.alloc_ids[f"kv.L{l}.{suf}"], zeros, 0)

    def verify_null_row_zero(self) -> bool:
        raw = self.replay.read_buffer(
            self.alloc_ids["state.continuation_pool"], 0, self.bundle.state_row_bytes
        )
        return all(b == 0 for b in raw)

    def read_state_row(self, row_idx: int) -> bytes:
        off = row_idx * self.bundle.state_row_bytes
        return bytes(
            self.replay.read_buffer(
                self.alloc_ids["state.continuation_pool"], off, self.bundle.state_row_bytes
            )
        )

    def write_state_row(self, row_idx: int, data: bytes) -> None:
        if row_idx <= 0:
            raise ValueError("Refusing to overwrite immutable ContinuationPool null row 0")
        if len(data) != self.bundle.state_row_bytes:
            raise ValueError(f"Expected {self.bundle.state_row_bytes} B state row, got {len(data)}")
        off = row_idx * self.bundle.state_row_bytes
        self.replay.write_buffer(self.alloc_ids["state.continuation_pool"], data, off)

    def read_kv_page(self, page_id: int) -> bytes:
        """Read one logical ``PageId`` across all layers' K & V planes (for ``temper`` NVMe spill)."""
        chunks: list[bytes] = []
        off = page_id * self.kv_unit_bytes
        for l in range(self.cfg.num_hidden_layers):
            for suf in ("k", "v"):
                chunks.append(bytes(self.replay.read_buffer(self.alloc_ids[f"kv.L{l}.{suf}"], off, self.kv_unit_bytes)))
        return b"".join(chunks)

    def write_kv_page(self, page_id: int, page_bytes: bytes) -> None:
        """Write one restored ``PageId`` across all layers' K & V planes (from ``temper`` NVMe restore)."""
        expected = self.cfg.num_hidden_layers * 2 * self.kv_unit_bytes
        if len(page_bytes) != expected:
            raise ValueError(f"Expected {expected} B for KV page {page_id}, got {len(page_bytes)}")
        off = page_id * self.kv_unit_bytes
        cursor = 0
        for l in range(self.cfg.num_hidden_layers):
            for suf in ("k", "v"):
                self.replay.write_buffer(
                    self.alloc_ids[f"kv.L{l}.{suf}"],
                    page_bytes[cursor : cursor + self.kv_unit_bytes],
                    off,
                )
                cursor += self.kv_unit_bytes

    def run_prefill(
        self,
        token_ids: list[int],
        positions: list[int],
        slot_mapping: list[int],
        block_table: list[int],
        *,
        kv_len: int,
        q_offset: int = 0,
        is_paged: bool = False,
        include_lm_head: bool = True,
        save_hidden_row: int | None = None,
        poison_scratch: bool = True,
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        """Run real GPU ``Prefill`` / ``TerminalPrefill`` on ``grain`` MSL 4.1 kernels."""
        m = len(token_ids)
        self._write_i32("abi.input_token_ids", token_ids)
        self._write_i32("abi.input_positions", positions)
        self._write_i32("abi.kv_write_slots", slot_mapping)
        bt_padded = list(block_table) + [0] * max(0, self.max_pages_per_seq - len(block_table))
        self._write_i32("abi.page_block_table", bt_padded[: self.max_pages_per_seq])

        if save_hidden_row is not None:
            self._write_i32("abi.save_token_rows", [m - 1])
            self._write_u32("abi.live_state_rows", [save_hidden_row])
            self._write_u32("abi.active_mask", [1])

        arena = _ParamArena()
        ops = _build_transformer_ops(
            cfg=self.cfg,
            arm_name=self.arm_name,
            m=m,
            batch_size=1,
            mode="prefill_paged" if is_paged else "prefill_flash",
            alloc_ids=self.alloc_ids,
            param_arena=arena,
            pso_map=self.pso_map,
            scratch_layout=self.scratch_layout,
            num_kv_pages=self.bundle.num_kv_pages,
            kv_precision=self.kv_precision,
            proj_arm_overrides=self.proj_arm_overrides,
            kv_len_for_flash=kv_len,
            q_offset_for_flash=q_offset,
            include_lm_head=include_lm_head,
            include_save_hidden=(save_hidden_row is not None),
            state_row_bytes=self.bundle.state_row_bytes,
            num_state_rows=self.bundle.num_state_rows,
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
        num_splits: int = 1,
        save_hidden_rows: list[int] | None = None,
        active_mask: list[int] | None = None,
        poison_scratch: bool = True,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Run real GPU batched ``Decode`` on ``grain`` MSL 4.1 kernels."""
        b = len(token_ids)
        self._write_i32("abi.input_token_ids", token_ids)
        self._write_i32("abi.input_positions", positions)
        self._write_i32("abi.kv_write_slots", slot_mapping)
        flat_bt: list[int] = []
        for bt in block_tables:
            padded = list(bt) + [0] * max(0, self.max_pages_per_seq - len(bt))
            flat_bt.extend(padded[: self.max_pages_per_seq])
        self._write_i32("abi.page_block_table", flat_bt)
        self._write_i32("abi.seq_lens", seq_lens)

        if save_hidden_rows is not None:
            self._write_i32("abi.save_token_rows", list(range(b)))
            self._write_u32("abi.live_state_rows", save_hidden_rows)
            self._write_u32("abi.active_mask", active_mask if active_mask is not None else [1] * b)

        arena = _ParamArena()
        ops = _build_transformer_ops(
            cfg=self.cfg,
            arm_name=self.arm_name,
            m=b,
            batch_size=b,
            mode="decode",
            alloc_ids=self.alloc_ids,
            param_arena=arena,
            pso_map=self.pso_map,
            scratch_layout=self.scratch_layout,
            num_kv_pages=self.bundle.num_kv_pages,
            kv_precision=self.kv_precision,
            proj_arm_overrides=self.proj_arm_overrides,
            num_splits=num_splits,
            include_lm_head=True,
            include_save_hidden=(save_hidden_rows is not None),
            state_row_bytes=self.bundle.state_row_bytes,
            num_state_rows=self.bundle.num_state_rows,
            max_pages_per_seq=self.max_pages_per_seq,
        )
        self._upload_params(arena)
        replay_ops = [_bundle_op_to_replay_op(op) for op in ops]
        rep = dict(self.replay.replay_program(replay_ops, poison_scratch))
        return self._read_logits(b), rep

    def run_mixed(
        self,
        token_ids: list[int],
        positions: list[int],
        slot_mapping: list[int],
        req_idx: list[int],
        block_tables: list[list[int]],
        seq_lens: list[int],
        *,
        poison_scratch: bool = True,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Run real GPU ragged ``Mixed`` (prefill + decode co-scheduled) via ``paged_extend``."""
        m = len(token_ids)
        b = len(seq_lens)
        self._write_i32("abi.input_token_ids", token_ids)
        self._write_i32("abi.input_positions", positions)
        self._write_i32("abi.kv_write_slots", slot_mapping)
        self._write_i32("abi.req_idx", req_idx)
        flat_bt: list[int] = []
        for bt in block_tables:
            padded = list(bt) + [0] * max(0, self.max_pages_per_seq - len(bt))
            flat_bt.extend(padded[: self.max_pages_per_seq])
        self._write_i32("abi.page_block_table", flat_bt)
        self._write_i32("abi.seq_lens", seq_lens)

        arena = _ParamArena()
        ops = _build_transformer_ops(
            cfg=self.cfg,
            arm_name=self.arm_name,
            m=m,
            batch_size=b,
            mode="extend",
            alloc_ids=self.alloc_ids,
            param_arena=arena,
            pso_map=self.pso_map,
            scratch_layout=self.scratch_layout,
            num_kv_pages=self.bundle.num_kv_pages,
            kv_precision=self.kv_precision,
            proj_arm_overrides=self.proj_arm_overrides,
            include_lm_head=True,
            max_pages_per_seq=self.max_pages_per_seq,
        )
        self._upload_params(arena)
        replay_ops = [_bundle_op_to_replay_op(op) for op in ops]
        rep = dict(self.replay.replay_program(replay_ops, poison_scratch))
        return self._read_logits(m), rep

    def run_state_copy(
        self,
        *,
        mode: int,  # 0 = Init (from null row 0), 1 = Snapshot/Restore
        src_rows: list[int],
        dst_rows: list[int],
        active_mask: list[int],
        poison_scratch: bool = True,
    ) -> dict[str, Any]:
        """Run real GPU ``grain`` ``state_copy_bytes`` (null row 0 guaranteed immutable)."""
        b = len(dst_rows)
        self._write_u32("abi.src_state_rows", src_rows)
        self._write_u32("abi.dst_state_rows", dst_rows)
        self._write_u32("abi.active_mask", active_mask)

        arena = _ParamArena()
        p_off = arena.add(
            f"state_copy_{b}_{mode}",
            grain.pack_state_copy_params(
                b, self.bundle.num_state_rows, self.bundle.state_row_bytes,
                self.bundle.state_row_bytes, mode, 0,
            ),
        )
        self._upload_params(arena)
        op = _dispatch_op(
            self.pso_map["state_copy_bytes"],
            (max(1, (self.bundle.state_row_bytes + 4095) // 4096), b, 1),
            (256, 1, 1),
            [
                (0, self.alloc_ids["state.continuation_pool"], 0),
                (1, self.alloc_ids["abi.src_state_rows"], 0),
                (2, self.alloc_ids["abi.dst_state_rows"], 0),
                (3, self.alloc_ids["abi.active_mask"], 0),
                (4, self._dyn_param_aid, p_off),
            ],
            barrier_before=0,
        )
        return dict(self.replay.replay_program([_bundle_op_to_replay_op(op)], poison_scratch))

    def run_resume(
        self,
        live_state_rows: list[int],
        active_mask: list[int],
        *,
        poison_scratch: bool = True,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Run real GPU ``Resume``: load saved ``final_hidden`` from ``ContinuationPool`` -> ``lm_head``."""
        b = len(live_state_rows)
        self._write_u32("abi.live_state_rows", live_state_rows)
        self._write_u32("abi.active_mask", active_mask)

        H = self.cfg.hidden_size
        V = self.cfg.vocab_size
        arena = _ParamArena()
        lh_off = arena.add(
            f"load_hid_{b}_{H}",
            grain.pack_save_hidden_params(
                b, b, H, H, self.bundle.num_state_rows, self.bundle.state_row_bytes, 0
            ),
        )
        lm_off = arena.add(
            f"resume_lm_{b}_{V}_{H}",
            grain.pack_gemm_params(b, V, H, H, H, V, 0, 0),
        )
        self._upload_params(arena)

        lm_w = self.alloc_ids["embed_tokens.w" if self.cfg.tie_word_embeddings else "lm_head.w"]
        ops = [
            _dispatch_op(
                self.pso_map["stage0_load_saved_hidden_bf16"],
                ((H + 255) // 256, b, 1),
                (256, 1, 1),
                [
                    (0, self.alloc_ids["state.continuation_pool"], 0),
                    (1, self.alloc_ids["abi.live_state_rows"], 0),
                    (2, self.alloc_ids["abi.active_mask"], 0),
                    (3, self.alloc_ids["scratch_arena"], self.scratch_layout["normed"]),
                    (4, self._dyn_param_aid, lh_off),
                ],
                barrier_before=0,
            ),
            _dispatch_op(
                self.pso_map["stage0_gemv_bf16_f32"],
                ((V + 3) // 4, b, 1),
                (128, 1, 1),
                [
                    (0, self.alloc_ids["scratch_arena"], self.scratch_layout["normed"]),
                    (1, lm_w, 0),
                    (2, self.alloc_ids["abi.logits_out"], 0),
                    (3, self._dyn_param_aid, lm_off),
                ],
                barrier_before=2,
            ),
        ]
        rep = dict(self.replay.replay_program([_bundle_op_to_replay_op(op) for op in ops], poison_scratch))
        return self._read_logits(b), rep

    def run_philox_sample(
        self,
        logits: np.ndarray,
        slot_ids: list[int],
        active_mask: list[int],
        seeds_by_slot: list[int],
        counters_by_slot: list[int],
        *,
        temperature: float = 0.7,
        top_p: float = 0.95,
        top_k: int = 40,
        poison_scratch: bool = True,
    ) -> tuple[list[int], list[int], list[int]]:
        """Run real GPU ``grain`` ``philox_sample_f32`` and return ``(tokens, errors, new_counters)``."""
        b = int(logits.shape[0])
        V = self.cfg.vocab_size
        C = len(seeds_by_slot)
        self.replay.write_buffer(
            self.alloc_ids["abi.logits_out"],
            np.ascontiguousarray(logits, dtype=np.float32).tobytes(),
            0,
        )
        self._write_u64("abi.rng_seeds", seeds_by_slot)
        self._write_u64("abi.rng_counters", counters_by_slot)

        cfg_bytes = bytearray()
        for i in range(b):
            cfg_bytes.extend(
                struct.pack(
                    "<6f6I",
                    float(temperature),
                    float(top_p),
                    0.0,
                    1.0,
                    0.0,
                    0.0,
                    int(top_k),
                    int(slot_ids[i]),
                    int(active_mask[i]),
                    0,
                    0,
                    0,
                )
            )
        self.replay.write_buffer(self.alloc_ids["abi.sampling_cfgs"], bytes(cfg_bytes), 0)

        arena = _ParamArena()
        p_off = arena.add(
            f"psamp_{b}_{C}_{V}",
            grain.pack_philox_sample_params(b, C, V, V, 0, (V + 31) // 32),
        )
        self._upload_params(arena)
        op = _dispatch_op(
            self.pso_map["philox_sample_f32"],
            (b, 1, 1),
            (256, 1, 1),
            [
                (0, self.alloc_ids["abi.logits_out"], 0),
                (1, self.alloc_ids["abi.penalty_hist"], 0),
                (2, self.alloc_ids["abi.grammar_mask"], 0),
                (3, self.alloc_ids["abi.sampling_cfgs"], 0),
                (4, self.alloc_ids["abi.rng_seeds"], 0),
                (5, self.alloc_ids["abi.rng_counters"], 0),
                (6, self.alloc_ids["abi.sampled_tokens"], 0),
                (7, self.alloc_ids["abi.sampled_errors"], 0),
                (8, self._dyn_param_aid, p_off),
            ],
            barrier_before=0,
        )
        self.replay.replay_program([_bundle_op_to_replay_op(op)], poison_scratch)

        toks = np.frombuffer(
            self.replay.read_buffer(self.alloc_ids["abi.sampled_tokens"], 0, b * 4), dtype=np.int32
        ).tolist()
        errs = np.frombuffer(
            self.replay.read_buffer(self.alloc_ids["abi.sampled_errors"], 0, b * 4), dtype=np.uint32
        ).tolist()
        new_ctrs = np.frombuffer(
            self.replay.read_buffer(self.alloc_ids["abi.rng_counters"], 0, C * 8), dtype=np.uint64
        ).tolist()
        return toks, errs, new_ctrs

    def benchmark_decode_c1(
        self,
        *,
        ops_per_cb_split: int = 250,
        warmup_iters: int = 5,
        timed_iters: int = 30,
        poison_scratch: bool = False,
    ) -> dict[str, Any]:
        """Register & benchmark the exact exported C1 decode ``Program`` via ``quench_submit_program``."""
        # Use the ingot's own embedded `decode_b1` Program (rebased once onto live GPU addresses!)
        bundle_json = self.replay.program_bundle_json()
        if not bundle_json:
            raise RuntimeError("Exported ingot is missing ExecutableKind::Program bundle")
        parsed = json.loads(bundle_json)
        dec_prog = next((p for p in parsed["programs"] if p["name"] == "decode_b1"), None)
        if dec_prog is None:
            raise RuntimeError("SerializedProgramBundle missing `decode_b1` program")

        # Populate valid C1 decode inputs (pos=0, slot=0, page=0, seq_len=1)
        self._write_i32("abi.input_token_ids", [42])
        self._write_i32("abi.input_positions", [0])
        self._write_i32("abi.kv_write_slots", [0])
        self._write_i32("abi.page_block_table", [0] * self.max_pages_per_seq)
        self._write_i32("abi.seq_lens", [1])

        replay_ops = [_bundle_op_to_replay_op(op) for op in dec_prog["ops"]]
        self.replay.register_program("decode_b1", replay_ops)
        return dict(
            self.replay.benchmark_registered_program(
                "decode_b1",
                ops_per_cb_split,
                warmup_iters,
                timed_iters,
                poison_scratch,
            )
        )


__all__ = [
    "DEFAULT_CHAT_TEMPLATE_JINJA",
    "STAGE0_GLUE_MSL",
    "ExportedStage0Bundle",
    "Stage0MetalRunner",
    "bf16_u16_to_f32",
    "export_stage0_ingot",
    "f32_to_bf16_u16",
    "load_external_qwen3_weights",
    "load_hf_frontend_assets",
    "load_hf_qwen3_weights",
]
