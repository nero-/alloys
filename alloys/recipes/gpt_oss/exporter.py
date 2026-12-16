"""Real GPU-executable Rung 1 ``openai/gpt-oss-20b`` exporter and zero-JIT Metal 4 runner.

Exports signed 16 KiB-aligned ``.safetensors`` ``ingot`` cores across all 3 Rung 1 arms
(``mxfp4``, ``pqa8``, ``bf16``) for:
- Seeded parity geometries (including exact ``K = 2880 -> S_elems = 3072, scale_stride = 96 B``
  2-layer MoE configs exercising alternating sliding-128 + full causal attention with learned
  per-head FP32 sinks, QKV/O + MoE biases, router top-k, and clamped SwiGLU live on M5 Pro GPU),
- Full 24-layer ``openai/gpt-oss-20b`` native OCP ``MXFP4`` HuggingFace checkpoints
  (delegating to ``smelt.preparation.loaders.mxfp4_quark`` when installed, with a direct
  lossless ``safetensors`` fallback).

Every exported ``ingot`` contains:
1. 16 KiB-aligned persistent weights & ``#[repr(C)]`` ``grain/abi/*.h`` parameter tables,
2. A fat ``[air64 + applegpu]`` ``MTL4Archive`` compiled from ``grain``'s real MSL 4.1
   MoE & sliding-sink kernels via ``superalloy_crucible.compile_mtl4_archive``
   (``CaptureBinaries = 2`` only),
3. A ``SerializedProgramBundle`` (``decode_b1`` and ``prefill_16``) matching
   ``forge::program_format::SerializedProgramBundle`` 1:1,
4. SHA-256 authenticated ``FrontendAsset``s (``tokenizer.json``, ``chat_template.jinja``).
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
from alloys.recipes.gpt_oss.reference import (
    GptOssBlockWeights,
    GptOssModelReference,
    GptOssModelWeights,
    GptOssMxfp4Experts,
    make_seeded_gpt_oss_reference,
    pack_gpt_oss_mxfp4_experts,
    pad_native_mxfp4_experts_to_metal4,
)
from alloys.recipes.gpt_oss.spec import (
    GPT_OSS_20B_DEFAULT_SAMPLING,
    GPT_OSS_20B_GEOMETRY,
    GPT_OSS_RECIPE,
    RUNG1_COMPLETION_TOKEN_CAPACITY_T,
    RUNG1_MAX_ACTIVE,
    RUNG1_PREFILL_CHUNK_SIZE,
    GptOssConfig,
    build_gpt_oss_continuation_layout,
    gpt_oss_kv_unit_bytes,
)
from alloys.recipes.gpt_oss.validation import (
    validate_gpt_oss_config,
    validate_gpt_oss_mxfp4_expert_tensor,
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
from alloys.reference.quant_math import quantize_pqa8

REQUIRED_GPT_OSS_GRAIN_KERNELS: tuple[str, ...] = (
    "router_topk",
    "moe_mxfp4",
    "fc2_scatter",
    "sliding_sink_attn",
)


def has_gpt_oss_gpu_kernels(*, arm_name: str = "mxfp4") -> bool:
    """Return True iff every Week 3 ``grain`` MoE & sliding-sink kernel is registered."""
    required = list(REQUIRED_GPT_OSS_GRAIN_KERNELS)
    if arm_name == "pqa8":
        required.extend(["moe_w4a8_longk", "act_quant_int8_per_row"])
    return all(k in grain.KERNEL_CATALOG for k in required)


# ---------------------------------------------------------------------------
# Thin MSL 4.1 GPT-OSS glue module compiled alongside `grain`'s Week 3 kernels
# into the same fat `MTL4Archive`. Provides:
#   - BF16 decode GEMV with optional FP32 bias (Q/K/V/O, router, lm_head),
#   - FP32 + bias -> BF16 cast & residual-add epilogues (after NAX gemm_bf16),
#   - Pure NeoX RoPE (NO QK-RMSNorm, matching GPT-OSS attention),
#   - BF16 MoE GEMM over `[E, N, K]` weights for exact small-config parity arm.
# ---------------------------------------------------------------------------

GPT_OSS_GLUE_MSL: str = r"""
#include <metal_stdlib>
#include "grain/common.h"
#include "grain/abi/linear.h"
#include "grain/abi/norm_rope.h"
#include "grain/abi/moe.h"

using namespace metal;

struct GptOssBiasGemmParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t A_stride;
    uint32_t B_stride;
    uint32_t C_stride;
    uint32_t has_bias;
    uint32_t _pad0;
};
static_assert(sizeof(GptOssBiasGemmParams) == 32, "GptOssBiasGemmParams must be 32 bytes");

struct GptOssElemParams {
    uint32_t count;
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};
static_assert(sizeof(GptOssElemParams) == 16, "GptOssElemParams must be 16 bytes");

struct GptOssBiasEpilogueParams {
    uint32_t M;
    uint32_t N;
    uint32_t stride;
    uint32_t has_bias;
};
static_assert(sizeof(GptOssBiasEpilogueParams) == 16, "GptOssBiasEpilogueParams must be 16 bytes");

// Vectorized BF16 decode GEMV with optional FP32 bias (1 output row per simdgroup, 4 simdgroups/TG).
// Dispatch: grid = (div_ceil(N, 4), M, 1), tg = (128, 1, 1)
template <bool OutBF16>
[[kernel]] void gpt_oss_gemv_bf16_bias_impl(
    device const bfloat* A_ptr           [[buffer(0)]],
    device const bfloat* B_ptr           [[buffer(1)]],
    device const float* bias_ptr         [[buffer(2)]],
    device uchar* C_raw                  [[buffer(3)]],
    constant GptOssBiasGemmParams& p     [[buffer(4)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint simd_id                         [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]])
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
    float total = simd_sum(sum);
    if (p.has_bias != 0u) {
        total += bias_ptr[n];
    }
    if (lane == 0u) {
        const ulong c_off = grain_offset_2d(m, p.C_stride, n);
        if constexpr (OutBF16) {
            reinterpret_cast<device bfloat*>(C_raw)[c_off] = bfloat(total);
        } else {
            reinterpret_cast<device float*>(C_raw)[c_off] = total;
        }
    }
}

template [[host_name("gpt_oss_gemv_bf16_bias_f32")]] kernel void gpt_oss_gemv_bf16_bias_impl<false>(
    device const bfloat*, device const bfloat*, device const float*, device uchar*,
    constant GptOssBiasGemmParams&, uint2, uint, uint);
template [[host_name("gpt_oss_gemv_bf16_bias_bf16")]] kernel void gpt_oss_gemv_bf16_bias_impl<true>(
    device const bfloat*, device const bfloat*, device const float*, device uchar*,
    constant GptOssBiasGemmParams&, uint2, uint, uint);

// Add optional FP32 bias[n] to FP32 src[m, n] and store BF16 dst[m, n].
// Dispatch: grid = (div_ceil(N, 256), M, 1), tg = (256, 1, 1)
[[kernel]] void gpt_oss_add_bias_f32_to_bf16(
    device const float* src              [[buffer(0)]],
    device const float* bias             [[buffer(1)]],
    device bfloat* dst                   [[buffer(2)]],
    constant GptOssBiasEpilogueParams& p [[buffer(3)]],
    uint2 gid                            [[thread_position_in_grid]])
{
    const uint n = gid.x;
    const uint m = gid.y;
    if (m >= p.M || n >= p.N) {
        return;
    }
    const ulong off = grain_offset_2d(m, p.stride, n);
    float v = src[off];
    if (p.has_bias != 0u) {
        v += bias[n];
    }
    dst[off] = bfloat(v);
}

// Residual add with FP32 delta + optional FP32 bias: h[m, n] = bfloat(float(h[m, n]) + x[m, n] + bias[n]).
// Dispatch: grid = (div_ceil(N, 256), M, 1), tg = (256, 1, 1)
[[kernel]] void gpt_oss_residual_add_f32_bias_bf16(
    device bfloat* h                     [[buffer(0)]],
    device const float* x                [[buffer(1)]],
    device const float* bias             [[buffer(2)]],
    constant GptOssBiasEpilogueParams& p [[buffer(3)]],
    uint2 gid                            [[thread_position_in_grid]])
{
    const uint n = gid.x;
    const uint m = gid.y;
    if (m >= p.M || n >= p.N) {
        return;
    }
    const ulong off = grain_offset_2d(m, p.stride, n);
    float v = float(h[off]) + x[off];
    if (p.has_bias != 0u) {
        v += bias[n];
    }
    h[off] = bfloat(v);
}

// BF16 residual add: h[i] = bfloat(float(h[i]) + float(x[i])).
// Dispatch: grid = (div_ceil(count, 1024), 1, 1), tg = (256, 1, 1)
[[kernel]] void gpt_oss_residual_add_bf16(
    device bfloat* h                     [[buffer(0)]],
    device const bfloat* x               [[buffer(1)]],
    constant GptOssElemParams& p         [[buffer(2)]],
    uint gid                             [[thread_position_in_grid]])
{
    const uint base = gid * 4u;
    if (base + 3u < p.count) {
        device bfloat4* h4 = reinterpret_cast<device bfloat4*>(h + base);
        const device bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + base);
        *h4 = bfloat4(float4(*h4) + float4(*x4));
    } else {
        for (uint i = base; i < p.count && i < base + 4u; ++i) {
            h[i] = bfloat(float(h[i]) + float(x[i]));
        }
    }
}

// Pure NeoX RoPE in-place on Q and K WITHOUT QK-RMSNorm (GPT-OSS attention contract).
// Dispatch: grid = (div_ceil(num_q_heads + num_kv_heads, 4), M, 1), tg = (128, 1, 1)
[[kernel]] void gpt_oss_qk_rope_bf16(
    device bfloat* Q                     [[buffer(0)]],
    device bfloat* K                     [[buffer(1)]],
    device const int* position_ids       [[buffer(2)]],
    constant GrainQkNormRopeParams& p    [[buffer(3)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint simd_id                         [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]])
{
    const uint m = tgid.y;
    const uint total_heads = p.num_q_heads + p.num_kv_heads;
    const uint h_global = tgid.x * 4u + simd_id;
    if (m >= p.M || h_global >= total_heads || p.head_dim == 0u) {
        return;
    }

    const int pos = position_ids[m];
    if (pos < 0) {
        return;
    }

    const bool is_q = (h_global < p.num_q_heads);
    const uint head_idx = is_q ? h_global : (h_global - p.num_q_heads);
    const uint D = p.head_dim;
    const uint rot_dim = (p.rotary_dim == 0u || p.rotary_dim > D) ? D : p.rotary_dim;
    const uint half_rot = rot_dim >> 1u;

    device bfloat* head_ptr = is_q
        ? (Q + grain_offset_2d(m, p.q_stride, head_idx * D))
        : (K + grain_offset_2d(m, p.k_stride, head_idx * D));

    const float fpos = float(pos);
    const float log_theta = log(p.rope_theta);
    for (uint d = lane; d < half_rot; d += 32u) {
        const uint d2 = d + half_rot;
        const float x0 = float(head_ptr[d]);
        const float x1 = float(head_ptr[d2]);
        const float exponent = -float(2u * d) / float(rot_dim);
        const float inv_freq = exp(exponent * log_theta);
        const float angle = fpos * inv_freq;
        float c;
        const float s = sincos(angle, c);
        head_ptr[d]  = bfloat(fma(x0, c, -x1 * s));
        head_ptr[d2] = bfloat(fma(x1, c,  x0 * s));
    }
}

// GPU-indexed BF16 MoE GEMM over contiguous [E, N, K] BF16 expert slabs (for exact BF16 reference arm).
// Shares exact GrainMoeGemmParams ABI with moe_mxfp4_decode_bm1 / moe_w4a8_longk_decode.
// Dispatch: grid = (div_ceil(N, 4), M * top_k, 1), tg = (128, 1, 1)
[[kernel]] void gpt_oss_moe_bf16_gemm(
    device const bfloat* A               [[buffer(0)]],
    device const bfloat* W_bf16          [[buffer(1)]],
    device const bfloat* W_bias          [[buffer(2)]],
    device const int* expert_ids         [[buffer(3)]],
    device const int* a_row_map          [[buffer(4)]],
    device float* C_out                  [[buffer(5)]],
    constant GrainMoeGemmParams& p       [[buffer(6)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint simd_id                         [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]])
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

    const uint e = uint(e_i);
    const uint a_row = uint(a_row_i);
    const ulong expert_row = ulong(e) * ulong(p.N) + ulong(n);
    const ulong a_base = grain_offset_2d(a_row, p.A_stride, 0u);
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
    float total = simd_sum(sum);
    if (p.has_bias != 0u) {
        total += float(W_bias[expert_row]);
    }
    if (lane == 0u) {
        C_out[grain_offset_2d(r, p.C_stride, n)] = total;
    }
}
"""


def _pack_bias_gemm_params(
    m: int,
    n: int,
    k: int,
    a_stride: int,
    b_stride: int,
    c_stride: int,
    has_bias: int,
) -> bytes:
    return struct.pack(
        "<8I",
        int(m),
        int(n),
        int(k),
        int(a_stride),
        int(b_stride),
        int(c_stride),
        int(has_bias),
        0,
    )


def _pack_elem_params(count: int) -> bytes:
    return struct.pack("<4I", int(count), 0, 0, 0)


def _pack_bias_epilogue_params(m: int, n: int, stride: int, has_bias: int) -> bytes:
    return struct.pack("<4I", int(m), int(n), int(stride), int(has_bias))


def _resolve_gpt_oss_kv_suffix(arm_name: str, kv_precision: str = "auto") -> str:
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


# ---------------------------------------------------------------------------
# HuggingFace `openai/gpt-oss-20b` checkpoint loader (native MXFP4 / Quark / BF16)
# ---------------------------------------------------------------------------


def load_hf_gpt_oss_weights(
    checkpoint_dir: str | Path,
    *,
    dequantize_reference_experts: bool = True,
) -> tuple[GptOssConfig, GptOssModelWeights]:
    """Load an ``openai/gpt-oss-20b`` checkpoint (native OCP MXFP4, CSF, or BF16).

    Delegates native MXFP4/Quark/CSF expert loading to
    ``smelt.preparation.loaders.mxfp4_quark.open_mxfp4_checkpoint`` when available,
    falling back seamlessly to direct ``safetensors.safe_open`` + ``pad_native_mxfp4_experts_to_metal4``.
    """
    ckpt = Path(checkpoint_dir)
    cfg_path = ckpt / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {ckpt}")
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    max_pos = int(raw_cfg.get("max_position_embeddings", 131_072))
    page_tokens = 64
    ctx_limit = min(16_384, max_pos)
    if ctx_limit >= page_tokens:
        ctx_limit = (ctx_limit // page_tokens) * page_tokens
    else:
        page_tokens = 16
        ctx_limit = max(page_tokens, (ctx_limit // page_tokens) * page_tokens)
    cfg = validate_gpt_oss_config(raw_cfg, context_limit=ctx_limit, page_tokens=page_tokens)

    # Try smelt.preparation.loaders.mxfp4_quark first for native MXFP4 / Quark / CSF checkpoints.
    mxfp4_loader: Any = None
    try:
        mq_mod = importlib.import_module("smelt.preparation.loaders.mxfp4_quark")
        open_fn = getattr(mq_mod, "open_mxfp4_checkpoint", None)
        if open_fn is not None:
            try:
                mxfp4_loader = open_fn(ckpt)
            except Exception:
                mxfp4_loader = None
    except (ImportError, ModuleNotFoundError):
        mxfp4_loader = None

    if mxfp4_loader is not None:
        try:
            return _load_via_mxfp4_quark_loader(
                cfg, mxfp4_loader, dequantize_reference_experts=dequantize_reference_experts
            )
        finally:
            mxfp4_loader.close()

    return _load_via_safetensors_direct(
        ckpt, cfg, dequantize_reference_experts=dequantize_reference_experts
    )


def _load_via_mxfp4_quark_loader(
    cfg: GptOssConfig,
    loader: Any,
    *,
    dequantize_reference_experts: bool,
) -> tuple[GptOssConfig, GptOssModelWeights]:
    all_names = set(loader.tensor_names())
    quant_prefixes = set(loader.quantized_layer_names())

    def _get_f32(name: str, *, fallback_shape: tuple[int, ...] | None = None) -> torch.Tensor:
        if name in all_names:
            arr = loader.get_unquantized_tensor(name, as_float32=True)
            return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
        if fallback_shape is not None:
            return torch.zeros(fallback_shape, dtype=torch.float32)
        raise KeyError(f"Checkpoint missing required tensor {name!r}")

    def _load_expert_slab(
        prefix: str, k_expected: int
    ) -> tuple[torch.Tensor, GptOssMxfp4Experts | None]:
        if prefix in quant_prefixes:
            repacked = loader.repack_layer(prefix)
            p = repacked.packed
            mx = GptOssMxfp4Experts(
                packed=np.ascontiguousarray(p.packed, dtype=np.uint8),
                scales=np.ascontiguousarray(p.scales, dtype=np.uint8),
                num_experts=int(p.num_experts),
                out_features=int(p.n_rows),
                k_logical=int(p.k_logical),
                s_elems=int(p.s_elems),
                scale_stride=int(p.scale_stride),
            )
            if mx.k_logical != k_expected:
                raise ValueError(f"{prefix}: k_logical={mx.k_logical} != expected {k_expected}")
            if dequantize_reference_experts:
                deq = torch.from_numpy(mx.dequantize_fp64().astype(np.float32))
            else:
                deq = torch.empty((0,), dtype=torch.float32)
            return deq, mx
        return _get_f32(prefix), None

    H = cfg.hidden_size
    I = cfg.intermediate_size
    E = cfg.num_local_experts
    Q_dim = cfg.q_proj_out_features
    KV_dim = cfg.kv_proj_out_features

    layers: list[GptOssBlockWeights] = []
    for l in range(cfg.num_hidden_layers):
        p = f"model.layers.{l}"
        gu_t, gu_mx = _load_expert_slab(f"{p}.mlp.experts.gate_up_proj", H)
        dn_t, dn_mx = _load_expert_slab(f"{p}.mlp.experts.down_proj", I)
        layers.append(
            GptOssBlockWeights(
                input_layernorm=_get_f32(f"{p}.input_layernorm.weight"),
                q_proj=_get_f32(f"{p}.self_attn.q_proj.weight"),
                q_bias=_get_f32(f"{p}.self_attn.q_proj.bias", fallback_shape=(Q_dim,)),
                k_proj=_get_f32(f"{p}.self_attn.k_proj.weight"),
                k_bias=_get_f32(f"{p}.self_attn.k_proj.bias", fallback_shape=(KV_dim,)),
                v_proj=_get_f32(f"{p}.self_attn.v_proj.weight"),
                v_bias=_get_f32(f"{p}.self_attn.v_proj.bias", fallback_shape=(KV_dim,)),
                o_proj=_get_f32(f"{p}.self_attn.o_proj.weight"),
                o_bias=_get_f32(f"{p}.self_attn.o_proj.bias", fallback_shape=(H,)),
                sinks=_get_f32(
                    f"{p}.self_attn.sinks", fallback_shape=(cfg.num_attention_heads,)
                ),
                post_attention_layernorm=_get_f32(f"{p}.post_attention_layernorm.weight"),
                router_weight=_get_f32(f"{p}.mlp.router.weight"),
                router_bias=_get_f32(f"{p}.mlp.router.bias", fallback_shape=(E,)),
                gate_up_proj=gu_t,
                gate_up_bias=_get_f32(
                    f"{p}.mlp.experts.gate_up_proj_bias", fallback_shape=(E, 2 * I)
                ),
                down_proj=dn_t,
                down_bias=_get_f32(f"{p}.mlp.experts.down_proj_bias", fallback_shape=(E, H)),
                gate_up_mxfp4=gu_mx,
                down_mxfp4=dn_mx,
            )
        )

    lm_head = None if cfg.tie_word_embeddings else _get_f32("lm_head.weight")
    weights = GptOssModelWeights(
        embed_tokens=_get_f32("model.embed_tokens.weight"),
        layers=tuple(layers),
        final_norm=_get_f32("model.norm.weight"),
        lm_head=lm_head,
    )
    return cfg, weights


def _load_via_safetensors_direct(
    ckpt: Path,
    cfg: GptOssConfig,
    *,
    dequantize_reference_experts: bool,
) -> tuple[GptOssConfig, GptOssModelWeights]:
    index_path = ckpt / "model.safetensors.index.json"
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index_data.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Invalid or empty weight_map in {index_path}")
        shard_paths = [ckpt / s for s in sorted({str(v) for v in weight_map.values()})]
    else:
        single = ckpt / "model.safetensors"
        shard_paths = [single] if single.is_file() else sorted(ckpt.glob("*.safetensors"))

    if not shard_paths:
        raise FileNotFoundError(f"No .safetensors files found in {ckpt}")

    tensors: dict[str, torch.Tensor] = {}
    from safetensors import safe_open

    for sp in shard_paths:
        if not sp.is_file():
            raise FileNotFoundError(f"Missing shard {sp}")
        with safe_open(str(sp), framework="pt", device="cpu") as f:
            for key in f.keys():
                tensors[key] = f.get_tensor(key)

    def _get_f32(name: str, *, fallback_shape: tuple[int, ...] | None = None) -> torch.Tensor:
        if name in tensors:
            return tensors[name].to(torch.float32)
        if fallback_shape is not None:
            return torch.zeros(fallback_shape, dtype=torch.float32)
        raise KeyError(f"Checkpoint {ckpt} missing tensor {name!r}")

    def _load_expert_slab(
        prefix: str, k_expected: int
    ) -> tuple[torch.Tensor, GptOssMxfp4Experts | None]:
        b_key = f"{prefix}_blocks"
        s_key = f"{prefix}_scales"
        if b_key in tensors and s_key in tensors:
            b_u8 = tensors[b_key].detach().cpu().numpy().astype(np.uint8, copy=False)
            s_u8 = tensors[s_key].detach().cpu().numpy().astype(np.uint8, copy=False)
            mx = pad_native_mxfp4_experts_to_metal4(b_u8, s_u8, k_logical=k_expected)
            if dequantize_reference_experts:
                deq = torch.from_numpy(mx.dequantize_fp64().astype(np.float32))
            else:
                deq = torch.empty((0,), dtype=torch.float32)
            return deq, mx
        return _get_f32(prefix), None

    H = cfg.hidden_size
    I = cfg.intermediate_size
    E = cfg.num_local_experts
    Q_dim = cfg.q_proj_out_features
    KV_dim = cfg.kv_proj_out_features

    layers: list[GptOssBlockWeights] = []
    for l in range(cfg.num_hidden_layers):
        p = f"model.layers.{l}"
        gu_t, gu_mx = _load_expert_slab(f"{p}.mlp.experts.gate_up_proj", H)
        dn_t, dn_mx = _load_expert_slab(f"{p}.mlp.experts.down_proj", I)
        layers.append(
            GptOssBlockWeights(
                input_layernorm=_get_f32(f"{p}.input_layernorm.weight"),
                q_proj=_get_f32(f"{p}.self_attn.q_proj.weight"),
                q_bias=_get_f32(f"{p}.self_attn.q_proj.bias", fallback_shape=(Q_dim,)),
                k_proj=_get_f32(f"{p}.self_attn.k_proj.weight"),
                k_bias=_get_f32(f"{p}.self_attn.k_proj.bias", fallback_shape=(KV_dim,)),
                v_proj=_get_f32(f"{p}.self_attn.v_proj.weight"),
                v_bias=_get_f32(f"{p}.self_attn.v_proj.bias", fallback_shape=(KV_dim,)),
                o_proj=_get_f32(f"{p}.self_attn.o_proj.weight"),
                o_bias=_get_f32(f"{p}.self_attn.o_proj.bias", fallback_shape=(H,)),
                sinks=_get_f32(
                    f"{p}.self_attn.sinks", fallback_shape=(cfg.num_attention_heads,)
                ),
                post_attention_layernorm=_get_f32(f"{p}.post_attention_layernorm.weight"),
                router_weight=_get_f32(f"{p}.mlp.router.weight"),
                router_bias=_get_f32(f"{p}.mlp.router.bias", fallback_shape=(E,)),
                gate_up_proj=gu_t,
                gate_up_bias=_get_f32(
                    f"{p}.mlp.experts.gate_up_proj_bias", fallback_shape=(E, 2 * I)
                ),
                down_proj=dn_t,
                down_bias=_get_f32(f"{p}.mlp.experts.down_proj_bias", fallback_shape=(E, H)),
                gate_up_mxfp4=gu_mx,
                down_mxfp4=dn_mx,
            )
        )

    lm_head = None if cfg.tie_word_embeddings else _get_f32("lm_head.weight")
    weights = GptOssModelWeights(
        embed_tokens=_get_f32("model.embed_tokens.weight"),
        layers=tuple(layers),
        final_norm=_get_f32("model.norm.weight"),
        lm_head=lm_head,
    )
    return cfg, weights


# ---------------------------------------------------------------------------
# Kernel compilation specs, MoE weight packing & symbolic program builder
# ---------------------------------------------------------------------------


def _build_gpt_oss_kernel_specs(
    arm_name: str,
    kv_suffix: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(compile_specs, pipeline_specs)`` for all ``grain`` Week 3 + glue MSL 4.1 kernels."""
    if not has_gpt_oss_gpu_kernels(arm_name=arm_name):
        missing = [
            k
            for k in (
                *REQUIRED_GPT_OSS_GRAIN_KERNELS,
                *(("moe_w4a8_longk", "act_quant_int8_per_row") if arm_name == "pqa8" else ()),
            )
            if k not in grain.KERNEL_CATALOG
        ]
        raise RuntimeError(
            f"GPT-OSS Metal 4 export (arm={arm_name!r}) requires grain Week 3 kernel(s) "
            f"{missing} in grain.KERNEL_CATALOG"
        )

    glue_src = _preprocess_msl_source(GPT_OSS_GLUE_MSL)
    entries: list[tuple[str, str, int]] = []

    def _add_grain(kname: str, fn_names: list[str], req_tx: int = 0) -> None:
        src = grain.preprocess_msl(grain.kernel_path(kname))
        for fn in fn_names:
            entries.append((fn, src, req_tx))

    # Dense linear + norm + gather + KV write
    _add_grain("gemm_bf16", ["gemm_bf16_32x32", "gemm_bf16_64x64"], 128)
    _add_grain("rmsnorm", ["rmsnorm_bf16"], 256)
    _add_grain("gather_rows", ["gather_rows_bf16"], 256)
    _add_grain("paged_kv_write", [f"paged_kv_write_{kv_suffix}"], 128)

    # Week 3 sliding-window + learned per-head sink attention
    _add_grain(
        "sliding_sink_attn",
        [f"sliding_sink_decode_{kv_suffix}", f"sliding_sink_extend_{kv_suffix}"],
        128,
    )

    # Week 3 MoE routing, clamped SwiGLU, FC2 scatter-add, and expert GEMMs
    _add_grain("router_topk", ["router_topk_f32"], 128)
    _add_grain("fc2_scatter", ["fc2_scatter_add_bf16", "gpt_oss_swiglu_clamp"], 256)
    if arm_name == "mxfp4":
        _add_grain("moe_mxfp4", ["moe_mxfp4_decode_bm1", "moe_mxfp4_prefill"], 128)
    elif arm_name == "pqa8":
        _add_grain("act_quant_int8_per_row", ["act_quant_int8_per_row"], 256)
        _add_grain("moe_w4a8_longk", ["moe_w4a8_longk_decode", "moe_w4a8_longk_prefill"], 128)

    # Thin GPT-OSS MSL 4.1 glue kernels
    glue_fns = [
        ("gpt_oss_gemv_bf16_bias_f32", 128),
        ("gpt_oss_gemv_bf16_bias_bf16", 128),
        ("gpt_oss_add_bias_f32_to_bf16", 0),
        ("gpt_oss_residual_add_f32_bias_bf16", 0),
        ("gpt_oss_residual_add_bf16", 0),
        ("gpt_oss_qk_rope_bf16", 128),
    ]
    if arm_name == "bf16":
        glue_fns.append(("gpt_oss_moe_bf16_gemm", 128))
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


def _pack_moe_expert_slab(
    weights_3d: torch.Tensor,
    arm_name: str,
    *,
    prebuilt_mxfp4: GptOssMxfp4Experts | None = None,
) -> tuple[dict[str, bytes], int, int]:
    """Pack 3D ``[E, N, K]`` MoE expert slab; return ``(blobs, raw_bytes, active_per_expert_bytes)``."""
    if arm_name == "mxfp4":
        mx = prebuilt_mxfp4 if prebuilt_mxfp4 is not None else pack_gpt_oss_mxfp4_experts(weights_3d)
        validate_gpt_oss_mxfp4_expert_tensor(
            num_experts=mx.num_experts,
            out_features=mx.out_features,
            k_logical=mx.k_logical,
            packed_shape=mx.packed.shape,
            scales_shape=mx.scales.shape,
            packed_data=mx.packed,
            scale_data=mx.scales,
        )
        w_b = np.ascontiguousarray(mx.packed, dtype=np.uint8).tobytes()
        s_b = np.ascontiguousarray(mx.scales, dtype=np.uint8).tobytes()
        total = len(w_b) + len(s_b)
        return {"w": w_b, "s": s_b}, total, total // mx.num_experts

    arr = weights_3d.detach().cpu().to(torch.float64).numpy()
    e_cnt, n_out, k_in = arr.shape

    if arm_name == "bf16":
        w_b = f32_to_bf16_u16(arr).tobytes()
        return {"w": w_b}, len(w_b), len(w_b) // e_cnt

    if arm_name == "pqa8":
        g = 128 if (k_in % 128 == 0) else 64
        q = quantize_pqa8(arr.reshape(e_cnt * n_out, k_in), group_size=g)
        w_b = np.ascontiguousarray(q.q_u4, dtype=np.uint8).tobytes()
        s1_b = np.ascontiguousarray(q.s1, dtype=np.float32).tobytes()
        s2_b = np.ascontiguousarray(q.s2, dtype=np.uint8).tobytes()
        z2_b = np.ascontiguousarray(q.z2, dtype=np.uint8).tobytes()
        total = len(w_b) + len(s1_b) + len(s2_b) + len(z2_b)
        return {"w": w_b, "s1": s1_b, "s2": s2_b, "z2": z2_b}, total, total // e_cnt

    raise ValueError(f"Unsupported GPT-OSS arm: {arm_name!r}")


def _compute_gpt_oss_scratch_layout(
    cfg: GptOssConfig,
    max_m: int,
) -> tuple[dict[str, int], int]:
    """Compute non-overlapping 256 B-aligned scratch offsets for up to ``max_m`` tokens."""
    H = cfg.hidden_size
    I = cfg.intermediate_size
    E = cfg.num_local_experts
    top_k = cfg.num_experts_per_tok
    Q_dim = cfg.q_proj_out_features
    KV_dim = cfg.kv_proj_out_features
    max_rows_moe = max_m * top_k
    max_k_i8 = align_up(max(H, I), 128)

    cur = 0

    def _alloc(nbytes: int) -> int:
        nonlocal cur
        off = align_up(cur, 256)
        cur = off + align_up(max(nbytes, 256), 256)
        return off

    layout: dict[str, int] = {
        "residual": _alloc(max_m * H * 2),
        "normed": _alloc(max_m * H * 2),
        "q_bf16": _alloc(max_m * Q_dim * 2),
        "k_bf16": _alloc(max_m * KV_dim * 2),
        "v_bf16": _alloc(max_m * KV_dim * 2),
        "attn_out": _alloc(max_m * Q_dim * 2),
        "lin_f32": _alloc(max_m * max(Q_dim, KV_dim, H, E) * 4),
        "router_logits": _alloc(max_m * E * 4),
        "moe_expert_ids": _alloc(max_rows_moe * 4),
        "moe_expert_weights": _alloc(max_rows_moe * 4),
        "moe_gate_up_f32": _alloc(max_rows_moe * (2 * I) * 4),
        "moe_act_bf16": _alloc(max_rows_moe * I * 2),
        "moe_fc2_f32": _alloc(max_rows_moe * H * 4),
        "moe_out_bf16": _alloc(max_m * H * 2),
        "act_i8": _alloc(max_rows_moe * max_k_i8),
        "act_row_scales": _alloc(max_rows_moe * 4),
    }
    return layout, align_up(cur, INGOT_PAGE_ALIGN_BYTES)


def _build_gpt_oss_transformer_ops(
    *,
    cfg: GptOssConfig,
    arm_name: str,
    m: int,
    batch_size: int,
    mode: str,  # "decode" | "extend"
    alloc_ids: dict[str, int],
    param_arena: _ParamArena,
    pso_map: dict[str, int],
    scratch_layout: dict[str, int],
    num_kv_pages: int,
    kv_suffix: str,
    include_lm_head: bool = True,
    max_pages_per_seq: int = 16,
    first_op_barrier: int = 0,
) -> list[dict[str, Any]]:
    """Build exact symbolic Metal 4 ``ComputeDispatch`` ops for a full GPT-OSS forward pass."""
    ops: list[dict[str, Any]] = []
    H = cfg.hidden_size
    I = cfg.intermediate_size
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
    has_attn_bias = 1 if cfg.attention_bias else 0
    has_moe_bias = 1 if cfg.moe_bias else 0
    has_sinks = 1 if cfg.has_attention_sinks else 0
    sm_scale = 1.0 / math.sqrt(float(D))

    def _p(key: str, raw: bytes) -> tuple[int, int]:
        return param_aid, param_arena.add(key, raw)

    def _emit_bf16_linear(
        w_key: str,
        bias_key: str,
        in_aid: int,
        in_off: int,
        out_aid: int,
        out_off: int,
        n_out: int,
        k_in: int,
        *,
        has_bias: int,
        out_bf16: bool,
        barrier: int = 2,
    ) -> None:
        w_aid = alloc_ids[w_key]
        b_aid = alloc_ids[bias_key]
        if m <= 8:
            fn = "gpt_oss_gemv_bf16_bias_bf16" if out_bf16 else "gpt_oss_gemv_bf16_bias_f32"
            p_aid, p_off = _p(
                f"bgemv_{m}_{n_out}_{k_in}_{has_bias}",
                _pack_bias_gemm_params(m, n_out, k_in, k_in, k_in, n_out, has_bias),
            )
            ops.append(
                _dispatch_op(
                    pso_map[fn],
                    ((n_out + 3) // 4, m, 1),
                    (128, 1, 1),
                    [
                        (0, in_aid, in_off),
                        (1, w_aid, 0),
                        (2, b_aid, 0),
                        (3, out_aid, out_off),
                        (4, p_aid, p_off),
                    ],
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
                    [
                        (0, in_aid, in_off),
                        (1, w_aid, 0),
                        (2, tmp_aid, tmp_off),
                        (3, gp_aid, gp_off),
                    ],
                    barrier_before=2 if (barrier == 0 and out_bf16) else barrier,
                )
            )
            if out_bf16:
                ep_aid, ep_off = _p(
                    f"bcast_{m}_{n_out}_{has_bias}",
                    _pack_bias_epilogue_params(m, n_out, n_out, has_bias),
                )
                ops.append(
                    _dispatch_op(
                        pso_map["gpt_oss_add_bias_f32_to_bf16"],
                        ((n_out + 255) // 256, m, 1),
                        (256, 1, 1),
                        [
                            (0, tmp_aid, tmp_off),
                            (1, b_aid, 0),
                            (2, out_aid, out_off),
                            (3, ep_aid, ep_off),
                        ],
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
        has_bias: int,
        barrier: int = 2,
    ) -> None:
        total_rows = m * top_k
        if arm_name == "mxfp4":
            s_elems = align_up(k_in, 256)
            scale_stride = s_elems // 32
            mp_aid, mp_off = _p(
                f"moe_mx_{m}_{n_out}_{k_in}_{E}_{top_k}_{has_bias}",
                grain.pack_moe_gemm_params(
                    m, n_out, k_in, k_in, s_elems, scale_stride, n_out, E, top_k, 32, k_in // 32, has_bias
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
                        (3, alloc_ids[f"{prefix}.bias"], 0),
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
                    f"moe_pqa_dec_{m}_{n_out}_{k_in}_{E}_{top_k}_{g}_{has_bias}",
                    grain.pack_moe_gemm_params(
                        m, n_out, k_in, k_in, s_elems, num_g, n_out, E, top_k, g, num_g, has_bias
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
                            (5, alloc_ids[f"{prefix}.bias"], 0),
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
                    f"act_qi8_{num_in_rows}_{k_in}",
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
                    f"moe_pqa_pre_{m}_{n_out}_{k_in}_{E}_{top_k}_{g}_{has_bias}",
                    grain.pack_moe_gemm_params(
                        m, n_out, k_in, a_stride_i8, s_elems, num_g, n_out, E, top_k, g, num_g, has_bias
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
                            (5, alloc_ids[f"{prefix}.bias"], 0),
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

        if arm_name == "bf16":
            mp_aid, mp_off = _p(
                f"moe_bf16_{m}_{n_out}_{k_in}_{E}_{top_k}_{has_bias}",
                grain.pack_moe_gemm_params(
                    m, n_out, k_in, k_in, k_in, 0, n_out, E, top_k, 1, k_in, has_bias
                ),
            )
            ops.append(
                _dispatch_op(
                    pso_map["gpt_oss_moe_bf16_gemm"],
                    ((n_out + 3) // 4, total_rows, 1),
                    (128, 1, 1),
                    [
                        (0, in_aid, in_off),
                        (1, alloc_ids[f"{prefix}.w"], 0),
                        (2, alloc_ids[f"{prefix}.bias"], 0),
                        (3, scratch_aid, scratch_layout["moe_expert_ids"]),
                        (4, alloc_ids[row_map_key], 0),
                        (5, scratch_aid, out_off),
                        (6, mp_aid, mp_off),
                    ],
                    barrier_before=barrier,
                )
            )
            return

        raise ValueError(f"Unsupported GPT-OSS arm: {arm_name!r}")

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
        f"rmsnorm_{m}_{H}_{cfg.rms_norm_eps}",
        grain.pack_rmsnorm_params(m, H, H, H, cfg.rms_norm_eps, H),
    )
    rope_p_aid, rope_p_off = _p(
        f"qk_rope_{m}_{Hq}_{Hkv}_{D}_{cfg.rope_theta}",
        grain.pack_qk_norm_rope_params(m, Hq, Hkv, D, Q_dim, KV_dim, cfg.rms_norm_eps, cfg.rope_theta, D),
    )
    kvw_p_aid, kvw_p_off = _p(
        f"kv_write_{m}_{Hkv}_{D}_{cfg.page_tokens}_{num_kv_pages}",
        grain.pack_kv_write_params(m, Hkv, D, KV_dim, KV_dim, cfg.page_tokens, num_kv_pages, 1.0, 1.0),
    )
    o_res_aid, o_res_off = _p(
        f"ores_{m}_{H}_{has_attn_bias}",
        _pack_bias_epilogue_params(m, H, H, has_attn_bias),
    )
    rtopk_aid, rtopk_off = _p(
        f"rtopk_{m}_{E}_{top_k}",
        grain.pack_router_topk_params(m, E, top_k, E, 0, 1, 1),
    )
    swiglu_aid, swiglu_off = _p(
        f"gswiglu_{m * top_k}_{I}_{cfg.swiglu_alpha}_{cfg.swiglu_limit}",
        grain.pack_gpt_oss_swiglu_params(
            m * top_k, I, 2 * I, I, I, 1, cfg.swiglu_alpha, cfg.swiglu_limit
        ),
    )
    fc2_sc_aid, fc2_sc_off = _p(
        f"fc2sc_{m}_{H}_{top_k}_{has_moe_bias}",
        grain.pack_fc2_scatter_params(m, H, top_k, H, H, has_moe_bias),
    )
    h_elem_aid, h_elem_off = _p(f"elem_{m * H}", _pack_elem_params(m * H))

    # 2. Transformer layers 0 .. L-1
    for l in range(cfg.num_hidden_layers):
        lp = f"L{l}"
        window_size = cfg.window_size_for_layer(l)

        # 2a. Input RMSNorm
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

        # 2b. Q, K, V projections (exact BF16 + FP32 biases)
        _emit_bf16_linear(
            f"{lp}.q_proj.w", f"{lp}.q_proj.bias",
            scratch_aid, scratch_layout["normed"],
            scratch_aid, scratch_layout["q_bf16"],
            Q_dim, H, has_bias=has_attn_bias, out_bf16=True, barrier=2,
        )
        _emit_bf16_linear(
            f"{lp}.k_proj.w", f"{lp}.k_proj.bias",
            scratch_aid, scratch_layout["normed"],
            scratch_aid, scratch_layout["k_bf16"],
            KV_dim, H, has_bias=has_attn_bias, out_bf16=True, barrier=2 if m > 8 else 0,
        )
        _emit_bf16_linear(
            f"{lp}.v_proj.w", f"{lp}.v_proj.bias",
            scratch_aid, scratch_layout["normed"],
            scratch_aid, scratch_layout["v_bf16"],
            KV_dim, H, has_bias=has_attn_bias, out_bf16=True, barrier=2 if m > 8 else 0,
        )

        # 2c. Pure NeoX RoPE (NO QK-RMSNorm)
        ops.append(
            _dispatch_op(
                pso_map["gpt_oss_qk_rope_bf16"],
                ((Hq + Hkv + 3) // 4, m, 1),
                (128, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["q_bf16"]),
                    (1, scratch_aid, scratch_layout["k_bf16"]),
                    (2, alloc_ids["abi.input_positions"], 0),
                    (3, rope_p_aid, rope_p_off),
                ],
                barrier_before=2,
            )
        )

        # 2d. Paged KV write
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

        # 2e. Alternating sliding-window + learned per-head sink attention
        attn_p_aid, attn_p_off = _p(
            f"ss_attn_{mode}_{m}_{batch_size}_{Hq}_{Hkv}_{D}_{window_size}_{has_sinks}_{num_kv_pages}",
            grain.pack_sliding_sink_attn_params(
                m, batch_size, Hq, Hkv, D, Q_dim, Q_dim, cfg.page_tokens,
                max_pages_per_seq, num_kv_pages, window_size, has_sinks, sm_scale, 1.0, 1.0,
            ),
        )
        if mode == "decode":
            ops.append(
                _dispatch_op(
                    pso_map[f"sliding_sink_decode_{kv_suffix}"],
                    (Hq, batch_size, 1),
                    (128, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["q_bf16"]),
                        (1, kv_k_aid, 0),
                        (2, kv_v_aid, 0),
                        (3, alloc_ids["abi.page_block_table"], 0),
                        (4, alloc_ids["abi.seq_lens"], 0),
                        (5, alloc_ids[f"{lp}.sinks"], 0),
                        (6, scratch_aid, scratch_layout["attn_out"]),
                        (7, attn_p_aid, attn_p_off),
                    ],
                    barrier_before=2,
                )
            )
        else:
            ops.append(
                _dispatch_op(
                    pso_map[f"sliding_sink_extend_{kv_suffix}"],
                    (Hq, m, 1),
                    (128, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["q_bf16"]),
                        (1, kv_k_aid, 0),
                        (2, kv_v_aid, 0),
                        (3, alloc_ids["abi.page_block_table"], 0),
                        (4, alloc_ids["abi.seq_lens"], 0),
                        (5, alloc_ids["abi.req_idx"], 0),
                        (6, alloc_ids["abi.input_positions"], 0),
                        (7, alloc_ids[f"{lp}.sinks"], 0),
                        (8, scratch_aid, scratch_layout["attn_out"]),
                        (9, attn_p_aid, attn_p_off),
                    ],
                    barrier_before=2,
                )
            )

        # 2f. O projection (BF16) -> lin_f32 -> residual add (+ o_bias)
        _emit_bf16_linear(
            f"{lp}.o_proj.w", f"{lp}.o_proj.bias",
            scratch_aid, scratch_layout["attn_out"],
            scratch_aid, scratch_layout["lin_f32"],
            H, Q_dim, has_bias=0, out_bf16=False, barrier=2,
        )
        ops.append(
            _dispatch_op(
                pso_map["gpt_oss_residual_add_f32_bias_bf16"],
                ((H + 255) // 256, m, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["residual"]),
                    (1, scratch_aid, scratch_layout["lin_f32"]),
                    (2, alloc_ids[f"{lp}.o_proj.bias"], 0),
                    (3, o_res_aid, o_res_off),
                ],
                barrier_before=2,
            )
        )

        # 2g. Post-attention RMSNorm
        ops.append(
            _dispatch_op(
                pso_map["rmsnorm_bf16"],
                (m, 1, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["residual"]),
                    (1, alloc_ids[f"{lp}.post_attention_layernorm"], 0),
                    (2, scratch_aid, scratch_layout["normed"]),
                    (3, rms_p_aid, rms_p_off),
                ],
                barrier_before=2,
            )
        )

        # 2h. MoE Router linear (BF16 -> FP32 logits) + router_topk_f32 (bias + top-k before softmax)
        _emit_bf16_linear(
            f"{lp}.router.w", f"{lp}.router.bias",
            scratch_aid, scratch_layout["normed"],
            scratch_aid, scratch_layout["router_logits"],
            E, H, has_bias=0, out_bf16=False, barrier=2,
        )
        ops.append(
            _dispatch_op(
                pso_map["router_topk_f32"],
                (m, 1, 1),
                (128, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["router_logits"]),
                    (1, alloc_ids[f"{lp}.router.bias"], 0),
                    (2, scratch_aid, scratch_layout["moe_expert_ids"]),
                    (3, scratch_aid, scratch_layout["moe_expert_weights"]),
                    (4, rtopk_aid, rtopk_off),
                ],
                barrier_before=2,
            )
        )

        # 2i. MoE FC1 (`gate_up_proj`: [E, 2*I, H] + bias -> moe_gate_up_f32 [M*top_k, 2*I])
        _emit_moe_gemm(
            f"{lp}.moe.gate_up",
            scratch_aid, scratch_layout["normed"],
            m,
            "moe.fc1_row_map",
            scratch_layout["moe_gate_up_f32"],
            2 * I, H,
            has_bias=has_moe_bias,
            barrier=2,
        )

        # 2j. Clamped SwiGLU (`interleaved=1`, alpha=1.702, limit=7.0 -> moe_act_bf16 [M*top_k, I])
        ops.append(
            _dispatch_op(
                pso_map["gpt_oss_swiglu_clamp"],
                ((I + 255) // 256, m * top_k, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["moe_gate_up_f32"]),
                    (1, scratch_aid, scratch_layout["moe_gate_up_f32"]),
                    (2, scratch_aid, scratch_layout["moe_act_bf16"]),
                    (3, swiglu_aid, swiglu_off),
                ],
                barrier_before=2,
            )
        )

        # 2k. MoE FC2 (`down_proj`: [E, H, I], has_bias=0 here because fc2_scatter_add_bf16 adds bias)
        _emit_moe_gemm(
            f"{lp}.moe.down",
            scratch_aid, scratch_layout["moe_act_bf16"],
            m * top_k,
            "moe.fc2_row_map",
            scratch_layout["moe_fc2_f32"],
            H, I,
            has_bias=0,
            barrier=2,
        )

        # 2l. Single-copy weighted FC2 scatter-add (+ down_bias) -> moe_out_bf16 [M, H]
        ops.append(
            _dispatch_op(
                pso_map["fc2_scatter_add_bf16"],
                ((H + 255) // 256, m, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["moe_fc2_f32"]),
                    (1, scratch_aid, scratch_layout["moe_expert_weights"]),
                    (2, scratch_aid, scratch_layout["moe_expert_ids"]),
                    (3, alloc_ids[f"{lp}.moe.down.bias"], 0),
                    (4, scratch_aid, scratch_layout["moe_out_bf16"]),
                    (5, fc2_sc_aid, fc2_sc_off),
                ],
                barrier_before=2,
            )
        )

        # 2m. MoE residual add: residual += moe_out_bf16
        ops.append(
            _dispatch_op(
                pso_map["gpt_oss_residual_add_bf16"],
                ((m * H + 1023) // 1024, 1, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["residual"]),
                    (1, scratch_aid, scratch_layout["moe_out_bf16"]),
                    (2, h_elem_aid, h_elem_off),
                ],
                barrier_before=2,
            )
        )

    # 3. Final RMSNorm + lm_head (exact BF16)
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
    if include_lm_head:
        lm_w_key = "embed_tokens.w" if cfg.tie_word_embeddings else "lm_head.w"
        _emit_bf16_linear(
            lm_w_key, "zero_bias",
            scratch_aid, scratch_layout["normed"],
            alloc_ids["abi.logits_out"], 0,
            V, H, has_bias=0, out_bf16=False, barrier=2,
        )

    return ops


# ---------------------------------------------------------------------------
# Exported bundle & signed 16 KiB `ingot` exporter
# ---------------------------------------------------------------------------


@dataclass
class ExportedGptOssBundle:
    """Complete exported Rung 1 signed ``ingot`` metadata & symbolic layout."""

    ingot_path: Path
    output_format: str
    arm_name: str
    kv_precision: str
    config: GptOssConfig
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
    reference_model: GptOssModelReference | None = None
    extra_metadata: dict[str, Any] = field(default_factory=dict)


def export_gpt_oss_ingot(
    *,
    output_path: str | Path,
    arm_name: str = "mxfp4",
    kv_precision: str = "auto",
    config: GptOssConfig = GPT_OSS_20B_GEOMETRY,
    output_format: str = "packed",
    checkpoint_dir: str | Path | None = None,
    weights: GptOssModelWeights | None = None,
    reference_model: GptOssModelReference | None = None,
    model_id: str | None = None,
    seed: int = 20261216,
    initializer_range: float = 0.02,
    signing_key_hex: str | None = None,
    publisher_id: str = "superalloy-rung1",
    max_active: int = RUNG1_MAX_ACTIVE,
    num_kv_pages: int = 32,
    num_state_rows: int = 16,
    max_scratch_tokens: int = 256,
) -> ExportedGptOssBundle:
    """Export a real, GPU-executable, Ed25519-signed 16 KiB ``ingot`` for Rung 1 ``gpt_oss``."""
    arm = GPT_OSS_RECIPE.get_arm(arm_name)
    kv_suffix = _resolve_gpt_oss_kv_suffix(arm.name, kv_precision)
    out_path = Path(output_path)

    # 1. Load or synthesize weights
    ref_model = reference_model
    hf_weights = weights
    tokenizer_bytes: bytes | None = None
    chat_template_bytes: bytes = DEFAULT_CHAT_TEMPLATE_JINJA

    if checkpoint_dir is not None:
        ckpt = Path(checkpoint_dir)
        config, hf_weights = load_hf_gpt_oss_weights(ckpt, dequantize_reference_experts=(arm.name != "mxfp4"))
        if ckpt.is_dir():
            tokenizer_bytes, chat_template_bytes = load_hf_frontend_assets(ckpt, config.vocab_size)
    elif hf_weights is None:
        if ref_model is None:
            ref_model = make_seeded_gpt_oss_reference(
                config,
                seed=seed,
                dtype=torch.float32,
                max_rope_len=max(512, config.page_tokens * num_kv_pages),
                initializer_range=initializer_range,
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

    emb_raw = f32_to_bf16_u16(hf_weights.embed_tokens.detach().cpu().numpy()).tobytes()
    _add_persistent("embed_tokens.w", emb_raw)
    total_weight_bytes += len(emb_raw)
    if not config.tie_word_embeddings:
        assert hf_weights.lm_head is not None
        lm_raw = f32_to_bf16_u16(hf_weights.lm_head.detach().cpu().numpy()).tobytes()
        _add_persistent("lm_head.w", lm_raw)
        total_weight_bytes += len(lm_raw)
        weight_bytes_per_decode_step += len(lm_raw)
    else:
        weight_bytes_per_decode_step += len(emb_raw)

    # Zero-bias dummy buffer for unbiased BF16 GEMVs (lm_head)
    _add_persistent("zero_bias", bytes(max(config.vocab_size, config.hidden_size) * 4))

    # Static MoE row maps for up to max_scratch_tokens tokens
    max_m_cap = max(max_scratch_tokens, max_active)
    fc1_map = np.repeat(np.arange(max_m_cap, dtype=np.int32), config.num_experts_per_tok)
    fc2_map = np.arange(max_m_cap * config.num_experts_per_tok, dtype=np.int32)
    _add_persistent("moe.fc1_row_map", fc1_map.tobytes())
    _add_persistent("moe.fc2_row_map", fc2_map.tobytes())

    for l, lw in enumerate(hf_weights.layers):
        lp = f"L{l}"
        for nname, ntensor in (
            ("input_layernorm", lw.input_layernorm),
            ("post_attention_layernorm", lw.post_attention_layernorm),
            ("sinks", lw.sinks),
            ("q_proj.bias", lw.q_bias),
            ("k_proj.bias", lw.k_bias),
            ("v_proj.bias", lw.v_bias),
            ("o_proj.bias", lw.o_bias),
            ("router.bias", lw.router_bias),
        ):
            raw_f32 = np.ascontiguousarray(ntensor.detach().cpu().numpy(), dtype=np.float32).tobytes()
            _add_persistent(f"{lp}.{nname}", raw_f32)
            total_weight_bytes += len(raw_f32)
            weight_bytes_per_decode_step += len(raw_f32)

        for pname, ptensor in (
            ("q_proj.w", lw.q_proj),
            ("k_proj.w", lw.k_proj),
            ("v_proj.w", lw.v_proj),
            ("o_proj.w", lw.o_proj),
            ("router.w", lw.router_weight),
        ):
            raw_bf = f32_to_bf16_u16(ptensor.detach().cpu().numpy()).tobytes()
            _add_persistent(f"{lp}.{pname}", raw_bf)
            total_weight_bytes += len(raw_bf)
            weight_bytes_per_decode_step += len(raw_bf)

        # MoE expert slabs (native MXFP4 with K=2880->3072 & scale_stride=96 B, PQA8, or BF16)
        gu_blobs, gu_tot, gu_per_e = _pack_moe_expert_slab(
            lw.gate_up_proj, arm.name, prebuilt_mxfp4=lw.gate_up_mxfp4
        )
        for suf, bdata in gu_blobs.items():
            _add_persistent(f"{lp}.moe.gate_up.{suf}", bdata)
        gu_bias_raw = f32_to_bf16_u16(lw.gate_up_bias.detach().cpu().numpy()).tobytes()
        _add_persistent(f"{lp}.moe.gate_up.bias", gu_bias_raw)

        dn_blobs, dn_tot, dn_per_e = _pack_moe_expert_slab(
            lw.down_proj, arm.name, prebuilt_mxfp4=lw.down_mxfp4
        )
        for suf, bdata in dn_blobs.items():
            _add_persistent(f"{lp}.moe.down.{suf}", bdata)
        dn_bias_raw = f32_to_bf16_u16(lw.down_bias.detach().cpu().numpy()).tobytes()
        _add_persistent(f"{lp}.moe.down.bias", dn_bias_raw)

        total_weight_bytes += gu_tot + dn_tot + len(gu_bias_raw) + len(dn_bias_raw)
        active_experts_bytes = (
            config.num_experts_per_tok
            * (gu_per_e + dn_per_e + (len(gu_bias_raw) + len(dn_bias_raw)) // config.num_local_experts)
        )
        weight_bytes_per_decode_step += active_experts_bytes

    fn_raw = np.ascontiguousarray(hf_weights.final_norm.detach().cpu().numpy(), dtype=np.float32).tobytes()
    _add_persistent("final_norm", fn_raw)
    total_weight_bytes += len(fn_raw)
    weight_bytes_per_decode_step += len(fn_raw)

    # 3. ABI RetainedStorage + ScratchArena + Dynamic STATE_ROWS / KV_PAGES
    lane_cap = 1 << (max_active - 1).bit_length()
    T = RUNG1_COMPLETION_TOKEN_CAPACITY_T
    cont_spec = build_gpt_oss_continuation_layout(
        config, max_active=max_active, snapshot_rows=max(num_state_rows - max_active - 1, 4)
    )
    kv_unit_bytes = gpt_oss_kv_unit_bytes(kv_suffix, config)
    max_pages_per_seq = max(64, num_kv_pages)

    _add_retained("executor.frame_index", 256)
    _add_retained("executor.submission_sequence", 256)
    _add_retained("executor.completion_records", 2 * lane_cap * (16 + T) * 8)
    _add_retained("abi.request_slots", lane_cap * 4)
    _add_retained("abi.request_gens", lane_cap * 8)
    _add_retained("abi.grammar_mask", lane_cap * ((config.vocab_size + 31) // 32) * 4)
    _add_retained("abi.input_token_ids", max_m_cap * 4)
    _add_retained("abi.input_positions", max_m_cap * 4)
    _add_retained("abi.kv_write_slots", max_m_cap * 4)
    _add_retained("abi.page_block_table", lane_cap * max_pages_per_seq * 4)
    _add_retained("abi.seq_lens", lane_cap * 4)
    _add_retained("abi.req_idx", max_m_cap * 4)
    _add_retained("abi.logits_out", max_m_cap * config.vocab_size * 4)

    scratch_layout, scratch_bytes = _compute_gpt_oss_scratch_layout(config, max_m=max_m_cap)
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
                "maximum": max(num_state_rows, 1 + max_active * 8),
            },
        }
    )

    kv_planes_contract: list[dict[str, Any]] = []
    max_kv_pages_contract = max(num_kv_pages, config.context_limit // config.page_tokens)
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

    param_aid = next_id
    next_id += 1
    alloc_ids["params.table"] = param_aid
    param_arena = _ParamArena()

    # 4. Build compile specs & SerializedProgramBundle (`decode_b1` + `prefill_16`)
    compile_specs, pipeline_specs = _build_gpt_oss_kernel_specs(arm.name, kv_suffix)
    pso_map = {spec["archive_label"]: idx for idx, spec in enumerate(pipeline_specs)}

    def _common_inputs() -> list[dict[str, Any]]:
        return [
            {"allocation_id": alloc_ids["executor.frame_index"], "byte_offset": 0, "source": 21, "indexing": 1},
            {"allocation_id": alloc_ids["executor.submission_sequence"], "byte_offset": 0, "source": 22, "indexing": 1},
            {"allocation_id": alloc_ids["abi.request_slots"], "byte_offset": 0, "source": 2, "indexing": 2},
            {"allocation_id": alloc_ids["abi.request_gens"], "byte_offset": 0, "source": 3, "indexing": 2},
            {"allocation_id": alloc_ids["abi.grammar_mask"], "byte_offset": 0, "source": 18, "indexing": 2},
        ]

    decode_b1_ops = _build_gpt_oss_transformer_ops(
        cfg=config,
        arm_name=arm.name,
        m=1,
        batch_size=1,
        mode="decode",
        alloc_ids=alloc_ids,
        param_arena=param_arena,
        pso_map=pso_map,
        scratch_layout=scratch_layout,
        num_kv_pages=num_kv_pages,
        kv_suffix=kv_suffix,
        include_lm_head=True,
        max_pages_per_seq=max_pages_per_seq,
    )
    prefill_cap = min(16, max_m_cap)
    prefill_ops = _build_gpt_oss_transformer_ops(
        cfg=config,
        arm_name=arm.name,
        m=prefill_cap,
        batch_size=1,
        mode="extend",
        alloc_ids=alloc_ids,
        param_arena=param_arena,
        pso_map=pso_map,
        scratch_layout=scratch_layout,
        num_kv_pages=num_kv_pages,
        kv_suffix=kv_suffix,
        include_lm_head=True,
        max_pages_per_seq=max_pages_per_seq,
    )

    programs_serialized = [
        {"name": "decode_b1", "ops": decode_b1_ops},
        {"name": "terminal_prefill_16", "ops": prefill_ops},
    ]
    graphs_contract = [
        {
            "name": "decode_b1",
            "kind": "decode",
            "batch_capacity": 1,
            "token_capacity": 1,
            "prefill_capacity": 0,
            "packed_token_capacity": 1,
            "state_rows_per_request": 1,
            "inputs": _common_inputs(),
        },
        {
            "name": "terminal_prefill_16",
            "kind": "terminal_prefill",
            "batch_capacity": 1,
            "token_capacity": prefill_cap,
            "prefill_capacity": prefill_cap,
            "packed_token_capacity": prefill_cap,
            "state_rows_per_request": 1,
            "inputs": _common_inputs(),
        },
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

    # 5. Compile fat [air64 + applegpu] MTL4Archive via crucible (CaptureBinaries = 2 ONLY!)
    with tempfile.TemporaryDirectory(prefix="rung1_gpt_oss_mtl4_") as tmp_dir:
        archive_path = Path(tmp_dir) / "gpt_oss.mtl4archive"
        compile_report = dict(crucible.compile_mtl4_archive(compile_specs, str(archive_path)))

        if signing_key_hex is None:
            signing_key_hex, public_key_hex = crucible.generate_ed25519_keypair()
        else:
            public_key_hex = ""

        resolved_model_id = model_id or "openai/gpt-oss-20b"
        identity_hash = hashlib.blake2b(
            f"{resolved_model_id}|{arm.name}|{kv_suffix}|L{config.num_hidden_layers}|H{config.hidden_size}|E{config.num_local_experts}".encode("utf-8"),
            digest_size=12,
        ).hexdigest()

        eos_ids = [min(200_002, config.vocab_size - 1)]
        contract_dict: dict[str, Any] = {
            "model_id": resolved_model_id,
            "identity": f"gpt_oss:{arm.name}:{identity_hash}",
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
                "temperature": GPT_OSS_20B_DEFAULT_SAMPLING.temperature,
                "top_k": min(GPT_OSS_20B_DEFAULT_SAMPLING.top_k, config.vocab_size),
                "top_p": GPT_OSS_20B_DEFAULT_SAMPLING.top_p,
                "min_p": GPT_OSS_20B_DEFAULT_SAMPLING.min_p,
                "repetition_penalty": GPT_OSS_20B_DEFAULT_SAMPLING.repetition_penalty,
                "presence_penalty": GPT_OSS_20B_DEFAULT_SAMPLING.presence_penalty,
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
            "prefill_chunk_size": RUNG1_PREFILL_CHUNK_SIZE,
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

    return ExportedGptOssBundle(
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
        reference_model=ref_model,
        extra_metadata={
            "compile_report": compile_report,
            "scratch_layout": scratch_layout,
            "scratch_bytes": scratch_bytes,
            "max_pages_per_seq": max_pages_per_seq,
            "model_id": resolved_model_id,
            "hidden_s_elems_4bit": config.hidden_s_elems_4bit,
            "hidden_mxfp4_scale_stride": config.hidden_mxfp4_scale_stride,
            "intermediate_s_elems_4bit": config.intermediate_s_elems_4bit,
            "intermediate_mxfp4_scale_stride": config.intermediate_mxfp4_scale_stride,
            "tokenizer_json_bytes": len(tokenizer_bytes),
            "chat_template_bytes": len(chat_template_bytes),
        },
    )


# ---------------------------------------------------------------------------
# Zero-JIT Metal 4 GPU runner for Rung 1 qualification & benchmarking
# ---------------------------------------------------------------------------


class GptOssMetalRunner:
    """Zero-JIT Metal 4 GPU executor over a signed Rung 1 ``gpt_oss`` ``ingot``."""

    def __init__(self, bundle: ExportedGptOssBundle) -> None:
        self.bundle = bundle
        self.cfg = bundle.config
        self.arm_name = bundle.arm_name
        self.kv_precision = bundle.kv_precision
        self.alloc_ids = dict(bundle.alloc_ids)
        self.scratch_layout: dict[str, int] = dict(bundle.extra_metadata["scratch_layout"])
        self.max_pages_per_seq: int = int(bundle.extra_metadata.get("max_pages_per_seq", 64))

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
        cont_bytes = bundle.num_state_rows * bundle.state_row_bytes
        self.replay.allocate_buffer(self.alloc_ids["state.continuation_pool"], cont_bytes, False)
        self.replay.write_buffer(self.alloc_ids["state.continuation_pool"], bytes(cont_bytes), 0)

        # Allocate dynamic KV_PAGES planes
        self.kv_unit_bytes = bundle.kv_unit_bytes
        plane_bytes = bundle.num_kv_pages * self.kv_unit_bytes
        for l in range(self.cfg.num_hidden_layers):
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

    def run_prefill(
        self,
        token_ids: list[int],
        positions: list[int],
        slot_mapping: list[int],
        block_table: list[int],
        *,
        kv_len: int,
        include_lm_head: bool = True,
        poison_scratch: bool = True,
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        """Run real GPU ``Prefill`` / ``TerminalPrefill`` via ``sliding_sink_extend`` + MoE kernels."""
        m = len(token_ids)
        self._write_i32("abi.input_token_ids", token_ids)
        self._write_i32("abi.input_positions", positions)
        self._write_i32("abi.kv_write_slots", slot_mapping)
        self._write_i32("abi.req_idx", [0] * m)
        self._write_i32("abi.seq_lens", [kv_len])
        bt_padded = list(block_table) + [0] * max(0, self.max_pages_per_seq - len(block_table))
        self._write_i32("abi.page_block_table", bt_padded[: self.max_pages_per_seq])

        arena = _ParamArena()
        ops = _build_gpt_oss_transformer_ops(
            cfg=self.cfg,
            arm_name=self.arm_name,
            m=m,
            batch_size=1,
            mode="extend",
            alloc_ids=self.alloc_ids,
            param_arena=arena,
            pso_map=self.pso_map,
            scratch_layout=self.scratch_layout,
            num_kv_pages=self.bundle.num_kv_pages,
            kv_suffix=self.kv_precision,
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
        poison_scratch: bool = True,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Run real GPU batched ``Decode`` via ``sliding_sink_decode`` + MoE decode GEMV."""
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

        arena = _ParamArena()
        ops = _build_gpt_oss_transformer_ops(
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
            kv_suffix=self.kv_precision,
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
    ) -> tuple[bool, float]:
        """Confirm ``0x7FC0_DEAD`` poisoned scratch produces bit-identical logits vs clean replay."""
        self.clear_kv_and_state()
        scratch_bytes = int(self.bundle.extra_metadata["scratch_bytes"])
        self.replay.write_buffer(self.alloc_ids["scratch_arena"], bytes(scratch_bytes), 0)
        lg_clean, _ = self.run_prefill(
            token_ids, positions, slot_mapping, block_table, kv_len=kv_len, poison_scratch=False
        )
        assert lg_clean is not None

        self.clear_kv_and_state()
        lg_poison, _ = self.run_prefill(
            token_ids, positions, slot_mapping, block_table, kv_len=kv_len, poison_scratch=True
        )
        assert lg_poison is not None

        max_diff = float(np.max(np.abs(lg_clean - lg_poison)))
        return bool(np.array_equal(lg_clean, lg_poison)), max_diff

    def benchmark_decode_c1(
        self,
        *,
        ops_per_cb_split: int = 250,
        warmup_iters: int = 5,
        timed_iters: int = 30,
        poison_scratch: bool = False,
    ) -> dict[str, Any]:
        """Benchmark the ingot's own embedded ``decode_b1`` Program via ``quench_submit_program``."""
        bundle_json = self.replay.program_bundle_json()
        if not bundle_json:
            raise RuntimeError("Exported GPT-OSS ingot is missing ExecutableKind::Program bundle")
        parsed = json.loads(bundle_json)
        dec_prog = next((p for p in parsed["programs"] if p["name"] == "decode_b1"), None)
        if dec_prog is None:
            raise RuntimeError("SerializedProgramBundle missing `decode_b1` program")

        self._write_i32("abi.input_token_ids", [42 % self.cfg.vocab_size])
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
    "GPT_OSS_GLUE_MSL",
    "REQUIRED_GPT_OSS_GRAIN_KERNELS",
    "ExportedGptOssBundle",
    "GptOssMetalRunner",
    "export_gpt_oss_ingot",
    "has_gpt_oss_gpu_kernels",
    "load_hf_gpt_oss_weights",
]
