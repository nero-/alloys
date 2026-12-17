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

import gc
import hashlib
import importlib
import json
import math
import struct
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import grain
import numpy as np
import superalloy_crucible as crucible
import torch
from safetensors import safe_open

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
    PROGRAM_KIND_SPECULATIVE,
    QWEN4_35B_A3B_DEFAULT_SAMPLING,
    QWEN4_35B_A3B_GEOMETRY,
    QWEN4_MOE_RECIPE,
    QWEN4_STEERING_SCALE_CORE_PARAM,
    RUNG2_COMPLETION_TOKEN_CAPACITY_T,
    RUNG2_LIVE_PREFILL_BUCKETS,
    RUNG2_LIVE_PREFILL_CAP,
    RUNG2_MAX_ACTIVE,
    RUNG2_MAX_DRAFT_TOKENS,
    RUNG2_MTP_DRAFT_TOKENS,
    RUNG2_MTP_VERIFY_WIDTH,
    RUNG2_PREFILL_CHUNK_SIZE,
    RUNG2_VERIFY_WIDTH,
    VALID_PLE_MODES,
    VALID_QWEN4_SPECULATIVE_METHODS,
    VALUE_SOURCE_CORE_PARAMETER,
    VALUE_SOURCE_SPECULATIVE_PREFIX_LIMIT,
    CoreParameterSpec,
    Qwen4MoeConfig,
    build_qwen4_continuation_layout,
    qwen4_kv_unit_bytes,
)
from alloys.recipes.qwen4_moe.validation import (
    validate_qwen4_dflash2_checkpoint,
    validate_qwen4_moe_config,
    validate_qwen4_nvfp4_checkpoint,
)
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
#include <metal_simdgroup_matrix>
#include "grain/common.h"
#include "grain/packed_numeric.h"
#include "grain/abi/linear.h"
#include "grain/abi/moe.h"
#include "grain/abi/sampling.h"
#include "grain/abi/hybrid_sidecar.h"
#include "grain/abi/m3_spec_loop.h"

using namespace metal;

// 512-byte constant-cache FP8 E4M3FN -> half LUT (100% bit-exact for all 256 values; NaN 0x7F/0xFF -> 0.0h).
constant half QWEN4_E4M3_LUT[256] = {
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

// 32-byte constant-cache FP4 E2M1 -> half LUT (100% bit-exact).
constant half QWEN4_E2M1_LUT[16] = {
    0.0h, 0.5h, 1.0h, 1.5h, 2.0h, 3.0h, 4.0h, 6.0h,
    -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h
};

// 1 KiB constant-cache 2-nibble FP4 E2M1 pair -> half2 LUT (halves dequant LUT lookups & shifts!).
constant half2 QWEN4_E2M1_PAIR_LUT[256] = {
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

GRAIN_INLINE float qwen4_safe_sigmoid_f32(float x) {
    if (x >= 0.0f) {
        const float e = exp(-min(x, 88.0f));
        return 1.0f / (1.0f + e);
    }
    const float e = exp(max(x, -88.0f));
    return e / (1.0f + e);
}

GRAIN_INLINE float qwen4_safe_tanh_f32(float x) {
    if (x >= 20.0f) return 1.0f;
    if (x <= -20.0f) return -1.0f;
    return tanh(x);
}

GRAIN_INLINE float qwen4_safe_softplus_f32(float x) {
    if (x > 20.0f) return x;
    if (x < -88.0f) return 0.0f;
    return log(1.0f + exp(x));
}

GRAIN_INLINE float qwen4_decode_e4m3fn_f32(uchar b) {
    return float(QWEN4_E4M3_LUT[b]);
}

GRAIN_INLINE float qwen4_decode_fp4_e2m1_f32(uchar nib) {
    return float(QWEN4_E2M1_LUT[nib & 0xFu]);
}

GRAIN_INLINE float qwen4_decode_ue8m0_f32(uchar s) {
    return (s == 0u) ? as_type<float>(0x00400000u)
         : ((s == 0xFFu) ? 0.0f : as_type<float>(uint(s) << 23u));
}

GRAIN_INLINE float4 qwen4_decode_e4m3fn_x4(uint packed4) {
    return float4(
        float(QWEN4_E4M3_LUT[packed4 & 0xFFu]),
        float(QWEN4_E4M3_LUT[(packed4 >> 8u) & 0xFFu]),
        float(QWEN4_E4M3_LUT[(packed4 >> 16u) & 0xFFu]),
        float(QWEN4_E4M3_LUT[(packed4 >> 24u) & 0xFFu]));
}

GRAIN_INLINE float4 qwen4_lut_e2m1_x4(ushort packed4) {
    const half2 p0 = QWEN4_E2M1_PAIR_LUT[packed4 & 0xFFu];
    const half2 p1 = QWEN4_E2M1_PAIR_LUT[(packed4 >> 8u) & 0xFFu];
    return float4(float(p0.x), float(p0.y), float(p1.x), float(p1.y));
}

GRAIN_INLINE bfloat4 qwen4_deq_e2m1_x4_bf(ushort packed4, half sc) {
    const half2 p0 = QWEN4_E2M1_PAIR_LUT[packed4 & 0xFFu] * sc;
    const half2 p1 = QWEN4_E2M1_PAIR_LUT[(packed4 >> 8u) & 0xFFu] * sc;
    return bfloat4(bfloat(p0.x), bfloat(p0.y), bfloat(p1.x), bfloat(p1.y));
}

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
    uint32_t per_row_parity_s2; // 0 = W_s2[e], 1 = W_s2[2*e + (n & 1)] (interleaved gate/up)
    uint32_t has_s2_table;      // 1 = use per-expert W_s2 buffer, 0 = fallback to global_scale
};
static_assert(sizeof(Qwen4MoeNvfp4Params) == 48, "Qwen4MoeNvfp4Params must be 48 bytes");

struct Qwen4HcDynamicParams {
    uint32_t M;
    uint32_t S;
    uint32_t H;
    uint32_t L;
    float    eps;
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};
static_assert(sizeof(Qwen4HcDynamicParams) == 32, "Qwen4HcDynamicParams must be 32 bytes");

struct Qwen4RealGdnParams {
    uint32_t M;
    uint32_t num_k_heads;
    uint32_t num_v_heads;
    uint32_t d_k;
    uint32_t d_v;
    uint32_t conv_channels;
    uint32_t conv_kernel;
    uint32_t state_row_stride_f32;
    uint32_t s_offset_f32;
    uint32_t conv_offset_bf16;
    uint32_t num_state_rows;
    uint32_t gate_is_sigmoid;
    float    rms_eps;
    float    q_scale;
    uint32_t is_spec_verify;
    uint32_t _pad0;
};
static_assert(sizeof(Qwen4RealGdnParams) == 64, "Qwen4RealGdnParams must be 64 bytes");

struct Qwen4PleParams {
    uint32_t M;
    uint32_t S;
    uint32_t H;
    uint32_t conv_kernel;
    uint32_t dilation;
    uint32_t state_len;
    uint32_t state_row_stride_bf16;
    uint32_t ple_conv_offset_bf16;
    uint32_t ple_hist_offset_i64;
    uint32_t num_state_rows;
    int32_t  eos_token_id;
    uint32_t is_spec_verify;
    float    rms_eps;
    float    weight_scale;
    uint32_t table_rows;
    uint32_t ple_active;
};
static_assert(sizeof(Qwen4PleParams) == 64, "Qwen4PleParams must be 64 bytes");

struct Qwen4DflashConvParams {
    uint32_t N;
    uint32_t H;
    uint32_t group_size;
    uint32_t block_size;
    uint32_t taps;
    uint32_t delta_stride;
    uint32_t side;
    uint32_t _pad0;
};
static_assert(sizeof(Qwen4DflashConvParams) == 32, "Qwen4DflashConvParams must be 32 bytes");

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

// Weight-reusing Small-M (1 <= M <= 8) BF16 GEMV: loads each weight row B[n, :] ONCE from UMA DRAM
// and accumulates across all M tokens in scalar registers (zero dynamic array indexing / zero stack spill!),
// eliminating M-fold DRAM amplification during MTP (M=4) and DFlash2 (M=8) speculative verification!
// Dispatch: grid = (div_ceil(N, 4), 1, 1), tg = (128, 1, 1)
template <bool OutBF16>
[[kernel]] void qwen4_gemv_bf16_smallm_impl(
    device const bfloat* A_ptr       [[buffer(0)]],
    device const bfloat* B_ptr       [[buffer(1)]],
    device uchar* C_raw              [[buffer(2)]],
    constant Qwen4GemmParams& p      [[buffer(3)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint n = tgid.x * 4u + simd_id;
    const uint M = min(p.M, 8u);
    if (n >= p.N || M == 0u) {
        return;
    }
    const ulong b_row = grain_offset_2d(n, p.B_stride, 0u);
    const bool vec_ok = ((p.A_stride & 3u) == 0u) && ((p.B_stride & 3u) == 0u);
    const uint nvec8 = vec_ok ? (p.K >> 3u) : 0u;
    const device bfloat4* b4 = reinterpret_cast<device const bfloat4*>(B_ptr + b_row);

    const uint stride4 = p.A_stride >> 2u;
    const device bfloat4* a4_base = reinterpret_cast<device const bfloat4*>(A_ptr);

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;

    if (vec_ok) {
        if (M == 8u) {
            for (uint v = lane; v < nvec8; v += 32u) {
                const uint idx = v * 2u;
                const float4 bw0 = float4(b4[idx]);
                const float4 bw1 = float4(b4[idx + 1u]);
                const device bfloat4* a = a4_base + idx;
                s0 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); a += stride4;
                s1 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); a += stride4;
                s2 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); a += stride4;
                s3 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); a += stride4;
                s4 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); a += stride4;
                s5 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); a += stride4;
                s6 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); a += stride4;
                s7 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1);
            }
        } else if (M == 4u) {
            for (uint v = lane; v < nvec8; v += 32u) {
                const uint idx = v * 2u;
                const float4 bw0 = float4(b4[idx]);
                const float4 bw1 = float4(b4[idx + 1u]);
                const device bfloat4* a = a4_base + idx;
                s0 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); a += stride4;
                s1 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); a += stride4;
                s2 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); a += stride4;
                s3 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1);
            }
        } else {
            for (uint v = lane; v < nvec8; v += 32u) {
                const uint idx = v * 2u;
                const float4 bw0 = float4(b4[idx]);
                const float4 bw1 = float4(b4[idx + 1u]);
                const device bfloat4* a = a4_base + idx;
                s0 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1);
                if (M > 1u) { a += stride4; s1 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
                if (M > 2u) { a += stride4; s2 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
                if (M > 3u) { a += stride4; s3 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
                if (M > 4u) { a += stride4; s4 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
                if (M > 5u) { a += stride4; s5 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
                if (M > 6u) { a += stride4; s6 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
                if (M > 7u) { a += stride4; s7 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
            }
        }
    }

    const uint k_tail_start = nvec8 << 3u;
    for (uint k = k_tail_start + lane; k < p.K; k += 32u) {
        const float bv = float(B_ptr[b_row + k]);
        const device bfloat* a = A_ptr + k;
        s0 = fma(float(*a), bv, s0);
        if (M > 1u) { a += p.A_stride; s1 = fma(float(*a), bv, s1); }
        if (M > 2u) { a += p.A_stride; s2 = fma(float(*a), bv, s2); }
        if (M > 3u) { a += p.A_stride; s3 = fma(float(*a), bv, s3); }
        if (M > 4u) { a += p.A_stride; s4 = fma(float(*a), bv, s4); }
        if (M > 5u) { a += p.A_stride; s5 = fma(float(*a), bv, s5); }
        if (M > 6u) { a += p.A_stride; s6 = fma(float(*a), bv, s6); }
        if (M > 7u) { a += p.A_stride; s7 = fma(float(*a), bv, s7); }
    }

    const float r0 = simd_sum(s0);
    const float r1 = (M > 1u) ? simd_sum(s1) : 0.0f;
    const float r2 = (M > 2u) ? simd_sum(s2) : 0.0f;
    const float r3 = (M > 3u) ? simd_sum(s3) : 0.0f;
    const float r4 = (M > 4u) ? simd_sum(s4) : 0.0f;
    const float r5 = (M > 5u) ? simd_sum(s5) : 0.0f;
    const float r6 = (M > 6u) ? simd_sum(s6) : 0.0f;
    const float r7 = (M > 7u) ? simd_sum(s7) : 0.0f;
    if (lane == 0u) {
        const float vals[8] = {r0, r1, r2, r3, r4, r5, r6, r7};
        for (uint m = 0u; m < M; ++m) {
            const ulong c_off = grain_offset_2d(m, p.C_stride, n);
            if constexpr (OutBF16) {
                reinterpret_cast<device bfloat*>(C_raw)[c_off] = bfloat(vals[m]);
            } else {
                reinterpret_cast<device float*>(C_raw)[c_off] = vals[m];
            }
        }
    }
}

template [[host_name("qwen4_gemv_bf16_smallm_f32")]] kernel void qwen4_gemv_bf16_smallm_impl<false>(
    device const bfloat*, device const bfloat*, device uchar*, constant Qwen4GemmParams&, uint2, uint, uint);
template [[host_name("qwen4_gemv_bf16_smallm_bf16")]] kernel void qwen4_gemv_bf16_smallm_impl<true>(
    device const bfloat*, device const bfloat*, device uchar*, constant Qwen4GemmParams&, uint2, uint, uint);

// Native MXFP8 W8A16 (FP8 E4M3FN + UE8M0 group_size=32) GEMV & tiled Small-M (1..8 rows/TG).
// Uses 512-byte constant-cache QWEN4_E4M3_LUT[256] + 32-element full-block scale factoring
// (297.5 GB/s on M5 Pro lm_head M=1 — 99.9% of UMA ceiling!).
// Dispatch: grid = (div_ceil(N, 4), div_ceil(M, 8), 1), tg = (128, 1, 1)
template <bool OutBF16>
[[kernel]] void qwen4_gemv_mxfp8_w8a16_impl(
    device const bfloat* A_ptr       [[buffer(0)]],
    device const uchar* B_u8         [[buffer(1)]],
    device const uchar* B_scales     [[buffer(2)]],
    device uchar* C_raw              [[buffer(3)]],
    constant Qwen4GemmParams& p      [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint n = tgid.x * 4u + simd_id;
    const uint m0 = tgid.y * 8u;
    if (n >= p.N || m0 >= p.M) {
        return;
    }
    const uint m_cnt = min(8u, p.M - m0);
    const ulong b_row = grain_offset_2d(n, p.B_stride, 0u);
    const uint s_stride = (p._pad0 > 0u) ? p._pad0 : ((p.K + 31u) >> 5u);
    const ulong s_row = grain_offset_2d(n, s_stride, 0u);
    const bool vec32_ok = ((p.A_stride & 3u) == 0u) && ((p.B_stride & 31u) == 0u);
    const bool vec16_ok = ((p.A_stride & 3u) == 0u) && ((p.B_stride & 15u) == 0u);
    const uint num_blks32 = vec32_ok ? (p.K >> 5u) : 0u;
    const uint num_half_blks = vec16_ok ? (p.K >> 4u) : 0u;

    if (m_cnt == 1u) {
        const ulong a_row = grain_offset_2d(m0, p.A_stride, 0u);
        float sum = 0.0f;
        uint k_done = 0u;
        if (num_blks32 >= 32u) {
            // 100% SIMD occupancy with 1 scale load + 1 scale multiply per 32 elements!
            for (uint blk = lane; blk < num_blks32; blk += 32u) {
                const device uint4* b16 = reinterpret_cast<device const uint4*>(B_u8 + b_row + ulong(blk) * 32ull);
                const uint4 raw0 = b16[0];
                const uint4 raw1 = b16[1];
                const float scale = qwen4_decode_ue8m0_f32(B_scales[s_row + ulong(blk)]);
                const device bfloat4* a4 = reinterpret_cast<device const bfloat4*>(A_ptr + a_row + ulong(blk) * 32ull);
                const float d = dot(float4(a4[0]), qwen4_decode_e4m3fn_x4(raw0.x))
                              + dot(float4(a4[1]), qwen4_decode_e4m3fn_x4(raw0.y))
                              + dot(float4(a4[2]), qwen4_decode_e4m3fn_x4(raw0.z))
                              + dot(float4(a4[3]), qwen4_decode_e4m3fn_x4(raw0.w))
                              + dot(float4(a4[4]), qwen4_decode_e4m3fn_x4(raw1.x))
                              + dot(float4(a4[5]), qwen4_decode_e4m3fn_x4(raw1.y))
                              + dot(float4(a4[6]), qwen4_decode_e4m3fn_x4(raw1.z))
                              + dot(float4(a4[7]), qwen4_decode_e4m3fn_x4(raw1.w));
                sum = fma(scale, d, sum);
            }
            k_done = num_blks32 << 5u;
        } else if (num_half_blks > 0u) {
            // Keep 100% SIMD occupancy for K=512 (32 half-blocks of 16 weights)!
            for (uint hb = lane; hb < num_half_blks; hb += 32u) {
                const uint4 raw = *reinterpret_cast<device const uint4*>(B_u8 + b_row + ulong(hb) * 16ull);
                const float scale = qwen4_decode_ue8m0_f32(B_scales[s_row + ulong(hb >> 1u)]);
                const device bfloat4* a4 = reinterpret_cast<device const bfloat4*>(A_ptr + a_row + ulong(hb) * 16ull);
                const float d = dot(float4(a4[0]), qwen4_decode_e4m3fn_x4(raw.x))
                              + dot(float4(a4[1]), qwen4_decode_e4m3fn_x4(raw.y))
                              + dot(float4(a4[2]), qwen4_decode_e4m3fn_x4(raw.z))
                              + dot(float4(a4[3]), qwen4_decode_e4m3fn_x4(raw.w));
                sum = fma(scale, d, sum);
            }
            k_done = num_half_blks << 4u;
        }
        for (uint k = k_done + lane; k < p.K; k += 32u) {
            const float scale = qwen4_decode_ue8m0_f32(B_scales[s_row + ulong(k >> 5u)]);
            const float w = qwen4_decode_e4m3fn_f32(B_u8[b_row + k]) * scale;
            sum = fma(float(A_ptr[a_row + k]), w, sum);
        }
        const float total = simd_sum(sum);
        if (lane == 0u) {
            const ulong c_off = grain_offset_2d(m0, p.C_stride, n);
            if constexpr (OutBF16) {
                reinterpret_cast<device bfloat*>(C_raw)[c_off] = bfloat(total);
            } else {
                reinterpret_cast<device float*>(C_raw)[c_off] = total;
            }
        }
        return;
    }

    const uint stride4 = p.A_stride >> 2u;
    const device bfloat* a_base = A_ptr + grain_offset_2d(m0, p.A_stride, 0u);
    const device bfloat4* a4_base = reinterpret_cast<device const bfloat4*>(a_base);

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    uint k_done = 0u;

    if (num_blks32 >= 32u) {
        for (uint blk = lane; blk < num_blks32; blk += 32u) {
            const device uint4* b16 = reinterpret_cast<device const uint4*>(B_u8 + b_row + ulong(blk) * 32ull);
            const uint4 raw0 = b16[0];
            const uint4 raw1 = b16[1];
            const float scale = qwen4_decode_ue8m0_f32(B_scales[s_row + ulong(blk)]);
            const uint words[8] = {raw0.x, raw0.y, raw0.z, raw0.w, raw1.x, raw1.y, raw1.z, raw1.w};
            const ulong idx0 = ulong(blk) * 8ull;
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            float b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
            GRAIN_UNROLL_FULL
            for (uint q = 0u; q < 8u; ++q) {
                const float4 w = qwen4_decode_e4m3fn_x4(words[q]);
                const device bfloat4* a = a4_base + idx0 + q;
                b0 += dot(float4(*a), w);
                if (m_cnt > 1u) { a += stride4; b1 += dot(float4(*a), w); }
                if (m_cnt > 2u) { a += stride4; b2 += dot(float4(*a), w); }
                if (m_cnt > 3u) { a += stride4; b3 += dot(float4(*a), w); }
                if (m_cnt > 4u) { a += stride4; b4 += dot(float4(*a), w); }
                if (m_cnt > 5u) { a += stride4; b5 += dot(float4(*a), w); }
                if (m_cnt > 6u) { a += stride4; b6 += dot(float4(*a), w); }
                if (m_cnt > 7u) { a += stride4; b7 += dot(float4(*a), w); }
            }
            s0 = fma(scale, b0, s0);
            if (m_cnt > 1u) s1 = fma(scale, b1, s1);
            if (m_cnt > 2u) s2 = fma(scale, b2, s2);
            if (m_cnt > 3u) s3 = fma(scale, b3, s3);
            if (m_cnt > 4u) s4 = fma(scale, b4, s4);
            if (m_cnt > 5u) s5 = fma(scale, b5, s5);
            if (m_cnt > 6u) s6 = fma(scale, b6, s6);
            if (m_cnt > 7u) s7 = fma(scale, b7, s7);
        }
        k_done = num_blks32 << 5u;
    } else if (num_half_blks > 0u) {
        for (uint hb = lane; hb < num_half_blks; hb += 32u) {
            const uint4 raw = *reinterpret_cast<device const uint4*>(B_u8 + b_row + ulong(hb) * 16ull);
            const float scale = qwen4_decode_ue8m0_f32(B_scales[s_row + ulong(hb >> 1u)]);
            const uint words[4] = {raw.x, raw.y, raw.z, raw.w};
            const ulong idx0 = ulong(hb) * 4ull;
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            float b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
            GRAIN_UNROLL_FULL
            for (uint q = 0u; q < 4u; ++q) {
                const float4 w = qwen4_decode_e4m3fn_x4(words[q]);
                const device bfloat4* a = a4_base + idx0 + q;
                b0 += dot(float4(*a), w);
                if (m_cnt > 1u) { a += stride4; b1 += dot(float4(*a), w); }
                if (m_cnt > 2u) { a += stride4; b2 += dot(float4(*a), w); }
                if (m_cnt > 3u) { a += stride4; b3 += dot(float4(*a), w); }
                if (m_cnt > 4u) { a += stride4; b4 += dot(float4(*a), w); }
                if (m_cnt > 5u) { a += stride4; b5 += dot(float4(*a), w); }
                if (m_cnt > 6u) { a += stride4; b6 += dot(float4(*a), w); }
                if (m_cnt > 7u) { a += stride4; b7 += dot(float4(*a), w); }
            }
            s0 = fma(scale, b0, s0);
            if (m_cnt > 1u) s1 = fma(scale, b1, s1);
            if (m_cnt > 2u) s2 = fma(scale, b2, s2);
            if (m_cnt > 3u) s3 = fma(scale, b3, s3);
            if (m_cnt > 4u) s4 = fma(scale, b4, s4);
            if (m_cnt > 5u) s5 = fma(scale, b5, s5);
            if (m_cnt > 6u) s6 = fma(scale, b6, s6);
            if (m_cnt > 7u) s7 = fma(scale, b7, s7);
        }
        k_done = num_half_blks << 4u;
    }

    for (uint k = k_done + lane; k < p.K; k += 32u) {
        const float scale = qwen4_decode_ue8m0_f32(B_scales[s_row + ulong(k >> 5u)]);
        const float w = qwen4_decode_e4m3fn_f32(B_u8[b_row + k]) * scale;
        const device bfloat* a = a_base + k;
        s0 = fma(float(*a), w, s0);
        if (m_cnt > 1u) { a += p.A_stride; s1 = fma(float(*a), w, s1); }
        if (m_cnt > 2u) { a += p.A_stride; s2 = fma(float(*a), w, s2); }
        if (m_cnt > 3u) { a += p.A_stride; s3 = fma(float(*a), w, s3); }
        if (m_cnt > 4u) { a += p.A_stride; s4 = fma(float(*a), w, s4); }
        if (m_cnt > 5u) { a += p.A_stride; s5 = fma(float(*a), w, s5); }
        if (m_cnt > 6u) { a += p.A_stride; s6 = fma(float(*a), w, s6); }
        if (m_cnt > 7u) { a += p.A_stride; s7 = fma(float(*a), w, s7); }
    }

    const float r0 = simd_sum(s0);
    const float r1 = (m_cnt > 1u) ? simd_sum(s1) : 0.0f;
    const float r2 = (m_cnt > 2u) ? simd_sum(s2) : 0.0f;
    const float r3 = (m_cnt > 3u) ? simd_sum(s3) : 0.0f;
    const float r4 = (m_cnt > 4u) ? simd_sum(s4) : 0.0f;
    const float r5 = (m_cnt > 5u) ? simd_sum(s5) : 0.0f;
    const float r6 = (m_cnt > 6u) ? simd_sum(s6) : 0.0f;
    const float r7 = (m_cnt > 7u) ? simd_sum(s7) : 0.0f;
    if (lane == 0u) {
        const float vals[8] = {r0, r1, r2, r3, r4, r5, r6, r7};
        for (uint j = 0u; j < m_cnt; ++j) {
            const ulong c_off = grain_offset_2d(m0 + j, p.C_stride, n);
            if constexpr (OutBF16) {
                reinterpret_cast<device bfloat*>(C_raw)[c_off] = bfloat(vals[j]);
            } else {
                reinterpret_cast<device float*>(C_raw)[c_off] = vals[j];
            }
        }
    }
}

template [[host_name("qwen4_gemv_mxfp8_w8a16_f32")]] kernel void qwen4_gemv_mxfp8_w8a16_impl<false>(
    device const bfloat*, device const uchar*, device const uchar*, device uchar*, constant Qwen4GemmParams&, uint2, uint, uint);
template [[host_name("qwen4_gemv_mxfp8_w8a16_bf16")]] kernel void qwen4_gemv_mxfp8_w8a16_impl<true>(
    device const bfloat*, device const uchar*, device const uchar*, device uchar*, constant Qwen4GemmParams&, uint2, uint, uint);

// Hardware simdgroup_bfloat8x8 MMA W8A16_MXFP8 GEMM for M >= 2 (M=4, 7, 8, 128!).
// Note: E4M3FN (3 mantissa bits) x UE8M0 (exact power of 2) is 100% BIT-EXACT in bfloat (7 mantissa bits)!
// p._pad1 selects N-tile mode (all tg = (128, 1, 1)):
//   0: N_tile=64 (4 sg x 16 rows), grid.x = div_ceil(N, 64) — optimal for huge N (lm_head)
//   1: N_tile=32 (4 sg x 8 rows, 64B coalesced uint4 loads, padded stride 72, shared double-buffered tg_Ab), grid.x = div_ceil(N, 32)
//   2: N_tile=16 (2 N-slices x 2-way split-K, shared tg_Ab, 64B coalesced uint4 loads), grid.x = div_ceil(N, 16) — 200 GB/s on N=2048!
//   3: N_tile=8  (4-way split-K, per-sg 128B-line tg_Ab+tg_Wb, zero threadgroup_barrier in K loop), grid.x = div_ceil(N, 8) — 13.3 us on N=1024!
template <bool OutBF16>
[[kernel]] void qwen4_gemm_mxfp8_w8a16_mma_impl(
    device const bfloat* A_ptr       [[buffer(0)]],
    device const uchar* B_u8         [[buffer(1)]],
    device const uchar* B_scales     [[buffer(2)]],
    device uchar* C_raw              [[buffer(3)]],
    constant Qwen4GemmParams& p      [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint m0 = tgid.y * 8u;
    if (m0 >= p.M) return;
    const uint m_cnt = min(8u, p.M - m0);
    const uint s_stride = (p._pad0 > 0u) ? p._pad0 : ((p.K + 31u) >> 5u);
    const uint num_blks32 = p.K >> 5u;
    const uint mode = p._pad1;

    // Single shared 6.9 KiB threadgroup pool (3456 bfloats) across all 4 modes!
    // Prevents Metal from summing per-branch static threadgroup allocations (which would cap occupancy to 1 TG/core).
    threadgroup bfloat tg_pool[3456];

    // Mode 3: N_tile=8, 4-way split-K (tg=128, K_tile=32, 5.1 KiB of tg_pool) — saturates 20 GPU cores for N <= 1024!
    if (mode == 3u) {
        const uint n0 = tgid.x * 8u;
        if (n0 >= p.N) return;
        const uint k_per_sg = (num_blks32 + 3u) >> 2u;
        const uint bs = simd_id * k_per_sg;
        const uint be = min(bs + k_per_sg, num_blks32);

        threadgroup bfloat* tg_Ab_sg = &tg_pool[simd_id * (8u * 40u)];
        threadgroup bfloat* tg_Wb_sg = &tg_pool[1280u + simd_id * (8u * 40u)];
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        const uint w_r = lane >> 2u;       // 0..7
        const uint w_c8 = (lane & 3u) * 8u; // 0, 8, 16, 24 (16B = uint4 for A, 8B = uint2 for B_u8 -> 32B coalesced!)
        const uint w_n = n0 + w_r;
        const bool w_valid = (w_n < p.N);
        const bool a_valid = (w_r < m_cnt);
        const ulong b_row_base = w_valid ? grain_offset_2d(w_n, p.B_stride, 0u) : 0ull;
        const ulong s_row_base = w_valid ? grain_offset_2d(w_n, s_stride, 0u) : 0ull;
        const ulong a_row_base = a_valid ? grain_offset_2d(m0 + w_r, p.A_stride, 0u) : 0ull;
        threadgroup uint4* a_dst = reinterpret_cast<threadgroup uint4*>(&tg_Ab_sg[w_r * 40u + w_c8]);
        threadgroup bfloat4* w_dst4 = reinterpret_cast<threadgroup bfloat4*>(&tg_Wb_sg[w_r * 40u + w_c8]);

        for (uint blk = bs; blk < be; ++blk) {
            const ulong k0 = ulong(blk) * 32ull;
            a_dst[0] = a_valid ? *reinterpret_cast<device const uint4*>(A_ptr + a_row_base + k0 + ulong(w_c8)) : uint4(0u);
            if (w_valid) {
                const uint2 raw = *reinterpret_cast<device const uint2*>(B_u8 + b_row_base + k0 + ulong(w_c8));
                const float sc = qwen4_decode_ue8m0_f32(B_scales[s_row_base + ulong(blk)]);
                w_dst4[0] = bfloat4(qwen4_decode_e4m3fn_x4(raw.x) * sc);
                w_dst4[1] = bfloat4(qwen4_decode_e4m3fn_x4(raw.y) * sc);
            } else {
                w_dst4[0] = bfloat4(bfloat(0.0f));
                w_dst4[1] = bfloat4(bfloat(0.0f));
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            GRAIN_UNROLL_FULL
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_bfloat8x8 ma, mb;
                simdgroup_load(ma, &tg_Ab_sg[kk], 40u);
                simdgroup_load(mb, &tg_Wb_sg[kk], 40u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, ma, mb, acc);
            }
        }
        threadgroup float* tg_C = reinterpret_cast<threadgroup float*>(&tg_pool[simd_id * 128u]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(acc, tg_C, 8u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            const uint r = tid >> 3u, c = tid & 7u;
            if (r < m_cnt && (n0 + c) < p.N) {
                const float v = reinterpret_cast<threadgroup float*>(&tg_pool[0u])[tid]
                              + reinterpret_cast<threadgroup float*>(&tg_pool[128u])[tid]
                              + reinterpret_cast<threadgroup float*>(&tg_pool[256u])[tid]
                              + reinterpret_cast<threadgroup float*>(&tg_pool[384u])[tid];
                const ulong c_off = grain_offset_2d(m0 + r, p.C_stride, n0 + c);
                if constexpr (OutBF16) {
                    reinterpret_cast<device bfloat*>(C_raw)[c_off] = bfloat(v);
                } else {
                    reinterpret_cast<device float*>(C_raw)[c_off] = v;
                }
            }
        }
        return;
    }

    // Mode 2: N_tile=16, 2 N-slices x 2-way split-K with SHARED tg_Ab (6.9 KiB total, 200 GB/s on N=2048!)
    if (mode == 2u) {
        const uint n_tg = tgid.x * 16u;
        if (n_tg >= p.N) return;
        const uint n_slice = simd_id & 1u;
        const uint k_split = simd_id >> 1u;
        const uint n_sg = n_tg + n_slice * 8u;
        const uint num_blks64 = num_blks32 >> 1u;
        const uint half_b = (num_blks64 + 1u) >> 1u;
        const uint bs = k_split * half_b;
        const uint be = min(bs + half_b, num_blks64);
        const bool do_tail32 = ((num_blks32 & 1u) != 0u);

        threadgroup bfloat* tg_Wb_sg = &tg_pool[simd_id * (8u * 72u)];
        threadgroup bfloat* tg_Ab_ks = &tg_pool[2304u + k_split * (8u * 72u)];
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        const uint w_r = lane >> 2u;
        const uint w_c16 = (lane & 3u) * 16u;
        const uint w_blk_off = (lane & 2u) >> 1u;
        const uint w_n = n_sg + w_r;
        const bool w_valid = (w_n < p.N);
        const bool a_valid = (w_r < m_cnt);
        const ulong b_row_base = w_valid ? grain_offset_2d(w_n, p.B_stride, 0u) : 0ull;
        const ulong s_row_base = w_valid ? grain_offset_2d(w_n, s_stride, 0u) : 0ull;
        const ulong a_row_base = a_valid ? grain_offset_2d(m0 + w_r, p.A_stride, 0u) : 0ull;
        threadgroup bfloat4* w_dst4 = reinterpret_cast<threadgroup bfloat4*>(&tg_Wb_sg[w_r * 72u + w_c16]);
        threadgroup uint4* a_dst = reinterpret_cast<threadgroup uint4*>(&tg_Ab_ks[w_r * 72u + w_c16]);

        const uint max_iters = half_b;
        for (uint it = 0u; it < max_iters; ++it) {
            const uint b64 = bs + it;
            const bool active = (b64 < be);
            if (active) {
                const ulong k0 = ulong(b64) * 64ull;
                if (n_slice == 0u) {
                    if (a_valid) {
                        const device uint4* asrc = reinterpret_cast<device const uint4*>(A_ptr + a_row_base + k0 + ulong(w_c16));
                        a_dst[0] = asrc[0]; a_dst[1] = asrc[1];
                    } else {
                        a_dst[0] = uint4(0u); a_dst[1] = uint4(0u);
                    }
                }
                if (w_valid) {
                    const uint4 raw = *reinterpret_cast<device const uint4*>(B_u8 + b_row_base + k0 + ulong(w_c16));
                    const float sc = qwen4_decode_ue8m0_f32(B_scales[s_row_base + ulong(b64 * 2u + w_blk_off)]);
                    w_dst4[0] = bfloat4(qwen4_decode_e4m3fn_x4(raw.x) * sc);
                    w_dst4[1] = bfloat4(qwen4_decode_e4m3fn_x4(raw.y) * sc);
                    w_dst4[2] = bfloat4(qwen4_decode_e4m3fn_x4(raw.z) * sc);
                    w_dst4[3] = bfloat4(qwen4_decode_e4m3fn_x4(raw.w) * sc);
                } else {
                    w_dst4[0] = bfloat4(bfloat(0.0f)); w_dst4[1] = bfloat4(bfloat(0.0f));
                    w_dst4[2] = bfloat4(bfloat(0.0f)); w_dst4[3] = bfloat4(bfloat(0.0f));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active) {
                GRAIN_UNROLL_FULL
                for (uint kk = 0u; kk < 64u; kk += 8u) {
                    simdgroup_bfloat8x8 ma, mb;
                    simdgroup_load(ma, &tg_Ab_ks[kk], 72u);
                    simdgroup_load(mb, &tg_Wb_sg[kk], 72u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc, ma, mb, acc);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (do_tail32) {
            const uint blk = num_blks32 - 1u;
            const ulong k0 = ulong(blk) * 32ull;
            if (k_split == 1u && w_blk_off == 0u) {
                if (n_slice == 0u) {
                    if (a_valid) {
                        const device uint4* asrc = reinterpret_cast<device const uint4*>(A_ptr + a_row_base + k0 + ulong(w_c16));
                        a_dst[0] = asrc[0]; a_dst[1] = asrc[1];
                    } else {
                        a_dst[0] = uint4(0u); a_dst[1] = uint4(0u);
                    }
                }
                if (w_valid) {
                    const uint4 raw = *reinterpret_cast<device const uint4*>(B_u8 + b_row_base + k0 + ulong(w_c16));
                    const float sc = qwen4_decode_ue8m0_f32(B_scales[s_row_base + ulong(blk)]);
                    w_dst4[0] = bfloat4(qwen4_decode_e4m3fn_x4(raw.x) * sc);
                    w_dst4[1] = bfloat4(qwen4_decode_e4m3fn_x4(raw.y) * sc);
                    w_dst4[2] = bfloat4(qwen4_decode_e4m3fn_x4(raw.z) * sc);
                    w_dst4[3] = bfloat4(qwen4_decode_e4m3fn_x4(raw.w) * sc);
                } else {
                    w_dst4[0] = bfloat4(bfloat(0.0f)); w_dst4[1] = bfloat4(bfloat(0.0f));
                    w_dst4[2] = bfloat4(bfloat(0.0f)); w_dst4[3] = bfloat4(bfloat(0.0f));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (k_split == 1u) {
                GRAIN_UNROLL_FULL
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_bfloat8x8 ma, mb;
                    simdgroup_load(ma, &tg_Ab_ks[kk], 72u);
                    simdgroup_load(mb, &tg_Wb_sg[kk], 72u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc, ma, mb, acc);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* tg_C = reinterpret_cast<threadgroup float*>(&tg_pool[simd_id * 128u]);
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

    // Mode 1: N_tile=32 (4 sg x 8 rows, shared double-buffered tg_Ab -> 4x A reuse, 1 barrier/iter!)
    if (mode == 1u) {
        const uint n_tg = tgid.x * 32u;
        const uint n_sg = n_tg + simd_id * 8u;
        if (n_tg >= p.N) return;
        const uint num_blks64 = num_blks32 >> 1u;
        const bool do_tail32 = ((num_blks32 & 1u) != 0u);

        threadgroup bfloat* tg_Wb_sg = &tg_pool[simd_id * (8u * 72u)];
        threadgroup bfloat* tg_Ab0 = &tg_pool[2304u];
        threadgroup bfloat* tg_Ab1 = &tg_pool[2304u + 8u * 72u];
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        const uint a_r = tid >> 4u;
        const uint a_c = (tid & 15u) * 4u;
        const bool a_valid = (a_r < m_cnt);
        const ulong a_row = a_valid ? grain_offset_2d(m0 + a_r, p.A_stride, 0u) : 0ull;
        const uint w_r = lane >> 2u;
        const uint w_c16 = (lane & 3u) * 16u;
        const uint w_blk_off = (lane & 2u) >> 1u;
        const uint w_n = n_sg + w_r;
        const bool w_valid = (w_n < p.N);
        const ulong b_row_base = w_valid ? grain_offset_2d(w_n, p.B_stride, 0u) : 0ull;
        const ulong s_row_base = w_valid ? grain_offset_2d(w_n, s_stride, 0u) : 0ull;
        threadgroup bfloat4* w_dst4 = reinterpret_cast<threadgroup bfloat4*>(&tg_Wb_sg[w_r * 72u + w_c16]);

        for (uint b64 = 0u; b64 < num_blks64; ++b64) {
            threadgroup bfloat* tg_Ab_cur = ((b64 & 1u) == 0u) ? tg_Ab0 : tg_Ab1;
            const ulong k0 = ulong(b64) * 64ull;
            *reinterpret_cast<threadgroup bfloat4*>(&tg_Ab_cur[a_r * 72u + a_c]) = a_valid
                ? *reinterpret_cast<device const bfloat4*>(A_ptr + a_row + k0 + ulong(a_c))
                : bfloat4(bfloat(0.0f));
            if (w_valid) {
                const uint4 raw = *reinterpret_cast<device const uint4*>(B_u8 + b_row_base + k0 + ulong(w_c16));
                const float sc = qwen4_decode_ue8m0_f32(B_scales[s_row_base + ulong(b64 * 2u + w_blk_off)]);
                w_dst4[0] = bfloat4(qwen4_decode_e4m3fn_x4(raw.x) * sc);
                w_dst4[1] = bfloat4(qwen4_decode_e4m3fn_x4(raw.y) * sc);
                w_dst4[2] = bfloat4(qwen4_decode_e4m3fn_x4(raw.z) * sc);
                w_dst4[3] = bfloat4(qwen4_decode_e4m3fn_x4(raw.w) * sc);
            } else {
                w_dst4[0] = bfloat4(bfloat(0.0f)); w_dst4[1] = bfloat4(bfloat(0.0f));
                w_dst4[2] = bfloat4(bfloat(0.0f)); w_dst4[3] = bfloat4(bfloat(0.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            GRAIN_UNROLL_FULL
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_bfloat8x8 ma, mb;
                simdgroup_load(ma, &tg_Ab_cur[kk], 72u);
                simdgroup_load(mb, &tg_Wb_sg[kk], 72u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, ma, mb, acc);
            }
        }
        if (do_tail32) {
            threadgroup bfloat* tg_Ab_cur = ((num_blks64 & 1u) == 0u) ? tg_Ab0 : tg_Ab1;
            const uint blk = num_blks32 - 1u;
            const ulong k0 = ulong(blk) * 32ull;
            if (a_c < 32u) {
                *reinterpret_cast<threadgroup bfloat4*>(&tg_Ab_cur[a_r * 72u + a_c]) = a_valid
                    ? *reinterpret_cast<device const bfloat4*>(A_ptr + a_row + k0 + ulong(a_c))
                    : bfloat4(bfloat(0.0f));
            }
            if (w_blk_off == 0u) {
                if (w_valid) {
                    const uint4 raw = *reinterpret_cast<device const uint4*>(B_u8 + b_row_base + k0 + ulong(w_c16));
                    const float sc = qwen4_decode_ue8m0_f32(B_scales[s_row_base + ulong(blk)]);
                    w_dst4[0] = bfloat4(qwen4_decode_e4m3fn_x4(raw.x) * sc);
                    w_dst4[1] = bfloat4(qwen4_decode_e4m3fn_x4(raw.y) * sc);
                    w_dst4[2] = bfloat4(qwen4_decode_e4m3fn_x4(raw.z) * sc);
                    w_dst4[3] = bfloat4(qwen4_decode_e4m3fn_x4(raw.w) * sc);
                } else {
                    w_dst4[0] = bfloat4(bfloat(0.0f)); w_dst4[1] = bfloat4(bfloat(0.0f));
                    w_dst4[2] = bfloat4(bfloat(0.0f)); w_dst4[3] = bfloat4(bfloat(0.0f));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            GRAIN_UNROLL_FULL
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_bfloat8x8 ma, mb;
                simdgroup_load(ma, &tg_Ab_cur[kk], 72u);
                simdgroup_load(mb, &tg_Wb_sg[kk], 72u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, ma, mb, acc);
            }
        }
        threadgroup float* tg_C = reinterpret_cast<threadgroup float*>(&tg_pool[simd_id * 128u]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (n_sg < p.N) {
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
        return;
    }

    // Mode 0: N_tile=64 (4 sg x 16 rows, 6.1 KiB inside tg_pool) — optimal for huge N (lm_head)
    const uint n_tg = tgid.x * 64u;
    const uint n_sg = n_tg + simd_id * 16u;
    if (n_tg >= p.N) return;

    threadgroup bfloat* tg_Wb_sg = &tg_pool[simd_id * (16u * 40u)];
    threadgroup bfloat* tg_Ab0 = &tg_pool[2560u];
    threadgroup bfloat* tg_Ab1 = &tg_pool[2560u + 8u * 32u];

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint w_row_local = lane >> 1u;       // 0..15
    const uint w_k_chunk = (lane & 1u) * 16u;  // 0 or 16
    const uint w_n = n_sg + w_row_local;
    const bool w_valid = (w_n < p.N);
    const ulong b_row_base = w_valid ? grain_offset_2d(w_n, p.B_stride, 0u) : 0ull;
    const ulong s_row_base = w_valid ? grain_offset_2d(w_n, s_stride, 0u) : 0ull;
    threadgroup bfloat4* w_dst4 = reinterpret_cast<threadgroup bfloat4*>(
        &tg_Wb_sg[w_row_local * 40u + w_k_chunk]);

    if (m_cnt == 8u) {
        const device bfloat* a_base = A_ptr + grain_offset_2d(m0, p.A_stride, 0u);
        for (uint blk = 0u; blk < num_blks32; ++blk) {
            const ulong k0 = ulong(blk) * 32ull;
            if (w_valid) {
                const uint4 raw = *reinterpret_cast<device const uint4*>(B_u8 + b_row_base + k0 + ulong(w_k_chunk));
                const float sc = qwen4_decode_ue8m0_f32(B_scales[s_row_base + ulong(blk)]);
                w_dst4[0] = bfloat4(qwen4_decode_e4m3fn_x4(raw.x) * sc);
                w_dst4[1] = bfloat4(qwen4_decode_e4m3fn_x4(raw.y) * sc);
                w_dst4[2] = bfloat4(qwen4_decode_e4m3fn_x4(raw.z) * sc);
                w_dst4[3] = bfloat4(qwen4_decode_e4m3fn_x4(raw.w) * sc);
            } else {
                w_dst4[0] = bfloat4(bfloat(0.0f));
                w_dst4[1] = bfloat4(bfloat(0.0f));
                w_dst4[2] = bfloat4(bfloat(0.0f));
                w_dst4[3] = bfloat4(bfloat(0.0f));
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            GRAIN_UNROLL_FULL
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_bfloat8x8 ma;
                simdgroup_bfloat8x8 mb0, mb1;
                simdgroup_load(ma, a_base + k0 + kk, p.A_stride);
                simdgroup_load(mb0, &tg_Wb_sg[0u * 40u + kk], 40u, ulong2(0, 0), true);
                simdgroup_load(mb1, &tg_Wb_sg[8u * 40u + kk], 40u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
                simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
            }
        }
    } else {
        const uint a_r = tid >> 4u;
        const uint a_c = (tid & 15u) * 2u;
        const bool a_valid = (a_r < m_cnt);
        for (uint blk = 0u; blk < num_blks32; ++blk) {
            threadgroup bfloat* tg_Ab_cur = ((blk & 1u) == 0u) ? tg_Ab0 : tg_Ab1;
            const ulong k0 = ulong(blk) * 32ull;
            if (a_valid) {
                const ulong a_off = grain_offset_2d(m0 + a_r, p.A_stride, uint(k0) + a_c);
                *reinterpret_cast<threadgroup bfloat2*>(&tg_Ab_cur[a_r * 32u + a_c]) =
                    *reinterpret_cast<device const bfloat2*>(A_ptr + a_off);
            } else {
                *reinterpret_cast<threadgroup bfloat2*>(&tg_Ab_cur[a_r * 32u + a_c]) = bfloat2(bfloat(0.0f));
            }
            if (w_valid) {
                const uint4 raw = *reinterpret_cast<device const uint4*>(B_u8 + b_row_base + k0 + ulong(w_k_chunk));
                const float sc = qwen4_decode_ue8m0_f32(B_scales[s_row_base + ulong(blk)]);
                w_dst4[0] = bfloat4(qwen4_decode_e4m3fn_x4(raw.x) * sc);
                w_dst4[1] = bfloat4(qwen4_decode_e4m3fn_x4(raw.y) * sc);
                w_dst4[2] = bfloat4(qwen4_decode_e4m3fn_x4(raw.z) * sc);
                w_dst4[3] = bfloat4(qwen4_decode_e4m3fn_x4(raw.w) * sc);
            } else {
                w_dst4[0] = bfloat4(bfloat(0.0f));
                w_dst4[1] = bfloat4(bfloat(0.0f));
                w_dst4[2] = bfloat4(bfloat(0.0f));
                w_dst4[3] = bfloat4(bfloat(0.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            GRAIN_UNROLL_FULL
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_bfloat8x8 ma;
                simdgroup_bfloat8x8 mb0, mb1;
                simdgroup_load(ma, &tg_Ab_cur[kk], 32u);
                simdgroup_load(mb0, &tg_Wb_sg[0u * 40u + kk], 40u, ulong2(0, 0), true);
                simdgroup_load(mb1, &tg_Wb_sg[8u * 40u + kk], 40u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
                simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (n_sg < p.N) {
        threadgroup float* tg_C_sg = reinterpret_cast<threadgroup float*>(&tg_pool[simd_id * 256u]);
        simdgroup_store(acc0, &tg_C_sg[0], 16u);
        simdgroup_store(acc1, &tg_C_sg[8], 16u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 128u; idx += 32u) {
            const uint r = idx >> 4u;
            const uint c = idx & 15u;
            if (r < m_cnt && (n_sg + c) < p.N) {
                const ulong c_off = grain_offset_2d(m0 + r, p.C_stride, n_sg + c);
                if constexpr (OutBF16) {
                    reinterpret_cast<device bfloat*>(C_raw)[c_off] = bfloat(tg_C_sg[idx]);
                } else {
                    reinterpret_cast<device float*>(C_raw)[c_off] = tg_C_sg[idx];
                }
            }
        }
    }
}

template [[host_name("qwen4_gemm_mxfp8_w8a16_mma_f32")]] kernel void qwen4_gemm_mxfp8_w8a16_mma_impl<false>(
    device const bfloat*, device const uchar*, device const uchar*, device uchar*, constant Qwen4GemmParams&, uint2, uint, uint, uint);
template [[host_name("qwen4_gemm_mxfp8_w8a16_mma_bf16")]] kernel void qwen4_gemm_mxfp8_w8a16_mma_impl<true>(
    device const bfloat*, device const uchar*, device const uchar*, device uchar*, constant Qwen4GemmParams&, uint2, uint, uint, uint);

// ===========================================================================
// M3.5 Fused Multi-Projection & Shared-Expert SwiGLU Kernels (Dispatch/Barrier Reduction)
// ===========================================================================

struct Qwen4Multi4Params {
    uint32_t M;
    uint32_t K;
    uint32_t N0;
    uint32_t N1;
    uint32_t N2;
    uint32_t N3;
    uint32_t g0;            // cumulative TG count for proj 0
    uint32_t g1;            // cumulative TG count for proj 0+1
    uint32_t g2;            // cumulative TG count for proj 0+1+2
    uint32_t g3;            // total TG count
    uint32_t out_bf16_mask; // bit i == 1 => Out_i is bfloat (else float)
    uint32_t s_stride;      // (K + 31) / 32 for MXFP8
};
static_assert(sizeof(Qwen4Multi4Params) == 48, "Qwen4Multi4Params must be 48 bytes");

// Fused 4-way MXFP8 W8A16 GEMV for M=1 (GDN qkv+z+a+b, QSA q+q_gate+k+v -> 1 single dispatch!).
// Dispatch: grid = (g3, 1, 1), tg = (128, 1, 1)
[[kernel]] void qwen4_multi4_mxfp8_m1(
    device const bfloat* A_ptr       [[buffer(0)]],
    device const uchar* W0           [[buffer(1)]],
    device const uchar* S0           [[buffer(2)]],
    device const uchar* W1           [[buffer(3)]],
    device const uchar* S1           [[buffer(4)]],
    device const uchar* W2           [[buffer(5)]],
    device const uchar* S2           [[buffer(6)]],
    device const uchar* W3           [[buffer(7)]],
    device const uchar* S3           [[buffer(8)]],
    device uchar* Out0               [[buffer(9)]],
    device uchar* Out1               [[buffer(10)]],
    device uchar* Out2               [[buffer(11)]],
    device uchar* Out3               [[buffer(12)]],
    constant Qwen4Multi4Params& p    [[buffer(13)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    device const uchar* B_u8;
    device const uchar* B_sc;
    device uchar* C_raw;
    uint N_sub;
    uint local_tg;
    bool out_bf16;
    if (tgid < p.g0) {
        B_u8 = W0; B_sc = S0; C_raw = Out0; N_sub = p.N0; local_tg = tgid; out_bf16 = ((p.out_bf16_mask & 1u) != 0u);
    } else if (tgid < p.g1) {
        B_u8 = W1; B_sc = S1; C_raw = Out1; N_sub = p.N1; local_tg = tgid - p.g0; out_bf16 = ((p.out_bf16_mask & 2u) != 0u);
    } else if (tgid < p.g2) {
        B_u8 = W2; B_sc = S2; C_raw = Out2; N_sub = p.N2; local_tg = tgid - p.g1; out_bf16 = ((p.out_bf16_mask & 4u) != 0u);
    } else if (tgid < p.g3) {
        B_u8 = W3; B_sc = S3; C_raw = Out3; N_sub = p.N3; local_tg = tgid - p.g2; out_bf16 = ((p.out_bf16_mask & 8u) != 0u);
    } else {
        return;
    }
    const uint n = local_tg * 4u + simd_id;
    if (n >= N_sub) return;
    const ulong b_row = ulong(n) * ulong(p.K);
    const ulong s_row = ulong(n) * ulong(p.s_stride);
    const uint num_blks32 = p.K >> 5u;
    float sum = 0.0f;
    if (num_blks32 >= 32u) {
        for (uint blk = lane; blk < num_blks32; blk += 32u) {
            const device uint4* b16 = reinterpret_cast<device const uint4*>(B_u8 + b_row + ulong(blk) * 32ull);
            const uint4 raw0 = b16[0];
            const uint4 raw1 = b16[1];
            const float scale = qwen4_decode_ue8m0_f32(B_sc[s_row + ulong(blk)]);
            const device bfloat4* a4 = reinterpret_cast<device const bfloat4*>(A_ptr + ulong(blk) * 32ull);
            const float d = dot(float4(a4[0]), qwen4_decode_e4m3fn_x4(raw0.x))
                          + dot(float4(a4[1]), qwen4_decode_e4m3fn_x4(raw0.y))
                          + dot(float4(a4[2]), qwen4_decode_e4m3fn_x4(raw0.z))
                          + dot(float4(a4[3]), qwen4_decode_e4m3fn_x4(raw0.w))
                          + dot(float4(a4[4]), qwen4_decode_e4m3fn_x4(raw1.x))
                          + dot(float4(a4[5]), qwen4_decode_e4m3fn_x4(raw1.y))
                          + dot(float4(a4[6]), qwen4_decode_e4m3fn_x4(raw1.z))
                          + dot(float4(a4[7]), qwen4_decode_e4m3fn_x4(raw1.w));
            sum = fma(scale, d, sum);
        }
    } else {
        const uint num_hb = p.K >> 4u;
        for (uint hb = lane; hb < num_hb; hb += 32u) {
            const uint4 raw = *reinterpret_cast<device const uint4*>(B_u8 + b_row + ulong(hb) * 16ull);
            const float scale = qwen4_decode_ue8m0_f32(B_sc[s_row + ulong(hb >> 1u)]);
            const device bfloat4* a4 = reinterpret_cast<device const bfloat4*>(A_ptr + ulong(hb) * 16ull);
            const float d = dot(float4(a4[0]), qwen4_decode_e4m3fn_x4(raw.x))
                          + dot(float4(a4[1]), qwen4_decode_e4m3fn_x4(raw.y))
                          + dot(float4(a4[2]), qwen4_decode_e4m3fn_x4(raw.z))
                          + dot(float4(a4[3]), qwen4_decode_e4m3fn_x4(raw.w));
            sum = fma(scale, d, sum);
        }
    }
    const float total = simd_sum(sum);
    if (lane == 0u) {
        if (out_bf16) {
            reinterpret_cast<device bfloat*>(C_raw)[n] = bfloat(total);
        } else {
            reinterpret_cast<device float*>(C_raw)[n] = total;
        }
    }
}

// Fused 4-way MXFP8 W8A16 MMA GEMM for M >= 2 (GDN qkv+z+a+b, QSA q+q_gate+k+v -> 1 single dispatch!).
// M3.5b turbo: N_tile = 32 (4 sg x 8 rows, 64B coalesced uint4 loads, padded stride 72, zero threadgroup_barrier in K loop!).
// Note: out_bf16_mask bit 4 (0x10) == 1 selects N_tile=32 mode (g0..g3 computed with div_ceil(N, 32));
//       bit 4 == 0 preserves legacy N_tile=64 compatibility.
// Dispatch: grid = (g3, div_ceil(M, 8), 1), tg = (128, 1, 1)
[[kernel]] void qwen4_multi4_mxfp8_mma(
    device const bfloat* A_ptr       [[buffer(0)]],
    device const uchar* W0           [[buffer(1)]],
    device const uchar* S0           [[buffer(2)]],
    device const uchar* W1           [[buffer(3)]],
    device const uchar* S1           [[buffer(4)]],
    device const uchar* W2           [[buffer(5)]],
    device const uchar* S2           [[buffer(6)]],
    device const uchar* W3           [[buffer(7)]],
    device const uchar* S3           [[buffer(8)]],
    device uchar* Out0               [[buffer(9)]],
    device uchar* Out1               [[buffer(10)]],
    device uchar* Out2               [[buffer(11)]],
    device uchar* Out3               [[buffer(12)]],
    constant Qwen4Multi4Params& p    [[buffer(13)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint m0 = tgid.y * 8u;
    if (m0 >= p.M) return;
    const uint m_cnt = min(8u, p.M - m0);
    device const uchar* B_u8;
    device const uchar* B_sc;
    device uchar* C_raw;
    uint N_sub;
    uint local_tg;
    bool out_bf16;
    if (tgid.x < p.g0) {
        B_u8 = W0; B_sc = S0; C_raw = Out0; N_sub = p.N0; local_tg = tgid.x; out_bf16 = ((p.out_bf16_mask & 1u) != 0u);
    } else if (tgid.x < p.g1) {
        B_u8 = W1; B_sc = S1; C_raw = Out1; N_sub = p.N1; local_tg = tgid.x - p.g0; out_bf16 = ((p.out_bf16_mask & 2u) != 0u);
    } else if (tgid.x < p.g2) {
        B_u8 = W2; B_sc = S2; C_raw = Out2; N_sub = p.N2; local_tg = tgid.x - p.g1; out_bf16 = ((p.out_bf16_mask & 4u) != 0u);
    } else if (tgid.x < p.g3) {
        B_u8 = W3; B_sc = S3; C_raw = Out3; N_sub = p.N3; local_tg = tgid.x - p.g2; out_bf16 = ((p.out_bf16_mask & 8u) != 0u);
    } else {
        return;
    }

    const uint num_blks32 = p.K >> 5u;
    const bool use_n32 = ((p.out_bf16_mask & 16u) != 0u);

    // Single shared 6.9 KiB threadgroup pool (3456 bfloats) shared by N32 and legacy N64 paths!
    threadgroup bfloat tg_pool[3456];

    if (use_n32) {
        const uint n_tg = local_tg * 32u;
        const uint n_sg = n_tg + simd_id * 8u;
        if (n_tg >= N_sub) return;
        const uint num_blks64 = num_blks32 >> 1u;
        const bool do_tail32 = ((num_blks32 & 1u) != 0u);

        threadgroup bfloat* tg_Wb_sg = &tg_pool[simd_id * (8u * 72u)];
        threadgroup bfloat* tg_Ab0 = &tg_pool[2304u];
        threadgroup bfloat* tg_Ab1 = &tg_pool[2304u + 8u * 72u];
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        const uint a_r = tid >> 4u;
        const uint a_c = (tid & 15u) * 4u;
        const bool a_valid = (a_r < m_cnt);
        const ulong a_row = a_valid ? grain_offset_2d(m0 + a_r, p.K, 0u) : 0ull;
        const uint w_r = lane >> 2u;
        const uint w_c16 = (lane & 3u) * 16u;
        const uint w_blk_off = (lane & 2u) >> 1u;
        const uint w_n = n_sg + w_r;
        const bool w_valid = (w_n < N_sub);
        const ulong b_row_base = w_valid ? ulong(w_n) * ulong(p.K) : 0ull;
        const ulong s_row_base = w_valid ? ulong(w_n) * ulong(p.s_stride) : 0ull;
        threadgroup bfloat4* w_dst4 = reinterpret_cast<threadgroup bfloat4*>(
            &tg_Wb_sg[w_r * 72u + w_c16]);

        for (uint b64 = 0u; b64 < num_blks64; ++b64) {
            threadgroup bfloat* tg_Ab_cur = ((b64 & 1u) == 0u) ? tg_Ab0 : tg_Ab1;
            const ulong k0 = ulong(b64) * 64ull;
            *reinterpret_cast<threadgroup bfloat4*>(&tg_Ab_cur[a_r * 72u + a_c]) = a_valid
                ? *reinterpret_cast<device const bfloat4*>(A_ptr + a_row + k0 + ulong(a_c))
                : bfloat4(bfloat(0.0f));
            if (w_valid) {
                const uint4 raw = *reinterpret_cast<device const uint4*>(B_u8 + b_row_base + k0 + ulong(w_c16));
                const float sc = qwen4_decode_ue8m0_f32(B_sc[s_row_base + ulong(b64 * 2u + w_blk_off)]);
                w_dst4[0] = bfloat4(qwen4_decode_e4m3fn_x4(raw.x) * sc);
                w_dst4[1] = bfloat4(qwen4_decode_e4m3fn_x4(raw.y) * sc);
                w_dst4[2] = bfloat4(qwen4_decode_e4m3fn_x4(raw.z) * sc);
                w_dst4[3] = bfloat4(qwen4_decode_e4m3fn_x4(raw.w) * sc);
            } else {
                w_dst4[0] = bfloat4(bfloat(0.0f)); w_dst4[1] = bfloat4(bfloat(0.0f));
                w_dst4[2] = bfloat4(bfloat(0.0f)); w_dst4[3] = bfloat4(bfloat(0.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            GRAIN_UNROLL_FULL
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_bfloat8x8 ma, mb;
                simdgroup_load(ma, &tg_Ab_cur[kk], 72u);
                simdgroup_load(mb, &tg_Wb_sg[kk], 72u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, ma, mb, acc);
            }
        }
        if (do_tail32) {
            threadgroup bfloat* tg_Ab_cur = ((num_blks64 & 1u) == 0u) ? tg_Ab0 : tg_Ab1;
            const uint blk = num_blks32 - 1u;
            const ulong k0 = ulong(blk) * 32ull;
            if (a_c < 32u) {
                *reinterpret_cast<threadgroup bfloat4*>(&tg_Ab_cur[a_r * 72u + a_c]) = a_valid
                    ? *reinterpret_cast<device const bfloat4*>(A_ptr + a_row + k0 + ulong(a_c))
                    : bfloat4(bfloat(0.0f));
            }
            if (w_blk_off == 0u) {
                if (w_valid) {
                    const uint4 raw = *reinterpret_cast<device const uint4*>(B_u8 + b_row_base + k0 + ulong(w_c16));
                    const float sc = qwen4_decode_ue8m0_f32(B_sc[s_row_base + ulong(blk)]);
                    w_dst4[0] = bfloat4(qwen4_decode_e4m3fn_x4(raw.x) * sc);
                    w_dst4[1] = bfloat4(qwen4_decode_e4m3fn_x4(raw.y) * sc);
                    w_dst4[2] = bfloat4(qwen4_decode_e4m3fn_x4(raw.z) * sc);
                    w_dst4[3] = bfloat4(qwen4_decode_e4m3fn_x4(raw.w) * sc);
                } else {
                    w_dst4[0] = bfloat4(bfloat(0.0f)); w_dst4[1] = bfloat4(bfloat(0.0f));
                    w_dst4[2] = bfloat4(bfloat(0.0f)); w_dst4[3] = bfloat4(bfloat(0.0f));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            GRAIN_UNROLL_FULL
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_bfloat8x8 ma, mb;
                simdgroup_load(ma, &tg_Ab_cur[kk], 72u);
                simdgroup_load(mb, &tg_Wb_sg[kk], 72u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, ma, mb, acc);
            }
        }

        threadgroup float* tg_C = reinterpret_cast<threadgroup float*>(&tg_pool[simd_id * 128u]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (n_sg < N_sub) {
            simdgroup_store(acc, tg_C, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = lane; idx < 64u; idx += 32u) {
                const uint r = idx >> 3u, c = idx & 7u;
                if (r < m_cnt && (n_sg + c) < N_sub) {
                    const ulong c_off = grain_offset_2d(m0 + r, N_sub, n_sg + c);
                    if (out_bf16) {
                        reinterpret_cast<device bfloat*>(C_raw)[c_off] = bfloat(tg_C[idx]);
                    } else {
                        reinterpret_cast<device float*>(C_raw)[c_off] = tg_C[idx];
                    }
                }
            }
        }
        return;
    }

    const uint n_tg = local_tg * 64u;
    const uint n_sg = n_tg + simd_id * 16u;
    if (n_tg >= N_sub) return;

    threadgroup bfloat* tg_Wb_sg = &tg_pool[simd_id * (16u * 40u)];
    threadgroup bfloat* tg_Ab0 = &tg_pool[2560u];
    threadgroup bfloat* tg_Ab1 = &tg_pool[2560u + 8u * 32u];

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint w_row_local = lane >> 1u;
    const uint w_k_chunk = (lane & 1u) * 16u;
    const uint w_n = n_sg + w_row_local;
    const bool w_valid = (w_n < N_sub);
    const ulong b_row_base = w_valid ? ulong(w_n) * ulong(p.K) : 0ull;
    const ulong s_row_base = w_valid ? ulong(w_n) * ulong(p.s_stride) : 0ull;
    threadgroup bfloat4* w_dst4 = reinterpret_cast<threadgroup bfloat4*>(
        &tg_Wb_sg[w_row_local * 40u + w_k_chunk]);

    if (m_cnt == 8u) {
        const device bfloat* a_base = A_ptr + grain_offset_2d(m0, p.K, 0u);
        for (uint blk = 0u; blk < num_blks32; ++blk) {
            const ulong k0 = ulong(blk) * 32ull;
            if (w_valid) {
                const uint4 raw = *reinterpret_cast<device const uint4*>(B_u8 + b_row_base + k0 + ulong(w_k_chunk));
                const float sc = qwen4_decode_ue8m0_f32(B_sc[s_row_base + ulong(blk)]);
                w_dst4[0] = bfloat4(qwen4_decode_e4m3fn_x4(raw.x) * sc);
                w_dst4[1] = bfloat4(qwen4_decode_e4m3fn_x4(raw.y) * sc);
                w_dst4[2] = bfloat4(qwen4_decode_e4m3fn_x4(raw.z) * sc);
                w_dst4[3] = bfloat4(qwen4_decode_e4m3fn_x4(raw.w) * sc);
            } else {
                w_dst4[0] = bfloat4(bfloat(0.0f));
                w_dst4[1] = bfloat4(bfloat(0.0f));
                w_dst4[2] = bfloat4(bfloat(0.0f));
                w_dst4[3] = bfloat4(bfloat(0.0f));
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            GRAIN_UNROLL_FULL
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_bfloat8x8 ma;
                simdgroup_bfloat8x8 mb0, mb1;
                simdgroup_load(ma, a_base + k0 + kk, p.K);
                simdgroup_load(mb0, &tg_Wb_sg[0u * 40u + kk], 40u, ulong2(0, 0), true);
                simdgroup_load(mb1, &tg_Wb_sg[8u * 40u + kk], 40u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
                simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
            }
        }
    } else {
        const uint a_r = tid >> 4u;
        const uint a_c = (tid & 15u) * 2u;
        const bool a_valid = (a_r < m_cnt);
        for (uint blk = 0u; blk < num_blks32; ++blk) {
            threadgroup bfloat* tg_Ab_cur = ((blk & 1u) == 0u) ? tg_Ab0 : tg_Ab1;
            const ulong k0 = ulong(blk) * 32ull;
            if (a_valid) {
                const ulong a_off = grain_offset_2d(m0 + a_r, p.K, uint(k0) + a_c);
                *reinterpret_cast<threadgroup bfloat2*>(&tg_Ab_cur[a_r * 32u + a_c]) =
                    *reinterpret_cast<device const bfloat2*>(A_ptr + a_off);
            } else {
                *reinterpret_cast<threadgroup bfloat2*>(&tg_Ab_cur[a_r * 32u + a_c]) = bfloat2(bfloat(0.0f));
            }
            if (w_valid) {
                const uint4 raw = *reinterpret_cast<device const uint4*>(B_u8 + b_row_base + k0 + ulong(w_k_chunk));
                const float sc = qwen4_decode_ue8m0_f32(B_sc[s_row_base + ulong(blk)]);
                w_dst4[0] = bfloat4(qwen4_decode_e4m3fn_x4(raw.x) * sc);
                w_dst4[1] = bfloat4(qwen4_decode_e4m3fn_x4(raw.y) * sc);
                w_dst4[2] = bfloat4(qwen4_decode_e4m3fn_x4(raw.z) * sc);
                w_dst4[3] = bfloat4(qwen4_decode_e4m3fn_x4(raw.w) * sc);
            } else {
                w_dst4[0] = bfloat4(bfloat(0.0f));
                w_dst4[1] = bfloat4(bfloat(0.0f));
                w_dst4[2] = bfloat4(bfloat(0.0f));
                w_dst4[3] = bfloat4(bfloat(0.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            GRAIN_UNROLL_FULL
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_bfloat8x8 ma;
                simdgroup_bfloat8x8 mb0, mb1;
                simdgroup_load(ma, &tg_Ab_cur[kk], 32u);
                simdgroup_load(mb0, &tg_Wb_sg[0u * 40u + kk], 40u, ulong2(0, 0), true);
                simdgroup_load(mb1, &tg_Wb_sg[8u * 40u + kk], 40u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
                simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (n_sg < N_sub) {
        threadgroup float* tg_C_sg = reinterpret_cast<threadgroup float*>(&tg_pool[simd_id * 256u]);
        simdgroup_store(acc0, &tg_C_sg[0], 16u);
        simdgroup_store(acc1, &tg_C_sg[8], 16u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 128u; idx += 32u) {
            const uint r = idx >> 4u;
            const uint c = idx & 15u;
            if (r < m_cnt && (n_sg + c) < N_sub) {
                const ulong c_off = grain_offset_2d(m0 + r, N_sub, n_sg + c);
                if (out_bf16) {
                    reinterpret_cast<device bfloat*>(C_raw)[c_off] = bfloat(tg_C_sg[idx]);
                } else {
                    reinterpret_cast<device float*>(C_raw)[c_off] = tg_C_sg[idx];
                }
            }
        }
    }
}

// Fused 4-way BF16 GEMV/Small-M (tiles M in chunks of 8 tokens, zero stack spill!).
// Dispatch: grid = (g3, div_ceil(M, 8), 1), tg = (128, 1, 1)
[[kernel]] void qwen4_multi4_bf16(
    device const bfloat* A_ptr       [[buffer(0)]],
    device const bfloat* W0          [[buffer(1)]],
    device const bfloat* W1          [[buffer(2)]],
    device const bfloat* W2          [[buffer(3)]],
    device const bfloat* W3          [[buffer(4)]],
    device uchar* Out0               [[buffer(5)]],
    device uchar* Out1               [[buffer(6)]],
    device uchar* Out2               [[buffer(7)]],
    device uchar* Out3               [[buffer(8)]],
    constant Qwen4Multi4Params& p    [[buffer(9)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint m0 = tgid.y * 8u;
    if (m0 >= p.M) return;
    const uint m_cnt = min(8u, p.M - m0);
    device const bfloat* B_ptr;
    device uchar* C_raw;
    uint N_sub;
    uint local_tg;
    bool out_bf16;
    if (tgid.x < p.g0) {
        B_ptr = W0; C_raw = Out0; N_sub = p.N0; local_tg = tgid.x; out_bf16 = ((p.out_bf16_mask & 1u) != 0u);
    } else if (tgid.x < p.g1) {
        B_ptr = W1; C_raw = Out1; N_sub = p.N1; local_tg = tgid.x - p.g0; out_bf16 = ((p.out_bf16_mask & 2u) != 0u);
    } else if (tgid.x < p.g2) {
        B_ptr = W2; C_raw = Out2; N_sub = p.N2; local_tg = tgid.x - p.g1; out_bf16 = ((p.out_bf16_mask & 4u) != 0u);
    } else if (tgid.x < p.g3) {
        B_ptr = W3; C_raw = Out3; N_sub = p.N3; local_tg = tgid.x - p.g2; out_bf16 = ((p.out_bf16_mask & 8u) != 0u);
    } else {
        return;
    }
    const uint n = local_tg * 4u + simd_id;
    if (n >= N_sub) return;
    const ulong b_row = ulong(n) * ulong(p.K);
    const uint nvec8 = p.K >> 3u;
    const uint stride4 = p.K >> 2u;
    const device bfloat4* b4 = reinterpret_cast<device const bfloat4*>(B_ptr + b_row);
    const device bfloat4* a4_base = reinterpret_cast<device const bfloat4*>(A_ptr + grain_offset_2d(m0, p.K, 0u));

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    for (uint v = lane; v < nvec8; v += 32u) {
        const uint idx = v * 2u;
        const float4 bw0 = float4(b4[idx]);
        const float4 bw1 = float4(b4[idx + 1u]);
        const device bfloat4* a = a4_base + idx;
        s0 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1);
        if (m_cnt > 1u) { a += stride4; s1 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
        if (m_cnt > 2u) { a += stride4; s2 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
        if (m_cnt > 3u) { a += stride4; s3 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
        if (m_cnt > 4u) { a += stride4; s4 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
        if (m_cnt > 5u) { a += stride4; s5 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
        if (m_cnt > 6u) { a += stride4; s6 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
        if (m_cnt > 7u) { a += stride4; s7 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
    }
    for (uint k = (nvec8 << 3u) + lane; k < p.K; k += 32u) {
        const float bv = float(B_ptr[b_row + k]);
        const device bfloat* a = A_ptr + grain_offset_2d(m0, p.K, k);
        s0 = fma(float(*a), bv, s0);
        if (m_cnt > 1u) { a += p.K; s1 = fma(float(*a), bv, s1); }
        if (m_cnt > 2u) { a += p.K; s2 = fma(float(*a), bv, s2); }
        if (m_cnt > 3u) { a += p.K; s3 = fma(float(*a), bv, s3); }
        if (m_cnt > 4u) { a += p.K; s4 = fma(float(*a), bv, s4); }
        if (m_cnt > 5u) { a += p.K; s5 = fma(float(*a), bv, s5); }
        if (m_cnt > 6u) { a += p.K; s6 = fma(float(*a), bv, s6); }
        if (m_cnt > 7u) { a += p.K; s7 = fma(float(*a), bv, s7); }
    }
    const float r0 = simd_sum(s0);
    const float r1 = (m_cnt > 1u) ? simd_sum(s1) : 0.0f;
    const float r2 = (m_cnt > 2u) ? simd_sum(s2) : 0.0f;
    const float r3 = (m_cnt > 3u) ? simd_sum(s3) : 0.0f;
    const float r4 = (m_cnt > 4u) ? simd_sum(s4) : 0.0f;
    const float r5 = (m_cnt > 5u) ? simd_sum(s5) : 0.0f;
    const float r6 = (m_cnt > 6u) ? simd_sum(s6) : 0.0f;
    const float r7 = (m_cnt > 7u) ? simd_sum(s7) : 0.0f;
    if (lane == 0u) {
        const float vals[8] = {r0, r1, r2, r3, r4, r5, r6, r7};
        for (uint j = 0u; j < m_cnt; ++j) {
            const ulong c_off = grain_offset_2d(m0 + j, N_sub, n);
            if (out_bf16) {
                reinterpret_cast<device bfloat*>(C_raw)[c_off] = bfloat(vals[j]);
            } else {
                reinterpret_cast<device float*>(C_raw)[c_off] = vals[j];
            }
        }
    }
}

// Fused 2-way BF16 -> FP32 projection (router [E, H] + shared_expert_gate [1, H] in ONE dispatch!).
// Dispatch: grid = (g1, div_ceil(M, 8), 1), tg = (128, 1, 1)
[[kernel]] void qwen4_multi2_bf16_f32(
    device const bfloat* A_ptr       [[buffer(0)]],
    device const bfloat* W0          [[buffer(1)]],
    device const bfloat* W1          [[buffer(2)]],
    device float* Out0               [[buffer(3)]],
    device float* Out1               [[buffer(4)]],
    constant Qwen4Multi4Params& p    [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint m0 = tgid.y * 8u;
    if (m0 >= p.M) return;
    const uint m_cnt = min(8u, p.M - m0);
    const bool is_first = (tgid.x < p.g0);
    device const bfloat* B_ptr = is_first ? W0 : W1;
    device float* C_out = is_first ? Out0 : Out1;
    const uint N_sub = is_first ? p.N0 : p.N1;
    const uint local_tg = is_first ? tgid.x : (tgid.x - p.g0);
    const uint n = local_tg * 4u + simd_id;
    if (n >= N_sub) return;
    const ulong b_row = ulong(n) * ulong(p.K);
    const uint nvec8 = p.K >> 3u;
    const uint stride4 = p.K >> 2u;
    const device bfloat4* b4 = reinterpret_cast<device const bfloat4*>(B_ptr + b_row);
    const device bfloat4* a4_base = reinterpret_cast<device const bfloat4*>(A_ptr + grain_offset_2d(m0, p.K, 0u));

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    for (uint v = lane; v < nvec8; v += 32u) {
        const uint idx = v * 2u;
        const float4 bw0 = float4(b4[idx]);
        const float4 bw1 = float4(b4[idx + 1u]);
        const device bfloat4* a = a4_base + idx;
        s0 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1);
        if (m_cnt > 1u) { a += stride4; s1 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
        if (m_cnt > 2u) { a += stride4; s2 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
        if (m_cnt > 3u) { a += stride4; s3 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
        if (m_cnt > 4u) { a += stride4; s4 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
        if (m_cnt > 5u) { a += stride4; s5 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
        if (m_cnt > 6u) { a += stride4; s6 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
        if (m_cnt > 7u) { a += stride4; s7 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
    }
    const float r0 = simd_sum(s0);
    const float r1 = (m_cnt > 1u) ? simd_sum(s1) : 0.0f;
    const float r2 = (m_cnt > 2u) ? simd_sum(s2) : 0.0f;
    const float r3 = (m_cnt > 3u) ? simd_sum(s3) : 0.0f;
    const float r4 = (m_cnt > 4u) ? simd_sum(s4) : 0.0f;
    const float r5 = (m_cnt > 5u) ? simd_sum(s5) : 0.0f;
    const float r6 = (m_cnt > 6u) ? simd_sum(s6) : 0.0f;
    const float r7 = (m_cnt > 7u) ? simd_sum(s7) : 0.0f;
    if (lane == 0u) {
        const float vals[8] = {r0, r1, r2, r3, r4, r5, r6, r7};
        for (uint j = 0u; j < m_cnt; ++j) {
            C_out[grain_offset_2d(m0 + j, N_sub, n)] = vals[j];
        }
    }
}

// Fused Shared Expert gate + up + SwiGLU -> BF16 [M, I_sh] (MXFP8 W8A16 variant).
// Reads normed ONCE for both gate and up; eliminates sh_gate/sh_up buffers and swiglu dispatch!
// Dispatch: grid = (div_ceil(I_sh, 4), div_ceil(M, 8), 1), tg = (128, 1, 1)
[[kernel]] void qwen4_shared_w13_swiglu_mxfp8_bf16(
    device const bfloat* A_ptr       [[buffer(0)]],
    device const uchar* Wg_u8        [[buffer(1)]],
    device const uchar* Sg_u8        [[buffer(2)]],
    device const uchar* Wu_u8        [[buffer(3)]],
    device const uchar* Su_u8        [[buffer(4)]],
    device bfloat* C_act_bf16        [[buffer(5)]],
    constant Qwen4GemmParams& p      [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint n = tgid.x * 4u + simd_id;
    const uint m0 = tgid.y * 8u;
    if (n >= p.N || m0 >= p.M) return;
    const uint m_cnt = min(8u, p.M - m0);
    const ulong b_row = grain_offset_2d(n, p.B_stride, 0u);
    const uint s_stride = (p._pad0 > 0u) ? p._pad0 : ((p.K + 31u) >> 5u);
    const ulong s_row = grain_offset_2d(n, s_stride, 0u);
    const uint num_blks32 = p.K >> 5u;
    const uint stride4 = p.A_stride >> 2u;
    const device bfloat4* a4_base = reinterpret_cast<device const bfloat4*>(A_ptr + grain_offset_2d(m0, p.A_stride, 0u));

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f, u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;

    for (uint blk = lane; blk < num_blks32; blk += 32u) {
        const device uint4* bg16 = reinterpret_cast<device const uint4*>(Wg_u8 + b_row + ulong(blk) * 32ull);
        const device uint4* bu16 = reinterpret_cast<device const uint4*>(Wu_u8 + b_row + ulong(blk) * 32ull);
        const uint4 rg0 = bg16[0], rg1 = bg16[1];
        const uint4 ru0 = bu16[0], ru1 = bu16[1];
        const float sc_g = qwen4_decode_ue8m0_f32(Sg_u8[s_row + ulong(blk)]);
        const float sc_u = qwen4_decode_ue8m0_f32(Su_u8[s_row + ulong(blk)]);
        const uint wg_w[8] = {rg0.x, rg0.y, rg0.z, rg0.w, rg1.x, rg1.y, rg1.z, rg1.w};
        const uint wu_w[8] = {ru0.x, ru0.y, ru0.z, ru0.w, ru1.x, ru1.y, ru1.z, ru1.w};
        const ulong idx0 = ulong(blk) * 8ull;
        float bg0 = 0.0f, bg1 = 0.0f, bg2 = 0.0f, bg3 = 0.0f, bg4 = 0.0f, bg5 = 0.0f, bg6 = 0.0f, bg7 = 0.0f;
        float bu0 = 0.0f, bu1 = 0.0f, bu2 = 0.0f, bu3 = 0.0f, bu4 = 0.0f, bu5 = 0.0f, bu6 = 0.0f, bu7 = 0.0f;
        GRAIN_UNROLL_FULL
        for (uint q = 0u; q < 8u; ++q) {
            const float4 wg = qwen4_decode_e4m3fn_x4(wg_w[q]);
            const float4 wu = qwen4_decode_e4m3fn_x4(wu_w[q]);
            const device bfloat4* a = a4_base + idx0 + q;
            float4 av = float4(*a); bg0 += dot(av, wg); bu0 += dot(av, wu);
            if (m_cnt > 1u) { a += stride4; av = float4(*a); bg1 += dot(av, wg); bu1 += dot(av, wu); }
            if (m_cnt > 2u) { a += stride4; av = float4(*a); bg2 += dot(av, wg); bu2 += dot(av, wu); }
            if (m_cnt > 3u) { a += stride4; av = float4(*a); bg3 += dot(av, wg); bu3 += dot(av, wu); }
            if (m_cnt > 4u) { a += stride4; av = float4(*a); bg4 += dot(av, wg); bu4 += dot(av, wu); }
            if (m_cnt > 5u) { a += stride4; av = float4(*a); bg5 += dot(av, wg); bu5 += dot(av, wu); }
            if (m_cnt > 6u) { a += stride4; av = float4(*a); bg6 += dot(av, wg); bu6 += dot(av, wu); }
            if (m_cnt > 7u) { a += stride4; av = float4(*a); bg7 += dot(av, wg); bu7 += dot(av, wu); }
        }
        g0 = fma(sc_g, bg0, g0); u0 = fma(sc_u, bu0, u0);
        if (m_cnt > 1u) { g1 = fma(sc_g, bg1, g1); u1 = fma(sc_u, bu1, u1); }
        if (m_cnt > 2u) { g2 = fma(sc_g, bg2, g2); u2 = fma(sc_u, bu2, u2); }
        if (m_cnt > 3u) { g3 = fma(sc_g, bg3, g3); u3 = fma(sc_u, bu3, u3); }
        if (m_cnt > 4u) { g4 = fma(sc_g, bg4, g4); u4 = fma(sc_u, bu4, u4); }
        if (m_cnt > 5u) { g5 = fma(sc_g, bg5, g5); u5 = fma(sc_u, bu5, u5); }
        if (m_cnt > 6u) { g6 = fma(sc_g, bg6, g6); u6 = fma(sc_u, bu6, u6); }
        if (m_cnt > 7u) { g7 = fma(sc_g, bg7, g7); u7 = fma(sc_u, bu7, u7); }
    }
    const float gv[8] = {
        simd_sum(g0),
        (m_cnt > 1u) ? simd_sum(g1) : 0.0f,
        (m_cnt > 2u) ? simd_sum(g2) : 0.0f,
        (m_cnt > 3u) ? simd_sum(g3) : 0.0f,
        (m_cnt > 4u) ? simd_sum(g4) : 0.0f,
        (m_cnt > 5u) ? simd_sum(g5) : 0.0f,
        (m_cnt > 6u) ? simd_sum(g6) : 0.0f,
        (m_cnt > 7u) ? simd_sum(g7) : 0.0f,
    };
    const float uv[8] = {
        simd_sum(u0),
        (m_cnt > 1u) ? simd_sum(u1) : 0.0f,
        (m_cnt > 2u) ? simd_sum(u2) : 0.0f,
        (m_cnt > 3u) ? simd_sum(u3) : 0.0f,
        (m_cnt > 4u) ? simd_sum(u4) : 0.0f,
        (m_cnt > 5u) ? simd_sum(u5) : 0.0f,
        (m_cnt > 6u) ? simd_sum(u6) : 0.0f,
        (m_cnt > 7u) ? simd_sum(u7) : 0.0f,
    };
    if (lane == 0u) {
        for (uint j = 0u; j < m_cnt; ++j) {
            const float gf = float(bfloat(gv[j]));
            const float uf = float(bfloat(uv[j]));
            C_act_bf16[grain_offset_2d(m0 + j, p.C_stride, n)] = bfloat((gf * qwen4_safe_sigmoid_f32(gf)) * uf);
        }
    }
}

// Fused Shared Expert gate + up + SwiGLU -> BF16 [M, I_sh] (BF16 variant).
// Dispatch: grid = (div_ceil(I_sh, 4), div_ceil(M, 8), 1), tg = (128, 1, 1)
[[kernel]] void qwen4_shared_w13_swiglu_bf16(
    device const bfloat* A_ptr       [[buffer(0)]],
    device const bfloat* Wg_bf16     [[buffer(1)]],
    device const bfloat* Wu_bf16     [[buffer(2)]],
    device bfloat* C_act_bf16        [[buffer(3)]],
    constant Qwen4GemmParams& p      [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint n = tgid.x * 4u + simd_id;
    const uint m0 = tgid.y * 8u;
    if (n >= p.N || m0 >= p.M) return;
    const uint m_cnt = min(8u, p.M - m0);
    const ulong b_row = grain_offset_2d(n, p.B_stride, 0u);
    const uint nvec8 = p.K >> 3u;
    const uint stride4 = p.A_stride >> 2u;
    const device bfloat4* bg4 = reinterpret_cast<device const bfloat4*>(Wg_bf16 + b_row);
    const device bfloat4* bu4 = reinterpret_cast<device const bfloat4*>(Wu_bf16 + b_row);
    const device bfloat4* a4_base = reinterpret_cast<device const bfloat4*>(A_ptr + grain_offset_2d(m0, p.A_stride, 0u));

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f, u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;

    for (uint v = lane; v < nvec8; v += 32u) {
        const uint idx = v * 2u;
        const float4 gw0 = float4(bg4[idx]), gw1 = float4(bg4[idx + 1u]);
        const float4 uw0 = float4(bu4[idx]), uw1 = float4(bu4[idx + 1u]);
        const device bfloat4* a = a4_base + idx;
        float4 a0 = float4(a[0]), a1 = float4(a[1]);
        g0 += dot(a0, gw0) + dot(a1, gw1); u0 += dot(a0, uw0) + dot(a1, uw1);
        if (m_cnt > 1u) { a += stride4; a0 = float4(a[0]); a1 = float4(a[1]); g1 += dot(a0, gw0) + dot(a1, gw1); u1 += dot(a0, uw0) + dot(a1, uw1); }
        if (m_cnt > 2u) { a += stride4; a0 = float4(a[0]); a1 = float4(a[1]); g2 += dot(a0, gw0) + dot(a1, gw1); u2 += dot(a0, uw0) + dot(a1, uw1); }
        if (m_cnt > 3u) { a += stride4; a0 = float4(a[0]); a1 = float4(a[1]); g3 += dot(a0, gw0) + dot(a1, gw1); u3 += dot(a0, uw0) + dot(a1, uw1); }
        if (m_cnt > 4u) { a += stride4; a0 = float4(a[0]); a1 = float4(a[1]); g4 += dot(a0, gw0) + dot(a1, gw1); u4 += dot(a0, uw0) + dot(a1, uw1); }
        if (m_cnt > 5u) { a += stride4; a0 = float4(a[0]); a1 = float4(a[1]); g5 += dot(a0, gw0) + dot(a1, gw1); u5 += dot(a0, uw0) + dot(a1, uw1); }
        if (m_cnt > 6u) { a += stride4; a0 = float4(a[0]); a1 = float4(a[1]); g6 += dot(a0, gw0) + dot(a1, gw1); u6 += dot(a0, uw0) + dot(a1, uw1); }
        if (m_cnt > 7u) { a += stride4; a0 = float4(a[0]); a1 = float4(a[1]); g7 += dot(a0, gw0) + dot(a1, gw1); u7 += dot(a0, uw0) + dot(a1, uw1); }
    }
    const float gv[8] = {
        simd_sum(g0),
        (m_cnt > 1u) ? simd_sum(g1) : 0.0f,
        (m_cnt > 2u) ? simd_sum(g2) : 0.0f,
        (m_cnt > 3u) ? simd_sum(g3) : 0.0f,
        (m_cnt > 4u) ? simd_sum(g4) : 0.0f,
        (m_cnt > 5u) ? simd_sum(g5) : 0.0f,
        (m_cnt > 6u) ? simd_sum(g6) : 0.0f,
        (m_cnt > 7u) ? simd_sum(g7) : 0.0f,
    };
    const float uv[8] = {
        simd_sum(u0),
        (m_cnt > 1u) ? simd_sum(u1) : 0.0f,
        (m_cnt > 2u) ? simd_sum(u2) : 0.0f,
        (m_cnt > 3u) ? simd_sum(u3) : 0.0f,
        (m_cnt > 4u) ? simd_sum(u4) : 0.0f,
        (m_cnt > 5u) ? simd_sum(u5) : 0.0f,
        (m_cnt > 6u) ? simd_sum(u6) : 0.0f,
        (m_cnt > 7u) ? simd_sum(u7) : 0.0f,
    };
    if (lane == 0u) {
        for (uint j = 0u; j < m_cnt; ++j) {
            const float gf = float(bfloat(gv[j]));
            const float uf = float(bfloat(uv[j]));
            C_act_bf16[grain_offset_2d(m0 + j, p.C_stride, n)] = bfloat((gf * qwen4_safe_sigmoid_f32(gf)) * uf);
        }
    }
}

// M3.5 Fused MoE Wave 1 (MXFP8 shared): router [E, H] BF16->FP32 + shared_expert_gate [1, H] BF16->FP32
// + shared (gate + up + SwiGLU) [I_sh, H] MXFP8->BF16 in ONE single dispatch (5 dispatches -> 1)!
// Uses Qwen4Multi4Params: N0=E, N1=1, N2=I_sh; g0=div_ceil(E,4), g1=g0+1, g2=g1+div_ceil(I_sh,4).
// Dispatch: grid = (g2, div_ceil(M, 8), 1), tg = (128, 1, 1)
[[kernel]] void qwen4_moe_wave1_mxfp8(
    device const bfloat* A_ptr       [[buffer(0)]],
    device const bfloat* W_router    [[buffer(1)]],
    device const bfloat* W_sh_eg     [[buffer(2)]],
    device const uchar* Wg_u8        [[buffer(3)]],
    device const uchar* Sg_u8        [[buffer(4)]],
    device const uchar* Wu_u8        [[buffer(5)]],
    device const uchar* Su_u8        [[buffer(6)]],
    device float* router_out         [[buffer(7)]],
    device float* sh_eg_out          [[buffer(8)]],
    device bfloat* sh_act_out        [[buffer(9)]],
    constant Qwen4Multi4Params& p    [[buffer(10)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint m0 = tgid.y * 8u;
    if (m0 >= p.M) return;
    const uint m_cnt = min(8u, p.M - m0);
    const uint stride4 = p.K >> 2u;
    const device bfloat4* a4_base = reinterpret_cast<device const bfloat4*>(A_ptr + grain_offset_2d(m0, p.K, 0u));

    if (tgid.x < p.g1) {
        const bool is_router = (tgid.x < p.g0);
        device const bfloat* B_ptr = is_router ? W_router : W_sh_eg;
        device float* C_out = is_router ? router_out : sh_eg_out;
        const uint N_sub = is_router ? p.N0 : p.N1;
        const uint local_tg = is_router ? tgid.x : (tgid.x - p.g0);
        const uint n = local_tg * 4u + simd_id;
        if (n >= N_sub) return;
        const ulong b_row = ulong(n) * ulong(p.K);
        const uint nvec8 = p.K >> 3u;
        const device bfloat4* b4 = reinterpret_cast<device const bfloat4*>(B_ptr + b_row);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        for (uint v = lane; v < nvec8; v += 32u) {
            const uint idx = v * 2u;
            const float4 bw0 = float4(b4[idx]), bw1 = float4(b4[idx + 1u]);
            const device bfloat4* a = a4_base + idx;
            s0 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1);
            if (m_cnt > 1u) { a += stride4; s1 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
            if (m_cnt > 2u) { a += stride4; s2 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
            if (m_cnt > 3u) { a += stride4; s3 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
            if (m_cnt > 4u) { a += stride4; s4 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
            if (m_cnt > 5u) { a += stride4; s5 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
            if (m_cnt > 6u) { a += stride4; s6 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
            if (m_cnt > 7u) { a += stride4; s7 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
        }
        const float r0 = simd_sum(s0);
        const float r1 = (m_cnt > 1u) ? simd_sum(s1) : 0.0f;
        const float r2 = (m_cnt > 2u) ? simd_sum(s2) : 0.0f;
        const float r3 = (m_cnt > 3u) ? simd_sum(s3) : 0.0f;
        const float r4 = (m_cnt > 4u) ? simd_sum(s4) : 0.0f;
        const float r5 = (m_cnt > 5u) ? simd_sum(s5) : 0.0f;
        const float r6 = (m_cnt > 6u) ? simd_sum(s6) : 0.0f;
        const float r7 = (m_cnt > 7u) ? simd_sum(s7) : 0.0f;
        if (lane == 0u) {
            const float vals[8] = {r0, r1, r2, r3, r4, r5, r6, r7};
            for (uint j = 0u; j < m_cnt; ++j) {
                C_out[grain_offset_2d(m0 + j, N_sub, n)] = vals[j];
            }
        }
        return;
    }

    if (tgid.x >= p.g2) return;
    const uint n = (tgid.x - p.g1) * 4u + simd_id;
    if (n >= p.N2) return;
    const ulong b_row = ulong(n) * ulong(p.K);
    const ulong s_row = ulong(n) * ulong(p.s_stride);
    const uint num_blks32 = p.K >> 5u;

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f, u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;
    for (uint blk = lane; blk < num_blks32; blk += 32u) {
        const device uint4* bg16 = reinterpret_cast<device const uint4*>(Wg_u8 + b_row + ulong(blk) * 32ull);
        const device uint4* bu16 = reinterpret_cast<device const uint4*>(Wu_u8 + b_row + ulong(blk) * 32ull);
        const uint4 rg0 = bg16[0], rg1 = bg16[1];
        const uint4 ru0 = bu16[0], ru1 = bu16[1];
        const float sc_g = qwen4_decode_ue8m0_f32(Sg_u8[s_row + ulong(blk)]);
        const float sc_u = qwen4_decode_ue8m0_f32(Su_u8[s_row + ulong(blk)]);
        const uint wg_w[8] = {rg0.x, rg0.y, rg0.z, rg0.w, rg1.x, rg1.y, rg1.z, rg1.w};
        const uint wu_w[8] = {ru0.x, ru0.y, ru0.z, ru0.w, ru1.x, ru1.y, ru1.z, ru1.w};
        const ulong idx0 = ulong(blk) * 8ull;
        float bg0 = 0.0f, bg1 = 0.0f, bg2 = 0.0f, bg3 = 0.0f, bg4 = 0.0f, bg5 = 0.0f, bg6 = 0.0f, bg7 = 0.0f;
        float bu0 = 0.0f, bu1 = 0.0f, bu2 = 0.0f, bu3 = 0.0f, bu4 = 0.0f, bu5 = 0.0f, bu6 = 0.0f, bu7 = 0.0f;
        GRAIN_UNROLL_FULL
        for (uint q = 0u; q < 8u; ++q) {
            const float4 wg = qwen4_decode_e4m3fn_x4(wg_w[q]);
            const float4 wu = qwen4_decode_e4m3fn_x4(wu_w[q]);
            const device bfloat4* a = a4_base + idx0 + q;
            float4 av = float4(*a); bg0 += dot(av, wg); bu0 += dot(av, wu);
            if (m_cnt > 1u) { a += stride4; av = float4(*a); bg1 += dot(av, wg); bu1 += dot(av, wu); }
            if (m_cnt > 2u) { a += stride4; av = float4(*a); bg2 += dot(av, wg); bu2 += dot(av, wu); }
            if (m_cnt > 3u) { a += stride4; av = float4(*a); bg3 += dot(av, wg); bu3 += dot(av, wu); }
            if (m_cnt > 4u) { a += stride4; av = float4(*a); bg4 += dot(av, wg); bu4 += dot(av, wu); }
            if (m_cnt > 5u) { a += stride4; av = float4(*a); bg5 += dot(av, wg); bu5 += dot(av, wu); }
            if (m_cnt > 6u) { a += stride4; av = float4(*a); bg6 += dot(av, wg); bu6 += dot(av, wu); }
            if (m_cnt > 7u) { a += stride4; av = float4(*a); bg7 += dot(av, wg); bu7 += dot(av, wu); }
        }
        g0 = fma(sc_g, bg0, g0); u0 = fma(sc_u, bu0, u0);
        if (m_cnt > 1u) { g1 = fma(sc_g, bg1, g1); u1 = fma(sc_u, bu1, u1); }
        if (m_cnt > 2u) { g2 = fma(sc_g, bg2, g2); u2 = fma(sc_u, bu2, u2); }
        if (m_cnt > 3u) { g3 = fma(sc_g, bg3, g3); u3 = fma(sc_u, bu3, u3); }
        if (m_cnt > 4u) { g4 = fma(sc_g, bg4, g4); u4 = fma(sc_u, bu4, u4); }
        if (m_cnt > 5u) { g5 = fma(sc_g, bg5, g5); u5 = fma(sc_u, bu5, u5); }
        if (m_cnt > 6u) { g6 = fma(sc_g, bg6, g6); u6 = fma(sc_u, bu6, u6); }
        if (m_cnt > 7u) { g7 = fma(sc_g, bg7, g7); u7 = fma(sc_u, bu7, u7); }
    }
    const float gv[8] = {
        simd_sum(g0),
        (m_cnt > 1u) ? simd_sum(g1) : 0.0f,
        (m_cnt > 2u) ? simd_sum(g2) : 0.0f,
        (m_cnt > 3u) ? simd_sum(g3) : 0.0f,
        (m_cnt > 4u) ? simd_sum(g4) : 0.0f,
        (m_cnt > 5u) ? simd_sum(g5) : 0.0f,
        (m_cnt > 6u) ? simd_sum(g6) : 0.0f,
        (m_cnt > 7u) ? simd_sum(g7) : 0.0f,
    };
    const float uv[8] = {
        simd_sum(u0),
        (m_cnt > 1u) ? simd_sum(u1) : 0.0f,
        (m_cnt > 2u) ? simd_sum(u2) : 0.0f,
        (m_cnt > 3u) ? simd_sum(u3) : 0.0f,
        (m_cnt > 4u) ? simd_sum(u4) : 0.0f,
        (m_cnt > 5u) ? simd_sum(u5) : 0.0f,
        (m_cnt > 6u) ? simd_sum(u6) : 0.0f,
        (m_cnt > 7u) ? simd_sum(u7) : 0.0f,
    };
    if (lane == 0u) {
        for (uint j = 0u; j < m_cnt; ++j) {
            const float gf = float(bfloat(gv[j]));
            const float uf = float(bfloat(uv[j]));
            sh_act_out[grain_offset_2d(m0 + j, p.N2, n)] = bfloat((gf * qwen4_safe_sigmoid_f32(gf)) * uf);
        }
    }
}

// M3.5 Fused MoE Wave 1 (BF16 shared): router + shared_expert_gate + shared (gate + up + SwiGLU) in 1 dispatch!
// Dispatch: grid = (g2, div_ceil(M, 8), 1), tg = (128, 1, 1)
[[kernel]] void qwen4_moe_wave1_bf16(
    device const bfloat* A_ptr       [[buffer(0)]],
    device const bfloat* W_router    [[buffer(1)]],
    device const bfloat* W_sh_eg     [[buffer(2)]],
    device const bfloat* Wg_bf16     [[buffer(3)]],
    device const bfloat* Wu_bf16     [[buffer(4)]],
    device float* router_out         [[buffer(5)]],
    device float* sh_eg_out          [[buffer(6)]],
    device bfloat* sh_act_out        [[buffer(7)]],
    constant Qwen4Multi4Params& p    [[buffer(8)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint m0 = tgid.y * 8u;
    if (m0 >= p.M) return;
    const uint m_cnt = min(8u, p.M - m0);
    const uint nvec8 = p.K >> 3u;
    const uint stride4 = p.K >> 2u;
    const device bfloat4* a4_base = reinterpret_cast<device const bfloat4*>(A_ptr + grain_offset_2d(m0, p.K, 0u));

    if (tgid.x < p.g1) {
        const bool is_router = (tgid.x < p.g0);
        device const bfloat* B_ptr = is_router ? W_router : W_sh_eg;
        device float* C_out = is_router ? router_out : sh_eg_out;
        const uint N_sub = is_router ? p.N0 : p.N1;
        const uint local_tg = is_router ? tgid.x : (tgid.x - p.g0);
        const uint n = local_tg * 4u + simd_id;
        if (n >= N_sub) return;
        const ulong b_row = ulong(n) * ulong(p.K);
        const device bfloat4* b4 = reinterpret_cast<device const bfloat4*>(B_ptr + b_row);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        for (uint v = lane; v < nvec8; v += 32u) {
            const uint idx = v * 2u;
            const float4 bw0 = float4(b4[idx]), bw1 = float4(b4[idx + 1u]);
            const device bfloat4* a = a4_base + idx;
            s0 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1);
            if (m_cnt > 1u) { a += stride4; s1 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
            if (m_cnt > 2u) { a += stride4; s2 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
            if (m_cnt > 3u) { a += stride4; s3 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
            if (m_cnt > 4u) { a += stride4; s4 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
            if (m_cnt > 5u) { a += stride4; s5 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
            if (m_cnt > 6u) { a += stride4; s6 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
            if (m_cnt > 7u) { a += stride4; s7 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
        }
        const float r0 = simd_sum(s0);
        const float r1 = (m_cnt > 1u) ? simd_sum(s1) : 0.0f;
        const float r2 = (m_cnt > 2u) ? simd_sum(s2) : 0.0f;
        const float r3 = (m_cnt > 3u) ? simd_sum(s3) : 0.0f;
        const float r4 = (m_cnt > 4u) ? simd_sum(s4) : 0.0f;
        const float r5 = (m_cnt > 5u) ? simd_sum(s5) : 0.0f;
        const float r6 = (m_cnt > 6u) ? simd_sum(s6) : 0.0f;
        const float r7 = (m_cnt > 7u) ? simd_sum(s7) : 0.0f;
        if (lane == 0u) {
            const float vals[8] = {r0, r1, r2, r3, r4, r5, r6, r7};
            for (uint j = 0u; j < m_cnt; ++j) {
                C_out[grain_offset_2d(m0 + j, N_sub, n)] = vals[j];
            }
        }
        return;
    }

    if (tgid.x >= p.g2) return;
    const uint n = (tgid.x - p.g1) * 4u + simd_id;
    if (n >= p.N2) return;
    const ulong b_row = ulong(n) * ulong(p.K);
    const device bfloat4* bg4 = reinterpret_cast<device const bfloat4*>(Wg_bf16 + b_row);
    const device bfloat4* bu4 = reinterpret_cast<device const bfloat4*>(Wu_bf16 + b_row);
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f, u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;
    for (uint v = lane; v < nvec8; v += 32u) {
        const uint idx = v * 2u;
        const float4 gw0 = float4(bg4[idx]), gw1 = float4(bg4[idx + 1u]);
        const float4 uw0 = float4(bu4[idx]), uw1 = float4(bu4[idx + 1u]);
        const device bfloat4* a = a4_base + idx;
        float4 a0 = float4(a[0]), a1 = float4(a[1]);
        g0 += dot(a0, gw0) + dot(a1, gw1); u0 += dot(a0, uw0) + dot(a1, uw1);
        if (m_cnt > 1u) { a += stride4; a0 = float4(a[0]); a1 = float4(a[1]); g1 += dot(a0, gw0) + dot(a1, gw1); u1 += dot(a0, uw0) + dot(a1, uw1); }
        if (m_cnt > 2u) { a += stride4; a0 = float4(a[0]); a1 = float4(a[1]); g2 += dot(a0, gw0) + dot(a1, gw1); u2 += dot(a0, uw0) + dot(a1, uw1); }
        if (m_cnt > 3u) { a += stride4; a0 = float4(a[0]); a1 = float4(a[1]); g3 += dot(a0, gw0) + dot(a1, gw1); u3 += dot(a0, uw0) + dot(a1, uw1); }
        if (m_cnt > 4u) { a += stride4; a0 = float4(a[0]); a1 = float4(a[1]); g4 += dot(a0, gw0) + dot(a1, gw1); u4 += dot(a0, uw0) + dot(a1, uw1); }
        if (m_cnt > 5u) { a += stride4; a0 = float4(a[0]); a1 = float4(a[1]); g5 += dot(a0, gw0) + dot(a1, gw1); u5 += dot(a0, uw0) + dot(a1, uw1); }
        if (m_cnt > 6u) { a += stride4; a0 = float4(a[0]); a1 = float4(a[1]); g6 += dot(a0, gw0) + dot(a1, gw1); u6 += dot(a0, uw0) + dot(a1, uw1); }
        if (m_cnt > 7u) { a += stride4; a0 = float4(a[0]); a1 = float4(a[1]); g7 += dot(a0, gw0) + dot(a1, gw1); u7 += dot(a0, uw0) + dot(a1, uw1); }
    }
    const float gv[8] = {
        simd_sum(g0),
        (m_cnt > 1u) ? simd_sum(g1) : 0.0f,
        (m_cnt > 2u) ? simd_sum(g2) : 0.0f,
        (m_cnt > 3u) ? simd_sum(g3) : 0.0f,
        (m_cnt > 4u) ? simd_sum(g4) : 0.0f,
        (m_cnt > 5u) ? simd_sum(g5) : 0.0f,
        (m_cnt > 6u) ? simd_sum(g6) : 0.0f,
        (m_cnt > 7u) ? simd_sum(g7) : 0.0f,
    };
    const float uv[8] = {
        simd_sum(u0),
        (m_cnt > 1u) ? simd_sum(u1) : 0.0f,
        (m_cnt > 2u) ? simd_sum(u2) : 0.0f,
        (m_cnt > 3u) ? simd_sum(u3) : 0.0f,
        (m_cnt > 4u) ? simd_sum(u4) : 0.0f,
        (m_cnt > 5u) ? simd_sum(u5) : 0.0f,
        (m_cnt > 6u) ? simd_sum(u6) : 0.0f,
        (m_cnt > 7u) ? simd_sum(u7) : 0.0f,
    };
    if (lane == 0u) {
        for (uint j = 0u; j < m_cnt; ++j) {
            const float gf = float(bfloat(gv[j]));
            const float uf = float(bfloat(uv[j]));
            sh_act_out[grain_offset_2d(m0 + j, p.N2, n)] = bfloat((gf * qwen4_safe_sigmoid_f32(gf)) * uf);
        }
    }
}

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
// Padding tokens (`positions[m] < 0`) emit Q=K=V=0, alpha=1.0f, beta=0.0f so GDN S_t is preserved bit-identically!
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
    device const int* positions      [[buffer(8)]],
    constant Qwen4GdnPrepParams& p   [[buffer(9)]],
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
    const ulong qk_row_out = grain_offset_2d(m, p.num_heads * dk, h * dk);
    const ulong v_row_out = grain_offset_2d(m, p.num_heads * dv, h * dv);
    if (positions[m] < 0) {
        for (uint d = lane; d < dk; d += 32u) {
            Q_out[qk_row_out + d] = bfloat(0.0f);
            K_out[qk_row_out + d] = bfloat(0.0f);
        }
        for (uint d = lane; d < dv; d += 32u) {
            V_out[v_row_out + d] = bfloat(0.0f);
        }
        if (lane == 0u) {
            const ulong g_idx = grain_offset_2d(m, p.num_heads, h);
            alpha_out[g_idx] = 1.0f;
            beta_out[g_idx] = 0.0f;
        }
        return;
    }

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

    for (uint d = lane; d < dk; d += 32u) {
        Q_out[qk_row_out + d] = bfloat(float(qkv[row_in + q_off_in + d]) * q_inv);
        K_out[qk_row_out + d] = bfloat(float(qkv[row_in + k_off_in + d]) * k_inv);
    }
    for (uint d = lane; d < dv; d += 32u) {
        V_out[v_row_out + d] = qkv[row_in + v_off_in + d];
    }
    if (lane == 0u) {
        const ulong g_idx = grain_offset_2d(m, p.num_heads, h);
        const float a = a_raw[g_idx] + p.decay_bias;
        const float b = b_raw[g_idx];
        alpha_out[g_idx] = qwen4_safe_sigmoid_f32(a);
        beta_out[g_idx] = qwen4_safe_sigmoid_f32(b);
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
    const float sz = zv * qwen4_safe_sigmoid_f32(zv);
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
    const float act = (g * qwen4_safe_sigmoid_f32(g)) * u;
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
    const float g = qwen4_safe_sigmoid_f32(sh_gate_raw[m]);
    const ulong off = grain_offset_2d(m, p.I, h);
    dst[off] = bfloat(float(dst[off]) + g * float(sh[off]));
}

// GPU-indexed BF16 MoE GEMM over contiguous [E, N, K] BF16 expert slabs (exact BF16 arm).
// Deduplicates shared experts across M <= 8 tokens so each active expert row is read ONCE from UMA DRAM!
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
    const ulong b_base = expert_row * ulong(p.B_stride);
    const uint nvec8 = p.K >> 3u;
    const device bfloat4* b4 = reinterpret_cast<device const bfloat4*>(W_bf16 + b_base);

    if (p.M > 1u && p.M <= 8u && total_rows <= 64u) {
        // Bulletproof deduplication across tokens: every matching row agrees on (first_occ, total_occ).
        uint total_occ = 0u;
        uint first_occ = total_rows;
        for (uint idx = 0u; idx < total_rows; ++idx) {
            if (expert_ids[idx] == e_i && a_row_map[idx] >= 0) {
                if (first_occ == total_rows) first_occ = idx;
                ++total_occ;
            }
        }
        if (total_occ > 1u && total_occ <= 8u) {
            if (r != first_occ) {
                return;
            }
            uint match_r[8];
            uint match_a[8];
            uint cnt = 0u;
            for (uint idx = first_occ; idx < total_rows && cnt < 8u; ++idx) {
                if (expert_ids[idx] == e_i && a_row_map[idx] >= 0) {
                    match_r[cnt] = idx;
                    match_a[cnt] = uint(a_row_map[idx]);
                    ++cnt;
                }
            }
            float4 acc[8];
            GRAIN_UNROLL_FULL
            for (uint c = 0u; c < 8u; ++c) acc[c] = float4(0.0f);
            for (uint v = lane; v < nvec8; v += 32u) {
                const uint idx = v * 2u;
                const float4 bw0 = float4(b4[idx]);
                const float4 bw1 = float4(b4[idx + 1u]);
                for (uint c = 0u; c < cnt; ++c) {
                    const device bfloat4* a4 = reinterpret_cast<device const bfloat4*>(
                        A + grain_offset_2d(match_a[c], p.A_stride, 0u));
                    acc[c] = fma(float4(a4[idx]),      bw0, acc[c]);
                    acc[c] = fma(float4(a4[idx + 1u]), bw1, acc[c]);
                }
            }
            float sums[8];
            GRAIN_UNROLL_FULL
            for (uint c = 0u; c < 8u; ++c) sums[c] = (acc[c].x + acc[c].y) + (acc[c].z + acc[c].w);
            for (uint k = (nvec8 << 3u) + lane; k < p.K; k += 32u) {
                const float bv = float(W_bf16[b_base + k]);
                for (uint c = 0u; c < cnt; ++c) {
                    sums[c] = fma(float(A[grain_offset_2d(match_a[c], p.A_stride, k)]), bv, sums[c]);
                }
            }
            for (uint c = 0u; c < cnt; ++c) {
                const float total = simd_sum(sums[c]);
                if (lane == 0u) {
                    C_out[grain_offset_2d(match_r[c], p.C_stride, n)] = total;
                }
            }
            return;
        }
    }

    const ulong a_base = grain_offset_2d(uint(a_row_i), p.A_stride, 0u);
    const device bfloat4* a4 = reinterpret_cast<device const bfloat4*>(A + a_base);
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

// GPU-indexed lossless NVFP4 (block-16 E2M1 + E4M3 + per-expert FP32 weight_scale_2) 3D MoE GEMM.
// Never converts NVFP4 to integer affine: uses zero-LUT `grain_unpack_4o6_4` directly!
// Deduplicates shared experts across M <= 8 tokens so each active expert row is unpacked ONCE!
// Dispatch: grid = (div_ceil(N, 4), M * top_k, 1), tg = (128, 1, 1)
[[kernel]] void qwen4_moe_nvfp4_gemm(
    device const bfloat* A           [[buffer(0)]],
    device const uchar* W_packed     [[buffer(1)]],
    device const uchar* W_scales     [[buffer(2)]],
    device const float* W_s2         [[buffer(3)]],
    device const int* expert_ids     [[buffer(4)]],
    device const int* a_row_map      [[buffer(5)]],
    device float* C_out              [[buffer(6)]],
    constant Qwen4MoeNvfp4Params& p  [[buffer(7)]],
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

    const uint eu = uint(e_i);
    const float scale2 = (p.has_s2_table != 0u)
        ? W_s2[(p.per_row_parity_s2 != 0u) ? (eu * 2u + (n & 1u)) : eu]
        : p.global_scale;

    const uint num_blocks32 = p.K / 32u;
    const ulong expert_row = ulong(eu) * ulong(p.N) + ulong(n);
    const ulong b_row_base = expert_row * ulong(p.B_stride >> 1u);
    const ulong s_row_base = expert_row * ulong(p.B_scale_stride);

    if (p.M > 1u && p.M <= 8u && total_rows <= 64u) {
        uint total_occ = 0u;
        uint first_occ = total_rows;
        for (uint idx = 0u; idx < total_rows; ++idx) {
            if (expert_ids[idx] == e_i && a_row_map[idx] >= 0) {
                if (first_occ == total_rows) first_occ = idx;
                ++total_occ;
            }
        }
        if (total_occ > 1u && total_occ <= 8u) {
            if (r != first_occ) {
                return;
            }
            uint match_r[8];
            uint match_a[8];
            uint cnt = 0u;
            for (uint idx = first_occ; idx < total_rows && cnt < 8u; ++idx) {
                if (expert_ids[idx] == e_i && a_row_map[idx] >= 0) {
                    match_r[cnt] = idx;
                    match_a[cnt] = uint(a_row_map[idx]);
                    ++cnt;
                }
            }
            float4 acc4[8];
            GRAIN_UNROLL_FULL
            for (uint c = 0u; c < 8u; ++c) acc4[c] = float4(0.0f);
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

                for (uint c = 0u; c < cnt; ++c) {
                    const device bfloat4* x4 = reinterpret_cast<device const bfloat4*>(
                        A + grain_offset_2d(match_a[c], p.A_stride, blk * 32u));
                    acc4[c] = fma(float4(x4[0]), w0, acc4[c]);
                    acc4[c] = fma(float4(x4[1]), w1, acc4[c]);
                    acc4[c] = fma(float4(x4[2]), w2, acc4[c]);
                    acc4[c] = fma(float4(x4[3]), w3, acc4[c]);
                    acc4[c] = fma(float4(x4[4]), w4, acc4[c]);
                    acc4[c] = fma(float4(x4[5]), w5, acc4[c]);
                    acc4[c] = fma(float4(x4[6]), w6, acc4[c]);
                    acc4[c] = fma(float4(x4[7]), w7, acc4[c]);
                }
            }
            for (uint c = 0u; c < cnt; ++c) {
                const float lane_sum = (acc4[c].x + acc4[c].y) + (acc4[c].z + acc4[c].w);
                const float total = simd_sum(lane_sum) * scale2;
                if (lane == 0u) {
                    C_out[grain_offset_2d(match_r[c], p.C_stride, n)] = total;
                }
            }
            return;
        }
    }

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
    const float total = simd_sum(lane_sum) * scale2;
    if (lane == 0u) {
        C_out[grain_offset_2d(r, p.C_stride, n)] = total;
    }
}

// ===========================================================================
// M3.5 Fused Constant-Cache LUT NVFP4 MoE Kernels (100% SIMD Occupancy at K=512!)
// ===========================================================================

struct Qwen4MoeFusedParams {
    uint32_t M;
    uint32_t N;               // I for w13_swiglu, H for w2_reduce
    uint32_t K;               // H for w13_swiglu, I for w2_reduce
    uint32_t A_stride;
    uint32_t B_stride;        // elements (K padded to 256); byte stride = B_stride >> 1
    uint32_t B_scale_stride;  // B_stride / 16
    uint32_t C_stride;
    uint32_t num_experts;
    uint32_t top_k;
    float    global_scale;
    uint32_t has_s2_table;
    uint32_t flags;           // bit 0: use_groups (2<=M<=8), bit 1: has_shared_add (w2_reduce)
};
static_assert(sizeof(Qwen4MoeFusedParams) == 48, "Qwen4MoeFusedParams must be 48 bytes");

// M3.5b Turbo Parallel compact expert grouping table for 2 <= M <= 8 (total_rows <= 64).
// 64 parallel threads + SIMD prefix sum -> ZERO stack spill, ZERO serial loops!
// Layout of group_meta (int32[1665] = 6660 bytes <= 8192 bytes):
//   [0]          = num_unique
//   [1..65)      = unique_experts[64] (-1 if unused)
//   [65..129)    = group_counts[64]
//   [129..641)   = group_slots[64 * 8]  (r = m * top_k + k_i)
//   [641..1153)  = group_tokens[64 * 8] (m = r / top_k)
//   [1153..1665) = group_tok_to_slot[64 * 8] (O(1) map [u, m] -> r or -1 for prescaled MMA w2!)
// Dispatch: grid = (1, 1, 1), tg = (64, 1, 1)
[[kernel]] void qwen4_moe_group_smallm(
    device const int* expert_ids     [[buffer(0)]],
    device int* group_meta           [[buffer(1)]],
    constant Qwen4MoeFusedParams& p  [[buffer(2)]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint total_rows = min(p.M * p.top_k, 64u);
    threadgroup int  tg_e[64];
    threadgroup uint tg_u_of_row[64];
    threadgroup uint tg_sg0_sum;
    threadgroup uint tg_num_u;

    const int my_e = (tid < total_rows) ? expert_ids[tid] : -1;
    const bool valid = (my_e >= 0 && uint(my_e) < p.num_experts);
    tg_e[tid] = valid ? my_e : -1;
    // Clear O(1) tok_to_slot table [64 * 8] in parallel while waiting on barrier!
    GRAIN_UNROLL_FULL
    for (uint m = 0u; m < 8u; ++m) {
        group_meta[1153u + tid * 8u + m] = -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint first_j = tid;
    uint pos_in_grp = 0u;
    uint total_in_grp = 0u;
    if (valid) {
        for (uint j = 0u; j < tid; ++j) {
            if (tg_e[j] == my_e) {
                if (pos_in_grp == 0u) first_j = j;
                ++pos_in_grp;
            }
        }
        if (pos_in_grp == 0u) {
            total_in_grp = 1u;
            for (uint j = tid + 1u; j < total_rows; ++j) {
                if (tg_e[j] == my_e) ++total_in_grp;
            }
        }
    }

    const uint is_first = (valid && pos_in_grp == 0u) ? 1u : 0u;
    const uint pfx = simd_prefix_exclusive_sum(is_first);
    const uint sg_tot = simd_sum(is_first);
    if (simd_id == 0u && lane == 0u) tg_sg0_sum = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint u_mine = pfx + ((simd_id == 1u) ? tg_sg0_sum : 0u);
    if (is_first != 0u) {
        tg_u_of_row[tid] = u_mine;
    }
    if (simd_id == 1u && lane == 0u) {
        const uint nu = tg_sg0_sum + sg_tot;
        tg_num_u = nu;
        group_meta[0] = int(nu);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint num_u = tg_num_u;
    if (is_first != 0u) {
        group_meta[1u + u_mine] = my_e;
        group_meta[65u + u_mine] = int(min(total_in_grp, 8u));
    }
    if (tid >= num_u) {
        group_meta[1u + tid] = -1;
        group_meta[65u + tid] = 0;
    }
    if (valid && pos_in_grp < 8u) {
        const uint u = tg_u_of_row[first_j];
        const uint m_tok = tid / p.top_k;
        group_meta[129u + u * 8u + pos_in_grp] = int(tid);
        group_meta[641u + u * 8u + pos_in_grp] = int(m_tok);
        if (m_tok < 8u) {
            group_meta[1153u + u * 8u + m_tok] = int(tid);
        }
    }
}

// M3.5c Turbo Hybrid Grouped NVFP4 W13 (interleaved gate+up) + SwiGLU -> BF16 [M*top_k, I]!
// Hybrid dispatch (cnt is 100% uniform across TG!):
//   - cnt == 1: minimal-register 0-branch SIMD GEMV fast-path (matches M=1 255+ GB/s roofline!)
//   - cnt == 2: dedicated 2-row unrolled SIMD GEMV (reads each weight row once!)
//   - cnt == 3..4: dedicated register-unrolled 3/4-row SIMD GEMV (eliminates MMA 50-62% tile padding waste!)
//   - cnt >= 5 && K % 64 == 0: 4-way split-K hardware simdgroup_bfloat8x8 MMA (K_tile=64, 0 TG barriers in K loop)
// Dispatch: grid = (div_ceil(I, 4), M * top_k, 1), tg = (128, 1, 1)
[[kernel]] void qwen4_moe_nvfp4_w13_swiglu_mma_bf16(
    device const bfloat* A           [[buffer(0)]],
    device const uchar* W_packed     [[buffer(1)]],
    device const uchar* W_scales     [[buffer(2)]],
    device const float* W_s2         [[buffer(3)]], // [E, 2] (gate, up)
    device const int* expert_ids     [[buffer(4)]],
    device const int* group_meta     [[buffer(5)]],
    device bfloat* C_act_bf16        [[buffer(6)]],
    constant Qwen4MoeFusedParams& p  [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint u_idx = tgid.y;
    const uint i_tg = tgid.x * 4u;
    if (i_tg >= p.N) return;
    const uint num_u = uint(max(0, group_meta[0]));
    if (u_idx >= num_u) return;

    const int e_i = group_meta[1u + u_idx];
    const uint cnt = min(uint(max(0, group_meta[65u + u_idx])), 8u);
    if (e_i < 0 || uint(e_i) >= p.num_experts || cnt == 0u) return;

    const uint eu = uint(e_i);
    const float s2_g = (p.has_s2_table != 0u) ? W_s2[eu * 2u + 0u] : p.global_scale;
    const float s2_u = (p.has_s2_table != 0u) ? W_s2[eu * 2u + 1u] : p.global_scale;
    const ulong b_row_bytes = ulong(p.B_stride >> 1u);
    const ulong s_row_bytes = ulong(p.B_scale_stride);

    // 1) Ultra-fast zero-branch minimal-register cnt == 1 fast path (~75% of real M=8 / M=4 unique experts!)
    if (cnt == 1u) {
        const uint i = i_tg + simd_id;
        if (i >= p.N) return;
        const ulong erg = ulong(eu) * ulong(2u * p.N) + ulong(2u * i);
        const ulong eru = erg + 1ull;
        const uint num_blocks16 = p.K >> 4u;
        const uint r0 = uint(group_meta[129u + u_idx * 8u]);
        const device bfloat* a0 = A + grain_offset_2d(uint(group_meta[641u + u_idx * 8u]), p.A_stride, 0u);
        float g0 = 0.0f, u0 = 0.0f;
        for (uint blk = lane; blk < num_blocks16; blk += 32u) {
            const uint2 rg = *reinterpret_cast<device const uint2*>(W_packed + erg * b_row_bytes + ulong(blk) * 8ull);
            const uint2 ru = *reinterpret_cast<device const uint2*>(W_packed + eru * b_row_bytes + ulong(blk) * 8ull);
            const float sc_g = float(QWEN4_E4M3_LUT[W_scales[erg * s_row_bytes + ulong(blk)]]);
            const float sc_u = float(QWEN4_E4M3_LUT[W_scales[eru * s_row_bytes + ulong(blk)]]);
            const device bfloat4* x0p = reinterpret_cast<device const bfloat4*>(a0 + ulong(blk) * 16ull);
            const float4 x0 = float4(x0p[0]), x1 = float4(x0p[1]), x2 = float4(x0p[2]), x3 = float4(x0p[3]);
            const float dg = dot(x0, qwen4_lut_e2m1_x4(ushort(rg.x)))
                           + dot(x1, qwen4_lut_e2m1_x4(ushort(rg.x >> 16u)))
                           + dot(x2, qwen4_lut_e2m1_x4(ushort(rg.y)))
                           + dot(x3, qwen4_lut_e2m1_x4(ushort(rg.y >> 16u)));
            const float du = dot(x0, qwen4_lut_e2m1_x4(ushort(ru.x)))
                           + dot(x1, qwen4_lut_e2m1_x4(ushort(ru.x >> 16u)))
                           + dot(x2, qwen4_lut_e2m1_x4(ushort(ru.y)))
                           + dot(x3, qwen4_lut_e2m1_x4(ushort(ru.y >> 16u)));
            g0 = fma(sc_g, dg, g0);
            u0 = fma(sc_u, du, u0);
        }
        const float gv0 = simd_sum(g0) * s2_g, uv0 = simd_sum(u0) * s2_u;
        if (lane == 0u) C_act_bf16[grain_offset_2d(r0, p.C_stride, i)] = bfloat((gv0 * qwen4_safe_sigmoid_f32(gv0)) * uv0);
        return;
    }

    // 2) Register-unrolled 0-barrier SIMD GEMV for cnt == 2..4 (or non-64-aligned K)
    if (cnt <= 4u || (p.K & 63u) != 0u) {
        const uint i = i_tg + simd_id;
        if (i >= p.N) return;
        const ulong erg = ulong(eu) * ulong(2u * p.N) + ulong(2u * i);
        const ulong eru = erg + 1ull;
        const uint num_blocks16 = p.K >> 4u;
        if (cnt == 2u) {
            const uint r0 = uint(group_meta[129u + u_idx * 8u + 0u]);
            const uint r1 = uint(group_meta[129u + u_idx * 8u + 1u]);
            const device bfloat* a0 = A + grain_offset_2d(uint(group_meta[641u + u_idx * 8u + 0u]), p.A_stride, 0u);
            const device bfloat* a1 = A + grain_offset_2d(uint(group_meta[641u + u_idx * 8u + 1u]), p.A_stride, 0u);
            float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
            for (uint blk = lane; blk < num_blocks16; blk += 32u) {
                const uint2 rg = *reinterpret_cast<device const uint2*>(W_packed + erg * b_row_bytes + ulong(blk) * 8ull);
                const uint2 ru = *reinterpret_cast<device const uint2*>(W_packed + eru * b_row_bytes + ulong(blk) * 8ull);
                const float sc_g = float(QWEN4_E4M3_LUT[W_scales[erg * s_row_bytes + ulong(blk)]]);
                const float sc_u = float(QWEN4_E4M3_LUT[W_scales[eru * s_row_bytes + ulong(blk)]]);
                const device bfloat4* x0p = reinterpret_cast<device const bfloat4*>(a0 + ulong(blk) * 16ull);
                const device bfloat4* x1p = reinterpret_cast<device const bfloat4*>(a1 + ulong(blk) * 16ull);
                const float4 x0 = float4(x0p[0]), x1 = float4(x0p[1]), x2 = float4(x0p[2]), x3 = float4(x0p[3]);
                const float4 y0 = float4(x1p[0]), y1 = float4(x1p[1]), y2 = float4(x1p[2]), y3 = float4(x1p[3]);
                const float4 wg0 = qwen4_lut_e2m1_x4(ushort(rg.x)), wg1 = qwen4_lut_e2m1_x4(ushort(rg.x >> 16u));
                const float4 wg2 = qwen4_lut_e2m1_x4(ushort(rg.y)), wg3 = qwen4_lut_e2m1_x4(ushort(rg.y >> 16u));
                g0 = fma(sc_g, dot(x0, wg0) + dot(x1, wg1) + dot(x2, wg2) + dot(x3, wg3), g0);
                g1 = fma(sc_g, dot(y0, wg0) + dot(y1, wg1) + dot(y2, wg2) + dot(y3, wg3), g1);
                const float4 wu0 = qwen4_lut_e2m1_x4(ushort(ru.x)), wu1 = qwen4_lut_e2m1_x4(ushort(ru.x >> 16u));
                const float4 wu2 = qwen4_lut_e2m1_x4(ushort(ru.y)), wu3 = qwen4_lut_e2m1_x4(ushort(ru.y >> 16u));
                u0 = fma(sc_u, dot(x0, wu0) + dot(x1, wu1) + dot(x2, wu2) + dot(x3, wu3), u0);
                u1 = fma(sc_u, dot(y0, wu0) + dot(y1, wu1) + dot(y2, wu2) + dot(y3, wu3), u1);
            }
            const float gv0 = simd_sum(g0) * s2_g, uv0 = simd_sum(u0) * s2_u;
            const float gv1 = simd_sum(g1) * s2_g, uv1 = simd_sum(u1) * s2_u;
            if (lane == 0u) {
                C_act_bf16[grain_offset_2d(r0, p.C_stride, i)] = bfloat((gv0 * qwen4_safe_sigmoid_f32(gv0)) * uv0);
                C_act_bf16[grain_offset_2d(r1, p.C_stride, i)] = bfloat((gv1 * qwen4_safe_sigmoid_f32(gv1)) * uv1);
            }
        } else if (cnt <= 4u) {
            const uint r0 = uint(group_meta[129u + u_idx * 8u + 0u]);
            const uint r1 = uint(group_meta[129u + u_idx * 8u + 1u]);
            const uint r2 = uint(group_meta[129u + u_idx * 8u + 2u]);
            const uint r3 = (cnt > 3u) ? uint(group_meta[129u + u_idx * 8u + 3u]) : 0u;
            const device bfloat* a0 = A + grain_offset_2d(uint(group_meta[641u + u_idx * 8u + 0u]), p.A_stride, 0u);
            const device bfloat* a1 = A + grain_offset_2d(uint(group_meta[641u + u_idx * 8u + 1u]), p.A_stride, 0u);
            const device bfloat* a2 = A + grain_offset_2d(uint(group_meta[641u + u_idx * 8u + 2u]), p.A_stride, 0u);
            const device bfloat* a3 = (cnt > 3u) ? (A + grain_offset_2d(uint(group_meta[641u + u_idx * 8u + 3u]), p.A_stride, 0u)) : a0;
            float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f, g2 = 0.0f, u2 = 0.0f, g3 = 0.0f, u3 = 0.0f;
            for (uint blk = lane; blk < num_blocks16; blk += 32u) {
                const uint2 rg = *reinterpret_cast<device const uint2*>(W_packed + erg * b_row_bytes + ulong(blk) * 8ull);
                const uint2 ru = *reinterpret_cast<device const uint2*>(W_packed + eru * b_row_bytes + ulong(blk) * 8ull);
                const float sc_g = float(QWEN4_E4M3_LUT[W_scales[erg * s_row_bytes + ulong(blk)]]);
                const float sc_u = float(QWEN4_E4M3_LUT[W_scales[eru * s_row_bytes + ulong(blk)]]);
                const ulong k_off = ulong(blk) * 16ull;
                const float4 wg0 = qwen4_lut_e2m1_x4(ushort(rg.x)), wg1 = qwen4_lut_e2m1_x4(ushort(rg.x >> 16u));
                const float4 wg2 = qwen4_lut_e2m1_x4(ushort(rg.y)), wg3 = qwen4_lut_e2m1_x4(ushort(rg.y >> 16u));
                const float4 wu0 = qwen4_lut_e2m1_x4(ushort(ru.x)), wu1 = qwen4_lut_e2m1_x4(ushort(ru.x >> 16u));
                const float4 wu2 = qwen4_lut_e2m1_x4(ushort(ru.y)), wu3 = qwen4_lut_e2m1_x4(ushort(ru.y >> 16u));
                #define Q4_M13_ACC(ap, gv, uv) do { \
                    const device bfloat4* xp = reinterpret_cast<device const bfloat4*>((ap) + k_off); \
                    const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]); \
                    (gv) = fma(sc_g, dot(x0, wg0) + dot(x1, wg1) + dot(x2, wg2) + dot(x3, wg3), (gv)); \
                    (uv) = fma(sc_u, dot(x0, wu0) + dot(x1, wu1) + dot(x2, wu2) + dot(x3, wu3), (uv)); \
                } while (0)
                Q4_M13_ACC(a0, g0, u0);
                Q4_M13_ACC(a1, g1, u1);
                Q4_M13_ACC(a2, g2, u2);
                if (cnt > 3u) Q4_M13_ACC(a3, g3, u3);
                #undef Q4_M13_ACC
            }
            #define Q4_M13_EMIT(rd, gv, uv) do { \
                const float g_ = simd_sum(gv) * s2_g, u_ = simd_sum(uv) * s2_u; \
                if (lane == 0u) C_act_bf16[grain_offset_2d((rd), p.C_stride, i)] = bfloat((g_ * qwen4_safe_sigmoid_f32(g_)) * u_); \
            } while (0)
            Q4_M13_EMIT(r0, g0, u0);
            Q4_M13_EMIT(r1, g1, u1);
            Q4_M13_EMIT(r2, g2, u2);
            if (cnt > 3u) Q4_M13_EMIT(r3, g3, u3);
            #undef Q4_M13_EMIT
        } else {
            // General fallback for tiny synthetic K % 64 != 0 with cnt >= 5
            for (uint c = 0u; c < cnt; ++c) {
                const uint r_c = uint(group_meta[129u + u_idx * 8u + c]);
                const device bfloat* ac = A + grain_offset_2d(uint(group_meta[641u + u_idx * 8u + c]), p.A_stride, 0u);
                float ga = 0.0f, ua = 0.0f;
                for (uint blk = lane; blk < num_blocks16; blk += 32u) {
                    const uint2 rg = *reinterpret_cast<device const uint2*>(W_packed + erg * b_row_bytes + ulong(blk) * 8ull);
                    const uint2 ru = *reinterpret_cast<device const uint2*>(W_packed + eru * b_row_bytes + ulong(blk) * 8ull);
                    const float sc_g = float(QWEN4_E4M3_LUT[W_scales[erg * s_row_bytes + ulong(blk)]]);
                    const float sc_u = float(QWEN4_E4M3_LUT[W_scales[eru * s_row_bytes + ulong(blk)]]);
                    const device bfloat4* xp = reinterpret_cast<device const bfloat4*>(ac + ulong(blk) * 16ull);
                    const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
                    ga = fma(sc_g, dot(x0, qwen4_lut_e2m1_x4(ushort(rg.x))) + dot(x1, qwen4_lut_e2m1_x4(ushort(rg.x >> 16u))) + dot(x2, qwen4_lut_e2m1_x4(ushort(rg.y))) + dot(x3, qwen4_lut_e2m1_x4(ushort(rg.y >> 16u))), ga);
                    ua = fma(sc_u, dot(x0, qwen4_lut_e2m1_x4(ushort(ru.x))) + dot(x1, qwen4_lut_e2m1_x4(ushort(ru.x >> 16u))) + dot(x2, qwen4_lut_e2m1_x4(ushort(ru.y))) + dot(x3, qwen4_lut_e2m1_x4(ushort(ru.y >> 16u))), ua);
                }
                const float gv = simd_sum(ga) * s2_g, uv = simd_sum(ua) * s2_u;
                if (lane == 0u) C_act_bf16[grain_offset_2d(r_c, p.C_stride, i)] = bfloat((gv * qwen4_safe_sigmoid_f32(gv)) * uv);
            }
        }
        return;
    }

    // 3) 4-way split-K hardware simdgroup_bfloat8x8 MMA (cnt >= 5, K % 64 == 0):
    // ZERO threadgroup_barriers inside K loop! Only 1 barrier at end to sum 4 K-splits!
    threadgroup bfloat tg_Ab[4][8 * 72];
    threadgroup bfloat tg_Wb[4][8 * 72];
    const uint w_r = lane >> 2u;         // 0..7 (interleaved gate[0], up[0], ..., gate[3], up[3])
    const uint blk_in_t = lane & 3u;     // 0..3 (1 exact NVFP4 block of 16 weights = uint2!)
    const bool a_valid = (w_r < cnt);
    const ulong a_row = a_valid ? grain_offset_2d(uint(group_meta[641u + u_idx * 8u + w_r]), p.A_stride, 0u) : 0ull;
    const bool w_valid = ((i_tg + (w_r >> 1u)) < p.N);
    const ulong erow = w_valid ? (ulong(eu) * ulong(2u * p.N) + ulong(2u * i_tg + w_r)) : 0ull;
    const ulong w_base = erow * b_row_bytes;
    const ulong s_base = erow * s_row_bytes;
    threadgroup uint4* a_dst = reinterpret_cast<threadgroup uint4*>(&tg_Ab[simd_id][w_r * 72u + blk_in_t * 16u]);
    threadgroup bfloat4* w_dst4 = reinterpret_cast<threadgroup bfloat4*>(&tg_Wb[simd_id][w_r * 72u + blk_in_t * 16u]);

    const uint num_k64 = p.K >> 6u;
    const uint k_per_sg = (num_k64 + 3u) >> 2u;
    const uint ks = simd_id * k_per_sg;
    const uint ke = min(ks + k_per_sg, num_k64);
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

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
            const half sc = QWEN4_E4M3_LUT[W_scales[s_base + ulong(blk16)]];
            w_dst4[0] = qwen4_deq_e2m1_x4_bf(ushort(raw.x), sc);
            w_dst4[1] = qwen4_deq_e2m1_x4_bf(ushort(raw.x >> 16u), sc);
            w_dst4[2] = qwen4_deq_e2m1_x4_bf(ushort(raw.y), sc);
            w_dst4[3] = qwen4_deq_e2m1_x4_bf(ushort(raw.y >> 16u), sc);
        } else {
            w_dst4[0] = bfloat4(bfloat(0.0f)); w_dst4[1] = bfloat4(bfloat(0.0f));
            w_dst4[2] = bfloat4(bfloat(0.0f)); w_dst4[3] = bfloat4(bfloat(0.0f));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        GRAIN_UNROLL_FULL
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_bfloat8x8 ma, mb;
            simdgroup_load(ma, &tg_Ab[simd_id][kk], 72u);
            simdgroup_load(mb, &tg_Wb[simd_id][kk], 72u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
    }

    threadgroup float* tg_C = reinterpret_cast<threadgroup float*>(&tg_Wb[simd_id][0]);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(acc, tg_C, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        const uint tok = lane >> 2u;
        const uint ch = lane & 3u;
        if (tok < cnt && (i_tg + ch) < p.N) {
            const uint gi = tok * 8u + ch * 2u;
            const uint ui = gi + 1u;
            const float gv = (reinterpret_cast<threadgroup float*>(&tg_Wb[0][0])[gi]
                            + reinterpret_cast<threadgroup float*>(&tg_Wb[1][0])[gi]
                            + reinterpret_cast<threadgroup float*>(&tg_Wb[2][0])[gi]
                            + reinterpret_cast<threadgroup float*>(&tg_Wb[3][0])[gi]) * s2_g;
            const float uv = (reinterpret_cast<threadgroup float*>(&tg_Wb[0][0])[ui]
                            + reinterpret_cast<threadgroup float*>(&tg_Wb[1][0])[ui]
                            + reinterpret_cast<threadgroup float*>(&tg_Wb[2][0])[ui]
                            + reinterpret_cast<threadgroup float*>(&tg_Wb[3][0])[ui]) * s2_u;
            const uint r_slot = uint(group_meta[129u + u_idx * 8u + tok]);
            C_act_bf16[grain_offset_2d(r_slot, p.C_stride, i_tg + ch)] = bfloat((gv * qwen4_safe_sigmoid_f32(gv)) * uv);
        }
    }
}

// M3.5c Turbo Expert-Major Grouped NVFP4 W2 (down_proj) -> per-slot BF16 [M*top_k, H]!
// Eliminates 40-way random expert jumps across 256 experts by streaming ONE unique expert contiguously
// per TG y-slice (16 output rows/TG, 4x A_act reuse -> 225-229 GB/s on M=8 40u and M=4 24u, +30% vs row-major!).
// Hybrid per-expert dispatch (cnt is 100% uniform across TG!):
//   - cnt == 1: minimal-register 0-branch SIMD GEMV (4 rows/sg, 1-pass K=512 fast path)
//   - cnt == 2: unrolled 2-row SIMD GEMV (4 rows/sg)
//   - cnt == 3..4: register-unrolled 3/4-row SIMD GEMV (4 rows/sg, zero MMA tile padding waste!)
//   - cnt >= 5 && K % 64 == 0: 2 N-slices (8 rows each) x 2-way split-K hardware MMA (6.9 KiB TG -> 4 TGs/core!)
// Dispatch: grid = (div_ceil(H, 16), M * top_k, 1), tg = (128, 1, 1)
[[kernel]] void qwen4_moe_nvfp4_w2_emajor_mma_bf16(
    device const bfloat* A_act       [[buffer(0)]], // [M * top_k, K]
    device const uchar* W_packed     [[buffer(1)]], // [E, N, B_stride/2]
    device const uchar* W_scales     [[buffer(2)]], // [E, N, B_scale_stride]
    device const float* W_s2         [[buffer(3)]], // [E]
    device const int* group_meta     [[buffer(4)]],
    device bfloat* C_slot_bf16       [[buffer(5)]], // [M * top_k, N]
    constant Qwen4MoeFusedParams& p  [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint u_idx = tgid.y;
    const uint n0 = tgid.x * 16u;
    if (n0 >= p.N) return;
    const uint num_u = uint(max(0, group_meta[0]));
    if (u_idx >= num_u) return;

    const int e_i = group_meta[1u + u_idx];
    const uint cnt = min(uint(max(0, group_meta[65u + u_idx])), 8u);
    if (e_i < 0 || uint(e_i) >= p.num_experts || cnt == 0u) return;

    const uint eu = uint(e_i);
    const float scale2 = (p.has_s2_table != 0u) ? W_s2[eu] : p.global_scale;
    const ulong b_row_bytes = ulong(p.B_stride >> 1u);
    const ulong s_row_bytes = ulong(p.B_scale_stride);
    const uint n_cnt = min(16u, p.N - n0);
    const uint num_blocks16 = p.K >> 4u;

    if (cnt == 1u) {
        const uint r0 = uint(group_meta[129u + u_idx * 8u]);
        if (num_blocks16 == 32u) {
            const device bfloat4* x0p = reinterpret_cast<device const bfloat4*>(A_act + grain_offset_2d(r0, p.A_stride, lane * 16u));
            const float4 x0 = float4(x0p[0]), x1 = float4(x0p[1]), x2 = float4(x0p[2]), x3 = float4(x0p[3]);
            GRAIN_UNROLL_FULL
            for (uint dr = 0u; dr < 4u; ++dr) {
                const uint row = simd_id * 4u + dr;
                if (row >= n_cnt) continue;
                const ulong erow = ulong(eu) * ulong(p.N) + ulong(n0 + row);
                const uint2 raw = *reinterpret_cast<device const uint2*>(W_packed + erow * b_row_bytes + ulong(lane) * 8ull);
                const float sc = float(QWEN4_E4M3_LUT[W_scales[erow * s_row_bytes + ulong(lane)]]);
                const float d = dot(x0, qwen4_lut_e2m1_x4(ushort(raw.x)))
                              + dot(x1, qwen4_lut_e2m1_x4(ushort(raw.x >> 16u)))
                              + dot(x2, qwen4_lut_e2m1_x4(ushort(raw.y)))
                              + dot(x3, qwen4_lut_e2m1_x4(ushort(raw.y >> 16u)));
                const float s0 = simd_sum(sc * d) * scale2;
                if (lane == 0u) C_slot_bf16[grain_offset_2d(r0, p.C_stride, n0 + row)] = bfloat(s0);
            }
        } else {
            for (uint dr = 0u; dr < 4u; ++dr) {
                const uint row = simd_id * 4u + dr;
                if (row >= n_cnt) continue;
                const ulong erow = ulong(eu) * ulong(p.N) + ulong(n0 + row);
                float acc_l = 0.0f;
                for (uint blk = lane; blk < num_blocks16; blk += 32u) {
                    const uint2 raw = *reinterpret_cast<device const uint2*>(W_packed + erow * b_row_bytes + ulong(blk) * 8ull);
                    const float sc = float(QWEN4_E4M3_LUT[W_scales[erow * s_row_bytes + ulong(blk)]]);
                    const device bfloat4* x0p = reinterpret_cast<device const bfloat4*>(A_act + grain_offset_2d(r0, p.A_stride, blk * 16u));
                    const float d = dot(float4(x0p[0]), qwen4_lut_e2m1_x4(ushort(raw.x)))
                                  + dot(float4(x0p[1]), qwen4_lut_e2m1_x4(ushort(raw.x >> 16u)))
                                  + dot(float4(x0p[2]), qwen4_lut_e2m1_x4(ushort(raw.y)))
                                  + dot(float4(x0p[3]), qwen4_lut_e2m1_x4(ushort(raw.y >> 16u)));
                    acc_l = fma(sc, d, acc_l);
                }
                const float s0 = simd_sum(acc_l) * scale2;
                if (lane == 0u) C_slot_bf16[grain_offset_2d(r0, p.C_stride, n0 + row)] = bfloat(s0);
            }
        }
        return;
    }

    if (cnt == 2u) {
        const uint r0 = uint(group_meta[129u + u_idx * 8u + 0u]);
        const uint r1 = uint(group_meta[129u + u_idx * 8u + 1u]);
        if (num_blocks16 == 32u) {
            const device bfloat4* x0p = reinterpret_cast<device const bfloat4*>(A_act + grain_offset_2d(r0, p.A_stride, lane * 16u));
            const device bfloat4* x1p = reinterpret_cast<device const bfloat4*>(A_act + grain_offset_2d(r1, p.A_stride, lane * 16u));
            const float4 x0 = float4(x0p[0]), x1 = float4(x0p[1]), x2 = float4(x0p[2]), x3 = float4(x0p[3]);
            const float4 y0 = float4(x1p[0]), y1 = float4(x1p[1]), y2 = float4(x1p[2]), y3 = float4(x1p[3]);
            GRAIN_UNROLL_FULL
            for (uint dr = 0u; dr < 4u; ++dr) {
                const uint row = simd_id * 4u + dr;
                if (row >= n_cnt) continue;
                const ulong erow = ulong(eu) * ulong(p.N) + ulong(n0 + row);
                const uint2 raw = *reinterpret_cast<device const uint2*>(W_packed + erow * b_row_bytes + ulong(lane) * 8ull);
                const float sc = float(QWEN4_E4M3_LUT[W_scales[erow * s_row_bytes + ulong(lane)]]);
                const float4 w0 = qwen4_lut_e2m1_x4(ushort(raw.x)), w1 = qwen4_lut_e2m1_x4(ushort(raw.x >> 16u));
                const float4 w2 = qwen4_lut_e2m1_x4(ushort(raw.y)), w3 = qwen4_lut_e2m1_x4(ushort(raw.y >> 16u));
                const float s0 = simd_sum(sc * (dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3))) * scale2;
                const float s1 = simd_sum(sc * (dot(y0, w0) + dot(y1, w1) + dot(y2, w2) + dot(y3, w3))) * scale2;
                if (lane == 0u) {
                    C_slot_bf16[grain_offset_2d(r0, p.C_stride, n0 + row)] = bfloat(s0);
                    C_slot_bf16[grain_offset_2d(r1, p.C_stride, n0 + row)] = bfloat(s1);
                }
            }
        } else {
            for (uint dr = 0u; dr < 4u; ++dr) {
                const uint row = simd_id * 4u + dr;
                if (row >= n_cnt) continue;
                const ulong erow = ulong(eu) * ulong(p.N) + ulong(n0 + row);
                float a0 = 0.0f, a1 = 0.0f;
                for (uint blk = lane; blk < num_blocks16; blk += 32u) {
                    const uint2 raw = *reinterpret_cast<device const uint2*>(W_packed + erow * b_row_bytes + ulong(blk) * 8ull);
                    const float sc = float(QWEN4_E4M3_LUT[W_scales[erow * s_row_bytes + ulong(blk)]]);
                    const float4 w0 = qwen4_lut_e2m1_x4(ushort(raw.x)), w1 = qwen4_lut_e2m1_x4(ushort(raw.x >> 16u));
                    const float4 w2 = qwen4_lut_e2m1_x4(ushort(raw.y)), w3 = qwen4_lut_e2m1_x4(ushort(raw.y >> 16u));
                    const device bfloat4* x0p = reinterpret_cast<device const bfloat4*>(A_act + grain_offset_2d(r0, p.A_stride, blk * 16u));
                    const device bfloat4* x1p = reinterpret_cast<device const bfloat4*>(A_act + grain_offset_2d(r1, p.A_stride, blk * 16u));
                    a0 = fma(sc, dot(float4(x0p[0]), w0) + dot(float4(x0p[1]), w1) + dot(float4(x0p[2]), w2) + dot(float4(x0p[3]), w3), a0);
                    a1 = fma(sc, dot(float4(x1p[0]), w0) + dot(float4(x1p[1]), w1) + dot(float4(x1p[2]), w2) + dot(float4(x1p[3]), w3), a1);
                }
                const float s0 = simd_sum(a0) * scale2, s1 = simd_sum(a1) * scale2;
                if (lane == 0u) {
                    C_slot_bf16[grain_offset_2d(r0, p.C_stride, n0 + row)] = bfloat(s0);
                    C_slot_bf16[grain_offset_2d(r1, p.C_stride, n0 + row)] = bfloat(s1);
                }
            }
        }
        return;
    }

    if (cnt <= 4u || (p.K & 63u) != 0u) {
        if (cnt <= 4u && num_blocks16 == 32u) {
            const uint r0 = uint(group_meta[129u + u_idx * 8u + 0u]);
            const uint r1 = uint(group_meta[129u + u_idx * 8u + 1u]);
            const uint r2 = uint(group_meta[129u + u_idx * 8u + 2u]);
            const uint r3 = (cnt > 3u) ? uint(group_meta[129u + u_idx * 8u + 3u]) : 0u;
            GRAIN_UNROLL_FULL
            for (uint dr = 0u; dr < 4u; ++dr) {
                const uint row = simd_id * 4u + dr;
                if (row >= n_cnt) continue;
                const ulong erow = ulong(eu) * ulong(p.N) + ulong(n0 + row);
                const uint2 raw = *reinterpret_cast<device const uint2*>(W_packed + erow * b_row_bytes + ulong(lane) * 8ull);
                const float sc = float(QWEN4_E4M3_LUT[W_scales[erow * s_row_bytes + ulong(lane)]]);
                const float4 w0 = qwen4_lut_e2m1_x4(ushort(raw.x)), w1 = qwen4_lut_e2m1_x4(ushort(raw.x >> 16u));
                const float4 w2 = qwen4_lut_e2m1_x4(ushort(raw.y)), w3 = qwen4_lut_e2m1_x4(ushort(raw.y >> 16u));
                #define Q4_EM16_C(rc) do { \
                    const device bfloat4* xp = reinterpret_cast<device const bfloat4*>(A_act + grain_offset_2d((rc), p.A_stride, lane * 16u)); \
                    const float s = simd_sum(sc * (dot(float4(xp[0]), w0) + dot(float4(xp[1]), w1) + dot(float4(xp[2]), w2) + dot(float4(xp[3]), w3))) * scale2; \
                    if (lane == 0u) C_slot_bf16[grain_offset_2d((rc), p.C_stride, n0 + row)] = bfloat(s); \
                } while (0)
                Q4_EM16_C(r0); Q4_EM16_C(r1); Q4_EM16_C(r2);
                if (cnt > 3u) Q4_EM16_C(r3);
                #undef Q4_EM16_C
            }
        } else {
            for (uint dr = 0u; dr < 4u; ++dr) {
                const uint row = simd_id * 4u + dr;
                if (row >= n_cnt) continue;
                const ulong erow = ulong(eu) * ulong(p.N) + ulong(n0 + row);
                for (uint c = 0u; c < cnt; ++c) {
                    const uint rc = uint(group_meta[129u + u_idx * 8u + c]);
                    float acc_l = 0.0f;
                    for (uint blk = lane; blk < num_blocks16; blk += 32u) {
                        const uint2 raw = *reinterpret_cast<device const uint2*>(W_packed + erow * b_row_bytes + ulong(blk) * 8ull);
                        const float sc = float(QWEN4_E4M3_LUT[W_scales[erow * s_row_bytes + ulong(blk)]]);
                        const device bfloat4* xp = reinterpret_cast<device const bfloat4*>(A_act + grain_offset_2d(rc, p.A_stride, blk * 16u));
                        const float d = dot(float4(xp[0]), qwen4_lut_e2m1_x4(ushort(raw.x)))
                                      + dot(float4(xp[1]), qwen4_lut_e2m1_x4(ushort(raw.x >> 16u)))
                                      + dot(float4(xp[2]), qwen4_lut_e2m1_x4(ushort(raw.y)))
                                      + dot(float4(xp[3]), qwen4_lut_e2m1_x4(ushort(raw.y >> 16u)));
                        acc_l = fma(sc, d, acc_l);
                    }
                    const float s = simd_sum(acc_l) * scale2;
                    if (lane == 0u) C_slot_bf16[grain_offset_2d(rc, p.C_stride, n0 + row)] = bfloat(s);
                }
            }
        }
        return;
    }

    // cnt >= 5 && K % 64 == 0: 2 N-slices (8 rows each) x 2-way split-K hardware MMA (6.9 KiB TG -> 4 TGs/core!)
    threadgroup bfloat tg_Ab[2][8 * 72];
    threadgroup bfloat tg_Wb[4][8 * 72];
    const uint n_slice = simd_id >> 1u;
    const uint k_part = simd_id & 1u;
    const uint n_sub = n0 + n_slice * 8u;
    const uint w_r = lane >> 2u, blk_in_t = lane & 3u;
    const bool a_valid = (w_r < cnt);
    const ulong a_row = a_valid ? grain_offset_2d(uint(group_meta[129u + u_idx * 8u + w_r]), p.A_stride, 0u) : 0ull;
    const bool w_valid = ((n_sub + w_r) < p.N);
    const ulong erow = w_valid ? (ulong(eu) * ulong(p.N) + ulong(n_sub + w_r)) : 0ull;
    const ulong w_base = erow * b_row_bytes, s_base = erow * s_row_bytes;
    threadgroup uint4* a_dst = reinterpret_cast<threadgroup uint4*>(&tg_Ab[k_part][w_r * 72u + blk_in_t * 16u]);
    threadgroup bfloat4* w_dst4 = reinterpret_cast<threadgroup bfloat4*>(&tg_Wb[simd_id][w_r * 72u + blk_in_t * 16u]);
    const uint num_k64 = p.K >> 6u;
    const uint k_per_part = (num_k64 + 1u) >> 1u;
    const uint ks = k_part * k_per_part, ke = min(ks + k_per_part, num_k64);
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint b64 = ks; b64 < ke; ++b64) {
        const ulong k0 = ulong(b64) * 64ull;
        if (n_slice == 0u) {
            if (a_valid) {
                const device uint4* asrc = reinterpret_cast<device const uint4*>(A_act + a_row + k0 + ulong(blk_in_t * 16u));
                a_dst[0] = asrc[0]; a_dst[1] = asrc[1];
            } else {
                a_dst[0] = uint4(0u); a_dst[1] = uint4(0u);
            }
        }
        if (w_valid) {
            const uint blk16 = b64 * 4u + blk_in_t;
            const uint2 raw = *reinterpret_cast<device const uint2*>(W_packed + w_base + ulong(blk16) * 8ull);
            const half sc = QWEN4_E4M3_LUT[W_scales[s_base + ulong(blk16)]];
            w_dst4[0] = qwen4_deq_e2m1_x4_bf(ushort(raw.x), sc);
            w_dst4[1] = qwen4_deq_e2m1_x4_bf(ushort(raw.x >> 16u), sc);
            w_dst4[2] = qwen4_deq_e2m1_x4_bf(ushort(raw.y), sc);
            w_dst4[3] = qwen4_deq_e2m1_x4_bf(ushort(raw.y >> 16u), sc);
        } else {
            w_dst4[0] = bfloat4(bfloat(0.0f)); w_dst4[1] = bfloat4(bfloat(0.0f));
            w_dst4[2] = bfloat4(bfloat(0.0f)); w_dst4[3] = bfloat4(bfloat(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        GRAIN_UNROLL_FULL
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_bfloat8x8 ma, mb;
            simdgroup_load(ma, &tg_Ab[k_part][kk], 72u);
            simdgroup_load(mb, &tg_Wb[simd_id][kk], 72u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* tg_C = reinterpret_cast<threadgroup float*>(&tg_Wb[simd_id][0]);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(acc, tg_C, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k_part == 0u) {
        const uint sg0 = n_slice * 2u, sg1 = sg0 + 1u;
        for (uint j = 0u; j < 2u; ++j) {
            const uint idx = j * 32u + lane;
            const uint tok = idx >> 3u, ch = idx & 7u;
            if (tok < cnt && (n_sub + ch) < p.N) {
                const float fv = (reinterpret_cast<threadgroup float*>(&tg_Wb[sg0][0])[idx]
                                + reinterpret_cast<threadgroup float*>(&tg_Wb[sg1][0])[idx]) * scale2;
                const uint r_slot = uint(group_meta[129u + u_idx * 8u + tok]);
                C_slot_bf16[grain_offset_2d(r_slot, p.C_stride, n_sub + ch)] = bfloat(fv);
            }
        }
    }
}

// Deterministic fixed-order top-k expert_w weighted reduce + optional shared_expert gated add -> BF16 [M, H]!
// Poison-safe: skips invalid expert_ids[r] < 0 or >= num_experts cleanly.
// Dispatch: grid = (div_ceil(H, 256), M, 1), tg = (256, 1, 1)
[[kernel]] void qwen4_moe_nvfp4_w2_slot_reduce_bf16(
    device const bfloat* C_slot_bf16 [[buffer(0)]], // [M * top_k, H]
    device const int* expert_ids     [[buffer(1)]], // [M * top_k]
    device const float* expert_w     [[buffer(2)]], // [M * top_k]
    device const bfloat* sh_out      [[buffer(3)]], // [M, H] (optional)
    device const float* sh_gate_raw  [[buffer(4)]], // [M] (optional)
    device bfloat* C_out_bf16        [[buffer(5)]], // [M, H]
    constant Qwen4MoeFusedParams& p  [[buffer(6)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    const uint h = gid.x;
    const uint m = gid.y;
    if (h >= p.N || m >= p.M) return;
    float acc = 0.0f;
    const uint r0 = m * p.top_k;
    for (uint k_i = 0u; k_i < p.top_k; ++k_i) {
        const int e_i = expert_ids[r0 + k_i];
        if (e_i >= 0 && uint(e_i) < p.num_experts) {
            acc = fma(expert_w[r0 + k_i], float(C_slot_bf16[grain_offset_2d(r0 + k_i, p.C_stride, h)]), acc);
        }
    }
    if ((p.flags & 2u) != 0u) {
        const float sg = qwen4_safe_sigmoid_f32(sh_gate_raw[m]);
        acc = fma(sg, float(sh_out[grain_offset_2d(m, p.C_stride, h)]), acc);
    }
    C_out_bf16[grain_offset_2d(m, p.C_stride, h)] = bfloat(acc);
}

// M3.5c Standalone 1-dispatch Hybrid Grouped NVFP4 W2 (down_proj) + expert_w reduce + shared_expert gated add -> BF16 [M, H]!
// Hybrid per-expert dispatch (cnt is 100% uniform across TG!):
//   - cnt == 1..4 (or K % 64 != 0): dedicated zero-branch cnt==1/2/3..4 scalar SIMD GEMV (0 barriers!)
//   - cnt >= 5 && K % 64 == 0: 4-way split-K prescaled hardware simdgroup_bfloat8x8 MMA (K_tile=64, 0 TG barriers in u/K loops!)
// Dispatch: grid = (div_ceil(H, 8), 1, 1), tg = (128, 1, 1)
[[kernel]] void qwen4_moe_nvfp4_w2_reduce_mma_bf16(
    device const bfloat* A_act       [[buffer(0)]], // [M * top_k, K]
    device const uchar* W_packed     [[buffer(1)]], // [E, N, B_stride/2]
    device const uchar* W_scales     [[buffer(2)]], // [E, N, B_scale_stride]
    device const float* W_s2         [[buffer(3)]], // [E]
    device const int* expert_ids     [[buffer(4)]], // [M * top_k]
    device const float* expert_w     [[buffer(5)]], // [M * top_k]
    device const int* group_meta     [[buffer(6)]],
    device const bfloat* sh_out      [[buffer(7)]], // [M, N] (optional)
    device const float* sh_gate_raw  [[buffer(8)]], // [M] (optional)
    device bfloat* C_out_bf16        [[buffer(9)]], // [M, N]
    constant Qwen4MoeFusedParams& p  [[buffer(10)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint n0 = tgid.x * 8u;
    if (n0 >= p.N || p.M == 0u) return;
    const uint n_cnt = min(8u, p.N - n0);
    const bool has_shared = ((p.flags & 2u) != 0u);
    const uint M_lim = min(p.M, 8u);
    const uint num_blocks16 = p.K >> 4u;
    const bool k_ok_mma = ((p.K & 63u) == 0u) && (p.K >= 64u);
    const ulong b_row_bytes = ulong(p.B_stride >> 1u);
    const ulong s_row_bytes = ulong(p.B_scale_stride);

    threadgroup bfloat tg_Ab[4][8 * 72];
    threadgroup bfloat tg_Wb[4][8 * 72];
    threadgroup float  tg_out[64];
    threadgroup int    tg_e[64];
    threadgroup int    tg_cnt[64];
    if (tid < 64u) {
        tg_e[tid] = group_meta[1u + tid];
        tg_cnt[tid] = group_meta[65u + tid];
        tg_out[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint num_u = min(uint(max(0, group_meta[0])), 64u);
    const uint w_r = lane >> 2u;         // 0..7
    const uint blk_in_t = lane & 3u;     // 0..3
    const bool w_valid = (w_r < n_cnt);
    threadgroup bfloat4* a_dst4 = reinterpret_cast<threadgroup bfloat4*>(&tg_Ab[simd_id][w_r * 72u + blk_in_t * 16u]);
    threadgroup bfloat4* w_dst4 = reinterpret_cast<threadgroup bfloat4*>(&tg_Wb[simd_id][w_r * 72u + blk_in_t * 16u]);

    const uint num_k64 = p.K >> 6u;
    const uint k_per_sg = (num_k64 + 3u) >> 2u;
    const uint ks = simd_id * k_per_sg;
    const uint ke = min(ks + k_per_sg, num_k64);
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    bool used_mma = false;

    for (uint u = 0u; u < num_u; ++u) {
        const int e_i = tg_e[u];
        const uint cnt = min(uint(max(0, tg_cnt[u])), 8u);
        if (e_i < 0 || uint(e_i) >= p.num_experts || cnt == 0u) continue;
        const uint eu = uint(e_i);
        const float scale2 = (p.has_s2_table != 0u) ? W_s2[eu] : p.global_scale;

        if (cnt <= 4u || !k_ok_mma) {
            if (cnt == 1u && num_blocks16 == 32u) {
                const uint r0 = uint(group_meta[129u + u * 8u]);
                const uint m0 = uint(group_meta[641u + u * 8u]);
                const float mult0 = expert_w[r0] * scale2;
                const device bfloat4* x0p = reinterpret_cast<device const bfloat4*>(A_act + grain_offset_2d(r0, p.A_stride, lane * 16u));
                const float4 x0 = float4(x0p[0]), x1 = float4(x0p[1]), x2 = float4(x0p[2]), x3 = float4(x0p[3]);
                GRAIN_UNROLL_FULL
                for (uint dr = 0u; dr < 2u; ++dr) {
                    const uint row = simd_id * 2u + dr;
                    if (row >= n_cnt) continue;
                    const ulong erow = ulong(eu) * ulong(p.N) + ulong(n0 + row);
                    const uint2 raw = *reinterpret_cast<device const uint2*>(W_packed + erow * b_row_bytes + ulong(lane) * 8ull);
                    const float sc = float(QWEN4_E4M3_LUT[W_scales[erow * s_row_bytes + ulong(lane)]]);
                    const float d = dot(x0, qwen4_lut_e2m1_x4(ushort(raw.x)))
                                  + dot(x1, qwen4_lut_e2m1_x4(ushort(raw.x >> 16u)))
                                  + dot(x2, qwen4_lut_e2m1_x4(ushort(raw.y)))
                                  + dot(x3, qwen4_lut_e2m1_x4(ushort(raw.y >> 16u)));
                    const float s0 = simd_sum(sc * d);
                    if (lane == 0u) tg_out[m0 * 8u + row] = fma(mult0, s0, tg_out[m0 * 8u + row]);
                }
            } else if (cnt == 2u && num_blocks16 == 32u) {
                const uint r0 = uint(group_meta[129u + u * 8u + 0u]), r1 = uint(group_meta[129u + u * 8u + 1u]);
                const uint m0 = uint(group_meta[641u + u * 8u + 0u]), m1 = uint(group_meta[641u + u * 8u + 1u]);
                const float mult0 = expert_w[r0] * scale2, mult1 = expert_w[r1] * scale2;
                const device bfloat4* x0p = reinterpret_cast<device const bfloat4*>(A_act + grain_offset_2d(r0, p.A_stride, lane * 16u));
                const device bfloat4* x1p = reinterpret_cast<device const bfloat4*>(A_act + grain_offset_2d(r1, p.A_stride, lane * 16u));
                const float4 x0 = float4(x0p[0]), x1 = float4(x0p[1]), x2 = float4(x0p[2]), x3 = float4(x0p[3]);
                const float4 y0 = float4(x1p[0]), y1 = float4(x1p[1]), y2 = float4(x1p[2]), y3 = float4(x1p[3]);
                GRAIN_UNROLL_FULL
                for (uint dr = 0u; dr < 2u; ++dr) {
                    const uint row = simd_id * 2u + dr;
                    if (row >= n_cnt) continue;
                    const ulong erow = ulong(eu) * ulong(p.N) + ulong(n0 + row);
                    const uint2 raw = *reinterpret_cast<device const uint2*>(W_packed + erow * b_row_bytes + ulong(lane) * 8ull);
                    const float sc = float(QWEN4_E4M3_LUT[W_scales[erow * s_row_bytes + ulong(lane)]]);
                    const float4 w0 = qwen4_lut_e2m1_x4(ushort(raw.x)), w1 = qwen4_lut_e2m1_x4(ushort(raw.x >> 16u));
                    const float4 w2 = qwen4_lut_e2m1_x4(ushort(raw.y)), w3 = qwen4_lut_e2m1_x4(ushort(raw.y >> 16u));
                    const float s0 = simd_sum(sc * (dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3)));
                    const float s1 = simd_sum(sc * (dot(y0, w0) + dot(y1, w1) + dot(y2, w2) + dot(y3, w3)));
                    if (lane == 0u) {
                        tg_out[m0 * 8u + row] = fma(mult0, s0, tg_out[m0 * 8u + row]);
                        tg_out[m1 * 8u + row] = fma(mult1, s1, tg_out[m1 * 8u + row]);
                    }
                }
            } else if (cnt <= 4u && num_blocks16 == 32u) {
                const uint r0 = uint(group_meta[129u + u * 8u + 0u]), r1 = uint(group_meta[129u + u * 8u + 1u]), r2 = uint(group_meta[129u + u * 8u + 2u]);
                const uint m0 = uint(group_meta[641u + u * 8u + 0u]), m1 = uint(group_meta[641u + u * 8u + 1u]), m2 = uint(group_meta[641u + u * 8u + 2u]);
                const uint r3 = (cnt > 3u) ? uint(group_meta[129u + u * 8u + 3u]) : 0u;
                const uint m3 = (cnt > 3u) ? uint(group_meta[641u + u * 8u + 3u]) : 0u;
                const float mult0 = expert_w[r0] * scale2, mult1 = expert_w[r1] * scale2, mult2 = expert_w[r2] * scale2;
                const float mult3 = (cnt > 3u) ? (expert_w[r3] * scale2) : 0.0f;
                GRAIN_UNROLL_FULL
                for (uint dr = 0u; dr < 2u; ++dr) {
                    const uint row = simd_id * 2u + dr;
                    if (row >= n_cnt) continue;
                    const ulong erow = ulong(eu) * ulong(p.N) + ulong(n0 + row);
                    const uint2 raw = *reinterpret_cast<device const uint2*>(W_packed + erow * b_row_bytes + ulong(lane) * 8ull);
                    const float sc = float(QWEN4_E4M3_LUT[W_scales[erow * s_row_bytes + ulong(lane)]]);
                    const float4 w0 = qwen4_lut_e2m1_x4(ushort(raw.x)), w1 = qwen4_lut_e2m1_x4(ushort(raw.x >> 16u));
                    const float4 w2 = qwen4_lut_e2m1_x4(ushort(raw.y)), w3 = qwen4_lut_e2m1_x4(ushort(raw.y >> 16u));
                    #define Q4_W2R_C(rc, mc, ml) do { \
                        const device bfloat4* xp = reinterpret_cast<device const bfloat4*>(A_act + grain_offset_2d((rc), p.A_stride, lane * 16u)); \
                        const float s = simd_sum(sc * (dot(float4(xp[0]), w0) + dot(float4(xp[1]), w1) + dot(float4(xp[2]), w2) + dot(float4(xp[3]), w3))); \
                        if (lane == 0u) tg_out[(mc) * 8u + row] = fma((ml), s, tg_out[(mc) * 8u + row]); \
                    } while (0)
                    Q4_W2R_C(r0, m0, mult0); Q4_W2R_C(r1, m1, mult1); Q4_W2R_C(r2, m2, mult2);
                    if (cnt > 3u) Q4_W2R_C(r3, m3, mult3);
                    #undef Q4_W2R_C
                }
            } else {
                // General K != 512 scalar fallback (for tiny synthetic shapes)
                for (uint dr = 0u; dr < 2u; ++dr) {
                    const uint row = simd_id * 2u + dr;
                    if (row >= n_cnt) continue;
                    const ulong erow = ulong(eu) * ulong(p.N) + ulong(n0 + row);
                    for (uint c = 0u; c < cnt; ++c) {
                        const uint r_c = uint(group_meta[129u + u * 8u + c]);
                        const uint m_c = uint(group_meta[641u + u * 8u + c]);
                        const float mult = expert_w[r_c] * scale2;
                        float acc_l = 0.0f;
                        for (uint blk = lane; blk < num_blocks16; blk += 32u) {
                            const uint2 raw = *reinterpret_cast<device const uint2*>(W_packed + erow * b_row_bytes + ulong(blk) * 8ull);
                            const float sc = float(QWEN4_E4M3_LUT[W_scales[erow * s_row_bytes + ulong(blk)]]);
                            const device bfloat4* xp = reinterpret_cast<device const bfloat4*>(A_act + grain_offset_2d(r_c, p.A_stride, blk * 16u));
                            const float d = dot(float4(xp[0]), qwen4_lut_e2m1_x4(ushort(raw.x)))
                                          + dot(float4(xp[1]), qwen4_lut_e2m1_x4(ushort(raw.x >> 16u)))
                                          + dot(float4(xp[2]), qwen4_lut_e2m1_x4(ushort(raw.y)))
                                          + dot(float4(xp[3]), qwen4_lut_e2m1_x4(ushort(raw.y >> 16u)));
                            acc_l = fma(sc, d, acc_l);
                        }
                        const float s = simd_sum(acc_l);
                        if (lane == 0u) tg_out[m_c * 8u + row] = fma(mult, s, tg_out[m_c * 8u + row]);
                    }
                }
            }
            continue;
        }

        // 4-way split-K prescaled hardware simdgroup_bfloat8x8 MMA (cnt >= 5, K % 64 == 0):
        // O(1) tok->slot lookup via group_meta[1153 + u*8 + m], ZERO threadgroup_barriers in u/K loops!
        used_mma = true;
        const int r_mine = group_meta[1153u + u * 8u + w_r];
        const float mult_mine = (r_mine >= 0) ? (expert_w[uint(r_mine)] * scale2) : 0.0f;
        const ulong a_row = (r_mine >= 0) ? grain_offset_2d(uint(r_mine), p.A_stride, 0u) : 0ull;
        const ulong erow = w_valid ? (ulong(eu) * ulong(p.N) + ulong(n0 + w_r)) : 0ull;
        const ulong w_base = erow * b_row_bytes;
        const ulong s_base = erow * s_row_bytes;

        for (uint b64 = ks; b64 < ke; ++b64) {
            const ulong k0 = ulong(b64) * 64ull;
            if (r_mine >= 0) {
                const device bfloat4* asrc4 = reinterpret_cast<device const bfloat4*>(A_act + a_row + k0 + ulong(blk_in_t * 16u));
                a_dst4[0] = bfloat4(float4(asrc4[0]) * mult_mine);
                a_dst4[1] = bfloat4(float4(asrc4[1]) * mult_mine);
                a_dst4[2] = bfloat4(float4(asrc4[2]) * mult_mine);
                a_dst4[3] = bfloat4(float4(asrc4[3]) * mult_mine);
            } else {
                a_dst4[0] = bfloat4(bfloat(0.0f)); a_dst4[1] = bfloat4(bfloat(0.0f));
                a_dst4[2] = bfloat4(bfloat(0.0f)); a_dst4[3] = bfloat4(bfloat(0.0f));
            }
            if (w_valid) {
                const uint blk16 = b64 * 4u + blk_in_t;
                const uint2 raw = *reinterpret_cast<device const uint2*>(W_packed + w_base + ulong(blk16) * 8ull);
                const half sc = QWEN4_E4M3_LUT[W_scales[s_base + ulong(blk16)]];
                w_dst4[0] = qwen4_deq_e2m1_x4_bf(ushort(raw.x), sc);
                w_dst4[1] = qwen4_deq_e2m1_x4_bf(ushort(raw.x >> 16u), sc);
                w_dst4[2] = qwen4_deq_e2m1_x4_bf(ushort(raw.y), sc);
                w_dst4[3] = qwen4_deq_e2m1_x4_bf(ushort(raw.y >> 16u), sc);
            } else {
                w_dst4[0] = bfloat4(bfloat(0.0f)); w_dst4[1] = bfloat4(bfloat(0.0f));
                w_dst4[2] = bfloat4(bfloat(0.0f)); w_dst4[3] = bfloat4(bfloat(0.0f));
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            GRAIN_UNROLL_FULL
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_bfloat8x8 ma, mb;
                simdgroup_load(ma, &tg_Ab[simd_id][kk], 72u);
                simdgroup_load(mb, &tg_Wb[simd_id][kk], 72u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, ma, mb, acc);
            }
        }
    }

    if (used_mma) {
        threadgroup float* tg_C = reinterpret_cast<threadgroup float*>(&tg_Wb[simd_id][0]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(acc, tg_C, 8u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const uint m = tid >> 3u, c = tid & 7u;
        if (m < M_lim && c < n_cnt) {
            float fv = tg_out[tid];
            if (used_mma) {
                fv += reinterpret_cast<threadgroup float*>(&tg_Wb[0][0])[tid]
                    + reinterpret_cast<threadgroup float*>(&tg_Wb[1][0])[tid]
                    + reinterpret_cast<threadgroup float*>(&tg_Wb[2][0])[tid]
                    + reinterpret_cast<threadgroup float*>(&tg_Wb[3][0])[tid];
            }
            if (has_shared) {
                const float sg = qwen4_safe_sigmoid_f32(sh_gate_raw[m]);
                fv = fma(sg, float(sh_out[grain_offset_2d(m, p.C_stride, n0 + c)]), fv);
            }
            C_out_bf16[grain_offset_2d(m, p.C_stride, n0 + c)] = bfloat(fv);
        }
    }
}

// Fused NVFP4 W13 (interleaved gate row 2*i + up row 2*i+1) + SwiGLU -> BF16 [M*top_k, I].
// Uses constant-cache LUTs, factors E4M3 scale ONCE per 16 weights, reads A ONCE for gate+up!
// Zero stack spill scalar registers for grouped 2 <= M <= 8!
// Dispatch: grid = (div_ceil(I, 4), M * top_k, 1), tg = (128, 1, 1)
[[kernel]] void qwen4_moe_nvfp4_w13_swiglu_bf16(
    device const bfloat* A           [[buffer(0)]],
    device const uchar* W_packed     [[buffer(1)]],
    device const uchar* W_scales     [[buffer(2)]],
    device const float* W_s2         [[buffer(3)]], // [E, 2] (gate, up)
    device const int* expert_ids     [[buffer(4)]],
    device const int* group_meta     [[buffer(5)]],
    device bfloat* C_act_bf16        [[buffer(6)]],
    constant Qwen4MoeFusedParams& p  [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint i = tgid.x * 4u + simd_id;
    const uint row_idx = tgid.y;
    const uint total_rows = p.M * p.top_k;
    if (i >= p.N || row_idx >= total_rows) return;

    const bool use_groups = ((p.flags & 1u) != 0u);
    const uint num_blocks16 = p.K >> 4u;
    const ulong b_row_bytes = ulong(p.B_stride >> 1u);
    const ulong s_row_bytes = ulong(p.B_scale_stride);

    if (use_groups) {
        const uint num_u = uint(max(0, group_meta[0]));
        if (row_idx >= num_u) return;
        const int e_i = group_meta[1u + row_idx];
        const uint cnt = min(uint(max(0, group_meta[65u + row_idx])), 8u);
        if (e_i < 0 || uint(e_i) >= p.num_experts || cnt == 0u) return;

        const uint eu = uint(e_i);
        const float s2_g = (p.has_s2_table != 0u) ? W_s2[eu * 2u + 0u] : p.global_scale;
        const float s2_u = (p.has_s2_table != 0u) ? W_s2[eu * 2u + 1u] : p.global_scale;

        const ulong erow_g = ulong(eu) * ulong(2u * p.N) + ulong(2u * i);
        const ulong erow_u = erow_g + 1ull;
        const ulong bg_base = erow_g * b_row_bytes;
        const ulong bu_base = erow_u * b_row_bytes;
        const ulong sg_base = erow_g * s_row_bytes;
        const ulong su_base = erow_u * s_row_bytes;

        if (cnt == 1u) {
            const uint r = uint(group_meta[129u + row_idx * 8u]);
            const uint m = uint(group_meta[641u + row_idx * 8u]);
            const device bfloat* a_row = A + grain_offset_2d(m, p.A_stride, 0u);
            float g_acc = 0.0f;
            float u_acc = 0.0f;
            for (uint blk = lane; blk < num_blocks16; blk += 32u) {
                const uint2 rg = *reinterpret_cast<device const uint2*>(W_packed + bg_base + ulong(blk) * 8ull);
                const uint2 ru = *reinterpret_cast<device const uint2*>(W_packed + bu_base + ulong(blk) * 8ull);
                const float sc_g = float(QWEN4_E4M3_LUT[W_scales[sg_base + ulong(blk)]]);
                const float sc_u = float(QWEN4_E4M3_LUT[W_scales[su_base + ulong(blk)]]);
                const device bfloat4* x4 = reinterpret_cast<device const bfloat4*>(a_row + ulong(blk) * 16ull);
                const float4 x0 = float4(x4[0]), x1 = float4(x4[1]), x2 = float4(x4[2]), x3 = float4(x4[3]);
                const float dg = dot(x0, qwen4_lut_e2m1_x4(ushort(rg.x)))
                               + dot(x1, qwen4_lut_e2m1_x4(ushort(rg.x >> 16u)))
                               + dot(x2, qwen4_lut_e2m1_x4(ushort(rg.y)))
                               + dot(x3, qwen4_lut_e2m1_x4(ushort(rg.y >> 16u)));
                const float du = dot(x0, qwen4_lut_e2m1_x4(ushort(ru.x)))
                               + dot(x1, qwen4_lut_e2m1_x4(ushort(ru.x >> 16u)))
                               + dot(x2, qwen4_lut_e2m1_x4(ushort(ru.y)))
                               + dot(x3, qwen4_lut_e2m1_x4(ushort(ru.y >> 16u)));
                g_acc = fma(sc_g, dg, g_acc);
                u_acc = fma(sc_u, du, u_acc);
            }
            const float g_val = simd_sum(g_acc) * s2_g;
            const float u_val = simd_sum(u_acc) * s2_u;
            if (lane == 0u) {
                C_act_bf16[grain_offset_2d(r, p.C_stride, i)] = bfloat((g_val * qwen4_safe_sigmoid_f32(g_val)) * u_val);
            }
            return;
        }

        const uint r0 = uint(group_meta[129u + row_idx * 8u + 0u]);
        const uint r1 = uint(group_meta[129u + row_idx * 8u + 1u]);
        const uint r2 = (cnt > 2u) ? uint(group_meta[129u + row_idx * 8u + 2u]) : 0u;
        const uint r3 = (cnt > 3u) ? uint(group_meta[129u + row_idx * 8u + 3u]) : 0u;
        const uint r4 = (cnt > 4u) ? uint(group_meta[129u + row_idx * 8u + 4u]) : 0u;
        const uint r5 = (cnt > 5u) ? uint(group_meta[129u + row_idx * 8u + 5u]) : 0u;
        const uint r6 = (cnt > 6u) ? uint(group_meta[129u + row_idx * 8u + 6u]) : 0u;
        const uint r7 = (cnt > 7u) ? uint(group_meta[129u + row_idx * 8u + 7u]) : 0u;

        const device bfloat* a0 = A + grain_offset_2d(uint(group_meta[641u + row_idx * 8u + 0u]), p.A_stride, 0u);
        const device bfloat* a1 = A + grain_offset_2d(uint(group_meta[641u + row_idx * 8u + 1u]), p.A_stride, 0u);
        const device bfloat* a2 = (cnt > 2u) ? (A + grain_offset_2d(uint(group_meta[641u + row_idx * 8u + 2u]), p.A_stride, 0u)) : a0;
        const device bfloat* a3 = (cnt > 3u) ? (A + grain_offset_2d(uint(group_meta[641u + row_idx * 8u + 3u]), p.A_stride, 0u)) : a0;
        const device bfloat* a4 = (cnt > 4u) ? (A + grain_offset_2d(uint(group_meta[641u + row_idx * 8u + 4u]), p.A_stride, 0u)) : a0;
        const device bfloat* a5 = (cnt > 5u) ? (A + grain_offset_2d(uint(group_meta[641u + row_idx * 8u + 5u]), p.A_stride, 0u)) : a0;
        const device bfloat* a6 = (cnt > 6u) ? (A + grain_offset_2d(uint(group_meta[641u + row_idx * 8u + 6u]), p.A_stride, 0u)) : a0;
        const device bfloat* a7 = (cnt > 7u) ? (A + grain_offset_2d(uint(group_meta[641u + row_idx * 8u + 7u]), p.A_stride, 0u)) : a0;

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f, u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;

        for (uint blk = lane; blk < num_blocks16; blk += 32u) {
            const uint2 rg = *reinterpret_cast<device const uint2*>(W_packed + bg_base + ulong(blk) * 8ull);
            const uint2 ru = *reinterpret_cast<device const uint2*>(W_packed + bu_base + ulong(blk) * 8ull);
            const float sc_g = float(QWEN4_E4M3_LUT[W_scales[sg_base + ulong(blk)]]);
            const float sc_u = float(QWEN4_E4M3_LUT[W_scales[su_base + ulong(blk)]]);
            const float4 wg0 = qwen4_lut_e2m1_x4(ushort(rg.x));
            const float4 wg1 = qwen4_lut_e2m1_x4(ushort(rg.x >> 16u));
            const float4 wg2 = qwen4_lut_e2m1_x4(ushort(rg.y));
            const float4 wg3 = qwen4_lut_e2m1_x4(ushort(rg.y >> 16u));
            const float4 wu0 = qwen4_lut_e2m1_x4(ushort(ru.x));
            const float4 wu1 = qwen4_lut_e2m1_x4(ushort(ru.x >> 16u));
            const float4 wu2 = qwen4_lut_e2m1_x4(ushort(ru.y));
            const float4 wu3 = qwen4_lut_e2m1_x4(ushort(ru.y >> 16u));
            const ulong k_off = ulong(blk) * 16ull;

            #define Q4_ACC_W13(ap, ga_v, ua_v) do { \
                const device bfloat4* x4 = reinterpret_cast<device const bfloat4*>((ap) + k_off); \
                const float4 x0 = float4(x4[0]), x1 = float4(x4[1]), x2 = float4(x4[2]), x3 = float4(x4[3]); \
                (ga_v) = fma(sc_g, dot(x0, wg0) + dot(x1, wg1) + dot(x2, wg2) + dot(x3, wg3), (ga_v)); \
                (ua_v) = fma(sc_u, dot(x0, wu0) + dot(x1, wu1) + dot(x2, wu2) + dot(x3, wu3), (ua_v)); \
            } while (0)

            Q4_ACC_W13(a0, g0, u0);
            Q4_ACC_W13(a1, g1, u1);
            if (cnt > 2u) Q4_ACC_W13(a2, g2, u2);
            if (cnt > 3u) Q4_ACC_W13(a3, g3, u3);
            if (cnt > 4u) Q4_ACC_W13(a4, g4, u4);
            if (cnt > 5u) Q4_ACC_W13(a5, g5, u5);
            if (cnt > 6u) Q4_ACC_W13(a6, g6, u6);
            if (cnt > 7u) Q4_ACC_W13(a7, g7, u7);
            #undef Q4_ACC_W13
        }
        #define Q4_EMIT_W13(r_dst, ga_v, ua_v) do { \
            const float gv = simd_sum(ga_v) * s2_g; \
            const float uv = simd_sum(ua_v) * s2_u; \
            if (lane == 0u) C_act_bf16[grain_offset_2d((r_dst), p.C_stride, i)] = bfloat((gv * qwen4_safe_sigmoid_f32(gv)) * uv); \
        } while (0)
        Q4_EMIT_W13(r0, g0, u0);
        Q4_EMIT_W13(r1, g1, u1);
        if (cnt > 2u) Q4_EMIT_W13(r2, g2, u2);
        if (cnt > 3u) Q4_EMIT_W13(r3, g3, u3);
        if (cnt > 4u) Q4_EMIT_W13(r4, g4, u4);
        if (cnt > 5u) Q4_EMIT_W13(r5, g5, u5);
        if (cnt > 6u) Q4_EMIT_W13(r6, g6, u6);
        if (cnt > 7u) Q4_EMIT_W13(r7, g7, u7);
        #undef Q4_EMIT_W13
        return;
    }

    const int e_i = expert_ids[row_idx];
    const uint m = row_idx / p.top_k;
    if (e_i < 0 || uint(e_i) >= p.num_experts) {
        if (lane == 0u) C_act_bf16[grain_offset_2d(row_idx, p.C_stride, i)] = bfloat(0.0f);
        return;
    }
    const uint eu = uint(e_i);
    const float s2_g = (p.has_s2_table != 0u) ? W_s2[eu * 2u + 0u] : p.global_scale;
    const float s2_u = (p.has_s2_table != 0u) ? W_s2[eu * 2u + 1u] : p.global_scale;
    const ulong erow_g = ulong(eu) * ulong(2u * p.N) + ulong(2u * i);
    const ulong erow_u = erow_g + 1ull;
    const ulong bg_base = erow_g * b_row_bytes;
    const ulong bu_base = erow_u * b_row_bytes;
    const ulong sg_base = erow_g * s_row_bytes;
    const ulong su_base = erow_u * s_row_bytes;
    const device bfloat* a_row = A + grain_offset_2d(m, p.A_stride, 0u);

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (uint blk = lane; blk < num_blocks16; blk += 32u) {
        const uint2 rg = *reinterpret_cast<device const uint2*>(W_packed + bg_base + ulong(blk) * 8ull);
        const uint2 ru = *reinterpret_cast<device const uint2*>(W_packed + bu_base + ulong(blk) * 8ull);
        const float sc_g = float(QWEN4_E4M3_LUT[W_scales[sg_base + ulong(blk)]]);
        const float sc_u = float(QWEN4_E4M3_LUT[W_scales[su_base + ulong(blk)]]);
        const device bfloat4* x4 = reinterpret_cast<device const bfloat4*>(a_row + ulong(blk) * 16ull);
        const float4 x0 = float4(x4[0]), x1 = float4(x4[1]), x2 = float4(x4[2]), x3 = float4(x4[3]);
        const float dg = dot(x0, qwen4_lut_e2m1_x4(ushort(rg.x)))
                       + dot(x1, qwen4_lut_e2m1_x4(ushort(rg.x >> 16u)))
                       + dot(x2, qwen4_lut_e2m1_x4(ushort(rg.y)))
                       + dot(x3, qwen4_lut_e2m1_x4(ushort(rg.y >> 16u)));
        const float du = dot(x0, qwen4_lut_e2m1_x4(ushort(ru.x)))
                       + dot(x1, qwen4_lut_e2m1_x4(ushort(ru.x >> 16u)))
                       + dot(x2, qwen4_lut_e2m1_x4(ushort(ru.y)))
                       + dot(x3, qwen4_lut_e2m1_x4(ushort(ru.y >> 16u)));
        g_acc = fma(sc_g, dg, g_acc);
        u_acc = fma(sc_u, du, u_acc);
    }
    const float g_val = simd_sum(g_acc) * s2_g;
    const float u_val = simd_sum(u_acc) * s2_u;
    if (lane == 0u) {
        C_act_bf16[grain_offset_2d(row_idx, p.C_stride, i)] = bfloat((g_val * qwen4_safe_sigmoid_f32(g_val)) * u_val);
    }
}

// Fused NVFP4 W2 (down_proj) + expert_w multiply + top_k sum + optional shared_expert gated add -> BF16 [M, H]!
// CRITICAL K=512 FIX: 32 lanes x 16 weights = 512 = 100% SIMD occupancy (283+ GB/s on M5 Pro!).
// Uses 2 simdgroups/TG (64 threads) for optimal occupancy & low register pressure.
// Dispatch: grid = (div_ceil(H, 2), use_groups ? 1 : M, 1), tg = (64, 1, 1)
[[kernel]] void qwen4_moe_nvfp4_w2_reduce_bf16(
    device const bfloat* A_act       [[buffer(0)]], // [M * top_k, K]
    device const uchar* W_packed     [[buffer(1)]], // [E, N, B_stride/2]
    device const uchar* W_scales     [[buffer(2)]], // [E, N, B_scale_stride]
    device const float* W_s2         [[buffer(3)]], // [E]
    device const int* expert_ids     [[buffer(4)]], // [M * top_k]
    device const float* expert_w     [[buffer(5)]], // [M * top_k]
    device const int* group_meta     [[buffer(6)]],
    device const bfloat* sh_out      [[buffer(7)]], // [M, N] (optional)
    device const float* sh_gate_raw  [[buffer(8)]], // [M] (optional)
    device bfloat* C_out_bf16        [[buffer(9)]], // [M, N]
    constant Qwen4MoeFusedParams& p  [[buffer(10)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint n = tgid.x * 2u + simd_id;
    if (n >= p.N || p.M == 0u) return;

    const bool use_groups = ((p.flags & 1u) != 0u);
    const bool has_shared = ((p.flags & 2u) != 0u);
    const uint num_blocks16 = p.K >> 4u;
    const ulong b_row_bytes = ulong(p.B_stride >> 1u);
    const ulong s_row_bytes = ulong(p.B_scale_stride);

    if (use_groups) {
        threadgroup int tg_e[64];
        threadgroup int tg_cnt[64];
        if (tid < 64u) {
            tg_e[tid] = group_meta[1u + tid];
            tg_cnt[tid] = group_meta[65u + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint M_lim = min(p.M, 8u);
        const uint num_u = min(uint(max(0, group_meta[0])), 64u);
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        float t4 = 0.0f, t5 = 0.0f, t6 = 0.0f, t7 = 0.0f;

        if (num_blocks16 == 32u) {
            for (uint u = 0u; u < num_u; ++u) {
                const int e_i = tg_e[u];
                const uint cnt = min(uint(max(0, tg_cnt[u])), 8u);
                if (e_i < 0 || uint(e_i) >= p.num_experts || cnt == 0u) continue;
                const uint eu = uint(e_i);
                const float scale2 = (p.has_s2_table != 0u) ? W_s2[eu] : p.global_scale;
                const ulong erow = ulong(eu) * ulong(p.N) + ulong(n);
                const uint2 raw = *reinterpret_cast<device const uint2*>(
                    W_packed + erow * b_row_bytes + ulong(lane) * 8ull);
                const float sc = float(QWEN4_E4M3_LUT[W_scales[erow * s_row_bytes + ulong(lane)]]) * scale2;
                const float4 w0 = qwen4_lut_e2m1_x4(ushort(raw.x));
                const float4 w1 = qwen4_lut_e2m1_x4(ushort(raw.x >> 16u));
                const float4 w2 = qwen4_lut_e2m1_x4(ushort(raw.y));
                const float4 w3 = qwen4_lut_e2m1_x4(ushort(raw.y >> 16u));

                for (uint c = 0u; c < cnt; ++c) {
                    const uint r = uint(group_meta[129u + u * 8u + c]);
                    const uint m = uint(group_meta[641u + u * 8u + c]);
                    const float mult = expert_w[r] * sc;
                    const device bfloat4* x4 = reinterpret_cast<device const bfloat4*>(
                        A_act + grain_offset_2d(r, p.A_stride, lane * 16u));
                    const float d = dot(float4(x4[0]), w0)
                                  + dot(float4(x4[1]), w1)
                                  + dot(float4(x4[2]), w2)
                                  + dot(float4(x4[3]), w3);
                    const float contrib = mult * d;
                    if (m == 0u) t0 += contrib;
                    else if (m == 1u) t1 += contrib;
                    else if (m == 2u) t2 += contrib;
                    else if (m == 3u) t3 += contrib;
                    else if (m == 4u) t4 += contrib;
                    else if (m == 5u) t5 += contrib;
                    else if (m == 6u) t6 += contrib;
                    else t7 += contrib;
                }
            }
        } else {
            for (uint u = 0u; u < num_u; ++u) {
                const int e_i = tg_e[u];
                const uint cnt = min(uint(max(0, tg_cnt[u])), 8u);
                if (e_i < 0 || uint(e_i) >= p.num_experts || cnt == 0u) continue;
                const uint eu = uint(e_i);
                const float scale2 = (p.has_s2_table != 0u) ? W_s2[eu] : p.global_scale;
                const ulong erow = ulong(eu) * ulong(p.N) + ulong(n);
                for (uint blk = lane; blk < num_blocks16; blk += 32u) {
                    const uint2 raw = *reinterpret_cast<device const uint2*>(
                        W_packed + erow * b_row_bytes + ulong(blk) * 8ull);
                    const float sc = float(QWEN4_E4M3_LUT[W_scales[erow * s_row_bytes + ulong(blk)]]) * scale2;
                    const float4 w0 = qwen4_lut_e2m1_x4(ushort(raw.x));
                    const float4 w1 = qwen4_lut_e2m1_x4(ushort(raw.x >> 16u));
                    const float4 w2 = qwen4_lut_e2m1_x4(ushort(raw.y));
                    const float4 w3 = qwen4_lut_e2m1_x4(ushort(raw.y >> 16u));
                    for (uint c = 0u; c < cnt; ++c) {
                        const uint r = uint(group_meta[129u + u * 8u + c]);
                        const uint m = uint(group_meta[641u + u * 8u + c]);
                        const float mult = expert_w[r] * sc;
                        const device bfloat4* x4 = reinterpret_cast<device const bfloat4*>(
                            A_act + grain_offset_2d(r, p.A_stride, blk * 16u));
                        const float d = dot(float4(x4[0]), w0)
                                      + dot(float4(x4[1]), w1)
                                      + dot(float4(x4[2]), w2)
                                      + dot(float4(x4[3]), w3);
                        const float contrib = mult * d;
                        if (m == 0u) t0 += contrib;
                        else if (m == 1u) t1 += contrib;
                        else if (m == 2u) t2 += contrib;
                        else if (m == 3u) t3 += contrib;
                        else if (m == 4u) t4 += contrib;
                        else if (m == 5u) t5 += contrib;
                        else if (m == 6u) t6 += contrib;
                        else t7 += contrib;
                    }
                }
            }
        }

        const float r0 = simd_sum(t0);
        const float r1 = (M_lim > 1u) ? simd_sum(t1) : 0.0f;
        const float r2 = (M_lim > 2u) ? simd_sum(t2) : 0.0f;
        const float r3 = (M_lim > 3u) ? simd_sum(t3) : 0.0f;
        const float r4 = (M_lim > 4u) ? simd_sum(t4) : 0.0f;
        const float r5 = (M_lim > 5u) ? simd_sum(t5) : 0.0f;
        const float r6 = (M_lim > 6u) ? simd_sum(t6) : 0.0f;
        const float r7 = (M_lim > 7u) ? simd_sum(t7) : 0.0f;
        if (lane == 0u) {
            const float vals[8] = {r0, r1, r2, r3, r4, r5, r6, r7};
            for (uint m = 0u; m < M_lim; ++m) {
                float fv = vals[m];
                if (has_shared) {
                    const float sg = qwen4_safe_sigmoid_f32(sh_gate_raw[m]);
                    fv = fma(sg, float(sh_out[grain_offset_2d(m, p.C_stride, n)]), fv);
                }
                C_out_bf16[grain_offset_2d(m, p.C_stride, n)] = bfloat(fv);
            }
        }
        return;
    }

    const uint m = tgid.y;
    if (m >= p.M) return;
    float total_lane = 0.0f;
    if (num_blocks16 == 32u) {
        for (uint k_i = 0u; k_i < p.top_k; ++k_i) {
            const uint r = m * p.top_k + k_i;
            const int e_i = expert_ids[r];
            if (e_i < 0 || uint(e_i) >= p.num_experts) continue;
            const uint eu = uint(e_i);
            const float scale2 = (p.has_s2_table != 0u) ? W_s2[eu] : p.global_scale;
            const float ew_s2 = expert_w[r] * scale2;
            const ulong erow = ulong(eu) * ulong(p.N) + ulong(n);
            const uint2 raw = *reinterpret_cast<device const uint2*>(
                W_packed + erow * b_row_bytes + ulong(lane) * 8ull);
            const float sc = float(QWEN4_E4M3_LUT[W_scales[erow * s_row_bytes + ulong(lane)]]);
            const device bfloat4* x4 = reinterpret_cast<device const bfloat4*>(
                A_act + grain_offset_2d(r, p.A_stride, lane * 16u));
            const float d = dot(float4(x4[0]), qwen4_lut_e2m1_x4(ushort(raw.x)))
                          + dot(float4(x4[1]), qwen4_lut_e2m1_x4(ushort(raw.x >> 16u)))
                          + dot(float4(x4[2]), qwen4_lut_e2m1_x4(ushort(raw.y)))
                          + dot(float4(x4[3]), qwen4_lut_e2m1_x4(ushort(raw.y >> 16u)));
            total_lane = fma(ew_s2 * sc, d, total_lane);
        }
    } else {
        for (uint k_i = 0u; k_i < p.top_k; ++k_i) {
            const uint r = m * p.top_k + k_i;
            const int e_i = expert_ids[r];
            if (e_i < 0 || uint(e_i) >= p.num_experts) continue;
            const uint eu = uint(e_i);
            const float scale2 = (p.has_s2_table != 0u) ? W_s2[eu] : p.global_scale;
            const float ew_s2 = expert_w[r] * scale2;
            const ulong erow = ulong(eu) * ulong(p.N) + ulong(n);
            float e_lane = 0.0f;
            for (uint blk = lane; blk < num_blocks16; blk += 32u) {
                const uint2 raw = *reinterpret_cast<device const uint2*>(
                    W_packed + erow * b_row_bytes + ulong(blk) * 8ull);
                const float sc = float(QWEN4_E4M3_LUT[W_scales[erow * s_row_bytes + ulong(blk)]]);
                const device bfloat4* x4 = reinterpret_cast<device const bfloat4*>(
                    A_act + grain_offset_2d(r, p.A_stride, blk * 16u));
                const float d = dot(float4(x4[0]), qwen4_lut_e2m1_x4(ushort(raw.x)))
                              + dot(float4(x4[1]), qwen4_lut_e2m1_x4(ushort(raw.x >> 16u)))
                              + dot(float4(x4[2]), qwen4_lut_e2m1_x4(ushort(raw.y)))
                              + dot(float4(x4[3]), qwen4_lut_e2m1_x4(ushort(raw.y >> 16u)));
                e_lane = fma(sc, d, e_lane);
            }
            total_lane = fma(ew_s2, e_lane, total_lane);
        }
    }
    float res = simd_sum(total_lane);
    if (lane == 0u) {
        if (has_shared) {
            const float sg = qwen4_safe_sigmoid_f32(sh_gate_raw[m]);
            res = fma(sg, float(sh_out[grain_offset_2d(m, p.C_stride, n)]), res);
        }
        C_out_bf16[grain_offset_2d(m, p.C_stride, n)] = bfloat(res);
    }
}

// ===========================================================================
// Exact Real Qwen4 Dynamic 4-Stream HyperConnection Kernels (hyperconnection.py)
// ===========================================================================

// Grouped per-stream RMSNorm: normed[m, s, h] = bfloat(streams[m, s, h] * rsqrt(mean_h(x^2) + eps) * gain[s*H + h])
// Note: `gain` is stored as FP32 `(1.0 + hc_norm.weight)` matching Gemma zero-centered RMSNorm.
// Dispatch: grid = (S, M, 1), tg = (256, 1, 1)
[[kernel]] void qwen4_hc_grouped_rmsnorm_bf16(
    device const bfloat* streams     [[buffer(0)]],
    device const float* gain         [[buffer(1)]],
    device bfloat* normed_out        [[buffer(2)]],
    constant Qwen4HcDynamicParams& p [[buffer(3)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint s = tgid.x;
    const uint m = tgid.y;
    if (m >= p.M || s >= p.S || p.H == 0u) return;
    const ulong base = (ulong(m) * ulong(p.S) + ulong(s)) * ulong(p.H);
    const ulong g_base = ulong(s) * ulong(p.H);

    threadgroup float tg_max[8];
    threadgroup float tg_sq[8];
    threadgroup float tg_inv_rms;

    float lmax = 0.0f;
    for (uint h = tid; h < p.H; h += 256u) {
        lmax = max(lmax, fabs(float(streams[base + h])));
    }
    const float smax = simd_max(lmax);
    if (lane == 0u) tg_max[simd_id] = smax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        const float v = (lane < 8u) ? tg_max[lane] : 0.0f;
        const float m_all = simd_max(v);
        if (lane == 0u) tg_max[0] = m_all;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float amax = tg_max[0];
    const float inv_a = (amax > 0.0f && isfinite(amax)) ? (1.0f / amax) : 0.0f;
    float lsq = 0.0f;
    for (uint h = tid; h < p.H; h += 256u) {
        const float xs = float(streams[base + h]) * inv_a;
        lsq = fma(xs, xs, lsq);
    }
    const float ssq = simd_sum(lsq);
    if (lane == 0u) tg_sq[simd_id] = ssq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        const float v = (lane < 8u) ? tg_sq[lane] : 0.0f;
        const float tsq = simd_sum(v);
        if (lane == 0u) {
            tg_inv_rms = (amax > 0.0f && isfinite(amax))
                ? (inv_a * rsqrt(tsq / float(p.H) + p.eps * (inv_a * inv_a)))
                : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = tg_inv_rms;
    for (uint h = tid; h < p.H; h += 256u) {
        normed_out[base + h] = bfloat(float(streams[base + h]) * inv_rms * gain[g_base + h]);
    }
}

// HC scaled SiLU: bottleneck[m, l] = bfloat(silu(proj_down[m, l] / S))
// Dispatch: grid = (div_ceil(L, 256), M, 1), tg = (256, 1, 1)
[[kernel]] void qwen4_hc_scaled_silu_bf16(
    device const bfloat* proj_down   [[buffer(0)]],
    device bfloat* bottleneck        [[buffer(1)]],
    constant Qwen4HcDynamicParams& p [[buffer(2)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    const uint l = gid.x;
    const uint m = gid.y;
    if (m >= p.M || l >= p.L || p.S == 0u) return;
    const ulong off = grain_offset_2d(m, p.L, l);
    const float x = float(proj_down[off]) / float(p.S);
    bottleneck[off] = bfloat(x * qwen4_safe_sigmoid_f32(x));
}

// HC gate-mean: block_input[m, h] = bfloat(mean_s(sigmoid(gate_logits[m, s, h]) * normed[m, s, h]))
// Dispatch: grid = (div_ceil(H, 256), M, 1), tg = (256, 1, 1)
[[kernel]] void qwen4_hc_gate_mean_bf16(
    device const bfloat* normed      [[buffer(0)]],
    device const bfloat* gate_logits [[buffer(1)]],
    device bfloat* block_input       [[buffer(2)]],
    constant Qwen4HcDynamicParams& p [[buffer(3)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    const uint h = gid.x;
    const uint m = gid.y;
    if (m >= p.M || h >= p.H || p.S == 0u) return;
    const ulong base = ulong(m) * ulong(p.S) * ulong(p.H) + ulong(h);
    float acc = 0.0f;
    for (uint s = 0u; s < p.S; ++s) {
        const ulong idx = base + ulong(s) * ulong(p.H);
        const float g = qwen4_safe_sigmoid_f32(float(gate_logits[idx]));
        acc = fma(g, float(normed[idx]), acc);
    }
    block_input[grain_offset_2d(m, p.H, h)] = bfloat(acc / float(p.S));
}

// HC residual combine: streams[m, s, h] += block_out[m, h] * (2.0 * sigmoid(inj_logits[m, s] / S))
// Dispatch: grid = (div_ceil(H, 256), M, 1), tg = (256, 1, 1)
[[kernel]] void qwen4_hc_combine_bf16(
    device bfloat* streams           [[buffer(0)]],
    device const bfloat* block_out   [[buffer(1)]],
    device const float* inj_logits   [[buffer(2)]],
    constant Qwen4HcDynamicParams& p [[buffer(3)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    const uint h = gid.x;
    const uint m = gid.y;
    if (m >= p.M || h >= p.H || p.S == 0u) return;
    const float bo = float(block_out[grain_offset_2d(m, p.H, h)]);
    const ulong base = ulong(m) * ulong(p.S) * ulong(p.H) + ulong(h);
    const ulong inj_base = ulong(m) * ulong(p.S);
    const float inv_s = 1.0f / float(p.S);
    for (uint s = 0u; s < p.S; ++s) {
        const float scale = 2.0f * qwen4_safe_sigmoid_f32(inj_logits[inj_base + s] * inv_s);
        const ulong idx = base + ulong(s) * ulong(p.H);
        streams[idx] = bfloat(fma(bo, scale, float(streams[idx])));
    }
}

// M3.5 Fused HC residual combine + next HC grouped per-stream RMSNorm (matches Hyperflare combine_norm_runtime!).
// Dispatch: grid = (S, M, 1), tg = (256, 1, 1)
[[kernel]] void qwen4_hc_combine_rmsnorm_bf16(
    device bfloat* streams           [[buffer(0)]],
    device const bfloat* block_out   [[buffer(1)]],
    device const float* inj_logits   [[buffer(2)]],
    device const float* next_gain    [[buffer(3)]],
    device bfloat* normed_out        [[buffer(4)]],
    constant Qwen4HcDynamicParams& p [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint s = tgid.x;
    const uint m = tgid.y;
    if (m >= p.M || s >= p.S || p.H == 0u) return;
    const ulong base = (ulong(m) * ulong(p.S) + ulong(s)) * ulong(p.H);
    const ulong bo_base = ulong(m) * ulong(p.H);
    const ulong g_base = ulong(s) * ulong(p.H);
    const float scale = 2.0f * qwen4_safe_sigmoid_f32(inj_logits[ulong(m) * ulong(p.S) + ulong(s)] / float(p.S));

    threadgroup float tg_max[8];
    threadgroup float tg_sq[8];
    threadgroup float tg_inv_rms;

    float lmax = 0.0f;
    for (uint h = tid; h < p.H; h += 256u) {
        const bfloat xn = bfloat(fma(float(block_out[bo_base + h]), scale, float(streams[base + h])));
        streams[base + h] = xn;
        lmax = max(lmax, fabs(float(xn)));
    }
    const float smax = simd_max(lmax);
    if (lane == 0u) tg_max[simd_id] = smax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        const float v = (lane < 8u) ? tg_max[lane] : 0.0f;
        const float m_all = simd_max(v);
        if (lane == 0u) tg_max[0] = m_all;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float amax = tg_max[0];
    const float inv_a = (amax > 0.0f && isfinite(amax)) ? (1.0f / amax) : 0.0f;
    float lsq = 0.0f;
    for (uint h = tid; h < p.H; h += 256u) {
        const float xs = float(streams[base + h]) * inv_a;
        lsq = fma(xs, xs, lsq);
    }
    const float ssq = simd_sum(lsq);
    if (lane == 0u) tg_sq[simd_id] = ssq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        const float v = (lane < 8u) ? tg_sq[lane] : 0.0f;
        const float tsq = simd_sum(v);
        if (lane == 0u) {
            tg_inv_rms = (amax > 0.0f && isfinite(amax))
                ? (inv_a * rsqrt(tsq / float(p.H) + p.eps * (inv_a * inv_a)))
                : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = tg_inv_rms;
    for (uint h = tid; h < p.H; h += 256u) {
        normed_out[base + h] = bfloat(float(streams[base + h]) * inv_rms * next_gain[g_base + h]);
    }
}

// M3.5b Turbo Fused HC down_proj + scaled SiLU + optional block_inject_weight (3 dispatches -> 1!).
// Zero-TG-memory fast M=1 (or small-M legacy) GEMV kernel -> 0 B static threadgroup memory, max occupancy!
// p._pad0 == 1 => compute inject logits for rows [L..L+S).
// Dispatch: grid = (div_ceil(L + (has_inject ? S : 0), 4), div_ceil(M, 8), 1), tg = (128, 1, 1)
[[kernel]] void qwen4_hc_down_silu_inject_bf16(
    device const bfloat* hc_normed   [[buffer(0)]], // [M, S*H]
    device const bfloat* W_down      [[buffer(1)]], // [L, S*H]
    device const bfloat* W_inject    [[buffer(2)]], // [S, S*H]
    device bfloat* bottleneck_out    [[buffer(3)]], // [M, L]
    device float* inj_logits_out     [[buffer(4)]], // [M, S]
    constant Qwen4HcDynamicParams& p [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint m0 = tgid.y * 8u;
    const bool has_inj = (p._pad0 != 0u);
    if (m0 >= p.M || p.S == 0u) return;
    const uint m_cnt = min(8u, p.M - m0);
    const uint K = p.S * p.H;

    const uint n = tgid.x * 4u + simd_id;
    const uint total_n = p.L + (has_inj ? p.S : 0u);
    if (n >= total_n) return;

    const bool is_inj = (n >= p.L);
    const uint local_n = is_inj ? (n - p.L) : n;
    device const bfloat* B_ptr = is_inj ? W_inject : W_down;
    const ulong b_row = ulong(local_n) * ulong(K);
    const uint nvec8 = K >> 3u;
    const uint stride4 = K >> 2u;
    const device bfloat4* b4 = reinterpret_cast<device const bfloat4*>(B_ptr + b_row);
    const device bfloat4* a4_base = reinterpret_cast<device const bfloat4*>(hc_normed + grain_offset_2d(m0, K, 0u));

    if (m_cnt == 1u) {
        // Branchless M=1 fast GEMV (0 B TG mem, 100% coalesced 16B uint4 loads = 512B/warp -> ~15.5 us / 275 GB/s!)
        float s0 = 0.0f;
        const device uint4* a8 = reinterpret_cast<device const uint4*>(hc_normed + grain_offset_2d(m0, K, 0u));
        const device uint4* b8 = reinterpret_cast<device const uint4*>(B_ptr + b_row);
        for (uint v = lane; v < nvec8; v += 32u) {
            const uint4 av = a8[v];
            const uint4 bv = b8[v];
            s0 += dot(float4(as_type<bfloat4>(av.xy)), float4(as_type<bfloat4>(bv.xy)))
                + dot(float4(as_type<bfloat4>(av.zw)), float4(as_type<bfloat4>(bv.zw)));
        }
        const float r0 = simd_sum(s0);
        if (lane == 0u) {
            if (is_inj) {
                inj_logits_out[grain_offset_2d(m0, p.S, local_n)] = r0;
            } else {
                const float x = float(bfloat(r0)) / float(p.S);
                bottleneck_out[grain_offset_2d(m0, p.L, local_n)] = bfloat(x * qwen4_safe_sigmoid_f32(x));
            }
        }
        return;
    }

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    for (uint v = lane; v < nvec8; v += 32u) {
        const uint idx = v * 2u;
        const float4 bw0 = float4(b4[idx]);
        const float4 bw1 = float4(b4[idx + 1u]);
        const device bfloat4* a = a4_base + idx;
        s0 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1);
        if (m_cnt > 1u) { a += stride4; s1 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
        if (m_cnt > 2u) { a += stride4; s2 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
        if (m_cnt > 3u) { a += stride4; s3 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
        if (m_cnt > 4u) { a += stride4; s4 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
        if (m_cnt > 5u) { a += stride4; s5 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
        if (m_cnt > 6u) { a += stride4; s6 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
        if (m_cnt > 7u) { a += stride4; s7 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
    }
    const float r0 = simd_sum(s0);
    const float r1 = (m_cnt > 1u) ? simd_sum(s1) : 0.0f;
    const float r2 = (m_cnt > 2u) ? simd_sum(s2) : 0.0f;
    const float r3 = (m_cnt > 3u) ? simd_sum(s3) : 0.0f;
    const float r4 = (m_cnt > 4u) ? simd_sum(s4) : 0.0f;
    const float r5 = (m_cnt > 5u) ? simd_sum(s5) : 0.0f;
    const float r6 = (m_cnt > 6u) ? simd_sum(s6) : 0.0f;
    const float r7 = (m_cnt > 7u) ? simd_sum(s7) : 0.0f;
    if (lane == 0u) {
        const float vals[8] = {r0, r1, r2, r3, r4, r5, r6, r7};
        const float inv_s = 1.0f / float(p.S);
        for (uint j = 0u; j < m_cnt; ++j) {
            if (is_inj) {
                inj_logits_out[grain_offset_2d(m0 + j, p.S, local_n)] = vals[j];
            } else {
                const float x = float(bfloat(vals[j])) * inv_s;
                bottleneck_out[grain_offset_2d(m0 + j, p.L, local_n)] = bfloat(x * qwen4_safe_sigmoid_f32(x));
            }
        }
    }
}

// M3.5b Turbo Hardware simdgroup_bfloat8x8 MMA HC down_proj + scaled SiLU + optional inject (M >= 2)!
// 16-way split-K (tg=(512,1,1), 64B coalesced uint4 loads, padded stride 40 -> 222 GB/s / 18.9 us at M=8!).
// Dispatch: grid = (div_ceil(L, 8) + (has_inject ? div_ceil(S, 8) : 0), div_ceil(M, 8), 1), tg = (512, 1, 1)
[[kernel]] void qwen4_hc_down_silu_inject_mma_bf16(
    device const bfloat* hc_normed   [[buffer(0)]], // [M, S*H]
    device const bfloat* W_down      [[buffer(1)]], // [L, S*H]
    device const bfloat* W_inject    [[buffer(2)]], // [S, S*H]
    device bfloat* bottleneck_out    [[buffer(3)]], // [M, L]
    device float* inj_logits_out     [[buffer(4)]], // [M, S]
    constant Qwen4HcDynamicParams& p [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint m0 = tgid.y * 8u;
    if (m0 >= p.M || p.S == 0u) return;
    const uint m_cnt = min(8u, p.M - m0);
    const uint K = p.S * p.H;
    const uint n_blocks_down = (p.L + 7u) >> 3u;
    const bool is_inj = (tgid.x >= n_blocks_down);
    const uint n0 = is_inj ? ((tgid.x - n_blocks_down) * 8u) : (tgid.x * 8u);
    const uint N_lim = is_inj ? p.S : p.L;
    if (n0 >= N_lim) return;
    const uint n_cnt = min(8u, N_lim - n0);
    device const bfloat* B_ptr = is_inj ? W_inject : W_down;

    const uint num_k32 = K >> 5u;
    const uint k_per_sg = (num_k32 + 15u) >> 4u;
    const uint ks = simd_id * k_per_sg;
    const uint ke = min(ks + k_per_sg, num_k32);

    threadgroup bfloat tg_A[16][8 * 40];
    threadgroup bfloat tg_W[16][8 * 40];
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint wr = lane >> 2u;        // 0..7
    const uint wc = (lane & 3u) * 8u;  // 0, 8, 16, 24 (16B = uint4 per lane -> 64B coalesced!)
    const bool a_ok = (wr < m_cnt);
    const bool w_ok = (wr < n_cnt);
    const ulong a_row = a_ok ? grain_offset_2d(m0 + wr, K, 0u) : 0ull;
    const ulong w_row = w_ok ? ulong(n0 + wr) * ulong(K) : 0ull;
    threadgroup uint4* adst = reinterpret_cast<threadgroup uint4*>(&tg_A[simd_id][wr * 40u + wc]);
    threadgroup uint4* wdst = reinterpret_cast<threadgroup uint4*>(&tg_W[simd_id][wr * 40u + wc]);

    for (uint blk = ks; blk < ke; ++blk) {
        const ulong k0 = ulong(blk) * 32ull;
        adst[0] = a_ok ? *reinterpret_cast<device const uint4*>(hc_normed + a_row + k0 + ulong(wc)) : uint4(0u);
        wdst[0] = w_ok ? *reinterpret_cast<device const uint4*>(B_ptr + w_row + k0 + ulong(wc)) : uint4(0u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        GRAIN_UNROLL_FULL
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_bfloat8x8 ma, mb;
            simdgroup_load(ma, &tg_A[simd_id][kk], 40u);
            simdgroup_load(mb, &tg_W[simd_id][kk], 40u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
    }
    if ((K & 31u) != 0u && simd_id == 0u) {
        const uint c2 = (lane & 3u) * 2u;
        for (uint k0 = num_k32 << 5u; k0 < K; k0 += 8u) {
            *reinterpret_cast<threadgroup bfloat2*>(&tg_A[0][wr * 8u + c2]) = a_ok
                ? *reinterpret_cast<device const bfloat2*>(hc_normed + a_row + ulong(k0 + c2))
                : bfloat2(bfloat(0.0f));
            *reinterpret_cast<threadgroup bfloat2*>(&tg_W[0][wr * 8u + c2]) = w_ok
                ? *reinterpret_cast<device const bfloat2*>(B_ptr + w_row + ulong(k0 + c2))
                : bfloat2(bfloat(0.0f));
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_bfloat8x8 ma, mb;
            simdgroup_load(ma, &tg_A[0][0], 8u);
            simdgroup_load(mb, &tg_W[0][0], 8u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
    }

    threadgroup float* tg_C = reinterpret_cast<threadgroup float*>(&tg_A[simd_id][0]);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(acc, tg_C, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const uint r = tid >> 3u, c = tid & 7u;
        if (r < m_cnt && c < n_cnt) {
            float val = 0.0f;
            GRAIN_UNROLL_FULL
            for (uint s = 0u; s < 16u; ++s) {
                val += reinterpret_cast<threadgroup float*>(&tg_A[s][0])[tid];
            }
            if (is_inj) {
                inj_logits_out[grain_offset_2d(m0 + r, p.S, n0 + c)] = val;
            } else {
                const float x = float(bfloat(val)) / float(p.S);
                bottleneck_out[grain_offset_2d(m0 + r, p.L, n0 + c)] = bfloat(x * qwen4_safe_sigmoid_f32(x));
            }
        }
    }
}

// M3.5b Turbo Fused HC up_proj [S*H, L] + gate_mean (zero-TG-memory fast M=1 / legacy GEMV!).
// Dispatch: grid = (div_ceil(H, 4), div_ceil(M, 8), 1), tg = (128, 1, 1)
[[kernel]] void qwen4_hc_up_gate_mean_bf16(
    device const bfloat* bottleneck  [[buffer(0)]], // [M, L]
    device const bfloat* W_up        [[buffer(1)]], // [S*H, L]
    device const bfloat* hc_normed   [[buffer(2)]], // [M, S, H]
    device bfloat* block_in_out      [[buffer(3)]], // [M, H]
    constant Qwen4HcDynamicParams& p [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint m0 = tgid.y * 8u;
    if (m0 >= p.M || p.S == 0u) return;
    const uint m_cnt = min(8u, p.M - m0);

    const uint h = tgid.x * 4u + simd_id;
    if (h >= p.H) return;
    const uint nvec8 = p.L >> 3u;
    const uint stride4 = p.L >> 2u;
    const device bfloat4* a4_base = reinterpret_cast<device const bfloat4*>(bottleneck + grain_offset_2d(m0, p.L, 0u));

    if (m_cnt == 1u) {
        // Branchless M=1 fast GEMV (0 B TG mem, 100% coalesced 16B uint4 loads = 512B/warp -> ~15 us / 275 GB/s!)
        float acc0 = 0.0f;
        const ulong nh_stride = ulong(p.S) * ulong(p.H);
        const ulong base_m = ulong(m0) * nh_stride + ulong(h);
        const device uint4* a8 = reinterpret_cast<device const uint4*>(bottleneck + grain_offset_2d(m0, p.L, 0u));
        for (uint s = 0u; s < p.S; ++s) {
            const ulong b_row = ulong(s * p.H + h) * ulong(p.L);
            const device uint4* b8 = reinterpret_cast<device const uint4*>(W_up + b_row);
            float d0 = 0.0f;
            for (uint v = lane; v < nvec8; v += 32u) {
                const uint4 av = a8[v];
                const uint4 bv = b8[v];
                d0 += dot(float4(as_type<bfloat4>(av.xy)), float4(as_type<bfloat4>(bv.xy)))
                    + dot(float4(as_type<bfloat4>(av.zw)), float4(as_type<bfloat4>(bv.zw)));
            }
            const float r0 = simd_sum(d0);
            if (lane == 0u) {
                acc0 = fma(qwen4_safe_sigmoid_f32(float(bfloat(r0))), float(hc_normed[base_m + ulong(s) * ulong(p.H)]), acc0);
            }
        }
        if (lane == 0u) {
            block_in_out[grain_offset_2d(m0, p.H, h)] = bfloat(acc0 / float(p.S));
        }
        return;
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    for (uint s = 0u; s < p.S; ++s) {
        const ulong b_row = ulong(s * p.H + h) * ulong(p.L);
        const device bfloat4* b4 = reinterpret_cast<device const bfloat4*>(W_up + b_row);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
        for (uint v = lane; v < nvec8; v += 32u) {
            const uint idx = v * 2u;
            const float4 bw0 = float4(b4[idx]);
            const float4 bw1 = float4(b4[idx + 1u]);
            const device bfloat4* a = a4_base + idx;
            d0 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1);
            if (m_cnt > 1u) { a += stride4; d1 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
            if (m_cnt > 2u) { a += stride4; d2 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
            if (m_cnt > 3u) { a += stride4; d3 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
            if (m_cnt > 4u) { a += stride4; d4 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
            if (m_cnt > 5u) { a += stride4; d5 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
            if (m_cnt > 6u) { a += stride4; d6 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
            if (m_cnt > 7u) { a += stride4; d7 += dot(float4(a[0]), bw0) + dot(float4(a[1]), bw1); }
        }
        const float r0 = simd_sum(d0);
        const float r1 = (m_cnt > 1u) ? simd_sum(d1) : 0.0f;
        const float r2 = (m_cnt > 2u) ? simd_sum(d2) : 0.0f;
        const float r3 = (m_cnt > 3u) ? simd_sum(d3) : 0.0f;
        const float r4 = (m_cnt > 4u) ? simd_sum(d4) : 0.0f;
        const float r5 = (m_cnt > 5u) ? simd_sum(d5) : 0.0f;
        const float r6 = (m_cnt > 6u) ? simd_sum(d6) : 0.0f;
        const float r7 = (m_cnt > 7u) ? simd_sum(d7) : 0.0f;
        if (lane == 0u) {
            const ulong nh_stride = ulong(p.S) * ulong(p.H);
            const ulong base_s = ulong(m0) * nh_stride + ulong(s) * ulong(p.H) + ulong(h);
            acc0 = fma(qwen4_safe_sigmoid_f32(float(bfloat(r0))), float(hc_normed[base_s + 0ull * nh_stride]), acc0);
            if (m_cnt > 1u) acc1 = fma(qwen4_safe_sigmoid_f32(float(bfloat(r1))), float(hc_normed[base_s + 1ull * nh_stride]), acc1);
            if (m_cnt > 2u) acc2 = fma(qwen4_safe_sigmoid_f32(float(bfloat(r2))), float(hc_normed[base_s + 2ull * nh_stride]), acc2);
            if (m_cnt > 3u) acc3 = fma(qwen4_safe_sigmoid_f32(float(bfloat(r3))), float(hc_normed[base_s + 3ull * nh_stride]), acc3);
            if (m_cnt > 4u) acc4 = fma(qwen4_safe_sigmoid_f32(float(bfloat(r4))), float(hc_normed[base_s + 4ull * nh_stride]), acc4);
            if (m_cnt > 5u) acc5 = fma(qwen4_safe_sigmoid_f32(float(bfloat(r5))), float(hc_normed[base_s + 5ull * nh_stride]), acc5);
            if (m_cnt > 6u) acc6 = fma(qwen4_safe_sigmoid_f32(float(bfloat(r6))), float(hc_normed[base_s + 6ull * nh_stride]), acc6);
            if (m_cnt > 7u) acc7 = fma(qwen4_safe_sigmoid_f32(float(bfloat(r7))), float(hc_normed[base_s + 7ull * nh_stride]), acc7);
        }
    }
    if (lane == 0u) {
        const float inv_s = 1.0f / float(p.S);
        const float vals[8] = {acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7};
        for (uint j = 0u; j < m_cnt; ++j) {
            block_in_out[grain_offset_2d(m0 + j, p.H, h)] = bfloat(vals[j] * inv_s);
        }
    }
}

// M3.5b Turbo Hardware simdgroup_bfloat8x8 MMA HC up_proj [S*H, L] + gate_mean (M >= 2)!
// Shared tg_A loaded once + 128B coalesced tg_W[4][8*72] -> 256 GB/s (16.4 us at M=8 = 1.01x of M=1!).
// Dispatch: grid = (div_ceil(H, 32), div_ceil(M, 8), 1), tg = (128, 1, 1)
[[kernel]] void qwen4_hc_up_gate_mean_mma_bf16(
    device const bfloat* bottleneck  [[buffer(0)]], // [M, L]
    device const bfloat* W_up        [[buffer(1)]], // [S*H, L]
    device const bfloat* hc_normed   [[buffer(2)]], // [M, S, H]
    device bfloat* block_in_out      [[buffer(3)]], // [M, H]
    constant Qwen4HcDynamicParams& p [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint m0 = tgid.y * 8u;
    if (m0 >= p.M || p.S == 0u) return;
    const uint m_cnt = min(8u, p.M - m0);
    const uint h_sg = tgid.x * 32u + simd_id * 8u;
    const uint h_cnt = (h_sg < p.H) ? min(8u, p.H - h_sg) : 0u;

    threadgroup bfloat tg_A[8 * 256];
    threadgroup bfloat tg_W[4][8 * 72];
    threadgroup float  tg_C[4][64];

    const uint wr = lane >> 2u;         // 0..7
    const uint wc = (lane & 3u) * 16u;  // 0, 16, 32, 48 (32B = 2 uint4 -> 128B coalesced line!)
    const bool w_ok = (wr < h_cnt);
    threadgroup uint4* wdst = reinterpret_cast<threadgroup uint4*>(&tg_W[simd_id][wr * 72u + wc]);
    const uint r0 = lane >> 3u, r1 = r0 + 4u, c = lane & 7u;
    const ulong nh_stride = ulong(p.S) * ulong(p.H);
    float out0 = 0.0f, out1 = 0.0f;

    if (p.L <= 256u) {
        const uint total_a = 8u * p.L;
        for (uint idx = tid * 8u; idx < total_a; idx += 128u * 8u) {
            const uint ar = idx / p.L;
            const uint ac = idx - ar * p.L;
            *reinterpret_cast<threadgroup uint4*>(&tg_A[ar * p.L + ac]) = (ar < m_cnt)
                ? *reinterpret_cast<device const uint4*>(bottleneck + grain_offset_2d(m0 + ar, p.L, ac))
                : uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (h_cnt == 0u) return;
        for (uint s = 0u; s < p.S; ++s) {
            const ulong w_row = w_ok ? ulong(s * p.H + h_sg + wr) * ulong(p.L) : 0ull;
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            uint k0 = 0u;
            for (; k0 + 63u < p.L; k0 += 64u) {
                if (w_ok) {
                    const device uint4* wsrc = reinterpret_cast<device const uint4*>(W_up + w_row + ulong(k0 + wc));
                    wdst[0] = wsrc[0];
                    wdst[1] = wsrc[1];
                } else {
                    wdst[0] = uint4(0u);
                    wdst[1] = uint4(0u);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                GRAIN_UNROLL_FULL
                for (uint kk = 0u; kk < 64u; kk += 8u) {
                    simdgroup_bfloat8x8 ma, mb;
                    simdgroup_load(ma, &tg_A[k0 + kk], p.L);
                    simdgroup_load(mb, &tg_W[simd_id][kk], 72u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc, ma, mb, acc);
                }
            }
            for (; k0 < p.L; k0 += 8u) {
                const uint c2 = (lane & 3u) * 2u;
                *reinterpret_cast<threadgroup bfloat2*>(&tg_W[simd_id][wr * 8u + c2]) = w_ok
                    ? *reinterpret_cast<device const bfloat2*>(W_up + w_row + ulong(k0 + c2))
                    : bfloat2(bfloat(0.0f));
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_bfloat8x8 ma, mb;
                simdgroup_load(ma, &tg_A[k0], p.L);
                simdgroup_load(mb, &tg_W[simd_id][0], 8u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, ma, mb, acc);
            }
            simdgroup_store(acc, &tg_C[simd_id][0], 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (c < h_cnt) {
                const ulong s_off = ulong(s) * ulong(p.H) + ulong(h_sg + c);
                if (r0 < m_cnt) {
                    const float g0 = qwen4_safe_sigmoid_f32(float(bfloat(tg_C[simd_id][lane])));
                    out0 = fma(g0, float(hc_normed[ulong(m0 + r0) * nh_stride + s_off]), out0);
                }
                if (r1 < m_cnt) {
                    const float g1 = qwen4_safe_sigmoid_f32(float(bfloat(tg_C[simd_id][lane + 32u])));
                    out1 = fma(g1, float(hc_normed[ulong(m0 + r1) * nh_stride + s_off]), out1);
                }
            }
        }
    } else {
        for (uint s = 0u; s < p.S; ++s) {
            const ulong w_row = w_ok ? ulong(s * p.H + h_sg + wr) * ulong(p.L) : 0ull;
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint k_base = 0u; k_base < p.L; k_base += 256u) {
                const uint tile_l = min(256u, p.L - k_base);
                const uint total_a = 8u * tile_l;
                for (uint idx = tid * 8u; idx < total_a; idx += 128u * 8u) {
                    const uint ar = idx / tile_l;
                    const uint ac = idx - ar * tile_l;
                    *reinterpret_cast<threadgroup uint4*>(&tg_A[ar * tile_l + ac]) = (ar < m_cnt)
                        ? *reinterpret_cast<device const uint4*>(bottleneck + grain_offset_2d(m0 + ar, p.L, k_base + ac))
                        : uint4(0u);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (h_cnt > 0u) {
                    uint k0 = 0u;
                    for (; k0 + 63u < tile_l; k0 += 64u) {
                        if (w_ok) {
                            const device uint4* wsrc = reinterpret_cast<device const uint4*>(W_up + w_row + ulong(k_base + k0 + wc));
                            wdst[0] = wsrc[0]; wdst[1] = wsrc[1];
                        } else {
                            wdst[0] = uint4(0u); wdst[1] = uint4(0u);
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        GRAIN_UNROLL_FULL
                        for (uint kk = 0u; kk < 64u; kk += 8u) {
                            simdgroup_bfloat8x8 ma, mb;
                            simdgroup_load(ma, &tg_A[k0 + kk], tile_l);
                            simdgroup_load(mb, &tg_W[simd_id][kk], 72u, ulong2(0, 0), true);
                            simdgroup_multiply_accumulate(acc, ma, mb, acc);
                        }
                    }
                    for (; k0 < tile_l; k0 += 8u) {
                        const uint c2 = (lane & 3u) * 2u;
                        *reinterpret_cast<threadgroup bfloat2*>(&tg_W[simd_id][wr * 8u + c2]) = w_ok
                            ? *reinterpret_cast<device const bfloat2*>(W_up + w_row + ulong(k_base + k0 + c2))
                            : bfloat2(bfloat(0.0f));
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        simdgroup_bfloat8x8 ma, mb;
                        simdgroup_load(ma, &tg_A[k0], tile_l);
                        simdgroup_load(mb, &tg_W[simd_id][0], 8u, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(acc, ma, mb, acc);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (h_cnt > 0u) {
                simdgroup_store(acc, &tg_C[simd_id][0], 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (c < h_cnt) {
                    const ulong s_off = ulong(s) * ulong(p.H) + ulong(h_sg + c);
                    if (r0 < m_cnt) {
                        const float g0 = qwen4_safe_sigmoid_f32(float(bfloat(tg_C[simd_id][lane])));
                        out0 = fma(g0, float(hc_normed[ulong(m0 + r0) * nh_stride + s_off]), out0);
                    }
                    if (r1 < m_cnt) {
                        const float g1 = qwen4_safe_sigmoid_f32(float(bfloat(tg_C[simd_id][lane + 32u])));
                        out1 = fma(g1, float(hc_normed[ulong(m0 + r1) * nh_stride + s_off]), out1);
                    }
                }
            }
        }
    }
    const float inv_s = 1.0f / float(p.S);
    if (c < h_cnt) {
        if (r0 < m_cnt) block_in_out[grain_offset_2d(m0 + r0, p.H, h_sg + c)] = bfloat(out0 * inv_s);
        if (r1 < m_cnt) block_in_out[grain_offset_2d(m0 + r1, p.H, h_sg + c)] = bfloat(out1 * inv_s);
    }
}

// ===========================================================================
// Exact Real Qwen4 GDN Kernels (conv1d+SiLU, A_log/dt_bias, exact S*=decay first, gated RMSNorm)
// ===========================================================================

// Causal depthwise conv1d (kernel_size=4) + SiLU over [M, C] with ContinuationPool state + spec snapshots.
// When p._pad0 != 0 (batched decode B > 1), grid.y = B processes one independent sequence slot_ids[b] per y.
// Dispatch: grid = (div_ceil(C, 256), is_batched_decode ? B : 1, 1), tg = (256, 1, 1)
[[kernel]] void qwen4_gdn_conv1d_silu_bf16(
    device const bfloat* qkv_in      [[buffer(0)]],
    device const bfloat* conv_w      [[buffer(1)]], // [C, 4]
    device const int* positions      [[buffer(2)]],
    device const int* slot_ids       [[buffer(3)]],
    device bfloat* state_pool_bf16   [[buffer(4)]],
    device bfloat* spec_snaps_bf16   [[buffer(5)]],
    device bfloat* qkv_out           [[buffer(6)]],
    constant Qwen4RealGdnParams& p   [[buffer(7)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint b_idx = gid.y;
    const bool is_batched_dec = (p._pad0 != 0u);
    if (c >= p.conv_channels || p.M == 0u || (is_batched_dec && b_idx >= p.M)) return;
    const uint C = p.conv_channels;
    const ulong row_stride_bf16 = ulong(p.state_row_stride_f32) * 2ull;
    const int slot = is_batched_dec ? slot_ids[b_idx] : slot_ids[0];
    const bool valid_slot = (slot > 0) && (uint(slot) < p.num_state_rows);
    const ulong chan_off = ulong(p.conv_offset_bf16) + ulong(c) * 3ull;
    const ulong s_base = valid_slot ? (ulong(uint(slot)) * row_stride_bf16 + chan_off) : 0ull;

    float s0 = valid_slot ? float(state_pool_bf16[s_base + 0ull]) : 0.0f;
    float s1 = valid_slot ? float(state_pool_bf16[s_base + 1ull]) : 0.0f;
    float s2 = valid_slot ? float(state_pool_bf16[s_base + 2ull]) : 0.0f;

    const ulong w_base = ulong(c) * 4ull;
    const float w0 = float(conv_w[w_base + 0ull]);
    const float w1 = float(conv_w[w_base + 1ull]);
    const float w2 = float(conv_w[w_base + 2ull]);
    const float w3 = float(conv_w[w_base + 3ull]);

    const uint t_start = is_batched_dec ? b_idx : 0u;
    const uint t_end = is_batched_dec ? (b_idx + 1u) : p.M;
    for (uint t = t_start; t < t_end; ++t) {
        const ulong io_off = ulong(t) * ulong(C) + ulong(c);
        if (positions[t] < 0) {
            qkv_out[io_off] = bfloat(0.0f);
        } else {
            const float x_cur = float(qkv_in[io_off]);
            const float conv_val = fma(x_cur, w3, fma(s2, w2, fma(s1, w1, s0 * w0)));
            const float rounded = float(bfloat(conv_val));
            qkv_out[io_off] = bfloat(rounded * qwen4_safe_sigmoid_f32(rounded));
            s0 = s1;
            s1 = s2;
            s2 = x_cur;
        }
        if (p.is_spec_verify != 0u && valid_slot) {
            const ulong snap_base = ulong(t) * row_stride_bf16 + chan_off;
            spec_snaps_bf16[snap_base + 0ull] = bfloat(s0);
            spec_snaps_bf16[snap_base + 1ull] = bfloat(s1);
            spec_snaps_bf16[snap_base + 2ull] = bfloat(s2);
        }
    }
    if (p.is_spec_verify == 0u && valid_slot) {
        state_pool_bf16[s_base + 0ull] = bfloat(s0);
        state_pool_bf16[s_base + 1ull] = bfloat(s1);
        state_pool_bf16[s_base + 2ull] = bfloat(s2);
    }
}

// Exact Qwen4 GDN prep: L2-norm Q (* 1/sqrt(d_k)) and K in FP32, copy V, compute
// decay = exp(-exp(A_log) * softplus(a + dt_bias)), beta = float(bfloat(sigmoid(b))).
// Dispatch: grid = (num_v_heads, M, 1), tg = (32, 1, 1)
[[kernel]] void qwen4_gdn_real_prep(
    device const bfloat* conv_qkv    [[buffer(0)]],
    device const float* a_raw        [[buffer(1)]],
    device const float* b_raw        [[buffer(2)]],
    device const float* A_log        [[buffer(3)]],
    device const float* dt_bias      [[buffer(4)]],
    device float* Q_f32              [[buffer(5)]],
    device float* K_f32              [[buffer(6)]],
    device bfloat* V_bf16            [[buffer(7)]],
    device float* decay_out          [[buffer(8)]],
    device float* beta_out           [[buffer(9)]],
    device const int* positions      [[buffer(10)]],
    constant Qwen4RealGdnParams& p   [[buffer(11)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint hv = tgid.x;
    const uint m = tgid.y;
    if (m >= p.M || hv >= p.num_v_heads) return;

    const uint Hk = p.num_k_heads;
    const uint Hv = p.num_v_heads;
    const uint ratio = max(1u, Hv / max(1u, Hk));
    const uint hk = hv / ratio;
    const bool owns_k = ((hv % ratio) == 0u);
    const uint dk = p.d_k;
    const uint dv = p.d_v;
    const ulong qk_out_base = ulong(m) * ulong(Hk * dk) + ulong(hk * dk);
    const ulong v_out_base = ulong(m) * ulong(Hv * dv) + ulong(hv * dv);
    const ulong g_idx = ulong(m) * ulong(Hv) + ulong(hv);

    if (positions[m] < 0) {
        if (owns_k) {
            for (uint d = lane; d < dk; d += 32u) {
                Q_f32[qk_out_base + d] = 0.0f;
                K_f32[qk_out_base + d] = 0.0f;
            }
        }
        for (uint d = lane; d < dv; d += 32u) {
            V_bf16[v_out_base + d] = bfloat(0.0f);
        }
        if (lane == 0u) {
            decay_out[g_idx] = 1.0f;
            beta_out[g_idx] = 0.0f;
        }
        return;
    }

    const ulong row_in = ulong(m) * ulong(p.conv_channels);
    const uint q_off_in = hk * dk;
    const uint k_off_in = Hk * dk + hk * dk;
    const uint v_off_in = 2u * Hk * dk + hv * dv;

    if (owns_k) {
        float q_sq = 0.0f;
        float k_sq = 0.0f;
        for (uint d = lane; d < dk; d += 32u) {
            const float qv = float(conv_qkv[row_in + q_off_in + d]);
            const float kv = float(conv_qkv[row_in + k_off_in + d]);
            q_sq = fma(qv, qv, q_sq);
            k_sq = fma(kv, kv, k_sq);
        }
        const float q_inv = rsqrt(simd_sum(q_sq) + 1e-6f) * p.q_scale;
        const float k_inv = rsqrt(simd_sum(k_sq) + 1e-6f);
        for (uint d = lane; d < dk; d += 32u) {
            Q_f32[qk_out_base + d] = float(conv_qkv[row_in + q_off_in + d]) * q_inv;
            K_f32[qk_out_base + d] = float(conv_qkv[row_in + k_off_in + d]) * k_inv;
        }
    }
    for (uint d = lane; d < dv; d += 32u) {
        V_bf16[v_out_base + d] = conv_qkv[row_in + v_off_in + d];
    }
    if (lane == 0u) {
        const float a_scale = exp(A_log[hv]);
        const float a_in = a_raw[g_idx] + dt_bias[hv];
        const float sp = qwen4_safe_softplus_f32(a_in);
        decay_out[g_idx] = exp(-a_scale * sp);
        beta_out[g_idx] = float(bfloat(qwen4_safe_sigmoid_f32(b_raw[g_idx])));
    }
}

// Exact Qwen4 FP32 GDN Recurrence (gdn_decode/reference.py:127-134):
//   S = decay * S; delta = beta * (v - S @ k); S = S + outer(delta, k); y = S @ q
// Handles Hk != Hv (16 key heads, 32 value heads) and both in-place & spec_verify snapshots!
// Dispatch: grid = (div_ceil(d_v, 4), num_v_heads, 1), tg = (128, 1, 1)
[[kernel]] void qwen4_gdn_real_recurrence_fp32(
    device const float* Q_f32        [[buffer(0)]],
    device const float* K_f32        [[buffer(1)]],
    device const bfloat* V_bf16      [[buffer(2)]],
    device const float* decay_f32    [[buffer(3)]],
    device const float* beta_f32     [[buffer(4)]],
    device const int* slot_ids       [[buffer(5)]],
    device float* state_pool         [[buffer(6)]],
    device float* spec_snapshots     [[buffer(7)]],
    device bfloat* Y_out             [[buffer(8)]],
    constant Qwen4RealGdnParams& p   [[buffer(9)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint v = tgid.x * 4u + simd_id;
    const uint hv = tgid.y;
    const uint b_idx = tgid.z;
    const bool is_batched_dec = (p._pad0 != 0u);
    const uint M = p.M;
    if (hv >= p.num_v_heads || v >= p.d_v || M == 0u || (is_batched_dec && b_idx >= M)) return;

    const uint dk = p.d_k;
    const uint dv = p.d_v;
    const uint Hk = p.num_k_heads;
    const uint Hv = p.num_v_heads;
    const uint ratio = max(1u, Hv / max(1u, Hk));
    const uint hk = hv / ratio;
    const int slot = is_batched_dec ? slot_ids[b_idx] : slot_ids[0];
    const uint t_start = is_batched_dec ? b_idx : 0u;
    const uint t_end = is_batched_dec ? (b_idx + 1u) : M;

    if (slot <= 0 || uint(slot) >= p.num_state_rows || dk == 0u) {
        if (lane == 0u) {
            for (uint t = t_start; t < t_end; ++t) {
                Y_out[ulong(t) * ulong(Hv * dv) + ulong(hv * dv + v)] = bfloat(0.0f);
            }
        }
        return;
    }

    const ulong row_stride = ulong(p.state_row_stride_f32);
    const ulong head_elems = ulong(dv) * ulong(dk);
    const ulong layer_v_off = ulong(p.s_offset_f32) + ulong(hv) * head_elems + ulong(v) * ulong(dk);
    const ulong s_row_base = ulong(uint(slot)) * row_stride + layer_v_off;

    if (dk <= 128u) {
        const uint k0 = lane * 4u;
        const bool vec_ok = (k0 + 3u < dk) && ((s_row_base & 3ull) == 0ull);
        float4 s_reg = float4(0.0f);
        if (vec_ok) {
            s_reg = *reinterpret_cast<device const float4*>(state_pool + s_row_base + k0);
        } else {
            GRAIN_UNROLL_FULL
            for (uint j = 0u; j < 4u; ++j) {
                if (k0 + j < dk) s_reg[j] = state_pool[s_row_base + k0 + j];
            }
        }

        for (uint t = t_start; t < t_end; ++t) {
            const ulong qk_base = ulong(t) * ulong(Hk * dk) + ulong(hk * dk);
            float4 k_reg = float4(0.0f);
            float4 q_reg = float4(0.0f);
            if (k0 + 3u < dk && ((qk_base & 3ull) == 0ull)) {
                k_reg = *reinterpret_cast<device const float4*>(K_f32 + qk_base + k0);
                q_reg = *reinterpret_cast<device const float4*>(Q_f32 + qk_base + k0);
            } else {
                GRAIN_UNROLL_FULL
                for (uint j = 0u; j < 4u; ++j) {
                    if (k0 + j < dk) {
                        k_reg[j] = K_f32[qk_base + k0 + j];
                        q_reg[j] = Q_f32[qk_base + k0 + j];
                    }
                }
            }
            const float v_val = float(V_bf16[ulong(t) * ulong(Hv * dv) + ulong(hv * dv + v)]);
            const float d_val = decay_f32[ulong(t) * ulong(Hv) + ulong(hv)];
            const float b_val = beta_f32[ulong(t) * ulong(Hv) + ulong(hv)];

            // Exact Qwen4 GDN order: decay S FIRST, then predict & update!
            s_reg *= d_val;
            const float v_pred = simd_sum(dot(s_reg, k_reg));
            const float delta = b_val * (v_val - v_pred);
            s_reg = fma(float4(delta), k_reg, s_reg);

            if (p.is_spec_verify != 0u) {
                const ulong snap_base = ulong(t) * row_stride + layer_v_off;
                if (k0 + 3u < dk && ((snap_base & 3ull) == 0ull)) {
                    *reinterpret_cast<device float4*>(spec_snapshots + snap_base + k0) = s_reg;
                } else {
                    GRAIN_UNROLL_FULL
                    for (uint j = 0u; j < 4u; ++j) {
                        if (k0 + j < dk) spec_snapshots[snap_base + k0 + j] = s_reg[j];
                    }
                }
            }

            const float y_val = simd_sum(dot(s_reg, q_reg));
            if (lane == 0u) {
                Y_out[ulong(t) * ulong(Hv * dv) + ulong(hv * dv + v)] = bfloat(y_val);
            }
        }

        if (p.is_spec_verify == 0u) {
            if (vec_ok) {
                *reinterpret_cast<device float4*>(state_pool + s_row_base + k0) = s_reg;
            } else {
                GRAIN_UNROLL_FULL
                for (uint j = 0u; j < 4u; ++j) {
                    if (k0 + j < dk) state_pool[s_row_base + k0 + j] = s_reg[j];
                }
            }
        }
    }
}

// Per-value-head GDN output gated RMSNorm (plain norm_weight, sigmoid or silu gate).
// Dispatch: grid = (num_v_heads, M, 1), tg = (32, 1, 1)
[[kernel]] void qwen4_gdn_gated_rmsnorm_bf16(
    device bfloat* Y                 [[buffer(0)]],
    device const bfloat* Z           [[buffer(1)]],
    device const float* norm_w       [[buffer(2)]],
    constant Qwen4RealGdnParams& p   [[buffer(3)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint hv = tgid.x;
    const uint m = tgid.y;
    if (m >= p.M || hv >= p.num_v_heads || p.d_v == 0u) return;
    const uint dv = p.d_v;
    const ulong base = ulong(m) * ulong(p.num_v_heads * dv) + ulong(hv * dv);

    float sq = 0.0f;
    for (uint d = lane; d < dv; d += 32u) {
        const float yv = float(Y[base + d]);
        sq = fma(yv, yv, sq);
    }
    const float inv_rms = rsqrt(simd_sum(sq) / float(dv) + p.rms_eps);
    for (uint d = lane; d < dv; d += 32u) {
        const float yn = float(bfloat(float(Y[base + d]) * inv_rms));
        const float weighted = float(bfloat(yn * norm_w[d]));
        const float zv = float(Z[base + d]);
        const float sig = qwen4_safe_sigmoid_f32(zv);
        const float gate = (p.gate_is_sigmoid != 0u) ? sig : (zv * sig);
        Y[base + d] = bfloat(weighted * gate);
    }
}

// M3.5 Fused GDN conv1d+SiLU + real_prep (L2-norm Q/K + decay/beta) — eliminates gdn_qkv_conv DRAM round-trip!
// Handles d_k == d_v <= 128, M=1, spec_verify, prefill, batched decode, and null-row-0 immutability.
// Dispatch: grid = (num_v_heads, is_batched_decode ? B : 1, 1), tg = (128, 1, 1)
[[kernel]] void qwen4_gdn_conv1d_prep_bf16(
    device const bfloat* qkv_in      [[buffer(0)]],
    device const bfloat* conv_w      [[buffer(1)]], // [C, 4]
    device const float* a_raw        [[buffer(2)]],
    device const float* b_raw        [[buffer(3)]],
    device const float* A_log        [[buffer(4)]],
    device const float* dt_bias      [[buffer(5)]],
    device const int* positions      [[buffer(6)]],
    device const int* slot_ids       [[buffer(7)]],
    device bfloat* state_pool_bf16   [[buffer(8)]],
    device bfloat* spec_snaps_bf16   [[buffer(9)]],
    device float* Q_f32              [[buffer(10)]],
    device float* K_f32              [[buffer(11)]],
    device bfloat* V_bf16            [[buffer(12)]],
    device float* decay_out          [[buffer(13)]],
    device float* beta_out           [[buffer(14)]],
    constant Qwen4RealGdnParams& p   [[buffer(15)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint hv = tgid.x;
    const uint b_idx = tgid.y;
    const bool is_batched_dec = (p._pad0 != 0u);
    if (hv >= p.num_v_heads || p.M == 0u || (is_batched_dec && b_idx >= p.M)) return;

    const uint Hk = p.num_k_heads;
    const uint Hv = p.num_v_heads;
    const uint ratio = max(1u, Hv / max(1u, Hk));
    const uint hk = hv / ratio;
    const bool owns_k = ((hv % ratio) == 0u);
    const uint dk = p.d_k;
    const uint dv = p.d_v;
    const uint C = p.conv_channels;
    const ulong row_stride_bf16 = ulong(p.state_row_stride_f32) * 2ull;
    const int slot = is_batched_dec ? slot_ids[b_idx] : slot_ids[0];
    const bool valid_slot = (slot > 0) && (uint(slot) < p.num_state_rows);

    const uint c_v = 2u * Hk * dk + hv * dv + tid;
    const uint c_q = hk * dk + tid;
    const uint c_k = Hk * dk + hk * dk + tid;
    const bool active_v = (tid < dv);
    const bool active_qk = owns_k && (tid < dk);

    const ulong sv_chan = ulong(p.conv_offset_bf16) + ulong(c_v) * 3ull;
    const ulong sq_chan = ulong(p.conv_offset_bf16) + ulong(c_q) * 3ull;
    const ulong sk_chan = ulong(p.conv_offset_bf16) + ulong(c_k) * 3ull;
    const ulong slot_base = valid_slot ? (ulong(uint(slot)) * row_stride_bf16) : 0ull;

    float vs0 = 0.0f, vs1 = 0.0f, vs2 = 0.0f;
    float vw0 = 0.0f, vw1 = 0.0f, vw2 = 0.0f, vw3 = 0.0f;
    if (active_v) {
        if (valid_slot) {
            vs0 = float(state_pool_bf16[slot_base + sv_chan + 0ull]);
            vs1 = float(state_pool_bf16[slot_base + sv_chan + 1ull]);
            vs2 = float(state_pool_bf16[slot_base + sv_chan + 2ull]);
        }
        const ulong wb = ulong(c_v) * 4ull;
        vw0 = float(conv_w[wb + 0ull]); vw1 = float(conv_w[wb + 1ull]);
        vw2 = float(conv_w[wb + 2ull]); vw3 = float(conv_w[wb + 3ull]);
    }
    float qs0 = 0.0f, qs1 = 0.0f, qs2 = 0.0f;
    float qw0 = 0.0f, qw1 = 0.0f, qw2 = 0.0f, qw3 = 0.0f;
    float ks0 = 0.0f, ks1 = 0.0f, ks2 = 0.0f;
    float kw0 = 0.0f, kw1 = 0.0f, kw2 = 0.0f, kw3 = 0.0f;
    if (active_qk) {
        if (valid_slot) {
            qs0 = float(state_pool_bf16[slot_base + sq_chan + 0ull]);
            qs1 = float(state_pool_bf16[slot_base + sq_chan + 1ull]);
            qs2 = float(state_pool_bf16[slot_base + sq_chan + 2ull]);
            ks0 = float(state_pool_bf16[slot_base + sk_chan + 0ull]);
            ks1 = float(state_pool_bf16[slot_base + sk_chan + 1ull]);
            ks2 = float(state_pool_bf16[slot_base + sk_chan + 2ull]);
        }
        const ulong wqb = ulong(c_q) * 4ull;
        qw0 = float(conv_w[wqb + 0ull]); qw1 = float(conv_w[wqb + 1ull]);
        qw2 = float(conv_w[wqb + 2ull]); qw3 = float(conv_w[wqb + 3ull]);
        const ulong wkb = ulong(c_k) * 4ull;
        kw0 = float(conv_w[wkb + 0ull]); kw1 = float(conv_w[wkb + 1ull]);
        kw2 = float(conv_w[wkb + 2ull]); kw3 = float(conv_w[wkb + 3ull]);
    }

    threadgroup float tg_qsq[4];
    threadgroup float tg_ksq[4];
    threadgroup float tg_qinv;
    threadgroup float tg_kinv;

    const uint t_start = is_batched_dec ? b_idx : 0u;
    const uint t_end = is_batched_dec ? (b_idx + 1u) : p.M;
    const float a_scale = exp(A_log[hv]);
    const float dt_b = dt_bias[hv];

    for (uint t = t_start; t < t_end; ++t) {
        const ulong row_in = ulong(t) * ulong(C);
        const ulong v_out = ulong(t) * ulong(Hv * dv) + ulong(hv * dv);
        const ulong qk_out = ulong(t) * ulong(Hk * dk) + ulong(hk * dk);
        const ulong g_idx = ulong(t) * ulong(Hv) + ulong(hv);

        if (positions[t] < 0) {
            if (active_v) V_bf16[v_out + tid] = bfloat(0.0f);
            if (active_qk) {
                Q_f32[qk_out + tid] = 0.0f;
                K_f32[qk_out + tid] = 0.0f;
            }
            if (tid == 0u) {
                decay_out[g_idx] = 1.0f;
                beta_out[g_idx] = 0.0f;
            }
        } else {
            if (active_v) {
                const float xv = float(qkv_in[row_in + c_v]);
                const float cv = float(bfloat(fma(xv, vw3, fma(vs2, vw2, fma(vs1, vw1, vs0 * vw0)))));
                V_bf16[v_out + tid] = bfloat(cv * qwen4_safe_sigmoid_f32(cv));
                vs0 = vs1; vs1 = vs2; vs2 = xv;
            }
            if (owns_k) {
                float q_val = 0.0f;
                float k_val = 0.0f;
                if (active_qk) {
                    const float xq = float(qkv_in[row_in + c_q]);
                    const float cq = float(bfloat(fma(xq, qw3, fma(qs2, qw2, fma(qs1, qw1, qs0 * qw0)))));
                    q_val = float(bfloat(cq * qwen4_safe_sigmoid_f32(cq)));
                    qs0 = qs1; qs1 = qs2; qs2 = xq;

                    const float xk = float(qkv_in[row_in + c_k]);
                    const float ck = float(bfloat(fma(xk, kw3, fma(ks2, kw2, fma(ks1, kw1, ks0 * kw0)))));
                    k_val = float(bfloat(ck * qwen4_safe_sigmoid_f32(ck)));
                    ks0 = ks1; ks1 = ks2; ks2 = xk;
                }
                const float sg_q = simd_sum(q_val * q_val);
                const float sg_k = simd_sum(k_val * k_val);
                if (lane == 0u) {
                    tg_qsq[simd_id] = sg_q;
                    tg_ksq[simd_id] = sg_k;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (simd_id == 0u) {
                    const float tq = simd_sum((lane < 4u) ? tg_qsq[lane] : 0.0f);
                    const float tk = simd_sum((lane < 4u) ? tg_ksq[lane] : 0.0f);
                    if (lane == 0u) {
                        tg_qinv = rsqrt(tq + 1e-6f) * p.q_scale;
                        tg_kinv = rsqrt(tk + 1e-6f);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (active_qk) {
                    Q_f32[qk_out + tid] = q_val * tg_qinv;
                    K_f32[qk_out + tid] = k_val * tg_kinv;
                }
            }
            if (tid == 0u) {
                const float sp = qwen4_safe_softplus_f32(a_raw[g_idx] + dt_b);
                decay_out[g_idx] = exp(-a_scale * sp);
                beta_out[g_idx] = float(bfloat(qwen4_safe_sigmoid_f32(b_raw[g_idx])));
            }
        }
        if (p.is_spec_verify != 0u && valid_slot) {
            const ulong snap_row = ulong(t) * row_stride_bf16;
            if (active_v) {
                spec_snaps_bf16[snap_row + sv_chan + 0ull] = bfloat(vs0);
                spec_snaps_bf16[snap_row + sv_chan + 1ull] = bfloat(vs1);
                spec_snaps_bf16[snap_row + sv_chan + 2ull] = bfloat(vs2);
            }
            if (active_qk) {
                spec_snaps_bf16[snap_row + sq_chan + 0ull] = bfloat(qs0);
                spec_snaps_bf16[snap_row + sq_chan + 1ull] = bfloat(qs1);
                spec_snaps_bf16[snap_row + sq_chan + 2ull] = bfloat(qs2);
                spec_snaps_bf16[snap_row + sk_chan + 0ull] = bfloat(ks0);
                spec_snaps_bf16[snap_row + sk_chan + 1ull] = bfloat(ks1);
                spec_snaps_bf16[snap_row + sk_chan + 2ull] = bfloat(ks2);
            }
        }
    }
    if (p.is_spec_verify == 0u && valid_slot) {
        if (active_v) {
            state_pool_bf16[slot_base + sv_chan + 0ull] = bfloat(vs0);
            state_pool_bf16[slot_base + sv_chan + 1ull] = bfloat(vs1);
            state_pool_bf16[slot_base + sv_chan + 2ull] = bfloat(vs2);
        }
        if (active_qk) {
            state_pool_bf16[slot_base + sq_chan + 0ull] = bfloat(qs0);
            state_pool_bf16[slot_base + sq_chan + 1ull] = bfloat(qs1);
            state_pool_bf16[slot_base + sq_chan + 2ull] = bfloat(qs2);
            state_pool_bf16[slot_base + sk_chan + 0ull] = bfloat(ks0);
            state_pool_bf16[slot_base + sk_chan + 1ull] = bfloat(ks1);
            state_pool_bf16[slot_base + sk_chan + 2ull] = bfloat(ks2);
        }
    }
}

// M3.5 Fused GDN FP32 Recurrence + Gated RMSNorm for 1 <= M <= 8 (decode & spec_verify!).
// Keeps S_t in registers across all M tokens, stages Y in 2 KiB TG memory, eliminates Y_out round-trip + 30 barriers!
// Dispatch: grid = (num_v_heads, is_batched_decode ? B : 1, 1), tg = (256, 1, 1) (8 simdgroups per head)
[[kernel]] void qwen4_gdn_real_recurrence_gated_rmsnorm_fp32(
    device const float* Q_f32        [[buffer(0)]],
    device const float* K_f32        [[buffer(1)]],
    device const bfloat* V_bf16      [[buffer(2)]],
    device const float* decay_f32    [[buffer(3)]],
    device const float* beta_f32     [[buffer(4)]],
    device const bfloat* Z_bf16      [[buffer(5)]],
    device const float* norm_w       [[buffer(6)]],
    device const int* slot_ids       [[buffer(7)]],
    device float* state_pool         [[buffer(8)]],
    device float* spec_snapshots     [[buffer(9)]],
    device bfloat* Y_out             [[buffer(10)]],
    constant Qwen4RealGdnParams& p   [[buffer(11)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint hv = tgid.x;
    const uint b_idx = tgid.y;
    const bool is_batched_dec = (p._pad0 != 0u);
    const uint M = p.M;
    if (hv >= p.num_v_heads || M == 0u || (is_batched_dec && b_idx >= M)) return;

    const uint dk = p.d_k;
    const uint dv = p.d_v;
    const uint Hk = p.num_k_heads;
    const uint Hv = p.num_v_heads;
    const uint ratio = max(1u, Hv / max(1u, Hk));
    const uint hk = hv / ratio;
    const int slot = is_batched_dec ? slot_ids[b_idx] : slot_ids[0];
    const uint t_start = is_batched_dec ? b_idx : 0u;
    const uint t_end = is_batched_dec ? (b_idx + 1u) : min(M, 8u);

    if (slot <= 0 || uint(slot) >= p.num_state_rows || dk == 0u || dv == 0u) {
        if (tid < dv) {
            for (uint t = t_start; t < t_end; ++t) {
                Y_out[ulong(t) * ulong(Hv * dv) + ulong(hv * dv + tid)] = bfloat(0.0f);
            }
        }
        return;
    }

    threadgroup bfloat tg_y[8 * 128];
    threadgroup float  tg_sq[4];
    threadgroup float  tg_inv;

    const ulong row_stride = ulong(p.state_row_stride_f32);
    const ulong head_elems = ulong(dv) * ulong(dk);
    const ulong head_off = ulong(p.s_offset_f32) + ulong(hv) * head_elems;
    const ulong slot_off = ulong(uint(slot)) * row_stride;
    const uint k0 = lane * 4u;

    for (uint v = simd_id; v < dv; v += 8u) {
        const ulong layer_v_off = head_off + ulong(v) * ulong(dk);
        const ulong s_row_base = slot_off + layer_v_off;
        const bool vec_ok = (k0 + 3u < dk) && ((s_row_base & 3ull) == 0ull);
        float4 s_reg = float4(0.0f);
        if (vec_ok) {
            s_reg = *reinterpret_cast<device const float4*>(state_pool + s_row_base + k0);
        } else {
            GRAIN_UNROLL_FULL
            for (uint j = 0u; j < 4u; ++j) {
                if (k0 + j < dk) s_reg[j] = state_pool[s_row_base + k0 + j];
            }
        }
        for (uint t = t_start; t < t_end; ++t) {
            const ulong qk_base = ulong(t) * ulong(Hk * dk) + ulong(hk * dk);
            float4 k_reg = float4(0.0f);
            float4 q_reg = float4(0.0f);
            if (k0 + 3u < dk && ((qk_base & 3ull) == 0ull)) {
                k_reg = *reinterpret_cast<device const float4*>(K_f32 + qk_base + k0);
                q_reg = *reinterpret_cast<device const float4*>(Q_f32 + qk_base + k0);
            } else {
                GRAIN_UNROLL_FULL
                for (uint j = 0u; j < 4u; ++j) {
                    if (k0 + j < dk) {
                        k_reg[j] = K_f32[qk_base + k0 + j];
                        q_reg[j] = Q_f32[qk_base + k0 + j];
                    }
                }
            }
            const float v_val = float(V_bf16[ulong(t) * ulong(Hv * dv) + ulong(hv * dv + v)]);
            const float d_val = decay_f32[ulong(t) * ulong(Hv) + ulong(hv)];
            const float b_val = beta_f32[ulong(t) * ulong(Hv) + ulong(hv)];

            s_reg *= d_val;
            const float v_pred = simd_sum(dot(s_reg, k_reg));
            const float delta = b_val * (v_val - v_pred);
            s_reg = fma(float4(delta), k_reg, s_reg);

            if (p.is_spec_verify != 0u) {
                const ulong snap_base = ulong(t) * row_stride + layer_v_off;
                if (k0 + 3u < dk && ((snap_base & 3ull) == 0ull)) {
                    *reinterpret_cast<device float4*>(spec_snapshots + snap_base + k0) = s_reg;
                } else {
                    GRAIN_UNROLL_FULL
                    for (uint j = 0u; j < 4u; ++j) {
                        if (k0 + j < dk) spec_snapshots[snap_base + k0 + j] = s_reg[j];
                    }
                }
            }
            const float y_val = simd_sum(dot(s_reg, q_reg));
            if (lane == 0u) {
                tg_y[(t - t_start) * 128u + v] = bfloat(y_val);
            }
        }
        if (p.is_spec_verify == 0u) {
            if (vec_ok) {
                *reinterpret_cast<device float4*>(state_pool + s_row_base + k0) = s_reg;
            } else {
                GRAIN_UNROLL_FULL
                for (uint j = 0u; j < 4u; ++j) {
                    if (k0 + j < dk) state_pool[s_row_base + k0 + j] = s_reg[j];
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = t_start; t < t_end; ++t) {
        const float yv = (tid < dv) ? float(tg_y[(t - t_start) * 128u + tid]) : 0.0f;
        if (simd_id < 4u) {
            const float ssq = simd_sum(yv * yv);
            if (lane == 0u) tg_sq[simd_id] = ssq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            const float tsq = simd_sum((lane < 4u) ? tg_sq[lane] : 0.0f);
            if (lane == 0u) tg_inv = rsqrt(tsq / float(dv) + p.rms_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < dv) {
            const ulong out_idx = ulong(t) * ulong(Hv * dv) + ulong(hv * dv + tid);
            const float yn = float(bfloat(yv * tg_inv));
            const float weighted = float(bfloat(yn * norm_w[tid]));
            const float zv = float(Z_bf16[out_idx]);
            const float sig = qwen4_safe_sigmoid_f32(zv);
            const float gate = (p.gate_is_sigmoid != 0u) ? sig : (zv * sig);
            Y_out[out_idx] = bfloat(weighted * gate);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ===========================================================================
// Exact Real Qwen4 Layer-1 PLE Kernels (ple.py & qwen38_quant.py)
// ===========================================================================

// Exact EOS_XOR_MODULO 2-gram & 3-gram hash + FP8 E4M3 table gather -> BF16 [M, H].
// Dispatch: grid = (16, 1, 1), tg = (128, 1, 1) (1 TG per head, 1 thread per head dim 0..127)
[[kernel]] void qwen4_ple_hash_gather_fp8_bf16(
    device const int* token_ids      [[buffer(0)]],
    device const int* positions      [[buffer(1)]],
    device const int* slot_ids       [[buffer(2)]],
    device const long* multipliers   [[buffer(3)]], // [3]
    device const long* vocab_sizes   [[buffer(4)]], // [16]
    device const long* offsets       [[buffer(5)]], // [16]
    device const uchar* table_fp8    [[buffer(6)]], // [table_rows, 128] F8_E4M3
    device long* state_pool_i64      [[buffer(7)]],
    device long* spec_snaps_i64      [[buffer(8)]],
    device bfloat* ple_emb_out       [[buffer(9)]], // [M, 2048]
    constant Qwen4PleParams& p       [[buffer(10)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    const uint head = tgid;
    const uint head_dim = p.H / 16u;
    if (head >= 16u || tid >= head_dim || p.M == 0u) return;

    const ulong row_stride_i64 = ulong(p.state_row_stride_bf16) / 4ull;
    const int slot = slot_ids[0];
    const bool valid_slot = (slot > 0) && (uint(slot) < p.num_state_rows);
    const ulong hist_base = valid_slot ? (ulong(uint(slot)) * row_stride_i64 + ulong(p.ple_hist_offset_i64)) : 0ull;

    const long eos = long(p.eos_token_id);
    // Uninitialized fresh slot holds 0 -> treat pos==0 as fresh (EOS history).
    long prev0 = (valid_slot && positions[0] > 0) ? state_pool_i64[hist_base + 0ull] : eos;
    long prev1 = (valid_slot && positions[0] > 0) ? state_pool_i64[hist_base + 1ull] : eos;

    const long f0 = multipliers[0];
    const long f1 = multipliers[1];
    const long f2 = multipliers[2];
    const long vsize = vocab_sizes[head];
    const long off_h = offsets[head];

    for (uint t = 0u; t < p.M; ++t) {
        const ulong out_idx = ulong(t) * ulong(p.H) + ulong(head * head_dim + tid);
        if (positions[t] < 0 || p.ple_active == 0u || p.table_rows == 0u) {
            ple_emb_out[out_idx] = bfloat(0.0f);
        } else {
            if (positions[t] == 0) {
                prev0 = eos;
                prev1 = eos;
            }
            const long tok = long(token_ids[t]);
            const long ctx0 = (prev1 == eos) ? eos : prev1;
            const long ctx1 = (prev1 == eos || prev0 == eos) ? eos : prev0;
            long mixed = (tok * f0) ^ (ctx0 * f1);
            if (head >= 8u) {
                mixed ^= (ctx1 * f2);
            }
            // Non-negative modulo matching Python `%` for positive vsize.
            long rem = mixed % vsize;
            if (rem < 0l) rem += vsize;
            const ulong row_id = ulong(rem + off_h);
            if (row_id < ulong(p.table_rows)) {
                const uchar raw_b = table_fp8[row_id * ulong(head_dim) + ulong(tid)];
                ple_emb_out[out_idx] = bfloat(qwen4_decode_e4m3fn_f32(raw_b) * p.weight_scale);
            } else {
                ple_emb_out[out_idx] = bfloat(0.0f);
            }
            prev0 = prev1;
            prev1 = tok;
        }
        if (p.is_spec_verify != 0u && valid_slot && head == 0u && tid == 0u) {
            const ulong snap_hist = ulong(t) * row_stride_i64 + ulong(p.ple_hist_offset_i64);
            spec_snaps_i64[snap_hist + 0ull] = prev0;
            spec_snaps_i64[snap_hist + 1ull] = prev1;
        }
    }
    if (p.is_spec_verify == 0u && valid_slot && head == 0u && tid == 0u) {
        state_pool_i64[hist_base + 0ull] = prev0;
        state_pool_i64[hist_base + 1ull] = prev1;
    }
}

// Exact EOS_XOR_MODULO 2-gram & 3-gram hash + NVFP4 (block-16 E2M1 + E4M3FN + FP32 weight_scale_2) table gather -> BF16 [M, H].
// Dispatch: grid = (16, 1, 1), tg = (128, 1, 1) (1 TG per head, 1 thread per head dim 0..127)
[[kernel]] void qwen4_ple_ngram_gather_nvfp4(
    device const int* token_ids      [[buffer(0)]],
    device const int* positions      [[buffer(1)]],
    device const int* slot_ids       [[buffer(2)]],
    device const long* multipliers   [[buffer(3)]], // [3]
    device const long* vocab_sizes   [[buffer(4)]], // [16]
    device const long* offsets       [[buffer(5)]], // [16]
    device const uchar* table_u8     [[buffer(6)]], // [table_rows, head_dim / 2] packed E2M1 (lo=even, hi=odd)
    device const uchar* scales_u8    [[buffer(7)]], // [table_rows, head_dim / 16] F8_E4M3FN
    device long* state_pool_i64      [[buffer(8)]],
    device long* spec_snaps_i64      [[buffer(9)]],
    device bfloat* ple_emb_out       [[buffer(10)]], // [M, 2048]
    constant Qwen4PleParams& p       [[buffer(11)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    const uint head = tgid;
    const uint head_dim = p.H / 16u;
    if (head >= 16u || tid >= head_dim || p.M == 0u) return;

    const ulong row_stride_i64 = ulong(p.state_row_stride_bf16) / 4ull;
    const int slot = slot_ids[0];
    const bool valid_slot = (slot > 0) && (uint(slot) < p.num_state_rows);
    const ulong hist_base = valid_slot ? (ulong(uint(slot)) * row_stride_i64 + ulong(p.ple_hist_offset_i64)) : 0ull;

    const long eos = long(p.eos_token_id);
    // Uninitialized fresh slot holds 0 -> treat pos==0 as fresh (EOS history).
    long prev0 = (valid_slot && positions[0] > 0) ? state_pool_i64[hist_base + 0ull] : eos;
    long prev1 = (valid_slot && positions[0] > 0) ? state_pool_i64[hist_base + 1ull] : eos;

    const long f0 = multipliers[0];
    const long f1 = multipliers[1];
    const long f2 = multipliers[2];
    const long vsize = vocab_sizes[head];
    const long off_h = offsets[head];
    const ulong row_bytes_w = ulong(head_dim >> 1u);
    const ulong row_bytes_s = ulong(head_dim >> 4u);

    for (uint t = 0u; t < p.M; ++t) {
        const ulong out_idx = ulong(t) * ulong(p.H) + ulong(head * head_dim + tid);
        if (positions[t] < 0 || p.ple_active == 0u || p.table_rows == 0u) {
            ple_emb_out[out_idx] = bfloat(0.0f);
        } else {
            if (positions[t] == 0) {
                prev0 = eos;
                prev1 = eos;
            }
            const long tok = long(token_ids[t]);
            const long ctx0 = (prev1 == eos) ? eos : prev1;
            const long ctx1 = (prev1 == eos || prev0 == eos) ? eos : prev0;
            long mixed = (tok * f0) ^ (ctx0 * f1);
            if (head >= 8u) {
                mixed ^= (ctx1 * f2);
            }
            // Non-negative modulo matching Python `%` for positive vsize.
            long rem = mixed % vsize;
            if (rem < 0l) rem += vsize;
            const ulong row_id = ulong(rem + off_h);
            if (row_id < ulong(p.table_rows)) {
                const uchar packed = table_u8[row_id * row_bytes_w + ulong(tid >> 1u)];
                const uchar nib = ((tid & 1u) != 0u) ? (packed >> 4u) : (packed & 0xFu);
                const float e2m1_val = qwen4_decode_fp4_e2m1_f32(nib);
                const float sc = qwen4_decode_e4m3fn_f32(scales_u8[row_id * row_bytes_s + ulong(tid >> 4u)]);
                ple_emb_out[out_idx] = bfloat(e2m1_val * sc * p.weight_scale);
            } else {
                ple_emb_out[out_idx] = bfloat(0.0f);
            }
            prev0 = prev1;
            prev1 = tok;
        }
        if (p.is_spec_verify != 0u && valid_slot && head == 0u && tid == 0u) {
            const ulong snap_hist = ulong(t) * row_stride_i64 + ulong(p.ple_hist_offset_i64);
            spec_snaps_i64[snap_hist + 0ull] = prev0;
            spec_snaps_i64[snap_hist + 1ull] = prev1;
        }
    }
    if (p.is_spec_verify == 0u && valid_slot && head == 0u && tid == 0u) {
        state_pool_i64[hist_base + 0ull] = prev0;
        state_pool_i64[hist_base + 1ull] = prev1;
    }
}

// Wave 2B Parallel Layer-1 PLE NVFP4 Gather for prefill (M >= 32):
// Parallelizes across ALL (head = 0..15, t = 0..M-1) so all 20 GPU cores hide random
// DRAM latency across the 10.24 GiB NVFP4 table! Strictly read-only on state_pool_i64
// (for t <= 1) -> zero RAW/WAR data race; paired with 1-thread qwen4_ple_hist_update_i64.
// Dispatch: grid = (16, M, 1), tg = (128, 1, 1)
[[kernel]] void qwen4_ple_ngram_gather_nvfp4_prefill(
    device const int* token_ids      [[buffer(0)]],
    device const int* positions      [[buffer(1)]],
    device const int* slot_ids       [[buffer(2)]],
    device const long* multipliers   [[buffer(3)]], // [3]
    device const long* vocab_sizes   [[buffer(4)]], // [16]
    device const long* offsets       [[buffer(5)]], // [16]
    device const uchar* table_u8     [[buffer(6)]], // [table_rows, head_dim / 2] packed E2M1
    device const uchar* scales_u8    [[buffer(7)]], // [table_rows, head_dim / 16] F8_E4M3FN
    device const long* state_pool_i64[[buffer(8)]],
    device bfloat* ple_emb_out       [[buffer(9)]], // [M, 2048]
    constant Qwen4PleParams& p       [[buffer(10)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    const uint head = tgid.x;
    const uint t = tgid.y;
    const uint head_dim = p.H / 16u;
    if (head >= 16u || t >= p.M || tid >= head_dim || p.M == 0u) return;

    const ulong out_idx = ulong(t) * ulong(p.H) + ulong(head * head_dim + tid);
    const int pos_t = positions[t];
    if (pos_t < 0 || p.ple_active == 0u || p.table_rows == 0u) {
        ple_emb_out[out_idx] = bfloat(0.0f);
        return;
    }

    const long eos = long(p.eos_token_id);
    long prev0 = eos;
    long prev1 = eos;
    if (pos_t > 0) {
        const ulong row_stride_i64 = ulong(p.state_row_stride_bf16) / 4ull;
        const int slot = slot_ids[0];
        const bool valid_slot = (slot > 0) && (uint(slot) < p.num_state_rows);
        const ulong hist_base = valid_slot
            ? (ulong(uint(slot)) * row_stride_i64 + ulong(p.ple_hist_offset_i64))
            : 0ull;
        if (t == 0u) {
            if (valid_slot) {
                prev0 = state_pool_i64[hist_base + 0ull];
                prev1 = state_pool_i64[hist_base + 1ull];
            }
        } else if (t == 1u) {
            const int pos0 = positions[0];
            if (pos0 >= 0) {
                prev1 = long(token_ids[0]);
                prev0 = (pos0 == 0) ? eos : (valid_slot ? state_pool_i64[hist_base + 1ull] : eos);
            } else if (valid_slot) {
                prev0 = state_pool_i64[hist_base + 0ull];
                prev1 = state_pool_i64[hist_base + 1ull];
            }
        } else {
            const int pos_m1 = positions[t - 1u];
            if (pos_m1 >= 0) {
                prev1 = long(token_ids[t - 1u]);
                if (pos_m1 == 0) {
                    prev0 = eos;
                } else {
                    const int pos_m2 = positions[t - 2u];
                    prev0 = (pos_m2 >= 0) ? long(token_ids[t - 2u]) : eos;
                }
            }
        }
    }

    const long tok = long(token_ids[t]);
    const long ctx0 = (prev1 == eos) ? eos : prev1;
    const long ctx1 = (prev1 == eos || prev0 == eos) ? eos : prev0;
    long mixed = (tok * multipliers[0]) ^ (ctx0 * multipliers[1]);
    if (head >= 8u) {
        mixed ^= (ctx1 * multipliers[2]);
    }
    const long vsize = vocab_sizes[head];
    long rem = mixed % vsize;
    if (rem < 0l) rem += vsize;
    const ulong row_id = ulong(rem + offsets[head]);
    if (row_id < ulong(p.table_rows)) {
        const ulong row_bytes_w = ulong(head_dim >> 1u);
        const ulong row_bytes_s = ulong(head_dim >> 4u);
        const uchar packed = table_u8[row_id * row_bytes_w + ulong(tid >> 1u)];
        const uchar nib = ((tid & 1u) != 0u) ? (packed >> 4u) : (packed & 0xFu);
        const float e2m1_val = qwen4_decode_fp4_e2m1_f32(nib);
        const float sc = qwen4_decode_e4m3fn_f32(scales_u8[row_id * row_bytes_s + ulong(tid >> 4u)]);
        ple_emb_out[out_idx] = bfloat(e2m1_val * sc * p.weight_scale);
    } else {
        ple_emb_out[out_idx] = bfloat(0.0f);
    }
}

// Race-free 1-thread n-gram history update after parallel PLE gather (strictly null-row-0 immutable!).
// Dispatch: grid = (1, 1, 1), tg = (1, 1, 1)
[[kernel]] void qwen4_ple_hist_update_i64(
    device const int* token_ids      [[buffer(0)]],
    device const int* positions      [[buffer(1)]],
    device const int* slot_ids       [[buffer(2)]],
    device long* state_pool_i64      [[buffer(3)]],
    constant Qwen4PleParams& p       [[buffer(4)]],
    uint tid                         [[thread_position_in_grid]])
{
    if (tid != 0u || p.M == 0u || p.ple_active == 0u || p.table_rows == 0u) return;
    const int slot = slot_ids[0];
    if (slot <= 0 || uint(slot) >= p.num_state_rows) return;

    // Binary search valid prefix [0..valid_M) where positions[t] >= 0
    uint lo = 0u;
    uint hi = p.M;
    while (lo < hi) {
        const uint mid = (lo + hi) >> 1u;
        if (positions[mid] >= 0) lo = mid + 1u;
        else                     hi = mid;
    }
    const uint valid_M = lo;
    if (valid_M == 0u) return;

    const ulong row_stride_i64 = ulong(p.state_row_stride_bf16) / 4ull;
    const ulong hist_base = ulong(uint(slot)) * row_stride_i64 + ulong(p.ple_hist_offset_i64);
    const long eos = long(p.eos_token_id);
    const uint last = valid_M - 1u;
    const long end_prev1 = long(token_ids[last]);
    long end_prev0 = eos;
    if (positions[last] == 0) {
        end_prev0 = eos;
    } else if (last >= 1u) {
        end_prev0 = long(token_ids[last - 1u]);
    } else {
        end_prev0 = state_pool_i64[hist_base + 1ull];
    }
    state_pool_i64[hist_base + 0ull] = end_prev0;
    state_pool_i64[hist_base + 1ull] = end_prev1;
}

// Wave 2B Padded-Row Router Mask: sets expert_ids[m, :] = -1 and expert_weights[m, :] = 0.0
// whenever positions[m] < 0 so moe_sort_tokens_by_expert skips padded tail tokens -> ZERO wasted MoE work!
// Dispatch: grid = (div_ceil(M * top_k, 256), 1, 1), tg = (256, 1, 1)
[[kernel]] void qwen4_mask_padded_router_topk(
    device const int* positions          [[buffer(0)]], // [M]
    device int* expert_ids               [[buffer(1)]], // [M * top_k]
    device float* expert_weights         [[buffer(2)]], // [M * top_k]
    constant GrainMoeGroupedNaxParams& p [[buffer(3)]],
    uint gid                             [[thread_position_in_grid]])
{
    const uint total_slots = p.M * p.top_k;
    if (gid >= total_slots || p.top_k == 0u) return;
    const uint m = gid / p.top_k;
    if (positions[m] < 0) {
        expert_ids[gid] = -1;
        expert_weights[gid] = 0.0f;
    }
}

// Fused PLE norm_key + norm_query + sqrt(|dot|)*sign gate + sigmoid(gate)*value + norm_conv.
// Dispatch: grid = (S, M, 1), tg = (256, 1, 1)
[[kernel]] void qwen4_ple_gate_bf16(
    device const bfloat* ple_key     [[buffer(0)]], // [M, S*H]
    device const bfloat* ple_val     [[buffer(1)]], // [M, H]
    device const bfloat* streams     [[buffer(2)]], // [M, S*H]
    device const float* nk_gain      [[buffer(3)]], // [S*H] (1 + norm_key.weight)
    device const float* nq_gain      [[buffer(4)]], // [S*H] (1 + norm_query.weight)
    device const float* nc_gain      [[buffer(5)]], // [S*H] (1 + norm_conv.weight)
    device const int* positions      [[buffer(6)]],
    device bfloat* gated_out         [[buffer(7)]], // [M, S*H]
    device bfloat* norm_conv_out     [[buffer(8)]], // [M, S*H]
    constant Qwen4PleParams& p       [[buffer(9)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint s = tgid.x;
    const uint m = tgid.y;
    if (m >= p.M || s >= p.S || p.H == 0u) return;
    const ulong sh_base = (ulong(m) * ulong(p.S) + ulong(s)) * ulong(p.H);
    const ulong g_base = ulong(s) * ulong(p.H);

    if (positions[m] < 0 || p.ple_active == 0u) {
        for (uint h = tid; h < p.H; h += 256u) {
            gated_out[sh_base + h] = bfloat(0.0f);
            norm_conv_out[sh_base + h] = bfloat(0.0f);
        }
        return;
    }

    threadgroup float tg_k[8];
    threadgroup float tg_q[8];
    threadgroup float tg_dot[8];
    threadgroup float tg_inv_k;
    threadgroup float tg_inv_q;
    threadgroup float tg_sg;
    threadgroup float tg_inv_g;

    float k_sq = 0.0f;
    float q_sq = 0.0f;
    for (uint h = tid; h < p.H; h += 256u) {
        const float kv = float(ple_key[sh_base + h]);
        const float qv = float(streams[sh_base + h]);
        k_sq = fma(kv, kv, k_sq);
        q_sq = fma(qv, qv, q_sq);
    }
    const float sk = simd_sum(k_sq);
    const float sq = simd_sum(q_sq);
    if (lane == 0u) { tg_k[simd_id] = sk; tg_q[simd_id] = sq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        const float tk = simd_sum((lane < 8u) ? tg_k[lane] : 0.0f);
        const float tq = simd_sum((lane < 8u) ? tg_q[lane] : 0.0f);
        if (lane == 0u) {
            tg_inv_k = rsqrt(tk / float(p.H) + p.rms_eps);
            tg_inv_q = rsqrt(tq / float(p.H) + p.rms_eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_k = tg_inv_k;
    const float inv_q = tg_inv_q;
    float ldot = 0.0f;
    for (uint h = tid; h < p.H; h += 256u) {
        const float kn = float(bfloat(float(ple_key[sh_base + h]) * inv_k * nk_gain[g_base + h]));
        const float qn = float(bfloat(float(streams[sh_base + h]) * inv_q * nq_gain[g_base + h]));
        ldot = fma(kn, qn, ldot);
    }
    const float sdot = simd_sum(ldot);
    if (lane == 0u) tg_dot[simd_id] = sdot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        const float tdot = simd_sum((lane < 8u) ? tg_dot[lane] : 0.0f);
        if (lane == 0u) {
            const float g_raw = tdot * rsqrt(float(p.H));
            const float g_mag = sqrt(max(fabs(g_raw), 1e-6f));
            const float g_signed = (g_raw > 0.0f) ? g_mag : ((g_raw < 0.0f) ? -g_mag : 0.0f);
            tg_sg = qwen4_safe_sigmoid_f32(g_signed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float sg = tg_sg;
    const ulong v_base = ulong(m) * ulong(p.H);
    float g_sq = 0.0f;
    for (uint h = tid; h < p.H; h += 256u) {
        const bfloat gv = bfloat(sg * float(ple_val[v_base + h]));
        gated_out[sh_base + h] = gv;
        const float gf = float(gv);
        g_sq = fma(gf, gf, g_sq);
    }
    const float sgsq = simd_sum(g_sq);
    if (lane == 0u) tg_k[simd_id] = sgsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        const float tgsq = simd_sum((lane < 8u) ? tg_k[lane] : 0.0f);
        if (lane == 0u) {
            tg_inv_g = rsqrt(tgsq / float(p.H) + p.rms_eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_g = tg_inv_g;
    for (uint h = tid; h < p.H; h += 256u) {
        norm_conv_out[sh_base + h] = bfloat(float(gated_out[sh_base + h]) * inv_g * nc_gain[g_base + h]);
    }
}

// Causal depthwise dilated conv1d (kernel_size=4, dilation=3, state_len=9) + SiLU + add (gated + conv) -> streams.
// Dispatch: grid = (div_ceil(S*H, 256), 1, 1), tg = (256, 1, 1)
[[kernel]] void qwen4_ple_conv1d_d3_add_bf16(
    device const bfloat* gated_in    [[buffer(0)]], // [M, S*H]
    device const bfloat* norm_in     [[buffer(1)]], // [M, S*H]
    device const bfloat* conv_w      [[buffer(2)]], // [S*H, 4]
    device const int* positions      [[buffer(3)]],
    device const int* slot_ids       [[buffer(4)]],
    device bfloat* state_pool_bf16   [[buffer(5)]],
    device bfloat* spec_snaps_bf16   [[buffer(6)]],
    device bfloat* streams           [[buffer(7)]], // [M, S*H] in-place residual += gated + conv
    constant Qwen4PleParams& p       [[buffer(8)]],
    uint c                           [[thread_position_in_grid]])
{
    const uint C = p.S * p.H;
    if (c >= C || p.M == 0u || p.ple_active == 0u) return;

    const ulong row_stride_bf16 = ulong(p.state_row_stride_bf16);
    const int slot = slot_ids[0];
    const bool valid_slot = (slot > 0) && (uint(slot) < p.num_state_rows);
    const ulong chan_off = ulong(p.ple_conv_offset_bf16) + ulong(c) * 9ull;
    const ulong s_base = valid_slot ? (ulong(uint(slot)) * row_stride_bf16 + chan_off) : 0ull;

    float h_st[9];
    GRAIN_UNROLL_FULL
    for (uint i = 0u; i < 9u; ++i) {
        h_st[i] = valid_slot ? float(state_pool_bf16[s_base + i]) : 0.0f;
    }

    const ulong w_base = ulong(c) * 4ull;
    const float w0 = float(conv_w[w_base + 0ull]);
    const float w1 = float(conv_w[w_base + 1ull]);
    const float w2 = float(conv_w[w_base + 2ull]);
    const float w3 = float(conv_w[w_base + 3ull]);

    for (uint t = 0u; t < p.M; ++t) {
        const ulong off = ulong(t) * ulong(C) + ulong(c);
        if (positions[t] >= 0) {
            if (positions[t] == 0) {
                GRAIN_UNROLL_FULL
                for (uint i = 0u; i < 9u; ++i) h_st[i] = 0.0f;
            }
            const float x_cur = float(norm_in[off]);
            const float acc = fma(x_cur, w3, fma(h_st[6], w2, fma(h_st[3], w1, h_st[0] * w0)));
            const float rounded = float(bfloat(acc));
            const float conv_v = float(bfloat(rounded * qwen4_safe_sigmoid_f32(rounded)));
            const float ple_out = float(bfloat(float(gated_in[off]) + conv_v));
            streams[off] = bfloat(float(streams[off]) + ple_out);

            GRAIN_UNROLL_FULL
            for (uint i = 0u; i < 8u; ++i) h_st[i] = h_st[i + 1u];
            h_st[8] = x_cur;
        }
        if (p.is_spec_verify != 0u && valid_slot) {
            const ulong snap_base = ulong(t) * row_stride_bf16 + chan_off;
            GRAIN_UNROLL_FULL
            for (uint i = 0u; i < 9u; ++i) spec_snaps_bf16[snap_base + i] = bfloat(h_st[i]);
        }
    }
    if (p.is_spec_verify == 0u && valid_slot) {
        GRAIN_UNROLL_FULL
        for (uint i = 0u; i < 9u; ++i) state_pool_bf16[s_base + i] = bfloat(h_st[i]);
    }
}

// ===========================================================================
// Exact Real Qwen4 MTP Feedback Norm & DFlash2 Grouped Conv Kernels
// ===========================================================================

// Exact b12x/sequence/mtp_feedback/reference.py normalization:
//   emb_norm[m, 0..H)       = rmsnorm(embed[m, 0..H), 1 + pre_fc_norm_embedding[0..H))
//   state_norm[m, 0..S*H)   = rmsnorm_flat(multi_state[m, 0..S*H), 1 + pre_fc_norm_hidden[0..S*H))
// Note: `emb_gain` and `state_gain` are pre-added FP32 `(1.0 + w)`.
// Dispatch: grid = (2, M, 1), tg = (256, 1, 1) (tgid.x == 0 -> embed [H], tgid.x == 1 -> state [S*H])
[[kernel]] void qwen4_mtp_feedback_norm_bf16(
    device const bfloat* embed       [[buffer(0)]],
    device const bfloat* multi_state [[buffer(1)]],
    device const float* emb_gain     [[buffer(2)]],
    device const float* state_gain   [[buffer(3)]],
    device bfloat* emb_norm_out      [[buffer(4)]],
    device bfloat* state_norm_out    [[buffer(5)]],
    constant Qwen4HcDynamicParams& p [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint m = tgid.y;
    if (m >= p.M || p.H == 0u) return;
    const bool is_state = (tgid.x == 1u);
    const uint width = is_state ? (p.S * p.H) : p.H;
    device const bfloat* src = (is_state ? multi_state : embed) + ulong(m) * ulong(width);
    device const float* gain = is_state ? state_gain : emb_gain;
    device bfloat* dst = (is_state ? state_norm_out : emb_norm_out) + ulong(m) * ulong(width);

    threadgroup float tg_sq[8];
    threadgroup float tg_inv;
    float lsq = 0.0f;
    for (uint i = tid; i < width; i += 256u) {
        const float v = float(src[i]);
        lsq = fma(v, v, lsq);
    }
    const float ssq = simd_sum(lsq);
    if (lane == 0u) tg_sq[simd_id] = ssq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        const float tsq = simd_sum((lane < 8u) ? tg_sq[lane] : 0.0f);
        if (lane == 0u) tg_inv = rsqrt(tsq / float(width) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = tg_inv;
    for (uint i = tid; i < width; i += 256u) {
        dst[i] = bfloat(float(src[i]) * inv_rms * gain[i]);
    }
}

// Add MTP token path [M, H] to 4-stream state path [M, S, H] -> [M, S, H].
// Dispatch: grid = (div_ceil(H, 256), M, 1), tg = (256, 1, 1)
[[kernel]] void qwen4_mtp_add_tok_state_bf16(
    device const bfloat* state_path  [[buffer(0)]],
    device const bfloat* tok_path    [[buffer(1)]],
    device bfloat* streams_out       [[buffer(2)]],
    constant Qwen4StreamParams& p    [[buffer(3)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    const uint h = gid.x;
    const uint m = gid.y;
    if (m >= p.M || h >= p.H) return;
    const float tv = float(tok_path[grain_offset_2d(m, p.H, h)]);
    const ulong base = ulong(m) * ulong(p.S) * ulong(p.H) + ulong(h);
    for (uint s = 0u; s < p.S; ++s) {
        const ulong idx = base + ulong(s) * ulong(p.H);
        streams_out[idx] = bfloat(float(state_path[idx]) + tv);
    }
}

// Exact DFlash2 block-local dynamic depthwise grouped convolution (grouped_convolution.py:19-35).
// Dispatch: grid = (div_ceil(N * H, 256), 1, 1), tg = (256, 1, 1)
[[kernel]] void qwen4_dflash2_grouped_conv_bf16(
    device const bfloat* X           [[buffer(0)]], // [N, H]
    device const bfloat* Delta       [[buffer(1)]], // [N, 2 * TAPS * (H / GROUP)]
    device const bfloat* Base        [[buffer(2)]], // [2, TAPS, H]
    device bfloat* Y                 [[buffer(3)]], // [N, H]
    constant Qwen4DflashConvParams& p [[buffer(4)]],
    uint offset                      [[thread_position_in_grid]])
{
    const uint total = p.N * p.H;
    if (offset >= total || p.H == 0u || p.group_size == 0u) return;
    const uint row = offset / p.H;
    const uint feature = offset - row * p.H;
    const uint in_block = row % p.block_size;
    const uint n_groups = p.H / p.group_size;
    const uint grp = feature / p.group_size;

    auto rn_bf16 = [](float v) -> bfloat {
        uint u = as_type<uint>(v);
        if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
            return as_type<bfloat>(ushort((u >> 16u) | 0x0040u));
        }
        u += 0x7FFFu + ((u >> 16u) & 1u);
        return as_type<bfloat>(ushort(u >> 16u));
    };
    bfloat acc = bfloat(0.0f);
    for (uint tap = 0u; tap < p.taps; ++tap) {
        const float x = (in_block >= tap) ? float(X[offset - tap * p.H]) : 0.0f;
        const ulong d_off = ulong(row) * ulong(p.delta_stride) + ulong((p.side * p.taps + tap) * n_groups + grp);
        const ulong b_off = ulong((p.side * p.taps + tap) * p.H + feature);
        // Explicit IEEE-754 RNE BF16 boundaries matching Hyperflare grouped_convolution.py (cvt.rn.bf16.f32)
        // so Apple Metal fast-math cannot fold away intermediate BF16 rounding.
        const float coeff = float(rn_bf16(float(Base[b_off]) + float(Delta[d_off])));
        const float prod = float(rn_bf16(coeff * x));
        acc = rn_bf16(float(acc) + prod);
    }
    Y[offset] = acc;
}

// ===========================================================================
// M3.5 Exact Persistent-KV DFlash2 Ring & Candidate-Selector Kernels (dflash2.py)
// ===========================================================================

struct Qwen4DflashCtxRingParams {
    uint32_t M;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t window;
    uint32_t layer_idx;
    uint32_t num_state_rows;
    uint32_t has_count_buf;
    uint32_t rotary_dim;   // 0 => head_dim (full RoPE); < head_dim => partial NeoX RoPE matching qk_rmsnorm_rope_bf16
    float    rms_eps;
    float    rope_theta;
    uint32_t pos_shift;    // 0 for DFlash2; 1 for MTP (pair (h[i], x[i+1]) written at unshifted pos i = pos - 1)
    uint32_t _pad2;
};
static_assert(sizeof(Qwen4DflashCtxRingParams) == 48, "Qwen4DflashCtxRingParams must be 48 bytes");

struct Qwen4DraftRingSdpaParams {
    uint32_t nq;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t window;
    uint32_t layer_idx;
    uint32_t num_state_rows;
    uint32_t nkv_blk;         // MTP causal block length (step + 1); unused by DFlash2 (uses nq)
    float    sm_scale;
    uint32_t has_output_gate; // 1 for MTP QSA sigmoid output gate, 0 otherwise
    uint32_t _pad2;
    uint32_t _pad3;
};
static_assert(sizeof(Qwen4DraftRingSdpaParams) == 48, "Qwen4DraftRingSdpaParams must be 48 bytes");

struct Qwen4SelectorParams {
    uint32_t num_rows;
    uint32_t vocab_size;
    uint32_t top_k;
    uint32_t selector_rank;
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
    uint32_t _pad3;
};
static_assert(sizeof(Qwen4SelectorParams) == 32, "Qwen4SelectorParams must be 32 bytes");

// Exact PreparedContext KV writer: applies per-head Qwen3RMSNorm (plain w!) + NeoX RoPE on K_ctx,
// then writes (K_ctx, V_ctx) into persistent BF16 draft_kv_ring[layer_idx, slot, pos % window, hkv, d].
// Strictly preserves null row 0 and skips padded (pos < 0) or unaccepted (t >= accepted_count[0]) rows!
// Dispatch: grid = (num_kv_heads, M, 1), tg = (32, 1, 1)
[[kernel]] void qwen4_dflash2_write_ctx_kv_ring_bf16(
    device const bfloat* K_in         [[buffer(0)]], // [M, Hkv * D]
    device const bfloat* V_in         [[buffer(1)]], // [M, Hkv * D]
    device const float* k_norm_w      [[buffer(2)]], // [D] (plain w, NOT 1+w!)
    device const int* slot_ids        [[buffer(3)]], // [1] (or [M], uses [0])
    device const int* positions       [[buffer(4)]], // [M]
    device const uint* accepted_count [[buffer(5)]], // [1] (optional when has_count_buf != 0)
    device bfloat* ring_k             [[buffer(6)]], // [num_layers, num_state_rows, window, Hkv * D]
    device bfloat* ring_v             [[buffer(7)]], // [num_layers, num_state_rows, window, Hkv * D]
    constant Qwen4DflashCtxRingParams& p [[buffer(8)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    const uint hkv = tgid.x;
    const uint t = tgid.y;
    if (hkv >= p.num_kv_heads || t >= p.M || p.head_dim == 0u || p.window == 0u) return;
    const int slot = slot_ids[0];
    if (slot <= 0 || uint(slot) >= p.num_state_rows) return;
    if (p.has_count_buf != 0u && t >= accepted_count[0]) return;
    const int raw_pos = positions[t];
    if (raw_pos < 0) return;
    const int pos = raw_pos - int(p.pos_shift);
    if (pos < 0) return;

    const uint D = p.head_dim;
    const uint rot_d = (p.rotary_dim == 0u || p.rotary_dim > D) ? D : p.rotary_dim;
    const uint half_rot = rot_d >> 1u;
    const uint kv_stride = p.num_kv_heads * D;
    const ulong src_base = grain_offset_2d(t, kv_stride, hkv * D);
    const uint ring_pos = uint(pos) % p.window;
    const ulong dst_base =
        (((ulong(p.layer_idx) * ulong(p.num_state_rows) + ulong(uint(slot))) * ulong(p.window) + ulong(ring_pos))
         * ulong(kv_stride))
        + ulong(hkv * D);

    float sum_sq = 0.0f;
    for (uint d = lane; d < D; d += 32u) {
        const float kv = float(K_in[src_base + d]);
        sum_sq = fma(kv, kv, sum_sq);
    }
    const float inv_rms = rsqrt(simd_sum(sum_sq) / float(D) + p.rms_eps);

    const float fpos = float(pos);
    const float log_theta = log(p.rope_theta);
    for (uint d = lane; d < half_rot; d += 32u) {
        const uint d2 = d + half_rot;
        // Exact Qwen3RMSNorm (plain w / pre-baked 1+w) -> NeoX RoPE matching qk_rmsnorm_rope_bf16 & dflash2.py:178.
        const float x0 = float(K_in[src_base + d]) * inv_rms * k_norm_w[d];
        const float x1 = float(K_in[src_base + d2]) * inv_rms * k_norm_w[d2];
        const float inv_freq = exp((-float(2u * d) / float(rot_d)) * log_theta);
        const float angle = fpos * inv_freq;
        float c;
        const float s = sincos(angle, c);
        ring_k[dst_base + d]  = bfloat(fma(x0, c, -x1 * s));
        ring_k[dst_base + d2] = bfloat(fma(x1, c,  x0 * s));
    }
    for (uint d = rot_d + lane; d < D; d += 32u) {
        ring_k[dst_base + d] = bfloat(float(K_in[src_base + d]) * inv_rms * k_norm_w[d]);
    }
    for (uint d = lane; d < D; d += 32u) {
        ring_v[dst_base + d] = V_in[src_base + d];
    }
}

// Non-causal GQA DFlash2 draft attention over [persistent_ring_kv (min(base_pos, window)), block_kv (nq=8)].
// Exact match to Hyperflare dflash2.py DraftAttention (causal=False, FP32 online softmax, zero FP8 KV loss!).
// Dispatch: grid = (num_q_heads, nq, 1), tg = (32, 1, 1)
[[kernel]] void qwen4_draft_sdpa_ring_bf16(
    device const bfloat* Q            [[buffer(0)]], // [nq, Hq * D]
    device const bfloat* K_blk        [[buffer(1)]], // [nq, Hkv * D]
    device const bfloat* V_blk        [[buffer(2)]], // [nq, Hkv * D]
    device const bfloat* ring_k       [[buffer(3)]], // [num_layers, num_state_rows, window, Hkv * D]
    device const bfloat* ring_v       [[buffer(4)]], // [num_layers, num_state_rows, window, Hkv * D]
    device const int* slot_ids        [[buffer(5)]], // [1]
    device const int* base_positions  [[buffer(6)]], // [1]
    device bfloat* O                  [[buffer(7)]], // [nq, Hq * D]
    constant Qwen4DraftRingSdpaParams& p [[buffer(8)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    const uint hq = tgid.x;
    const uint q_row = tgid.y;
    if (hq >= p.num_q_heads || q_row >= p.nq || p.head_dim == 0u || p.window == 0u) return;

    const uint D = p.head_dim;
    const uint gqa = max(1u, p.num_q_heads / max(1u, p.num_kv_heads));
    const uint hkv = hq / gqa;
    const uint q_stride = p.num_q_heads * D;
    const uint kv_stride = p.num_kv_heads * D;
    const ulong q_base = grain_offset_2d(q_row, q_stride, hq * D);

    float q_reg[8];
    float o_acc[8];
    GRAIN_UNROLL_FULL
    for (uint j = 0u; j < 8u; ++j) {
        const uint d = lane + j * 32u;
        q_reg[j] = (d < D) ? float(Q[q_base + d]) : 0.0f;
        o_acc[j] = 0.0f;
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;

    const int slot = slot_ids[0];
    const int base_pos = max(0, base_positions[0]);
    const uint hist_len = (slot > 0 && uint(slot) < p.num_state_rows) ? min(uint(base_pos), p.window) : 0u;
    const uint hist_start = uint(base_pos) - hist_len;
    const ulong ring_layer_slot = (ulong(p.layer_idx) * ulong(p.num_state_rows) + ulong(max(0, slot))) * ulong(p.window);

    // 1. Attend over persistent sliding-window context history [hist_start .. base_pos - 1]
    for (uint hi = 0u; hi < hist_len; ++hi) {
        const uint rpos = (hist_start + hi) % p.window;
        const ulong kv_base = (ring_layer_slot + ulong(rpos)) * ulong(kv_stride) + ulong(hkv * D);
        float part = 0.0f;
        GRAIN_UNROLL_FULL
        for (uint j = 0u; j < 8u; ++j) {
            const uint d = lane + j * 32u;
            if (d < D) part = fma(q_reg[j], float(ring_k[kv_base + d]), part);
        }
        const float score = simd_sum(part) * p.sm_scale;
        if (score > m_max) {
            const float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - score);
            m_max = score;
            l_sum = fma(l_sum, alpha, 1.0f);
            GRAIN_UNROLL_FULL
            for (uint j = 0u; j < 8u; ++j) {
                const uint d = lane + j * 32u;
                if (d < D) o_acc[j] = fma(o_acc[j], alpha, float(ring_v[kv_base + d]));
            }
        } else {
            const float w = exp(score - m_max);
            l_sum += w;
            GRAIN_UNROLL_FULL
            for (uint j = 0u; j < 8u; ++j) {
                const uint d = lane + j * 32u;
                if (d < D) o_acc[j] = fma(w, float(ring_v[kv_base + d]), o_acc[j]);
            }
        }
    }

    // 2. Attend non-causally over current parallel proposal block [0 .. nq - 1]
    for (uint bi = 0u; bi < p.nq; ++bi) {
        const ulong kv_base = grain_offset_2d(bi, kv_stride, hkv * D);
        float part = 0.0f;
        GRAIN_UNROLL_FULL
        for (uint j = 0u; j < 8u; ++j) {
            const uint d = lane + j * 32u;
            if (d < D) part = fma(q_reg[j], float(K_blk[kv_base + d]), part);
        }
        const float score = simd_sum(part) * p.sm_scale;
        if (score > m_max) {
            const float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - score);
            m_max = score;
            l_sum = fma(l_sum, alpha, 1.0f);
            GRAIN_UNROLL_FULL
            for (uint j = 0u; j < 8u; ++j) {
                const uint d = lane + j * 32u;
                if (d < D) o_acc[j] = fma(o_acc[j], alpha, float(V_blk[kv_base + d]));
            }
        } else {
            const float w = exp(score - m_max);
            l_sum += w;
            GRAIN_UNROLL_FULL
            for (uint j = 0u; j < 8u; ++j) {
                const uint d = lane + j * 32u;
                if (d < D) o_acc[j] = fma(w, float(V_blk[kv_base + d]), o_acc[j]);
            }
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    GRAIN_UNROLL_FULL
    for (uint j = 0u; j < 8u; ++j) {
        const uint d = lane + j * 32u;
        if (d < D) {
            O[q_base + d] = bfloat(o_acc[j] * inv_l);
        }
    }
}

// Causal GQA MTP draft self-attention over persistent BF16 sliding-window ring
// [hist_start .. max(0, base_pos - 1) - 1] + current recursive rollout KV_blk[0 .. nkv_blk - 1],
// with QSA sigmoid output gate. Exact match to Hyperflare PreparedMTP persistent KV cache.
// Dispatch: grid = (num_q_heads, 1, 1), tg = (32, 1, 1)
[[kernel]] void qwen4_mtp_sdpa_ring_bf16(
    device const bfloat* Q            [[buffer(0)]], // [1, Hq * D]
    device const bfloat* K_blk        [[buffer(1)]], // [K_max, Hkv * D]
    device const bfloat* V_blk        [[buffer(2)]], // [K_max, Hkv * D]
    device const bfloat* ring_k       [[buffer(3)]], // [1, num_state_rows, window, Hkv * D]
    device const bfloat* ring_v       [[buffer(4)]], // [1, num_state_rows, window, Hkv * D]
    device const int* slot_ids        [[buffer(5)]], // [1]
    device const int* base_positions  [[buffer(6)]], // [1] (target base_pos; MTP history ends at max(0, base_pos - 1))
    device const bfloat* gate_in      [[buffer(7)]], // [1, Hq * D]
    device bfloat* O                  [[buffer(8)]], // [1, Hq * D]
    constant Qwen4DraftRingSdpaParams& p [[buffer(9)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    const uint hq = tgid;
    if (hq >= p.num_q_heads || p.head_dim == 0u || p.window == 0u) return;

    const uint D = p.head_dim;
    const uint gqa = max(1u, p.num_q_heads / max(1u, p.num_kv_heads));
    const uint hkv = hq / gqa;
    const uint kv_stride = p.num_kv_heads * D;
    const ulong q_base = ulong(hq) * ulong(D);

    float q_reg[8];
    float o_acc[8];
    GRAIN_UNROLL_FULL
    for (uint j = 0u; j < 8u; ++j) {
        const uint d = lane + j * 32u;
        q_reg[j] = (d < D) ? float(Q[q_base + d]) : 0.0f;
        o_acc[j] = 0.0f;
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;

    const int slot = slot_ids[0];
    const int hist_end = max(0, base_positions[0] - 1);
    const uint hist_len = (slot > 0 && uint(slot) < p.num_state_rows) ? min(uint(hist_end), p.window) : 0u;
    const uint hist_start = uint(hist_end) - hist_len;
    const ulong ring_layer_slot = (ulong(p.layer_idx) * ulong(p.num_state_rows) + ulong(max(0, slot))) * ulong(p.window);

    // 1. Attend over persistent sliding-window MTP KV history [hist_start .. hist_end - 1]
    for (uint hi = 0u; hi < hist_len; ++hi) {
        const uint rpos = (hist_start + hi) % p.window;
        const ulong kv_base = (ring_layer_slot + ulong(rpos)) * ulong(kv_stride) + ulong(hkv * D);
        float part = 0.0f;
        GRAIN_UNROLL_FULL
        for (uint j = 0u; j < 8u; ++j) {
            const uint d = lane + j * 32u;
            if (d < D) part = fma(q_reg[j], float(ring_k[kv_base + d]), part);
        }
        const float score = simd_sum(part) * p.sm_scale;
        if (score > m_max) {
            const float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - score);
            m_max = score;
            l_sum = fma(l_sum, alpha, 1.0f);
            GRAIN_UNROLL_FULL
            for (uint j = 0u; j < 8u; ++j) {
                const uint d = lane + j * 32u;
                if (d < D) o_acc[j] = fma(o_acc[j], alpha, float(ring_v[kv_base + d]));
            }
        } else {
            const float w = exp(score - m_max);
            l_sum += w;
            GRAIN_UNROLL_FULL
            for (uint j = 0u; j < 8u; ++j) {
                const uint d = lane + j * 32u;
                if (d < D) o_acc[j] = fma(w, float(ring_v[kv_base + d]), o_acc[j]);
            }
        }
    }

    // 2. Attend causally over current recursive MTP rollout KV [0 .. nkv_blk - 1]
    const uint nkv_blk = (p.nkv_blk > 0u) ? p.nkv_blk : 1u;
    for (uint bi = 0u; bi < nkv_blk; ++bi) {
        const ulong kv_base = grain_offset_2d(bi, kv_stride, hkv * D);
        float part = 0.0f;
        GRAIN_UNROLL_FULL
        for (uint j = 0u; j < 8u; ++j) {
            const uint d = lane + j * 32u;
            if (d < D) part = fma(q_reg[j], float(K_blk[kv_base + d]), part);
        }
        const float score = simd_sum(part) * p.sm_scale;
        if (score > m_max) {
            const float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - score);
            m_max = score;
            l_sum = fma(l_sum, alpha, 1.0f);
            GRAIN_UNROLL_FULL
            for (uint j = 0u; j < 8u; ++j) {
                const uint d = lane + j * 32u;
                if (d < D) o_acc[j] = fma(o_acc[j], alpha, float(V_blk[kv_base + d]));
            }
        } else {
            const float w = exp(score - m_max);
            l_sum += w;
            GRAIN_UNROLL_FULL
            for (uint j = 0u; j < 8u; ++j) {
                const uint d = lane + j * 32u;
                if (d < D) o_acc[j] = fma(w, float(V_blk[kv_base + d]), o_acc[j]);
            }
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    GRAIN_UNROLL_FULL
    for (uint j = 0u; j < 8u; ++j) {
        const uint d = lane + j * 32u;
        if (d < D) {
            float v = o_acc[j] * inv_l;
            if (p.has_output_gate != 0u) {
                const float g = float(gate_in[q_base + d]);
                v *= (1.0f / (1.0f + exp(-g)));
            }
            O[q_base + d] = bfloat(v);
        }
    }
}

// Helper: compare (v_a, id_a) strictly better than (v_b, id_b) in top-K order (val desc, id asc).
GRAIN_INLINE bool qwen4_topk_better(float va, uint ida, float vb, uint idb) {
    return (ida != 0xFFFFFFFFu) && (idb == 0xFFFFFFFFu || va > vb || (va == vb && ida < idb));
}

// 32-lane register-only Bitonic Sort descending by (val, -id): 15 simd_shuffle_xor ops, ZERO barriers!
GRAIN_INLINE void qwen4_simd32_bitonic_sort_desc(thread float& v, thread uint& id, uint lane) {
    GRAIN_UNROLL_FULL
    for (uint k = 2u; k <= 32u; k <<= 1u) {
        const bool asc = ((lane & k) != 0u);
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            const float ov = simd_shuffle_xor(v, j);
            const uint oid = simd_shuffle_xor(id, j);
            const bool is_hi = ((lane & j) != 0u);
            // We want descending order when !asc (smaller lane gets better), ascending when asc (larger lane gets better)
            const bool want_better = (asc == is_hi);
            const bool other_better = qwen4_topk_better(ov, oid, v, id);
            if (want_better ? other_better : (!other_better && (oid != id || ov != v))) {
                v = ov;
                id = oid;
            }
        }
    }
}

// M3.5b Turbo Exact top-K shortlist extraction over draft logits [num_rows, V] (K <= 16).
// ZERO threadgroup_barrier in entire kernel (single 32-lane simdgroup per TG, 2 KiB TG mem -> max occupancy!).
//   Pass 1: 32 lanes scan coalesced float4s keeping local top-1 (best_v, best_id) in 2 registers.
//   Filter: 15-op register bitonic sort -> exact 16th-best threshold (thresh_v, thresh_id) via simd_broadcast!
//   Pass 2: only the <= K winning lanes check L1-hot slice for any 2nd element >= threshold; simd_any fast-exit!
// Supports 2-stage multi-TG execution (p._pad0 = num_chunks > 1, e.g. 32 -> 7x32=224 TGs saturating all 20 cores!):
//   p._pad0 <= 1: single-stage, grid = (num_rows, 1, 1), tg = (32, 1, 1) -> writes [num_rows, K]
//   p._pad0 >  1: stage-1,      grid = (num_chunks, num_rows, 1), tg = (32, 1, 1) -> writes [num_rows, num_chunks, K]
[[kernel]] void qwen4_dflash2_selector_topk_f32(
    device const float* logits        [[buffer(0)]], // [num_rows, V]
    device float* out_top_vals        [[buffer(1)]], // [num_rows, num_chunks * top_k]
    device int* out_top_ids           [[buffer(2)]], // [num_rows, num_chunks * top_k]
    constant Qwen4SelectorParams& p   [[buffer(3)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    const uint num_chunks = (p._pad0 > 1u) ? p._pad0 : 1u;
    const uint row_idx = (num_chunks > 1u) ? tgid.y : tgid.x;
    const uint chunk_idx = (num_chunks > 1u) ? tgid.x : 0u;
    if (row_idx >= p.num_rows || chunk_idx >= num_chunks || p.vocab_size == 0u || p.top_k == 0u) return;

    const uint K_sel = min(p.top_k, 16u);
    const uint V = p.vocab_size;
    const device float* row_ptr = logits + ulong(row_idx) * ulong(V);

    const uint chunk_raw = grain_div_ceil_u32(V, num_chunks);
    const uint chunk_aligned = (chunk_raw + 3u) & ~3u;
    const uint c_start = min(chunk_idx * chunk_aligned, V);
    const uint c_end = min(c_start + chunk_aligned, V);
    const uint v4_end = c_end & ~3u;

    // Pass 1: Pure coalesced float4 scan with fmax fast-skip (2 registers, ZERO TG writes!)
    float best_v = -INFINITY;
    uint best_id = 0xFFFFFFFFu;
    for (uint v = c_start + lane * 4u; v < v4_end; v += 128u) {
        const float4 fv = *reinterpret_cast<device const float4*>(row_ptr + ulong(v));
        const float m4 = fmax(fmax(fv.x, fv.y), fmax(fv.z, fv.w));
        if (m4 > best_v || (best_id == 0xFFFFFFFFu && !isnan(m4))) {
            if (fv.x > best_v || (best_id == 0xFFFFFFFFu && !isnan(fv.x))) { best_v = fv.x; best_id = v + 0u; }
            if (fv.y > best_v || (best_id == 0xFFFFFFFFu && !isnan(fv.y))) { best_v = fv.y; best_id = v + 1u; }
            if (fv.z > best_v || (best_id == 0xFFFFFFFFu && !isnan(fv.z))) { best_v = fv.z; best_id = v + 2u; }
            if (fv.w > best_v || (best_id == 0xFFFFFFFFu && !isnan(fv.w))) { best_v = fv.w; best_id = v + 3u; }
        }
    }
    if (v4_end + lane < c_end) {
        const uint v = v4_end + lane;
        const float x = row_ptr[v];
        if (x > best_v || (best_id == 0xFFFFFFFFu && !isnan(x))) {
            best_v = x;
            best_id = v;
        }
    }

    // 32-lane register bitonic sort (ZERO barriers!) -> exact K_sel-th threshold
    float sv = best_v;
    uint sid = best_id;
    qwen4_simd32_bitonic_sort_desc(sv, sid, lane);

    const float thresh_v = simd_broadcast(sv, ushort(K_sel - 1u));
    const uint thresh_id = simd_broadcast(sid, ushort(K_sel - 1u));
    const bool is_winner = (best_id != 0xFFFFFFFFu)
        && (thresh_id == 0xFFFFFFFFu || best_v > thresh_v || (best_v == thresh_v && best_id <= thresh_id));
    const uint my_rank = simd_prefix_exclusive_sum(uint(is_winner));

    const ulong dst_base = (ulong(row_idx) * ulong(num_chunks) + ulong(chunk_idx)) * ulong(K_sel);

    threadgroup float tg_cv[256];
    threadgroup uint  tg_cid[256];
    GRAIN_UNROLL_FULL
    for (uint j = 0u; j < 8u; ++j) {
        tg_cv[j * 32u + lane] = -INFINITY;
        tg_cid[j * 32u + lane] = 0xFFFFFFFFu;
    }

    // Pass 2: ONLY the <= K_sel winning lanes scan their L1-hot slice for any OTHER element >= threshold
    bool has_extra = false;
    if (is_winner && my_rank < K_sel) {
        const uint base = my_rank * 16u;
        tg_cv[base] = best_v;
        tg_cid[base] = best_id;
        float cur_min = thresh_v;
        uint cur_min_id = thresh_id;

        #define Q4_P2_INS(val_x, vid_v) do { \
            const float _x = (val_x); \
            const uint _v = (vid_v); \
            if (_v != best_id && !isnan(_x) && (cur_min_id == 0xFFFFFFFFu || _x > cur_min || (_x == cur_min && _v <= cur_min_id))) { \
                has_extra = true; \
                uint pos = K_sel - 1u; \
                while (pos > 0u) { \
                    const float pv = tg_cv[base + pos - 1u]; \
                    const uint pid = tg_cid[base + pos - 1u]; \
                    if (pid == 0xFFFFFFFFu || _x > pv || (_x == pv && _v < pid)) { \
                        tg_cv[base + pos] = pv; \
                        tg_cid[base + pos] = pid; \
                        --pos; \
                    } else { \
                        break; \
                    } \
                } \
                tg_cv[base + pos] = _x; \
                tg_cid[base + pos] = _v; \
                if (tg_cid[base + K_sel - 1u] != 0xFFFFFFFFu) { \
                    cur_min = tg_cv[base + K_sel - 1u]; \
                    cur_min_id = tg_cid[base + K_sel - 1u]; \
                } \
            } \
        } while (0)

        for (uint v = c_start + lane * 4u; v < v4_end; v += 128u) {
            const float4 fv = *reinterpret_cast<device const float4*>(row_ptr + ulong(v));
            const float m4 = fmax(fmax(fv.x, fv.y), fmax(fv.z, fv.w));
            if (cur_min_id == 0xFFFFFFFFu || m4 >= cur_min) {
                Q4_P2_INS(fv.x, v + 0u);
                Q4_P2_INS(fv.y, v + 1u);
                Q4_P2_INS(fv.z, v + 2u);
                Q4_P2_INS(fv.w, v + 3u);
            }
        }
        if (v4_end + lane < c_end) {
            const uint v = v4_end + lane;
            Q4_P2_INS(row_ptr[v], v);
        }
        #undef Q4_P2_INS
    }

    // Exact 1-cycle fast exit when no winning lane had a 2nd element >= threshold!
    if (!simd_any(has_extra)) {
        if (lane < K_sel) {
            out_top_vals[dst_base + ulong(lane)] = sv;
            out_top_ids[dst_base + ulong(lane)] = int((sid != 0xFFFFFFFFu) ? sid : 0u);
        }
        return;
    }

    // SIMD-only exact merge of 256 candidates (8 slots per lane, ZERO threadgroup_barriers!)
    // Each lane i in 0..15 owns sorted list tg_cv[i*16 .. i*16+K_sel-1]; lanes 16..31 are empty!
    uint my_cur = 0u;
    for (uint out_k = 0u; out_k < K_sel; ++out_k) {
        float cv = (lane < K_sel && my_cur < K_sel) ? tg_cv[lane * 16u + my_cur] : -INFINITY;
        uint cid = (lane < K_sel && my_cur < K_sel) ? tg_cid[lane * 16u + my_cur] : 0xFFFFFFFFu;
        uint ct = lane;
        GRAIN_UNROLL_FULL
        for (uint off = 8u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_down(cv, off);
            const uint oid = simd_shuffle_down(cid, off);
            const uint ot = simd_shuffle_down(ct, off);
            if (qwen4_topk_better(ov, oid, cv, cid)) {
                cv = ov; cid = oid; ct = ot;
            }
        }
        const uint win_lane = simd_broadcast(ct, 0u);
        const uint win_id = simd_broadcast(cid, 0u);
        if (lane == 0u) {
            out_top_vals[dst_base + ulong(out_k)] = cv;
            out_top_ids[dst_base + ulong(out_k)] = int((win_id != 0xFFFFFFFFu) ? win_id : 0u);
        }
        if (win_id != 0xFFFFFFFFu && lane == win_lane) {
            my_cur += 1u;
        }
    }
}

// Stage-2 exact SIMD-only merge for 2-stage DFlash2 selector top-K: merges [num_rows, num_chunks * K] -> [num_rows, K].
// Each lane i in 0..num_chunks-1 owns one sorted chunk list of length K -> ZERO threadgroup_barriers! (< 5 us!)
// Dispatch: grid = (num_rows, 1, 1), tg = (32, 1, 1) (supports num_chunks <= 32!)
[[kernel]] void qwen4_dflash2_selector_topk_merge_f32(
    device const float* stage1_vals   [[buffer(0)]], // [num_rows, num_chunks * K]
    device const int* stage1_ids      [[buffer(1)]], // [num_rows, num_chunks * K]
    device float* out_top_vals        [[buffer(2)]], // [num_rows, K]
    device int* out_top_ids           [[buffer(3)]], // [num_rows, K]
    constant Qwen4SelectorParams& p   [[buffer(4)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    if (tgid >= p.num_rows || p.top_k == 0u) return;
    const uint K_sel = min(p.top_k, 16u);
    const uint num_chunks = min(max(p._pad0, 1u), 32u);
    const ulong in_base = ulong(tgid) * ulong(num_chunks * K_sel);
    const ulong out_base = ulong(tgid) * ulong(K_sel);

    uint my_cur = 0u;
    float my_v = -INFINITY;
    uint my_id = 0xFFFFFFFFu;
    if (lane < num_chunks) {
        const ulong idx = in_base + ulong(lane * K_sel);
        const float xv = stage1_vals[idx];
        if (isfinite(xv) || xv == INFINITY) {
            my_v = xv;
            my_id = uint(stage1_ids[idx]);
        }
    }

    for (uint out_k = 0u; out_k < K_sel; ++out_k) {
        float cv = my_v;
        uint cid = my_id;
        uint ct = lane;
        GRAIN_UNROLL_FULL
        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_down(cv, off);
            const uint oid = simd_shuffle_down(cid, off);
            const uint ot = simd_shuffle_down(ct, off);
            if (qwen4_topk_better(ov, oid, cv, cid)) {
                cv = ov; cid = oid; ct = ot;
            }
        }
        const uint win_lane = simd_broadcast(ct, 0u);
        const uint win_id = simd_broadcast(cid, 0u);
        if (lane == 0u) {
            out_top_vals[out_base + ulong(out_k)] = cv;
            out_top_ids[out_base + ulong(out_k)] = int((win_id != 0xFFFFFFFFu) ? win_id : 0u);
        }
        if (win_id != 0xFFFFFFFFu && lane == win_lane) {
            my_cur += 1u;
            if (my_cur < K_sel) {
                const ulong idx = in_base + ulong(lane * K_sel + my_cur);
                const float xv = stage1_vals[idx];
                if (isfinite(xv) || xv == INFINITY) {
                    my_v = xv;
                    my_id = uint(stage1_ids[idx]);
                } else {
                    my_v = -INFINITY;
                    my_id = 0xFFFFFFFFu;
                }
            } else {
                my_v = -INFINITY;
                my_id = 0xFFFFFFFFu;
            }
        }
    }
}

// Exact Hyperflare PreparedCandidateSelector sequential bigram rescoring over top-K shortlist (candidate_selector.py:78-85)!
// For i = 0..num_rows-1:
//   coded = bfloat(predecessor_codebook[prev_tok] * selector_features[i])
//   score[k] = unary[i, k] + dot(successor_codebook[top_ids[i, k]], coded)
//   draft_tokens[i] = top_ids[i, argmax_k(score[k])], draft_probs[i] = softmax(score)[best_k]
// Dispatch: grid = (1, 1, 1), tg = (256, 1, 1)
[[kernel]] void qwen4_dflash2_selector_chain_f32(
    device const float* top_vals      [[buffer(0)]], // [num_rows, top_k]
    device const int* top_ids         [[buffer(1)]], // [num_rows, top_k]
    device const bfloat* sel_feats    [[buffer(2)]], // [num_rows, rank]
    device const bfloat* pred_cb      [[buffer(3)]], // [V, rank]
    device const bfloat* succ_cb      [[buffer(4)]], // [V, rank]
    device const int* draft_block_tok [[buffer(5)]], // [block_size], [0] = anchor
    device int* out_draft_tokens      [[buffer(6)]], // [num_rows]
    device float* out_draft_probs     [[buffer(7)]], // [num_rows]
    constant Qwen4SelectorParams& p   [[buffer(8)]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    if (p.num_rows == 0u || p.vocab_size == 0u || p.top_k == 0u || p.selector_rank == 0u) return;
    const uint K_sel = min(p.top_k, 16u);
    const uint rank = min(p.selector_rank, 512u);

    threadgroup int    tg_prev_tok;
    threadgroup bfloat tg_coded[512];
    threadgroup float  tg_sg[8];
    threadgroup float  tg_scores[16];

    if (tid == 0u) {
        tg_prev_tok = draft_block_tok[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0u; i < p.num_rows; ++i) {
        const uint prev = uint(clamp(tg_prev_tok, 0, int(p.vocab_size - 1u)));
        const ulong pred_base = ulong(prev) * ulong(p.selector_rank);
        const ulong feat_base = ulong(i) * ulong(p.selector_rank);
        for (uint d = tid; d < rank; d += 256u) {
            tg_coded[d] = bfloat(float(pred_cb[pred_base + d]) * float(sel_feats[feat_base + d]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 0u; k < K_sel; ++k) {
            const int cid = top_ids[ulong(i) * ulong(K_sel) + ulong(k)];
            if (cid < 0 || uint(cid) >= p.vocab_size) {
                if (tid == 0u) tg_scores[k] = -INFINITY;
            } else {
                const ulong succ_base = ulong(uint(cid)) * ulong(p.selector_rank);
                float part = 0.0f;
                for (uint d = tid; d < rank; d += 256u) {
                    part = fma(float(succ_cb[succ_base + d]), float(tg_coded[d]), part);
                }
                const float sg_sum = simd_sum(part);
                if (lane == 0u) tg_sg[simd_id] = sg_sum;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (simd_id == 0u) {
                    const float tot = simd_sum((lane < 8u) ? tg_sg[lane] : 0.0f);
                    if (lane == 0u) {
                        tg_scores[k] = top_vals[ulong(i) * ulong(K_sel) + ulong(k)] + tot;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid == 0u) {
            float best_s = -INFINITY;
            int best_id = 0;
            for (uint k = 0u; k < K_sel; ++k) {
                const float sc = tg_scores[k];
                const int cid = top_ids[ulong(i) * ulong(K_sel) + ulong(k)];
                if (isfinite(sc) && (sc > best_s || (sc == best_s && cid < best_id))) {
                    best_s = sc;
                    best_id = cid;
                }
            }
            float z = 0.0f;
            if (isfinite(best_s)) {
                for (uint k = 0u; k < K_sel; ++k) {
                    if (isfinite(tg_scores[k])) {
                        z += exp(tg_scores[k] - best_s);
                    }
                }
            }
            out_draft_tokens[i] = best_id;
            out_draft_probs[i] = (z > 0.0f && isfinite(z)) ? (1.0f / z) : 1.0f;
            tg_prev_tok = best_id;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct Qwen4SamplingParams {
    float    temperature;
    float    top_p;
    float    min_p;
    float    repetition_penalty;
    float    presence_penalty;
    float    frequency_penalty;
    uint32_t top_k;
    uint32_t max_output_tokens;
};
static_assert(sizeof(Qwen4SamplingParams) == 32, "Qwen4SamplingParams must be 32 bytes");

struct Qwen4ForgeStepParams {
    uint32_t token_cap;
    uint32_t vocab_size;
    uint32_t page_tokens;
    uint32_t max_pages_per_seq;
    uint32_t C;
    uint32_t T;
    int32_t  eos_token_id;
    uint32_t max_generated;
    float    temperature;
    float    top_p;
    uint32_t top_k;
    uint32_t _pad0;
};
static_assert(sizeof(Qwen4ForgeStepParams) == 48, "Qwen4ForgeStepParams must be 48 bytes");

struct Qwen4DraftSdpaParams {
    uint32_t nq;
    uint32_t nkv;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t has_output_gate;
    float    sm_scale;
    uint32_t _pad0;
};
static_assert(sizeof(Qwen4DraftSdpaParams) == 32, "Qwen4DraftSdpaParams must be 32 bytes");

struct Qwen4CaptureHiddenParams {
    uint32_t M;
    uint32_t S;
    uint32_t H;
    uint32_t num_cap_layers;
    uint32_t cap_idx;
    uint32_t num_state_rows;
    uint32_t mode; // 0 = single row save_row_buf[0] -> pool[slot_ids[0]], 1 = all M rows -> cand[m, cap_idx]
    uint32_t _pad0;
};
static_assert(sizeof(Qwen4CaptureHiddenParams) == 32, "Qwen4CaptureHiddenParams must be 32 bytes");

struct Qwen4SpecCommitParams {
    uint32_t state_row_stride_f32;
    uint32_t num_state_rows;
    uint32_t max_verify_m;
    uint32_t hidden_elems;
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
    uint32_t _pad3;
};
static_assert(sizeof(Qwen4SpecCommitParams) == 32, "Qwen4SpecCommitParams must be 32 bytes");

struct Qwen4SpecDraftArgmaxParams {
    uint32_t num_rows;
    uint32_t vocab_size;
    uint32_t dst_offset;
    uint32_t update_mtp_next;
};
static_assert(sizeof(Qwen4SpecDraftArgmaxParams) == 16, "Qwen4SpecDraftArgmaxParams must be 16 bytes");

struct Qwen4SpecForgeParams {
    uint32_t max_draft_k;
    uint32_t verify_m;
    uint32_t vocab_size;
    uint32_t page_tokens;
    uint32_t max_pages_per_seq;
    uint32_t C;
    uint32_t T;
    uint32_t num_state_rows;
    uint32_t ring_capacity;
    uint32_t mask_token_id;
    int32_t  eos_token_id;
    uint32_t max_generated;
    float    temperature;
    float    top_p;
    uint32_t top_k;
    uint32_t _pad0;
};
static_assert(sizeof(Qwen4SpecForgeParams) == 64, "Qwen4SpecForgeParams must be 64 bytes");

// Elementwise BF16 residual add: h[m, i] = bfloat(float(h[m, i]) + float(x[m, i])).
[[kernel]] void qwen4_residual_add_bf16(
    device bfloat* h                 [[buffer(0)]],
    device const bfloat* x           [[buffer(1)]],
    constant Qwen4SwigluParams& p    [[buffer(2)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    const uint i = gid.x;
    const uint m = gid.y;
    if (m >= p.M || i >= p.I) {
        return;
    }
    const ulong off = grain_offset_2d(m, p.I, i);
    h[off] = bfloat(float(h[off]) + float(x[off]));
}

// Elementwise BF16 copy: dst[m, i] = src[m, i].
[[kernel]] void qwen4_copy_bf16(
    device const bfloat* src         [[buffer(0)]],
    device bfloat* dst               [[buffer(1)]],
    constant Qwen4SwigluParams& p    [[buffer(2)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    const uint i = gid.x;
    const uint m = gid.y;
    if (m >= p.M || i >= p.I) {
        return;
    }
    const ulong off = grain_offset_2d(m, p.I, i);
    dst[off] = src[off];
}

// Exact FP32 GQA attention for DFlash2 block-8 cross-attention & MTP self-attention (D <= 256).
// Dispatch: grid = (num_q_heads, nq, 1), tg = (32, 1, 1) (1 simdgroup per (hq, q_row)).
[[kernel]] void qwen4_draft_sdpa_bf16(
    device const bfloat* Q           [[buffer(0)]],
    device const bfloat* K           [[buffer(1)]],
    device const bfloat* V           [[buffer(2)]],
    device const bfloat* gate_in     [[buffer(3)]],
    device bfloat* O                 [[buffer(4)]],
    constant Qwen4DraftSdpaParams& p [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint hq = tgid.x;
    const uint q_row = tgid.y;
    if (hq >= p.num_q_heads || q_row >= p.nq || p.head_dim == 0u) {
        return;
    }
    const uint D = p.head_dim;
    const uint gqa = max(1u, p.num_q_heads / max(1u, p.num_kv_heads));
    const uint hkv = hq / gqa;
    const uint q_stride = p.num_q_heads * D;
    const uint kv_stride = p.num_kv_heads * D;
    const ulong q_base = grain_offset_2d(q_row, q_stride, hq * D);

    float q_reg[8];
    float o_acc[8];
    GRAIN_UNROLL_FULL
    for (uint j = 0u; j < 8u; ++j) {
        const uint d = lane + j * 32u;
        q_reg[j] = (d < D) ? float(Q[q_base + d]) : 0.0f;
        o_acc[j] = 0.0f;
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    for (uint k_row = 0u; k_row < p.nkv; ++k_row) {
        const ulong kv_base = grain_offset_2d(k_row, kv_stride, hkv * D);
        float part = 0.0f;
        GRAIN_UNROLL_FULL
        for (uint j = 0u; j < 8u; ++j) {
            const uint d = lane + j * 32u;
            if (d < D) {
                part = fma(q_reg[j], float(K[kv_base + d]), part);
            }
        }
        const float score = simd_sum(part) * p.sm_scale;
        if (score > m_max) {
            const float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - score);
            m_max = score;
            l_sum = fma(l_sum, alpha, 1.0f);
            GRAIN_UNROLL_FULL
            for (uint j = 0u; j < 8u; ++j) {
                const uint d = lane + j * 32u;
                if (d < D) {
                    o_acc[j] = fma(o_acc[j], alpha, float(V[kv_base + d]));
                }
            }
        } else {
            const float w = exp(score - m_max);
            l_sum += w;
            GRAIN_UNROLL_FULL
            for (uint j = 0u; j < 8u; ++j) {
                const uint d = lane + j * 32u;
                if (d < D) {
                    o_acc[j] = fma(w, float(V[kv_base + d]), o_acc[j]);
                }
            }
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    GRAIN_UNROLL_FULL
    for (uint j = 0u; j < 8u; ++j) {
        const uint d = lane + j * 32u;
        if (d < D) {
            float ov = o_acc[j] * inv_l;
            if (p.has_output_gate != 0u) {
                const float g = float(gate_in[q_base + d]);
                ov *= qwen4_safe_sigmoid_f32(g);
            }
            O[q_base + d] = bfloat(ov);
        }
    }
}

// Exact FP32 GDN recurrence for multi-token speculative verification (M = K + 1):
// Reads initial S_{-1} from `state_pool[slot]` WITHOUT mutating `state_pool`, computes
// the exact bit-identical FP32 recurrence for t = 0..M-1, stores each candidate S_t into
// `spec_snapshots[t]`, and writes `Y_out[t]`. Null-row-0 is strictly immutable!
// Dispatch: grid = (div_ceil(head_v_dim, 4), num_heads, 1), tg = (128, 1, 1)
[[kernel]] void qwen4_gdn_spec_verify_fp32(
    device const bfloat* Q                [[buffer(0)]],
    device const bfloat* K                [[buffer(1)]],
    device const bfloat* V                [[buffer(2)]],
    device const float* alpha             [[buffer(3)]],
    device const float* beta              [[buffer(4)]],
    device const int* slot_ids            [[buffer(5)]],
    device const float* state_pool        [[buffer(6)]],
    device float* spec_snapshots          [[buffer(7)]],
    device bfloat* Y_out                  [[buffer(8)]],
    constant GrainGdnStepParams& p        [[buffer(9)]],
    uint3 tgid                            [[threadgroup_position_in_grid]],
    uint simd_id                          [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]])
{
    const uint v = tgid.x * 4u + simd_id;
    const uint h = tgid.y;
    const uint M = p.B;
    if (h >= p.num_heads || v >= p.head_v_dim || M == 0u) {
        return;
    }

    const uint d_k = p.head_k_dim;
    const uint d_v = p.head_v_dim;
    const int slot = slot_ids[0];
    if (slot <= 0 || uint(slot) >= p.num_state_rows || d_k == 0u) {
        if (lane == 0u) {
            for (uint t = 0u; t < M; ++t) {
                Y_out[grain_offset_2d(t, p.out_stride, h * d_v + v)] = bfloat(0.0f);
            }
        }
        return;
    }

    const ulong packed_stride = ulong(p.num_heads) * ulong(d_v) * ulong(d_k);
    const ulong row_stride = (p.state_row_stride > 0u) ? ulong(p.state_row_stride) : packed_stride;
    const ulong head_elems = ulong(d_v) * ulong(d_k);
    const ulong layer_v_off = ulong(p.state_offset_f32) + ulong(h) * head_elems + ulong(v) * ulong(d_k);
    const ulong s_row_base = grain_offset_2d_u64(ulong(uint(slot)), row_stride, 0ull) + layer_v_off;

    if (d_k <= 128u) {
        const uint k0 = lane * 4u;
        const bool s_vec = (k0 + 3u < d_k) && ((s_row_base & 3ull) == 0ull);
        float4 s_reg = float4(0.0f);
        if (s_vec) {
            s_reg = *reinterpret_cast<device const float4*>(state_pool + s_row_base + k0);
        } else {
            GRAIN_UNROLL_FULL
            for (uint j = 0u; j < 4u; ++j) {
                if (k0 + j < d_k) s_reg[j] = state_pool[s_row_base + k0 + j];
            }
        }

        for (uint t = 0u; t < M; ++t) {
            const ulong qk_base = grain_offset_2d(t, p.qkv_stride, h * d_k);
            float4 k_reg = float4(0.0f);
            float4 q_reg = float4(0.0f);
            if (k0 + 3u < d_k && ((qk_base & 3ull) == 0ull)) {
                k_reg = float4(*reinterpret_cast<device const bfloat4*>(K + qk_base + k0));
                q_reg = float4(*reinterpret_cast<device const bfloat4*>(Q + qk_base + k0));
            } else {
                GRAIN_UNROLL_FULL
                for (uint j = 0u; j < 4u; ++j) {
                    if (k0 + j < d_k) {
                        k_reg[j] = float(K[qk_base + k0 + j]);
                        q_reg[j] = float(Q[qk_base + k0 + j]);
                    }
                }
            }
            const float v_val = float(V[grain_offset_2d(t, p.qkv_stride, h * d_v + v)]);
            const float a_val = alpha[grain_offset_2d(t, p.num_heads, h)];
            const float b_val = beta[grain_offset_2d(t, p.num_heads, h)];

            const float v_pred = simd_sum(dot(s_reg, k_reg));
            const float delta = b_val * (v_val - v_pred);
            s_reg = fma(float4(a_val), s_reg, float4(delta) * k_reg);

            const ulong snap_base = ulong(t) * row_stride + layer_v_off;
            if (k0 + 3u < d_k && ((snap_base & 3ull) == 0ull)) {
                *reinterpret_cast<device float4*>(spec_snapshots + snap_base + k0) = s_reg;
            } else {
                GRAIN_UNROLL_FULL
                for (uint j = 0u; j < 4u; ++j) {
                    if (k0 + j < d_k) spec_snapshots[snap_base + k0 + j] = s_reg[j];
                }
            }

            const float y_val = simd_sum(dot(s_reg, q_reg));
            if (lane == 0u) {
                Y_out[grain_offset_2d(t, p.out_stride, h * d_v + v)] = bfloat(y_val);
            }
        }
    } else {
        for (uint t = 0u; t < M; ++t) {
            const ulong qk_base = grain_offset_2d(t, p.qkv_stride, h * d_k);
            const float v_val = float(V[grain_offset_2d(t, p.qkv_stride, h * d_v + v)]);
            const float a_val = alpha[grain_offset_2d(t, p.num_heads, h)];
            const float b_val = beta[grain_offset_2d(t, p.num_heads, h)];
            const ulong src_base = (t == 0u) ? s_row_base : (ulong(t - 1u) * row_stride + layer_v_off);
            const ulong dst_base = ulong(t) * row_stride + layer_v_off;
            device const float* s_src = (t == 0u) ? state_pool : spec_snapshots;

            float vp_part = 0.0f;
            for (uint k = lane; k < d_k; k += 32u) {
                vp_part = fma(s_src[src_base + k], float(K[qk_base + k]), vp_part);
            }
            const float v_pred = simd_sum(vp_part);
            const float delta = b_val * (v_val - v_pred);

            float y_part = 0.0f;
            for (uint k = lane; k < d_k; k += 32u) {
                const float s_new = fma(a_val, s_src[src_base + k], delta * float(K[qk_base + k]));
                spec_snapshots[dst_base + k] = s_new;
                y_part = fma(s_new, float(Q[qk_base + k]), y_part);
            }
            const float y_val = simd_sum(y_part);
            if (lane == 0u) {
                Y_out[grain_offset_2d(t, p.out_stride, h * d_v + v)] = bfloat(y_val);
            }
        }
    }
}

// Zero `state_pool[slot]` at the start of a fresh request (`consumed_tokens == 0`) so reused
// continuation slots never leak prior request GDN S_t state. Null-row-0 is strictly immutable!
[[kernel]] void qwen4_zero_gdn_state_if_fresh(
    device const int* request_slots       [[buffer(0)]],
    device const long* consumed_tokens    [[buffer(1)]],
    device float* state_pool              [[buffer(2)]],
    constant Qwen4SpecCommitParams& p     [[buffer(3)]],
    uint gid                              [[thread_position_in_grid]])
{
    const int slot = request_slots[0];
    if (slot <= 0 || uint(slot) >= p.num_state_rows || consumed_tokens[0] != 0l) {
        return;
    }
    const ulong dst_row = ulong(uint(slot)) * ulong(p.state_row_stride_f32);
    const uint idx = gid * 4u;
    if (idx + 3u < p.state_row_stride_f32) {
        *reinterpret_cast<device float4*>(state_pool + dst_row + idx) = float4(0.0f);
    } else {
        for (uint j = idx; j < p.state_row_stride_f32 && j < idx + 4u; ++j) {
            state_pool[dst_row + j] = 0.0f;
        }
    }
}

// Save final post-RMSNorm hidden vector of row `save_row[0]` into `state.prefill_last_normed[rslot]`
// so if `forge` runs non-terminal `Prefill` on the final prompt chunk (`prev_generated == 0`), the
// immediately following `Decode`/`Speculative` step emits the bit-exact first token without
// re-processing `prompt[P-1]` or mutating GDN S_t / QSA KV!
[[kernel]] void qwen4_save_prefill_last_normed_bf16(
    device const bfloat* normed           [[buffer(0)]],
    device const int* request_slots       [[buffer(1)]],
    device const int* save_token_rows     [[buffer(2)]],
    device bfloat* prefill_last_normed    [[buffer(3)]],
    constant Qwen4CaptureHiddenParams& p  [[buffer(4)]],
    uint h                                [[thread_position_in_grid]])
{
    if (h >= p.H) return;
    const int rslot = request_slots[0];
    const int row = save_token_rows[0];
    if (rslot <= 0 || uint(rslot) >= p.num_state_rows || row < 0 || uint(row) >= p.M) {
        return;
    }
    prefill_last_normed[ulong(uint(rslot)) * ulong(p.H) + ulong(h)] =
        normed[ulong(uint(row)) * ulong(p.H) + ulong(h)];
}

// When `need_first_token[0] != 0`, overwrite `normed[0, 0..H]` with `state.prefill_last_normed[rslot]`
// right before `lm_head` so `Decode`/`Speculative` emits the exact `TerminalPrefill` first token.
[[kernel]] void qwen4_override_first_token_normed_bf16(
    device const int* request_slots       [[buffer(0)]],
    device const int* need_first_token    [[buffer(1)]],
    device const bfloat* prefill_last_normed [[buffer(2)]],
    device bfloat* normed                 [[buffer(3)]],
    constant Qwen4CaptureHiddenParams& p  [[buffer(4)]],
    uint h                                [[thread_position_in_grid]])
{
    if (h >= p.H) return;
    if (need_first_token[0] == 0) return;
    const int rslot = request_slots[0];
    if (rslot <= 0 || uint(rslot) >= p.num_state_rows) return;
    normed[h] = prefill_last_normed[ulong(uint(rslot)) * ulong(p.H) + ulong(h)];
}

// Commit accepted candidate FP32 GDN S_t snapshot (`win_idx = accepted_count[0] - 1`)
// into `state_pool[slot]`, discarding rejected tail snapshots in O(1). Null-row-0 immutable!
// Dispatch: grid = (div_ceil(state_row_stride_f32 / 4, 256), 1, 1), tg = (256, 1, 1)
[[kernel]] void qwen4_gdn_spec_commit_fp32(
    device const int* slot_ids            [[buffer(0)]],
    device const uint* accepted_count     [[buffer(1)]],
    device const float* spec_snapshots    [[buffer(2)]],
    device float* state_pool              [[buffer(3)]],
    constant Qwen4SpecCommitParams& p     [[buffer(4)]],
    uint gid                              [[thread_position_in_grid]])
{
    const int slot = slot_ids[0];
    if (slot <= 0 || uint(slot) >= p.num_state_rows || p.max_verify_m == 0u) {
        return;
    }
    const uint acc = accepted_count[0];
    const uint win_idx = (acc > 0u) ? min(acc - 1u, p.max_verify_m - 1u) : 0u;
    const ulong src_row = ulong(win_idx) * ulong(p.state_row_stride_f32);
    const ulong dst_row = ulong(uint(slot)) * ulong(p.state_row_stride_f32);
    const uint idx = gid * 4u;
    if (idx + 3u < p.state_row_stride_f32) {
        *reinterpret_cast<device float4*>(state_pool + dst_row + idx) =
            *reinterpret_cast<device const float4*>(spec_snapshots + src_row + idx);
    } else {
        for (uint j = idx; j < p.state_row_stride_f32 && j < idx + 4u; ++j) {
            state_pool[dst_row + j] = spec_snapshots[src_row + j];
        }
    }
}

// Capture target hidden state at a target layer into persistent `state.spec_target_hidden`
// or candidate scratch `spec_cand_hidden`.
//   mode == 0: mean-collapse 4-stream single row save_row_buf[0] -> pool[slot, cap_idx, 0..H)
//   mode == 1: mean-collapse 4-stream all M rows -> cand[m, cap_idx, 0..H)
//   mode == 2: full [S*H] streams single row save_row_buf[0] -> pool[slot, 0..S*H)
//   mode == 3: full [S*H] streams all M rows -> cand[m, 0..S*H)
//   mode == 4: BF16 [M, H] HC-mixed block_in (`dflash_capture_mixed_input=True`) all M rows -> cand[m, cap_idx, 0..H)
//   mode == 5: BF16 [M, H] single row save_row_buf[0] -> pool[slot, cap_idx, 0..H)
[[kernel]] void qwen4_capture_streams_hidden_bf16(
    device const bfloat* streams          [[buffer(0)]],
    device const int* slot_ids            [[buffer(1)]],
    device const int* save_row_buf        [[buffer(2)]],
    device bfloat* dst                    [[buffer(3)]],
    constant Qwen4CaptureHiddenParams& p  [[buffer(4)]],
    uint2 gid                             [[thread_position_in_grid]])
{
    const uint h = gid.x;
    if (h >= p.H || (p.mode <= 3u && p.S == 0u)) {
        return;
    }
    if (p.mode == 0u) {
        if (gid.y > 0u) return;
        const int slot = slot_ids[0];
        const int row_i = save_row_buf[0];
        if (slot <= 0 || uint(slot) >= p.num_state_rows || row_i < 0 || uint(row_i) >= p.M) {
            return;
        }
        const ulong base = ulong(uint(row_i)) * ulong(p.S) * ulong(p.H) + ulong(h);
        float acc = 0.0f;
        for (uint s = 0u; s < p.S; ++s) {
            acc += float(streams[base + ulong(s) * ulong(p.H)]);
        }
        const ulong dst_off =
            (ulong(uint(slot)) * ulong(p.num_cap_layers) + ulong(p.cap_idx)) * ulong(p.H) + ulong(h);
        dst[dst_off] = bfloat(acc / float(p.S));
    } else if (p.mode == 1u) {
        const uint m = gid.y;
        if (m >= p.M) return;
        const ulong base = ulong(m) * ulong(p.S) * ulong(p.H) + ulong(h);
        float acc = 0.0f;
        for (uint s = 0u; s < p.S; ++s) {
            acc += float(streams[base + ulong(s) * ulong(p.H)]);
        }
        const ulong dst_off =
            (ulong(m) * ulong(p.num_cap_layers) + ulong(p.cap_idx)) * ulong(p.H) + ulong(h);
        dst[dst_off] = bfloat(acc / float(p.S));
    } else if (p.mode == 2u) {
        if (gid.y > 0u) return;
        const int slot = slot_ids[0];
        const int row_i = save_row_buf[0];
        if (slot <= 0 || uint(slot) >= p.num_state_rows || row_i < 0 || uint(row_i) >= p.M) {
            return;
        }
        const ulong src_base = ulong(uint(row_i)) * ulong(p.S) * ulong(p.H) + ulong(h);
        const ulong dst_base = ulong(uint(slot)) * ulong(p.S) * ulong(p.H) + ulong(h);
        for (uint s = 0u; s < p.S; ++s) {
            dst[dst_base + ulong(s) * ulong(p.H)] = streams[src_base + ulong(s) * ulong(p.H)];
        }
    } else if (p.mode == 3u) {
        const uint m = gid.y;
        if (m >= p.M) return;
        const ulong base = ulong(m) * ulong(p.S) * ulong(p.H) + ulong(h);
        for (uint s = 0u; s < p.S; ++s) {
            dst[base + ulong(s) * ulong(p.H)] = streams[base + ulong(s) * ulong(p.H)];
        }
    } else if (p.mode == 4u) {
        const uint m = gid.y;
        if (m >= p.M) return;
        const ulong src_off = ulong(m) * ulong(p.H) + ulong(h);
        const ulong dst_off =
            (ulong(m) * ulong(p.num_cap_layers) + ulong(p.cap_idx)) * ulong(p.H) + ulong(h);
        dst[dst_off] = streams[src_off];
    } else if (p.mode == 5u) {
        if (gid.y > 0u) return;
        const int slot = slot_ids[0];
        const int row_i = save_row_buf[0];
        if (slot <= 0 || uint(slot) >= p.num_state_rows || row_i < 0 || uint(row_i) >= p.M) {
            return;
        }
        const ulong src_off = ulong(uint(row_i)) * ulong(p.H) + ulong(h);
        const ulong dst_off =
            (ulong(uint(slot)) * ulong(p.num_cap_layers) + ulong(p.cap_idx)) * ulong(p.H) + ulong(h);
        dst[dst_off] = streams[src_off];
    }
}

// Commit accepted candidate target hidden (`win_idx = accepted_count[0] - 1`) -> `state.spec_target_hidden[slot]`.
[[kernel]] void qwen4_spec_commit_hidden_bf16(
    device const int* slot_ids            [[buffer(0)]],
    device const uint* accepted_count     [[buffer(1)]],
    device const bfloat* cand_hidden      [[buffer(2)]],
    device bfloat* target_hidden_pool     [[buffer(3)]],
    constant Qwen4SpecCommitParams& p     [[buffer(4)]],
    uint gid                              [[thread_position_in_grid]])
{
    if (gid >= p.hidden_elems) {
        return;
    }
    const int slot = slot_ids[0];
    if (slot <= 0 || uint(slot) >= p.num_state_rows || p.max_verify_m == 0u) {
        return;
    }
    const uint acc = accepted_count[0];
    const uint win_idx = (acc > 0u) ? min(acc - 1u, p.max_verify_m - 1u) : 0u;
    const ulong src_off = ulong(win_idx) * ulong(p.hidden_elems) + ulong(gid);
    const ulong dst_off = ulong(uint(slot)) * ulong(p.hidden_elems) + ulong(gid);
    target_hidden_pool[dst_off] = cand_hidden[src_off];
}

// Load persistent `state.spec_target_hidden[slot]` into scratch (zeros if null/invalid slot).
[[kernel]] void qwen4_load_spec_target_hidden_bf16(
    device const int* slot_ids            [[buffer(0)]],
    device const bfloat* target_hidden    [[buffer(1)]],
    device bfloat* dst                    [[buffer(2)]],
    constant Qwen4SpecCommitParams& p     [[buffer(3)]],
    uint gid                              [[thread_position_in_grid]])
{
    if (gid >= p.hidden_elems) {
        return;
    }
    const int slot = slot_ids[0];
    if (slot <= 0 || uint(slot) >= p.num_state_rows) {
        dst[gid] = bfloat(0.0f);
        return;
    }
    dst[gid] = target_hidden[ulong(uint(slot)) * ulong(p.hidden_elems) + ulong(gid)];
}

// Prepare shifted target hidden rows [M, hidden_elems] for MTP KV-ring absorption:
// row 0 reads state.spec_target_hidden[slot] (if slot valid && positions[0] > 0, else 0),
// row m > 0 reads spec_cand_hidden[m - 1] (pairing h[pos-1] with token[pos]).
// Dispatch: grid = (div_ceil(hidden_elems, 256), M, 1), tg = (256, 1, 1)
[[kernel]] void qwen4_mtp_prep_shifted_hidden_bf16(
    device const int* slot_ids            [[buffer(0)]],
    device const int* positions           [[buffer(1)]],
    device const bfloat* target_hidden    [[buffer(2)]],
    device const bfloat* cand_hidden      [[buffer(3)]],
    device bfloat* dst                    [[buffer(4)]],
    constant Qwen4SpecCommitParams& p     [[buffer(5)]],
    uint2 gid                             [[thread_position_in_grid]])
{
    const uint elem = gid.x;
    const uint m = gid.y;
    if (elem >= p.hidden_elems || m >= p.max_verify_m) return;
    const ulong dst_off = ulong(m) * ulong(p.hidden_elems) + ulong(elem);
    if (m == 0u) {
        const int slot = slot_ids[0];
        const int pos0 = positions[0];
        if (slot <= 0 || uint(slot) >= p.num_state_rows || pos0 <= 0) {
            dst[dst_off] = bfloat(0.0f);
            return;
        }
        dst[dst_off] = target_hidden[ulong(uint(slot)) * ulong(p.hidden_elems) + ulong(elem)];
    } else {
        dst[dst_off] = cand_hidden[ulong(m - 1u) * ulong(p.hidden_elems) + ulong(elem)];
    }
}

// Deterministic 256-thread argmax + exact softmax probability over draft logits [num_rows, V].
// Dispatch: grid = (num_rows, 1, 1), tg = (256, 1, 1)
[[kernel]] void qwen4_spec_argmax_draft_f32(
    device const float* logits               [[buffer(0)]],
    device int* out_draft_tokens             [[buffer(1)]],
    device float* out_draft_probs            [[buffer(2)]],
    device int* mtp_cur_tok                  [[buffer(3)]],
    device int* mtp_pos                      [[buffer(4)]],
    constant Qwen4SpecDraftArgmaxParams& p   [[buffer(5)]],
    uint tgid                                [[threadgroup_position_in_grid]],
    uint tid                                 [[thread_index_in_threadgroup]])
{
    if (tgid >= p.num_rows || p.vocab_size == 0u) {
        return;
    }
    const uint V = p.vocab_size;
    const ulong row_base = ulong(tgid) * ulong(V);
    const uint chunk = grain_div_ceil_u32(V, 256u);
    const uint v_start = min(tid * chunk, V);
    const uint v_end = min(v_start + chunk, V);

    threadgroup float tg_f[256];
    threadgroup uint  tg_u[256];

    float best_v = -INFINITY;
    uint best_id = 0xFFFFFFFFu;
    for (uint v = v_start; v < v_end; ++v) {
        const float x = logits[row_base + ulong(v)];
        if (!isnan(x) && (best_id == 0xFFFFFFFFu || x > best_v || (x == best_v && v < best_id))) {
            best_v = x;
            best_id = v;
        }
    }
    tg_f[tid] = best_v;
    tg_u[tid] = best_id;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            const float ov = tg_f[tid + stride];
            const uint oid = tg_u[tid + stride];
            const float cv = tg_f[tid];
            const uint cid = tg_u[tid];
            if (oid != 0xFFFFFFFFu &&
                (cid == 0xFFFFFFFFu || ov > cv || (ov == cv && oid < cid))) {
                tg_f[tid] = ov;
                tg_u[tid] = oid;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float max_v = tg_f[0];
    const uint win_id = (tg_u[0] != 0xFFFFFFFFu) ? tg_u[0] : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_z = 0.0f;
    if (isfinite(max_v)) {
        for (uint v = v_start; v < v_end; ++v) {
            const float x = logits[row_base + ulong(v)];
            if (isfinite(x)) {
                local_z += exp(x - max_v);
            }
        }
    }
    tg_f[tid] = local_z;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) tg_f[tid] += tg_f[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        const uint dst_idx = p.dst_offset + tgid;
        out_draft_tokens[dst_idx] = int(win_id);
        out_draft_probs[dst_idx] = (tg_f[0] > 0.0f && isfinite(tg_f[0])) ? (1.0f / tg_f[0]) : 1.0f;
        if (p.update_mtp_next != 0u && tgid == 0u) {
            mtp_cur_tok[0] = int(win_id);
            mtp_pos[0] = mtp_pos[0] + 1;
        }
    }
}

GRAIN_INLINE GrainLaneSamplingConfig qwen4_build_sampling_cfg(
    const Qwen4SamplingParams sp,
    constant Qwen4ForgeStepParams& p,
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
    sc.slot_id = lane_id;
    sc.active = active ? 1u : 0u;
    sc.use_grammar_mask = (active && lane_id == 0u) ? 1u : 0u;
    sc._pad0 = 0u;
    sc._pad1 = 0u;
    return sc;
}

[[kernel]] void qwen4_prepare_prefill_step(
    device const int* request_slots                  [[buffer(0)]],
    device const long* request_gens                  [[buffer(1)]],
    device const int* query_lengths                  [[buffer(2)]],
    device const int* prompt_tokens                  [[buffer(3)]],
    device const int* prompt_positions               [[buffer(4)]],
    device const long* consumed_tokens               [[buffer(5)]],
    device const Qwen4SamplingParams* samp_params    [[buffer(6)]],
    device const int* page_table                     [[buffer(7)]],
    device const float* core_steering_scale          [[buffer(8)]],
    device ulong* step_state                         [[buffer(9)]],
    device int* token_ids                            [[buffer(10)]],
    device int* positions                            [[buffer(11)]],
    device int* state_slot_out                       [[buffer(12)]],
    device int* kv_write_slots                       [[buffer(13)]],
    device int* seq_lens                             [[buffer(14)]],
    device int* req_idx                              [[buffer(15)]],
    device int* save_token_rows                      [[buffer(16)]],
    device float* token_steering_scale               [[buffer(17)]],
    device GrainLaneSamplingConfig* scfgs            [[buffer(18)]],
    device GrainLaneCompletionInput* cinps           [[buffer(19)]],
    device ulong* rng_counters                       [[buffer(20)]],
    constant Qwen4ForgeStepParams& p                 [[buffer(21)]],
    uint m                                           [[thread_position_in_grid]])
{
    if (m >= p.token_cap) return;
    const int rslot = request_slots[0];
    const long rgen = request_gens[0];
    const int raw_q = query_lengths[0];
    const uint q_len = (raw_q > 0) ? min(uint(raw_q), p.token_cap) : 0u;
    const bool active = (rslot > 0) && (q_len > 0u);
    state_slot_out[m] = active ? rslot : 0;
    token_steering_scale[m] = active ? core_steering_scale[0] : 0.0f;
    if (active && m < q_len) {
        const int tok = prompt_tokens[m];
        const int pos = prompt_positions[m];
        token_ids[m] = (tok >= 0 && uint(tok) < p.vocab_size) ? tok : 0;
        positions[m] = pos;
        req_idx[m] = (pos >= 0) ? 0 : -1;
        if (pos >= 0 && p.page_tokens > 0u) {
            const uint pg_idx = uint(pos) / p.page_tokens;
            const int phys_pg = (pg_idx < p.max_pages_per_seq) ? page_table[pg_idx] : -1;
            kv_write_slots[m] = (phys_pg >= 0)
                ? int(uint(phys_pg) * p.page_tokens + (uint(pos) % p.page_tokens))
                : -1;
        } else {
            kv_write_slots[m] = -1;
        }
    } else {
        token_ids[m] = 0;
        positions[m] = -1;
        req_idx[m] = -1;
        kv_write_slots[m] = -1;
    }
    if (m == 0u) {
        const long prev_c = active ? max(0l, consumed_tokens[0]) : 0l;
        seq_lens[0] = active ? int(prev_c + long(q_len)) : 0;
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
        const Qwen4SamplingParams sp = samp_params[0];
        scfgs[0] = qwen4_build_sampling_cfg(sp, p, 0u, active);
        const bool uninit = (sp.temperature == 0.0f) && (sp.top_p == 0.0f) && (sp.repetition_penalty == 0.0f);
        GrainLaneCompletionInput ci;
        ci.generation = rgen;
        ci.prev_consumed_tokens = prev_c;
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

[[kernel]] void qwen4_prepare_decode_step(
    device const int* request_slots                  [[buffer(0)]],
    device const long* request_gens                  [[buffer(1)]],
    device const int* pending_tokens                 [[buffer(2)]],
    device const int* decode_positions               [[buffer(3)]],
    device const long* consumed_tokens               [[buffer(4)]],
    device const Qwen4SamplingParams* samp_params    [[buffer(5)]],
    device const int* page_table                     [[buffer(6)]],
    device const float* core_steering_scale          [[buffer(7)]],
    device ulong* step_state                         [[buffer(8)]],
    device int* token_ids                            [[buffer(9)]],
    device int* positions                            [[buffer(10)]],
    device int* state_slot_out                       [[buffer(11)]],
    device int* kv_write_slots                       [[buffer(12)]],
    device int* seq_lens                             [[buffer(13)]],
    device int* req_idx                              [[buffer(14)]],
    device float* token_steering_scale               [[buffer(15)]],
    device GrainLaneSamplingConfig* scfgs            [[buffer(16)]],
    device GrainLaneCompletionInput* cinps           [[buffer(17)]],
    device ulong* rng_counters                       [[buffer(18)]],
    device int* need_first_token                     [[buffer(19)]],
    constant Qwen4ForgeStepParams& p                 [[buffer(20)]],
    uint tid                                         [[thread_position_in_grid]])
{
    if (tid != 0u) return;
    const int rslot = request_slots[0];
    const long rgen = request_gens[0];
    const int pos = decode_positions[0];
    const bool active = (rslot > 0) && (pos >= 0);
    token_steering_scale[0] = active ? core_steering_scale[0] : 0.0f;
    const long prev_c = active ? max(0l, consumed_tokens[0]) : 0l;
    long prev_g = 0l;
    bool need_first = false;
    if (active) {
        const uint idx = uint(rslot - 1) % p.C;
        const ulong sb = ulong(idx) * 4ull;
        if (step_state[sb + 3ull] == 0ull || step_state[sb + 0ull] != ulong(rgen)) {
            step_state[sb + 0ull] = ulong(rgen);
            step_state[sb + 1ull] = 0ull;
            step_state[sb + 2ull] = 0ull;
            step_state[sb + 3ull] = 1ull;
        }
        prev_g = long(step_state[sb + 1ull]);
        rng_counters[0] = step_state[sb + 2ull];
        need_first = (prev_g == 0l);
    } else {
        rng_counters[0] = 0ull;
    }
    need_first_token[0] = need_first ? 1 : 0;
    if (active && !need_first) {
        state_slot_out[0] = rslot;
        req_idx[0] = 0;
        const int tok = pending_tokens[0];
        token_ids[0] = (tok >= 0 && uint(tok) < p.vocab_size) ? tok : 0;
        positions[0] = pos;
        if (p.page_tokens > 0u) {
            const uint pg_idx = uint(pos) / p.page_tokens;
            const int phys_pg = (pg_idx < p.max_pages_per_seq) ? page_table[pg_idx] : -1;
            kv_write_slots[0] = (phys_pg >= 0)
                ? int(uint(phys_pg) * p.page_tokens + (uint(pos) % p.page_tokens))
                : -1;
        } else {
            kv_write_slots[0] = -1;
        }
        seq_lens[0] = pos + 1;
    } else {
        state_slot_out[0] = 0;
        req_idx[0] = -1;
        token_ids[0] = 0;
        positions[0] = -1;
        kv_write_slots[0] = -1;
        seq_lens[0] = 0;
    }
    const Qwen4SamplingParams sp = samp_params[0];
    scfgs[0] = qwen4_build_sampling_cfg(sp, p, 0u, active);
    const bool uninit = (sp.temperature == 0.0f) && (sp.top_p == 0.0f) && (sp.repetition_penalty == 0.0f);
    GrainLaneCompletionInput ci;
    ci.generation = rgen;
    ci.prev_consumed_tokens = prev_c;
    ci.prev_generated_tokens = prev_g;
    ci.step_consumed_tokens = 0;
    ci.max_generated_tokens = uninit ? int(p.max_generated) : int(sp.max_output_tokens);
    ci.eos_token_id = p.eos_token_id;
    ci.slot_id = 0u;
    ci.active = active ? 1u : 0u;
    ci._pad0 = 0u;
    cinps[0] = ci;
}

// Clear all C lanes of active ABI 6 completion frame cleanly before finalization.
[[kernel]] void qwen4_clear_completion_frame(
    device const int* frame_index           [[buffer(0)]],
    device const long* submission_seq       [[buffer(1)]],
    device long* completion_records         [[buffer(2)]],
    constant Qwen4ForgeStepParams& p        [[buffer(3)]],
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

// Finalize ABI 6 `(16 + T)` completion frame for non-terminal encoder-only `Prefill`.
[[kernel]] void qwen4_finalize_prefill_only(
    device const int* request_slots         [[buffer(0)]],
    device const long* request_gens         [[buffer(1)]],
    device const int* query_lengths         [[buffer(2)]],
    device const long* consumed_tokens      [[buffer(3)]],
    device const int* frame_index           [[buffer(4)]],
    device const long* submission_seq       [[buffer(5)]],
    device long* completion_records         [[buffer(6)]],
    constant Qwen4ForgeStepParams& p        [[buffer(7)]],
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

    const int raw_q = query_lengths[0];
    const uint q_len = (raw_q > 0) ? min(uint(raw_q), p.token_cap) : 0u;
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

// Persist per-slot generated_count & rng_counter after `completion_finalize_abi6` (mirrors stage0_commit_forge_step).
[[kernel]] void qwen4_commit_forge_step(
    device const int* request_slots         [[buffer(0)]],
    device const int* sampled_tokens        [[buffer(1)]],
    device const ulong* rng_counters        [[buffer(2)]],
    device ulong* step_state                [[buffer(3)]],
    constant Qwen4ForgeStepParams& p        [[buffer(4)]],
    uint tid                                [[thread_position_in_grid]])
{
    if (tid != 0u) {
        return;
    }
    const int rslot = request_slots[0];
    if (rslot > 0 && sampled_tokens[0] >= 0) {
        const uint req_slot_idx = uint(rslot - 1) % p.C;
        const ulong st_base = ulong(req_slot_idx) * 4ull;
        step_state[st_base + 1ull] += 1ull;
        step_state[st_base + 2ull] = rng_counters[0];
    }
}

// Stage A setup for GPU multi-token DFlash2 (K=7, M=8) and MTP (K=3, M=4) speculative decode.
// Respects VALUE_SOURCE_SPECULATIVE_PREFIX_LIMIT = 19 and configures dynamic GrainRingVerifyParams.
[[kernel]] void qwen4_prepare_spec_step(
    device const int* request_slots                  [[buffer(0)]],
    device const long* request_gens                  [[buffer(1)]],
    device const int* pending_tokens                 [[buffer(2)]],
    device const int* decode_positions               [[buffer(3)]],
    device const long* consumed_tokens               [[buffer(4)]],
    device const ulong* sampling_seeds               [[buffer(5)]],
    device const Qwen4SamplingParams* samp_params    [[buffer(6)]],
    device const int* spec_prefix_limit              [[buffer(7)]],
    device const float* core_steering_scale          [[buffer(8)]],
    device ulong* step_state                         [[buffer(9)]],
    device uint* spec_draft_counts                   [[buffer(10)]],
    device int* spec_slot_ids                        [[buffer(11)]],
    device int* spec_base_positions                  [[buffer(12)]],
    device ulong* spec_rng_seeds                     [[buffer(13)]],
    device ulong* spec_rng_counters                  [[buffer(14)]],
    device int* draft_block_tokens                   [[buffer(15)]],
    device int* draft_q_positions                    [[buffer(16)]],
    device int* draft_k_positions                    [[buffer(17)]],
    device float* token_steering_scale               [[buffer(18)]],
    device GrainRingVerifyParams* rv_params_out      [[buffer(19)]],
    device GrainLaneCompletionInput* cinps           [[buffer(20)]],
    device int* need_first_token                     [[buffer(21)]],
    device int* spec_commit_slot_ids                 [[buffer(22)]],
    constant Qwen4SpecForgeParams& p                 [[buffer(23)]],
    uint tid                                         [[thread_position_in_grid]])
{
    if (tid != 0u) return;
    const int rslot = request_slots[0];
    const long rgen = request_gens[0];
    const int base_pos = decode_positions[0];
    const bool active = (rslot > 0) && (base_pos >= 0);

    const long prev_c = active ? max(0l, consumed_tokens[0]) : 0l;
    long prev_g = 0l;
    ulong cur_rng = 0ull;
    if (active) {
        const uint idx = uint(rslot - 1) % p.C;
        const ulong sb = ulong(idx) * 4ull;
        if (step_state[sb + 3ull] == 0ull || step_state[sb + 0ull] != ulong(rgen)) {
            step_state[sb + 0ull] = ulong(rgen);
            step_state[sb + 1ull] = 0ull;
            step_state[sb + 2ull] = 0ull;
            step_state[sb + 3ull] = 1ull;
        }
        prev_g = long(step_state[sb + 1ull]);
        cur_rng = step_state[sb + 2ull];
        if (uint(rslot) < p.num_state_rows) {
            spec_rng_seeds[uint(rslot)] = sampling_seeds[0];
            spec_rng_counters[uint(rslot)] = cur_rng;
        }
    }

    const bool need_first = active && (prev_g == 0l);
    need_first_token[0] = need_first ? 1 : 0;

    const int raw_lim = spec_prefix_limit[0];
    const uint lim = (raw_lim > 0) ? min(uint(raw_lim), p.verify_m) : p.verify_m;
    const uint active_w = (active && !need_first) ? max(1u, lim) : 1u;
    const uint active_k = (active && !need_first) ? min(active_w - 1u, p.max_draft_k) : 0u;

    spec_draft_counts[0] = active_k;
    spec_slot_ids[0] = active ? rslot : 0;
    spec_commit_slot_ids[0] = (active && !need_first) ? rslot : 0;
    spec_base_positions[0] = active ? base_pos : 0;

    const int raw_anchor = pending_tokens[0];
    const int anchor = (active && raw_anchor >= 0 && uint(raw_anchor) < p.vocab_size) ? raw_anchor : 0;
    const int mask_tok = int(min(p.mask_token_id, p.vocab_size - 1u));
    for (uint i = 0u; i < p.verify_m; ++i) {
        draft_block_tokens[i] = (i == 0u) ? anchor : mask_tok;
        draft_q_positions[i] = active ? (base_pos + int(i)) : 0;
        token_steering_scale[i] = active ? core_steering_scale[0] : 0.0f;
    }
    draft_k_positions[0] = active ? max(0, base_pos - 1) : 0;
    for (uint i = 0u; i < p.verify_m; ++i) {
        draft_k_positions[i + 1u] = active ? (base_pos + int(i)) : 0;
    }

    const Qwen4SamplingParams sp = samp_params[0];
    const bool uninit = (sp.temperature == 0.0f) && (sp.top_p == 0.0f) && (sp.repetition_penalty == 0.0f);
    const uint eff_top_k = uninit ? p.top_k : sp.top_k;
    const float raw_temp = uninit ? p.temperature : (isfinite(sp.temperature) ? sp.temperature : p.temperature);
    const float eff_top_p = uninit ? clamp(p.top_p, 1e-5f, 1.0f)
                                   : clamp((isfinite(sp.top_p) && sp.top_p > 0.0f) ? sp.top_p : 1.0f, 1e-5f, 1.0f);

    GrainRingVerifyParams rv;
    rv.B = 1u;
    rv.max_draft_tokens = p.max_draft_k;
    rv.ring_capacity = p.ring_capacity;
    rv.vocab_size = p.vocab_size;
    rv.valid_vocab_size = p.vocab_size;
    // Exact greedy path when top_k == 1 (matches philox_sample_f32 top_k=1 bit-for-bit!).
    rv.temperature = (eff_top_k == 1u) ? 0.0f : max(raw_temp, 1e-5f);
    rv.top_k = eff_top_k;
    rv.top_p = eff_top_p;
    rv.null_row_index = 0u;
    rv.logits_stride = p.vocab_size;
    rv.num_state_rows = p.num_state_rows;
    rv._pad0 = 0u;
    rv_params_out[0] = rv;

    GrainLaneCompletionInput ci;
    ci.generation = rgen;
    ci.prev_consumed_tokens = prev_c;
    ci.prev_generated_tokens = prev_g;
    ci.step_consumed_tokens = 0;
    ci.max_generated_tokens = uninit ? int(p.max_generated) : int(sp.max_output_tokens);
    ci.eos_token_id = p.eos_token_id;
    ci.slot_id = 0u;
    ci.active = active ? 1u : 0u;
    ci._pad0 = 0u;
    cinps[0] = ci;
}

// Stage A -> Stage B bridge: assemble M = K + 1 target verification tokens [anchor, d_1..d_K],
// positions [base_pos..base_pos+active_w-1], kv_write_slots, state_slot_ids, req_idx, seq_lens.
[[kernel]] void qwen4_prepare_spec_verify_batch(
    device const int* request_slots          [[buffer(0)]],
    device const int* pending_tokens         [[buffer(1)]],
    device const int* decode_positions       [[buffer(2)]],
    device const uint* spec_draft_counts     [[buffer(3)]],
    device const int* draft_tokens           [[buffer(4)]],
    device const int* page_table             [[buffer(5)]],
    device int* token_ids                    [[buffer(6)]],
    device int* positions                    [[buffer(7)]],
    device int* state_slot_out               [[buffer(8)]],
    device int* kv_write_slots               [[buffer(9)]],
    device int* seq_lens                     [[buffer(10)]],
    device int* req_idx                      [[buffer(11)]],
    device const int* need_first_token       [[buffer(12)]],
    constant Qwen4SpecForgeParams& p         [[buffer(13)]],
    uint m                                   [[thread_position_in_grid]])
{
    if (m >= p.verify_m) return;
    const int rslot = request_slots[0];
    const int base_pos = decode_positions[0];
    const bool run_target = (rslot > 0) && (base_pos >= 0) && (need_first_token[0] == 0);
    const uint active_w = run_target ? min(spec_draft_counts[0] + 1u, p.verify_m) : 0u;

    state_slot_out[m] = run_target ? rslot : 0;
    if (run_target && m < active_w) {
        const int raw_tok = (m == 0u) ? pending_tokens[0] : draft_tokens[m - 1u];
        const int pos = base_pos + int(m);
        token_ids[m] = (raw_tok >= 0 && uint(raw_tok) < p.vocab_size) ? raw_tok : 0;
        positions[m] = pos;
        req_idx[m] = 0;
        if (p.page_tokens > 0u) {
            const uint pg_idx = uint(pos) / p.page_tokens;
            const int phys_pg = (pg_idx < p.max_pages_per_seq) ? page_table[pg_idx] : -1;
            kv_write_slots[m] = (phys_pg >= 0)
                ? int(uint(phys_pg) * p.page_tokens + (uint(pos) % p.page_tokens))
                : -1;
        } else {
            kv_write_slots[m] = -1;
        }
    } else {
        token_ids[m] = 0;
        positions[m] = -1;
        req_idx[m] = -1;
        kv_write_slots[m] = -1;
    }
    if (m == 0u) {
        seq_lens[0] = run_target ? (base_pos + int(active_w)) : 0;
    }
}

// Stage C finalizer: writes ALL `emitted_count in [1..K+1]` accepted tokens into ABI 6
// `completion_records[frame, slot, 16..16+emitted_count]`, trims on EOS / max_generated_tokens,
// records speculative metrics (`OFFERED_DRAFTS`, `ACCEPTED_DRAFTS`, `VERIFICATION_WIDTH`),
// and persists `step_state` (`prev_generated_tokens`, `rng_counter`).
[[kernel]] void qwen4_finalize_speculative_abi6(
    device const int* request_slots                  [[buffer(0)]],
    device const GrainLaneCompletionInput* cinps     [[buffer(1)]],
    device uint* spec_accepted_count                 [[buffer(2)]],
    device const int* spec_emitted_tokens            [[buffer(3)]],
    device const uint* spec_draft_counts             [[buffer(4)]],
    device const ulong* spec_rng_counters            [[buffer(5)]],
    device const int* frame_index                    [[buffer(6)]],
    device const long* submission_seq                [[buffer(7)]],
    device ulong* step_state                         [[buffer(8)]],
    device long* completion_records                  [[buffer(9)]],
    constant Qwen4SpecForgeParams& p                 [[buffer(10)]],
    uint tid                                         [[thread_position_in_grid]])
{
    if (tid != 0u) return;
    const GrainLaneCompletionInput in = cinps[0];
    if (in.active == 0u || in.slot_id >= p.C) {
        return;
    }
    const uint frame = uint(frame_index[0]) & 1u;
    const long sub_seq = submission_seq[0];
    const uint stride = GRAIN_CR_HEADER_FIELDS + p.T;
    const ulong rec_base = (ulong(frame) * ulong(p.C) + ulong(in.slot_id)) * ulong(stride);
    device long* rec = completion_records + rec_base;

    const uint active_k = min(spec_draft_counts[0], p.max_draft_k);
    const uint max_emit = min(active_k + 1u, min(p.T, p.verify_m));
    uint raw_emit = spec_accepted_count[0];
    if (raw_emit == 0u) raw_emit = 1u;
    if (raw_emit > max_emit) raw_emit = max_emit;

    uint emit_n = raw_emit;
    long status = GRAIN_COMPLETION_STATUS_ACTIVE;
    for (uint t = 0u; t < raw_emit; ++t) {
        int tok = spec_emitted_tokens[t];
        if (tok < 0 || uint(tok) >= p.vocab_size) {
            tok = 0;
        }
        rec[GRAIN_CR_HEADER_FIELDS + t] = long(tok);
        if (in.eos_token_id >= 0 && tok == in.eos_token_id) {
            emit_n = t + 1u;
            status = GRAIN_COMPLETION_STATUS_FINISHED_EOS;
            break;
        }
        if (in.max_generated_tokens > 0 &&
            (in.prev_generated_tokens + long(t + 1u)) >= long(in.max_generated_tokens)) {
            emit_n = t + 1u;
            status = GRAIN_COMPLETION_STATUS_FINISHED_LENGTH;
            break;
        }
    }
    for (uint t = emit_n; t < p.T; ++t) {
        rec[GRAIN_CR_HEADER_FIELDS + t] = -1l;
    }
    // Persist trimmed emit_n so subsequent GDN/ring/hidden commits match EOS/length trim exactly.
    spec_accepted_count[0] = emit_n;

    const uint acc_drafts = (emit_n > 0u) ? min(emit_n - 1u, active_k) : 0u;
    const long new_generated = in.prev_generated_tokens + long(emit_n);
    const long last_tok = (emit_n > 0u) ? rec[GRAIN_CR_HEADER_FIELDS + emit_n - 1u] : -1l;

    rec[GRAIN_CR_GENERATION]           = in.generation;
    rec[GRAIN_CR_SUBMISSION_SEQ]       = sub_seq;
    rec[GRAIN_CR_CONSUMED_TOKENS]      = in.prev_consumed_tokens;
    rec[GRAIN_CR_GENERATED_TOKENS]     = new_generated;
    rec[GRAIN_CR_TOKEN_ID]             = last_tok;
    rec[GRAIN_CR_STATUS]               = status;
    rec[GRAIN_CR_ERROR_CODE]           = 0l;
    rec[GRAIN_CR_RESERVED0]            = 0l;
    rec[GRAIN_CR_EMITTED_COUNT]        = long(emit_n);
    rec[GRAIN_CR_OFFERED_DRAFTS]       = long(active_k);
    rec[GRAIN_CR_ACCEPTED_DRAFTS]      = long(acc_drafts);
    rec[GRAIN_CR_COPY_OFFERED_MASK]    = 0l;
    rec[GRAIN_CR_CONTRACT_RESERVED]    = -1l;
    rec[GRAIN_CR_DRAFT_CACHE_CONSUMED] = -1l;
    rec[GRAIN_CR_RESERVED1]            = 0l;
    rec[GRAIN_CR_VERIFICATION_WIDTH]   = long(active_k + 1u);

    const int rslot = request_slots[0];
    if (rslot > 0) {
        const uint req_slot_idx = uint(rslot - 1) % p.C;
        const ulong sb = ulong(req_slot_idx) * 4ull;
        step_state[sb + 1ull] = ulong(new_generated);
        if (uint(rslot) < p.num_state_rows) {
            step_state[sb + 2ull] = spec_rng_counters[uint(rslot)];
        }
    }
}
"""


def _pack_qwen4_gemm_params(
    m: int,
    n: int,
    k: int,
    a_stride: int,
    b_stride: int,
    c_stride: int,
    *,
    b_scale_stride: int = 0,
    n_tile_mode: int = 0,
) -> bytes:
    return struct.pack(
        "<8I", int(m), int(n), int(k), int(a_stride), int(b_stride), int(c_stride), int(b_scale_stride), int(n_tile_mode)
    )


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
    *,
    per_row_parity_s2: int = 0,
    has_s2_table: int = 0,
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
        int(per_row_parity_s2),
        int(has_s2_table),
    )


def _pack_qwen4_hc_dynamic_params(
    m: int, s: int, h: int, lowrank: int, eps: float, *, has_inject: int = 0, mma_mode: int = 0
) -> bytes:
    return struct.pack("<4If3I", int(m), int(s), int(h), int(lowrank), float(eps), int(has_inject), int(mma_mode), 0)


def _pack_qwen4_multi4_params(
    *,
    m: int,
    k: int,
    n0: int,
    n1: int,
    n2: int,
    n3: int,
    g0: int,
    g1: int,
    g2: int,
    g3: int,
    out_bf16_mask: int,
    s_stride: int = 0,
) -> bytes:
    return struct.pack(
        "<12I",
        int(m),
        int(k),
        int(n0),
        int(n1),
        int(n2),
        int(n3),
        int(g0),
        int(g1),
        int(g2),
        int(g3),
        int(out_bf16_mask),
        int(s_stride),
    )


def _pack_qwen4_moe_fused_params(
    *,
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
    has_s2_table: int,
    flags: int,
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
        int(has_s2_table),
        int(flags),
    )


def _pack_qwen4_dflash_ctx_ring_params(
    *,
    m: int,
    num_kv_heads: int,
    head_dim: int,
    window: int,
    layer_idx: int,
    num_state_rows: int,
    has_count_buf: int,
    rms_eps: float,
    rope_theta: float,
    rotary_dim: int = 0,
    pos_shift: int = 0,
) -> bytes:
    return struct.pack(
        "<8I2f2I",
        int(m),
        int(num_kv_heads),
        int(head_dim),
        int(window),
        int(layer_idx),
        int(num_state_rows),
        int(has_count_buf),
        int(rotary_dim),
        float(rms_eps),
        float(rope_theta),
        int(pos_shift),
        0,
    )


def _pack_qwen4_draft_ring_sdpa_params(
    *,
    nq: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    window: int,
    layer_idx: int,
    num_state_rows: int,
    sm_scale: float,
    nkv_blk: int = 0,
    has_output_gate: int = 0,
) -> bytes:
    return struct.pack(
        "<8If3I",
        int(nq),
        int(num_q_heads),
        int(num_kv_heads),
        int(head_dim),
        int(window),
        int(layer_idx),
        int(num_state_rows),
        int(nkv_blk),
        float(sm_scale),
        int(has_output_gate),
        0,
        0,
    )


def _pack_qwen4_selector_params(
    *,
    num_rows: int,
    vocab_size: int,
    top_k: int,
    selector_rank: int,
    num_chunks: int = 1,
) -> bytes:
    return struct.pack(
        "<8I",
        int(num_rows),
        int(vocab_size),
        int(top_k),
        int(selector_rank),
        int(num_chunks),
        0,
        0,
        0,
    )


def _pack_qwen4_real_gdn_params(
    *,
    m: int,
    num_k_heads: int,
    num_v_heads: int,
    d_k: int,
    d_v: int,
    conv_channels: int,
    conv_kernel: int,
    state_row_stride_f32: int,
    s_offset_f32: int,
    conv_offset_bf16: int,
    num_state_rows: int,
    gate_is_sigmoid: int,
    rms_eps: float,
    q_scale: float,
    is_spec_verify: int,
    is_batched_decode: int = 0,
) -> bytes:
    return struct.pack(
        "<12I2f2I",
        int(m),
        int(num_k_heads),
        int(num_v_heads),
        int(d_k),
        int(d_v),
        int(conv_channels),
        int(conv_kernel),
        int(state_row_stride_f32),
        int(s_offset_f32),
        int(conv_offset_bf16),
        int(num_state_rows),
        int(gate_is_sigmoid),
        float(rms_eps),
        float(q_scale),
        int(is_spec_verify),
        int(is_batched_decode),
    )


def _pack_qwen4_ple_params(
    *,
    m: int,
    s: int,
    h: int,
    conv_kernel: int,
    dilation: int,
    state_len: int,
    state_row_stride_bf16: int,
    ple_conv_offset_bf16: int,
    ple_hist_offset_i64: int,
    num_state_rows: int,
    eos_token_id: int,
    is_spec_verify: int,
    rms_eps: float,
    weight_scale: float,
    table_rows: int,
    ple_active: int,
) -> bytes:
    return struct.pack(
        "<10IiI2f2I",
        int(m),
        int(s),
        int(h),
        int(conv_kernel),
        int(dilation),
        int(state_len),
        int(state_row_stride_bf16),
        int(ple_conv_offset_bf16),
        int(ple_hist_offset_i64),
        int(num_state_rows),
        int(eos_token_id),
        int(is_spec_verify),
        float(rms_eps),
        float(weight_scale),
        int(table_rows),
        int(ple_active),
    )


def _pack_qwen4_dflash_conv_params(
    *,
    n: int,
    h: int,
    group_size: int,
    block_size: int,
    taps: int,
    delta_stride: int,
    side: int,
) -> bytes:
    return struct.pack(
        "<8I",
        int(n),
        int(h),
        int(group_size),
        int(block_size),
        int(taps),
        int(delta_stride),
        int(side),
        0,
    )


def _pack_qwen4_forge_step_params(
    *,
    token_cap: int,
    vocab_size: int,
    page_tokens: int,
    max_pages_per_seq: int,
    c_cap: int,
    t_cap: int,
    eos_token_id: int,
    max_generated: int = 128,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
) -> bytes:
    return struct.pack(
        "<6IiIff2I",
        int(token_cap),
        int(vocab_size),
        int(page_tokens),
        int(max_pages_per_seq),
        int(c_cap),
        int(t_cap),
        int(eos_token_id),
        int(max_generated),
        float(temperature),
        float(top_p),
        int(top_k),
        0,
    )


def _pack_qwen4_draft_sdpa_params(
    *,
    nq: int,
    nkv: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    has_output_gate: int,
    sm_scale: float,
) -> bytes:
    return struct.pack(
        "<6IfI",
        int(nq),
        int(nkv),
        int(num_q_heads),
        int(num_kv_heads),
        int(head_dim),
        int(has_output_gate),
        float(sm_scale),
        0,
    )


def _pack_qwen4_capture_hidden_params(
    *,
    m: int,
    s: int,
    h: int,
    num_cap_layers: int,
    cap_idx: int,
    num_state_rows: int,
    mode: int,
) -> bytes:
    return struct.pack(
        "<8I",
        int(m),
        int(s),
        int(h),
        int(num_cap_layers),
        int(cap_idx),
        int(num_state_rows),
        int(mode),
        0,
    )


def _pack_qwen4_spec_commit_params(
    *,
    state_row_stride_f32: int,
    num_state_rows: int,
    max_verify_m: int,
    hidden_elems: int,
) -> bytes:
    return struct.pack(
        "<8I",
        int(state_row_stride_f32),
        int(num_state_rows),
        int(max_verify_m),
        int(hidden_elems),
        0,
        0,
        0,
        0,
    )


def _pack_qwen4_spec_argmax_params(
    *,
    num_rows: int,
    vocab_size: int,
    dst_offset: int,
    update_mtp_next: int,
) -> bytes:
    return struct.pack(
        "<4I",
        int(num_rows),
        int(vocab_size),
        int(dst_offset),
        int(update_mtp_next),
    )


def _pack_qwen4_spec_forge_params(
    *,
    max_draft_k: int,
    verify_m: int,
    vocab_size: int,
    page_tokens: int,
    max_pages_per_seq: int,
    c_cap: int,
    t_cap: int,
    num_state_rows: int,
    ring_capacity: int,
    mask_token_id: int,
    eos_token_id: int,
    max_generated: int = 128,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
) -> bytes:
    return struct.pack(
        "<10IiIff2I",
        int(max_draft_k),
        int(verify_m),
        int(vocab_size),
        int(page_tokens),
        int(max_pages_per_seq),
        int(c_cap),
        int(t_cap),
        int(num_state_rows),
        int(ring_capacity),
        int(mask_token_id),
        int(eos_token_id),
        int(max_generated),
        float(temperature),
        float(top_p),
        int(top_k),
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
    *,
    include_live_serving: bool = False,
    include_speculative: bool = False,
    speculative_method: str = "none",
    use_real_arch: bool = False,
    dflash2_has_grouped_conv: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(compile_specs, pipeline_specs)`` wiring all ``grain`` Week 4 + M3 + glue MSL kernels."""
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
    _add_grain(
        "gemm_bf16",
        [
            "gemm_bf16_32x32",
            "gemm_bf16_64x64",
            "gemm_bf16_128x64",
            "gemm_bf16_out_64x64",
            "gemm_bf16_out_128x64",
        ],
        128,
    )
    if "gemm_mxfp8_w8a16_nax" in grain.KERNEL_CATALOG:
        _add_grain(
            "gemm_mxfp8_w8a16_nax",
            [
                "gemm_mxfp8_w8a16_nax_64x64_bf16",
                "gemm_mxfp8_w8a16_nax_128x64_bf16",
                "gemm_mxfp8_w8a16_nax_64x64_f32",
            ],
            128,
        )
    _add_grain("rmsnorm", ["rmsnorm_bf16"], 256)
    _add_grain("residual_rmsnorm", ["residual_rmsnorm_bf16"], 256)
    _add_grain("gather_rows", ["gather_rows_bf16"], 256)
    _add_grain("qk_rmsnorm_rope", ["qk_rmsnorm_rope_bf16"], 128)
    _add_grain("paged_kv_write", [f"paged_kv_write_{kv_suffix}"], 128)
    _add_grain("swiglu", ["swiglu_bf16"], 0)

    # Week 4 hybrid & DUO sidecar kernels (+ Wave 2A Chunked WY NAX GDN & QSA 4o6kv flash prefill)
    gdn_fns = ["gdn_decode_step_fp32", "gdn_prefill_chunk_fp32"]
    if use_real_arch:
        gdn_fns.extend(
            [
                "gdn_conv1d_prefill_bf16",
                "gdn_wy_intra_chunk_fp32",
                "gdn_prefill_chunk_wy_nax_fp32",
                "gdn_gated_rmsnorm_bf16",
            ]
        )
    _add_grain("gdn_recurrence", gdn_fns, 128)
    qsa_ext_suffix = "bf16" if kv_suffix == "bf16" else "4o6"
    qsa_fns = [f"qsa_decode_{kv_suffix}_d256", f"qsa_extend_{qsa_ext_suffix}_d256"]
    _add_grain("qsa_attention", qsa_fns, 128)
    if qsa_ext_suffix == "4o6" and "flash_prefill_nax" in grain.KERNEL_CATALOG:
        _add_grain("flash_prefill_nax", ["flash_prefill_nax_4o6_d256_qsa"], 128)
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
    elif arm_name == "nvfp4" and "moe_grouped_nax" in grain.KERNEL_CATALOG:
        _add_grain(
            "moe_grouped_nax",
            [
                "moe_sort_tokens_by_expert",
                "moe_gather_sorted_a_bf16",
                "moe_weighted_scatter_reduce_bf16",
            ],
            0,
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
            ],
            128,
        )

    # Thin Qwen4 glue kernels
    glue_fns = [
        ("qwen4_gemv_bf16_f32", 128),
        ("qwen4_gemv_bf16_bf16", 128),
        ("qwen4_gemv_bf16_smallm_f32", 128),
        ("qwen4_gemv_bf16_smallm_bf16", 128),
        ("qwen4_gemv_mxfp8_w8a16_f32", 128),
        ("qwen4_gemv_mxfp8_w8a16_bf16", 128),
        ("qwen4_gemm_mxfp8_w8a16_mma_f32", 128),
        ("qwen4_gemm_mxfp8_w8a16_mma_bf16", 128),
        ("qwen4_multi4_mxfp8_m1", 128),
        ("qwen4_multi4_mxfp8_mma", 128),
        ("qwen4_multi4_bf16", 128),
        ("qwen4_multi2_bf16_f32", 128),
        ("qwen4_shared_w13_swiglu_mxfp8_bf16", 128),
        ("qwen4_shared_w13_swiglu_bf16", 128),
        ("qwen4_moe_wave1_mxfp8", 128),
        ("qwen4_moe_wave1_bf16", 128),
        ("qwen4_cast_f32_to_bf16", 0),
        ("qwen4_broadcast_streams_bf16", 0),
        ("qwen4_add_vec_to_streams_bf16", 0),
        ("qwen4_collapse_streams_mean_bf16", 0),
        ("qwen4_gdn_prep", 32),
        ("qwen4_mul_silu_bf16", 0),
        ("qwen4_swiglu_interleaved_f32_to_bf16", 0),
        ("qwen4_add_shared_expert_bf16", 0),
    ]
    if use_real_arch:
        glue_fns.extend(
            [
                ("qwen4_hc_grouped_rmsnorm_bf16", 256),
                ("qwen4_hc_scaled_silu_bf16", 0),
                ("qwen4_hc_gate_mean_bf16", 0),
                ("qwen4_hc_combine_bf16", 0),
                ("qwen4_hc_combine_rmsnorm_bf16", 256),
                ("qwen4_hc_down_silu_inject_bf16", 128),
                ("qwen4_hc_down_silu_inject_mma_bf16", 512),
                ("qwen4_hc_up_gate_mean_bf16", 128),
                ("qwen4_hc_up_gate_mean_mma_bf16", 128),
                ("qwen4_gdn_conv1d_silu_bf16", 0),
                ("qwen4_gdn_real_prep", 32),
                ("qwen4_gdn_real_recurrence_fp32", 128),
                ("qwen4_gdn_gated_rmsnorm_bf16", 32),
                ("qwen4_gdn_conv1d_prep_bf16", 128),
                ("qwen4_gdn_real_recurrence_gated_rmsnorm_fp32", 256),
                ("qwen4_ple_hash_gather_fp8_bf16", 128),
                ("qwen4_ple_ngram_gather_nvfp4", 128),
                ("qwen4_ple_ngram_gather_nvfp4_prefill", 128),
                ("qwen4_ple_hist_update_i64", 0),
                ("qwen4_ple_gate_bf16", 256),
                ("qwen4_ple_conv1d_d3_add_bf16", 0),
            ]
        )
    if arm_name == "bf16":
        glue_fns.append(("qwen4_moe_bf16_gemm", 128))
    elif arm_name == "nvfp4":
        glue_fns.extend(
            [
                ("qwen4_mask_padded_router_topk", 0),
                ("qwen4_moe_nvfp4_gemm", 128),
                ("qwen4_moe_group_smallm", 64),
                ("qwen4_moe_nvfp4_w13_swiglu_bf16", 128),
                ("qwen4_moe_nvfp4_w13_swiglu_mma_bf16", 128),
                ("qwen4_moe_nvfp4_w2_reduce_bf16", 64),
                ("qwen4_moe_nvfp4_w2_reduce_mma_bf16", 128),
                ("qwen4_moe_nvfp4_w2_emajor_mma_bf16", 128),
                ("qwen4_moe_nvfp4_w2_slot_reduce_bf16", 256),
            ]
        )

    if include_live_serving:
        _add_grain("philox_sample", ["philox_sample_f32"], 256)
        _add_grain("completion_finalize", ["completion_finalize_abi6"], 0)
        glue_fns.extend(
            [
                ("qwen4_prepare_prefill_step", 0),
                ("qwen4_zero_gdn_state_if_fresh", 256),
                ("qwen4_save_prefill_last_normed_bf16", 0),
                ("qwen4_override_first_token_normed_bf16", 0),
                ("qwen4_prepare_decode_step", 0),
                ("qwen4_clear_completion_frame", 0),
                ("qwen4_finalize_prefill_only", 0),
                ("qwen4_commit_forge_step", 0),
            ]
        )
    if include_speculative:
        if "ring_verify" in grain.KERNEL_CATALOG:
            _add_grain("ring_verify", ["ring_verify_accept"], 256)
            _add_grain("ring_verify", ["ring_commit_advance", "ring_rollback_discard"], 32)
        if speculative_method == "dflash2":
            if "dflash2_draft" in grain.KERNEL_CATALOG:
                _add_grain("dflash2_draft", ["dflash2_context_fuse_bf16"], 256)
            if dflash2_has_grouped_conv:
                glue_fns.append(("qwen4_dflash2_grouped_conv_bf16", 0))
            glue_fns.extend(
                [
                    ("qwen4_dflash2_write_ctx_kv_ring_bf16", 32),
                    ("qwen4_draft_sdpa_ring_bf16", 32),
                    ("qwen4_dflash2_selector_topk_f32", 32),
                    ("qwen4_dflash2_selector_topk_merge_f32", 32),
                    ("qwen4_dflash2_selector_chain_f32", 256),
                ]
            )
        if speculative_method == "mtp" and "mtp_dspark" in grain.KERNEL_CATALOG:
            _add_grain("mtp_dspark", ["mtp_fuse_embed_hidden_bf16"], 128)
        if speculative_method == "mtp":
            glue_fns.extend(
                [
                    ("qwen4_dflash2_write_ctx_kv_ring_bf16", 32),
                    ("qwen4_mtp_sdpa_ring_bf16", 32),
                    ("qwen4_mtp_prep_shifted_hidden_bf16", 0),
                ]
            )
        if speculative_method == "mtp" and use_real_arch:
            glue_fns.extend(
                [
                    ("qwen4_mtp_feedback_norm_bf16", 256),
                    ("qwen4_mtp_add_tok_state_bf16", 0),
                ]
            )
        glue_fns.extend(
            [
                ("qwen4_residual_add_bf16", 0),
                ("qwen4_copy_bf16", 0),
                ("qwen4_draft_sdpa_bf16", 32),
                ("qwen4_gdn_spec_verify_fp32", 128),
                ("qwen4_gdn_spec_commit_fp32", 256),
                ("qwen4_capture_streams_hidden_bf16", 0),
                ("qwen4_spec_commit_hidden_bf16", 0),
                ("qwen4_load_spec_target_hidden_bf16", 0),
                ("qwen4_spec_argmax_draft_f32", 256),
                ("qwen4_prepare_spec_step", 0),
                ("qwen4_prepare_spec_verify_batch", 0),
                ("qwen4_finalize_speculative_abi6", 0),
            ]
        )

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
    *,
    arm_name: str = "bf16",
    include_speculative: bool = False,
    spec_num_cap_layers: int = 5,
    spec_verify_m: int = RUNG2_VERIFY_WIDTH,
    draft_q_dim: int = 0,
    draft_kv_dim: int = 0,
    draft_intermediate: int = 0,
) -> tuple[dict[str, int], int]:
    """Compute strip-packed 256-byte-aligned scratch offsets for up to ``max_m`` tokens.

    Keeps cross-layer persistent buffers (``streams``, ``branch_in``, ``normed``,
    ``attn_out_*``, ``hc_normed``, ``hc_inj_logits``, ``spec_cand_hidden``, and small
    draft/MTP buffers) strictly disjoint, while overlaying mutually exclusive stage
    workspaces (PLE / HC-mix / GDN / QSA / MoE / SpecCtx / FusedSteer) so ``M = 2048``
    for 35B-A3B stays compact (``~292 MiB <= 350 MiB``).
    """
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
    hc_lowrank = cfg.hc_lowrank
    max_rows_moe = max_m * top_k
    max_tiles_moe = (max_rows_moe + 15) // 16 + E
    max_k_i8 = align_up(max(H, I), 128)
    max_lin_n = max(H, S * H if hc_lowrank > 0 else H, hc_lowrank, Q_dim, KV_dim, gdn_qkv, gdn_v_tot, I_sh, E)
    gdn_wy_chunk_bytes = 73792  # GRAIN_GDN_WY_CHUNK_BYTES

    cur = 0

    def _alloc(nbytes: int) -> int:
        nonlocal cur
        off = align_up(cur, 256)
        cur = off + align_up(max(nbytes, 256), 256)
        return off

    def _alloc_at(pos: int, nbytes: int) -> tuple[int, int]:
        off = align_up(pos, 256)
        end = off + align_up(max(nbytes, 256), 256)
        return off, end

    # 1. Persistent across-layer scratch (never overlaid with any stage workspace)
    layout: dict[str, int] = {
        "streams": _alloc(max_m * S * H * 2),
        "branch_in": _alloc(max_m * H * 2),
        "normed": _alloc(max_m * H * 2),
        "last_row_normed": _alloc(H * 2),
        # `lin_f32` is only used by legacy 9 <= M <= 31 BF16 GEMM (M >= 32 uses direct BF16 NAX!)
        "lin_f32": _alloc(min(max_m, 31) * max_lin_n * 4),
        "attn_out_raw": _alloc(max_m * H * 2),
        "attn_out_steered": _alloc(max_m * H * 2),
    }
    if hc_lowrank > 0:
        layout["hc_normed"] = _alloc(max_m * S * H * 2)
        layout["hc_inj_logits"] = _alloc(max_m * S * 4)

    if include_speculative:
        dq = max(draft_q_dim, Q_dim, H)
        dkv = max(draft_kv_dim, KV_dim, H)
        di = max(draft_intermediate, I_sh, H)
        n_cap = max(1, spec_num_cap_layers)
        cand_width = max(n_cap * H, S * H if hc_lowrank > 0 else H)
        conv_delta_cols = max(256, 4 * max(1, H // 16))
        layout.update(
            {
                "spec_cand_hidden": _alloc(max(spec_verify_m, max_m) * cand_width * 2),
                "spec_sel_feats": _alloc(RUNG2_VERIFY_WIDTH * 512 * 2),
                "spec_sel_top_vals": _alloc(RUNG2_VERIFY_WIDTH * 16 * 4),
                "spec_sel_top_ids": _alloc(RUNG2_VERIFY_WIDTH * 16 * 4),
                "spec_sel_stage1_vals": _alloc(RUNG2_VERIFY_WIDTH * 32 * 16 * 4),
                "spec_sel_stage1_ids": _alloc(RUNG2_VERIFY_WIDTH * 32 * 16 * 4),
                "spec_draft_h": _alloc(RUNG2_VERIFY_WIDTH * H * 2),
                "spec_draft_normed": _alloc(RUNG2_VERIFY_WIDTH * H * 2),
                "spec_draft_q": _alloc(RUNG2_VERIFY_WIDTH * dq * 2),
                "spec_draft_q_gate": _alloc(RUNG2_VERIFY_WIDTH * dq * 2),
                "spec_draft_k": _alloc((RUNG2_VERIFY_WIDTH + 1) * dkv * 2),
                "spec_draft_v": _alloc((RUNG2_VERIFY_WIDTH + 1) * dkv * 2),
                "spec_draft_attn_out": _alloc(RUNG2_VERIFY_WIDTH * dq * 2),
                "spec_draft_o": _alloc(RUNG2_VERIFY_WIDTH * H * 2),
                "spec_draft_mlp_gate": _alloc(RUNG2_VERIFY_WIDTH * di * 2),
                "spec_draft_mlp_up": _alloc(RUNG2_VERIFY_WIDTH * di * 2),
                "spec_draft_mlp_act": _alloc(RUNG2_VERIFY_WIDTH * di * 2),
                "spec_draft_mlp_out": _alloc(RUNG2_VERIFY_WIDTH * H * 2),
                "spec_df_conv_delta": _alloc(RUNG2_VERIFY_WIDTH * conv_delta_cols * 2),
                "spec_df_conv_tmp": _alloc(RUNG2_VERIFY_WIDTH * H * 2),
                "spec_mtp_emb": _alloc(H * 2),
                "spec_mtp_cur_hidden": _alloc(max(H, S * H if hc_lowrank > 0 else H) * 2),
                "spec_mtp_streams": _alloc(S * H * 2),
                "spec_mtp_state_norm": _alloc(S * H * 2),
                "spec_mtp_state_path": _alloc(S * H * 2),
                "spec_mtp_emb_norm": _alloc(H * 2),
                "spec_mtp_tok_path": _alloc(H * 2),
            }
        )

    # 2. Strip-packed overlay region for mutually exclusive per-stage workspaces
    stage_base = align_up(cur, 256)
    stage_high_water = stage_base

    # Stage A: Layer-1 PLE
    p = stage_base
    layout["ple_vec"], p = _alloc_at(p, max_m * H * 2)
    if hc_lowrank > 0:
        layout["ple_emb"], p = _alloc_at(p, max_m * H * 2)
        layout["ple_key"], p = _alloc_at(p, max_m * S * H * 2)
        layout["ple_val"], p = _alloc_at(p, max_m * H * 2)
        layout["ple_gated"], p = _alloc_at(p, max_m * S * H * 2)
        layout["ple_norm_conv"], p = _alloc_at(p, max_m * S * H * 2)
    stage_high_water = max(stage_high_water, p)

    # Stage B: Dynamic 4-stream HC mix
    if hc_lowrank > 0:
        p = stage_base
        layout["hc_down"], p = _alloc_at(p, max_m * hc_lowrank * 2)
        layout["hc_bottleneck"], p = _alloc_at(p, max_m * hc_lowrank * 2)
        layout["hc_gate_logits"], p = _alloc_at(p, max_m * S * H * 2)
        stage_high_water = max(stage_high_water, p)

    # Stage C: GDN linear-attention (sub-overlays dead gdn_qkv+gdn_qkv_conv with gdn_wy_ws!)
    p = stage_base
    layout["gdn_v"], p = _alloc_at(p, max_m * gdn_v_tot * 2)
    layout["gdn_z"], p = _alloc_at(p, max_m * gdn_v_tot * 2)
    layout["gdn_a_raw"], p = _alloc_at(p, max_m * cfg.num_gdn_heads * 4)
    layout["gdn_b_raw"], p = _alloc_at(p, max_m * cfg.num_gdn_heads * 4)
    layout["gdn_alpha"], p = _alloc_at(p, max_m * cfg.num_gdn_heads * 4)
    layout["gdn_beta"], p = _alloc_at(p, max_m * cfg.num_gdn_heads * 4)
    layout["gdn_y"], p = _alloc_at(p, max_m * gdn_v_tot * 2)
    if hc_lowrank > 0:
        layout["gdn_q_f32"], p = _alloc_at(p, max_m * gdn_k_tot * 4)
        layout["gdn_k_f32"], p = _alloc_at(p, max_m * gdn_k_tot * 4)
    gdn_sub_base = p
    # Branch C1: pre-recurrence QKV & conv buffers (dead once q/k/v/alpha/beta are ready)
    p1 = gdn_sub_base
    layout["gdn_qkv"], p1 = _alloc_at(p1, max_m * gdn_qkv * 2)
    layout["gdn_q"], p1 = _alloc_at(p1, max_m * gdn_k_tot * 2)
    layout["gdn_k"], p1 = _alloc_at(p1, max_m * gdn_k_tot * 2)
    if hc_lowrank > 0:
        layout["gdn_qkv_conv"], p1 = _alloc_at(p1, max_m * gdn_qkv * 2)
    # Branch C2: FLA Chunked WY NAX workspace (only live during gdn_wy_intra_chunk -> gdn_prefill_chunk_wy_nax)
    p2 = gdn_sub_base
    if hc_lowrank > 0:
        wy_chunks = (max_m + 63) // 64
        layout["gdn_wy_ws"], p2 = _alloc_at(p2, wy_chunks * cfg.num_gdn_heads * gdn_wy_chunk_bytes)
    stage_high_water = max(stage_high_water, p1, p2)

    # Stage D: QSA sparse-attention
    p = stage_base
    layout["q_bf16"], p = _alloc_at(p, max_m * Q_dim * 2)
    layout["q_gate_bf16"], p = _alloc_at(p, max_m * Q_dim * 2)
    layout["k_bf16"], p = _alloc_at(p, max_m * KV_dim * 2)
    layout["v_bf16"], p = _alloc_at(p, max_m * KV_dim * 2)
    layout["qsa_attn_flat"], p = _alloc_at(p, max_m * Q_dim * 2)
    stage_high_water = max(stage_high_water, p)

    # Stage E: MoE + Shared expert (sub-overlays moe_a_sorted with moe_w2_bf16 and legacy f32 buffers!)
    p = stage_base
    layout["router_logits"], p = _alloc_at(p, max_m * E * 4)
    layout["moe_expert_ids"], p = _alloc_at(p, max_rows_moe * 4)
    layout["moe_expert_weights"], p = _alloc_at(p, max_rows_moe * 4)
    layout["moe_group_meta"], p = _alloc_at(p, 8192)
    layout["moe_expert_counts"], p = _alloc_at(p, E * 4)
    layout["moe_expert_offsets"], p = _alloc_at(p, (E + 1) * 4)
    layout["moe_sorted_slots"], p = _alloc_at(p, max_rows_moe * 4)
    layout["moe_tile_expert_id"], p = _alloc_at(p, max_tiles_moe * 4)
    layout["moe_tile_m_start"], p = _alloc_at(p, max_tiles_moe * 4)
    layout["moe_tile_m_count"], p = _alloc_at(p, max_tiles_moe * 4)
    layout["moe_num_active_tiles"], p = _alloc_at(p, 256)
    layout["moe_act_bf16"], p = _alloc_at(p, max_rows_moe * I * 2)
    layout["moe_out_bf16"], p = _alloc_at(p, max_m * H * 2)
    layout["sh_gate_bf16"], p = _alloc_at(p, max_m * I_sh * 2)
    layout["sh_up_bf16"], p = _alloc_at(p, max_m * I_sh * 2)
    layout["sh_act_bf16"], p = _alloc_at(p, max_m * I_sh * 2)
    layout["sh_out_bf16"], p = _alloc_at(p, max_m * H * 2)
    layout["sh_gate_scalar"], p = _alloc_at(p, max_m * 4)
    moe_sub_base = p
    # Branch E1: Grouped NAX NVFP4 MoE (`moe_a_sorted` is dead once w13 finishes -> reused by `moe_w2_bf16`!)
    p_e1 = moe_sub_base
    layout["moe_a_sorted"], p_e1 = _alloc_at(p_e1, max_rows_moe * H * 2)
    layout["moe_w2_bf16"] = layout["moe_a_sorted"]
    # Branch E2: Legacy / small-M MoE buffers (only M <= 31 for nvfp4; full M for bf16/mxfp4/pqa8)
    p_e2 = moe_sub_base
    legacy_rows_moe = (min(max_m, 31) * top_k) if arm_name == "nvfp4" else max_rows_moe
    if arm_name == "pqa8":
        layout["act_i8"], p_e2 = _alloc_at(p_e2, max_rows_moe * max_k_i8)
        layout["act_row_scales"], p_e2 = _alloc_at(p_e2, max_rows_moe * 4)
    else:
        layout["act_i8"], p_e2 = _alloc_at(p_e2, 256)
        layout["act_row_scales"], p_e2 = _alloc_at(p_e2, 256)
    f32_base = p_e2
    layout["moe_gate_up_f32"], p_gu = _alloc_at(f32_base, legacy_rows_moe * (2 * I) * 4)
    layout["moe_fc2_f32"], p_fc2 = _alloc_at(f32_base, legacy_rows_moe * H * 4)
    p_e2 = max(p_gu, p_fc2)
    stage_high_water = max(stage_high_water, p_e1, p_e2)

    # Stage F: Speculative context absorb (runs strictly after transformer pass)
    if include_speculative:
        dkv = max(draft_kv_dim, KV_dim, H)
        n_cap = max(1, spec_num_cap_layers)
        cand_width = max(n_cap * H, S * H if hc_lowrank > 0 else H)
        p = stage_base
        layout["spec_ctx_src"], p = _alloc_at(p, cand_width * 2)
        layout["spec_ctx_concat"], p = _alloc_at(p, n_cap * H * 2)
        layout["spec_ctx_h"], p = _alloc_at(p, max_m * H * 2)
        layout["spec_ctx_proj"], p = _alloc_at(p, max_m * H * 2)
        layout["spec_ctx_k"], p = _alloc_at(p, max_m * dkv * 2)
        layout["spec_ctx_v"], p = _alloc_at(p, max_m * dkv * 2)
        stage_high_water = max(stage_high_water, p)

    # Stage G: Fused subspace_steer_residual_rmsnorm_bf16 verification/benchmark buffers
    p = stage_base
    layout["fused_res"], p = _alloc_at(p, max_m * H * 2)
    layout["fused_norm_out"], p = _alloc_at(p, max_m * H * 2)
    stage_high_water = max(stage_high_water, p)

    return layout, align_up(stage_high_water, INGOT_PAGE_ALIGN_BYTES)


def _build_qwen4_transformer_ops(
    *,
    cfg: Qwen4MoeConfig,
    arm_name: str,
    m: int,
    batch_size: int,
    mode: str,  # "decode" | "extend" | "spec_verify"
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
    terminal_gather_last_row: bool = False,
    steering_scale_alloc_key: str = "abi.core_param_steering_scale",
    spec_capture_layer_ids: tuple[int, ...] = (),
    spec_capture_mode: str = "none",  # "none" | "pool_last" | "pool_row0" | "cand_all"
    spec_capture_full_streams: bool = False,
    spec_capture_mixed_input: bool = False,
    save_prefill_last_normed: bool = False,
    override_first_token_normed: bool = False,
    max_pages_per_seq: int = 16,
    qsa_top_k_pages_runtime: int = 0,
    first_op_barrier: int = 0,
    gdn_conv_offsets_bf16: dict[int, int] | None = None,
    ple_conv_offset_bf16: int = 0,
    ple_hist_offset_i64: int = 0,
    ple_weight_scale: float = 0.0,
    ple_active: bool = False,
) -> list[dict[str, Any]]:
    """Build exact symbolic Metal 4 ``ComputeDispatch`` ops for a full Qwen4 + DUO forward pass."""
    ops: list[dict[str, Any]] = []
    H = cfg.hidden_size
    S = cfg.num_hc_streams
    L_hc = cfg.hc_lowrank
    use_real_arch = L_hc > 0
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
    spec_snaps_aid = alloc_ids.get("state.spec_gdn_snapshots", cont_aid)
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
        s_key = f"{w_key[:-2]}.s" if w_key.endswith(".w") else ""
        if s_key and s_key in alloc_ids:
            # Wave 2A/2B Apple10 NAX MXFP8 W8A16 for M >= 32; MMA for 2 <= M < 32; LUT GEMV for M == 1!
            s_stride = (k_in + 31) // 32
            if (
                m >= 32
                and (k_in % 32 == 0)
                and "gemm_mxfp8_w8a16_nax_64x64_bf16" in pso_map
                and "gemm_mxfp8_w8a16_nax_64x64_f32" in pso_map
            ):
                if out_bf16:
                    tm = 128 if (m >= 128 and "gemm_mxfp8_w8a16_nax_128x64_bf16" in pso_map) else 64
                    fn = f"gemm_mxfp8_w8a16_nax_{tm}x64_bf16"
                else:
                    tm = 64
                    fn = "gemm_mxfp8_w8a16_nax_64x64_f32"
                p_aid, p_off = _p(
                    f"q4_nax_mx8_{m}_{n_out}_{k_in}_{s_stride}",
                    grain.pack_gemm_params(m, n_out, k_in, k_in, k_in, n_out, 0, s_stride),
                )
                ops.append(
                    _dispatch_op(
                        pso_map[fn],
                        ((n_out + 63) // 64, (m + tm - 1) // tm, 1),
                        (128, 1, 1),
                        [
                            (0, in_aid, in_off),
                            (1, w_aid, 0),
                            (2, alloc_ids[s_key], 0),
                            (3, out_aid, out_off),
                            (4, p_aid, p_off),
                        ],
                        barrier_before=barrier,
                    )
                )
                return
            if m >= 2 and (k_in % 32 == 0) and "qwen4_gemm_mxfp8_w8a16_mma_bf16" in pso_map:
                fn = "qwen4_gemm_mxfp8_w8a16_mma_bf16" if out_bf16 else "qwen4_gemm_mxfp8_w8a16_mma_f32"
                if n_out <= 1024 and k_in >= 256:
                    n_mode, n_tile = 3, 8
                elif n_out <= 4096 and k_in >= 128:
                    n_mode, n_tile = 2, 16
                elif n_out <= 32768 or m < 8:
                    n_mode, n_tile = 1, 32
                else:
                    n_mode, n_tile = 0, 64
                p_aid, p_off = _p(
                    f"q4gemm_mx8_{m}_{n_out}_{k_in}_{s_stride}_{n_mode}",
                    _pack_qwen4_gemm_params(
                        m, n_out, k_in, k_in, k_in, n_out, b_scale_stride=s_stride, n_tile_mode=n_mode
                    ),
                )
                ops.append(
                    _dispatch_op(
                        pso_map[fn],
                        ((n_out + n_tile - 1) // n_tile, (m + 7) // 8, 1),
                        (128, 1, 1),
                        [
                            (0, in_aid, in_off),
                            (1, w_aid, 0),
                            (2, alloc_ids[s_key], 0),
                            (3, out_aid, out_off),
                            (4, p_aid, p_off),
                        ],
                        barrier_before=barrier,
                    )
                )
                return
            fn = "qwen4_gemv_mxfp8_w8a16_bf16" if out_bf16 else "qwen4_gemv_mxfp8_w8a16_f32"
            p_aid, p_off = _p(
                f"q4gemv_mx8_{m}_{n_out}_{k_in}_{s_stride}",
                _pack_qwen4_gemm_params(m, n_out, k_in, k_in, k_in, n_out, b_scale_stride=s_stride),
            )
            ops.append(
                _dispatch_op(
                    pso_map[fn],
                    ((n_out + 3) // 4, (m + 7) // 8, 1),
                    (128, 1, 1),
                    [
                        (0, in_aid, in_off),
                        (1, w_aid, 0),
                        (2, alloc_ids[s_key], 0),
                        (3, out_aid, out_off),
                        (4, p_aid, p_off),
                    ],
                    barrier_before=barrier,
                )
            )
            return
        if 2 <= m <= 8:
            # Weight-reusing Small-M batched GEMV: reads each weight row ONCE across all M tokens!
            fn = "qwen4_gemv_bf16_smallm_bf16" if out_bf16 else "qwen4_gemv_bf16_smallm_f32"
            p_aid, p_off = _p(
                f"q4gemv_sm_{m}_{n_out}_{k_in}",
                _pack_qwen4_gemm_params(m, n_out, k_in, k_in, k_in, n_out),
            )
            ops.append(
                _dispatch_op(
                    pso_map[fn],
                    ((n_out + 3) // 4, 1, 1),
                    (128, 1, 1),
                    [(0, in_aid, in_off), (1, w_aid, 0), (2, out_aid, out_off), (3, p_aid, p_off)],
                    barrier_before=barrier,
                )
            )
        elif m >= 32 and k_in >= 32 and out_bf16 and "gemm_bf16_out_64x64" in pso_map:
            # Wave 2A/2B direct BF16-output Apple10 NAX GEMM (zero lin_f32, zero cast dispatch!)
            tm = 128 if (m >= 128 and "gemm_bf16_out_128x64" in pso_map) else 64
            gp_aid, gp_off = _p(
                f"gemm_bf16_{m}_{n_out}_{k_in}",
                grain.pack_gemm_params(m, n_out, k_in, k_in, k_in, n_out, 0, 0),
            )
            ops.append(
                _dispatch_op(
                    pso_map[f"gemm_bf16_out_{tm}x64"],
                    ((n_out + 63) // 64, (m + tm - 1) // tm, 1),
                    (128, 1, 1),
                    [(0, in_aid, in_off), (1, w_aid, 0), (2, out_aid, out_off), (3, gp_aid, gp_off)],
                    barrier_before=barrier,
                )
            )
        elif m >= 32 and k_in >= 32 and n_out >= 4 and (not out_bf16) and "gemm_bf16_64x64" in pso_map:
            tm = 128 if (m >= 128 and "gemm_bf16_128x64" in pso_map) else 64
            gp_aid, gp_off = _p(
                f"gemm_bf16_{m}_{n_out}_{k_in}",
                grain.pack_gemm_params(m, n_out, k_in, k_in, k_in, n_out, 0, 0),
            )
            ops.append(
                _dispatch_op(
                    pso_map[f"gemm_bf16_{tm}x64"],
                    ((n_out + 63) // 64, (m + tm - 1) // tm, 1),
                    (128, 1, 1),
                    [(0, in_aid, in_off), (1, w_aid, 0), (2, out_aid, out_off), (3, gp_aid, gp_off)],
                    barrier_before=barrier,
                )
            )
        elif m <= 8 or n_out < 32 or k_in < 32:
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

    def _emit_multi4_linear(
        projs: list[tuple[str, int, int, int, bool]],
        in_aid: int,
        in_off: int,
        k_in: int,
        *,
        barrier: int = 2,
    ) -> None:
        """Fuse 4 independent projections reading the same input into 1 single Metal dispatch."""
        assert len(projs) == 4
        s_keys = [f"{w_key[:-2]}.s" if w_key.endswith(".w") else "" for w_key, *_ in projs]
        all_mx8 = all(sk and sk in alloc_ids for sk in s_keys) and (k_in % 32 == 0)
        all_bf16 = all(not (sk and sk in alloc_ids) for sk in s_keys)
        n0, n1, n2, n3 = (p[3] for p in projs)
        mask = sum((1 << idx) if p[4] else 0 for idx, p in enumerate(projs))

        if all_mx8 and m <= 16 and "qwen4_multi4_mxfp8_m1" in pso_map:
            s_stride = (k_in + 31) // 32
            if m == 1:
                g0 = (n0 + 3) // 4
                g1 = g0 + (n1 + 3) // 4
                g2 = g1 + (n2 + 3) // 4
                g3 = g2 + (n3 + 3) // 4
                fn = "qwen4_multi4_mxfp8_m1"
                grid = (g3, 1, 1)
            else:
                g0 = (n0 + 31) // 32
                g1 = g0 + (n1 + 31) // 32
                g2 = g1 + (n2 + 31) // 32
                g3 = g2 + (n3 + 31) // 32
                fn = "qwen4_multi4_mxfp8_mma"
                grid = (g3, (m + 7) // 8, 1)
                mask |= 16
            mp_aid, mp_off = _p(
                f"q4_m4_mx8_{fn}_{m}_{k_in}_{n0}_{n1}_{n2}_{n3}_{mask}_{s_stride}",
                _pack_qwen4_multi4_params(
                    m=m, k=k_in, n0=n0, n1=n1, n2=n2, n3=n3,
                    g0=g0, g1=g1, g2=g2, g3=g3, out_bf16_mask=mask, s_stride=s_stride,
                ),
            )
            ops.append(
                _dispatch_op(
                    pso_map[fn],
                    grid,
                    (128, 1, 1),
                    [
                        (0, in_aid, in_off),
                        (1, alloc_ids[projs[0][0]], 0), (2, alloc_ids[s_keys[0]], 0),
                        (3, alloc_ids[projs[1][0]], 0), (4, alloc_ids[s_keys[1]], 0),
                        (5, alloc_ids[projs[2][0]], 0), (6, alloc_ids[s_keys[2]], 0),
                        (7, alloc_ids[projs[3][0]], 0), (8, alloc_ids[s_keys[3]], 0),
                        (9, projs[0][1], projs[0][2]),
                        (10, projs[1][1], projs[1][2]),
                        (11, projs[2][1], projs[2][2]),
                        (12, projs[3][1], projs[3][2]),
                        (13, mp_aid, mp_off),
                    ],
                    barrier_before=barrier,
                )
            )
            return

        if all_bf16 and m <= 16 and "qwen4_multi4_bf16" in pso_map:
            g0 = (n0 + 3) // 4
            g1 = g0 + (n1 + 3) // 4
            g2 = g1 + (n2 + 3) // 4
            g3 = g2 + (n3 + 3) // 4
            mp_aid, mp_off = _p(
                f"q4_m4_bf16_{m}_{k_in}_{n0}_{n1}_{n2}_{n3}_{mask}",
                _pack_qwen4_multi4_params(
                    m=m, k=k_in, n0=n0, n1=n1, n2=n2, n3=n3,
                    g0=g0, g1=g1, g2=g2, g3=g3, out_bf16_mask=mask, s_stride=0,
                ),
            )
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_multi4_bf16"],
                    (g3, (m + 7) // 8, 1),
                    (128, 1, 1),
                    [
                        (0, in_aid, in_off),
                        (1, alloc_ids[projs[0][0]], 0),
                        (2, alloc_ids[projs[1][0]], 0),
                        (3, alloc_ids[projs[2][0]], 0),
                        (4, alloc_ids[projs[3][0]], 0),
                        (5, projs[0][1], projs[0][2]),
                        (6, projs[1][1], projs[1][2]),
                        (7, projs[2][1], projs[2][2]),
                        (8, projs[3][1], projs[3][2]),
                        (9, mp_aid, mp_off),
                    ],
                    barrier_before=barrier,
                )
            )
            return

        for idx, (w_key, out_aid, out_off, n_out, out_bf16) in enumerate(projs):
            needs_lin_f32_barrier = (8 < m < 32) and (not all_mx8)
            _emit_bf16_linear(
                w_key, in_aid, in_off, out_aid, out_off, n_out, k_in,
                out_bf16=out_bf16, barrier=barrier if idx == 0 else (2 if needs_lin_f32_barrier else 0),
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
            use_decode = m <= 8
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
            use_decode = m <= 8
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
            g_sc = float(nvfp4_global_scales.get(prefix, 1.0))
            s2_key = f"{prefix}.s2"
            has_s2 = 1 if s2_key in alloc_ids else 0
            parity_s2 = 1 if (has_s2 and prefix.endswith(".gate_up")) else 0
            s2_aid = alloc_ids[s2_key] if has_s2 else zero_f32_aid
            mp_aid, mp_off = _p(
                f"q4_moe_nv_{prefix}_{m}_{n_out}_{k_in}_{E}_{top_k}_{has_s2}_{parity_s2}",
                _pack_qwen4_moe_nvfp4_params(
                    m,
                    n_out,
                    k_in,
                    k_in,
                    s_elems,
                    scale_stride,
                    n_out,
                    E,
                    top_k,
                    g_sc,
                    per_row_parity_s2=parity_s2,
                    has_s2_table=has_s2,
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
                        (3, s2_aid, 0),
                        (4, scratch_aid, scratch_layout["moe_expert_ids"]),
                        (5, alloc_ids[row_map_key], 0),
                        (6, scratch_aid, out_off),
                        (7, mp_aid, mp_off),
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
    hc_mma_mode = 1 if m >= 2 else 0
    hc_dyn_aid, hc_dyn_off = _p(
        f"q4_hcdyn_{m}_{S}_{H}_{L_hc}_{cfg.rms_norm_eps}_0_{hc_mma_mode}",
        _pack_qwen4_hc_dynamic_params(m, S, H, L_hc, cfg.rms_norm_eps, has_inject=0, mma_mode=hc_mma_mode),
    )
    hc_dyn_inj_aid, hc_dyn_inj_off = _p(
        f"q4_hcdyn_{m}_{S}_{H}_{L_hc}_{cfg.rms_norm_eps}_1_{hc_mma_mode}",
        _pack_qwen4_hc_dynamic_params(m, S, H, L_hc, cfg.rms_norm_eps, has_inject=1, mma_mode=hc_mma_mode),
    )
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
    rot_dim = cfg.qsa_rotary_dim
    rope_p_aid, rope_p_off = _p(
        f"q4_rope_{m}_{Hq}_{Hkv}_{D}_{rot_dim}_{cfg.rope_theta}",
        grain.pack_qk_norm_rope_params(
            m, Hq, Hkv, D, Q_dim, KV_dim, cfg.rms_norm_eps, cfg.rope_theta, rot_dim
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
    is_batched_dec = 1 if (mode == "decode" and batch_size > 1) else 0

    def _emit_real_hc_mix(
        hc_prefix: str, out_off: int, *, has_inject: bool, barrier: int = 2, skip_rmsnorm: bool = False
    ) -> None:
        if not skip_rmsnorm:
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_hc_grouped_rmsnorm_bf16"],
                    (S, m, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["streams"]),
                        (1, alloc_ids[f"{hc_prefix}.hc_norm"], 0),
                        (2, scratch_aid, scratch_layout["hc_normed"]),
                        (3, hc_dyn_aid, hc_dyn_off),
                    ],
                    barrier_before=barrier,
                )
            )
        hc_is_bf16 = (
            f"{hc_prefix}.down.s" not in alloc_ids
            and f"{hc_prefix}.up.s" not in alloc_ids
            and (not has_inject or f"{hc_prefix}.inject.s" not in alloc_ids)
        )
        can_fuse_hc = (
            hc_is_bf16
            and (m <= 16)
            and (L_hc % 8 == 0)
            and ((S * H) % 8 == 0)
            and "qwen4_hc_down_silu_inject_bf16" in pso_map
            and "qwen4_hc_up_gate_mean_bf16" in pso_map
        )
        if can_fuse_hc:
            down_barrier = barrier if skip_rmsnorm else 2
            tot_n = L_hc + (S if has_inject else 0)
            inj_w_aid = alloc_ids[f"{hc_prefix}.inject.w"] if has_inject else zero_bf16_aid
            p_aid, p_off = (hc_dyn_inj_aid, hc_dyn_inj_off) if has_inject else (hc_dyn_aid, hc_dyn_off)
            use_hc_mma = (
                hc_mma_mode != 0
                and "qwen4_hc_down_silu_inject_mma_bf16" in pso_map
                and "qwen4_hc_up_gate_mean_mma_bf16" in pso_map
            )
            if use_hc_mma:
                down_fn = "qwen4_hc_down_silu_inject_mma_bf16"
                down_grid_x = (L_hc + 7) // 8 + ((S + 7) // 8 if has_inject else 0)
                down_tg_x = 512
                up_fn = "qwen4_hc_up_gate_mean_mma_bf16"
                up_grid_x = (H + 31) // 32
            else:
                down_fn = "qwen4_hc_down_silu_inject_bf16"
                down_grid_x = (tot_n + 3) // 4
                down_tg_x = 128
                up_fn = "qwen4_hc_up_gate_mean_bf16"
                up_grid_x = (H + 3) // 4
            ops.append(
                _dispatch_op(
                    pso_map[down_fn],
                    (down_grid_x, (m + 7) // 8, 1),
                    (down_tg_x, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["hc_normed"]),
                        (1, alloc_ids[f"{hc_prefix}.down.w"], 0),
                        (2, inj_w_aid, 0),
                        (3, scratch_aid, scratch_layout["hc_bottleneck"]),
                        (4, scratch_aid, scratch_layout["hc_inj_logits"]),
                        (5, p_aid, p_off),
                    ],
                    barrier_before=down_barrier,
                )
            )
            ops.append(
                _dispatch_op(
                    pso_map[up_fn],
                    (up_grid_x, (m + 7) // 8, 1),
                    (128, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["hc_bottleneck"]),
                        (1, alloc_ids[f"{hc_prefix}.up.w"], 0),
                        (2, scratch_aid, scratch_layout["hc_normed"]),
                        (3, scratch_aid, out_off),
                        (4, hc_dyn_aid, hc_dyn_off),
                    ],
                    barrier_before=2,
                )
            )
            return

        _emit_bf16_linear(
            f"{hc_prefix}.down.w",
            scratch_aid, scratch_layout["hc_normed"],
            scratch_aid, scratch_layout["hc_down"],
            L_hc, S * H, out_bf16=True, barrier=barrier if skip_rmsnorm else 2,
        )
        if has_inject:
            _emit_bf16_linear(
                f"{hc_prefix}.inject.w",
                scratch_aid, scratch_layout["hc_normed"],
                scratch_aid, scratch_layout["hc_inj_logits"],
                S, S * H, out_bf16=False, barrier=2 if (8 < m < 32) else 0,
            )
        ops.append(
            _dispatch_op(
                pso_map["qwen4_hc_scaled_silu_bf16"],
                ((L_hc + 255) // 256, m, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["hc_down"]),
                    (1, scratch_aid, scratch_layout["hc_bottleneck"]),
                    (2, hc_dyn_aid, hc_dyn_off),
                ],
                barrier_before=2,
            )
        )
        _emit_bf16_linear(
            f"{hc_prefix}.up.w",
            scratch_aid, scratch_layout["hc_bottleneck"],
            scratch_aid, scratch_layout["hc_gate_logits"],
            S * H, L_hc, out_bf16=True, barrier=2,
        )
        ops.append(
            _dispatch_op(
                pso_map["qwen4_hc_gate_mean_bf16"],
                ((H + 255) // 256, m, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["hc_normed"]),
                    (1, scratch_aid, scratch_layout["hc_gate_logits"]),
                    (2, scratch_aid, out_off),
                    (3, hc_dyn_aid, hc_dyn_off),
                ],
                barrier_before=2,
            )
        )

    def _emit_real_hc_combine(block_out_off: int, *, barrier: int = 2) -> None:
        ops.append(
            _dispatch_op(
                pso_map["qwen4_hc_combine_bf16"],
                ((H + 255) // 256, m, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["streams"]),
                    (1, scratch_aid, block_out_off),
                    (2, scratch_aid, scratch_layout["hc_inj_logits"]),
                    (3, hc_dyn_aid, hc_dyn_off),
                ],
                barrier_before=barrier,
            )
        )

    def _emit_real_hc_combine_rmsnorm(block_out_off: int, next_hc_prefix: str, *, barrier: int = 2) -> None:
        ops.append(
            _dispatch_op(
                pso_map["qwen4_hc_combine_rmsnorm_bf16"],
                (S, m, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["streams"]),
                    (1, scratch_aid, block_out_off),
                    (2, scratch_aid, scratch_layout["hc_inj_logits"]),
                    (3, alloc_ids[f"{next_hc_prefix}.hc_norm"], 0),
                    (4, scratch_aid, scratch_layout["hc_normed"]),
                    (5, hc_dyn_aid, hc_dyn_off),
                ],
                barrier_before=barrier,
            )
        )

    hc_pre_normed = False
    hc_next_barrier = 2

    # 2. Hybrid 3:1 GDN + QSA layers
    for l in range(cfg.num_hidden_layers):
        lp = f"L{l}"

        # 2.0 Layer-2 PLE (index 1): exact real FP8 n-gram + dilated conv1d OR legacy synthetic gather
        if l == cfg.ple_layer_index:
            if use_real_arch and ple_active:
                ple_p_aid, ple_p_off = _p(
                    f"q4_real_ple_{m}_{S}_{H}_{ple_rows}_{mode}_{ple_weight_scale}",
                    _pack_qwen4_ple_params(
                        m=m,
                        s=S,
                        h=H,
                        conv_kernel=cfg.ple_conv_kernel_size,
                        dilation=cfg.ple_conv_dilation,
                        state_len=(cfg.ple_conv_kernel_size - 1) * cfg.ple_conv_dilation,
                        state_row_stride_bf16=cont_row_bytes // 2,
                        ple_conv_offset_bf16=ple_conv_offset_bf16,
                        ple_hist_offset_i64=ple_hist_offset_i64,
                        num_state_rows=num_state_rows,
                        eos_token_id=cfg.eos_token_id,
                        is_spec_verify=1 if mode == "spec_verify" else 0,
                        rms_eps=cfg.rms_norm_eps,
                        weight_scale=ple_weight_scale,
                        table_rows=ple_rows,
                        ple_active=1,
                    ),
                )
                use_parallel_ple = (
                    m >= 32
                    and mode == "extend"
                    and "ple.table_nvfp4" in alloc_ids
                    and "ple.scales_nvfp4" in alloc_ids
                    and "qwen4_ple_ngram_gather_nvfp4_prefill" in pso_map
                    and "qwen4_ple_hist_update_i64" in pso_map
                )
                if use_parallel_ple:
                    ops.append(
                        _dispatch_op(
                            pso_map["qwen4_ple_ngram_gather_nvfp4_prefill"],
                            (16, m, 1),
                            (128, 1, 1),
                            [
                                (0, alloc_ids["abi.input_token_ids"], 0),
                                (1, alloc_ids["abi.input_positions"], 0),
                                (2, alloc_ids["abi.state_slot_ids"], 0),
                                (3, alloc_ids["ple.multipliers"], 0),
                                (4, alloc_ids["ple.vocab_sizes"], 0),
                                (5, alloc_ids["ple.offsets"], 0),
                                (6, alloc_ids["ple.table_nvfp4"], 0),
                                (7, alloc_ids["ple.scales_nvfp4"], 0),
                                (8, cont_aid, 0),
                                (9, scratch_aid, scratch_layout["ple_emb"]),
                                (10, ple_p_aid, ple_p_off),
                            ],
                            barrier_before=2,
                        )
                    )
                elif "ple.table_nvfp4" in alloc_ids and "ple.scales_nvfp4" in alloc_ids:
                    ops.append(
                        _dispatch_op(
                            pso_map["qwen4_ple_ngram_gather_nvfp4"],
                            (16, 1, 1),
                            (128, 1, 1),
                            [
                                (0, alloc_ids["abi.input_token_ids"], 0),
                                (1, alloc_ids["abi.input_positions"], 0),
                                (2, alloc_ids["abi.state_slot_ids"], 0),
                                (3, alloc_ids["ple.multipliers"], 0),
                                (4, alloc_ids["ple.vocab_sizes"], 0),
                                (5, alloc_ids["ple.offsets"], 0),
                                (6, alloc_ids["ple.table_nvfp4"], 0),
                                (7, alloc_ids["ple.scales_nvfp4"], 0),
                                (8, cont_aid, 0),
                                (9, spec_snaps_aid, 0),
                                (10, scratch_aid, scratch_layout["ple_emb"]),
                                (11, ple_p_aid, ple_p_off),
                            ],
                            barrier_before=2,
                        )
                    )
                else:
                    ops.append(
                        _dispatch_op(
                            pso_map["qwen4_ple_hash_gather_fp8_bf16"],
                            (16, 1, 1),
                            (128, 1, 1),
                            [
                                (0, alloc_ids["abi.input_token_ids"], 0),
                                (1, alloc_ids["abi.input_positions"], 0),
                                (2, alloc_ids["abi.state_slot_ids"], 0),
                                (3, alloc_ids["ple.multipliers"], 0),
                                (4, alloc_ids["ple.vocab_sizes"], 0),
                                (5, alloc_ids["ple.offsets"], 0),
                                (6, alloc_ids["ple.table_fp8"], 0),
                                (7, cont_aid, 0),
                                (8, spec_snaps_aid, 0),
                                (9, scratch_aid, scratch_layout["ple_emb"]),
                                (10, ple_p_aid, ple_p_off),
                            ],
                            barrier_before=2,
                        )
                    )
                _emit_bf16_linear(
                    "ple.key_proj.w",
                    scratch_aid, scratch_layout["ple_emb"],
                    scratch_aid, scratch_layout["ple_key"],
                    S * H, H, out_bf16=True, barrier=2,
                )
                _emit_bf16_linear(
                    "ple.value_proj.w",
                    scratch_aid, scratch_layout["ple_emb"],
                    scratch_aid, scratch_layout["ple_val"],
                    H, H, out_bf16=True, barrier=2 if (8 < m < 32) else 0,
                )
                if use_parallel_ple:
                    # Runs concurrently with key/value NAX GEMMs after gather barrier -> 100% race-free!
                    ops.append(
                        _dispatch_op(
                            pso_map["qwen4_ple_hist_update_i64"],
                            (1, 1, 1),
                            (1, 1, 1),
                            [
                                (0, alloc_ids["abi.input_token_ids"], 0),
                                (1, alloc_ids["abi.input_positions"], 0),
                                (2, alloc_ids["abi.state_slot_ids"], 0),
                                (3, cont_aid, 0),
                                (4, ple_p_aid, ple_p_off),
                            ],
                            barrier_before=0,
                        )
                    )
                ops.append(
                    _dispatch_op(
                        pso_map["qwen4_ple_gate_bf16"],
                        (S, m, 1),
                        (256, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["ple_key"]),
                            (1, scratch_aid, scratch_layout["ple_val"]),
                            (2, scratch_aid, scratch_layout["streams"]),
                            (3, alloc_ids["ple.norm_key"], 0),
                            (4, alloc_ids["ple.norm_query"], 0),
                            (5, alloc_ids["ple.norm_conv"], 0),
                            (6, alloc_ids["abi.input_positions"], 0),
                            (7, scratch_aid, scratch_layout["ple_gated"]),
                            (8, scratch_aid, scratch_layout["ple_norm_conv"]),
                            (9, ple_p_aid, ple_p_off),
                        ],
                        barrier_before=2,
                    )
                )
                ops.append(
                    _dispatch_op(
                        pso_map["qwen4_ple_conv1d_d3_add_bf16"],
                        ((S * H + 255) // 256, 1, 1),
                        (256, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["ple_gated"]),
                            (1, scratch_aid, scratch_layout["ple_norm_conv"]),
                            (2, alloc_ids["ple.conv1d.w"], 0),
                            (3, alloc_ids["abi.input_positions"], 0),
                            (4, alloc_ids["abi.state_slot_ids"], 0),
                            (5, cont_aid, 0),
                            (6, spec_snaps_aid, 0),
                            (7, scratch_aid, scratch_layout["streams"]),
                            (8, ple_p_aid, ple_p_off),
                        ],
                        barrier_before=2,
                    )
                )
            elif (not use_real_arch) and ple_rows > 0:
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

        # 2.1 4-stream HC pre-mixer -> normalized attention/GDN input (`scratch_layout["normed"]`)
        if use_real_arch:
            _emit_real_hc_mix(
                f"{lp}.hc_attn",
                scratch_layout["normed"],
                has_inject=True,
                barrier=hc_next_barrier,
                skip_rmsnorm=hc_pre_normed,
            )
            hc_pre_normed = False
            hc_next_barrier = 2
            # Exact Hyperflare QWEN4_35B_GEOMETRY (`dflash_capture_mixed_input=True`):
            # Tap BF16 HC-mixed attention input (`block_in` in `scratch_layout["normed"]`) of
            # layer `l = target_l + 1` right after `attn_hyper_connection` into `spec_cand_hidden`.
            if spec_capture_mixed_input and spec_capture_mode != "none" and spec_capture_layer_ids:
                num_cap = len(spec_capture_layer_ids)
                for cap_idx, target_l in enumerate(spec_capture_layer_ids):
                    if target_l + 1 != l:
                        continue
                    if spec_capture_mode == "cand_all":
                        cp_aid, cp_off = _p(
                            f"q4_cap_bi_cand_{m}_{S}_{H}_{num_cap}_{cap_idx}_{num_state_rows}",
                            _pack_qwen4_capture_hidden_params(
                                m=m, s=S, h=H, num_cap_layers=num_cap, cap_idx=cap_idx,
                                num_state_rows=num_state_rows, mode=4,
                            ),
                        )
                        ops.append(
                            _dispatch_op(
                                pso_map["qwen4_capture_streams_hidden_bf16"],
                                ((H + 255) // 256, m, 1),
                                (256, 1, 1),
                                [
                                    (0, scratch_aid, scratch_layout["normed"]),
                                    (1, alloc_ids["abi.state_slot_ids"], 0),
                                    (2, zero_f32_aid, 0),
                                    (3, scratch_aid, scratch_layout["spec_cand_hidden"]),
                                    (4, cp_aid, cp_off),
                                ],
                                barrier_before=2,
                            )
                        )
                    else:
                        save_row_aid = (
                            alloc_ids["abi.save_token_rows"]
                            if spec_capture_mode == "pool_last"
                            else zero_f32_aid
                        )
                        cp_aid, cp_off = _p(
                            f"q4_cap_bi_pool_{m}_{S}_{H}_{num_cap}_{cap_idx}_{num_state_rows}",
                            _pack_qwen4_capture_hidden_params(
                                m=m, s=S, h=H, num_cap_layers=num_cap, cap_idx=cap_idx,
                                num_state_rows=num_state_rows, mode=5,
                            ),
                        )
                        ops.append(
                            _dispatch_op(
                                pso_map["qwen4_capture_streams_hidden_bf16"],
                                ((H + 255) // 256, 1, 1),
                                (256, 1, 1),
                                [
                                    (0, scratch_aid, scratch_layout["normed"]),
                                    (1, alloc_ids["abi.state_slot_ids"], 0),
                                    (2, save_row_aid, 0),
                                    (3, alloc_ids["state.spec_target_hidden"], 0),
                                    (4, cp_aid, cp_off),
                                ],
                                barrier_before=2,
                            )
                        )
        else:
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
            _emit_multi4_linear(
                [
                    (f"{lp}.gdn.qkv_proj.w", scratch_aid, scratch_layout["gdn_qkv"], cfg.gdn_qkv_out_features, True),
                    (f"{lp}.gdn.z_proj.w", scratch_aid, scratch_layout["gdn_z"], cfg.gdn_value_total_dim, True),
                    (f"{lp}.gdn.a_proj.w", scratch_aid, scratch_layout["gdn_a_raw"], cfg.num_gdn_heads, False),
                    (f"{lp}.gdn.b_proj.w", scratch_aid, scratch_layout["gdn_b_raw"], cfg.num_gdn_heads, False),
                ],
                scratch_aid, scratch_layout["normed"],
                H, barrier=2,
            )
            state_off_f32 = gdn_state_offsets_f32[l]
            if use_real_arch:
                conv_off_bf16 = (gdn_conv_offsets_bf16 or {}).get(l, 0)
                rgdn_p_aid, rgdn_p_off = _p(
                    f"q4_rgdn_{l}_{m}_{mode}_{state_off_f32}_{conv_off_bf16}_{num_state_rows}_{is_batched_dec}",
                    _pack_qwen4_real_gdn_params(
                        m=m,
                        num_k_heads=cfg.effective_gdn_key_heads,
                        num_v_heads=cfg.num_gdn_heads,
                        d_k=cfg.gdn_key_dim,
                        d_v=cfg.gdn_value_dim,
                        conv_channels=cfg.gdn_qkv_out_features,
                        conv_kernel=cfg.gdn_conv_kernel,
                        state_row_stride_f32=cont_row_stride_f32,
                        s_offset_f32=state_off_f32,
                        conv_offset_bf16=conv_off_bf16,
                        num_state_rows=num_state_rows,
                        gate_is_sigmoid=1 if cfg.gdn_output_gate_type == "sigmoid" else 0,
                        rms_eps=cfg.rms_norm_eps,
                        q_scale=1.0 / math.sqrt(float(cfg.gdn_key_dim)),
                        is_spec_verify=1 if mode == "spec_verify" else 0,
                        is_batched_decode=is_batched_dec,
                    ),
                )
                use_wy_nax_gdn = (
                    m >= 32
                    and mode == "extend"
                    and cfg.gdn_key_dim <= 128
                    and cfg.gdn_value_dim <= 128
                    and "gdn_wy_ws" in scratch_layout
                    and "gdn_conv1d_prefill_bf16" in pso_map
                    and "gdn_wy_intra_chunk_fp32" in pso_map
                    and "gdn_prefill_chunk_wy_nax_fp32" in pso_map
                    and "gdn_gated_rmsnorm_bf16" in pso_map
                )
                if use_wy_nax_gdn:
                    gdn_gate_mode = 0 if cfg.gdn_output_gate_type == "sigmoid" else 1
                    conv_wy_aid, conv_wy_off = _p(
                        f"q4_gdn_wy_conv_{l}_{m}_{state_off_f32}_{conv_off_bf16}_{num_state_rows}",
                        grain.pack_gdn_prefill_params(
                            m=m,
                            num_k_heads=cfg.effective_gdn_key_heads,
                            num_v_heads=cfg.num_gdn_heads,
                            head_k_dim=cfg.gdn_key_dim,
                            head_v_dim=cfg.gdn_value_dim,
                            conv_channels=cfg.gdn_qkv_out_features,
                            qk_stride=cfg.gdn_key_total_dim,
                            v_stride=cfg.gdn_value_total_dim,
                            state_row_stride_f32=cont_row_stride_f32,
                            s_offset_f32=state_off_f32,
                            conv_offset_bf16=conv_off_bf16,
                            num_state_rows=num_state_rows,
                            decay_is_log=0,
                            has_gated_rmsnorm=1,
                            gate_mode=1,  # Conv1d: apply SiLU(bfloat(conv))
                            rms_eps=cfg.rms_norm_eps,
                        ),
                    )
                    wy_p_aid, wy_p_off = _p(
                        f"q4_gdn_wy_{l}_{m}_{state_off_f32}_{conv_off_bf16}_{num_state_rows}_{gdn_gate_mode}",
                        grain.pack_gdn_prefill_params(
                            m=m,
                            num_k_heads=cfg.effective_gdn_key_heads,
                            num_v_heads=cfg.num_gdn_heads,
                            head_k_dim=cfg.gdn_key_dim,
                            head_v_dim=cfg.gdn_value_dim,
                            conv_channels=cfg.gdn_qkv_out_features,
                            qk_stride=cfg.gdn_key_total_dim,
                            v_stride=cfg.gdn_value_total_dim,
                            state_row_stride_f32=cont_row_stride_f32,
                            s_offset_f32=state_off_f32,
                            conv_offset_bf16=conv_off_bf16,
                            num_state_rows=num_state_rows,
                            decay_is_log=0,
                            has_gated_rmsnorm=1,
                            gate_mode=gdn_gate_mode,
                            rms_eps=cfg.rms_norm_eps,
                        ),
                    )
                    ops.append(
                        _dispatch_op(
                            pso_map["gdn_conv1d_prefill_bf16"],
                            ((cfg.gdn_qkv_out_features + 127) // 128, (m + 15) // 16, 1),
                            (128, 1, 1),
                            [
                                (0, scratch_aid, scratch_layout["gdn_qkv"]),
                                (1, alloc_ids[f"{lp}.gdn.conv1d.w"], 0),
                                (2, alloc_ids["abi.input_positions"], 0),
                                (3, alloc_ids["abi.state_slot_ids"], 0),
                                (4, cont_aid, 0),
                                (5, scratch_aid, scratch_layout["gdn_qkv_conv"]),
                                (6, conv_wy_aid, conv_wy_off),
                            ],
                            barrier_before=2,
                        )
                    )
                    ops.append(
                        _dispatch_op(
                            pso_map["qwen4_gdn_real_prep"],
                            (cfg.num_gdn_heads, m, 1),
                            (32, 1, 1),
                            [
                                (0, scratch_aid, scratch_layout["gdn_qkv_conv"]),
                                (1, scratch_aid, scratch_layout["gdn_a_raw"]),
                                (2, scratch_aid, scratch_layout["gdn_b_raw"]),
                                (3, alloc_ids[f"{lp}.gdn.a_log"], 0),
                                (4, alloc_ids[f"{lp}.gdn.dt_bias"], 0),
                                (5, scratch_aid, scratch_layout["gdn_q_f32"]),
                                (6, scratch_aid, scratch_layout["gdn_k_f32"]),
                                (7, scratch_aid, scratch_layout["gdn_v"]),
                                (8, scratch_aid, scratch_layout["gdn_alpha"]),
                                (9, scratch_aid, scratch_layout["gdn_beta"]),
                                (10, alloc_ids["abi.input_positions"], 0),
                                (11, rgdn_p_aid, rgdn_p_off),
                            ],
                            barrier_before=2,
                        )
                    )
                    ops.append(
                        _dispatch_op(
                            pso_map["gdn_wy_intra_chunk_fp32"],
                            ((m + 63) // 64, cfg.num_gdn_heads, 1),
                            (128, 1, 1),
                            [
                                (0, scratch_aid, scratch_layout["gdn_q_f32"]),
                                (1, scratch_aid, scratch_layout["gdn_k_f32"]),
                                (2, scratch_aid, scratch_layout["gdn_v"]),
                                (3, scratch_aid, scratch_layout["gdn_alpha"]),
                                (4, scratch_aid, scratch_layout["gdn_beta"]),
                                (5, alloc_ids["abi.input_positions"], 0),
                                (6, scratch_aid, scratch_layout["gdn_wy_ws"]),
                                (7, wy_p_aid, wy_p_off),
                            ],
                            barrier_before=2,
                        )
                    )
                    ops.append(
                        _dispatch_op(
                            pso_map["gdn_prefill_chunk_wy_nax_fp32"],
                            ((cfg.gdn_value_dim + 31) // 32, cfg.num_gdn_heads, 1),
                            (128, 1, 1),
                            [
                                (0, scratch_aid, scratch_layout["gdn_wy_ws"]),
                                (1, alloc_ids["abi.input_positions"], 0),
                                (2, alloc_ids["abi.state_slot_ids"], 0),
                                (3, cont_aid, 0),
                                (4, scratch_aid, scratch_layout["gdn_y"]),
                                (5, wy_p_aid, wy_p_off),
                            ],
                            barrier_before=2,
                        )
                    )
                    ops.append(
                        _dispatch_op(
                            pso_map["gdn_gated_rmsnorm_bf16"],
                            (cfg.num_gdn_heads, (m + 3) // 4, 1),
                            (128, 1, 1),
                            [
                                (0, scratch_aid, scratch_layout["gdn_y"]),
                                (1, scratch_aid, scratch_layout["gdn_z"]),
                                (2, alloc_ids[f"{lp}.gdn.norm"], 0),
                                (3, alloc_ids["abi.input_positions"], 0),
                                (4, alloc_ids["abi.state_slot_ids"], 0),
                                (5, wy_p_aid, wy_p_off),
                            ],
                            barrier_before=2,
                        )
                    )
                else:
                    can_fuse_gdn_conv = (
                        cfg.gdn_key_dim <= 128
                        and cfg.gdn_value_dim <= 128
                        and "qwen4_gdn_conv1d_prep_bf16" in pso_map
                    )
                    if can_fuse_gdn_conv:
                        ops.append(
                            _dispatch_op(
                                pso_map["qwen4_gdn_conv1d_prep_bf16"],
                                (cfg.num_gdn_heads, batch_size if is_batched_dec else 1, 1),
                                (128, 1, 1),
                                [
                                    (0, scratch_aid, scratch_layout["gdn_qkv"]),
                                    (1, alloc_ids[f"{lp}.gdn.conv1d.w"], 0),
                                    (2, scratch_aid, scratch_layout["gdn_a_raw"]),
                                    (3, scratch_aid, scratch_layout["gdn_b_raw"]),
                                    (4, alloc_ids[f"{lp}.gdn.a_log"], 0),
                                    (5, alloc_ids[f"{lp}.gdn.dt_bias"], 0),
                                    (6, alloc_ids["abi.input_positions"], 0),
                                    (7, alloc_ids["abi.state_slot_ids"], 0),
                                    (8, cont_aid, 0),
                                    (9, spec_snaps_aid, 0),
                                    (10, scratch_aid, scratch_layout["gdn_q_f32"]),
                                    (11, scratch_aid, scratch_layout["gdn_k_f32"]),
                                    (12, scratch_aid, scratch_layout["gdn_v"]),
                                    (13, scratch_aid, scratch_layout["gdn_alpha"]),
                                    (14, scratch_aid, scratch_layout["gdn_beta"]),
                                    (15, rgdn_p_aid, rgdn_p_off),
                                ],
                                barrier_before=2,
                            )
                        )
                    else:
                        ops.append(
                            _dispatch_op(
                                pso_map["qwen4_gdn_conv1d_silu_bf16"],
                                ((cfg.gdn_qkv_out_features + 255) // 256, batch_size if is_batched_dec else 1, 1),
                                (256, 1, 1),
                                [
                                    (0, scratch_aid, scratch_layout["gdn_qkv"]),
                                    (1, alloc_ids[f"{lp}.gdn.conv1d.w"], 0),
                                    (2, alloc_ids["abi.input_positions"], 0),
                                    (3, alloc_ids["abi.state_slot_ids"], 0),
                                    (4, cont_aid, 0),
                                    (5, spec_snaps_aid, 0),
                                    (6, scratch_aid, scratch_layout["gdn_qkv_conv"]),
                                    (7, rgdn_p_aid, rgdn_p_off),
                                ],
                                barrier_before=2,
                            )
                        )
                        ops.append(
                            _dispatch_op(
                                pso_map["qwen4_gdn_real_prep"],
                                (cfg.num_gdn_heads, m, 1),
                                (32, 1, 1),
                                [
                                    (0, scratch_aid, scratch_layout["gdn_qkv_conv"]),
                                    (1, scratch_aid, scratch_layout["gdn_a_raw"]),
                                    (2, scratch_aid, scratch_layout["gdn_b_raw"]),
                                    (3, alloc_ids[f"{lp}.gdn.a_log"], 0),
                                    (4, alloc_ids[f"{lp}.gdn.dt_bias"], 0),
                                    (5, scratch_aid, scratch_layout["gdn_q_f32"]),
                                    (6, scratch_aid, scratch_layout["gdn_k_f32"]),
                                    (7, scratch_aid, scratch_layout["gdn_v"]),
                                    (8, scratch_aid, scratch_layout["gdn_alpha"]),
                                    (9, scratch_aid, scratch_layout["gdn_beta"]),
                                    (10, alloc_ids["abi.input_positions"], 0),
                                    (11, rgdn_p_aid, rgdn_p_off),
                                ],
                                barrier_before=2,
                            )
                        )
                    if (
                        m <= 8
                        and cfg.gdn_key_dim <= 128
                        and cfg.gdn_value_dim <= 128
                        and "qwen4_gdn_real_recurrence_gated_rmsnorm_fp32" in pso_map
                    ):
                        ops.append(
                            _dispatch_op(
                                pso_map["qwen4_gdn_real_recurrence_gated_rmsnorm_fp32"],
                                (cfg.num_gdn_heads, batch_size if is_batched_dec else 1, 1),
                                (256, 1, 1),
                                [
                                    (0, scratch_aid, scratch_layout["gdn_q_f32"]),
                                    (1, scratch_aid, scratch_layout["gdn_k_f32"]),
                                    (2, scratch_aid, scratch_layout["gdn_v"]),
                                    (3, scratch_aid, scratch_layout["gdn_alpha"]),
                                    (4, scratch_aid, scratch_layout["gdn_beta"]),
                                    (5, scratch_aid, scratch_layout["gdn_z"]),
                                    (6, alloc_ids[f"{lp}.gdn.norm"], 0),
                                    (7, alloc_ids["abi.state_slot_ids"], 0),
                                    (8, cont_aid, 0),
                                    (9, spec_snaps_aid, 0),
                                    (10, scratch_aid, scratch_layout["gdn_y"]),
                                    (11, rgdn_p_aid, rgdn_p_off),
                                ],
                                barrier_before=2,
                            )
                        )
                    else:
                        ops.append(
                            _dispatch_op(
                                pso_map["qwen4_gdn_real_recurrence_fp32"],
                                ((cfg.gdn_value_dim + 3) // 4, cfg.num_gdn_heads, batch_size if is_batched_dec else 1),
                                (128, 1, 1),
                                [
                                    (0, scratch_aid, scratch_layout["gdn_q_f32"]),
                                    (1, scratch_aid, scratch_layout["gdn_k_f32"]),
                                    (2, scratch_aid, scratch_layout["gdn_v"]),
                                    (3, scratch_aid, scratch_layout["gdn_alpha"]),
                                    (4, scratch_aid, scratch_layout["gdn_beta"]),
                                    (5, alloc_ids["abi.state_slot_ids"], 0),
                                    (6, cont_aid, 0),
                                    (7, spec_snaps_aid, 0),
                                    (8, scratch_aid, scratch_layout["gdn_y"]),
                                    (9, rgdn_p_aid, rgdn_p_off),
                                ],
                                barrier_before=2,
                            )
                        )
                        ops.append(
                            _dispatch_op(
                                pso_map["qwen4_gdn_gated_rmsnorm_bf16"],
                                (cfg.num_gdn_heads, m, 1),
                                (32, 1, 1),
                                [
                                    (0, scratch_aid, scratch_layout["gdn_y"]),
                                    (1, scratch_aid, scratch_layout["gdn_z"]),
                                    (2, alloc_ids[f"{lp}.gdn.norm"], 0),
                                    (3, rgdn_p_aid, rgdn_p_off),
                                ],
                                barrier_before=2,
                            )
                        )
            else:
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
                            (8, alloc_ids["abi.input_positions"], 0),
                            (9, gdn_prep_aid, gdn_prep_off),
                        ],
                        barrier_before=2,
                    )
                )

                # Real grain FP32 GDN recurrence in ContinuationPool (row 0 = immutable null row!)
                is_prefill_flag = 0 if mode == "decode" else 1
                if mode == "spec_verify":
                    gdn_fn = "qwen4_gdn_spec_verify_fp32"
                    gdn_grid_z = 1
                elif mode == "decode":
                    gdn_fn = "gdn_decode_step_fp32"
                    gdn_grid_z = batch_size
                else:
                    gdn_fn = "gdn_prefill_chunk_fp32"
                    gdn_grid_z = 1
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
                if mode == "spec_verify":
                    gdn_bufs = [
                        (0, scratch_aid, scratch_layout["gdn_q"]),
                        (1, scratch_aid, scratch_layout["gdn_k"]),
                        (2, scratch_aid, scratch_layout["gdn_v"]),
                        (3, scratch_aid, scratch_layout["gdn_alpha"]),
                        (4, scratch_aid, scratch_layout["gdn_beta"]),
                        (5, alloc_ids["abi.state_slot_ids"], 0),
                        (6, cont_aid, 0),
                        (7, alloc_ids["state.spec_gdn_snapshots"], 0),
                        (8, scratch_aid, scratch_layout["gdn_y"]),
                        (9, gdn_p_aid, gdn_p_off),
                    ]
                else:
                    gdn_bufs = [
                        (0, scratch_aid, scratch_layout["gdn_q"]),
                        (1, scratch_aid, scratch_layout["gdn_k"]),
                        (2, scratch_aid, scratch_layout["gdn_v"]),
                        (3, scratch_aid, scratch_layout["gdn_alpha"]),
                        (4, scratch_aid, scratch_layout["gdn_beta"]),
                        (5, alloc_ids["abi.state_slot_ids"], 0),
                        (6, cont_aid, 0),
                        (7, scratch_aid, scratch_layout["gdn_y"]),
                        (8, gdn_p_aid, gdn_p_off),
                    ]
                ops.append(
                    _dispatch_op(
                        pso_map[gdn_fn],
                        ((cfg.gdn_value_dim + 3) // 4, cfg.num_gdn_heads, gdn_grid_z),
                        (128, 1, 1),
                        gdn_bufs,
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
            if cfg.has_qsa_output_gate:
                _emit_multi4_linear(
                    [
                        (f"{lp}.qsa.q_proj.w", scratch_aid, scratch_layout["q_bf16"], Q_dim, True),
                        (f"{lp}.qsa.q_gate_proj.w", scratch_aid, scratch_layout["q_gate_bf16"], Q_dim, True),
                        (f"{lp}.qsa.k_proj.w", scratch_aid, scratch_layout["k_bf16"], KV_dim, True),
                        (f"{lp}.qsa.v_proj.w", scratch_aid, scratch_layout["v_bf16"], KV_dim, True),
                    ],
                    scratch_aid, scratch_layout["normed"],
                    H, barrier=2,
                )
            else:
                _emit_bf16_linear(
                    f"{lp}.qsa.q_proj.w",
                    scratch_aid, scratch_layout["normed"],
                    scratch_aid, scratch_layout["q_bf16"],
                    Q_dim, H, out_bf16=True, barrier=2,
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
            elif (
                mode == "extend"
                and m >= 32
                and qsa_ext_suffix == "4o6"
                and qsa_top_k_pages_runtime == 0
                and D <= 256
                and (D % 16 == 0)
                and "flash_prefill_nax_4o6_d256_qsa" in pso_map
            ):
                qsa_flash_aid, qsa_flash_off = _p(
                    f"q4_qsa_flash_{m}_{Hq}_{Hkv}_{D}_{cfg.page_tokens}_{max_pages_per_seq}_{num_kv_pages}_{has_gate_flag}",
                    grain.pack_flash_prefill_qsa_params(
                        m=m,
                        num_q_heads=Hq,
                        num_kv_heads=Hkv,
                        head_dim=D,
                        q_stride=Q_dim,
                        gate_stride=Q_dim,
                        o_stride=Q_dim,
                        page_tokens=cfg.page_tokens,
                        max_pages_per_seq=max_pages_per_seq,
                        num_pages=num_kv_pages,
                        is_paged=1,
                        has_output_gate=has_gate_flag,
                        sm_scale=sm_scale,
                        k_scale=1.0,
                        v_scale=1.0,
                        k_heads_stride=0,
                    ),
                )
                ops.append(
                    _dispatch_op(
                        pso_map["flash_prefill_nax_4o6_d256_qsa"],
                        ((m + 31) // 32, Hq, 1),
                        (128, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["q_bf16"]),
                            (1, kv_k_aid, 0),
                            (2, kv_v_aid, 0),
                            (3, alloc_ids["abi.page_block_table"], 0),
                            (4, alloc_ids["abi.input_positions"], 0),
                            (5, alloc_ids["abi.seq_lens"], 0),
                            (6, scratch_aid, scratch_layout["q_gate_bf16"]),
                            (7, scratch_aid, scratch_layout["qsa_attn_flat"]),
                            (8, qsa_flash_aid, qsa_flash_off),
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
                        (6, alloc_ids[steering_scale_alloc_key], 0),
                        (7, scratch_aid, scratch_layout["attn_out_steered"]),
                        (8, sp_aid, sp_off),
                    ],
                    barrier_before=2,
                )
            )
            attn_post_off = scratch_layout["attn_out_steered"]

        # 2.4 4-stream HC post-mixer (attention/GDN residual update)
        if use_real_arch:
            if "qwen4_hc_combine_rmsnorm_bf16" in pso_map:
                _emit_real_hc_combine_rmsnorm(attn_post_off, f"{lp}.hc_mlp", barrier=2)
                # 2.5 4-stream HC pre-mixer (MLP, skipping already-fused rmsnorm!)
                _emit_real_hc_mix(
                    f"{lp}.hc_mlp", scratch_layout["normed"], has_inject=True, barrier=2, skip_rmsnorm=True
                )
            else:
                _emit_real_hc_combine(attn_post_off, barrier=2)
                _emit_real_hc_mix(f"{lp}.hc_mlp", scratch_layout["normed"], has_inject=True, barrier=2)
        else:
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
        router_bf16 = (f"{lp}.router.s" not in alloc_ids) and (f"{lp}.shared.expert_gate.s" not in alloc_ids)
        sh_mx8 = (f"{lp}.shared.gate.s" in alloc_ids) and (f"{lp}.shared.up.s" in alloc_ids)
        sh_bf16 = (f"{lp}.shared.gate.s" not in alloc_ids) and (f"{lp}.shared.up.s" not in alloc_ids)
        use_wave1_mx8 = router_bf16 and sh_mx8 and (m <= 16) and (H % 32 == 0) and ("qwen4_moe_wave1_mxfp8" in pso_map)
        use_wave1_bf16 = router_bf16 and sh_bf16 and (m <= 16) and (H % 8 == 0) and ("qwen4_moe_wave1_bf16" in pso_map)

        if use_wave1_mx8 or use_wave1_bf16:
            # Wave 1 (5 dispatches -> 1): router + shared_expert_gate + shared(gate+up+SwiGLU)
            g0 = (E + 3) // 4
            g1 = g0 + 1
            g2 = g1 + (I_sh + 3) // 4
            s_stride_h = (H + 31) // 32
            w1_aid, w1_off = _p(
                f"q4_moew1_{m}_{H}_{E}_{I_sh}_{s_stride_h}",
                _pack_qwen4_multi4_params(
                    m=m, k=H, n0=E, n1=1, n2=I_sh, n3=0,
                    g0=g0, g1=g1, g2=g2, g3=g2, out_bf16_mask=4, s_stride=s_stride_h,
                ),
            )
            if use_wave1_mx8:
                ops.append(
                    _dispatch_op(
                        pso_map["qwen4_moe_wave1_mxfp8"],
                        (g2, (m + 7) // 8, 1),
                        (128, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["normed"]),
                            (1, alloc_ids[f"{lp}.router.w"], 0),
                            (2, alloc_ids[f"{lp}.shared.expert_gate.w"], 0),
                            (3, alloc_ids[f"{lp}.shared.gate.w"], 0),
                            (4, alloc_ids[f"{lp}.shared.gate.s"], 0),
                            (5, alloc_ids[f"{lp}.shared.up.w"], 0),
                            (6, alloc_ids[f"{lp}.shared.up.s"], 0),
                            (7, scratch_aid, scratch_layout["router_logits"]),
                            (8, scratch_aid, scratch_layout["sh_gate_scalar"]),
                            (9, scratch_aid, scratch_layout["sh_act_bf16"]),
                            (10, w1_aid, w1_off),
                        ],
                        barrier_before=2,
                    )
                )
            else:
                ops.append(
                    _dispatch_op(
                        pso_map["qwen4_moe_wave1_bf16"],
                        (g2, (m + 7) // 8, 1),
                        (128, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["normed"]),
                            (1, alloc_ids[f"{lp}.router.w"], 0),
                            (2, alloc_ids[f"{lp}.shared.expert_gate.w"], 0),
                            (3, alloc_ids[f"{lp}.shared.gate.w"], 0),
                            (4, alloc_ids[f"{lp}.shared.up.w"], 0),
                            (5, scratch_aid, scratch_layout["router_logits"]),
                            (6, scratch_aid, scratch_layout["sh_gate_scalar"]),
                            (7, scratch_aid, scratch_layout["sh_act_bf16"]),
                            (8, w1_aid, w1_off),
                        ],
                        barrier_before=2,
                    )
                )
            # Wave 2 (concurrent): router_topk_f32 + shared.down (independent buffers!)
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
            _emit_bf16_linear(
                f"{lp}.shared.down.w",
                scratch_aid, scratch_layout["sh_act_bf16"],
                scratch_aid, scratch_layout["sh_out_bf16"],
                H, I_sh, out_bf16=True, barrier=0,
            )
        else:
            _emit_bf16_linear(
                f"{lp}.router.w",
                scratch_aid, scratch_layout["normed"],
                scratch_aid, scratch_layout["router_logits"],
                E, H, out_bf16=False, barrier=2,
            )
            _emit_bf16_linear(
                f"{lp}.shared.gate.w",
                scratch_aid, scratch_layout["normed"],
                scratch_aid, scratch_layout["sh_gate_bf16"],
                I_sh, H, out_bf16=True, barrier=2 if (8 < m < 32) else 0,
            )
            _emit_bf16_linear(
                f"{lp}.shared.up.w",
                scratch_aid, scratch_layout["normed"],
                scratch_aid, scratch_layout["sh_up_bf16"],
                I_sh, H, out_bf16=True, barrier=2 if (8 < m < 32) else 0,
            )
            _emit_bf16_linear(
                f"{lp}.shared.expert_gate.w",
                scratch_aid, scratch_layout["normed"],
                scratch_aid, scratch_layout["sh_gate_scalar"],
                1, H, out_bf16=False, barrier=2 if (8 < m < 32) else 0,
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
                    barrier_before=0,
                )
            )
            _emit_bf16_linear(
                f"{lp}.shared.down.w",
                scratch_aid, scratch_layout["sh_act_bf16"],
                scratch_aid, scratch_layout["sh_out_bf16"],
                H, I_sh, out_bf16=True, barrier=2,
            )

        # Wave 3 & 4: Routed MoE + Shared Expert Add
        use_grouped_nax_nvfp4 = (
            arm_name == "nvfp4"
            and m >= 32
            and (H % 32 == 0)
            and (I % 32 == 0)
            and E <= 512
            and "moe_sort_tokens_by_expert" in pso_map
            and "moe_gather_sorted_a_bf16" in pso_map
            and "moe_nvfp4_w4a16_grouped_nax_w13_swiglu_tm16_bf16" in pso_map
            and "moe_nvfp4_w4a16_grouped_nax_tm16_bf16" in pso_map
            and "moe_weighted_scatter_reduce_bf16" in pso_map
        )
        if use_grouped_nax_nvfp4:
            gu_prefix = f"{lp}.moe.gate_up"
            dn_prefix = f"{lp}.moe.down"
            s_elems_h = align_up(H, 256)
            s_elems_i = align_up(I, 256)
            gu_s2_key = f"{gu_prefix}.s2"
            dn_s2_key = f"{dn_prefix}.s2"
            gu_has_s2 = gu_s2_key in alloc_ids
            dn_has_s2 = dn_s2_key in alloc_ids
            if gu_has_s2:
                gu_s2_aid, gu_s2_off = alloc_ids[gu_s2_key], 0
                gu_s2_per_half = 1
            else:
                gu_gsc = float(nvfp4_global_scales.get(gu_prefix, 1.0))
                gu_s2_aid, gu_s2_off = _p(
                    f"q4_nv_s2_const_{E}_{gu_gsc:.8g}",
                    np.full((E,), gu_gsc, dtype=np.float32).tobytes(),
                )
                gu_s2_per_half = 0
            if dn_has_s2:
                dn_s2_aid, dn_s2_off = alloc_ids[dn_s2_key], 0
            else:
                dn_gsc = float(nvfp4_global_scales.get(dn_prefix, 1.0))
                dn_s2_aid, dn_s2_off = _p(
                    f"q4_nv_s2_const_{E}_{dn_gsc:.8g}",
                    np.full((E,), dn_gsc, dtype=np.float32).tobytes(),
                )

            if m >= 1024 and "moe_nvfp4_w4a16_grouped_nax_w13_swiglu_bf16" in pso_map:
                tile_m = 64
                w13_fn = "moe_nvfp4_w4a16_grouped_nax_w13_swiglu_bf16"
                w2_fn = "moe_nvfp4_w4a16_grouped_nax_bf16"
            elif m >= 256 and "moe_nvfp4_w4a16_grouped_nax_w13_swiglu_tm32_bf16" in pso_map:
                tile_m = 32
                w13_fn = "moe_nvfp4_w4a16_grouped_nax_w13_swiglu_tm32_bf16"
                w2_fn = "moe_nvfp4_w4a16_grouped_nax_tm32_bf16"
            else:
                tile_m = 16
                w13_fn = "moe_nvfp4_w4a16_grouped_nax_w13_swiglu_tm16_bf16"
                w2_fn = "moe_nvfp4_w4a16_grouped_nax_tm16_bf16"

            total_slots = m * top_k
            max_tiles = (total_slots + tile_m - 1) // tile_m + E
            sort_p_aid, sort_p_off = _p(
                f"q4_gmoe_sort_{m}_{2 * I}_{H}_{E}_{top_k}_{tile_m}_{max_tiles}_{gu_s2_per_half}",
                grain.pack_moe_grouped_nax_params(
                    m=m, n=2 * I, k=H, num_experts=E, top_k=top_k, tile_m=tile_m, max_tiles=max_tiles,
                    a_stride=H, b_stride=s_elems_h, b_scale_stride=s_elems_h // 16, c_stride=I,
                    a_indexed_by_token=1, s2_per_half=gu_s2_per_half, act_mode=1, bits=4,
                ),
            )
            w13_p_aid, w13_p_off = _p(
                f"q4_gmoe_w13_{m}_{2 * I}_{H}_{E}_{top_k}_{tile_m}_{max_tiles}_{gu_s2_per_half}",
                grain.pack_moe_grouped_nax_params(
                    m=m, n=2 * I, k=H, num_experts=E, top_k=top_k, tile_m=tile_m, max_tiles=max_tiles,
                    a_stride=H, b_stride=s_elems_h, b_scale_stride=s_elems_h // 16, c_stride=I,
                    a_indexed_by_token=3, s2_per_half=gu_s2_per_half, act_mode=1, bits=4,
                ),
            )
            w2_p_aid, w2_p_off = _p(
                f"q4_gmoe_w2_{m}_{H}_{I}_{E}_{top_k}_{tile_m}_{max_tiles}",
                grain.pack_moe_grouped_nax_params(
                    m=m, n=H, k=I, num_experts=E, top_k=top_k, tile_m=tile_m, max_tiles=max_tiles,
                    a_stride=I, b_stride=s_elems_i, b_scale_stride=s_elems_i // 16, c_stride=H,
                    a_indexed_by_token=2, s2_per_half=0, act_mode=0, bits=4,
                ),
            )
            red_p_aid, red_p_off = _p(
                f"q4_gmoe_red_{m}_{H}_{I}_{E}_{top_k}_{tile_m}_{max_tiles}",
                grain.pack_moe_grouped_nax_params(
                    m=m, n=H, k=I, num_experts=E, top_k=top_k, tile_m=tile_m, max_tiles=max_tiles,
                    a_stride=H, b_stride=s_elems_i, b_scale_stride=s_elems_i // 16, c_stride=H,
                    a_indexed_by_token=0, s2_per_half=0, act_mode=0, bits=4,
                ),
            )
            if "qwen4_mask_padded_router_topk" in pso_map:
                ops.append(
                    _dispatch_op(
                        pso_map["qwen4_mask_padded_router_topk"],
                        ((total_slots + 255) // 256, 1, 1),
                        (256, 1, 1),
                        [
                            (0, alloc_ids["abi.input_positions"], 0),
                            (1, scratch_aid, scratch_layout["moe_expert_ids"]),
                            (2, scratch_aid, scratch_layout["moe_expert_weights"]),
                            (3, sort_p_aid, sort_p_off),
                        ],
                        barrier_before=2,
                    )
                )
            ops.append(
                _dispatch_op(
                    pso_map["moe_sort_tokens_by_expert"],
                    (1, 1, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["moe_expert_ids"]),
                        (1, scratch_aid, scratch_layout["moe_expert_counts"]),
                        (2, scratch_aid, scratch_layout["moe_expert_offsets"]),
                        (3, scratch_aid, scratch_layout["moe_sorted_slots"]),
                        (4, scratch_aid, scratch_layout["moe_tile_expert_id"]),
                        (5, scratch_aid, scratch_layout["moe_tile_m_start"]),
                        (6, scratch_aid, scratch_layout["moe_tile_m_count"]),
                        (7, scratch_aid, scratch_layout["moe_num_active_tiles"]),
                        (8, sort_p_aid, sort_p_off),
                    ],
                    barrier_before=2,
                )
            )
            ops.append(
                _dispatch_op(
                    pso_map["moe_gather_sorted_a_bf16"],
                    ((H + 1023) // 1024, total_slots, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["normed"]),
                        (1, scratch_aid, scratch_layout["moe_sorted_slots"]),
                        (2, scratch_aid, scratch_layout["moe_expert_offsets"]),
                        (3, scratch_aid, scratch_layout["moe_a_sorted"]),
                        (4, sort_p_aid, sort_p_off),
                    ],
                    barrier_before=2,
                )
            )
            ops.append(
                _dispatch_op(
                    pso_map[w13_fn],
                    ((2 * I + 63) // 64, max_tiles, 1),
                    (128, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["moe_a_sorted"]),
                        (1, alloc_ids[f"{gu_prefix}.w"], 0),
                        (2, alloc_ids[f"{gu_prefix}.s"], 0),
                        (3, gu_s2_aid, gu_s2_off),
                        (4, scratch_aid, scratch_layout["moe_sorted_slots"]),
                        (5, scratch_aid, scratch_layout["moe_expert_offsets"]),
                        (6, scratch_aid, scratch_layout["moe_tile_expert_id"]),
                        (7, scratch_aid, scratch_layout["moe_tile_m_start"]),
                        (8, scratch_aid, scratch_layout["moe_tile_m_count"]),
                        (9, scratch_aid, scratch_layout["moe_num_active_tiles"]),
                        (10, scratch_aid, scratch_layout["moe_act_bf16"]),
                        (11, w13_p_aid, w13_p_off),
                    ],
                    barrier_before=2,
                )
            )
            ops.append(
                _dispatch_op(
                    pso_map[w2_fn],
                    ((H + 63) // 64, max_tiles, 1),
                    (128, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["moe_act_bf16"]),
                        (1, alloc_ids[f"{dn_prefix}.w"], 0),
                        (2, alloc_ids[f"{dn_prefix}.s"], 0),
                        (3, dn_s2_aid, dn_s2_off),
                        (4, scratch_aid, scratch_layout["moe_sorted_slots"]),
                        (5, scratch_aid, scratch_layout["moe_expert_offsets"]),
                        (6, scratch_aid, scratch_layout["moe_tile_expert_id"]),
                        (7, scratch_aid, scratch_layout["moe_tile_m_start"]),
                        (8, scratch_aid, scratch_layout["moe_tile_m_count"]),
                        (9, scratch_aid, scratch_layout["moe_num_active_tiles"]),
                        (10, scratch_aid, scratch_layout["moe_w2_bf16"]),
                        (11, w2_p_aid, w2_p_off),
                    ],
                    barrier_before=2,
                )
            )
            ops.append(
                _dispatch_op(
                    pso_map["moe_weighted_scatter_reduce_bf16"],
                    ((H + 255) // 256, m, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["moe_w2_bf16"]),
                        (1, scratch_aid, scratch_layout["moe_expert_ids"]),
                        (2, scratch_aid, scratch_layout["moe_expert_weights"]),
                        (3, scratch_aid, scratch_layout["moe_out_bf16"]),
                        (4, red_p_aid, red_p_off),
                    ],
                    barrier_before=2,
                )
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
        elif (
            arm_name == "nvfp4"
            and (H % 16 == 0)
            and (I % 16 == 0)
            and "qwen4_moe_nvfp4_w13_swiglu_bf16" in pso_map
            and "qwen4_moe_nvfp4_w2_reduce_bf16" in pso_map
        ):
            use_groups = (2 <= m <= 8) and (m * top_k <= 64)
            grp_flag = 1 if use_groups else 0
            gu_prefix = f"{lp}.moe.gate_up"
            dn_prefix = f"{lp}.moe.down"
            s_elems_h = align_up(H, 256)
            s_elems_i = align_up(I, 256)
            gu_s2_key = f"{gu_prefix}.s2"
            dn_s2_key = f"{dn_prefix}.s2"
            gu_has_s2 = 1 if gu_s2_key in alloc_ids else 0
            dn_has_s2 = 1 if dn_s2_key in alloc_ids else 0
            gu_s2_aid = alloc_ids[gu_s2_key] if gu_has_s2 else zero_f32_aid
            dn_s2_aid = alloc_ids[dn_s2_key] if dn_has_s2 else zero_f32_aid
            gu_gsc = float(nvfp4_global_scales.get(gu_prefix, 1.0))
            dn_gsc = float(nvfp4_global_scales.get(dn_prefix, 1.0))

            w13_p_aid, w13_p_off = _p(
                f"q4_nv_w13_{gu_prefix}_{m}_{I}_{H}_{E}_{top_k}_{gu_has_s2}_{grp_flag}",
                _pack_qwen4_moe_fused_params(
                    m=m, n=I, k=H, a_stride=H, b_stride=s_elems_h, b_scale_stride=s_elems_h // 16,
                    c_stride=I, num_experts=E, top_k=top_k, global_scale=gu_gsc,
                    has_s2_table=gu_has_s2, flags=grp_flag,
                ),
            )
            w2_p_aid, w2_p_off = _p(
                f"q4_nv_w2_{dn_prefix}_{m}_{H}_{I}_{E}_{top_k}_{dn_has_s2}_{grp_flag | 2}",
                _pack_qwen4_moe_fused_params(
                    m=m, n=H, k=I, a_stride=I, b_stride=s_elems_i, b_scale_stride=s_elems_i // 16,
                    c_stride=H, num_experts=E, top_k=top_k, global_scale=dn_gsc,
                    has_s2_table=dn_has_s2, flags=grp_flag | 2,
                ),
            )
            use_moe_mma = (
                use_groups
                and "qwen4_moe_nvfp4_w13_swiglu_mma_bf16" in pso_map
                and "qwen4_moe_nvfp4_w2_reduce_mma_bf16" in pso_map
            )
            if use_groups:
                ops.append(
                    _dispatch_op(
                        pso_map["qwen4_moe_group_smallm"],
                        (1, 1, 1),
                        (64, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["moe_expert_ids"]),
                            (1, scratch_aid, scratch_layout["moe_group_meta"]),
                            (2, w13_p_aid, w13_p_off),
                        ],
                        barrier_before=2,
                    )
                )
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_moe_nvfp4_w13_swiglu_mma_bf16" if use_moe_mma else "qwen4_moe_nvfp4_w13_swiglu_bf16"],
                    ((I + 3) // 4, m * top_k, 1),
                    (128, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["normed"]),
                        (1, alloc_ids[f"{gu_prefix}.w"], 0),
                        (2, alloc_ids[f"{gu_prefix}.s"], 0),
                        (3, gu_s2_aid, 0),
                        (4, scratch_aid, scratch_layout["moe_expert_ids"]),
                        (5, scratch_aid, scratch_layout["moe_group_meta"]),
                        (6, scratch_aid, scratch_layout["moe_act_bf16"]),
                        (7, w13_p_aid, w13_p_off),
                    ],
                    barrier_before=2,
                )
            )
            use_moe_emajor = (
                use_moe_mma
                and "qwen4_moe_nvfp4_w2_emajor_mma_bf16" in pso_map
                and "qwen4_moe_nvfp4_w2_slot_reduce_bf16" in pso_map
            )
            if use_moe_emajor:
                ops.append(
                    _dispatch_op(
                        pso_map["qwen4_moe_nvfp4_w2_emajor_mma_bf16"],
                        ((H + 15) // 16, m * top_k, 1),
                        (128, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["moe_act_bf16"]),
                            (1, alloc_ids[f"{dn_prefix}.w"], 0),
                            (2, alloc_ids[f"{dn_prefix}.s"], 0),
                            (3, dn_s2_aid, 0),
                            (4, scratch_aid, scratch_layout["moe_group_meta"]),
                            (5, scratch_aid, scratch_layout["moe_fc2_f32"]),
                            (6, w2_p_aid, w2_p_off),
                        ],
                        barrier_before=2,
                    )
                )
                ops.append(
                    _dispatch_op(
                        pso_map["qwen4_moe_nvfp4_w2_slot_reduce_bf16"],
                        ((H + 255) // 256, m, 1),
                        (256, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["moe_fc2_f32"]),
                            (1, scratch_aid, scratch_layout["moe_expert_ids"]),
                            (2, scratch_aid, scratch_layout["moe_expert_weights"]),
                            (3, scratch_aid, scratch_layout["sh_out_bf16"]),
                            (4, scratch_aid, scratch_layout["sh_gate_scalar"]),
                            (5, scratch_aid, scratch_layout["moe_out_bf16"]),
                            (6, w2_p_aid, w2_p_off),
                        ],
                        barrier_before=2,
                    )
                )
            else:
                ops.append(
                    _dispatch_op(
                        pso_map["qwen4_moe_nvfp4_w2_reduce_mma_bf16" if use_moe_mma else "qwen4_moe_nvfp4_w2_reduce_bf16"],
                        ((H + 7) // 8 if use_moe_mma else (H + 1) // 2, 1 if use_groups else m, 1),
                        (128 if use_moe_mma else 64, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["moe_act_bf16"]),
                            (1, alloc_ids[f"{dn_prefix}.w"], 0),
                            (2, alloc_ids[f"{dn_prefix}.s"], 0),
                            (3, dn_s2_aid, 0),
                            (4, scratch_aid, scratch_layout["moe_expert_ids"]),
                            (5, scratch_aid, scratch_layout["moe_expert_weights"]),
                            (6, scratch_aid, scratch_layout["moe_group_meta"]),
                            (7, scratch_aid, scratch_layout["sh_out_bf16"]),
                            (8, scratch_aid, scratch_layout["sh_gate_scalar"]),
                            (9, scratch_aid, scratch_layout["moe_out_bf16"]),
                            (10, w2_p_aid, w2_p_off),
                        ],
                        barrier_before=2,
                    )
                )
        else:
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
        if use_real_arch:
            if (l + 1 == cfg.ple_layer_index and ple_active) or ("qwen4_hc_combine_rmsnorm_bf16" not in pso_map):
                _emit_real_hc_combine(scratch_layout["moe_out_bf16"], barrier=2)
                hc_pre_normed = False
                hc_next_barrier = 2
            else:
                next_hc = f"L{l + 1}.hc_attn" if (l + 1 < cfg.num_hidden_layers) else "final_hc"
                _emit_real_hc_combine_rmsnorm(scratch_layout["moe_out_bf16"], next_hc, barrier=2)
                hc_pre_normed = True
                hc_next_barrier = 2
        else:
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

        # 2.8 Optional target hidden state capture for DFlash2 / MTP speculative decode
        if spec_capture_mode != "none" and spec_capture_layer_ids:
            num_cap = len(spec_capture_layer_ids)
            for cap_idx, target_l in enumerate(spec_capture_layer_ids):
                if target_l != l:
                    continue
                if use_real_arch and spec_capture_mixed_input and (target_l + 1 < cfg.num_hidden_layers):
                    continue
                if spec_capture_mode == "cand_all":
                    cap_m = 3 if spec_capture_full_streams else 1
                    cp_aid, cp_off = _p(
                        f"q4_cap_cand_{m}_{S}_{H}_{num_cap}_{cap_idx}_{num_state_rows}_{cap_m}",
                        _pack_qwen4_capture_hidden_params(
                            m=m, s=S, h=H, num_cap_layers=num_cap, cap_idx=cap_idx,
                            num_state_rows=num_state_rows, mode=cap_m,
                        ),
                    )
                    ops.append(
                        _dispatch_op(
                            pso_map["qwen4_capture_streams_hidden_bf16"],
                            ((H + 255) // 256, m, 1),
                            (256, 1, 1),
                            [
                                (0, scratch_aid, scratch_layout["streams"]),
                                (1, alloc_ids["abi.state_slot_ids"], 0),
                                (2, zero_f32_aid, 0),
                                (3, scratch_aid, scratch_layout["spec_cand_hidden"]),
                                (4, cp_aid, cp_off),
                            ],
                            barrier_before=2,
                        )
                    )
                else:
                    save_row_aid = (
                        alloc_ids["abi.save_token_rows"]
                        if spec_capture_mode == "pool_last"
                        else zero_f32_aid
                    )
                    cap_m = 2 if spec_capture_full_streams else 0
                    cp_aid, cp_off = _p(
                        f"q4_cap_pool_{m}_{S}_{H}_{num_cap}_{cap_idx}_{num_state_rows}_{cap_m}",
                        _pack_qwen4_capture_hidden_params(
                            m=m, s=S, h=H, num_cap_layers=num_cap, cap_idx=cap_idx,
                            num_state_rows=num_state_rows, mode=cap_m,
                        ),
                    )
                    ops.append(
                        _dispatch_op(
                            pso_map["qwen4_capture_streams_hidden_bf16"],
                            ((H + 255) // 256, 1, 1),
                            (256, 1, 1),
                            [
                                (0, scratch_aid, scratch_layout["streams"]),
                                (1, alloc_ids["abi.state_slot_ids"], 0),
                                (2, save_row_aid, 0),
                                (3, alloc_ids["state.spec_target_hidden"], 0),
                                (4, cp_aid, cp_off),
                            ],
                            barrier_before=2,
                        )
                    )
                if hc_pre_normed:
                    hc_next_barrier = 0

    # 3. Final collapse (exact real hyper_connection_mixer OR legacy mean + final_norm) -> lm_head
    if use_real_arch:
        _emit_real_hc_mix(
            "final_hc",
            scratch_layout["normed"],
            has_inject=False,
            barrier=hc_next_barrier,
            skip_rmsnorm=hc_pre_normed,
        )
    else:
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
    if save_prefill_last_normed:
        pn_aid, pn_off = _p(
            f"q4_save_pln_{m}_{H}_{num_state_rows}",
            _pack_qwen4_capture_hidden_params(
                m=m, s=S, h=H, num_cap_layers=1, cap_idx=0, num_state_rows=num_state_rows, mode=0
            ),
        )
        ops.append(
            _dispatch_op(
                pso_map["qwen4_save_prefill_last_normed_bf16"],
                ((H + 255) // 256, 1, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["normed"]),
                    (1, alloc_ids["abi.request_slots"], 0),
                    (2, alloc_ids["abi.save_token_rows"], 0),
                    (3, alloc_ids["state.prefill_last_normed"], 0),
                    (4, pn_aid, pn_off),
                ],
                barrier_before=2,
            )
        )
    if override_first_token_normed:
        ov_aid, ov_off = _p(
            f"q4_ov_ftn_{m}_{H}_{num_state_rows}",
            _pack_qwen4_capture_hidden_params(
                m=m, s=S, h=H, num_cap_layers=1, cap_idx=0, num_state_rows=num_state_rows, mode=0
            ),
        )
        ops.append(
            _dispatch_op(
                pso_map["qwen4_override_first_token_normed_bf16"],
                ((H + 255) // 256, 1, 1),
                (256, 1, 1),
                [
                    (0, alloc_ids["abi.request_slots"], 0),
                    (1, alloc_ids["abi.need_first_token"], 0),
                    (2, alloc_ids["state.prefill_last_normed"], 0),
                    (3, scratch_aid, scratch_layout["normed"]),
                    (4, ov_aid, ov_off),
                ],
                barrier_before=2,
            )
        )
    if include_lm_head:
        lm_w_key = "embed_tokens.w" if cfg.tie_word_embeddings else "lm_head.w"
        if terminal_gather_last_row:
            gl_aid, gl_off = _p(
                f"q4_gather_last_{m}_{H}",
                grain.pack_gather_rows_params(1, m, 1, H, H, H),
            )
            ops.append(
                _dispatch_op(
                    pso_map["gather_rows_bf16"],
                    ((H + 255) // 256, 1, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["normed"]),
                        (1, alloc_ids["abi.save_token_rows"], 0),
                        (2, scratch_aid, scratch_layout["last_row_normed"]),
                        (3, gl_aid, gl_off),
                    ],
                    barrier_before=2,
                )
            )
            lm_s_key = f"{lm_w_key[:-2]}.s" if lm_w_key.endswith(".w") else ""
            if lm_s_key and lm_s_key in alloc_ids:
                s_stride = (H + 31) // 32
                lm_p_aid, lm_p_off = _p(
                    f"q4gemv_mx8_1_{V}_{H}_{s_stride}",
                    _pack_qwen4_gemm_params(1, V, H, H, H, V, b_scale_stride=s_stride),
                )
                ops.append(
                    _dispatch_op(
                        pso_map["qwen4_gemv_mxfp8_w8a16_f32"],
                        ((V + 3) // 4, 1, 1),
                        (128, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["last_row_normed"]),
                            (1, alloc_ids[lm_w_key], 0),
                            (2, alloc_ids[lm_s_key], 0),
                            (3, alloc_ids["abi.logits_out"], 0),
                            (4, lm_p_aid, lm_p_off),
                        ],
                        barrier_before=2,
                    )
                )
            else:
                lm_p_aid, lm_p_off = _p(
                    f"q4gemv_1_{V}_{H}",
                    _pack_qwen4_gemm_params(1, V, H, H, H, V),
                )
                ops.append(
                    _dispatch_op(
                        pso_map["qwen4_gemv_bf16_f32"],
                        ((V + 3) // 4, 1, 1),
                        (128, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["last_row_normed"]),
                            (1, alloc_ids[lm_w_key], 0),
                            (2, alloc_ids["abi.logits_out"], 0),
                            (3, lm_p_aid, lm_p_off),
                        ],
                        barrier_before=2,
                    )
                )
        else:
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
    speculative_method: str = "none"
    ple_storage: str = "uma"
    extra_metadata: dict[str, Any] = field(default_factory=dict)


def _load_qwen4_hf_frontend_assets(checkpoint_dir: Path, vocab_size: int) -> tuple[bytes, bytes]:
    """Load HF ``tokenizer.json`` and ``chat_template.jinja`` from root or ``tokenizer-compat/``."""
    compat_dir = checkpoint_dir / "tokenizer-compat"
    if (compat_dir / "tokenizer.json").is_file():
        return load_hf_frontend_assets(compat_dir, vocab_size)
    return load_hf_frontend_assets(checkpoint_dir, vocab_size)


def _pad_nvfp4_rows_u8(
    packed: np.ndarray,
    scales: np.ndarray,
    k_in: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pad NVFP4 ``[..., N, K//2]`` U8 & ``[..., N, K//16]`` E4M3 to ``align_up(K, 256)``."""
    s_elems = align_up(k_in, 256)
    p_cols = s_elems // 2
    s_cols = s_elems // 16
    p_u8 = np.ascontiguousarray(packed.view(np.uint8))
    s_u8 = np.ascontiguousarray(scales.view(np.uint8))
    if p_u8.shape[-1] < p_cols:
        pad_p = np.zeros((*p_u8.shape[:-1], p_cols), dtype=np.uint8)
        pad_p[..., : p_u8.shape[-1]] = p_u8
        p_u8 = pad_p
    if s_u8.shape[-1] < s_cols:
        pad_s = np.zeros((*s_u8.shape[:-1], s_cols), dtype=np.uint8)
        pad_s[..., : s_u8.shape[-1]] = s_u8
        s_u8 = pad_s
    return np.ascontiguousarray(p_u8, dtype=np.uint8), np.ascontiguousarray(s_u8, dtype=np.uint8)


@dataclass(frozen=True, slots=True)
class _DFlash2DraftMeta:
    num_layers: int
    hidden_size: int
    intermediate_size: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    block_size: int
    mask_token_id: int
    target_layer_ids: tuple[int, ...]
    rope_theta: float
    rms_norm_eps: float
    has_grouped_conv: bool = False
    conv_group_size: int = 16
    conv_taps: int = 2
    sliding_window: int = 2048
    has_candidate_selector: bool = False
    selector_rank: int = 256
    selector_top_k: int = 16

    @property
    def q_dim(self) -> int:
        return self.num_q_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.num_kv_heads * self.head_dim

    @property
    def max_draft_k(self) -> int:
        return self.block_size - 1


@dataclass(frozen=True, slots=True)
class _MtpDraftMeta:
    hidden_size: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    shared_intermediate_size: int
    num_local_experts: int
    num_experts_per_tok: int
    max_draft_k: int
    rope_theta: float
    rms_norm_eps: float
    hc_lowrank: int = 0
    num_hc_streams: int = 4
    rotary_dim: int = 0

    @property
    def q_dim(self) -> int:
        return self.num_q_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.num_kv_heads * self.head_dim

    @property
    def verify_m(self) -> int:
        return self.max_draft_k + 1

    @property
    def effective_rotary_dim(self) -> int:
        return self.rotary_dim if self.rotary_dim > 0 else self.head_dim


def _pack_synthetic_dflash2_weights(
    *,
    cfg: Qwen4MoeConfig,
    model_weights: Qwen4MoeModelWeights,
    add_persistent_fn: Any,
    seed: int,
) -> tuple[_DFlash2DraftMeta, int]:
    """Synthesize seeded 5-layer DFlash2 draft weights matching the exact real GPU pipeline."""
    H = cfg.hidden_size
    head_dim = 128 if H >= 256 else H // max(1, cfg.num_key_value_heads)
    num_kv_heads = max(1, H // head_dim)
    num_q_heads = max(num_kv_heads, cfg.num_attention_heads)
    if num_q_heads % num_kv_heads != 0:
        num_q_heads = num_kv_heads * ((num_q_heads + num_kv_heads - 1) // num_kv_heads)
    meta = _DFlash2DraftMeta(
        num_layers=5,
        hidden_size=H,
        intermediate_size=cfg.shared_expert_intermediate_size,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        block_size=RUNG2_VERIFY_WIDTH,
        mask_token_id=min(248_077, cfg.vocab_size - 1),
        target_layer_ids=tuple(min(lid, cfg.num_hidden_layers - 1) for lid in (19, 23, 27, 31, 35)),
        rope_theta=cfg.rope_theta,
        rms_norm_eps=cfg.rms_norm_eps,
        sliding_window=min(256, cfg.context_limit),
    )
    rng = np.random.default_rng(seed + 4242)
    total_bytes = 0

    def _put_bf16_np(name: str, arr: np.ndarray) -> None:
        nonlocal total_bytes
        raw = f32_to_bf16_u16(arr).tobytes()
        add_persistent_fn(name, raw)
        total_bytes += len(raw)

    def _put_f32_np(name: str, arr: np.ndarray) -> None:
        nonlocal total_bytes
        raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        add_persistent_fn(name, raw)
        total_bytes += len(raw)

    n_cap = len(meta.target_layer_ids)
    _put_f32_np("draft.dflash2.context_fuse_norm", np.ones((n_cap * H,), dtype=np.float32))
    _put_bf16_np("draft.dflash2.fc.w", rng.normal(0.0, 1e-4, size=(H, n_cap * H)).astype(np.float32))
    _put_f32_np("draft.dflash2.hidden_norm", np.full((H,), 0.01, dtype=np.float32))

    # Fit a well-conditioned BF16-safe linear map `W_ep: RMSNorm(embed) -> (embed + ple_scale * ple) / rms(embed)`
    # so synthetic DFlash2 predicts target tokens accurately through the exact same 5-layer GPU path.
    emb_np = model_weights.embed_tokens.detach().cpu().to(torch.float64).numpy()
    ple_np = model_weights.ple_table.detach().cpu().to(torch.float64).numpy()
    ple_sc = float(model_weights.ple_scale)
    n_fit = min(emb_np.shape[0], ple_np.shape[0])
    x_fit = emb_np[:n_fit]
    x_rms = np.sqrt(np.mean(x_fit * x_fit, axis=-1, keepdims=True) + float(cfg.rms_norm_eps))
    x_norm = x_fit / x_rms
    y_fit = emb_np[:n_fit] + ple_sc * ple_np[:n_fit]
    # Orthogonal mask-null projection P_perp = I - u u^T applied before W_ep
    mask_emb = emb_np[meta.mask_token_id]
    mask_normed = mask_emb / math.sqrt(float(np.mean(mask_emb * mask_emb)) + float(cfg.rms_norm_eps))
    m_norm = float(np.linalg.norm(mask_normed))
    u_mask = mask_normed / m_norm if m_norm > 1e-12 else np.zeros((H,), dtype=np.float64)
    p_perp = np.eye(H, dtype=np.float64) - np.outer(u_mask, u_mask)
    x_proj = x_norm @ p_perp
    w_ep = np.linalg.solve(
        x_proj.T @ x_proj + 1e-2 * np.eye(H, dtype=np.float64),
        x_proj.T @ y_fit,
    ).T
    v_map = w_ep @ p_perp
    gqa = meta.num_q_heads // meta.num_kv_heads

    for dl in range(meta.num_layers):
        dp = f"draft.dflash2.L{dl}"
        _put_f32_np(f"{dp}.input_layernorm", np.ones((H,), dtype=np.float32))
        _put_f32_np(f"{dp}.post_attention_layernorm", np.ones((H,), dtype=np.float32))
        if dl == 0:
            _put_f32_np(f"{dp}.q_norm", np.full((meta.head_dim,), 1e-4, dtype=np.float32))
            _put_f32_np(f"{dp}.k_norm", np.full((meta.head_dim,), 1e-4, dtype=np.float32))
        else:
            _put_f32_np(f"{dp}.q_norm", np.ones((meta.head_dim,), dtype=np.float32))
            _put_f32_np(f"{dp}.k_norm", np.ones((meta.head_dim,), dtype=np.float32))

        if dl == 0:
            q_w = rng.normal(0.0, 1e-3, size=(meta.q_dim, H)).astype(np.float32)
            k_w = rng.normal(0.0, 1e-3, size=(meta.kv_dim, H)).astype(np.float32)
            v_w = np.zeros((meta.kv_dim, H), dtype=np.float64)
            copy_d = min(meta.kv_dim, H)
            v_w[:copy_d, :H] = 200.0 * v_map[:copy_d, :H]
            o_w = np.zeros((H, meta.q_dim), dtype=np.float64)
            for hkv in range(meta.num_kv_heads):
                r0 = hkv * meta.head_dim
                r1 = min(r0 + meta.head_dim, H)
                span = r1 - r0
                if span <= 0:
                    continue
                for g in range(gqa):
                    c0 = (hkv * gqa + g) * meta.head_dim
                    o_w[r0:r1, c0 : c0 + span] = np.eye(span, dtype=np.float64) / float(gqa)
            _put_bf16_np(f"{dp}.q_proj.w", q_w)
            _put_bf16_np(f"{dp}.k_proj.w", k_w)
            _put_bf16_np(f"{dp}.v_proj.w", v_w.astype(np.float32))
            _put_bf16_np(f"{dp}.o_proj.w", o_w.astype(np.float32))
        else:
            _put_bf16_np(f"{dp}.q_proj.w", rng.normal(0.0, 1e-4, size=(meta.q_dim, H)).astype(np.float32))
            _put_bf16_np(f"{dp}.k_proj.w", rng.normal(0.0, 1e-4, size=(meta.kv_dim, H)).astype(np.float32))
            _put_bf16_np(f"{dp}.v_proj.w", rng.normal(0.0, 1e-4, size=(meta.kv_dim, H)).astype(np.float32))
            _put_bf16_np(f"{dp}.o_proj.w", rng.normal(0.0, 1e-4, size=(H, meta.q_dim)).astype(np.float32))

        _put_bf16_np(f"{dp}.gate_proj.w", rng.normal(0.0, 1e-4, size=(meta.intermediate_size, H)).astype(np.float32))
        _put_bf16_np(f"{dp}.up_proj.w", rng.normal(0.0, 1e-4, size=(meta.intermediate_size, H)).astype(np.float32))
        _put_bf16_np(f"{dp}.down_proj.w", rng.normal(0.0, 1e-4, size=(H, meta.intermediate_size)).astype(np.float32))

    _put_f32_np(
        "draft.dflash2.final_norm",
        model_weights.final_norm.detach().cpu().numpy().astype(np.float32),
    )
    return meta, total_bytes


def _pack_synthetic_mtp_weights(
    *,
    cfg: Qwen4MoeConfig,
    arm_name: str,
    model_weights: Qwen4MoeModelWeights,
    add_persistent_fn: Any,
    nvfp4_global_scales: dict[str, float],
    seed: int,
) -> tuple[_MtpDraftMeta, int]:
    """Synthesize seeded MTP weights matching the exact real ``mtp.*`` GPU pipeline."""
    H = cfg.hidden_size
    I = cfg.intermediate_size
    I_sh = cfg.shared_expert_intermediate_size
    E = cfg.num_local_experts
    meta = _MtpDraftMeta(
        hidden_size=H,
        num_q_heads=cfg.num_attention_heads,
        num_kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        intermediate_size=I,
        shared_intermediate_size=I_sh,
        num_local_experts=E,
        num_experts_per_tok=cfg.num_experts_per_tok,
        max_draft_k=RUNG2_MTP_DRAFT_TOKENS,
        rope_theta=cfg.rope_theta,
        rms_norm_eps=cfg.rms_norm_eps,
    )
    rng = np.random.default_rng(seed + 5353)
    total_bytes = 0

    def _put_bf16_np(name: str, arr: np.ndarray) -> None:
        nonlocal total_bytes
        raw = f32_to_bf16_u16(arr).tobytes()
        add_persistent_fn(name, raw)
        total_bytes += len(raw)

    def _put_f32_np(name: str, arr: np.ndarray) -> None:
        nonlocal total_bytes
        raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        add_persistent_fn(name, raw)
        total_bytes += len(raw)

    _put_f32_np("draft.mtp.pre_fc_norm_embedding", np.ones((H,), dtype=np.float32))
    _put_f32_np("draft.mtp.pre_fc_norm_hidden", np.ones((H,), dtype=np.float32))
    emb_np = model_weights.embed_tokens.detach().cpu().to(torch.float64).numpy()
    ple_np = model_weights.ple_table.detach().cpu().to(torch.float64).numpy()
    n_fit = min(emb_np.shape[0], ple_np.shape[0])
    x_fit = emb_np[:n_fit]
    x_rms = np.sqrt(np.mean(x_fit * x_fit, axis=-1, keepdims=True) + float(cfg.rms_norm_eps))
    x_norm = x_fit / x_rms
    delta_y = (float(model_weights.ple_scale) * ple_np[:n_fit]) / x_rms
    delta_w = np.linalg.solve(
        x_norm.T @ x_norm + 0.05 * np.eye(H, dtype=np.float64),
        x_norm.T @ delta_y,
    ).T
    fc_emb_w = np.eye(H, dtype=np.float64) + delta_w
    _put_bf16_np("draft.mtp.fc_embedding.w", fc_emb_w.astype(np.float32))
    _put_bf16_np("draft.mtp.fc_hidden.w", rng.normal(0.0, 1e-4, size=(H, H)).astype(np.float32))

    lp = "draft.mtp.L0"
    _put_f32_np(f"{lp}.input_layernorm", np.ones((H,), dtype=np.float32))
    _put_f32_np(f"{lp}.post_attention_layernorm", np.ones((H,), dtype=np.float32))
    _put_f32_np(f"{lp}.q_norm", np.ones((meta.head_dim,), dtype=np.float32))
    _put_f32_np(f"{lp}.k_norm", np.ones((meta.head_dim,), dtype=np.float32))
    _put_bf16_np(f"{lp}.q_proj.w", rng.normal(0.0, 1e-4, size=(meta.q_dim, H)).astype(np.float32))
    _put_bf16_np(f"{lp}.q_gate_proj.w", rng.normal(0.0, 1e-4, size=(meta.q_dim, H)).astype(np.float32))
    _put_bf16_np(f"{lp}.k_proj.w", rng.normal(0.0, 1e-4, size=(meta.kv_dim, H)).astype(np.float32))
    _put_bf16_np(f"{lp}.v_proj.w", rng.normal(0.0, 1e-4, size=(meta.kv_dim, H)).astype(np.float32))
    _put_bf16_np(f"{lp}.o_proj.w", rng.normal(0.0, 1e-4, size=(H, meta.q_dim)).astype(np.float32))

    _put_bf16_np(f"{lp}.router.w", rng.normal(0.0, 1e-4, size=(E, H)).astype(np.float32))
    _put_bf16_np(f"{lp}.shared.gate.w", rng.normal(0.0, 1e-4, size=(I_sh, H)).astype(np.float32))
    _put_bf16_np(f"{lp}.shared.up.w", rng.normal(0.0, 1e-4, size=(I_sh, H)).astype(np.float32))
    _put_bf16_np(f"{lp}.shared.down.w", rng.normal(0.0, 1e-4, size=(H, I_sh)).astype(np.float32))
    _put_bf16_np(f"{lp}.shared.expert_gate.w", rng.normal(0.0, 1e-4, size=(1, H)).astype(np.float32))

    gu_t = torch.from_numpy(rng.normal(0.0, 1e-4, size=(E, 2 * I, H)).astype(np.float32))
    dn_t = torch.from_numpy(rng.normal(0.0, 1e-4, size=(E, H, I)).astype(np.float32))
    gu_blobs, gu_tot, _, gu_gsc = _pack_qwen4_expert_slab(gu_t, arm_name)
    for suf, bdata in gu_blobs.items():
        add_persistent_fn(f"{lp}.moe.gate_up.{suf}", bdata)
    nvfp4_global_scales[f"{lp}.moe.gate_up"] = gu_gsc
    dn_blobs, dn_tot, _, dn_gsc = _pack_qwen4_expert_slab(dn_t, arm_name)
    for suf, bdata in dn_blobs.items():
        add_persistent_fn(f"{lp}.moe.down.{suf}", bdata)
    nvfp4_global_scales[f"{lp}.moe.down"] = dn_gsc
    total_bytes += gu_tot + dn_tot

    _put_f32_np(
        "draft.mtp.final_norm",
        model_weights.final_norm.detach().cpu().numpy().astype(np.float32),
    )
    return meta, total_bytes


def _build_qwen4_dflash2_context_absorb_ops(
    *,
    df_meta: _DFlash2DraftMeta,
    m: int,
    alloc_ids: dict[str, int],
    param_arena: _ParamArena,
    pso_map: dict[str, int],
    scratch_layout: dict[str, int],
    num_state_rows: int,
    draft_window: int,
    slot_alloc_key: str,
    pos_alloc_key: str,
    has_count_buf: int,
    count_alloc_key: str = "zero_f32",
    barrier_first: int = 2,
) -> list[dict[str, Any]]:
    """Project captured 5-layer target hidden taps into persistent sliding-window DFlash2 KV ring."""
    ops: list[dict[str, Any]] = []
    H = df_meta.hidden_size
    Hkv_df = df_meta.num_kv_heads
    D_df = df_meta.head_dim
    KV_df = df_meta.kv_dim
    n_cap = len(df_meta.target_layer_ids)
    param_aid = alloc_ids["params.table"]
    scratch_aid = alloc_ids["scratch_arena"]

    def _p(key: str, raw: bytes) -> tuple[int, int]:
        return param_aid, param_arena.add(key, raw)

    def _ctx_linear(
        w_key: str,
        in_off: int,
        out_off: int,
        n_out: int,
        k_in: int,
        *,
        barrier: int = 2,
    ) -> None:
        if 2 <= m <= 8:
            gp_aid, gp_off = _p(
                f"dfctx_sm_{m}_{n_out}_{k_in}",
                _pack_qwen4_gemm_params(m, n_out, k_in, k_in, k_in, n_out),
            )
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_gemv_bf16_smallm_bf16"],
                    ((n_out + 3) // 4, 1, 1),
                    (128, 1, 1),
                    [
                        (0, scratch_aid, in_off),
                        (1, alloc_ids[w_key], 0),
                        (2, scratch_aid, out_off),
                        (3, gp_aid, gp_off),
                    ],
                    barrier_before=barrier,
                )
            )
        elif m >= 32 and k_in >= 32 and "gemm_bf16_out_64x64" in pso_map:
            tm = 128 if (m >= 128 and "gemm_bf16_out_128x64" in pso_map) else 64
            gp_aid, gp_off = _p(
                f"dfctx_nax_{m}_{n_out}_{k_in}",
                grain.pack_gemm_params(m, n_out, k_in, k_in, k_in, n_out, 0, 0),
            )
            ops.append(
                _dispatch_op(
                    pso_map[f"gemm_bf16_out_{tm}x64"],
                    ((n_out + 63) // 64, (m + tm - 1) // tm, 1),
                    (128, 1, 1),
                    [
                        (0, scratch_aid, in_off),
                        (1, alloc_ids[w_key], 0),
                        (2, scratch_aid, out_off),
                        (3, gp_aid, gp_off),
                    ],
                    barrier_before=barrier,
                )
            )
        elif m == 1 or n_out < 32 or k_in < 32:
            gp_aid, gp_off = _p(
                f"dfctx_gv_{m}_{n_out}_{k_in}",
                _pack_qwen4_gemm_params(m, n_out, k_in, k_in, k_in, n_out),
            )
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_gemv_bf16_bf16"],
                    ((n_out + 3) // 4, m, 1),
                    (128, 1, 1),
                    [
                        (0, scratch_aid, in_off),
                        (1, alloc_ids[w_key], 0),
                        (2, scratch_aid, out_off),
                        (3, gp_aid, gp_off),
                    ],
                    barrier_before=barrier,
                )
            )
        else:
            tile = 64 if (m >= 64 and n_out >= 64) else 32
            gp_aid, gp_off = _p(
                f"dfctx_mm_{m}_{n_out}_{k_in}",
                grain.pack_gemm_params(m, n_out, k_in, k_in, k_in, n_out, 0, 0),
            )
            ops.append(
                _dispatch_op(
                    pso_map[f"gemm_bf16_{tile}x{tile}"],
                    ((n_out + tile - 1) // tile, (m + tile - 1) // tile, 1),
                    (128, 1, 1),
                    [
                        (0, scratch_aid, in_off),
                        (1, alloc_ids[w_key], 0),
                        (2, scratch_aid, scratch_layout["lin_f32"]),
                        (3, gp_aid, gp_off),
                    ],
                    barrier_before=2,
                )
            )
            cp_aid, cp_off = _p(f"dfctx_cast_{m}_{n_out}", _pack_qwen4_swiglu_params(m, n_out))
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_cast_f32_to_bf16"],
                    ((n_out + 255) // 256, m, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["lin_f32"]),
                        (1, scratch_aid, out_off),
                        (2, cp_aid, cp_off),
                    ],
                    barrier_before=2,
                )
            )

    # 1. Project target taps [m, n_cap * H] -> fc.weight [H, n_cap * H] -> hidden_norm (plain w!)
    _ctx_linear(
        "draft.dflash2.fc.w",
        scratch_layout["spec_cand_hidden"],
        scratch_layout["spec_ctx_proj"],
        H,
        n_cap * H,
        barrier=barrier_first,
    )
    rms_m_aid, rms_m_off = _p(
        f"dfctx_rms_{m}_{H}_{df_meta.rms_norm_eps}",
        grain.pack_rmsnorm_params(m, H, H, H, df_meta.rms_norm_eps, H),
    )
    ops.append(
        _dispatch_op(
            pso_map["rmsnorm_bf16"],
            (m, 1, 1),
            (256, 1, 1),
            [
                (0, scratch_aid, scratch_layout["spec_ctx_proj"]),
                (1, alloc_ids["draft.dflash2.hidden_norm"], 0),
                (2, scratch_aid, scratch_layout["spec_ctx_h"]),
                (3, rms_m_aid, rms_m_off),
            ],
            barrier_before=2,
        )
    )

    # 2. For each draft layer dl=0..4: project K/V -> apply k_norm + NeoX RoPE -> write persistent ring!
    for dl in range(df_meta.num_layers):
        dp = f"draft.dflash2.L{dl}"
        _ctx_linear(f"{dp}.k_proj.w", scratch_layout["spec_ctx_h"], scratch_layout["spec_ctx_k"], KV_df, H, barrier=2)
        _ctx_linear(
            f"{dp}.v_proj.w",
            scratch_layout["spec_ctx_h"],
            scratch_layout["spec_ctx_v"],
            KV_df,
            H,
            barrier=0 if (m <= 8 or m >= 32) else 2,
        )
        rp_aid, rp_off = _p(
            f"dfctx_ring_{m}_{Hkv_df}_{D_df}_{draft_window}_{dl}_{num_state_rows}_{has_count_buf}_{df_meta.rope_theta}",
            _pack_qwen4_dflash_ctx_ring_params(
                m=m,
                num_kv_heads=Hkv_df,
                head_dim=D_df,
                window=draft_window,
                layer_idx=dl,
                num_state_rows=num_state_rows,
                has_count_buf=has_count_buf,
                rms_eps=df_meta.rms_norm_eps,
                rope_theta=df_meta.rope_theta,
            ),
        )
        ops.append(
            _dispatch_op(
                pso_map["qwen4_dflash2_write_ctx_kv_ring_bf16"],
                (Hkv_df, m, 1),
                (32, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["spec_ctx_k"]),
                    (1, scratch_aid, scratch_layout["spec_ctx_v"]),
                    (2, alloc_ids[f"{dp}.k_norm"], 0),
                    (3, alloc_ids[slot_alloc_key], 0),
                    (4, alloc_ids[pos_alloc_key], 0),
                    (5, alloc_ids[count_alloc_key], 0),
                    (6, alloc_ids["state.draft_kv_ring_k"], 0),
                    (7, alloc_ids["state.draft_kv_ring_v"], 0),
                    (8, rp_aid, rp_off),
                ],
                barrier_before=2,
            )
        )
    return ops


def _build_qwen4_dflash2_draft_ops(
    *,
    cfg: Qwen4MoeConfig,
    df_meta: _DFlash2DraftMeta,
    alloc_ids: dict[str, int],
    param_arena: _ParamArena,
    pso_map: dict[str, int],
    scratch_layout: dict[str, int],
    num_state_rows: int,
    draft_window: int,
) -> list[dict[str, Any]]:
    """Build Stage A real GPU 5-layer persistent-KV DFlash2 block-8 draft ops (`K = 7` draft tokens)."""
    ops: list[dict[str, Any]] = []
    H = df_meta.hidden_size
    B_df = df_meta.block_size  # 8
    K_df = df_meta.max_draft_k  # 7
    I_df = df_meta.intermediate_size
    Hq_df = df_meta.num_q_heads
    Hkv_df = df_meta.num_kv_heads
    D_df = df_meta.head_dim
    Q_df = df_meta.q_dim
    KV_df = df_meta.kv_dim
    V = cfg.vocab_size
    param_aid = alloc_ids["params.table"]
    scratch_aid = alloc_ids["scratch_arena"]

    def _p(key: str, raw: bytes) -> tuple[int, int]:
        return param_aid, param_arena.add(key, raw)

    def _gemv(
        w_key: str,
        in_aid: int,
        in_off: int,
        out_aid: int,
        out_off: int,
        m_rows: int,
        n_out: int,
        k_in: int,
        *,
        out_bf16: bool = True,
        barrier: int = 2,
    ) -> None:
        s_key = f"{w_key[:-2]}.s" if w_key.endswith(".w") else ""
        if s_key and s_key in alloc_ids:
            s_stride = (k_in + 31) // 32
            if m_rows >= 32 and (k_in % 32 == 0) and "gemm_mxfp8_w8a16_nax_64x64_bf16" in pso_map:
                tm = 128 if (m_rows >= 128 and "gemm_mxfp8_w8a16_nax_128x64_bf16" in pso_map) else 64
                gp_aid, gp_off = _p(
                    f"mtpctx_mx8nax_{m_rows}_{n_out}_{k_in}_{s_stride}",
                    grain.pack_gemm_params(m_rows, n_out, k_in, k_in, k_in, n_out, 0, s_stride),
                )
                ops.append(
                    _dispatch_op(
                        pso_map[f"gemm_mxfp8_w8a16_nax_{tm}x64_bf16"],
                        ((n_out + 63) // 64, (m_rows + tm - 1) // tm, 1),
                        (128, 1, 1),
                        [
                            (0, scratch_aid, in_off),
                            (1, alloc_ids[w_key], 0),
                            (2, alloc_ids[s_key], 0),
                            (3, scratch_aid, out_off),
                            (4, gp_aid, gp_off),
                        ],
                        barrier_before=barrier,
                    )
                )
                return
            if m_rows >= 2 and (k_in % 32 == 0) and "qwen4_gemm_mxfp8_w8a16_mma_bf16" in pso_map:
                fn = "qwen4_gemm_mxfp8_w8a16_mma_bf16" if out_bf16 else "qwen4_gemm_mxfp8_w8a16_mma_f32"
                if n_out <= 1024 and k_in >= 256:
                    n_mode, n_tile = 3, 8
                elif n_out <= 4096 and k_in >= 128:
                    n_mode, n_tile = 2, 16
                elif n_out <= 32768 or m_rows < 8:
                    n_mode, n_tile = 1, 32
                else:
                    n_mode, n_tile = 0, 64
                gp_aid, gp_off = _p(
                    f"df_gemm_mx8_{m_rows}_{n_out}_{k_in}_{s_stride}_{n_mode}",
                    _pack_qwen4_gemm_params(
                        m_rows, n_out, k_in, k_in, k_in, n_out, b_scale_stride=s_stride, n_tile_mode=n_mode
                    ),
                )
                ops.append(
                    _dispatch_op(
                        pso_map[fn],
                        ((n_out + n_tile - 1) // n_tile, (m_rows + 7) // 8, 1),
                        (128, 1, 1),
                        [
                            (0, in_aid, in_off),
                            (1, alloc_ids[w_key], 0),
                            (2, alloc_ids[s_key], 0),
                            (3, out_aid, out_off),
                            (4, gp_aid, gp_off),
                        ],
                        barrier_before=barrier,
                    )
                )
                return
            fn = "qwen4_gemv_mxfp8_w8a16_bf16" if out_bf16 else "qwen4_gemv_mxfp8_w8a16_f32"
            gp_aid, gp_off = _p(
                f"df_gemv_mx8_{m_rows}_{n_out}_{k_in}_{s_stride}",
                _pack_qwen4_gemm_params(m_rows, n_out, k_in, k_in, k_in, n_out, b_scale_stride=s_stride),
            )
            ops.append(
                _dispatch_op(
                    pso_map[fn],
                    ((n_out + 3) // 4, (m_rows + 7) // 8, 1),
                    (128, 1, 1),
                    [
                        (0, in_aid, in_off),
                        (1, alloc_ids[w_key], 0),
                        (2, alloc_ids[s_key], 0),
                        (3, out_aid, out_off),
                        (4, gp_aid, gp_off),
                    ],
                    barrier_before=barrier,
                )
            )
            return
        if 2 <= m_rows <= 8:
            fn = "qwen4_gemv_bf16_smallm_bf16" if out_bf16 else "qwen4_gemv_bf16_smallm_f32"
            gp_aid, gp_off = _p(
                f"df_gemv_sm_{m_rows}_{n_out}_{k_in}",
                _pack_qwen4_gemm_params(m_rows, n_out, k_in, k_in, k_in, n_out),
            )
            ops.append(
                _dispatch_op(
                    pso_map[fn],
                    ((n_out + 3) // 4, 1, 1),
                    (128, 1, 1),
                    [(0, in_aid, in_off), (1, alloc_ids[w_key], 0), (2, out_aid, out_off), (3, gp_aid, gp_off)],
                    barrier_before=barrier,
                )
            )
        else:
            fn = "qwen4_gemv_bf16_bf16" if out_bf16 else "qwen4_gemv_bf16_f32"
            gp_aid, gp_off = _p(
                f"df_gemv_{m_rows}_{n_out}_{k_in}",
                _pack_qwen4_gemm_params(m_rows, n_out, k_in, k_in, k_in, n_out),
            )
            ops.append(
                _dispatch_op(
                    pso_map[fn],
                    ((n_out + 3) // 4, m_rows, 1),
                    (128, 1, 1),
                    [(0, in_aid, in_off), (1, alloc_ids[w_key], 0), (2, out_aid, out_off), (3, gp_aid, gp_off)],
                    barrier_before=barrier,
                )
            )

    # 1. Embed block-8 draft inputs [anchor, MASK, ..., MASK] via shared embed_tokens
    emb_aid, emb_off = _p(
        f"df_emb_{B_df}_{V}_{H}",
        grain.pack_gather_rows_params(B_df, V, B_df, H, H, H),
    )
    ops.append(
        _dispatch_op(
            pso_map["gather_rows_bf16"],
            ((H + 255) // 256, B_df, 1),
            (256, 1, 1),
            [
                (0, alloc_ids["embed_tokens.w"], 0),
                (1, alloc_ids["abi.draft_block_tokens"], 0),
                (2, scratch_aid, scratch_layout["spec_draft_h"]),
                (3, emb_aid, emb_off),
            ],
            barrier_before=2,
        )
    )

    rms_b_aid, rms_b_off = _p(
        f"df_rmsb_{B_df}_{H}_{df_meta.rms_norm_eps}",
        grain.pack_rmsnorm_params(B_df, H, H, H, df_meta.rms_norm_eps, H),
    )
    rope_q_aid, rope_q_off = _p(
        f"df_rope_q_{B_df}_{Hq_df}_{Hkv_df}_{D_df}_{df_meta.rope_theta}",
        grain.pack_qk_norm_rope_params(
            B_df, Hq_df, Hkv_df, D_df, Q_df, KV_df, df_meta.rms_norm_eps, df_meta.rope_theta, D_df
        ),
    )
    res_aid, res_off = _p(f"df_res_{B_df}_{H}", _pack_qwen4_swiglu_params(B_df, H))
    sw_aid, sw_off = _p(
        f"df_sw_{B_df}_{I_df}",
        grain.pack_swiglu_params(B_df, I_df, I_df, I_df, I_df, 0),
    )

    conv_delta_cols = 2 * df_meta.conv_taps * (H // df_meta.conv_group_size)
    if df_meta.has_grouped_conv:
        conv_s0_aid, conv_s0_off = _p(
            f"df_conv_s0_{B_df}_{H}_{df_meta.conv_group_size}_{df_meta.conv_taps}",
            _pack_qwen4_dflash_conv_params(
                n=B_df, h=H, group_size=df_meta.conv_group_size, block_size=B_df,
                taps=df_meta.conv_taps, delta_stride=conv_delta_cols, side=0,
            ),
        )
        conv_s1_aid, conv_s1_off = _p(
            f"df_conv_s1_{B_df}_{H}_{df_meta.conv_group_size}_{df_meta.conv_taps}",
            _pack_qwen4_dflash_conv_params(
                n=B_df, h=H, group_size=df_meta.conv_group_size, block_size=B_df,
                taps=df_meta.conv_taps, delta_stride=conv_delta_cols, side=1,
            ),
        )

    # 2. Run all 5 DFlash2 persistent-KV sliding-window cross-block draft layers
    for dl in range(df_meta.num_layers):
        dp = f"draft.dflash2.L{dl}"
        ops.append(
            _dispatch_op(
                pso_map["rmsnorm_bf16"],
                (B_df, 1, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["spec_draft_h"]),
                    (1, alloc_ids[f"{dp}.input_layernorm"], 0),
                    (2, scratch_aid, scratch_layout["spec_draft_normed"]),
                    (3, rms_b_aid, rms_b_off),
                ],
                barrier_before=2,
            )
        )
        attn_in_off = scratch_layout["spec_draft_normed"]
        if df_meta.has_grouped_conv:
            _gemv(
                f"{dp}.attention_conv.kernel_proj.w",
                scratch_aid, scratch_layout["spec_draft_normed"],
                scratch_aid, scratch_layout["spec_df_conv_delta"],
                B_df, conv_delta_cols, H, out_bf16=True, barrier=2,
            )
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_dflash2_grouped_conv_bf16"],
                    ((B_df * H + 255) // 256, 1, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["spec_draft_normed"]),
                        (1, scratch_aid, scratch_layout["spec_df_conv_delta"]),
                        (2, alloc_ids[f"{dp}.attention_conv.base_kernel"], 0),
                        (3, scratch_aid, scratch_layout["spec_df_conv_tmp"]),
                        (4, conv_s0_aid, conv_s0_off),
                    ],
                    barrier_before=2,
                )
            )
            attn_in_off = scratch_layout["spec_df_conv_tmp"]
        _gemv(
            f"{dp}.q_proj.w",
            scratch_aid, attn_in_off,
            scratch_aid, scratch_layout["spec_draft_q"],
            B_df, Q_df, H, out_bf16=True, barrier=2,
        )
        _gemv(
            f"{dp}.k_proj.w",
            scratch_aid, attn_in_off,
            scratch_aid, scratch_layout["spec_draft_k"],
            B_df, KV_df, H, out_bf16=True, barrier=0,
        )
        _gemv(
            f"{dp}.v_proj.w",
            scratch_aid, attn_in_off,
            scratch_aid, scratch_layout["spec_draft_v"],
            B_df, KV_df, H, out_bf16=True, barrier=0,
        )
        # QK RMSNorm (plain w) + NeoX RoPE on block Q[0..7] & K[0..7] at draft_q_positions
        ops.append(
            _dispatch_op(
                pso_map["qk_rmsnorm_rope_bf16"],
                ((Hq_df + Hkv_df + 3) // 4, B_df, 1),
                (128, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["spec_draft_q"]),
                    (1, scratch_aid, scratch_layout["spec_draft_k"]),
                    (2, alloc_ids[f"{dp}.q_norm"], 0),
                    (3, alloc_ids[f"{dp}.k_norm"], 0),
                    (4, alloc_ids["abi.draft_q_positions"], 0),
                    (5, rope_q_aid, rope_q_off),
                ],
                barrier_before=2,
            )
        )
        sdpa_ring_aid, sdpa_ring_off = _p(
            f"df_sdpa_ring_{B_df}_{Hq_df}_{Hkv_df}_{D_df}_{draft_window}_{dl}_{num_state_rows}",
            _pack_qwen4_draft_ring_sdpa_params(
                nq=B_df,
                num_q_heads=Hq_df,
                num_kv_heads=Hkv_df,
                head_dim=D_df,
                window=draft_window,
                layer_idx=dl,
                num_state_rows=num_state_rows,
                sm_scale=1.0 / math.sqrt(float(D_df)),
            ),
        )
        ops.append(
            _dispatch_op(
                pso_map["qwen4_draft_sdpa_ring_bf16"],
                (Hq_df, B_df, 1),
                (32, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["spec_draft_q"]),
                    (1, scratch_aid, scratch_layout["spec_draft_k"]),
                    (2, scratch_aid, scratch_layout["spec_draft_v"]),
                    (3, alloc_ids["state.draft_kv_ring_k"], 0),
                    (4, alloc_ids["state.draft_kv_ring_v"], 0),
                    (5, alloc_ids["abi.spec_slot_ids"], 0),
                    (6, alloc_ids["abi.spec_base_positions"], 0),
                    (7, scratch_aid, scratch_layout["spec_draft_attn_out"]),
                    (8, sdpa_ring_aid, sdpa_ring_off),
                ],
                barrier_before=2,
            )
        )
        _gemv(
            f"{dp}.o_proj.w",
            scratch_aid, scratch_layout["spec_draft_attn_out"],
            scratch_aid, scratch_layout["spec_draft_o"],
            B_df, H, Q_df, out_bf16=True, barrier=2,
        )
        attn_res_off = scratch_layout["spec_draft_o"]
        if df_meta.has_grouped_conv:
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_dflash2_grouped_conv_bf16"],
                    ((B_df * H + 255) // 256, 1, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["spec_draft_o"]),
                        (1, scratch_aid, scratch_layout["spec_df_conv_delta"]),
                        (2, alloc_ids[f"{dp}.attention_conv.base_kernel"], 0),
                        (3, scratch_aid, scratch_layout["spec_df_conv_tmp"]),
                        (4, conv_s1_aid, conv_s1_off),
                    ],
                    barrier_before=2,
                )
            )
            attn_res_off = scratch_layout["spec_df_conv_tmp"]
        ops.append(
            _dispatch_op(
                pso_map["qwen4_residual_add_bf16"],
                ((H + 255) // 256, B_df, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["spec_draft_h"]),
                    (1, scratch_aid, attn_res_off),
                    (2, res_aid, res_off),
                ],
                barrier_before=2,
            )
        )
        ops.append(
            _dispatch_op(
                pso_map["rmsnorm_bf16"],
                (B_df, 1, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["spec_draft_h"]),
                    (1, alloc_ids[f"{dp}.post_attention_layernorm"], 0),
                    (2, scratch_aid, scratch_layout["spec_draft_normed"]),
                    (3, rms_b_aid, rms_b_off),
                ],
                barrier_before=2,
            )
        )
        mlp_in_off = scratch_layout["spec_draft_normed"]
        if df_meta.has_grouped_conv:
            _gemv(
                f"{dp}.mlp_conv.kernel_proj.w",
                scratch_aid, scratch_layout["spec_draft_normed"],
                scratch_aid, scratch_layout["spec_df_conv_delta"],
                B_df, conv_delta_cols, H, out_bf16=True, barrier=2,
            )
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_dflash2_grouped_conv_bf16"],
                    ((B_df * H + 255) // 256, 1, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["spec_draft_normed"]),
                        (1, scratch_aid, scratch_layout["spec_df_conv_delta"]),
                        (2, alloc_ids[f"{dp}.mlp_conv.base_kernel"], 0),
                        (3, scratch_aid, scratch_layout["spec_df_conv_tmp"]),
                        (4, conv_s0_aid, conv_s0_off),
                    ],
                    barrier_before=2,
                )
            )
            mlp_in_off = scratch_layout["spec_df_conv_tmp"]
        _gemv(
            f"{dp}.gate_proj.w",
            scratch_aid, mlp_in_off,
            scratch_aid, scratch_layout["spec_draft_mlp_gate"],
            B_df, I_df, H, out_bf16=True, barrier=2,
        )
        _gemv(
            f"{dp}.up_proj.w",
            scratch_aid, mlp_in_off,
            scratch_aid, scratch_layout["spec_draft_mlp_up"],
            B_df, I_df, H, out_bf16=True, barrier=0,
        )
        ops.append(
            _dispatch_op(
                pso_map["swiglu_bf16"],
                ((I_df + 255) // 256, B_df, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["spec_draft_mlp_gate"]),
                    (1, scratch_aid, scratch_layout["spec_draft_mlp_up"]),
                    (2, scratch_aid, scratch_layout["spec_draft_mlp_act"]),
                    (3, sw_aid, sw_off),
                ],
                barrier_before=2,
            )
        )
        _gemv(
            f"{dp}.down_proj.w",
            scratch_aid, scratch_layout["spec_draft_mlp_act"],
            scratch_aid, scratch_layout["spec_draft_mlp_out"],
            B_df, H, I_df, out_bf16=True, barrier=2,
        )
        mlp_res_off = scratch_layout["spec_draft_mlp_out"]
        if df_meta.has_grouped_conv:
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_dflash2_grouped_conv_bf16"],
                    ((B_df * H + 255) // 256, 1, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["spec_draft_mlp_out"]),
                        (1, scratch_aid, scratch_layout["spec_df_conv_delta"]),
                        (2, alloc_ids[f"{dp}.mlp_conv.base_kernel"], 0),
                        (3, scratch_aid, scratch_layout["spec_df_conv_tmp"]),
                        (4, conv_s1_aid, conv_s1_off),
                    ],
                    barrier_before=2,
                )
            )
            mlp_res_off = scratch_layout["spec_df_conv_tmp"]
        ops.append(
            _dispatch_op(
                pso_map["qwen4_residual_add_bf16"],
                ((H + 255) // 256, B_df, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["spec_draft_h"]),
                    (1, scratch_aid, mlp_res_off),
                    (2, res_aid, res_off),
                ],
                barrier_before=2,
            )
        )

    # 3. Final RMSNorm -> shared lm_head on rows 1..7 -> exact CandidateSelector OR argmax -> K=7 draft tokens
    ops.append(
        _dispatch_op(
            pso_map["rmsnorm_bf16"],
            (B_df, 1, 1),
            (256, 1, 1),
            [
                (0, scratch_aid, scratch_layout["spec_draft_h"]),
                (1, alloc_ids["draft.dflash2.final_norm"], 0),
                (2, scratch_aid, scratch_layout["spec_draft_normed"]),
                (3, rms_b_aid, rms_b_off),
            ],
            barrier_before=2,
        )
    )
    lm_w_key = "embed_tokens.w" if cfg.tie_word_embeddings else "lm_head.w"
    _gemv(
        lm_w_key,
        scratch_aid, scratch_layout["spec_draft_normed"] + H * 2,
        alloc_ids["abi.logits_out"], 0,
        K_df, V, H, out_bf16=False, barrier=2,
    )
    if df_meta.has_candidate_selector:
        # Concurrently project normalized draft hidden [1..7] -> selector_features [7, rank]
        _gemv(
            "draft.dflash2.sel.hidden_proj.w",
            scratch_aid, scratch_layout["spec_draft_normed"] + H * 2,
            scratch_aid, scratch_layout["spec_sel_feats"],
            K_df, df_meta.selector_rank, H, out_bf16=True, barrier=0,
        )
        use_two_stage_sel = (
            V >= 4096
            and "qwen4_dflash2_selector_topk_merge_f32" in pso_map
            and "spec_sel_stage1_vals" in scratch_layout
            and "spec_sel_stage1_ids" in scratch_layout
        )
        sel_chunks = 32 if use_two_stage_sel else 1
        sel_p_aid, sel_p_off = _p(
            f"df_sel_{K_df}_{V}_{df_meta.selector_top_k}_{df_meta.selector_rank}_{sel_chunks}",
            _pack_qwen4_selector_params(
                num_rows=K_df,
                vocab_size=V,
                top_k=df_meta.selector_top_k,
                selector_rank=df_meta.selector_rank,
                num_chunks=sel_chunks,
            ),
        )
        if use_two_stage_sel:
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_dflash2_selector_topk_f32"],
                    (sel_chunks, K_df, 1),
                    (32, 1, 1),
                    [
                        (0, alloc_ids["abi.logits_out"], 0),
                        (1, scratch_aid, scratch_layout["spec_sel_stage1_vals"]),
                        (2, scratch_aid, scratch_layout["spec_sel_stage1_ids"]),
                        (3, sel_p_aid, sel_p_off),
                    ],
                    barrier_before=2,
                )
            )
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_dflash2_selector_topk_merge_f32"],
                    (K_df, 1, 1),
                    (32, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["spec_sel_stage1_vals"]),
                        (1, scratch_aid, scratch_layout["spec_sel_stage1_ids"]),
                        (2, scratch_aid, scratch_layout["spec_sel_top_vals"]),
                        (3, scratch_aid, scratch_layout["spec_sel_top_ids"]),
                        (4, sel_p_aid, sel_p_off),
                    ],
                    barrier_before=2,
                )
            )
        else:
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_dflash2_selector_topk_f32"],
                    (K_df, 1, 1),
                    (32, 1, 1),
                    [
                        (0, alloc_ids["abi.logits_out"], 0),
                        (1, scratch_aid, scratch_layout["spec_sel_top_vals"]),
                        (2, scratch_aid, scratch_layout["spec_sel_top_ids"]),
                        (3, sel_p_aid, sel_p_off),
                    ],
                    barrier_before=2,
                )
            )
        ops.append(
            _dispatch_op(
                pso_map["qwen4_dflash2_selector_chain_f32"],
                (1, 1, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["spec_sel_top_vals"]),
                    (1, scratch_aid, scratch_layout["spec_sel_top_ids"]),
                    (2, scratch_aid, scratch_layout["spec_sel_feats"]),
                    (3, alloc_ids["draft.dflash2.sel.pred_cb"], 0),
                    (4, alloc_ids["draft.dflash2.sel.succ_cb"], 0),
                    (5, alloc_ids["abi.draft_block_tokens"], 0),
                    (6, alloc_ids["abi.spec_draft_tokens"], 0),
                    (7, alloc_ids["abi.spec_draft_probs"], 0),
                    (8, sel_p_aid, sel_p_off),
                ],
                barrier_before=2,
            )
        )
    else:
        arg_aid, arg_off = _p(
            f"df_argmax_{K_df}_{V}",
            _pack_qwen4_spec_argmax_params(num_rows=K_df, vocab_size=V, dst_offset=0, update_mtp_next=0),
        )
        ops.append(
            _dispatch_op(
                pso_map["qwen4_spec_argmax_draft_f32"],
                (K_df, 1, 1),
                (256, 1, 1),
                [
                    (0, alloc_ids["abi.logits_out"], 0),
                    (1, alloc_ids["abi.spec_draft_tokens"], 0),
                    (2, alloc_ids["abi.spec_draft_probs"], 0),
                    (3, alloc_ids["abi.draft_block_tokens"], 0),
                    (4, alloc_ids["abi.draft_k_positions"], 0),
                    (5, arg_aid, arg_off),
                ],
                barrier_before=2,
            )
        )
    return ops


def _build_qwen4_mtp_kv_absorb_ops(
    *,
    cfg: Qwen4MoeConfig,
    mtp_meta: _MtpDraftMeta,
    m: int,
    alloc_ids: dict[str, int],
    param_arena: _ParamArena,
    pso_map: dict[str, int],
    scratch_layout: dict[str, int],
    num_state_rows: int,
    draft_window: int,
    slot_alloc_key: str,
    pos_alloc_key: str,
    has_count_buf: int,
    count_alloc_key: str = "abi.state_slot_ids",
    commit_to_pool: bool = False,
    commit_row_alloc_key: str = "zero_f32",
    barrier_first: int = 2,
) -> list[dict[str, Any]]:
    """Absorb target tokens into persistent BF16 MTP self-attention KV ring (Hyperflare ``PreparedMTP``).

    Pairs ``(h[pos - 1], x[pos])`` at unshifted MTP position ``pos - 1`` (skipping ``pos <= 0``,
    padded ``pos < 0``, and unaccepted ``t >= accepted_count[0]``), projects ``mtp.layers.0``
    ``k_proj``/``v_proj``, applies ``k_norm`` + partial NeoX RoPE (``effective_rotary_dim``), and
    writes ``state.draft_kv_ring_{k,v}[0, slot, (pos - 1) % window]``.
    Optionally commits ``spec_cand_hidden[commit_row]`` -> ``state.spec_target_hidden[slot]`` AFTER
    reading the previous step's ``state.spec_target_hidden[slot]`` for ``t == 0``.
    """
    ops: list[dict[str, Any]] = []
    H = mtp_meta.hidden_size
    S_mtp = mtp_meta.num_hc_streams
    L_mtp = mtp_meta.hc_lowrank
    use_real_mtp = L_mtp > 0
    mtp_state_elems = (S_mtp * H) if use_real_mtp else H
    Hkv = mtp_meta.num_kv_heads
    D = mtp_meta.head_dim
    KV_dim = mtp_meta.kv_dim
    V = cfg.vocab_size
    lp = "draft.mtp.L0"
    param_aid = alloc_ids["params.table"]
    scratch_aid = alloc_ids["scratch_arena"]
    zero_bf16_aid = alloc_ids["zero_bf16"]

    def _p(key: str, raw: bytes) -> tuple[int, int]:
        return param_aid, param_arena.add(key, raw)

    def _mtp_lin(
        w_key: str,
        in_off: int,
        out_off: int,
        m_rows: int,
        n_out: int,
        k_in: int,
        *,
        barrier: int = 2,
    ) -> None:
        s_key = f"{w_key[:-2]}.s" if w_key.endswith(".w") else ""
        if s_key and s_key in alloc_ids:
            s_stride = (k_in + 31) // 32
            if m_rows >= 32 and (k_in % 32 == 0) and "gemm_mxfp8_w8a16_nax_64x64_bf16" in pso_map:
                tm = 128 if (m_rows >= 128 and "gemm_mxfp8_w8a16_nax_128x64_bf16" in pso_map) else 64
                gp_aid, gp_off = _p(
                    f"mtpctx_mx8nax_{m_rows}_{n_out}_{k_in}_{s_stride}",
                    grain.pack_gemm_params(m_rows, n_out, k_in, k_in, k_in, n_out, 0, s_stride),
                )
                ops.append(
                    _dispatch_op(
                        pso_map[f"gemm_mxfp8_w8a16_nax_{tm}x64_bf16"],
                        ((n_out + 63) // 64, (m_rows + tm - 1) // tm, 1),
                        (128, 1, 1),
                        [
                            (0, scratch_aid, in_off),
                            (1, alloc_ids[w_key], 0),
                            (2, alloc_ids[s_key], 0),
                            (3, scratch_aid, out_off),
                            (4, gp_aid, gp_off),
                        ],
                        barrier_before=barrier,
                    )
                )
                return
            if m_rows >= 2 and (k_in % 32 == 0) and "qwen4_gemm_mxfp8_w8a16_mma_bf16" in pso_map:
                if n_out <= 1024 and k_in >= 256:
                    n_mode, n_tile = 3, 8
                elif n_out <= 4096 and k_in >= 128:
                    n_mode, n_tile = 2, 16
                elif n_out <= 32768 or m_rows < 8:
                    n_mode, n_tile = 1, 32
                else:
                    n_mode, n_tile = 0, 64
                gp_aid, gp_off = _p(
                    f"mtpctx_mx8mma_{m_rows}_{n_out}_{k_in}_{s_stride}_{n_mode}",
                    _pack_qwen4_gemm_params(
                        m_rows, n_out, k_in, k_in, k_in, n_out, b_scale_stride=s_stride, flags=n_mode
                    ),
                )
                ops.append(
                    _dispatch_op(
                        pso_map["qwen4_gemm_mxfp8_w8a16_mma_bf16"],
                        ((n_out + n_tile - 1) // n_tile, (m_rows + 7) // 8, 1),
                        (128, 1, 1),
                        [
                            (0, scratch_aid, in_off),
                            (1, alloc_ids[w_key], 0),
                            (2, alloc_ids[s_key], 0),
                            (3, scratch_aid, out_off),
                            (4, gp_aid, gp_off),
                        ],
                        barrier_before=barrier,
                    )
                )
                return
            gp_aid, gp_off = _p(
                f"mtpctx_mx8gv_{m_rows}_{n_out}_{k_in}_{s_stride}",
                _pack_qwen4_gemm_params(m_rows, n_out, k_in, k_in, k_in, n_out, b_scale_stride=s_stride),
            )
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_gemv_mxfp8_w8a16_bf16"],
                    ((n_out + 3) // 4, m_rows, 1),
                    (128, 1, 1),
                    [
                        (0, scratch_aid, in_off),
                        (1, alloc_ids[w_key], 0),
                        (2, alloc_ids[s_key], 0),
                        (3, scratch_aid, out_off),
                        (4, gp_aid, gp_off),
                    ],
                    barrier_before=barrier,
                )
            )
            return

        if 2 <= m_rows <= 8:
            gp_aid, gp_off = _p(
                f"mtpctx_sm_{m_rows}_{n_out}_{k_in}",
                _pack_qwen4_gemm_params(m_rows, n_out, k_in, k_in, k_in, n_out),
            )
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_gemv_bf16_smallm_bf16"],
                    ((n_out + 3) // 4, 1, 1),
                    (128, 1, 1),
                    [
                        (0, scratch_aid, in_off),
                        (1, alloc_ids[w_key], 0),
                        (2, scratch_aid, out_off),
                        (3, gp_aid, gp_off),
                    ],
                    barrier_before=barrier,
                )
            )
        elif m_rows >= 32 and k_in >= 32 and "gemm_bf16_out_64x64" in pso_map:
            tm = 128 if (m_rows >= 128 and "gemm_bf16_out_128x64" in pso_map) else 64
            gp_aid, gp_off = _p(
                f"mtpctx_nax_{m_rows}_{n_out}_{k_in}",
                grain.pack_gemm_params(m_rows, n_out, k_in, k_in, k_in, n_out, 0, 0),
            )
            ops.append(
                _dispatch_op(
                    pso_map[f"gemm_bf16_out_{tm}x64"],
                    ((n_out + 63) // 64, (m_rows + tm - 1) // tm, 1),
                    (128, 1, 1),
                    [
                        (0, scratch_aid, in_off),
                        (1, alloc_ids[w_key], 0),
                        (2, scratch_aid, out_off),
                        (3, gp_aid, gp_off),
                    ],
                    barrier_before=barrier,
                )
            )
        elif m_rows == 1 or n_out < 32 or k_in < 32:
            gp_aid, gp_off = _p(
                f"mtpctx_gv_{m_rows}_{n_out}_{k_in}",
                _pack_qwen4_gemm_params(m_rows, n_out, k_in, k_in, k_in, n_out),
            )
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_gemv_bf16_bf16"],
                    ((n_out + 3) // 4, m_rows, 1),
                    (128, 1, 1),
                    [
                        (0, scratch_aid, in_off),
                        (1, alloc_ids[w_key], 0),
                        (2, scratch_aid, out_off),
                        (3, gp_aid, gp_off),
                    ],
                    barrier_before=barrier,
                )
            )
        else:
            tile = 64 if (m_rows >= 64 and n_out >= 64) else 32
            gp_aid, gp_off = _p(
                f"mtpctx_mm_{m_rows}_{n_out}_{k_in}",
                grain.pack_gemm_params(m_rows, n_out, k_in, k_in, k_in, n_out, 0, 0),
            )
            ops.append(
                _dispatch_op(
                    pso_map[f"gemm_bf16_{tile}x{tile}"],
                    ((n_out + tile - 1) // tile, (m_rows + tile - 1) // tile, 1),
                    (128, 1, 1),
                    [
                        (0, scratch_aid, in_off),
                        (1, alloc_ids[w_key], 0),
                        (2, scratch_aid, scratch_layout["lin_f32"]),
                        (3, gp_aid, gp_off),
                    ],
                    barrier_before=2,
                )
            )
            cp_aid, cp_off = _p(f"mtpctx_cast_{m_rows}_{n_out}", _pack_qwen4_swiglu_params(m_rows, n_out))
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_cast_f32_to_bf16"],
                    ((n_out + 255) // 256, m_rows, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["lin_f32"]),
                        (1, scratch_aid, out_off),
                        (2, cp_aid, cp_off),
                    ],
                    barrier_before=2,
                )
            )

    # 1. Embed input tokens [m] -> branch_in [m, H], and prepare shifted target hidden [m, mtp_state_elems] -> streams
    emb_aid, emb_off = _p(f"mtpctx_emb_{m}_{V}_{H}", grain.pack_gather_rows_params(m, V, m, H, H, H))
    ops.append(
        _dispatch_op(
            pso_map["gather_rows_bf16"],
            ((H + 255) // 256, m, 1),
            (256, 1, 1),
            [
                (0, alloc_ids["embed_tokens.w"], 0),
                (1, alloc_ids["abi.input_token_ids"], 0),
                (2, scratch_aid, scratch_layout["branch_in"]),
                (3, emb_aid, emb_off),
            ],
            barrier_before=barrier_first,
        )
    )
    prep_aid, prep_off = _p(
        f"mtpctx_prep_{m}_{num_state_rows}_{mtp_state_elems}",
        _pack_qwen4_spec_commit_params(
            state_row_stride_f32=0,
            num_state_rows=num_state_rows,
            max_verify_m=m,
            hidden_elems=mtp_state_elems,
        ),
    )
    ops.append(
        _dispatch_op(
            pso_map["qwen4_mtp_prep_shifted_hidden_bf16"],
            ((mtp_state_elems + 255) // 256, m, 1),
            (256, 1, 1),
            [
                (0, alloc_ids[slot_alloc_key], 0),
                (1, alloc_ids[pos_alloc_key], 0),
                (2, alloc_ids["state.spec_target_hidden"], 0),
                (3, scratch_aid, scratch_layout["spec_cand_hidden"]),
                (4, scratch_aid, scratch_layout["streams"]),
                (5, prep_aid, prep_off),
            ],
            barrier_before=0,
        )
    )

    # 2. MTP feedback fuse + attention input mix/norm -> normed [m, H]
    if use_real_mtp:
        hc_mma_mode = 1 if m >= 2 else 0
        mtp_hc_aid, mtp_hc_off = _p(
            f"mtpctx_hcdyn_{m}_{S_mtp}_{H}_{L_mtp}_{mtp_meta.rms_norm_eps}_0_{hc_mma_mode}",
            _pack_qwen4_hc_dynamic_params(
                m, S_mtp, H, L_mtp, mtp_meta.rms_norm_eps, has_inject=0, mma_mode=hc_mma_mode
            ),
        )
        mtp_st_aid, mtp_st_off = _p(f"mtpctx_st_{m}_{S_mtp}_{H}", _pack_qwen4_stream_params(m, S_mtp, H))
        ops.append(
            _dispatch_op(
                pso_map["qwen4_mtp_feedback_norm_bf16"],
                (2, m, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["branch_in"]),
                    (1, scratch_aid, scratch_layout["streams"]),
                    (2, alloc_ids["draft.mtp.pre_fc_norm_embedding"], 0),
                    (3, alloc_ids["draft.mtp.pre_fc_norm_hidden"], 0),
                    (4, scratch_aid, scratch_layout["attn_out_raw"]),
                    (5, scratch_aid, scratch_layout["hc_normed"]),
                    (6, mtp_hc_aid, mtp_hc_off),
                ],
                barrier_before=2,
            )
        )
        _mtp_lin("draft.mtp.fc_embedding.w", scratch_layout["attn_out_raw"], scratch_layout["attn_out_steered"], m, H, H, barrier=2)
        _mtp_lin(
            "draft.mtp.fc_hidden.w",
            scratch_layout["hc_normed"],
            scratch_layout["hc_gate_logits"],
            m * S_mtp,
            H,
            H,
            barrier=0 if (m * S_mtp <= 8) else 2,
        )
        ops.append(
            _dispatch_op(
                pso_map["qwen4_mtp_add_tok_state_bf16"],
                ((H + 255) // 256, m, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["hc_gate_logits"]),
                    (1, scratch_aid, scratch_layout["attn_out_steered"]),
                    (2, scratch_aid, scratch_layout["streams"]),
                    (3, mtp_st_aid, mtp_st_off),
                ],
                barrier_before=2,
            )
        )
        hc_prefix = f"{lp}.hc_attn"
        ops.append(
            _dispatch_op(
                pso_map["qwen4_hc_grouped_rmsnorm_bf16"],
                (S_mtp, m, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["streams"]),
                    (1, alloc_ids[f"{hc_prefix}.hc_norm"], 0),
                    (2, scratch_aid, scratch_layout["hc_normed"]),
                    (3, mtp_hc_aid, mtp_hc_off),
                ],
                barrier_before=2,
            )
        )
        hc_is_bf16 = (f"{hc_prefix}.down.s" not in alloc_ids) and (f"{hc_prefix}.up.s" not in alloc_ids)
        can_fuse_hc = (
            hc_is_bf16
            and (m <= 16)
            and (L_mtp % 8 == 0)
            and ((S_mtp * H) % 8 == 0)
            and "qwen4_hc_down_silu_inject_bf16" in pso_map
            and "qwen4_hc_up_gate_mean_bf16" in pso_map
        )
        if can_fuse_hc:
            use_hc_mma = (
                hc_mma_mode != 0
                and "qwen4_hc_down_silu_inject_mma_bf16" in pso_map
                and "qwen4_hc_up_gate_mean_mma_bf16" in pso_map
            )
            down_fn = "qwen4_hc_down_silu_inject_mma_bf16" if use_hc_mma else "qwen4_hc_down_silu_inject_bf16"
            down_grid_x = (L_mtp + 7) // 8 if use_hc_mma else (L_mtp + 3) // 4
            down_tg_x = 512 if use_hc_mma else 128
            up_fn = "qwen4_hc_up_gate_mean_mma_bf16" if use_hc_mma else "qwen4_hc_up_gate_mean_bf16"
            up_grid_x = (H + 31) // 32 if use_hc_mma else (H + 3) // 4
            ops.append(
                _dispatch_op(
                    pso_map[down_fn],
                    (down_grid_x, (m + 7) // 8, 1),
                    (down_tg_x, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["hc_normed"]),
                        (1, alloc_ids[f"{hc_prefix}.down.w"], 0),
                        (2, zero_bf16_aid, 0),
                        (3, scratch_aid, scratch_layout["hc_bottleneck"]),
                        (4, scratch_aid, scratch_layout["hc_inj_logits"]),
                        (5, mtp_hc_aid, mtp_hc_off),
                    ],
                    barrier_before=2,
                )
            )
            ops.append(
                _dispatch_op(
                    pso_map[up_fn],
                    (up_grid_x, (m + 7) // 8, 1),
                    (128, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["hc_bottleneck"]),
                        (1, alloc_ids[f"{hc_prefix}.up.w"], 0),
                        (2, scratch_aid, scratch_layout["hc_normed"]),
                        (3, scratch_aid, scratch_layout["normed"]),
                        (4, mtp_hc_aid, mtp_hc_off),
                    ],
                    barrier_before=2,
                )
            )
        else:
            _mtp_lin(f"{hc_prefix}.down.w", scratch_layout["hc_normed"], scratch_layout["hc_down"], m, L_mtp, S_mtp * H, barrier=2)
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_hc_scaled_silu_bf16"],
                    ((L_mtp + 255) // 256, m, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["hc_down"]),
                        (1, scratch_aid, scratch_layout["hc_bottleneck"]),
                        (2, mtp_hc_aid, mtp_hc_off),
                    ],
                    barrier_before=2,
                )
            )
            _mtp_lin(f"{hc_prefix}.up.w", scratch_layout["hc_bottleneck"], scratch_layout["hc_gate_logits"], m, S_mtp * H, L_mtp, barrier=2)
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_hc_gate_mean_bf16"],
                    ((H + 255) // 256, m, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["hc_normed"]),
                        (1, scratch_aid, scratch_layout["hc_gate_logits"]),
                        (2, scratch_aid, scratch_layout["normed"]),
                        (3, mtp_hc_aid, mtp_hc_off),
                    ],
                    barrier_before=2,
                )
            )
    else:
        fuse_aid, fuse_off = _p(
            f"mtpctx_fuse_{m}_{H}_{V}_{mtp_meta.rms_norm_eps}",
            grain.pack_mtp_dspark_params(
                b=m,
                block_size=mtp_meta.verify_m,
                h=H,
                vocab_size=V,
                valid_vocab_size=V,
                eps=mtp_meta.rms_norm_eps,
                final_logit_softcapping=0.0,
                in_stride=H,
                out_stride=H,
                num_state_rows=num_state_rows,
                null_row_index=0,
            ),
        )
        ops.append(
            _dispatch_op(
                pso_map["mtp_fuse_embed_hidden_bf16"],
                ((H + 3) // 4, m, 1),
                (128, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["branch_in"]),
                    (1, scratch_aid, scratch_layout["streams"]),
                    (2, alloc_ids["draft.mtp.pre_fc_norm_embedding"], 0),
                    (3, alloc_ids["draft.mtp.pre_fc_norm_hidden"], 0),
                    (4, alloc_ids["draft.mtp.fc_embedding.w"], 0),
                    (5, alloc_ids["draft.mtp.fc_hidden.w"], 0),
                    (6, scratch_aid, scratch_layout["spec_ctx_h"]),
                    (7, fuse_aid, fuse_off),
                ],
                barrier_before=2,
            )
        )
        rms_aid, rms_off = _p(
            f"mtpctx_rms_{m}_{H}_{mtp_meta.rms_norm_eps}",
            grain.pack_rmsnorm_params(m, H, H, H, mtp_meta.rms_norm_eps, H),
        )
        ops.append(
            _dispatch_op(
                pso_map["rmsnorm_bf16"],
                (m, 1, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["spec_ctx_h"]),
                    (1, alloc_ids[f"{lp}.input_layernorm"], 0),
                    (2, scratch_aid, scratch_layout["normed"]),
                    (3, rms_aid, rms_off),
                ],
                barrier_before=2,
            )
        )

    # 3. Project K/V -> apply k_norm + partial NeoX RoPE (pos - 1) -> write persistent ring
    _mtp_lin(f"{lp}.k_proj.w", scratch_layout["normed"], scratch_layout["spec_ctx_k"], m, KV_dim, H, barrier=2)
    _mtp_lin(f"{lp}.v_proj.w", scratch_layout["normed"], scratch_layout["spec_ctx_v"], m, KV_dim, H, barrier=0 if m <= 8 else 2)
    rp_aid, rp_off = _p(
        f"mtpctx_ring_{m}_{Hkv}_{D}_{mtp_meta.effective_rotary_dim}_{draft_window}_{num_state_rows}_{has_count_buf}_{mtp_meta.rope_theta}",
        _pack_qwen4_dflash_ctx_ring_params(
            m=m,
            num_kv_heads=Hkv,
            head_dim=D,
            window=draft_window,
            layer_idx=0,
            num_state_rows=num_state_rows,
            has_count_buf=has_count_buf,
            rms_eps=mtp_meta.rms_norm_eps,
            rope_theta=mtp_meta.rope_theta,
            rotary_dim=mtp_meta.effective_rotary_dim,
            pos_shift=1,
        ),
    )
    ops.append(
        _dispatch_op(
            pso_map["qwen4_dflash2_write_ctx_kv_ring_bf16"],
            (Hkv, m, 1),
            (32, 1, 1),
            [
                (0, scratch_aid, scratch_layout["spec_ctx_k"]),
                (1, scratch_aid, scratch_layout["spec_ctx_v"]),
                (2, alloc_ids[f"{lp}.k_norm"], 0),
                (3, alloc_ids[slot_alloc_key], 0),
                (4, alloc_ids[pos_alloc_key], 0),
                (5, alloc_ids[count_alloc_key], 0),
                (6, alloc_ids["state.draft_kv_ring_k"], 0),
                (7, alloc_ids["state.draft_kv_ring_v"], 0),
                (8, rp_aid, rp_off),
            ],
            barrier_before=2,
        )
    )

    # 4. Optionally commit last captured target hidden -> state.spec_target_hidden[slot]
    # (safe with barrier_before=0 because step 1 already finished reading state.spec_target_hidden!)
    if commit_to_pool:
        cap_m = 2 if use_real_mtp else 5
        cp_aid, cp_off = _p(
            f"mtpctx_commit_{m}_{S_mtp}_{H}_{num_state_rows}_{cap_m}",
            _pack_qwen4_capture_hidden_params(
                m=m,
                s=S_mtp,
                h=H,
                num_cap_layers=1,
                cap_idx=0,
                num_state_rows=num_state_rows,
                mode=cap_m,
            ),
        )
        ops.append(
            _dispatch_op(
                pso_map["qwen4_capture_streams_hidden_bf16"],
                ((H + 255) // 256, 1, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["spec_cand_hidden"]),
                    (1, alloc_ids[slot_alloc_key], 0),
                    (2, alloc_ids[commit_row_alloc_key], 0),
                    (3, alloc_ids["state.spec_target_hidden"], 0),
                    (4, cp_aid, cp_off),
                ],
                barrier_before=0,
            )
        )
    return ops


def _build_qwen4_mtp_draft_ops(
    *,
    cfg: Qwen4MoeConfig,
    arm_name: str,
    mtp_meta: _MtpDraftMeta,
    alloc_ids: dict[str, int],
    param_arena: _ParamArena,
    pso_map: dict[str, int],
    scratch_layout: dict[str, int],
    nvfp4_global_scales: dict[str, float],
    num_state_rows: int,
    cont_row_stride_f32: int,
    draft_window: int,
) -> list[dict[str, Any]]:
    """Build Stage A real GPU recursive MTP rollout (`K = 3` draft tokens via ``mtp_fuse_embed_hidden_bf16`` + ``mtp.layers.0``)."""
    ops: list[dict[str, Any]] = []
    H = mtp_meta.hidden_size
    I = mtp_meta.intermediate_size
    I_sh = mtp_meta.shared_intermediate_size
    E = mtp_meta.num_local_experts
    top_k = mtp_meta.num_experts_per_tok
    Hq = mtp_meta.num_q_heads
    Hkv = mtp_meta.num_kv_heads
    D = mtp_meta.head_dim
    Q_dim = mtp_meta.q_dim
    KV_dim = mtp_meta.kv_dim
    K_mtp = mtp_meta.max_draft_k
    V = cfg.vocab_size
    param_aid = alloc_ids["params.table"]
    scratch_aid = alloc_ids["scratch_arena"]
    zero_f32_aid = alloc_ids["zero_f32"]
    zero_bf16_aid = alloc_ids["zero_bf16"]
    lp = "draft.mtp.L0"

    def _p(key: str, raw: bytes) -> tuple[int, int]:
        return param_aid, param_arena.add(key, raw)

    def _gemv1(
        w_key: str,
        in_aid: int,
        in_off: int,
        out_aid: int,
        out_off: int,
        n_out: int,
        k_in: int,
        *,
        out_bf16: bool = True,
        barrier: int = 2,
    ) -> None:
        s_key = f"{w_key[:-2]}.s" if w_key.endswith(".w") else ""
        if s_key and s_key in alloc_ids:
            fn = "qwen4_gemv_mxfp8_w8a16_bf16" if out_bf16 else "qwen4_gemv_mxfp8_w8a16_f32"
            s_stride = (k_in + 31) // 32
            gp_aid, gp_off = _p(
                f"mtp_gemv_mx8_1_{n_out}_{k_in}_{s_stride}",
                _pack_qwen4_gemm_params(1, n_out, k_in, k_in, k_in, n_out, b_scale_stride=s_stride),
            )
            ops.append(
                _dispatch_op(
                    pso_map[fn],
                    ((n_out + 3) // 4, 1, 1),
                    (128, 1, 1),
                    [
                        (0, in_aid, in_off),
                        (1, alloc_ids[w_key], 0),
                        (2, alloc_ids[s_key], 0),
                        (3, out_aid, out_off),
                        (4, gp_aid, gp_off),
                    ],
                    barrier_before=barrier,
                )
            )
            return
        fn = "qwen4_gemv_bf16_bf16" if out_bf16 else "qwen4_gemv_bf16_f32"
        gp_aid, gp_off = _p(
            f"mtp_gemv_1_{n_out}_{k_in}",
            _pack_qwen4_gemm_params(1, n_out, k_in, k_in, k_in, n_out),
        )
        ops.append(
            _dispatch_op(
                pso_map[fn],
                ((n_out + 3) // 4, 1, 1),
                (128, 1, 1),
                [(0, in_aid, in_off), (1, alloc_ids[w_key], 0), (2, out_aid, out_off), (3, gp_aid, gp_off)],
                barrier_before=barrier,
            )
        )

    def _emit_mtp_moe(
        prefix: str,
        in_off: int,
        row_map_key: str,
        out_off: int,
        n_out: int,
        k_in: int,
    ) -> None:
        if arm_name == "mxfp4":
            s_elems = align_up(k_in, 256)
            mp_aid, mp_off = _p(
                f"mtp_moe_mx_{n_out}_{k_in}_{E}_{top_k}",
                grain.pack_moe_gemm_params(1, n_out, k_in, k_in, s_elems, s_elems // 32, n_out, E, top_k, 32, k_in // 32, 0),
            )
            ops.append(
                _dispatch_op(
                    pso_map["moe_mxfp4_decode_bm1"],
                    ((n_out + 3) // 4, top_k, 1),
                    (128, 1, 1),
                    [
                        (0, scratch_aid, in_off),
                        (1, alloc_ids[f"{prefix}.w"], 0),
                        (2, alloc_ids[f"{prefix}.s"], 0),
                        (3, zero_bf16_aid, 0),
                        (4, scratch_aid, scratch_layout["moe_expert_ids"]),
                        (5, alloc_ids[row_map_key], 0),
                        (6, scratch_aid, out_off),
                        (7, mp_aid, mp_off),
                    ],
                    barrier_before=2,
                )
            )
        elif arm_name == "pqa8":
            s_elems = align_up(k_in, 256)
            g = 128 if (k_in % 128 == 0) else 64
            num_g = (k_in + g - 1) // g
            mp_aid, mp_off = _p(
                f"mtp_moe_pqa_{n_out}_{k_in}_{E}_{top_k}_{g}",
                grain.pack_moe_gemm_params(1, n_out, k_in, k_in, s_elems, num_g, n_out, E, top_k, g, num_g, 0),
            )
            ops.append(
                _dispatch_op(
                    pso_map["moe_w4a8_longk_decode"],
                    ((n_out + 3) // 4, top_k, 1),
                    (128, 1, 1),
                    [
                        (0, scratch_aid, in_off),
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
        elif arm_name == "nvfp4":
            s_elems = align_up(k_in, 256)
            g_sc = float(nvfp4_global_scales.get(prefix, 1.0))
            s2_key = f"{prefix}.s2"
            has_s2 = 1 if s2_key in alloc_ids else 0
            parity_s2 = 1 if (has_s2 and prefix.endswith(".gate_up")) else 0
            s2_aid = alloc_ids[s2_key] if has_s2 else zero_f32_aid
            mp_aid, mp_off = _p(
                f"mtp_moe_nv_{prefix}_{n_out}_{k_in}_{E}_{top_k}_{has_s2}_{parity_s2}",
                _pack_qwen4_moe_nvfp4_params(
                    1,
                    n_out,
                    k_in,
                    k_in,
                    s_elems,
                    s_elems // 16,
                    n_out,
                    E,
                    top_k,
                    g_sc,
                    per_row_parity_s2=parity_s2,
                    has_s2_table=has_s2,
                ),
            )
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_moe_nvfp4_gemm"],
                    ((n_out + 3) // 4, top_k, 1),
                    (128, 1, 1),
                    [
                        (0, scratch_aid, in_off),
                        (1, alloc_ids[f"{prefix}.w"], 0),
                        (2, alloc_ids[f"{prefix}.s"], 0),
                        (3, s2_aid, 0),
                        (4, scratch_aid, scratch_layout["moe_expert_ids"]),
                        (5, alloc_ids[row_map_key], 0),
                        (6, scratch_aid, out_off),
                        (7, mp_aid, mp_off),
                    ],
                    barrier_before=2,
                )
            )
        else:
            mp_aid, mp_off = _p(
                f"mtp_moe_bf16_{n_out}_{k_in}_{E}_{top_k}",
                grain.pack_moe_gemm_params(1, n_out, k_in, k_in, k_in, 0, n_out, E, top_k, 1, k_in, 0),
            )
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_moe_bf16_gemm"],
                    ((n_out + 3) // 4, top_k, 1),
                    (128, 1, 1),
                    [
                        (0, scratch_aid, in_off),
                        (1, alloc_ids[f"{prefix}.w"], 0),
                        (2, scratch_aid, scratch_layout["moe_expert_ids"]),
                        (3, alloc_ids[row_map_key], 0),
                        (4, scratch_aid, out_off),
                        (5, mp_aid, mp_off),
                    ],
                    barrier_before=2,
                )
            )

    S_mtp = mtp_meta.num_hc_streams
    L_mtp = mtp_meta.hc_lowrank
    use_real_mtp = L_mtp > 0
    mtp_state_elems = (S_mtp * H) if use_real_mtp else H

    # Load last committed target hidden ([S*H] for real MTP, [H] for synthetic) -> spec_mtp_cur_hidden
    sc_aid, sc_off = _p(
        f"mtp_load_ctx_{cont_row_stride_f32}_{num_state_rows}_{mtp_meta.verify_m}_{mtp_state_elems}",
        _pack_qwen4_spec_commit_params(
            state_row_stride_f32=cont_row_stride_f32,
            num_state_rows=num_state_rows,
            max_verify_m=mtp_meta.verify_m,
            hidden_elems=mtp_state_elems,
        ),
    )
    ops.append(
        _dispatch_op(
            pso_map["qwen4_load_spec_target_hidden_bf16"],
            ((mtp_state_elems + 255) // 256, 1, 1),
            (256, 1, 1),
            [
                (0, alloc_ids["abi.spec_slot_ids"], 0),
                (1, alloc_ids["state.spec_target_hidden"], 0),
                (2, scratch_aid, scratch_layout["spec_mtp_cur_hidden"]),
                (3, sc_aid, sc_off),
            ],
            barrier_before=2,
        )
    )

    emb1_aid, emb1_off = _p(f"mtp_emb1_{V}_{H}", grain.pack_gather_rows_params(1, V, 1, H, H, H))
    fuse_aid, fuse_off = _p(
        f"mtp_fuse_{H}_{V}_{mtp_meta.rms_norm_eps}",
        grain.pack_mtp_dspark_params(
            b=1,
            block_size=mtp_meta.verify_m,
            h=H,
            vocab_size=V,
            valid_vocab_size=V,
            eps=mtp_meta.rms_norm_eps,
            final_logit_softcapping=0.0,
            in_stride=H,
            out_stride=H,
            num_state_rows=num_state_rows,
            null_row_index=0,
        ),
    )
    rms1_aid, rms1_off = _p(f"mtp_rms1_{H}_{mtp_meta.rms_norm_eps}", grain.pack_rmsnorm_params(1, H, H, H, mtp_meta.rms_norm_eps, H))
    rope1_aid, rope1_off = _p(
        f"mtp_rope1_{Hq}_{Hkv}_{D}_{mtp_meta.effective_rotary_dim}_{mtp_meta.rope_theta}",
        grain.pack_qk_norm_rope_params(
            1, Hq, Hkv, D, Q_dim, KV_dim, mtp_meta.rms_norm_eps, mtp_meta.rope_theta, mtp_meta.effective_rotary_dim
        ),
    )
    res1_aid, res1_off = _p(f"mtp_res1_{H}", _pack_qwen4_swiglu_params(1, H))
    cp_st_aid, cp_st_off = _p(f"mtp_cpst_{mtp_state_elems}", _pack_qwen4_swiglu_params(1, mtp_state_elems))
    rtopk1_aid, rtopk1_off = _p(f"mtp_rtopk1_{E}_{top_k}", grain.pack_router_topk_params(1, E, top_k, E, 1, 1, 0))
    moesw1_aid, moesw1_off = _p(f"mtp_moesw1_{top_k}_{I}", _pack_qwen4_swiglu_params(top_k, I))
    fc2sc1_aid, fc2sc1_off = _p(f"mtp_fc2sc1_{H}_{top_k}", grain.pack_fc2_scatter_params(1, H, top_k, H, H, 0))
    shsw1_aid, shsw1_off = _p(f"mtp_shsw1_{I_sh}", grain.pack_swiglu_params(1, I_sh, I_sh, I_sh, I_sh, 0))
    shadd1_aid, shadd1_off = _p(f"mtp_shadd1_{H}", _pack_qwen4_swiglu_params(1, H))
    lm_w_key = "embed_tokens.w" if cfg.tie_word_embeddings else "lm_head.w"

    if use_real_mtp:
        mtp_hc_aid, mtp_hc_off = _p(
            f"mtp_hcdyn_1_{S_mtp}_{H}_{L_mtp}_{mtp_meta.rms_norm_eps}_0_0",
            _pack_qwen4_hc_dynamic_params(1, S_mtp, H, L_mtp, mtp_meta.rms_norm_eps, has_inject=0, mma_mode=0),
        )
        mtp_hc_inj_aid, mtp_hc_inj_off = _p(
            f"mtp_hcdyn_1_{S_mtp}_{H}_{L_mtp}_{mtp_meta.rms_norm_eps}_1_0",
            _pack_qwen4_hc_dynamic_params(1, S_mtp, H, L_mtp, mtp_meta.rms_norm_eps, has_inject=1, mma_mode=0),
        )
        mtp_st_p_aid, mtp_st_p_off = _p(f"mtp_st_1_{S_mtp}_{H}", _pack_qwen4_stream_params(1, S_mtp, H))

        def _mtp_hc_mix(
            hc_prefix: str, out_off: int, *, has_inject: bool, skip_rmsnorm: bool = False, barrier: int = 2
        ) -> None:
            if not skip_rmsnorm:
                ops.append(
                    _dispatch_op(
                        pso_map["qwen4_hc_grouped_rmsnorm_bf16"],
                        (S_mtp, 1, 1),
                        (256, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["spec_mtp_streams"]),
                            (1, alloc_ids[f"{hc_prefix}.hc_norm"], 0),
                            (2, scratch_aid, scratch_layout["hc_normed"]),
                            (3, mtp_hc_aid, mtp_hc_off),
                        ],
                        barrier_before=barrier,
                    )
                )
            hc_is_bf16 = (
                f"{hc_prefix}.down.s" not in alloc_ids
                and f"{hc_prefix}.up.s" not in alloc_ids
                and (not has_inject or f"{hc_prefix}.inject.s" not in alloc_ids)
            )
            can_fuse_hc = (
                hc_is_bf16
                and (L_mtp % 8 == 0)
                and ((S_mtp * H) % 8 == 0)
                and "qwen4_hc_down_silu_inject_bf16" in pso_map
                and "qwen4_hc_up_gate_mean_bf16" in pso_map
            )
            if can_fuse_hc:
                down_barrier = barrier if skip_rmsnorm else 2
                tot_n = L_mtp + (S_mtp if has_inject else 0)
                inj_w_aid = alloc_ids[f"{hc_prefix}.inject.w"] if has_inject else zero_bf16_aid
                p_aid, p_off = (mtp_hc_inj_aid, mtp_hc_inj_off) if has_inject else (mtp_hc_aid, mtp_hc_off)
                ops.append(
                    _dispatch_op(
                        pso_map["qwen4_hc_down_silu_inject_bf16"],
                        ((tot_n + 3) // 4, 1, 1),
                        (128, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["hc_normed"]),
                            (1, alloc_ids[f"{hc_prefix}.down.w"], 0),
                            (2, inj_w_aid, 0),
                            (3, scratch_aid, scratch_layout["hc_bottleneck"]),
                            (4, scratch_aid, scratch_layout["hc_inj_logits"]),
                            (5, p_aid, p_off),
                        ],
                        barrier_before=down_barrier,
                    )
                )
                ops.append(
                    _dispatch_op(
                        pso_map["qwen4_hc_up_gate_mean_bf16"],
                        ((H + 3) // 4, 1, 1),
                        (128, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["hc_bottleneck"]),
                            (1, alloc_ids[f"{hc_prefix}.up.w"], 0),
                            (2, scratch_aid, scratch_layout["hc_normed"]),
                            (3, scratch_aid, out_off),
                            (4, mtp_hc_aid, mtp_hc_off),
                        ],
                        barrier_before=2,
                    )
                )
                return
            _gemv1(
                f"{hc_prefix}.down.w",
                scratch_aid, scratch_layout["hc_normed"],
                scratch_aid, scratch_layout["hc_down"],
                L_mtp, S_mtp * H,
                barrier=barrier if skip_rmsnorm else 2,
            )
            if has_inject:
                _gemv1(f"{hc_prefix}.inject.w", scratch_aid, scratch_layout["hc_normed"], scratch_aid, scratch_layout["hc_inj_logits"], S_mtp, S_mtp * H, out_bf16=False, barrier=0)
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_hc_scaled_silu_bf16"],
                    ((L_mtp + 255) // 256, 1, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["hc_down"]),
                        (1, scratch_aid, scratch_layout["hc_bottleneck"]),
                        (2, mtp_hc_aid, mtp_hc_off),
                    ],
                    barrier_before=2,
                )
            )
            _gemv1(f"{hc_prefix}.up.w", scratch_aid, scratch_layout["hc_bottleneck"], scratch_aid, scratch_layout["hc_gate_logits"], S_mtp * H, L_mtp, barrier=2)
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_hc_gate_mean_bf16"],
                    ((H + 255) // 256, 1, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["hc_normed"]),
                        (1, scratch_aid, scratch_layout["hc_gate_logits"]),
                        (2, scratch_aid, out_off),
                        (3, mtp_hc_aid, mtp_hc_off),
                    ],
                    barrier_before=2,
                )
            )

        def _mtp_hc_combine(block_out_off: int) -> None:
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_hc_combine_bf16"],
                    ((H + 255) // 256, 1, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["spec_mtp_streams"]),
                        (1, scratch_aid, block_out_off),
                        (2, scratch_aid, scratch_layout["hc_inj_logits"]),
                        (3, mtp_hc_aid, mtp_hc_off),
                    ],
                    barrier_before=2,
                )
            )

        def _mtp_hc_combine_rmsnorm(block_out_off: int, next_hc_prefix: str) -> None:
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_hc_combine_rmsnorm_bf16"],
                    (S_mtp, 1, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["spec_mtp_streams"]),
                        (1, scratch_aid, block_out_off),
                        (2, scratch_aid, scratch_layout["hc_inj_logits"]),
                        (3, alloc_ids[f"{next_hc_prefix}.hc_norm"], 0),
                        (4, scratch_aid, scratch_layout["hc_normed"]),
                        (5, mtp_hc_aid, mtp_hc_off),
                    ],
                    barrier_before=2,
                )
            )

    for step in range(K_mtp):
        # 1. Embed current token -> fuse with hidden (4-stream feedback on real MTP, mtp_fuse on synthetic)
        ops.append(
            _dispatch_op(
                pso_map["gather_rows_bf16"],
                ((H + 255) // 256, 1, 1),
                (256, 1, 1),
                [
                    (0, alloc_ids["embed_tokens.w"], 0),
                    (1, alloc_ids["abi.draft_block_tokens"], 0),
                    (2, scratch_aid, scratch_layout["spec_mtp_emb"]),
                    (3, emb1_aid, emb1_off),
                ],
                barrier_before=2,
            )
        )
        if use_real_mtp:
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_mtp_feedback_norm_bf16"],
                    (2, 1, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["spec_mtp_emb"]),
                        (1, scratch_aid, scratch_layout["spec_mtp_cur_hidden"]),
                        (2, alloc_ids["draft.mtp.pre_fc_norm_embedding"], 0),
                        (3, alloc_ids["draft.mtp.pre_fc_norm_hidden"], 0),
                        (4, scratch_aid, scratch_layout["spec_mtp_emb_norm"]),
                        (5, scratch_aid, scratch_layout["spec_mtp_state_norm"]),
                        (6, mtp_hc_aid, mtp_hc_off),
                    ],
                    barrier_before=2,
                )
            )
            _gemv1(
                "draft.mtp.fc_embedding.w",
                scratch_aid, scratch_layout["spec_mtp_emb_norm"],
                scratch_aid, scratch_layout["spec_mtp_tok_path"],
                H, H, barrier=2,
            )
            # Apply fc_hidden [H, H] to all S=4 streams in one Small-M GEMV (reads fc_hidden ONCE!)
            gp_fc_aid, gp_fc_off = _p(
                f"mtp_fch_sm_{S_mtp}_{H}_{H}",
                _pack_qwen4_gemm_params(S_mtp, H, H, H, H, H),
            )
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_gemv_bf16_smallm_bf16"],
                    ((H + 3) // 4, 1, 1),
                    (128, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["spec_mtp_state_norm"]),
                        (1, alloc_ids["draft.mtp.fc_hidden.w"], 0),
                        (2, scratch_aid, scratch_layout["spec_mtp_state_path"]),
                        (3, gp_fc_aid, gp_fc_off),
                    ],
                    barrier_before=0,
                )
            )
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_mtp_add_tok_state_bf16"],
                    ((H + 255) // 256, 1, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["spec_mtp_state_path"]),
                        (1, scratch_aid, scratch_layout["spec_mtp_tok_path"]),
                        (2, scratch_aid, scratch_layout["spec_mtp_streams"]),
                        (3, mtp_st_p_aid, mtp_st_p_off),
                    ],
                    barrier_before=2,
                )
            )
            _mtp_hc_mix(f"{lp}.hc_attn", scratch_layout["spec_draft_normed"], has_inject=True)
        else:
            ops.append(
                _dispatch_op(
                    pso_map["mtp_fuse_embed_hidden_bf16"],
                    ((H + 3) // 4, 1, 1),
                    (128, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["spec_mtp_emb"]),
                        (1, scratch_aid, scratch_layout["spec_mtp_cur_hidden"]),
                        (2, alloc_ids["draft.mtp.pre_fc_norm_embedding"], 0),
                        (3, alloc_ids["draft.mtp.pre_fc_norm_hidden"], 0),
                        (4, alloc_ids["draft.mtp.fc_embedding.w"], 0),
                        (5, alloc_ids["draft.mtp.fc_hidden.w"], 0),
                        (6, scratch_aid, scratch_layout["spec_draft_h"]),
                        (7, fuse_aid, fuse_off),
                    ],
                    barrier_before=2,
                )
            )
            # 2. mtp.layers.0 self-attention (QSA + sigmoid output gate over causal scratch KV[0..step])
            ops.append(
                _dispatch_op(
                    pso_map["rmsnorm_bf16"],
                    (1, 1, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["spec_draft_h"]),
                        (1, alloc_ids[f"{lp}.input_layernorm"], 0),
                        (2, scratch_aid, scratch_layout["spec_draft_normed"]),
                        (3, rms1_aid, rms1_off),
                    ],
                    barrier_before=2,
                )
            )
        kv_step_off = step * KV_dim * 2
        _gemv1(f"{lp}.q_proj.w", scratch_aid, scratch_layout["spec_draft_normed"], scratch_aid, scratch_layout["spec_draft_q"], Q_dim, H, barrier=2)
        _gemv1(f"{lp}.q_gate_proj.w", scratch_aid, scratch_layout["spec_draft_normed"], scratch_aid, scratch_layout["spec_draft_q_gate"], Q_dim, H, barrier=0)
        _gemv1(f"{lp}.k_proj.w", scratch_aid, scratch_layout["spec_draft_normed"], scratch_aid, scratch_layout["spec_draft_k"] + kv_step_off, KV_dim, H, barrier=0)
        _gemv1(f"{lp}.v_proj.w", scratch_aid, scratch_layout["spec_draft_normed"], scratch_aid, scratch_layout["spec_draft_v"] + kv_step_off, KV_dim, H, barrier=0)
        ops.append(
            _dispatch_op(
                pso_map["qk_rmsnorm_rope_bf16"],
                ((Hq + Hkv + 3) // 4, 1, 1),
                (128, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["spec_draft_q"]),
                    (1, scratch_aid, scratch_layout["spec_draft_k"] + kv_step_off),
                    (2, alloc_ids[f"{lp}.q_norm"], 0),
                    (3, alloc_ids[f"{lp}.k_norm"], 0),
                    (4, alloc_ids["abi.draft_k_positions"], 0),
                    (5, rope1_aid, rope1_off),
                ],
                barrier_before=2,
            )
        )
        sdpa_s_aid, sdpa_s_off = _p(
            f"mtp_sdpa_ring_1_{step + 1}_{Hq}_{Hkv}_{D}_{draft_window}_{num_state_rows}",
            _pack_qwen4_draft_ring_sdpa_params(
                nq=1,
                num_q_heads=Hq,
                num_kv_heads=Hkv,
                head_dim=D,
                window=draft_window,
                layer_idx=0,
                num_state_rows=num_state_rows,
                sm_scale=1.0 / math.sqrt(float(D)),
                nkv_blk=step + 1,
                has_output_gate=1,
            ),
        )
        ops.append(
            _dispatch_op(
                pso_map["qwen4_mtp_sdpa_ring_bf16"],
                (Hq, 1, 1),
                (32, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["spec_draft_q"]),
                    (1, scratch_aid, scratch_layout["spec_draft_k"]),
                    (2, scratch_aid, scratch_layout["spec_draft_v"]),
                    (3, alloc_ids["state.draft_kv_ring_k"], 0),
                    (4, alloc_ids["state.draft_kv_ring_v"], 0),
                    (5, alloc_ids["abi.spec_slot_ids"], 0),
                    (6, alloc_ids["abi.spec_base_positions"], 0),
                    (7, scratch_aid, scratch_layout["spec_draft_q_gate"]),
                    (8, scratch_aid, scratch_layout["spec_draft_attn_out"]),
                    (9, sdpa_s_aid, sdpa_s_off),
                ],
                barrier_before=2,
            )
        )
        _gemv1(f"{lp}.o_proj.w", scratch_aid, scratch_layout["spec_draft_attn_out"], scratch_aid, scratch_layout["spec_draft_o"], H, Q_dim, barrier=2)
        if use_real_mtp:
            if "qwen4_hc_combine_rmsnorm_bf16" in pso_map:
                _mtp_hc_combine_rmsnorm(scratch_layout["spec_draft_o"], f"{lp}.hc_mlp")
                _mtp_hc_mix(f"{lp}.hc_mlp", scratch_layout["spec_draft_normed"], has_inject=True, skip_rmsnorm=True)
            else:
                _mtp_hc_combine(scratch_layout["spec_draft_o"])
                _mtp_hc_mix(f"{lp}.hc_mlp", scratch_layout["spec_draft_normed"], has_inject=True)
        else:
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_residual_add_bf16"],
                    ((H + 255) // 256, 1, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["spec_draft_h"]),
                        (1, scratch_aid, scratch_layout["spec_draft_o"]),
                        (2, res1_aid, res1_off),
                    ],
                    barrier_before=2,
                )
            )

            # 3. mtp.layers.0 MoE + shared expert
            ops.append(
                _dispatch_op(
                    pso_map["rmsnorm_bf16"],
                    (1, 1, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["spec_draft_h"]),
                        (1, alloc_ids[f"{lp}.post_attention_layernorm"], 0),
                        (2, scratch_aid, scratch_layout["spec_draft_normed"]),
                        (3, rms1_aid, rms1_off),
                    ],
                    barrier_before=2,
                )
            )
        _gemv1(f"{lp}.router.w", scratch_aid, scratch_layout["spec_draft_normed"], scratch_aid, scratch_layout["router_logits"], E, H, out_bf16=False, barrier=2)
        _gemv1(f"{lp}.shared.gate.w", scratch_aid, scratch_layout["spec_draft_normed"], scratch_aid, scratch_layout["sh_gate_bf16"], I_sh, H, barrier=0)
        _gemv1(f"{lp}.shared.up.w", scratch_aid, scratch_layout["spec_draft_normed"], scratch_aid, scratch_layout["sh_up_bf16"], I_sh, H, barrier=0)
        _gemv1(f"{lp}.shared.expert_gate.w", scratch_aid, scratch_layout["spec_draft_normed"], scratch_aid, scratch_layout["sh_gate_scalar"], 1, H, out_bf16=False, barrier=0)
        ops.append(
            _dispatch_op(
                pso_map["router_topk_f32"],
                (1, 1, 1),
                (128, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["router_logits"]),
                    (1, zero_f32_aid, 0),
                    (2, scratch_aid, scratch_layout["moe_expert_ids"]),
                    (3, scratch_aid, scratch_layout["moe_expert_weights"]),
                    (4, rtopk1_aid, rtopk1_off),
                ],
                barrier_before=2,
            )
        )
        ops.append(
            _dispatch_op(
                pso_map["swiglu_bf16"],
                ((I_sh + 255) // 256, 1, 1),
                (256, 1, 1),
                [
                    (0, scratch_aid, scratch_layout["sh_gate_bf16"]),
                    (1, scratch_aid, scratch_layout["sh_up_bf16"]),
                    (2, scratch_aid, scratch_layout["sh_act_bf16"]),
                    (3, shsw1_aid, shsw1_off),
                ],
                barrier_before=0,
            )
        )
        _gemv1(f"{lp}.shared.down.w", scratch_aid, scratch_layout["sh_act_bf16"], scratch_aid, scratch_layout["sh_out_bf16"], H, I_sh, barrier=2)
        if (
            arm_name == "nvfp4"
            and (H % 16 == 0)
            and (I % 16 == 0)
            and "qwen4_moe_nvfp4_w13_swiglu_bf16" in pso_map
            and "qwen4_moe_nvfp4_w2_reduce_bf16" in pso_map
        ):
            gu_prefix = f"{lp}.moe.gate_up"
            dn_prefix = f"{lp}.moe.down"
            s_elems_h = align_up(H, 256)
            s_elems_i = align_up(I, 256)
            gu_s2_key = f"{gu_prefix}.s2"
            dn_s2_key = f"{dn_prefix}.s2"
            gu_has_s2 = 1 if gu_s2_key in alloc_ids else 0
            dn_has_s2 = 1 if dn_s2_key in alloc_ids else 0
            gu_s2_aid = alloc_ids[gu_s2_key] if gu_has_s2 else zero_f32_aid
            dn_s2_aid = alloc_ids[dn_s2_key] if dn_has_s2 else zero_f32_aid
            gu_gsc = float(nvfp4_global_scales.get(gu_prefix, 1.0))
            dn_gsc = float(nvfp4_global_scales.get(dn_prefix, 1.0))
            w13_p_aid, w13_p_off = _p(
                f"mtp_nv_w13_{gu_prefix}_1_{I}_{H}_{E}_{top_k}_{gu_has_s2}",
                _pack_qwen4_moe_fused_params(
                    m=1, n=I, k=H, a_stride=H, b_stride=s_elems_h, b_scale_stride=s_elems_h // 16,
                    c_stride=I, num_experts=E, top_k=top_k, global_scale=gu_gsc,
                    has_s2_table=gu_has_s2, flags=0,
                ),
            )
            w2_p_aid, w2_p_off = _p(
                f"mtp_nv_w2_{dn_prefix}_1_{H}_{I}_{E}_{top_k}_{dn_has_s2}_2",
                _pack_qwen4_moe_fused_params(
                    m=1, n=H, k=I, a_stride=I, b_stride=s_elems_i, b_scale_stride=s_elems_i // 16,
                    c_stride=H, num_experts=E, top_k=top_k, global_scale=dn_gsc,
                    has_s2_table=dn_has_s2, flags=2,
                ),
            )
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_moe_nvfp4_w13_swiglu_bf16"],
                    ((I + 3) // 4, top_k, 1),
                    (128, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["spec_draft_normed"]),
                        (1, alloc_ids[f"{gu_prefix}.w"], 0),
                        (2, alloc_ids[f"{gu_prefix}.s"], 0),
                        (3, gu_s2_aid, 0),
                        (4, scratch_aid, scratch_layout["moe_expert_ids"]),
                        (5, scratch_aid, scratch_layout["moe_group_meta"]),
                        (6, scratch_aid, scratch_layout["moe_act_bf16"]),
                        (7, w13_p_aid, w13_p_off),
                    ],
                    barrier_before=0,
                )
            )
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_moe_nvfp4_w2_reduce_bf16"],
                    ((H + 1) // 2, 1, 1),
                    (64, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["moe_act_bf16"]),
                        (1, alloc_ids[f"{dn_prefix}.w"], 0),
                        (2, alloc_ids[f"{dn_prefix}.s"], 0),
                        (3, dn_s2_aid, 0),
                        (4, scratch_aid, scratch_layout["moe_expert_ids"]),
                        (5, scratch_aid, scratch_layout["moe_expert_weights"]),
                        (6, scratch_aid, scratch_layout["moe_group_meta"]),
                        (7, scratch_aid, scratch_layout["sh_out_bf16"]),
                        (8, scratch_aid, scratch_layout["sh_gate_scalar"]),
                        (9, scratch_aid, scratch_layout["moe_out_bf16"]),
                        (10, w2_p_aid, w2_p_off),
                    ],
                    barrier_before=2,
                )
            )
        else:
            _emit_mtp_moe(f"{lp}.moe.gate_up", scratch_layout["spec_draft_normed"], "moe.fc1_row_map", scratch_layout["moe_gate_up_f32"], 2 * I, H)
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_swiglu_interleaved_f32_to_bf16"],
                    ((I + 255) // 256, top_k, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["moe_gate_up_f32"]),
                        (1, scratch_aid, scratch_layout["moe_act_bf16"]),
                        (2, moesw1_aid, moesw1_off),
                    ],
                    barrier_before=2,
                )
            )
            _emit_mtp_moe(f"{lp}.moe.down", scratch_layout["moe_act_bf16"], "moe.fc2_row_map", scratch_layout["moe_fc2_f32"], H, I)
            ops.append(
                _dispatch_op(
                    pso_map["fc2_scatter_add_bf16"],
                    ((H + 255) // 256, 1, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["moe_fc2_f32"]),
                        (1, scratch_aid, scratch_layout["moe_expert_weights"]),
                        (2, scratch_aid, scratch_layout["moe_expert_ids"]),
                        (3, zero_bf16_aid, 0),
                        (4, scratch_aid, scratch_layout["moe_out_bf16"]),
                        (5, fc2sc1_aid, fc2sc1_off),
                    ],
                    barrier_before=2,
                )
            )
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_add_shared_expert_bf16"],
                    ((H + 255) // 256, 1, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["moe_out_bf16"]),
                        (1, scratch_aid, scratch_layout["sh_out_bf16"]),
                        (2, scratch_aid, scratch_layout["sh_gate_scalar"]),
                        (3, shadd1_aid, shadd1_off),
                    ],
                    barrier_before=2,
                )
            )
        if use_real_mtp:
            if "qwen4_hc_combine_rmsnorm_bf16" in pso_map:
                _mtp_hc_combine_rmsnorm(scratch_layout["moe_out_bf16"], "draft.mtp.final_hc")
                if step + 1 < K_mtp:
                    ops.append(
                        _dispatch_op(
                            pso_map["qwen4_copy_bf16"],
                            ((mtp_state_elems + 255) // 256, 1, 1),
                            (256, 1, 1),
                            [
                                (0, scratch_aid, scratch_layout["spec_mtp_streams"]),
                                (1, scratch_aid, scratch_layout["spec_mtp_cur_hidden"]),
                                (2, cp_st_aid, cp_st_off),
                            ],
                            barrier_before=2,
                        )
                    )
                _mtp_hc_mix(
                    "draft.mtp.final_hc",
                    scratch_layout["spec_draft_normed"],
                    has_inject=False,
                    skip_rmsnorm=True,
                    barrier=0 if (step + 1 < K_mtp) else 2,
                )
            else:
                _mtp_hc_combine(scratch_layout["moe_out_bf16"])
                if step + 1 < K_mtp:
                    ops.append(
                        _dispatch_op(
                            pso_map["qwen4_copy_bf16"],
                            ((mtp_state_elems + 255) // 256, 1, 1),
                            (256, 1, 1),
                            [
                                (0, scratch_aid, scratch_layout["spec_mtp_streams"]),
                                (1, scratch_aid, scratch_layout["spec_mtp_cur_hidden"]),
                                (2, cp_st_aid, cp_st_off),
                            ],
                            barrier_before=2,
                        )
                    )
                _mtp_hc_mix("draft.mtp.final_hc", scratch_layout["spec_draft_normed"], has_inject=False)
        else:
            ops.append(
                _dispatch_op(
                    pso_map["qwen4_residual_add_bf16"],
                    ((H + 255) // 256, 1, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["spec_draft_h"]),
                        (1, scratch_aid, scratch_layout["moe_out_bf16"]),
                        (2, res1_aid, res1_off),
                    ],
                    barrier_before=2,
                )
            )

            # Save hidden for next recursive MTP step, then final_norm -> lm_head -> argmax -> draft_tokens[step]
            if step + 1 < K_mtp:
                ops.append(
                    _dispatch_op(
                        pso_map["qwen4_copy_bf16"],
                        ((H + 255) // 256, 1, 1),
                        (256, 1, 1),
                        [
                            (0, scratch_aid, scratch_layout["spec_draft_h"]),
                            (1, scratch_aid, scratch_layout["spec_mtp_cur_hidden"]),
                            (2, res1_aid, res1_off),
                        ],
                        barrier_before=2,
                    )
                )
            ops.append(
                _dispatch_op(
                    pso_map["rmsnorm_bf16"],
                    (1, 1, 1),
                    (256, 1, 1),
                    [
                        (0, scratch_aid, scratch_layout["spec_draft_h"]),
                        (1, alloc_ids["draft.mtp.final_norm"], 0),
                        (2, scratch_aid, scratch_layout["spec_draft_normed"]),
                        (3, rms1_aid, rms1_off),
                    ],
                    barrier_before=2,
                )
            )
        _gemv1(lm_w_key, scratch_aid, scratch_layout["spec_draft_normed"], alloc_ids["abi.logits_out"], 0, V, H, out_bf16=False, barrier=2)
        arg_aid, arg_off = _p(
            f"mtp_argmax_{step}_{V}",
            _pack_qwen4_spec_argmax_params(num_rows=1, vocab_size=V, dst_offset=step, update_mtp_next=1),
        )
        ops.append(
            _dispatch_op(
                pso_map["qwen4_spec_argmax_draft_f32"],
                (1, 1, 1),
                (256, 1, 1),
                [
                    (0, alloc_ids["abi.logits_out"], 0),
                    (1, alloc_ids["abi.spec_draft_tokens"], 0),
                    (2, alloc_ids["abi.spec_draft_probs"], 0),
                    (3, alloc_ids["abi.draft_block_tokens"], 0),
                    (4, alloc_ids["abi.draft_k_positions"], 0),
                    (5, arg_aid, arg_off),
                ],
                barrier_before=2,
            )
        )
    return ops


def _pack_nvfp4_3d_per_expert(
    arr: np.ndarray,
    *,
    per_row_parity_s2: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack 3D ``[E, N, K]`` FP32/FP64 slab into NVFP4 with exact per-expert FP32 ``weight_scale_2``."""
    w = np.asarray(arr, dtype=np.float64)
    e_cnt, n_out, k_in = w.shape
    s_elems = align_up(k_in, 256)
    scale_stride = s_elems // 16
    packed = np.zeros((e_cnt, n_out, s_elems // 2), dtype=np.uint8)
    scales = np.zeros((e_cnt, n_out, scale_stride), dtype=np.uint8)
    s2 = np.zeros((e_cnt, 2) if per_row_parity_s2 else (e_cnt,), dtype=np.float32)

    def _pack_slice(sub: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        amax = float(np.max(np.abs(sub)))
        if amax == 0.0:
            return (
                np.zeros((sub.shape[0], s_elems // 2), dtype=np.uint8),
                np.zeros((sub.shape[0], scale_stride), dtype=np.uint8),
                0.0,
            )
        gsc = float(np.float32(amax / (6.0 * 448.0))) or (amax / (6.0 * 448.0))
        padded = np.zeros((sub.shape[0], s_elems), dtype=np.float64)
        padded[:, :k_in] = sub
        blocks = padded.reshape(sub.shape[0], scale_stride, 16)
        blk_amax = np.max(np.abs(blocks), axis=-1)
        sc_u8 = quantize_fp8_e4m3(blk_amax / (6.0 * gsc))
        if s_elems > k_in:
            sc_u8[:, k_in // 16 :] = np.uint8(0)
        sc_f64 = dequantize_fp8_e4m3(sc_u8) * gsc
        safe_s = np.where(sc_f64 > 0.0, sc_f64, 1.0)[..., None]
        codes = quantize_fp4_e2m1(np.where(sc_f64[..., None] > 0.0, blocks / safe_s, 0.0)).reshape(
            sub.shape[0], s_elems
        )
        if s_elems > k_in:
            codes[:, k_in:] = np.uint8(0)
        p_u8 = np.ascontiguousarray(
            (codes[:, 0::2] & np.uint8(0x0F)) | ((codes[:, 1::2] & np.uint8(0x0F)) << np.uint8(4)),
            dtype=np.uint8,
        )
        return p_u8, np.ascontiguousarray(sc_u8, dtype=np.uint8), gsc

    for e in range(e_cnt):
        if per_row_parity_s2:
            gp, gs, gs2 = _pack_slice(w[e, 0::2, :])
            up, us, us2 = _pack_slice(w[e, 1::2, :])
            packed[e, 0::2, :] = gp
            packed[e, 1::2, :] = up
            scales[e, 0::2, :] = gs
            scales[e, 1::2, :] = us
            s2[e, 0] = np.float32(gs2)
            s2[e, 1] = np.float32(us2)
        else:
            ep, es, es2 = _pack_slice(w[e])
            packed[e] = ep
            scales[e] = es
            s2[e] = np.float32(es2)
    return packed, scales, s2


def _split_head_interleaved_q_proj_bf16(
    q_t: torch.Tensor,
    *,
    num_q_heads: int,
    head_dim: int,
    hidden_size: int,
) -> tuple[bytes, bytes]:
    """Split real Qwen4 QSA ``q_proj [Hq * 2 * D, H]`` into head-interleaved ``q`` and ``gate`` BF16 bytes."""
    q_dim = num_q_heads * head_dim
    if q_t.dtype == torch.bfloat16:
        q_u16 = q_t.contiguous().view(torch.uint16).cpu().numpy()
    else:
        q_u16 = f32_to_bf16_u16(q_t.detach().cpu().float().numpy())
    if q_u16.shape[0] == 2 * q_dim:
        q_view = q_u16.reshape(num_q_heads, 2 * head_dim, hidden_size)
        q_part = np.ascontiguousarray(q_view[:, :head_dim, :].reshape(q_dim, hidden_size)).tobytes()
        g_part = np.ascontiguousarray(q_view[:, head_dim:, :].reshape(q_dim, hidden_size)).tobytes()
    else:
        q_part = np.ascontiguousarray(q_u16[:q_dim]).tobytes()
        g_part = bytes(q_dim * hidden_size * 2)
    return q_part, g_part


def _split_head_interleaved_q_proj_mxfp8(
    q_w_u8: np.ndarray,
    q_s_u8: np.ndarray,
    *,
    num_q_heads: int,
    head_dim: int,
    hidden_size: int,
) -> tuple[bytes, bytes, bytes, bytes]:
    """Losslessly split MXFP8 QSA ``q_proj [Hq*2*D, H]`` + ``weight_scale [Hq*2*D, H//32]`` head-interleaved."""
    q_dim = num_q_heads * head_dim
    s_cols = q_s_u8.shape[-1]
    if q_w_u8.shape[0] == 2 * q_dim:
        w_view = q_w_u8.reshape(num_q_heads, 2 * head_dim, hidden_size)
        s_view = q_s_u8.reshape(num_q_heads, 2 * head_dim, s_cols)
        q_w = np.ascontiguousarray(w_view[:, :head_dim, :].reshape(q_dim, hidden_size)).tobytes()
        g_w = np.ascontiguousarray(w_view[:, head_dim:, :].reshape(q_dim, hidden_size)).tobytes()
        q_s = np.ascontiguousarray(s_view[:, :head_dim, :].reshape(q_dim, s_cols)).tobytes()
        g_s = np.ascontiguousarray(s_view[:, head_dim:, :].reshape(q_dim, s_cols)).tobytes()
    else:
        q_w = np.ascontiguousarray(q_w_u8[:q_dim]).tobytes()
        q_s = np.ascontiguousarray(q_s_u8[:q_dim]).tobytes()
        g_w = bytes(q_dim * hidden_size)
        g_s = bytes(q_dim * s_cols)
    return q_w, q_s, g_w, g_s


def _stream_real_qwen4_nvfp4_weights(
    *,
    checkpoint_dir: Path,
    cfg: Qwen4MoeConfig,
    add_persistent_fn: Any,
    nvfp4_global_scales: dict[str, float],
    ple_storage: str,
    ple_sidecar_dir: Path,
    speculative_method: str,
    draft_checkpoint_dir: Path | None,
) -> tuple[int, int, int, float, bool, str, str | None, _DFlash2DraftMeta | None, _MtpDraftMeta | None]:
    """Stream real ``nvidia/Qwen4-35B-A3B-NVFP4`` weights cleanly without expanding BF16 experts.

    - Uses ``safe_open(..., framework='pt', device='cpu')`` + ``.view(torch.uint8)`` for ``F8_E4M3``/``U8``
      tensors (zero ``framework='numpy'`` FP8 crashes and bounded host RAM).
    - Preserves exact 4-stream dynamic HyperConnection weights, exact GDN ``conv1d``/``A_log``/``dt_bias``/``norm``,
      head-interleaved QSA ``q_proj`` Q+gate + Gemma ``1+w`` norms, per-expert NVFP4 ``weight_scale_2``
      (never median!), Layer-1 PLE weights (UMA NVFP4/FP8 active or SSD sidecar), and exact built-in ``mtp.*`` / external ``DFlash2``.
    """
    idx = json.loads((checkpoint_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap: dict[str, str] = idx["weight_map"]
    shard_cms: dict[str, Any] = {}
    shard_handles: dict[str, Any] = {}
    total_weight_bytes = 0
    weight_bytes_per_step = 0
    ple_rows = 0
    ple_weight_scale = 0.0
    ple_active = False
    ple_format = "none"
    ple_sidecar_path: str | None = None

    def _get_handle(shard_name: str) -> Any:
        if shard_name not in shard_handles:
            cm = safe_open(checkpoint_dir / shard_name, framework="pt", device="cpu")
            shard_cms[shard_name] = cm
            shard_handles[shard_name] = cm.__enter__()
        return shard_handles[shard_name]

    def _get_pt(key: str) -> torch.Tensor:
        return _get_handle(wmap[key]).get_tensor(key)

    def _get_u8_arr(key: str) -> np.ndarray:
        t = _get_pt(key)
        return np.ascontiguousarray(t.contiguous().view(torch.uint8).cpu().numpy(), dtype=np.uint8)

    def _get_bf16_raw(key: str) -> bytes:
        t = _get_pt(key)
        if t.dtype == torch.bfloat16:
            return t.contiguous().view(torch.uint16).cpu().numpy().tobytes()
        return f32_to_bf16_u16(t.detach().cpu().float().numpy()).tobytes()

    def _get_f32_arr(key: str) -> np.ndarray:
        return _get_pt(key).detach().cpu().float().numpy()

    def _get_i64_arr(key: str) -> np.ndarray:
        return _get_pt(key).detach().cpu().to(torch.int64).numpy()

    def _put_raw(dst: str, raw: bytes | bytearray, *, active_step: bool = True) -> int:
        nonlocal total_weight_bytes, weight_bytes_per_step
        add_persistent_fn(dst, raw)
        total_weight_bytes += len(raw)
        if active_step:
            weight_bytes_per_step += len(raw)
        return len(raw)

    def _put_bf16(dst: str, src: str, *, active_step: bool = True) -> int:
        return _put_raw(dst, _get_bf16_raw(src), active_step=active_step)

    def _put_linear_auto(dst_prefix: str, src_prefix: str, *, active_step: bool = True) -> int:
        """Stream a linear projection natively in MXFP8 (`weight` + `weight_scale`, group=32) or BF16."""
        w_src = f"{src_prefix}.weight"
        s_src = f"{src_prefix}.weight_scale"
        s2_src = f"{src_prefix}.weight_scale_2"
        if s_src in wmap and s2_src not in wmap:
            n_w = _put_raw(f"{dst_prefix}.w", _get_u8_arr(w_src).tobytes(), active_step=active_step)
            n_s = _put_raw(f"{dst_prefix}.s", _get_u8_arr(s_src).tobytes(), active_step=active_step)
            return n_w + n_s
        return _put_bf16(f"{dst_prefix}.w", w_src, active_step=active_step)

    def _put_f32_bytes(dst: str, arr: np.ndarray, *, active_step: bool = True) -> int:
        raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        return _put_raw(dst, raw, active_step=active_step)

    def _put_hc(dst_prefix: str, src_prefix: str, *, has_inject: bool, active_step: bool = True) -> None:
        # Gemma zero-centered RMSNorm: store FP32 (1.0 + hc_norm.weight) directly!
        hc_gain = 1.0 + _get_f32_arr(f"{src_prefix}.hc_norm.weight")
        _put_f32_bytes(f"{dst_prefix}.hc_norm", hc_gain, active_step=active_step)
        _put_linear_auto(f"{dst_prefix}.down", f"{src_prefix}.input_mix_weight_down", active_step=active_step)
        _put_linear_auto(f"{dst_prefix}.up", f"{src_prefix}.input_mix_weight_up", active_step=active_step)
        if has_inject:
            _put_linear_auto(f"{dst_prefix}.inject", f"{src_prefix}.block_inject_weight", active_step=active_step)

    try:
        # 1. Embeddings & LM head (auto-detects MXFP8 lm_head on QAD checkpoints!)
        _put_bf16("embed_tokens.w", "model.language_model.embed_tokens.weight", active_step=False)
        if not cfg.tie_word_embeddings:
            _put_linear_auto("lm_head", "lm_head", active_step=True)

        # 2. Layer-1 PLE (`layers.1.ple.*`) + 128 shards (auto-detects NVFP4 vs FP8 PLE!)
        ple_prefix = f"model.language_model.layers.{cfg.ple_layer_index}.ple"
        ple_keys = sorted(
            (
                k
                for k in wmap
                if k.startswith(f"{ple_prefix}.ple_embedding.ngram_embedding.shard_") and k.endswith(".weight")
            ),
            key=lambda s: int(s.rsplit("shard_", 1)[1].split(".", 1)[0]),
        )
        if f"{ple_prefix}.key_proj.weight" in wmap:
            ple_is_nvfp4 = bool(ple_keys and f"{ple_keys[0][:-7]}.weight_scale" in wmap)
            if ple_keys:
                ple_format = "nvfp4" if ple_is_nvfp4 else "fp8_e4m3"
            ws_key = (
                f"{ple_prefix}.ple_embedding.ngram_embedding.weight_scale_2"
                if ple_is_nvfp4
                else f"{ple_prefix}.ple_embedding.ngram_embedding.weight_scale"
            )
            ple_weight_scale = float(_get_f32_arr(ws_key).reshape(())) if ws_key in wmap else 1.0
            ple_mult = _get_i64_arr(f"{ple_prefix}.ple_embedding.layer_multipliers")
            ple_vs = _get_i64_arr(f"{ple_prefix}.ple_embedding.ngram_heads_vocab_sizes")
            ple_off = _get_i64_arr(f"{ple_prefix}.ple_embedding.ngram_heads_offsets")

            if ple_keys and ple_storage == "ssd":
                ple_sidecar_dir.mkdir(parents=True, exist_ok=True)
                sidecar_bin = ple_sidecar_dir / "ple_ssd_sidecar.bin"
                scales_bin = ple_sidecar_dir / "ple_ssd_scales.bin"
                shard_meta: list[dict[str, Any]] = []
                cur_off = 0
                cur_s_off = 0
                total_rows_ssd = 0
                with sidecar_bin.open("wb") as fout:
                    sfout = scales_bin.open("wb") if ple_is_nvfp4 else None
                    try:
                        for pk in ple_keys:
                            arr = _get_u8_arr(pk)
                            raw = arr.tobytes()
                            fout.write(raw)
                            entry: dict[str, Any] = {
                                "key": pk,
                                "offset": cur_off,
                                "nbytes": len(raw),
                                "shape": list(arr.shape),
                                "dtype": "nvfp4" if ple_is_nvfp4 else "fp8_e4m3",
                            }
                            if ple_is_nvfp4 and sfout is not None:
                                sk = f"{pk[:-7]}.weight_scale"
                                s_arr = _get_u8_arr(sk)
                                s_raw = s_arr.tobytes()
                                sfout.write(s_raw)
                                entry["scale_key"] = sk
                                entry["scale_offset"] = cur_s_off
                                entry["scale_nbytes"] = len(s_raw)
                                entry["scale_shape"] = list(s_arr.shape)
                                cur_s_off += len(s_raw)
                                del s_arr, s_raw
                            shard_meta.append(entry)
                            total_rows_ssd += int(arr.shape[0])
                            cur_off += len(raw)
                            del arr, raw
                    finally:
                        if sfout is not None:
                            sfout.close()
                manifest_obj: dict[str, Any] = {
                    "storage": "ssd",
                    "format": "nvfp4" if ple_is_nvfp4 else "fp8_e4m3",
                    "shard_count": len(shard_meta),
                    "total_rows": total_rows_ssd,
                    "total_bytes": cur_off,
                    "weight_scale": ple_weight_scale,
                    "layer_multipliers": [int(x) for x in ple_mult.tolist()],
                    "ngram_heads_vocab_sizes": [int(x) for x in ple_vs.tolist()],
                    "ngram_heads_offsets": [int(x) for x in ple_off.tolist()],
                    "shards": shard_meta,
                }
                if ple_is_nvfp4:
                    manifest_obj["weight_scale_2"] = ple_weight_scale
                    manifest_obj["scales_file"] = str(scales_bin)
                    manifest_obj["scales_total_bytes"] = cur_s_off
                manifest_path = ple_sidecar_dir / "ple_ssd_manifest.json"
                manifest_path.write_text(json.dumps(manifest_obj, indent=2), encoding="utf-8")
                if hasattr(crucible, "release_page_cache"):
                    pc_paths = [str(sidecar_bin)]
                    if ple_is_nvfp4 and scales_bin.exists():
                        pc_paths.append(str(scales_bin))
                    crucible.release_page_cache(pc_paths)
                ple_sidecar_path = str(sidecar_bin)
                ple_rows = 0
                ple_active = False
            elif ple_keys and ple_storage == "uma":
                # UMA-resident PLE (supports BOTH NVFP4 and FP8 E4M3 checkpoints with single-buffer streaming!)
                _put_linear_auto("ple.key_proj", f"{ple_prefix}.key_proj", active_step=True)
                _put_linear_auto("ple.value_proj", f"{ple_prefix}.value_proj", active_step=True)
                conv_t = _get_pt(f"{ple_prefix}.conv1d.weight").squeeze(1)
                conv_raw = (
                    conv_t.contiguous().view(torch.uint16).cpu().numpy().tobytes()
                    if conv_t.dtype == torch.bfloat16
                    else f32_to_bf16_u16(conv_t.detach().cpu().float().numpy()).tobytes()
                )
                del conv_t
                _put_raw("ple.conv1d.w", conv_raw, active_step=True)
                del conv_raw
                _put_f32_bytes("ple.norm_key", 1.0 + _get_f32_arr(f"{ple_prefix}.norm_key.weight"), active_step=True)
                _put_f32_bytes("ple.norm_query", 1.0 + _get_f32_arr(f"{ple_prefix}.norm_query.weight"), active_step=True)
                _put_f32_bytes("ple.norm_conv", 1.0 + _get_f32_arr(f"{ple_prefix}.norm_conv.weight"), active_step=True)
                _put_raw("ple.multipliers", np.ascontiguousarray(ple_mult, dtype=np.int64).tobytes(), active_step=False)
                _put_raw("ple.vocab_sizes", np.ascontiguousarray(ple_vs, dtype=np.int64).tobytes(), active_step=False)
                _put_raw("ple.offsets", np.ascontiguousarray(ple_off, dtype=np.int64).tobytes(), active_step=False)

                # Metadata-only pass via safetensors header slices (zero tensor allocation) to pre-allocate
                # ONE 16 KiB-aligned bytearray per buffer (avoids 2x-3x 10 GiB Python copies / swap!).
                total_rows_uma = 0
                total_w_bytes = 0
                total_s_bytes = 0
                ple_shard_files: set[str] = set()
                for pk in ple_keys:
                    sname = wmap[pk]
                    ple_shard_files.add(sname)
                    w_shape = _get_handle(sname).get_slice(pk).get_shape()
                    total_rows_uma += int(w_shape[0])
                    total_w_bytes += int(w_shape[0]) * int(w_shape[1])
                    if ple_is_nvfp4:
                        sk = f"{pk[:-7]}.weight_scale"
                        s_sname = wmap[sk]
                        ple_shard_files.add(s_sname)
                        s_shape = _get_handle(s_sname).get_slice(sk).get_shape()
                        total_s_bytes += int(s_shape[0]) * int(s_shape[1])

                table_aligned = align_up(max(total_w_bytes, 1), INGOT_PAGE_ALIGN_BYTES)
                table_buf = bytearray(table_aligned)
                table_mv = memoryview(table_buf)
                scales_buf: bytearray | None = None
                scales_mv: memoryview | None = None
                if ple_is_nvfp4:
                    scales_aligned = align_up(max(total_s_bytes, 1), INGOT_PAGE_ALIGN_BYTES)
                    scales_buf = bytearray(scales_aligned)
                    scales_mv = memoryview(scales_buf)

                t_off = 0
                s_off = 0
                try:
                    for pk in ple_keys:
                        t = _get_pt(pk)
                        arr = t.contiguous().view(torch.uint8).cpu().numpy()
                        nbytes = int(arr.nbytes)
                        table_mv[t_off : t_off + nbytes] = memoryview(arr).cast("B")
                        t_off += nbytes
                        del t, arr
                        if ple_is_nvfp4 and scales_mv is not None:
                            sk = f"{pk[:-7]}.weight_scale"
                            st = _get_pt(sk)
                            s_arr = st.contiguous().view(torch.uint8).cpu().numpy()
                            s_nbytes = int(s_arr.nbytes)
                            scales_mv[s_off : s_off + s_nbytes] = memoryview(s_arr).cast("B")
                            s_off += s_nbytes
                            del st, s_arr
                finally:
                    table_mv.release()
                    if scales_mv is not None:
                        scales_mv.release()
                del table_mv, scales_mv

                # Release read-side OS page cache for the PLE source shard files immediately.
                for sname in sorted(ple_shard_files):
                    cm = shard_cms.pop(sname, None)
                    shard_handles.pop(sname, None)
                    if cm is not None:
                        try:
                            cm.__exit__(None, None, None)
                        except Exception:
                            pass
                if hasattr(crucible, "release_page_cache") and ple_shard_files:
                    crucible.release_page_cache([str(checkpoint_dir / sname) for sname in sorted(ple_shard_files)])

                ple_rows = total_rows_uma
                if ple_is_nvfp4 and scales_buf is not None:
                    _put_raw("ple.table_nvfp4", table_buf, active_step=False)
                    _put_raw("ple.scales_nvfp4", scales_buf, active_step=False)
                else:
                    _put_raw("ple.table_fp8", table_buf, active_step=False)
                del table_buf, scales_buf
                ple_active = True

        # 3. Stream all 40 layers (30 GDN + 10 QSA + dynamic 4-stream HC + 256 native NVFP4 experts)
        H = cfg.hidden_size
        E = cfg.num_local_experts
        I = cfg.intermediate_size
        Hq = cfg.num_attention_heads
        D = cfg.head_dim

        def _stream_per_expert_nvfp4_slab(dst_prefix: str, src_experts_prefix: str, *, active_step: bool = True) -> None:
            nonlocal total_weight_bytes, weight_bytes_per_step
            s_h = align_up(H, 256)
            s_i = align_up(I, 256)
            gu_p = np.zeros((E, 2 * I, s_h // 2), dtype=np.uint8)
            gu_s = np.zeros((E, 2 * I, s_h // 16), dtype=np.uint8)
            gu_s2 = np.zeros((E, 2), dtype=np.float32)
            dn_p = np.zeros((E, H, s_i // 2), dtype=np.uint8)
            dn_s = np.zeros((E, H, s_i // 16), dtype=np.uint8)
            dn_s2 = np.zeros((E,), dtype=np.float32)

            for e in range(E):
                ep = f"{src_experts_prefix}.{e}"
                gp_u8, gs_u8 = _pad_nvfp4_rows_u8(
                    _get_u8_arr(f"{ep}.gate_proj.weight"),
                    _get_u8_arr(f"{ep}.gate_proj.weight_scale"),
                    H,
                )
                up_u8, us_u8 = _pad_nvfp4_rows_u8(
                    _get_u8_arr(f"{ep}.up_proj.weight"),
                    _get_u8_arr(f"{ep}.up_proj.weight_scale"),
                    H,
                )
                gu_p[e, 0::2, :] = gp_u8
                gu_p[e, 1::2, :] = up_u8
                gu_s[e, 0::2, :] = gs_u8
                gu_s[e, 1::2, :] = us_u8
                gu_s2[e, 0] = float(_get_f32_arr(f"{ep}.gate_proj.weight_scale_2").reshape(()))
                gu_s2[e, 1] = float(_get_f32_arr(f"{ep}.up_proj.weight_scale_2").reshape(()))

                dp_u8, ds_u8 = _pad_nvfp4_rows_u8(
                    _get_u8_arr(f"{ep}.down_proj.weight"),
                    _get_u8_arr(f"{ep}.down_proj.weight_scale"),
                    I,
                )
                dn_p[e] = dp_u8
                dn_s[e] = ds_u8
                dn_s2[e] = float(_get_f32_arr(f"{ep}.down_proj.weight_scale_2").reshape(()))

            gu_w_b = gu_p.tobytes()
            gu_s_b = gu_s.tobytes()
            gu_s2_b = gu_s2.tobytes()
            dn_w_b = dn_p.tobytes()
            dn_s_b = dn_s.tobytes()
            dn_s2_b = dn_s2.tobytes()
            add_persistent_fn(f"{dst_prefix}.gate_up.w", gu_w_b)
            add_persistent_fn(f"{dst_prefix}.gate_up.s", gu_s_b)
            add_persistent_fn(f"{dst_prefix}.gate_up.s2", gu_s2_b)
            add_persistent_fn(f"{dst_prefix}.down.w", dn_w_b)
            add_persistent_fn(f"{dst_prefix}.down.s", dn_s_b)
            add_persistent_fn(f"{dst_prefix}.down.s2", dn_s2_b)
            nvfp4_global_scales[f"{dst_prefix}.gate_up"] = 1.0
            nvfp4_global_scales[f"{dst_prefix}.down"] = 1.0

            layer_exp_bytes = len(gu_w_b) + len(gu_s_b) + len(gu_s2_b) + len(dn_w_b) + len(dn_s_b) + len(dn_s2_b)
            total_weight_bytes += layer_exp_bytes
            if active_step:
                weight_bytes_per_step += (layer_exp_bytes // E) * cfg.num_experts_per_tok
            del gu_p, gu_s, gu_s2, dn_p, dn_s, dn_s2, gu_w_b, gu_s_b, gu_s2_b, dn_w_b, dn_s_b, dn_s2_b
            gc.collect()

        for l in range(cfg.num_hidden_layers):
            lp = f"L{l}"
            sp = f"model.language_model.layers.{l}"

            # Exact 4-stream Dynamic HyperConnection (attn + mlp)
            _put_hc(f"{lp}.hc_attn", f"{sp}.attn_hyper_connection", has_inject=True)
            _put_hc(f"{lp}.hc_mlp", f"{sp}.mlp_hyper_connection", has_inject=True)

            if cfg.is_gdn_layer(l):
                _put_linear_auto(f"{lp}.gdn.qkv_proj", f"{sp}.linear_attn.in_proj_qkv")
                _put_linear_auto(f"{lp}.gdn.z_proj", f"{sp}.linear_attn.in_proj_z")
                _put_linear_auto(f"{lp}.gdn.a_proj", f"{sp}.linear_attn.in_proj_a")
                _put_linear_auto(f"{lp}.gdn.b_proj", f"{sp}.linear_attn.in_proj_b")
                _put_linear_auto(f"{lp}.gdn.out_proj", f"{sp}.linear_attn.out_proj")
                conv_t = _get_pt(f"{sp}.linear_attn.conv1d.weight").squeeze(1)  # [8192, 4]
                conv_raw = (
                    conv_t.contiguous().view(torch.uint16).cpu().numpy().tobytes()
                    if conv_t.dtype == torch.bfloat16
                    else f32_to_bf16_u16(conv_t.detach().cpu().float().numpy()).tobytes()
                )
                _put_raw(f"{lp}.gdn.conv1d.w", conv_raw)
                _put_f32_bytes(f"{lp}.gdn.a_log", _get_f32_arr(f"{sp}.linear_attn.A_log"))
                _put_f32_bytes(f"{lp}.gdn.dt_bias", _get_f32_arr(f"{sp}.linear_attn.dt_bias"))
                # Plain standard RMSNorm weight on linear_attn.norm (NOT 1+w!)
                _put_f32_bytes(f"{lp}.gdn.norm", _get_f32_arr(f"{sp}.linear_attn.norm.weight"))
            else:
                # Real QSA q_proj is [Hq * 2 * D, H] HEAD-INTERLEAVED (supports both MXFP8 & BF16!)
                qp_src = f"{sp}.self_attn.q_proj"
                if f"{qp_src}.weight_scale" in wmap and f"{qp_src}.weight_scale_2" not in wmap:
                    q_w, q_s, g_w, g_s = _split_head_interleaved_q_proj_mxfp8(
                        _get_u8_arr(f"{qp_src}.weight"),
                        _get_u8_arr(f"{qp_src}.weight_scale"),
                        num_q_heads=Hq,
                        head_dim=D,
                        hidden_size=H,
                    )
                    _put_raw(f"{lp}.qsa.q_proj.w", q_w)
                    _put_raw(f"{lp}.qsa.q_proj.s", q_s)
                    _put_raw(f"{lp}.qsa.q_gate_proj.w", g_w)
                    _put_raw(f"{lp}.qsa.q_gate_proj.s", g_s)
                else:
                    q_part, g_part = _split_head_interleaved_q_proj_bf16(
                        _get_pt(f"{qp_src}.weight"),
                        num_q_heads=Hq,
                        head_dim=D,
                        hidden_size=H,
                    )
                    _put_raw(f"{lp}.qsa.q_proj.w", q_part)
                    _put_raw(f"{lp}.qsa.q_gate_proj.w", g_part)
                _put_linear_auto(f"{lp}.qsa.k_proj", f"{sp}.self_attn.k_proj")
                _put_linear_auto(f"{lp}.qsa.v_proj", f"{sp}.self_attn.v_proj")
                _put_linear_auto(f"{lp}.qsa.o_proj", f"{sp}.self_attn.o_proj")
                # Gemma zero-centered RMSNorm on q_norm & k_norm: store (1.0 + w) FP32!
                _put_f32_bytes(f"{lp}.qsa.q_norm", 1.0 + _get_f32_arr(f"{sp}.self_attn.q_norm.weight"))
                _put_f32_bytes(f"{lp}.qsa.k_norm", 1.0 + _get_f32_arr(f"{sp}.self_attn.k_norm.weight"))

            # Router + shared expert (auto-detects MXFP8 shared expert on QAD!)
            _put_linear_auto(f"{lp}.router", f"{sp}.mlp.gate")
            _put_linear_auto(f"{lp}.shared.gate", f"{sp}.mlp.shared_expert.gate_proj")
            _put_linear_auto(f"{lp}.shared.up", f"{sp}.mlp.shared_expert.up_proj")
            _put_linear_auto(f"{lp}.shared.down", f"{sp}.mlp.shared_expert.down_proj")
            _put_linear_auto(f"{lp}.shared.expert_gate", f"{sp}.mlp.shared_expert_gate")

            # Stream all 256 routed experts natively in packed NVFP4 with EXACT per-expert FP32 weight_scale_2!
            _stream_per_expert_nvfp4_slab(f"{lp}.moe", f"{sp}.mlp.experts", active_step=True)

        # Final dynamic hyper_connection_mixer (NO extra final_norm!)
        _put_hc("final_hc", "model.language_model.hyper_connection_mixer", has_inject=False)

        # 4. Optional built-in mtp.* or external RadixArk/Qwen4-35B-A3B-Dflash2 draft weights
        df_meta: _DFlash2DraftMeta | None = None
        mtp_meta: _MtpDraftMeta | None = None
        if speculative_method == "mtp":
            # Exact Gemma 1+w pre_fc norms (embedding [H], flattened 4-stream hidden [4*H])
            _put_f32_bytes(
                "draft.mtp.pre_fc_norm_embedding",
                1.0 + _get_f32_arr("mtp.pre_fc_norm_embedding.weight"),
                active_step=False,
            )
            _put_f32_bytes(
                "draft.mtp.pre_fc_norm_hidden",
                1.0 + _get_f32_arr("mtp.pre_fc_norm_hidden.weight"),
                active_step=False,
            )
            _put_linear_auto("draft.mtp.fc_embedding", "mtp.fc_embedding", active_step=False)
            _put_linear_auto("draft.mtp.fc_hidden", "mtp.fc_hidden", active_step=False)

            mlp0 = "mtp.layers.0"
            _put_hc("draft.mtp.L0.hc_attn", f"{mlp0}.attn_hyper_connection", has_inject=True, active_step=False)
            _put_hc("draft.mtp.L0.hc_mlp", f"{mlp0}.mlp_hyper_connection", has_inject=True, active_step=False)
            _put_hc("draft.mtp.final_hc", "mtp.hyper_connection_mixer", has_inject=False, active_step=False)

            mqp_src = f"{mlp0}.self_attn.q_proj"
            if f"{mqp_src}.weight_scale" in wmap and f"{mqp_src}.weight_scale_2" not in wmap:
                q_w, q_s, g_w, g_s = _split_head_interleaved_q_proj_mxfp8(
                    _get_u8_arr(f"{mqp_src}.weight"),
                    _get_u8_arr(f"{mqp_src}.weight_scale"),
                    num_q_heads=Hq,
                    head_dim=D,
                    hidden_size=H,
                )
                _put_raw("draft.mtp.L0.q_proj.w", q_w, active_step=False)
                _put_raw("draft.mtp.L0.q_proj.s", q_s, active_step=False)
                _put_raw("draft.mtp.L0.q_gate_proj.w", g_w, active_step=False)
                _put_raw("draft.mtp.L0.q_gate_proj.s", g_s, active_step=False)
            else:
                q_part, g_part = _split_head_interleaved_q_proj_bf16(
                    _get_pt(f"{mqp_src}.weight"),
                    num_q_heads=Hq,
                    head_dim=D,
                    hidden_size=H,
                )
                _put_raw("draft.mtp.L0.q_proj.w", q_part, active_step=False)
                _put_raw("draft.mtp.L0.q_gate_proj.w", g_part, active_step=False)
            _put_linear_auto("draft.mtp.L0.k_proj", f"{mlp0}.self_attn.k_proj", active_step=False)
            _put_linear_auto("draft.mtp.L0.v_proj", f"{mlp0}.self_attn.v_proj", active_step=False)
            _put_linear_auto("draft.mtp.L0.o_proj", f"{mlp0}.self_attn.o_proj", active_step=False)
            _put_f32_bytes("draft.mtp.L0.q_norm", 1.0 + _get_f32_arr(f"{mlp0}.self_attn.q_norm.weight"), active_step=False)
            _put_f32_bytes("draft.mtp.L0.k_norm", 1.0 + _get_f32_arr(f"{mlp0}.self_attn.k_norm.weight"), active_step=False)
            _put_linear_auto("draft.mtp.L0.router", f"{mlp0}.mlp.gate", active_step=False)
            sh_g_t = _get_pt(f"{mlp0}.mlp.shared_expert.gate_proj.weight")
            mtp_i_sh = int(sh_g_t.shape[0])
            del sh_g_t
            _put_linear_auto("draft.mtp.L0.shared.gate", f"{mlp0}.mlp.shared_expert.gate_proj", active_step=False)
            _put_linear_auto("draft.mtp.L0.shared.up", f"{mlp0}.mlp.shared_expert.up_proj", active_step=False)
            _put_linear_auto("draft.mtp.L0.shared.down", f"{mlp0}.mlp.shared_expert.down_proj", active_step=False)
            _put_linear_auto("draft.mtp.L0.shared.expert_gate", f"{mlp0}.mlp.shared_expert_gate", active_step=False)

            # Auto-detect per-expert NVFP4 MTP (QAD) vs stacked BF16 MTP (nvidia)!
            if f"{mlp0}.mlp.experts.0.gate_proj.weight" in wmap:
                _stream_per_expert_nvfp4_slab("draft.mtp.L0.moe", f"{mlp0}.mlp.experts", active_step=False)
            else:
                gu_raw = _get_f32_arr(f"{mlp0}.mlp.experts.gate_up_proj")  # [E, 2*I, H]
                gu_inter = np.empty_like(gu_raw)
                gu_inter[:, 0::2, :] = gu_raw[:, :I, :]
                gu_inter[:, 1::2, :] = gu_raw[:, I:, :]
                del gu_raw
                gu_p, gu_s, gu_s2 = _pack_nvfp4_3d_per_expert(gu_inter, per_row_parity_s2=True)
                del gu_inter
                _put_raw("draft.mtp.L0.moe.gate_up.w", gu_p.tobytes(), active_step=False)
                _put_raw("draft.mtp.L0.moe.gate_up.s", gu_s.tobytes(), active_step=False)
                _put_raw("draft.mtp.L0.moe.gate_up.s2", gu_s2.tobytes(), active_step=False)
                nvfp4_global_scales["draft.mtp.L0.moe.gate_up"] = 1.0
                del gu_p, gu_s, gu_s2

                dn_raw = _get_f32_arr(f"{mlp0}.mlp.experts.down_proj")  # [E, H, I]
                dn_p, dn_s, dn_s2 = _pack_nvfp4_3d_per_expert(dn_raw, per_row_parity_s2=False)
                del dn_raw
                _put_raw("draft.mtp.L0.moe.down.w", dn_p.tobytes(), active_step=False)
                _put_raw("draft.mtp.L0.moe.down.s", dn_s.tobytes(), active_step=False)
                _put_raw("draft.mtp.L0.moe.down.s2", dn_s2.tobytes(), active_step=False)
                nvfp4_global_scales["draft.mtp.L0.moe.down"] = 1.0
                del dn_p, dn_s, dn_s2

            mtp_meta = _MtpDraftMeta(
                hidden_size=H,
                num_q_heads=cfg.num_attention_heads,
                num_kv_heads=cfg.num_key_value_heads,
                head_dim=cfg.head_dim,
                intermediate_size=I,
                shared_intermediate_size=mtp_i_sh,
                num_local_experts=E,
                num_experts_per_tok=cfg.num_experts_per_tok,
                max_draft_k=RUNG2_MTP_DRAFT_TOKENS,
                rope_theta=cfg.rope_theta,
                rms_norm_eps=cfg.rms_norm_eps,
                hc_lowrank=cfg.hc_lowrank,
                num_hc_streams=cfg.num_hc_streams,
                rotary_dim=cfg.qsa_rotary_dim,
            )
            gc.collect()
        elif speculative_method == "dflash2" and draft_checkpoint_dir is not None:
            v_df = validate_qwen4_dflash2_checkpoint(draft_checkpoint_dir, target_config=cfg)
            df_cfg = v_df.config
            raw_df_cfg = json.loads((draft_checkpoint_dir / "config.json").read_text(encoding="utf-8"))
            dflash_sub = raw_df_cfg.get("dflash_config") or {}
            sliding_window = int(raw_df_cfg.get("sliding_window") or 2048)
            target_lids = tuple(min(int(lid), cfg.num_hidden_layers - 1) for lid in df_cfg.target_layer_ids)
            with safe_open(v_df.weights_file, framework="pt", device="cpu") as df_f:
                df_keys = set(df_f.keys())
                has_grouped_conv = "layers.0.attention_conv.base_kernel" in df_keys
                conv_taps = 2
                conv_group_size = 16
                if has_grouped_conv:
                    bk_shape = tuple(df_f.get_tensor("layers.0.attention_conv.base_kernel").shape)
                    kp_shape = tuple(df_f.get_tensor("layers.0.attention_conv.kernel_projection.weight").shape)
                    conv_taps = int(bk_shape[1])
                    n_groups = int(kp_shape[0]) // (2 * conv_taps)
                    conv_group_size = max(1, int(df_cfg.hidden_size) // max(1, n_groups))

                has_selector = all(
                    k in df_keys
                    for k in (
                        "candidate_selector.hidden_projection.weight",
                        "candidate_selector.predecessor_codebook",
                        "candidate_selector.successor_codebook",
                    )
                )
                selector_rank = 256
                selector_top_k = int(dflash_sub.get("selector_top_k") or 16)
                if has_selector:
                    sel_hp_shape = tuple(df_f.get_slice("candidate_selector.hidden_projection.weight").get_shape())
                    selector_rank = int(sel_hp_shape[0])

                df_meta = _DFlash2DraftMeta(
                    num_layers=df_cfg.num_hidden_layers,
                    hidden_size=df_cfg.hidden_size,
                    intermediate_size=df_cfg.intermediate_size,
                    num_q_heads=df_cfg.num_attention_heads,
                    num_kv_heads=df_cfg.num_key_value_heads,
                    head_dim=df_cfg.head_dim,
                    block_size=df_cfg.block_size,
                    mask_token_id=df_cfg.mask_token_id,
                    target_layer_ids=target_lids,
                    rope_theta=df_cfg.rope_theta,
                    rms_norm_eps=df_cfg.rms_norm_eps,
                    has_grouped_conv=has_grouped_conv,
                    conv_group_size=conv_group_size,
                    conv_taps=conv_taps,
                    sliding_window=sliding_window,
                    has_candidate_selector=has_selector,
                    selector_rank=selector_rank,
                    selector_top_k=selector_top_k,
                )

                def _df_bf16(dst: str, src_k: str) -> None:
                    nonlocal total_weight_bytes
                    t = df_f.get_tensor(src_k)
                    raw = (
                        t.contiguous().view(torch.uint16).cpu().numpy().tobytes()
                        if t.dtype == torch.bfloat16
                        else f32_to_bf16_u16(t.detach().cpu().float().numpy()).tobytes()
                    )
                    add_persistent_fn(dst, raw)
                    total_weight_bytes += len(raw)

                def _df_f32(dst: str, src_k: str) -> None:
                    nonlocal total_weight_bytes
                    arr = df_f.get_tensor(src_k).detach().cpu().float().numpy()
                    raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
                    add_persistent_fn(dst, raw)
                    total_weight_bytes += len(raw)

                if not has_grouped_conv:
                    _put_f32_bytes(
                        "draft.dflash2.context_fuse_norm",
                        np.ones((len(target_lids) * H,), dtype=np.float32),
                        active_step=False,
                    )
                _df_bf16("draft.dflash2.fc.w", "fc.weight")
                _df_f32("draft.dflash2.hidden_norm", "hidden_norm.weight")
                _df_f32("draft.dflash2.final_norm", "norm.weight")
                if has_selector:
                    _df_bf16("draft.dflash2.sel.hidden_proj.w", "candidate_selector.hidden_projection.weight")
                    _df_bf16("draft.dflash2.sel.pred_cb", "candidate_selector.predecessor_codebook")
                    _df_bf16("draft.dflash2.sel.succ_cb", "candidate_selector.successor_codebook")
                for dl in range(df_meta.num_layers):
                    dp = f"draft.dflash2.L{dl}"
                    sp_d = f"layers.{dl}"
                    _df_f32(f"{dp}.input_layernorm", f"{sp_d}.input_layernorm.weight")
                    if has_grouped_conv:
                        _df_bf16(f"{dp}.attention_conv.base_kernel", f"{sp_d}.attention_conv.base_kernel")
                        _df_bf16(f"{dp}.attention_conv.kernel_proj.w", f"{sp_d}.attention_conv.kernel_projection.weight")
                        _df_bf16(f"{dp}.mlp_conv.base_kernel", f"{sp_d}.mlp_conv.base_kernel")
                        _df_bf16(f"{dp}.mlp_conv.kernel_proj.w", f"{sp_d}.mlp_conv.kernel_projection.weight")
                    _df_bf16(f"{dp}.q_proj.w", f"{sp_d}.self_attn.q_proj.weight")
                    _df_bf16(f"{dp}.k_proj.w", f"{sp_d}.self_attn.k_proj.weight")
                    _df_bf16(f"{dp}.v_proj.w", f"{sp_d}.self_attn.v_proj.weight")
                    _df_bf16(f"{dp}.o_proj.w", f"{sp_d}.self_attn.o_proj.weight")
                    _df_f32(f"{dp}.q_norm", f"{sp_d}.self_attn.q_norm.weight")
                    _df_f32(f"{dp}.k_norm", f"{sp_d}.self_attn.k_norm.weight")
                    _df_f32(f"{dp}.post_attention_layernorm", f"{sp_d}.post_attention_layernorm.weight")
                    _df_bf16(f"{dp}.gate_proj.w", f"{sp_d}.mlp.gate_proj.weight")
                    _df_bf16(f"{dp}.up_proj.w", f"{sp_d}.mlp.up_proj.weight")
                    _df_bf16(f"{dp}.down_proj.w", f"{sp_d}.mlp.down_proj.weight")
    finally:
        opened_shards = sorted(shard_cms.keys())
        for cm in shard_cms.values():
            try:
                cm.__exit__(None, None, None)
            except Exception:
                pass
        shard_cms.clear()
        shard_handles.clear()
        if hasattr(crucible, "release_page_cache") and opened_shards:
            try:
                crucible.release_page_cache([str(checkpoint_dir / sname) for sname in opened_shards])
            except Exception:
                pass

    return (
        total_weight_bytes,
        weight_bytes_per_step,
        ple_rows,
        ple_weight_scale,
        ple_active,
        ple_format,
        ple_sidecar_path,
        df_meta,
        mtp_meta,
    )


def export_qwen4_moe_ingot(
    *,
    output_path: str | Path,
    arm_name: str = "bf16",
    kv_precision: str = "auto",
    config: Qwen4MoeConfig = QWEN4_35B_A3B_GEOMETRY,
    checkpoint_dir: str | Path | None = None,
    speculative_method: str = "none",
    draft_checkpoint_dir: str | Path | None = None,
    ple_storage: str = "uma",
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
    for_live_serving: bool = False,
    prefill_buckets: tuple[int, ...] | None = None,
    context_limit: int | None = None,
) -> ExportedQwen4MoeBundle:
    """Export a real, GPU-executable, Ed25519-signed 16 KiB ``ingot`` for Rung 2 ``qwen4_moe``.

    Supports both synthetic smoke runs and real ``nvidia/Qwen4-35B-A3B-NVFP4`` checkpoints across
    ``speculative_method in {'none', 'mtp', 'dflash2'}`` and ``ple_storage in {'ssd', 'uma'}``.
    """
    spec_mode = speculative_method.strip().lower()
    if spec_mode not in VALID_QWEN4_SPECULATIVE_METHODS:
        raise ValueError(
            f"Unsupported speculative_method {speculative_method!r}; "
            f"expected one of {sorted(VALID_QWEN4_SPECULATIVE_METHODS)}"
        )
    ple_mode = ple_storage.strip().lower()
    if ple_mode not in VALID_PLE_MODES:
        raise ValueError(f"Unsupported ple_storage {ple_storage!r}; expected one of {sorted(VALID_PLE_MODES)}")

    arm = QWEN4_MOE_RECIPE.get_arm(arm_name)
    kv_suffix = _resolve_qwen4_kv_suffix(arm.name, kv_precision)
    out_path = Path(output_path)

    real_ckpt: Path | None = Path(checkpoint_dir) if checkpoint_dir is not None else None
    draft_ckpt: Path | None = Path(draft_checkpoint_dir) if draft_checkpoint_dir is not None else None
    if real_ckpt is not None:
        resolved_ckpt_ctx = (
            int(context_limit)
            if context_limit is not None
            else (config.context_limit if config is not QWEN4_35B_A3B_GEOMETRY else None)
        )
        v_ckpt = validate_qwen4_nvfp4_checkpoint(
            real_ckpt,
            require_shards_present=True,
            context_limit=resolved_ckpt_ctx,
        )
        config = v_ckpt.config
        if spec_mode == "dflash2" and draft_ckpt is not None:
            validate_qwen4_dflash2_checkpoint(draft_ckpt, target_config=config)
        tokenizer_bytes, chat_template_bytes = _load_qwen4_hf_frontend_assets(real_ckpt, config.vocab_size)
    else:
        if context_limit is not None and int(context_limit) != config.context_limit:
            config = replace(
                config,
                context_limit=int(context_limit),
                max_position_embeddings=max(config.max_position_embeddings, int(context_limit)),
            )
        tokenizer_bytes = _build_default_tokenizer_json(config.vocab_size)
        chat_template_bytes = DEFAULT_CHAT_TEMPLATE_JINJA

    # 1. Load DUO sidecar (if provided via path or in-memory object)
    resolved_sidecar = sidecar
    if sidecar_path is not None:
        resolved_sidecar = load_duo_sidecar_safetensors(sidecar_path, config)

    # 2. Synthesize or accept weights (skipped when streaming real checkpoint)
    ref_model = reference_model
    model_weights = weights
    if real_ckpt is None and model_weights is None:
        if ref_model is None:
            ref_model = make_seeded_qwen4_moe_reference(
                config,
                seed=seed,
                dtype=torch.float32,
                max_rope_len=max(512, config.page_tokens * num_kv_pages),
                initializer_range=initializer_range,
            )
        model_weights = ref_model.weights

    # 3. Register 16 KiB-aligned PersistentWeights & symbolic Allocation IDs
    allocations: list[dict[str, Any]] = []
    alloc_ids: dict[str, int] = {}
    payloads: dict[str, bytes | bytearray] = {}
    next_id = 1

    def _add_persistent(name: str, raw: bytes | bytearray) -> int:
        nonlocal next_id
        aid = next_id
        next_id += 1
        target = align_up(max(len(raw), 1), INGOT_PAGE_ALIGN_BYTES)
        if len(raw) == target:
            padded: bytes | bytearray = raw
        elif isinstance(raw, bytearray):
            raw.extend(bytes(target - len(raw)))
            padded = raw
        else:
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
    ple_rows = 0
    ple_scale_val = 0.0
    ple_weight_scale_val = 0.0
    ple_active_val = False
    ple_format_val = "none"
    ple_sidecar_path: str | None = None

    # Zero scratch dummy buffers (for optional biases / read_basis / row_gain)
    max_zero_elems = max(config.hidden_size, config.num_local_experts, config.intermediate_size * 2)
    _add_persistent("zero_f32", bytes(max_zero_elems * 4))
    _add_persistent("zero_bf16", bytes(max_zero_elems * 2))

    include_live_serving = for_live_serving or (spec_mode != "none") or (real_ckpt is not None)
    if prefill_buckets is not None:
        resolved_prefill_buckets = tuple(sorted({int(b) for b in prefill_buckets if int(b) > 0}))
        if not resolved_prefill_buckets:
            raise ValueError("prefill_buckets must contain at least one positive integer")
    elif include_live_serving and real_ckpt is not None:
        resolved_prefill_buckets = RUNG2_LIVE_PREFILL_BUCKETS
    elif include_live_serving:
        resolved_prefill_buckets = (min(max(max_scratch_tokens, 64), RUNG2_LIVE_PREFILL_CAP),)
    else:
        resolved_prefill_buckets = (min(16, max(max_scratch_tokens, 16)),)
    prefill_cap = max(resolved_prefill_buckets)

    # Static MoE row maps
    max_m_cap = max(max_scratch_tokens, prefill_cap, max_active, RUNG2_VERIFY_WIDTH)
    fc1_map = np.repeat(np.arange(max_m_cap, dtype=np.int32), config.num_experts_per_tok)
    fc2_map = np.arange(max_m_cap * config.num_experts_per_tok, dtype=np.int32)
    _add_persistent("moe.fc1_row_map", fc1_map.tobytes())
    _add_persistent("moe.fc2_row_map", fc2_map.tobytes())

    nvfp4_global_scales: dict[str, float] = {}
    steered_layer_ranks: dict[int, int] = {}
    steered_layer_has_gain: dict[int, int] = {}
    df_meta: _DFlash2DraftMeta | None = None
    mtp_meta: _MtpDraftMeta | None = None

    if real_ckpt is not None:
        sidecar_dir = out_path if output_format == "directory" else out_path.parent
        (
            total_weight_bytes,
            weight_bytes_per_decode_step,
            ple_rows,
            ple_weight_scale_val,
            ple_active_val,
            ple_format_val,
            ple_sidecar_path,
            df_meta,
            mtp_meta,
        ) = _stream_real_qwen4_nvfp4_weights(
            checkpoint_dir=real_ckpt,
            cfg=config,
            add_persistent_fn=_add_persistent,
            nvfp4_global_scales=nvfp4_global_scales,
            ple_storage=ple_mode,
            ple_sidecar_dir=sidecar_dir,
            speculative_method=spec_mode,
            draft_checkpoint_dir=draft_ckpt,
        )
        ple_scale_val = 0.0
    else:
        assert model_weights is not None
        ple_scale_val = float(model_weights.ple_scale)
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

        # Layer-2 PLE table (SSD sidecar offload or resident BF16/MXFP4)
        ple_rows = int(model_weights.ple_table.shape[0])
        if ple_rows > 0:
            ple_np = model_weights.ple_table.detach().cpu().to(torch.float64).numpy()
            if ple_mode == "ssd":
                sidecar_dir = out_path if output_format == "directory" else out_path.parent
                sidecar_dir.mkdir(parents=True, exist_ok=True)
                sidecar_bin = sidecar_dir / "ple_ssd_sidecar.bin"
                pw_b = f32_to_bf16_u16(ple_np).tobytes()
                sidecar_bin.write_bytes(pw_b)
                (sidecar_dir / "ple_ssd_manifest.json").write_text(
                    json.dumps({"storage": "ssd", "rows": ple_rows, "dim": config.ple_dim, "total_bytes": len(pw_b)}, indent=2),
                    encoding="utf-8",
                )
                ple_sidecar_path = str(sidecar_bin)
                ple_rows = 0  # Offloaded out of UMA
            elif arm.name == "mxfp4":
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

        # Synthesize matching seeded draft weights so synthetic GPU E2E runs the EXACT real GPU spec pipeline!
        if spec_mode == "dflash2":
            df_meta, df_bytes = _pack_synthetic_dflash2_weights(
                cfg=config,
                model_weights=model_weights,
                add_persistent_fn=_add_persistent,
                seed=seed,
            )
            total_weight_bytes += df_bytes
        elif spec_mode == "mtp":
            mtp_meta, mtp_bytes = _pack_synthetic_mtp_weights(
                cfg=config,
                arm_name=arm.name,
                model_weights=model_weights,
                add_persistent_fn=_add_persistent,
                nvfp4_global_scales=nvfp4_global_scales,
                seed=seed,
            )
            total_weight_bytes += mtp_bytes

    # Also wire DUO sidecar when real checkpoint + sidecar are both provided
    if real_ckpt is not None and resolved_sidecar is not None:
        for l in range(config.num_hidden_layers):
            ls = resolved_sidecar.layer_for(l)
            if ls is not None:
                lp = f"L{l}"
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
    gdn_conv_offsets_bf16: dict[int, int] = {
        l: cont_spec.region_by_name(f"gdn_conv_L{l}").offset_bytes // 2
        for l in config.gdn_layer_indices
    }
    ple_conv_offset_bf16 = (
        cont_spec.region_by_name(f"ple_conv_L{config.ple_layer_index}").offset_bytes // 2
        if config.hc_lowrank > 0
        else 0
    )
    ple_hist_offset_i64 = (
        cont_spec.region_by_name("ple_token_history").offset_bytes // 8
        if config.hc_lowrank > 0
        else 0
    )
    use_real_arch = config.hc_lowrank > 0
    spec_capture_full_streams = (spec_mode == "mtp") and use_real_arch
    spec_capture_mixed_input = (spec_mode == "dflash2") and use_real_arch
    dflash2_has_grouped_conv = (df_meta is not None) and bool(df_meta.has_grouped_conv)
    kv_unit_bytes = qwen4_kv_unit_bytes(kv_suffix, config)
    max_state_rows_contract = max(num_state_rows, 1 + max_active * 4)
    max_kv_pages_contract = max(num_kv_pages, config.context_limit // config.page_tokens)
    stride_quantum = max(16, 64 // min(lane_cap, 64))
    if include_live_serving:
        req_pages = math.ceil(config.context_limit / config.page_tokens)
        max_pages_per_seq = align_up(max(64, req_pages), stride_quantum)
    else:
        max_pages_per_seq = align_up(max(64, num_kv_pages), stride_quantum)

    has_spec = spec_mode in ("mtp", "dflash2")
    if spec_mode == "dflash2":
        assert df_meta is not None, "dflash2 requires either --draft-checkpoint-dir or synthetic export"
        spec_draft_k = df_meta.max_draft_k
        spec_verify_m = df_meta.block_size
        spec_capture_layers = df_meta.target_layer_ids
        spec_mask_tok = df_meta.mask_token_id
    elif spec_mode == "mtp":
        assert mtp_meta is not None
        spec_draft_k = mtp_meta.max_draft_k
        spec_verify_m = mtp_meta.verify_m
        spec_capture_layers = (config.num_hidden_layers - 1,)
        spec_mask_tok = 0
    else:
        spec_draft_k = 0
        spec_verify_m = 1
        spec_capture_layers = ()
        spec_mask_tok = 0
    ring_capacity = 10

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
    logits_rows = max(lane_cap, spec_verify_m) if include_live_serving else max_m_cap
    _add_retained("abi.logits_out", logits_rows * config.vocab_size * 4)

    if include_live_serving:
        _add_retained("abi.query_lengths", lane_cap * 4)
        _add_retained("abi.prompt_tokens", max_m_cap * 4)
        _add_retained("abi.prompt_positions", max_m_cap * 4)
        _add_retained("abi.pending_tokens", lane_cap * 4)
        _add_retained("abi.decode_positions", lane_cap * 4)
        _add_retained("abi.consumed_tokens", lane_cap * 8)
        _add_retained("abi.sampling_seeds", lane_cap * 8)
        _add_retained("abi.sampling_params", lane_cap * 32)
        _add_retained("abi.step_state", lane_cap * 32)
        _add_retained("abi.save_token_rows", lane_cap * 4)
        _add_retained("abi.need_first_token", lane_cap * 4)
        _add_retained("state.prefill_last_normed", max_state_rows_contract * config.hidden_size * 2)
        _add_retained("abi.token_steering_scale", max_m_cap * 4)
        _add_retained("abi.lane_sampling_cfg", lane_cap * 48)
        _add_retained("abi.lane_completion_in", lane_cap * 48)
        _add_retained("abi.rng_counters", lane_cap * 8)
        _add_retained("abi.sampled_tokens", lane_cap * 4)
        _add_retained("abi.sampled_errors", lane_cap * 4)
        _add_retained("abi.penalty_hist", max(lane_cap * config.vocab_size * 4, 256))

    if has_spec:
        _add_retained("abi.spec_prefix_limit", lane_cap * 4)
        _add_retained("abi.spec_draft_counts", lane_cap * 4)
        _add_retained("abi.spec_slot_ids", lane_cap * 4)
        _add_retained("abi.spec_commit_slot_ids", lane_cap * 4)
        _add_retained("abi.spec_base_positions", lane_cap * 4)
        _add_retained("abi.spec_rng_seeds", max_state_rows_contract * 8)
        _add_retained("abi.spec_rng_counters", max_state_rows_contract * 8)
        _add_retained("abi.spec_draft_tokens", max(RUNG2_MAX_DRAFT_TOKENS, spec_draft_k) * 4)
        _add_retained("abi.spec_draft_probs", max(RUNG2_MAX_DRAFT_TOKENS, spec_draft_k) * 4)
        _add_retained("abi.spec_accepted_count", lane_cap * 4)
        _add_retained("abi.spec_emitted_tokens", max(RUNG2_VERIFY_WIDTH, spec_verify_m) * 4)
        _add_retained("abi.draft_block_tokens", RUNG2_VERIFY_WIDTH * 4)
        _add_retained("abi.draft_q_positions", RUNG2_VERIFY_WIDTH * 4)
        _add_retained("abi.draft_k_positions", (RUNG2_VERIFY_WIDTH + 1) * 4)
        _add_retained("abi.ring_verify_params", 256)
        _add_retained("state.spec_gdn_snapshots", spec_verify_m * cont_spec.row_bytes, alignment=256)
        spec_hidden_elems = (
            config.num_hc_streams * config.hidden_size
            if spec_capture_full_streams
            else len(spec_capture_layers) * config.hidden_size
        )
        _add_retained(
            "state.spec_target_hidden",
            max_state_rows_contract * spec_hidden_elems * 2,
            alignment=256,
        )
        _add_retained("state.ring_head", max_state_rows_contract * 4)
        _add_retained("state.ring_count", max_state_rows_contract * 4)
        _add_retained("state.ring_token_pos", max_state_rows_contract * ring_capacity * 4)
        _add_retained("state.ring_token_ids", max_state_rows_contract * ring_capacity * 4)
        _add_retained("state.ring_valid", max_state_rows_contract * ring_capacity * 4)

    draft_window = 0
    if spec_mode == "dflash2":
        assert df_meta is not None
        draft_window = max(1, min(df_meta.sliding_window, config.context_limit))
        if real_ckpt is None and config.hidden_size < 1024:
            draft_window = min(draft_window, 256)
        ring_bytes = df_meta.num_layers * max_state_rows_contract * draft_window * df_meta.kv_dim * 2
        _add_retained("state.draft_kv_ring_k", ring_bytes, alignment=256)
        _add_retained("state.draft_kv_ring_v", ring_bytes, alignment=256)
    elif spec_mode == "mtp":
        assert mtp_meta is not None
        draft_window = max(1, min(2048, config.context_limit))
        if real_ckpt is None and config.hidden_size < 1024:
            draft_window = min(draft_window, 256)
        ring_bytes = 1 * max_state_rows_contract * draft_window * mtp_meta.kv_dim * 2
        _add_retained("state.draft_kv_ring_k", ring_bytes, alignment=256)
        _add_retained("state.draft_kv_ring_v", ring_bytes, alignment=256)

    scratch_layout, scratch_bytes = _compute_qwen4_scratch_layout(
        config,
        max_m=max_m_cap,
        arm_name=arm.name,
        include_speculative=has_spec,
        spec_num_cap_layers=max(1, len(spec_capture_layers)),
        spec_verify_m=max(RUNG2_VERIFY_WIDTH, spec_verify_m),
        draft_q_dim=df_meta.q_dim if df_meta is not None else (mtp_meta.q_dim if mtp_meta is not None else 0),
        draft_kv_dim=df_meta.kv_dim if df_meta is not None else (mtp_meta.kv_dim if mtp_meta is not None else 0),
        draft_intermediate=df_meta.intermediate_size if df_meta is not None else (mtp_meta.shared_intermediate_size if mtp_meta is not None else 0),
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
                "maximum": max_state_rows_contract,
            },
        }
    )

    kv_planes_contract: list[dict[str, Any]] = []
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
                        "maximum": 0 if include_live_serving else max_kv_pages_contract,
                    },
                }
            )
            kv_planes_contract.append({"name": pname, "unit_bytes": kv_unit_bytes})

    param_aid = next_id
    next_id += 1
    alloc_ids["params.table"] = param_aid
    param_arena = _ParamArena()

    # 5. Compile specs & SerializedProgramBundle
    compile_specs, pipeline_specs = _build_qwen4_kernel_specs(
        arm.name,
        kv_suffix,
        include_live_serving=include_live_serving,
        include_speculative=has_spec,
        speculative_method=spec_mode,
        use_real_arch=use_real_arch,
        dflash2_has_grouped_conv=dflash2_has_grouped_conv,
    )
    pso_map = {spec["archive_label"]: idx for idx, spec in enumerate(pipeline_specs)}

    core_params: tuple[CoreParameterSpec, ...] = (QWEN4_STEERING_SCALE_CORE_PARAM,)
    eos_tok = min(
        config.eos_token_id if config.vocab_size >= 248_320 else 151_645,
        config.vocab_size - 1,
    )
    eos_ids = [eos_tok]
    if real_ckpt is not None:
        gen_cfg_path = real_ckpt / "generation_config.json"
        if gen_cfg_path.is_file():
            try:
                gen_cfg = json.loads(gen_cfg_path.read_text(encoding="utf-8"))
                raw_eos = gen_cfg.get("eos_token_id")
                if isinstance(raw_eos, int):
                    raw_eos = [raw_eos]
                if isinstance(raw_eos, list):
                    for tid in raw_eos:
                        if isinstance(tid, int) and 0 <= tid < config.vocab_size and tid not in eos_ids:
                            eos_ids.append(tid)
            except Exception:
                pass
    if config.vocab_size >= 248_320 and 248_046 not in eos_ids:
        eos_ids.append(248_046)  # Qwen4 <|im_end|>

    def _common_inputs(*, include_core_param_binding: bool, kind: str = "decode") -> list[dict[str, Any]]:
        bindings: list[dict[str, Any]] = [
            {"allocation_id": alloc_ids["executor.frame_index"], "byte_offset": 0, "source": 21, "indexing": 1},
            {"allocation_id": alloc_ids["executor.submission_sequence"], "byte_offset": 0, "source": 22, "indexing": 1},
            {"allocation_id": alloc_ids["abi.request_slots"], "byte_offset": 0, "source": 2, "indexing": 2},
            {"allocation_id": alloc_ids["abi.request_gens"], "byte_offset": 0, "source": 3, "indexing": 2},
            {"allocation_id": alloc_ids["abi.grammar_mask"], "byte_offset": 0, "source": 18, "indexing": 2},
        ]
        if include_live_serving:
            bindings.extend(
                [
                    {"allocation_id": alloc_ids["abi.consumed_tokens"], "byte_offset": 0, "source": 14, "indexing": 2},
                    {"allocation_id": alloc_ids["abi.page_block_table"], "byte_offset": 0, "source": 10, "indexing": 2},
                    {"allocation_id": alloc_ids["abi.sampling_seeds"], "byte_offset": 0, "source": 16, "indexing": 2},
                    {"allocation_id": alloc_ids["abi.sampling_params"], "byte_offset": 0, "source": 17, "indexing": 2},
                ]
            )
            if kind in ("prefill", "terminal_prefill"):
                bindings.extend(
                    [
                        {"allocation_id": alloc_ids["abi.query_lengths"], "byte_offset": 0, "source": 5, "indexing": 2},
                        {"allocation_id": alloc_ids["abi.prompt_tokens"], "byte_offset": 0, "source": 7, "indexing": 4},
                        {"allocation_id": alloc_ids["abi.prompt_positions"], "byte_offset": 0, "source": 9, "indexing": 4},
                    ]
                )
            else:
                bindings.extend(
                    [
                        {"allocation_id": alloc_ids["abi.pending_tokens"], "byte_offset": 0, "source": 8, "indexing": 2},
                        {"allocation_id": alloc_ids["abi.decode_positions"], "byte_offset": 0, "source": 9, "indexing": 2},
                    ]
                )
                if kind == "speculative":
                    bindings.append(
                        {
                            "allocation_id": alloc_ids["abi.spec_prefix_limit"],
                            "byte_offset": 0,
                            "source": VALUE_SOURCE_SPECULATIVE_PREFIX_LIMIT,
                            "indexing": 2,
                        }
                    )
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

    def _emit_live_sample_and_finalize(ops_list: list[dict[str, Any]], fs_p_off: int) -> None:
        mask_words = (config.vocab_size + 31) // 32
        sp_off = param_arena.add(
            f"q4_samp_{lane_cap}_{config.vocab_size}_{mask_words}",
            grain.pack_philox_sample_params(
                1,
                lane_cap,
                config.vocab_size,
                config.vocab_size,
                0,
                mask_words,
            ),
        )
        # Exact philox_sample_f32 buffer contract (philox_sample.metal:105-114)
        ops_list.append(
            _dispatch_op(
                pso_map["philox_sample_f32"],
                (1, 1, 1),
                (256, 1, 1),
                [
                    (0, alloc_ids["abi.logits_out"], 0),
                    (1, alloc_ids["abi.penalty_hist"], 0),
                    (2, alloc_ids["abi.grammar_mask"], 0),
                    (3, alloc_ids["abi.lane_sampling_cfg"], 0),
                    (4, alloc_ids["abi.sampling_seeds"], 0),
                    (5, alloc_ids["abi.rng_counters"], 0),
                    (6, alloc_ids["abi.sampled_tokens"], 0),
                    (7, alloc_ids["abi.sampled_errors"], 0),
                    (8, param_aid, sp_off),
                ],
                barrier_before=2,
            )
        )
        # Clear unused lanes cleanly before ABI 6 completion finalization
        ops_list.append(
            _dispatch_op(
                pso_map["qwen4_clear_completion_frame"],
                (1, 1, 1),
                (max(1, lane_cap), 1, 1),
                [
                    (0, alloc_ids["executor.frame_index"], 0),
                    (1, alloc_ids["executor.submission_sequence"], 0),
                    (2, alloc_ids["executor.completion_records"], 0),
                    (3, param_aid, fs_p_off),
                ],
                barrier_before=2,
            )
        )
        # Exact completion_finalize_abi6 buffer contract (completion_finalize.metal:15-22)
        cf_off = param_arena.add(
            f"q4_cfin_{lane_cap}_{T}",
            grain.pack_completion_finalize_params(1, lane_cap, T, 1, -1),
        )
        ops_list.append(
            _dispatch_op(
                pso_map["completion_finalize_abi6"],
                (1, 1, 1),
                (32, 1, 1),
                [
                    (0, alloc_ids["abi.lane_completion_in"], 0),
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
        # Commit per-slot generated_count & rng_counter cleanly across steps
        ops_list.append(
            _dispatch_op(
                pso_map["qwen4_commit_forge_step"],
                (1, 1, 1),
                (1, 1, 1),
                [
                    (0, alloc_ids["abi.request_slots"], 0),
                    (1, alloc_ids["abi.sampled_tokens"], 0),
                    (2, alloc_ids["abi.rng_counters"], 0),
                    (3, alloc_ids["abi.step_state"], 0),
                    (4, param_aid, fs_p_off),
                ],
                barrier_before=2,
            )
        )

    # When DynamicSizing.maximum == 0 (live serving), forge may allocate more physical KV pages
    # than a single sequence's context_limit // page_tokens (e.g. multi-stream or prefix cache).
    # Allow any physical page whose slot `phys_page * page_tokens + off` fits in positive int32.
    live_num_kv_pages = (
        (0x7FFF_FFFF // max(1, config.page_tokens))
        if include_live_serving
        else num_kv_pages
    )
    live_num_state_rows = max_state_rows_contract if include_live_serving else num_state_rows
    steer_key = "abi.token_steering_scale" if include_live_serving else "abi.core_param_steering_scale"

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
        num_state_rows=live_num_state_rows,
        num_kv_pages=live_num_kv_pages,
        kv_suffix=kv_suffix,
        ple_rows=ple_rows,
        ple_scale=ple_scale_val,
        nvfp4_global_scales=nvfp4_global_scales,
        steered_layer_ranks=steered_layer_ranks,
        steered_layer_has_gain=steered_layer_has_gain,
        include_lm_head=True,
        steering_scale_alloc_key=steer_key,
        spec_capture_layer_ids=spec_capture_layers if has_spec else (),
        spec_capture_mode="cand_all" if has_spec else "none",
        spec_capture_full_streams=spec_capture_full_streams,
        spec_capture_mixed_input=spec_capture_mixed_input,
        override_first_token_normed=include_live_serving,
        max_pages_per_seq=max_pages_per_seq,
        first_op_barrier=2 if include_live_serving else 0,
        gdn_conv_offsets_bf16=gdn_conv_offsets_bf16,
        ple_conv_offset_bf16=ple_conv_offset_bf16,
        ple_hist_offset_i64=ple_hist_offset_i64,
        ple_weight_scale=ple_weight_scale_val,
        ple_active=ple_active_val,
    )
    spec_prog_name = f"speculative_{spec_mode}_b1_d{spec_draft_k}"

    programs_serialized: list[dict[str, Any]] = []
    if include_live_serving:
        fs_dec_off = param_arena.add(
            f"q4_fs_dec_{config.vocab_size}_{eos_tok}",
            _pack_qwen4_forge_step_params(
                token_cap=1,
                vocab_size=config.vocab_size,
                page_tokens=config.page_tokens,
                max_pages_per_seq=max_pages_per_seq,
                c_cap=lane_cap,
                t_cap=T,
                eos_token_id=eos_tok,
                temperature=QWEN4_35B_A3B_DEFAULT_SAMPLING.temperature,
                top_p=QWEN4_35B_A3B_DEFAULT_SAMPLING.top_p,
                top_k=min(QWEN4_35B_A3B_DEFAULT_SAMPLING.top_k, config.vocab_size),
            ),
        )
        prep_dec_op = _dispatch_op(
            pso_map["qwen4_prepare_decode_step"],
            (1, 1, 1),
            (1, 1, 1),
            [
                (0, alloc_ids["abi.request_slots"], 0),
                (1, alloc_ids["abi.request_gens"], 0),
                (2, alloc_ids["abi.pending_tokens"], 0),
                (3, alloc_ids["abi.decode_positions"], 0),
                (4, alloc_ids["abi.consumed_tokens"], 0),
                (5, alloc_ids["abi.sampling_params"], 0),
                (6, alloc_ids["abi.page_block_table"], 0),
                (7, alloc_ids["abi.core_param_steering_scale"], 0),
                (8, alloc_ids["abi.step_state"], 0),
                (9, alloc_ids["abi.input_token_ids"], 0),
                (10, alloc_ids["abi.input_positions"], 0),
                (11, alloc_ids["abi.state_slot_ids"], 0),
                (12, alloc_ids["abi.kv_write_slots"], 0),
                (13, alloc_ids["abi.seq_lens"], 0),
                (14, alloc_ids["abi.req_idx"], 0),
                (15, alloc_ids["abi.token_steering_scale"], 0),
                (16, alloc_ids["abi.lane_sampling_cfg"], 0),
                (17, alloc_ids["abi.lane_completion_in"], 0),
                (18, alloc_ids["abi.rng_counters"], 0),
                (19, alloc_ids["abi.need_first_token"], 0),
                (20, param_aid, fs_dec_off),
            ],
            barrier_before=0,
        )
        cont_row_stride_f32 = cont_spec.row_bytes // 4
        zero_gdn_p_off = param_arena.add(
            f"q4_zero_gdn_{cont_row_stride_f32}_{live_num_state_rows}",
            _pack_qwen4_spec_commit_params(
                state_row_stride_f32=cont_row_stride_f32,
                num_state_rows=live_num_state_rows,
                max_verify_m=1,
                hidden_elems=0,
            ),
        )
        zero_gdn_op = _dispatch_op(
            pso_map["qwen4_zero_gdn_state_if_fresh"],
            (((cont_row_stride_f32 + 3) // 4 + 255) // 256, 1, 1),
            (256, 1, 1),
            [
                (0, alloc_ids["abi.request_slots"], 0),
                (1, alloc_ids["abi.consumed_tokens"], 0),
                (2, alloc_ids["state.continuation_pool"], 0),
                (3, param_aid, zero_gdn_p_off),
            ],
            barrier_before=0,
        )

        prefill_programs_serialized: list[dict[str, Any]] = []
        term_prefill_programs_serialized: list[dict[str, Any]] = []
        for bcap in resolved_prefill_buckets:
            fs_pre_off = param_arena.add(
                f"q4_fs_pre_{bcap}_{config.vocab_size}_{eos_tok}",
                _pack_qwen4_forge_step_params(
                    token_cap=bcap,
                    vocab_size=config.vocab_size,
                    page_tokens=config.page_tokens,
                    max_pages_per_seq=max_pages_per_seq,
                    c_cap=lane_cap,
                    t_cap=T,
                    eos_token_id=eos_tok,
                    temperature=QWEN4_35B_A3B_DEFAULT_SAMPLING.temperature,
                    top_p=QWEN4_35B_A3B_DEFAULT_SAMPLING.top_p,
                    top_k=min(QWEN4_35B_A3B_DEFAULT_SAMPLING.top_k, config.vocab_size),
                ),
            )
            prep_pre_op = _dispatch_op(
                pso_map["qwen4_prepare_prefill_step"],
                ((bcap + 255) // 256, 1, 1),
                (min(max(1, bcap), 256), 1, 1),
                [
                    (0, alloc_ids["abi.request_slots"], 0),
                    (1, alloc_ids["abi.request_gens"], 0),
                    (2, alloc_ids["abi.query_lengths"], 0),
                    (3, alloc_ids["abi.prompt_tokens"], 0),
                    (4, alloc_ids["abi.prompt_positions"], 0),
                    (5, alloc_ids["abi.consumed_tokens"], 0),
                    (6, alloc_ids["abi.sampling_params"], 0),
                    (7, alloc_ids["abi.page_block_table"], 0),
                    (8, alloc_ids["abi.core_param_steering_scale"], 0),
                    (9, alloc_ids["abi.step_state"], 0),
                    (10, alloc_ids["abi.input_token_ids"], 0),
                    (11, alloc_ids["abi.input_positions"], 0),
                    (12, alloc_ids["abi.state_slot_ids"], 0),
                    (13, alloc_ids["abi.kv_write_slots"], 0),
                    (14, alloc_ids["abi.seq_lens"], 0),
                    (15, alloc_ids["abi.req_idx"], 0),
                    (16, alloc_ids["abi.save_token_rows"], 0),
                    (17, alloc_ids["abi.token_steering_scale"], 0),
                    (18, alloc_ids["abi.lane_sampling_cfg"], 0),
                    (19, alloc_ids["abi.lane_completion_in"], 0),
                    (20, alloc_ids["abi.rng_counters"], 0),
                    (21, param_aid, fs_pre_off),
                ],
                barrier_before=0,
            )
            bucket_absorb_ops = (
                _build_qwen4_dflash2_context_absorb_ops(
                    df_meta=df_meta,
                    m=bcap,
                    alloc_ids=alloc_ids,
                    param_arena=param_arena,
                    pso_map=pso_map,
                    scratch_layout=scratch_layout,
                    num_state_rows=live_num_state_rows,
                    draft_window=draft_window,
                    slot_alloc_key="abi.state_slot_ids",
                    pos_alloc_key="abi.input_positions",
                    has_count_buf=0,
                    barrier_first=2,
                )
                if (spec_mode == "dflash2" and df_meta is not None)
                else (
                    _build_qwen4_mtp_kv_absorb_ops(
                        cfg=config,
                        mtp_meta=mtp_meta,
                        m=bcap,
                        alloc_ids=alloc_ids,
                        param_arena=param_arena,
                        pso_map=pso_map,
                        scratch_layout=scratch_layout,
                        num_state_rows=live_num_state_rows,
                        draft_window=draft_window,
                        slot_alloc_key="abi.state_slot_ids",
                        pos_alloc_key="abi.input_positions",
                        has_count_buf=0,
                        commit_to_pool=True,
                        commit_row_alloc_key="abi.save_token_rows",
                        barrier_first=2,
                    )
                    if (spec_mode == "mtp" and mtp_meta is not None)
                    else []
                )
            )
            prefill_only_ops = [
                prep_pre_op,
                zero_gdn_op,
                *_build_qwen4_transformer_ops(
                    cfg=config,
                    arm_name=arm.name,
                    m=bcap,
                    batch_size=1,
                    mode="extend",
                    alloc_ids=alloc_ids,
                    param_arena=param_arena,
                    pso_map=pso_map,
                    scratch_layout=scratch_layout,
                    cont_row_bytes=cont_spec.row_bytes,
                    gdn_state_offsets_f32=gdn_state_offsets_f32,
                    num_state_rows=live_num_state_rows,
                    num_kv_pages=live_num_kv_pages,
                    kv_suffix=kv_suffix,
                    ple_rows=ple_rows,
                    ple_scale=ple_scale_val,
                    nvfp4_global_scales=nvfp4_global_scales,
                    steered_layer_ranks=steered_layer_ranks,
                    steered_layer_has_gain=steered_layer_has_gain,
                    include_lm_head=False,
                    steering_scale_alloc_key=steer_key,
                    spec_capture_layer_ids=spec_capture_layers if has_spec else (),
                    spec_capture_mode="cand_all" if has_spec else "none",
                    spec_capture_full_streams=spec_capture_full_streams,
                    spec_capture_mixed_input=spec_capture_mixed_input,
                    save_prefill_last_normed=True,
                    max_pages_per_seq=max_pages_per_seq,
                    first_op_barrier=2,
                    gdn_conv_offsets_bf16=gdn_conv_offsets_bf16,
                    ple_conv_offset_bf16=ple_conv_offset_bf16,
                    ple_hist_offset_i64=ple_hist_offset_i64,
                    ple_weight_scale=ple_weight_scale_val,
                    ple_active=ple_active_val,
                ),
                *bucket_absorb_ops,
                _dispatch_op(
                    pso_map["qwen4_finalize_prefill_only"],
                    (1, 1, 1),
                    (max(1, lane_cap), 1, 1),
                    [
                        (0, alloc_ids["abi.request_slots"], 0),
                        (1, alloc_ids["abi.request_gens"], 0),
                        (2, alloc_ids["abi.query_lengths"], 0),
                        (3, alloc_ids["abi.consumed_tokens"], 0),
                        (4, alloc_ids["executor.frame_index"], 0),
                        (5, alloc_ids["executor.submission_sequence"], 0),
                        (6, alloc_ids["executor.completion_records"], 0),
                        (7, param_aid, fs_pre_off),
                    ],
                    barrier_before=2,
                ),
            ]
            term_transformer_ops = _build_qwen4_transformer_ops(
                cfg=config,
                arm_name=arm.name,
                m=bcap,
                batch_size=1,
                mode="extend",
                alloc_ids=alloc_ids,
                param_arena=param_arena,
                pso_map=pso_map,
                scratch_layout=scratch_layout,
                cont_row_bytes=cont_spec.row_bytes,
                gdn_state_offsets_f32=gdn_state_offsets_f32,
                num_state_rows=live_num_state_rows,
                num_kv_pages=live_num_kv_pages,
                kv_suffix=kv_suffix,
                ple_rows=ple_rows,
                ple_scale=ple_scale_val,
                nvfp4_global_scales=nvfp4_global_scales,
                steered_layer_ranks=steered_layer_ranks,
                steered_layer_has_gain=steered_layer_has_gain,
                include_lm_head=True,
                terminal_gather_last_row=True,
                steering_scale_alloc_key=steer_key,
                spec_capture_layer_ids=spec_capture_layers if has_spec else (),
                spec_capture_mode="cand_all" if has_spec else "none",
                spec_capture_full_streams=spec_capture_full_streams,
                spec_capture_mixed_input=spec_capture_mixed_input,
                max_pages_per_seq=max_pages_per_seq,
                first_op_barrier=2,
                gdn_conv_offsets_bf16=gdn_conv_offsets_bf16,
                ple_conv_offset_bf16=ple_conv_offset_bf16,
                ple_hist_offset_i64=ple_hist_offset_i64,
                ple_weight_scale=ple_weight_scale_val,
                ple_active=ple_active_val,
            )
            term_ops = [prep_pre_op, zero_gdn_op, *term_transformer_ops, *bucket_absorb_ops]
            _emit_live_sample_and_finalize(term_ops, fs_pre_off)
            prefill_programs_serialized.append({"name": f"prefill_{bcap}", "ops": prefill_only_ops})
            term_prefill_programs_serialized.append({"name": f"terminal_prefill_{bcap}", "ops": term_ops})

        dec_live_ops = [prep_dec_op, *decode_b1_ops]
        if spec_mode == "dflash2" and df_meta is not None:
            dec_live_ops.extend(
                _build_qwen4_dflash2_context_absorb_ops(
                    df_meta=df_meta,
                    m=1,
                    alloc_ids=alloc_ids,
                    param_arena=param_arena,
                    pso_map=pso_map,
                    scratch_layout=scratch_layout,
                    num_state_rows=live_num_state_rows,
                    draft_window=draft_window,
                    slot_alloc_key="abi.state_slot_ids",
                    pos_alloc_key="abi.input_positions",
                    has_count_buf=0,
                    barrier_first=2,
                )
            )
        elif spec_mode == "mtp" and mtp_meta is not None:
            dec_live_ops.extend(
                _build_qwen4_mtp_kv_absorb_ops(
                    cfg=config,
                    mtp_meta=mtp_meta,
                    m=1,
                    alloc_ids=alloc_ids,
                    param_arena=param_arena,
                    pso_map=pso_map,
                    scratch_layout=scratch_layout,
                    num_state_rows=live_num_state_rows,
                    draft_window=draft_window,
                    slot_alloc_key="abi.state_slot_ids",
                    pos_alloc_key="abi.input_positions",
                    has_count_buf=0,
                    commit_to_pool=True,
                    commit_row_alloc_key="zero_f32",
                    barrier_first=2,
                )
            )
        _emit_live_sample_and_finalize(dec_live_ops, fs_dec_off)

        programs_serialized.extend(prefill_programs_serialized)
        programs_serialized.extend(term_prefill_programs_serialized)
        programs_serialized.append({"name": "decode_b1", "ops": dec_live_ops})
        if has_spec:
            cont_row_stride_f32 = cont_spec.row_bytes // 4
            spec_p_off = param_arena.add(
                f"q4_spec_fp_{spec_mode}_{spec_draft_k}_{spec_verify_m}_{config.vocab_size}_{eos_tok}",
                _pack_qwen4_spec_forge_params(
                    max_draft_k=spec_draft_k,
                    verify_m=spec_verify_m,
                    vocab_size=config.vocab_size,
                    page_tokens=config.page_tokens,
                    max_pages_per_seq=max_pages_per_seq,
                    c_cap=lane_cap,
                    t_cap=T,
                    num_state_rows=live_num_state_rows,
                    ring_capacity=ring_capacity,
                    mask_token_id=spec_mask_tok,
                    eos_token_id=eos_tok,
                    temperature=QWEN4_35B_A3B_DEFAULT_SAMPLING.temperature,
                    top_p=QWEN4_35B_A3B_DEFAULT_SAMPLING.top_p,
                    top_k=min(QWEN4_35B_A3B_DEFAULT_SAMPLING.top_k, config.vocab_size),
                ),
            )
            # Stage A.0: Prepare speculative inputs & dynamic GrainRingVerifyParams
            spec_ops: list[dict[str, Any]] = [
                _dispatch_op(
                    pso_map["qwen4_prepare_spec_step"],
                    (1, 1, 1),
                    (1, 1, 1),
                    [
                        (0, alloc_ids["abi.request_slots"], 0),
                        (1, alloc_ids["abi.request_gens"], 0),
                        (2, alloc_ids["abi.pending_tokens"], 0),
                        (3, alloc_ids["abi.decode_positions"], 0),
                        (4, alloc_ids["abi.consumed_tokens"], 0),
                        (5, alloc_ids["abi.sampling_seeds"], 0),
                        (6, alloc_ids["abi.sampling_params"], 0),
                        (7, alloc_ids["abi.spec_prefix_limit"], 0),
                        (8, alloc_ids["abi.core_param_steering_scale"], 0),
                        (9, alloc_ids["abi.step_state"], 0),
                        (10, alloc_ids["abi.spec_draft_counts"], 0),
                        (11, alloc_ids["abi.spec_slot_ids"], 0),
                        (12, alloc_ids["abi.spec_base_positions"], 0),
                        (13, alloc_ids["abi.spec_rng_seeds"], 0),
                        (14, alloc_ids["abi.spec_rng_counters"], 0),
                        (15, alloc_ids["abi.draft_block_tokens"], 0),
                        (16, alloc_ids["abi.draft_q_positions"], 0),
                        (17, alloc_ids["abi.draft_k_positions"], 0),
                        (18, alloc_ids["abi.token_steering_scale"], 0),
                        (19, alloc_ids["abi.ring_verify_params"], 0),
                        (20, alloc_ids["abi.lane_completion_in"], 0),
                        (21, alloc_ids["abi.need_first_token"], 0),
                        (22, alloc_ids["abi.spec_commit_slot_ids"], 0),
                        (23, param_aid, spec_p_off),
                    ],
                    barrier_before=0,
                )
            ]
            # Stage A.1: Real GPU DFlash2 (5-layer block-8) or MTP (recursive K=3) draft rollout
            if spec_mode == "dflash2":
                assert df_meta is not None
                spec_ops.extend(
                    _build_qwen4_dflash2_draft_ops(
                        cfg=config,
                        df_meta=df_meta,
                        alloc_ids=alloc_ids,
                        param_arena=param_arena,
                        pso_map=pso_map,
                        scratch_layout=scratch_layout,
                        num_state_rows=live_num_state_rows,
                        draft_window=draft_window,
                    )
                )
            else:
                assert mtp_meta is not None
                spec_ops.extend(
                    _build_qwen4_mtp_draft_ops(
                        cfg=config,
                        arm_name=arm.name,
                        mtp_meta=mtp_meta,
                        alloc_ids=alloc_ids,
                        param_arena=param_arena,
                        pso_map=pso_map,
                        scratch_layout=scratch_layout,
                        nvfp4_global_scales=nvfp4_global_scales,
                        num_state_rows=live_num_state_rows,
                        cont_row_stride_f32=cont_row_stride_f32,
                        draft_window=draft_window,
                    )
                )
            # Stage A -> Stage B bridge: assemble M = K + 1 target verification tokens & KV write slots
            spec_ops.append(
                _dispatch_op(
                    pso_map["qwen4_prepare_spec_verify_batch"],
                    (1, 1, 1),
                    (max(1, spec_verify_m), 1, 1),
                    [
                        (0, alloc_ids["abi.request_slots"], 0),
                        (1, alloc_ids["abi.pending_tokens"], 0),
                        (2, alloc_ids["abi.decode_positions"], 0),
                        (3, alloc_ids["abi.spec_draft_counts"], 0),
                        (4, alloc_ids["abi.spec_draft_tokens"], 0),
                        (5, alloc_ids["abi.page_block_table"], 0),
                        (6, alloc_ids["abi.input_token_ids"], 0),
                        (7, alloc_ids["abi.input_positions"], 0),
                        (8, alloc_ids["abi.state_slot_ids"], 0),
                        (9, alloc_ids["abi.kv_write_slots"], 0),
                        (10, alloc_ids["abi.seq_lens"], 0),
                        (11, alloc_ids["abi.req_idx"], 0),
                        (12, alloc_ids["abi.need_first_token"], 0),
                        (13, param_aid, spec_p_off),
                    ],
                    barrier_before=2,
                )
            )
            # Stage B: Batched M = K + 1 target Qwen4 forward pass with per-candidate FP32 GDN S_t snapshots
            spec_ops.extend(
                _build_qwen4_transformer_ops(
                    cfg=config,
                    arm_name=arm.name,
                    m=spec_verify_m,
                    batch_size=1,
                    mode="spec_verify",
                    alloc_ids=alloc_ids,
                    param_arena=param_arena,
                    pso_map=pso_map,
                    scratch_layout=scratch_layout,
                    cont_row_bytes=cont_spec.row_bytes,
                    gdn_state_offsets_f32=gdn_state_offsets_f32,
                    num_state_rows=live_num_state_rows,
                    num_kv_pages=live_num_kv_pages,
                    kv_suffix=kv_suffix,
                    ple_rows=ple_rows,
                    ple_scale=ple_scale_val,
                    nvfp4_global_scales=nvfp4_global_scales,
                    steered_layer_ranks=steered_layer_ranks,
                    steered_layer_has_gain=steered_layer_has_gain,
                    include_lm_head=True,
                    steering_scale_alloc_key=steer_key,
                    spec_capture_layer_ids=spec_capture_layers,
                    spec_capture_mode="cand_all",
                    spec_capture_full_streams=spec_capture_full_streams,
                    spec_capture_mixed_input=spec_capture_mixed_input,
                    override_first_token_normed=True,
                    max_pages_per_seq=max_pages_per_seq,
                    first_op_barrier=2,
                    gdn_conv_offsets_bf16=gdn_conv_offsets_bf16,
                    ple_conv_offset_bf16=ple_conv_offset_bf16,
                    ple_hist_offset_i64=ple_hist_offset_i64,
                    ple_weight_scale=ple_weight_scale_val,
                    ple_active=ple_active_val,
                )
            )
            # Stage C.1: ring_verify_accept -> clear/finalize ABI 6 (trims spec_accepted_count on EOS/max_tokens)
            spec_ops.append(
                _dispatch_op(
                    pso_map["ring_verify_accept"],
                    (1, 1, 1),
                    (256, 1, 1),
                    [
                        (0, alloc_ids["abi.logits_out"], 0),
                        (1, alloc_ids["abi.spec_draft_tokens"], 0),
                        (2, alloc_ids["abi.spec_draft_probs"], 0),
                        (3, alloc_ids["abi.spec_draft_counts"], 0),
                        (4, alloc_ids["abi.spec_slot_ids"], 0),
                        (5, alloc_ids["abi.spec_rng_seeds"], 0),
                        (6, alloc_ids["abi.spec_rng_counters"], 0),
                        (7, alloc_ids["abi.spec_accepted_count"], 0),
                        (8, alloc_ids["abi.spec_emitted_tokens"], 0),
                        (9, alloc_ids["abi.ring_verify_params"], 0),
                    ],
                    barrier_before=2,
                )
            )
            spec_ops.append(
                _dispatch_op(
                    pso_map["qwen4_clear_completion_frame"],
                    (1, 1, 1),
                    (max(1, lane_cap), 1, 1),
                    [
                        (0, alloc_ids["executor.frame_index"], 0),
                        (1, alloc_ids["executor.submission_sequence"], 0),
                        (2, alloc_ids["executor.completion_records"], 0),
                        (3, param_aid, fs_dec_off),
                    ],
                    barrier_before=2,
                )
            )
            spec_ops.append(
                _dispatch_op(
                    pso_map["qwen4_finalize_speculative_abi6"],
                    (1, 1, 1),
                    (1, 1, 1),
                    [
                        (0, alloc_ids["abi.request_slots"], 0),
                        (1, alloc_ids["abi.lane_completion_in"], 0),
                        (2, alloc_ids["abi.spec_accepted_count"], 0),
                        (3, alloc_ids["abi.spec_emitted_tokens"], 0),
                        (4, alloc_ids["abi.spec_draft_counts"], 0),
                        (5, alloc_ids["abi.spec_rng_counters"], 0),
                        (6, alloc_ids["executor.frame_index"], 0),
                        (7, alloc_ids["executor.submission_sequence"], 0),
                        (8, alloc_ids["abi.step_state"], 0),
                        (9, alloc_ids["executor.completion_records"], 0),
                        (10, param_aid, spec_p_off),
                    ],
                    barrier_before=2,
                )
            )
            # Stage C.2: Rotated ring advance/rollback (#120) + lossless FP32 GDN S_t & hidden commit to trimmed (emit_n - 1)
            spec_ops.append(
                _dispatch_op(
                    pso_map["ring_commit_advance"],
                    (1, 1, 1),
                    (32, 1, 1),
                    [
                        (0, alloc_ids["abi.spec_commit_slot_ids"], 0),
                        (1, alloc_ids["abi.spec_accepted_count"], 0),
                        (2, alloc_ids["abi.spec_emitted_tokens"], 0),
                        (3, alloc_ids["abi.spec_base_positions"], 0),
                        (4, alloc_ids["state.ring_head"], 0),
                        (5, alloc_ids["state.ring_count"], 0),
                        (6, alloc_ids["state.ring_token_pos"], 0),
                        (7, alloc_ids["state.ring_token_ids"], 0),
                        (8, alloc_ids["state.ring_valid"], 0),
                        (9, alloc_ids["abi.ring_verify_params"], 0),
                    ],
                    barrier_before=2,
                )
            )
            spec_ops.append(
                _dispatch_op(
                    pso_map["ring_rollback_discard"],
                    (1, 1, 1),
                    (32, 1, 1),
                    [
                        (0, alloc_ids["abi.spec_commit_slot_ids"], 0),
                        (1, alloc_ids["abi.spec_accepted_count"], 0),
                        (2, alloc_ids["abi.spec_draft_counts"], 0),
                        (3, alloc_ids["state.ring_head"], 0),
                        (4, alloc_ids["state.ring_token_pos"], 0),
                        (5, alloc_ids["state.ring_token_ids"], 0),
                        (6, alloc_ids["state.ring_valid"], 0),
                        (7, alloc_ids["abi.ring_verify_params"], 0),
                    ],
                    barrier_before=2,
                )
            )
            hidden_elems = (
                config.num_hc_streams * config.hidden_size
                if spec_capture_full_streams
                else len(spec_capture_layers) * config.hidden_size
            )
            commit_p_off = param_arena.add(
                f"q4_spec_commit_{cont_row_stride_f32}_{live_num_state_rows}_{spec_verify_m}_{hidden_elems}",
                _pack_qwen4_spec_commit_params(
                    state_row_stride_f32=cont_row_stride_f32,
                    num_state_rows=live_num_state_rows,
                    max_verify_m=spec_verify_m,
                    hidden_elems=hidden_elems,
                ),
            )
            spec_ops.append(
                _dispatch_op(
                    pso_map["qwen4_gdn_spec_commit_fp32"],
                    (((cont_row_stride_f32 + 3) // 4 + 255) // 256, 1, 1),
                    (256, 1, 1),
                    [
                        (0, alloc_ids["abi.spec_commit_slot_ids"], 0),
                        (1, alloc_ids["abi.spec_accepted_count"], 0),
                        (2, alloc_ids["state.spec_gdn_snapshots"], 0),
                        (3, alloc_ids["state.continuation_pool"], 0),
                        (4, param_aid, commit_p_off),
                    ],
                    barrier_before=2,
                )
            )
            if spec_mode == "mtp" and mtp_meta is not None:
                # Absorb accepted (h[pos-1], x[pos]) pairs into persistent MTP KV ring BEFORE
                # qwen4_spec_commit_hidden_bf16 overwrites state.spec_target_hidden[slot]!
                spec_ops.extend(
                    _build_qwen4_mtp_kv_absorb_ops(
                        cfg=config,
                        mtp_meta=mtp_meta,
                        m=spec_verify_m,
                        alloc_ids=alloc_ids,
                        param_arena=param_arena,
                        pso_map=pso_map,
                        scratch_layout=scratch_layout,
                        num_state_rows=live_num_state_rows,
                        draft_window=draft_window,
                        slot_alloc_key="abi.spec_commit_slot_ids",
                        pos_alloc_key="abi.input_positions",
                        has_count_buf=1,
                        count_alloc_key="abi.spec_accepted_count",
                        commit_to_pool=False,
                        barrier_first=2,
                    )
                )
            spec_ops.append(
                _dispatch_op(
                    pso_map["qwen4_spec_commit_hidden_bf16"],
                    ((hidden_elems + 255) // 256, 1, 1),
                    (256, 1, 1),
                    [
                        (0, alloc_ids["abi.spec_commit_slot_ids"], 0),
                        (1, alloc_ids["abi.spec_accepted_count"], 0),
                        (2, scratch_aid, scratch_layout["spec_cand_hidden"]),
                        (3, alloc_ids["state.spec_target_hidden"], 0),
                        (4, param_aid, commit_p_off),
                    ],
                    barrier_before=2 if spec_mode == "mtp" else 0,
                )
            )
            if spec_mode == "dflash2" and df_meta is not None:
                spec_ops.extend(
                    _build_qwen4_dflash2_context_absorb_ops(
                        df_meta=df_meta,
                        m=spec_verify_m,
                        alloc_ids=alloc_ids,
                        param_arena=param_arena,
                        pso_map=pso_map,
                        scratch_layout=scratch_layout,
                        num_state_rows=live_num_state_rows,
                        draft_window=draft_window,
                        slot_alloc_key="abi.spec_commit_slot_ids",
                        pos_alloc_key="abi.input_positions",
                        has_count_buf=1,
                        count_alloc_key="abi.spec_accepted_count",
                        barrier_first=2,
                    )
                )
            programs_serialized.append({"name": spec_prog_name, "ops": spec_ops})
    else:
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
            num_state_rows=live_num_state_rows,
            num_kv_pages=live_num_kv_pages,
            kv_suffix=kv_suffix,
            ple_rows=ple_rows,
            ple_scale=ple_scale_val,
            nvfp4_global_scales=nvfp4_global_scales,
            steered_layer_ranks=steered_layer_ranks,
            steered_layer_has_gain=steered_layer_has_gain,
            include_lm_head=True,
            terminal_gather_last_row=False,
            steering_scale_alloc_key=steer_key,
            spec_capture_layer_ids=(),
            spec_capture_mode="none",
            spec_capture_full_streams=spec_capture_full_streams,
            spec_capture_mixed_input=spec_capture_mixed_input,
            max_pages_per_seq=max_pages_per_seq,
            first_op_barrier=0,
            gdn_conv_offsets_bf16=gdn_conv_offsets_bf16,
            ple_conv_offset_bf16=ple_conv_offset_bf16,
            ple_hist_offset_i64=ple_hist_offset_i64,
            ple_weight_scale=ple_weight_scale_val,
            ple_active=ple_active_val,
        )
        programs_serialized = [
            {"name": "decode_b1", "ops": decode_b1_ops},
            {"name": f"terminal_prefill_{prefill_cap}", "ops": prefill_ops},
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

        resolved_model_id = model_id or (
            "local-inference-lab/Qwen4-35B-A3B-NVFP4"
            if (real_ckpt is not None and (real_ckpt / "hf_quant_config.json").is_file())
            else ("nvidia/Qwen4-35B-A3B-NVFP4" if real_ckpt is not None else "Qwen/Qwen4-35B-A3B")
        )
        identity_hash = hashlib.blake2b(
            f"{resolved_model_id}|{arm.name}|{kv_suffix}|{spec_mode}|{ple_mode}|L{config.num_hidden_layers}|H{config.hidden_size}|E{config.num_local_experts}|steer={len(steered_layer_ranks)}".encode("utf-8"),
            digest_size=12,
        ).hexdigest()

        def _make_contract_dict(*, include_core_param_binding: bool) -> dict[str, Any]:
            graphs_c: list[dict[str, Any]] = []
            if include_live_serving:
                for bcap in resolved_prefill_buckets:
                    graphs_c.append(
                        {
                            "name": f"prefill_{bcap}",
                            "kind": "prefill",
                            "batch_capacity": 1,
                            "token_capacity": bcap,
                            "prefill_capacity": bcap,
                            "packed_token_capacity": bcap,
                            "state_rows_per_request": 1,
                            "inputs": _common_inputs(include_core_param_binding=include_core_param_binding, kind="prefill"),
                        }
                    )
            graphs_c.append(
                {
                    "name": "decode_b1",
                    "kind": "decode",
                    "batch_capacity": 1,
                    "token_capacity": 1,
                    "prefill_capacity": 0,
                    "packed_token_capacity": 1,
                    "state_rows_per_request": 1,
                    "inputs": _common_inputs(include_core_param_binding=include_core_param_binding, kind="decode"),
                }
            )
            for bcap in resolved_prefill_buckets:
                graphs_c.append(
                    {
                        "name": f"terminal_prefill_{bcap}",
                        "kind": "terminal_prefill",
                        "batch_capacity": 1,
                        "token_capacity": bcap,
                        "prefill_capacity": bcap,
                        "packed_token_capacity": bcap,
                        "state_rows_per_request": 1,
                        "inputs": _common_inputs(include_core_param_binding=include_core_param_binding, kind="terminal_prefill"),
                    }
                )
            if include_live_serving and has_spec:
                graphs_c.append(
                    {
                        "name": spec_prog_name,
                        "kind": "speculative",
                        "batch_capacity": 1,
                        "token_capacity": spec_verify_m,
                        "prefill_capacity": 0,
                        "draft_tokens": spec_draft_k,
                        "verify_tokens": spec_verify_m,
                        "packed_token_capacity": spec_verify_m,
                        "state_rows_per_request": 1,
                        "inputs": _common_inputs(include_core_param_binding=include_core_param_binding, kind="speculative"),
                    }
                )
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
                    "ranges": {
                        "temperature": {"min": 0.01, "max": 2.0},
                        "top_k": {"min": 1, "max": config.vocab_size},
                        "top_p": {"min": 0.01, "max": 1.0},
                        "min_p": {"min": 0.0, "max": 0.99},
                        "repetition_penalty": {"min": 1.0, "max": 2.0},
                        "presence_penalty": {"min": 0.0, "max": 2.0},
                        "frequency_penalty": {"min": 0.0, "max": 2.0},
                    },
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
                "speculative": {
                    "method": spec_mode,
                    "draft_tokens": spec_draft_k if has_spec else 0,
                    "ring_entries": ring_capacity if has_spec else 0,
                    "target_layer_ids": list(spec_capture_layers) if spec_mode == "dflash2" else [],
                    "ple_storage": ple_mode,
                    "valid_vocabulary": config.vocab_size,
                },
                "max_active": max_active,
                "max_sequence_tokens": config.context_limit,
                "prefill_chunk_size": prefill_cap if include_live_serving else RUNG2_PREFILL_CHUNK_SIZE,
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
        payloads.clear()
        gc.collect()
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
                final_path / "publisher.json"
                if final_path.is_dir()
                else final_path.with_suffix(".publisher.json")
            )
            trust_path.write_text(json.dumps(trust_obj, indent=2) + "\n", encoding="utf-8")
        if hasattr(crucible, "release_page_cache") and final_path.exists():
            crucible.release_page_cache([str(final_path)])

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
        speculative_method=spec_mode,
        ple_storage=ple_mode,
        extra_metadata={
            "compile_report": compile_report,
            "scratch_layout": scratch_layout,
            "scratch_bytes": scratch_bytes,
            "max_pages_per_seq": max_pages_per_seq,
            "model_id": resolved_model_id,
            "gdn_state_offsets_f32": gdn_state_offsets_f32,
            "gdn_conv_offsets_bf16": gdn_conv_offsets_bf16,
            "ple_conv_offset_bf16": ple_conv_offset_bf16,
            "ple_hist_offset_i64": ple_hist_offset_i64,
            "ple_weight_scale": ple_weight_scale_val,
            "ple_active": ple_active_val,
            "ple_format": ple_format_val,
            "ple_rows": ple_rows,
            "ple_scale": ple_scale_val,
            "ple_storage": ple_mode,
            "ple_sidecar_path": ple_sidecar_path,
            "speculative_method": spec_mode,
            "program_kind_speculative": PROGRAM_KIND_SPECULATIVE,
            "draft_tokens": spec_draft_k if has_spec else 0,
            "verify_width": spec_verify_m if has_spec else 1,
            "prefill_cap": prefill_cap,
            "prefill_buckets": list(resolved_prefill_buckets),
            "include_live_serving": include_live_serving,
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
        self.gdn_conv_offsets_bf16: dict[int, int] = {
            int(k): int(v) for k, v in bundle.extra_metadata.get("gdn_conv_offsets_bf16", {}).items()
        }
        self.ple_conv_offset_bf16: int = int(bundle.extra_metadata.get("ple_conv_offset_bf16", 0))
        self.ple_hist_offset_i64: int = int(bundle.extra_metadata.get("ple_hist_offset_i64", 0))
        self.ple_weight_scale: float = float(bundle.extra_metadata.get("ple_weight_scale", 0.0))
        self.ple_active: bool = bool(bundle.extra_metadata.get("ple_active", False))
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
            gdn_conv_offsets_bf16=self.gdn_conv_offsets_bf16,
            ple_conv_offset_bf16=self.ple_conv_offset_bf16,
            ple_hist_offset_i64=self.ple_hist_offset_i64,
            ple_weight_scale=self.ple_weight_scale,
            ple_active=self.ple_active,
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
            gdn_conv_offsets_bf16=self.gdn_conv_offsets_bf16,
            ple_conv_offset_bf16=self.ple_conv_offset_bf16,
            ple_hist_offset_i64=self.ple_hist_offset_i64,
            ple_weight_scale=self.ple_weight_scale,
            ple_active=self.ple_active,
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
