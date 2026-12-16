"""Stage 0 / Rung 0 ``qwen3_dense`` recipe declaration for ``Qwen/Qwen3-1.7B`` & ``Qwen/Qwen3-4B``.

Matches PLAN.md §7.4 and ``research/mac-quantization-strategy/report.md`` 1:1:
- Exact ``Qwen/Qwen3-4B`` geometry (36 layers, H=2560, I=9728, 32 Q heads,
  8 KV heads, D=128, vocab_size=151936, QK-RMSNorm, RoPE, SwiGLU,
  page_tokens=64, context_limit=32768).
- Exact ``Qwen/Qwen3-1.7B`` geometry (28 layers, H=2048, I=6144, 16 Q heads,
  8 KV heads, D=128, vocab_size=151936, QK-RMSNorm, RoPE, SwiGLU,
  page_tokens=64, context_limit=32768).
- All 5 export arms: ``bf16`` (Arm A), ``mxfp4`` (Arm B), ``qa8`` (Arm C),
  ``w8a8_int8`` (Arm D), and ``pqa8`` (Arm E).
- Model-card ``DefaultSamplingParameters`` (non-zero temperature, inclusive bounds).
- Exact ``ContinuationPool``, ``PageId`` plane byte math, 33-entry ``Program``
  catalog, and serving residency budget estimator (verifying <= 8 GiB across all
  5 arms on both ``Qwen3-1.7B`` and ``Qwen3-4B``).
"""

from __future__ import annotations

from dataclasses import dataclass

from alloys.recipes._types import (
    CONTINUATION_ALIGN_BYTES,
    INGOT_PAGE_ALIGN_BYTES,
    METAL4_STRIDE_ALIGN_BYTES,
    CacheGeometrySpec,
    CachePlaneSpec,
    ContinuationLayoutSpec,
    DefaultSamplingParameters,
    KvCachePrecision,
    ProgramKind,
    ProgramSpec,
    QuantArmSpec,
    RecipeDeclaration,
    RecipeStatus,
    SamplingBound,
    StateRegionSpec,
    WeightPrecision,
    align_up,
)

# Execution ABI 6 constants for Stage 0 (PLAN.md §4.A & §7.4).
STAGE0_MAX_ACTIVE: int = 4
STAGE0_COMPLETION_CAPACITY_C: int = 4
STAGE0_COMPLETION_TOKEN_CAPACITY_T: int = 8
STAGE0_PREFILL_CHUNK_SIZE: int = 2048
STAGE0_DEFAULT_SNAPSHOT_ROWS: int = 64
STAGE0_SERVING_RESIDENCY_LIMIT_BYTES: int = 8 * (1024**3)  # 8 GiB
STAGE0_PREP_PEAK_LIMIT_BYTES: int = 12 * (1024**3)  # 12 GiB


@dataclass(frozen=True, slots=True)
class Qwen3DenseConfig:
    """Exact geometry and serving contract for dense Qwen3 checkpoints."""

    model_type: str = "qwen3"
    architecture: str = "Qwen3ForCausalLM"
    num_hidden_layers: int = 36
    hidden_size: int = 2560
    intermediate_size: int = 9728
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    vocab_size: int = 151_936
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    max_position_embeddings: int = 40_960
    context_limit: int = 32_768
    page_tokens: int = 64
    tie_word_embeddings: bool = True
    attention_bias: bool = False
    qk_norm: bool = True
    hidden_act: str = "silu"

    def __post_init__(self) -> None:
        if self.model_type != "qwen3":
            raise ValueError(f"Expected model_type='qwen3', got {self.model_type!r}")
        if self.num_hidden_layers <= 0:
            raise ValueError("num_hidden_layers must be positive")
        if self.hidden_size <= 0 or self.intermediate_size <= 0:
            raise ValueError("hidden_size and intermediate_size must be positive")
        if self.num_attention_heads <= 0 or self.num_key_value_heads <= 0:
            raise ValueError("attention head counts must be positive")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})"
            )
        if self.head_dim <= 0 or self.head_dim % 2 != 0:
            raise ValueError(f"head_dim must be a positive even integer, got {self.head_dim}")
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if self.rms_norm_eps <= 0.0:
            raise ValueError("rms_norm_eps must be positive")
        if self.rope_theta <= 0.0:
            raise ValueError("rope_theta must be positive")
        if self.context_limit <= 0 or self.context_limit % self.page_tokens != 0:
            raise ValueError(
                f"context_limit ({self.context_limit}) must be a positive multiple of "
                f"page_tokens ({self.page_tokens})"
            )
        if self.hidden_act != "silu":
            raise ValueError(f"Qwen3DenseConfig expects SwiGLU 'silu', got {self.hidden_act!r}")

    @property
    def gqa_group_size(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def q_proj_out_features(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_proj_out_features(self) -> int:
        return self.num_key_value_heads * self.head_dim


QWEN3_4B_GEOMETRY = Qwen3DenseConfig()

QWEN3_1_7B_GEOMETRY = Qwen3DenseConfig(
    num_hidden_layers=28,
    hidden_size=2048,
    intermediate_size=6144,
    num_attention_heads=16,
    num_key_value_heads=8,
    head_dim=128,
    vocab_size=151_936,
    tie_word_embeddings=True,
    rms_norm_eps=1e-6,
    rope_theta=1_000_000.0,
)


# Verified Qwen/Qwen3-4B model-card sampling recommendations (never read from
# generation_config.json). Temperature is strictly > 0 per PLAN.md §4.C.
QWEN3_4B_DEFAULT_SAMPLING = DefaultSamplingParameters(
    temperature=0.6,
    top_p=0.95,
    top_k=20,
    min_p=0.0,
    presence_penalty=0.0,
    repetition_penalty=1.0,
    temperature_bounds=SamplingBound(0.01, 2.0),
    top_p_bounds=SamplingBound(0.01, 1.0),
    top_k_bounds=SamplingBound(1, QWEN3_4B_GEOMETRY.vocab_size),
    min_p_bounds=SamplingBound(0.0, 0.99),
    presence_penalty_bounds=SamplingBound(0.0, 2.0),
    repetition_penalty_bounds=SamplingBound(1.0, 2.0),
    source="Qwen/Qwen3-4B official model card (thinking mode recommendation; never read from generation_config.json)",
)


ARM_BF16 = QuantArmSpec(
    name="bf16",
    description="Arm A (Exact Reference): exact BF16 weights + exact BF16 KV cache",
    linear_precision=WeightPrecision.BF16,
    kv_proj_precision=WeightPrecision.BF16,
    norm_precision=WeightPrecision.BF16,
    lm_head_precision=WeightPrecision.BF16,
    embedding_precision=WeightPrecision.BF16,
    kv_cache_precision=KvCachePrecision.BF16,
    weight_group_size=None,
    weight_bits_per_param=16.0,
    kv_bits_per_element=16.0,
    scale_dtype=None,
    requires_bfloat_to_half_pow2_prescale=False,
    requires_int8_act_quant_dispatch=False,
)

ARM_MXFP4 = QuantArmSpec(
    name="mxfp4",
    description=(
        "Arm B (Mac-Native Float): OCP MXFP4 (E2M1, g32, UE8M0) linear projections + "
        "exact BF16 K/V projections, norms & lm_head + FP8 (E4M3) KV cache"
    ),
    linear_precision=WeightPrecision.MXFP4,
    kv_proj_precision=WeightPrecision.BF16,
    norm_precision=WeightPrecision.BF16,
    lm_head_precision=WeightPrecision.BF16,
    embedding_precision=WeightPrecision.BF16,
    kv_cache_precision=KvCachePrecision.FP8_E4M3,
    weight_group_size=32,
    weight_bits_per_param=4.25,
    kv_bits_per_element=8.5,
    scale_dtype="ue8m0",
    requires_bfloat_to_half_pow2_prescale=True,
    requires_int8_act_quant_dispatch=False,
)

ARM_QA8 = QuantArmSpec(
    name="qa8",
    description=(
        "Arm C (Mac-Native Integer): signed INT4 g64 QA8 (int8_t x int4b_format -> int32_t) "
        "linear projections + exact BF16 K/V projections, norms & lm_head + FP8 (E4M3) KV cache"
    ),
    linear_precision=WeightPrecision.INT4_QA8,
    kv_proj_precision=WeightPrecision.BF16,
    norm_precision=WeightPrecision.BF16,
    lm_head_precision=WeightPrecision.BF16,
    embedding_precision=WeightPrecision.BF16,
    kv_cache_precision=KvCachePrecision.FP8_E4M3,
    weight_group_size=64,
    weight_bits_per_param=4.5,
    kv_bits_per_element=8.5,
    scale_dtype="bf16",
    requires_bfloat_to_half_pow2_prescale=False,
    requires_int8_act_quant_dispatch=True,
)

ARM_W8A8_INT8 = QuantArmSpec(
    name="w8a8_int8",
    description=(
        "Arm D (Quality-First Long-K INT8): per-channel symmetric W8A8 INT8 linear projections "
        "(63.84 TOPS M5 Pro NAX) + exact BF16 K/V projections, norms & lm_head + FP8 (E4M3) KV cache"
    ),
    linear_precision=WeightPrecision.W8A8_INT8,
    kv_proj_precision=WeightPrecision.BF16,
    norm_precision=WeightPrecision.BF16,
    lm_head_precision=WeightPrecision.BF16,
    embedding_precision=WeightPrecision.BF16,
    kv_cache_precision=KvCachePrecision.FP8_E4M3,
    weight_group_size=None,
    weight_bits_per_param=8.0,
    kv_bits_per_element=8.5,
    scale_dtype="fp32",
    requires_bfloat_to_half_pow2_prescale=False,
    requires_int8_act_quant_dispatch=True,
)

ARM_PQA8 = QuantArmSpec(
    name="pqa8",
    description=(
        "Arm E (Progressive Long-K W4A8): QServe two-level progressive UINT4->INT8 ([-119, 119] "
        "protective range, g128) linear projections + exact BF16 K/V projections, norms & lm_head "
        "+ FP8 (E4M3) KV cache"
    ),
    linear_precision=WeightPrecision.PQA8,
    kv_proj_precision=WeightPrecision.BF16,
    norm_precision=WeightPrecision.BF16,
    lm_head_precision=WeightPrecision.BF16,
    embedding_precision=WeightPrecision.BF16,
    kv_cache_precision=KvCachePrecision.FP8_E4M3,
    weight_group_size=128,
    weight_bits_per_param=4.125,
    kv_bits_per_element=8.5,
    scale_dtype="fp32",
    requires_bfloat_to_half_pow2_prescale=False,
    requires_int8_act_quant_dispatch=True,
)

ARM_MXFP8 = QuantArmSpec(
    name="mxfp8",
    description=(
        "Arm A2 (Negative Control — OCP MXFP8): OCP MXFP8 (E4M3, g32, UE8M0) linear projections "
        "(20.81 TF M5 Pro — 3x slower than INT8) + exact BF16 K/V projections, norms & lm_head "
        "+ FP8 (E4M3) KV cache"
    ),
    linear_precision=WeightPrecision.MXFP8,
    kv_proj_precision=WeightPrecision.BF16,
    norm_precision=WeightPrecision.BF16,
    lm_head_precision=WeightPrecision.BF16,
    embedding_precision=WeightPrecision.BF16,
    kv_cache_precision=KvCachePrecision.FP8_E4M3,
    weight_group_size=32,
    weight_bits_per_param=8.25,
    kv_bits_per_element=8.5,
    scale_dtype="ue8m0",
    requires_bfloat_to_half_pow2_prescale=False,
    requires_int8_act_quant_dispatch=False,
)

QWEN3_DENSE_ARMS: tuple[QuantArmSpec, ...] = (
    ARM_BF16,
    ARM_MXFP4,
    ARM_QA8,
    ARM_W8A8_INT8,
    ARM_PQA8,
    ARM_MXFP8,
)


QWEN3_DENSE_RECIPE = RecipeDeclaration(
    name="qwen3_dense",
    stage="stage0",
    milestone="M1",
    status=RecipeStatus.IMPLEMENTED,
    model_types=("qwen3",),
    architectures=("Qwen3ForCausalLM",),
    canonical_model_id="Qwen/Qwen3-4B",
    default_sampling=QWEN3_4B_DEFAULT_SAMPLING,
    quant_arms=QWEN3_DENSE_ARMS,
    implemented_module="alloys.recipes.qwen3_dense",
    notes=(
        "Stage 0 / Rung 0 dense GQA target (Qwen3-1.7B 28L/H=2048 & Qwen3-4B 36L/H=2560, "
        "D=128, QK-RMSNorm, RoPE, SwiGLU) qualifying BF16, OCP MXFP4, signed INT4 QA8, "
        "long-K W8A8 INT8, and progressive W4A8 PQA8 arms under <= 8 GiB serving residency."
    ),
)


def build_qwen3_continuation_layout(
    config: Qwen3DenseConfig = QWEN3_4B_GEOMETRY,
    *,
    max_active: int = STAGE0_MAX_ACTIVE,
    state_rows_per_request: int = 1,
    snapshot_rows: int = STAGE0_DEFAULT_SNAPSHOT_ROWS,
) -> ContinuationLayoutSpec:
    """Construct the exact 256-byte-aligned ``ContinuationPool`` layout for ``qwen3_dense``.

    Regions per row (all offsets and ``row_bytes`` are multiples of 256 bytes):
    1. ``final_hidden``: ``bf16[H]`` saved final hidden vector for ``Resume`` on exact prompt hit.
    2. ``cursor_meta``: rotary offset, ``consumed_tokens``, ``generated_tokens``,
       ``draft_cache_consumed``, ``last_token_id``, ``slot_flags``, ``generation``.
    3. ``philox_rng``: per-slot ``Philox-4x32-10`` state (key, counter, subsequence, word offset).
    """
    final_hidden_bytes = config.hidden_size * 2  # BF16
    offset_cursor = align_up(final_hidden_bytes, CONTINUATION_ALIGN_BYTES)

    # 6 x int64 + 2 x int32 = 56 bytes (padded to 256 B boundary).
    cursor_meta_bytes = 56
    offset_rng = align_up(offset_cursor + cursor_meta_bytes, CONTINUATION_ALIGN_BYTES)

    # Philox-4x32-10: key uint32[2] (8B) + counter uint32[4] (16B) +
    # subsequence uint64 (8B) + word_offset uint64 (8B) = 40 bytes.
    philox_rng_bytes = 40
    row_bytes = align_up(offset_rng + philox_rng_bytes, CONTINUATION_ALIGN_BYTES)

    regions = (
        StateRegionSpec(
            name="final_hidden",
            offset_bytes=0,
            size_bytes=final_hidden_bytes,
            dtype="bf16",
            description=f"Saved final hidden vector bf16[{config.hidden_size}] for Resume",
        ),
        StateRegionSpec(
            name="cursor_meta",
            offset_bytes=offset_cursor,
            size_bytes=cursor_meta_bytes,
            dtype="struct<6xi64,2xi32>",
            description="Rotary position, consumed/generated cursors, last token, generation",
        ),
        StateRegionSpec(
            name="philox_rng",
            offset_bytes=offset_rng,
            size_bytes=philox_rng_bytes,
            dtype="struct<6xu32,2xu64>",
            description="Per-slot Philox-4x32-10 RNG state (batch-packing invariant)",
        ),
    )
    return ContinuationLayoutSpec(
        max_active=max_active,
        state_rows_per_request=state_rows_per_request,
        snapshot_rows=snapshot_rows,
        regions=regions,
        row_bytes=row_bytes,
    )


def _coerce_kv_precision(kv_precision: KvCachePrecision | str) -> KvCachePrecision:
    """Normalize a ``KvCachePrecision`` enum or CLI string (``bf16``/``fp8``/``4o6``/``int8``)."""
    if isinstance(kv_precision, KvCachePrecision):
        return kv_precision
    key = str(kv_precision).strip().lower()
    mapping = {
        "bf16": KvCachePrecision.BF16,
        "fp8": KvCachePrecision.FP8_E4M3,
        "fp8_e4m3": KvCachePrecision.FP8_E4M3,
        "int8": KvCachePrecision.INT8,
        "4o6": KvCachePrecision.KV_4O6,
        "4o6kv": KvCachePrecision.KV_4O6,
    }
    if key in mapping:
        return mapping[key]
    raise ValueError(
        f"Unsupported kv_precision {kv_precision!r}; expected one of 'bf16', 'fp8', '4o6', 'int8'"
    )


def resolve_kv_cache_precision(
    arm: QuantArmSpec,
    kv_precision: KvCachePrecision | str = "auto",
) -> KvCachePrecision:
    """Resolve explicit ``kv_precision`` override (or ``'auto'`` -> ``arm.kv_cache_precision``)."""
    if isinstance(kv_precision, str) and kv_precision.strip().lower() == "auto":
        return arm.kv_cache_precision
    return _coerce_kv_precision(kv_precision)


def kv_head_bytes_for_precision(
    kv_precision: KvCachePrecision | str,
    head_dim: int,
) -> int:
    """Contiguous per-head bytes in ``K_cache`` / ``V_cache`` matching ``grain``'s KV layout.

    - ``bf16``: ``2 * D`` bytes (``256 B`` for ``D=128``)
    - ``fp8`` / ``int8``: ``D`` bytes (``128 B`` for ``D=128``)
    - ``4o6`` (``4o6kv``): ``9 * (D // 16)`` bytes (``72 B`` for ``D=128``, ``144 B`` for ``D=256``)
    """
    resolved = _coerce_kv_precision(kv_precision)
    if resolved is KvCachePrecision.BF16:
        return head_dim * 2
    if resolved in (KvCachePrecision.FP8_E4M3, KvCachePrecision.INT8):
        return head_dim
    if resolved is KvCachePrecision.KV_4O6:
        if head_dim <= 0 or head_dim % 16 != 0:
            raise ValueError(f"4o6kv requires head_dim % 16 == 0, got {head_dim}")
        return 9 * (head_dim // 16)
    raise ValueError(f"Unsupported kv_precision: {resolved}")


def kv_unit_bytes_for_precision(
    kv_precision: KvCachePrecision | str,
    config: Qwen3DenseConfig = QWEN3_4B_GEOMETRY,
) -> int:
    """Exact bytes per physical KV page per plane (K or V) for one transformer layer."""
    return config.page_tokens * config.num_key_value_heads * kv_head_bytes_for_precision(
        kv_precision, config.head_dim
    )


def build_qwen3_cache_geometry(
    kv_precision: KvCachePrecision | str,
    config: Qwen3DenseConfig = QWEN3_4B_GEOMETRY,
    *,
    contiguous_alloc_pages: int = 4,
) -> CacheGeometrySpec:
    """Build exact unified ``PageId`` plane geometry for BF16, FP8 (E4M3), INT8, or 4o6kv."""
    kv_precision = _coerce_kv_precision(kv_precision)
    elems_per_page_per_layer = config.page_tokens * config.num_key_value_heads * config.head_dim

    if kv_precision is KvCachePrecision.BF16:
        plane_bytes_per_layer = elems_per_page_per_layer * 2
        total_plane_bytes = align_up(
            config.num_hidden_layers * plane_bytes_per_layer, CONTINUATION_ALIGN_BYTES
        )
        planes = (
            CachePlaneSpec(
                name="k_bf16",
                dtype="bf16",
                bytes_per_page_per_layer=plane_bytes_per_layer,
                total_bytes_per_page=total_plane_bytes,
            ),
            CachePlaneSpec(
                name="v_bf16",
                dtype="bf16",
                bytes_per_page_per_layer=plane_bytes_per_layer,
                total_bytes_per_page=total_plane_bytes,
            ),
        )
    elif kv_precision in (KvCachePrecision.FP8_E4M3, KvCachePrecision.INT8):
        # PLAN.md §5: 8.5 bpw = 1 B quantized element + 1 FP16 (2 B) scale per 32 elements.
        if config.head_dim % 32 != 0:
            raise ValueError(f"FP8/INT8 KV requires head_dim % 32 == 0, got {config.head_dim}")
        data_dtype = "fp8_e4m3" if kv_precision is KvCachePrecision.FP8_E4M3 else "int8"
        data_bytes_per_layer = elems_per_page_per_layer
        scale_bytes_per_layer = (elems_per_page_per_layer // 32) * 2
        total_data_bytes = align_up(
            config.num_hidden_layers * data_bytes_per_layer, CONTINUATION_ALIGN_BYTES
        )
        total_scale_bytes = align_up(
            config.num_hidden_layers * scale_bytes_per_layer, CONTINUATION_ALIGN_BYTES
        )
        planes = (
            CachePlaneSpec(
                name=f"k_{data_dtype}",
                dtype=data_dtype,
                bytes_per_page_per_layer=data_bytes_per_layer,
                total_bytes_per_page=total_data_bytes,
            ),
            CachePlaneSpec(
                name=f"v_{data_dtype}",
                dtype=data_dtype,
                bytes_per_page_per_layer=data_bytes_per_layer,
                total_bytes_per_page=total_data_bytes,
            ),
            CachePlaneSpec(
                name="k_scales_fp16",
                dtype="fp16",
                bytes_per_page_per_layer=scale_bytes_per_layer,
                total_bytes_per_page=total_scale_bytes,
            ),
            CachePlaneSpec(
                name="v_scales_fp16",
                dtype="fp16",
                bytes_per_page_per_layer=scale_bytes_per_layer,
                total_bytes_per_page=total_scale_bytes,
            ),
        )
    elif kv_precision is KvCachePrecision.KV_4O6:
        # PLAN.md §5: 4.5 bpw = block-16 E2M1 (0.5 B/elem) + E4M3 scale (1 B / 16 elems).
        if config.head_dim % 16 != 0:
            raise ValueError(f"4o6kv requires head_dim % 16 == 0, got {config.head_dim}")
        data_bytes_per_layer = elems_per_page_per_layer // 2
        scale_bytes_per_layer = elems_per_page_per_layer // 16
        total_data_bytes = align_up(
            config.num_hidden_layers * data_bytes_per_layer, CONTINUATION_ALIGN_BYTES
        )
        total_scale_bytes = align_up(
            config.num_hidden_layers * scale_bytes_per_layer, CONTINUATION_ALIGN_BYTES
        )
        planes = (
            CachePlaneSpec(
                name="k_4o6_e2m1",
                dtype="fp4_e2m1",
                bytes_per_page_per_layer=data_bytes_per_layer,
                total_bytes_per_page=total_data_bytes,
            ),
            CachePlaneSpec(
                name="v_4o6_e2m1",
                dtype="fp4_e2m1",
                bytes_per_page_per_layer=data_bytes_per_layer,
                total_bytes_per_page=total_data_bytes,
            ),
            CachePlaneSpec(
                name="k_4o6_e4m3",
                dtype="fp8_e4m3",
                bytes_per_page_per_layer=scale_bytes_per_layer,
                total_bytes_per_page=total_scale_bytes,
            ),
            CachePlaneSpec(
                name="v_4o6_e4m3",
                dtype="fp8_e4m3",
                bytes_per_page_per_layer=scale_bytes_per_layer,
                total_bytes_per_page=total_scale_bytes,
            ),
        )
    else:
        raise ValueError(f"Unsupported kv_precision: {kv_precision}")

    return CacheGeometrySpec(
        num_kv_layers=config.num_hidden_layers,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        page_tokens=config.page_tokens,
        context_limit=config.context_limit,
        kv_precision=kv_precision,
        planes=planes,
        contiguous_alloc_pages=contiguous_alloc_pages,
    )


def build_qwen3_program_catalog(
    *,
    max_active: int = STAGE0_MAX_ACTIVE,
) -> tuple[ProgramSpec, ...]:
    """Enumerate the exact Stage 0 ``Program`` catalog specified in PLAN.md §7.4.

    Catalog (33 programs at ``max_active=4``):
    - ``Init``, ``Restore``, ``Snapshot``, ``Decode``, ``Resume`` at ``B in {1, 2, 4}``
    - ``Prefill`` (encoder-only) & ``TerminalPrefill`` at ``B = 1``,
      tokens in ``{128, 256, 512, 1024, 1536, 2048}``
    - ``Mixed`` at ``B in {2, 4}``, ``W = 1``, prefill tokens in ``{128, 256, 512}``
    """
    if max_active != 4:
        raise ValueError(f"Stage 0 catalog is specified for max_active=4, got {max_active}")

    batch_sizes = (1, 2, 4)
    prefill_buckets = (128, 256, 512, 1024, 1536, 2048)
    mixed_batches = (2, 4)
    mixed_prefill_buckets = (128, 256, 512)

    programs: list[ProgramSpec] = []

    for kind in (ProgramKind.INIT, ProgramKind.RESTORE, ProgramKind.SNAPSHOT):
        for b in batch_sizes:
            programs.append(
                ProgramSpec(
                    kind=kind,
                    batch_size=b,
                    decode_width=0,
                    allows_dual_frame_pipeline=False,
                )
            )

    for b in batch_sizes:
        programs.append(
            ProgramSpec(
                kind=ProgramKind.DECODE,
                batch_size=b,
                decode_width=1,
                allows_dual_frame_pipeline=True,
            )
        )

    for b in batch_sizes:
        programs.append(
            ProgramSpec(
                kind=ProgramKind.RESUME,
                batch_size=b,
                decode_width=1,
                allows_dual_frame_pipeline=False,
            )
        )

    for tokens in prefill_buckets:
        programs.append(
            ProgramSpec(
                kind=ProgramKind.PREFILL,
                batch_size=1,
                prefill_tokens=tokens,
                decode_width=0,
                skips_lm_head=True,
                allows_dual_frame_pipeline=False,
            )
        )

    for tokens in prefill_buckets:
        programs.append(
            ProgramSpec(
                kind=ProgramKind.TERMINAL_PREFILL,
                batch_size=1,
                prefill_tokens=tokens,
                decode_width=0,
                skips_lm_head=False,
                allows_dual_frame_pipeline=False,
            )
        )

    for b in mixed_batches:
        for tokens in mixed_prefill_buckets:
            programs.append(
                ProgramSpec(
                    kind=ProgramKind.MIXED,
                    batch_size=b,
                    prefill_tokens=tokens,
                    decode_width=1,
                    skips_lm_head=False,
                    allows_dual_frame_pipeline=False,
                    binds_prefill_row=True,
                )
            )

    return tuple(programs)


@dataclass(frozen=True, slots=True)
class TensorContractEntry:
    """Single checkpoint tensor mapping entry with exact storage layout contract."""

    hf_name: str
    out_features: int
    in_features: int
    precision: WeightPrecision
    group_size: int | None
    padded_in_features: int
    data_bytes: int
    scale_bytes: int
    bias_bytes: int
    l1_scale_bytes: int = 0

    @property
    def total_raw_bytes(self) -> int:
        return self.data_bytes + self.scale_bytes + self.bias_bytes + self.l1_scale_bytes

    @property
    def aligned_ingot_bytes(self) -> int:
        total = align_up(self.data_bytes, INGOT_PAGE_ALIGN_BYTES)
        if self.scale_bytes > 0:
            total += align_up(self.scale_bytes, INGOT_PAGE_ALIGN_BYTES)
        if self.bias_bytes > 0:
            total += align_up(self.bias_bytes, INGOT_PAGE_ALIGN_BYTES)
        if self.l1_scale_bytes > 0:
            total += align_up(self.l1_scale_bytes, INGOT_PAGE_ALIGN_BYTES)
        return total


def _matrix_entry(
    hf_name: str,
    out_features: int,
    in_features: int,
    precision: WeightPrecision,
    group_size: int | None,
) -> TensorContractEntry:
    if precision in (WeightPrecision.BF16, WeightPrecision.FP16):
        data_bytes = out_features * in_features * 2
        return TensorContractEntry(
            hf_name=hf_name,
            out_features=out_features,
            in_features=in_features,
            precision=precision,
            group_size=None,
            padded_in_features=in_features,
            data_bytes=data_bytes,
            scale_bytes=0,
            bias_bytes=0,
        )
    if precision is WeightPrecision.MXFP4:
        padded_k = align_up(in_features, 256)
        data_bytes = out_features * (padded_k // 2)
        scale_bytes = out_features * (padded_k // 32)  # UE8M0 1 B per 32 elems
        return TensorContractEntry(
            hf_name=hf_name,
            out_features=out_features,
            in_features=in_features,
            precision=precision,
            group_size=32,
            padded_in_features=padded_k,
            data_bytes=data_bytes,
            scale_bytes=scale_bytes,
            bias_bytes=0,
        )
    if precision is WeightPrecision.INT4_QA8:
        g = 64 if group_size is None else group_size
        padded_k = align_up(in_features, 256)
        data_bytes = out_features * (padded_k // 2)
        groups_per_row = padded_k // g
        scale_bytes = out_features * groups_per_row * 2  # BF16 scales
        bias_bytes = out_features * groups_per_row * 2  # BF16 shifted biases B' = B + 8*S
        return TensorContractEntry(
            hf_name=hf_name,
            out_features=out_features,
            in_features=in_features,
            precision=precision,
            group_size=g,
            padded_in_features=padded_k,
            data_bytes=data_bytes,
            scale_bytes=scale_bytes,
            bias_bytes=bias_bytes,
        )
    if precision is WeightPrecision.W8A8_INT8:
        padded_k = align_up(in_features, 128)
        data_bytes = out_features * padded_k  # int8[N, align_up(K, 128)]
        scale_bytes = out_features * 4  # fp32[N]
        return TensorContractEntry(
            hf_name=hf_name,
            out_features=out_features,
            in_features=in_features,
            precision=precision,
            group_size=None,
            padded_in_features=padded_k,
            data_bytes=data_bytes,
            scale_bytes=scale_bytes,
            bias_bytes=0,
        )
    if precision is WeightPrecision.PQA8:
        g = 128 if group_size is None else group_size
        padded_k = align_up(in_features, 256)
        num_groups = (in_features + g - 1) // g
        data_bytes = out_features * (padded_k // 2)  # u8[N, align_up(K, 256) // 2]
        scale_bytes = out_features * num_groups  # s2: u8[N, G]
        bias_bytes = out_features * num_groups  # z2: u8[N, G]
        l1_scale_bytes = out_features * 4  # s1: fp32[N]
        return TensorContractEntry(
            hf_name=hf_name,
            out_features=out_features,
            in_features=in_features,
            precision=precision,
            group_size=g,
            padded_in_features=padded_k,
            data_bytes=data_bytes,
            scale_bytes=scale_bytes,
            bias_bytes=bias_bytes,
            l1_scale_bytes=l1_scale_bytes,
        )
    if precision is WeightPrecision.MXFP8:
        padded_k = align_up(in_features, 128)
        data_bytes = out_features * padded_k
        scale_bytes = out_features * (padded_k // 32)
        return TensorContractEntry(
            hf_name=hf_name,
            out_features=out_features,
            in_features=in_features,
            precision=precision,
            group_size=32,
            padded_in_features=padded_k,
            data_bytes=data_bytes,
            scale_bytes=scale_bytes,
            bias_bytes=0,
        )
    raise ValueError(f"Unsupported matrix precision for qwen3_dense: {precision}")


def _vector_entry(
    hf_name: str,
    length: int,
    precision: WeightPrecision,
) -> TensorContractEntry:
    if precision not in (WeightPrecision.BF16, WeightPrecision.FP16):
        raise ValueError(f"Norm vectors must remain exact BF16/FP16, got {precision}")
    return TensorContractEntry(
        hf_name=hf_name,
        out_features=1,
        in_features=length,
        precision=precision,
        group_size=None,
        padded_in_features=length,
        data_bytes=length * 2,
        scale_bytes=0,
        bias_bytes=0,
    )


def checkpoint_tensor_map(
    arm: QuantArmSpec,
    config: Qwen3DenseConfig = QWEN3_4B_GEOMETRY,
) -> tuple[TensorContractEntry, ...]:
    """Enumerate every HuggingFace ``Qwen/Qwen3-4B`` tensor with its arm-specific contract."""
    entries: list[TensorContractEntry] = [
        _matrix_entry(
            "model.embed_tokens.weight",
            config.vocab_size,
            config.hidden_size,
            arm.embedding_precision,
            None,
        )
    ]

    for layer in range(config.num_hidden_layers):
        prefix = f"model.layers.{layer}"
        entries.extend(
            (
                _vector_entry(f"{prefix}.input_layernorm.weight", config.hidden_size, arm.norm_precision),
                _matrix_entry(
                    f"{prefix}.self_attn.q_proj.weight",
                    config.q_proj_out_features,
                    config.hidden_size,
                    arm.linear_precision,
                    arm.weight_group_size,
                ),
                _matrix_entry(
                    f"{prefix}.self_attn.k_proj.weight",
                    config.kv_proj_out_features,
                    config.hidden_size,
                    arm.kv_proj_precision,
                    None,
                ),
                _matrix_entry(
                    f"{prefix}.self_attn.v_proj.weight",
                    config.kv_proj_out_features,
                    config.hidden_size,
                    arm.kv_proj_precision,
                    None,
                ),
                _matrix_entry(
                    f"{prefix}.self_attn.o_proj.weight",
                    config.hidden_size,
                    config.q_proj_out_features,
                    arm.linear_precision,
                    arm.weight_group_size,
                ),
                _vector_entry(f"{prefix}.self_attn.q_norm.weight", config.head_dim, arm.norm_precision),
                _vector_entry(f"{prefix}.self_attn.k_norm.weight", config.head_dim, arm.norm_precision),
                _vector_entry(
                    f"{prefix}.post_attention_layernorm.weight",
                    config.hidden_size,
                    arm.norm_precision,
                ),
                _matrix_entry(
                    f"{prefix}.mlp.gate_proj.weight",
                    config.intermediate_size,
                    config.hidden_size,
                    arm.linear_precision,
                    arm.weight_group_size,
                ),
                _matrix_entry(
                    f"{prefix}.mlp.up_proj.weight",
                    config.intermediate_size,
                    config.hidden_size,
                    arm.linear_precision,
                    arm.weight_group_size,
                ),
                _matrix_entry(
                    f"{prefix}.mlp.down_proj.weight",
                    config.hidden_size,
                    config.intermediate_size,
                    arm.linear_precision,
                    arm.weight_group_size,
                ),
            )
        )

    entries.append(_vector_entry("model.norm.weight", config.hidden_size, arm.norm_precision))

    if not config.tie_word_embeddings:
        entries.append(
            _matrix_entry(
                "lm_head.weight",
                config.vocab_size,
                config.hidden_size,
                arm.lm_head_precision,
                None,
            )
        )

    return tuple(entries)


@dataclass(frozen=True, slots=True)
class Qwen3DenseMemoryBudget:
    """Breakdown of active GPU residency for a ``Qwen3-4B`` export arm."""

    arm_name: str
    kv_tokens_capacity: int
    weights_raw_bytes: int
    weights_ingot_aligned_bytes: int
    kv_cache_bytes: int
    continuation_pool_bytes: int
    retained_storage_bytes: int
    scratch_arena_bytes: int

    @property
    def total_serving_bytes(self) -> int:
        return (
            self.weights_ingot_aligned_bytes
            + self.kv_cache_bytes
            + self.continuation_pool_bytes
            + self.retained_storage_bytes
            + self.scratch_arena_bytes
        )

    @property
    def total_serving_gib(self) -> float:
        return self.total_serving_bytes / (1024**3)

    @property
    def weights_gib(self) -> float:
        return self.weights_ingot_aligned_bytes / (1024**3)

    @property
    def fits_stage0_ceiling(self) -> bool:
        return self.total_serving_bytes <= STAGE0_SERVING_RESIDENCY_LIMIT_BYTES


def default_kv_tokens_for_arm(
    arm: QuantArmSpec,
    *,
    kv_precision: KvCachePrecision | str = "auto",
) -> int:
    """Default Stage 0 KV token pool capacity that fits inside the 8 GiB ceiling."""
    resolved_kv = resolve_kv_cache_precision(arm, kv_precision)
    if resolved_kv is KvCachePrecision.BF16 or arm.linear_precision is WeightPrecision.BF16:
        # Arm A (BF16 weights = ~7.49 GiB) or BF16 KV override: 2,048 KV tokens -> <= 8 GiB.
        return 2048
    # Quantized weight arms with FP8 or 4o6kv KV fit full 32,768 context limit <= 8 GiB.
    return QWEN3_4B_GEOMETRY.context_limit


def estimate_qwen3_memory_budget(
    arm: QuantArmSpec,
    config: Qwen3DenseConfig = QWEN3_4B_GEOMETRY,
    *,
    kv_tokens: int | None = None,
    kv_precision: KvCachePrecision | str = "auto",
    max_active: int = STAGE0_MAX_ACTIVE,
    snapshot_rows: int = STAGE0_DEFAULT_SNAPSHOT_ROWS,
    prefill_chunk_size: int = STAGE0_PREFILL_CHUNK_SIZE,
) -> Qwen3DenseMemoryBudget:
    """Compute exact persistent, dynamic KV/state, retained, and scratch GPU residency bytes."""
    tensors = checkpoint_tensor_map(arm, config)
    weights_raw_bytes = sum(t.total_raw_bytes for t in tensors)
    weights_ingot_aligned_bytes = sum(t.aligned_ingot_bytes for t in tensors)

    resolved_kv = resolve_kv_cache_precision(arm, kv_precision)
    tokens = default_kv_tokens_for_arm(arm, kv_precision=resolved_kv) if kv_tokens is None else kv_tokens
    cache_geom = build_qwen3_cache_geometry(resolved_kv, config)
    kv_cache_bytes = cache_geom.kv_bytes_for_tokens(tokens, align_contiguous_runs=True)

    cont_layout = build_qwen3_continuation_layout(
        config, max_active=max_active, snapshot_rows=snapshot_rows
    )
    continuation_pool_bytes = align_up(cont_layout.total_bytes, INGOT_PAGE_ALIGN_BYTES)

    # RetainedStorage:
    # - Per-slot vocabulary penalty histogram: max_active * vocab_size * 4 B (~2.32 MiB at C=4)
    # - Rotary cos/sin table: context_limit * (head_dim / 2) * 2 * 4 B (~16 MiB FP32)
    # - Completion records (2 frames * C * (16 + T) * 8 B) + logprobs + barriers (~1 MiB)
    penalty_hist_bytes = align_up(max_active * config.vocab_size * 4, CONTINUATION_ALIGN_BYTES)
    rope_table_bytes = align_up(
        config.context_limit * config.head_dim * 4, CONTINUATION_ALIGN_BYTES
    )
    completion_and_barriers_bytes = 1024 * 1024
    retained_storage_bytes = align_up(
        penalty_hist_bytes + rope_table_bytes + completion_and_barriers_bytes,
        INGOT_PAGE_ALIGN_BYTES,
    )

    # ScratchArena (1D strip-packed peak over prefill_chunk_size):
    # - Peak live tensors during SwiGLU MLP: residual [M, H] + gate [M, I] + up [M, I] in BF16
    #   (or logits [B, V] FP32 for terminal prefill / decode; B <= max_active).
    mlp_peak_bytes = (
        prefill_chunk_size * (config.hidden_size + 2 * config.intermediate_size) * 2
    )
    attn_qkv_peak_bytes = (
        prefill_chunk_size
        * (config.hidden_size + config.q_proj_out_features + 2 * config.kv_proj_out_features)
        * 2
    )
    logits_peak_bytes = max_active * config.vocab_size * 4  # FP32 logits
    scratch_arena_bytes = align_up(
        max(mlp_peak_bytes, attn_qkv_peak_bytes, logits_peak_bytes),
        INGOT_PAGE_ALIGN_BYTES,
    )

    return Qwen3DenseMemoryBudget(
        arm_name=arm.name,
        kv_tokens_capacity=tokens,
        weights_raw_bytes=weights_raw_bytes,
        weights_ingot_aligned_bytes=weights_ingot_aligned_bytes,
        kv_cache_bytes=kv_cache_bytes,
        continuation_pool_bytes=continuation_pool_bytes,
        retained_storage_bytes=retained_storage_bytes,
        scratch_arena_bytes=scratch_arena_bytes,
    )


__all__ = [
    "ARM_BF16",
    "ARM_MXFP4",
    "ARM_MXFP8",
    "ARM_PQA8",
    "ARM_QA8",
    "ARM_W8A8_INT8",
    "METAL4_STRIDE_ALIGN_BYTES",
    "QWEN3_1_7B_GEOMETRY",
    "QWEN3_4B_DEFAULT_SAMPLING",
    "QWEN3_4B_GEOMETRY",
    "QWEN3_DENSE_ARMS",
    "QWEN3_DENSE_RECIPE",
    "Qwen3DenseConfig",
    "Qwen3DenseMemoryBudget",
    "STAGE0_COMPLETION_CAPACITY_C",
    "STAGE0_COMPLETION_TOKEN_CAPACITY_T",
    "STAGE0_DEFAULT_SNAPSHOT_ROWS",
    "STAGE0_MAX_ACTIVE",
    "STAGE0_PREFILL_CHUNK_SIZE",
    "STAGE0_PREP_PEAK_LIMIT_BYTES",
    "STAGE0_SERVING_RESIDENCY_LIMIT_BYTES",
    "TensorContractEntry",
    "build_qwen3_cache_geometry",
    "build_qwen3_continuation_layout",
    "build_qwen3_program_catalog",
    "checkpoint_tensor_map",
    "default_kv_tokens_for_arm",
    "estimate_qwen3_memory_budget",
    "kv_head_bytes_for_precision",
    "kv_unit_bytes_for_precision",
    "resolve_kv_cache_precision",
]
