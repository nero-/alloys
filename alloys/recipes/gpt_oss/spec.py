"""Rung 1 ``gpt_oss`` recipe declaration for ``openai/gpt-oss-20b``.

Matches ``PLAN.md`` (§5, §6, §7.5) and ``research/mac-quantization-strategy/report.md``
(§2, §5.1) 1:1:
- Exact ``openai/gpt-oss-20b`` geometry: 24 layers, ``H=2880``, ``I=2880``
  (non-256-aligned ``K=2880 -> S_elems=3072``, coupled ``UE8M0`` scale stride
  ``96 B``, NOT ``90 B``!), ``E=32`` routed experts / ``top_k=4`` (softmax over
  selected top-4 logits), ``Hq=64`` / ``Hkv=8`` / ``D=64`` (``GQA=8``),
  ``V=201088``, ``rms_norm_eps=1e-5``, ``rope_theta=150000.0``.
- Alternating layer attention pattern: even layers (``0, 2, ..., 22``) use
  sliding-window attention (``window_size=128``), odd layers (``1, 3, ..., 23``)
  use full causal attention (``window_size=0``); all 24 layers include learned
  per-head attention ``sinks[64]`` (FP32) and attention QKV/O + MoE biases.
- Clamped SwiGLU (``alpha=1.702``, ``limit=7.0``):
  ``g = min(gate, 7.0)``, ``u = clamp(up, -7.0, 7.0)``,
  ``y = g * sigmoid(1.702 * g) * (u + 1.0)``.
- Three export arms: ``mxfp4`` (native OCP MXFP4 MoE + BF16 attention/router/lm_head
  + ``4o6kv``/FP8 KV), ``pqa8`` (progressive W4A8 MoE g64), and ``bf16``
  (exact reference for small parity configs).
- Memory budget verifier confirming ``GPT-OSS-20B`` ``mxfp4`` fits ``<= 18 GiB``
  with ``4K-16K`` context on Apple M5 Pro 64 GB (well inside the ``<= 40 GiB`` dev cap).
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

# Execution ABI 6 constants for Rung 1 (PLAN.md §4.A, §6, §7.5).
RUNG1_MAX_ACTIVE: int = 4
RUNG1_COMPLETION_CAPACITY_C: int = 4
RUNG1_COMPLETION_TOKEN_CAPACITY_T: int = 8
RUNG1_PREFILL_CHUNK_SIZE: int = 2048
RUNG1_DEFAULT_SNAPSHOT_ROWS: int = 64
RUNG1_SERVING_RESIDENCY_LIMIT_BYTES: int = 18 * (1024**3)  # 18 GiB M5 Pro target
RUNG1_QUALIFY_RESIDENCY_LIMIT_BYTES: int = 20 * (1024**3)  # 20 GiB Rung 1 qualification cap
RUNG1_DEV_CAP_BYTES: int = 40 * (1024**3)  # 40 GiB M5 Pro dev cap

GPT_OSS_SWIGLU_ALPHA: float = 1.702
GPT_OSS_SWIGLU_LIMIT: float = 7.0
VALID_GPT_OSS_LAYER_TYPES: frozenset[str] = frozenset({"sliding_attention", "full_attention"})


def default_gpt_oss_layer_types(num_hidden_layers: int) -> tuple[str, ...]:
    """Return alternating ``('sliding_attention', 'full_attention', ...)`` for ``L`` layers."""
    if num_hidden_layers <= 0:
        raise ValueError(f"num_hidden_layers must be positive, got {num_hidden_layers}")
    return tuple(
        "sliding_attention" if (idx % 2 == 0) else "full_attention"
        for idx in range(num_hidden_layers)
    )


@dataclass(frozen=True, slots=True)
class GptOssConfig:
    """Exact geometry and serving contract for ``openai/gpt-oss-20b`` MoE checkpoints."""

    model_type: str = "gpt_oss"
    architecture: str = "GptOssForCausalLM"
    num_hidden_layers: int = 24
    hidden_size: int = 2880
    intermediate_size: int = 2880
    num_local_experts: int = 32
    num_experts_per_tok: int = 4
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    head_dim: int = 64
    vocab_size: int = 201_088
    rms_norm_eps: float = 1e-5
    rope_theta: float = 150_000.0
    max_position_embeddings: int = 131_072
    context_limit: int = 16_384
    page_tokens: int = 64
    sliding_window: int = 128
    layer_types: tuple[str, ...] | None = None
    swiglu_limit: float = GPT_OSS_SWIGLU_LIMIT
    swiglu_alpha: float = GPT_OSS_SWIGLU_ALPHA
    attention_bias: bool = True
    moe_bias: bool = True
    has_attention_sinks: bool = True
    tie_word_embeddings: bool = False

    def __post_init__(self) -> None:
        if self.model_type != "gpt_oss":
            raise ValueError(f"Expected model_type='gpt_oss', got {self.model_type!r}")
        if self.num_hidden_layers <= 0:
            raise ValueError("num_hidden_layers must be positive")
        if self.hidden_size <= 0 or self.intermediate_size <= 0:
            raise ValueError("hidden_size and intermediate_size must be positive")
        if self.hidden_size % 32 != 0 or self.intermediate_size % 32 != 0:
            raise ValueError(
                f"Metal 4 MXFP4 contract requires hidden_size ({self.hidden_size}) and "
                f"intermediate_size ({self.intermediate_size}) to be multiples of 32"
            )
        if self.num_local_experts <= 0 or self.num_experts_per_tok <= 0:
            raise ValueError("num_local_experts and num_experts_per_tok must be positive")
        if self.num_experts_per_tok > self.num_local_experts:
            raise ValueError(
                f"num_experts_per_tok ({self.num_experts_per_tok}) exceeds "
                f"num_local_experts ({self.num_local_experts})"
            )
        if self.num_attention_heads <= 0 or self.num_key_value_heads <= 0:
            raise ValueError("attention head counts must be positive")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})"
            )
        if self.head_dim <= 0 or self.head_dim % 16 != 0:
            raise ValueError(f"head_dim must be a positive multiple of 16, got {self.head_dim}")
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if self.rms_norm_eps <= 0.0:
            raise ValueError("rms_norm_eps must be positive")
        if self.rope_theta <= 0.0:
            raise ValueError("rope_theta must be positive")
        if self.sliding_window <= 0:
            raise ValueError(f"sliding_window must be positive, got {self.sliding_window}")
        if self.swiglu_limit <= 0.0 or self.swiglu_alpha <= 0.0:
            raise ValueError("swiglu_limit and swiglu_alpha must be positive")
        if self.context_limit <= 0 or self.context_limit % self.page_tokens != 0:
            raise ValueError(
                f"context_limit ({self.context_limit}) must be a positive multiple of "
                f"page_tokens ({self.page_tokens})"
            )

        if self.layer_types is None:
            object.__setattr__(
                self, "layer_types", default_gpt_oss_layer_types(self.num_hidden_layers)
            )
        else:
            lt = tuple(self.layer_types)
            if len(lt) != self.num_hidden_layers:
                raise ValueError(
                    f"layer_types length ({len(lt)}) must equal "
                    f"num_hidden_layers ({self.num_hidden_layers})"
                )
            bad = [t for t in lt if t not in VALID_GPT_OSS_LAYER_TYPES]
            if bad:
                raise ValueError(
                    f"Unsupported layer_types entries {bad!r}; expected {sorted(VALID_GPT_OSS_LAYER_TYPES)}"
                )
            object.__setattr__(self, "layer_types", lt)

    @property
    def gqa_group_size(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def q_proj_out_features(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_proj_out_features(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def gate_up_out_features(self) -> int:
        return 2 * self.intermediate_size

    @property
    def hidden_s_elems_4bit(self) -> int:
        """128-byte-aligned 4-bit row stride in elements for ``K = hidden_size`` (2880 -> 3072)."""
        return align_up(self.hidden_size, 256)

    @property
    def hidden_mxfp4_data_row_bytes(self) -> int:
        """Byte stride per MXFP4 weight row for ``K = hidden_size`` (2880 -> 1536 B)."""
        return self.hidden_s_elems_4bit // 2

    @property
    def hidden_mxfp4_scale_stride(self) -> int:
        """Coupled UE8M0 scale row stride ``S_elems / 32`` for ``K = hidden_size`` (2880 -> 96 B)."""
        return self.hidden_s_elems_4bit // 32

    @property
    def intermediate_s_elems_4bit(self) -> int:
        """128-byte-aligned 4-bit row stride in elements for ``K = intermediate_size`` (2880 -> 3072)."""
        return align_up(self.intermediate_size, 256)

    @property
    def intermediate_mxfp4_data_row_bytes(self) -> int:
        """Byte stride per MXFP4 weight row for ``K = intermediate_size`` (2880 -> 1536 B)."""
        return self.intermediate_s_elems_4bit // 2

    @property
    def intermediate_mxfp4_scale_stride(self) -> int:
        """Coupled UE8M0 scale row stride ``S_elems / 32`` for ``K = intermediate_size`` (2880 -> 96 B)."""
        return self.intermediate_s_elems_4bit // 32

    def is_sliding_layer(self, layer_idx: int) -> bool:
        if not (0 <= layer_idx < self.num_hidden_layers):
            raise IndexError(f"layer_idx {layer_idx} out of range [0, {self.num_hidden_layers})")
        assert self.layer_types is not None
        return self.layer_types[layer_idx] == "sliding_attention"

    def window_size_for_layer(self, layer_idx: int) -> int:
        """Return ``sliding_window`` for sliding layers, or ``0`` for full causal layers."""
        return self.sliding_window if self.is_sliding_layer(layer_idx) else 0

    @property
    def num_sliding_layers(self) -> int:
        assert self.layer_types is not None
        return sum(1 for t in self.layer_types if t == "sliding_attention")

    @property
    def num_full_layers(self) -> int:
        assert self.layer_types is not None
        return sum(1 for t in self.layer_types if t == "full_attention")


GPT_OSS_20B_GEOMETRY = GptOssConfig()


# Verified openai/gpt-oss-20b model-card sampling recommendations (never read from
# generation_config.json). Temperature is strictly > 0 per PLAN.md §4.C.
GPT_OSS_20B_DEFAULT_SAMPLING = DefaultSamplingParameters(
    temperature=1.0,
    top_p=1.0,
    top_k=64,
    min_p=0.0,
    presence_penalty=0.0,
    repetition_penalty=1.0,
    temperature_bounds=SamplingBound(0.01, 2.0),
    top_p_bounds=SamplingBound(0.01, 1.0),
    top_k_bounds=SamplingBound(1, GPT_OSS_20B_GEOMETRY.vocab_size),
    min_p_bounds=SamplingBound(0.0, 0.99),
    presence_penalty_bounds=SamplingBound(0.0, 2.0),
    repetition_penalty_bounds=SamplingBound(1.0, 2.0),
    source="openai/gpt-oss-20b official model card recommendations (never read from generation_config.json)",
)


ARM_GPT_OSS_MXFP4 = QuantArmSpec(
    name="mxfp4",
    description=(
        "Rung 1 Primary (Native OCP MXFP4 MoE): native OCP MXFP4 (E2M1, g32, UE8M0, "
        "K=2880->3072 / scale_stride=96 B) routed MoE experts + exact BF16 attention, "
        "routers, norms, embeddings & lm_head + 4o6kv/FP8 KV cache"
    ),
    linear_precision=WeightPrecision.MXFP4,
    kv_proj_precision=WeightPrecision.BF16,
    norm_precision=WeightPrecision.BF16,
    lm_head_precision=WeightPrecision.BF16,
    embedding_precision=WeightPrecision.BF16,
    kv_cache_precision=KvCachePrecision.KV_4O6,
    weight_group_size=32,
    weight_bits_per_param=4.25,
    kv_bits_per_element=4.5,
    scale_dtype="ue8m0",
    requires_bfloat_to_half_pow2_prescale=True,
    requires_int8_act_quant_dispatch=False,
)

ARM_GPT_OSS_PQA8 = QuantArmSpec(
    name="pqa8",
    description=(
        "Rung 1 Integer Track (Progressive Long-K W4A8 MoE): QServe two-level UINT4->INT8 "
        "([-119, 119] protective range, g64 dividing K=2880 exactly) routed MoE experts + "
        "exact BF16 attention, routers, norms, embeddings & lm_head + 4o6kv/FP8 KV cache"
    ),
    linear_precision=WeightPrecision.PQA8,
    kv_proj_precision=WeightPrecision.BF16,
    norm_precision=WeightPrecision.BF16,
    lm_head_precision=WeightPrecision.BF16,
    embedding_precision=WeightPrecision.BF16,
    kv_cache_precision=KvCachePrecision.KV_4O6,
    weight_group_size=64,
    weight_bits_per_param=4.25,
    kv_bits_per_element=4.5,
    scale_dtype="fp32",
    requires_bfloat_to_half_pow2_prescale=False,
    requires_int8_act_quant_dispatch=True,
)

ARM_GPT_OSS_BF16 = QuantArmSpec(
    name="bf16",
    description=(
        "Rung 1 Exact Reference (Small Parity Configs): exact BF16 weights + exact BF16 KV cache"
    ),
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

GPT_OSS_ARMS: tuple[QuantArmSpec, ...] = (
    ARM_GPT_OSS_MXFP4,
    ARM_GPT_OSS_PQA8,
    ARM_GPT_OSS_BF16,
)


GPT_OSS_RECIPE = RecipeDeclaration(
    name="gpt_oss",
    stage="stage1a",
    milestone="M2",
    status=RecipeStatus.IMPLEMENTED,
    model_types=("gpt_oss",),
    architectures=("GptOssForCausalLM",),
    canonical_model_id="openai/gpt-oss-20b",
    default_sampling=GPT_OSS_20B_DEFAULT_SAMPLING,
    quant_arms=GPT_OSS_ARMS,
    implemented_module="alloys.recipes.gpt_oss",
    notes=(
        "Rung 1 / Stage 1A MoE target (openai/gpt-oss-20b: 24L, H=I=2880, 32E/top-4, "
        "K=2880->3072 / scale_stride=96 B native OCP MXFP4, alternating sliding-128 + full "
        "attention with learned per-head FP32 sinks, QKV/O + MoE biases, clamped SwiGLU)."
    ),
)


def _coerce_kv_precision(kv_precision: KvCachePrecision | str) -> KvCachePrecision:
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


def resolve_gpt_oss_kv_precision(
    arm: QuantArmSpec,
    kv_precision: KvCachePrecision | str = "auto",
) -> KvCachePrecision:
    """Resolve explicit ``kv_precision`` override (or ``'auto'`` -> ``arm.kv_cache_precision``)."""
    if isinstance(kv_precision, str) and kv_precision.strip().lower() == "auto":
        return arm.kv_cache_precision
    return _coerce_kv_precision(kv_precision)


def gpt_oss_kv_head_bytes(kv_precision: KvCachePrecision | str, head_dim: int) -> int:
    """Contiguous per-head bytes in ``K_cache`` / ``V_cache`` matching ``grain``'s KV layout."""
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


def gpt_oss_kv_unit_bytes(
    kv_precision: KvCachePrecision | str,
    config: GptOssConfig = GPT_OSS_20B_GEOMETRY,
) -> int:
    """Exact bytes per physical KV page per plane (K or V) for one GPT-OSS layer."""
    return config.page_tokens * config.num_key_value_heads * gpt_oss_kv_head_bytes(
        kv_precision, config.head_dim
    )


def build_gpt_oss_continuation_layout(
    config: GptOssConfig = GPT_OSS_20B_GEOMETRY,
    *,
    max_active: int = RUNG1_MAX_ACTIVE,
    state_rows_per_request: int = 1,
    snapshot_rows: int = RUNG1_DEFAULT_SNAPSHOT_ROWS,
) -> ContinuationLayoutSpec:
    """Construct the exact 256-byte-aligned ``ContinuationPool`` layout for ``gpt_oss``."""
    final_hidden_bytes = config.hidden_size * 2  # BF16[H]
    offset_cursor = align_up(final_hidden_bytes, CONTINUATION_ALIGN_BYTES)

    # 6 x int64 + 2 x int32 = 56 bytes (padded to 256 B boundary).
    cursor_meta_bytes = 56
    offset_rng = align_up(offset_cursor + cursor_meta_bytes, CONTINUATION_ALIGN_BYTES)

    # Philox-4x32-10: key uint32[2] + counter uint32[4] + subsequence uint64 + word_offset uint64.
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


def build_gpt_oss_cache_geometry(
    kv_precision: KvCachePrecision | str,
    config: GptOssConfig = GPT_OSS_20B_GEOMETRY,
    *,
    contiguous_alloc_pages: int = 4,
) -> CacheGeometrySpec:
    """Build exact unified ``PageId`` plane geometry for GPT-OSS (BF16, FP8, INT8, or 4o6kv)."""
    resolved = _coerce_kv_precision(kv_precision)
    elems_per_page_per_layer = config.page_tokens * config.num_key_value_heads * config.head_dim

    if resolved is KvCachePrecision.BF16:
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
    elif resolved in (KvCachePrecision.FP8_E4M3, KvCachePrecision.INT8):
        if config.head_dim % 32 != 0:
            raise ValueError(f"FP8/INT8 KV requires head_dim % 32 == 0, got {config.head_dim}")
        data_dtype = "fp8_e4m3" if resolved is KvCachePrecision.FP8_E4M3 else "int8"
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
    elif resolved is KvCachePrecision.KV_4O6:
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
        raise ValueError(f"Unsupported kv_precision: {resolved}")

    return CacheGeometrySpec(
        num_kv_layers=config.num_hidden_layers,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        page_tokens=config.page_tokens,
        context_limit=config.context_limit,
        kv_precision=resolved,
        planes=planes,
        contiguous_alloc_pages=contiguous_alloc_pages,
    )


def build_gpt_oss_program_catalog(
    *,
    max_active: int = RUNG1_MAX_ACTIVE,
) -> tuple[ProgramSpec, ...]:
    """Enumerate the static Rung 1 ``Program`` catalog for ``gpt_oss``."""
    if max_active != 4:
        raise ValueError(f"Rung 1 catalog is specified for max_active=4, got {max_active}")

    batch_sizes = (1, 2, 4)
    prefill_buckets = (128, 256, 512, 1024, 1536, 2048)
    mixed_batches = (2, 4)
    mixed_prefill_buckets = (128, 256, 512)

    programs: list[ProgramSpec] = []
    for kind in (ProgramKind.INIT, ProgramKind.RESTORE, ProgramKind.SNAPSHOT):
        for b in batch_sizes:
            programs.append(
                ProgramSpec(kind=kind, batch_size=b, decode_width=0, allows_dual_frame_pipeline=False)
            )
    for b in batch_sizes:
        programs.append(
            ProgramSpec(
                kind=ProgramKind.DECODE, batch_size=b, decode_width=1, allows_dual_frame_pipeline=True
            )
        )
    for b in batch_sizes:
        programs.append(
            ProgramSpec(
                kind=ProgramKind.RESUME, batch_size=b, decode_width=1, allows_dual_frame_pipeline=False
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
class GptOssMemoryBudget:
    """Exact breakdown of active GPU residency for a ``gpt_oss`` export arm."""

    arm_name: str
    kv_precision: KvCachePrecision
    kv_tokens_capacity: int
    moe_weights_raw_bytes: int
    moe_weights_ingot_aligned_bytes: int
    dense_weights_raw_bytes: int
    dense_weights_ingot_aligned_bytes: int
    active_weight_bytes_per_decode_token: int
    kv_cache_bytes: int
    continuation_pool_bytes: int
    retained_storage_bytes: int
    scratch_arena_bytes: int
    hidden_s_elems_4bit: int
    hidden_mxfp4_scale_stride: int
    intermediate_s_elems_4bit: int
    intermediate_mxfp4_scale_stride: int

    @property
    def weights_raw_bytes(self) -> int:
        return self.moe_weights_raw_bytes + self.dense_weights_raw_bytes

    @property
    def weights_ingot_aligned_bytes(self) -> int:
        return self.moe_weights_ingot_aligned_bytes + self.dense_weights_ingot_aligned_bytes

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
    def moe_weights_gib(self) -> float:
        return self.moe_weights_ingot_aligned_bytes / (1024**3)

    @property
    def dense_weights_gib(self) -> float:
        return self.dense_weights_ingot_aligned_bytes / (1024**3)

    @property
    def fits_rung1_18gib_ceiling(self) -> bool:
        return self.total_serving_bytes <= RUNG1_SERVING_RESIDENCY_LIMIT_BYTES

    @property
    def fits_rung1_20gib_ceiling(self) -> bool:
        return self.total_serving_bytes <= RUNG1_QUALIFY_RESIDENCY_LIMIT_BYTES

    @property
    def fits_m5pro_dev_cap(self) -> bool:
        return self.total_serving_bytes <= RUNG1_DEV_CAP_BYTES


def _moe_slab_bytes(
    *,
    num_experts: int,
    n_out: int,
    k_in: int,
    precision: WeightPrecision,
    group_size: int | None,
    has_bias: bool,
) -> tuple[int, int]:
    """Return ``(raw_bytes, ingot_16k_aligned_bytes)`` for one contiguous ``[E, N, ...]`` MoE slab."""
    bias_bytes = (num_experts * n_out * 4) if has_bias else 0  # FP32 bias

    if precision is WeightPrecision.BF16:
        w_bytes = num_experts * n_out * k_in * 2
        raw = w_bytes + bias_bytes
        aligned = align_up(w_bytes, INGOT_PAGE_ALIGN_BYTES) + (
            align_up(bias_bytes, INGOT_PAGE_ALIGN_BYTES) if bias_bytes > 0 else 0
        )
        return raw, aligned

    if precision is WeightPrecision.MXFP4:
        s_elems = align_up(k_in, 256)
        w_bytes = num_experts * n_out * (s_elems // 2)
        s_bytes = num_experts * n_out * (s_elems // 32)  # Coupled UE8M0 scale stride S_elems/32!
        raw = w_bytes + s_bytes + bias_bytes
        aligned = (
            align_up(w_bytes, INGOT_PAGE_ALIGN_BYTES)
            + align_up(s_bytes, INGOT_PAGE_ALIGN_BYTES)
            + (align_up(bias_bytes, INGOT_PAGE_ALIGN_BYTES) if bias_bytes > 0 else 0)
        )
        return raw, aligned

    if precision is WeightPrecision.PQA8:
        g = 64 if group_size is None else group_size
        s_elems = align_up(k_in, 256)
        num_g = (k_in + g - 1) // g
        w_bytes = num_experts * n_out * (s_elems // 2)
        s1_bytes = num_experts * n_out * 4  # FP32 per-channel s1
        s2_bytes = num_experts * n_out * num_g  # U8 per-group s2
        z2_bytes = num_experts * n_out * num_g  # U8 per-group z2
        raw = w_bytes + s1_bytes + s2_bytes + z2_bytes + bias_bytes
        aligned = (
            align_up(w_bytes, INGOT_PAGE_ALIGN_BYTES)
            + align_up(s1_bytes, INGOT_PAGE_ALIGN_BYTES)
            + align_up(s2_bytes, INGOT_PAGE_ALIGN_BYTES)
            + align_up(z2_bytes, INGOT_PAGE_ALIGN_BYTES)
            + (align_up(bias_bytes, INGOT_PAGE_ALIGN_BYTES) if bias_bytes > 0 else 0)
        )
        return raw, aligned

    raise ValueError(f"Unsupported GPT-OSS MoE expert precision: {precision}")


def estimate_gpt_oss_memory_budget(
    arm: QuantArmSpec | str = ARM_GPT_OSS_MXFP4,
    config: GptOssConfig = GPT_OSS_20B_GEOMETRY,
    *,
    kv_tokens: int | None = None,
    kv_precision: KvCachePrecision | str = "auto",
    max_active: int = RUNG1_MAX_ACTIVE,
    snapshot_rows: int = RUNG1_DEFAULT_SNAPSHOT_ROWS,
    prefill_chunk_size: int = RUNG1_PREFILL_CHUNK_SIZE,
) -> GptOssMemoryBudget:
    """Compute exact persistent, dynamic KV/state, retained, and scratch GPU residency bytes.

    Verifies that ``GPT-OSS-20B`` ``mxfp4`` (native OCP MXFP4 MoE with
    ``K=2880 -> S_elems=3072, scale_stride=96 B`` + BF16 attention/router/embeddings/lm_head)
    fits comfortably ``<= 18 GiB`` with ``4K-16K`` KV cache on Apple M5 Pro 64 GB.
    """
    resolved_arm = GPT_OSS_RECIPE.get_arm(arm) if isinstance(arm, str) else arm
    resolved_kv = resolve_gpt_oss_kv_precision(resolved_arm, kv_precision)

    # 1. Routed MoE expert slabs (L layers x [gate_up_proj + down_proj])
    gu_raw, gu_aligned = _moe_slab_bytes(
        num_experts=config.num_local_experts,
        n_out=config.gate_up_out_features,
        k_in=config.hidden_size,
        precision=resolved_arm.linear_precision,
        group_size=resolved_arm.weight_group_size,
        has_bias=config.moe_bias,
    )
    dn_raw, dn_aligned = _moe_slab_bytes(
        num_experts=config.num_local_experts,
        n_out=config.hidden_size,
        k_in=config.intermediate_size,
        precision=resolved_arm.linear_precision,
        group_size=resolved_arm.weight_group_size,
        has_bias=config.moe_bias,
    )
    moe_raw = config.num_hidden_layers * (gu_raw + dn_raw)
    moe_aligned = config.num_hidden_layers * (gu_aligned + dn_aligned)

    # Active routed MoE bytes read per C1 decode token (top_k / E of routed experts)
    active_moe_per_tok = (
        config.num_hidden_layers
        * ((gu_raw + dn_raw) * config.num_experts_per_tok // config.num_local_experts)
    )

    # 2. Exact BF16 dense tensors: embeddings, lm_head, attention Q/K/V/O (+biases),
    #    router (+bias), norms, and FP32 sinks.
    dense_raw = 0
    dense_aligned = 0
    dense_active_per_tok = 0

    def _add_dense(nbytes: int, *, read_on_decode: bool = True) -> None:
        nonlocal dense_raw, dense_aligned, dense_active_per_tok
        dense_raw += nbytes
        dense_aligned += align_up(nbytes, INGOT_PAGE_ALIGN_BYTES)
        if read_on_decode:
            dense_active_per_tok += nbytes

    emb_bytes = config.vocab_size * config.hidden_size * 2  # BF16
    _add_dense(emb_bytes, read_on_decode=config.tie_word_embeddings)
    if not config.tie_word_embeddings:
        _add_dense(emb_bytes, read_on_decode=True)

    # Final norm (FP32)
    _add_dense(config.hidden_size * 4, read_on_decode=True)

    for _ in range(config.num_hidden_layers):
        # input_layernorm + post_attention_layernorm (FP32)
        _add_dense(config.hidden_size * 4)
        _add_dense(config.hidden_size * 4)
        # Q, K, V, O weights (BF16)
        _add_dense(config.q_proj_out_features * config.hidden_size * 2)
        _add_dense(config.kv_proj_out_features * config.hidden_size * 2)
        _add_dense(config.kv_proj_out_features * config.hidden_size * 2)
        _add_dense(config.hidden_size * config.q_proj_out_features * 2)
        if config.attention_bias:
            _add_dense(config.q_proj_out_features * 4)
            _add_dense(config.kv_proj_out_features * 4)
            _add_dense(config.kv_proj_out_features * 4)
            _add_dense(config.hidden_size * 4)
        if config.has_attention_sinks:
            _add_dense(config.num_attention_heads * 4)  # FP32[Hq]
        # Router weight (BF16) + bias (FP32)
        _add_dense(config.num_local_experts * config.hidden_size * 2)
        _add_dense(config.num_local_experts * 4)

    # 3. Dynamic KV cache
    tokens = config.context_limit if kv_tokens is None else kv_tokens
    cache_geom = build_gpt_oss_cache_geometry(resolved_kv, config)
    kv_cache_bytes = cache_geom.kv_bytes_for_tokens(tokens, align_contiguous_runs=True)

    # 4. Dynamic ContinuationPool
    cont_layout = build_gpt_oss_continuation_layout(
        config, max_active=max_active, snapshot_rows=snapshot_rows
    )
    continuation_pool_bytes = align_up(cont_layout.total_bytes, INGOT_PAGE_ALIGN_BYTES)

    # 5. RetainedStorage (penalty hist + completion records + ABI staging)
    penalty_hist_bytes = align_up(max_active * config.vocab_size * 4, CONTINUATION_ALIGN_BYTES)
    completion_and_barriers_bytes = 2 * 1024 * 1024
    retained_storage_bytes = align_up(
        penalty_hist_bytes + completion_and_barriers_bytes,
        INGOT_PAGE_ALIGN_BYTES,
    )

    # 6. ScratchArena (1D strip-packed peak over prefill_chunk_size)
    # Peak MoE intermediate during prefill: top_k * M * (2*I + I + H) BF16/FP32
    moe_peak_bytes = (
        prefill_chunk_size
        * config.num_experts_per_tok
        * (config.gate_up_out_features * 4 + config.intermediate_size * 2 + config.hidden_size * 4)
    )
    attn_peak_bytes = (
        prefill_chunk_size
        * (config.hidden_size + config.q_proj_out_features + 2 * config.kv_proj_out_features)
        * 4
    )
    logits_peak_bytes = max_active * config.vocab_size * 4
    scratch_arena_bytes = align_up(
        max(moe_peak_bytes, attn_peak_bytes, logits_peak_bytes),
        INGOT_PAGE_ALIGN_BYTES,
    )

    return GptOssMemoryBudget(
        arm_name=resolved_arm.name,
        kv_precision=resolved_kv,
        kv_tokens_capacity=tokens,
        moe_weights_raw_bytes=moe_raw,
        moe_weights_ingot_aligned_bytes=moe_aligned,
        dense_weights_raw_bytes=dense_raw,
        dense_weights_ingot_aligned_bytes=dense_aligned,
        active_weight_bytes_per_decode_token=active_moe_per_tok + dense_active_per_tok,
        kv_cache_bytes=kv_cache_bytes,
        continuation_pool_bytes=continuation_pool_bytes,
        retained_storage_bytes=retained_storage_bytes,
        scratch_arena_bytes=scratch_arena_bytes,
        hidden_s_elems_4bit=config.hidden_s_elems_4bit,
        hidden_mxfp4_scale_stride=config.hidden_mxfp4_scale_stride,
        intermediate_s_elems_4bit=config.intermediate_s_elems_4bit,
        intermediate_mxfp4_scale_stride=config.intermediate_mxfp4_scale_stride,
    )


__all__ = [
    "ARM_GPT_OSS_BF16",
    "ARM_GPT_OSS_MXFP4",
    "ARM_GPT_OSS_PQA8",
    "GPT_OSS_20B_DEFAULT_SAMPLING",
    "GPT_OSS_20B_GEOMETRY",
    "GPT_OSS_ARMS",
    "GPT_OSS_RECIPE",
    "GPT_OSS_SWIGLU_ALPHA",
    "GPT_OSS_SWIGLU_LIMIT",
    "METAL4_STRIDE_ALIGN_BYTES",
    "RUNG1_COMPLETION_CAPACITY_C",
    "RUNG1_COMPLETION_TOKEN_CAPACITY_T",
    "RUNG1_DEFAULT_SNAPSHOT_ROWS",
    "RUNG1_DEV_CAP_BYTES",
    "RUNG1_MAX_ACTIVE",
    "RUNG1_PREFILL_CHUNK_SIZE",
    "RUNG1_QUALIFY_RESIDENCY_LIMIT_BYTES",
    "RUNG1_SERVING_RESIDENCY_LIMIT_BYTES",
    "VALID_GPT_OSS_LAYER_TYPES",
    "GptOssConfig",
    "GptOssMemoryBudget",
    "build_gpt_oss_cache_geometry",
    "build_gpt_oss_continuation_layout",
    "build_gpt_oss_program_catalog",
    "default_gpt_oss_layer_types",
    "estimate_gpt_oss_memory_budget",
    "gpt_oss_kv_head_bytes",
    "gpt_oss_kv_unit_bytes",
    "resolve_gpt_oss_kv_precision",
]
