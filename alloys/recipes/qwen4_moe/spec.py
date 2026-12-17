"""Rung 2 ``qwen4_moe`` recipe declaration for ``Qwen/Qwen4-35B-A3B``.

Matches ``PLAN.md`` (§5, §6, §7.5) and ``research/mac-quantization-strategy/report.md``
(§1.3, §2, §4.1–§4.3, §5.1) 1:1:
- Exact ``Qwen/Qwen4-35B-A3B`` geometry (``56.82B`` total parameters):
  - ``34.84B`` text core (``3.13B`` active = ``1.01B`` routed + ``1.61B`` dense + ``0.51B`` lm_head)
  - ``20.48B`` layer-2 PLE table (``10,000,000 x 2048``, offloadable to ``F_NOCACHE`` NVMe or UMA)
  - ``1.50B`` MTP/vision tower
- 40 layers in 3:1 hybrid cadence: 30 Gated DeltaNet (GDN) linear-attention layers +
  10 QSA sparse-attention layers (layers ``3, 7, 11, ..., 39`` are QSA).
- ``hidden_size = 2048``, ``intermediate_size = 512`` (routed experts),
  ``shared_expert_intermediate_size = 1024``, ``num_local_experts = 256``,
  ``num_experts_per_tok = 8`` (top-8 + 1 shared expert), ``num_hc_streams = 4``.
- QSA attention: ``num_q_heads = 16``, ``num_kv_heads = 2``, ``head_dim = 256``,
  fused output sigmoid gate (``#206``), exact ``4o6kv`` KV + compressed indexer =
  ``6.25 KiB/tok`` (``0.78 GiB @ 128k``, ``1.56 GiB @ 256k``).
- GDN recurrence: **FP32 ``S_t`` state strictly in ``ContinuationPool``**
  (``~62–93 MiB/seq``, NEVER 4-bit or uncompensated 8-bit!), 256-byte aligned,
  immutable zeroed null row 0.
- Four export arms: ``pqa8``, ``mxfp4``, ``nvfp4``, and ``bf16``.
- Locked ``jmni-cortex`` / ``WARMIND`` DUO sidecar contract:
  - Whitelists ``"jmni-cortex-duo-steering-sidecar"``,
    ``"warmind-qwen4-duo-steering-sidecar"``, and ``"flare-runtime-steering-v1/v2/v3"``
    with uncapped scalar ``strength >= 0``.
  - Declares ``#505`` ``CoreParameter(name="steering_scale", default=0.0, min=0.0,
    max=1.0, affects_prefix_cache=True)`` + ``VALUE_SOURCE_CORE_PARAMETER = 43``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from alloys.recipes._types import (
    CONTINUATION_ALIGN_BYTES,
    INGOT_PAGE_ALIGN_BYTES,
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

# Execution ABI 6 + #505 CoreParameter constants for Rung 2 (PLAN.md §4.A, §5, §6, §7.5).
RUNG2_MAX_ACTIVE: int = 4
RUNG2_COMPLETION_CAPACITY_C: int = 4
RUNG2_COMPLETION_TOKEN_CAPACITY_T: int = 8
RUNG2_PREFILL_CHUNK_SIZE: int = 2048
RUNG2_DEFAULT_SNAPSHOT_ROWS: int = 16
RUNG2_SSD_PLE_RESIDENCY_LIMIT_BYTES: int = 22 * (1024**3)  # <= 22 GiB SSD PLE target
RUNG2_SSD_PLE_SPEC_RESIDENCY_LIMIT_BYTES: int = 26 * (1024**3)  # <= 26 GiB SSD PLE + speculator target
RUNG2_UMA_PLE_RESIDENCY_LIMIT_BYTES: int = 33 * (1024**3)  # <= 33 GiB UMA (+PLE) target
RUNG2_DEV_CAP_BYTES: int = 40 * (1024**3)  # <= 40 GiB M5 Pro 64 GB dev cap
RUNG2_4O6KV_MAX_BYTES_PER_TOK: float = 6.5 * 1024.0  # <= 6.5 KiB/tok (exact: 6.25 KiB/tok)
PROGRAM_KIND_SPECULATIVE: int = 8
RUNG2_MAX_DRAFT_TOKENS: int = 7
RUNG2_VERIFY_WIDTH: int = 8
RUNG2_MTP_DRAFT_TOKENS: int = 3
RUNG2_MTP_VERIFY_WIDTH: int = 4
RUNG2_LIVE_PREFILL_CAP: int = 128
RUNG2_LIVE_PREFILL_BUCKETS: tuple[int, ...] = (32, 128, 512, 2048)

VALUE_SOURCE_SPECULATIVE_PREFIX_LIMIT: int = 19
VALUE_SOURCE_CORE_PARAMETER: int = 43

VALID_GDN_STATE_PRECISIONS: frozenset[str] = frozenset({"fp32", "bf16"})
VALID_QWEN4_LAYER_TYPES: frozenset[str] = frozenset({"gdn", "qsa"})
VALID_PLE_MODES: frozenset[str] = frozenset({"ssd", "uma"})
VALID_QWEN4_SPECULATIVE_METHODS: frozenset[str] = frozenset({"none", "mtp", "dflash2"})

# Whitelisted jmni-cortex / WARMIND / Flare DUO steering sidecar metadata formats (report.md §4.1).
ALLOWED_DUO_SIDECAR_FORMATS: frozenset[str] = frozenset(
    {
        "jmni-cortex-duo-steering-sidecar",
        "warmind-qwen4-duo-steering-sidecar",
        "flare-runtime-steering-v1",
        "flare-runtime-steering-v2",
        "flare-runtime-steering-v3",
    }
)


@dataclass(frozen=True, slots=True)
class CoreParameterSpec:
    """#505 runtime CoreParameter contract bound via ``VALUE_SOURCE_CORE_PARAMETER = 43``."""

    name: str
    default: float = 0.0
    min: float = 0.0
    max: float = 1.0
    affects_prefix_cache: bool = True
    parameter_index: int = 0
    value_source: int = VALUE_SOURCE_CORE_PARAMETER

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("CoreParameterSpec.name must be non-empty")
        if not (
            math.isfinite(self.min)
            and math.isfinite(self.default)
            and math.isfinite(self.max)
        ):
            raise ValueError("CoreParameterSpec bounds and default must be finite")
        if self.min > self.default or self.default > self.max:
            raise ValueError(
                f"CoreParameterSpec {self.name!r} must satisfy min ({self.min}) <= "
                f"default ({self.default}) <= max ({self.max})"
            )
        if self.parameter_index < 0:
            raise ValueError(f"parameter_index must be >= 0, got {self.parameter_index}")
        if self.value_source != VALUE_SOURCE_CORE_PARAMETER:
            raise ValueError(
                f"CoreParameterSpec.value_source must be {VALUE_SOURCE_CORE_PARAMETER}, "
                f"got {self.value_source}"
            )

    def to_contract_dict(self) -> dict[str, object]:
        """Serialize to the ``ServingContract.core_parameters`` JSON schema."""
        return {
            "name": self.name,
            "default_value": float(self.default),
            "min_value": float(self.min),
            "max_value": float(self.max),
            "affects_prefix_cache": bool(self.affects_prefix_cache),
            "parameter_index": int(self.parameter_index),
        }


QWEN4_STEERING_SCALE_CORE_PARAM = CoreParameterSpec(
    name="steering_scale",
    default=0.0,
    min=0.0,
    max=1.0,
    affects_prefix_cache=True,
    parameter_index=0,
    value_source=VALUE_SOURCE_CORE_PARAMETER,
)


def default_qwen4_layer_types(num_hidden_layers: int, *, gdn_ratio: int = 3) -> tuple[str, ...]:
    """Return 3:1 hybrid cadence where layers ``3, 7, 11, ..., L-1`` are ``'qsa'`` and others ``'gdn'``."""
    if num_hidden_layers <= 0:
        raise ValueError(f"num_hidden_layers must be positive, got {num_hidden_layers}")
    if gdn_ratio <= 0:
        raise ValueError(f"gdn_ratio must be positive, got {gdn_ratio}")
    period = gdn_ratio + 1
    if num_hidden_layers % period != 0:
        raise ValueError(
            f"num_hidden_layers ({num_hidden_layers}) must be a multiple of "
            f"gdn_ratio + 1 ({period})"
        )
    return tuple(
        "qsa" if ((idx + 1) % period == 0) else "gdn"
        for idx in range(num_hidden_layers)
    )


@dataclass(frozen=True, slots=True)
class Qwen4MoeConfig:
    """Exact geometry and serving contract for ``Qwen/Qwen4-35B-A3B`` (Rung 2)."""

    model_type: str = "qwen4_moe"
    architecture: str = "Qwen4MoeForCausalLM"
    num_hidden_layers: int = 40
    hidden_size: int = 2048
    intermediate_size: int = 512
    shared_expert_intermediate_size: int = 1024
    num_local_experts: int = 256
    num_experts_per_tok: int = 8
    num_hc_streams: int = 4
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    qsa_top_k_pages: int = 32
    qsa_indexer_bytes_per_tok: int = 64  # Compressed QSA indexer: 64 B/tok/QSA-layer -> 0.625 KiB/tok across 10L
    has_qsa_output_gate: bool = True
    num_gdn_heads: int = 32
    num_gdn_key_heads: int | None = None
    gdn_key_dim: int = 128
    gdn_value_dim: int = 128
    gdn_conv_kernel: int = 4
    gdn_ratio: int = 3
    gdn_state_precision: str = "fp32"
    gdn_output_gate_type: str = "silu"
    hc_lowrank: int = 0
    partial_rotary_factor: float = 1.0
    ple_vocab_size: int = 10_000_000
    ple_dim: int = 2048
    ple_layer_index: int = 2
    ple_conv_kernel_size: int = 4
    ple_conv_dilation: int = 3
    ple_ngram_size: int = 3
    ple_heads_per_ngram: int = 8
    eos_token_id: int = 248_044
    vocab_size: int = 248_320
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    max_position_embeddings: int = 262_144
    context_limit: int = 32_768
    page_tokens: int = 64
    mtp_vision_params: int = 1_500_000_000
    layer_types: tuple[str, ...] | None = None
    tie_word_embeddings: bool = False

    def __post_init__(self) -> None:
        if self.model_type != "qwen4_moe":
            raise ValueError(f"Expected model_type='qwen4_moe', got {self.model_type!r}")
        if self.num_hidden_layers <= 0:
            raise ValueError("num_hidden_layers must be positive")
        if self.hidden_size <= 0 or self.intermediate_size <= 0:
            raise ValueError("hidden_size and intermediate_size must be positive")
        if self.hidden_size % 32 != 0 or self.intermediate_size % 32 != 0:
            raise ValueError(
                f"Metal 4 MXFP4/NVFP4 contract requires hidden_size ({self.hidden_size}) and "
                f"intermediate_size ({self.intermediate_size}) to be multiples of 32"
            )
        if self.shared_expert_intermediate_size <= 0 or self.shared_expert_intermediate_size % 32 != 0:
            raise ValueError(
                f"shared_expert_intermediate_size must be a positive multiple of 32, "
                f"got {self.shared_expert_intermediate_size}"
            )
        if self.num_local_experts <= 0 or self.num_experts_per_tok <= 0:
            raise ValueError("num_local_experts and num_experts_per_tok must be positive")
        if self.num_experts_per_tok > self.num_local_experts:
            raise ValueError(
                f"num_experts_per_tok ({self.num_experts_per_tok}) exceeds "
                f"num_local_experts ({self.num_local_experts})"
            )
        if self.num_hc_streams <= 0:
            raise ValueError(f"num_hc_streams must be positive, got {self.num_hc_streams}")
        if self.num_attention_heads <= 0 or self.num_key_value_heads <= 0:
            raise ValueError("QSA attention head counts must be positive")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})"
            )
        if self.head_dim <= 0 or self.head_dim % 16 != 0:
            raise ValueError(f"QSA head_dim must be a positive multiple of 16, got {self.head_dim}")
        if self.qsa_top_k_pages < 0:
            raise ValueError(f"qsa_top_k_pages must be >= 0, got {self.qsa_top_k_pages}")
        if self.qsa_indexer_bytes_per_tok < 0:
            raise ValueError(
                f"qsa_indexer_bytes_per_tok must be >= 0, got {self.qsa_indexer_bytes_per_tok}"
            )
        if self.num_gdn_heads <= 0 or self.gdn_key_dim <= 0 or self.gdn_value_dim <= 0:
            raise ValueError("GDN head count and key/value dims must be positive")
        if self.num_gdn_key_heads is not None:
            if self.num_gdn_key_heads <= 0 or self.num_gdn_heads % self.num_gdn_key_heads != 0:
                raise ValueError(
                    f"num_gdn_heads ({self.num_gdn_heads}) must be divisible by "
                    f"num_gdn_key_heads ({self.num_gdn_key_heads})"
                )
        if self.gdn_output_gate_type not in ("silu", "sigmoid"):
            raise ValueError(
                f"gdn_output_gate_type must be 'silu' or 'sigmoid', got {self.gdn_output_gate_type!r}"
            )
        if self.hc_lowrank < 0:
            raise ValueError(f"hc_lowrank must be >= 0, got {self.hc_lowrank}")
        if not (0.0 < self.partial_rotary_factor <= 1.0):
            raise ValueError(
                f"partial_rotary_factor must be in (0, 1], got {self.partial_rotary_factor}"
            )
        if self.gdn_conv_kernel < 0:
            raise ValueError(f"gdn_conv_kernel must be >= 0, got {self.gdn_conv_kernel}")
        if self.gdn_ratio <= 0:
            raise ValueError(f"gdn_ratio must be positive, got {self.gdn_ratio}")
        if self.gdn_state_precision not in VALID_GDN_STATE_PRECISIONS:
            raise ValueError(
                f"GDN recurrent state S_t MUST remain FP32 or BF16 (report.md §1.2 / S35; "
                f"never 4-bit/8-bit), got {self.gdn_state_precision!r}"
            )
        if self.ple_vocab_size < 0 or self.ple_dim <= 0:
            raise ValueError("ple_vocab_size must be >= 0 and ple_dim must be positive")
        if self.ple_vocab_size > 0 and self.ple_dim != self.hidden_size:
            raise ValueError(
                f"ple_dim ({self.ple_dim}) must match hidden_size ({self.hidden_size})"
            )
        if self.ple_layer_index < 0 or self.ple_layer_index >= self.num_hidden_layers:
            raise ValueError(
                f"ple_layer_index ({self.ple_layer_index}) out of range [0, {self.num_hidden_layers})"
            )
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if self.rms_norm_eps <= 0.0 or self.rope_theta <= 0.0:
            raise ValueError("rms_norm_eps and rope_theta must be positive")
        if self.context_limit <= 0 or self.context_limit % self.page_tokens != 0:
            raise ValueError(
                f"context_limit ({self.context_limit}) must be a positive multiple of "
                f"page_tokens ({self.page_tokens})"
            )

        if self.layer_types is None:
            object.__setattr__(
                self,
                "layer_types",
                default_qwen4_layer_types(self.num_hidden_layers, gdn_ratio=self.gdn_ratio),
            )
        else:
            lt = tuple(self.layer_types)
            if len(lt) != self.num_hidden_layers:
                raise ValueError(
                    f"layer_types length ({len(lt)}) must equal "
                    f"num_hidden_layers ({self.num_hidden_layers})"
                )
            bad = [t for t in lt if t not in VALID_QWEN4_LAYER_TYPES]
            if bad:
                raise ValueError(
                    f"Unsupported layer_types entries {bad!r}; expected {sorted(VALID_QWEN4_LAYER_TYPES)}"
                )
            object.__setattr__(self, "layer_types", lt)

    @property
    def num_q_heads(self) -> int:
        return self.num_attention_heads

    @property
    def num_kv_heads(self) -> int:
        return self.num_key_value_heads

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
    def gdn_value_total_dim(self) -> int:
        return self.num_gdn_heads * self.gdn_value_dim

    @property
    def effective_gdn_key_heads(self) -> int:
        return self.num_gdn_key_heads if self.num_gdn_key_heads is not None else self.num_gdn_heads

    @property
    def gdn_key_total_dim(self) -> int:
        return self.effective_gdn_key_heads * self.gdn_key_dim

    @property
    def gdn_qkv_out_features(self) -> int:
        return 2 * self.gdn_key_total_dim + self.gdn_value_total_dim

    @property
    def qsa_rotary_dim(self) -> int:
        rot = int(round(self.head_dim * self.partial_rotary_factor))
        return max(2, rot - (rot % 2))

    def is_qsa_layer(self, layer_idx: int) -> bool:
        if not (0 <= layer_idx < self.num_hidden_layers):
            raise IndexError(f"layer_idx {layer_idx} out of range [0, {self.num_hidden_layers})")
        assert self.layer_types is not None
        return self.layer_types[layer_idx] == "qsa"

    def is_gdn_layer(self, layer_idx: int) -> bool:
        return not self.is_qsa_layer(layer_idx)

    @property
    def qsa_layer_indices(self) -> tuple[int, ...]:
        return tuple(i for i in range(self.num_hidden_layers) if self.is_qsa_layer(i))

    @property
    def gdn_layer_indices(self) -> tuple[int, ...]:
        return tuple(i for i in range(self.num_hidden_layers) if self.is_gdn_layer(i))

    @property
    def num_qsa_layers(self) -> int:
        return len(self.qsa_layer_indices)

    @property
    def num_gdn_layers(self) -> int:
        return len(self.gdn_layer_indices)

    @property
    def gdn_state_shape_per_layer(self) -> tuple[int, int, int]:
        """Per-layer GDN recurrent state shape ``[H_gdn, d_v, d_k]`` (strictly FP32/BF16)."""
        return (self.num_gdn_heads, self.gdn_value_dim, self.gdn_key_dim)

    @property
    def gdn_state_elem_bytes(self) -> int:
        return 4 if self.gdn_state_precision == "fp32" else 2

    @property
    def gdn_state_bytes_per_layer(self) -> int:
        return (
            self.num_gdn_heads
            * self.gdn_key_dim
            * self.gdn_value_dim
            * self.gdn_state_elem_bytes
        )

    @property
    def total_gdn_state_bytes_per_seq(self) -> int:
        return self.num_gdn_layers * self.gdn_state_bytes_per_layer

    @property
    def ple_params(self) -> int:
        return self.ple_vocab_size * self.ple_dim

    @property
    def routed_moe_params(self) -> int:
        # 3 projections (gate, up, down) per expert across all L layers
        return self.num_hidden_layers * self.num_local_experts * 3 * self.hidden_size * self.intermediate_size

    @property
    def active_routed_moe_params(self) -> int:
        return self.num_hidden_layers * self.num_experts_per_tok * 3 * self.hidden_size * self.intermediate_size

    @property
    def total_params_estimate(self) -> int:
        """Exact parameter count matching ``report.md §1.3`` (``56.82B`` for canonical 35B-A3B)."""
        H = self.hidden_size
        # GDN dense projections per layer: qkv + z + out + a + b
        gdn_per_l = (
            self.gdn_qkv_out_features * H
            + self.gdn_value_total_dim * H
            + H * self.gdn_value_total_dim
            + 2 * self.num_gdn_heads * H
        )
        # QSA dense projections per layer: q (+ output gate) + k + v + o
        q_mult = 2 if self.has_qsa_output_gate else 1
        qsa_per_l = (
            q_mult * self.q_proj_out_features * H
            + 2 * self.kv_proj_out_features * H
            + H * self.q_proj_out_features
        )
        shared_per_l = 3 * H * self.shared_expert_intermediate_size + H
        router_per_l = self.num_local_experts * H
        hc_norm_per_l = self.num_hc_streams * (self.num_hc_streams + 2) * 2 + 4 * H
        dense_layers = (
            self.num_gdn_layers * gdn_per_l
            + self.num_qsa_layers * qsa_per_l
            + self.num_hidden_layers * (shared_per_l + router_per_l + hc_norm_per_l)
        )
        embed_and_head = self.vocab_size * H * (1 if self.tie_word_embeddings else 2)
        return (
            self.routed_moe_params
            + dense_layers
            + embed_and_head
            + self.ple_params
            + self.mtp_vision_params
        )

    def attention_output_target_name(self, layer_idx: int) -> str:
        """Return the sole legal DUO steering attachment module for ``layer_idx``."""
        return "self_attn.o_proj" if self.is_qsa_layer(layer_idx) else "linear_attn.out_proj"


QWEN4_35B_A3B_GEOMETRY = Qwen4MoeConfig()


@dataclass(frozen=True, slots=True)
class Qwen4MtpConfig:
    """Built-in 1-layer ``mtp.*`` speculative head for ``nvidia/Qwen4-35B-A3B-NVFP4``."""

    num_hidden_layers: int = 1
    hidden_size: int = 2048
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    num_local_experts: int = 256
    num_experts_per_tok: int = 8
    num_hc_streams: int = 4
    hc_lowrank: int = 256
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10_000_000.0
    block_size: int = 8
    layer_types: tuple[str, ...] = ("qsa",)
    use_dedicated_embeddings: bool = False

    def __post_init__(self) -> None:
        if self.num_hidden_layers <= 0:
            raise ValueError(f"Qwen4MtpConfig.num_hidden_layers must be > 0, got {self.num_hidden_layers}")
        if self.block_size < 2 or self.block_size > RUNG2_VERIFY_WIDTH:
            raise ValueError(f"Qwen4MtpConfig.block_size must be in [2, {RUNG2_VERIFY_WIDTH}], got {self.block_size}")
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError("Qwen4MtpConfig.layer_types length must match num_hidden_layers")

    @property
    def max_draft_tokens(self) -> int:
        return self.block_size - 1

    @property
    def total_params_estimate(self) -> int:
        h = self.hidden_size
        # feedback projections + 1 QSA layer + 256 experts + shared + 4-stream HC
        fb = 2 * h * h + 2 * h
        qsa = (2 * self.num_attention_heads * self.head_dim + 2 * self.num_key_value_heads * self.head_dim) * h + h * (self.num_attention_heads * self.head_dim)
        experts = self.num_local_experts * 3 * h * self.intermediate_size
        shared = 3 * h * self.shared_expert_intermediate_size
        return self.num_hidden_layers * (fb + qsa + experts + shared)


@dataclass(frozen=True, slots=True)
class Qwen4Dflash2Config:
    """Exact ``RadixArk/Qwen4-35B-A3B-Dflash2`` 5-layer sliding-window draft config."""

    hidden_size: int = 2048
    num_hidden_layers: int = 5
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 128
    intermediate_size: int = 6144
    vocab_size: int = 248_320
    sliding_window: int = 2048
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10_000_000.0
    block_size: int = 8
    mask_token_id: int = 248_077
    target_layer_ids: tuple[int, ...] = (19, 23, 27, 31, 35)
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_top_k: int = 16
    final_logit_softcapping: float | None = None
    has_embed_tokens: bool = False
    embed_norm: bool = False

    def __post_init__(self) -> None:
        if self.num_hidden_layers <= 0:
            raise ValueError("Qwen4Dflash2Config.num_hidden_layers must be > 0")
        if self.block_size < 2 or self.block_size > RUNG2_VERIFY_WIDTH:
            raise ValueError(f"Qwen4Dflash2Config.block_size must be in [2, {RUNG2_VERIFY_WIDTH}], got {self.block_size}")
        if not self.target_layer_ids:
            raise ValueError("Qwen4Dflash2Config.target_layer_ids must be non-empty")
        if self.selector_rank <= 0 or self.selector_top_k <= 0:
            raise ValueError("selector_rank and selector_top_k must be > 0")
        if self.conv_kernel_size <= 0 or self.conv_group_size <= 0:
            raise ValueError("conv_kernel_size and conv_group_size must be > 0")
        if not (0 <= self.mask_token_id < self.vocab_size):
            raise ValueError(f"mask_token_id ({self.mask_token_id}) out of vocab range [0, {self.vocab_size})")

    @property
    def max_draft_tokens(self) -> int:
        return self.block_size - 1

    @property
    def total_params_estimate(self) -> int:
        h = self.hidden_size
        q_dim = self.num_attention_heads * self.head_dim
        kv_dim = self.num_key_value_heads * self.head_dim
        per_layer = (q_dim + 2 * kv_dim) * h + h * q_dim + 3 * h * self.intermediate_size
        fc = h * (len(self.target_layer_ids) * h)
        selector = self.selector_rank * h + 2 * self.vocab_size * self.selector_rank
        return self.num_hidden_layers * per_layer + fc + selector

    @property
    def bf16_weights_bytes(self) -> int:
        return align_up(self.total_params_estimate * 2, INGOT_PAGE_ALIGN_BYTES)


QWEN4_MTP_DEFAULT = Qwen4MtpConfig()
QWEN4_DFLASH2_DEFAULT = Qwen4Dflash2Config()


# Verified Qwen/Qwen4-35B-A3B model-card sampling defaults (never read from generation_config.json).
QWEN4_35B_A3B_DEFAULT_SAMPLING = DefaultSamplingParameters(
    temperature=0.6,
    top_p=0.95,
    top_k=20,
    min_p=0.0,
    presence_penalty=0.0,
    repetition_penalty=1.0,
    temperature_bounds=SamplingBound(0.01, 2.0),
    top_p_bounds=SamplingBound(0.01, 1.0),
    top_k_bounds=SamplingBound(1, QWEN4_35B_A3B_GEOMETRY.vocab_size),
    min_p_bounds=SamplingBound(0.0, 0.99),
    presence_penalty_bounds=SamplingBound(0.0, 2.0),
    repetition_penalty_bounds=SamplingBound(1.0, 2.0),
    source="Qwen/Qwen4-35B-A3B official model card recommendations (never read from generation_config.json)",
)


ARM_QWEN4_PQA8 = QuantArmSpec(
    name="pqa8",
    description=(
        "Rung 2 Primary Integer Track (Progressive Long-K W4A8): QServe two-level "
        "UINT4->INT8 ([-119, 119] protective range, g64) routed MoE & PLE + "
        "W8A8 INT8 dense/lm_head + BF16 routers/HC/norms + FP32 GDN S_t + 4o6kv QSA"
    ),
    linear_precision=WeightPrecision.PQA8,
    kv_proj_precision=WeightPrecision.W8A8_INT8,
    norm_precision=WeightPrecision.BF16,
    lm_head_precision=WeightPrecision.W8A8_INT8,
    embedding_precision=WeightPrecision.W8A8_INT8,
    kv_cache_precision=KvCachePrecision.KV_4O6,
    weight_group_size=64,
    weight_bits_per_param=4.5,
    kv_bits_per_element=4.5,
    scale_dtype="fp32",
    requires_bfloat_to_half_pow2_prescale=False,
    requires_int8_act_quant_dispatch=True,
)

ARM_QWEN4_MXFP4 = QuantArmSpec(
    name="mxfp4",
    description=(
        "Rung 2 Primary Float4 Track (Calibrated OCP MXFP4): W4A16 OCP MXFP4 "
        "(E2M1, g32, UE8M0) routed MoE & PLE + W8A8 INT8 dense/lm_head + "
        "BF16 routers/HC/norms + FP32 GDN S_t + 4o6kv QSA"
    ),
    linear_precision=WeightPrecision.MXFP4,
    kv_proj_precision=WeightPrecision.W8A8_INT8,
    norm_precision=WeightPrecision.BF16,
    lm_head_precision=WeightPrecision.W8A8_INT8,
    embedding_precision=WeightPrecision.W8A8_INT8,
    kv_cache_precision=KvCachePrecision.KV_4O6,
    weight_group_size=32,
    weight_bits_per_param=4.25,
    kv_bits_per_element=4.5,
    scale_dtype="ue8m0",
    requires_bfloat_to_half_pow2_prescale=True,
    requires_int8_act_quant_dispatch=False,
)

ARM_QWEN4_NVFP4 = QuantArmSpec(
    name="nvfp4",
    description=(
        "Rung 2 Lossless QAD Intake Track (NVFP4 W4A16): block-16 E2M1 + E4M3 + "
        "FP32 global_scale routed MoE & PLE (never converted to integer affine) + "
        "W8A8/MXFP8 dense + BF16 routers/HC/norms + FP32 GDN S_t + 4o6kv QSA"
    ),
    linear_precision=WeightPrecision.NVFP4,
    kv_proj_precision=WeightPrecision.MXFP8,
    norm_precision=WeightPrecision.BF16,
    lm_head_precision=WeightPrecision.MXFP8,
    embedding_precision=WeightPrecision.MXFP8,
    kv_cache_precision=KvCachePrecision.KV_4O6,
    weight_group_size=16,
    weight_bits_per_param=4.5,
    kv_bits_per_element=4.5,
    scale_dtype="fp8_e4m3",
    requires_bfloat_to_half_pow2_prescale=False,
    requires_int8_act_quant_dispatch=False,
)

ARM_QWEN4_BF16 = QuantArmSpec(
    name="bf16",
    description=(
        "Rung 2 Exact Reference (Small Parity & Studio Configs): exact BF16 weights + "
        "FP32 GDN S_t + BF16 QSA KV cache"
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

QWEN4_MOE_ARMS: tuple[QuantArmSpec, ...] = (
    ARM_QWEN4_PQA8,
    ARM_QWEN4_MXFP4,
    ARM_QWEN4_NVFP4,
    ARM_QWEN4_BF16,
)

QWEN4_MOE_RECIPE = RecipeDeclaration(
    name="qwen4_moe",
    stage="stage1b",
    milestone="M2",
    status=RecipeStatus.IMPLEMENTED,
    model_types=("qwen4_moe",),
    architectures=("Qwen4MoeForCausalLM", "Qwen4MoeForConditionalGeneration"),
    canonical_model_id="Qwen/Qwen4-35B-A3B",
    default_sampling=QWEN4_35B_A3B_DEFAULT_SAMPLING,
    quant_arms=QWEN4_MOE_ARMS,
    implemented_module="alloys.recipes.qwen4_moe",
    notes=(
        "Rung 2 / Stage 1B hybrid MoE target (Qwen/Qwen4-35B-A3B: 40L 3:1 GDN+QSA, "
        "256E/top-8 + 1 shared, 4-stream HC, D=256 QSA 4o6kv 6.25 KiB/tok, FP32 GDN S_t, "
        "layer-2 PLE SSD/UMA, #505 CoreParameter=43 jmni-cortex/WARMIND DUO steering)."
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


def resolve_qwen4_kv_precision(
    arm: QuantArmSpec,
    kv_precision: KvCachePrecision | str = "auto",
) -> KvCachePrecision:
    """Resolve explicit ``kv_precision`` override (or ``'auto'`` -> ``arm.kv_cache_precision``)."""
    if isinstance(kv_precision, str) and kv_precision.strip().lower() == "auto":
        return arm.kv_cache_precision
    return _coerce_kv_precision(kv_precision)


def qwen4_kv_head_bytes(kv_precision: KvCachePrecision | str, head_dim: int) -> int:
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


def qwen4_kv_unit_bytes(
    kv_precision: KvCachePrecision | str,
    config: Qwen4MoeConfig = QWEN4_35B_A3B_GEOMETRY,
) -> int:
    """Exact bytes per physical KV page per plane (K or V) for one QSA layer."""
    return config.page_tokens * config.num_key_value_heads * qwen4_kv_head_bytes(
        kv_precision, config.head_dim
    )


def build_qwen4_cache_geometry(
    kv_precision: KvCachePrecision | str = KvCachePrecision.KV_4O6,
    config: Qwen4MoeConfig = QWEN4_35B_A3B_GEOMETRY,
    *,
    contiguous_alloc_pages: int = 4,
) -> CacheGeometrySpec:
    """Build exact unified ``PageId`` plane geometry for Qwen4's QSA layers.

    On canonical ``Qwen/Qwen4-35B-A3B`` (10 QSA layers, 2 KV heads, ``D = 256``,
    ``64 B/tok/layer`` compressed QSA indexer):
    - ``4o6kv``: ``5,760 + 640 = 6,400 B/tok = 6.25 KiB/tok`` (``0.78 GiB @ 128k``, ``1.56 GiB @ 256k``)
    - ``fp8``:   ``10,240 + 640 + 640 = 11,520 B/tok = 11.25 KiB/tok``
    - ``bf16``:  ``20,480 + 640 = 21,120 B/tok = 20.625 KiB/tok``
    """
    resolved = _coerce_kv_precision(kv_precision)
    n_qsa = config.num_qsa_layers
    if n_qsa <= 0:
        raise ValueError("Qwen4 hybrid cache geometry requires at least one QSA layer")

    elems_per_page_per_layer = config.page_tokens * config.num_key_value_heads * config.head_dim
    planes: list[CachePlaneSpec] = []

    if resolved is KvCachePrecision.BF16:
        plane_bytes_per_layer = elems_per_page_per_layer * 2
        total_plane_bytes = align_up(n_qsa * plane_bytes_per_layer, CONTINUATION_ALIGN_BYTES)
        planes.extend(
            [
                CachePlaneSpec(
                    name="qsa_k_bf16",
                    dtype="bf16",
                    bytes_per_page_per_layer=plane_bytes_per_layer,
                    total_bytes_per_page=total_plane_bytes,
                ),
                CachePlaneSpec(
                    name="qsa_v_bf16",
                    dtype="bf16",
                    bytes_per_page_per_layer=plane_bytes_per_layer,
                    total_bytes_per_page=total_plane_bytes,
                ),
            ]
        )
    elif resolved in (KvCachePrecision.FP8_E4M3, KvCachePrecision.INT8):
        if config.head_dim % 32 != 0:
            raise ValueError(f"FP8/INT8 KV requires head_dim % 32 == 0, got {config.head_dim}")
        data_dtype = "fp8_e4m3" if resolved is KvCachePrecision.FP8_E4M3 else "int8"
        data_bytes_per_layer = elems_per_page_per_layer
        # Per-head group-32 FP16 scale metadata (2 bytes per 32 elems -> 640 B/tok across 10L)
        scale_bytes_per_layer = (elems_per_page_per_layer // 32) * 2
        total_data_bytes = align_up(n_qsa * data_bytes_per_layer, CONTINUATION_ALIGN_BYTES)
        total_scale_bytes = align_up(n_qsa * scale_bytes_per_layer, CONTINUATION_ALIGN_BYTES)
        planes.extend(
            [
                CachePlaneSpec(
                    name=f"qsa_k_{data_dtype}",
                    dtype=data_dtype,
                    bytes_per_page_per_layer=data_bytes_per_layer,
                    total_bytes_per_page=total_data_bytes,
                ),
                CachePlaneSpec(
                    name=f"qsa_v_{data_dtype}",
                    dtype=data_dtype,
                    bytes_per_page_per_layer=data_bytes_per_layer,
                    total_bytes_per_page=total_data_bytes,
                ),
                CachePlaneSpec(
                    name="qsa_k_scales_fp16",
                    dtype="fp16",
                    bytes_per_page_per_layer=scale_bytes_per_layer,
                    total_bytes_per_page=total_scale_bytes,
                ),
                CachePlaneSpec(
                    name="qsa_v_scales_fp16",
                    dtype="fp16",
                    bytes_per_page_per_layer=scale_bytes_per_layer,
                    total_bytes_per_page=total_scale_bytes,
                ),
            ]
        )
    elif resolved is KvCachePrecision.KV_4O6:
        if config.head_dim % 16 != 0:
            raise ValueError(f"4o6kv requires head_dim % 16 == 0, got {config.head_dim}")
        data_bytes_per_layer = elems_per_page_per_layer // 2
        scale_bytes_per_layer = elems_per_page_per_layer // 16
        total_data_bytes = align_up(n_qsa * data_bytes_per_layer, CONTINUATION_ALIGN_BYTES)
        total_scale_bytes = align_up(n_qsa * scale_bytes_per_layer, CONTINUATION_ALIGN_BYTES)
        planes.extend(
            [
                CachePlaneSpec(
                    name="qsa_k_4o6_e2m1",
                    dtype="fp4_e2m1",
                    bytes_per_page_per_layer=data_bytes_per_layer,
                    total_bytes_per_page=total_data_bytes,
                ),
                CachePlaneSpec(
                    name="qsa_v_4o6_e2m1",
                    dtype="fp4_e2m1",
                    bytes_per_page_per_layer=data_bytes_per_layer,
                    total_bytes_per_page=total_data_bytes,
                ),
                CachePlaneSpec(
                    name="qsa_k_4o6_e4m3",
                    dtype="fp8_e4m3",
                    bytes_per_page_per_layer=scale_bytes_per_layer,
                    total_bytes_per_page=total_scale_bytes,
                ),
                CachePlaneSpec(
                    name="qsa_v_4o6_e4m3",
                    dtype="fp8_e4m3",
                    bytes_per_page_per_layer=scale_bytes_per_layer,
                    total_bytes_per_page=total_scale_bytes,
                ),
            ]
        )
    else:
        raise ValueError(f"Unsupported kv_precision: {resolved}")

    if config.qsa_indexer_bytes_per_tok > 0:
        idx_per_layer = config.page_tokens * config.qsa_indexer_bytes_per_tok
        total_idx = align_up(n_qsa * idx_per_layer, CONTINUATION_ALIGN_BYTES)
        planes.append(
            CachePlaneSpec(
                name="qsa_indexer_fp8",
                dtype="fp8_e4m3",
                bytes_per_page_per_layer=idx_per_layer,
                total_bytes_per_page=total_idx,
            )
        )

    return CacheGeometrySpec(
        num_kv_layers=n_qsa,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        page_tokens=config.page_tokens,
        context_limit=config.context_limit,
        kv_precision=resolved,
        planes=tuple(planes),
        contiguous_alloc_pages=contiguous_alloc_pages,
    )


def build_qwen4_continuation_layout(
    config: Qwen4MoeConfig = QWEN4_35B_A3B_GEOMETRY,
    *,
    max_active: int = RUNG2_MAX_ACTIVE,
    state_rows_per_request: int = 1,
    snapshot_rows: int = RUNG2_DEFAULT_SNAPSHOT_ROWS,
) -> ContinuationLayoutSpec:
    """Construct the exact 256-byte-aligned ``ContinuationPool`` layout for ``qwen4_moe``.

    Explicitly reserves 256-byte-aligned **FP32** (or BF16 if configured; NEVER 4-bit/8-bit)
    GDN recurrent state ``S_t`` regions for every GDN layer alongside 4-stream HC metadata,
    final hidden state, cursor metadata, and Philox RNG state, with immutable null row 0.
    """
    if config.gdn_state_precision not in VALID_GDN_STATE_PRECISIONS:
        raise ValueError(
            f"GDN S_t precision must be in {sorted(VALID_GDN_STATE_PRECISIONS)}, "
            f"got {config.gdn_state_precision!r}"
        )

    regions: list[StateRegionSpec] = []
    cur = 0

    def _add(name: str, nbytes: int, dtype: str, desc: str) -> None:
        nonlocal cur
        off = align_up(cur, CONTINUATION_ALIGN_BYTES)
        regions.append(
            StateRegionSpec(
                name=name,
                offset_bytes=off,
                size_bytes=nbytes,
                dtype=dtype,
                description=desc,
            )
        )
        cur = align_up(off + nbytes, CONTINUATION_ALIGN_BYTES)

    _add(
        "final_hidden",
        config.hidden_size * 2,
        "bf16",
        f"Saved final hidden vector bf16[{config.hidden_size}] for Resume",
    )
    _add(
        "cursor_meta",
        56,
        "struct<6xi64,2xi32>",
        "Rotary position, consumed/generated cursors, last token, generation",
    )
    _add(
        "philox_rng",
        40,
        "struct<6xu32,2xu64>",
        "Per-slot Philox-4x32-10 RNG state (batch-packing invariant)",
    )
    _add(
        "core_parameters",
        16,
        "f32[4]",
        "Active #505 CoreParameter FP32 values (index 0 = steering_scale)",
    )
    _add(
        "hc_streams",
        config.num_hc_streams * config.hidden_size * 2,
        "bf16",
        f"{config.num_hc_streams}-stream Hyper-Connections residual checkpoint",
    )

    state_dtype = config.gdn_state_precision
    state_bytes_per_layer = config.gdn_state_bytes_per_layer
    for layer_idx in config.gdn_layer_indices:
        _add(
            f"gdn_state_L{layer_idx}",
            state_bytes_per_layer,
            state_dtype,
            (
                f"Layer {layer_idx} GDN recurrent state S_t "
                f"{state_dtype}[{config.num_gdn_heads},{config.gdn_value_dim},{config.gdn_key_dim}]"
            ),
        )
        if config.gdn_conv_kernel > 0:
            conv_bytes = max(
                config.gdn_conv_kernel * config.hidden_size * 4,
                config.gdn_qkv_out_features * max(config.gdn_conv_kernel - 1, 1) * 2,
            )
            _add(
                f"gdn_conv_L{layer_idx}",
                conv_bytes,
                "bf16",
                f"Layer {layer_idx} GDN short-conv history bf16[{config.gdn_qkv_out_features},{max(config.gdn_conv_kernel - 1, 1)}]",
            )
    if config.hc_lowrank > 0 and config.ple_conv_kernel_size > 1:
        ple_state_len = config.ple_conv_dilation * (config.ple_conv_kernel_size - 1)
        _add(
            f"ple_conv_L{config.ple_layer_index}",
            config.num_hc_streams * config.hidden_size * ple_state_len * 2,
            "bf16",
            f"Layer {config.ple_layer_index} PLE dilated-conv history bf16[{config.num_hc_streams * config.hidden_size},{ple_state_len}]",
        )
        _add(
            "ple_token_history",
            16,
            "i64[2]",
            "Layer 1 PLE preceding 2 token IDs for n-gram hashing",
        )

    row_bytes = align_up(cur, CONTINUATION_ALIGN_BYTES)
    return ContinuationLayoutSpec(
        max_active=max_active,
        state_rows_per_request=state_rows_per_request,
        snapshot_rows=snapshot_rows,
        regions=tuple(regions),
        row_bytes=row_bytes,
    )


def build_qwen4_program_catalog(
    *,
    max_active: int = RUNG2_MAX_ACTIVE,
    include_speculative: bool = True,
) -> tuple[ProgramSpec, ...]:
    """Enumerate the static Rung 2 ``Program`` catalog for ``qwen4_moe`` (including DFlash2)."""
    if max_active != 4:
        raise ValueError(f"Rung 2 catalog is specified for max_active=4, got {max_active}")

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
    if include_speculative:
        for b in batch_sizes:
            programs.append(
                ProgramSpec(
                    kind=ProgramKind.SPECULATIVE,
                    batch_size=b,
                    decode_width=4,
                    draft_tokens=3,
                    verify_budget=b * 4,
                    allows_dual_frame_pipeline=True,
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
class Qwen4MemoryBudget:
    """Exact breakdown of active GPU residency for ``Qwen/Qwen4-35B-A3B`` (SSD vs UMA PLE)."""

    arm_name: str
    ple_mode: str
    kv_precision: KvCachePrecision
    kv_tokens_capacity: int
    kv_bytes_per_token: float
    kv_128k_gib: float
    kv_256k_gib: float
    routed_moe_bytes: int
    dense_core_bytes: int
    ple_resident_bytes: int
    sidecar_bytes: int
    kv_cache_bytes: int
    continuation_pool_bytes: int
    retained_storage_bytes: int
    scratch_arena_bytes: int
    speculative_method: str = "none"
    draft_weights_bytes: int = 0

    @property
    def core_weights_bytes(self) -> int:
        return self.routed_moe_bytes + self.dense_core_bytes

    @property
    def total_weights_bytes(self) -> int:
        return self.core_weights_bytes + self.ple_resident_bytes + self.sidecar_bytes + self.draft_weights_bytes

    @property
    def total_serving_bytes(self) -> int:
        return (
            self.total_weights_bytes
            + self.kv_cache_bytes
            + self.continuation_pool_bytes
            + self.retained_storage_bytes
            + self.scratch_arena_bytes
        )

    @property
    def core_weights_gib(self) -> float:
        return self.core_weights_bytes / (1024**3)

    @property
    def ple_resident_gib(self) -> float:
        return self.ple_resident_bytes / (1024**3)

    @property
    def total_weights_gib(self) -> float:
        return self.total_weights_bytes / (1024**3)

    @property
    def total_serving_gib(self) -> float:
        return self.total_serving_bytes / (1024**3)

    @property
    def kv_kib_per_token(self) -> float:
        return self.kv_bytes_per_token / 1024.0

    @property
    def fits_ssd_ple_22gib_ceiling(self) -> bool:
        return self.total_serving_bytes <= RUNG2_SSD_PLE_RESIDENCY_LIMIT_BYTES

    @property
    def fits_ssd_ple_26gib_ceiling(self) -> bool:
        return self.total_serving_bytes <= RUNG2_SSD_PLE_SPEC_RESIDENCY_LIMIT_BYTES

    @property
    def fits_uma_ple_33gib_ceiling(self) -> bool:
        return self.total_serving_bytes <= RUNG2_UMA_PLE_RESIDENCY_LIMIT_BYTES

    @property
    def fits_m5pro_dev_cap(self) -> bool:
        return self.total_serving_bytes <= RUNG2_DEV_CAP_BYTES

    @property
    def fits_4o6kv_per_token_ceiling(self) -> bool:
        return self.kv_bytes_per_token <= RUNG2_4O6KV_MAX_BYTES_PER_TOK


def _dense_bpw_for_arm(arm: QuantArmSpec) -> float:
    if arm.name == "bf16":
        return 16.0
    if arm.name == "nvfp4":
        return 8.25
    # pqa8 & mxfp4 use long-K W8A8 INT8 (8.0 bpw) for dense/lm_head projections.
    return 8.0


def _routed_and_ple_bpw_for_arm(arm: QuantArmSpec) -> float:
    return float(arm.weight_bits_per_param)


def estimate_qwen4_memory_budget(
    arm: QuantArmSpec | str = ARM_QWEN4_PQA8,
    config: Qwen4MoeConfig = QWEN4_35B_A3B_GEOMETRY,
    *,
    ple_mode: str = "ssd",
    kv_precision: KvCachePrecision | str = "4o6",
    kv_tokens: int = 8_192,
    max_active: int = RUNG2_MAX_ACTIVE,
    snapshot_rows: int = 4,
    include_duo_sidecar: bool = True,
    speculative_method: str = "none",
    dflash2_config: Qwen4Dflash2Config = QWEN4_DFLASH2_DEFAULT,
) -> Qwen4MemoryBudget:
    """Compute exact M5 Pro 64 GB / M5 Ultra residency for ``Qwen/Qwen4-35B-A3B``.

    Matches ``report.md §1.3``:
    - ``ple_mode="ssd"``: ``~20.2–21.5 GiB`` baseline (``<= 22 GiB``), ``<= 26 GiB`` with ``mtp`` / ``dflash2``
    - ``ple_mode="uma"``: ``~30.0–32.2 GiB`` total serving residency (``<= 33 GiB``)
    - ``kv_precision="4o6"``: exact ``6.25 KiB/tok`` (``0.78 GiB @ 128k``, ``1.56 GiB @ 256k``)
    """
    mode = ple_mode.strip().lower()
    if mode not in VALID_PLE_MODES:
        raise ValueError(f"Unsupported ple_mode {ple_mode!r}; expected one of {sorted(VALID_PLE_MODES)}")
    spec_mode = speculative_method.strip().lower()
    if spec_mode not in VALID_QWEN4_SPECULATIVE_METHODS:
        raise ValueError(
            f"Unsupported speculative_method {speculative_method!r}; "
            f"expected one of {sorted(VALID_QWEN4_SPECULATIVE_METHODS)}"
        )

    resolved_arm = QWEN4_MOE_RECIPE.get_arm(arm) if isinstance(arm, str) else arm
    resolved_kv = resolve_qwen4_kv_precision(resolved_arm, kv_precision)

    routed_bpw = _routed_and_ple_bpw_for_arm(resolved_arm)
    dense_bpw = _dense_bpw_for_arm(resolved_arm)

    # 1. Routed MoE experts (32.21B params on canonical 35B-A3B)
    routed_moe_bytes = align_up(
        int(round(config.routed_moe_params * routed_bpw / 8.0)),
        INGOT_PAGE_ALIGN_BYTES,
    )

    # 2. Dense text core: quantized GDN/QSA/shared/embed/lm_head + exact BF16 routers/HC/norms/MTP
    H = config.hidden_size
    gdn_lin_params = config.num_gdn_layers * (
        config.gdn_qkv_out_features * H
        + config.gdn_value_total_dim * H
        + H * config.gdn_value_total_dim
        + 2 * config.num_gdn_heads * H
    )
    q_mult = 2 if config.has_qsa_output_gate else 1
    qsa_lin_params = config.num_qsa_layers * (
        q_mult * config.q_proj_out_features * H
        + 2 * config.kv_proj_out_features * H
        + H * config.q_proj_out_features
    )
    shared_params = config.num_hidden_layers * (3 * H * config.shared_expert_intermediate_size)
    embed_head_params = config.vocab_size * H * (1 if config.tie_word_embeddings else 2)
    quantizable_dense_params = gdn_lin_params + qsa_lin_params + shared_params + embed_head_params

    # Exact BF16-protected weights (routers, 4-stream HC mixers, norms, shared gates) + MTP/vision
    router_hc_norm_params = config.num_hidden_layers * (
        config.num_local_experts * H + 4 * H + config.num_hc_streams * (config.num_hc_streams + 2) * 2
    )
    protected_bf16_bytes = router_hc_norm_params * 2
    mtp_vision_bpw = 16.0 if resolved_arm.name == "bf16" else 8.0
    mtp_vision_bytes = int(round(config.mtp_vision_params * mtp_vision_bpw / 8.0))

    dense_core_bytes = align_up(
        int(round(quantizable_dense_params * dense_bpw / 8.0))
        + protected_bf16_bytes
        + mtp_vision_bytes,
        INGOT_PAGE_ALIGN_BYTES,
    )

    # 3. Layer-2 PLE table (20.48B params on canonical 35B-A3B)
    if mode == "uma" and config.ple_params > 0:
        ple_resident_bytes = align_up(
            int(round(config.ple_params * routed_bpw / 8.0)),
            INGOT_PAGE_ALIGN_BYTES,
        )
        ple_row_cache_bytes = 0
    else:
        ple_resident_bytes = 0
        # 4-way two-choice RowCache + resident scales for F_NOCACHE SSD PLE streaming (scaled by table size)
        ple_row_cache_bytes = (
            min(64 * 1024 * 1024, align_up(max(1, config.ple_params // 320), INGOT_PAGE_ALIGN_BYTES))
            if config.ple_params > 0
            else 0
        )

    # 4. DUO Steering Sidecar (qwen_rank2: FP32[2, H] + FP32 scalar per layer -> ~598 KiB on 35B-A3B)
    sidecar_bytes = (
        align_up(config.num_hidden_layers * (2 * H * 4 + 4), INGOT_PAGE_ALIGN_BYTES)
        if include_duo_sidecar
        else 0
    )

    # 5. QSA KV cache geometry (exact 6.25 KiB/tok in 4o6kv!)
    kv_geo = build_qwen4_cache_geometry(resolved_kv, config)
    kv_bytes_per_tok = kv_geo.bytes_per_token_all_layers
    kv_128k_gib = (131_072 * kv_bytes_per_tok) / (1024**3)
    kv_256k_gib = (262_144 * kv_bytes_per_tok) / (1024**3)
    kv_cache_bytes = kv_geo.kv_bytes_for_tokens(kv_tokens, align_contiguous_runs=True)

    # 6. ContinuationPool (null row 0 + max_active execution rows + snapshot_rows)
    cont_layout = build_qwen4_continuation_layout(
        config,
        max_active=max_active,
        snapshot_rows=max(1, snapshot_rows),
    )
    continuation_pool_bytes = cont_layout.total_bytes

    # 7. RetainedStorage & ScratchArena (bounded, strip-packed)
    retained_storage_bytes = align_up(16 * 1024 * 1024 + ple_row_cache_bytes, INGOT_PAGE_ALIGN_BYTES)
    scratch_arena_bytes = align_up(
        max(4 * 1024 * 1024, 256 * config.hidden_size * config.num_hc_streams * 8),
        INGOT_PAGE_ALIGN_BYTES,
    )

    draft_weights_bytes = 0
    if spec_mode == "dflash2":
        draft_weights_bytes = dflash2_config.bf16_weights_bytes
    elif spec_mode == "mtp":
        # Built-in mtp.* head (1 QSA+MoE layer, NVFP4 experts + BF16 dense; ~500 MiB)
        draft_weights_bytes = align_up(
            int(round(QWEN4_MTP_DEFAULT.total_params_estimate * 4.5 / 8.0)),
            INGOT_PAGE_ALIGN_BYTES,
        )

    return Qwen4MemoryBudget(
        arm_name=resolved_arm.name,
        ple_mode=mode,
        kv_precision=resolved_kv,
        kv_tokens_capacity=kv_tokens,
        kv_bytes_per_token=kv_bytes_per_tok,
        kv_128k_gib=kv_128k_gib,
        kv_256k_gib=kv_256k_gib,
        routed_moe_bytes=routed_moe_bytes,
        dense_core_bytes=dense_core_bytes,
        ple_resident_bytes=ple_resident_bytes,
        sidecar_bytes=sidecar_bytes,
        kv_cache_bytes=kv_cache_bytes,
        continuation_pool_bytes=continuation_pool_bytes,
        retained_storage_bytes=retained_storage_bytes,
        scratch_arena_bytes=scratch_arena_bytes,
        speculative_method=spec_mode,
        draft_weights_bytes=draft_weights_bytes,
    )


__all__ = [
    "ALLOWED_DUO_SIDECAR_FORMATS",
    "ARM_QWEN4_BF16",
    "ARM_QWEN4_MXFP4",
    "ARM_QWEN4_NVFP4",
    "ARM_QWEN4_PQA8",
    "PROGRAM_KIND_SPECULATIVE",
    "QWEN4_35B_A3B_DEFAULT_SAMPLING",
    "QWEN4_35B_A3B_GEOMETRY",
    "QWEN4_DFLASH2_DEFAULT",
    "QWEN4_MOE_ARMS",
    "QWEN4_MOE_RECIPE",
    "QWEN4_MTP_DEFAULT",
    "QWEN4_STEERING_SCALE_CORE_PARAM",
    "RUNG2_4O6KV_MAX_BYTES_PER_TOK",
    "RUNG2_COMPLETION_CAPACITY_C",
    "RUNG2_COMPLETION_TOKEN_CAPACITY_T",
    "RUNG2_DEFAULT_SNAPSHOT_ROWS",
    "RUNG2_DEV_CAP_BYTES",
    "RUNG2_MAX_ACTIVE",
    "RUNG2_MAX_DRAFT_TOKENS",
    "RUNG2_PREFILL_CHUNK_SIZE",
    "RUNG2_SSD_PLE_RESIDENCY_LIMIT_BYTES",
    "RUNG2_SSD_PLE_SPEC_RESIDENCY_LIMIT_BYTES",
    "RUNG2_UMA_PLE_RESIDENCY_LIMIT_BYTES",
    "RUNG2_VERIFY_WIDTH",
    "VALID_GDN_STATE_PRECISIONS",
    "VALID_PLE_MODES",
    "VALID_QWEN4_LAYER_TYPES",
    "VALID_QWEN4_SPECULATIVE_METHODS",
    "VALUE_SOURCE_CORE_PARAMETER",
    "CoreParameterSpec",
    "Qwen4Dflash2Config",
    "Qwen4MemoryBudget",
    "Qwen4MoeConfig",
    "Qwen4MtpConfig",
    "build_qwen4_cache_geometry",
    "build_qwen4_continuation_layout",
    "build_qwen4_program_catalog",
    "default_qwen4_layer_types",
    "estimate_qwen4_memory_budget",
    "qwen4_kv_head_bytes",
    "qwen4_kv_unit_bytes",
    "resolve_qwen4_kv_precision",
]
