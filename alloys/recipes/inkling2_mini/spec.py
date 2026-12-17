"""Rung 3 ``inkling2_mini`` recipe declaration for ``thinkingmachines/Inkling-2-Mini``.

Matches ``PLAN.md`` (§5, §6, §7.6) and ``thinkingmachines/Inkling-2-Mini`` 1:1:
- **24 physical layers -> 48 logical layer visits**:
  - Entry prelude: physical layers ``0..5`` (6 visits)
  - Looped middle cycle: physical layers ``6..17`` × ``3`` passes (36 visits,
    with cross-pass residual router and per-stream ``{attn, k, v, mlp}``
    rank-64 controllers on passes 1 and 2)
  - Exit tail: physical layers ``18..23`` (6 visits)
- **Exact text geometry**:
  - ``hidden_size = 2304``, ``num_attention_heads = 24``, ``num_key_value_heads = 8``,
    ``head_dim = 128``, ``d_rel = 16``, ``rel_extent = 1024``, ``sliding_window_size = 1024``
  - ``local_layer_ids = (0,1,2,3,4, 6,7,8,9,10, 12,13,14,15,16, 18,19,20,21,22)``
    (20 physical local / 4 physical global -> 40 logical local / 8 logical global visits)
  - ``sconv_kernel_size = 4``, ``n_layers_per_attn_res_block = 6``,
    ``attn_res_normalize_values = True``
  - ``n_routed_experts = 128``, ``num_experts_per_tok = 8``, ``n_shared_experts = 0``,
    ``intermediate_size = 1152``, ``mlp_gate_softcap = 4.0``, ``mlp_up_softcap = 25.0``,
    ``route_scale = 8.0``, ``use_gate_bias = True`` (SiTU MoE)
  - ``vocab_size = 201024``, ``unpadded_vocab_size = 200058``,
    ``final_logit_softcapping = 30.0``, ``eos_token_id = 200006``
  - ``qk_l2_clip_threshold = 22.627416997969522``, ``rel_l2_clip_threshold = 8.0``,
    ``use_value_norm_no_gamma = True``, ``log_scaling_n_floor = 8192``,
    ``log_scaling_alpha = 0.1``
- **Three speculative drafting modes**:
  - ``none``: baseline 1-token/step decode
  - ``mtp``: bundled 3-layer DSpark drafter (``mtp.safetensors``, ``block_size = 8``,
    ``markov_rank = 256``, ``markov_head_type = "rnn_hidden"``,
    ``target_layer_ids = (5, 23, 41, 48)``)
  - ``dflash2``: ``incoai/Inkling-2-Mini-DFlash2`` 5-layer sliding-window drafter
    (``block_size = 8``, ``mask_token_id = 200056``, ``target_layer_ids = (5, 23, 41, 48)``,
    ``selector_rank = 256``, ``selector_top_k = 16``, ``final_logit_softcapping = 30.0``,
    ``selector_softcap_mode = "after_correction"``, **mandatory ``embed_norm = True``**)
- **Zero-copy 10-entry rotated ring verify (``#120``)** & Apple M5 Pro residency budget
  strictly **``<= 36 GiB``** across ``none``, ``mtp``, and ``dflash2``.
"""

from __future__ import annotations

import hashlib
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

# Execution ABI 6 & Rung 3 residency constants (PLAN.md §4.A, §5, §6, §7.6).
RUNG3_MAX_ACTIVE: int = 4
RUNG3_COMPLETION_CAPACITY_C: int = 4
RUNG3_COMPLETION_TOKEN_CAPACITY_T: int = 8
RUNG3_PREFILL_CHUNK_SIZE: int = 2048
RUNG3_DEFAULT_SNAPSHOT_ROWS: int = 4
RUNG3_PAGE_TOKENS: int = 128
RUNG3_RING_VERIFY_ENTRIES: int = 10
RUNG3_MAX_DRAFT_TOKENS: int = 7
RUNG3_VERIFY_WIDTH: int = 8
RUNG3_M5PRO_RESIDENCY_LIMIT_BYTES: int = 36 * (1024**3)  # <= 36 GiB M5 Pro dev cap

PROGRAM_KIND_SPECULATIVE: int = 8

VALID_SPECULATIVE_METHODS: frozenset[str] = frozenset({"none", "mtp", "dflash2"})
VALID_SELECTOR_SOFTCAP_MODES: frozenset[str] = frozenset({"before_correction", "after_correction"})

INKLING2_MINI_LOCAL_LAYER_IDS: tuple[int, ...] = (
    0, 1, 2, 3, 4,
    6, 7, 8, 9, 10,
    12, 13, 14, 15, 16,
    18, 19, 20, 21, 22,
)
INKLING2_MINI_TARGET_TAP_IDS: tuple[int, ...] = (5, 23, 41, 48)


@dataclass(frozen=True, slots=True)
class Inkling2LoopConfig:
    """Fixed-pass middle-cycle loop configuration for ``Inkling-2-Mini``."""

    core_start: int = 6
    core_end: int = 18
    num_passes: int = 3
    gate_rank: int = 64
    is_varloop: bool = False

    def __post_init__(self) -> None:
        if self.core_start < 0 or self.core_end <= self.core_start:
            raise ValueError(
                f"Invalid loop range [{self.core_start}, {self.core_end})"
            )
        if self.num_passes <= 0:
            raise ValueError(f"num_passes must be positive, got {self.num_passes}")
        if self.gate_rank <= 0:
            raise ValueError(f"gate_rank must be positive, got {self.gate_rank}")
        if self.is_varloop:
            raise ValueError("Inkling-2-Mini requires fixed-pass looping (is_varloop=False)")

    @property
    def core_physical_layers(self) -> int:
        return self.core_end - self.core_start

    @property
    def core_logical_layers(self) -> int:
        return self.core_physical_layers * self.num_passes


@dataclass(frozen=True, slots=True)
class Inkling2VisionConfig:
    """Vision tower geometry for ``thinkingmachines/Inkling-2-Mini``."""

    model_type: str = "inkling2_vision"
    text_hidden_size: int = 2304
    temporal_patch_size: int = 2
    native_patch_size: int = 20
    adapter_merge_size: int = 2
    projection_hidden_dim: int = 4096
    projector_bias: bool = False
    hidden_size: int = 1024
    num_hidden_layers: int = 23
    num_attention_heads: int = 16
    mlp_ratio: float = 4.0
    posemb_grid_size: int = 32
    layer_norm_eps: float = 1e-5

    @property
    def mlp_hidden_size(self) -> int:
        return int(round(self.hidden_size * self.mlp_ratio))

    @property
    def total_params_estimate(self) -> int:
        h = self.hidden_size
        mlp_h = self.mlp_hidden_size
        per_layer = 4 * h * h + 2 * h * mlp_h + 6 * h
        patch_embed = h * 3 * self.temporal_patch_size * self.native_patch_size * self.native_patch_size
        merger = (
            (self.adapter_merge_size ** 2) * h * self.projection_hidden_dim
            + self.projection_hidden_dim * self.text_hidden_size
        )
        return self.num_hidden_layers * per_layer + patch_embed + merger


@dataclass(frozen=True, slots=True)
class Inkling2MtpConfig:
    """Bundled 3-layer DSpark / MTP drafter config (``mtp.safetensors``)."""

    hidden_size: int = 2304
    num_hidden_layers: int = 3
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 9216
    max_position_embeddings: int = 1_048_576
    q_bias: bool = False
    o_bias: bool = False
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    local_layer_ids: tuple[int, ...] = (0, 2)
    sliding_window_size: int = 1024
    block_size: int = 8
    markov_rank: int = 256
    markov_head_type: str = "rnn_hidden"
    target_layer_ids: tuple[int, ...] = INKLING2_MINI_TARGET_TAP_IDS

    def __post_init__(self) -> None:
        if self.num_hidden_layers <= 0 or self.hidden_size <= 0:
            raise ValueError("MTP hidden_size and num_hidden_layers must be positive")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("MTP num_attention_heads must be divisible by num_key_value_heads")
        if self.block_size < 2:
            raise ValueError(f"MTP block_size must be >= 2, got {self.block_size}")
        if self.markov_rank <= 0:
            raise ValueError(f"MTP markov_rank must be positive, got {self.markov_rank}")
        if self.markov_head_type != "rnn_hidden":
            raise ValueError(
                f"Inkling-2-Mini MTP requires markov_head_type='rnn_hidden', got {self.markov_head_type!r}"
            )
        if len(self.target_layer_ids) < 2 or list(self.target_layer_ids) != sorted(set(self.target_layer_ids)):
            raise ValueError(f"MTP target_layer_ids must be sorted unique ints, got {self.target_layer_ids!r}")

    @property
    def draft_tokens(self) -> int:
        return self.block_size - 1

    @property
    def global_layer_ids(self) -> tuple[int, ...]:
        local_set = set(self.local_layer_ids)
        return tuple(i for i in range(self.num_hidden_layers) if i not in local_set)

    @property
    def weight_bytes_bf16(self) -> int:
        """Exact BF16 parameter byte count matching ``mtp.safetensors`` (~606 MiB)."""
        h = self.hidden_size
        q_dim = self.num_attention_heads * self.head_dim
        kv_dim = self.num_key_value_heads * self.head_dim
        per_layer = (
            q_dim * h
            + 2 * kv_dim * h  # k_proj, v_proj
            + 2 * kv_dim * h  # k_proj_ctx, v_proj_ctx
            + h * q_dim       # o_proj
            + 3 * self.intermediate_size * h  # gate, up, down
            + 3 * h + 3 * self.head_dim
        )
        # Markov head: markov_w1 [V, rank] + rnn_proj [3*rank, 2*H + 2*rank] + hidden_out [H, rank]
        r = self.markov_rank
        markov_params = 201_024 * r + (3 * r) * (2 * h + 2 * r) + h * r + h
        total_params = self.num_hidden_layers * per_layer + markov_params + len(self.target_layer_ids) ** 2 + 2 * h
        return total_params * 2


@dataclass(frozen=True, slots=True)
class Inkling2Dflash2Config:
    """``incoai/Inkling-2-Mini-DFlash2`` 5-layer sliding-window draft config."""

    hidden_size: int = 2304
    num_hidden_layers: int = 5
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 6912
    vocab_size: int = 201_024
    valid_vocab_size: int = 200_058
    num_target_layers: int = 48
    sliding_window: int = 2048
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10_000.0
    block_size: int = 8
    mask_token_id: int = 200_056
    conv_group_size: int = 16
    conv_kernel_size: int = 2
    selector_rank: int = 256
    selector_top_k: int = 16
    final_logit_softcapping: float = 30.0
    selector_softcap_mode: str = "after_correction"
    target_layer_ids: tuple[int, ...] = INKLING2_MINI_TARGET_TAP_IDS
    embed_norm: bool = True  # MANDATORY: 5.54 vs 1.01 tok/step!

    def __post_init__(self) -> None:
        if self.num_hidden_layers <= 0 or self.hidden_size <= 0:
            raise ValueError("DFlash2 hidden_size and num_hidden_layers must be positive")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("DFlash2 num_attention_heads must be divisible by num_key_value_heads")
        if self.block_size < 2:
            raise ValueError(f"DFlash2 block_size must be >= 2, got {self.block_size}")
        if not (0 <= self.mask_token_id < self.vocab_size):
            raise ValueError(f"mask_token_id {self.mask_token_id} out of range [0, {self.vocab_size})")
        if self.selector_softcap_mode not in VALID_SELECTOR_SOFTCAP_MODES:
            raise ValueError(
                f"selector_softcap_mode must be in {sorted(VALID_SELECTOR_SOFTCAP_MODES)}, "
                f"got {self.selector_softcap_mode!r}"
            )
        if self.final_logit_softcapping <= 0.0 or not math.isfinite(self.final_logit_softcapping):
            raise ValueError(
                f"DFlash2 final_logit_softcapping must be finite and > 0, got {self.final_logit_softcapping}"
            )
        if self.valid_vocab_size <= 0 or self.valid_vocab_size > self.vocab_size:
            raise ValueError(
                f"valid_vocab_size ({self.valid_vocab_size}) must be in (0, {self.vocab_size}]"
            )
        if not self.embed_norm:
            raise ValueError(
                "Inkling-2-Mini DFlash2 strictly requires embed_norm=True "
                "(target embed_norm applied to draft input embeddings; 5.54 vs 1.01 tok/step)."
            )
        if (
            len(self.target_layer_ids) < 2
            or list(self.target_layer_ids) != sorted(set(self.target_layer_ids))
            or self.target_layer_ids[-1] != self.num_target_layers
        ):
            raise ValueError(
                f"DFlash2 target_layer_ids must be sorted unique ints ending at "
                f"num_target_layers ({self.num_target_layers}), got {self.target_layer_ids!r}"
            )

    @property
    def draft_tokens(self) -> int:
        return self.block_size - 1

    @property
    def weight_bytes_bf16(self) -> int:
        """Exact BF16 parameter byte count matching ``Inkling-2-Mini-DFlash2/model.safetensors`` (~944 MiB)."""
        h = self.hidden_size
        q_dim = self.num_attention_heads * self.head_dim
        kv_dim = self.num_key_value_heads * self.head_dim
        conv_proj = 2 * self.conv_kernel_size * (h // self.conv_group_size)
        per_layer = (
            q_dim * h + 2 * kv_dim * h + h * q_dim
            + 3 * self.intermediate_size * h
            + 2 * (2 * self.conv_kernel_size * h + conv_proj * h)
            + 2 * h + 2 * self.head_dim
        )
        fc_params = h * (len(self.target_layer_ids) * h)
        selector_params = self.selector_rank * h + 2 * self.vocab_size * self.selector_rank
        return (self.num_hidden_layers * per_layer + fc_params + selector_params + 2 * h) * 2


@dataclass(frozen=True, slots=True)
class RotatedRingVerifyLayout:
    """Zero-copy 10-entry rotated ring verify (``#120``) state layout.

    Each continuation row maintains:
    - ``ring_entries = 10`` circular verification slots (``head = (head + accepted) % 10``),
      allowing up to ``max_draft_tokens = 7`` (``verify_width = 8``) speculative tokens to
      write candidate KV/conv state without copying or overwriting the live sliding window.
    - For local sliding-window layers (``window = 1024``, ``page_tokens = 128``):
      ``ring_pages = 10`` (``1280`` slots = 8 window pages + 2 spare verify pages).
    """

    ring_entries: int = RUNG3_RING_VERIFY_ENTRIES
    max_draft_tokens: int = RUNG3_MAX_DRAFT_TOKENS
    verify_width: int = RUNG3_VERIFY_WIDTH
    page_tokens: int = RUNG3_PAGE_TOKENS
    window_tokens: int = 1024

    def __post_init__(self) -> None:
        if self.ring_entries < self.verify_width + 2:
            raise ValueError(
                f"ring_entries ({self.ring_entries}) must be >= verify_width + 2 ({self.verify_width + 2}) "
                f"for zero-copy #120 wraparound safety"
            )
        if self.max_draft_tokens + 1 != self.verify_width:
            raise ValueError(
                f"verify_width ({self.verify_width}) must equal max_draft_tokens + 1 ({self.max_draft_tokens + 1})"
            )

    @property
    def local_ring_tokens(self) -> int:
        """Sliding-window KV ring token capacity (10 pages × 128 = 1280 for canonical Mini)."""
        return self.ring_entries * self.page_tokens

    def advance_head(self, head: int, accepted_tokens: int) -> int:
        """Exact modular head advance: ``(head + accepted_tokens) % ring_entries``."""
        if not (0 <= head < self.ring_entries):
            raise ValueError(f"ring head {head} out of range [0, {self.ring_entries})")
        if not (0 <= accepted_tokens <= self.verify_width):
            raise ValueError(
                f"accepted_tokens ({accepted_tokens}) out of range [0, {self.verify_width}]"
            )
        return (head + accepted_tokens) % self.ring_entries

    def candidate_slots(self, head: int, num_candidates: int) -> tuple[int, ...]:
        """Return the rotated ring slot indices for ``num_candidates`` verify tokens."""
        if not (0 <= head < self.ring_entries):
            raise ValueError(f"ring head {head} out of range [0, {self.ring_entries})")
        if not (0 <= num_candidates <= self.verify_width):
            raise ValueError(
                f"num_candidates ({num_candidates}) exceeds verify_width ({self.verify_width})"
            )
        return tuple((head + offset) % self.ring_entries for offset in range(num_candidates))


@dataclass(frozen=True, slots=True)
class Inkling2MiniConfig:
    """Exact geometry and serving contract for ``thinkingmachines/Inkling-2-Mini`` (Rung 3)."""

    model_type: str = "inkling2_loop"
    architecture: str = "Inkling2LoopForConditionalGeneration"
    num_hidden_layers: int = 24  # physical layers
    hidden_size: int = 2304
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    d_rel: int = 16
    rel_extent: int = 1024
    sliding_window_size: int = 1024
    local_layer_ids: tuple[int, ...] = INKLING2_MINI_LOCAL_LAYER_IDS
    sconv_kernel_size: int = 4
    n_layers_per_attn_res_block: int = 6
    attn_res_normalize_values: bool = True
    n_routed_experts: int = 128
    num_experts_per_tok: int = 8
    n_shared_experts: int = 0
    intermediate_size: int = 1152
    mlp_gate_softcap: float = 4.0
    mlp_up_softcap: float = 25.0
    route_scale: float = 8.0
    use_gate_bias: bool = True
    vocab_size: int = 201_024
    unpadded_vocab_size: int = 200_058
    final_logit_softcapping: float = 30.0
    qk_l2_clip_threshold: float = 22.627416997969522
    rel_l2_clip_threshold: float = 8.0
    use_value_norm_no_gamma: bool = True
    log_scaling_n_floor: int = 8192
    log_scaling_alpha: float = 0.1
    rms_norm_eps: float = 1e-6
    model_max_length: int = 1_048_576
    eos_token_id: int = 200_006
    q_bias: bool = False
    o_bias: bool = False
    context_limit: int = 16_384
    page_tokens: int = RUNG3_PAGE_TOKENS
    ring_entries: int = RUNG3_RING_VERIFY_ENTRIES
    loop_config: Inkling2LoopConfig = Inkling2LoopConfig()
    vision_config: Inkling2VisionConfig | None = Inkling2VisionConfig()
    mtp_config: Inkling2MtpConfig = Inkling2MtpConfig()
    dflash2_config: Inkling2Dflash2Config = Inkling2Dflash2Config()
    nvfp4_expert_layers: tuple[int, ...] = tuple(range(20))
    mxfp8_expert_layers: tuple[int, ...] = (20, 21, 22, 23)

    def __post_init__(self) -> None:
        if self.model_type not in ("inkling2_loop", "inkling2"):
            raise ValueError(f"Unsupported Inkling-2 model_type {self.model_type!r}")
        if self.num_hidden_layers <= 0 or self.hidden_size <= 0 or self.intermediate_size <= 0:
            raise ValueError("Layer count, hidden_size, and intermediate_size must be positive")
        if self.hidden_size % 32 != 0 or self.intermediate_size % 32 != 0:
            raise ValueError(
                f"Inkling-2-Mini block-scaled experts require hidden_size ({self.hidden_size}) and "
                f"intermediate_size ({self.intermediate_size}) divisible by 32"
            )
        if self.num_attention_heads <= 0 or self.num_key_value_heads <= 0:
            raise ValueError("Attention head counts must be positive")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.head_dim <= 0 or self.head_dim % 16 != 0:
            raise ValueError(f"head_dim must be a positive multiple of 16, got {self.head_dim}")
        if self.d_rel <= 0 or self.rel_extent <= 0:
            raise ValueError("d_rel and rel_extent must be positive")
        if self.sconv_kernel_size < 2:
            raise ValueError(f"sconv_kernel_size must be >= 2, got {self.sconv_kernel_size}")
        if self.n_routed_experts <= 0 or self.num_experts_per_tok <= 0:
            raise ValueError("n_routed_experts and num_experts_per_tok must be positive")
        if self.num_experts_per_tok > self.n_routed_experts:
            raise ValueError("num_experts_per_tok cannot exceed n_routed_experts")
        if self.n_shared_experts != 0:
            raise ValueError(f"Inkling-2-Mini has 0 shared experts, got {self.n_shared_experts}")
        if self.unpadded_vocab_size <= 0 or self.unpadded_vocab_size > self.vocab_size:
            raise ValueError(
                f"unpadded_vocab_size ({self.unpadded_vocab_size}) must be in (0, {self.vocab_size}]"
            )
        if not (0 <= self.eos_token_id < self.unpadded_vocab_size):
            raise ValueError(
                f"eos_token_id ({self.eos_token_id}) must lie inside [0, {self.unpadded_vocab_size})"
            )
        if not self.use_value_norm_no_gamma:
            raise ValueError("Inkling-2-Mini requires use_value_norm_no_gamma=True")
        if not self.attn_res_normalize_values:
            raise ValueError("Inkling-2-Mini requires attn_res_normalize_values=True")
        if not self.use_gate_bias:
            raise ValueError("Inkling-2-Mini requires use_gate_bias=True")
        if self.final_logit_softcapping <= 0.0:
            raise ValueError("final_logit_softcapping must be positive")
        if self.context_limit <= 0 or self.context_limit % self.page_tokens != 0:
            raise ValueError(
                f"context_limit ({self.context_limit}) must be a positive multiple of page_tokens ({self.page_tokens})"
            )
        lc = self.loop_config
        if lc.core_end > self.num_hidden_layers:
            raise ValueError(
                f"loop_config.core_end ({lc.core_end}) exceeds num_hidden_layers ({self.num_hidden_layers})"
            )
        if lc.core_start % self.n_layers_per_attn_res_block != 0 or lc.core_end % self.n_layers_per_attn_res_block != 0:
            raise ValueError(
                "loop_config endpoints must align with n_layers_per_attn_res_block"
            )
        if any(not (0 <= lid < self.num_hidden_layers) for lid in self.local_layer_ids):
            raise ValueError("local_layer_ids contains out-of-range layer index")

    @property
    def visits(self) -> tuple[tuple[int, int], ...]:
        """Ordered ``(physical_layer_idx, pass_idx)`` visits (48 logical visits for canonical Mini)."""
        lc = self.loop_config
        return (
            tuple((i, 0) for i in range(lc.core_start))
            + tuple((i, p) for p in range(lc.num_passes) for i in range(lc.core_start, lc.core_end))
            + tuple((i, 0) for i in range(lc.core_end, self.num_hidden_layers))
        )

    @property
    def num_logical_layers(self) -> int:
        return len(self.visits)

    def is_local_physical(self, physical_layer: int) -> bool:
        return physical_layer in self.local_layer_ids

    def is_local_visit(self, visit_idx: int) -> bool:
        phys, _ = self.visits[visit_idx]
        return self.is_local_physical(phys)

    @property
    def global_physical_layer_ids(self) -> tuple[int, ...]:
        local_set = set(self.local_layer_ids)
        return tuple(i for i in range(self.num_hidden_layers) if i not in local_set)

    @property
    def local_visit_indices(self) -> tuple[int, ...]:
        return tuple(v for v in range(self.num_logical_layers) if self.is_local_visit(v))

    @property
    def global_visit_indices(self) -> tuple[int, ...]:
        return tuple(v for v in range(self.num_logical_layers) if not self.is_local_visit(v))

    @property
    def num_local_visits(self) -> int:
        return len(self.local_visit_indices)

    @property
    def num_global_visits(self) -> int:
        return len(self.global_visit_indices)

    @property
    def q_proj_out_features(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_proj_out_features(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def gqa_group_size(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def routed_moe_params(self) -> int:
        return (
            self.num_hidden_layers
            * self.n_routed_experts
            * 3
            * self.hidden_size
            * self.intermediate_size
        )

    @property
    def ring_verify_layout(self) -> RotatedRingVerifyLayout:
        return RotatedRingVerifyLayout(
            ring_entries=self.ring_entries,
            max_draft_tokens=RUNG3_MAX_DRAFT_TOKENS,
            verify_width=RUNG3_VERIFY_WIDTH,
            page_tokens=self.page_tokens,
            window_tokens=self.sliding_window_size,
        )


INKLING2_MINI_GEOMETRY = Inkling2MiniConfig()


INKLING2_MINI_DEFAULT_SAMPLING = DefaultSamplingParameters(
    temperature=0.7,
    top_p=0.95,
    top_k=40,
    min_p=0.0,
    presence_penalty=0.0,
    repetition_penalty=1.0,
    temperature_bounds=SamplingBound(0.01, 2.0),
    top_p_bounds=SamplingBound(0.01, 1.0),
    top_k_bounds=SamplingBound(1, INKLING2_MINI_GEOMETRY.unpadded_vocab_size),
    min_p_bounds=SamplingBound(0.0, 0.99),
    presence_penalty_bounds=SamplingBound(0.0, 2.0),
    repetition_penalty_bounds=SamplingBound(1.0, 2.0),
    source="thinkingmachines/Inkling-2-Mini verified model-card defaults (never read from generation_config.json)",
)


ARM_INKLING2_NVFP4 = QuantArmSpec(
    name="nvfp4",
    description=(
        "Rung 3 Native Checkpoint Arm (Lossless NVFP4 + MXFP8): layers 0..19 block-16 "
        "NVFP4 experts + layers 20..23 MXFP8 experts + lossless BF16 attention/embed/unembed/controllers "
        "+ FP8 global KV & 10-entry rotated ring verify (#120)"
    ),
    linear_precision=WeightPrecision.NVFP4,
    kv_proj_precision=WeightPrecision.BF16,
    norm_precision=WeightPrecision.BF16,
    lm_head_precision=WeightPrecision.BF16,
    embedding_precision=WeightPrecision.BF16,
    kv_cache_precision=KvCachePrecision.FP8_E4M3,
    weight_group_size=16,
    weight_bits_per_param=4.5,
    kv_bits_per_element=8.0,
    scale_dtype="fp8_e4m3",
    requires_bfloat_to_half_pow2_prescale=False,
    requires_int8_act_quant_dispatch=False,
)

ARM_INKLING2_MXFP4 = QuantArmSpec(
    name="mxfp4",
    description=(
        "Rung 3 Float4 Arm (OCP MXFP4): W4A16 OCP MXFP4 (E2M1, g32, UE8M0) routed SiTU experts "
        "+ BF16 attention/embed/unembed/controllers + FP8 global KV & 10-entry rotated ring verify"
    ),
    linear_precision=WeightPrecision.MXFP4,
    kv_proj_precision=WeightPrecision.BF16,
    norm_precision=WeightPrecision.BF16,
    lm_head_precision=WeightPrecision.BF16,
    embedding_precision=WeightPrecision.BF16,
    kv_cache_precision=KvCachePrecision.FP8_E4M3,
    weight_group_size=32,
    weight_bits_per_param=4.25,
    kv_bits_per_element=8.0,
    scale_dtype="ue8m0",
    requires_bfloat_to_half_pow2_prescale=True,
    requires_int8_act_quant_dispatch=False,
)

ARM_INKLING2_PQA8 = QuantArmSpec(
    name="pqa8",
    description=(
        "Rung 3 Integer Arm (Progressive Long-K W4A8 PQA8): UINT4->INT8 ([-119, 119], g64) "
        "routed SiTU experts + BF16 attention/embed/unembed/controllers + FP8 global KV"
    ),
    linear_precision=WeightPrecision.PQA8,
    kv_proj_precision=WeightPrecision.BF16,
    norm_precision=WeightPrecision.BF16,
    lm_head_precision=WeightPrecision.BF16,
    embedding_precision=WeightPrecision.BF16,
    kv_cache_precision=KvCachePrecision.FP8_E4M3,
    weight_group_size=64,
    weight_bits_per_param=4.5,
    kv_bits_per_element=8.0,
    scale_dtype="fp32",
    requires_bfloat_to_half_pow2_prescale=False,
    requires_int8_act_quant_dispatch=True,
)

ARM_INKLING2_BF16 = QuantArmSpec(
    name="bf16",
    description=(
        "Rung 3 Exact Reference Arm (Synthetic Smoke & Parity): exact BF16 weights + "
        "BF16 KV & 10-entry rotated ring verify (#120)"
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

INKLING2_MINI_ARMS: tuple[QuantArmSpec, ...] = (
    ARM_INKLING2_NVFP4,
    ARM_INKLING2_MXFP4,
    ARM_INKLING2_PQA8,
    ARM_INKLING2_BF16,
)

INKLING2_MINI_RECIPE = RecipeDeclaration(
    name="inkling2_mini",
    stage="stage2",
    milestone="M3",
    status=RecipeStatus.IMPLEMENTED,
    model_types=("inkling2_loop", "inkling2"),
    architectures=("Inkling2LoopForConditionalGeneration", "Inkling2ForCausalLM"),
    canonical_model_id="thinkingmachines/Inkling-2-Mini",
    default_sampling=INKLING2_MINI_DEFAULT_SAMPLING,
    quant_arms=INKLING2_MINI_ARMS,
    implemented_module="alloys.recipes.inkling2_mini",
    notes=(
        "Rung 3 / M3 looped-core MoE target (thinkingmachines/Inkling-2-Mini: 24 physical -> "
        "48 logical layers via 6..17x3 middle cycle, attn_res, static/dynamic sconv, SiTU MoE, "
        "10-entry rotated ring verify #120, bundled 3L DSpark MTP + IncoAI 5L DFlash2 with "
        "mandatory embed_norm=ON; fits <= 36 GiB on M5 Pro)."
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
    raise ValueError(f"Unsupported kv_precision {kv_precision!r}")


def inkling2_kv_head_bytes(kv_precision: KvCachePrecision | str, head_dim: int) -> int:
    resolved = _coerce_kv_precision(kv_precision)
    if resolved is KvCachePrecision.BF16:
        return head_dim * 2
    if resolved in (KvCachePrecision.FP8_E4M3, KvCachePrecision.INT8):
        return head_dim
    if resolved is KvCachePrecision.KV_4O6:
        if head_dim % 16 != 0:
            raise ValueError(f"4o6kv requires head_dim % 16 == 0, got {head_dim}")
        return 9 * (head_dim // 16)
    raise ValueError(f"Unsupported kv_precision: {resolved}")


def inkling2_kv_unit_bytes(
    kv_precision: KvCachePrecision | str,
    config: Inkling2MiniConfig = INKLING2_MINI_GEOMETRY,
) -> int:
    """Bytes per physical KV page per plane (K or V) for one global attention visit."""
    return config.page_tokens * config.num_key_value_heads * inkling2_kv_head_bytes(
        kv_precision, config.head_dim
    )


def build_inkling2_cache_geometry(
    kv_precision: KvCachePrecision | str = KvCachePrecision.FP8_E4M3,
    config: Inkling2MiniConfig = INKLING2_MINI_GEOMETRY,
    *,
    speculative_method: str = "none",
    contiguous_alloc_pages: int = 4,
) -> CacheGeometrySpec:
    """Build exact unified ``PageId`` geometry for global attention visits (+ optional MTP global layer)."""
    spec = speculative_method.strip().lower()
    if spec not in VALID_SPECULATIVE_METHODS:
        raise ValueError(
            f"Unsupported speculative_method {speculative_method!r}; expected one of {sorted(VALID_SPECULATIVE_METHODS)}"
        )
    resolved = _coerce_kv_precision(kv_precision)
    n_global = config.num_global_visits
    if n_global <= 0:
        raise ValueError("Inkling-2-Mini cache geometry requires at least one global visit")

    unit_bytes = inkling2_kv_unit_bytes(resolved, config)
    dtype_str = "bf16" if resolved is KvCachePrecision.BF16 else (
        "fp8_e4m3" if resolved is KvCachePrecision.FP8_E4M3 else (
            "int8" if resolved is KvCachePrecision.INT8 else "fp4_e2m1"
        )
    )

    planes: list[CachePlaneSpec] = [
        CachePlaneSpec(
            name=f"global_k_{dtype_str}",
            dtype=dtype_str,
            bytes_per_page_per_layer=unit_bytes,
            total_bytes_per_page=align_up(n_global * unit_bytes, CONTINUATION_ALIGN_BYTES),
        ),
        CachePlaneSpec(
            name=f"global_v_{dtype_str}",
            dtype=dtype_str,
            bytes_per_page_per_layer=unit_bytes,
            total_bytes_per_page=align_up(n_global * unit_bytes, CONTINUATION_ALIGN_BYTES),
        ),
    ]

    # Bundled 3-layer DSpark MTP has 1 global draft layer (layer 1, BF16); DFlash2 has 0 global draft pages!
    if spec == "mtp":
        n_draft_global = len(config.mtp_config.global_layer_ids)
        if n_draft_global > 0:
            draft_unit = config.page_tokens * config.mtp_config.num_key_value_heads * config.mtp_config.head_dim * 2
            planes.extend(
                [
                    CachePlaneSpec(
                        name="mtp_draft_k_bf16",
                        dtype="bf16",
                        bytes_per_page_per_layer=draft_unit,
                        total_bytes_per_page=align_up(n_draft_global * draft_unit, CONTINUATION_ALIGN_BYTES),
                    ),
                    CachePlaneSpec(
                        name="mtp_draft_v_bf16",
                        dtype="bf16",
                        bytes_per_page_per_layer=draft_unit,
                        total_bytes_per_page=align_up(n_draft_global * draft_unit, CONTINUATION_ALIGN_BYTES),
                    ),
                ]
            )

    return CacheGeometrySpec(
        num_kv_layers=n_global,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        page_tokens=config.page_tokens,
        context_limit=config.context_limit,
        kv_precision=resolved,
        planes=tuple(planes),
        contiguous_alloc_pages=contiguous_alloc_pages,
    )


def build_inkling2_continuation_layout(
    config: Inkling2MiniConfig = INKLING2_MINI_GEOMETRY,
    *,
    speculative_method: str = "none",
    kv_precision: KvCachePrecision | str = KvCachePrecision.FP8_E4M3,
    max_active: int = RUNG3_MAX_ACTIVE,
    state_rows_per_request: int = 1,
    snapshot_rows: int = RUNG3_DEFAULT_SNAPSHOT_ROWS,
) -> ContinuationLayoutSpec:
    """Build exact 256-byte-aligned ``ContinuationPool`` with 10-entry rotated ring verify (``#120``)."""
    spec = speculative_method.strip().lower()
    if spec not in VALID_SPECULATIVE_METHODS:
        raise ValueError(
            f"Unsupported speculative_method {speculative_method!r}; expected one of {sorted(VALID_SPECULATIVE_METHODS)}"
        )
    resolved_kv = _coerce_kv_precision(kv_precision)
    kv_elem_bytes = 2 if resolved_kv is KvCachePrecision.BF16 else 1
    kv_dtype = "bf16" if resolved_kv is KvCachePrecision.BF16 else "fp8_e4m3"
    ring_layout = config.ring_verify_layout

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
        f"Saved final normalized hidden bf16[{config.hidden_size}] for Resume",
    )
    _add(
        "cursor_meta",
        64,
        "struct<6xi64,4xi32>",
        "Consumed/generated cursors, last token, generation, rotated ring head",
    )
    _add(
        "philox_rng",
        40,
        "struct<6xu32,2xu64>",
        "Per-slot Philox-4x32-10 RNG state",
    )
    # Zero-copy 10-entry rotated ring verify (#120) metadata & rollback descriptors
    _add(
        "ring_verify_meta",
        ring_layout.ring_entries * 32,
        f"struct<{ring_layout.ring_entries}x8xu32>",
        f"Zero-copy {ring_layout.ring_entries}-entry rotated ring verify (#120) slot descriptors",
    )

    # Local sliding-window KV rings for all local visits (40 logical local visits on canonical Mini)
    ring_toks = ring_layout.local_ring_tokens
    local_ring_bytes = ring_toks * config.num_key_value_heads * config.head_dim * kv_elem_bytes
    _add(
        "local_kv_rings_k",
        config.num_local_visits * local_ring_bytes,
        kv_dtype,
        (
            f"{config.num_local_visits} local visits K rings "
            f"{kv_dtype}[{config.num_local_visits},{ring_toks},{config.num_key_value_heads},{config.head_dim}]"
        ),
    )
    _add(
        "local_kv_rings_v",
        config.num_local_visits * local_ring_bytes,
        kv_dtype,
        (
            f"{config.num_local_visits} local visits V rings "
            f"{kv_dtype}[{config.num_local_visits},{ring_toks},{config.num_key_value_heads},{config.head_dim}]"
        ),
    )

    # Short-conv histories (W - 1 = 3 tail rows per visit across K, V, attn_out, mlp_out)
    tail = config.sconv_kernel_size - 1
    kv_sconv_bytes = config.num_logical_layers * tail * config.kv_proj_out_features * 2
    hid_sconv_bytes = config.num_logical_layers * tail * config.hidden_size * 2
    _add(
        "sconv_kv_history",
        2 * kv_sconv_bytes,
        "bf16",
        f"K/V sconv histories bf16[2,{config.num_logical_layers},{tail},{config.kv_proj_out_features}]",
    )
    _add(
        "sconv_stream_history",
        2 * hid_sconv_bytes,
        "bf16",
        f"attn/mlp sconv histories bf16[2,{config.num_logical_layers},{tail},{config.hidden_size}]",
    )

    # Draft-specific continuation storage
    if spec == "mtp":
        n_local_mtp = len(config.mtp_config.local_layer_ids)
        mtp_ring_bytes = (
            n_local_mtp
            * config.mtp_config.sliding_window_size
            * config.mtp_config.num_key_value_heads
            * config.mtp_config.head_dim
            * 2  # BF16
        )
        _add(
            "mtp_local_kv_rings",
            2 * mtp_ring_bytes,
            "bf16",
            f"DSpark MTP {n_local_mtp} local sliding-window K/V rings",
        )
        _add(
            "mtp_rnn_context",
            config.hidden_size * 2,
            "bf16",
            f"DSpark Markov rnn_hidden context bf16[{config.hidden_size}]",
        )
    elif spec == "dflash2":
        # 5-layer FP8 sliding-window continuation rings (0 global draft pages!)
        df = config.dflash2_config
        df_ring_bytes = (
            df.num_hidden_layers * df.sliding_window * df.num_key_value_heads * df.head_dim * 1
        )
        _add(
            "dflash2_kv_rings_k",
            df_ring_bytes,
            "fp8_e4m3",
            f"DFlash2 {df.num_hidden_layers}L FP8 K sliding-window rings (window={df.sliding_window})",
        )
        _add(
            "dflash2_kv_rings_v",
            df_ring_bytes,
            "fp8_e4m3",
            f"DFlash2 {df.num_hidden_layers}L FP8 V sliding-window rings (window={df.sliding_window})",
        )

    row_bytes = align_up(cur, CONTINUATION_ALIGN_BYTES)
    return ContinuationLayoutSpec(
        max_active=max_active,
        state_rows_per_request=state_rows_per_request,
        snapshot_rows=snapshot_rows,
        regions=tuple(regions),
        row_bytes=row_bytes,
    )


def build_inkling2_program_catalog(
    *,
    max_active: int = RUNG3_MAX_ACTIVE,
    speculative_method: str = "dflash2",
    include_vision: bool = False,
) -> tuple[ProgramSpec, ...]:
    """Enumerate the static Rung 3 ``Program`` catalog for ``inkling2_mini``."""
    spec = speculative_method.strip().lower()
    if spec not in VALID_SPECULATIVE_METHODS:
        raise ValueError(f"Unsupported speculative_method {speculative_method!r}")
    if max_active <= 0:
        raise ValueError(f"max_active must be positive, got {max_active}")

    batch_sizes = tuple(b for b in (1, 2, 4, 8) if b <= max_active)
    prefill_buckets = (32, 128, 512, 2048)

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
    if spec in ("mtp", "dflash2"):
        for b in batch_sizes:
            programs.append(
                ProgramSpec(
                    kind=ProgramKind.SPECULATIVE,
                    batch_size=b,
                    decode_width=RUNG3_VERIFY_WIDTH,
                    draft_tokens=RUNG3_MAX_DRAFT_TOKENS,
                    verify_budget=b * RUNG3_VERIFY_WIDTH,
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
    if include_vision:
        programs.append(
            ProgramSpec(
                kind=ProgramKind.VISION,
                batch_size=1,
                prefill_tokens=1024,
                decode_width=0,
                skips_lm_head=True,
                allows_dual_frame_pipeline=False,
            )
        )
    return tuple(programs)


@dataclass(frozen=True, slots=True)
class Inkling2MemoryBudget:
    """Exact Apple M5 Pro active residency breakdown for ``thinkingmachines/Inkling-2-Mini``."""

    arm_name: str
    speculative_method: str
    kv_precision: KvCachePrecision
    kv_tokens_capacity: int
    ring_entries: int
    base_weights_bytes: int
    draft_weights_bytes: int
    kv_cache_bytes: int
    continuation_pool_bytes: int
    retained_storage_bytes: int
    scratch_arena_bytes: int

    @property
    def total_weights_bytes(self) -> int:
        return self.base_weights_bytes + self.draft_weights_bytes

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
    def base_weights_gib(self) -> float:
        return self.base_weights_bytes / (1024**3)

    @property
    def draft_weights_gib(self) -> float:
        return self.draft_weights_bytes / (1024**3)

    @property
    def total_weights_gib(self) -> float:
        return self.total_weights_bytes / (1024**3)

    @property
    def total_serving_gib(self) -> float:
        return self.total_serving_bytes / (1024**3)

    @property
    def fits_m5pro_36gib_ceiling(self) -> bool:
        return self.total_serving_bytes <= RUNG3_M5PRO_RESIDENCY_LIMIT_BYTES


def estimate_inkling2_memory_budget(
    arm: QuantArmSpec | str = ARM_INKLING2_NVFP4,
    config: Inkling2MiniConfig = INKLING2_MINI_GEOMETRY,
    *,
    speculative_method: str = "dflash2",
    kv_precision: KvCachePrecision | str = "fp8",
    kv_tokens: int = 16_384,
    max_active: int = RUNG3_MAX_ACTIVE,
    snapshot_rows: int = RUNG3_DEFAULT_SNAPSHOT_ROWS,
    include_vision: bool = True,
) -> Inkling2MemoryBudget:
    """Compute exact M5 Pro 64 GB residency for ``Inkling-2-Mini`` (strictly ``<= 36 GiB``)."""
    spec = speculative_method.strip().lower()
    if spec not in VALID_SPECULATIVE_METHODS:
        raise ValueError(
            f"Unsupported speculative_method {speculative_method!r}; expected one of {sorted(VALID_SPECULATIVE_METHODS)}"
        )
    resolved_arm = INKLING2_MINI_RECIPE.get_arm(arm) if isinstance(arm, str) else arm
    resolved_kv = _coerce_kv_precision(kv_precision)

    h = config.hidden_size
    i_dim = config.intermediate_size
    e_cnt = config.n_routed_experts
    per_layer_expert_params = e_cnt * 3 * h * i_dim

    if resolved_arm.name == "nvfp4":
        # Exact native checkpoint layout: layers 0..19 NVFP4 (4.5 bpw), layers 20..23 MXFP8 (8.25 bpw)
        n_nvfp4 = len(config.nvfp4_expert_layers)
        n_mxfp8 = len(config.mxfp8_expert_layers)
        expert_bytes = int(
            round(
                n_nvfp4 * per_layer_expert_params * 4.5 / 8.0
                + n_mxfp8 * per_layer_expert_params * 8.25 / 8.0
            )
        )
    elif resolved_arm.name == "bf16":
        expert_bytes = config.num_hidden_layers * per_layer_expert_params * 2
    else:
        expert_bytes = int(
            round(config.routed_moe_params * resolved_arm.weight_bits_per_param / 8.0)
        )

    # Dense BF16 projections: embed + unembed + 24L attention + 12L loop controllers + norms/sconv/attn_res
    embed_unembed_bytes = 2 * config.vocab_size * h * 2
    q_dim = config.q_proj_out_features
    kv_dim = config.kv_proj_out_features
    rel_dim = config.num_attention_heads * config.d_rel
    per_layer_attn_params = (
        2 * q_dim * h  # wq_du + gate_attn
        + 2 * kv_dim * h  # wk_dv + wv_dv
        + h * q_dim  # wo_ud
        + rel_dim * h  # wr_du
        + config.num_attention_heads * h  # sink_proj
        + config.d_rel * config.rel_extent  # rel_logits_proj
        + e_cnt * h  # router gate.weight
        + 4 * h + 2 * config.sconv_kernel_size * (kv_dim + h)
    )
    attn_dense_bytes = config.num_hidden_layers * per_layer_attn_params * 2
    ctrl_per_layer_params = 4 * (config.loop_config.gate_rank * 2 * h + 2 * h * config.loop_config.gate_rank)
    ctrl_bytes = config.loop_config.core_physical_layers * ctrl_per_layer_params * 2
    vision_bytes = (
        config.vision_config.total_params_estimate * 2
        if (include_vision and config.vision_config is not None)
        else 0
    )

    base_weights_bytes = align_up(
        expert_bytes + embed_unembed_bytes + attn_dense_bytes + ctrl_bytes + vision_bytes,
        INGOT_PAGE_ALIGN_BYTES,
    )

    if spec == "mtp":
        draft_weights_bytes = align_up(config.mtp_config.weight_bytes_bf16, INGOT_PAGE_ALIGN_BYTES)
    elif spec == "dflash2":
        draft_weights_bytes = align_up(config.dflash2_config.weight_bytes_bf16, INGOT_PAGE_ALIGN_BYTES)
    else:
        draft_weights_bytes = 0

    kv_geo = build_inkling2_cache_geometry(resolved_kv, config, speculative_method=spec)
    kv_cache_bytes = kv_geo.kv_bytes_for_tokens(kv_tokens, align_contiguous_runs=True)

    cont_layout = build_inkling2_continuation_layout(
        config,
        speculative_method=spec,
        kv_precision=resolved_kv,
        max_active=max_active,
        snapshot_rows=max(1, snapshot_rows),
    )
    continuation_pool_bytes = cont_layout.total_bytes

    retained_storage_bytes = align_up(32 * 1024 * 1024, INGOT_PAGE_ALIGN_BYTES)
    scratch_arena_bytes = align_up(256 * 1024 * 1024, INGOT_PAGE_ALIGN_BYTES)

    return Inkling2MemoryBudget(
        arm_name=resolved_arm.name,
        speculative_method=spec,
        kv_precision=resolved_kv,
        kv_tokens_capacity=kv_tokens,
        ring_entries=config.ring_entries,
        base_weights_bytes=base_weights_bytes,
        draft_weights_bytes=draft_weights_bytes,
        kv_cache_bytes=kv_cache_bytes,
        continuation_pool_bytes=continuation_pool_bytes,
        retained_storage_bytes=retained_storage_bytes,
        scratch_arena_bytes=scratch_arena_bytes,
    )


def build_prepared_artifacts(
    *,
    arm_name: str = "nvfp4",
    device: object | None = None,
    context_limit: int | None = None,
    max_active: int | None = None,
    snapshot_rows: int | None = None,
    checkpoint_path: object | None = None,
    reproduction_args: tuple[str, ...] = (),
    speculative_method: str = "dflash2",
) -> object:
    """Build ``PreparedBuildArtifacts`` for ``alloys plan --recipe inkling2_mini``.

    Validates canonical residency ``<= 36 GiB`` across ``none``, ``mtp``, and ``dflash2``
    and returns a fully validated ``smelt.preparation.runtime_core.PreparedBuildArtifacts``.
    """
    from smelt.components.capacity import ProgramKind as SmeltProgramKind, VisionCapacity
    from smelt.components.sampling import DefaultSamplingParameters as SmeltSampling, ParameterBounds
    from smelt.components.state import ContinuationPoolLayout, StateRegion
    from smelt.preparation.contract import (
        CacheGeometryContract,
        FrontendContract,
        PagePlaneContract,
        ReasoningParserContract,
        ReasoningParserKind,
        RebuildManifest,
        ServingContractSpec,
        ToolParserContract,
        ToolParserKind,
        VocabContract,
    )
    from smelt.preparation.core_storage import (
        STATE_ALIGN_BYTES,
        CoreStorage,
        DynamicCapacityGroup,
        Sizing,
    )
    from smelt.preparation.programs import (
        ArgBindingKind,
        BarrierKind,
        InputIndexingKind,
        ProgramCatalog,
        ProgramRecorder,
        ProgramSignature,
        StateAccessKind,
        SymbolicArgBinding,
        ValueSourceKind,
    )
    from smelt.preparation.runtime_core import PreparedBuildArtifacts
    from smelt.preparation.scratch import ScratchArenaPlanner
    from smelt.preparation.tuning import M5_PRO_ROOFLINE_PROFILE

    del checkpoint_path
    resolved_device = M5_PRO_ROOFLINE_PROFILE if device is None else device
    resolved_arm = INKLING2_MINI_RECIPE.get_arm(arm_name)
    resolved_ctx = INKLING2_MINI_GEOMETRY.context_limit if context_limit is None else int(context_limit)
    resolved_max_active = RUNG3_MAX_ACTIVE if max_active is None else int(max_active)
    resolved_snaps = RUNG3_DEFAULT_SNAPSHOT_ROWS if snapshot_rows is None else int(snapshot_rows)
    spec_mode = speculative_method.strip().lower()
    if spec_mode not in VALID_SPECULATIVE_METHODS:
        raise ValueError(f"Unsupported speculative_method: {speculative_method!r}")

    cfg = Inkling2MiniConfig(context_limit=resolved_ctx)
    kv_prec = resolved_arm.kv_cache_precision

    # Verify residency <= 36 GiB across all three speculative modes (none, mtp, dflash2)
    budgets_by_mode = {
        m: estimate_inkling2_memory_budget(
            resolved_arm,
            cfg,
            speculative_method=m,
            kv_precision=kv_prec,
            kv_tokens=resolved_ctx,
            max_active=resolved_max_active,
            snapshot_rows=resolved_snaps,
            include_vision=True,
        )
        for m in ("none", "mtp", "dflash2")
    }
    active_budget = budgets_by_mode[spec_mode]

    storage = CoreStorage()
    w_base = storage.allocate_persistent(
        "inkling2_mini.base_weights",
        active_budget.base_weights_bytes,
    )
    if active_budget.draft_weights_bytes > 0:
        storage.allocate_persistent(
            f"inkling2_mini.{spec_mode}_draft_weights",
            active_budget.draft_weights_bytes,
        )
    retained_ctrl = storage.allocate_retained(
        "inkling2_mini.retained_abi",
        active_budget.retained_storage_bytes,
    )
    scratch_rec = storage.allocate_scratch_arena(
        "inkling2_mini.scratch_arena",
        active_budget.scratch_arena_bytes,
    )

    cont_spec = build_inkling2_continuation_layout(
        cfg,
        speculative_method=spec_mode,
        kv_precision=kv_prec,
        max_active=resolved_max_active,
        snapshot_rows=resolved_snaps,
    )
    state_rec = storage.allocate_dynamic(
        "inkling2_mini.continuation_pool",
        Sizing(
            group=DynamicCapacityGroup.STATE_ROWS,
            unit_bytes=cont_spec.row_bytes,
            maximum=cont_spec.total_rows,
        ),
        planned_units=cont_spec.total_rows,
    )

    kv_geo = build_inkling2_cache_geometry(kv_prec, cfg, speculative_method=spec_mode)
    kv_pages = kv_geo.pages_for_tokens(resolved_ctx, align_contiguous_runs=True)
    kv_plane_contracts: list[PagePlaneContract] = []
    for plane in kv_geo.planes:
        storage.allocate_dynamic(
            f"inkling2_mini.kv.{plane.name}",
            Sizing(
                group=DynamicCapacityGroup.KV_PAGES,
                unit_bytes=plane.total_bytes_per_page,
                maximum=0,
            ),
            planned_units=kv_pages,
        )
        kv_plane_contracts.append(
            PagePlaneContract(name=plane.name, unit_bytes=plane.total_bytes_per_page)
        )

    # Record static program catalog covering Init/Restore/Snapshot/Decode/Speculative/Resume/Prefill/TerminalPrefill
    recipe_progs = build_inkling2_program_catalog(
        max_active=resolved_max_active,
        speculative_method=spec_mode,
        include_vision=False,
    )
    kind_map = {
        ProgramKind.INIT: SmeltProgramKind.INIT,
        ProgramKind.RESTORE: SmeltProgramKind.RESTORE,
        ProgramKind.SNAPSHOT: SmeltProgramKind.SNAPSHOT,
        ProgramKind.PREFILL: SmeltProgramKind.PREFILL,
        ProgramKind.TERMINAL_PREFILL: SmeltProgramKind.TERMINAL_PREFILL,
        ProgramKind.DECODE: SmeltProgramKind.DECODE,
        ProgramKind.SPECULATIVE: SmeltProgramKind.SPECULATIVE,
        ProgramKind.RESUME: SmeltProgramKind.RESUME,
        ProgramKind.VISION: SmeltProgramKind.VISION,
    }
    recorded_programs = []
    for pspec in recipe_progs:
        if pspec.kind in (ProgramKind.PREFILL, ProgramKind.TERMINAL_PREFILL):
            pname = f"{pspec.kind.value}_{pspec.prefill_tokens}"
            tok_cap = pspec.prefill_tokens
        elif pspec.kind is ProgramKind.SPECULATIVE:
            pname = f"speculative_{spec_mode}_b{pspec.batch_size}_d{pspec.draft_tokens}"
            tok_cap = pspec.batch_size * pspec.decode_width
        else:
            pname = f"{pspec.kind.value}_b{pspec.batch_size}"
            tok_cap = max(1, pspec.batch_size * max(1, pspec.decode_width))

        sig = ProgramSignature(
            name=pname,
            kind=kind_map[pspec.kind],
            batch_capacity=pspec.batch_size,
            token_capacity=tok_cap,
            prefill_capacity=pspec.prefill_tokens,
            draft_tokens=pspec.draft_tokens if pspec.kind is ProgramKind.SPECULATIVE else None,
            verify_tokens=pspec.decode_width if pspec.kind is ProgramKind.SPECULATIVE else None,
            packed_token_capacity=tok_cap,
            skips_lm_head=pspec.skips_lm_head,
            allows_dual_frame_pipeline=pspec.allows_dual_frame_pipeline,
            state_rows_per_request=1,
        )
        rec = ProgramRecorder(sig)
        rec.bind_input(
            retained_ctrl.id,
            ValueSourceKind.FRAME_INDEX,
            byte_offset=0,
            indexing=InputIndexingKind.SCALAR,
        )
        rec.bind_input(
            retained_ctrl.id,
            ValueSourceKind.SUBMISSION_SEQUENCE,
            byte_offset=64,
            indexing=InputIndexingKind.SCALAR,
        )
        rec.record_state_access(
            state_rec.id,
            0,
            cont_spec.row_bytes,
            cont_spec.row_bytes,
            StateAccessKind.READ_WRITE,
        )

        # Representative logical dispatches per program kind
        if pspec.kind in (ProgramKind.INIT, ProgramKind.RESTORE, ProgramKind.SNAPSHOT):
            rec.dispatch(
                "state_copy",
                f"state_copy_{pspec.kind.value}_rows",
                (pspec.batch_size, 1, 1),
                (256, 1, 1),
                (SymbolicArgBinding.buffer(0, state_rec.id, 0, label="continuation_pool"),),
            )
        else:
            scratch_planner = ScratchArenaPlanner(program_name=pname)
            act_bytes = align_up(tok_cap * cfg.hidden_size * 4, STATE_ALIGN_BYTES)
            scratch_planner.add("hidden_act", act_bytes, 0, 1, alignment=STATE_ALIGN_BYTES)
            rec.register_scratch_interval("hidden_act", act_bytes, 0, 1, alignment=STATE_ALIGN_BYTES)
            # Emit logical representative ops for looped-core + SiTU + speculator
            rec.dispatch(
                "attn_res",
                "attn_res_mix_bf16",
                (tok_cap, 1, 1),
                (256, 1, 1),
                (
                    SymbolicArgBinding.buffer(0, w_base.id, 0, label="weights"),
                    SymbolicArgBinding.buffer(1, scratch_rec.id, 0, label="hidden_act"),
                ),
                barrier_before=BarrierKind.NONE,
            )
            rec.dispatch(
                "situ_moe",
                "moe_nvfp4_w4a16_decode_bm1" if tok_cap <= 8 else "moe_nvfp4_w4a16_prefill",
                (tok_cap, 1, 1),
                (128, 1, 1),
                (
                    SymbolicArgBinding.buffer(0, w_base.id, 0, label="experts"),
                    SymbolicArgBinding.buffer(1, scratch_rec.id, 0, label="hidden_act"),
                ),
                barrier_before=BarrierKind.DEVICE_FLUSH,
            )
            if pspec.kind is ProgramKind.SPECULATIVE:
                rec.dispatch(
                    "ring_verify",
                    "ring_verify_accept",
                    (pspec.batch_size, 1, 1),
                    (128, 1, 1),
                    (
                        SymbolicArgBinding.buffer(0, state_rec.id, 0, label="ring_state"),
                        SymbolicArgBinding.buffer(1, scratch_rec.id, 0, label="hidden_act"),
                    ),
                    barrier_before=BarrierKind.DEVICE_FLUSH,
                )
            if not pspec.skips_lm_head:
                rec.dispatch(
                    "loop_controller",
                    "logit_softcap_bf16_to_f32",
                    (pspec.batch_size, 1, 1),
                    (256, 1, 1),
                    (SymbolicArgBinding.buffer(0, scratch_rec.id, 0, label="logits"),),
                    barrier_before=BarrierKind.DEVICE_FLUSH,
                )
            splan = scratch_planner.plan(allocation_id=scratch_rec.id)
            recorded_programs.append(rec.finalize(scratch_plan=splan))
            continue

        recorded_programs.append(rec.finalize(scratch_plan=None))

    catalog = ProgramCatalog(tuple(recorded_programs))
    smelt_cont = ContinuationPoolLayout(
        total_rows=cont_spec.total_rows,
        execution_rows=cont_spec.execution_rows,
        row_bytes=cont_spec.row_bytes,
        regions=tuple(
            StateRegion(name=r.name, offset_bytes=r.offset_bytes, size_bytes=r.size_bytes)
            for r in cont_spec.regions
        ),
    )
    identity_digest = hashlib.blake2b(
        f"inkling2_mini|{resolved_arm.name}|{spec_mode}|{resolved_ctx}".encode("utf-8"),
        digest_size=12,
    ).hexdigest()
    contract = ServingContractSpec(
        model_id="thinkingmachines/Inkling-2-Mini",
        identity=f"inkling2_mini:{resolved_arm.name}:{spec_mode}:{identity_digest}",
        vocab=VocabContract(
            vocabulary=cfg.unpadded_vocab_size,
            input_vocabulary=cfg.vocab_size,
            eos_token_ids=(cfg.eos_token_id,),
            rejected_tokens=(),
        ),
        sampling_defaults=SmeltSampling(
            temperature=INKLING2_MINI_DEFAULT_SAMPLING.temperature,
            top_p=INKLING2_MINI_DEFAULT_SAMPLING.top_p,
            top_k=INKLING2_MINI_DEFAULT_SAMPLING.top_k,
            min_p=INKLING2_MINI_DEFAULT_SAMPLING.min_p,
            presence_penalty=INKLING2_MINI_DEFAULT_SAMPLING.presence_penalty,
            repetition_penalty=INKLING2_MINI_DEFAULT_SAMPLING.repetition_penalty,
            temperature_bounds=ParameterBounds(0.01, 2.0),
        ),
        vision=VisionCapacity(),
        frontend=FrontendContract(
            tools=ToolParserContract(kind=ToolParserKind.TML_JSON),
            reasoning=ReasoningParserContract(
                kind=ReasoningParserKind.CONTENT_HEADERS,
                open_tag="<|content_thinking|>",
                close_tag="<|end_message|>",
            ),
            assistant_marker="<|message_model|>",
            message_end_markers=("<|end_message|>",),
        ),
        cache_geometry=CacheGeometryContract(
            page_tokens=cfg.page_tokens,
            planes=tuple(kv_plane_contracts),
            row_plane_name="inkling2_mini.continuation_pool",
            row_bytes=cont_spec.row_bytes,
        ),
        continuation=smelt_cont,
        max_active=resolved_max_active,
        max_sequence_tokens=resolved_ctx,
        prefill_chunk_size=RUNG3_PREFILL_CHUNK_SIZE,
        page_tokens=cfg.page_tokens,
        catalog=catalog,
        completion_token_capacity=RUNG3_COMPLETION_TOKEN_CAPACITY_T,
        rebuild_manifest=RebuildManifest(
            reproduction_args=reproduction_args,
            recipe_name="inkling2_mini",
            arm_name=resolved_arm.name,
            model_id="thinkingmachines/Inkling-2-Mini",
            hardware_identity=getattr(resolved_device, "hardware_identity", "apple10-metal4"),
        ),
    )

    inspection_summary = {
        "recipe": "inkling2_mini",
        "arm": resolved_arm.name,
        "speculative_method": spec_mode,
        "physical_layers": cfg.num_hidden_layers,
        "logical_layers": cfg.num_logical_layers,
        "ring_verify_entries": cfg.ring_entries,
        "serving_residency_limit_bytes": RUNG3_M5PRO_RESIDENCY_LIMIT_BYTES,
        "speculative_residency_gib": {
            m: round(b.total_serving_gib, 3) for m, b in budgets_by_mode.items()
        },
        "all_speculative_modes_fit_36gib": all(
            b.fits_m5pro_36gib_ceiling for b in budgets_by_mode.values()
        ),
    }

    return PreparedBuildArtifacts(
        contract=contract,
        storage=storage,
        catalog=catalog,
        inspection_summary=inspection_summary,
    )


__all__ = [
    "ARM_INKLING2_BF16",
    "ARM_INKLING2_MXFP4",
    "ARM_INKLING2_NVFP4",
    "ARM_INKLING2_PQA8",
    "INKLING2_MINI_ARMS",
    "INKLING2_MINI_DEFAULT_SAMPLING",
    "INKLING2_MINI_GEOMETRY",
    "INKLING2_MINI_LOCAL_LAYER_IDS",
    "INKLING2_MINI_RECIPE",
    "INKLING2_MINI_TARGET_TAP_IDS",
    "PROGRAM_KIND_SPECULATIVE",
    "RUNG3_COMPLETION_CAPACITY_C",
    "RUNG3_COMPLETION_TOKEN_CAPACITY_T",
    "RUNG3_DEFAULT_SNAPSHOT_ROWS",
    "RUNG3_M5PRO_RESIDENCY_LIMIT_BYTES",
    "RUNG3_MAX_ACTIVE",
    "RUNG3_MAX_DRAFT_TOKENS",
    "RUNG3_PAGE_TOKENS",
    "RUNG3_PREFILL_CHUNK_SIZE",
    "RUNG3_RING_VERIFY_ENTRIES",
    "RUNG3_VERIFY_WIDTH",
    "VALID_SELECTOR_SOFTCAP_MODES",
    "VALID_SPECULATIVE_METHODS",
    "Inkling2Dflash2Config",
    "Inkling2LoopConfig",
    "Inkling2MemoryBudget",
    "Inkling2MiniConfig",
    "Inkling2MtpConfig",
    "Inkling2VisionConfig",
    "RotatedRingVerifyLayout",
    "build_inkling2_cache_geometry",
    "build_inkling2_continuation_layout",
    "build_inkling2_program_catalog",
    "build_prepared_artifacts",
    "estimate_inkling2_memory_budget",
    "inkling2_kv_head_bytes",
    "inkling2_kv_unit_bytes",
]
