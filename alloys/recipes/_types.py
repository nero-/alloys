"""Core typed declarations for superalloy model recipes and runtime contracts.

All declarations here are immutable data structures mirroring superalloy's
PreparedContract ABI without introducing model-specific branches in forge or
plugin discovery in smelt.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from enum import StrEnum

INGOT_PAGE_ALIGN_BYTES: int = 16_384
CONTINUATION_ALIGN_BYTES: int = 256
METAL4_STRIDE_ALIGN_BYTES: int = 128
HASH_BLOCK_TOKENS: int = 64
VALID_PAGE_TOKENS: frozenset[int] = frozenset({16, 32, 64, 128, 256})


def align_up(value: int, alignment: int) -> int:
    """Round non-negative ``value`` up to a positive multiple of ``alignment``."""
    if value < 0:
        raise ValueError(f"value must be non-negative, got {value}")
    if alignment <= 0:
        raise ValueError(f"alignment must be positive, got {alignment}")
    return ((value + alignment - 1) // alignment) * alignment


class RecipeStatus(StrEnum):
    """Strict distinction between implemented recipes and planned metadata stubs."""

    IMPLEMENTED = "implemented"
    PLANNED = "planned"


class WeightPrecision(StrEnum):
    """Supported weight storage & execution precisions per PLAN.md §5."""

    BF16 = "bf16"
    FP16 = "fp16"
    MXFP4 = "mxfp4"
    MXFP8 = "mxfp8"
    INT4_QA8 = "int4_qa8"
    W8A8_INT8 = "w8a8_int8"
    PQA8 = "pqa8"
    NVFP4 = "nvfp4"
    NVFP4_CSF = "nvfp4_csf"


class KvCachePrecision(StrEnum):
    """Supported KV-cache precisions per PLAN.md §5."""

    BF16 = "bf16"
    FP8_E4M3 = "fp8_e4m3"
    INT8 = "int8"
    KV_4O6 = "4o6kv"


class ProgramKind(StrEnum):
    """All 11 serving Program kinds in superalloy's PreparedContract (PLAN.md §4.A)."""

    INIT = "init"
    RESTORE = "restore"
    SNAPSHOT = "snapshot"
    PREFILL = "prefill"
    TERMINAL_PREFILL = "terminal_prefill"
    SCORED_PREFILL = "scored_prefill"
    DECODE = "decode"
    SPECULATIVE = "speculative"
    MIXED = "mixed"
    RESUME = "resume"
    VISION = "vision"


@dataclass(frozen=True, slots=True)
class SamplingBound:
    """Inclusive numeric bound ``[min_value, max_value]`` for a sampling parameter."""

    min_value: float
    max_value: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.min_value) and math.isfinite(self.max_value)):
            raise ValueError(
                f"SamplingBound endpoints must be finite, got [{self.min_value}, {self.max_value}]"
            )
        if self.min_value > self.max_value:
            raise ValueError(
                f"SamplingBound min_value ({self.min_value}) > max_value ({self.max_value})"
            )

    def contains(self, value: float) -> bool:
        return self.min_value <= value <= self.max_value


@dataclass(frozen=True, slots=True)
class DefaultSamplingParameters:
    """Verified model-card sampling defaults (never read from generation_config.json).

    Per PLAN.md §4.C, captured GPU sampling runs in ``general`` stochastic mode and
    strictly requires ``temperature > 0.0`` (``temperature == 0`` is rejected with HTTP 400).
    """

    temperature: float
    top_p: float
    top_k: int
    min_p: float = 0.0
    presence_penalty: float = 0.0
    repetition_penalty: float = 1.0
    temperature_bounds: SamplingBound | None = None
    top_p_bounds: SamplingBound | None = None
    top_k_bounds: SamplingBound | None = None
    min_p_bounds: SamplingBound | None = None
    presence_penalty_bounds: SamplingBound | None = None
    repetition_penalty_bounds: SamplingBound | None = None
    source: str = ""

    def __post_init__(self) -> None:
        if not math.isfinite(self.temperature) or self.temperature <= 0.0:
            raise ValueError(
                f"DefaultSamplingParameters.temperature must be finite and > 0.0, got {self.temperature}"
            )
        if not math.isfinite(self.top_p) or not (0.0 < self.top_p <= 1.0):
            raise ValueError(
                f"DefaultSamplingParameters.top_p must be in (0.0, 1.0], got {self.top_p}"
            )
        if self.top_k < 1:
            raise ValueError(
                f"DefaultSamplingParameters.top_k must be >= 1, got {self.top_k}"
            )
        if not math.isfinite(self.min_p) or not (0.0 <= self.min_p < 1.0):
            raise ValueError(
                f"DefaultSamplingParameters.min_p must be in [0.0, 1.0), got {self.min_p}"
            )
        if not math.isfinite(self.presence_penalty):
            raise ValueError(
                f"DefaultSamplingParameters.presence_penalty must be finite, got {self.presence_penalty}"
            )
        if not math.isfinite(self.repetition_penalty) or self.repetition_penalty <= 0.0:
            raise ValueError(
                f"DefaultSamplingParameters.repetition_penalty must be finite and > 0.0, got {self.repetition_penalty}"
            )
        if not self.source.strip():
            raise ValueError(
                "DefaultSamplingParameters.source must document the verified model-card origin"
            )
        if "generation_config.json" in self.source.lower() and "never" not in self.source.lower():
            raise ValueError(
                "DefaultSamplingParameters must be declared from verified model-card "
                "recommendations, never read from generation_config.json"
            )

        bound_checks: tuple[tuple[str, float, SamplingBound | None], ...] = (
            ("temperature", self.temperature, self.temperature_bounds),
            ("top_p", self.top_p, self.top_p_bounds),
            ("top_k", float(self.top_k), self.top_k_bounds),
            ("min_p", self.min_p, self.min_p_bounds),
            ("presence_penalty", self.presence_penalty, self.presence_penalty_bounds),
            ("repetition_penalty", self.repetition_penalty, self.repetition_penalty_bounds),
        )
        for field_name, val, bound in bound_checks:
            if bound is not None:
                if field_name == "temperature" and bound.min_value <= 0.0:
                    raise ValueError(
                        f"temperature_bounds.min_value must be > 0.0, got {bound.min_value}"
                    )
                if not bound.contains(val):
                    raise ValueError(
                        f"Default {field_name}={val} falls outside inclusive bounds "
                        f"[{bound.min_value}, {bound.max_value}]"
                    )


@dataclass(frozen=True, slots=True)
class QuantArmSpec:
    """Export arm specification covering weight precision, sensitive exemptions, and KV precision."""

    name: str
    description: str
    linear_precision: WeightPrecision
    kv_proj_precision: WeightPrecision
    norm_precision: WeightPrecision
    lm_head_precision: WeightPrecision
    embedding_precision: WeightPrecision
    kv_cache_precision: KvCachePrecision
    weight_group_size: int | None
    weight_bits_per_param: float
    kv_bits_per_element: float
    scale_dtype: str | None
    stride_align_bytes: int = METAL4_STRIDE_ALIGN_BYTES
    payload_align_bytes: int = INGOT_PAGE_ALIGN_BYTES
    requires_bfloat_to_half_pow2_prescale: bool = False
    requires_int8_act_quant_dispatch: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("QuantArmSpec.name must be non-empty")
        if self.weight_bits_per_param <= 0.0:
            raise ValueError(
                f"weight_bits_per_param must be positive, got {self.weight_bits_per_param}"
            )
        if self.kv_bits_per_element <= 0.0:
            raise ValueError(
                f"kv_bits_per_element must be positive, got {self.kv_bits_per_element}"
            )
        if self.stride_align_bytes != METAL4_STRIDE_ALIGN_BYTES:
            raise ValueError(
                f"Metal 4 outer stride alignment must be {METAL4_STRIDE_ALIGN_BYTES} bytes, "
                f"got {self.stride_align_bytes}"
            )
        if self.payload_align_bytes != INGOT_PAGE_ALIGN_BYTES:
            raise ValueError(
                f"ingot payload alignment must be {INGOT_PAGE_ALIGN_BYTES} bytes, "
                f"got {self.payload_align_bytes}"
            )
        if self.linear_precision is WeightPrecision.MXFP4 and self.weight_group_size != 32:
            raise ValueError("OCP MXFP4 requires weight_group_size == 32")
        if self.linear_precision is WeightPrecision.MXFP8 and self.weight_group_size != 32:
            raise ValueError("OCP MXFP8 requires weight_group_size == 32")
        if self.linear_precision is WeightPrecision.INT4_QA8 and self.weight_group_size not in (32, 64):
            raise ValueError("Signed INT4 QA8 requires weight_group_size in {32, 64}")
        if self.linear_precision is WeightPrecision.W8A8_INT8 and self.weight_group_size is not None:
            raise ValueError("Per-channel W8A8 INT8 requires weight_group_size is None")
        if self.linear_precision is WeightPrecision.PQA8 and self.weight_group_size not in (64, 128):
            raise ValueError("Progressive W4A8 PQA8 requires weight_group_size in {64, 128}")


@dataclass(frozen=True, slots=True)
class CachePlaneSpec:
    """Single logical plane indexed by unified ``PageId(u32)`` across all KV layers."""

    name: str
    dtype: str
    bytes_per_page_per_layer: int
    total_bytes_per_page: int

    def __post_init__(self) -> None:
        if not self.name or not self.dtype:
            raise ValueError("CachePlaneSpec.name and dtype must be non-empty")
        if self.bytes_per_page_per_layer <= 0 or self.total_bytes_per_page <= 0:
            raise ValueError("CachePlaneSpec byte counts must be positive")
        if self.total_bytes_per_page % CONTINUATION_ALIGN_BYTES != 0:
            raise ValueError(
                f"CachePlaneSpec.total_bytes_per_page ({self.total_bytes_per_page}) "
                f"must be a multiple of {CONTINUATION_ALIGN_BYTES} bytes"
            )


@dataclass(frozen=True, slots=True)
class CacheGeometrySpec:
    """KV-cache page geometry and plane layout for ``KV_PAGES`` sizing and ``offload_identity``."""

    num_kv_layers: int
    num_kv_heads: int
    head_dim: int
    page_tokens: int
    context_limit: int
    kv_precision: KvCachePrecision
    planes: tuple[CachePlaneSpec, ...]
    contiguous_alloc_pages: int = 4
    hash_block_tokens: int = HASH_BLOCK_TOKENS

    def __post_init__(self) -> None:
        if self.num_kv_layers <= 0 or self.num_kv_heads <= 0 or self.head_dim <= 0:
            raise ValueError("KV layer, head, and head_dim counts must be positive")
        if self.page_tokens not in VALID_PAGE_TOKENS:
            raise ValueError(
                f"page_tokens must be in {sorted(VALID_PAGE_TOKENS)}, got {self.page_tokens}"
            )
        if self.context_limit <= 0 or self.context_limit % self.page_tokens != 0:
            raise ValueError(
                f"context_limit ({self.context_limit}) must be a positive multiple of "
                f"page_tokens ({self.page_tokens})"
            )
        if self.contiguous_alloc_pages <= 0:
            raise ValueError("contiguous_alloc_pages must be positive")
        if self.hash_block_tokens != HASH_BLOCK_TOKENS:
            raise ValueError(
                f"hash_block_tokens must be {HASH_BLOCK_TOKENS}, got {self.hash_block_tokens}"
            )
        if not self.planes:
            raise ValueError("CacheGeometrySpec must declare at least one plane")

    @property
    def bytes_per_page_total(self) -> int:
        """Total bytes consumed across all planes for one logical ``PageId``."""
        return sum(plane.total_bytes_per_page for plane in self.planes)

    @property
    def bytes_per_token_all_layers(self) -> float:
        """Effective KV bytes per token across all layers and planes."""
        return self.bytes_per_page_total / self.page_tokens

    def pages_for_tokens(self, num_tokens: int, *, align_contiguous_runs: bool = False) -> int:
        """Number of logical pages needed for ``num_tokens`` tokens."""
        if num_tokens < 0:
            raise ValueError(f"num_tokens must be non-negative, got {num_tokens}")
        pages = math.ceil(num_tokens / self.page_tokens) if num_tokens > 0 else 0
        if align_contiguous_runs and pages > 0:
            pages = align_up(pages, self.contiguous_alloc_pages)
        return pages

    def kv_bytes_for_tokens(self, num_tokens: int, *, align_contiguous_runs: bool = False) -> int:
        """Exact ``KV_PAGES`` allocation bytes for ``num_tokens`` cached tokens."""
        return self.pages_for_tokens(
            num_tokens, align_contiguous_runs=align_contiguous_runs
        ) * self.bytes_per_page_total

    def plane_fingerprint_bytes(self) -> bytes:
        """Deterministic 16-byte BLAKE2b fingerprint for ``offload_identity`` domain separation."""
        hasher = hashlib.blake2b(digest_size=16)
        header = (
            f"superalloy-cache-geometry-v1|"
            f"L={self.num_kv_layers}|Hkv={self.num_kv_heads}|D={self.head_dim}|"
            f"PT={self.page_tokens}|KV={self.kv_precision.value}|"
        )
        hasher.update(header.encode("ascii"))
        for plane in self.planes:
            entry = (
                f"{plane.name}:{plane.dtype}:"
                f"{plane.bytes_per_page_per_layer}:{plane.total_bytes_per_page};"
            )
            hasher.update(entry.encode("ascii"))
        return hasher.digest()

    def plane_fingerprint_hex(self) -> str:
        return self.plane_fingerprint_bytes().hex()

    def offload_identity_hex(self, model_id: str, state_mode: str = "standard") -> str:
        """Domain-separated BLAKE2b-128 offload identity per PLAN.md §4.B."""
        hasher = hashlib.blake2b(digest_size=16)
        hasher.update(b"superalloy-prefix-state-v1\x00")
        hasher.update(model_id.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(state_mode.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(self.plane_fingerprint_bytes())
        return hasher.hexdigest()


@dataclass(frozen=True, slots=True)
class StateRegionSpec:
    """Single 256-byte-aligned field inside each ``ContinuationPool`` row."""

    name: str
    offset_bytes: int
    size_bytes: int
    dtype: str
    description: str

    def __post_init__(self) -> None:
        if not self.name or not self.dtype:
            raise ValueError("StateRegionSpec.name and dtype must be non-empty")
        if self.offset_bytes < 0 or self.offset_bytes % CONTINUATION_ALIGN_BYTES != 0:
            raise ValueError(
                f"StateRegionSpec {self.name!r} offset_bytes ({self.offset_bytes}) "
                f"must be a non-negative multiple of {CONTINUATION_ALIGN_BYTES}"
            )
        if self.size_bytes <= 0:
            raise ValueError(
                f"StateRegionSpec {self.name!r} size_bytes ({self.size_bytes}) must be positive"
            )

    @property
    def end_bytes(self) -> int:
        return self.offset_bytes + self.size_bytes


@dataclass(frozen=True, slots=True)
class ContinuationLayoutSpec:
    """Complete ``ContinuationPool`` layout ``[total_rows, row_bytes]`` (PLAN.md §4.B).

    Row partitioning:
    - ``row 0``: immutable zeroed null row for inactive/padded lanes
    - ``1 ..= max_active * state_rows_per_request``: dedicated active execution rows
    - remaining rows: immutable prefix-checkpoint snapshot rows
    """

    max_active: int
    state_rows_per_request: int
    snapshot_rows: int
    regions: tuple[StateRegionSpec, ...]
    row_bytes: int
    null_row_index: int = 0
    alignment_bytes: int = CONTINUATION_ALIGN_BYTES

    def __post_init__(self) -> None:
        if self.null_row_index != 0:
            raise ValueError(f"ContinuationPool null_row_index must be 0, got {self.null_row_index}")
        if self.alignment_bytes != CONTINUATION_ALIGN_BYTES:
            raise ValueError(
                f"ContinuationPool alignment_bytes must be {CONTINUATION_ALIGN_BYTES}, "
                f"got {self.alignment_bytes}"
            )
        if self.max_active <= 0:
            raise ValueError(f"max_active must be positive, got {self.max_active}")
        if self.state_rows_per_request <= 0:
            raise ValueError(
                f"state_rows_per_request must be positive, got {self.state_rows_per_request}"
            )
        if self.snapshot_rows <= 0:
            raise ValueError(f"snapshot_rows must be positive, got {self.snapshot_rows}")
        if self.row_bytes <= 0 or self.row_bytes % self.alignment_bytes != 0:
            raise ValueError(
                f"ContinuationPool row_bytes ({self.row_bytes}) must be a positive "
                f"multiple of {self.alignment_bytes}"
            )
        if not self.regions:
            raise ValueError("ContinuationLayoutSpec must declare at least one StateRegionSpec")

        # Validate non-overlapping ordered regions and bounds inside row_bytes.
        seen_names: set[str] = set()
        ordered = sorted(self.regions, key=lambda r: r.offset_bytes)
        prev_end = 0
        for region in ordered:
            if region.name in seen_names:
                raise ValueError(f"Duplicate StateRegionSpec name: {region.name!r}")
            seen_names.add(region.name)
            if region.offset_bytes < prev_end:
                raise ValueError(
                    f"StateRegionSpec {region.name!r} overlaps previous region at offset {region.offset_bytes}"
                )
            if region.end_bytes > self.row_bytes:
                raise ValueError(
                    f"StateRegionSpec {region.name!r} end ({region.end_bytes}) exceeds row_bytes ({self.row_bytes})"
                )
            prev_end = region.end_bytes

        if self.total_rows < 2:
            raise ValueError(f"ContinuationPool total_rows must be >= 2, got {self.total_rows}")

    @property
    def execution_rows(self) -> int:
        return self.max_active * self.state_rows_per_request

    @property
    def execution_row_range(self) -> range:
        return range(1, 1 + self.execution_rows)

    @property
    def snapshot_row_range(self) -> range:
        start = 1 + self.execution_rows
        return range(start, start + self.snapshot_rows)

    @property
    def total_rows(self) -> int:
        return 1 + self.execution_rows + self.snapshot_rows

    @property
    def total_bytes(self) -> int:
        return self.total_rows * self.row_bytes

    def row_byte_offset(self, row_index: int) -> int:
        """64-bit byte offset for ``row_index`` inside ``ContinuationPool``."""
        if not (0 <= row_index < self.total_rows):
            raise IndexError(
                f"ContinuationPool row_index {row_index} out of range [0, {self.total_rows})"
            )
        return row_index * self.row_bytes

    def region_by_name(self, name: str) -> StateRegionSpec:
        for region in self.regions:
            if region.name == name:
                return region
        raise KeyError(f"Unknown ContinuationPool region: {name!r}")


@dataclass(frozen=True, slots=True)
class ProgramSpec:
    """Single entry in a recipe's static ``Program`` catalog (PLAN.md §4.A & §7.4)."""

    kind: ProgramKind
    batch_size: int
    prefill_tokens: int = 0
    decode_width: int = 1
    draft_tokens: int = 0
    verify_budget: int = 0
    skips_lm_head: bool = False
    allows_dual_frame_pipeline: bool = False
    binds_prefill_row: bool = False

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError(f"ProgramSpec.batch_size must be positive, got {self.batch_size}")
        if self.prefill_tokens < 0:
            raise ValueError(f"ProgramSpec.prefill_tokens must be >= 0, got {self.prefill_tokens}")
        if self.decode_width < 0:
            raise ValueError(f"ProgramSpec.decode_width must be >= 0, got {self.decode_width}")

        # Enforce PLAN.md §4.A execution invariants.
        if self.allows_dual_frame_pipeline and self.kind not in (
            ProgramKind.DECODE,
            ProgramKind.SPECULATIVE,
        ):
            raise ValueError(
                f"Only DECODE and SPECULATIVE programs may use dual-frame pipelining, "
                f"not {self.kind.value}"
            )
        if self.kind is ProgramKind.PREFILL:
            if not self.skips_lm_head:
                raise ValueError("Encoder-only PREFILL must set skips_lm_head=True")
            if self.prefill_tokens <= 0:
                raise ValueError("PREFILL requires prefill_tokens > 0")
        if self.kind is ProgramKind.TERMINAL_PREFILL:
            if self.skips_lm_head:
                raise ValueError("TERMINAL_PREFILL must compute lm_head (skips_lm_head=False)")
            if self.prefill_tokens <= 0:
                raise ValueError("TERMINAL_PREFILL requires prefill_tokens > 0")
        if self.kind is ProgramKind.MIXED:
            if self.batch_size < 2 or (self.batch_size & (self.batch_size - 1)) != 0:
                raise ValueError(
                    f"MIXED requires power-of-two batch_size >= 2, got {self.batch_size}"
                )
            if self.prefill_tokens <= 0 or self.prefill_tokens % 64 != 0:
                raise ValueError(
                    f"MIXED requires prefill_tokens to be a positive multiple of 64, "
                    f"got {self.prefill_tokens}"
                )
            if self.decode_width <= 0:
                raise ValueError("MIXED requires decode_width >= 1")
            if not self.binds_prefill_row:
                raise ValueError("MIXED must set binds_prefill_row=True")
        elif self.binds_prefill_row:
            raise ValueError(f"Only MIXED binds prefill_row, not {self.kind.value}")


@dataclass(frozen=True, slots=True)
class RecipeDeclaration:
    """Explicit registry entry for an official model recipe.

    Strictly separates ``RecipeStatus.IMPLEMENTED`` recipes (which point to an
    actual implementation module and quant arms) from ``RecipeStatus.PLANNED``
    metadata-only architecture-matching stubs (which must have
    ``implemented_module=None`` and provide no fake forward path).
    """

    name: str
    stage: str
    milestone: str
    status: RecipeStatus
    model_types: tuple[str, ...]
    architectures: tuple[str, ...]
    canonical_model_id: str
    default_sampling: DefaultSamplingParameters
    quant_arms: tuple[QuantArmSpec, ...]
    implemented_module: str | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("RecipeDeclaration.name must be non-empty")
        if not self.model_types:
            raise ValueError(f"Recipe {self.name!r} must declare at least one model_type")
        if not self.architectures:
            raise ValueError(f"Recipe {self.name!r} must declare at least one architecture")
        if self.status is RecipeStatus.IMPLEMENTED:
            if not self.implemented_module:
                raise ValueError(
                    f"Implemented recipe {self.name!r} must specify implemented_module"
                )
            if not self.quant_arms:
                raise ValueError(
                    f"Implemented recipe {self.name!r} must declare at least one QuantArmSpec"
                )
        elif self.status is RecipeStatus.PLANNED:
            if self.implemented_module is not None:
                raise ValueError(
                    f"Planned recipe stub {self.name!r} must have implemented_module=None"
                )

    @property
    def is_implemented(self) -> bool:
        return self.status is RecipeStatus.IMPLEMENTED

    def get_arm(self, arm_name: str) -> QuantArmSpec:
        for arm in self.quant_arms:
            if arm.name == arm_name:
                return arm
        available = ", ".join(a.name for a in self.quant_arms) or "<none>"
        raise KeyError(
            f"Unknown quant arm {arm_name!r} for recipe {self.name!r} (available: {available})"
        )
