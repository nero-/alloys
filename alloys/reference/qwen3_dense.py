"""Canonical PyTorch FP64 numerical reference for ``Qwen3-4B`` (Stage 0 / M1).

Implements every Qwen3 architectural component with exact FP64 math ready for
M1 ``qualify/qualify_stage0.py``:
- ``rmsnorm`` (FP64 variance + gain)
- Per-head ``q_norm`` & ``k_norm`` (QK-RMSNorm applied before RoPE)
- NeoX rotate-half ``RoPE`` indexed by explicit per-token ``positions``
- GQA causal attention supporting both dense contiguous prefill and
  ``PagedKVCacheReference`` (block-table indirection, negative-slot write
  suppression matching PLAN.md §4.D, and optional ``4o6kv`` round-trip hook)
- ``SwiGLU`` MLP (``down_proj(silu(gate_proj(x)) * up_proj(x))``)
- Full multi-layer ``Qwen3ModelReference`` (embedding, blocks, final norm,
  tied/untied ``lm_head``).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from alloys.recipes.qwen3_dense.spec import Qwen3DenseConfig
from alloys.reference.quant_math import dequantize_4o6kv_fp64, quantize_4o6kv


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Canonical RMSNorm with FP64 variance accumulation."""
    x_f64 = x.to(torch.float64)
    w_f64 = weight.to(torch.float64)
    variance = x_f64.pow(2).mean(dim=-1, keepdim=True)
    y = x_f64 * torch.rsqrt(variance + eps) * w_f64
    return y.to(x.dtype)


def precompute_rope_cos_sin(
    head_dim: int,
    max_seq_len: int,
    *,
    rope_theta: float = 1_000_000.0,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute NeoX RoPE ``(cos, sin)`` tables of shape ``[max_seq_len, head_dim]``."""
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError(f"head_dim must be a positive even integer, got {head_dim}")
    inv_freq = 1.0 / (
        rope_theta
        ** (torch.arange(0, head_dim, 2, dtype=torch.float64, device=device) / float(head_dim))
    )
    positions = torch.arange(max_seq_len, dtype=torch.float64, device=device)
    freqs = torch.outer(positions, inv_freq)  # [max_seq_len, head_dim // 2]
    emb = torch.cat((freqs, freqs), dim=-1)  # [max_seq_len, head_dim]
    return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """NeoX-style half rotation ``[-x[..., D/2:], x[..., :D/2]]``."""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    """Apply NeoX RoPE to ``x`` of shape ``[seq, n_heads, head_dim]`` at ``positions`` ``[seq]``."""
    pos_cos = cos[positions].unsqueeze(1)  # [seq, 1, head_dim]
    pos_sin = sin[positions].unsqueeze(1)  # [seq, 1, head_dim]
    return (x * pos_cos) + (rotate_half(x) * pos_sin)


def kv_roundtrip_4o6(t: torch.Tensor) -> torch.Tensor:
    """Round-trip a K or V tensor through block-16 ``4o6kv`` quantization (FP64)."""
    arr = t.detach().cpu().to(torch.float64).numpy()
    q = quantize_4o6kv(arr)
    recon = dequantize_4o6kv_fp64(q)
    return torch.from_numpy(recon).to(device=t.device, dtype=t.dtype)


class PagedKVCacheReference:
    """Explicit block-table paged KV cache mirroring ``superalloy``'s ``PageId`` planes.

    Supports:
    - Arbitrary non-contiguous physical page assignments via ``block_table``
    - Separate capture-safe ``write_slots`` where negative slot IDs suppress writes
      (matching ``PLAN.md §4.D`` padded-row masking)
    - Optional KV quantization round-trip hook (e.g., ``kv_roundtrip_4o6``).
    """

    def __init__(
        self,
        *,
        num_layers: int,
        num_pages: int,
        page_tokens: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str = "cpu",
        kv_quant_hook: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        self.num_layers = num_layers
        self.num_pages = num_pages
        self.page_tokens = page_tokens
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = torch.device(device)
        self.kv_quant_hook = kv_quant_hook

        # Physical pools: [num_layers, num_pages, page_tokens, num_kv_heads, head_dim]
        self.k_pages = torch.zeros(
            (num_layers, num_pages, page_tokens, num_kv_heads, head_dim),
            dtype=dtype,
            device=self.device,
        )
        self.v_pages = torch.zeros(
            (num_layers, num_pages, page_tokens, num_kv_heads, head_dim),
            dtype=dtype,
            device=self.device,
        )

    def write_slots(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        slot_indices: Sequence[int] | torch.Tensor,
    ) -> None:
        """Write ``k, v`` ``[T, Hkv, D]`` into physical slots ``page * page_tokens + offset``.

        Any negative slot index is silently skipped (capture-safe padded-row mask).
        """
        if self.kv_quant_hook is not None:
            k = self.kv_quant_hook(k)
            v = self.kv_quant_hook(v)

        slots = (
            slot_indices.tolist()
            if isinstance(slot_indices, torch.Tensor)
            else list(slot_indices)
        )
        if len(slots) != k.shape[0] or len(slots) != v.shape[0]:
            raise ValueError(
                f"slot_indices length ({len(slots)}) must match token count ({k.shape[0]})"
            )
        for idx, slot in enumerate(slots):
            if slot < 0:
                continue
            page_id = slot // self.page_tokens
            offset = slot % self.page_tokens
            if page_id >= self.num_pages:
                raise IndexError(f"PageId {page_id} out of range [0, {self.num_pages})")
            self.k_pages[layer_idx, page_id, offset] = k[idx]
            self.v_pages[layer_idx, page_id, offset] = v[idx]

    def gather_sequence(
        self,
        layer_idx: int,
        block_table: Sequence[int],
        seq_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather logical sequence ``[0 .. seq_len)`` from physical ``block_table`` pages."""
        if seq_len < 0:
            raise ValueError(f"seq_len must be non-negative, got {seq_len}")
        if seq_len == 0:
            empty = torch.empty(
                (0, self.num_kv_heads, self.head_dim), dtype=self.dtype, device=self.device
            )
            return empty, empty

        needed_pages = math.ceil(seq_len / self.page_tokens)
        if len(block_table) < needed_pages:
            raise ValueError(
                f"block_table has {len(block_table)} pages, need {needed_pages} for seq_len={seq_len}"
            )
        page_ids = torch.tensor(
            list(block_table[:needed_pages]), dtype=torch.long, device=self.device
        )
        k_gathered = self.k_pages[layer_idx, page_ids].reshape(
            needed_pages * self.page_tokens, self.num_kv_heads, self.head_dim
        )
        v_gathered = self.v_pages[layer_idx, page_ids].reshape(
            needed_pages * self.page_tokens, self.num_kv_heads, self.head_dim
        )
        return k_gathered[:seq_len], v_gathered[:seq_len]


@dataclass(frozen=True)
class Qwen3BlockWeights:
    """Weight tensors for a single Qwen3 transformer block (no attention biases)."""

    input_layernorm: torch.Tensor  # [H]
    q_proj: torch.Tensor  # [Hq * D, H]
    k_proj: torch.Tensor  # [Hkv * D, H]
    v_proj: torch.Tensor  # [Hkv * D, H]
    o_proj: torch.Tensor  # [H, Hq * D]
    q_norm: torch.Tensor  # [D]
    k_norm: torch.Tensor  # [D]
    post_attention_layernorm: torch.Tensor  # [H]
    gate_proj: torch.Tensor  # [I, H]
    up_proj: torch.Tensor  # [I, H]
    down_proj: torch.Tensor  # [H, I]


@dataclass(frozen=True)
class Qwen3ModelWeights:
    """Full Qwen3 model weights (supports tied or untied ``lm_head``)."""

    embed_tokens: torch.Tensor  # [V, H]
    layers: tuple[Qwen3BlockWeights, ...]
    final_norm: torch.Tensor  # [H]
    lm_head: torch.Tensor | None = None  # [V, H] or None when tied to embed_tokens


class Qwen3AttentionReference:
    """Canonical Qwen3 GQA self-attention with per-head QK-RMSNorm, RoPE, and paged KV."""

    def __init__(self, config: Qwen3DenseConfig, weights: Qwen3BlockWeights, layer_idx: int) -> None:
        self.config = config
        self.weights = weights
        self.layer_idx = layer_idx
        self.scale = 1.0 / math.sqrt(float(config.head_dim))

    def forward(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        kv_cache: PagedKVCacheReference | None = None,
        block_table: Sequence[int] | None = None,
        slot_indices: Sequence[int] | None = None,
        total_kv_len: int | None = None,
    ) -> torch.Tensor:
        """Run Qwen3 GQA attention on ``hidden`` ``[T, H]``."""
        t_len = hidden.shape[0]
        cfg = self.config
        w = self.weights

        q = F.linear(hidden, w.q_proj).reshape(t_len, cfg.num_attention_heads, cfg.head_dim)
        k = F.linear(hidden, w.k_proj).reshape(t_len, cfg.num_key_value_heads, cfg.head_dim)
        v = F.linear(hidden, w.v_proj).reshape(t_len, cfg.num_key_value_heads, cfg.head_dim)

        # Qwen3 applies per-head QK-RMSNorm strictly BEFORE RoPE.
        q = rmsnorm(q, w.q_norm, cfg.rms_norm_eps)
        k = rmsnorm(k, w.k_norm, cfg.rms_norm_eps)

        q = apply_rope(q, cos, sin, positions)
        k = apply_rope(k, cos, sin, positions)

        if kv_cache is not None:
            if block_table is None or slot_indices is None or total_kv_len is None:
                raise ValueError(
                    "Paged attention requires block_table, slot_indices, and total_kv_len"
                )
            kv_cache.write_slots(self.layer_idx, k, v, slot_indices)
            k_full, v_full = kv_cache.gather_sequence(self.layer_idx, block_table, total_kv_len)
            kv_positions = torch.arange(total_kv_len, dtype=torch.long, device=hidden.device)
        else:
            k_full = k
            v_full = v
            kv_positions = positions

        # Expand GQA KV heads to match Q heads.
        if cfg.gqa_group_size > 1:
            k_exp = k_full.repeat_interleave(cfg.gqa_group_size, dim=1)
            v_exp = v_full.repeat_interleave(cfg.gqa_group_size, dim=1)
        else:
            k_exp = k_full
            v_exp = v_full

        # [Hq, T, D] @ [Hq, D, S] -> [Hq, T, S]
        q_h = q.transpose(0, 1)
        k_h = k_exp.transpose(0, 1)
        v_h = v_exp.transpose(0, 1)

        scores = torch.matmul(q_h, k_h.transpose(-2, -1)) * self.scale

        # Exact causal mask based on logical token positions: kv_pos <= q_pos.
        causal_mask = kv_positions.unsqueeze(0) <= positions.unsqueeze(1)  # [T, S]
        scores = scores.masked_fill(~causal_mask.unsqueeze(0), float("-inf"))

        probs = torch.softmax(scores.to(torch.float64), dim=-1).to(hidden.dtype)
        attn_out = torch.matmul(probs, v_h)  # [Hq, T, D]
        attn_flat = attn_out.transpose(0, 1).contiguous().reshape(t_len, cfg.q_proj_out_features)
        return F.linear(attn_flat, w.o_proj)


class Qwen3MLPReference:
    """Canonical Qwen3 SwiGLU MLP: ``down_proj(silu(gate_proj(x)) * up_proj(x))``."""

    def __init__(self, weights: Qwen3BlockWeights) -> None:
        self.weights = weights

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        w = self.weights
        gate = F.linear(hidden, w.gate_proj)
        up = F.linear(hidden, w.up_proj)
        return F.linear(F.silu(gate) * up, w.down_proj)


class Qwen3BlockReference:
    """Single canonical Qwen3 transformer block (pre-norm residual + GQA + SwiGLU)."""

    def __init__(self, config: Qwen3DenseConfig, weights: Qwen3BlockWeights, layer_idx: int) -> None:
        self.config = config
        self.weights = weights
        self.attn = Qwen3AttentionReference(config, weights, layer_idx)
        self.mlp = Qwen3MLPReference(weights)

    def forward(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        kv_cache: PagedKVCacheReference | None = None,
        block_table: Sequence[int] | None = None,
        slot_indices: Sequence[int] | None = None,
        total_kv_len: int | None = None,
    ) -> torch.Tensor:
        normed = rmsnorm(hidden, self.weights.input_layernorm, self.config.rms_norm_eps)
        h = hidden + self.attn.forward(
            normed,
            positions,
            cos,
            sin,
            kv_cache=kv_cache,
            block_table=block_table,
            slot_indices=slot_indices,
            total_kv_len=total_kv_len,
        )
        post_normed = rmsnorm(h, self.weights.post_attention_layernorm, self.config.rms_norm_eps)
        return h + self.mlp.forward(post_normed)


class Qwen3ModelReference:
    """Full canonical ``Qwen3`` model reference supporting full prefill and chunked/paged decode."""

    def __init__(
        self,
        config: Qwen3DenseConfig,
        weights: Qwen3ModelWeights,
        *,
        max_rope_len: int | None = None,
    ) -> None:
        if len(weights.layers) != config.num_hidden_layers:
            raise ValueError(
                f"Expected {config.num_hidden_layers} layers, got {len(weights.layers)}"
            )
        self.config = config
        self.weights = weights
        self.dtype = weights.embed_tokens.dtype
        self.device = weights.embed_tokens.device
        rope_len = config.context_limit if max_rope_len is None else max_rope_len
        self.cos, self.sin = precompute_rope_cos_sin(
            config.head_dim,
            rope_len,
            rope_theta=config.rope_theta,
            dtype=self.dtype,
            device=self.device,
        )
        self.blocks = tuple(
            Qwen3BlockReference(config, layer_w, idx)
            for idx, layer_w in enumerate(weights.layers)
        )

    def forward_hidden(
        self,
        token_ids: torch.Tensor,
        positions: torch.Tensor,
        *,
        kv_cache: PagedKVCacheReference | None = None,
        block_table: Sequence[int] | None = None,
        slot_indices: Sequence[int] | None = None,
        total_kv_len: int | None = None,
    ) -> torch.Tensor:
        """Compute final post-norm hidden states ``[T, H]`` (skips ``lm_head`` for ``Prefill``)."""
        h = F.embedding(token_ids, self.weights.embed_tokens)
        for block in self.blocks:
            h = block.forward(
                h,
                positions,
                self.cos,
                self.sin,
                kv_cache=kv_cache,
                block_table=block_table,
                slot_indices=slot_indices,
                total_kv_len=total_kv_len,
            )
        return rmsnorm(h, self.weights.final_norm, self.config.rms_norm_eps)

    def project_logits(self, final_hidden: torch.Tensor) -> torch.Tensor:
        """Apply ``lm_head`` (or tied ``embed_tokens``) to final hidden states."""
        head = (
            self.weights.embed_tokens
            if self.weights.lm_head is None
            else self.weights.lm_head
        )
        return F.linear(final_hidden, head)

    def forward(
        self,
        token_ids: torch.Tensor,
        positions: torch.Tensor,
        *,
        kv_cache: PagedKVCacheReference | None = None,
        block_table: Sequence[int] | None = None,
        slot_indices: Sequence[int] | None = None,
        total_kv_len: int | None = None,
    ) -> torch.Tensor:
        """Run full forward pass returning logits ``[T, V]``."""
        final_hidden = self.forward_hidden(
            token_ids,
            positions,
            kv_cache=kv_cache,
            block_table=block_table,
            slot_indices=slot_indices,
            total_kv_len=total_kv_len,
        )
        return self.project_logits(final_hidden)


def make_seeded_qwen3_reference(
    config: Qwen3DenseConfig,
    *,
    seed: int = 20261214,
    dtype: torch.dtype = torch.float64,
    max_rope_len: int = 256,
    initializer_range: float | None = None,
    residual_scale: float = 1.0,
) -> Qwen3ModelReference:
    """Build a deterministic seeded ``Qwen3ModelReference`` for fast numerical parity tests."""
    rng = np.random.default_rng(seed)

    def _mat(out_dim: int, in_dim: int, scale_mult: float = 1.0) -> torch.Tensor:
        base = (1.0 / math.sqrt(float(in_dim))) if initializer_range is None else float(initializer_range)
        arr = rng.normal(0.0, base * scale_mult, size=(out_dim, in_dim))
        return torch.from_numpy(arr).to(dtype)

    def _norm(dim: int) -> torch.Tensor:
        arr = 1.0 + rng.normal(0.0, 0.05, size=(dim,))
        return torch.from_numpy(arr).to(dtype)

    embed = _mat(config.vocab_size, config.hidden_size)
    layers: list[Qwen3BlockWeights] = []
    for _ in range(config.num_hidden_layers):
        layers.append(
            Qwen3BlockWeights(
                input_layernorm=_norm(config.hidden_size),
                q_proj=_mat(config.q_proj_out_features, config.hidden_size),
                k_proj=_mat(config.kv_proj_out_features, config.hidden_size),
                v_proj=_mat(config.kv_proj_out_features, config.hidden_size),
                o_proj=_mat(config.hidden_size, config.q_proj_out_features, residual_scale),
                q_norm=_norm(config.head_dim),
                k_norm=_norm(config.head_dim),
                post_attention_layernorm=_norm(config.hidden_size),
                gate_proj=_mat(config.intermediate_size, config.hidden_size),
                up_proj=_mat(config.intermediate_size, config.hidden_size),
                down_proj=_mat(config.hidden_size, config.intermediate_size, residual_scale),
            )
        )

    lm_head = None if config.tie_word_embeddings else _mat(config.vocab_size, config.hidden_size)
    weights = Qwen3ModelWeights(
        embed_tokens=embed,
        layers=tuple(layers),
        final_norm=_norm(config.hidden_size),
        lm_head=lm_head,
    )
    return Qwen3ModelReference(config, weights, max_rope_len=max_rope_len)


__all__ = [
    "PagedKVCacheReference",
    "Qwen3AttentionReference",
    "Qwen3BlockReference",
    "Qwen3BlockWeights",
    "Qwen3MLPReference",
    "Qwen3ModelReference",
    "Qwen3ModelWeights",
    "apply_rope",
    "kv_roundtrip_4o6",
    "make_seeded_qwen3_reference",
    "precompute_rope_cos_sin",
    "rmsnorm",
    "rotate_half",
]
