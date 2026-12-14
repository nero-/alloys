"""Numerical equivalence tests for canonical FP64 ``Qwen3`` reference."""

from __future__ import annotations

import pytest
import torch

from alloys.recipes.qwen3_dense import Qwen3DenseConfig
from alloys.reference.qwen3_dense import (
    PagedKVCacheReference,
    apply_rope,
    kv_roundtrip_4o6,
    make_seeded_qwen3_reference,
    precompute_rope_cos_sin,
    rmsnorm,
)


def _tiny_qwen3_config(*, tie_word_embeddings: bool = True) -> Qwen3DenseConfig:
    return Qwen3DenseConfig(
        num_hidden_layers=2,
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=8,
        num_key_value_heads=2,  # GQA ratio 4 (matches Qwen3-4B 32/8)
        head_dim=32,
        vocab_size=256,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        max_position_embeddings=256,
        context_limit=128,
        page_tokens=16,
        tie_word_embeddings=tie_word_embeddings,
    )


def test_rmsnorm_and_rope_properties() -> None:
    torch.manual_seed(11)
    x = torch.randn(4, 32, dtype=torch.float64)
    w = torch.ones(32, dtype=torch.float64)
    y = rmsnorm(x, w, eps=1e-6)
    rms = y.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-5)

    # RoPE preserves vector norms and depends only on relative position (p_q - p_k).
    cos, sin = precompute_rope_cos_sin(32, 64, dtype=torch.float64)
    q = torch.randn(1, 4, 32, dtype=torch.float64)
    k = torch.randn(1, 4, 32, dtype=torch.float64)
    q_p5 = apply_rope(q, cos, sin, torch.tensor([5]))
    k_p2 = apply_rope(k, cos, sin, torch.tensor([2]))
    q_p25 = apply_rope(q, cos, sin, torch.tensor([25]))
    k_p22 = apply_rope(k, cos, sin, torch.tensor([22]))

    assert torch.allclose(q_p5.norm(dim=-1), q.norm(dim=-1), atol=1e-12)
    dot_a = (q_p5 * k_p2).sum(dim=-1)
    dot_b = (q_p25 * k_p22).sum(dim=-1)
    assert torch.allclose(dot_a, dot_b, atol=1e-12)


@pytest.mark.parametrize("tie_word_embeddings", [True, False])
def test_full_prefill_vs_chunked_prefill_and_paged_decode_equivalence(
    tie_word_embeddings: bool,
) -> None:
    cfg = _tiny_qwen3_config(tie_word_embeddings=tie_word_embeddings)
    model = make_seeded_qwen3_reference(cfg, seed=20261214, dtype=torch.float64, max_rope_len=128)

    prompt = torch.tensor(
        [12, 45, 7, 199, 3, 88, 201, 14, 62, 5, 99, 17, 240, 33, 18, 76, 4, 150, 29, 81, 11, 222, 67],
        dtype=torch.long,
    )
    seq_len = int(prompt.shape[0])  # 23 tokens -> spans 2 pages (page_tokens=16)
    positions_full = torch.arange(seq_len, dtype=torch.long)

    # 1. Full contiguous prefill reference (no paged KV cache).
    logits_full = model.forward(prompt, positions_full)
    assert logits_full.shape == (seq_len, cfg.vocab_size)

    # 2. Chunked prefill (chunk 1: 10 tokens, chunk 2: 9 tokens -> crosses page boundary!)
    #    followed by 4 single-token decode steps through a non-contiguous shuffled block table.
    kv_cache = PagedKVCacheReference(
        num_layers=cfg.num_hidden_layers,
        num_pages=6,
        page_tokens=cfg.page_tokens,
        num_kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        dtype=torch.float64,
    )
    # Non-contiguous physical pages [4, 1]; untouched pages {0, 2, 3, 5} must stay 0!
    block_table = [4, 1]

    def slots_for_range(start: int, end: int) -> list[int]:
        return [
            block_table[pos // cfg.page_tokens] * cfg.page_tokens + (pos % cfg.page_tokens)
            for pos in range(start, end)
        ]

    # Chunk 1: encoder-only Prefill (positions 0..10), skips lm_head.
    h_chunk1 = model.forward_hidden(
        prompt[0:10],
        torch.arange(0, 10, dtype=torch.long),
        kv_cache=kv_cache,
        block_table=block_table,
        slot_indices=slots_for_range(0, 10),
        total_kv_len=10,
    )
    assert h_chunk1.shape == (10, cfg.hidden_size)

    # Chunk 2: TerminalPrefill (positions 10..19) -> verifies Resume equivalence on last hidden!
    h_chunk2 = model.forward_hidden(
        prompt[10:19],
        torch.arange(10, 19, dtype=torch.long),
        kv_cache=kv_cache,
        block_table=block_table,
        slot_indices=slots_for_range(10, 19),
        total_kv_len=19,
    )
    logits_chunk2_resume = model.project_logits(h_chunk2)
    assert float((logits_chunk2_resume - logits_full[10:19]).abs().max()) < 1e-12

    # Decode steps: positions 19, 20, 21, 22 one token at a time.
    decode_logits: list[torch.Tensor] = []
    for pos in range(19, seq_len):
        step_logits = model.forward(
            prompt[pos : pos + 1],
            torch.tensor([pos], dtype=torch.long),
            kv_cache=kv_cache,
            block_table=block_table,
            slot_indices=slots_for_range(pos, pos + 1),
            total_kv_len=pos + 1,
        )
        decode_logits.append(step_logits)

    stacked_decode = torch.cat(decode_logits, dim=0)
    max_decode_err = float((stacked_decode - logits_full[19:seq_len]).abs().max())
    assert max_decode_err < 1e-12

    # Verify untouched physical pages remain strictly zero.
    for untouched_page in (0, 2, 3, 5):
        assert torch.all(kv_cache.k_pages[:, untouched_page] == 0.0)
        assert torch.all(kv_cache.v_pages[:, untouched_page] == 0.0)


def test_paged_kv_negative_slot_suppresses_write_and_4o6kv_hook() -> None:
    cfg = _tiny_qwen3_config()
    model = make_seeded_qwen3_reference(cfg, seed=77, dtype=torch.float64, max_rope_len=64)

    # Negative slot must never mutate any KV page (PLAN.md §4.D padded-row mask).
    kv = PagedKVCacheReference(
        num_layers=cfg.num_hidden_layers,
        num_pages=2,
        page_tokens=cfg.page_tokens,
        num_kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        dtype=torch.float64,
    )
    dummy = torch.ones((2, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.float64)
    kv.write_slots(0, dummy, dummy, slot_indices=[-1, -99])
    assert torch.all(kv.k_pages == 0.0)
    assert torch.all(kv.v_pages == 0.0)

    # 4o6kv round-trip hook keeps logits finite and closely aligned with exact FP64.
    prompt = torch.tensor([5, 19, 42, 7, 103, 18, 91, 2], dtype=torch.long)
    positions = torch.arange(len(prompt), dtype=torch.long)
    logits_fp64 = model.forward(prompt, positions)

    kv_4o6 = PagedKVCacheReference(
        num_layers=cfg.num_hidden_layers,
        num_pages=2,
        page_tokens=cfg.page_tokens,
        num_kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        dtype=torch.float64,
        kv_quant_hook=kv_roundtrip_4o6,
    )
    logits_4o6 = model.forward(
        prompt,
        positions,
        kv_cache=kv_4o6,
        block_table=[0],
        slot_indices=list(range(len(prompt))),
        total_kv_len=len(prompt),
    )
    assert torch.all(torch.isfinite(logits_4o6))
    cos_sim = torch.nn.functional.cosine_similarity(
        logits_fp64[-1], logits_4o6[-1], dim=0
    ).item()
    assert cos_sim > 0.98
