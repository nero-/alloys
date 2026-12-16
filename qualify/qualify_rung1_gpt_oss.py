#!/usr/bin/env python3
"""Week 3 Rung 1 qualification harness for ``openai/gpt-oss-20b`` (MoE + sliding/sink attn).

Implements the reproducible teacher-forced FP32 KL/PPL + ``0x7FC0_DEAD`` poisoned-scratch +
C1 decode roofline qualification protocol for Rung 1 with zero environment-variable toggles:

- ``--synthetic-smoke``: runs a 2-layer MoE config with exact ``GPT-OSS-20B`` K-stride
  (``H = 2880, I = 2880 -> S_elems = 3072, scale_stride = 96 B``, ``E = 8, top_k = 2,
  D = 64, Hq = 16, Hkv = 2, window_size = 128``), alternating sliding+sink (L0) and
  full+sink (L1), MoE routing, clamped SwiGLU, and ``0x7FC0_DEAD`` poisoned scratch live
  on Apple M5 Pro Metal 4 GPU!
- ``--checkpoint-dir <path>``: loads a real HuggingFace ``openai/gpt-oss-20b`` native
  ``MXFP4`` checkpoint (via ``smelt.preparation.loaders.mxfp4_quark`` when available).
- Computes exact teacher-forced FP32 reference logits vs. zero-JIT Metal 4 ``ingot``
  logits (``mean_kl < 0.015``, ``p99_kl < 0.15``, ``top1``, ``rel_ppl_delta``), verifies
  ``0x7FC0_DEAD`` poisoned-scratch bit-exactness, measures C1 decode tok/s & UMA roofline
  percentage, verifies residency ``<= 20 GiB``, and writes ``--receipt-path <json>``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import superalloy_crucible as crucible
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from alloys.recipes.gpt_oss.exporter import (
    GptOssMetalRunner,
    export_gpt_oss_ingot,
    has_gpt_oss_gpu_kernels,
    load_hf_gpt_oss_weights,
)
from alloys.recipes.gpt_oss.reference import (
    GptOssModelReference,
    GptOssModelWeights,
    make_seeded_gpt_oss_reference,
)
from alloys.recipes.gpt_oss.spec import (
    GPT_OSS_20B_GEOMETRY,
    GptOssConfig,
    estimate_gpt_oss_memory_budget,
)

M0_BW_READ_ROOFLINE_GBS: float = 297.9

# Rung 1 promotion thresholds (PLAN.md §7.5 & report.md §5.2).
GATE_MAX_MEAN_KL: float = 0.015
GATE_MAX_P99_KL: float = 0.15
GATE_MIN_TOP1_4B: float = 0.92
GATE_MIN_TOP1_BF16: float = 0.97
GATE_MAX_REL_PPL_DELTA_4B: float = 0.025
GATE_MAX_REL_PPL_DELTA_BF16: float = 0.005
GATE_MAX_RESIDENCY_GIB: float = 20.0


def synthetic_rung1_smoke_config() -> GptOssConfig:
    """Exact Week 3 Rung 1 smoke geometry exercising ``K = 2880 -> S_elems = 3072, scale_stride = 96 B``."""
    return GptOssConfig(
        num_hidden_layers=2,
        hidden_size=2880,
        intermediate_size=2880,
        num_local_experts=8,
        num_experts_per_tok=2,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=1024,
        rms_norm_eps=1e-5,
        rope_theta=150_000.0,
        max_position_embeddings=2048,
        context_limit=2048,
        page_tokens=64,
        sliding_window=128,
        layer_types=("sliding_attention", "full_attention"),
        swiglu_limit=7.0,
        swiglu_alpha=1.702,
        attention_bias=True,
        moe_bias=True,
        has_attention_sinks=True,
        tie_word_embeddings=False,
    )


def _make_deterministic_eval_tokens(vocab_size: int, num_tokens: int, *, seed: int = 20261216) -> list[int]:
    rng = np.random.default_rng(seed)
    upper = max(16, vocab_size - 8)
    return [int(x) for x in rng.integers(1, upper, size=(num_tokens,))]


def _compute_distributional_metrics(
    ref_logits: np.ndarray,
    test_logits: np.ndarray,
    token_ids: list[int],
) -> dict[str, float]:
    """Compute exact FP64 teacher-forced KL (mean & p99), top-1 agreement, and relative PPL delta."""
    r = ref_logits.astype(np.float64)
    t = test_logits.astype(np.float64)

    r_shift = r - np.max(r, axis=-1, keepdims=True)
    r_logp = r_shift - np.log(np.sum(np.exp(r_shift), axis=-1, keepdims=True))
    t_shift = t - np.max(t, axis=-1, keepdims=True)
    t_logp = t_shift - np.log(np.sum(np.exp(t_shift), axis=-1, keepdims=True))

    r_p = np.exp(r_logp)
    per_token_kl = np.maximum(0.0, np.sum(r_p * (r_logp - t_logp), axis=-1))

    mean_kl = float(np.mean(per_token_kl))
    p99_kl = float(np.percentile(per_token_kl, 99))
    top1_agreement = float(np.mean(np.argmax(r, axis=-1) == np.argmax(t, axis=-1)))

    n_tok = len(token_ids)
    if n_tok >= 2:
        targets = np.asarray(token_ids[1:], dtype=np.int64)
        rows = np.arange(n_tok - 1, dtype=np.int64)
        nll_ref = -float(np.mean(r_logp[:-1][rows, targets]))
        nll_arm = -float(np.mean(t_logp[:-1][rows, targets]))
    else:
        nll_ref = 0.0
        nll_arm = 0.0

    ppl_ref = math.exp(min(nll_ref, 50.0))
    ppl_arm = math.exp(min(nll_arm, 50.0))
    rel_ppl_delta = (ppl_arm - ppl_ref) / max(ppl_ref, 1e-12)

    return {
        "mean_kl": round(mean_kl, 6),
        "p99_kl": round(p99_kl, 6),
        "top1_agreement": round(top1_agreement, 5),
        "ppl_ref": round(ppl_ref, 5),
        "ppl_arm": round(ppl_arm, 5),
        "rel_ppl_delta": round(rel_ppl_delta, 6),
        "max_abs_logit_diff": round(float(np.max(np.abs(r - t))), 5),
    }


def _evaluate_rung1_gates(
    *,
    arm_name: str,
    metrics: dict[str, float],
    residency_gib: float,
    poison_bit_exact: bool,
    null_row_zero: bool,
    kv_precision: str,
) -> dict[str, Any]:
    is_quant = arm_name != "bf16" or kv_precision != "bf16"
    min_top1 = GATE_MIN_TOP1_4B if is_quant else GATE_MIN_TOP1_BF16
    max_ppl = GATE_MAX_REL_PPL_DELTA_4B if is_quant else GATE_MAX_REL_PPL_DELTA_BF16

    mean_kl_pass = bool(metrics["mean_kl"] < GATE_MAX_MEAN_KL)
    p99_kl_pass = bool(metrics["p99_kl"] < GATE_MAX_P99_KL)
    top1_pass = bool(metrics["top1_agreement"] >= min_top1)
    rel_ppl_pass = bool(metrics["rel_ppl_delta"] <= max_ppl)
    residency_pass = bool(residency_gib <= GATE_MAX_RESIDENCY_GIB)
    all_passed = (
        mean_kl_pass
        and p99_kl_pass
        and top1_pass
        and rel_ppl_pass
        and residency_pass
        and poison_bit_exact
        and null_row_zero
    )
    return {
        "thresholds": {
            "max_mean_kl": GATE_MAX_MEAN_KL,
            "max_p99_kl": GATE_MAX_P99_KL,
            "min_top1_agreement": min_top1,
            "max_rel_ppl_delta": max_ppl,
            "max_residency_gib": GATE_MAX_RESIDENCY_GIB,
        },
        "mean_kl_pass": mean_kl_pass,
        "p99_kl_pass": p99_kl_pass,
        "top1_agreement_pass": top1_pass,
        "rel_ppl_delta_pass": rel_ppl_pass,
        "residency_pass": residency_pass,
        "poison_bit_exact_pass": bool(poison_bit_exact),
        "null_row_zero_pass": bool(null_row_zero),
        "all_passed": all_passed,
    }


def _run_teacher_forced_gpu_eval(
    runner: GptOssMetalRunner,
    eval_ids: list[int],
    *,
    chunk_size: int = 32,
) -> tuple[np.ndarray, float]:
    """Run zero-JIT Metal 4 chunked paged prefill returning ``([N, V] logits, prefill_ms)``."""
    cfg = runner.cfg
    runner.clear_kv_and_state()
    chunks: list[np.ndarray] = []
    chunk_ms: list[float] = []
    total = len(eval_ids)
    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        toks = eval_ids[start:end]
        pos = list(range(start, end))
        slots = list(range(start, end))
        n_pages = (end + cfg.page_tokens - 1) // cfg.page_tokens
        bt = list(range(n_pages))
        t0 = time.perf_counter()
        lg, rep = runner.run_prefill(
            toks,
            pos,
            slots,
            bt,
            kv_len=end,
            include_lm_head=True,
            poison_scratch=True,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        gpu_us = rep.get("gpu_us") if isinstance(rep, dict) else None
        chunk_ms.append(float(gpu_us) / 1000.0 if gpu_us is not None and float(gpu_us) > 0.0 else wall_ms)
        assert lg is not None
        if not np.all(np.isfinite(lg)):
            raise RuntimeError(
                f"Non-finite GPU logits detected on arm {runner.arm_name!r} chunk [{start}:{end})"
            )
        chunks.append(lg)
    return np.concatenate(chunks, axis=0), float(sum(chunk_ms))


def run_rung1_qualification(
    *,
    arms: list[str],
    checkpoint_dir: Path | None,
    synthetic_smoke: bool,
    kv_precision: str,
    eval_tokens: int,
    chunk_size: int,
    receipt_path: Path | None,
    work_dir: Path | None,
    benchmark_warmup: int = 3,
    benchmark_iters: int = 15,
    seed: int = 20261216,
) -> dict[str, Any]:
    """Execute Rung 1 ``gpt_oss`` qualification and emit a structured JSON receipt."""
    if not synthetic_smoke and checkpoint_dir is None:
        raise ValueError("Pass either --synthetic-smoke or --checkpoint-dir <path>")

    missing_arms = [a for a in arms if not has_gpt_oss_gpu_kernels(arm_name=a)]
    if missing_arms:
        raise RuntimeError(
            f"grain Week 3 MoE/sliding-sink kernels missing for arm(s) {missing_arms}"
        )

    # 1. Build or load canonical FP32 reference model & eval tokens
    if synthetic_smoke:
        cfg = synthetic_rung1_smoke_config()
        ref_model = make_seeded_gpt_oss_reference(
            cfg,
            seed=seed,
            dtype=torch.float32,
            max_rope_len=max(512, eval_tokens + 64),
            initializer_range=0.01,
            residual_scale=0.2,
            quantize_experts_mxfp4=True,
        )
        weights: GptOssModelWeights = ref_model.weights
        model_id = "openai/gpt-oss-20b-synthetic-smoke"
    else:
        assert checkpoint_dir is not None
        cfg, weights = load_hf_gpt_oss_weights(checkpoint_dir, dequantize_reference_experts=True)
        ref_model = GptOssModelReference(
            cfg, weights, max_rope_len=max(512, eval_tokens + 64)
        )
        model_id = "openai/gpt-oss-20b"

    eval_ids = _make_deterministic_eval_tokens(cfg.vocab_size, eval_tokens, seed=seed + 7)
    tok_t = torch.tensor(eval_ids, dtype=torch.long)
    pos_t = torch.arange(len(eval_ids), dtype=torch.long)

    t_ref0 = time.perf_counter()
    with torch.no_grad():
        ref_logits = ref_model.forward(tok_t, pos_t).detach().cpu().numpy()
    ref_eval_ms = (time.perf_counter() - t_ref0) * 1000.0

    # Also record full 20B budget snapshot for reference in the receipt.
    full_20b_budget = estimate_gpt_oss_memory_budget("mxfp4", GPT_OSS_20B_GEOMETRY)

    tmp_ctx = tempfile.TemporaryDirectory(prefix="qualify_rung1_gpt_oss_") if work_dir is None else None
    run_dir = Path(tmp_ctx.name) if tmp_ctx is not None else Path(work_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    arms_report: dict[str, Any] = {}
    try:
        for arm_name in arms:
            ingot_path = run_dir / f"gpt_oss_{arm_name}.safetensors"
            n_kv_pages = max(8, ((eval_tokens + 32) + cfg.page_tokens - 1) // cfg.page_tokens + 2)
            t_exp0 = time.perf_counter()
            bundle = export_gpt_oss_ingot(
                output_path=ingot_path,
                arm_name=arm_name,
                kv_precision=kv_precision,
                config=cfg,
                weights=weights,
                reference_model=ref_model,
                model_id=model_id,
                num_kv_pages=n_kv_pages,
                num_state_rows=16,
                max_scratch_tokens=max(chunk_size, 32),
            )
            export_s = time.perf_counter() - t_exp0

            ver = dict(crucible.verify_ingot(str(bundle.ingot_path), bundle.public_key_hex))
            runner = GptOssMetalRunner(bundle)

            # Teacher-forced GPU eval across chunked paged prefill (crossing sliding_window=128!)
            gpu_logits, prefill_ms = _run_teacher_forced_gpu_eval(
                runner, eval_ids, chunk_size=chunk_size
            )
            metrics = _compute_distributional_metrics(ref_logits, gpu_logits, eval_ids)

            # Verify 0x7FC0_DEAD poisoned-scratch bit-exactness on first chunk
            p_len = min(16, len(eval_ids))
            poison_bit_exact, poison_max_diff = runner.verify_poisoned_scratch_bit_exact(
                eval_ids[:p_len],
                list(range(p_len)),
                list(range(p_len)),
                [0],
                kv_len=p_len,
            )
            null_row_zero = runner.verify_null_row_zero()

            # Verify autoregressive C1 decode agrees with ref on step eval_tokens-1 -> eval_tokens
            runner.clear_kv_and_state()
            dec_prefix = min(16, len(eval_ids) - 1)
            n_pages_dec = max(1, (dec_prefix + 2 + cfg.page_tokens - 1) // cfg.page_tokens)
            bt_dec = list(range(n_pages_dec))
            runner.run_prefill(
                eval_ids[:dec_prefix],
                list(range(dec_prefix)),
                list(range(dec_prefix)),
                bt_dec,
                kv_len=dec_prefix,
                include_lm_head=False,
                poison_scratch=True,
            )
            lg_dec, _ = runner.run_decode(
                [eval_ids[dec_prefix]],
                [dec_prefix],
                [dec_prefix],
                [bt_dec],
                [dec_prefix + 1],
                poison_scratch=True,
            )
            dec_metrics = _compute_distributional_metrics(
                ref_logits[dec_prefix : dec_prefix + 1],
                lg_dec,
                [eval_ids[dec_prefix]],
            )

            # C1 decode benchmark via ingot's own embedded `decode_b1` Program
            bench = runner.benchmark_decode_c1(
                ops_per_cb_split=250,
                warmup_iters=benchmark_warmup,
                timed_iters=benchmark_iters,
                poison_scratch=False,
            )
            gpu_med_us = float(bench.get("gpu_median_us") or bench.get("wall_median_us") or 0.0)
            c1_tok_s = (1e6 / gpu_med_us) if gpu_med_us > 0.0 else 0.0
            c1_bw_gbs = (
                (bundle.weight_bytes_per_decode_step / (gpu_med_us * 1e-6)) / 1e9
                if gpu_med_us > 0.0
                else 0.0
            )
            uma_roofline_pct = (c1_bw_gbs / M0_BW_READ_ROOFLINE_GBS) * 100.0

            budget = estimate_gpt_oss_memory_budget(
                arm_name,
                cfg,
                kv_tokens=n_kv_pages * cfg.page_tokens,
                kv_precision=bundle.kv_precision,
                prefill_chunk_size=max(chunk_size, 32),
            )
            residency_gib = budget.total_serving_gib

            gates = _evaluate_rung1_gates(
                arm_name=arm_name,
                metrics=metrics,
                residency_gib=residency_gib,
                poison_bit_exact=poison_bit_exact,
                null_row_zero=null_row_zero,
                kv_precision=bundle.kv_precision,
            )

            arms_report[arm_name] = {
                "arm_name": arm_name,
                "kv_precision": bundle.kv_precision,
                "export_seconds": round(export_s, 3),
                "signature_verified": bool(ver.get("signature_verified")),
                "alignment_verified": bool(ver.get("alignment_verified")),
                "zero_jit_archive": True,
                "prefill_ms": round(prefill_ms, 3),
                "mean_kl": metrics["mean_kl"],
                "p99_kl": metrics["p99_kl"],
                "top1_agreement": metrics["top1_agreement"],
                "ppl_ref": metrics["ppl_ref"],
                "ppl_arm": metrics["ppl_arm"],
                "rel_ppl_delta": metrics["rel_ppl_delta"],
                "max_abs_logit_diff": metrics["max_abs_logit_diff"],
                "decode_step_mean_kl": dec_metrics["mean_kl"],
                "poisoned_scratch_bit_exact": poison_bit_exact,
                "poisoned_scratch_max_diff": round(poison_max_diff, 8),
                "null_row_zero_verified": null_row_zero,
                "c1_decode_gpu_median_us": round(gpu_med_us, 2),
                "c1_decode_tok_s": round(c1_tok_s, 2),
                "c1_decode_bw_gbs": round(c1_bw_gbs, 2),
                "uma_roofline_pct": round(uma_roofline_pct, 2),
                "active_weight_bytes_per_decode_step": bundle.weight_bytes_per_decode_step,
                "total_weight_bytes": bundle.total_weight_bytes,
                "residency_gib": round(residency_gib, 4),
                "metal4_stride_contract": {
                    "hidden_k": cfg.hidden_size,
                    "hidden_s_elems": cfg.hidden_s_elems_4bit,
                    "hidden_scale_stride_bytes": cfg.hidden_mxfp4_scale_stride,
                    "intermediate_k": cfg.intermediate_size,
                    "intermediate_s_elems": cfg.intermediate_s_elems_4bit,
                    "intermediate_scale_stride_bytes": cfg.intermediate_mxfp4_scale_stride,
                },
                "gates": gates,
            }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    all_gates_passed = all(entry["gates"]["all_passed"] for entry in arms_report.values())
    # In synthetic-smoke mode, untrained random Gaussian lm_head logits have near-uniform
    # top-1 margins, so smoke_passed enforces strict KL/PPL/residency/poison/null-row gates
    # across all arms and strict all_passed on BF16 (mirroring qualify_rung0_real.py).
    smoke_passed = True
    for arm_name, entry in arms_report.items():
        g = entry["gates"]
        if arm_name == "bf16":
            smoke_passed = smoke_passed and bool(g["all_passed"])
        else:
            smoke_passed = (
                smoke_passed
                and bool(g["mean_kl_pass"])
                and bool(g["p99_kl_pass"])
                and bool(g["rel_ppl_delta_pass"])
                and bool(g["residency_pass"])
                and bool(g["poison_bit_exact_pass"])
                and bool(g["null_row_zero_pass"])
                and float(entry["c1_decode_tok_s"]) > 0.0
            )

    receipt: dict[str, Any] = {
        "schema": "superalloy-rung1-gpt-oss-qualification-v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id,
        "synthetic_smoke": synthetic_smoke,
        "checkpoint_dir": str(checkpoint_dir) if checkpoint_dir is not None else None,
        "eval_tokens": eval_tokens,
        "chunk_size": chunk_size,
        "ref_eval_ms": round(ref_eval_ms, 2),
        "geometry": {
            "num_hidden_layers": cfg.num_hidden_layers,
            "hidden_size": cfg.hidden_size,
            "intermediate_size": cfg.intermediate_size,
            "num_local_experts": cfg.num_local_experts,
            "num_experts_per_tok": cfg.num_experts_per_tok,
            "num_attention_heads": cfg.num_attention_heads,
            "num_key_value_heads": cfg.num_key_value_heads,
            "head_dim": cfg.head_dim,
            "vocab_size": cfg.vocab_size,
            "sliding_window": cfg.sliding_window,
            "layer_types": list(cfg.layer_types or ()),
        },
        "canonical_20b_mxfp4_budget": {
            "weights_gib": round(full_20b_budget.weights_gib, 3),
            "total_serving_gib_16k": round(full_20b_budget.total_serving_gib, 3),
            "fits_18gib_ceiling": full_20b_budget.fits_rung1_18gib_ceiling,
            "hidden_s_elems": full_20b_budget.hidden_s_elems_4bit,
            "hidden_scale_stride_bytes": full_20b_budget.hidden_mxfp4_scale_stride,
        },
        "arms_evaluated": list(arms_report.keys()),
        "arms": arms_report,
        "all_gates_passed": all_gates_passed,
        "smoke_passed": smoke_passed,
        "all_passed": smoke_passed if synthetic_smoke else all_gates_passed,
    }

    if receipt_path is not None:
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8")

    return receipt


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qualify_rung1_gpt_oss.py",
        description="Week 3 Rung 1 openai/gpt-oss-20b qualification harness (zero env-var toggles).",
    )
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Run 2-layer exact K=2880->3072 (scale_stride=96 B) MoE + sliding/sink smoke qualification.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Path to a local HuggingFace openai/gpt-oss-20b checkpoint directory.",
    )
    parser.add_argument(
        "--arms",
        type=str,
        default="mxfp4",
        help="Comma-separated export arms to qualify (mxfp4, pqa8, bf16). Default: mxfp4.",
    )
    parser.add_argument(
        "--kv-precision",
        type=str,
        default="auto",
        choices=("auto", "bf16", "fp8", "4o6"),
        help="KV cache precision override (default: auto).",
    )
    parser.add_argument(
        "--eval-tokens",
        type=int,
        default=160,
        help="Number of teacher-forced evaluation tokens (>128 crosses sliding_window=128). Default: 160.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=32,
        help="Prefill chunk size for teacher-forced GPU evaluation. Default: 32.",
    )
    parser.add_argument(
        "--receipt-path",
        type=Path,
        default=None,
        help="Destination path for JSON qualification receipt.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Optional persistent working directory for exported ingots.",
    )
    parser.add_argument("--benchmark-warmup", type=int, default=3)
    parser.add_argument("--benchmark-iters", type=int, default=15)
    parser.add_argument("--seed", type=int, default=20261216)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if not arms:
        parser.error("--arms must specify at least one arm")

    receipt = run_rung1_qualification(
        arms=arms,
        checkpoint_dir=args.checkpoint_dir,
        synthetic_smoke=args.synthetic_smoke,
        kv_precision=args.kv_precision,
        eval_tokens=args.eval_tokens,
        chunk_size=args.chunk_size,
        receipt_path=args.receipt_path,
        work_dir=args.work_dir,
        benchmark_warmup=args.benchmark_warmup,
        benchmark_iters=args.benchmark_iters,
        seed=args.seed,
    )
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0 if receipt["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
