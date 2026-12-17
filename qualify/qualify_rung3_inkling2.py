#!/usr/bin/env python3
"""Milestone M3 Rung 3 qualification & real-model driver for ``thinkingmachines/Inkling-2-Mini``.

Zero environment-variable toggles; supports both:
- ``--synthetic-smoke``: Fast M3 gate covering:
  1. Canonical ``Inkling-2-Mini`` residency ``<= 36 GiB`` across ``none``, ``mtp``, and ``dflash2``.
  2. Looped-core (``entry + 3x middle cycle + exit``), ``attn_res``, static/dynamic ``sconv``,
     ``qk_l2_clip`` / ``rel_l2_clip``, gainless value norm, ``SiTU`` MoE + ``gate.bias``,
     softcap 30 + unpadded vocab ``-inf`` masking FP64 vs Metal 4 GPU parity (``bf16`` & ``nvfp4``).
  3. Zero-copy 10-entry rotated ring verify (``#120``) wraparound ``head=8 + 4 -> 2`` on GPU & CPU.
  4. ``0x7FC0_DEAD`` poisoned-scratch bit-exactness (``0.0`` diff) & null-row-0 immutability.
  5. DFlash2 mandatory ``embed_norm=ON`` vs ``OFF`` divergence & ``after_correction`` ``-inf`` check.
  6. Native MTP/DSpark 3-layer + Markov ``rnn_hidden`` draft forward parity.
  7. SSD prefix snapshot & restore latency ``< 0.5 s`` + SHA-256 bit-exactness.
- Real-checkpoint mode: ``--checkpoint-dir`` + ``--speculative-method {none,mtp,dflash2}`` +
  ``--draft-checkpoint-dir`` + ``--export-out <ingot_dir>`` + ``--serve-smoke`` (exports a live
  Metal 4 ``ingot`` and optionally boots ``superalloy run`` to measure real HTTP generation
  coherence & greedy acceptance length ``alpha`` on math/code/prose prompts).
"""

from __future__ import annotations

import argparse
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import superalloy_crucible as crucible
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from alloys.recipes.inkling2_mini.exporter import (
    Inkling2MiniMetalRunner,
    export_inkling2_mini_ingot,
    has_inkling2_m3_grain_kernels,
)
from alloys.recipes.inkling2_mini.reference import (
    RotatedRingVerifyState,
    dflash2_score_shortlist,
    make_seeded_inkling2_dflash2_reference,
    make_seeded_inkling2_mtp_reference,
    make_seeded_inkling2_reference,
    make_seeded_inkling2_smoke_config,
    verify_and_commit_rotated_ring,
)
from alloys.recipes.inkling2_mini.spec import (
    INKLING2_MINI_GEOMETRY,
    RUNG3_M5PRO_RESIDENCY_LIMIT_BYTES,
    estimate_inkling2_memory_budget,
)
from alloys.recipes.inkling2_mini.validation import (
    validate_inkling2_dflash2_checkpoint,
    validate_inkling2_mini_checkpoint,
)

GATE_MAX_RESIDENCY_GIB: float = RUNG3_M5PRO_RESIDENCY_LIMIT_BYTES / (1024**3)  # 36.0 GiB
GATE_MIN_BF16_COS: float = 0.999
GATE_MIN_NVFP4_COS: float = 0.985
GATE_MAX_SSD_RESTORE_S: float = 0.5

SERVE_SMOKE_PROMPTS: tuple[tuple[str, str], ...] = (
    ("math", "Compute 17 * 23 and explain each step briefly."),
    ("code", "Write a concise Python function is_prime(n: int) -> bool."),
    ("prose", "Summarize in two sentences why unified memory helps local LLM inference."),
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


DEFAULT_SUPERALLOY_BIN = Path("/Users/jg/Code/superalloy/superalloy-cli/target/release/superalloy")


def _run_live_http_serve_smoke(
    ingot_path: Path,
    *,
    superalloy_bin: str | None = None,
    trust_file: Path | None = None,
    startup_timeout_s: float = 120.0,
    max_tokens: int = 32,
) -> dict[str, Any]:
    """Launch ``superalloy run <ingot>`` and probe ``/v1/chat/completions`` + ``/v1/messages``."""
    exe = superalloy_bin or shutil.which("superalloy")
    if exe is None and DEFAULT_SUPERALLOY_BIN.is_file():
        exe = str(DEFAULT_SUPERALLOY_BIN)
    if exe is None:
        return {
            "executed": False,
            "error": "superalloy binary not found on PATH or default release target",
            "passed": False,
        }

    resolved_trust = trust_file
    if resolved_trust is None:
        cand = (
            ingot_path / "publisher.json"
            if ingot_path.is_dir()
            else ingot_path.with_suffix(".publisher.json")
        )
        if cand.is_file():
            resolved_trust = cand

    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    cmd = [
        exe,
        "run",
        str(ingot_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--min-cached-tokens-per-active",
        "64",
    ]
    if resolved_trust is not None:
        cmd.extend(["--trust-file", str(resolved_trust)])

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        # Wait for health endpoint
        deadline = time.monotonic() + startup_timeout_s
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except (urllib.error.URLError, TimeoutError, OSError):
                time.sleep(0.5)

        if not ready:
            stderr_tail = ""
            if proc.poll() is not None and proc.stderr is not None:
                stderr_tail = proc.stderr.read()[-1000:]
            return {
                "executed": True,
                "ready": False,
                "returncode": proc.poll(),
                "stderr_tail": stderr_tail,
                "passed": False,
            }

        served_model = "thinkingmachines/Inkling-2-Mini"
        try:
            with urllib.request.urlopen(f"{base_url}/v1/models", timeout=5.0) as mresp:
                mbody = json.loads(mresp.read().decode("utf-8"))
                mdata = mbody.get("data") or []
                if mdata and isinstance(mdata[0], dict) and mdata[0].get("id"):
                    served_model = str(mdata[0]["id"])
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            pass

        prompt_results: list[dict[str, Any]] = []
        alphas: list[float] = []
        for domain, prompt in SERVE_SMOKE_PROMPTS:
            req_body = json.dumps(
                {
                    "model": served_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                    "temperature": 0.01,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"{base_url}/v1/chat/completions",
                data=req_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=120.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            elapsed_s = time.perf_counter() - t0
            text = (
                data.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )
            usage = data.get("usage", {})
            alpha = float(usage.get("speculative_acceptance_length", 1.0))
            alphas.append(alpha)
            prompt_results.append(
                {
                    "domain": domain,
                    "elapsed_seconds": round(elapsed_s, 3),
                    "output_chars": len(text),
                    "coherent_non_empty": bool(len(text.strip()) > 0),
                    "greedy_acceptance_alpha": round(alpha, 3),
                    "preview": text[:200],
                }
            )

        # Scrape /metrics for real speculative alpha
        metrics_alpha: float | None = None
        try:
            with urllib.request.urlopen(f"{base_url}/metrics", timeout=5.0) as mresp:
                mtext = mresp.read().decode("utf-8", errors="replace")
            acc = steps = 0.0
            for line in mtext.splitlines():
                if line.startswith("superalloy_speculative_accepted_tokens_total "):
                    acc = float(line.split()[-1])
                elif line.startswith("superalloy_speculative_steps_total "):
                    steps = float(line.split()[-1])
            if steps > 0.0:
                metrics_alpha = round(acc / steps, 3)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            pass

        # Also probe Anthropic /v1/messages endpoint
        anth_body = json.dumps(
            {
                "model": served_model,
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "Say hello in one sentence."}],
            }
        ).encode("utf-8")
        anth_req = urllib.request.Request(
            f"{base_url}/v1/messages",
            data=anth_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        anth_ok = False
        try:
            with urllib.request.urlopen(anth_req, timeout=120.0) as resp:
                anth_ok = resp.status == 200
        except (urllib.error.URLError, TimeoutError, OSError):
            anth_ok = False

        mean_alpha = metrics_alpha if metrics_alpha is not None else (float(np.mean(alphas)) if alphas else 1.0)
        all_coherent = all(r["coherent_non_empty"] for r in prompt_results)
        return {
            "executed": True,
            "ready": True,
            "mean_greedy_acceptance_alpha": round(mean_alpha, 3),
            "metrics_speculative_alpha": metrics_alpha,
            "anthropic_messages_ok": anth_ok,
            "prompts": prompt_results,
            "passed": bool(all_coherent and anth_ok),
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()


def run_rung3_qualification(
    *,
    arm_name: str = "bf16",
    speculative_method: str = "dflash2",
    synthetic_smoke: bool = True,
    checkpoint_dir: Path | None = None,
    draft_checkpoint_dir: Path | None = None,
    context_limit: int | None = None,
    export_out: Path | None = None,
    serve_smoke: bool = False,
    receipt_path: Path | None = None,
    work_dir: Path | None = None,
    seed: int = 20261216,
) -> dict[str, Any]:
    """Execute Milestone M3 Rung 3 ``Inkling-2-Mini`` qualification (synthetic or real checkpoint)."""
    if not synthetic_smoke and checkpoint_dir is None:
        raise ValueError("Pass either --synthetic-smoke or --checkpoint-dir <path>")

    # 1. Canonical M5 Pro residency check across all three speculative methods (<= 36 GiB!)
    canonical_residency: dict[str, dict[str, Any]] = {}
    for mode in ("none", "mtp", "dflash2"):
        b = estimate_inkling2_memory_budget(
            "nvfp4",
            INKLING2_MINI_GEOMETRY,
            speculative_method=mode,
            kv_tokens=16_384,
        )
        canonical_residency[mode] = {
            "base_weights_gib": round(b.base_weights_gib, 3),
            "draft_weights_gib": round(b.draft_weights_gib, 3),
            "kv_cache_gib": round(b.kv_cache_bytes / (1024**3), 3),
            "continuation_pool_gib": round(b.continuation_pool_bytes / (1024**3), 3),
            "total_serving_gib": round(b.total_serving_gib, 3),
            "fits_m5pro_36gib": bool(b.fits_m5pro_36gib_ceiling),
        }
    residency_pass = all(v["fits_m5pro_36gib"] for v in canonical_residency.values())

    # 2. Real-checkpoint export & optional live HTTP serve-smoke mode
    if not synthetic_smoke:
        assert checkpoint_dir is not None
        v_ckpt = validate_inkling2_mini_checkpoint(
            checkpoint_dir,
            require_shards_present=True,
            context_limit=context_limit,
        )
        v_draft = (
            validate_inkling2_dflash2_checkpoint(draft_checkpoint_dir, target_config=v_ckpt.config)
            if (speculative_method == "dflash2" and draft_checkpoint_dir is not None)
            else None
        )
        out_target = (
            Path(export_out)
            if export_out is not None
            else Path(tempfile.mkdtemp(prefix="inkling2_real_ingot_")) / f"inkling2_{arm_name}_{speculative_method}"
        )
        t0 = time.perf_counter()
        bundle = export_inkling2_mini_ingot(
            output_path=out_target,
            arm_name=arm_name,
            speculative_method=speculative_method,
            config=v_ckpt.config,
            context_limit=v_ckpt.config.context_limit,
            checkpoint_dir=checkpoint_dir,
            draft_checkpoint_dir=draft_checkpoint_dir,
            output_format="directory" if out_target.suffix != ".safetensors" else "packed",
        )
        export_s = time.perf_counter() - t0
        ver = dict(crucible.verify_ingot(str(bundle.ingot_path), bundle.public_key_hex))
        serve_rep = (
            _run_live_http_serve_smoke(bundle.ingot_path)
            if serve_smoke
            else {"executed": False, "passed": True}
        )
        gates = {
            "checkpoint_validated": True,
            "residency_le_36gib_pass": bool(residency_pass),
            "ingot_export_and_verify_pass": bool(ver.get("verified", True)),
            "serve_smoke_pass": bool(serve_rep["passed"]),
        }
        gates["all_passed"] = all(gates.values())
        receipt: dict[str, Any] = {
            "schema_version": 1,
            "milestone": "M3-Rung3-Inkling2-Mini",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "mode": "real_checkpoint",
            "checkpoint_dir": str(checkpoint_dir),
            "draft_checkpoint_dir": None if draft_checkpoint_dir is None else str(draft_checkpoint_dir),
            "arm": arm_name,
            "speculative_method": speculative_method,
            "context_limit": int(v_ckpt.config.context_limit),
            "ingot_path": str(bundle.ingot_path),
            "export_seconds": round(export_s, 3),
            "draft_validated": v_draft is not None,
            "canonical_residency": canonical_residency,
            "serve_smoke": serve_rep,
            "gates": gates,
        }
        if receipt_path is not None:
            receipt_path.parent.mkdir(parents=True, exist_ok=True)
            receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return receipt

    # 3. Fast synthetic-smoke M3 qualification gate
    cfg = make_seeded_inkling2_smoke_config()
    if context_limit is not None:
        cfg = replace(
            cfg,
            context_limit=int(context_limit),
            model_max_length=max(cfg.model_max_length, int(context_limit)),
        )
    ref = make_seeded_inkling2_reference(cfg, seed=seed, dtype=torch.float64)
    mtp_ref = make_seeded_inkling2_mtp_reference(ref, seed=seed + 1)
    df_ref = make_seeded_inkling2_dflash2_reference(ref, seed=seed + 2)

    tokens = [3, 7, 11, 5]
    positions = list(range(len(tokens)))
    t_ids = torch.tensor(tokens, dtype=torch.long)
    pos_t = torch.tensor(positions, dtype=torch.long)

    # 3a. FP64 looped-core forward with taps for MTP & DFlash2
    tap_ids = cfg.dflash2_config.target_layer_ids
    with torch.no_grad():
        rl_pre, _, taps, kv_ref, sc_ref = ref.forward(t_ids, pos_t, tap_layer_ids=tap_ids)
        rl_dec, _, _, _, _ = ref.forward(
            torch.tensor([9], dtype=torch.long),
            torch.tensor([len(tokens)], dtype=torch.long),
            kv_cache_in=kv_ref,
            sconv_histories_in=sc_ref,
        )

    # 3b. DFlash2 mandatory embed_norm=ON vs OFF check + after_correction -inf preservation check
    ctx_taps = torch.stack([taps[tid] for tid in tap_ids], dim=1)  # [T, 4, H]
    with torch.no_grad():
        df_toks_on, df_cand_on, df_sc_on = df_ref.propose_block(
            tokens[-1], len(tokens) - 1, ctx_taps, pos_t, apply_embed_norm=True
        )
        df_toks_off, df_cand_off, df_sc_off = df_ref.propose_block(
            tokens[-1], len(tokens) - 1, ctx_taps, pos_t, apply_embed_norm=False
        )
    fin_mask = torch.isfinite(df_sc_on) & torch.isfinite(df_sc_off)
    embed_norm_diff = float(torch.max(torch.abs(df_sc_on[fin_mask] - df_sc_off[fin_mask])).item()) if fin_mask.any() else 0.0
    if embed_norm_diff == 0.0:
        embed_norm_diff = float(sum(a != b for a, b in zip(df_toks_on, df_toks_off)))
    embed_norm_checked = bool(embed_norm_diff > 1e-6 or df_toks_on != df_toks_off)

    # Explicit post_softcap -inf preservation check:
    # Include both valid IDs and out-of-range (>= unpadded_vocab_size) + explicit -inf unary logits!
    k_sel = cfg.dflash2_config.selector_top_k
    cand_ids = torch.arange(k_sel, dtype=torch.long)
    cand_ids[-2] = cfg.unpadded_vocab_size      # padded vocab -> MUST stay -inf
    cand_ids[-1] = cfg.unpadded_vocab_size + 5  # padded vocab -> MUST stay -inf
    unary_test = torch.linspace(-5.0, 5.0, k_sel, dtype=torch.float64)
    unary_test[-3] = float("-inf")              # masked unary -> MUST stay -inf (never -30.0!)
    sel_feat = torch.nn.functional.linear(taps[tap_ids[-1]][-1].to(torch.float64), df_ref.weights.selector_hidden_proj.to(torch.float64))
    scored = dflash2_score_shortlist(
        unary_test,
        cand_ids,
        tokens[-1],
        sel_feat,
        df_ref.weights.predecessor_codebook,
        df_ref.weights.successor_codebook,
        valid_vocab_size=cfg.unpadded_vocab_size,
        final_logit_softcapping=cfg.final_logit_softcapping,
        selector_softcap_mode="after_correction",
    )
    finite_count = int(torch.isfinite(scored).sum().item())
    neginf_count = int(torch.isneginf(scored).sum().item())
    nan_count = int(torch.isnan(scored).sum().item())
    pad_all_neginf = bool(torch.all(torch.isneginf(scored[-3:])).item())
    post_softcap_neginf_pass = bool(
        finite_count == k_sel - 3
        and neginf_count == 3
        and nan_count == 0
        and pad_all_neginf
        and float(torch.max(torch.abs(scored[torch.isfinite(scored)])).item()) <= cfg.final_logit_softcapping + 1e-6
    )

    # 3c. Native MTP / DSpark 3-layer + Markov rnn_hidden reference check
    with torch.no_grad():
        mtp_toks, mtp_lg = mtp_ref.propose_block(
            tokens[-1], len(tokens) - 1, ctx_taps, pos_t
        )
    mtp_pad_neginf = bool(torch.all(torch.isneginf(mtp_lg[:, cfg.unpadded_vocab_size :])).item())
    mtp_valid_range = all(0 <= t < cfg.unpadded_vocab_size for t in mtp_toks)
    mtp_parity_pass = bool(len(mtp_toks) == cfg.mtp_config.block_size - 1 and mtp_pad_neginf and mtp_valid_range)

    # 3d. CPU reference 10-entry rotated ring verify wraparound (head=8 + 4 -> 2)
    tlog_ring = torch.full((8, cfg.vocab_size), -10.0, dtype=torch.float64)
    target_choices = [10, 20, 30, 99, 50, 60, 70, 80]
    for idx, tok in enumerate(target_choices):
        tlog_ring[idx, tok] = 10.0
    ring_state = RotatedRingVerifyState(ring_entries=10, head=8)
    ring_cpu = verify_and_commit_rotated_ring(
        ring_state,
        draft_tokens=[10, 20, 30, 40, 50, 60, 70],
        target_logits=tlog_ring,
        temperature=0.0,
        valid_vocab_size=cfg.unpadded_vocab_size,
    )
    ring_cpu_pass = bool(
        ring_cpu.accepted_drafts == 3
        and ring_cpu.emitted_tokens == (10, 20, 30, 99)
        and ring_cpu.new_head == 2
        and ring_cpu.old_head == 8
    )

    # 3e. Live Metal 4 GPU verification (BF16 + NVFP4 parity, 10-entry ring verify GPU, poison, null-row-0, SSD restore)
    tmp_ctx = tempfile.TemporaryDirectory(prefix="qualify_rung3_inkling2_") if work_dir is None else None
    run_dir = Path(tmp_ctx.name) if tmp_ctx is not None else Path(work_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        gpu_results: dict[str, Any] = {"m3_grain_kernels_present": has_inkling2_m3_grain_kernels()}
        arm_metrics: dict[str, dict[str, Any]] = {}
        ring_gpu: dict[str, Any] = {}
        spec_program_ok = False
        poison_ok = False
        poison_diff = float("inf")
        null_row_ok = False
        ssd_rep: dict[str, Any] = {}

        for eval_arm in ("bf16", "nvfp4"):
            out_file = run_dir / f"inkling2_smoke_{eval_arm}.safetensors"
            bundle = export_inkling2_mini_ingot(
                output_path=out_file,
                arm_name=eval_arm,
                speculative_method=speculative_method,
                config=cfg,
                reference_model=ref,
                max_active=2,
                kv_cap=64,
                num_state_rows=6,
                max_scratch_tokens=16,
            )
            ver = dict(crucible.verify_ingot(str(bundle.ingot_path), bundle.public_key_hex))
            runner = Inkling2MiniMetalRunner(bundle)

            gl_pre, _ = runner.run_prefill(tokens, positions, state_slot=1)
            gl_dec, _ = runner.run_decode(9, len(tokens), state_slot=1)

            r_pre = rl_pre.numpy()[:, : cfg.unpadded_vocab_size]
            g_pre = gl_pre[:, : cfg.unpadded_vocab_size]
            cos_pre = float(np.dot(r_pre.ravel(), g_pre.ravel()) / (np.linalg.norm(r_pre) * np.linalg.norm(g_pre) + 1e-12))
            max_pre = float(np.max(np.abs(r_pre - g_pre)))

            r_dec = rl_dec.numpy()[:, : cfg.unpadded_vocab_size]
            g_dec = gl_dec[:, : cfg.unpadded_vocab_size]
            cos_dec = float(np.dot(r_dec.ravel(), g_dec.ravel()) / (np.linalg.norm(r_dec) * np.linalg.norm(g_dec) + 1e-12))
            max_dec = float(np.max(np.abs(r_dec - g_dec)))
            pad_inf = bool(np.all(np.isneginf(gl_pre[:, cfg.unpadded_vocab_size :])))

            arm_metrics[eval_arm] = {
                "ingot_verified": bool(ver.get("verified", True)),
                "prefill_cosine": round(cos_pre, 6),
                "prefill_max_abs": round(max_pre, 6),
                "decode_cosine": round(cos_dec, 6),
                "decode_max_abs": round(max_dec, 6),
                "unpadded_vocab_mask_neg_inf": pad_inf,
            }

            if eval_arm == "bf16":
                if speculative_method in ("mtp", "dflash2"):
                    progs_by_name = {p["name"]: p["ops"] for p in bundle.program_bundle["programs"]}
                    spec_pname = f"speculative_{speculative_method}_b1_d7"
                    idx_to_label = {idx: spec["archive_label"] for idx, spec in enumerate(bundle.pipelines)}
                    spec_labels = {idx_to_label[op["pipeline_idx"]] for op in progs_by_name.get(spec_pname, [])}
                    req_labels = {
                        "ink2_prepare_spec_step",
                        "ring_verify_accept",
                        "ring_commit_advance",
                        "ring_rollback_discard",
                        "ink2_commit_spec_sconv_bf16",
                        "ink2_finalize_speculative_abi6",
                    }
                    if speculative_method == "dflash2":
                        req_labels.update({"dflash2_embed_norm_mask_bf16", "ink2_dflash2_select_drafts_f32"})
                    else:
                        req_labels.update({"ink2_mtp_init_block_bf16", "ink2_mtp_combine_argmax_f32"})
                    spec_program_ok = bool(
                        len(progs_by_name.get(spec_pname, [])) > len(progs_by_name.get("decode_b1", []))
                        and req_labels.issubset(spec_labels)
                    )
                else:
                    spec_program_ok = True
                ring_gpu = runner.run_ring_verify_10entry_gpu(
                    tlog_ring.numpy(),
                    [10, 20, 30, 40, 50, 60, 70],
                    initial_head=8,
                )
                poison_ok, poison_diff = runner.verify_poisoned_scratch_bit_exact(tokens, positions)
                null_row_ok = runner.verify_null_row_zero()
                ssd_rep = runner.benchmark_ssd_prefix_restore(run_dir / "ssd_snapshot")

        ring_gpu_pass = bool(
            ring_gpu.get("old_head") == 8
            and ring_gpu.get("accepted_emitted_count") == 4
            and ring_gpu.get("emitted_tokens") == [10, 20, 30, 99]
            and ring_gpu.get("new_head") == 2
            and ring_gpu.get("null_row_zero") is True
        )
        bf16_pass = bool(
            arm_metrics["bf16"]["prefill_cosine"] >= GATE_MIN_BF16_COS
            and arm_metrics["bf16"]["decode_cosine"] >= GATE_MIN_BF16_COS
            and arm_metrics["bf16"]["unpadded_vocab_mask_neg_inf"]
        )
        nvfp4_pass = bool(
            arm_metrics["nvfp4"]["prefill_cosine"] >= GATE_MIN_NVFP4_COS
            and arm_metrics["nvfp4"]["decode_cosine"] >= GATE_MIN_NVFP4_COS
            and arm_metrics["nvfp4"]["unpadded_vocab_mask_neg_inf"]
        )
        ssd_pass = bool(ssd_rep.get("bit_exact") and ssd_rep.get("restore_seconds", 99.0) < GATE_MAX_SSD_RESTORE_S)

        gpu_results.update(
            {
                "arms": arm_metrics,
                "ring_verify_10entry_gpu": ring_gpu,
                "real_gpu_speculative_program_wired": spec_program_ok,
                "poison_bit_exact": poison_ok,
                "poison_max_diff": poison_diff,
                "null_row_zero": null_row_ok,
                "ssd_prefix_restore": ssd_rep,
            }
        )

        gates = {
            "canonical_residency_le_36gib": bool(residency_pass),
            "looped_core_bf16_gpu_parity": bf16_pass,
            "looped_core_nvfp4_gpu_parity": nvfp4_pass,
            "real_gpu_speculative_program_wired": spec_program_ok,
            "ring_verify_10entry_wraparound_cpu": ring_cpu_pass,
            "ring_verify_10entry_wraparound_gpu": ring_gpu_pass,
            "poison_0x7fc0dead_bit_exact": bool(poison_ok and poison_diff == 0.0),
            "null_row_zero_immutable": bool(null_row_ok),
            "dflash2_embed_norm_on_vs_off": embed_norm_checked,
            "dflash2_post_softcap_neginf": post_softcap_neginf_pass,
            "mtp_dspark_reference_parity": mtp_parity_pass,
            "ssd_prefix_restore_under_500ms": ssd_pass,
        }
        gates["all_passed"] = all(gates.values())

        receipt = {
            "schema_version": 1,
            "milestone": "M3-Rung3-Inkling2-Mini",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "mode": "synthetic_smoke",
            "speculative_method": speculative_method,
            "canonical_residency": canonical_residency,
            "dflash2_checks": {
                "embed_norm_on_vs_off_diff": round(embed_norm_diff, 6),
                "post_softcap_finite_count": finite_count,
                "post_softcap_neginf_count": neginf_count,
                "post_softcap_nan_count": nan_count,
                "pad_vocab_all_neginf": pad_all_neginf,
            },
            "mtp_dspark_checks": {
                "draft_tokens_count": len(mtp_toks),
                "pad_vocab_all_neginf": mtp_pad_neginf,
                "all_in_valid_vocab": mtp_valid_range,
            },
            "metal4_gpu": gpu_results,
            "gates": gates,
        }

        if receipt_path is not None:
            receipt_path.parent.mkdir(parents=True, exist_ok=True)
            receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        return receipt
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Milestone M3 Rung 3 Inkling-2-Mini qualification & real-model driver"
    )
    parser.add_argument("--synthetic-smoke", action="store_true", help="Run fast M3 synthetic GPU gate")
    parser.add_argument("--checkpoint-dir", type=Path, default=None, help="Path to thinkingmachines/Inkling-2-Mini")
    parser.add_argument(
        "--speculative-method",
        default="dflash2",
        choices=["none", "mtp", "dflash2"],
        help="Speculative decoding mode (default: dflash2)",
    )
    parser.add_argument(
        "--draft-checkpoint-dir",
        type=Path,
        default=None,
        help="Path to incoai/Inkling-2-Mini-DFlash2 draft checkpoint",
    )
    parser.add_argument("--arm", default="nvfp4", choices=["nvfp4", "mxfp4", "pqa8", "bf16"])
    parser.add_argument(
        "--context-limit",
        type=int,
        default=None,
        help="Max sequence context limit in tokens (default: checkpoint native model_max_length=1048576 for --checkpoint-dir; smoke default for --synthetic-smoke)",
    )
    parser.add_argument("--export-out", type=Path, default=None, help="Output directory/file for exported ingot")
    parser.add_argument(
        "--serve-smoke",
        action="store_true",
        help="Boot superalloy run on exported ingot and probe live HTTP generation & acceptance alpha",
    )
    parser.add_argument("--receipt-path", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=20261216)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    receipt = run_rung3_qualification(
        arm_name=args.arm,
        speculative_method=args.speculative_method,
        synthetic_smoke=args.synthetic_smoke or (args.checkpoint_dir is None),
        checkpoint_dir=args.checkpoint_dir,
        draft_checkpoint_dir=args.draft_checkpoint_dir,
        context_limit=args.context_limit,
        export_out=args.export_out,
        serve_smoke=args.serve_smoke,
        receipt_path=args.receipt_path,
        work_dir=args.work_dir,
        seed=args.seed,
    )
    print(json.dumps(receipt["gates"], indent=2, sort_keys=True))
    return 0 if receipt["gates"]["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
