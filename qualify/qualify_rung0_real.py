#!/usr/bin/env python3
"""Week 1 Rung 0 real-checkpoint qualification harness (`Qwen3-1.7B` / `Qwen3-4B`).

Implements the reproducible teacher-forced FP32 KL/PPL + live serving qualification
protocol from ``research/mac-quantization-strategy/report.md`` §5.2 with zero
environment-variable toggles and zero network dataset fetches:

- Supports local HuggingFace checkpoints (``--checkpoint-dir``), explicit HF Hub
  download (``--model-id Qwen/Qwen3-1.7B --download --download-dir ...``), or a
  fast 2-layer seeded parity mode (``--synthetic-smoke``) for unit tests.
- Evaluates any requested subset of arms (``bf16``, ``w8a8_int8``, ``mxfp4``,
  ``qa8``, ``pqa8``) over a deterministic built-in mixed corpus (technical prose +
  Python/Rust code + arithmetic reasoning).
- Compares exact PyTorch FP32 reference logits on the exact source checkpoint
  against zero-JIT Metal 4 ``ingot`` replay logits (chunked paged prefill +
  poisoned ``0x7FC0_DEAD`` scratch) and measures C1 decode throughput, residency,
  and real sample generation.
- Optionally runs ``--serve-smoke`` against the release ``superalloy`` Rust binary
  (verifying ``/health``, ``/v1/models``, ``/v1/chat/completions``, ``<= 8 GiB``
  residency, zero ``libpython`` linkage, and clean ``SIGTERM`` exit code ``0``).
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import superalloy_crucible as crucible
import torch

# Ensure repo root is importable when invoked as `python qualify/qualify_rung0_real.py`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from alloys.recipes.qwen3_dense.exporter import (
    ExportedStage0Bundle,
    Stage0MetalRunner,
    export_stage0_ingot,
    load_external_qwen3_weights,
    load_hf_frontend_assets,
    load_hf_qwen3_weights,
)
from alloys.recipes.qwen3_dense.spec import (
    QWEN3_DENSE_RECIPE,
    Qwen3DenseConfig,
    estimate_qwen3_memory_budget,
)
from alloys.reference.qwen3_dense import (
    Qwen3ModelReference,
    Qwen3ModelWeights,
    make_seeded_qwen3_reference,
)

DEFAULT_SUPERALLOY_BIN = Path("/Users/jg/Code/superalloy/superalloy-cli/target/release/superalloy")
DEFAULT_DOWNLOAD_DIR = Path("/tmp/superalloy_hf_cache")
M0_BW_READ_ROOFLINE_GBS = 297.9

# Section 5.2 automated promotion thresholds (report.md §5.2).
GATE_MAX_MEAN_KL: float = 0.015
GATE_MAX_P99_KL: float = 0.15
GATE_MIN_TOP1_4B: float = 0.92
GATE_MIN_TOP1_8B: float = 0.97
GATE_MAX_REL_PPL_DELTA_4B: float = 0.025
GATE_MAX_REL_PPL_DELTA_8B: float = 0.005
GATE_MAX_RESIDENCY_GIB: float = 8.0


class ShootoutArmSpec(NamedTuple):
    """Single candidate arm in the Week 2 ``report.md §5.2`` shootout matrix."""

    label: str
    arm_name: str
    kv_precision: str
    calibration_preset: str | None = None
    is_negative_control: bool = False


# Week 2 Rung 0 Shootout Arms (report.md §5.2: A0..A6; A7 is Qwen4-35B-A3B NVFP4 QAD in Week 4).
WEEK2_SHOOTOUT_ARMS: tuple[ShootoutArmSpec, ...] = (
    ShootoutArmSpec("A0_bf16", "bf16", "bf16", None, False),
    ShootoutArmSpec("A1_int8_cal", "w8a8_int8", "4o6", "superalloy-int8", False),
    ShootoutArmSpec("A2_mxfp8_ctrl", "mxfp8", "fp8", None, True),
    ShootoutArmSpec("A3_mxfp4_rtn", "mxfp4", "4o6", None, False),
    ShootoutArmSpec("A4_mxfp4_cal", "mxfp4", "4o6", "superalloy-mxfp4", False),
    ShootoutArmSpec("A5_qa8_rtn", "qa8", "4o6", None, False),
    ShootoutArmSpec("A6_pqa8_cal", "pqa8", "4o6", "superalloy-w4a8", False),
)

_AUTO_CALIBRATION_BY_ARM: dict[str, str | None] = {
    "bf16": None,
    "w8a8_int8": "superalloy-int8",
    "mxfp8": None,
    "mxfp4": "superalloy-mxfp4",
    "qa8": None,
    "pqa8": "superalloy-w4a8",
}


def _resolve_calibration_preset(arm_name: str, calibration_preset: str) -> str | None:
    key = calibration_preset.strip().lower()
    if key in ("none", "", "rtn"):
        return None
    if key == "auto":
        return _AUTO_CALIBRATION_BY_ARM.get(arm_name)
    return key


def format_comparison_markdown(arms_report: dict[str, Any]) -> str:
    """Render a clean Markdown comparison table for all evaluated arms."""
    header = (
        "| arm | kv | cal | mean_kl | p99_kl | top1 | rel_ppl | "
        "c1_tok_s | prefill_ms | res_gib | gate |"
    )
    sep = "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|"
    rows = [header, sep]
    for label, entry in arms_report.items():
        kv = str(entry.get("kv_precision", "auto"))
        cal = str(entry.get("calibration_preset") or "rtn")
        gate = "PASS" if entry["gates"]["all_passed"] else "FAIL"
        if entry.get("is_negative_control"):
            gate = f"{gate} (ctrl)"
        rows.append(
            f"| {label} | {kv} | {cal} | "
            f"{entry['mean_kl']:.6f} | {entry['p99_kl']:.6f} | "
            f"{entry['top1_agreement']:.4f} | {entry['rel_ppl_delta']:+.5f} | "
            f"{entry['c1_decode_tok_s']:.1f} | {entry.get('prefill_ms', 0.0):.2f} | "
            f"{entry['residency_gib']:.3f} | {gate} |"
        )
    return "\n".join(rows)

# Deterministic built-in mixed corpus: technical prose + Python/Rust code + arithmetic reasoning.
# Zero network dataset fetch required.
MIXED_QUALIFICATION_CORPUS: str = """\
# Section 1: Technical Prose — Unified Memory & Materials-Engineered Inference

Modern Apple silicon unified memory architectures eliminate the discrete PCIe bottleneck
between host scheduling state and GPU execution buffers. When every weight matrix, KV cache
page plane, and continuation row resides in 16 KiB page-aligned unified memory, an inference
engine can map signed safetensors payloads directly without redundant host-to-device copies.
During single-stream autoregressive decode, arithmetic intensity drops to roughly two floating
point operations per weight element, making memory bandwidth the sole governing roofline.
Compressing linear projections from sixteen bits to four bits cuts DRAM traffic by nearly four
times while preserving numerical stability on sensitive layers such as norms, key and value
projections, and the output vocabulary projection.

During prefill and batched verification, however, matrix-matrix multiplication crosses the
compute ridge point. On Apple10 Neural Accelerators, unbroken long-K signed int8 multiply-add
reaches twice the throughput of bfloat16, whereas short inner-loop floating-point partial-sum
flushes stall the pipeline. Two-level progressive quantization resolves this tension by mapping
each output channel into a protective signed eight-bit integer interval [-119, 119] and packing
per-group four-bit unsigned codes alongside integer eight-bit scales and zero points. Inside
threadgroup shared memory, pure integer subtraction and multiplication unpacks four-bit nibbles
directly into signed eight-bit tiles without ever overflowing eight-bit arithmetic.

# Section 2: Python Code — Deterministic Alignment & Strip-Packing

```python
from dataclasses import dataclass

def align_up(value: int, alignment: int) -> int:
    if value < 0 or alignment <= 0:
        raise ValueError("alignment must be positive and value non-negative")
    return ((value + alignment - 1) // alignment) * alignment

@dataclass(frozen=True)
class Interval:
    name: str
    size_bytes: int
    first_op: int
    last_op: int

def greedy_strip_pack(intervals: list[Interval], alignment: int = 256) -> dict[str, int]:
    ordered = sorted(intervals, key=lambda iv: (iv.first_op, -iv.size_bytes, iv.name))
    placed: list[tuple[int, int, int, int]] = []
    offsets: dict[str, int] = {}
    for iv in ordered:
        size = align_up(iv.size_bytes, alignment)
        active = [
            (off, off + sz)
            for off, sz, start, end in placed
            if not (end < iv.first_op or start > iv.last_op)
        ]
        active.sort()
        candidate = 0
        for lo, hi in active:
            if candidate + size <= lo:
                break
            candidate = align_up(max(candidate, hi), alignment)
        offsets[iv.name] = candidate
        placed.append((candidate, size, iv.first_op, iv.last_op))
    return offsets
```

# Section 3: Rust Code — Zero-Copy Page Plane Indexing & Checksum Verification

```rust
pub struct PagePlane {
    pub page_tokens: usize,
    pub bytes_per_page: usize,
    pub total_pages: usize,
}

impl PagePlane {
    pub fn byte_offset(&self, page_id: u32) -> Option<usize> {
        let idx = page_id as usize;
        if idx >= self.total_pages {
            return None;
        }
        idx.checked_mul(self.bytes_per_page)
    }

    pub fn slot_to_page_and_offset(&self, slot: i32) -> Option<(u32, usize)> {
        if slot < 0 {
            return None;
        }
        let s = slot as usize;
        let page_id = (s / self.page_tokens) as u32;
        let offset = s % self.page_tokens;
        if (page_id as usize) < self.total_pages {
            Some((page_id, offset))
        } else {
            None
        }
    }
}
```

# Section 4: Arithmetic & Multi-Step Reasoning

Problem 1: A memory subsystem delivers 297.9 GB/s peak read bandwidth and sustains 90%
efficiency during single-stream decode. A 4-bit quantized model reads 2.98 GB of weights per
generated token. What is the sustained decode throughput in tokens per second?
Solution: Sustained bandwidth is 297.9 * 0.90 = 268.11 GB/s. Dividing by 2.98 GB per token
yields 268.11 / 2.98 = 89.97 tokens per second.

Problem 2: A dense transformer has 28 layers, hidden size 2048, 8 key-value heads, and head
dimension 128. Each KV cache page stores 64 tokens using 8.5 bits per element across both keys
and values. How many bytes are required for 4,096 cached tokens?
Solution: Elements per token per layer for K and V together equal 2 * 8 * 128 = 2,048 elements.
At 8.5 bits (17/16 bytes) per element, each layer uses 2,048 * 17 / 16 = 2,176 bytes per token.
Across 28 layers that is 60,928 bytes per token, so 4,096 tokens require 249,561,088 bytes
(approximately 238.0 MiB).

Problem 3: Compute the sum of all integers k from 1 to 64 where k is divisible by 4 but not by 8.
Solution: Multiples of 4 in [1, 64] are 4, 8, 12, ..., 64 (16 terms, sum = 4 * 16 * 17 / 2 = 544).
Multiples of 8 in [1, 64] are 8, 16, ..., 64 (8 terms, sum = 8 * 8 * 9 / 2 = 288).
Subtracting gives 544 - 288 = 256. Checking directly: 4 + 12 + 20 + 28 + 36 + 44 + 52 + 60 = 256.

Problem 4: If a rotary position embedding uses base theta = 1,000,000 and head dimension D = 128,
what is the inverse frequency for pair index j = 32?
Solution: inv_freq(j) = theta^(-2j / D) = (10^6)^(-64 / 128) = (10^6)^(-1/2) = 10^(-3) = 0.001.

Problem 5: An integer weight in [-119, 119] is quantized with group scale s2 = 16 and zero point
z2 = 7 using unsigned 4-bit codes q in [0, 15]. What are the smallest and largest values of
(q - z2) * s2 that remain inside the protective interval [-119, 119]?
Solution: Since 119 // 16 = 7, valid deviations (q - 7) lie in [-7, +7], corresponding to
q in [0, 14]. The smallest value is (0 - 7) * 16 = -112 and the largest is (14 - 7) * 16 = +112.
Neither can ever overflow signed int8 [-128, 127].
"""


def _synthetic_parity_config() -> Qwen3DenseConfig:
    """Fast 2-layer Qwen3 geometry matching exact Qwen3 head geometry (D=128, GQA=4)."""
    return Qwen3DenseConfig(
        num_hidden_layers=2,
        hidden_size=512,
        intermediate_size=1024,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=128,
        vocab_size=1024,
        max_position_embeddings=2048,
        context_limit=2048,
        page_tokens=64,
        tie_word_embeddings=True,
    )


def _load_tokenizer_codec(
    tokenizer_json_bytes: bytes,
    vocab_size: int,
    *,
    synthetic: bool,
) -> tuple[Any, Any]:
    """Return deterministic ``(encode_fn, decode_fn)`` backed by HF ``tokenizer.json``."""
    if synthetic:
        def _encode_synth(text: str, n_tokens: int) -> list[int]:
            raw = text.encode("utf-8")
            mod = max(16, vocab_size - 8)
            out: list[int] = []
            i = 0
            while len(out) < n_tokens:
                b0 = raw[i % len(raw)]
                b1 = raw[(i + 1) % len(raw)]
                tid = 1 + ((b0 * 31 + b1 * 7 + (i // len(raw)) * 13) % (mod - 1))
                out.append(int(tid))
                i += 1
            return out

        def _decode_synth(token_ids: list[int]) -> str:
            chars = []
            for tid in token_ids:
                if 32 <= tid < 127:
                    chars.append(chr(tid))
                else:
                    chars.append(f"<tok:{tid}>")
            return "".join(chars)

        return _encode_synth, _decode_synth

    # Prefer Rust `tokenizers` package if installed.
    try:
        from tokenizers import Tokenizer  # type: ignore[import-not-found]

        tok = Tokenizer.from_str(tokenizer_json_bytes.decode("utf-8"))

        def _encode_hf(text: str, n_tokens: int) -> list[int]:
            ids = list(tok.encode(text).ids)
            if not ids:
                return [1] * n_tokens
            while len(ids) < n_tokens:
                ids.extend(ids[: max(1, n_tokens - len(ids))])
            return [int(x) for x in ids[:n_tokens]]

        def _decode_hf(token_ids: list[int]) -> str:
            return str(tok.decode([int(t) for t in token_ids], skip_special_tokens=False))

        return _encode_hf, _decode_hf
    except ImportError:
        pass

    # Pure-Python fallback over HF tokenizer.json vocab (greedy longest piece match).
    doc = json.loads(tokenizer_json_bytes.decode("utf-8"))
    vocab_map: dict[str, int] = dict(doc.get("model", {}).get("vocab", {}))
    id_to_piece: dict[int, str] = {int(v): str(k) for k, v in vocab_map.items()}
    for entry in doc.get("added_tokens", []):
        if isinstance(entry, dict) and "id" in entry and "content" in entry:
            id_to_piece[int(entry["id"])] = str(entry["content"])

    max_piece_len = min(16, max((len(k) for k in vocab_map), default=1))

    def _encode_fallback(text: str, n_tokens: int) -> list[int]:
        normalized = text.replace(" ", "Ġ").replace("\n", "Ċ")
        ids: list[int] = []
        idx = 0
        n = len(normalized)
        while idx < n and len(ids) < n_tokens:
            matched: int | None = None
            upper = min(max_piece_len, n - idx)
            for length in range(upper, 0, -1):
                piece = normalized[idx : idx + length]
                if piece in vocab_map:
                    matched = int(vocab_map[piece])
                    idx += length
                    break
            if matched is None:
                ch = normalized[idx]
                matched = int(vocab_map.get(ch, 1 + (ord(ch) % max(1, vocab_size - 2))))
                idx += 1
            ids.append(matched)
        if not ids:
            ids = [1]
        while len(ids) < n_tokens:
            ids.extend(ids[: max(1, n_tokens - len(ids))])
        return ids[:n_tokens]

    def _decode_fallback(token_ids: list[int]) -> str:
        pieces = [id_to_piece.get(int(t), f"<{t}>") for t in token_ids]
        return "".join(pieces).replace("Ġ", " ").replace("Ċ", "\n")

    return _encode_fallback, _decode_fallback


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


def _evaluate_arm_gates(
    arm_name: str,
    metrics: dict[str, float],
    residency_gib: float,
    serve_smoke_pass: bool | None = None,
    kv_precision: str = "auto",
) -> dict[str, Any]:
    """Evaluate report.md §5.2 promotion thresholds for an arm."""
    is_4b = arm_name in ("mxfp4", "qa8", "pqa8") or kv_precision == "4o6"
    top1_min = GATE_MIN_TOP1_4B if is_4b else GATE_MIN_TOP1_8B
    ppl_max = GATE_MAX_REL_PPL_DELTA_4B if is_4b else GATE_MAX_REL_PPL_DELTA_8B

    mean_kl_pass = bool(metrics["mean_kl"] < GATE_MAX_MEAN_KL)
    p99_kl_pass = bool(metrics["p99_kl"] < GATE_MAX_P99_KL)
    top1_pass = bool(metrics["top1_agreement"] >= top1_min)
    rel_ppl_pass = bool(metrics["rel_ppl_delta"] <= ppl_max)
    residency_pass = bool(residency_gib <= GATE_MAX_RESIDENCY_GIB)

    all_passed = mean_kl_pass and p99_kl_pass and top1_pass and rel_ppl_pass and residency_pass
    if serve_smoke_pass is not None:
        all_passed = all_passed and bool(serve_smoke_pass)

    result: dict[str, Any] = {
        "thresholds": {
            "max_mean_kl": GATE_MAX_MEAN_KL,
            "max_p99_kl": GATE_MAX_P99_KL,
            "min_top1_agreement": top1_min,
            "max_rel_ppl_delta": ppl_max,
            "max_residency_gib": GATE_MAX_RESIDENCY_GIB,
        },
        "mean_kl_pass": mean_kl_pass,
        "p99_kl_pass": p99_kl_pass,
        "top1_agreement_pass": top1_pass,
        "rel_ppl_delta_pass": rel_ppl_pass,
        "residency_pass": residency_pass,
        "all_passed": all_passed,
    }
    if serve_smoke_pass is not None:
        result["serve_smoke_pass"] = bool(serve_smoke_pass)
    return result


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_json(
    port: int,
    method: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
    timeout: float = 30.0,
) -> tuple[int, dict[str, Any] | str]:
    url = f"http://127.0.0.1:{port}{path}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            try:
                return resp.status, json.loads(raw)
            except json.JSONDecodeError:
                return resp.status, raw
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError:
            return exc.code, raw


def _parse_prometheus_metric(metrics_text: str, name: str) -> float | None:
    for line in metrics_text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        if len(parts) >= 2 and parts[0] == name:
            return float(parts[1])
    return None


def _run_serve_smoke(
    *,
    superalloy_bin: Path,
    live_bundle: ExportedStage0Bundle,
    work_dir: Path,
    model_id: str,
) -> dict[str, Any]:
    """Spawn ``superalloy run <INGOT>``, verify HTTP/models/chat/residency/otool/SIGTERM."""
    if not superalloy_bin.is_file():
        raise FileNotFoundError(f"superalloy binary not found at {superalloy_bin}")

    # 1. Verify zero libpython linkage via `otool -L`.
    otool_proc = subprocess.run(
        ["otool", "-L", str(superalloy_bin)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if otool_proc.returncode != 0:
        raise RuntimeError(f"otool -L failed: {otool_proc.stderr}")
    libs = [line.strip().split(" ")[0] for line in otool_proc.stdout.splitlines()[1:] if line.strip()]
    zero_libpython = not any("python" in lib.lower() for lib in libs)

    # 2. Populate temporary publisher trust store.
    trust_file = work_dir / f"trust_{live_bundle.arm_name}.json"
    trust_proc = subprocess.run(
        [
            str(superalloy_bin),
            "trust",
            "add",
            "--name",
            live_bundle.publisher_id,
            "--namespace",
            live_bundle.publisher_id,
            "--public-key",
            live_bundle.public_key_hex,
            "--development",
            "--trust-file",
            str(trust_file),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if trust_proc.returncode != 0:
        raise RuntimeError(f"superalloy trust add failed: {trust_proc.stderr}")

    cache_dir = work_dir / f"verified_cache_{live_bundle.arm_name}"
    port = _free_port()
    cmd = [
        str(superalloy_bin),
        "run",
        str(live_bundle.ingot_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--trust-file",
        str(trust_file),
        "--cache-dir",
        str(cache_dir),
        "--min-cached-tokens-per-active",
        "64",
        "--poison-scratch",
    ]

    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    healthy = False
    startup_ms = 0.0
    health_ok = False
    models_ok = False
    chat_ok = False
    chat_text = ""
    server_residency_gib = 0.0
    sigterm_exit_code = -1
    sigterm_drain_ms = 0.0

    try:
        for _ in range(400):
            if proc.poll() is not None:
                stderr = proc.stderr.read() if proc.stderr else ""
                raise RuntimeError(f"superalloy run exited early (rc={proc.returncode}): {stderr}")
            try:
                code, _ = _http_json(port, "GET", "/health", timeout=0.5)
                if code == 200:
                    healthy = True
                    health_ok = True
                    startup_ms = (time.perf_counter() - t0) * 1000.0
                    break
            except Exception:
                time.sleep(0.05)

        if not healthy:
            raise RuntimeError("superalloy run did not become healthy within timeout")

        code_m, body_m = _http_json(port, "GET", "/v1/models", timeout=10.0)
        models_ok = code_m == 200 and isinstance(body_m, dict) and bool(body_m.get("data"))

        code_c, body_c = _http_json(
            port,
            "POST",
            "/v1/chat/completions",
            body={
                "model": model_id,
                "messages": [{"role": "user", "content": "Explain why 2 + 2 equals 4 concisely."}],
                "max_tokens": 16,
                "temperature": 0.6,
            },
            timeout=60.0,
        )
        if code_c == 200 and isinstance(body_c, dict):
            choices = body_c.get("choices", [])
            if choices and isinstance(choices[0], dict):
                chat_text = str(choices[0].get("message", {}).get("content", ""))
                chat_ok = True

        code_met, metrics_txt = _http_json(port, "GET", "/metrics", timeout=10.0)
        if code_met == 200 and isinstance(metrics_txt, str):
            res_bytes = _parse_prometheus_metric(metrics_txt, "superalloy_residency_allocated_bytes")
            if res_bytes is not None:
                server_residency_gib = res_bytes / (1024.0**3)
    finally:
        if proc.poll() is None:
            t_stop = time.perf_counter()
            proc.send_signal(signal.SIGTERM)
            try:
                sigterm_exit_code = int(proc.wait(timeout=5.0))
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
                sigterm_exit_code = -9
            sigterm_drain_ms = (time.perf_counter() - t_stop) * 1000.0
        else:
            sigterm_exit_code = int(proc.returncode or 0)

    residency_ok = server_residency_gib <= GATE_MAX_RESIDENCY_GIB
    passed = (
        zero_libpython
        and health_ok
        and models_ok
        and chat_ok
        and residency_ok
        and sigterm_exit_code == 0
    )
    return {
        "passed": passed,
        "zero_libpython": zero_libpython,
        "health_ok": health_ok,
        "models_ok": models_ok,
        "chat_ok": chat_ok,
        "chat_sample": chat_text,
        "startup_ms": round(startup_ms, 2),
        "server_residency_gib": round(server_residency_gib, 4),
        "residency_ok": residency_ok,
        "sigterm_exit_code": sigterm_exit_code,
        "sigterm_drain_ms": round(sigterm_drain_ms, 2),
    }


def _download_hf_checkpoint(model_id: str, download_dir: Path) -> Path:
    """Explicitly download a HuggingFace checkpoint via ``huggingface_hub.snapshot_download``."""
    try:
        from huggingface_hub import snapshot_download  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "--download requires `huggingface_hub` to be installed in this Python environment"
        ) from exc

    safe_name = model_id.replace("/", "__")
    local_dir = download_dir / safe_name
    local_dir.mkdir(parents=True, exist_ok=True)
    path_str = snapshot_download(
        repo_id=model_id,
        local_dir=str(local_dir),
        cache_dir=str(download_dir / "_hub_cache"),
    )
    return Path(path_str)


def _run_teacher_forced_gpu_eval(
    runner: Stage0MetalRunner,
    eval_ids: list[int],
    *,
    chunk_size: int = 64,
) -> tuple[np.ndarray, float]:
    """Run zero-JIT Metal 4 chunked paged prefill over ``eval_ids`` returning ``([N, V] logits, prefill_ms)``."""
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
            q_offset=start,
            is_paged=True,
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


def _run_sample_generation(
    runner: Stage0MetalRunner,
    prompt_ids: list[int],
    decode_fn: Any,
    *,
    max_new_tokens: int = 16,
) -> dict[str, Any]:
    """Generate a deterministic greedy sample continuation on Metal 4 GPU."""
    cfg = runner.cfg
    runner.clear_kv_and_state()
    n_prompt = len(prompt_ids)
    pos = list(range(n_prompt))
    n_pages = max(1, (n_prompt + max_new_tokens + cfg.page_tokens - 1) // cfg.page_tokens)
    bt = list(range(n_pages))
    lg_prefill, _ = runner.run_prefill(
        prompt_ids,
        pos,
        pos,
        bt,
        kv_len=n_prompt,
        q_offset=0,
        is_paged=True,
        include_lm_head=True,
        poison_scratch=True,
    )
    assert lg_prefill is not None
    next_tok = int(np.argmax(lg_prefill[-1]))
    generated: list[int] = [next_tok]

    for step in range(max_new_tokens - 1):
        cur_pos = n_prompt + step
        lg_dec, _ = runner.run_decode(
            [next_tok],
            [cur_pos],
            [cur_pos],
            [bt],
            [cur_pos + 1],
            poison_scratch=True,
        )
        next_tok = int(np.argmax(lg_dec[0]))
        generated.append(next_tok)

    return {
        "prompt_tokens": len(prompt_ids),
        "generated_token_ids": generated,
        "text": decode_fn(generated),
    }


def run_qualification(
    *,
    arms: list[str],
    checkpoint_dir: Path | None,
    model_id: str,
    download: bool,
    download_dir: Path,
    synthetic_smoke: bool,
    source_format: str,
    eval_tokens: int,
    serve_smoke: bool,
    superalloy_bin: Path,
    receipt_path: Path | None,
    work_dir: Path | None = None,
    kv_precision: str = "auto",
    calibration_preset: str = "none",
    shootout: bool = False,
) -> dict[str, Any]:
    """Execute the full Rung 0 teacher-forced + optional live serving / Week 2 shootout qualification."""
    if not synthetic_smoke and checkpoint_dir is None and not download:
        raise ValueError(
            "Must specify one of --checkpoint-dir <path>, --download (with --model-id), or --synthetic-smoke"
        )
    if eval_tokens < 4:
        raise ValueError(f"--eval-tokens must be >= 4, got {eval_tokens}")

    # Build the explicit list of candidate arm runs.
    run_specs: list[ShootoutArmSpec] = []
    if shootout:
        for s in WEEK2_SHOOTOUT_ARMS:
            eff_kv = s.kv_precision
            if kv_precision != "auto" and s.arm_name != "bf16":
                eff_kv = kv_precision
            run_specs.append(
                ShootoutArmSpec(
                    label=s.label,
                    arm_name=s.arm_name,
                    kv_precision=eff_kv,
                    calibration_preset=s.calibration_preset,
                    is_negative_control=s.is_negative_control,
                )
            )
    else:
        for arm_name in arms:
            eff_cal = _resolve_calibration_preset(arm_name, calibration_preset)
            run_specs.append(
                ShootoutArmSpec(
                    label=arm_name,
                    arm_name=arm_name,
                    kv_precision=kv_precision,
                    calibration_preset=eff_cal,
                    is_negative_control=(arm_name == "mxfp8"),
                )
            )

    # Validate requested arms up front.
    for spec in run_specs:
        QWEN3_DENSE_RECIPE.get_arm(spec.arm_name)

    t_start = time.perf_counter()

    resolved_ckpt: Path | None = checkpoint_dir
    if download and not synthetic_smoke:
        resolved_ckpt = _download_hf_checkpoint(model_id, download_dir)

    # 1. Load source model weights once for exact PyTorch FP32 reference forward.
    if synthetic_smoke:
        cfg = _synthetic_parity_config()
        effective_eval_tokens = min(eval_tokens, 128)
        ref_model = make_seeded_qwen3_reference(
            cfg,
            seed=20261214,
            dtype=torch.float32,
            max_rope_len=max(256, effective_eval_tokens + 64),
            initializer_range=0.02,
            residual_scale=1.0 / math.sqrt(2.0 * cfg.num_hidden_layers),
        )
        tokenizer_bytes = b""
        resolved_model_id = "synthetic-qwen3-2L"
    else:
        assert resolved_ckpt is not None
        effective_eval_tokens = eval_tokens
        if source_format == "hf":
            cfg, hf_weights = load_hf_qwen3_weights(resolved_ckpt)
        else:
            cfg, hf_weights = load_external_qwen3_weights(resolved_ckpt, source_format)
        tokenizer_bytes, _ = load_hf_frontend_assets(resolved_ckpt, cfg.vocab_size)
        ref_model = Qwen3ModelReference(
            cfg,
            hf_weights,
            max_rope_len=max(effective_eval_tokens + 64, cfg.context_limit),
        )
        resolved_model_id = model_id

    encode_fn, decode_fn = _load_tokenizer_codec(
        tokenizer_bytes, cfg.vocab_size, synthetic=synthetic_smoke
    )
    eval_ids = encode_fn(MIXED_QUALIFICATION_CORPUS, effective_eval_tokens)
    prompt_ids = eval_ids[: min(16, len(eval_ids))]

    # 2. Compute exact teacher-forced PyTorch FP32 reference logits once.
    t_ref = time.perf_counter()
    with torch.no_grad():
        tok_t = torch.tensor(eval_ids, dtype=torch.long)
        pos_t = torch.arange(len(eval_ids), dtype=torch.long)
        ref_logits = ref_model.forward(tok_t, pos_t).detach().cpu().numpy().astype(np.float32)
    ref_elapsed_s = time.perf_counter() - t_ref

    chunk_size = min(64, cfg.page_tokens)
    num_kv_pages = max(16, math.ceil((len(eval_ids) + 32) / cfg.page_tokens) + 2)
    sk_hex, _pk_hex = crucible.generate_ed25519_keypair()

    tmp_ctx = tempfile.TemporaryDirectory(prefix="superalloy_rung0_") if work_dir is None else None
    active_work_dir = Path(tmp_ctx.name) if tmp_ctx is not None else Path(work_dir)  # type: ignore[arg-type]
    active_work_dir.mkdir(parents=True, exist_ok=True)

    arm_reports: dict[str, Any] = {}
    try:
        for spec in run_specs:
            t_arm = time.perf_counter()
            arm_name = spec.arm_name
            arm_spec = QWEN3_DENSE_RECIPE.get_arm(arm_name)
            budget = estimate_qwen3_memory_budget(arm_spec, cfg, kv_precision=spec.kv_precision)

            ingot_path = active_work_dir / f"rung0_{spec.label}.safetensors"
            bundle = export_stage0_ingot(
                output_path=ingot_path,
                arm_name=arm_name,
                kv_precision=spec.kv_precision,
                calibration_preset=spec.calibration_preset,
                calibration_tokens=eval_ids if spec.calibration_preset is not None else None,
                config=cfg,
                checkpoint_dir=resolved_ckpt if not synthetic_smoke else None,
                source_format=source_format,
                model_id=resolved_model_id,
                seed=20261214,
                initializer_range=0.02 if synthetic_smoke else None,
                residual_scale=(1.0 / math.sqrt(2.0 * cfg.num_hidden_layers)) if synthetic_smoke else 1.0,
                signing_key_hex=sk_hex,
                publisher_id="superalloy-rung0-qualify",
                num_kv_pages=num_kv_pages,
                num_state_rows=16,
                max_scratch_tokens=max(chunk_size, 64),
                for_live_serving=False,
            )

            runner = Stage0MetalRunner(bundle)
            gpu_logits, prefill_ms = _run_teacher_forced_gpu_eval(
                runner, eval_ids, chunk_size=chunk_size
            )
            metrics = _compute_distributional_metrics(ref_logits, gpu_logits, eval_ids)

            sample_gen = _run_sample_generation(runner, prompt_ids, decode_fn, max_new_tokens=16)

            bench = runner.benchmark_decode_c1(
                ops_per_cb_split=250,
                warmup_iters=2 if synthetic_smoke else 5,
                timed_iters=10 if synthetic_smoke else 20,
                poison_scratch=False,
            )
            gpu_med_ms = float(bench["gpu_median_us"]) / 1000.0
            c1_decode_tok_s = 1000.0 / max(gpu_med_ms, 1e-6)
            eff_bw_gbs = (bundle.weight_bytes_per_decode_step / 1e9) / max(gpu_med_ms / 1000.0, 1e-9)
            actual_residency_gib = float(bench["residency_allocated_bytes"]) / (1024.0**3)
            residency_gib = max(actual_residency_gib, budget.total_serving_gib if not synthetic_smoke else actual_residency_gib)

            del runner
            if ingot_path.is_file():
                ingot_path.unlink()

            serve_report: dict[str, Any] | None = None
            if serve_smoke:
                live_ingot_path = active_work_dir / f"rung0_live_{spec.label}.safetensors"
                live_bundle = export_stage0_ingot(
                    output_path=live_ingot_path,
                    arm_name=arm_name,
                    kv_precision=spec.kv_precision,
                    calibration_preset=spec.calibration_preset,
                    calibration_tokens=eval_ids if spec.calibration_preset is not None else None,
                    config=cfg,
                    checkpoint_dir=resolved_ckpt if not synthetic_smoke else None,
                    source_format=source_format,
                    model_id=resolved_model_id,
                    seed=20261214,
                    initializer_range=0.02 if synthetic_smoke else None,
                    residual_scale=(1.0 / math.sqrt(2.0 * cfg.num_hidden_layers)) if synthetic_smoke else 1.0,
                    signing_key_hex=sk_hex,
                    publisher_id="superalloy-rung0-qualify",
                    num_kv_pages=max(16, num_kv_pages),
                    num_state_rows=16,
                    max_scratch_tokens=64,
                    for_live_serving=True,
                )
                serve_report = _run_serve_smoke(
                    superalloy_bin=superalloy_bin,
                    live_bundle=live_bundle,
                    work_dir=active_work_dir,
                    model_id=resolved_model_id,
                )
                if live_ingot_path.is_file():
                    live_ingot_path.unlink()

            gates = _evaluate_arm_gates(
                arm_name,
                metrics,
                residency_gib=residency_gib,
                serve_smoke_pass=(serve_report["passed"] if serve_report is not None else None),
                kv_precision=bundle.kv_precision,
            )

            arm_entry: dict[str, Any] = {
                "label": spec.label,
                "arm": arm_name,
                "kv_precision": bundle.kv_precision,
                "calibration_preset": spec.calibration_preset,
                "is_negative_control": spec.is_negative_control,
                "mean_kl": metrics["mean_kl"],
                "p99_kl": metrics["p99_kl"],
                "top1_agreement": metrics["top1_agreement"],
                "rel_ppl_delta": metrics["rel_ppl_delta"],
                "ppl_ref": metrics["ppl_ref"],
                "ppl_arm": metrics["ppl_arm"],
                "max_abs_logit_diff": metrics["max_abs_logit_diff"],
                "c1_decode_tok_s": round(c1_decode_tok_s, 2),
                "c1_gpu_median_ms": round(gpu_med_ms, 3),
                "prefill_ms": round(prefill_ms, 2),
                "effective_bw_gbs": round(eff_bw_gbs, 2),
                "roofline_pct": round(100.0 * eff_bw_gbs / M0_BW_READ_ROOFLINE_GBS, 2),
                "residency_gib": round(residency_gib, 4),
                "budget_residency_gib": round(budget.total_serving_gib, 4),
                "zero_jit_archive": bool(bench["zero_jit_archive"]),
                "sample_generation": sample_gen,
                "elapsed_seconds": round(time.perf_counter() - t_arm, 2),
                "gates": gates,
            }
            if serve_report is not None:
                arm_entry["serve_smoke"] = serve_report
            arm_reports[spec.label] = arm_entry
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    all_gates_passed = all(
        bool(r["gates"]["all_passed"])
        for r in arm_reports.values()
        if not r.get("is_negative_control")
    )
    # In synthetic-smoke mode, untrained random Gaussian logits have near-uniform top-1 margins,
    # so smoke_passed verifies finite outputs, KL/PPL/residency gates on all arms, and strict
    # all_passed on BF16 (plus serve_smoke if enabled).
    smoke_passed = True
    for label, r in arm_reports.items():
        g = r["gates"]
        if r["arm"] == "bf16":
            smoke_passed = smoke_passed and bool(g["all_passed"])
        else:
            smoke_passed = (
                smoke_passed
                and bool(g["mean_kl_pass"])
                and bool(g["p99_kl_pass"])
                and bool(g["rel_ppl_delta_pass"])
                and bool(g["residency_pass"])
                and (bool(g.get("serve_smoke_pass", True)))
                and float(r["c1_decode_tok_s"]) > 0.0
            )

    markdown_summary = format_comparison_markdown(arm_reports)

    receipt: dict[str, Any] = {
        "protocol": "rung0-week2-shootout-v1" if shootout else "rung0-real-checkpoint-v1",
        "spec_reference": "research/mac-quantization-strategy/report.md §5.2",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "synthetic_smoke": synthetic_smoke,
        "shootout": shootout,
        "kv_precision_override": kv_precision,
        "calibration_preset_override": calibration_preset,
        "model_id": resolved_model_id,
        "checkpoint_dir": str(resolved_ckpt) if resolved_ckpt is not None else None,
        "source_format": source_format,
        "geometry": {
            "num_hidden_layers": cfg.num_hidden_layers,
            "hidden_size": cfg.hidden_size,
            "intermediate_size": cfg.intermediate_size,
            "num_attention_heads": cfg.num_attention_heads,
            "num_key_value_heads": cfg.num_key_value_heads,
            "head_dim": cfg.head_dim,
            "vocab_size": cfg.vocab_size,
            "tie_word_embeddings": cfg.tie_word_embeddings,
        },
        "eval_tokens": len(eval_ids),
        "reference_forward_seconds": round(ref_elapsed_s, 2),
        "total_elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "arms_evaluated": [s.label for s in run_specs],
        "arms": arm_reports,
        "markdown_summary": markdown_summary,
        "all_gates_passed": all_gates_passed,
        "smoke_passed": smoke_passed,
    }

    if receipt_path is not None:
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return receipt


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qualify_rung0_real.py",
        description="Week 1 Rung 0 teacher-forced FP32 KL/PPL + live serving qualification harness.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Path to local HuggingFace (or MLX/GGUF) checkpoint directory.",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="Qwen/Qwen3-1.7B",
        help="HuggingFace model ID (used with --download and for contract metadata).",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download --model-id via huggingface_hub.snapshot_download into --download-dir.",
    )
    parser.add_argument(
        "--download-dir",
        type=Path,
        default=DEFAULT_DOWNLOAD_DIR,
        help=f"Explicit cache directory for --download (default: {DEFAULT_DOWNLOAD_DIR}).",
    )
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Run fast 2-layer seeded parity mode without downloading HuggingFace weights.",
    )
    parser.add_argument(
        "--arms",
        type=str,
        default="bf16,w8a8_int8,mxfp4,qa8,pqa8",
        help="Comma-separated list of arms to qualify (default: bf16,w8a8_int8,mxfp4,qa8,pqa8).",
    )
    parser.add_argument(
        "--shootout",
        action="store_true",
        help=(
            "Run the full Week 2 report.md §5.2 shootout matrix "
            "(A0_bf16, A1_int8_cal, A2_mxfp8_ctrl, A3_mxfp4_rtn, A4_mxfp4_cal, A5_qa8_rtn, A6_pqa8_cal)."
        ),
    )
    parser.add_argument(
        "--kv-precision",
        type=str,
        choices=("auto", "bf16", "fp8", "4o6"),
        default="auto",
        help="KV cache precision override (default: auto).",
    )
    parser.add_argument(
        "--calibration-preset",
        type=str,
        choices=("none", "auto", "superalloy-int8", "superalloy-mxfp4", "superalloy-w4a8"),
        default="none",
        help="Offline quantization calibration preset for --arms mode (default: none = RTN).",
    )
    parser.add_argument(
        "--source-format",
        type=str,
        choices=("hf", "mlx_affine", "gguf"),
        default="hf",
        help="Source checkpoint format (default: hf).",
    )
    parser.add_argument(
        "--eval-tokens",
        type=int,
        default=512,
        help="Number of teacher-forced evaluation tokens from the built-in mixed corpus (default: 512).",
    )
    parser.add_argument(
        "--serve-smoke",
        action="store_true",
        help="Also spawn superalloy run <INGOT> and verify /health, /v1/models, /v1/chat/completions, residency, and SIGTERM.",
    )
    parser.add_argument(
        "--superalloy-bin",
        type=Path,
        default=DEFAULT_SUPERALLOY_BIN,
        help=f"Explicit path to the release superalloy binary (default: {DEFAULT_SUPERALLOY_BIN}).",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Optional explicit scratch directory for temporary exported ingots.",
    )
    parser.add_argument(
        "--receipt-path",
        type=Path,
        default=None,
        help="Path to write structured JSON qualification receipt.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if not arms:
        parser.error("--arms must specify at least one arm")

    receipt = run_qualification(
        arms=arms,
        checkpoint_dir=args.checkpoint_dir,
        model_id=args.model_id,
        download=bool(args.download),
        download_dir=args.download_dir,
        synthetic_smoke=bool(args.synthetic_smoke),
        source_format=args.source_format,
        eval_tokens=int(args.eval_tokens),
        serve_smoke=bool(args.serve_smoke),
        superalloy_bin=args.superalloy_bin,
        receipt_path=args.receipt_path,
        work_dir=args.work_dir,
        kv_precision=args.kv_precision,
        calibration_preset=args.calibration_preset,
        shootout=bool(args.shootout),
    )

    print(receipt["markdown_summary"], flush=True)

    passed = bool(receipt["smoke_passed"] if args.synthetic_smoke else receipt["all_gates_passed"])
    if args.receipt_path is not None:
        print(f"Receipt written -> {args.receipt_path} (passed={passed})", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
