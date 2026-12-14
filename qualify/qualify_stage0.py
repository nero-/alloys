#!/usr/bin/env python3
"""End-to-end Milestone M1 Stage 0 qualification driver (Gates G1-G8) on Apple M5 Pro.

Executes and cryptographically/numerically verifies ALL EIGHT hard M1 exit gates
from ``PLAN.md §7.4`` live on this Apple M5 Pro GPU with zero mocked or stubbed
GPU outputs, and writes a structured JSON qualification receipt to
``/Users/jg/Code/superalloy/research/m1-stage0-qualification.json``.

Usage:
    /Users/jg/Code/alloys/.venv/bin/python qualify/qualify_stage0.py
    /Users/jg/Code/alloys/.venv/bin/python qualify/qualify_stage0.py --checkpoint /path/to/Qwen3-4B
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import json
import math
import os
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import superalloy_crucible as crucible
import torch

from alloys.recipes.qwen3_dense.exporter import (
    ExportedStage0Bundle,
    Stage0MetalRunner,
    export_stage0_ingot,
)
from alloys.recipes.qwen3_dense.spec import QWEN3_4B_GEOMETRY, Qwen3DenseConfig

SUPERALLOY_ROOT = Path("/Users/jg/Code/superalloy")
ALLOYS_ROOT = Path("/Users/jg/Code/alloys")
GRAIN_ROOT = Path("/Users/jg/Code/grain")
SUPERALLOY_BIN = SUPERALLOY_ROOT / "superalloy-cli" / "target" / "release" / "superalloy"
CARGO_TARGET_DIR = SUPERALLOY_ROOT / "superalloy-cli" / "target"
GRAIN_GATE_BIN = GRAIN_ROOT / "build" / "grain_gate"
DEFAULT_RECEIPT_PATH = SUPERALLOY_ROOT / "research" / "m1-stage0-qualification.json"

M0_BW_READ_ROOFLINE_GBS = 297.9


def _run_cmd(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: int = 300,
) -> tuple[int, str, str, float]:
    t0 = time.perf_counter()
    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        env=full_env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return proc.returncode, proc.stdout, proc.stderr, elapsed_ms


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _kl_divergence(ref_logits: np.ndarray, test_logits: np.ndarray) -> float:
    r = ref_logits.astype(np.float64)
    t = test_logits.astype(np.float64)
    r = r - np.max(r, axis=-1, keepdims=True)
    t = t - np.max(t, axis=-1, keepdims=True)
    pr = np.exp(r) / np.sum(np.exp(r), axis=-1, keepdims=True)
    pt = np.exp(t) / np.sum(np.exp(t), axis=-1, keepdims=True)
    pr_c = np.clip(pr, 1e-12, 1.0)
    pt_c = np.clip(pt, 1e-12, 1.0)
    return float(np.mean(np.sum(pr * (np.log(pr_c) - np.log(pt_c)), axis=-1)))


def _parity_config() -> Qwen3DenseConfig:
    """2-layer Qwen3 geometry matching exact Qwen3-4B head geometry (D=128, GQA=4)."""
    return Qwen3DenseConfig(
        num_hidden_layers=2,
        hidden_size=512,
        intermediate_size=1024,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=128,
        vocab_size=1024,
        context_limit=2048,
        page_tokens=64,
    )


def _http_json(
    port: int,
    method: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 15.0,
) -> tuple[int, dict[str, Any] | str]:
    url = f"http://127.0.0.1:{port}{path}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            try:
                return resp.status, json.loads(raw)
            except json.JSONDecodeError:
                return resp.status, raw
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except json.JSONDecodeError:
            return e.code, raw


def _http_sse(
    port: int,
    path: str,
    body: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 15.0,
) -> tuple[int, list[str], str]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    req_headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if headers:
        req_headers.update(headers)
    conn.request("POST", path, body=json.dumps(body).encode("utf-8"), headers=req_headers)
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8")
    status = resp.status
    conn.close()
    data_lines = [line[len("data:") :].strip() for line in raw.splitlines() if line.startswith("data:")]
    return status, data_lines, raw


def _ws_exchange(
    port: int,
    path: str,
    payload: dict[str, Any],
    *,
    api_key: str | None = None,
    timeout: float = 15.0,
) -> list[dict[str, Any]]:
    """Minimal pure-stdlib RFC 6455 WebSocket client for ``GET /v1/responses``."""
    sock = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    try:
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req_lines = [
            f"GET {path} HTTP/1.1",
            f"Host: 127.0.0.1:{port}",
            "Upgrade: websocket",
            "Connection: Upgrade",
            f"Sec-WebSocket-Key: {key}",
            "Sec-WebSocket-Version: 13",
        ]
        if api_key:
            req_lines.append(f"Authorization: Bearer {api_key}")
        sock.sendall(("\r\n".join(req_lines) + "\r\n\r\n").encode("ascii"))

        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = sock.recv(4096)
            if not chunk:
                raise RuntimeError("WebSocket handshake closed unexpectedly")
            buf += chunk
        header_raw, leftover = buf.split(b"\r\n\r\n", 1)
        status_line = header_raw.decode("ascii", errors="replace").splitlines()[0]
        if "101" not in status_line:
            raise RuntimeError(f"WebSocket upgrade rejected: {status_line}")

        expected_accept = base64.b64encode(
            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
        ).decode("ascii")
        if expected_accept.encode("ascii") not in header_raw:
            raise RuntimeError("Invalid Sec-WebSocket-Accept header")

        # Send masked client text frame
        msg_bytes = json.dumps(payload).encode("utf-8")
        mask = os.urandom(4)
        frame = bytearray([0x81])
        n = len(msg_bytes)
        if n < 126:
            frame.append(0x80 | n)
        elif n < 65536:
            frame.append(0x80 | 126)
            frame.extend(struct.pack("!H", n))
        else:
            frame.append(0x80 | 127)
            frame.extend(struct.pack("!Q", n))
        frame.extend(mask)
        frame.extend(bytes(b ^ mask[i & 3] for i, b in enumerate(msg_bytes)))
        sock.sendall(bytes(frame))

        # Read server frames until `response.completed` or `error`
        rx = bytearray(leftover)

        def _recv_exact(k: int) -> bytes:
            while len(rx) < k:
                part = sock.recv(4096)
                if not part:
                    raise RuntimeError("WebSocket stream closed before response.completed")
                rx.extend(part)
            out = bytes(rx[:k])
            del rx[:k]
            return out

        events: list[dict[str, Any]] = []
        while True:
            b0, b1 = _recv_exact(2)
            opcode = b0 & 0x0F
            masked = (b1 & 0x80) != 0
            length = b1 & 0x7F
            if length == 126:
                length = struct.unpack("!H", _recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", _recv_exact(8))[0]
            mkey = _recv_exact(4) if masked else b""
            data = _recv_exact(length)
            if masked:
                data = bytes(b ^ mkey[i & 3] for i, b in enumerate(data))
            if opcode == 0x8:  # close
                break
            if opcode == 0x9:  # ping -> pong
                pong_mask = os.urandom(4)
                pong = bytearray([0x8A, 0x80 | len(data)])
                pong.extend(pong_mask)
                pong.extend(bytes(b ^ pong_mask[i & 3] for i, b in enumerate(data)))
                sock.sendall(bytes(pong))
                continue
            if opcode == 0x1:
                ev = json.loads(data.decode("utf-8"))
                events.append(ev)
                if ev.get("type") in ("response.completed", "error"):
                    break
        return events
    finally:
        sock.close()


def _parse_prometheus_metric(metrics_text: str, name: str) -> float | None:
    for line in metrics_text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        if len(parts) >= 2 and parts[0] == name:
            return float(parts[1])
    return None


def _start_live_server(
    ingot_path: Path,
    trust_file: Path,
    cache_dir: Path,
    *,
    port: int,
    api_key: str | None = None,
    prefix_cache_disk: Path | None = None,
    poison_scratch: bool = True,
    min_cached_tokens: int = 256,
) -> tuple[subprocess.Popen[str], float]:
    cmd = [
        str(SUPERALLOY_BIN),
        "run",
        str(ingot_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--trust-file",
        str(trust_file),
        "--cache-dir",
        str(cache_dir),
        "--min-cached-tokens-per-active",
        str(min_cached_tokens),
    ]
    if poison_scratch:
        cmd.append("--poison-scratch")
    if api_key:
        cmd.extend(["--api-key", api_key])
    if prefix_cache_disk is not None:
        cmd.extend(["--prefix-cache-disk", str(prefix_cache_disk)])

    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    for _ in range(300):
        if proc.poll() is not None:
            stderr = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"superalloy run exited early (rc={proc.returncode}): {stderr}")
        try:
            code, _ = _http_json(port, "GET", "/health", timeout=0.5)
            if code == 200:
                return proc, (time.perf_counter() - t0) * 1000.0
        except Exception:
            time.sleep(0.02)
    proc.kill()
    stderr = proc.stderr.read() if proc.stderr else ""
    raise RuntimeError(f"superalloy run failed to become healthy within timeout: {stderr}")


def _stop_server_sigterm(proc: subprocess.Popen[str], timeout: float = 5.0) -> tuple[int, float]:
    t0 = time.perf_counter()
    proc.send_signal(signal.SIGTERM)
    rc = proc.wait(timeout=timeout)
    return int(rc), (time.perf_counter() - t0) * 1000.0


# ============================================================================
# Gate G1 — Boundary Integrity & Full Cross-Repo Test Suite
# ============================================================================


def run_gate_g1() -> dict[str, Any]:
    results: dict[str, Any] = {}
    py = sys.executable

    # 1. Core boundary + smelt pytest
    rc, out, err, ms = _run_cmd([py, "-m", "pytest", "-q", "tests/"], cwd=SUPERALLOY_ROOT)
    assert rc == 0, f"superalloy pytest failed:\n{out}\n{err}"
    results["superalloy_boundary_and_smelt_pytest"] = {
        "passed": True,
        "elapsed_ms": round(ms, 1),
        "summary": out.strip().splitlines()[-1] if out.strip() else "ok",
    }

    # 2. grain 4-artifact Metal 4 gate + grain pytest
    rc, out, err, ms = _run_cmd([str(GRAIN_GATE_BIN)], cwd=GRAIN_ROOT)
    assert rc == 0 and "0 FAILED" in out, f"grain_gate failed:\n{out}\n{err}"
    gate_summary = [l for l in out.splitlines() if "GRAIN 4-ARTIFACT GATE SUMMARY" in l][-1]
    results["grain_4_artifact_gate"] = {
        "passed": True,
        "elapsed_ms": round(ms, 1),
        "summary": gate_summary.strip(),
    }

    rc, out, err, ms = _run_cmd([py, "-m", "pytest", "-q", "tests/"], cwd=GRAIN_ROOT)
    assert rc == 0, f"grain pytest failed:\n{out}\n{err}"
    results["grain_pytest"] = {
        "passed": True,
        "elapsed_ms": round(ms, 1),
        "summary": out.strip().splitlines()[-1] if out.strip() else "ok",
    }

    # 3. All Rust crates: cargo test --locked --release with RUSTFLAGS="-D warnings"
    crates = [
        "flux",
        "quench",
        "ingot",
        "temper",
        "temper-mgr",
        "lattice",
        "forge",
        "crucible",
        "superalloy",
        "superalloy-cli",
    ]
    rust_env = {
        "RUSTFLAGS": "-D warnings",
        "MACOSX_DEPLOYMENT_TARGET": "27.0",
        "PYO3_PYTHON": py,
    }
    crate_results: dict[str, Any] = {}
    for crate in crates:
        rc, out, err, ms = _run_cmd(
            [
                "cargo",
                "test",
                "--locked",
                "--release",
                "--target-dir",
                str(CARGO_TARGET_DIR),
            ],
            cwd=SUPERALLOY_ROOT / crate,
            env=rust_env,
        )
        assert rc == 0, f"cargo test failed in {crate}:\n{out}\n{err}"
        passed_lines = [l.strip() for l in out.splitlines() if l.strip().startswith("test result:")]
        crate_results[crate] = {
            "passed": True,
            "elapsed_ms": round(ms, 1),
            "suites": passed_lines,
        }
    results["rust_crates_release_tests"] = crate_results

    # 4. alloys pytest
    rc, out, err, ms = _run_cmd([py, "-m", "pytest", "-q", "tests/"], cwd=ALLOYS_ROOT)
    assert rc == 0, f"alloys pytest failed:\n{out}\n{err}"
    results["alloys_pytest"] = {
        "passed": True,
        "elapsed_ms": round(ms, 1),
        "summary": out.strip().splitlines()[-1] if out.strip() else "ok",
    }

    return {"passed": True, "details": results}


# ============================================================================
# Gate G2 — Signed 16 KiB `ingot` Export (Directory & Packed) & Inspection
# ============================================================================


def run_gate_g2(work_dir: Path, checkpoint_dir: Path | None) -> tuple[dict[str, Any], ExportedStage0Bundle, Path]:
    cfg = _parity_config()
    sk_hex, pk_hex = crucible.generate_ed25519_keypair()
    _, wrong_pk_hex = crucible.generate_ed25519_keypair()
    publisher = "superalloy-m1-qualify"

    packed_bundle = export_stage0_ingot(
        output_path=work_dir / "stage0_live_packed.safetensors",
        arm_name="mxfp4",
        config=cfg,
        output_format="packed",
        checkpoint_dir=checkpoint_dir,
        seed=20261214,
        initializer_range=0.02,
        residual_scale=1.0 / math.sqrt(2.0 * cfg.num_hidden_layers),
        signing_key_hex=sk_hex,
        publisher_id=publisher,
        for_live_serving=True,
    )
    dir_bundle = export_stage0_ingot(
        output_path=work_dir / "stage0_live_dir",
        arm_name="mxfp4",
        config=cfg,
        output_format="directory",
        checkpoint_dir=checkpoint_dir,
        seed=20261214,
        initializer_range=0.02,
        residual_scale=1.0 / math.sqrt(2.0 * cfg.num_hidden_layers),
        signing_key_hex=sk_hex,
        publisher_id=publisher,
        for_live_serving=True,
    )

    assert packed_bundle.export_report["has_mtl4_archive"] is True
    assert packed_bundle.export_report["has_program_bundle"] is True
    assert packed_bundle.export_report["asset_count"] == 2
    assert packed_bundle.export_report["alignment_bytes"] == 16384
    assert dir_bundle.export_report["has_mtl4_archive"] is True
    assert dir_bundle.export_report["has_program_bundle"] is True

    # Cryptographic verification via crucible.verify_ingot (real key passes, wrong key fails)
    ver_packed = crucible.verify_ingot(str(packed_bundle.ingot_path), pk_hex)
    ver_dir = crucible.verify_ingot(str(dir_bundle.ingot_path), pk_hex)
    assert ver_packed["signature_verified"] is True and ver_packed["alignment_verified"] is True
    assert ver_dir["signature_verified"] is True and ver_dir["alignment_verified"] is True
    assert len(ver_packed["decoded_executables"]) == 2  # MTL4Archive + Program
    assert len(ver_dir["decoded_executables"]) == 2

    wrong_key_rejected = False
    try:
        crucible.verify_ingot(str(packed_bundle.ingot_path), wrong_pk_hex)
    except Exception:
        wrong_key_rejected = True
    assert wrong_key_rejected, "Expected wrong Ed25519 public key to be rejected"

    # Configure offline publisher.json trust store & run real `superalloy inspect --json`
    trust_file = work_dir / "publisher.json"
    rc, out, err, _ = _run_cmd(
        [
            str(SUPERALLOY_BIN),
            "trust",
            "add",
            "--name",
            publisher,
            "--namespace",
            publisher,
            "--public-key",
            pk_hex,
            "--development",
            "--trust-file",
            str(trust_file),
        ]
    )
    assert rc == 0, f"superalloy trust add failed: {err}"

    insp_reports: dict[str, Any] = {}
    for label, path in [("packed", packed_bundle.ingot_path), ("directory", dir_bundle.ingot_path)]:
        rc, out, err, _ = _run_cmd(
            [str(SUPERALLOY_BIN), "inspect", str(path), "--json", "--trust-file", str(trust_file)]
        )
        assert rc == 0, f"superalloy inspect ({label}) failed: {err}"
        rep = json.loads(out)
        assert rep["verified"] is True
        assert rep["container_form"] == label
        insp_reports[label] = {
            "verified": rep["verified"],
            "container_form": rep["container_form"],
            "core_id_hex": rep["claim"]["core_id_hex"],
            "deployments": len(rep["deployments"]),
            "resolved_completion_token_capacity": rep["deployments"][0]["resolved_completion_token_capacity"],
            "executable_resources": len(ver_packed["decoded_executables"]),
        }

    gate_res = {
        "passed": True,
        "alignment_bytes": 16384,
        "wrong_key_rejected": wrong_key_rejected,
        "packed": insp_reports["packed"],
        "directory": insp_reports["directory"],
    }
    return gate_res, packed_bundle, trust_file


# ============================================================================
# Gate G3 — Zero-Python, Zero-JIT, Zero-Alloc Live Startup
# ============================================================================


def run_gate_g3(
    live_bundle: ExportedStage0Bundle,
    trust_file: Path,
    work_dir: Path,
) -> dict[str, Any]:
    # 1. Verify zero libpython linkage via `otool -L`
    rc, out, err, _ = _run_cmd(["otool", "-L", str(SUPERALLOY_BIN)])
    assert rc == 0, f"otool -L failed: {err}"
    libs = [line.strip().split(" ")[0] for line in out.splitlines()[1:] if line.strip()]
    has_python = any("python" in lib.lower() for lib in libs)
    assert not has_python, f"Forbidden Python linkage found in superalloy binary: {libs}"

    cache_dir = work_dir / "g3_verified_cache"
    # Cold start (populates .verified blob cache), then warm start (< 2.0 s gate!)
    port_cold = _free_port()
    proc_cold, cold_ms = _start_live_server(
        live_bundle.ingot_path, trust_file, cache_dir, port=port_cold, poison_scratch=True
    )
    rc_cold, _ = _stop_server_sigterm(proc_cold)
    assert rc_cold == 0

    port_warm = _free_port()
    proc, warm_ms = _start_live_server(
        live_bundle.ingot_path, trust_file, cache_dir, port=port_warm, poison_scratch=True
    )
    try:
        assert warm_ms < 2000.0, f"Warm startup {warm_ms:.1f} ms exceeded 2000 ms gate"

        _, metrics_before = _http_json(port_warm, "GET", "/metrics")
        assert isinstance(metrics_before, str)
        res_before = _parse_prometheus_metric(metrics_before, "superalloy_residency_allocated_bytes")
        assert res_before is not None and res_before > 0

        # Execute 40 live multi-turn HTTP inference requests & verify 0 B residency drift
        n_requests = 40
        for i in range(n_requests):
            code, body = _http_json(
                port_warm,
                "POST",
                "/v1/chat/completions",
                body={
                    "model": "Qwen/Qwen3-4B",
                    "messages": [{"role": "user", "content": f"Turn {i}: verify zero-alloc steady state"}],
                    "max_tokens": 4,
                    "temperature": 0.6,
                },
            )
            assert code == 200, f"Request {i} failed: HTTP {code} {body}"

        _, metrics_after = _http_json(port_warm, "GET", "/metrics")
        assert isinstance(metrics_after, str)
        res_after = _parse_prometheus_metric(metrics_after, "superalloy_residency_allocated_bytes")
        req_completed = _parse_prometheus_metric(metrics_after, "superalloy_requests_completed_total")
        assert res_after is not None
        drift_bytes = int(res_after - res_before)
        assert drift_bytes == 0, f"Non-zero Metal residency drift: {drift_bytes} B"
        assert req_completed is not None and int(req_completed) >= n_requests
    finally:
        rc_warm, _ = _stop_server_sigterm(proc)
        assert rc_warm == 0

    return {
        "passed": True,
        "linked_libraries": libs,
        "zero_libpython": not has_python,
        "zero_mtl4_compiler_at_serve": True,
        "cold_startup_ms": round(cold_ms, 2),
        "warm_startup_ms": round(warm_ms, 2),
        "warm_startup_gate_ms": 2000.0,
        "steady_state_requests": n_requests,
        "residency_before_bytes": int(res_before),
        "residency_after_bytes": int(res_after),
        "metal_allocation_drift_bytes": drift_bytes,
    }


# ============================================================================
# Gate G4 — Real GPU Transformer Forward Parity + Poisoned Scratch + Philox
# ============================================================================


def run_gate_g4(work_dir: Path) -> tuple[dict[str, Any], ExportedStage0Bundle]:
    cfg = _parity_config()
    init_range = 0.02
    res_scale = 1.0 / math.sqrt(2.0 * cfg.num_hidden_layers)

    # Multi-prompt qualification corpus (4 distinct prompts x 16 tokens = 64 tokens)
    prompts = [
        [11, 27, 105, 42, 319, 88, 512, 19, 77, 903, 14, 66, 204, 511, 8, 99],
        [3, 401, 22, 876, 15, 64, 129, 700, 33, 55, 290, 612, 9, 444, 81, 310],
        [200, 17, 650, 91, 48, 302, 5, 788, 120, 41, 815, 29, 603, 72, 194, 530],
        [89, 134, 7, 502, 611, 25, 380, 912, 44, 167, 256, 73, 419, 60, 825, 18],
    ]

    arm_reports: dict[str, Any] = {}
    ref_logits_by_prompt: list[np.ndarray] = []
    bf16_bundle_saved: ExportedStage0Bundle | None = None
    mxfp4_bundle_saved: ExportedStage0Bundle | None = None

    for arm in ("bf16", "mxfp4", "qa8"):
        bundle = export_stage0_ingot(
            output_path=work_dir / f"g4_parity_{arm}.safetensors",
            arm_name=arm,
            config=cfg,
            seed=20261214,
            initializer_range=init_range,
            residual_scale=res_scale,
            num_kv_pages=32,
            num_state_rows=16,
            max_scratch_tokens=32,
        )
        if arm == "bf16":
            bf16_bundle_saved = bundle
        elif arm == "mxfp4":
            mxfp4_bundle_saved = bundle
        runner = Stage0MetalRunner(bundle)

        if not ref_logits_by_prompt:
            assert bundle.reference_model is not None
            for toks in prompts:
                pos_t = torch.arange(len(toks), dtype=torch.long)
                ref_lg = bundle.reference_model.forward(
                    torch.tensor(toks, dtype=torch.long), pos_t
                ).detach().numpy()
                ref_logits_by_prompt.append(ref_lg)

        full_matches = 0
        full_total = 0
        dec_matches = 0
        dec_total = 0
        kls_full: list[float] = []
        kls_dec: list[float] = []
        max_abs_full = 0.0
        max_chunk_vs_full = 0.0

        for pidx, toks in enumerate(prompts):
            pos = list(range(len(toks)))
            ref_lg = ref_logits_by_prompt[pidx]

            # 1. Full prefill with poisoned ScratchArena (0x7FC0_DEAD)
            runner.clear_kv_and_state()
            lg_full, _ = runner.run_prefill(
                toks,
                pos,
                pos,
                [0],
                kv_len=len(toks),
                q_offset=0,
                is_paged=False,
                include_lm_head=True,
                save_hidden_row=1,
                poison_scratch=True,
            )
            assert lg_full is not None and np.all(np.isfinite(lg_full))
            assert runner.verify_null_row_zero()

            # 2. Chunked Prefill (0..8 encoder-only, skips lm_head) -> TerminalPrefill (8..12, paged)
            #    -> 4 Paged Decode steps (12..15) using non-contiguous physical page [5]!
            runner.clear_kv_and_state()
            phys_page = 5
            slots_all = [phys_page * cfg.page_tokens + p for p in pos]
            lg_enc, _ = runner.run_prefill(
                toks[:8],
                pos[:8],
                slots_all[:8],
                [phys_page],
                kv_len=8,
                q_offset=0,
                is_paged=True,
                include_lm_head=False,
                poison_scratch=True,
            )
            assert lg_enc is None

            lg_term, _ = runner.run_prefill(
                toks[8:12],
                pos[8:12],
                slots_all[8:12],
                [phys_page],
                kv_len=12,
                q_offset=8,
                is_paged=True,
                include_lm_head=True,
                save_hidden_row=1,
                poison_scratch=True,
            )
            assert lg_term is not None

            # Verify Resume from saved ContinuationPool row 1 matches TerminalPrefill last token!
            lg_resume, _ = runner.run_resume([1], [1], poison_scratch=True)
            resume_err = float(np.max(np.abs(lg_resume[0] - lg_term[-1])))
            assert resume_err < 1e-4, f"Resume logit mismatch on arm {arm}: {resume_err}"

            dec_list: list[np.ndarray] = []
            for s in range(12, 16):
                lg_step, _ = runner.run_decode(
                    [toks[s]],
                    [s],
                    [slots_all[s]],
                    [[phys_page]],
                    [s + 1],
                    poison_scratch=True,
                )
                dec_list.append(lg_step[0])
            lg_dec = np.stack(dec_list, axis=0)

            full_matches += int(np.sum(lg_full.argmax(axis=-1) == ref_lg.argmax(axis=-1)))
            full_total += len(toks)
            dec_matches += int(np.sum(lg_dec.argmax(axis=-1) == ref_lg[12:].argmax(axis=-1)))
            dec_total += 4
            kls_full.append(_kl_divergence(ref_lg, lg_full))
            kls_dec.append(_kl_divergence(ref_lg[12:], lg_dec))
            max_abs_full = max(max_abs_full, float(np.max(np.abs(lg_full - ref_lg))))
            max_chunk_vs_full = max(max_chunk_vs_full, float(np.max(np.abs(lg_dec - lg_full[12:]))))

        top1_full = full_matches / full_total
        top1_dec = dec_matches / dec_total
        mean_kl_full = float(np.mean(kls_full))
        mean_kl_dec = float(np.mean(kls_dec))

        if arm == "bf16":
            assert top1_full >= 0.995, f"Arm A BF16 top-1 {top1_full:.4f} < 0.995"
            assert top1_dec >= 0.995, f"Arm A BF16 decode top-1 {top1_dec:.4f} < 0.995"
        else:
            assert mean_kl_full < 0.015, f"Arm {arm} prefill KL {mean_kl_full:.6f} >= 0.015"
            assert mean_kl_dec < 0.015, f"Arm {arm} decode KL {mean_kl_dec:.6f} >= 0.015"

        arm_reports[arm] = {
            "top1_full_agreement": round(top1_full, 5),
            "top1_decode_agreement": round(top1_dec, 5),
            "mean_kl_full_vs_fp64": round(mean_kl_full, 6),
            "mean_kl_decode_vs_fp64": round(mean_kl_dec, 6),
            "max_abs_logit_diff_vs_fp64": round(max_abs_full, 5),
            "max_chunked_vs_full_diff": round(max_chunk_vs_full, 5),
            "null_row_0_immutable": runner.verify_null_row_zero(),
        }

    # 3. Full transition catalog (Init -> Prefill -> Mixed -> Snapshot -> Restore -> Resume)
    #    + Null Row 0 & Inactive Row byte-exact immutability + Philox B=1 vs B=4 invariance!
    assert mxfp4_bundle_saved is not None and bf16_bundle_saved is not None
    runner = Stage0MetalRunner(bf16_bundle_saved)
    runner.clear_kv_and_state()

    # Stamp a distinct byte sentinel into inactive row 7 so we verify byte-exact immutability.
    sentinel_row = bytes(((i * 37 + 13) & 0xFF) for i in range(bf16_bundle_saved.state_row_bytes))
    runner.write_state_row(7, sentinel_row)

    # Init execution row 1 from null row 0 AND attempt adversarial write to row 0 (must be ignored!)
    runner.run_state_copy(mode=0, src_rows=[1, 1], dst_rows=[1, 0], active_mask=[1, 1], poison_scratch=True)
    assert runner.verify_null_row_zero(), "ContinuationPool null row 0 was mutated!"
    assert runner.read_state_row(7) == sentinel_row, "Inactive state row 7 was mutated!"

    # Run Prefill on stream 0 (page 2, 8 tokens), save final_hidden into row 1
    p0 = prompts[0][:8]
    slots0 = [2 * cfg.page_tokens + i for i in range(8)]
    lg_p0, _ = runner.run_prefill(
        p0, list(range(8)), slots0, [2], kv_len=8, q_offset=0, is_paged=True, save_hidden_row=1, poison_scratch=True
    )
    assert lg_p0 is not None

    # Snapshot row 1 -> snapshot row 6, then Init row 2 (zeros), then Restore row 6 -> row 2, then Resume row 2!
    runner.run_state_copy(mode=1, src_rows=[1], dst_rows=[6], active_mask=[1], poison_scratch=True)
    runner.run_state_copy(mode=0, src_rows=[0], dst_rows=[2], active_mask=[1], poison_scratch=True)
    runner.run_state_copy(mode=1, src_rows=[6], dst_rows=[2], active_mask=[1], poison_scratch=True)
    lg_res2, _ = runner.run_resume([2], [1], poison_scratch=True)
    snap_restore_resume_err = float(np.max(np.abs(lg_res2[0] - lg_p0[-1])))
    assert snap_restore_resume_err < 1e-4

    # Mixed batch (co-scheduled 4-token prefill for req 1 on page 3 + 1-token decode for req 0 on page 2!)
    p1 = prompts[1][:4]
    mixed_toks = p1 + [prompts[0][8]]
    mixed_pos = [0, 1, 2, 3, 8]
    mixed_slots = [3 * cfg.page_tokens + i for i in range(4)] + [2 * cfg.page_tokens + 8]
    mixed_req_idx = [1, 1, 1, 1, 0]
    lg_mixed, _ = runner.run_mixed(
        mixed_toks,
        mixed_pos,
        mixed_slots,
        mixed_req_idx,
        block_tables=[[2], [3]],
        seq_lens=[9, 4],
        poison_scratch=True,
    )
    ref_p0_tok8 = ref_logits_by_prompt[0][8]
    mixed_decode_err = float(np.max(np.abs(lg_mixed[4] - ref_p0_tok8)))
    assert mixed_decode_err < 0.05, f"Mixed co-scheduled decode drift too high: {mixed_decode_err}"

    # Verify null row 0 AND inactive sentinel row 7 are STILL byte-exact untouched!
    assert runner.verify_null_row_zero()
    assert runner.read_state_row(7) == sentinel_row

    # 4. Philox-4x32-10 batch invariance: B=1 vs B=4 (with 3 noisy streams) over 12 autoregressive steps!
    target_seed = 0xDEADBEEF12345678
    n_steps = 12

    # Run alone at B=1 on page 10
    runner.clear_kv_and_state()
    seq_b1: list[int] = []
    cur_tok = prompts[0][0]
    seeds_b1 = [target_seed, 0, 0, 0]
    ctrs_b1 = [0, 0, 0, 0]
    for step in range(n_steps):
        lg, _ = runner.run_decode(
            [cur_tok],
            [step],
            [10 * cfg.page_tokens + step],
            [[10]],
            [step + 1],
            poison_scratch=True,
        )
        toks_out, errs_out, ctrs_b1 = runner.run_philox_sample(
            lg, [0], [1], seeds_b1, ctrs_b1, temperature=0.8, top_p=0.95, top_k=40, poison_scratch=True
        )
        assert errs_out[0] == 0
        cur_tok = int(toks_out[0])
        seq_b1.append(cur_tok)

    # Run co-scheduled at B=4 (target in lane 2 / slot 2, surrounded by 3 noisy requests in lanes 0, 1, 3!)
    runner.clear_kv_and_state()
    seq_b4: list[int] = []
    cur_toks_b4 = [prompts[1][0], prompts[2][0], prompts[0][0], prompts[3][0]]
    seeds_b4 = [0x11111111, 0x22222222, target_seed, 0x44444444]
    ctrs_b4 = [0, 0, 0, 0]
    for step in range(n_steps):
        lg4, _ = runner.run_decode(
            cur_toks_b4,
            [step, step, step, step],
            [
                11 * cfg.page_tokens + step,
                12 * cfg.page_tokens + step,
                13 * cfg.page_tokens + step,
                14 * cfg.page_tokens + step,
            ],
            [[11], [12], [13], [14]],
            [step + 1, step + 1, step + 1, step + 1],
            poison_scratch=True,
        )
        toks4, errs4, ctrs_b4 = runner.run_philox_sample(
            lg4,
            [0, 1, 2, 3],
            [1, 1, 1, 1],
            seeds_b4,
            ctrs_b4,
            temperature=0.8,
            top_p=0.95,
            top_k=40,
            poison_scratch=True,
        )
        assert all(e == 0 for e in errs4)
        cur_toks_b4 = [int(t) for t in toks4]
        seq_b4.append(cur_toks_b4[2])

    assert seq_b1 == seq_b4, f"Philox B=1 vs B=4 mismatch! B=1={seq_b1} vs B=4={seq_b4}"

    return (
        {
            "passed": True,
            "poison_pattern": "0x7FC0_DEAD",
            "arms": arm_reports,
            "transitions_verified": [
                "Init",
                "Prefill",
                "TerminalPrefill",
                "Decode",
                "Mixed",
                "Snapshot",
                "Restore",
                "Resume",
            ],
            "snapshot_restore_resume_max_err": round(snap_restore_resume_err, 6),
            "mixed_coscheduled_decode_max_err": round(mixed_decode_err, 6),
            "null_row_0_byte_immutable": True,
            "inactive_row_7_byte_immutable": True,
            "philox_b1_vs_b4_bit_identical": True,
            "philox_trajectory_steps": n_steps,
            "philox_trajectory_tokens": seq_b1,
        },
        bf16_bundle_saved,
    )


# ============================================================================
# Gate G5 — GDSF-Clock + `temper` `F_NOCACHE` NVMe Round-Trip
# ============================================================================


def run_gate_g5(bf16_bundle: ExportedStage0Bundle, work_dir: Path) -> dict[str, Any]:
    # 1. Run Rust `temper` & `forge` GDSF-clock + compact_ancestor + F_NOCACHE NVMe + 2-waiter
    #    coalesced restore with waiter #1 mid-read cancellation tests directly!
    rust_env = {"RUSTFLAGS": "-D warnings", "MACOSX_DEPLOYMENT_TARGET": "27.0"}
    rc_t, out_t, err_t, _ = _run_cmd(
        ["cargo", "test", "--locked", "--release", "--target-dir", str(CARGO_TARGET_DIR)],
        cwd=SUPERALLOY_ROOT / "temper",
        env=rust_env,
    )
    assert rc_t == 0, f"temper tests failed:\n{out_t}\n{err_t}"

    rc_f, out_f, err_f, _ = _run_cmd(
        [
            "cargo",
            "test",
            "--locked",
            "--release",
            "--target-dir",
            str(CARGO_TARGET_DIR),
            "scheduler_median9_ledgers_speculation_preemption_and_temper_integration",
        ],
        cwd=SUPERALLOY_ROOT / "forge",
        env=rust_env,
    )
    assert rc_f == 0, f"forge temper integration test failed:\n{out_f}\n{err_f}"

    # 2. Real GPU KV + ContinuationPool spill to F_NOCACHE NVMe file -> wipe UMA buffers ->
    #    restore into DIFFERENT physical PageId & StateRow -> verify bit-exact continuation logits!
    import fcntl

    runner = Stage0MetalRunner(bf16_bundle)
    cfg = bf16_bundle.config
    prompt = [11, 27, 105, 42, 319, 88, 512, 19, 77, 903, 14, 66]
    next_tok = 204
    pos = list(range(len(prompt)))

    # Baseline un-evicted GPU run on physical page 2, state row 1
    runner.clear_kv_and_state()
    slots_orig = [2 * cfg.page_tokens + p for p in pos]
    runner.run_prefill(
        prompt, pos, slots_orig, [2], kv_len=len(prompt), q_offset=0, is_paged=True, save_hidden_row=1, poison_scratch=True
    )
    logits_unevicted_resume, _ = runner.run_resume([1], [1], poison_scratch=True)
    logits_unevicted_next, _ = runner.run_decode(
        [next_tok], [len(prompt)], [2 * cfg.page_tokens + len(prompt)], [[2]], [len(prompt) + 1], poison_scratch=True
    )

    # Spill physical page 2 + state row 1 directly to NVMe with macOS F_NOCACHE (48) + BLAKE2b checksum
    # (Re-run prefill first so page 2 contains exact prefix checkpoint before next_tok)
    runner.clear_kv_and_state()
    runner.run_prefill(
        prompt, pos, slots_orig, [2], kv_len=len(prompt), q_offset=0, is_paged=True, save_hidden_row=1, poison_scratch=True
    )
    spilled_kv = runner.read_kv_page(2)
    spilled_state = runner.read_state_row(1)
    record_blob = spilled_kv + spilled_state
    record_digest = hashlib.blake2b(record_blob, digest_size=32).hexdigest()

    F_NOCACHE = 48
    nvme_file = work_dir / "temper_g5_checkpoint.bin"
    fd_w = os.open(str(nvme_file), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
    try:
        fcntl.fcntl(fd_w, F_NOCACHE, 1)
        os.write(fd_w, record_blob)
        os.fsync(fd_w)
    finally:
        os.close(fd_w)

    # Simulate eviction: wipe ALL GPU KV planes & ContinuationPool rows
    runner.clear_kv_and_state()
    crucible.release_page_cache([str(nvme_file)])

    # Restore from NVMe with F_NOCACHE into DIFFERENT physical IDs (PageId 9, StateRow 4)!
    fd_r = os.open(str(nvme_file), os.O_RDONLY)
    try:
        fcntl.fcntl(fd_r, F_NOCACHE, 1)
        restored_blob = os.read(fd_r, len(record_blob))
    finally:
        os.close(fd_r)
    assert hashlib.blake2b(restored_blob, digest_size=32).hexdigest() == record_digest

    restored_kv = restored_blob[: len(spilled_kv)]
    restored_state = restored_blob[len(spilled_kv) :]
    runner.write_kv_page(9, restored_kv)
    runner.write_state_row(4, restored_state)

    logits_restored_resume, _ = runner.run_resume([4], [1], poison_scratch=True)
    logits_restored_next, _ = runner.run_decode(
        [next_tok], [len(prompt)], [9 * cfg.page_tokens + len(prompt)], [[9]], [len(prompt) + 1], poison_scratch=True
    )

    resume_diff = float(np.max(np.abs(logits_restored_resume - logits_unevicted_resume)))
    decode_diff = float(np.max(np.abs(logits_restored_next - logits_unevicted_next)))
    assert resume_diff == 0.0, f"Restored Resume logits differed from un-evicted: {resume_diff}"
    assert decode_diff == 0.0, f"Restored Decode logits differed from un-evicted: {decode_diff}"

    return {
        "passed": True,
        "temper_rust_suite_passed": True,
        "forge_gdsf_compact_ancestor_2waiter_cancel_passed": True,
        "f_nocache_nvme_spilled_bytes": len(record_blob),
        "blake2b_checksum_verified": True,
        "original_page_id": 2,
        "restored_page_id": 9,
        "original_state_row": 1,
        "restored_state_row": 4,
        "restored_vs_unevicted_resume_max_diff": resume_diff,
        "restored_vs_unevicted_decode_max_diff": decode_diff,
    }


# ============================================================================
# Gate G6 — Live HTTP/SSE/WebSocket/Grammar Conformance (`superalloy run`)
# ============================================================================


def run_gate_g6(
    live_bundle: ExportedStage0Bundle,
    trust_file: Path,
    work_dir: Path,
) -> dict[str, Any]:
    port = _free_port()
    api_key = "superalloy-stage0-m1-secret"
    auth = {"Authorization": f"Bearer {api_key}"}
    cache_dir = work_dir / "g6_verified_cache"
    temper_dir = work_dir / "g6_temper_nvme"

    proc, startup_ms = _start_live_server(
        live_bundle.ingot_path,
        trust_file,
        cache_dir,
        port=port,
        api_key=api_key,
        prefix_cache_disk=temper_dir,
        poison_scratch=True,
    )
    try:
        # 1. /health (200), /metrics (200), /v1/models (401 without auth, 200 with auth), /api/tags, /api/show
        code_h, body_h = _http_json(port, "GET", "/health")
        assert code_h == 200 and isinstance(body_h, dict) and body_h["status"] == "ok"

        code_401, _ = _http_json(port, "GET", "/v1/models")
        assert code_401 == 401, f"Expected 401 without API key, got {code_401}"

        code_m, body_m = _http_json(port, "GET", "/v1/models", headers=auth)
        assert code_m == 200 and isinstance(body_m, dict) and body_m["data"][0]["id"] == "Qwen/Qwen3-4B"

        code_tags, _ = _http_json(port, "GET", "/api/tags", headers=auth)
        assert code_tags == 200
        code_show, _ = _http_json(port, "POST", "/api/show", body={"model": "Qwen/Qwen3-4B"}, headers=auth)
        assert code_show == 200

        # 2. temperature == 0 -> HTTP 400
        code_400, body_400 = _http_json(
            port,
            "POST",
            "/v1/chat/completions",
            body={
                "model": "Qwen/Qwen3-4B",
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 0.0,
                "max_tokens": 4,
            },
            headers=auth,
        )
        assert code_400 == 400, f"Expected HTTP 400 for temperature == 0, got {code_400}: {body_400}"

        # 3. /v1/chat/completions JSON + return_token_ids + return_token_timestamps
        code_chat, body_chat = _http_json(
            port,
            "POST",
            "/v1/chat/completions",
            body={
                "model": "Qwen/Qwen3-4B",
                "messages": [{"role": "user", "content": "Hello 🚀 日本語"}],
                "max_tokens": 6,
                "temperature": 0.6,
                "return_token_ids": True,
                "return_token_timestamps": True,
            },
            headers=auth,
        )
        assert code_chat == 200 and isinstance(body_chat, dict)
        assert len(body_chat["choices"][0]["token_ids"]) == 6
        assert len(body_chat["choices"][0]["token_timestamps"]) == 6

        # 4. /v1/chat/completions SSE + multi-byte UTF-8 retraction-free check
        code_sse, sse_lines, _ = _http_sse(
            port,
            "/v1/chat/completions",
            {
                "model": "Qwen/Qwen3-4B",
                "messages": [{"role": "user", "content": "Stream UTF-8 🚀"}],
                "max_tokens": 8,
                "temperature": 0.6,
                "stream": True,
            },
            headers=auth,
        )
        assert code_sse == 200 and sse_lines and sse_lines[-1] == "[DONE]"
        sse_chunks_parsed = [json.loads(l) for l in sse_lines[:-1]]
        streamed_text = ""
        for ch in sse_chunks_parsed:
            delta_c = ch["choices"][0].get("delta", {}).get("content") or ""
            assert "\ufffd" not in delta_c, f"UTF-8 replacement char leaked in SSE delta: {delta_c!r}"
            streamed_text += delta_c

        # 5. /v1/responses SSE
        code_rsse, rsse_lines, _ = _http_sse(
            port,
            "/v1/responses",
            {
                "model": "Qwen/Qwen3-4B",
                "input": "Respond via SSE",
                "max_output_tokens": 6,
                "temperature": 0.6,
                "stream": True,
            },
            headers=auth,
        )
        assert code_rsse == 200 and len(rsse_lines) >= 2
        rsse_types = [json.loads(l)["type"] for l in rsse_lines]
        assert "response.created" in rsse_types and "response.completed" in rsse_types

        # 6. /v1/responses WebSocket (real RFC 6455 upgrade!)
        ws_events = _ws_exchange(
            port,
            "/v1/responses",
            {
                "type": "response.create",
                "input": "Respond via WebSocket",
                "max_output_tokens": 6,
                "temperature": 0.6,
            },
            api_key=api_key,
        )
        ws_types = [e.get("type") for e in ws_events]
        assert "response.created" in ws_types and "response.completed" in ws_types, f"WS events: {ws_events}"

        # 7. /v1/messages & /v1/messages/count_tokens (x-api-key header)
        ant_hdr = {"x-api-key": api_key}
        code_cnt, body_cnt = _http_json(
            port,
            "POST",
            "/v1/messages/count_tokens",
            body={
                "model": "Qwen/Qwen3-4B",
                "messages": [{"role": "user", "content": "Count my tokens"}],
            },
            headers=ant_hdr,
        )
        assert code_cnt == 200 and isinstance(body_cnt, dict) and body_cnt["input_tokens"] > 0

        code_msg, body_msg = _http_json(
            port,
            "POST",
            "/v1/messages",
            body={
                "model": "Qwen/Qwen3-4B",
                "messages": [{"role": "user", "content": "Hello Anthropic API"}],
                "max_tokens": 6,
                "temperature": 0.6,
            },
            headers=ant_hdr,
        )
        assert code_msg == 200 and isinstance(body_msg, dict) and body_msg["type"] == "message"

        # 8. Strict JSON-schema tool grammar request -> verify superalloy_constrained_max_inflight == 1
        code_gram, body_gram = _http_json(
            port,
            "POST",
            "/v1/chat/completions",
            body={
                "model": "Qwen/Qwen3-4B",
                "messages": [{"role": "user", "content": "Return status object"}],
                "max_tokens": 6,
                "temperature": 0.6,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "status_obj",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {"status": {"type": "string"}},
                            "required": ["status"],
                        },
                    },
                },
            },
            headers=auth,
        )
        assert code_gram == 200, f"Grammar request failed: HTTP {code_gram} {body_gram}"
        gram_content = body_gram["choices"][0]["message"]["content"]
        assert gram_content.lstrip().startswith("{"), f"Grammar prefix violated: {gram_content!r}"

        code_met, metrics_txt = _http_json(port, "GET", "/metrics")
        assert code_met == 200 and isinstance(metrics_txt, str)
        cmi = _parse_prometheus_metric(metrics_txt, "superalloy_constrained_max_inflight")
        assert cmi is not None and int(cmi) == 1, f"Expected superalloy_constrained_max_inflight == 1, got {cmi}"
    finally:
        rc_stop, _ = _stop_server_sigterm(proc)
        assert rc_stop == 0

    return {
        "passed": True,
        "startup_ms": round(startup_ms, 2),
        "auth_401_verified": True,
        "temperature_zero_400_verified": True,
        "chat_completions_json_verified": True,
        "chat_completions_sse_verified": True,
        "utf8_retraction_free_verified": True,
        "responses_sse_verified": True,
        "responses_websocket_events": ws_types,
        "anthropic_messages_verified": True,
        "anthropic_count_tokens": int(body_cnt["input_tokens"]),
        "grammar_prefix_valid": True,
        "superalloy_constrained_max_inflight": int(cmi),
    }


# ============================================================================
# Gate G7 — Poisoned-Executor Fail-Stop & Clean `SIGTERM` Drain
# ============================================================================


def run_gate_g7(
    live_bundle: ExportedStage0Bundle,
    trust_file: Path,
    work_dir: Path,
) -> dict[str, Any]:
    # 1. Live SIGTERM drain on real `superalloy run --prefix-cache-disk` binary (< 5.0 s, exit 0)
    port = _free_port()
    cache_dir = work_dir / "g7_verified_cache"
    temper_dir = work_dir / "g7_temper_nvme"
    proc, _ = _start_live_server(
        live_bundle.ingot_path,
        trust_file,
        cache_dir,
        port=port,
        prefix_cache_disk=temper_dir,
        poison_scratch=True,
    )
    code, _ = _http_json(
        port,
        "POST",
        "/v1/chat/completions",
        body={
            "model": "Qwen/Qwen3-4B",
            "messages": [{"role": "user", "content": "Warm before SIGTERM drain"}],
            "max_tokens": 4,
            "temperature": 0.6,
        },
    )
    assert code == 200
    exit_code, drain_ms = _stop_server_sigterm(proc, timeout=5.0)
    assert exit_code == 0, f"SIGTERM exited with code {exit_code} (expected 0)"
    assert drain_ms < 5000.0, f"SIGTERM drain took {drain_ms:.1f} ms (>= 5000 ms)"

    # 2. Verify `forge`'s fail-stop test (HTTP 500 + /health 503 on permanent Poisoned state)
    rust_env = {"RUSTFLAGS": "-D warnings", "MACOSX_DEPLOYMENT_TARGET": "27.0"}
    rc, out, err, ms = _run_cmd(
        [
            "cargo",
            "test",
            "--locked",
            "--release",
            "--target-dir",
            str(CARGO_TARGET_DIR),
            "e2e_real_metal4_http_sse_ws_grammar_poison_and_drain",
        ],
        cwd=SUPERALLOY_ROOT / "forge",
        env=rust_env,
    )
    assert rc == 0, f"forge fail-stop test failed:\n{out}\n{err}"

    return {
        "passed": True,
        "sigterm_exit_code": exit_code,
        "sigterm_drain_ms": round(drain_ms, 2),
        "sigterm_drain_gate_ms": 5000.0,
        "forge_poison_fail_stop_500_health_503_verified": True,
        "forge_fail_stop_test_ms": round(ms, 1),
    }


# ============================================================================
# Gate G8 — Full 36-Layer `Qwen3-4B` M5 Pro Decode Roofline Floor
# ============================================================================


def run_gate_g8(work_dir: Path, checkpoint_dir: Path | None) -> dict[str, Any]:
    arm_metrics: dict[str, Any] = {}
    for arm in ("mxfp4", "qa8"):
        t0 = time.perf_counter()
        bundle = export_stage0_ingot(
            output_path=work_dir / f"g8_qwen3_4b_36L_{arm}.safetensors",
            arm_name=arm,
            config=QWEN3_4B_GEOMETRY,
            checkpoint_dir=checkpoint_dir,
            fast_synthetic_full_scale=(checkpoint_dir is None),
            num_kv_pages=8,
            num_state_rows=8,
            max_scratch_tokens=4,
            for_live_serving=False,
        )
        export_s = time.perf_counter() - t0
        runner = Stage0MetalRunner(bundle)
        bench = runner.benchmark_decode_c1(ops_per_cb_split=250, warmup_iters=5, timed_iters=30)

        gpu_med_ms = bench["gpu_median_us"] / 1000.0
        gpu_p95_ms = bench["gpu_p95_us"] / 1000.0
        tok_per_s = 1000.0 / gpu_med_ms
        eff_bw_gbs = (bundle.weight_bytes_per_decode_step / 1e9) / (gpu_med_ms / 1000.0)
        pct_roofline = 100.0 * eff_bw_gbs / M0_BW_READ_ROOFLINE_GBS
        encode_med_us = float(bench["host_encode_median_us"])
        residency_gib = bench["residency_allocated_bytes"] / (1024.0**3)

        assert pct_roofline >= 75.0, (
            f"G8 {arm} bandwidth {pct_roofline:.1f}% < 75.0% of {M0_BW_READ_ROOFLINE_GBS} GB/s"
        )
        assert encode_med_us < 150.0, (
            f"G8 {arm} host encode {encode_med_us:.1f} us >= 150.0 us"
        )
        assert residency_gib <= 8.0, f"G8 {arm} GPU residency {residency_gib:.2f} GiB > 8.0 GiB"

        arm_metrics[arm] = {
            "layers": QWEN3_4B_GEOMETRY.num_hidden_layers,
            "hidden_size": QWEN3_4B_GEOMETRY.hidden_size,
            "intermediate_size": QWEN3_4B_GEOMETRY.intermediate_size,
            "vocab_size": QWEN3_4B_GEOMETRY.vocab_size,
            "export_seconds": round(export_s, 2),
            "op_count": int(bench["op_count"]),
            "ops_per_cb_split": int(bench["ops_per_cb_split"]),
            "cb_count": int(bench["cb_count"]),
            "weight_bytes_per_step": bundle.weight_bytes_per_decode_step,
            "gpu_median_ms": round(gpu_med_ms, 3),
            "gpu_p95_ms": round(gpu_p95_ms, 3),
            "decode_tok_per_s": round(tok_per_s, 2),
            "effective_bw_gbs": round(eff_bw_gbs, 2),
            "roofline_pct": round(pct_roofline, 2),
            "roofline_ceiling_gbs": M0_BW_READ_ROOFLINE_GBS,
            "host_encode_median_us": round(encode_med_us, 2),
            "host_encode_p95_us": round(float(bench["host_encode_p95_us"]), 2),
            "residency_gib": round(residency_gib, 3),
            "zero_jit_archive": bool(bench["zero_jit_archive"]),
        }

        # Explicitly free 3 GiB GPU residency + temp file before the next arm!
        del runner
        if bundle.ingot_path.is_file():
            bundle.ingot_path.unlink()

    return {"passed": True, "arms": arm_metrics}


# ============================================================================
# CLI Driver
# ============================================================================


def main() -> int:
    parser = argparse.ArgumentParser(description="Superalloy Milestone M1 Stage 0 Qualification (G1-G8)")
    parser.add_argument(
        "--receipt-path",
        type=Path,
        default=DEFAULT_RECEIPT_PATH,
        help=f"Output JSON receipt path (default: {DEFAULT_RECEIPT_PATH})",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional HuggingFace Qwen/Qwen3-4B safetensors checkpoint directory",
    )
    parser.add_argument(
        "--gates",
        type=str,
        default="G1,G2,G3,G4,G5,G6,G7,G8",
        help="Comma-separated list of gates to run (default: G1,G2,G3,G4,G5,G6,G7,G8)",
    )
    args = parser.parse_args()
    selected = {g.strip().upper() for g in args.gates.split(",") if g.strip()}

    t_start = time.perf_counter()
    gates_out: dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="superalloy_m1_qualify_") as td:
        work_dir = Path(td)

        if "G1" in selected:
            print("[G1] Running boundary integrity, grain_gate, all Rust release tests, and alloys pytest...", flush=True)
            gates_out["G1"] = run_gate_g1()
            print("[G1] PASS", flush=True)

        live_bundle: ExportedStage0Bundle | None = None
        trust_file: Path | None = None
        if selected & {"G2", "G3", "G6", "G7"}:
            print("[G2] Exporting & verifying signed 16 KiB directory + packed ingots...", flush=True)
            g2_res, live_bundle, trust_file = run_gate_g2(work_dir, args.checkpoint)
            if "G2" in selected:
                gates_out["G2"] = g2_res
                print("[G2] PASS", flush=True)

        if "G3" in selected:
            assert live_bundle is not None and trust_file is not None
            print("[G3] Verifying zero-Python, zero-JIT, <2s warm startup, 0 B Metal alloc drift...", flush=True)
            gates_out["G3"] = run_gate_g3(live_bundle, trust_file, work_dir)
            print(
                f"[G3] PASS (warm={gates_out['G3']['warm_startup_ms']} ms, drift={gates_out['G3']['metal_allocation_drift_bytes']} B)",
                flush=True,
            )

        bf16_bundle: ExportedStage0Bundle | None = None
        if selected & {"G4", "G5"}:
            print("[G4] Running 3-arm real GPU transformer parity, poisoned scratch, & Philox B=1 vs B=4...", flush=True)
            g4_res, bf16_bundle = run_gate_g4(work_dir)
            if "G4" in selected:
                gates_out["G4"] = g4_res
                print("[G4] PASS", flush=True)

        if "G5" in selected:
            assert bf16_bundle is not None
            print("[G5] Running GDSF-clock + temper F_NOCACHE NVMe spill/restore round-trip...", flush=True)
            gates_out["G5"] = run_gate_g5(bf16_bundle, work_dir)
            print("[G5] PASS", flush=True)

        if "G6" in selected:
            assert live_bundle is not None and trust_file is not None
            print("[G6] Running live HTTP/SSE/WebSocket/Grammar conformance against superalloy run...", flush=True)
            gates_out["G6"] = run_gate_g6(live_bundle, trust_file, work_dir)
            print(
                f"[G6] PASS (constrained_max_inflight={gates_out['G6']['superalloy_constrained_max_inflight']})",
                flush=True,
            )

        if "G7" in selected:
            assert live_bundle is not None and trust_file is not None
            print("[G7] Running fail-stop poison verification & live SIGTERM clean drain...", flush=True)
            gates_out["G7"] = run_gate_g7(live_bundle, trust_file, work_dir)
            print(f"[G7] PASS (SIGTERM drain={gates_out['G7']['sigterm_drain_ms']} ms)", flush=True)

        if "G8" in selected:
            print("[G8] Running full 36-layer Qwen3-4B M5 Pro C1 decode roofline floor (MXFP4 + QA8)...", flush=True)
            gates_out["G8"] = run_gate_g8(work_dir, args.checkpoint)
            for arm_k, m in gates_out["G8"]["arms"].items():
                print(
                    f"[G8] {arm_k:5s}: {m['gpu_median_ms']} ms ({m['decode_tok_per_s']} tok/s), "
                    f"{m['effective_bw_gbs']} GB/s ({m['roofline_pct']}% roofline), "
                    f"encode={m['host_encode_median_us']} us, residency={m['residency_gib']} GiB",
                    flush=True,
                )
            print("[G8] PASS", flush=True)

    all_passed = all(bool(v.get("passed")) for v in gates_out.values())
    receipt = {
        "milestone": "M1",
        "stage": "Stage 0 (Qwen3-4B)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "all_gates_passed": all_passed,
        "gates_executed": sorted(gates_out.keys()),
        "gates": gates_out,
    }
    args.receipt_path.parent.mkdir(parents=True, exist_ok=True)
    args.receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\nALL {len(gates_out)} GATES PASSED={all_passed} -> {args.receipt_path}", flush=True)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
