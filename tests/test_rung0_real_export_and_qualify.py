"""Tests for Rung 0 synthetic HF sharded checkpoint export, external loader wiring, and qualify_rung0_real."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import struct
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import superalloy_crucible as crucible
import torch
from safetensors.torch import save_file as safetensors_save_torch

from alloys.recipes.qwen3_dense import (
    Qwen3DenseConfig,
    Stage0MetalRunner,
    build_prepared_artifacts,
    export_stage0_ingot,
    load_external_qwen3_weights,
    load_hf_frontend_assets,
    load_hf_qwen3_weights,
)
from alloys.recipes.qwen3_dense.exporter import STAGE0_GLUE_MSL, _bundle_op_to_replay_op
from alloys.reference.qwen3_dense import Qwen3ModelReference, make_seeded_qwen3_reference


def _write_synthetic_sharded_hf_checkpoint(
    ckpt_dir: Path,
    cfg: Qwen3DenseConfig,
) -> tuple[Qwen3ModelReference, str]:
    """Write a realistic sharded HF checkpoint with index.json, stray safetensors, tokenizer, and chat_template."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ref = make_seeded_qwen3_reference(
        cfg,
        seed=20261216,
        dtype=torch.float32,
        max_rope_len=512,
        initializer_range=0.02,
        residual_scale=1.0 / math.sqrt(2.0 * cfg.num_hidden_layers),
    )
    w = ref.weights

    cfg_doc = {
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "num_hidden_layers": cfg.num_hidden_layers,
        "hidden_size": cfg.hidden_size,
        "intermediate_size": cfg.intermediate_size,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "head_dim": cfg.head_dim,
        "vocab_size": cfg.vocab_size,
        "rms_norm_eps": cfg.rms_norm_eps,
        "rope_theta": cfg.rope_theta,
        "max_position_embeddings": cfg.max_position_embeddings,
        "tie_word_embeddings": True,
        "attention_bias": False,
        "hidden_act": "silu",
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg_doc, indent=2), encoding="utf-8")

    shard1_name = "model-00001-of-00002.safetensors"
    shard2_name = "model-00002-of-00002.safetensors"

    shard1: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": w.embed_tokens.to(torch.bfloat16),
    }
    shard2: dict[str, torch.Tensor] = {
        "model.norm.weight": w.final_norm.to(torch.bfloat16),
    }
    for idx, lw in enumerate(w.layers):
        p = f"model.layers.{idx}"
        target = shard1 if idx == 0 else shard2
        target[f"{p}.input_layernorm.weight"] = lw.input_layernorm.to(torch.bfloat16)
        target[f"{p}.self_attn.q_proj.weight"] = lw.q_proj.to(torch.bfloat16)
        target[f"{p}.self_attn.k_proj.weight"] = lw.k_proj.to(torch.bfloat16)
        target[f"{p}.self_attn.v_proj.weight"] = lw.v_proj.to(torch.bfloat16)
        target[f"{p}.self_attn.o_proj.weight"] = lw.o_proj.to(torch.bfloat16)
        target[f"{p}.self_attn.q_norm.weight"] = lw.q_norm.to(torch.bfloat16)
        target[f"{p}.self_attn.k_norm.weight"] = lw.k_norm.to(torch.bfloat16)
        target[f"{p}.post_attention_layernorm.weight"] = lw.post_attention_layernorm.to(torch.bfloat16)
        target[f"{p}.mlp.gate_proj.weight"] = lw.gate_proj.to(torch.bfloat16)
        target[f"{p}.mlp.up_proj.weight"] = lw.up_proj.to(torch.bfloat16)
        target[f"{p}.mlp.down_proj.weight"] = lw.down_proj.to(torch.bfloat16)

    safetensors_save_torch(shard1, str(ckpt_dir / shard1_name))
    safetensors_save_torch(shard2, str(ckpt_dir / shard2_name))

    # Plant a stray non-model safetensors file (e.g. a sidecar with a conflicting key name)
    # to prove model.safetensors.index.json prevents reading stray files!
    safetensors_save_torch(
        {"model.embed_tokens.weight": torch.zeros((4, 4), dtype=torch.float32)},
        str(ckpt_dir / "z_stray_sidecar.safetensors"),
    )

    weight_map = {k: shard1_name for k in shard1}
    weight_map.update({k: shard2_name for k in shard2})
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )

    tok_doc = {
        "version": "1.0",
        "added_tokens": [{"id": 256, "content": "<|im_end|>", "special": True}],
        "model": {
            "type": "BPE",
            "vocab": {chr(i) if 32 <= i < 127 else f"<0x{i:02X}>": i for i in range(256)},
            "merges": [],
        },
    }
    (ckpt_dir / "tokenizer.json").write_text(json.dumps(tok_doc), encoding="utf-8")

    custom_template = "{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}"
    (ckpt_dir / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": custom_template}),
        encoding="utf-8",
    )
    return ref, custom_template


def test_synthetic_hf_sharded_checkpoint_export_and_frontend_assets(tmp_path: Path) -> None:
    cfg = Qwen3DenseConfig(
        num_hidden_layers=2,
        hidden_size=512,
        intermediate_size=1024,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=128,
        vocab_size=512,
        max_position_embeddings=2048,
        context_limit=2048,
        page_tokens=64,
        tie_word_embeddings=True,
    )
    ckpt_dir = tmp_path / "hf_qwen3_sharded"
    _ref, expected_template = _write_synthetic_sharded_hf_checkpoint(ckpt_dir, cfg)

    loaded_cfg, loaded_weights = load_hf_qwen3_weights(ckpt_dir)
    assert loaded_cfg == cfg
    assert loaded_weights.lm_head is None
    assert loaded_weights.embed_tokens.shape == (cfg.vocab_size, cfg.hidden_size)
    assert len(loaded_weights.layers) == 2

    tok_bytes, ct_bytes = load_hf_frontend_assets(ckpt_dir, cfg.vocab_size)
    assert json.loads(tok_bytes.decode("utf-8"))["model"]["type"] == "BPE"
    assert ct_bytes.decode("utf-8") == expected_template

    ingot_path = tmp_path / "hf_export_mxfp4.safetensors"
    bundle = export_stage0_ingot(
        output_path=ingot_path,
        arm_name="mxfp4",
        checkpoint_dir=ckpt_dir,
        num_kv_pages=16,
        num_state_rows=8,
        max_scratch_tokens=32,
    )
    assert bundle.extra_metadata["chat_template_bytes"] == len(expected_template.encode("utf-8"))
    ver = crucible.verify_ingot(str(bundle.ingot_path), bundle.public_key_hex)
    assert ver["signature_verified"] is True
    assert ver["alignment_verified"] is True

    # Run zero-JIT Metal 4 replay and confirm finite agreement against FP32 reference on exact loaded weights.
    runner = Stage0MetalRunner(bundle)
    toks = [12, 45, 7, 199, 3, 88, 201, 14]
    pos = list(range(len(toks)))
    lg_gpu, _ = runner.run_prefill(
        toks, pos, pos, [0], kv_len=len(toks), q_offset=0, is_paged=True, poison_scratch=True
    )
    assert lg_gpu is not None and np.all(np.isfinite(lg_gpu))

    exact_ref = Qwen3ModelReference(loaded_cfg, loaded_weights, max_rope_len=256)
    with torch.no_grad():
        lg_ref = exact_ref.forward(
            torch.tensor(toks, dtype=torch.long), torch.tensor(pos, dtype=torch.long)
        ).numpy()
    r = lg_ref.astype(np.float64)
    t = lg_gpu.astype(np.float64)
    r_lp = r - np.max(r, axis=-1, keepdims=True)
    r_lp -= np.log(np.sum(np.exp(r_lp), axis=-1, keepdims=True))
    t_lp = t - np.max(t, axis=-1, keepdims=True)
    t_lp -= np.log(np.sum(np.exp(t_lp), axis=-1, keepdims=True))
    mean_kl = float(np.mean(np.sum(np.exp(r_lp) * (r_lp - t_lp), axis=-1)))
    assert mean_kl < 0.015


def test_external_source_format_mlx_and_gguf_delegation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt_dir = tmp_path / "ext_ckpt"
    ckpt_dir.mkdir()

    # Without smelt.preparation.loaders installed, both exporter & builder raise clear informative RuntimeErrors.
    if importlib.util.find_spec("smelt.preparation.loaders") is None:
        with pytest.raises(RuntimeError, match="smelt.preparation.loaders"):
            load_external_qwen3_weights(ckpt_dir, "mlx_affine")
        with pytest.raises(RuntimeError, match="smelt.preparation.loaders"):
            load_external_qwen3_weights(ckpt_dir, "gguf")
        with pytest.raises(RuntimeError, match="smelt.preparation.loaders"):
            build_prepared_artifacts(
                arm_name="qa8", checkpoint_path=ckpt_dir, source_format="mlx_affine"
            )

    # With a mock smelt.preparation.loaders mounted, verify clean delegation to open_mlx_affine & open_gguf.
    called: list[tuple[str, Path]] = []
    fake_cfg = {
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "num_hidden_layers": 28,
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 151936,
        "max_position_embeddings": 40960,
        "tie_word_embeddings": True,
    }

    class _FakeLoader:
        config = fake_cfg

    fake_loaders = types.ModuleType("smelt.preparation.loaders")

    def _open_mlx(path: Path) -> _FakeLoader:
        called.append(("mlx_affine", Path(path)))
        return _FakeLoader()

    def _open_gguf(path: Path) -> _FakeLoader:
        called.append(("gguf", Path(path)))
        return _FakeLoader()

    fake_loaders.open_mlx_affine = _open_mlx  # type: ignore[attr-defined]
    fake_loaders.open_gguf = _open_gguf  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "smelt.preparation.loaders", fake_loaders)

    art_mlx = build_prepared_artifacts(
        arm_name="qa8", checkpoint_path=ckpt_dir, source_format="mlx_affine"
    )
    art_gguf = build_prepared_artifacts(
        arm_name="qa8", checkpoint_path=ckpt_dir, source_format="gguf"
    )
    assert called == [("mlx_affine", ckpt_dir), ("gguf", ckpt_dir)]
    assert art_mlx.contract.model_id == "Qwen/Qwen3-1.7B"
    assert art_mlx.inspection_summary["source_format"] == "mlx_affine"
    assert art_gguf.inspection_summary["source_format"] == "gguf"


def test_qualify_rung0_real_synthetic_smoke_and_zero_env_toggles(tmp_path: Path) -> None:
    script_path = Path(__file__).resolve().parent.parent / "qualify" / "qualify_rung0_real.py"
    assert script_path.is_file()

    # Enforce zero environment-variable toggles in qualify_rung0_real.py.
    tree = ast.parse(script_path.read_text(encoding="utf-8"), filename=str(script_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            assert node.attr not in {"environ", "getenv"}, (
                f"Forbidden env-var access {node.attr!r} in {script_path}"
            )

    spec = importlib.util.spec_from_file_location("qualify_rung0_real", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    receipt_path = tmp_path / "rung0_unit_smoke.json"
    rc = mod.main(
        [
            "--synthetic-smoke",
            "--arms",
            "bf16,mxfp4,qa8",
            "--eval-tokens",
            "64",
            "--receipt-path",
            str(receipt_path),
        ]
    )
    assert rc == 0
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["synthetic_smoke"] is True
    assert receipt["smoke_passed"] is True
    assert receipt["arms_evaluated"] == ["bf16", "mxfp4", "qa8"]

    for arm in ("bf16", "mxfp4", "qa8"):
        entry = receipt["arms"][arm]
        assert entry["mean_kl"] < 0.015
        assert entry["p99_kl"] < 0.15
        assert entry["c1_decode_tok_s"] > 0.0
        assert entry["residency_gib"] <= 8.0
        assert entry["zero_jit_archive"] is True
        assert isinstance(entry["sample_generation"]["text"], str)
        assert entry["gates"]["mean_kl_pass"] is True
        assert entry["gates"]["p99_kl_pass"] is True
        assert entry["gates"]["rel_ppl_delta_pass"] is True
        assert entry["gates"]["residency_pass"] is True
    assert receipt["arms"]["bf16"]["gates"]["all_passed"] is True


def test_live_serving_value_source_bindings_and_real_gpu_prefill_decode_replay(tmp_path: Path) -> None:
    """Verify live-serving ValueSource wire contract and real Metal 4 GPU chunked prefill + decode."""
    assert "stage0_prepare_forge_step" not in STAGE0_GLUE_MSL
    assert "last_tok = 65" not in STAGE0_GLUE_MSL

    cfg = Qwen3DenseConfig(
        num_hidden_layers=2,
        hidden_size=512,
        intermediate_size=1024,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=128,
        vocab_size=512,
        max_position_embeddings=2048,
        context_limit=2048,
        page_tokens=64,
        tie_word_embeddings=True,
    )
    ckpt_dir = tmp_path / "hf_qwen3_live"
    _ref, _ = _write_synthetic_sharded_hf_checkpoint(ckpt_dir, cfg)
    # Add explicit eos_token_id to generation_config.json (matching HF Qwen3 format)
    eos_id = 256
    (ckpt_dir / "generation_config.json").write_text(
        json.dumps({"eos_token_id": [eos_id, 255]}),
        encoding="utf-8",
    )

    ingot_path = tmp_path / "live_bf16.safetensors"
    bundle = export_stage0_ingot(
        output_path=ingot_path,
        arm_name="bf16",
        checkpoint_dir=ckpt_dir,
        num_kv_pages=32,
        num_state_rows=16,
        max_scratch_tokens=64,
        for_live_serving=True,
    )
    ver = crucible.verify_ingot(str(bundle.ingot_path), bundle.public_key_hex)
    assert ver["signature_verified"] is True
    assert ver["alignment_verified"] is True
    assert bundle.extra_metadata["eos_token_ids"] == [eos_id, 255]

    expected_programs = {
        "prefill_128": ("prefill", 1, 128, 128, True),
        "terminal_prefill_128": ("terminal_prefill", 1, 128, 128, True),
        "prefill_256": ("prefill", 1, 256, 256, True),
        "terminal_prefill_256": ("terminal_prefill", 1, 256, 256, True),
        "decode_b1": ("decode", 1, 1, 0, False),
        "decode_b4": ("decode", 4, 4, 0, False),
    }
    graphs = {g["name"]: g for g in bundle.extra_metadata["graphs_contract"]}
    assert set(graphs.keys()) == set(expected_programs.keys())

    expected_sources = {2, 3, 5, 7, 9, 10, 14, 16, 17, 18, 21, 22}
    alloc_ids = bundle.alloc_ids
    for pname, (pkind, bcap, tcap, pcap, is_prefill) in expected_programs.items():
        g = graphs[pname]
        assert g["kind"] == pkind
        assert g["batch_capacity"] == bcap
        assert g["token_capacity"] == tcap
        assert g["prefill_capacity"] == pcap
        by_src = {inp["source"]: inp for inp in g["inputs"]}
        assert set(by_src.keys()) == expected_sources
        assert by_src[21] == {"allocation_id": alloc_ids["executor.frame_index"], "byte_offset": 0, "source": 21, "indexing": 1}
        assert by_src[22] == {"allocation_id": alloc_ids["executor.submission_sequence"], "byte_offset": 0, "source": 22, "indexing": 1}
        assert by_src[2] == {"allocation_id": alloc_ids["abi.request_slots"], "byte_offset": 0, "source": 2, "indexing": 2}
        assert by_src[3] == {"allocation_id": alloc_ids["abi.request_gens"], "byte_offset": 0, "source": 3, "indexing": 2}
        assert by_src[5] == {"allocation_id": alloc_ids["abi.query_lengths"], "byte_offset": 0, "source": 5, "indexing": 2}
        assert by_src[10] == {"allocation_id": alloc_ids["abi.page_block_table"], "byte_offset": 0, "source": 10, "indexing": 2}
        assert by_src[14] == {"allocation_id": alloc_ids["abi.consumed_tokens"], "byte_offset": 0, "source": 14, "indexing": 2}
        assert by_src[16] == {"allocation_id": alloc_ids["abi.rng_seeds"], "byte_offset": 0, "source": 16, "indexing": 2}
        assert by_src[17] == {"allocation_id": alloc_ids["abi.sampling_params"], "byte_offset": 0, "source": 17, "indexing": 2}
        assert by_src[18] == {"allocation_id": alloc_ids["abi.grammar_mask"], "byte_offset": 0, "source": 18, "indexing": 2}
        if is_prefill:
            assert by_src[7] == {"allocation_id": alloc_ids["abi.prompt_tokens"], "byte_offset": 0, "source": 7, "indexing": 4}
            assert by_src[9] == {"allocation_id": alloc_ids["abi.prompt_positions"], "byte_offset": 0, "source": 9, "indexing": 4}
        else:
            assert by_src[7] == {"allocation_id": alloc_ids["abi.decode_tokens"], "byte_offset": 0, "source": 7, "indexing": 2}
            assert by_src[9] == {"allocation_id": alloc_ids["abi.decode_positions"], "byte_offset": 0, "source": 9, "indexing": 2}

    # Verify serialized program ops use paged_extend for prefill (no hardcoded flash_prefill_nax)
    # and encoder-only Prefill skips philox_sample_f32.
    idx_to_fn = {idx: p["fn_name"] for idx, p in enumerate(bundle.pipelines)}
    progs_by_name = {p["name"]: p for p in bundle.program_bundle["programs"]}
    for pname in ("prefill_128", "prefill_256"):
        fns = [idx_to_fn[op["pipeline_idx"]] for op in progs_by_name[pname]["ops"]]
        assert "paged_extend_bf16" in fns
        assert "flash_prefill_nax_bf16" not in fns
        assert "philox_sample_f32" not in fns
        assert "stage0_finalize_prefill_only" in fns
    for pname in ("terminal_prefill_128", "terminal_prefill_256"):
        fns = [idx_to_fn[op["pipeline_idx"]] for op in progs_by_name[pname]["ops"]]
        assert "paged_extend_bf16" in fns
        assert "flash_prefill_nax_bf16" not in fns
        assert "philox_sample_f32" in fns
        assert "completion_finalize_abi6" in fns
        assert fns.count("gather_rows_bf16") == 2  # embedding lookup + final prompt row gather

    # Real Metal 4 GPU end-to-end execution of the baked live-serving programs!
    loaded_cfg, loaded_weights = load_hf_qwen3_weights(ckpt_dir)
    exact_ref = Qwen3ModelReference(loaded_cfg, loaded_weights, max_rope_len=512)
    runner = Stage0MetalRunner(bundle)
    max_pages = int(bundle.extra_metadata["max_pages_per_seq"])
    assert max_pages == 32  # context_limit=2048, page_tokens=64 -> 32 pages exact
    lane_cap = 4
    T = 8
    cr_stride = 16 + T
    mask_words = (cfg.vocab_size + 31) // 32
    allow_all_mask = [0xFFFFFFFF] * mask_words

    def _pack_sampling_params(rows: list[tuple[float, float, float, float, float, float, int, int]]) -> bytes:
        buf = bytearray()
        for row in rows:
            buf.extend(struct.pack("<6f2I", *row))
        return bytes(buf)

    def _write_i64(name: str, vals: list[int]) -> None:
        runner.replay.write_buffer(alloc_ids[name], np.asarray(vals, dtype=np.int64).tobytes(), 0)

    def _read_cr(frame_idx: int) -> np.ndarray:
        raw = runner.replay.read_buffer(
            alloc_ids["executor.completion_records"], 0, 2 * lane_cap * cr_stride * 8
        )
        return np.frombuffer(raw, dtype=np.int64).reshape(2, lane_cap, cr_stride)[frame_idx & 1].copy()

    def _kl(ref_row: np.ndarray, gpu_row: np.ndarray) -> float:
        r = ref_row.astype(np.float64)
        t = gpu_row.astype(np.float64)
        r_lp = r - np.max(r)
        r_lp -= np.log(np.sum(np.exp(r_lp)))
        t_lp = t - np.max(t)
        t_lp -= np.log(np.sum(np.exp(t_lp)))
        return float(np.sum(np.exp(r_lp) * (r_lp - t_lp)))

    def _replay_live(prog_name: str) -> None:
        ops = [_bundle_op_to_replay_op(op) for op in progs_by_name[prog_name]["ops"]]
        runner.replay.replay_program(ops, True)

    # Zero step_state and grammar_mask before starting
    runner.replay.write_buffer(alloc_ids["abi.step_state"], bytes(lane_cap * 4 * 8), 0)
    runner._write_u32("abi.grammar_mask", allow_all_mask + [0] * ((lane_cap - 1) * mask_words))

    # --- 1) Short dynamic prompt (q_len=17 < 128) on slot=2, gen=101, page=[3] via terminal_prefill_128 ---
    short_prompt = [(i * 29 + 7) % 250 for i in range(17)]
    runner._write_i32("executor.frame_index", [0])
    _write_i64("executor.submission_sequence", [1])
    runner._write_i32("abi.request_slots", [2, 0, 0, 0])
    _write_i64("abi.request_gens", [101, 0, 0, 0])
    runner._write_i32("abi.query_lengths", [17, 0, 0, 0])
    runner._write_i32("abi.prompt_tokens", short_prompt + [0] * (128 - 17))
    runner._write_i32("abi.prompt_positions", list(range(17)) + [-1] * (128 - 17))
    bt_short = [3] + [0] * (max_pages - 1)
    runner._write_i32("abi.page_block_table", bt_short + [0] * ((lane_cap - 1) * max_pages))
    _write_i64("abi.consumed_tokens", [0, 0, 0, 0])
    runner._write_u64("abi.rng_seeds", [0x123456789ABCDEF0, 0, 0, 0])
    runner.replay.write_buffer(
        alloc_ids["abi.sampling_params"],
        _pack_sampling_params([(0.6, 0.95, 0.0, 1.0, 0.0, 0.0, 20, 8)] + [(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0)] * 3),
        0,
    )
    _replay_live("terminal_prefill_128")

    lg_short_gpu = runner._read_logits(1)[0]
    with torch.no_grad():
        lg_short_ref = exact_ref.forward(
            torch.tensor(short_prompt, dtype=torch.long),
            torch.arange(len(short_prompt), dtype=torch.long),
        )[-1].numpy()
    assert _kl(lg_short_ref, lg_short_gpu) < 1e-4

    cr0 = _read_cr(0)
    assert cr0[0, 0] == 101  # generation
    assert cr0[0, 1] == 1    # submission_seq
    assert cr0[0, 2] == 17   # consumed_tokens
    assert cr0[0, 3] == 1    # generated_tokens
    assert cr0[0, 5] in (1, 2)  # ACTIVE or FINISHED_EOS
    assert cr0[0, 8] == 1    # emitted_count
    g_short0 = int(cr0[0, 4])
    assert 0 <= g_short0 < cfg.vocab_size
    assert int(cr0[0, 16]) == g_short0
    assert cr0[1, 5] == 0 and cr0[2, 5] == 0 and cr0[3, 5] == 0  # inactive lanes

    # --- 2) Multi-chunk prefill (128 + 19 = 147 tokens) on slot=1, gen=202, non-contiguous pages [2, 5, 1] ---
    long_prompt = [(i * 17 + 13) % 250 for i in range(147)]
    bt_long = [2, 5, 1] + [0] * (max_pages - 3)

    # Chunk 1: prefill_128 (tokens 0..128, encoder-only -> no emitted tokens)
    runner._write_i32("executor.frame_index", [1])
    _write_i64("executor.submission_sequence", [2])
    runner._write_i32("abi.request_slots", [1, 0, 0, 0])
    _write_i64("abi.request_gens", [202, 0, 0, 0])
    runner._write_i32("abi.query_lengths", [128, 0, 0, 0])
    runner._write_i32("abi.prompt_tokens", long_prompt[:128])
    runner._write_i32("abi.prompt_positions", list(range(128)))
    runner._write_i32("abi.page_block_table", bt_long + [0] * ((lane_cap - 1) * max_pages))
    _write_i64("abi.consumed_tokens", [0, 0, 0, 0])
    _replay_live("prefill_128")

    cr1 = _read_cr(1)
    assert cr1[0, 0] == 202
    assert cr1[0, 1] == 2
    assert cr1[0, 2] == 128  # consumed_tokens
    assert cr1[0, 3] == 0    # generated_tokens
    assert cr1[0, 4] == -1   # token_id
    assert cr1[0, 5] == 1    # ACTIVE
    assert cr1[0, 8] == 0    # emitted_count
    assert cr1[0, 12] == -1  # contract_reserved
    assert cr1[0, 13] == -1  # draft_cache_consumed

    # Chunk 2: terminal_prefill_128 (tokens 128..147, prev_consumed=128, q_len=19)
    runner._write_i32("executor.frame_index", [0])
    _write_i64("executor.submission_sequence", [3])
    runner._write_i32("abi.request_slots", [1, 0, 0, 0])
    _write_i64("abi.request_gens", [202, 0, 0, 0])
    runner._write_i32("abi.query_lengths", [19, 0, 0, 0])
    runner._write_i32("abi.prompt_tokens", long_prompt[128:] + [0] * (128 - 19))
    runner._write_i32("abi.prompt_positions", list(range(128, 147)) + [-1] * (128 - 19))
    runner._write_i32("abi.page_block_table", bt_long + [0] * ((lane_cap - 1) * max_pages))
    _write_i64("abi.consumed_tokens", [128, 0, 0, 0])
    runner._write_u64("abi.rng_seeds", [0xCAFEBABE00000001, 0, 0, 0])
    runner.replay.write_buffer(
        alloc_ids["abi.sampling_params"],
        _pack_sampling_params([(0.7, 0.95, 0.0, 1.0, 0.0, 0.0, 20, 3)] + [(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0)] * 3),
        0,
    )
    _replay_live("terminal_prefill_128")

    lg_chunk2_gpu = runner._read_logits(1)[0]
    with torch.no_grad():
        lg_long_ref = exact_ref.forward(
            torch.tensor(long_prompt, dtype=torch.long),
            torch.arange(len(long_prompt), dtype=torch.long),
        )[-1].numpy()
    assert _kl(lg_long_ref, lg_chunk2_gpu) < 1e-4

    cr2 = _read_cr(0)
    assert cr2[0, 2] == 147  # prev_consumed(128) + q_len(19)
    assert cr2[0, 3] == 1    # generated_tokens
    assert cr2[0, 8] == 1
    g_long0 = int(cr2[0, 4])
    assert 0 <= g_long0 < cfg.vocab_size

    # --- 3) Autoregressive decode_b1 at pos=147 feeding g_long0 ---
    runner._write_i32("executor.frame_index", [1])
    _write_i64("executor.submission_sequence", [4])
    runner._write_i32("abi.request_slots", [1, 0, 0, 0])
    _write_i64("abi.request_gens", [202, 0, 0, 0])
    runner._write_i32("abi.query_lengths", [1, 0, 0, 0])
    runner._write_i32("abi.decode_tokens", [g_long0, 0, 0, 0])
    runner._write_i32("abi.decode_positions", [147, -1, -1, -1])
    runner._write_i32("abi.page_block_table", bt_long + [0] * ((lane_cap - 1) * max_pages))
    _write_i64("abi.consumed_tokens", [147, 0, 0, 0])
    runner._write_u64("abi.rng_seeds", [0xCAFEBABE00000001, 0, 0, 0])
    runner.replay.write_buffer(
        alloc_ids["abi.sampling_params"],
        _pack_sampling_params([(0.7, 0.95, 0.0, 1.0, 0.0, 0.0, 20, 3)] + [(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0)] * 3),
        0,
    )
    _replay_live("decode_b1")

    lg_dec1_gpu = runner._read_logits(1)[0]
    seq_after_147 = long_prompt + [g_long0]
    with torch.no_grad():
        lg_dec1_ref = exact_ref.forward(
            torch.tensor(seq_after_147, dtype=torch.long),
            torch.arange(len(seq_after_147), dtype=torch.long),
        )[-1].numpy()
    assert _kl(lg_dec1_ref, lg_dec1_gpu) < 1e-4

    cr3 = _read_cr(1)
    assert cr3[0, 2] == 147  # consumed_tokens preserved
    assert cr3[0, 3] == 2    # generated_tokens incremented
    assert cr3[0, 5] in (1, 2)
    g_long1 = int(cr3[0, 4])
    assert 0 <= g_long1 < cfg.vocab_size

    # --- 4) Batched decode_b4 with 2 active lanes (lane 0=slot 1 pos 148, lane 1=slot 2 pos 17) ---
    runner._write_i32("executor.frame_index", [0])
    _write_i64("executor.submission_sequence", [5])
    runner._write_i32("abi.request_slots", [1, 2, 0, 0])
    _write_i64("abi.request_gens", [202, 101, 0, 0])
    runner._write_i32("abi.query_lengths", [1, 1, 0, 0])
    runner._write_i32("abi.decode_tokens", [g_long1, g_short0, 0, 0])
    runner._write_i32("abi.decode_positions", [148, 17, -1, -1])
    runner._write_i32("abi.page_block_table", bt_long + bt_short + [0] * (2 * max_pages))
    _write_i64("abi.consumed_tokens", [147, 17, 0, 0])
    runner._write_u64("abi.rng_seeds", [0xCAFEBABE00000001, 0x123456789ABCDEF0, 0, 0])
    runner.replay.write_buffer(
        alloc_ids["abi.sampling_params"],
        _pack_sampling_params([
            (0.7, 0.95, 0.0, 1.0, 0.0, 0.0, 20, 3),  # hits max_output_tokens=3 on this step!
            (0.6, 0.95, 0.0, 1.0, 0.0, 0.0, 20, 8),
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0),
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0),
        ]),
        0,
    )
    _replay_live("decode_b4")

    lg_b4_gpu = runner._read_logits(4)
    seq_long_148 = seq_after_147 + [g_long1]
    seq_short_17 = short_prompt + [g_short0]
    with torch.no_grad():
        lg_long_148_ref = exact_ref.forward(
            torch.tensor(seq_long_148, dtype=torch.long),
            torch.arange(len(seq_long_148), dtype=torch.long),
        )[-1].numpy()
        lg_short_17_ref = exact_ref.forward(
            torch.tensor(seq_short_17, dtype=torch.long),
            torch.arange(len(seq_short_17), dtype=torch.long),
        )[-1].numpy()
    assert _kl(lg_long_148_ref, lg_b4_gpu[0]) < 1e-4
    assert _kl(lg_short_17_ref, lg_b4_gpu[1]) < 1e-4

    cr4 = _read_cr(0)
    assert cr4[0, 3] == 3
    assert cr4[0, 5] in (2, 3)  # FINISHED_EOS or FINISHED_LENGTH (max_output_tokens=3!)
    assert cr4[1, 2] == 17
    assert cr4[1, 3] == 2
    assert cr4[1, 5] in (1, 2)
    assert cr4[2, 5] == 0 and cr4[3, 5] == 0

    # --- 5) Grammar mask forcing eos_id triggers FINISHED_EOS (status=2) cleanly ---
    eos_only_mask = [0] * mask_words
    eos_only_mask[eos_id // 32] = 1 << (eos_id % 32)
    runner._write_u32("abi.grammar_mask", eos_only_mask + [0] * ((lane_cap - 1) * mask_words))
    runner._write_i32("executor.frame_index", [1])
    _write_i64("executor.submission_sequence", [6])
    runner._write_i32("abi.request_slots", [2, 0, 0, 0])
    _write_i64("abi.request_gens", [101, 0, 0, 0])
    runner._write_i32("abi.query_lengths", [1, 0, 0, 0])
    runner._write_i32("abi.decode_tokens", [int(cr4[1, 4]), 0, 0, 0])
    runner._write_i32("abi.decode_positions", [18, -1, -1, -1])
    runner._write_i32("abi.page_block_table", bt_short + [0] * ((lane_cap - 1) * max_pages))
    _write_i64("abi.consumed_tokens", [17, 0, 0, 0])
    runner._write_u64("abi.rng_seeds", [0x123456789ABCDEF0, 0, 0, 0])
    runner.replay.write_buffer(
        alloc_ids["abi.sampling_params"],
        _pack_sampling_params([(0.6, 0.95, 0.0, 1.0, 0.0, 0.0, 20, 8)] + [(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0)] * 3),
        0,
    )
    _replay_live("decode_b1")
    cr5 = _read_cr(1)
    assert cr5[0, 4] == eos_id
    assert cr5[0, 5] == 2  # GRAIN_COMPLETION_STATUS_FINISHED_EOS
    assert cr5[0, 3] == 3  # slot 2 migrated from lane 1 -> lane 0 without losing gen_cnt!
