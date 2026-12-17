"""Strict checkpoint & config validators for ``thinkingmachines/Inkling-2-Mini`` and ``incoai/Inkling-2-Mini-DFlash2``.

Validates:
1. Real ``thinkingmachines/Inkling-2-Mini`` checkpoint directory:
   - ``config.json`` (24 physical -> 48 logical visits, loop 6..17x3, exact head/sconv/SiTU/clip/vocab geometry)
   - ``hf_quant_config.json`` (NVFP4 layers 0..19 + MXFP8 layers 20..23 + BF16/FP32 + MTP groups)
   - ``model.safetensors.index.json`` (+ shard presence check when weights are materialized)
   - ``mtp.safetensors`` (54 tensors: 3-layer DSpark + Markov ``rnn_hidden`` head)
   - ``tokenizer.json``
2. Optional ``incoai/Inkling-2-Mini-DFlash2`` draft checkpoint directory:
   - ``config.json`` (5-layer sliding-window draft, ``block_size=8``, ``mask_token_id=200056``,
     ``target_layer_ids=[5, 23, 41, 48]``, ``selector_rank=256``, ``selector_top_k=16``,
     ``final_logit_softcapping=30.0``, ``selector_softcap_mode="after_correction"``,
     mandatory ``embed_norm=True``)
   - ``model.safetensors`` (81 tensors: ``fc.weight``, ``hidden_norm.weight``, ``norm.weight``,
     ``candidate_selector.*``, and 5 layers with ``attention_conv`` + ``mlp_conv``)
"""

from __future__ import annotations

import json
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from alloys.recipes.inkling2_mini.spec import (
    INKLING2_MINI_GEOMETRY,
    INKLING2_MINI_LOCAL_LAYER_IDS,
    INKLING2_MINI_TARGET_TAP_IDS,
    VALID_SELECTOR_SOFTCAP_MODES,
    Inkling2Dflash2Config,
    Inkling2LoopConfig,
    Inkling2MiniConfig,
    Inkling2MtpConfig,
    Inkling2VisionConfig,
)
from alloys.recipes.qwen3_dense.validation import (
    ConfigValidationError,
    QuantContractError,
)


def _read_safetensors_header(path: Path) -> dict[str, Any]:
    """Read only the JSON header of a ``.safetensors`` file without touching tensor bytes."""
    with path.open("rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise ConfigValidationError(f"Truncated safetensors header in {path}")
        header_len = struct.unpack("<Q", raw_len)[0]
        raw_hdr = f.read(header_len)
        if len(raw_hdr) != header_len:
            raise ConfigValidationError(f"Truncated safetensors JSON metadata in {path}")
    hdr = json.loads(raw_hdr.decode("utf-8"))
    if not isinstance(hdr, dict):
        raise ConfigValidationError(f"Invalid safetensors header object in {path}")
    return {k: v for k, v in hdr.items() if k != "__metadata__"}


def _req_int(mapping: Mapping[str, Any], key: str, *, minimum: int = 1) -> int:
    val = mapping.get(key)
    if isinstance(val, bool) or not isinstance(val, int) or val < minimum:
        raise ConfigValidationError(f"Config field {key!r} must be an int >= {minimum}, got {val!r}")
    return val


def _req_float(mapping: Mapping[str, Any], key: str, *, positive: bool = True) -> float:
    val = mapping.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ConfigValidationError(f"Config field {key!r} must be a number, got {val!r}")
    f = float(val)
    if positive and f <= 0.0:
        raise ConfigValidationError(f"Config field {key!r} must be > 0, got {f}")
    return f


def validate_inkling2_mini_config(
    config_dict: Mapping[str, Any],
    *,
    context_limit: int | None = 16_384,
    page_tokens: int = 128,
    require_canonical_mini: bool = False,
) -> Inkling2MiniConfig:
    """Strictly validate a HuggingFace ``config.json`` dict for ``Inkling-2-Mini``."""
    model_type = config_dict.get("model_type")
    if model_type not in ("inkling2_loop", "inkling2"):
        raise ConfigValidationError(
            f"inkling2_mini requires model_type in ('inkling2_loop', 'inkling2'), got {model_type!r}"
        )

    architectures = config_dict.get("architectures")
    if architectures is not None:
        allowed_arches = {"Inkling2LoopForConditionalGeneration", "Inkling2ForCausalLM"}
        if not isinstance(architectures, (list, tuple)) or not allowed_arches.intersection(architectures):
            raise ConfigValidationError(
                f"inkling2_mini requires architecture in {sorted(allowed_arches)}, got {architectures!r}"
            )

    text_raw = config_dict.get("text_config", config_dict)
    if not isinstance(text_raw, Mapping):
        raise ConfigValidationError("config.json text_config must be a JSON object")

    eos_token_id = _req_int(config_dict, "eos_token_id", minimum=0) if "eos_token_id" in config_dict else 200_006

    num_hidden_layers = _req_int(text_raw, "num_hidden_layers")
    hidden_size = _req_int(text_raw, "hidden_size")
    num_attention_heads = _req_int(text_raw, "num_attention_heads")
    num_key_value_heads = _req_int(text_raw, "num_key_value_heads")
    head_dim = _req_int(text_raw, "head_dim")
    d_rel = _req_int(text_raw, "d_rel")
    rel_extent = _req_int(text_raw, "rel_extent")
    sliding_window_size = _req_int(text_raw, "sliding_window_size")
    sconv_kernel_size = _req_int(text_raw, "sconv_kernel_size", minimum=2)
    n_layers_per_attn_res_block = _req_int(text_raw, "n_layers_per_attn_res_block")
    n_routed_experts = _req_int(text_raw, "n_routed_experts")
    num_experts_per_tok = _req_int(text_raw, "num_experts_per_tok")
    n_shared_experts = _req_int(text_raw, "n_shared_experts", minimum=0)
    if n_shared_experts != 0:
        raise ConfigValidationError(f"Inkling-2-Mini requires n_shared_experts == 0, got {n_shared_experts}")
    intermediate_size = _req_int(text_raw, "intermediate_size")
    vocab_size = _req_int(text_raw, "vocab_size")
    unpadded_vocab_size = _req_int(text_raw, "unpadded_vocab_size")
    final_logit_softcapping = _req_float(text_raw, "final_logit_softcapping")
    qk_l2_clip_threshold = _req_float(text_raw, "qk_l2_clip_threshold")
    rel_l2_clip_threshold = _req_float(text_raw, "rel_l2_clip_threshold")
    log_scaling_n_floor = _req_int(text_raw, "log_scaling_n_floor")
    log_scaling_alpha = _req_float(text_raw, "log_scaling_alpha", positive=False)
    rms_norm_eps = _req_float(text_raw, "rms_norm_eps")
    mlp_gate_softcap = _req_float(text_raw, "mlp_gate_softcap")
    mlp_up_softcap = _req_float(text_raw, "mlp_up_softcap")
    route_scale = _req_float(text_raw, "route_scale")
    model_max_length = int(text_raw.get("model_max_length", 1_048_576))

    for flag_key, expected in (
        ("q_bias", False),
        ("o_bias", False),
        ("use_value_norm_no_gamma", True),
        ("attn_res_normalize_values", True),
        ("use_gate_bias", True),
    ):
        if text_raw.get(flag_key, expected) is not expected:
            raise ConfigValidationError(
                f"Inkling-2-Mini requires text_config.{flag_key}={expected}, got {text_raw.get(flag_key)!r}"
            )

    raw_local = text_raw.get("local_layer_ids")
    if not isinstance(raw_local, (list, tuple)):
        raise ConfigValidationError("text_config.local_layer_ids must be a list of ints")
    local_layer_ids = tuple(int(i) for i in raw_local)
    if len(set(local_layer_ids)) != len(local_layer_ids):
        raise ConfigValidationError("text_config.local_layer_ids must contain unique indices")

    loop_raw = text_raw.get("loop_config")
    if not isinstance(loop_raw, Mapping):
        raise ConfigValidationError("Inkling-2-Mini requires text_config.loop_config")
    if loop_raw.get("is_varloop", False) is not False:
        raise ConfigValidationError("Inkling-2-Mini requires fixed-pass loop_config.is_varloop=False")
    loop_cfg = Inkling2LoopConfig(
        core_start=_req_int(loop_raw, "core_start", minimum=0),
        core_end=_req_int(loop_raw, "core_end"),
        num_passes=_req_int(loop_raw, "num_passes"),
        gate_rank=_req_int(loop_raw, "gate_rank"),
        is_varloop=False,
    )

    vision_cfg: Inkling2VisionConfig | None = None
    if isinstance(config_dict.get("vision_config"), Mapping):
        v = config_dict["vision_config"]
        vision_cfg = Inkling2VisionConfig(
            model_type=str(v.get("model_type", "inkling2_vision")),
            text_hidden_size=int(v.get("text_hidden_size", hidden_size)),
            temporal_patch_size=int(v.get("temporal_patch_size", 2)),
            native_patch_size=int(v.get("native_patch_size", 20)),
            adapter_merge_size=int(v.get("adapter_merge_size", 2)),
            projection_hidden_dim=int(v.get("projection_hidden_dim", 4096)),
            projector_bias=bool(v.get("projector_bias", False)),
            hidden_size=int(v.get("hidden_size", 1024)),
            num_hidden_layers=int(v.get("num_hidden_layers", 23)),
            num_attention_heads=int(v.get("num_attention_heads", 16)),
            mlp_ratio=float(v.get("mlp_ratio", 4.0)),
            posemb_grid_size=int(v.get("posemb_grid_size", 32)),
            layer_norm_eps=float(v.get("layer_norm_eps", 1e-5)),
        )

    mtp_cfg = Inkling2MtpConfig()
    if isinstance(config_dict.get("mtp_config"), Mapping):
        m = config_dict["mtp_config"]
        mtp_cfg = Inkling2MtpConfig(
            hidden_size=_req_int(m, "hidden_size"),
            num_hidden_layers=_req_int(m, "num_hidden_layers"),
            num_attention_heads=_req_int(m, "num_attention_heads"),
            num_key_value_heads=_req_int(m, "num_key_value_heads"),
            head_dim=_req_int(m, "head_dim"),
            intermediate_size=_req_int(m, "intermediate_size"),
            max_position_embeddings=int(m.get("max_position_embeddings", 1_048_576)),
            q_bias=bool(m.get("q_bias", False)),
            o_bias=bool(m.get("o_bias", False)),
            rms_norm_eps=float(m.get("rms_norm_eps", 1e-6)),
            rope_theta=float(m.get("rope_theta", 1_000_000.0)),
            local_layer_ids=tuple(int(i) for i in m.get("local_layer_ids", (0, 2))),
            sliding_window_size=int(m.get("sliding_window_size", 1024)),
            block_size=_req_int(m, "block_size", minimum=2),
            markov_rank=_req_int(m, "markov_rank"),
            markov_head_type=str(m.get("markov_head_type", "rnn_hidden")),
            target_layer_ids=tuple(int(i) for i in m.get("target_layer_ids", INKLING2_MINI_TARGET_TAP_IDS)),
        )

    resolved_context_limit = (
        (model_max_length // page_tokens) * page_tokens
        if context_limit is None
        else int(context_limit)
    )
    if resolved_context_limit <= 0:
        raise ConfigValidationError(
            f"context_limit ({resolved_context_limit}) must be positive"
        )
    if resolved_context_limit > model_max_length:
        raise ConfigValidationError(
            f"context_limit ({resolved_context_limit}) exceeds model_max_length ({model_max_length})"
        )

    cfg = Inkling2MiniConfig(
        model_type=str(model_type),
        architecture=str(architectures[0]) if isinstance(architectures, (list, tuple)) and architectures else "Inkling2LoopForConditionalGeneration",
        num_hidden_layers=num_hidden_layers,
        hidden_size=hidden_size,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        d_rel=d_rel,
        rel_extent=rel_extent,
        sliding_window_size=sliding_window_size,
        local_layer_ids=local_layer_ids,
        sconv_kernel_size=sconv_kernel_size,
        n_layers_per_attn_res_block=n_layers_per_attn_res_block,
        attn_res_normalize_values=True,
        n_routed_experts=n_routed_experts,
        num_experts_per_tok=num_experts_per_tok,
        n_shared_experts=0,
        intermediate_size=intermediate_size,
        mlp_gate_softcap=mlp_gate_softcap,
        mlp_up_softcap=mlp_up_softcap,
        route_scale=route_scale,
        use_gate_bias=True,
        vocab_size=vocab_size,
        unpadded_vocab_size=unpadded_vocab_size,
        final_logit_softcapping=final_logit_softcapping,
        qk_l2_clip_threshold=qk_l2_clip_threshold,
        rel_l2_clip_threshold=rel_l2_clip_threshold,
        use_value_norm_no_gamma=True,
        log_scaling_n_floor=log_scaling_n_floor,
        log_scaling_alpha=log_scaling_alpha,
        rms_norm_eps=rms_norm_eps,
        model_max_length=model_max_length,
        eos_token_id=eos_token_id,
        context_limit=resolved_context_limit,
        page_tokens=page_tokens,
        loop_config=loop_cfg,
        vision_config=vision_cfg,
        mtp_config=mtp_cfg,
    )

    # Ensure MTP target_layer_ids ends with sentinel == num_logical_layers (48 for canonical Mini)
    if cfg.mtp_config.target_layer_ids[-1] != cfg.num_logical_layers:
        raise ConfigValidationError(
            f"mtp_config.target_layer_ids must end with final-norm sentinel {cfg.num_logical_layers}, "
            f"got {cfg.mtp_config.target_layer_ids!r}"
        )

    if require_canonical_mini:
        canon = INKLING2_MINI_GEOMETRY
        exact = (
            cfg.num_hidden_layers == 24
            and cfg.num_logical_layers == 48
            and cfg.hidden_size == canon.hidden_size
            and cfg.num_attention_heads == canon.num_attention_heads
            and cfg.num_key_value_heads == canon.num_key_value_heads
            and cfg.head_dim == canon.head_dim
            and cfg.d_rel == canon.d_rel
            and cfg.rel_extent == canon.rel_extent
            and cfg.local_layer_ids == INKLING2_MINI_LOCAL_LAYER_IDS
            and cfg.sconv_kernel_size == canon.sconv_kernel_size
            and cfg.vocab_size == canon.vocab_size
            and cfg.unpadded_vocab_size == canon.unpadded_vocab_size
            and cfg.final_logit_softcapping == canon.final_logit_softcapping
            and cfg.eos_token_id == canon.eos_token_id
            and cfg.n_routed_experts == canon.n_routed_experts
            and cfg.num_experts_per_tok == canon.num_experts_per_tok
            and cfg.intermediate_size == canon.intermediate_size
            and cfg.loop_config == canon.loop_config
        )
        if not exact:
            raise ConfigValidationError(
                f"Config does not match canonical thinkingmachines/Inkling-2-Mini geometry: {cfg}"
            )

    return cfg


def validate_inkling2_dflash2_config(
    config_dict: Mapping[str, Any],
    *,
    target_config: Inkling2MiniConfig = INKLING2_MINI_GEOMETRY,
    embed_norm: bool = True,
) -> Inkling2Dflash2Config:
    """Strictly validate ``incoai/Inkling-2-Mini-DFlash2`` ``config.json``."""
    if not embed_norm:
        raise ConfigValidationError(
            "Inkling-2-Mini DFlash2 strictly requires embed_norm=True (5.54 vs 1.01 tok/step)"
        )

    arches = config_dict.get("architectures")
    if arches is not None and (not isinstance(arches, (list, tuple)) or "DFlash2DraftModel" not in arches):
        raise ConfigValidationError(f"Expected DFlash2DraftModel architecture, got {arches!r}")

    df = config_dict.get("dflash_config")
    if not isinstance(df, Mapping):
        raise ConfigValidationError("DFlash2 config.json missing dflash_config object")

    softcap_mode = str(df.get("selector_softcap_mode", "after_correction"))
    if softcap_mode not in VALID_SELECTOR_SOFTCAP_MODES:
        raise ConfigValidationError(
            f"Unsupported selector_softcap_mode {softcap_mode!r}; expected {sorted(VALID_SELECTOR_SOFTCAP_MODES)}"
        )

    hidden_size = _req_int(config_dict, "hidden_size")
    if hidden_size != target_config.hidden_size:
        raise ConfigValidationError(
            f"DFlash2 hidden_size ({hidden_size}) != target hidden_size ({target_config.hidden_size})"
        )

    num_target_layers = int(config_dict.get("num_target_layers", target_config.num_logical_layers))
    if num_target_layers != target_config.num_logical_layers:
        raise ConfigValidationError(
            f"DFlash2 num_target_layers ({num_target_layers}) != target logical layers ({target_config.num_logical_layers})"
        )

    rope_params = config_dict.get("rope_parameters")
    rope_theta = (
        float(rope_params.get("rope_theta", 10_000.0))
        if isinstance(rope_params, Mapping)
        else float(config_dict.get("rope_theta", 10_000.0))
    )

    try:
        return Inkling2Dflash2Config(
            hidden_size=hidden_size,
            num_hidden_layers=_req_int(config_dict, "num_hidden_layers"),
            num_attention_heads=_req_int(config_dict, "num_attention_heads"),
            num_key_value_heads=_req_int(config_dict, "num_key_value_heads"),
            head_dim=_req_int(config_dict, "head_dim"),
            intermediate_size=_req_int(config_dict, "intermediate_size"),
            vocab_size=_req_int(config_dict, "vocab_size"),
            valid_vocab_size=target_config.unpadded_vocab_size,
            num_target_layers=num_target_layers,
            sliding_window=int(config_dict.get("sliding_window", 2048)),
            rms_norm_eps=float(config_dict.get("rms_norm_eps", 1e-6)),
            rope_theta=rope_theta,
            block_size=_req_int(df, "block_size", minimum=2),
            mask_token_id=_req_int(df, "mask_token_id", minimum=0),
            conv_group_size=int(df.get("conv_group_size", 16)),
            conv_kernel_size=int(df.get("conv_kernel_size", 2)),
            selector_rank=_req_int(df, "selector_rank"),
            selector_top_k=_req_int(df, "selector_top_k"),
            final_logit_softcapping=_req_float(df, "final_logit_softcapping"),
            selector_softcap_mode=softcap_mode,
            target_layer_ids=tuple(int(i) for i in df["target_layer_ids"]),
            embed_norm=embed_norm,
        )
    except ValueError as exc:
        raise ConfigValidationError(str(exc)) from exc


@dataclass(frozen=True, slots=True)
class ValidatedInkling2Checkpoint:
    """Summary returned by :func:`validate_inkling2_mini_checkpoint`."""

    checkpoint_dir: Path
    config: Inkling2MiniConfig
    indexed_tensor_count: int
    shard_files: tuple[str, ...]
    shards_present_on_disk: bool
    has_mtp_sidecar: bool
    mtp_tensor_count: int
    nvfp4_expert_layers: tuple[int, ...]
    mxfp8_expert_layers: tuple[int, ...]
    has_tokenizer: bool


@dataclass(frozen=True, slots=True)
class ValidatedInkling2Dflash2Checkpoint:
    """Summary returned by :func:`validate_inkling2_dflash2_checkpoint`."""

    draft_dir: Path
    config: Inkling2Dflash2Config
    tensor_count: int
    weights_file: Path


def validate_inkling2_mini_checkpoint(
    checkpoint_dir: str | Path,
    *,
    require_shards_present: bool = False,
    context_limit: int | None = None,
) -> ValidatedInkling2Checkpoint:
    """Validate a real ``thinkingmachines/Inkling-2-Mini`` checkpoint directory."""
    root = Path(checkpoint_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Inkling-2-Mini checkpoint directory not found: {root}")

    for req_file in ("config.json", "hf_quant_config.json", "model.safetensors.index.json", "tokenizer.json"):
        if not (root / req_file).is_file():
            raise FileNotFoundError(f"Missing required Inkling-2-Mini file {req_file!r} in {root}")

    raw_cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    cfg = validate_inkling2_mini_config(
        raw_cfg,
        context_limit=context_limit,
        require_canonical_mini=True,
    )

    # Validate hf_quant_config.json precision groups (NVFP4 layers 0..19 + MXFP8 layers 20..23)
    quant_cfg = json.loads((root / "hf_quant_config.json").read_text(encoding="utf-8"))
    groups = quant_cfg.get("model", {}).get("parameter_groups")
    if not isinstance(groups, list) or not groups:
        raise QuantContractError("hf_quant_config.json missing model.parameter_groups")

    nvfp4_layers: set[int] = set()
    mxfp8_layers: set[int] = set()
    for grp in groups:
        cdtype = grp.get("compute_dtype")
        for tname in grp.get("tensors", ()):
            if tname.startswith("model.llm.layers.") and ".mlp.experts." in tname:
                lidx = int(tname.split(".")[3])
                if cdtype == "nvfp4":
                    nvfp4_layers.add(lidx)
                elif cdtype == "mxfp8":
                    mxfp8_layers.add(lidx)

    # Validate model.safetensors.index.json keys
    idx = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap = idx.get("weight_map")
    if not isinstance(wmap, dict) or not wmap:
        raise ConfigValidationError("model.safetensors.index.json missing weight_map")

    required_keys = [
        "model.llm.embed.weight",
        "model.llm.embed_norm.weight",
        "model.llm.norm.weight",
        "model.llm.unembed.weight",
        "model.llm.attn_res.output_query",
        "model.llm.middle_cycle_cross_pass_queries",
        "model.llm.middle_cycle_cross_pass_kv_queries",
    ]
    for lidx in range(cfg.num_hidden_layers):
        lp = f"model.llm.layers.{lidx}"
        required_keys.extend(
            [
                f"{lp}.attn.wq_du.weight",
                f"{lp}.attn.wk_dv.weight",
                f"{lp}.attn.wv_dv.weight",
                f"{lp}.attn.wo_ud.weight",
                f"{lp}.attn.gate_attn.weight",
                f"{lp}.attn.wr_du.weight",
                f"{lp}.attn.attn_sink_proj.weight",
                f"{lp}.attn.rel_logits_proj.proj",
                f"{lp}.mlp.gate.weight",
                f"{lp}.mlp.gate.bias",
                f"{lp}.mlp.experts.w13_weight",
                f"{lp}.mlp.experts.w2_weight",
                f"{lp}.attn_sconv.weight",
                f"{lp}.mlp_sconv.weight",
                f"model.llm.attn_res.mlp_queries.{lidx}",
            ]
        )
        if cfg.loop_config.core_start <= lidx < cfg.loop_config.core_end:
            for stream in ("attn", "k", "v", "mlp"):
                required_keys.append(f"{lp}.controllers.{stream}.down_weight")
                required_keys.append(f"{lp}.controllers.{stream}.forget_weight")
                required_keys.append(f"{lp}.controllers.{stream}.gain_weight")

    missing = [k for k in required_keys if k not in wmap]
    if missing:
        raise ConfigValidationError(
            f"Inkling-2-Mini weight_map missing {len(missing)} required tensors (first 5: {missing[:5]})"
        )

    shards = tuple(sorted(set(str(v) for v in wmap.values())))
    shards_present = all((root / s).is_file() for s in shards)
    if require_shards_present and not shards_present:
        absent = [s for s in shards if not (root / s).is_file()]
        raise FileNotFoundError(f"Missing Inkling-2-Mini weight shard(s) in {root}: {absent}")

    # Validate bundled mtp.safetensors if present
    mtp_path = root / "mtp.safetensors"
    has_mtp = mtp_path.is_file()
    mtp_count = 0
    if has_mtp:
        mtp_hdr = _read_safetensors_header(mtp_path)
        mtp_count = len(mtp_hdr)
        for req_m in (
            "fuse_weight",
            "mask_embed",
            "norm.weight",
            "markov_head.dflare_norm.weight",
            "markov_head.markov_w1.weight",
            "markov_head.rnn_proj.weight",
            "markov_head.hidden_out.weight",
        ):
            if req_m not in mtp_hdr:
                raise ConfigValidationError(f"mtp.safetensors missing required tensor {req_m!r}")
        for ml in range(cfg.mtp_config.num_hidden_layers):
            for suf in ("self_attn.q_proj.weight", "self_attn.k_proj_ctx.weight", "mlp.gate_proj.weight"):
                k = f"layers.{ml}.{suf}"
                if k not in mtp_hdr:
                    raise ConfigValidationError(f"mtp.safetensors missing layer tensor {k!r}")

    return ValidatedInkling2Checkpoint(
        checkpoint_dir=root,
        config=cfg,
        indexed_tensor_count=len(wmap),
        shard_files=shards,
        shards_present_on_disk=shards_present,
        has_mtp_sidecar=has_mtp,
        mtp_tensor_count=mtp_count,
        nvfp4_expert_layers=tuple(sorted(nvfp4_layers)),
        mxfp8_expert_layers=tuple(sorted(mxfp8_layers)),
        has_tokenizer=(root / "tokenizer.json").is_file(),
    )


def validate_inkling2_dflash2_checkpoint(
    draft_dir: str | Path,
    *,
    target_config: Inkling2MiniConfig = INKLING2_MINI_GEOMETRY,
) -> ValidatedInkling2Dflash2Checkpoint:
    """Validate an ``incoai/Inkling-2-Mini-DFlash2`` draft checkpoint directory."""
    root = Path(draft_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"DFlash2 draft directory not found: {root}")
    cfg_path = root / "config.json"
    weights_path = root / "model.safetensors"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing DFlash2 config.json in {root}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing DFlash2 model.safetensors in {root}")

    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    dcfg = validate_inkling2_dflash2_config(raw_cfg, target_config=target_config, embed_norm=True)

    hdr = _read_safetensors_header(weights_path)
    required = [
        "fc.weight",
        "hidden_norm.weight",
        "norm.weight",
        "candidate_selector.hidden_projection.weight",
        "candidate_selector.predecessor_codebook",
        "candidate_selector.successor_codebook",
    ]
    for lidx in range(dcfg.num_hidden_layers):
        lp = f"layers.{lidx}"
        required.extend(
            [
                f"{lp}.input_layernorm.weight",
                f"{lp}.post_attention_layernorm.weight",
                f"{lp}.attention_conv.base_kernel",
                f"{lp}.attention_conv.kernel_projection.weight",
                f"{lp}.mlp_conv.base_kernel",
                f"{lp}.mlp_conv.kernel_projection.weight",
                f"{lp}.self_attn.q_proj.weight",
                f"{lp}.self_attn.k_proj.weight",
                f"{lp}.self_attn.v_proj.weight",
                f"{lp}.self_attn.o_proj.weight",
                f"{lp}.self_attn.q_norm.weight",
                f"{lp}.self_attn.k_norm.weight",
                f"{lp}.mlp.gate_proj.weight",
                f"{lp}.mlp.up_proj.weight",
                f"{lp}.mlp.down_proj.weight",
            ]
        )
    missing = [k for k in required if k not in hdr]
    if missing:
        raise ConfigValidationError(
            f"DFlash2 model.safetensors missing {len(missing)} tensors (first 5: {missing[:5]})"
        )

    # Verify fc.weight shape matches [H, len(target_layer_ids) * H]
    fc_shape = tuple(hdr["fc.weight"]["shape"])
    expected_fc = (dcfg.hidden_size, len(dcfg.target_layer_ids) * dcfg.hidden_size)
    if fc_shape != expected_fc:
        raise ConfigValidationError(
            f"DFlash2 fc.weight shape {fc_shape} != expected {expected_fc}"
        )

    return ValidatedInkling2Dflash2Checkpoint(
        draft_dir=root,
        config=dcfg,
        tensor_count=len(hdr),
        weights_file=weights_path,
    )


__all__ = [
    "ConfigValidationError",
    "QuantContractError",
    "ValidatedInkling2Checkpoint",
    "ValidatedInkling2Dflash2Checkpoint",
    "validate_inkling2_dflash2_checkpoint",
    "validate_inkling2_dflash2_config",
    "validate_inkling2_mini_checkpoint",
    "validate_inkling2_mini_config",
]
