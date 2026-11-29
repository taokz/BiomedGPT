#!/usr/bin/env python3
"""Convert BiomedGPT checkpoints to the Hugging Face format of this package (config.json + model.safetensors +
tokenizer / processor files), loadable with `transformers.AutoModelForSeq2SeqLM` after `import biomedgpt.hf`.

Supported inputs
  * fairseq checkpoints produced by this repository (`checkpoint_best.pt`, `biomedgpt_base.pt`, ...):
        python -m biomedgpt.convert --fairseq checkpoint_best.pt --out checkpoints/biomedgpt-base-vqa-rad --trust-pickle
    The architecture and the task settings (patch_image_size, prompt_type, add_object, ...) are read from the pickled
    `cfg`; EMA weights (`extra_state.ema`, used by evaluate.py --ema-eval) are preferred when present unless --no-ema.
  * PanaceaAI transformers-fork repos (`config.json` + `pytorch_model.bin`, model_type "ofa"):
        python -m biomedgpt.convert --hf PanaceaAI/BiomedGPT-Base-Pretrained --out checkpoints/biomedgpt-base
    (the PanaceaAI base weights are bit-identical to biomedgpt_base.pt.)

Key mapping: parameter names equal the fairseq names; only buffers that are recomputed (`*.version`, `*_rp_bucket`,
`decoder.image_position_idx`) and the tied `decoder.embed_tokens` / `decoder.output_projection` copies are dropped.
The renames of the transformers fork are in `HF_FORK_RENAMES`.

Security note: fairseq `.pt` files are pickles. They are loaded with `weights_only=False` only when `--trust-pickle`
is given (the official checkpoints need it because they embed argparse/omegaconf objects).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from pathlib import Path

import torch

from biomedgpt.model import CONFIGS, BiomedGPT, BiomedGPTConfig

ASSETS = Path(__file__).resolve().parent / "assets"
DROP_KEYS = re.compile(r"^(encoder|decoder)\.(version|token_rp_bucket|image_rp_bucket|image_position_idx)$")
TIED = ("decoder.embed_tokens.weight", "decoder.output_projection.weight")

# fairseq arg name -> BiomedGPTConfig field (identity where omitted)
ARG_MAP = {
    "encoder_embed_dim": "d_model", "encoder_ffn_embed_dim": "ffn_dim", "encoder_attention_heads": "num_heads",
    "encoder_layers": "encoder_layers", "decoder_layers": "decoder_layers", "resnet_type": "resnet_type",
    "resnet_drop_path_rate": "resnet_drop_path_rate", "dropout": "dropout", "attention_dropout": "attention_dropout",
    "activation_dropout": "activation_dropout", "encoder_drop_path_rate": "encoder_drop_path_rate",
    "decoder_drop_path_rate": "decoder_drop_path_rate", "scale_attn": "scale_attn", "scale_fc": "scale_fc",
    "scale_heads": "scale_heads", "scale_resids": "scale_resids", "layernorm_embedding": "layernorm_embedding",
    "patch_layernorm_embedding": "patch_layernorm_embedding", "code_layernorm_embedding": "code_layernorm_embedding",
    "add_type_embedding": "add_type_embedding", "entangle_position_embedding": "entangle_position_embedding",
    "token_bucket_size": "token_bucket_size", "image_bucket_size": "image_bucket_size",
    "attn_scale_factor": "attn_scale_factor", "code_image_size": "code_image_size",
    "orig_patch_image_size": "orig_patch_image_size", "interpolate_position": "interpolate_position",
    "activation_fn": "activation", "max_source_positions": "max_source_positions",
    "max_target_positions": "max_target_positions", "freeze_resnet": "freeze_resnet",
}
# task-level settings worth carrying along for processing (not part of the network)
TASK_KEYS = ("patch_image_size", "num_bins", "code_dict_size", "max_src_length", "max_tgt_length",
             "imagenet_default_mean_and_std", "prompt_type", "add_object", "max_object_length", "constraint_range")

# PanaceaAI / OFA-Sys transformers fork -> fairseq names (verified against PanaceaAI/BiomedGPT-Base-Pretrained:
# 965 keys; only the NormFormer layer norms and the cross-attention block are named differently)
HF_FORK_RENAMES = [
    (r"^encoder\.(layers\.\d+)\.self_attn_mid_layer_norm\.", r"encoder.\1.attn_ln."),
    (r"^decoder\.(layers\.\d+)\.self_attn_mid_layer_norm\.", r"decoder.\1.self_attn_ln."),
    (r"^decoder\.(layers\.\d+)\.cross_attn_mid_layer_norm\.", r"decoder.\1.cross_attn_ln."),
    (r"^decoder\.(layers\.\d+)\.cross_attn_layer_norm\.", r"decoder.\1.encoder_attn_layer_norm."),
    (r"^decoder\.(layers\.\d+)\.cross_attn\.", r"decoder.\1.encoder_attn."),
    (r"^(encoder|decoder)\.(layers\.\d+)\.ffn_layer_norm\.", r"\1.\2.ffn_layernorm."),
]


def _namespace_to_dict(ns) -> dict:
    if ns is None:
        return {}
    if hasattr(ns, "__dict__") and not isinstance(ns, dict):
        return dict(vars(ns))
    try:  # omegaconf DictConfig
        from omegaconf import OmegaConf

        return OmegaConf.to_container(ns, resolve=True)
    except Exception:
        return dict(ns)


def config_from_fairseq(model_args: dict, task_args: dict | None = None,
                        vocab_size: int | None = None) -> tuple[BiomedGPTConfig, dict]:
    arch = model_args.get("arch") or model_args.get("_name") or ""
    preset = next((CONFIGS[n] for n in CONFIGS if f"ofa_{n}" == arch), None)
    if preset is None and arch == "ofa_huge":
        preset = CONFIGS["xlarge"]
    values = dict(preset or {})
    for src, dst in ARG_MAP.items():
        if model_args.get(src) is not None:
            values[dst] = model_args[src]
    if model_args.get("no_scale_embedding") is not None:
        values["scale_embedding"] = not model_args["no_scale_embedding"]
    values["num_heads"] = values.get("num_heads", values.get("encoder_attention_heads", 4))
    for k in ("num_bins", "code_dict_size"):
        if (task_args or {}).get(k) is not None:
            values[k] = task_args[k]
    if vocab_size is not None:
        values["vocab_size"] = vocab_size
    if model_args.get("disable_entangle") is False:
        # unify_transformer.py:1665: the ORIGINAL decoder adds absolute positions to the token embeddings whenever
        # --disable-entangle is absent (`entangle_position_embedding is not None` is always true for a bool). This
        # implementation has no such mode; every BiomedGPT script passes --disable-entangle, so refuse rather than
        # convert silently.
        raise ValueError("checkpoint was trained without --disable-entangle (the decoder adds absolute position "
                         "embeddings); biomedgpt/model.py does not implement that variant")
    if model_args.get("sync_bn"):
        raise ValueError("checkpoint was trained with --sync-bn (BatchNorm eps 1e-3); not representable in "
                         "BiomedGPTConfig")
    cfg = BiomedGPTConfig.from_dict(values)
    extra = {"source_arch": arch}
    for k in TASK_KEYS:
        v = (task_args or {}).get(k)
        if v is not None:
            extra[k] = v
    return cfg, extra


def clean_fairseq_state_dict(sd: dict, cfg: BiomedGPTConfig) -> dict:
    out = {}
    for k, v in sd.items():
        if DROP_KEYS.match(k) or k in TIED or k.startswith("classification_heads."):
            continue
        out[k] = v
    emb = out["encoder.embed_tokens.weight"]
    if emb.size(0) != cfg.vocab_size:
        raise ValueError(f"checkpoint vocab {emb.size(0)} != config vocab {cfg.vocab_size}")
    for name in ("encoder.embed_image_positions.weight", "decoder.embed_image_positions.weight"):
        want = cfg.image_bucket_size**2 + 1
        if out[name].size(0) < want:  # upgrade_state_dict_named pads with N(0, d^-0.5) rows
            pad = torch.empty(want - out[name].size(0), out[name].size(1)).normal_(0, out[name].size(1) ** -0.5)
            out[name] = torch.cat([out[name], pad.to(out[name].dtype)])
    return out


def _load_fairseq_file(path: str, trust_pickle: bool) -> dict:
    """torch.load with mmap so that a 12 GB xlarge file (weights + Adam state) converts on a 16 GB box."""
    def _load(weights_only: bool):
        try:
            return torch.load(path, map_location="cpu", weights_only=weights_only, mmap=True)
        except (RuntimeError, ValueError):  # legacy (non-zip) serialisation cannot be mmapped
            return torch.load(path, map_location="cpu", weights_only=weights_only)
    try:
        return _load(True)
    except Exception:
        if not trust_pickle:
            raise SystemExit("This checkpoint embeds pickled objects (argparse/omegaconf). Re-run with --trust-pickle "
                             "if you trust its origin.") from None
        return _load(False)


def convert_fairseq(path: str, out: str, use_ema: bool = True, trust_pickle: bool = False, dtype=None) -> BiomedGPT:
    state = _load_fairseq_file(path, trust_pickle)
    cfg_blob = state.get("cfg")
    if cfg_blob is not None:
        model_args, task_args = _namespace_to_dict(cfg_blob["model"]), _namespace_to_dict(cfg_blob["task"])
    else:
        model_args = task_args = _namespace_to_dict(state.get("args"))
    sd = state["model"]
    cfg, extra = config_from_fairseq(model_args, task_args, vocab_size=sd["encoder.embed_tokens.weight"].size(0))
    ema = (state.get("extra_state") or {}).get("ema")
    if use_ema and ema:
        print("using EMA weights from extra_state['ema'] (as the original --ema-eval does)")
        sd = {k: v for k, v in ema.items() if k in sd}
        extra["weights"] = "ema"
    sd = clean_fairseq_state_dict(sd, cfg)
    if dtype is not None:
        sd = {k: v.to(dtype) if v.is_floating_point() else v for k, v in sd.items()}
    model = BiomedGPT(cfg)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [m for m in missing if not m.startswith("decoder.embed_tokens.") and
               not m.startswith("decoder.output_projection.")]
    if missing or unexpected:
        raise ValueError(f"missing={missing[:10]} unexpected={unexpected[:10]}")
    model.save_pretrained(out, extra_config=extra)
    _copy_tokenizer(out, extra)
    return model


def fairseq_to_hf_fork_keys(sd: dict) -> dict:
    """Inverse of hf_fork_to_fairseq_keys (used to export to the PanaceaAI layout and in tests)."""
    inverse = [
        (r"^encoder\.(layers\.\d+)\.attn_ln\.", r"encoder.\1.self_attn_mid_layer_norm."),
        (r"^decoder\.(layers\.\d+)\.self_attn_ln\.", r"decoder.\1.self_attn_mid_layer_norm."),
        (r"^decoder\.(layers\.\d+)\.cross_attn_ln\.", r"decoder.\1.cross_attn_mid_layer_norm."),
        (r"^decoder\.(layers\.\d+)\.encoder_attn_layer_norm\.", r"decoder.\1.cross_attn_layer_norm."),
        (r"^decoder\.(layers\.\d+)\.encoder_attn\.", r"decoder.\1.cross_attn."),
        (r"^(encoder|decoder)\.(layers\.\d+)\.ffn_layernorm\.", r"\1.\2.ffn_layer_norm."),
    ]
    out = {}
    for k, v in sd.items():
        nk = k
        for pat, rep in inverse:
            nk = re.sub(pat, rep, nk)
        out[nk] = v
    return out


def hf_fork_to_fairseq_keys(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        nk = k
        for pat, rep in HF_FORK_RENAMES:
            nk = re.sub(pat, rep, nk)
        out[nk] = v
    return out


def config_from_hf_fork(hf_cfg: dict) -> tuple[BiomedGPTConfig, dict]:
    values = dict(
        vocab_size=hf_cfg["vocab_size"], d_model=hf_cfg["d_model"], encoder_layers=hf_cfg["encoder_layers"],
        decoder_layers=hf_cfg["decoder_layers"], num_heads=hf_cfg["encoder_attention_heads"],
        ffn_dim=hf_cfg["encoder_ffn_dim"], activation=hf_cfg.get("activation_function", "gelu"),
        dropout=hf_cfg.get("dropout", 0.0), attention_dropout=hf_cfg.get("attention_dropout", 0.0),
        activation_dropout=hf_cfg.get("activation_dropout", 0.0),
        encoder_drop_path_rate=hf_cfg.get("encoder_drop_path_rate", 0.0),
        decoder_drop_path_rate=hf_cfg.get("decoder_drop_path_rate", 0.0),
        scale_attn=hf_cfg.get("normformer", True), scale_fc=hf_cfg.get("normformer", True),
        scale_heads=hf_cfg.get("normformer", True), layernorm_embedding=hf_cfg.get("layernorm_embedding", True),
        patch_layernorm_embedding=hf_cfg.get("patch_layernorm_embedding", True),
        code_layernorm_embedding=hf_cfg.get("code_layernorm_embedding", True),
        add_type_embedding=hf_cfg.get("add_type_embedding", True),
        entangle_position_embedding=hf_cfg.get("entangle_position_embedding", False),
        scale_embedding=hf_cfg.get("scale_embedding", False), attn_scale_factor=hf_cfg.get("attn_scale_factor", 2.0),
        resnet_type=hf_cfg.get("resnet_type", "resnet101"),
        resnet_drop_path_rate=hf_cfg.get("resnet_drop_path_rate", 0.0),
        code_image_size=hf_cfg.get("code_image_size", 128), image_bucket_size=hf_cfg.get("image_bucket_size", 42),
        token_bucket_size=hf_cfg.get("token_bucket_size", 256),
        max_source_positions=hf_cfg.get("max_position_embeddings", 1024),
        max_target_positions=hf_cfg.get("max_position_embeddings", 1024),
        bos_token_id=hf_cfg.get("bos_token_id", 0), pad_token_id=hf_cfg.get("pad_token_id", 1),
        eos_token_id=hf_cfg.get("eos_token_id", 2),
    )
    return BiomedGPTConfig.from_dict(values), {"source_arch": "hf_fork"}


def convert_hf_fork(repo_or_dir: str, out: str, dtype=None, patch_image_size: int = 384) -> BiomedGPT:
    d = Path(repo_or_dir)
    if not d.exists():
        from huggingface_hub import snapshot_download

        d = Path(snapshot_download(repo_or_dir))
    hf_cfg = json.load(open(d / "config.json"))
    cfg, extra = config_from_hf_fork(hf_cfg)
    # the transformers-fork config does not record the image size; every released BiomedGPT pretrained checkpoint
    # (tiny ... xlarge, and PanaceaAI/BiomedGPT-Base-Pretrained) was trained at 384 px (task args of the .pt files)
    extra["patch_image_size"] = patch_image_size
    weights = next(iter(sorted(d.glob("*.safetensors"))), None)
    if weights is not None:
        from safetensors.torch import load_file

        sd = load_file(str(weights))
    else:
        sd = torch.load(d / "pytorch_model.bin", map_location="cpu", weights_only=True)
    sd = hf_fork_to_fairseq_keys(sd)
    sd = clean_fairseq_state_dict(sd, cfg)
    if dtype is not None:
        sd = {k: v.to(dtype) if v.is_floating_point() else v for k, v in sd.items()}
    model = BiomedGPT(cfg)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [m for m in missing if not m.startswith("decoder.embed_tokens.") and
               not m.startswith("decoder.output_projection.")]
    if missing or unexpected:
        raise ValueError(f"missing={missing[:20]} unexpected={unexpected[:20]}")
    model.save_pretrained(out, extra_config=extra)
    _copy_tokenizer(out, extra)
    return model


def _copy_tokenizer(out: str, extra: dict | None = None) -> None:
    """Tokenizer assets plus the transformers processor/tokenizer/image-processor configs, so that
    `AutoProcessor.from_pretrained(out)` / `AutoTokenizer.from_pretrained(out)` work on the converted directory."""
    for name in ("vocab.json", "merges.txt"):
        shutil.copy(ASSETS / name, os.path.join(out, name))
    extra = extra or {}
    imagenet = bool(extra.get("imagenet_default_mean_and_std", False))
    mean_std = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]) if imagenet else ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    image_processor = {"image_processor_type": "BiomedGPTImageProcessor",
                       "patch_image_size": int(extra.get("patch_image_size", 480)),
                       "imagenet_default_mean_and_std": imagenet, "image_mean": mean_std[0], "image_std": mean_std[1]}
    processor = {"processor_class": "BiomedGPTProcessor", "image_processor": image_processor,
                 "max_src_length": int(extra.get("max_src_length", 128)),
                 "max_tgt_length": int(extra.get("max_tgt_length", 30)),
                 "prompt_type": extra.get("prompt_type") or "none", "add_object": bool(extra.get("add_object", False)),
                 "max_object_length": int(extra.get("max_object_length") or 30)}
    tokenizer = {"tokenizer_class": "BiomedGPTTokenizer", "processor_class": "BiomedGPTProcessor",
                 "bos_token": "<s>", "eos_token": "</s>", "pad_token": "<pad>", "unk_token": "<unk>",
                 "mask_token": "<mask>", "model_max_length": 1024}
    for name, obj in (("preprocessor_config.json", image_processor), ("processor_config.json", processor),
                      ("tokenizer_config.json", tokenizer)):
        json.dump(obj, open(os.path.join(out, name), "w"), indent=2)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--fairseq", help="path to a fairseq .pt checkpoint")
    src.add_argument("--hf", help="Hugging Face repo id or local directory in the PanaceaAI format "
                                  "(transformers-fork model_type 'ofa')")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--no-ema", action="store_true", help="use the raw weights even if EMA weights are stored")
    p.add_argument("--trust-pickle", action="store_true", help="allow weights_only=False loading of fairseq pickles")
    p.add_argument("--dtype", default=None, choices=[None, "float32", "bfloat16", "float16"])
    p.add_argument("--patch-image-size", type=int, default=384,
                   help="--hf only: input resolution to record (fairseq checkpoints store their own)")
    a = p.parse_args(argv)
    dtype = getattr(torch, a.dtype) if a.dtype else None
    if a.fairseq:
        model = convert_fairseq(a.fairseq, a.out, use_ema=not a.no_ema, trust_pickle=a.trust_pickle, dtype=dtype)
    else:
        model = convert_hf_fork(a.hf, a.out, dtype=dtype, patch_image_size=a.patch_image_size)
    print(f"saved {a.out}: {model.num_parameters() / 1e6:.1f}M parameters, config={model.cfg}")


if __name__ == "__main__":
    main()
