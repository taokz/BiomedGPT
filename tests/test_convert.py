"""Checkpoint conversion: fairseq .pt built from the original models/ofa -> safetensors -> identical logits."""
import argparse

import torch
from reference import build_reference, reference_args

from biomedgpt import convert as cc
from biomedgpt.model import BiomedGPT


def test_fairseq_round_trip(tiny_cfg, tmp_path):
    torch.manual_seed(0)
    ref = build_reference(tiny_cfg, patch_image_size=64)
    args = reference_args(tiny_cfg, patch_image_size=64)
    args.arch = "ofa_tiny"
    task_args = argparse.Namespace(patch_image_size=64, num_bins=tiny_cfg.num_bins,
                                   code_dict_size=tiny_cfg.code_dict_size, max_src_length=80, max_tgt_length=30)
    ckpt = tmp_path / "checkpoint_best.pt"
    # fairseq layout: {"cfg": {"model": ..., "task": ...}, "model": state_dict, "extra_state": {...}}
    torch.save({"cfg": {"model": args, "task": task_args}, "model": ref.state_dict(), "extra_state": {}}, ckpt)
    out = tmp_path / "converted"
    cc.convert_fairseq(str(ckpt), str(out), trust_pickle=True)
    assert (out / "model.safetensors").exists() and (out / "config.json").exists() and (out / "vocab.json").exists()
    model = BiomedGPT.from_pretrained(str(out)).eval()
    assert model.cfg.d_model == tiny_cfg.d_model and model.cfg.vocab_size == tiny_cfg.vocab_size
    src = torch.randint(4, 100, (2, 7))
    prev = torch.randint(4, 100, (2, 5))
    prev[:, 0] = 0
    img = torch.randn(2, 3, 64, 64)
    pm = torch.ones(2, dtype=torch.bool)
    with torch.no_grad():
        torch.testing.assert_close(model(src, prev, img, pm), ref(src, None, prev, patch_images=img, patch_masks=pm)[0],
                                   atol=1e-5, rtol=0)


def test_ema_weights_preferred(tiny_cfg, tmp_path):
    torch.manual_seed(1)
    ref = build_reference(tiny_cfg, patch_image_size=64)
    args = reference_args(tiny_cfg, patch_image_size=64)
    args.arch = "ofa_tiny"
    ema = {k: (v + 1.0 if v.is_floating_point() else v) for k, v in ref.state_dict().items()}
    ckpt = tmp_path / "ckpt.pt"
    torch.save({"cfg": {"model": args, "task": None}, "model": ref.state_dict(), "extra_state": {"ema": ema}}, ckpt)
    m = cc.convert_fairseq(str(ckpt), str(tmp_path / "ema"), trust_pickle=True)
    torch.testing.assert_close(m.state_dict()["encoder.image_proj.bias"], ema["encoder.image_proj.bias"])
    m2 = cc.convert_fairseq(str(ckpt), str(tmp_path / "raw"), use_ema=False, trust_pickle=True)
    torch.testing.assert_close(m2.state_dict()["encoder.image_proj.bias"], ref.state_dict()["encoder.image_proj.bias"])


def test_save_load_round_trip(tiny_cfg, tmp_path):
    m = BiomedGPT(tiny_cfg).eval()
    m.save_pretrained(str(tmp_path / "m"))
    m2 = BiomedGPT.from_pretrained(str(tmp_path / "m")).eval()
    for (k, a), (_, b) in zip(m.state_dict().items(), m2.state_dict().items()):
        assert torch.equal(a, b), k
    assert m2.decoder.output_projection.weight.data_ptr() == m2.encoder.embed_tokens.weight.data_ptr()


def test_hf_fork_layout_round_trip(tiny_cfg, tmp_path):
    """Synthetic PanaceaAI-style repo (config.json + pytorch_model.bin with the transformers-fork key names)."""
    import json

    torch.manual_seed(2)
    ref = build_reference(tiny_cfg, patch_image_size=64)
    hf_sd = cc.fairseq_to_hf_fork_keys({k: v for k, v in ref.state_dict().items() if not k.endswith(".version")})
    assert any("self_attn_mid_layer_norm" in k for k in hf_sd) and any(".cross_attn.k_proj" in k for k in hf_sd)
    assert not any("attn_ln" in k or "encoder_attn" in k or "ffn_layernorm" in k for k in hf_sd)
    d = tmp_path / "hf"
    d.mkdir()
    torch.save(hf_sd, d / "pytorch_model.bin")
    json.dump({"vocab_size": tiny_cfg.vocab_size, "d_model": tiny_cfg.d_model, "encoder_layers": 2, "decoder_layers": 2,
               "encoder_attention_heads": 4, "encoder_ffn_dim": tiny_cfg.ffn_dim, "normformer": True,
               "resnet_type": "resnet50", "code_image_size": tiny_cfg.code_image_size,
               "image_bucket_size": tiny_cfg.image_bucket_size, "token_bucket_size": tiny_cfg.token_bucket_size},
              open(d / "config.json", "w"))
    model = cc.convert_hf_fork(str(d), str(tmp_path / "out")).eval()
    import json as _json  # noqa: E402
    assert _json.load(open(tmp_path / "out" / "preprocessor_config.json"))["patch_image_size"] == 384
    src = torch.randint(4, 100, (2, 7))
    prev = torch.randint(4, 100, (2, 5))
    prev[:, 0] = 0
    with torch.no_grad():
        torch.testing.assert_close(model(src, prev), ref(src, None, prev)[0], atol=1e-5, rtol=0)


def test_converted_dir_loads_with_auto_classes(tiny_cfg, tmp_path):
    """The README quickstart: AutoModelForSeq2SeqLM / AutoProcessor / AutoTokenizer on a converter output directory."""
    import pytest

    pytest.importorskip("transformers")
    from transformers import AutoModelForSeq2SeqLM, AutoProcessor, AutoTokenizer

    import biomedgpt.hf  # noqa: F401  (registers the classes)

    ref = build_reference(tiny_cfg, patch_image_size=64)
    args = reference_args(tiny_cfg, patch_image_size=64)
    args.arch = "ofa_tiny"
    task_args = argparse.Namespace(patch_image_size=64, num_bins=tiny_cfg.num_bins,
                                   code_dict_size=tiny_cfg.code_dict_size, max_src_length=80, max_tgt_length=30,
                                   prompt_type="prev_output", add_object=True, imagenet_default_mean_and_std=True)
    ckpt = tmp_path / "c.pt"
    torch.save({"cfg": {"model": args, "task": task_args}, "model": ref.state_dict(), "extra_state": {}}, ckpt)
    out = tmp_path / "converted"
    cc.convert_fairseq(str(ckpt), str(out), trust_pickle=True)
    proc = AutoProcessor.from_pretrained(out)
    assert proc.image_processor.patch_image_size == 64 and proc.image_processor.imagenet_default_mean_and_std
    assert proc.prompt_type == "prev_output" and proc.add_object and proc.max_src_length == 80
    assert len(AutoTokenizer.from_pretrained(out)) == 59457  # the shipped tokenizer assets (full vocabulary)
    model = AutoModelForSeq2SeqLM.from_pretrained(out).eval()
    assert model.config.patch_image_size == 64 and model.config.prompt_type == "prev_output"


def test_checkpoints_the_model_cannot_represent_are_rejected(tiny_cfg, tmp_path):
    """--disable-entangle absent: the original decoder adds absolute positions (unify_transformer.py:1665)."""
    import pytest

    ref = build_reference(tiny_cfg, patch_image_size=64)
    args = reference_args(tiny_cfg, patch_image_size=64)
    args.arch = "ofa_tiny"
    args.disable_entangle = False
    ckpt = tmp_path / "entangled.pt"
    torch.save({"cfg": {"model": args, "task": None}, "model": ref.state_dict(), "extra_state": {}}, ckpt)
    with pytest.raises(ValueError, match="disable-entangle"):
        cc.convert_fairseq(str(ckpt), str(tmp_path / "out"), trust_pickle=True)
