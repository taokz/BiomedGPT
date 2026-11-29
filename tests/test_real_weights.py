"""Real weights: a converted checkpoint vs the ORIGINAL fairseq model and beam search of this repository.

    python -m biomedgpt.convert --hf PanaceaAI/BiomedGPT-Base-Pretrained --out checkpoints/biomedgpt-base
    BIOMEDGPT_CKPT=checkpoints/biomedgpt-base pytest tests/test_real_weights.py

Uses the first VQA-RAD test images shipped in datasets/finetuning/vqa-rad/test.tsv. Skipped when either is missing.
"""
import base64
import io
import math
import os
from pathlib import Path

import pytest
import torch
from PIL import Image
from reference import build_reference, load_weights_into_reference, reference_generator

from biomedgpt.model import BiomedGPT
from biomedgpt.processing import ImageProcessor, Tokenizer, collate_tokens, pre_question

ROOT = Path(__file__).resolve().parents[1]
CKPT = os.environ.get("BIOMEDGPT_CKPT")
TSV = ROOT / "datasets" / "finetuning" / "vqa-rad" / "test.tsv"

pytestmark = [pytest.mark.real_weights,
              pytest.mark.skipif(not CKPT or not (Path(CKPT) / "model.safetensors").exists() or not TSV.exists(),
                                 reason="set BIOMEDGPT_CKPT to a converted checkpoint directory")]


def test_converted_checkpoint_matches_original_fairseq_code():
    import json

    size = json.load(open(Path(CKPT) / "config.json")).get("patch_image_size", 384)
    model = BiomedGPT.from_pretrained(CKPT).eval()
    tok, improc = Tokenizer(), ImageProcessor(size)
    rows = [line.rstrip("\n").split("\t") for _, line in zip(range(4), open(TSV, encoding="utf-8"))]
    imgs = torch.stack([improc(Image.open(io.BytesIO(base64.urlsafe_b64decode(r[5])))) for r in rows])
    src = collate_tokens([[0] + tok.encode(" " + pre_question(r[2]) + "?") + [2] for r in rows], tok.pad_id)
    pm = torch.ones(len(rows), dtype=torch.bool)
    ref = load_weights_into_reference(build_reference(model.cfg, size), model)
    with torch.no_grad():
        ours = model.encoder(src, imgs, pm).hidden
        theirs = ref.encoder(src, src_lengths=None, patch_images=imgs, patch_masks=pm)["encoder_out"][0].transpose(0, 1)
        assert (ours - theirs).abs().max().item() < 1e-3
        hyps = model.generate(src, imgs, pm, beam_size=3, max_len=16, no_repeat_ngram_size=3, return_scores=True)
        gen = reference_generator(ref, model.cfg, beam_size=3, max_len_b=16, no_repeat_ngram_size=3)
        ref_hyps = gen.generate([ref], {"net_input": {"src_tokens": src, "src_lengths": src.ne(1).sum(1),
                                                      "patch_images": imgs, "patch_masks": pm}})
    for sent, ref_sent in zip(hyps, ref_hyps):
        for (toks, score), r in zip(sent, ref_sent):
            assert torch.equal(toks, r["tokens"]) and math.isclose(score, float(r["score"]), abs_tol=1e-3)
