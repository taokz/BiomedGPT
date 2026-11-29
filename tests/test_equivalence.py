"""Numerical equivalence of biomedgpt/model.py + generate.py against the ORIGINAL models/ofa +
models/sequence_generator.py.

Identical random weights are loaded into both models (eval mode, fp32) and encoder states, decoder logits,
incremental (KV-cache) logits and greedy / beam generations are compared for image+text, text-only and
<code>/<bin> inputs.
"""

import math

import pytest
import torch
from reference import Trie, build_reference, load_weights_into_reference, reference_generator

from biomedgpt.model import BiomedGPT

ATOL = 1e-5
IMG = 64  # patch_image_size for the tiny config -> 4x4 = 16 image tokens


@pytest.fixture(scope="module")
def pair(tiny_cfg):
    torch.manual_seed(0)
    model = BiomedGPT(tiny_cfg).eval()
    ref = load_weights_into_reference(build_reference(tiny_cfg, IMG), model)
    return model, ref


def make_inputs(cfg, bsz=3, tlen=9, seed=1, with_pads=True):
    g = torch.Generator().manual_seed(seed)
    V0, Vcode = 4, cfg.vocab_size - cfg.num_bins - cfg.code_dict_size
    src = torch.randint(V0, Vcode, (bsz, tlen), generator=g)
    src[:, 0] = cfg.bos_token_id
    src[:, -1] = cfg.eos_token_id
    if with_pads:
        src[1, 6:] = cfg.pad_token_id
        src[1, 5] = cfg.eos_token_id
    img = torch.randn(bsz, 3, IMG, IMG, generator=g)
    prev = torch.randint(V0, Vcode, (bsz, 6), generator=g)
    prev[:, 0] = cfg.bos_token_id
    return src, img, prev


def ref_forward(ref, src, prev, img=None, pm=None, code_masks=None):
    return ref(src, None, prev, patch_images=img, patch_masks=pm, code_masks=code_masks)[0]


def test_state_dict_keys_match(pair):
    model, ref = pair
    extra = {
        "encoder.version",
        "decoder.version",
        "encoder.token_rp_bucket",
        "encoder.image_rp_bucket",
        "decoder.token_rp_bucket",
        "decoder.image_rp_bucket",
        "decoder.image_position_idx",
    }
    assert set(ref.state_dict()) - set(model.state_dict()) == extra
    assert set(model.state_dict()) - set(ref.state_dict()) == set()


@pytest.mark.parametrize("attn_impl", ["sdpa", "eager"])
def test_image_text_forward(pair, tiny_cfg, attn_impl):
    model, ref = pair
    for m in model.modules():
        if hasattr(m, "attn_impl"):
            m.attn_impl = attn_impl
    src, img, prev = make_inputs(tiny_cfg)
    pm = torch.tensor([True, True, False])  # third sample: no image
    with torch.no_grad():
        e1 = model.encoder(src, img, pm)
        e2 = ref.encoder(src, src_lengths=None, patch_images=img, patch_masks=pm)
        torch.testing.assert_close(e1.hidden, e2["encoder_out"][0].transpose(0, 1), atol=ATOL, rtol=0)
        assert torch.equal(e1.padding_mask, e2["encoder_padding_mask"][0])
        torch.testing.assert_close(e1.pos_embed, e2["position_embeddings"][0], atol=ATOL, rtol=0)
        l1 = model(src, prev, img, pm)
        l2 = ref_forward(ref, src, prev, img, pm)
        torch.testing.assert_close(l1, l2, atol=ATOL, rtol=0)
    for m in model.modules():
        if hasattr(m, "attn_impl"):
            m.attn_impl = "sdpa"


def test_text_only_forward(pair, tiny_cfg):
    model, ref = pair
    src, _, prev = make_inputs(tiny_cfg)
    with torch.no_grad():
        torch.testing.assert_close(model(src, prev), ref_forward(ref, src, prev), atol=ATOL, rtol=0)


def test_padded_decoder_input(pair, tiny_cfg):
    model, ref = pair
    src, img, prev = make_inputs(tiny_cfg)
    prev[0, 4:] = tiny_cfg.pad_token_id
    pm = torch.ones(3, dtype=torch.bool)
    with torch.no_grad():
        torch.testing.assert_close(model(src, prev, img, pm), ref_forward(ref, src, prev, img, pm), atol=ATOL, rtol=0)


def test_bin_tokens_in_source_and_code_targets(pair, tiny_cfg):
    """Location tokens in the source (region captioning) and <code_i> targets with code_masks (image infilling)."""
    model, ref = pair
    cfg = tiny_cfg
    src, img, prev = make_inputs(cfg)
    bin0 = cfg.vocab_size - cfg.num_bins
    src[:, 2:6] = torch.tensor([bin0, bin0 + 3, bin0 + 5, bin0 + 7])
    code0 = cfg.vocab_size - cfg.num_bins - cfg.code_dict_size
    prev[:, 1:] = torch.randint(code0, code0 + cfg.code_dict_size, prev[:, 1:].shape)
    pm = torch.ones(3, dtype=torch.bool)
    for code_masks in (torch.tensor([True, True, True]), torch.tensor([True, False, True])):
        with torch.no_grad():
            l1 = model(src, prev, img, pm, code_masks=code_masks)
            l2 = ref_forward(ref, src, prev, img, pm, code_masks=code_masks)
        torch.testing.assert_close(l1, l2, atol=ATOL, rtol=0)


def test_incremental_decoding_matches_full(pair, tiny_cfg):
    model, _ = pair
    src, img, prev = make_inputs(tiny_cfg)
    pm = torch.tensor([True, False, True])
    with torch.no_grad():
        enc = model.encoder(src, img, pm)
        full = model.decoder(prev, enc)
        cache = model.new_cache()
        steps = [model.decoder(prev[:, : t + 1], enc, cache=cache) for t in range(prev.size(1))]
    torch.testing.assert_close(torch.cat(steps, 1), full, atol=ATOL, rtol=0)
    # with code_masks too
    code_masks = torch.tensor([True, False, True])
    with torch.no_grad():
        full = model.decoder(prev, enc, code_masks)
        cache = model.new_cache()
        steps = [model.decoder(prev[:, : t + 1], enc, code_masks, cache=cache) for t in range(prev.size(1))]
    torch.testing.assert_close(torch.cat(steps, 1), full, atol=ATOL, rtol=0)


def ref_generate(ref, gen, src, img=None, pm=None, prefix_tokens=None):
    net_input = {"src_tokens": src, "src_lengths": src.ne(1).sum(1)}
    if img is not None:
        net_input.update(patch_images=img, patch_masks=pm)
    hyps = gen.generate([ref], {"net_input": net_input}, prefix_tokens=prefix_tokens)
    return [[(h["tokens"], float(h["score"])) for h in sent] for sent in hyps]


def assert_same_hyps(ours, theirs):
    assert len(ours) == len(theirs)
    for a, b in zip(ours, theirs):
        assert len(a) == len(b)
        for (ta, sa), (tb, sb) in zip(a, b):
            assert torch.equal(ta, tb), (ta, tb)
            assert math.isclose(sa, sb, abs_tol=1e-4), (sa, sb)


@pytest.mark.parametrize(
    "beam,ngram,lenpen,norm", [(1, 0, 1.0, True), (3, 0, 1.0, True), (4, 3, 0.7, True), (2, 0, 1.0, False)]
)
def test_generation_matches_reference(pair, tiny_cfg, beam, ngram, lenpen, norm):
    model, ref = pair
    src, img, _ = make_inputs(tiny_cfg, bsz=3)
    pm = torch.tensor([True, True, False])
    gen = reference_generator(
        ref,
        tiny_cfg,
        beam_size=beam,
        max_len_b=12,
        no_repeat_ngram_size=ngram,
        len_penalty=lenpen,
        normalize_scores=norm,
    )
    theirs = ref_generate(ref, gen, src, img, pm)
    ours = model.generate(
        src,
        img,
        pm,
        beam_size=beam,
        max_len=12,
        no_repeat_ngram_size=ngram,
        len_penalty=lenpen,
        normalize_scores=norm,
        return_scores=True,
    )
    assert_same_hyps(ours, theirs)


def test_generation_text_only(pair, tiny_cfg):
    model, ref = pair
    src, _, _ = make_inputs(tiny_cfg, bsz=2)
    gen = reference_generator(ref, tiny_cfg, beam_size=3, max_len_b=10)
    assert_same_hyps(model.generate(src, beam_size=3, max_len=10, return_scores=True), ref_generate(ref, gen, src))


def test_generation_with_prefix_and_trie(pair, tiny_cfg):
    """VQA-style decoding: decoder prompt as prefix_tokens + Trie-constrained candidates (before log-softmax)."""
    model, ref = pair
    cfg = tiny_cfg
    src, img, _ = make_inputs(cfg, bsz=2)
    pm = torch.ones(2, dtype=torch.bool)
    trie = Trie(cfg.eos_token_id)
    answers = [[10, 11], [10, 12, 13], [20], [21, 22]]
    for a in answers:
        trie.insert([cfg.bos_token_id] + a + [cfg.eos_token_id])
    prefix = torch.tensor([[30, 31, 32, 1], [40, 41, 42, 43]])  # ragged prompts, padded with pad=1
    gen = reference_generator(ref, cfg, beam_size=3, max_len_b=10, normalize_scores=False, constraint_trie=trie)
    theirs = ref_generate(ref, gen, src, img, pm, prefix_tokens=prefix)
    ours = model.generate(
        src,
        img,
        pm,
        beam_size=3,
        max_len=10,
        normalize_scores=False,
        prefix_tokens=prefix,
        allowed_tokens_fn=trie.get_next_layer,
        return_scores=True,
    )
    assert_same_hyps(ours, theirs)
    for sent in ours:
        for toks, _ in sent:
            body = toks.tolist()
            plen = 3 if body[:3] == [30, 31, 32] else 4
            assert body[plen:-1] in answers
    # zero-shot variant (mask applied after log-softmax, no prefix: the original cannot combine the two)
    gen = reference_generator(ref, cfg, beam_size=2, max_len_b=10, constraint_trie=trie, zero_shot=True)
    theirs = ref_generate(ref, gen, src, img, pm)
    ours = model.generate(
        src,
        img,
        pm,
        beam_size=2,
        max_len=10,
        allowed_tokens_fn=trie.get_next_layer,
        constrain_after_softmax=True,
        return_scores=True,
    )
    assert_same_hyps(ours, theirs)
    assert all(toks.tolist()[:-1] in answers for sent in ours for toks, _ in sent)


def test_generation_constraint_range_and_codes(pair, tiny_cfg):
    """Image-generation style decoding: only <code_i> tokens, code_masks on."""
    model, ref = pair
    cfg = tiny_cfg
    src, img, _ = make_inputs(cfg, bsz=2)
    code0 = cfg.vocab_size - cfg.num_bins - cfg.code_dict_size
    rng = f"{code0},{code0 + cfg.code_dict_size}"
    gen = reference_generator(ref, cfg, beam_size=2, max_len_b=6, min_len=6, constraint_range=rng, gen_code=True)
    theirs = ref_generate(ref, gen, src)
    ours = model.generate(
        src,
        beam_size=2,
        max_len=6,
        min_len=6,
        constraint_range=(code0, code0 + cfg.code_dict_size),
        gen_code=True,
        return_scores=True,
    )
    assert_same_hyps(ours, theirs)
    for toks, _ in ours[0]:
        assert all(code0 <= t < code0 + cfg.code_dict_size for t in toks.tolist()[:-1])
