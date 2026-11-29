"""transformers layer: Auto* round trip, HF forward == core forward, native generate == core beam search (ragged
decoder prompts + Trie constraints), batched == one-by-one, processor prompts == the original dataset prompts."""
import pytest
import torch
from PIL import Image

pytest.importorskip("transformers")

from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoProcessor, AutoTokenizer  # noqa: E402

import biomedgpt.hf  # noqa: E402,F401  (registers the classes)
from biomedgpt.hf import (  # noqa: E402
    BiomedGPTConfig,
    BiomedGPTForConditionalGeneration,
    BiomedGPTImageProcessor,
    BiomedGPTProcessor,
    BiomedGPTTokenizer,
)
from biomedgpt.model import BiomedGPT  # noqa: E402
from biomedgpt.processing import Tokenizer  # noqa: E402

SMALL = dict(d_model=32, ffn_dim=64, encoder_layers=2, decoder_layers=2, num_heads=4, code_image_size=32,
             orig_patch_image_size=64, image_bucket_size=8)
ANSWERS = ["yes", "no", "ct", "mri", "x-ray", "left lung", "right kidney"]


def image(seed: int = 0, size: int = 48) -> Image.Image:
    g = torch.Generator().manual_seed(seed)
    return Image.fromarray(torch.randint(0, 255, (size, size, 3), generator=g, dtype=torch.uint8).numpy())


@pytest.fixture(scope="module")
def hf_model():
    torch.manual_seed(0)
    cfg = BiomedGPTConfig(**SMALL, patch_image_size=64, prompt_type="prev_output", add_object=True, max_src_length=40)
    return BiomedGPTForConditionalGeneration(cfg).eval()


@pytest.fixture(scope="module")
def processor():
    return BiomedGPTProcessor(BiomedGPTImageProcessor(patch_image_size=64), BiomedGPTTokenizer(), max_src_length=40,
                              prompt_type="prev_output", add_object=True)


def test_tokenizer_matches_core():
    hf, core = BiomedGPTTokenizer(), Tokenizer()
    assert len(hf) == len(core) == 59457
    for text in [" what does the image describe?", " yes", "Hello world 123!", " naïve café 日本語"]:
        assert hf(text, add_special_tokens=False)["input_ids"] == core.encode(text), text
        assert hf(text)["input_ids"] == [0] + core.encode(text) + [2]
        assert hf.decode(core.encode(text), skip_special_tokens=True) == core.decode(core.encode(text))


def test_config_round_trip(tmp_path):
    cfg = BiomedGPTConfig(size="tiny", patch_image_size=256)
    assert cfg.d_model == 256 and cfg.resnet_type == "resnet50" and cfg.is_encoder_decoder
    cfg.save_pretrained(tmp_path)
    back = AutoConfig.from_pretrained(tmp_path)
    assert isinstance(back, BiomedGPTConfig) and back.to_core() == cfg.to_core() and back.patch_image_size == 256


def test_forward_matches_core_and_save_load(hf_model, tmp_path):
    core = BiomedGPT(hf_model.config.to_core()).eval()
    core.load_state_dict(hf_model.state_dict())
    src, prev = torch.randint(4, 1000, (2, 7)), torch.randint(4, 1000, (2, 5))
    prev[:, 0] = 0
    img, pm = torch.randn(2, 3, 64, 64), torch.tensor([True, False])
    with torch.no_grad():
        ref = core(src, prev, img, pm)
        out = hf_model(input_ids=src, patch_images=img, patch_masks=pm, decoder_input_ids=prev)
    torch.testing.assert_close(out.logits, ref, atol=1e-5, rtol=0)
    hf_model.save_pretrained(tmp_path / "hf")
    back = AutoModelForSeq2SeqLM.from_pretrained(tmp_path / "hf").eval()
    assert back.decoder.output_projection.weight.data_ptr() == back.encoder.embed_tokens.weight.data_ptr()
    with torch.no_grad():
        torch.testing.assert_close(back(input_ids=src, patch_images=img, patch_masks=pm,
                                        decoder_input_ids=prev).logits, ref, atol=1e-5, rtol=0)
        torch.testing.assert_close(BiomedGPT.from_pretrained(str(tmp_path / "hf")).eval()(src, prev, img, pm), ref,
                                   atol=1e-5, rtol=0)


def test_processor_uses_the_original_vqa_prompt(processor):
    """vqa_gen_dataset.py: pre_question (lower-case, strip) + '?' + ' object: ...'; prompt_type prev_output."""
    inputs = processor(images=image(), text="<VQA> Is there a  Mass-Lesion?", objects=["chest"])
    tok = Tokenizer()
    assert tok.decode(inputs["input_ids"][0].tolist()) == " is there a mass lesion? object: chest"
    assert inputs["patch_images"].shape == (1, 3, 64, 64)
    assert inputs["decoder_input_ids"].shape[1] == inputs["input_ids"].shape[1] - 1  # [bos] + question tokens
    cap = processor(images=image(), text="<CAPTION>")
    assert tok.decode(cap["input_ids"][0].tolist()) == " what does the image describe?"


def test_generate_is_the_core_beam_search(hf_model, processor):
    """model.generate (default, native) == biomedgpt.generate (== models/sequence_generator.py, see
    test_equivalence.py): beam 4, ragged forced prompts, Trie constraints; scores too."""
    qs = ["is there a mass?", "which organ is shown in this particular image and is it normal", "ct?"]
    inputs = processor(images=[image(i) for i in range(3)], text=[f"<VQA> {q}" for q in qs], objects=[["chest"]] * 3)
    dec = inputs["decoder_input_ids"]
    lead = (dec.ne(1).long().cumsum(1) == 0).sum(1)
    plen = dec.ne(1).sum(1) - 1
    cs = processor.candidate_set(ANSWERS)
    out = hf_model.generate(**inputs, num_beams=4, max_new_tokens=6, normalize_scores=False,
                            prefix_allowed_tokens_fn=processor.constraint_fn(cs, lead + plen))
    native = hf_model.generate_native(inputs["input_ids"], inputs["patch_images"], inputs["patch_masks"], beam_size=4,
                                      max_len=int(plen.max()) + 6, prefix_tokens=dec, allowed_tokens_fn=cs.allowed_next,
                                      normalize_scores=False)
    for i in range(3):
        toks = [1] * int(lead[i]) + [0] + native[i][0].tolist()
        assert out[i, : len(toks)].tolist() == toks
        answer = processor.post_process_generation(out[i: i + 1], task="<VQA>", prefix_len=int(lead[i] + plen[i]))
        assert answer["<VQA>"] in ANSWERS


def test_batched_equals_one_by_one(hf_model, processor):
    cs = processor.candidate_set(ANSWERS)
    qs = ["is there a mass?", "what modality is shown in this image of the chest and abdomen region?", "yes?"]
    single = []
    for q in qs:
        inp = processor(images=image(7), text=f"<VQA> {q}", objects=["chest"])
        plen = inp["decoder_input_ids"].shape[1] - 1
        out = hf_model.generate(**inp, num_beams=1, max_new_tokens=8, prefix_allowed_tokens_fn=processor.constraint_fn(
            cs, plen))
        single.append(processor.post_process_generation(out, task="<VQA>", prefix_len=plen)["<VQA>"])
    inp = processor(images=[image(7)] * 3, text=[f"<VQA> {q}" for q in qs], objects=[["chest"]] * 3)
    plen = inp["decoder_input_ids"].shape[1] - 1
    for native in (True, False):  # the native search and transformers' own GenerationMixin.generate
        out = hf_model.generate(**inp, use_native=native, num_beams=1, max_new_tokens=8,
                                prefix_allowed_tokens_fn=processor.constraint_fn(cs, plen))
        assert processor.post_process_generation(out, task="<VQA>", prefix_len=plen) == single


def test_auto_processor_round_trip(processor, tmp_path):
    processor.save_pretrained(tmp_path)
    back = AutoProcessor.from_pretrained(tmp_path)
    assert isinstance(back, BiomedGPTProcessor) and back.image_processor.patch_image_size == 64
    assert back.prompt_type == "prev_output" and back.add_object
    tok = AutoTokenizer.from_pretrained(tmp_path)
    assert tok(" yes", add_special_tokens=False)["input_ids"] == Tokenizer().encode(" yes")
