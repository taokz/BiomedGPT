"""biomedgpt/processing.py against the original tokenisation (fairseq GPT2BPE + Dictionary) and torchvision."""

from pathlib import Path

import pytest
import torch
from PIL import Image

from biomedgpt.processing import ImageProcessor, Tokenizer, collate_tokens, pre_caption, pre_question

ROOT = Path(__file__).resolve().parents[1]
BPE_DIR = ROOT / "utils" / "BPE"
TEXTS = [
    " what does the image describe?",
    " is there evidence of an aortic aneurysm?",
    " yes",
    " no",
    ' can text1 " the patient has pneumonia " imply text2 " lungs are clear "?',
    "Hello world",
    "  two spaces",
    " 12345 patients, 67.8% recovered!",
    " naïve café — résumé 日本語 🙂",
    ' what is the summary of article " x "?',
    "\n newline\ttab",
    " immature granulocytes(myelocytes, metamyelocytes and promyelocytes)",
]


@pytest.fixture(scope="module")
def tok():
    return Tokenizer()


@pytest.fixture(scope="module")
def reference():
    if not BPE_DIR.exists():
        pytest.skip("BiomedGPT utils/BPE not available")
    import importlib.util

    spec = importlib.util.spec_from_file_location(  # the repository's own fairseq GPT-2 BPE (no fairseq import needed)
        "gpt2_bpe_utils", ROOT / "fairseq" / "fairseq" / "data" / "encoders" / "gpt2_bpe_utils.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    get_encoder = mod.get_encoder

    bpe = get_encoder(str(BPE_DIR / "encoder.json"), str(BPE_DIR / "vocab.bpe"))
    index = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3}
    for line in open(BPE_DIR / "dict.txt", encoding="utf-8"):
        index[line.split()[0]] = len(index)
    index["<mask>"] = len(index)
    for i in range(8192):
        index[f"<code_{i}>"] = len(index)
    for i in range(1000):
        index[f"<bin_{i}>"] = len(index)

    def encode_line(text):  # fairseq: bpe.encode -> " ".join(str ids) -> Dictionary.encode_line(append_eos=False)
        return [index.get(str(t), 3) for t in bpe.encode(text)]

    return bpe, index, encode_line


def test_vocab_layout(tok):
    assert len(tok) == 59457
    assert (tok.bos_id, tok.pad_id, tok.eos_id, tok.unk_id, tok.mask_id) == (0, 1, 2, 3, 50264)
    assert tok.code0 == 50265 and tok.num_codes == 8192 and tok.bin0 == 58457 and tok.num_bins == 1000


@pytest.mark.parametrize("text", TEXTS)
def test_encode_matches_fairseq(tok, reference, text):
    _, _, encode_line = reference
    assert tok.encode(text) == encode_line(text)


@pytest.mark.parametrize("text", TEXTS)
def test_decode_round_trip(tok, text):
    ids = tok.encode(text)
    assert tok.decode(ids) == text
    assert tok.decode([tok.bos_id] + ids + [tok.eos_id, tok.pad_id]) == text


def test_special_tokens_in_text(tok):
    ids = tok.encode(" region: <bin_3> <bin_10> <bin_999> <bin_0> and <mask> here <code_5>", specials=True)
    assert tok.bin_id(3) in ids and tok.bin_id(999) in ids and tok.mask_id in ids and tok.code_id(5) in ids
    assert tok.decode(ids) == " region: <bin_3> <bin_10> <bin_999> <bin_0> and <mask> here <code_5>"
    assert tok.decode([tok.bin_id(1), tok.bin_id(2)]) == "<bin_1><bin_2>"


def test_is_beginning_of_word(tok, reference):
    bpe, index, _ = reference
    inv = {v: k for k, v in index.items()}
    for i in list(range(4, 2000)) + [50000, 50263]:
        sym = inv[i]
        ref = (
            sym in ["<unk>", "<s>", "</s>", "<pad>"] or bpe.decode([int(sym)]).startswith(" ")
            if sym.isdigit()
            else False
        )
        assert tok.is_beginning_of_word(i) == ref, (i, sym)


def test_truncation_and_normalisation(tok):
    assert len(tok.encode(" a b c d e f g", max_len=3)) == 3
    assert pre_question("  Is there  a Mass-Lesion/Tumor?? ", 4) == "is there a mass"
    assert pre_caption("<Person> walks, slowly.") == "person walks, slowly."


def test_boxes_round_trip(tok):
    boxes = [[10.0, 20.0, 300.0, 400.0], [0.0, 0.0, 640.0, 480.0]]
    ids = tok.encode_boxes(boxes, image_size=(640, 480), patch_image_size=512)
    assert len(ids) == 8 and all(tok.bin0 <= i < tok.bin0 + 1000 for i in ids)
    back = tok.decode_boxes(ids, image_size=(640, 480), patch_image_size=512)
    for b, r in zip(boxes, back):
        assert max(abs(x - y) for x, y in zip(b, r)) < 1.0  # quantisation error < 1 px at 512


def test_image_processor_matches_torchvision():
    pytest.importorskip("torchvision")
    from torchvision import transforms as T

    img = Image.fromarray(torch.randint(0, 255, (97, 131, 3), dtype=torch.uint8).numpy())
    for mean, std in (((0.5,) * 3, (0.5,) * 3), ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))):
        ref = T.Compose(
            [
                lambda im: im.convert("RGB"),
                T.Resize((64, 64), interpolation=T.InterpolationMode.BICUBIC),
                T.ToTensor(),
                T.Normalize(mean=mean, std=std),
            ]
        )(img)
        ours = ImageProcessor(64, mean, std)(img)
        torch.testing.assert_close(ours, ref, atol=1e-6, rtol=0)


def test_collate_tokens():
    out = collate_tokens([[0, 5, 2], [0, 2]], pad_id=1)
    assert out.tolist() == [[0, 5, 2], [0, 2, 1]]


def test_special_strings_are_plain_text_by_default():
    """fairseq GPT2BPE never string-tokenises "<bin_12>" / "<mask>"; the ids are built numerically."""
    from biomedgpt.processing import Tokenizer

    tok = Tokenizer()
    ids = tok.encode("what is <bin_12> here")
    assert tok.bin0 + 12 not in ids and ids == tok._encode_plain("what is <bin_12> here")
    assert tok.encode("<s> x </s>") == tok._encode_plain("<s> x </s>") and 0 not in tok.encode("<s> x </s>")
    assert tok.encode("<bin_1000> <code_99999>") == tok._encode_plain("<bin_1000> <code_99999>")  # no KeyError
    assert tok.encode("<bin_12>", specials=True) == [tok.bin0 + 12]
    assert tok.encode("<bin_1000>", specials=True) == [tok.unk_id]  # unknown symbol -> unk, like Dictionary.index
