"""Text and image preprocessing for BiomedGPT, in plain Python/PyTorch (no fairseq, no torchvision).

* Tokenizer     GPT-2 byte-level BPE whose ids follow the fairseq dictionary order of the original checkpoints
                (biomedgpt/assets/vocab.json + merges.txt). Specials: <s>=0 (bos), <pad>=1, </s>=2 (eos), <unk>=3,
                <mask>=50264, <code_0..8191>=50265.., <bin_0..999>=58457.. (tasks/ofa_task.py:89-107).
* pre_question / pre_caption
                the text normalisation applied by every BiomedGPT dataset (data/ofa_dataset.py:45-79).
* ImageProcessor
                PIL -> Resize((S, S), bicubic) -> [0,1] tensor -> Normalize(mean, std); mean = std = 0.5 by default
                (ImageNet statistics for MedMNIST). Equals the torchvision pipeline used by the original datasets.
* Boxes         <bin_i> quantisation: boxes in pixels of the resized image are divided by `max_image_size` (512) and
                rounded to `num_bins - 1` (refcoco_dataset.py:141, unify_dataset.py:294-310).
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional, Sequence

import regex
import torch
from PIL import Image
from torch import Tensor

ASSETS = Path(__file__).resolve().parent / "assets"

# ----------------------------------------------------------------------------------------------------------------------
# GPT-2 byte-level BPE (OpenAI encoder.py, trimmed)
# ----------------------------------------------------------------------------------------------------------------------


@lru_cache
def bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def get_pairs(word: tuple[str, ...]) -> set[tuple[str, str]]:
    return {(word[i], word[i + 1]) for i in range(len(word) - 1)}


class Tokenizer:
    """GPT-2 BPE with the fairseq id layout of BiomedGPT.

    `encode(text)` returns ids without bos/eos (like `encode_text` in data/ofa_dataset.py); callers add them:
    source = [bos] + ids + [eos], target = ids + [eos], decoder input = [bos] + ids.
    """

    PAT = regex.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
    SPECIAL = regex.compile(r"<s>|</s>|<pad>|<unk>|<mask>|<code_\d+>|<bin_\d+>")

    def __init__(self, vocab_file: str | Path = ASSETS / "vocab.json", merges_file: str | Path = ASSETS / "merges.txt"):
        self.encoder: dict[str, int] = json.load(open(vocab_file, encoding="utf-8"))
        self.decoder: dict[int, str] = {v: k for k, v in self.encoder.items()}
        merges = Path(merges_file).read_text(encoding="utf-8").split("\n")[1:-1]
        self.bpe_ranks = {tuple(m.split()): i for i, m in enumerate(merges)}
        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        self.cache: dict[str, str] = {}
        self.bos_id, self.pad_id, self.eos_id, self.unk_id = (
            self.encoder[t] for t in ("<s>", "<pad>", "</s>", "<unk>")
        )
        self.mask_id = self.encoder["<mask>"]
        self.code_ids = [i for t, i in self.encoder.items() if t.startswith("<code_")]
        self.bin_ids = [i for t, i in self.encoder.items() if t.startswith("<bin_")]
        self.num_codes, self.num_bins = len(self.code_ids), len(self.bin_ids)
        self.code0, self.bin0 = min(self.code_ids), min(self.bin_ids)
        self.text_vocab_size = self.mask_id  # ids < mask_id are ordinary text tokens
        # which ids start a word (fairseq GPT2BPE.is_beginning_of_word): the decoded piece starts with a space
        self._word_start = [i < 4 or (i < self.mask_id and self.decoder[i].startswith("Ġ")) for i in range(len(self))]

    def __len__(self) -> int:
        return len(self.encoder)

    def bpe(self, token: str) -> str:
        if token in self.cache:
            return self.cache[token]
        word = tuple(token)
        pairs = get_pairs(word)
        if not pairs:
            return token
        while True:
            bigram = min(pairs, key=lambda pair: self.bpe_ranks.get(pair, float("inf")))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word: list[str] = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                except ValueError:
                    new_word.extend(word[i:])
                    break
                new_word.extend(word[i:j])
                i = j
                if word[i] == first and i < len(word) - 1 and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = get_pairs(word)
        out = " ".join(word)
        self.cache[token] = out
        return out

    def encode(self, text: str, max_len: Optional[int] = None, specials: bool = False) -> list[int]:
        """Text -> ids (no bos/eos), byte-level BPE exactly like fairseq GPT2BPE.encode + Dictionary.encode_line:
        a literal "<bin_12>" / "<mask>" / "<s>" in the text is ordinary text (the original builds those ids
        numerically, never from strings). `specials=True` keeps such strings as single tokens (unknown ones -> unk).
        `max_len` truncates like `encode_text(length=...)`."""
        if not specials:
            ids = self._encode_plain(text)
            return ids[:max_len] if max_len is not None else ids
        ids: list[int] = []
        pos = 0
        for m in self.SPECIAL.finditer(text):
            ids += self._encode_plain(text[pos : m.start()])
            ids.append(self.encoder.get(m.group(), self.unk_id))
            pos = m.end()
        ids += self._encode_plain(text[pos:])
        return ids[:max_len] if max_len is not None else ids

    def _encode_plain(self, text: str) -> list[int]:
        ids: list[int] = []
        for token in regex.findall(self.PAT, text):
            token = "".join(self.byte_encoder[b] for b in token.encode("utf-8"))
            ids.extend(self.encoder.get(t, self.unk_id) for t in self.bpe(token).split(" "))
        return ids

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        """ids -> text. bos/eos/pad are dropped when skip_special; <mask>, <code_i>, <bin_i> are written literally."""
        out, buf = [], []

        def flush():
            if buf:
                out.append(bytearray(self.byte_decoder[c] for c in "".join(buf)).decode("utf-8", errors="replace"))
                buf.clear()

        for i in ids:
            i = int(i)
            if i in (self.bos_id, self.eos_id, self.pad_id):
                if skip_special:
                    continue
                flush()
                out.append(self.decoder[i])
            elif i >= self.mask_id or i == self.unk_id:
                flush()
                out.append(self.decoder[i])
            else:
                buf.append(self.decoder[i])
        flush()
        return "".join(out)

    def is_beginning_of_word(self, i: int) -> bool:
        return self._word_start[i]

    # location / code tokens --------------------------------------------------------------------------------------
    def bin_id(self, b: int) -> int:
        return self.bin0 + b

    def code_id(self, c: int) -> int:
        return self.code0 + c

    def encode_boxes(
        self,
        boxes: Sequence[Sequence[float]],
        image_size: tuple[int, int],
        patch_image_size: int,
        max_image_size: int = 512,
    ) -> list[int]:
        """Boxes (x0, y0, x1, y1) in ORIGINAL pixel coordinates -> <bin> ids, 4 per box (BiomedGPT quantisation).
        The image is resized to (patch_image_size, patch_image_size); resized pixels are divided by max_image_size."""
        w, h = image_size
        ids = []
        for x0, y0, x1, y1 in boxes:
            scaled = [
                x0 * patch_image_size / w,
                y0 * patch_image_size / h,
                x1 * patch_image_size / w,
                y1 * patch_image_size / h,
            ]
            ids += [self.bin_id(int(round(c / max_image_size * (self.num_bins - 1)))) for c in scaled]
        return ids

    def decode_boxes(
        self, ids: Iterable[int], image_size: tuple[int, int], patch_image_size: int, max_image_size: int = 512
    ) -> list[list[float]]:
        """Inverse of encode_boxes: groups of 4 consecutive <bin> ids -> boxes in original pixel coordinates
        (eval_utils.py:eval_refcoco)."""
        w, h = image_size
        bins = [i - self.bin0 for i in ids if self.bin0 <= int(i) < self.bin0 + self.num_bins]
        boxes = []
        for k in range(0, len(bins) - 3, 4):
            px = [b / (self.num_bins - 1) * max_image_size for b in bins[k : k + 4]]
            boxes.append(
                [
                    px[0] * w / patch_image_size,
                    px[1] * h / patch_image_size,
                    px[2] * w / patch_image_size,
                    px[3] * h / patch_image_size,
                ]
            )
        return boxes


# ----------------------------------------------------------------------------------------------------------------------
# Text normalisation (data/ofa_dataset.py:45-79)
# ----------------------------------------------------------------------------------------------------------------------


def pre_question(question: str, max_words: Optional[int] = None) -> str:
    question = question.lower().lstrip(",.!?*#:;~").replace("-", " ").replace("/", " ")
    question = re.sub(r"\s{2,}", " ", question).rstrip("\n").strip(" ")
    words = question.split(" ")
    if max_words is not None and len(words) > max_words:
        question = " ".join(words[:max_words])
    return question


def pre_caption(caption: str, max_words: Optional[int] = None) -> str:
    caption = caption.lower().lstrip(",.!?*#:;~").replace("-", " ").replace("/", " ").replace("<person>", "person")
    caption = re.sub(r"\s{2,}", " ", caption).rstrip("\n").strip(" ")
    words = caption.split(" ")
    if max_words is not None and len(words) > max_words:
        caption = " ".join(words[:max_words])
    return caption


# ----------------------------------------------------------------------------------------------------------------------
# Images
# ----------------------------------------------------------------------------------------------------------------------

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class ImageProcessor:
    """PIL image -> (3, S, S) float tensor, exactly like torchvision Resize((S,S), BICUBIC) + ToTensor + Normalize."""

    def __init__(
        self,
        patch_image_size: int = 480,
        mean: Sequence[float] = (0.5, 0.5, 0.5),
        std: Sequence[float] = (0.5, 0.5, 0.5),
    ):
        self.size = patch_image_size
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)

    def __call__(self, image: Image.Image) -> Tensor:
        image = image.convert("RGB").resize((self.size, self.size), Image.BICUBIC)
        x = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8).view(self.size, self.size, 3)
        x = x.permute(2, 0, 1).float().div(255.0)
        return (x - self.mean) / self.std

    def batch(self, images: Sequence[Image.Image]) -> Tensor:
        return torch.stack([self(im) for im in images])


# ----------------------------------------------------------------------------------------------------------------------
# Prompts of the main tasks (verbatim from the original datasets; they start with a space)
# ----------------------------------------------------------------------------------------------------------------------

PROMPTS = {
    "caption": " what does the image describe?",
    "vqa": " {question}",
    "classification": " what does the image describe?",
    "summarization": ' what is the summary of article " {text} "?',
    "nli": ' can text1 " {premise} " imply text2 " {hypothesis} "?',
    "grounding": ' which region does the text " {text} " describe?',
    "region_caption": "  what does the region describe? region:",
    "detection": " what are the objects in the image?",
    "visual_entailment": ' can image and text1 " {caption} " imply text2 " {hypothesis} "?',
    "itm": ' does the image describe " {caption} "?',
    "text_infill": ' what is the complete text of " {text} "?',
    "image_infill": " what is the image in the middle part?",
    "image_gen": " what is the complete image? caption: {caption}",
    "ocr": " what are the texts on the image?",
}


def collate_tokens(seqs: Sequence[Sequence[int] | Tensor], pad_id: int = 1, pad_to: Optional[int] = None) -> Tensor:
    """Right-pad a list of id sequences into a (B, T) LongTensor (fairseq data_utils.collate_tokens)."""
    size = max(len(s) for s in seqs)
    size = size if pad_to is None else max(size, pad_to)
    out = torch.full((len(seqs), size), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.as_tensor(s, dtype=torch.long)
    return out
