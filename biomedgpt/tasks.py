"""Task specifications: how a Record becomes an Example and how a generated hypothesis becomes a prediction.

Every prompt, target format and decoding rule is copied from the original dataset classes (BiomedGPT `data/`,
OFA `data/` for the tasks BiomedGPT dropped); the source file is cited per task.

    enc = Encoding(tokenizer, patch_image_size=384, ...)
    ex = TASKS["vqa"].encode(record, enc, train=False)
    pred = TASKS["vqa"].decode(hyp_ids, ex, enc)
"""

from __future__ import annotations

import string
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np
import torch
from PIL import Image

from biomedgpt.constraints import CandidateSet
from biomedgpt.processing import IMAGENET_MEAN, IMAGENET_STD, ImageProcessor, Tokenizer, pre_caption, pre_question
from biomedgpt.schema import Example, Record


@dataclass
class Encoding:
    """Everything a TaskSpec needs besides the record: tokenizer, image preprocessing and the task hyper-parameters
    of the original scripts (OFAConfig / per-task configs)."""

    tokenizer: Tokenizer
    patch_image_size: int = 480
    max_src_length: int = 128
    max_tgt_length: int = 30
    imagenet_default_mean_and_std: bool = False
    num_bins: int = 1000
    max_image_size: int = 512  # boxes are divided by this after resizing (unify_dataset / refcoco_dataset)
    code_image_size: int = 128
    prompt_type: str = "none"  # none | src | prev_output (vqa / nli / snli_ve)
    add_object: bool = False
    max_object_length: int = 30
    noise_ratio: float = 0.0  # summarization decoder-input noise (train only)
    candidates: dict[str, CandidateSet] = field(default_factory=dict)  # closed sets per task name
    train_transform: Optional[Callable[[Image.Image], torch.Tensor]] = None  # augmentation for image tasks
    # box-aware training transforms ("grounding": visual_grounding_transform, "detection": detection_transform of
    # unify_dataset.py); the quantised <bin> targets follow the crop / jitter. Unset = plain resize (eval path).
    box_transforms: dict[str, Any] = field(default_factory=dict)
    rng: Any = None  # random.Random for train-time randomness
    torch_rng: Any = None  # torch.Generator for torch-based noise (summarization decoder noise)

    def __post_init__(self):
        mean, std = (IMAGENET_MEAN, IMAGENET_STD) if self.imagenet_default_mean_and_std else ((0.5,) * 3, (0.5,) * 3)
        self.image_processor = ImageProcessor(self.patch_image_size, mean, std)
        if self.rng is None:
            import random

            self.rng = random.Random(0)
        if self.torch_rng is None:
            self.torch_rng = torch.Generator().manual_seed(self.rng.randrange(1 << 30))

    @property
    def tok(self) -> Tokenizer:
        return self.tokenizer

    def image(self, im: Optional[Image.Image], train: bool) -> Optional[torch.Tensor]:
        if im is None:
            return None
        if train and self.train_transform is not None:
            return self.train_transform(im)
        return self.image_processor(im)

    def image_with_boxes(self, im: Image.Image, boxes: list[list[float]], train: bool,
                         kind: str) -> tuple[torch.Tensor, list[list[int]], list[int]]:
        """-> (image tensor, <bin> ids (4 per box), indices of the boxes that survived the transform).
        kind "grounding": patch_image_size (visual_grounding_transform); "detection": 2 * code_image_size
        (LargeScaleJitter output, unify_dataset.py:224). bins = round(box / max_image_size * (num_bins - 1))."""
        size = self.patch_image_size if kind == "grounding" else 2 * self.code_image_size
        t = self.box_transforms.get(kind) if train else None
        if t is None:
            proc = self.image_processor if size == self.patch_image_size else ImageProcessor(
                size, self.image_processor.mean.flatten().tolist(), self.image_processor.std.flatten().tolist())
            bins = [self.tok.encode_boxes([b], im.size, size, self.max_image_size) for b in boxes]
            return proc(im), bins, list(range(len(boxes)))
        w, h = im.size
        bt = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        target = {"boxes": bt, "labels": np.arange(len(boxes)), "area": (bt[:, 2] - bt[:, 0]) * (bt[:, 3] - bt[:, 1]),
                  "size": torch.tensor([h, w])}
        img, target = t(im, target)  # Normalize divides the boxes by max_image_size
        nb = self.tok.num_bins - 1
        bins = [[self.tok.bin_id(min(nb, max(0, int(c)))) for c in (box[:4] * nb).round().tolist()]  # float32 round
                for box in target["boxes"]]
        return img, bins, [int(i) for i in target["labels"]]

    def set_candidates(self, task: str, answers: list[str]) -> CandidateSet:
        self.candidates[task] = CandidateSet(answers, self.tokenizer)
        return self.candidates[task]


def strip_punctuation(text: str) -> str:
    return text.translate(str.maketrans("", "", string.punctuation)).strip()


# ----------------------------------------------------------------------------------------------------------------------
# Base class
# ----------------------------------------------------------------------------------------------------------------------


@dataclass
class TaskSpec:
    name: str
    prompt: str  # format string over record fields; starts with a space like every BiomedGPT prompt
    modality: str = "image+text"  # image+text | text | image
    closed_set: bool = False  # answers come from a CandidateSet (constrained decoding / allcand scoring)
    metric: str = "accuracy"
    # generation defaults (from the original eval scripts / eval_args)
    beam: int = 5
    max_len: int = 30
    min_len: int = 1
    no_repeat_ngram_size: int = 0
    len_penalty: float = 1.0
    normalize_scores: bool = True
    inference: str = "beam"  # beam | allcand (exhaustive candidate scoring) | forward; the original eval mode
    uses_prompt_type: bool = False  # vqa / nli / snli_ve use prompt_type none|src|prev_output
    target_leading_space: bool = True  # tgt = enc(" " + answer); summarization encodes without the space
    label_only_no_eos: bool = False  # mnli: only the label token is a target, no eos

    # -- helpers --------------------------------------------------------------------------------------------------
    def source_text(self, r: Record, enc: Encoding) -> str:
        return self.prompt.format(**self.fields(r, enc))

    def fields(self, r: Record, enc: Encoding) -> dict[str, Any]:
        return {"text": r.text or "", "text2": r.text2 or "", "question": r.text or "", "caption": r.text or ""}

    def target_text(self, r: Record, enc: Encoding, train: bool) -> str:
        return r.target or ""

    def candidates(self, r: Record, enc: Encoding) -> Optional[CandidateSet]:
        if r.candidates:  # per-record options (multiple choice)
            return CandidateSet(r.candidates, enc.tok)
        return enc.candidates.get(self.name) if self.closed_set else None

    def build(self, r: Record, enc: Encoding, src_ids: list[int], tgt_ids: list[int], train: bool,
              image: Optional[torch.Tensor] = None, patch_mask: bool = True, code_mask: bool = False,
              constraint_range=None, meta: Optional[dict] = None) -> Example:
        """Assemble source / decoder input / target following prompt_type (vqa_gen_dataset.py:176-190,
        mnli_dataset.py:435-453)."""
        tok = enc.tok
        src = [tok.bos_id] + src_ids + [tok.eos_id]
        ptype = enc.prompt_type if self.uses_prompt_type else "none"
        if ptype == "none":
            base, prefix = [tok.bos_id], []
        elif ptype == "src":
            base, prefix = src, src[1:]
        elif ptype == "prev_output":
            base, prefix = src[:-1], src[1:-1]
        else:
            raise ValueError(ptype)
        if self.label_only_no_eos:  # mnli: decoder reads the prompt; target = pads + label (no eos)
            prev = base
            target = [tok.pad_id] * (len(base) - 1) + tgt_ids[:1]
            answer_start = len(base)
        else:
            prev = base + tgt_ids
            target = prev[1:] + [tok.eos_id]
            answer_start = len(base)
            target = [tok.pad_id] * (answer_start - 1) + target[answer_start - 1:]
        return Example(id=r.id, task=self.name, source=src, prev_output=prev, target=target, prefix=prefix,
                       image=image, patch_mask=patch_mask and image is not None, code_mask=code_mask, conf=r.conf,
                       constraint=self.candidates(r, enc), answer_start=answer_start, constraint_range=constraint_range,
                       meta={"ref": r.ref_dict(), "image_size": r.image.size if r.image is not None else None,
                             **(meta or {}), **r.meta})

    # -- public API -----------------------------------------------------------------------------------------------
    def encode(self, r: Record, enc: Encoding, train: bool = False) -> Example:
        src_ids = enc.tok.encode(self.source_text(r, enc))
        tgt_text = self.target_text(r, enc, train)
        space = " " if self.target_leading_space else ""
        tgt_ids = enc.tok.encode(space + tgt_text, max_len=self.max_tgt_tokens(enc))
        image = enc.image(r.image, train) if self.modality != "text" else None
        return self.build(r, enc, src_ids, tgt_ids, train, image=image)

    def max_tgt_tokens(self, enc: Encoding) -> Optional[int]:
        return None

    def decode(self, hyp: list[int] | torch.Tensor, ex: Example, enc: Encoding) -> Any:
        """Generated ids (incl. the forced prefix and eos) -> prediction string."""
        ids = list(hyp.tolist() if isinstance(hyp, torch.Tensor) else hyp)
        return enc.tok.decode(ids[len(ex.prefix):]).strip()

    def reference(self, ex: Example) -> Any:
        return ex.meta.get("ref", {})


# ----------------------------------------------------------------------------------------------------------------------
# Downstream tasks
# ----------------------------------------------------------------------------------------------------------------------


@dataclass
class VQATask(TaskSpec):
    """vqa_gen_dataset.py:159-190. Source ' {question}' (+'?') (+ ' object: a b c'); closed set from ans2label."""

    name: str = "vqa"
    prompt: str = " {question}"
    closed_set: bool = True
    uses_prompt_type: bool = True
    beam: int = 1  # scripts/vqa/evaluate_vqa_rad_beam_scale.sh: --beam=1 --unnormalized
    max_len: int = 200  # fairseq --max-len-b default; the original eval scripts do not shorten it
    normalize_scores: bool = False
    append_question_mark: bool = True

    def source_text(self, r, enc):
        q = pre_question(r.text or "", enc.max_src_length)
        if self.append_question_mark and not q.endswith("?"):
            q = q + "?"
        text = f" {q}"
        if enc.add_object and r.objects:
            text += " object: " + " ".join(r.objects[: enc.max_object_length])
        return text

    def target_text(self, r, enc, train):
        ref = r.ref_dict()
        return max(ref, key=ref.get) if ref else (r.target or "")

    def max_tgt_tokens(self, enc):
        return enc.max_tgt_length

    def encode(self, r, enc, train=False):
        ex = super().encode(r, enc, train)
        ref = r.ref_dict()
        if ref:
            ex.conf = r.conf * (ref[self.target_text(r, enc, train)] if r.ref else 1.0)  # conf = answer score
        return ex


@dataclass
class CaptionTask(TaskSpec):
    """caption_dataset.py:336-359. Train target: punctuation stripped, first max_tgt_length words."""

    name: str = "caption"
    prompt: str = " what does the image describe?"
    metric: str = "cider"
    beam: int = 10  # scripts/caption/evaluate_peir_gross.sh (beam 5 / max_len_b 16 are the training-time --eval-args)
    max_len: int = 32
    no_repeat_ngram_size: int = 3

    def target_text(self, r, enc, train):
        cap = r.target or ""
        if train:
            words = strip_punctuation(cap).split()
            return " ".join(words[: enc.max_tgt_length])
        refs = " ".join(cap.split()).split("&&")
        return "&&".join(strip_punctuation(c) for c in refs)

    def decode(self, hyp, ex, enc):
        return strip_punctuation(super().decode(hyp, ex, enc))

    def reference(self, ex):
        return [strip_punctuation(c) for c in (ex.meta.get("caption") or "").split("&&")]

    def encode(self, r, enc, train=False):
        ex = super().encode(r, enc, train)
        ex.meta["caption"] = r.target or ""
        return ex


@dataclass
class ClassificationTask(TaskSpec):
    """image_classify_dataset.py:163-186 (MedMNIST): ' what does the image describe?' -> ' {class name}'."""

    name: str = "image_classification"
    prompt: str = " what does the image describe?"
    closed_set: bool = True
    beam: int = 1
    normalize_scores: bool = False
    inference: str = "allcand"  # eval_utils.py:307-348 (image_classify): exhaustive candidate scoring, always


@dataclass
class SummarizationTask(TaskSpec):
    """summary_dataset.py:280-318. Source pre_caption'd and token-truncated; target without leading space."""

    name: str = "summarization"
    prompt: str = ' what is the summary of article " {text} "?'
    modality: str = "text"
    metric: str = "rouge"
    beam: int = 5
    max_len: int = 128
    len_penalty: float = 0.7
    no_repeat_ngram_size: int = 3
    target_leading_space: bool = False

    def source_text(self, r, enc):
        src = pre_caption(r.text or "", enc.max_src_length).replace("<unk>", "unk")
        return self.prompt.format(text=src)

    def target_text(self, r, enc, train):
        return pre_caption(r.target or "", enc.max_tgt_length)

    def encode(self, r, enc, train=False):
        tok = enc.tok
        src_ids = tok.encode(self.source_text(r, enc), max_len=enc.max_src_length)
        tgt_ids = tok.encode(self.target_text(r, enc, train))
        ex = self.build(r, enc, src_ids, tgt_ids, train)
        if train and enc.noise_ratio > 0:  # summary_dataset.py:313-318: noise the DECODER INPUT only
            from biomedgpt.noise import noise_decoder_input

            ex.prev_output = [tok.bos_id] + noise_decoder_input(tgt_ids, enc.noise_ratio, tok, enc.torch_rng)
        ex.meta["target_str"] = (r.target or "").lower()
        return ex

    def decode(self, hyp, ex, enc):
        return super().decode(hyp, ex, enc).lower().strip()

    def reference(self, ex):
        return ex.meta.get("target_str", "")


@dataclass
class TextClassificationTask(TaskSpec):
    """GLUE-style closed-set text tasks (mnli_dataset.py:426-459 for MedNLI; OFA nlu_data/* for the others).
    The label is a single token; only it is a loss target (no eos); eval = argmax over the label logits."""

    name: str = "nli"
    prompt: str = ' can text1 " {text} " imply text2 " {text2} "?'
    modality: str = "text"
    closed_set: bool = True
    uses_prompt_type: bool = True
    label_only_no_eos: bool = True
    beam: int = 1
    max_len: int = 1
    normalize_scores: bool = False

    def fields(self, r, enc):
        def norm(s):
            return " ".join((s or "").lower().strip().split()[: enc.max_src_length])

        return {"text": norm(r.text), "text2": norm(r.text2)}


@dataclass
class VisualEntailmentTask(TaskSpec):
    """OFA snli_ve_dataset.py:151-157: ' does the image describe " {hypothesis} "?' or with caption
    ' can image and text1 " {caption} " imply text2 " {hypothesis} "?' -> yes / no / maybe."""

    name: str = "visual_entailment"
    prompt: str = ' can image and text1 " {caption} " imply text2 " {text2} "?'
    closed_set: bool = True
    uses_prompt_type: bool = True
    beam: int = 1
    normalize_scores: bool = False
    inference: str = "allcand"  # eval_utils.py:194-251 (snli_ve): all-candidate scoring

    def fields(self, r, enc):
        hyp = pre_caption(r.text2 or "", enc.max_src_length)
        if r.text:
            return {"caption": pre_caption(r.text, enc.max_src_length), "text2": hyp}
        return {"caption": "", "text2": hyp}

    def source_text(self, r, enc):
        f = self.fields(r, enc)
        if not f["caption"]:
            return f' does the image describe " {f["text2"]} "?'
        return self.prompt.format(**f)


@dataclass
class GroundingTask(TaskSpec):
    """refcoco_dataset.py:127-165 / unify_dataset.py:294-310: text -> 4 <bin> tokens of the box."""

    name: str = "grounding"
    prompt: str = ' which region does the text " {text} " describe?'
    metric: str = "iou_acc"
    beam: int = 5
    max_len: int = 4
    min_len: int = 4
    no_repeat_ngram_size: int = 3
    target_leading_space: bool = False

    def source_text(self, r, enc):
        return self.prompt.format(text=pre_caption(r.text or "", enc.max_src_length))

    def encode(self, r, enc, train=False):
        tok = enc.tok
        src_ids = tok.encode(self.source_text(r, enc))
        image, bins, _ = enc.image_with_boxes(r.image, r.boxes[:1], train, "grounding")
        tgt_ids = bins[0] if bins else []  # inference requests carry no box
        start = tok.bin0
        return self.build(r, enc, src_ids, tgt_ids, train, image=image, meta={"boxes": r.boxes, "bin_ids": tgt_ids},
                          constraint_range=(start, start + tok.num_bins))

    def decode(self, hyp, ex, enc):
        ids = list(hyp.tolist() if isinstance(hyp, torch.Tensor) else hyp)
        boxes = enc.tok.decode_boxes(ids, ex.meta["image_size"], enc.patch_image_size, enc.max_image_size)
        return boxes[0] if boxes else [0.0, 0.0, 0.0, 0.0]

    def reference(self, ex):
        return ex.meta["boxes"][0]


@dataclass
class DetectionTask(TaskSpec):
    """unify_dataset.py:424-466: ' what are the objects in the image?' -> '<bin>x4 category' per object."""

    name: str = "detection"
    prompt: str = " what are the objects in the image?"
    metric: str = "map50"
    beam: int = 5
    max_len: int = 100
    target_leading_space: bool = False

    def encode(self, r, enc, train=False):
        tok = enc.tok
        src_ids = tok.encode(self.prompt)
        tgt_ids: list[int] = []
        image, bins, keep = enc.image_with_boxes(r.image, r.boxes, train, "detection")
        for b, i in zip(bins, keep):
            tgt_ids += b + tok.encode(f" {r.labels[i]}")
        return self.build(r, enc, src_ids, tgt_ids, train, image=image, meta={"boxes": r.boxes, "labels": r.labels})

    def decode(self, hyp, ex, enc):
        """-> list of (box, label): groups of 4 bins followed by text until the next bin."""
        tok = enc.tok
        ids = list(hyp.tolist() if isinstance(hyp, torch.Tensor) else hyp)
        out, i = [], 0
        is_bin = [tok.bin0 <= t < tok.bin0 + tok.num_bins for t in ids]
        while i < len(ids):
            if i + 3 < len(ids) and all(is_bin[i: i + 4]):
                box = tok.decode_boxes(ids[i: i + 4], ex.meta["image_size"], 2 * enc.code_image_size,
                                       enc.max_image_size)[0]
                j = i + 4
                while j < len(ids) and not is_bin[j] and ids[j] != tok.eos_id:
                    j += 1
                out.append((box, tok.decode(ids[i + 4: j]).strip()))
                i = j
            else:
                i += 1
        return out

    def reference(self, ex):
        return list(zip(ex.meta["boxes"], ex.meta["labels"]))


@dataclass
class RegionCaptionTask(TaskSpec):
    """unify_dataset.py:337-347: '  what does the region describe? region:' + 4 bins -> caption."""

    name: str = "region_caption"
    prompt: str = "  what does the region describe? region:"
    metric: str = "cider"
    max_len: int = 30

    def encode(self, r, enc, train=False):
        tok = enc.tok
        bins = r.meta.get("bin_ids")  # pretraining pairs reuse the grounding example's image and region bins
        if bins is not None:
            image = None
        else:
            image, all_bins, _ = enc.image_with_boxes(r.image, r.boxes[:1], train, "grounding")
            bins = all_bins[0]
        src_ids = tok.encode(self.prompt) + list(bins)
        tgt_ids = tok.encode(" " + pre_caption(r.target or "", enc.max_tgt_length))
        return self.build(r, enc, src_ids, tgt_ids, train, image=image)


@dataclass
class OCRTask(TaskSpec):
    """OFA ocr_dataset.py: ' what are the texts on the image?' -> lowercased text; exact match ignoring spaces."""

    name: str = "ocr"
    prompt: str = " what are the texts on the image?"
    metric: str = "ocr_acc"
    max_len: int = 64

    def target_text(self, r, enc, train):
        return (r.target or "").lower()[: enc.max_tgt_length]


@dataclass
class ITMTask(TaskSpec):
    """unify_dataset.py:348-359: ' does the image describe " {caption} "?' -> yes / no."""

    name: str = "itm"
    prompt: str = ' does the image describe " {caption} "?'
    closed_set: bool = True
    beam: int = 1

    def fields(self, r, enc):
        return {"caption": pre_caption(r.text or "", enc.max_src_length)}


@dataclass
class VQAVerifyTask(TaskSpec):
    """unify_dataset.py:325-335: ' what is the answer to question " {q} ". is " {a} "?' -> yes / no."""

    name: str = "vqa_yesno"
    prompt: str = ' what is the answer to question " {question} ". is " {text2} "?'
    closed_set: bool = True
    beam: int = 1

    def fields(self, r, enc):
        return {"question": pre_question(r.text or "", enc.max_src_length), "text2": r.text2 or ""}


@dataclass
class TextInfillTask(TaskSpec):
    """unify_dataset.py:362-394: whole-word span masking; target = the full original text (not just the spans)."""

    name: str = "text_infill"
    prompt: str = ' what is the complete text of " {text} "?'
    modality: str = "text"
    metric: str = "loss"
    max_len: int = 256

    def encode(self, r, enc, train=False):
        from biomedgpt.noise import TextInfiller, text_infill_example

        infiller = enc.candidates.get("_infiller")
        if infiller is None:  # built once per Encoding (scans the vocabulary for word starts)
            infiller = enc.candidates["_infiller"] = TextInfiller(enc.tok, seed=enc.rng.randrange(1 << 30))
        src_ids, tgt_ids = text_infill_example(enc.tok, r.text or "", infiller, max_len=512, keep_last=256)
        tok = enc.tok
        # process_pure_text pairs the text with a zero image and patch_mask=False (conf 2.0 in pretraining)
        ex = Example(id=r.id, task=self.name, source=src_ids, prev_output=[tok.bos_id] + tgt_ids[:-1], target=tgt_ids,
                     image=torch.zeros(3, 2 * enc.code_image_size, 2 * enc.code_image_size),  # unify_dataset.py:363
                     patch_mask=False, conf=r.conf,
                     meta={"text": r.text, **r.meta})
        return ex

    def decode(self, hyp, ex, enc):
        return enc.tok.decode(hyp).strip()

    def reference(self, ex):
        return (ex.meta.get("text") or "").lower().strip()


@dataclass
class ImageInfillTask(TaskSpec):
    """unify_dataset.py:396-422: centre region zeroed; target = 256 <code_i> tokens of the centre crop."""

    name: str = "image_infill"
    prompt: str = " what is the image in the middle part?"
    modality: str = "image"
    metric: str = "code_acc"
    max_len: int = 256
    min_len: int = 256
    target_leading_space: bool = False

    def encode(self, r, enc, train=False):
        tok = enc.tok
        img = ImageProcessor(2 * enc.code_image_size)(r.image)  # pretraining images are already 256x256
        lo, hi = enc.code_image_size // 2, enc.code_image_size // 2 + enc.code_image_size
        img[:, lo:hi, lo:hi] = 0
        if train and not r.codes:
            raise ValueError(f"image_infill record {r.id!r} has no VQ codes: the target would be a bare eos. Produce "
                             "codes with the original scripts/preprocess/pretraining/generate_code.py (VQ-GAN) first.")
        tgt_ids = [tok.code_id(c) for c in r.codes]
        start = tok.code0
        return self.build(r, enc, tok.encode(self.prompt), tgt_ids, train, image=img, code_mask=True,
                          constraint_range=(start, start + tok.num_codes), meta={"codes": r.codes})

    def decode(self, hyp, ex, enc):
        tok = enc.tok
        ids = list(hyp.tolist() if isinstance(hyp, torch.Tensor) else hyp)
        return [t - tok.code0 for t in ids if tok.code0 <= t < tok.code0 + tok.num_codes]

    def reference(self, ex):
        return ex.meta["codes"]


@dataclass
class ImageGenTask(ImageInfillTask):
    """OFA image_gen_dataset.py: ' what is the complete image? caption: {caption}' -> (code_image_size/8)^2 codes.
    Token generation only; decoding codes to pixels needs the VQ-GAN
    (scripts/preprocess/pretraining/generate_code.py)."""

    name: str = "image_gen"
    prompt: str = " what is the complete image? caption: {caption}"
    modality: str = "text"
    beam: int = 1

    def encode(self, r, enc, train=False):
        tok = enc.tok
        cap = " ".join((r.text or "").split()[: enc.max_src_length])
        if train and not r.codes:
            raise ValueError(f"image_infill record {r.id!r} has no VQ codes: the target would be a bare eos. Produce "
                             "codes with the original scripts/preprocess/pretraining/generate_code.py (VQ-GAN) first.")
        tgt_ids = [tok.code_id(c) for c in r.codes]
        start = tok.code0
        return self.build(r, enc, tok.encode(self.prompt.format(caption=cap)), tgt_ids, train, image=None,
                          code_mask=True, constraint_range=(start, start + tok.num_codes), meta={"codes": r.codes})


@dataclass
class TextQATask(TaskSpec):
    """Closed-set text QA (PubMedQA yes/no/maybe; MedMCQA options A-D): generic template, candidates per record
    or per task. Not in the public BiomedGPT scripts (2025 report); template is ours."""

    name: str = "text_qa"
    prompt: str = ' question: " {text} " context: " {text2} "'
    modality: str = "text"
    closed_set: bool = True
    uses_prompt_type: bool = True
    beam: int = 1
    normalize_scores: bool = False

    def fields(self, r, enc):
        return {"text": pre_question(r.text or "", enc.max_src_length),
                "text2": " ".join((r.text2 or "").lower().split()[: enc.max_src_length])}


@dataclass
class InstructionTask(VQATask):
    """Instruction-tuned / zero-shot VQA: same source as VQA, free-form target, unconstrained beam search
    (checkpoints.md instruction-tuned checkpoints; --zero-shot / --unconstrained-training)."""

    name: str = "instruction"
    closed_set: bool = False
    append_question_mark: bool = False
    beam: int = 5
    max_len: int = 64
    normalize_scores: bool = True


# OFA GLUE templates (OFA data/nlu_data/*_dataset.py), reusable for any yes/no text classification
GLUE_PROMPTS = {
    "cola": ' is the text " {text} " grammatically correct?',
    "mnli": ' can text1 " {text} " imply text2 " {text2} "?',
    "rte": ' can text1 " {text} " imply text2 " {text2} "?',
    "mrpc": ' does text1 " {text} " and text2 " {text2} " have the same semantics?',
    "qnli": ' does " {text} " contain the answer to question " {text2} "?',
    "qqp": ' is question " {text} " and question " {text2} " equivalent?',
    "sst2": ' is the sentiment of text " {text} " positive or negative?',
}

TASKS: dict[str, TaskSpec] = {
    t.name: t
    for t in [VQATask(), CaptionTask(), ClassificationTask(), SummarizationTask(), TextClassificationTask(),
              TextClassificationTask(name="text_classification", prompt=" {text}"), VisualEntailmentTask(),
              GroundingTask(), DetectionTask(), RegionCaptionTask(), OCRTask(), ITMTask(), VQAVerifyTask(),
              TextInfillTask(), ImageInfillTask(), ImageGenTask(), TextQATask(), InstructionTask()]
}
TASKS.update({f"glue_{k}": TextClassificationTask(name=f"glue_{k}", prompt=v) for k, v in GLUE_PROMPTS.items()})

# candidate sets fixed by the original tasks
DEFAULT_CANDIDATES = {
    "nli": ["maybe", "yes", "no"],
    "visual_entailment": ["yes", "no", "maybe"],
    "itm": ["yes", "no"],
    "vqa_yesno": ["yes", "no"],
    "glue_cola": ["yes", "no"], "glue_mnli": ["maybe", "yes", "no"], "glue_rte": ["yes", "no"],
    "glue_mrpc": ["yes", "no"], "glue_qnli": ["yes", "no"], "glue_qqp": ["yes", "no"],
    "glue_sst2": ["positive", "negative"],
    "text_qa": ["yes", "no", "maybe"],
}


def default_encoding(tokenizer: Tokenizer, **kw) -> Encoding:
    """Encoding with the fixed closed sets registered; dataset-specific sets (VQA answers, MedMNIST classes) are
    added with `enc.set_candidates(task, answers)`."""
    enc = Encoding(tokenizer, **kw)
    for task, answers in DEFAULT_CANDIDATES.items():
        enc.set_candidates(task, answers)
    return enc
