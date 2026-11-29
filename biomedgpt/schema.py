"""Unified data schema.

Record  - a raw, task-agnostic sample built by the caller or by the processor: image(s), up to two text fields,
          a target string / reference dict, boxes, VQ codes.
Example - a Record encoded for the model by a TaskSpec: token ids for source / decoder input / target, the forced
          decoder prefix, the image tensor, flags (patch_mask, code_mask), the confidence weight and the closed-set
          constraint. Conventions follow every BiomedGPT dataset (data/*/*_dataset.py): source = [bos] ids [eos],
          target = ids [eos], prev_output = [bos] ids, pad (1) in `target` marks positions that do not contribute to
          the loss.
Batch   - collated tensors ready for `BiomedGPT.forward` / `generate` (data_utils.collate_tokens semantics).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import torch
from PIL import Image
from torch import Tensor

from biomedgpt.processing import collate_tokens


@dataclass
class Record:
    id: str
    task: str
    image: Optional[Image.Image] = None
    image2: Optional[Image.Image] = None
    text: Optional[str] = None  # question / caption / article / premise / instruction
    text2: Optional[str] = None  # hypothesis / second text / context
    target: Optional[str] = None  # answer / caption / summary / label (reference)
    ref: Optional[dict[str, float]] = None  # {answer: score} for multi-answer VQA ("1|!+yes&&0.6|!+no")
    objects: list[str] = field(default_factory=list)  # VQA predicted objects (" object: ...")
    boxes: list[list[float]] = field(default_factory=list)  # (x0, y0, x1, y1) in original pixels
    labels: list[str] = field(default_factory=list)  # category per box
    codes: list[int] = field(default_factory=list)  # VQ-GAN codes (image infilling / generation)
    candidates: Optional[list[str]] = None  # per-record closed set (e.g. multiple-choice options)
    conf: float = 1.0
    meta: dict[str, Any] = field(default_factory=dict)  # answer_type, dataset name, ...

    def ref_dict(self) -> dict[str, float]:
        if self.ref:
            return self.ref
        return {self.target: 1.0} if self.target is not None else {}


@dataclass
class Example:
    id: str
    task: str
    source: list[int]
    prev_output: list[int]
    target: list[int]
    prefix: list[int] = field(default_factory=list)  # forced decoder tokens at inference (prompt without bos)
    image: Optional[Tensor] = None  # (3, S, S)
    patch_mask: bool = False  # True = the image is real (False = placeholder for text-only samples)
    code_mask: bool = False  # True = the target consists of <code_i> tokens
    conf: float = 1.0
    constraint: Any = None  # CandidateSet for closed-set tasks (None = free generation)
    answer_start: int = 1  # index in prev_output where the answer begins (constraint masks / loss)
    constraint_range: Optional[tuple[int, int]] = None  # (start, end) vocab window for code/bin generation
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Batch:
    ids: list[str]
    src_tokens: Tensor  # (B, T)
    prev_output_tokens: Tensor  # (B, L)
    target: Tensor  # (B, L), pad = ignore
    patch_images: Optional[Tensor]  # (B, 3, S, S) or None when no sample has an image
    patch_masks: Optional[Tensor]  # (B,) bool
    code_masks: Optional[Tensor]  # (B,) bool or None
    conf: Tensor  # (B,)
    prefix_tokens: Optional[Tensor]  # (B, P) or None
    constraint_masks: Optional[Tensor]  # (B, L, V) bool or None
    constraint_range: Optional[tuple[int, int]]
    examples: list[Example]

    def to(self, device) -> Batch:
        for k, v in self.__dict__.items():
            if isinstance(v, Tensor):
                setattr(self, k, v.to(device, non_blocking=True))
        return self

    @property
    def ntokens(self) -> int:
        return int(self.target.ne(1).sum())

    def model_inputs(self) -> dict:
        return {"src_tokens": self.src_tokens, "prev_output_tokens": self.prev_output_tokens,
                "patch_images": self.patch_images, "patch_masks": self.patch_masks, "code_masks": self.code_masks}


def collate(examples: list[Example], pad_id: int = 1, vocab_size: Optional[int] = None,
            with_constraint_masks: bool = True) -> Batch:
    """Right-pad and stack a list of Examples (data_utils.collate_tokens for every dataset in BiomedGPT).
    Samples without an image get a zero image and patch_mask=False when at least one sample has an image."""
    src = collate_tokens([e.source for e in examples], pad_id)
    prev = collate_tokens([e.prev_output for e in examples], pad_id)
    tgt = collate_tokens([e.target for e in examples], pad_id)
    images = [e.image for e in examples]
    patch_images = patch_masks = None
    if any(im is not None for im in images):
        shape = next(im for im in images if im is not None).shape
        patch_images = torch.stack([im if im is not None else torch.zeros(shape) for im in images])
        patch_masks = torch.tensor([e.patch_mask and e.image is not None for e in examples])
    code_masks = torch.tensor([e.code_mask for e in examples]) if any(e.code_mask for e in examples) else None
    prefix = None
    if any(len(e.prefix) for e in examples):
        prefix = collate_tokens([e.prefix for e in examples], pad_id)
    cmasks = None
    if with_constraint_masks and any(e.constraint is not None for e in examples):
        V = vocab_size or next(e.constraint.vocab_size for e in examples if e.constraint is not None)
        cmasks = torch.zeros(len(examples), prev.size(1), V, dtype=torch.bool)
        for i, e in enumerate(examples):
            if e.constraint is not None:
                m = e.constraint.constraint_mask(e.prev_output, e.answer_start)
                cmasks[i, : m.size(0)] = m
            else:
                cmasks[i] = True  # unconstrained sample in a mixed batch: everything allowed
    ranges = [e.constraint_range for e in examples]  # batch-level only when EVERY example has the same range
    crange = ranges[0] if ranges[0] is not None and all(r == ranges[0] for r in ranges) else None
    return Batch(ids=[e.id for e in examples], src_tokens=src, prev_output_tokens=prev, target=tgt,
                 patch_images=patch_images, patch_masks=patch_masks, code_masks=code_masks,
                 conf=torch.tensor([float(e.conf) for e in examples]), prefix_tokens=prefix, constraint_masks=cmasks,
                 constraint_range=crange, examples=examples)
