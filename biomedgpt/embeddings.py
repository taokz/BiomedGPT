"""BiomedGPT as an embedding model (MedImageInsight-style use, arXiv 2410.06542 Table 7) and 3D volume aggregation.

    emb = ImageEmbedder(model, patch_image_size=384)            # biomedgpt.model.BiomedGPT or the HF class' .core
    e2d = emb.embed_images([pil, pil, ...])                      # (N, D) L2-normalised encoder embeddings
    et = emb.embed_texts(["chest x-ray with cardiomegaly"])      # (M, D) text embeddings from the same encoder
    e3d = aggregate_slices(emb.embed_images(slices), how="median")   # (D,) one embedding per 3D volume
    e3d = emb.embed_volume(volume_hwd, how="median")             # (D,), slices along the last axis

Which layer / pooling (see `BiomedGPT.get_image_embedding` in biomedgpt/model.py): the final encoder output
(after the last LayerNorm) averaged over the image patch tokens; text embeddings average the final encoder output over
the text tokens (bos/eos included, pads excluded). Vectors are L2-normalised; similarity is cosine. BiomedGPT was not
trained contrastively, so image and text embeddings are not aligned: compare images with images.

3D: a volume is embedded slice by slice (2D, the model is 2D-only) and the per-slice embeddings are aggregated with
the element-wise **median** (default), **mean** or **max**; the result is re-normalised. The median follows
MedImageInsight's choice for 3D CT retrieval (arXiv 2410.06542, Sec. 3.2.5); it has not been evaluated with BiomedGPT.
All CPU-friendly; batches slices to bound memory.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Optional

import numpy as np
import torch
from PIL import Image
from torch import Tensor

from biomedgpt.model import BiomedGPT
from biomedgpt.processing import IMAGENET_MEAN, IMAGENET_STD, ImageProcessor, Tokenizer, collate_tokens

AGGREGATIONS = ("median", "mean", "max")


def l2_normalize(x: Tensor, eps: float = 1e-8) -> Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def aggregate_slices(slice_embeddings: Tensor, how: str = "median", normalize: bool = True) -> Tensor:
    """(S, D) per-slice embeddings -> (D,) volume embedding. how: median (default) | mean | max."""
    if slice_embeddings.ndim != 2 or slice_embeddings.size(0) == 0:
        raise ValueError("expected a non-empty (S, D) tensor of slice embeddings")
    x = slice_embeddings.float()
    if how == "median":
        out = x.median(dim=0).values  # torch.median returns the lower of the two middle values for even S
    elif how == "mean":
        out = x.mean(dim=0)
    elif how == "max":
        out = x.max(dim=0).values
    else:
        raise ValueError(f"unknown aggregation {how!r}; choose from {AGGREGATIONS}")
    return l2_normalize(out) if normalize else out


def volume_to_slices(volume: np.ndarray | Tensor, axis: int = -1, window: Optional[tuple[float, float]] = None,
                     stride: int = 1, max_slices: Optional[int] = None) -> list[Image.Image]:
    """3D array (H, W, S) by default (axis selects the slice axis) -> list of RGB PIL slices.
    window (lo, hi): intensity window (e.g. CT Hounsfield (-1000, 400)); otherwise min-max per volume.
    stride / max_slices subsample evenly (MedImageInsight-style evaluations embed all slices; subsampling is a
    speed knob)."""
    v = volume.detach().cpu().numpy() if isinstance(volume, Tensor) else np.asarray(volume)
    v = np.moveaxis(v, axis, -1).astype(np.float32)
    lo, hi = window if window is not None else (float(v.min()), float(v.max()))
    v = np.clip((v - lo) / max(hi - lo, 1e-6), 0, 1)
    idx = list(range(0, v.shape[-1], stride))
    if max_slices is not None and len(idx) > max_slices:
        idx = [idx[int(round(i))] for i in np.linspace(0, len(idx) - 1, max_slices)]
    return [Image.fromarray((v[..., i] * 255).astype(np.uint8)).convert("RGB") for i in idx]


class ImageEmbedder:
    """Batching wrapper around `BiomedGPT.get_image_embedding` / `get_text_embedding`."""

    def __init__(self, model: BiomedGPT, patch_image_size: int = 384, imagenet_mean_std: bool = False,
                 tokenizer: Optional[Tokenizer] = None, batch_size: int = 8, device: Optional[str] = None,
                 pooling: str = "mean"):
        self.model = model.eval()
        self.device = device or next(model.parameters()).device
        mean, std = (IMAGENET_MEAN, IMAGENET_STD) if imagenet_mean_std else ((0.5,) * 3, (0.5,) * 3)
        self.improc = ImageProcessor(patch_image_size, mean, std)
        self.tok = tokenizer or Tokenizer()
        self.batch_size, self.pooling = batch_size, pooling

    @torch.no_grad()
    def embed_images(self, images: Sequence[Image.Image]) -> Tensor:
        out = []
        for i in range(0, len(images), self.batch_size):
            px = torch.stack([self.improc(im) for im in images[i: i + self.batch_size]]).to(self.device)
            out.append(self.model.get_image_embedding(px, pooling=self.pooling).cpu())
        return torch.cat(out) if out else torch.zeros(0, self.model.cfg.d_model)

    @torch.no_grad()
    def embed_texts(self, texts: Sequence[str], prompt: str = " {text}") -> Tensor:
        """Texts are encoded as [bos] bpe(prompt.format(text)) [eos]; the default prompt is the raw text with the
        leading space every BiomedGPT prompt carries."""
        out = []
        for i in range(0, len(texts), self.batch_size):
            ids = [[self.tok.bos_id] + self.tok.encode(prompt.format(text=t)) + [self.tok.eos_id]
                   for t in texts[i: i + self.batch_size]]
            src = collate_tokens(ids, self.tok.pad_id).to(self.device)
            out.append(self.model.get_text_embedding(src, pooling=self.pooling).cpu())
        return torch.cat(out) if out else torch.zeros(0, self.model.cfg.d_model)

    @torch.no_grad()
    def embed_volume(self, volume: np.ndarray | Tensor, how: str = "median", axis: int = -1,
                     window: Optional[tuple[float, float]] = None, stride: int = 1,
                     max_slices: Optional[int] = None) -> Tensor:
        slices = volume_to_slices(volume, axis, window, stride, max_slices)
        return aggregate_slices(self.embed_images(slices), how)
