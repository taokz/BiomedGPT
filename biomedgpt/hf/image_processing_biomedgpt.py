"""Image processor: Resize((S, S), bicubic) -> [0, 1] -> Normalize(mean, std); mean = std = 0.5 by default
(ImageNet statistics for MedMNIST). Same numbers as `biomedgpt.processing.ImageProcessor` and the original
torchvision pipeline (caption_dataset.py:329-334 etc.)."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from transformers.image_processing_utils import BaseImageProcessor, BatchFeature

from biomedgpt.processing import IMAGENET_MEAN, IMAGENET_STD, ImageProcessor


class BiomedGPTImageProcessor(BaseImageProcessor):
    model_input_names = ["patch_images", "patch_masks"]

    def __init__(self, patch_image_size: int = 480, image_mean=(0.5, 0.5, 0.5), image_std=(0.5, 0.5, 0.5),
                 imagenet_default_mean_and_std: bool = False, **kwargs):
        kwargs.pop("size", None)
        super().__init__(**kwargs)
        if imagenet_default_mean_and_std:
            image_mean, image_std = IMAGENET_MEAN, IMAGENET_STD
        self.patch_image_size = int(patch_image_size)
        self.image_mean, self.image_std = list(image_mean), list(image_std)
        self.imagenet_default_mean_and_std = imagenet_default_mean_and_std
        self._proc = ImageProcessor(self.patch_image_size, self.image_mean, self.image_std)

    def preprocess(self, images, return_tensors="pt", **kwargs) -> BatchFeature:
        if isinstance(images, (Image.Image, np.ndarray, torch.Tensor)):
            images = [images]
        tensors = []
        for im in images:
            if isinstance(im, np.ndarray):
                im = Image.fromarray(im)
            elif isinstance(im, torch.Tensor):
                im = Image.fromarray(im.permute(1, 2, 0).mul(255).clamp(0, 255).byte().numpy())
            tensors.append(self._proc(im))
        data = {"patch_images": torch.stack(tensors), "patch_masks": torch.ones(len(tensors), dtype=torch.bool)}
        if return_tensors != "pt":
            data = {k: v.numpy() for k, v in data.items()}
        return BatchFeature(data=data, tensor_type=None)

    def to_dict(self):
        d = super().to_dict()
        d.pop("_proc", None)
        return d
