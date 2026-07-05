"""
FashionVision AI — Image Preprocessing Pipeline
===============================================
Step 2 of the architecture: every uploaded image passes through this module
before it reaches any model.

Pipeline:  load → validate → RGB convert → resize → normalize → tensor

Two preprocessing paths are provided because different backbones expect
slightly different transforms:
  * `preprocess_for_classifier()` — classic ImageNet transform (ResNet /
    EfficientNet transfer learning).
  * CLIP and BLIP ship with their own `Processor` objects, so for those we
    only need a clean, validated PIL image (`load_image()`), and their
    processors handle model-specific resizing/normalisation internally.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Union

import torch
from PIL import Image
from torchvision import transforms

from . import config

ImageSource = Union[str, Path, bytes, io.BytesIO, Image.Image]


def load_image(source: ImageSource) -> Image.Image:
    """Load an image from a path, raw bytes, file-like object, or PIL image.

    Always returns a 3-channel RGB PIL image. Raises ValueError for
    unsupported formats or unreadable files.
    """
    if isinstance(source, Image.Image):
        img = source
    elif isinstance(source, (str, Path)):
        path = Path(source)
        if path.suffix.lower() not in config.SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported format '{path.suffix}'. "
                f"Supported: {sorted(config.SUPPORTED_FORMATS)}"
            )
        img = Image.open(path)
    elif isinstance(source, bytes):
        img = Image.open(io.BytesIO(source))
    else:  # file-like object (e.g. Streamlit UploadedFile)
        img = Image.open(source)

    # Convert palette / grayscale / RGBA images to plain RGB.
    return img.convert("RGB")


def build_classifier_transform(train: bool = False) -> transforms.Compose:
    """ImageNet-style transform used by the transfer-learning classifier.

    At inference we use the canonical resize(256) → center-crop(224) recipe;
    for (optional) head fine-tuning we add light augmentation, which is a
    standard transfer-learning practice to reduce overfitting.
    """
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(config.IMAGE_SIZE, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(config.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
    ])


def preprocess_for_classifier(source: ImageSource) -> torch.Tensor:
    """Full preprocessing for ResNet/EfficientNet: returns a [1, 3, 224, 224]
    normalized float tensor ready for inference."""
    img = load_image(source)
    tensor = build_classifier_transform(train=False)(img)
    return tensor.unsqueeze(0)  # add batch dimension


def resize_for_display(source: ImageSource, max_side: int = 512) -> Image.Image:
    """Downscale large uploads for a snappy UI without touching aspect ratio."""
    img = load_image(source)
    img.thumbnail((max_side, max_side))
    return img
