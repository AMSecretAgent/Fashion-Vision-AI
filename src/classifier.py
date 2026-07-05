"""
FashionVision AI — Transfer-Learning Classifier (ResNet50 / EfficientNet)
=========================================================================
Demonstrates classical CNN transfer learning alongside CLIP's multimodal
approach, so the project showcases *both* paradigms.

Transfer-learning recipe implemented here:
  1. Load a backbone pretrained on ImageNet (1.28M images, 1000 classes).
  2. FREEZE the convolutional feature extractor — those filters already
     encode edges → textures → shapes → object parts.
  3. Replace the final fully-connected layer with a new head sized for our
     fashion categories.
  4. (Optional) fine-tune ONLY the new head on a small labeled sample —
     minutes on CPU, no training from scratch.

Even *without* any fine-tuning, the frozen backbone is useful: its 2048-d
penultimate activations are strong generic visual features, exposed via
`extract_features()` and compared against CLIP embeddings in evaluation.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, List

import torch
import torch.nn as nn
from torchvision import models

from . import config
from .clip_analyzer import get_device
from .preprocessing import preprocess_for_classifier


class FashionClassifier(nn.Module):
    """ImageNet backbone + new classification head for fashion categories."""

    def __init__(
        self,
        num_classes: int = len(config.CLOTHING_CATEGORIES),
        backbone: str = "resnet50",
    ):
        super().__init__()
        self.backbone_name = backbone

        if backbone == "resnet50":
            net = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
            in_features = net.fc.in_features            # 2048
            net.fc = nn.Identity()                      # strip original head
        elif backbone == "efficientnet_b0":
            net = models.efficientnet_b0(
                weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1
            )
            in_features = net.classifier[1].in_features  # 1280
            net.classifier = nn.Identity()
        else:
            raise ValueError(f"Unknown backbone: {backbone}")

        # --- Transfer learning: freeze every pretrained parameter ---------
        for p in net.parameters():
            p.requires_grad = False

        self.features = net
        # New trainable head (the ONLY thing that would ever be trained).
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():                # backbone stays frozen
            feats = self.features(x)
        return self.head(feats)

    @torch.no_grad()
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Penultimate-layer features (2048-d for ResNet50) — a classic
        'CNN as feature extractor' use of transfer learning."""
        return self.features(x)


class ClassifierService:
    """Inference wrapper: image → (category, confidence) list."""

    def __init__(self, backbone: str = "resnet50"):
        self.device = get_device()
        self.model = FashionClassifier(backbone=backbone).to(self.device).eval()
        self.labels: List[str] = list(config.CLOTHING_CATEGORIES)

    def load_head(self, checkpoint_path) -> None:
        """Load a fine-tuned head produced by scripts/train_head.py."""
        state = torch.load(checkpoint_path, map_location=self.device)
        self.model.head.load_state_dict(state)

    @torch.no_grad()
    def predict(self, image_source, top_k: int = 3) -> List[Dict]:
        tensor = preprocess_for_classifier(image_source).to(self.device)
        logits = self.model(tensor)
        probs = torch.softmax(logits, dim=-1).squeeze(0)
        conf, idx = probs.topk(top_k)
        return [
            {"label": self.labels[i], "confidence": float(c)}
            for c, i in zip(conf.tolist(), idx.tolist())
        ]

    @torch.no_grad()
    def features(self, image_source) -> torch.Tensor:
        tensor = preprocess_for_classifier(image_source).to(self.device)
        return self.model.extract_features(tensor).squeeze(0).cpu()


@lru_cache(maxsize=1)
def get_classifier(backbone: str = "resnet50") -> ClassifierService:
    return ClassifierService(backbone=backbone)
