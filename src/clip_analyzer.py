"""
FashionVision AI — CLIP Fashion Analyzer
========================================
Steps 3 & 7 of the architecture.

CLIP (Contrastive Language-Image Pre-training) was trained on 400M
image-text pairs to place images and text in a *shared* embedding space.
That gives us two superpowers, both used here:

1. Zero-shot classification (Step 3 — Fashion Understanding)
   We embed candidate label sentences ("a photo of a dress", "a photo of
   jeans", ...) and the uploaded image, then pick the label whose text
   embedding has the highest cosine similarity with the image embedding.
   No fashion-specific training is required — this is multimodal transfer
   learning in its purest form.

2. Image embeddings (Step 7 — Visual Similarity Search)
   `embed_image()` produces a 512-dimensional L2-normalized vector that the
   similarity-search module compares against a gallery with cosine
   similarity.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image

from . import config
from .preprocessing import load_image


def get_device() -> torch.device:
    if config.DEVICE_PREFERENCE == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class ClipFashionAnalyzer:
    """Wraps a pretrained CLIP model for fashion attribute prediction and
    embedding extraction. Model weights are loaded once and cached."""

    def __init__(self, model_name: str = config.CLIP_MODEL_NAME):
        # Imported lazily so the module can be inspected without torch models.
        from transformers import CLIPModel, CLIPProcessor

        self.device = get_device()
        self.model = CLIPModel.from_pretrained(model_name).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------
    @torch.no_grad()
    def embed_image(self, image_source) -> np.ndarray:
        """Image → 512-d L2-normalized CLIP embedding (numpy float32)."""
        image = load_image(image_source)
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        feats = self.model.get_image_features(**inputs)
        feats = feats / feats.norm(dim=-1, keepdim=True)  # unit length
        return feats.squeeze(0).cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """List of sentences → [N, 512] L2-normalized text embeddings."""
        inputs = self.processor(
            text=texts, return_tensors="pt", padding=True, truncation=True
        ).to(self.device)
        feats = self.model.get_text_features(**inputs)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().numpy().astype(np.float32)

    # ------------------------------------------------------------------
    # Zero-shot classification
    # ------------------------------------------------------------------
    @lru_cache(maxsize=32)
    def _label_bank(self, labels: Tuple[str, ...]) -> np.ndarray:
        """Prompt-ensembled text embeddings for a tuple of labels (cached).

        For each label we average the embeddings of several prompt templates
        ("a photo of a {}", "a fashion product photo of a {}" ...). Prompt
        ensembling is the standard trick from the CLIP paper that noticeably
        improves zero-shot accuracy.
        """
        per_label = []
        for label in labels:
            prompts = [t.format(label) for t in config.PROMPT_TEMPLATES]
            emb = self.embed_texts(prompts).mean(axis=0)
            emb /= np.linalg.norm(emb)
            per_label.append(emb)
        return np.stack(per_label)  # [num_labels, 512]

    def classify(
        self, image_embedding: np.ndarray, labels: List[str], top_k: int = 3
    ) -> List[Dict]:
        """Rank `labels` against an image embedding.

        Cosine similarities are scaled by CLIP's learned temperature (~100)
        and softmaxed into a probability distribution over the label set.
        Returns the top_k labels with confidence scores.
        """
        bank = self._label_bank(tuple(labels))
        sims = bank @ image_embedding                # cosine similarity per label
        logits = sims * 100.0                        # CLIP logit scale
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()                         # softmax
        order = np.argsort(-probs)[:top_k]
        return [
            {"label": labels[i], "confidence": float(probs[i]), "cosine": float(sims[i])}
            for i in order
        ]

    # ------------------------------------------------------------------
    # Full fashion understanding (Step 3)
    # ------------------------------------------------------------------
    def analyze(self, image_source) -> Dict:
        """Run all attribute heads on one image and return a structured
        report: category, style, color, fabric, formality, season, occasion,
        plus the raw embedding for downstream similarity search."""
        emb = self.embed_image(image_source)
        report = {
            "embedding": emb,
            "category": self.classify(emb, config.CLOTHING_CATEGORIES),
            "style": self.classify(emb, config.FASHION_STYLES),
            "color": self.classify(emb, config.DOMINANT_COLORS),
            "fabric": self.classify(emb, config.FABRIC_TYPES),
            "formality": self.classify(emb, config.FORMALITY_LEVELS, top_k=1),
            "season": self.classify(emb, config.SEASONS, top_k=1),
            "occasion": self.classify(emb, config.OCCASIONS, top_k=2),
        }
        return report


@lru_cache(maxsize=1)
def get_analyzer() -> ClipFashionAnalyzer:
    """Singleton accessor so Streamlit reruns reuse the loaded model."""
    return ClipFashionAnalyzer()
