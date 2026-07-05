"""
FashionVision AI — BLIP Fashion Captioner
=========================================
Step 4 of the architecture: natural-language description generation.

BLIP (Bootstrapping Language-Image Pre-training) couples a ViT image
encoder with a transformer text decoder, so it can *generate* text
conditioned on an image — something CLIP (an encoder-only model) cannot do.

We use it in two modes:
  * Unconditional captioning — "describe this image".
  * Prompted captioning — we seed the decoder with a fashion-flavoured
    prefix ("a fashion photo of") to steer vocabulary toward clothing.

The raw caption is then enriched with the structured attributes coming out
of the CLIP analyzer (color, style, fabric, occasion) to produce the final
polished description shown in the UI.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict

import torch

from . import config
from .clip_analyzer import get_device
from .preprocessing import load_image


class BlipFashionCaptioner:
    def __init__(self, model_name: str = config.BLIP_MODEL_NAME):
        from transformers import BlipForConditionalGeneration, BlipProcessor

        self.device = get_device()
        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model = (
            BlipForConditionalGeneration.from_pretrained(model_name)
            .to(self.device)
            .eval()
        )

    @torch.no_grad()
    def caption(self, image_source, prompt: str | None = "a fashion photo of") -> str:
        """Generate a caption. Beam search (num_beams=4) trades a little
        speed for noticeably more fluent captions than greedy decoding."""
        image = load_image(image_source)
        if prompt:
            inputs = self.processor(image, prompt, return_tensors="pt")
        else:
            inputs = self.processor(image, return_tensors="pt")
        inputs = inputs.to(self.device)
        out = self.model.generate(
            **inputs, max_new_tokens=48, num_beams=4, repetition_penalty=1.3
        )
        return self.processor.decode(out[0], skip_special_tokens=True).strip()

    def fashion_description(self, image_source, clip_report: Dict) -> str:
        """Fuse the BLIP caption with CLIP attributes into one rich,
        human-readable fashion description (multimodal fusion at the
        decision level)."""
        raw = self.caption(image_source)

        color = clip_report["color"][0]["label"]
        style = clip_report["style"][0]["label"]
        fabric = clip_report["fabric"][0]["label"]
        category = clip_report["category"][0]["label"]
        occasion = clip_report["occasion"][0]["label"]
        season = clip_report["season"][0]["label"]

        # Avoid "a a fashion photo of ..." artifacts from the prompt prefix.
        raw = raw.removeprefix("a fashion photo of").strip(" ,.")

        return (
            f"{raw.capitalize()}. This appears to be a {color} {fabric} "
            f"{category} with a {style} aesthetic — well suited for "
            f"{occasion} during the {season} season."
        )


@lru_cache(maxsize=1)
def get_captioner() -> BlipFashionCaptioner:
    return BlipFashionCaptioner()
