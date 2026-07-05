"""
FashionVision AI — Visual Similarity Search
===========================================
Step 7 of the architecture: content-based image retrieval with CLIP.

How it works
------------
Offline (scripts/build_database.py):
    every gallery image  →  CLIP image encoder  →  512-d unit vector
    all vectors stacked into a [N, 512] matrix and saved to embeddings.npz

Online (this module):
    query image → 512-d unit vector q
    scores = E @ q          # one matrix-vector product = cosine similarity
                            # (vectors are L2-normalized, so dot = cosine)
    top-k   = argsort(scores)[-k:]

Because both sides are unit vectors, cosine similarity reduces to a dot
product, so retrieval over thousands of images is effectively instant.
For millions of images one would swap the exact search for FAISS ANN
indexes — the interface below is deliberately shaped so that swap is a
one-function change.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from . import config


class SimilaritySearchEngine:
    """In-memory exact nearest-neighbour search over CLIP embeddings."""

    def __init__(
        self,
        embeddings_file: Path = config.EMBEDDINGS_FILE,
        metadata_file: Path = config.METADATA_FILE,
    ):
        self.embeddings_file = Path(embeddings_file)
        self.metadata_file = Path(metadata_file)
        self.embeddings: np.ndarray | None = None   # [N, 512], rows unit-norm
        self.metadata: List[Dict] = []
        self._load()

    # ------------------------------------------------------------------
    def _load(self) -> None:
        if self.embeddings_file.exists() and self.metadata_file.exists():
            data = np.load(self.embeddings_file)
            self.embeddings = data["embeddings"].astype(np.float32)
            self.metadata = json.loads(self.metadata_file.read_text())
        else:
            self.embeddings = None
            self.metadata = []

    @property
    def is_ready(self) -> bool:
        return self.embeddings is not None and len(self.metadata) > 0

    @property
    def size(self) -> int:
        return 0 if self.embeddings is None else self.embeddings.shape[0]

    # ------------------------------------------------------------------
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = config.TOP_K,
        min_similarity: float = config.MIN_SIMILARITY,
    ) -> List[Dict]:
        """Return the top_k most similar gallery items with cosine scores.

        query_embedding must be L2-normalized (ClipFashionAnalyzer
        guarantees this).
        """
        if not self.is_ready:
            return []

        scores = self.embeddings @ query_embedding          # cosine similarity
        order = np.argsort(-scores)[:top_k]

        results = []
        for idx in order:
            score = float(scores[idx])
            if score < min_similarity:
                continue
            item = dict(self.metadata[idx])                  # copy
            item["similarity"] = round(score, 4)
            item["similarity_pct"] = round(score * 100, 1)
            results.append(item)
        return results

    # ------------------------------------------------------------------
    @staticmethod
    def build_index(image_dir: Path, analyzer, out_embeddings: Path, out_metadata: Path) -> int:
        """Offline index construction: embed every image under image_dir.

        Called by scripts/build_database.py. Returns number of indexed images.
        """
        image_dir = Path(image_dir)
        paths = sorted(
            p for p in image_dir.rglob("*")
            if p.suffix.lower() in config.SUPPORTED_FORMATS
        )
        if not paths:
            raise FileNotFoundError(f"No images found under {image_dir}")

        vectors, metadata = [], []
        for i, path in enumerate(paths, 1):
            try:
                vectors.append(analyzer.embed_image(path))
                metadata.append(
                    {
                        "id": i,
                        "path": str(path.relative_to(config.PROJECT_ROOT)),
                        "name": path.stem.replace("_", " ").replace("-", " ").title(),
                    }
                )
                if i % 25 == 0:
                    print(f"  embedded {i}/{len(paths)} images")
            except Exception as exc:  # skip unreadable files, keep going
                print(f"  ! skipping {path.name}: {exc}")

        matrix = np.stack(vectors)
        out_embeddings.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_embeddings, embeddings=matrix)
        out_metadata.write_text(json.dumps(metadata, indent=2))
        print(f"Indexed {len(metadata)} images → {out_embeddings.name}")
        return len(metadata)
