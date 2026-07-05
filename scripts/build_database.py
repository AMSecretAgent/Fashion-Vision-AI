"""
Build the CLIP embedding index for visual similarity search.
============================================================
Embeds every image in data/database/ with the pretrained CLIP image encoder
and stores:
    data/embeddings.npz   — [N, 512] float32 matrix (L2-normalized rows)
    data/metadata.json    — id / relative path / display name per image

Run once after populating data/database/ (see download_sample_data.py):
    python scripts/build_database.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config                       # noqa: E402
from src.clip_analyzer import get_analyzer   # noqa: E402
from src.similarity_search import SimilaritySearchEngine  # noqa: E402


def main() -> None:
    print("Loading pretrained CLIP (first run downloads ~600 MB)...")
    analyzer = get_analyzer()
    print(f"Embedding images from {config.DATABASE_DIR} ...")
    n = SimilaritySearchEngine.build_index(
        image_dir=config.DATABASE_DIR,
        analyzer=analyzer,
        out_embeddings=config.EMBEDDINGS_FILE,
        out_metadata=config.METADATA_FILE,
    )
    print(f"Done — {n} images indexed. Launch the app with:  streamlit run app.py")


if __name__ == "__main__":
    main()
