"""
Prepare a local sample of the Fashion Product Images Dataset.
=============================================================
The full dataset (~44k products, Kaggle: paramaggarwal/fashion-product-
images-small) is too large for a demo, so this script copies a stratified
sample (default 200 images across the main apparel categories) into
data/database/ and writes a labels.csv used by the retrieval evaluation.

Usage:
    1. Download & unzip the Kaggle dataset (needs a free Kaggle account):
         kaggle datasets download -d paramaggarwal/fashion-product-images-small
         unzip fashion-product-images-small.zip -d fashion_raw
    2. Run:
         python scripts/download_sample_data.py --source fashion_raw --n 200

Alternatively, drop ANY .jpg/.png clothing images directly into
data/database/ and skip this script entirely — the system only needs
images, not labels (labels enable the Top-K accuracy metric).
"""

import argparse
import csv
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config  # noqa: E402

# Map dataset 'articleType' values → our taxonomy categories.
CATEGORY_MAP = {
    "Tshirts": "t-shirt", "Shirts": "shirt", "Casual Shoes": None,
    "Jeans": "jeans", "Dresses": "dress", "Tops": "blouse",
    "Sweatshirts": "sweatshirt", "Sweaters": "sweater", "Jackets": "jacket",
    "Shorts": "shorts", "Skirts": "skirt", "Trousers": "trousers",
    "Kurtas": "kurta", "Sarees": "saree", "Blazers": "blazer",
    "Leggings": "leggings",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="unzipped Kaggle dataset dir")
    ap.add_argument("--n", type=int, default=200, help="total images to sample")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    src_root = Path(args.source)
    styles_csv = src_root / "styles.csv"
    images_dir = src_root / "images"

    # Bucket product ids by mapped category.
    buckets = defaultdict(list)
    with open(styles_csv, newline="", encoding="utf-8", errors="ignore") as f:
        for row in csv.DictReader(f):
            cat = CATEGORY_MAP.get(row.get("articleType", ""))
            if cat:
                buckets[cat].append(row["id"])

    per_cat = max(1, args.n // max(1, len(buckets)))
    config.DATABASE_DIR.mkdir(parents=True, exist_ok=True)

    rows, copied = [], 0
    for cat, ids in sorted(buckets.items()):
        for pid in random.sample(ids, min(per_cat, len(ids))):
            src_img = images_dir / f"{pid}.jpg"
            if not src_img.exists():
                continue
            dst = config.DATABASE_DIR / f"{cat}_{pid}.jpg"
            shutil.copy2(src_img, dst)
            rows.append({"file": dst.name, "category": cat})
            copied += 1

    with open(config.DATA_DIR / "labels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "category"])
        w.writeheader()
        w.writerows(rows)

    print(f"Copied {copied} images into {config.DATABASE_DIR}")
    print("Next step:  python scripts/build_database.py")


if __name__ == "__main__":
    main()
