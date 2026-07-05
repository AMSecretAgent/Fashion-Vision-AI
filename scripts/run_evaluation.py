"""
Run the full evaluation suite and export graphs for the report.
===============================================================
Requires labels.csv (created by download_sample_data.py) and the embedding
index (created by build_database.py).

Outputs into assets/:
    topk_accuracy.png            — retrieval accuracy vs K
    similarity_distribution.png  — query→gallery similarity histogram
    evaluation_summary.txt       — numeric results

Usage:
    python scripts/run_evaluation.py [--query data/samples/some_image.jpg]
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config, evaluation                    # noqa: E402
from src.clip_analyzer import get_analyzer             # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", default=None, help="optional query image for the histogram")
    args = ap.parse_args()

    data = np.load(config.EMBEDDINGS_FILE)
    embeddings = data["embeddings"]
    metadata = json.loads(config.METADATA_FILE.read_text())
    config.ASSETS_DIR.mkdir(exist_ok=True)

    lines = [f"Gallery size: {len(metadata)} images", ""]

    # ---- Top-K retrieval accuracy (needs labels) -----------------------
    labels_csv = config.DATA_DIR / "labels.csv"
    if labels_csv.exists():
        label_by_file = {}
        with open(labels_csv, newline="") as f:
            for row in csv.DictReader(f):
                label_by_file[row["file"]] = row["category"]
        labels = [label_by_file.get(Path(m["path"]).name, "unknown") for m in metadata]

        acc = evaluation.topk_retrieval_accuracy(embeddings, labels, ks=(1, 3, 5))
        lines.append("Top-K retrieval accuracy (leave-one-out, category match):")
        for k, v in acc.items():
            lines.append(f"  Top-{k}: {v * 100:.2f}%")
        fig = evaluation.plot_topk_accuracy(acc)
        fig.savefig(config.ASSETS_DIR / "topk_accuracy.png", dpi=150)
        print("Saved assets/topk_accuracy.png")
    else:
        lines.append("labels.csv not found — skipping Top-K accuracy.")

    # ---- Similarity distribution for a query ---------------------------
    query_path = args.query
    if query_path is None:
        samples = sorted(config.SAMPLES_DIR.glob("*"))
        query_path = str(samples[0]) if samples else None
    if query_path:
        analyzer = get_analyzer()
        q = analyzer.embed_image(query_path)
        scores = embeddings @ q
        stats = evaluation.similarity_statistics(scores)
        lines += ["", f"Query: {query_path}",
                  f"  best match cosine : {stats['max']:.4f}",
                  f"  mean gallery sim  : {stats['mean']:.4f} ± {stats['std']:.4f}"]
        fig = evaluation.plot_embedding_distribution(scores)
        fig.savefig(config.ASSETS_DIR / "similarity_distribution.png", dpi=150)
        print("Saved assets/similarity_distribution.png")

    summary = "\n".join(lines)
    (config.ASSETS_DIR / "evaluation_summary.txt").write_text(summary)
    print("\n" + summary)


if __name__ == "__main__":
    main()
