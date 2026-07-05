"""
FashionVision AI — Evaluation & Visualisation
=============================================
Computes the three metrics required by the project brief and renders the
graphs used in the report / Streamlit "Insights" tab.

Metrics
-------
1. Similarity scores      — distribution of cosine similarities between a
                            query and the gallery (are matches confident?).
2. Classification         — CLIP zero-shot softmax confidence per attribute
   confidence               head (category / style / color ...).
3. Retrieval accuracy     — Top-K accuracy: for each labeled gallery image
   (Top-K)                  used as a query (leave-one-out), does at least
                            one of the top-K neighbours share its category
                            label? Reported for K = 1, 3, 5.

All plotting returns matplotlib Figure objects so the same code serves both
`st.pyplot(fig)` in the app and `fig.savefig()` for the report.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")  # headless-safe backend
import matplotlib.pyplot as plt
import numpy as np

ACCENT = "#7C3AED"   # violet
ACCENT2 = "#F59E0B"  # amber
GRID = dict(axis="y", alpha=0.25, linestyle="--")


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------
def topk_retrieval_accuracy(
    embeddings: np.ndarray,
    labels: Sequence[str],
    ks: Sequence[int] = (1, 3, 5),
) -> Dict[int, float]:
    """Leave-one-out Top-K retrieval accuracy over a labeled gallery.

    For each image, retrieve its K nearest neighbours (excluding itself) and
    count a hit if any neighbour shares the query's label. This is the
    standard evaluation protocol for content-based image retrieval.
    """
    labels = np.asarray(labels)
    sims = embeddings @ embeddings.T            # [N, N] cosine matrix
    np.fill_diagonal(sims, -np.inf)             # exclude self-match
    max_k = max(ks)
    # indices of the max_k nearest neighbours per row
    nn = np.argsort(-sims, axis=1)[:, :max_k]

    results = {}
    for k in ks:
        hits = (labels[nn[:, :k]] == labels[:, None]).any(axis=1)
        results[k] = float(hits.mean())
    return results


def similarity_statistics(scores: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(scores, dtype=np.float32)
    return {
        "mean": float(arr.mean()),
        "max": float(arr.max()),
        "min": float(arr.min()),
        "std": float(arr.std()),
    }


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plot_confidence_bars(predictions: List[Dict], title: str) -> plt.Figure:
    """Horizontal bars of top-k class confidences for one attribute head."""
    labels = [p["label"].title() for p in predictions][::-1]
    confs = [p["confidence"] * 100 for p in predictions][::-1]

    fig, ax = plt.subplots(figsize=(6, 2.4))
    bars = ax.barh(labels, confs, color=ACCENT, alpha=0.85)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Confidence (%)")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(**GRID)
    for bar, c in zip(bars, confs):
        ax.text(min(c + 1.5, 96), bar.get_y() + bar.get_height() / 2,
                f"{c:.1f}%", va="center", fontsize=9)
    fig.tight_layout()
    return fig


def plot_similarity_scores(results: List[Dict]) -> plt.Figure:
    """Bar chart of cosine similarity for the retrieved Top-K items."""
    names = [f"#{i+1}" for i in range(len(results))]
    scores = [r["similarity"] for r in results]

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.bar(names, scores, color=ACCENT2, alpha=0.9)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Cosine similarity")
    ax.set_title("Top-K retrieval — similarity scores", fontsize=11, fontweight="bold")
    ax.axhline(np.mean(scores), color=ACCENT, ls="--", lw=1,
               label=f"mean = {np.mean(scores):.3f}")
    ax.legend(fontsize=9)
    ax.grid(**GRID)
    for i, s in enumerate(scores):
        ax.text(i, s + 0.02, f"{s:.3f}", ha="center", fontsize=9)
    fig.tight_layout()
    return fig


def plot_topk_accuracy(acc: Dict[int, float]) -> plt.Figure:
    """Line plot of Top-K retrieval accuracy versus K."""
    ks = sorted(acc)
    vals = [acc[k] * 100 for k in ks]

    fig, ax = plt.subplots(figsize=(5.5, 3))
    ax.plot(ks, vals, marker="o", color=ACCENT, lw=2)
    ax.set_xticks(ks)
    ax.set_xlabel("K (retrieved items)")
    ax.set_ylabel("Top-K accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Retrieval accuracy vs K", fontsize=11, fontweight="bold")
    ax.grid(alpha=0.25, linestyle="--")
    for k, v in zip(ks, vals):
        ax.annotate(f"{v:.1f}%", (k, v), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=9)
    fig.tight_layout()
    return fig


def plot_embedding_distribution(scores: np.ndarray) -> plt.Figure:
    """Histogram of query→gallery cosine similarities."""
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist(scores, bins=30, color=ACCENT, alpha=0.8, edgecolor="white")
    ax.set_xlabel("Cosine similarity to query")
    ax.set_ylabel("Number of gallery images")
    ax.set_title("Similarity distribution across gallery", fontsize=11, fontweight="bold")
    ax.axvline(scores.max(), color=ACCENT2, ls="--", lw=1.5,
               label=f"best match = {scores.max():.3f}")
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig
