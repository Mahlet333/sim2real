"""
evaluation/visualizer.py
────────────────────────
All visualisation utilities for the benchmark:
  - t-SNE feature embedding (source vs target colour-coded)
  - Confusion matrix heatmap
  - Training curves (accuracy / loss / MMD / GRL-λ)
  - Domain gap bar chart (across methods)
  - Shift-level degradation curve
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch
import torch.nn as nn
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader

# ── colour palette ────────────────────────────────────────────────────────────
COLOURS = {
    "source":  "#4C9BE8",   # blue
    "target":  "#E86B4C",   # orange-red
    "baseline":"#9B59B6",
    "fine_tuning": "#2ECC71",
    "mmd":     "#F39C12",
    "dann":    "#E74C3C",
    "dann_mmd":"#1ABC9C",
}
METHOD_COLORS = list(COLOURS.values())


# ─── t-SNE ────────────────────────────────────────────────────────────────────

@torch.no_grad()
def extract_features_for_tsne(
    backbone:      nn.Module,
    source_loader: DataLoader,
    target_loader: DataLoader,
    device:        torch.device,
    max_samples:   int = 1000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (src_feats, src_labels, tgt_feats, tgt_labels) — numpy arrays.
    """
    backbone.eval()

    def collect(loader, max_n):
        feats, labels = [], []
        n = 0
        for x, y in loader:
            x = x.to(device)
            f = backbone(x).cpu().numpy()
            feats.append(f)
            labels.append(y.numpy())
            n += f.shape[0]
            if n >= max_n:
                break
        return np.concatenate(feats)[:max_n], np.concatenate(labels)[:max_n]

    sf, sl = collect(source_loader, max_samples)
    tf, tl = collect(target_loader, max_samples)
    return sf, sl, tf, tl


def plot_tsne(
    source_feats:  np.ndarray,
    target_feats:  np.ndarray,
    source_labels: np.ndarray,
    target_labels: np.ndarray,
    title:         str = "Feature Embedding (t-SNE)",
    save_path:     Optional[str] = None,
    perplexity:    int = 30,
):
    """2-panel t-SNE: left = domain colour, right = class colour."""
    all_feats  = np.concatenate([source_feats, target_feats])
    n_src = len(source_feats)

    print(f"  Computing t-SNE (n={len(all_feats)}, perp={perplexity}) …")
    emb = TSNE(n_components=2, perplexity=perplexity,
               random_state=42, n_iter=1000).fit_transform(all_feats)
    src_emb = emb[:n_src]
    tgt_emb = emb[n_src:]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    # ── panel 1: domain ──────────────────────────────────────────────────────
    axes[0].scatter(src_emb[:, 0], src_emb[:, 1], c=COLOURS["source"],
                    alpha=0.5, s=10, label="Source")
    axes[0].scatter(tgt_emb[:, 0], tgt_emb[:, 1], c=COLOURS["target"],
                    alpha=0.5, s=10, label="Target")
    axes[0].set_title("By Domain")
    axes[0].legend(markerscale=3)
    axes[0].set_xticks([]); axes[0].set_yticks([])

    # ── panel 2: class ────────────────────────────────────────────────────────
    all_labels = np.concatenate([source_labels, target_labels])
    n_classes = int(all_labels.max()) + 1
    cmap = plt.cm.get_cmap("tab10", n_classes)
    for c in range(n_classes):
        mask_s = source_labels == c
        mask_t = target_labels == c
        axes[1].scatter(src_emb[mask_s, 0], src_emb[mask_s, 1],
                        color=cmap(c), marker="o", alpha=0.5, s=10)
        axes[1].scatter(tgt_emb[mask_t, 0], tgt_emb[mask_t, 1],
                        color=cmap(c), marker="^", alpha=0.5, s=10)
    axes[1].set_title("By Class  (○=source  △=target)")
    axes[1].set_xticks([]); axes[1].set_yticks([])

    plt.tight_layout()
    _save_or_show(fig, save_path)


# ─── Confusion matrix ─────────────────────────────────────────────────────────

def plot_confusion_matrix(
    cm:           np.ndarray,
    class_names:  List[str],
    title:        str = "Confusion Matrix",
    save_path:    Optional[str] = None,
    normalise:    bool = True,
):
    import seaborn as sns

    if normalise:
        row_sums = cm.sum(axis=1, keepdims=True).clip(min=1)
        cm = cm.astype(float) / row_sums
        fmt = ".2f"
    else:
        fmt = "d"

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt=fmt, cmap="Blues",
                xticklabels=class_names, yticklabels=class_names,
                ax=ax, linewidths=0.5)
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("True", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save_or_show(fig, save_path)


# ─── Training curves ──────────────────────────────────────────────────────────

def plot_training_curves(
    history:   Dict[str, list],
    method:    str = "DANN",
    save_path: Optional[str] = None,
):
    """Flexible training curve plotter — adapts to available keys."""
    available = {k: v for k, v in history.items()
                 if isinstance(v, list) and len(v) > 0}
    if not available:
        print("  No history lists to plot.")
        return

    # group into panels
    panels = {
        "Accuracy":  [k for k in available if "acc" in k.lower()],
        "Loss":      [k for k in available if "loss" in k.lower()],
        "Domain λ":  [k for k in available if "lambda" in k.lower() or "grl" in k.lower()],
        "MMD":       [k for k in available if "mmd" in k.lower()],
    }
    panels = {t: ks for t, ks in panels.items() if ks}
    n_panels = len(panels)
    if n_panels == 0:
        return

    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 4))
    if n_panels == 1:
        axes = [axes]

    fig.suptitle(f"{method} — Training Curves", fontsize=13, fontweight="bold")

    for ax, (title, keys) in zip(axes, panels.items()):
        for i, k in enumerate(keys):
            ax.plot(available[k], label=k.replace("_", " "),
                    color=METHOD_COLORS[i % len(METHOD_COLORS)])
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    _save_or_show(fig, save_path)


# ─── Domain gap bar chart ─────────────────────────────────────────────────────

def plot_benchmark_bars(
    results:   Dict[str, Dict],
    save_path: Optional[str] = None,
):
    """
    Side-by-side bar chart of source vs target accuracy for each method,
    with domain gap annotated as a bracket.
    """
    methods  = list(results.keys())
    src_accs = [results[m].get("source_acc", 0) * 100 for m in methods]
    tgt_accs = [results[m].get("target_acc", 0) * 100 for m in methods]

    x = np.arange(len(methods))
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(8, len(methods) * 1.8), 5))
    bars_src = ax.bar(x - width / 2, src_accs, width, label="Source",
                      color=COLOURS["source"], alpha=0.85)
    bars_tgt = ax.bar(x + width / 2, tgt_accs, width, label="Target",
                      color=COLOURS["target"], alpha=0.85)

    # annotate domain gap
    for i, (s, t) in enumerate(zip(src_accs, tgt_accs)):
        gap = s - t
        ax.annotate(
            f"Δ{gap:.1f}%",
            xy=(x[i], max(s, t) + 1),
            ha="center", va="bottom", fontsize=8, color="#333",
        )

    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_", "\n") for m in methods], fontsize=9)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Benchmark: Source vs Target Accuracy by Adaptation Method",
                 fontweight="bold")
    ax.set_ylim(0, 110)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    _save_or_show(fig, save_path)


# ─── Shift-level degradation curve ───────────────────────────────────────────

def plot_shift_degradation(
    shift_results: Dict[str, Dict[float, float]],
    save_path:     Optional[str] = None,
):
    """
    Line plot: target accuracy vs domain shift intensity for each method.

    Parameters
    ----------
    shift_results : {method: {shift_level: target_acc}}
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    for i, (method, curve) in enumerate(shift_results.items()):
        shifts = sorted(curve.keys())
        accs   = [curve[s] * 100 for s in shifts]
        color  = list(COLOURS.values())[i % len(COLOURS)]
        ax.plot(shifts, accs, marker="o", label=method.replace("_", " "),
                color=color, linewidth=2)

    ax.set_xlabel("Domain Shift Level", fontsize=11)
    ax.set_ylabel("Target Accuracy (%)", fontsize=11)
    ax.set_title("Target Accuracy vs Domain Shift Intensity",
                 fontweight="bold", fontsize=13)
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_xlim(-0.02, 1.02)
    plt.tight_layout()
    _save_or_show(fig, save_path)


# ─── Gap-closed summary plot ──────────────────────────────────────────────────

def plot_gap_closed(
    results:   Dict[str, Dict],
    save_path: Optional[str] = None,
):
    """Horizontal bar chart of % domain gap closed per method."""
    from evaluation.metrics import compute_gap_closed

    baseline = results.get("baseline", {})
    b_src = baseline.get("source_acc", 1.0)
    b_tgt = baseline.get("target_acc", 0.0)

    methods, closed_pcts = [], []
    for method, m in results.items():
        if method == "baseline":
            continue
        pct = compute_gap_closed(b_src, b_tgt,
                                  m.get("source_acc", b_src),
                                  m.get("target_acc", b_tgt))
        methods.append(method.replace("_", " "))
        closed_pcts.append(pct)

    if not methods:
        return

    y   = np.arange(len(methods))
    fig, ax = plt.subplots(figsize=(8, max(3, len(methods) * 0.8)))
    colors = [list(COLOURS.values())[i + 1 % len(COLOURS)]
              for i in range(len(methods))]
    bars = ax.barh(y, closed_pcts, color=colors, alpha=0.85)

    for bar, pct in zip(bars, closed_pcts):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{pct:.1f}%", va="center", fontsize=9)

    ax.set_yticks(y)
    ax.set_yticklabels(methods)
    ax.set_xlabel("Domain Gap Closed (%)")
    ax.set_title("Adaptation Effectiveness — % of Baseline Gap Closed",
                 fontweight="bold")
    ax.set_xlim(0, 115)
    ax.axvline(100, ls="--", color="gray", lw=1, label="Full closure")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    _save_or_show(fig, save_path)


# ─── internal helper ──────────────────────────────────────────────────────────

def _save_or_show(fig: plt.Figure, save_path: Optional[str]):
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved → {save_path}")
    else:
        plt.show()
    plt.close(fig)
