"""
evaluation/metrics.py
─────────────────────
Evaluation metrics for the domain adaptation benchmark.

Metrics computed:
  - accuracy          : top-1 classification accuracy
  - f1_macro          : macro-averaged F1 (equal weight per class)
  - f1_weighted       : support-weighted F1
  - domain_gap        : |source_acc - target_acc| (proxy for shift severity)
  - gap_closed_pct    : % of baseline domain gap recovered by adaptation
  - per_class_acc     : per-class breakdown for error analysis
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score)
from torch.utils.data import DataLoader


# ─── Core evaluation ──────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_model(
    backbone:   nn.Module,
    classifier: nn.Module,
    loader:     DataLoader,
    device:     torch.device,
    n_classes:  int = 10,
) -> Dict[str, float]:
    """
    Run inference on a DataLoader and compute all benchmark metrics.

    Returns
    -------
    dict with keys: accuracy, f1_macro, f1_weighted, per_class_acc (list)
    """
    backbone.eval()
    classifier.eval()

    all_preds:  List[int] = []
    all_labels: List[int] = []
    all_probs:  List[np.ndarray] = []

    for x, y in loader:
        x = x.to(device)
        feats  = backbone(x)
        logits = classifier(feats)
        probs  = torch.softmax(logits, dim=1).cpu().numpy()
        preds  = logits.argmax(dim=1).cpu().numpy()
        labels = y.numpy()

        all_preds.extend(preds.tolist())
        all_labels.extend(labels.tolist())
        all_probs.extend(probs)

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)

    accuracy    = float((y_true == y_pred).mean())
    f1_macro    = float(f1_score(y_true, y_pred, average="macro",   zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    # per-class accuracy
    per_class = []
    for c in range(n_classes):
        mask = y_true == c
        if mask.sum() > 0:
            per_class.append(float((y_pred[mask] == c).mean()))
        else:
            per_class.append(0.0)

    return {
        "accuracy":     accuracy,
        "f1_macro":     f1_macro,
        "f1_weighted":  f1_weighted,
        "per_class_acc": per_class,
        "y_true":       y_true.tolist(),
        "y_pred":       y_pred.tolist(),
    }


# ─── Domain gap metrics ───────────────────────────────────────────────────────

def compute_domain_gap(
    source_acc: float,
    target_acc: float,
) -> Dict[str, float]:
    """
    Returns the domain gap and its sign (positive = degradation on target).
    """
    gap = source_acc - target_acc
    return {
        "domain_gap":       gap,
        "relative_gap_pct": gap / max(source_acc, 1e-8) * 100,
    }


def compute_gap_closed(
    baseline_source_acc: float,
    baseline_target_acc: float,
    adapted_source_acc:  float,
    adapted_target_acc:  float,
) -> float:
    """
    % of baseline domain gap closed by an adaptation method.

    gap_closed = (adapted_target - baseline_target) /
                 (baseline_source - baseline_target) * 100

    Capped at 100% if adapted_target > baseline_source.
    """
    baseline_gap = baseline_source_acc - baseline_target_acc
    if abs(baseline_gap) < 1e-8:
        return 0.0
    improvement = adapted_target_acc - baseline_target_acc
    return float(min(improvement / baseline_gap * 100, 100.0))


# ─── Benchmark result table ───────────────────────────────────────────────────

def format_benchmark_table(results: Dict[str, Dict]) -> str:
    """
    Render a pretty ASCII benchmark summary table.

    Parameters
    ----------
    results : {method_name: {"source_acc": float, "target_acc": float, ...}}
    """
    header = (
        f"{'Method':<22} {'Src Acc':>8} {'Tgt Acc':>8} "
        f"{'Gap':>8} {'Gap Closed':>12} {'F1 Macro':>10}"
    )
    sep = "─" * len(header)
    rows = [sep, header, sep]

    # find baseline for gap-closed calculation
    baseline = results.get("baseline", {})
    b_src = baseline.get("source_acc", 1.0)
    b_tgt = baseline.get("target_acc", 0.0)

    for method, m in results.items():
        src  = m.get("source_acc", 0.0)
        tgt  = m.get("target_acc", 0.0)
        gap  = src - tgt
        closed = compute_gap_closed(b_src, b_tgt, src, tgt)
        f1   = m.get("f1_macro", 0.0)

        rows.append(
            f"{method:<22} {src:>7.1%} {tgt:>7.1%} "
            f"{gap:>7.1%} {closed:>11.1f}% {f1:>9.1%}"
        )

    rows.append(sep)
    return "\n".join(rows)


# ─── Classification report helper ─────────────────────────────────────────────

def full_classification_report(
    y_true: List[int],
    y_pred: List[int],
    class_names: Optional[List[str]] = None,
) -> str:
    return classification_report(
        y_true, y_pred,
        target_names=class_names,
        zero_division=0,
    )


def get_confusion_matrix(
    y_true: List[int],
    y_pred: List[int],
) -> np.ndarray:
    return confusion_matrix(y_true, y_pred)
