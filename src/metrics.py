"""
metrics.py
Evaluation metrics focused on the illicit (positive) class, since accuracy
alone is misleading on this heavily imbalanced dataset. All functions take
raw logits + integer labels and a boolean mask restricting evaluation to
known-label nodes (train/val/test).

Two additions over a plain 0.5-threshold evaluation:

- PR-AUC (average precision): threshold-free and, unlike ROC-AUC, sensitive
  to performance on the rare positive class. It's the headline metric for
  imbalanced fraud detection.
- Threshold tuning: a model trained with a class-weighted loss is rarely
  best calibrated at 0.5. `find_best_threshold` picks the cut-off that
  maximises F1 on the *validation* set, which is then applied unchanged to
  the test set (never tuned on test, so there's no leakage).
"""

from typing import Dict, Tuple

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)

METRIC_KEYS = ("precision", "recall", "f1", "accuracy", "roc_auc", "pr_auc")


def _probs_and_labels(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor):
    probs = torch.sigmoid(logits[mask]).detach().cpu().numpy()
    labels = y[mask].detach().cpu().numpy()
    return probs, labels


@torch.no_grad()
def evaluate(
    logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, threshold: float = 0.5
) -> Dict[str, float]:
    """
    Returns precision, recall, f1 (for the illicit=1 class), accuracy,
    ROC-AUC and PR-AUC at the given decision threshold. Falls back gracefully
    if a class is missing from the mask (e.g. a tiny/skewed non-IID split).
    """
    probs, labels = _probs_and_labels(logits, y, mask)
    preds = (probs >= threshold).astype(int)

    if len(set(labels.tolist())) < 2:
        # Can't compute AUC / meaningful precision-recall with one class present
        acc = float((preds == labels).mean()) if len(labels) > 0 else 0.0
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "accuracy": acc,
            "roc_auc": 0.0,
            "pr_auc": 0.0,
            "threshold": float(threshold),
            "num_samples": int(len(labels)),
        }

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", pos_label=1, zero_division=0
    )
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float((preds == labels).mean()),
        "roc_auc": float(roc_auc_score(labels, probs)),
        "pr_auc": float(average_precision_score(labels, probs)),
        "threshold": float(threshold),
        "num_samples": int(len(labels)),
    }


@torch.no_grad()
def find_best_threshold(
    logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor
) -> Tuple[float, float]:
    """
    Return (threshold, f1) maximising F1 for the illicit class on `mask`.
    Intended to be called on the validation mask only.
    """
    probs, labels = _probs_and_labels(logits, y, mask)
    if len(set(labels.tolist())) < 2:
        return 0.5, 0.0

    precision, recall, thresholds = precision_recall_curve(labels, probs)
    # precision/recall have one more entry than thresholds; drop the last point
    precision, recall = precision[:-1], recall[:-1]
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0)
    best = int(np.argmax(f1))
    return float(thresholds[best]), float(f1[best])


@torch.no_grad()
def confusion(
    logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, threshold: float = 0.5
):
    """Return a 2x2 confusion matrix [[TN, FP], [FN, TP]] for reporting."""
    probs, labels = _probs_and_labels(logits, y, mask)
    preds = (probs >= threshold).astype(int)
    return confusion_matrix(labels, preds, labels=[0, 1])


def format_metrics_row(name: str, m: Dict[str, float]) -> str:
    """One markdown table row: | Name | Precision | Recall | F1 | Acc | ROC-AUC | PR-AUC |"""
    return (
        f"| {name} | {m['precision']:.3f} | {m['recall']:.3f} | "
        f"{m['f1']:.3f} | {m['accuracy']:.3f} | {m['roc_auc']:.3f} | {m.get('pr_auc', 0.0):.3f} |"
    )


METRICS_TABLE_HEADER = (
    "| Setting | Precision | Recall | F1 | Accuracy | ROC-AUC | PR-AUC |\n"
    "|---|---|---|---|---|---|---|"
)
