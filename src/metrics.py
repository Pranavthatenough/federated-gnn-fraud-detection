"""
metrics.py
Evaluation metrics focused on the illicit (positive) class, since accuracy
alone is misleading on this heavily imbalanced dataset. All functions take
raw logits + integer labels and a boolean mask restricting evaluation to
known-label nodes (train/val/test).
"""

from typing import Dict

import torch
from sklearn.metrics import (
    precision_recall_fscore_support,
    roc_auc_score,
    confusion_matrix,
)


@torch.no_grad()
def evaluate(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> Dict[str, float]:
    """
    Returns a dict with precision, recall, f1 (for the illicit=1 class),
    accuracy, and ROC-AUC. Falls back gracefully if a class is missing from
    the mask (e.g. a tiny/skewed non-IID client split).
    """
    probs = torch.sigmoid(logits[mask]).cpu().numpy()
    preds = (probs >= 0.5).astype(int)
    labels = y[mask].cpu().numpy()

    if len(set(labels.tolist())) < 2:
        # Can't compute AUC / meaningful precision-recall with one class present
        acc = float((preds == labels).mean()) if len(labels) > 0 else 0.0
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "accuracy": acc,
            "roc_auc": 0.0,
            "num_samples": int(len(labels)),
        }

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", pos_label=1, zero_division=0
    )
    acc = float((preds == labels).mean())
    auc = roc_auc_score(labels, probs)

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": acc,
        "roc_auc": float(auc),
        "num_samples": int(len(labels)),
    }


@torch.no_grad()
def confusion(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor):
    """Return a 2x2 confusion matrix [[TN, FP], [FN, TP]] for reporting."""
    probs = torch.sigmoid(logits[mask]).cpu().numpy()
    preds = (probs >= 0.5).astype(int)
    labels = y[mask].cpu().numpy()
    return confusion_matrix(labels, preds, labels=[0, 1])


def format_metrics_row(name: str, m: Dict[str, float]) -> str:
    """One markdown table row: | Name | Precision | Recall | F1 | Acc | AUC |"""
    return (
        f"| {name} | {m['precision']:.3f} | {m['recall']:.3f} | "
        f"{m['f1']:.3f} | {m['accuracy']:.3f} | {m['roc_auc']:.3f} |"
    )
