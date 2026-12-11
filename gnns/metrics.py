"""Binary classification metrics for PD (positive, label 1) / HC (0) results.

Computes the full metric set required by the README for logging. ROC AUC is
computed from class probabilities (softmax over the two logits) — the prior
notebook computed it from hard argmax predictions, which degenerates for a
2-class problem.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(logits: torch.Tensor, labels: np.ndarray) -> dict:
    """Compute all logged metrics from ``(N, 2)`` logits and binary labels.

    Class 1 (PD) is the positive class. Sensitivity equals recall (TPR) and
    specificity is the recall for the negative class (TNR). AUC is ``nan``
    when the label set contains a single class only.
    """
    logits = logits.detach().cpu()
    probs = torch.softmax(logits, dim=1)[:, 1].numpy()
    preds = logits.argmax(dim=1).numpy()
    y = np.asarray(labels, dtype=int)

    tn, fp, fn, tp = confusion_matrix(y, preds, labels=[0, 1]).ravel()
    recall = recall_score(y, preds, zero_division=0)

    return {
        "roc_auc": _safe_auc(y, probs),
        "accuracy": float(accuracy_score(y, preds)),
        "recall": float(recall),
        "precision": float(precision_score(y, preds, zero_division=0)),
        "f1": float(f1_score(y, preds, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, preds)),
        "sensitivity": float(recall),
        "specificity": float(recall_score(y, preds, pos_label=0, zero_division=0)),
        "true_negatives": int(tn),
        "false_positives": int(fp),
    }


def _safe_auc(y: np.ndarray, probs: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, probs))
