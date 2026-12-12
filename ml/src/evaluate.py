"""Evaluation metrics shared by baseline training, tuning and final evaluation.

All functions take integer labels ``y_true`` (shape ``n``) and a probability
matrix ``proba`` (shape ``n x n_classes``) whose columns follow the label
encoding in ``disease_labels.json``.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, precision_recall_fscore_support

EPSILON: float = 1e-15


def top_k_accuracy(y_true: np.ndarray, proba: np.ndarray, k: int) -> float:
    """Share of rows whose true label is among the ``k`` highest probabilities."""
    k = min(k, proba.shape[1])
    top_k = np.argpartition(-proba, kth=k - 1, axis=1)[:, :k]
    return float((top_k == y_true[:, None]).any(axis=1).mean())


def multiclass_log_loss(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Mean negative log probability assigned to the true class."""
    p_true = np.clip(proba[np.arange(len(y_true)), y_true], EPSILON, 1.0)
    return float(-np.log(p_true).mean())


def expected_calibration_error(
    y_true: np.ndarray, proba: np.ndarray, n_bins: int = 15
) -> float:
    """Gap between top-1 confidence and accuracy, averaged over confidence bins."""
    confidence = proba.max(axis=1)
    correct = proba.argmax(axis=1) == y_true
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.clip(np.digitize(confidence, edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        in_bin = bins == b
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(ece)


def compute_metrics(y_true: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    """Headline metrics for one model on one split."""
    n_classes = proba.shape[1]
    y_pred = proba.argmax(axis=1)
    labels = np.arange(n_classes)
    precision, recall, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    return {
        "top1_accuracy": top_k_accuracy(y_true, proba, 1),
        "top3_accuracy": top_k_accuracy(y_true, proba, 3),
        "top5_accuracy": top_k_accuracy(y_true, proba, 5),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
        ),
        "log_loss": multiclass_log_loss(y_true, proba),
        "ece": expected_calibration_error(y_true, proba),
    }


def per_class_f1(y_true: np.ndarray, proba: np.ndarray) -> np.ndarray:
    """F1 score for every class (0 where a class has no support and no predictions)."""
    labels = np.arange(proba.shape[1])
    return f1_score(
        y_true, proba.argmax(axis=1), labels=labels, average=None, zero_division=0
    )
