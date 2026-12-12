"""Evaluation metrics shared by baseline training, tuning and final evaluation (Phase 4-6).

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


def reliability_table(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 15) -> list[dict]:
    """Top-1 confidence vs accuracy per confidence bin (for reliability diagrams)."""
    confidence = proba.max(axis=1)
    correct = proba.argmax(axis=1) == y_true
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.clip(np.digitize(confidence, edges[1:-1]), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        in_bin = bins == b
        if in_bin.any():
            rows.append({
                "bin_low": float(edges[b]), "bin_high": float(edges[b + 1]),
                "count": int(in_bin.sum()),
                "mean_confidence": float(confidence[in_bin].mean()),
                "accuracy": float(correct[in_bin].mean()),
            })
    return rows


def pattern_ceiling(y_true: np.ndarray, groups: np.ndarray, ks: tuple[int, ...] = (1, 3, 5)
                    ) -> dict[str, float]:
    """Best achievable top-k accuracy when identical inputs (same group) carry different labels.

    Within each pattern group, an ideal model ranks labels by their frequency in
    that group; the share of rows covered by each group's k most frequent labels
    is the ceiling.
    """
    import pandas as pd

    counts = (pd.DataFrame({"g": groups, "y": y_true}).groupby(["g", "y"]).size()
              .sort_values(ascending=False))
    rank = counts.groupby(level="g").cumcount().to_numpy()
    return {f"top{k}": float(counts.to_numpy()[rank < k].sum() / len(y_true)) for k in ks}


def confused_pairs(y_true: np.ndarray, proba: np.ndarray, class_names: list[str],
                   top_n: int = 20) -> list[dict]:
    """Most frequent (true -> predicted) top-1 mistakes."""
    import pandas as pd

    y_pred = proba.argmax(axis=1)
    wrong = y_pred != y_true
    pairs = (pd.DataFrame({"true": y_true[wrong], "pred": y_pred[wrong]})
             .value_counts().head(top_n))
    support = np.bincount(y_true, minlength=proba.shape[1])
    return [{"true": class_names[t], "predicted": class_names[p], "count": int(n),
             "share_of_true_class": round(float(n / support[t]), 3)}
            for (t, p), n in pairs.items()]
