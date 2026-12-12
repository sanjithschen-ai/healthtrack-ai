"""Tests for evaluation metrics."""

from __future__ import annotations

import numpy as np
import pytest

from ml.src.evaluate import (
    compute_metrics,
    expected_calibration_error,
    multiclass_log_loss,
    top_k_accuracy,
)


@pytest.fixture()
def example() -> tuple[np.ndarray, np.ndarray]:
    proba = np.array([
        [0.7, 0.2, 0.1, 0.0],   # true 0 -> top-1 correct
        [0.5, 0.3, 0.2, 0.0],   # true 2 -> only in top-3
        [0.1, 0.1, 0.1, 0.7],   # true 1 -> tied ranks, in top-3
        [0.0, 0.0, 0.1, 0.9],   # true 0 -> outside top-3
    ])
    return np.array([0, 2, 1, 0]), proba


def test_top_k_accuracy(example) -> None:
    y, proba = example
    assert top_k_accuracy(y, proba, 1) == 0.25
    assert top_k_accuracy(y, proba, 4) == 1.0
    assert top_k_accuracy(y, proba, 10) == 1.0  # k larger than n_classes


def test_log_loss_matches_definition(example) -> None:
    y, proba = example
    expected = -np.mean(np.log([0.7, 0.2, 0.1, 1e-15]))
    assert multiclass_log_loss(y, proba) == pytest.approx(expected)


def test_perfect_calibration_has_zero_ece() -> None:
    proba = np.eye(3)
    assert expected_calibration_error(np.arange(3), proba) == 0.0


def test_overconfidence_increases_ece() -> None:
    proba = np.tile([0.99, 0.01], (10, 1))
    y = np.array([0] * 5 + [1] * 5)  # 99% confident, 50% correct
    assert expected_calibration_error(y, proba) == pytest.approx(0.49)


def test_compute_metrics_keys_and_ranges(example) -> None:
    y, proba = example
    metrics = compute_metrics(y, proba)
    assert {"top1_accuracy", "top3_accuracy", "macro_f1", "log_loss", "ece"} <= metrics.keys()
    assert 0 <= metrics["macro_f1"] <= 1
