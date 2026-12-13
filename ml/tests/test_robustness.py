"""Tests for robustness perturbations, masking augmentation and abstention."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from ml.src.robustness import (
    add_irrelevant,
    choose_threshold,
    coverage_curve,
    drop_symptoms,
    keep_k_symptoms,
    masked_augmentation,
    short_input_set,
)


@pytest.fixture()
def X() -> sparse.csr_matrix:
    dense = np.array([[1, 1, 1, 0, 0, 0],
                      [1, 0, 0, 0, 0, 0],
                      [0, 1, 1, 1, 1, 0]], dtype=np.float32)
    return sparse.csr_matrix(dense)


def _subset_of(new: sparse.csr_matrix, old: sparse.csr_matrix) -> bool:
    return bool(((new.toarray() == 1) <= (old.toarray() == 1)).all())


def test_keep_k_keeps_subset_and_flags_eligible(X) -> None:
    X_k, eligible = keep_k_symptoms(X, 2, np.random.default_rng(0))
    assert eligible.tolist() == [True, False, True]
    assert np.asarray(X_k.sum(axis=1)).ravel().tolist() == [2, 1, 2]
    assert _subset_of(X_k, X)


def test_drop_symptoms_never_empties_a_row(X) -> None:
    X_d = drop_symptoms(X, 0.99, np.random.default_rng(0))
    assert (np.asarray(X_d.sum(axis=1)).ravel() >= 1).all()
    assert _subset_of(X_d, X)


def test_add_irrelevant_adds_new_symptoms_only(X) -> None:
    X_a = add_irrelevant(X, 1, np.random.default_rng(0))
    assert (np.asarray(X_a.sum(axis=1)).ravel() == np.asarray(X.sum(axis=1)).ravel() + 1).all()
    assert _subset_of(X, X_a)


def test_short_input_has_one_to_three_symptoms(X) -> None:
    counts = np.asarray(short_input_set(X, np.random.default_rng(0)).sum(axis=1)).ravel()
    assert ((counts >= 1) & (counts <= 3)).all()


def test_masked_augmentation_only_adds_training_derived_rows(X) -> None:
    y = np.array([0, 1, 2])
    X_aug, y_aug = masked_augmentation(X, y, copies=1, max_keep=3, rng=np.random.default_rng(0))
    # Row 1 has one symptom, so only rows 0 and 2 get a shortened copy.
    assert X_aug.shape[0] == 5 and y_aug.tolist() == [0, 1, 2, 0, 2]
    assert _subset_of(X_aug[3:4], X[0:1]) and _subset_of(X_aug[4:5], X[2:3])
    assert (np.asarray(X_aug[3:].sum(axis=1)).ravel() < np.asarray(X[[0, 2]].sum(axis=1)).ravel()).all()


def test_coverage_curve_and_threshold_choice() -> None:
    proba = np.array([[0.9, 0.05, 0.03, 0.02],    # top-3 sum 0.98, true label in top 3
                      [0.3, 0.2, 0.1, 0.4]])      # top-3 sum 0.90, true label 2 is 4th
    y = np.array([0, 2])
    curve = coverage_curve(y, proba, np.array([0.0, 0.95, 0.99]))
    assert curve["coverage"].tolist() == [1.0, 0.5, 0.0]
    assert curve["top3_accuracy_answered"].tolist()[:2] == [0.5, 1.0]
    # Lowest threshold that answers only cases whose true disease is in the top 3:
    assert choose_threshold(curve.dropna(), 1.0) == 0.95
    with pytest.raises(ValueError):
        choose_threshold(pd.DataFrame({"threshold": [0.5], "top3_accuracy_answered": [0.2]}), 0.9)


def test_confidence_levels_and_low_threshold() -> None:
    from ml.src.robustness import choose_low_threshold, confidence_level

    levels = confidence_level(np.array([0.95, 0.7, 0.2]), confident=0.9, low=0.5)
    assert levels.tolist() == ["confident", "low_confidence", "insufficient"]

    # Top-3 scores 0.98, 0.70 and 0.40; the true label is in the top 3 only for
    # the first two rows. Ten classes so a top-3 sum can be low.
    proba = np.array([
        [0.98] + [0.002] * 9,
        [0.50, 0.15, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.03, 0.02],
        [0.20, 0.02, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.08],
    ])
    y = np.array([0, 1, 1])
    low = choose_low_threshold(y, proba, confident_threshold=0.9, target=1.0,
                               thresholds=np.round(np.arange(0, 1.0001, 0.05), 2))
    assert 0.40 < low <= 0.70  # includes the 0.70 row, excludes the wrong 0.40 row
