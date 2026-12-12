"""Tests for preprocessing correctness and leakage prevention."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from ml.src.preprocessing import (
    compute_pattern_ids,
    find_classes_to_exclude,
    fit_constant_features,
    grouped_stratified_split,
    majority_label_per_group,
    merge_duplicate_columns,
    normalise_symptom_name,
    standardise_columns,
)

FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Sharp Abdominal Pain", "sharp_abdominal_pain"),
        ("  pain in gums ", "pain_in_gums"),
        ("post-traumatic stress (ptsd)", "post_traumatic_stress_ptsd"),
        ("regurgitation.1", "regurgitation_1"),
    ],
)
def test_normalise_symptom_name(raw: str, expected: str) -> None:
    assert normalise_symptom_name(raw) == expected


def test_merge_is_logical_or() -> None:
    df = pd.DataFrame({"a": [1, 0, 0, 1], "a.1": [0, 1, 0, 1], "b": [1, 1, 1, 1]}, dtype=np.uint8)
    merged, stats = merge_duplicate_columns(df, {"a": ["a", "a.1"]})
    assert "a.1" not in merged.columns
    assert merged["a"].tolist() == [1, 1, 0, 1]
    assert stats["a"]["rows_after_merge"] == 3


def test_merge_missing_column_raises() -> None:
    with pytest.raises(KeyError):
        merge_duplicate_columns(pd.DataFrame({"a": [1]}), {"a": ["a", "missing"]})


def test_standardise_detects_collisions() -> None:
    df = pd.DataFrame({"d": ["x"], "Fever": [1], "fever ": [0]})
    with pytest.raises(ValueError):
        standardise_columns(df, "d")


def test_pattern_ids_match_identical_rows() -> None:
    X = np.array([[1, 0, 1], [0, 1, 0], [1, 0, 1]], dtype=np.uint8)
    ids = compute_pattern_ids(X)
    assert ids[0] == ids[2] != ids[1]


def test_class_exclusion_counts_distinct_patterns() -> None:
    labels = pd.Series(["a", "a", "a", "b", "b", "b"])
    patterns = np.array([0, 1, 2, 3, 3, 3])  # 'b' has many rows but one pattern
    assert find_classes_to_exclude(labels, patterns, 3) == ["b"]


def test_majority_label_tie_break() -> None:
    majority = majority_label_per_group(np.array([5, 2, 2, 5]), np.array([0, 0, 0, 0]))
    assert majority.loc[0] == 2


@pytest.fixture()
def synthetic_groups() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    n_groups = 3000
    group_labels = rng.integers(0, 40, n_groups)
    group_sizes = rng.integers(1, 6, n_groups)
    groups = np.repeat(np.arange(n_groups), group_sizes)
    labels = np.repeat(group_labels, group_sizes)
    return labels, groups


def test_split_has_no_group_leakage(synthetic_groups) -> None:
    labels, groups = synthetic_groups
    split = grouped_stratified_split(labels, groups, FRACTIONS, seed=1)
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not set(groups[split == a]) & set(groups[split == b])


def test_split_fractions_and_coverage(synthetic_groups) -> None:
    labels, groups = synthetic_groups
    split = grouped_stratified_split(labels, groups, FRACTIONS, seed=1)
    for name, target in FRACTIONS.items():
        assert abs((split == name).mean() - target) < 0.02
        assert set(labels[split == name]) == set(labels)


def test_split_is_reproducible(synthetic_groups) -> None:
    labels, groups = synthetic_groups
    a = grouped_stratified_split(labels, groups, FRACTIONS, seed=7)
    b = grouped_stratified_split(labels, groups, FRACTIONS, seed=7)
    assert (a == b).all()


def test_split_rejects_bad_fractions(synthetic_groups) -> None:
    labels, groups = synthetic_groups
    with pytest.raises(ValueError):
        grouped_stratified_split(labels, groups, {"train": 0.5, "val": 0.2, "test": 0.2}, 0)


def test_constant_features_fitted_on_train_only() -> None:
    X_train = sparse.csr_matrix(np.array([[1, 0, 1], [1, 0, 0]], dtype=np.uint8))
    # Column 0 is always present and column 1 never present in train.
    assert fit_constant_features(X_train).tolist() == [False, False, True]


def test_coverage_repair_reaches_minority_class() -> None:
    # Class 9 never wins a majority vote, so stratification alone ignores it.
    rng = np.random.default_rng(3)
    labels_list, groups_list = [], []
    for g in range(300):
        size = int(rng.integers(2, 5))
        labels_list += [int(rng.integers(0, 5))] * size
        groups_list += [g] * size
    for g in range(6):  # class 9 appears once inside six groups dominated by others
        labels_list.append(9)
        groups_list.append(g)
    labels, groups = np.array(labels_list), np.array(groups_list)
    split = grouped_stratified_split(labels, groups, FRACTIONS, seed=0)
    for name in FRACTIONS:
        assert 9 in set(labels[split == name])
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not set(groups[split == a]) & set(groups[split == b])
