"""Tests for temperature calibration by symptom count."""

from __future__ import annotations

import numpy as np
import pytest

from ml.src.calibration import (
    SymptomCountCalibrator,
    apply_temperature,
    bucket_for,
    fit_temperature,
)


def test_buckets() -> None:
    assert [bucket_for(n) for n in (1, 2, 3, 4, 12)] == ["1", "2", "3", "4+", "4+"]
    with pytest.raises(ValueError):
        bucket_for(0)


def test_temperature_one_is_identity_and_keeps_ranking() -> None:
    proba = np.array([[0.7, 0.2, 0.1]])
    assert np.allclose(apply_temperature(proba, 1.0), proba)
    soft = apply_temperature(proba, 3.0)
    assert np.isclose(soft.sum(), 1.0)
    assert soft[0, 0] < 0.7 and (np.argsort(-soft) == np.argsort(-proba)).all()


def test_fit_temperature_softens_overconfident_model() -> None:
    rng = np.random.default_rng(0)
    n, k = 2000, 5
    y = rng.integers(0, k, n)
    pred = np.where(rng.random(n) < 0.5, y, rng.integers(0, k, n))  # ~60% accurate
    proba = np.full((n, k), 0.01)
    proba[np.arange(n), pred] = 0.96                                   # but 96% confident
    assert fit_temperature(y, proba) > 1.5


def test_calibrator_applies_per_row_bucket() -> None:
    calibrator = SymptomCountCalibrator({"1": 4.0, "2": 1.0, "3": 1.0, "4+": 1.0})
    proba = np.array([[0.9, 0.1], [0.9, 0.1]])
    out = calibrator.calibrate(proba, np.array([1, 2]))
    assert out[0, 0] < 0.9 and np.isclose(out[1, 0], 0.9)


def test_calibrator_requires_all_buckets() -> None:
    with pytest.raises(ValueError):
        SymptomCountCalibrator({"1": 1.0})
