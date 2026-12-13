"""Confidence calibration by number of symptoms entered.

The model is well calibrated for full-length records but overconfident when
only a few symptoms are given (Phase 7). Temperature scaling fixes this
without changing the ranking: probabilities are raised to the power 1/T and
renormalised over all classes, so T > 1 softens overconfident outputs.

One temperature is fitted per symptom-count bucket ("1", "2", "3", "4+") on
validation data, by minimising log loss.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

BUCKETS: tuple[str, ...] = ("1", "2", "3", "4+")
EPSILON: float = 1e-12


def bucket_for(n_symptoms: int) -> str:
    """Calibration bucket for a given number of symptoms."""
    if n_symptoms < 1:
        raise ValueError("At least one symptom is required")
    return str(n_symptoms) if n_symptoms <= 3 else "4+"


def apply_temperature(proba: np.ndarray, temperature: float) -> np.ndarray:
    """Rescale probabilities with a temperature; rows still sum to 1 over all classes."""
    logits = np.log(np.clip(proba, EPSILON, 1.0)) / temperature
    logits -= logits.max(axis=1, keepdims=True)
    scaled = np.exp(logits)
    return scaled / scaled.sum(axis=1, keepdims=True)


def fit_temperature(y_true: np.ndarray, proba: np.ndarray,
                    bounds: tuple[float, float] = (0.05, 20.0)) -> float:
    """Temperature that minimises log loss of the true class."""
    rows = np.arange(len(y_true))

    def loss(log_t: float) -> float:
        p = apply_temperature(proba, float(np.exp(log_t)))[rows, y_true]
        return float(-np.log(np.clip(p, EPSILON, 1.0)).mean())

    result = minimize_scalar(loss, bounds=np.log(bounds), method="bounded")
    return float(np.exp(result.x))


class SymptomCountCalibrator:
    """Applies the temperature for each row's symptom-count bucket."""

    def __init__(self, temperatures: dict[str, float]) -> None:
        missing = set(BUCKETS) - set(temperatures)
        if missing:
            raise ValueError(f"Missing temperatures for buckets: {sorted(missing)}")
        self.temperatures = {b: float(temperatures[b]) for b in BUCKETS}

    def calibrate(self, proba: np.ndarray, n_symptoms: np.ndarray) -> np.ndarray:
        """Calibrated probabilities, one row per input row."""
        out = np.empty_like(proba, dtype=np.float64)
        buckets = np.array([bucket_for(int(n)) for n in n_symptoms])
        for bucket in BUCKETS:
            rows = buckets == bucket
            if rows.any():
                out[rows] = apply_temperature(proba[rows], self.temperatures[bucket])
        return out
