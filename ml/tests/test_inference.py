"""Tests for the inference module, using a small model built in a temp folder.

A real exported model is only needed by the last test, which is skipped when
``ml/artifacts/model.joblib`` does not exist.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from ml.src import config
from ml.src.inference import (
    EMPTY_INPUT_MESSAGE,
    NO_KNOWN_SYMPTOMS_MESSAGE,
    PREDICTION_FAILURE_MESSAGE,
    InvalidInputError,
    PredictionError,
    SymptomPredictor,
)

FEATURES = ["cough", "fever", "sharp_abdominal_pain", "skin_rash"]
DISPLAY = {"cough": "cough", "fever": "fever",
           "sharp_abdominal_pain": "sharp abdominal pain", "skin_rash": "skin rash"}
CLASSES = ["appendicitis", "common cold", "eczema", "influenza"]


def write_artifacts(directory: Path, confident: float = 0.0, low: float = 0.0,
                    temperatures: dict[str, float] | None = None) -> None:
    """Train a tiny model with clear symptom-disease links and save it like export_model."""
    X = np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 1], [1, 1, 0, 0]] * 25, dtype=np.float32)
    y = np.array([0, 1, 2, 3] * 25)
    joblib.dump(LogisticRegression(max_iter=500).fit(X, y), directory / "model.joblib")
    files = {
        "feature_schema.json": {"n_features": 4, "features": FEATURES, "display_names": DISPLAY},
        "disease_labels.json": {"n_classes": 4, "classes": CLASSES},
        "model_config.json": {
            "top_k": 3,
            "confidence": {
                "calibration": {"temperatures": temperatures
                                or {"1": 1.0, "2": 1.0, "3": 1.0, "4+": 1.0}},
                "confident_threshold": confident,
                "low_confidence_threshold": low,
            },
            "input_limits": {"max_symptoms": 5, "max_symptom_length": 30},
        },
    }
    for name, payload in files.items():
        (directory / name).write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture()
def predictor(tmp_path: Path) -> SymptomPredictor:
    write_artifacts(tmp_path)
    return SymptomPredictor.load(tmp_path)


# --- loading and valid predictions ----------------------------------------
def test_model_loads_with_metadata(predictor: SymptomPredictor) -> None:
    assert predictor.features == FEATURES
    assert predictor.class_names == CLASSES
    assert predictor.top_k == 3


def test_load_rejects_mismatched_schema(tmp_path: Path) -> None:
    write_artifacts(tmp_path)
    schema = {"n_features": 3, "features": FEATURES[:3], "display_names": DISPLAY}
    (tmp_path / "feature_schema.json").write_text(json.dumps(schema), encoding="utf-8")
    with pytest.raises(ValueError):
        SymptomPredictor.load(tmp_path)


def test_valid_prediction_returns_top_three(predictor: SymptomPredictor) -> None:
    result = predictor.predict(["fever", "cough"])
    assert result.status == "ok"
    assert len(result.predictions) == 3
    assert result.predictions[0].condition == "influenza"
    assert result.recognised_symptoms == ["fever", "cough"]


def test_display_names_and_case_are_accepted(predictor: SymptomPredictor) -> None:
    result = predictor.predict(["Sharp Abdominal Pain"])
    assert result.predictions[0].condition == "appendicitis"
    assert result.recognised_symptoms == ["sharp abdominal pain"]


# --- probabilities ---------------------------------------------------------
def test_confidences_are_valid_and_not_renormalised(predictor: SymptomPredictor) -> None:
    result = predictor.predict(["skin rash"])
    confidences = [p.confidence for p in result.predictions]
    assert all(0.0 <= c <= 100.0 for c in confidences)
    full = predictor.model.predict_proba(predictor.vectorise(["skin_rash"]))[0]
    expected = sorted(np.round(full * 100, 1), reverse=True)[:3]
    assert confidences == pytest.approx(expected)  # original probabilities, not rescaled
    assert sum(confidences) <= 100.0 + 1e-6


def test_predictions_sorted_by_confidence(predictor: SymptomPredictor) -> None:
    confidences = [p.confidence for p in predictor.predict(["fever"]).predictions]
    assert confidences == sorted(confidences, reverse=True)


def test_inference_is_reproducible(predictor: SymptomPredictor) -> None:
    first = predictor.predict(["fever", "cough"]).to_dict()
    assert all(predictor.predict(["cough", "fever"]).to_dict()["predictions"] == first["predictions"]
               for _ in range(3))


def test_vectorise_uses_schema_order(predictor: SymptomPredictor) -> None:
    row = predictor.vectorise(["skin_rash", "cough"]).toarray()[0]
    assert row.tolist() == [1.0, 0.0, 0.0, 1.0]


# --- input validation ------------------------------------------------------
@pytest.mark.parametrize("empty", [None, [], [""], ["   ", ""]])
def test_empty_input_rejected_with_exact_message(predictor: SymptomPredictor, empty) -> None:
    with pytest.raises(InvalidInputError, match=f"^{EMPTY_INPUT_MESSAGE}$"):
        predictor.predict(empty)


def test_duplicates_are_removed(predictor: SymptomPredictor) -> None:
    result = predictor.predict(["fever", "Fever", " FEVER ", "cough"])
    assert result.recognised_symptoms == ["fever", "cough"]


def test_unknown_symptoms_reported_but_known_ones_used(predictor: SymptomPredictor) -> None:
    result = predictor.predict(["fever", "glowing ears"])
    assert result.status == "ok"
    assert result.unknown_symptoms == ["glowing ears"]
    assert result.recognised_symptoms == ["fever"]


def test_only_unknown_symptoms_rejected(predictor: SymptomPredictor) -> None:
    with pytest.raises(InvalidInputError, match=NO_KNOWN_SYMPTOMS_MESSAGE):
        predictor.predict(["glowing ears"])


@pytest.mark.parametrize("bad", ["fever", 42, {"symptoms": ["fever"]}, ["fever", 3]])
def test_wrong_types_rejected(predictor: SymptomPredictor, bad) -> None:
    with pytest.raises(InvalidInputError):
        predictor.predict(bad)


def test_oversized_input_rejected(predictor: SymptomPredictor) -> None:
    with pytest.raises(InvalidInputError):
        predictor.predict(["fever"] * 6)
    with pytest.raises(InvalidInputError):
        predictor.predict(["x" * 31])


# --- failures and abstention ----------------------------------------------
def test_model_failure_becomes_safe_error(predictor: SymptomPredictor, monkeypatch) -> None:
    def broken(_):
        raise RuntimeError("internal detail that must not leak")

    monkeypatch.setattr(predictor.model, "predict_proba", broken)
    with pytest.raises(PredictionError, match=f"^{PREDICTION_FAILURE_MESSAGE}$"):
        predictor.predict(["fever"])


def test_invalid_probabilities_become_safe_error(predictor: SymptomPredictor, monkeypatch) -> None:
    monkeypatch.setattr(predictor.model, "predict_proba",
                        lambda X: np.full((1, len(CLASSES)), np.nan))
    with pytest.raises(PredictionError):
        predictor.predict(["fever"])


def test_insufficient_information_returns_no_predictions(tmp_path: Path) -> None:
    write_artifacts(tmp_path, confident=1.01, low=1.01)  # unreachable cut-offs
    result = SymptomPredictor.load(tmp_path).predict(["fever"])
    assert result.status == "insufficient_information"
    assert result.predictions == []
    assert result.message


def test_low_confidence_returns_predictions_with_warning(tmp_path: Path) -> None:
    write_artifacts(tmp_path, confident=1.01, low=0.0)
    result = SymptomPredictor.load(tmp_path).predict(["fever"])
    assert result.status == "low_confidence"
    assert len(result.predictions) == 3
    assert result.message


def test_confident_result_has_no_warning(predictor: SymptomPredictor) -> None:
    result = predictor.predict(["fever"])
    assert result.status == "ok" and result.message is None


def test_calibration_uses_bucket_for_symptom_count(tmp_path: Path) -> None:
    # Soften only single-symptom inputs; two-symptom inputs keep raw probabilities.
    write_artifacts(tmp_path, temperatures={"1": 5.0, "2": 1.0, "3": 1.0, "4+": 1.0})
    softened = SymptomPredictor.load(tmp_path)
    write_artifacts(tmp_path)
    raw = SymptomPredictor.load(tmp_path)
    assert softened.predict(["skin rash"]).predictions[0].confidence < \
        raw.predict(["skin rash"]).predictions[0].confidence
    assert softened.predict(["fever", "cough"]).to_dict() == raw.predict(["fever", "cough"]).to_dict()


def test_available_symptoms_lists_every_feature(predictor: SymptomPredictor) -> None:
    names = [s["name"] for s in predictor.available_symptoms()]
    assert names == sorted(DISPLAY.values())


# --- real exported model (skipped until Phase 8 export has been run) --------
@pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="model not exported yet")
def test_exported_model_predicts() -> None:
    real = SymptomPredictor.load()
    result = real.predict(real.features[:5])
    assert result.status in {"ok", "low_confidence", "insufficient_information"}
    if result.status != "insufficient_information":
        assert len(result.predictions) == 3
