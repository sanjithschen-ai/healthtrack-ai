"""Reusable inference for HealthTrack AI.

Turns a list of symptom names into the top three suggested conditions with
the model's original probabilities (expressed as percentages and never
renormalised over the top three).

    predictor = SymptomPredictor.load()
    predictor.predict(["fever", "cough", "fatigue"])

Outcomes:
- ``status="ok"``: three suggestions.
- ``status="abstained"``: the three suggestions together fall below the
  abstention threshold (too little information); no suggestions are returned.
- ``InvalidInputError``: empty input, wrong types, oversized input, or no
  recognised symptoms. Its message is safe to show to users.
- ``PredictionError``: anything going wrong inside the model.

Usage (from the project root):
    python -m ml.src.inference fever cough fatigue
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy import sparse

from ml.src import config
from ml.src.preprocessing import normalise_symptom_name

logger = logging.getLogger(__name__)

EMPTY_INPUT_MESSAGE = "Please enter at least one symptom"
PREDICTION_FAILURE_MESSAGE = "Unable to predict conditions at this time"
NO_KNOWN_SYMPTOMS_MESSAGE = "None of the entered symptoms are recognised"
ABSTAIN_MESSAGE = (
    "These symptoms are not specific enough to suggest likely conditions. "
    "Try adding more symptoms."
)


class InvalidInputError(ValueError):
    """The request cannot be processed; the message is user-facing."""


class PredictionError(RuntimeError):
    """The model failed; the message is user-facing and hides internal details."""

    def __init__(self) -> None:
        super().__init__(PREDICTION_FAILURE_MESSAGE)


@dataclass
class Prediction:
    condition: str
    confidence: float  # percentage, 0-100, one decimal place


@dataclass
class PredictionResult:
    status: str                                    # "ok" or "abstained"
    predictions: list[Prediction] = field(default_factory=list)
    recognised_symptoms: list[str] = field(default_factory=list)
    unknown_symptoms: list[str] = field(default_factory=list)
    message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SymptomPredictor:
    """Loads the exported artifacts once and serves predictions."""

    def __init__(self, model: Any, features: list[str], display_names: dict[str, str],
                 class_names: list[str], top_k: int, abstention_threshold: float,
                 max_symptoms: int, max_symptom_length: int) -> None:
        self.model = model
        self.features = features
        self.feature_index = {name: i for i, name in enumerate(features)}
        self.display_names = display_names
        self.class_names = class_names
        self.top_k = top_k
        self.abstention_threshold = abstention_threshold
        self.max_symptoms = max_symptoms
        self.max_symptom_length = max_symptom_length

    @classmethod
    def load(cls, artifacts_dir: Path = config.ARTIFACTS_DIR) -> "SymptomPredictor":
        """Read the model and its metadata from ``artifacts_dir``."""
        read = lambda name: json.loads((artifacts_dir / name).read_text(encoding="utf-8"))  # noqa: E731
        schema = read("feature_schema.json")
        labels = read("disease_labels.json")
        model_config = read("model_config.json")
        model = joblib.load(artifacts_dir / "model.joblib")
        if model.n_features_in_ != len(schema["features"]):
            raise ValueError("Model and feature schema disagree on the number of features")
        if len(model.classes_) != len(labels["classes"]):
            raise ValueError("Model and label mapping disagree on the number of classes")
        return cls(
            model=model,
            features=schema["features"],
            display_names=schema["display_names"],
            class_names=labels["classes"],
            top_k=model_config["top_k"],
            abstention_threshold=model_config["abstention"]["threshold"],
            max_symptoms=model_config["input_limits"]["max_symptoms"],
            max_symptom_length=model_config["input_limits"]["max_symptom_length"],
        )

    # ------------------------------------------------------------------
    def available_symptoms(self) -> list[dict[str, str]]:
        """Symptoms the model understands, for building the input form."""
        return sorted(({"id": f, "name": self.display_names.get(f, f)} for f in self.features),
                      key=lambda s: s["name"])

    def parse_symptoms(self, symptoms: Any) -> tuple[list[str], list[str]]:
        """Validate, normalise and de-duplicate input.

        Returns (recognised feature names, unknown inputs), both in input order.
        """
        if symptoms is None:
            raise InvalidInputError(EMPTY_INPUT_MESSAGE)
        if isinstance(symptoms, str) or not isinstance(symptoms, (list, tuple)):
            raise InvalidInputError("Symptoms must be provided as a list")
        if len(symptoms) > self.max_symptoms:
            raise InvalidInputError(f"Please enter no more than {self.max_symptoms} symptoms")

        recognised: list[str] = []
        unknown: list[str] = []
        seen: set[str] = set()
        for raw in symptoms:
            if not isinstance(raw, str):
                raise InvalidInputError("Each symptom must be text")
            text = raw.strip()
            if not text:
                continue
            if len(text) > self.max_symptom_length:
                raise InvalidInputError(
                    f"Symptom names must be at most {self.max_symptom_length} characters")
            key = normalise_symptom_name(text)
            if key in seen:
                continue  # duplicate (including differently written duplicates)
            seen.add(key)
            (recognised if key in self.feature_index else unknown).append(
                key if key in self.feature_index else text)

        if not recognised and not unknown:
            raise InvalidInputError(EMPTY_INPUT_MESSAGE)
        if not recognised:
            raise InvalidInputError(NO_KNOWN_SYMPTOMS_MESSAGE)
        return recognised, unknown

    def vectorise(self, recognised: list[str]) -> sparse.csr_matrix:
        """One row with a 1 in each recognised symptom's column, in schema order."""
        columns = np.array(sorted(self.feature_index[s] for s in recognised), dtype=np.int32)
        data = np.ones(len(columns), dtype=np.float32)
        return sparse.csr_matrix((data, columns, np.array([0, len(columns)])),
                                 shape=(1, len(self.features)))

    def predict(self, symptoms: Any) -> PredictionResult:
        """Top suggested conditions for a list of symptom names."""
        recognised, unknown = self.parse_symptoms(symptoms)
        try:
            proba = np.asarray(self.model.predict_proba(self.vectorise(recognised)))[0]
            if proba.shape != (len(self.class_names),) or not np.isfinite(proba).all():
                raise ValueError("Model returned invalid probabilities")
        except Exception as exc:  # any model failure becomes a safe, generic error
            logger.exception("Prediction failed")
            raise PredictionError() from exc

        top = np.argsort(-proba, kind="stable")[: self.top_k]
        display = [self.display_names.get(s, s) for s in recognised]
        if proba[top].sum() < self.abstention_threshold:
            return PredictionResult(status="abstained", recognised_symptoms=display,
                                    unknown_symptoms=unknown, message=ABSTAIN_MESSAGE)
        return PredictionResult(
            status="ok",
            predictions=[Prediction(self.class_names[i], round(float(proba[i]) * 100, 1))
                         for i in top],
            recognised_symptoms=display,
            unknown_symptoms=unknown,
        )


def main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.WARNING)
    predictor = SymptomPredictor.load()
    try:
        print(json.dumps(predictor.predict(argv).to_dict(), indent=2))
        return 0
    except (InvalidInputError, PredictionError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
