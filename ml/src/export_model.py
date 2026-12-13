"""Train the final model and export it with everything inference needs (Phase 8).

Writes to ``ml/artifacts/``:

- ``model.joblib``            fitted scikit-learn model
- ``feature_schema.json``     ordered symptom features and display names
- ``disease_labels.json``     class index -> disease name
- ``model_config.json``       hyperparameters, top-k and abstention threshold
- ``evaluation_metrics.json`` validation, test and robustness results
- ``model_metadata.json``     provenance: data checksum, versions, dates, caveats

The model is retrained on the training split with the tuned parameters, so the
exported model is the one whose results are reported (training is
deterministic). After saving, the files are reloaded and checked.

Usage (from the project root):
    python -m ml.src.export_model
"""

from __future__ import annotations

import json
import logging
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn

from ml.src import config
from ml.src.evaluate import fit_candidate
from ml.src.preprocessing import load_processed
from ml.src.train import full_width_proba
from ml.src.utils import setup_logging

logger = logging.getLogger(__name__)

MEDICAL_DISCLAIMER = (
    "Educational demonstration trained on a synthetic dataset. Not a diagnostic tool; "
    "confidence scores are model outputs, not clinically validated probabilities."
)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")


def build_metadata(n_features: int, n_classes: int, train_rows: int) -> dict[str, Any]:
    """Provenance and caveats recorded alongside the model."""
    manifest = _read_json(config.DATASET_MANIFEST_PATH)
    preprocessing = _read_json(config.PREPROCESSING_REPORT_PATH)
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_type": config.FINAL_MODEL,
        "library": f"scikit-learn {sklearn.__version__}",
        "python": platform.python_version(),
        "dataset": {
            "handle": manifest["dataset_handle"],
            "url": manifest["dataset_url"],
            "sha256": manifest["sha256"],
            "licence": manifest.get("licence"),
            "synthetic": True,
        },
        "training_rows": train_rows,
        "n_features": n_features,
        "n_classes": n_classes,
        "excluded_classes": preprocessing["class_filter"]["excluded_classes"],
        "intended_use": "Educational symptom-to-condition suggestion demo",
        "disclaimer": MEDICAL_DISCLAIMER,
        "known_limitations": [
            "Trained on synthetic data; no clinical validation.",
            "Accuracy depends strongly on the number of symptoms entered "
            "(test top-3: 12% with 1 symptom, 85% with 3, 99% with full records).",
            "Confidence is calibrated per number of symptoms entered (temperature "
            "scaling on validation data); low-information inputs are flagged or withheld.",
            "The dataset reflects disease-symptom lists, not real-world disease frequency, "
            "so suggestions can differ from what is clinically most likely.",
            "Cannot distinguish an unreported symptom from a confirmed absent one.",
            f"{len(preprocessing['class_filter']['excluded_classes'])} diseases with too little "
            "data (including diabetes, high blood pressure and HIV) are not supported.",
        ],
    }


def export() -> None:
    """Fit the final model, write every artifact, then reload and verify."""
    out = config.ARTIFACTS_DIR
    out.mkdir(parents=True, exist_ok=True)

    schema = _read_json(config.FEATURE_SCHEMA_PATH)
    labels = _read_json(config.LABEL_MAPPING_PATH)
    params = _read_json(config.TUNING_DIR / "best_params.json")[config.FINAL_MODEL]
    robustness = _read_json(config.ROBUSTNESS_DIR / "robustness_decision.json")
    if robustness["training_variant"] != "standard":
        raise NotImplementedError("Export supports the standard training variant only")

    X_train, y_train, _ = load_processed("train")
    X_val, y_val, _ = load_processed("val")
    data = {"X_train": X_train.astype(np.float32), "y_train": y_train,
            "X_val": X_val.astype(np.float32), "y_val": y_val}
    model, seconds = fit_candidate(config.FINAL_MODEL, params, data, labels["n_classes"])
    logger.info("Trained %s in %.1fs", config.FINAL_MODEL, seconds)

    if list(model.classes_) != list(range(labels["n_classes"])):
        raise ValueError("Model classes do not match the label mapping")
    if model.n_features_in_ != schema["n_features"]:
        raise ValueError("Model feature count does not match the schema")

    joblib.dump(model, config.MODEL_PATH, compress=3)
    _write_json(config.ARTIFACT_FEATURE_SCHEMA_PATH, schema)
    _write_json(config.ARTIFACT_LABELS_PATH, labels)
    _write_json(config.MODEL_CONFIG_PATH, {
        "model_type": config.FINAL_MODEL,
        "hyperparameters": params,
        "training_variant": robustness["training_variant"],
        "top_k": config.TOP_K_PREDICTIONS,
        "confidence": {
            "calibration": robustness["confidence"]["calibration"],
            "score": robustness["confidence"]["score"],
            "confident_threshold": robustness["confidence"]["confident_threshold"],
            "low_confidence_threshold": robustness["confidence"]["low_confidence_threshold"],
        },
        "input_limits": {"max_symptoms": config.MAX_SYMPTOMS_PER_REQUEST,
                         "max_symptom_length": config.MAX_SYMPTOM_LENGTH},
    })
    test = _read_json(config.FINAL_DIR / "test_metrics.json")
    headline = ("top1_accuracy", "top3_accuracy", "top5_accuracy", "macro_f1",
                "weighted_f1", "macro_precision", "macro_recall", "log_loss", "ece")
    validation = _read_json(config.FINAL_DIR / "validation_comparison.json")[config.FINAL_MODEL]
    _write_json(config.EVALUATION_METRICS_PATH, {
        "validation": {k: validation[k] for k in headline},
        "test": {k: test[k] for k in headline},
        "test_ceiling": test["ceiling"],
        "confidence_levels": robustness["confidence"],
    })
    _write_json(config.MODEL_METADATA_PATH,
                build_metadata(schema["n_features"], labels["n_classes"], int(len(y_train))))

    # Reload and confirm the saved model reproduces the in-memory predictions.
    reloaded = joblib.load(config.MODEL_PATH)
    sample = data["X_val"][:500]
    if not np.allclose(full_width_proba(reloaded, sample, labels["n_classes"]),
                       full_width_proba(model, sample, labels["n_classes"])):
        raise AssertionError("Reloaded model predictions differ from the trained model")
    size_kb = config.MODEL_PATH.stat().st_size / 1024
    logger.info("Exported artifacts to %s (model %.0f KB); reload check passed", out, size_kb)


def main() -> None:
    setup_logging()
    export()


if __name__ == "__main__":
    main()
