"""Central configuration for the HealthTrack AI ML pipeline.

All paths and constants live here so that business logic never hardcodes them.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ML_ROOT: Path = Path(__file__).resolve().parents[1]
PROJECT_ROOT: Path = ML_ROOT.parent

DATA_DIR: Path = ML_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
ARTIFACTS_DIR: Path = ML_ROOT / "artifacts"
REPORTS_DIR: Path = ML_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"

DATASET_MANIFEST_PATH: Path = REPORTS_DIR / "dataset_manifest.json"

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
KAGGLE_DATASET_HANDLE: str = "dhivyeshrk/diseases-and-symptoms-dataset"
KAGGLE_DATASET_URL: str = (
    "https://www.kaggle.com/datasets/dhivyeshrk/diseases-and-symptoms-dataset"
)

# Name of the label column as published. If it differs, download_data.py
# falls back to detecting the single non-numeric column and logs a warning.
TARGET_COLUMN: str = "diseases"

# Figures reported by the dataset author. These are claims to verify, not facts.
EXPECTED_N_ROWS: int = 246_945
EXPECTED_N_FEATURES: int = 377
EXPECTED_N_CLASSES: int = 773

# ---------------------------------------------------------------------------
# Preprocessing (decisions justified in ml/reports/eda_report.md)
# ---------------------------------------------------------------------------
# Columns that record the same symptom; merged with logical OR into the key name.
MERGE_COLUMNS: dict[str, list[str]] = {
    "regurgitation": ["regurgitation", "regurgitation.1"],
}

# A class needs this many distinct symptom patterns to appear in train, val and test.
MIN_UNIQUE_PATTERNS_PER_CLASS: int = 3

# Target row fractions for the grouped, stratified split.
SPLIT_FRACTIONS: dict[str, float] = {"train": 0.70, "val": 0.15, "test": 0.15}

PREPROCESSING_REPORT_PATH: Path = REPORTS_DIR / "preprocessing_report.json"
FEATURE_SCHEMA_PATH: Path = PROCESSED_DATA_DIR / "feature_schema.json"
LABEL_MAPPING_PATH: Path = PROCESSED_DATA_DIR / "disease_labels.json"

# ---------------------------------------------------------------------------
# Baseline training (Phase 4)
# ---------------------------------------------------------------------------
BASELINE_DIR: Path = REPORTS_DIR / "baseline"

# CPU threads for scikit-learn and LightGBM. The Ryzen 7 260 has 8 cores /
# 16 threads; using physical cores avoids oversubscription.
N_JOBS: int = 8

# Starting settings, deliberately close to library defaults. Constraints are
# only added where the dataset makes a default impractical (noted inline).
BASELINE_PARAMS: dict[str, dict] = {
    "bernoulli_nb": {"alpha": 1.0},
    "logistic_regression": {"alpha": 1.0, "solver": "lbfgs", "max_iter": 300, "tol": 1e-4},
    "extra_trees": {
        "n_estimators": 100,
        "max_features": "sqrt",
        # Each tree node stores one probability per class (698), so fully
        # grown trees would need tens of GB. Leaves need >= 2 samples.
        "min_samples_leaf": 2,
        "max_leaf_nodes": 2000,
    },
    "lightgbm": {
        "n_estimators": 400,          # upper bound; early stopping picks the count
        "learning_rate": 0.1,
        "num_leaves": 15,             # one tree per class per round, so keep trees small
        "min_child_samples": 5,
        # With 698 classes each class's hessian sum is tiny, so unclipped leaf
        # values explode and validation loss diverges after one round (seen in
        # testing). Capping the leaf output keeps boosting stable.
        "max_delta_step": 2.0,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "early_stopping_rounds": 15,
    },
    "mlp": {
        "hidden_dims": [512, 256, 128],
        "dropout": 0.3,
        "batch_norm": True,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "batch_size": 1024,
        "max_epochs": 60,
        "early_stopping_patience": 6,
        "lr_scheduler_patience": 2,
        "lr_scheduler_factor": 0.5,
    },
}

# Inference latency: number of single-row predictions to time.
LATENCY_SAMPLES: int = 200

# ---------------------------------------------------------------------------
# Hyperparameter tuning (Phase 5)
# ---------------------------------------------------------------------------
TUNING_DIR: Path = REPORTS_DIR / "tuning"
OPTUNA_STORAGE: str = f"sqlite:///{(TUNING_DIR / 'optuna_studies.db').as_posix()}"

# Selected from the Phase 4 baseline (see ml/reports/baseline/baseline_report.md).
TUNING_MODELS: list[str] = ["mlp", "logistic_regression", "lightgbm"]

# Budget per model: tuning stops at whichever limit is reached first.
# Approximate cost per trial on the target laptop: MLP ~1 min (GPU),
# logistic regression ~2 min, LightGBM ~4-8 min.
TUNING_BUDGET: dict[str, dict[str, int]] = {
    "mlp": {"n_trials": 30, "timeout_minutes": 45},
    "logistic_regression": {"n_trials": 15, "timeout_minutes": 40},
    "lightgbm": {"n_trials": 10, "timeout_minutes": 45},
    "bernoulli_nb": {"n_trials": 30, "timeout_minutes": 5},
}

# Objective maximised on the validation split (spec priority: macro F1).
TUNING_METRIC: str = "macro_f1"

# ---------------------------------------------------------------------------
# Final evaluation (Phase 6)
# ---------------------------------------------------------------------------
FINAL_DIR: Path = REPORTS_DIR / "final"

# Tuned models compared on validation before the single test-set evaluation.
FINAL_CANDIDATES: list[str] = ["logistic_regression", "mlp"]

# Chosen from the tuned validation comparison (ml/reports/tuning): best macro F1,
# top-3 and log loss, calibration equal to the MLP, cheapest to serve, no
# PyTorch dependency, interpretable weights. Only this model sees the test split.
FINAL_MODEL: str = "logistic_regression"

# ---------------------------------------------------------------------------
# Robustness and abstention (Phase 7)
# ---------------------------------------------------------------------------
ROBUSTNESS_DIR: Path = REPORTS_DIR / "robustness"

# Scenarios applied to held-out rows.
KEEP_K_VALUES: list[int] = [1, 2, 3, 4, 5]        # keep only k of the row's symptoms
DROP_PROBABILITIES: list[float] = [0.1, 0.3, 0.5]  # drop each symptom with probability p
IRRELEVANT_ADDITIONS: list[int] = [1, 2, 3]        # add n random symptoms the row lacks
RARE_SYMPTOM_MAX_PREVALENCE: float = 0.001         # "rare" = in < 0.1% of training rows

# Training-time masking: one extra copy of each training row (with >= 2
# symptoms) that keeps only a random 1..MASK_AUGMENT_MAX_KEEP of its symptoms.
# Built from training rows only; validation and test rows are never augmented.
MASK_AUGMENT_COPIES: int = 1
MASK_AUGMENT_MAX_KEEP: int = 3

# Adopt the masked model only if it improves short-input (1-3 symptom) top-3
# accuracy by at least this much on validation while losing at most
# MASK_MAX_FULL_INPUT_LOSS of full-input macro F1.
MASK_MIN_SHORT_INPUT_GAIN: float = 0.01
MASK_MAX_FULL_INPUT_LOSS: float = 0.01

# Confidence levels, applied to calibrated probabilities (temperature per
# symptom count, fitted on validation). The score is the probability held by
# the three suggestions together. Both cut-offs are chosen on realistic
# validation input (each row keeps a random 1..APP_INPUT_MAX_SYMPTOMS symptoms):
# - "confident": lowest cut-off at which top-3 accuracy among inputs at or
#   above it reaches CONFIDENT_TARGET_TOP3_ACCURACY;
# - "low confidence" (shown with a warning): lowest cut-off at which inputs
#   between it and the confident cut-off still reach
#   LOW_CONFIDENCE_TARGET_TOP3_ACCURACY;
# - below that the app shows no suggestions and asks for more symptoms.
APP_INPUT_MAX_SYMPTOMS: int = 5
CONFIDENT_TARGET_TOP3_ACCURACY: float = 0.90
LOW_CONFIDENCE_TARGET_TOP3_ACCURACY: float = 0.50

# ---------------------------------------------------------------------------
# Model artifacts and inference (Phase 8)
# ---------------------------------------------------------------------------
MODEL_PATH: Path = ARTIFACTS_DIR / "model.joblib"
ARTIFACT_FEATURE_SCHEMA_PATH: Path = ARTIFACTS_DIR / "feature_schema.json"
ARTIFACT_LABELS_PATH: Path = ARTIFACTS_DIR / "disease_labels.json"
MODEL_CONFIG_PATH: Path = ARTIFACTS_DIR / "model_config.json"
EVALUATION_METRICS_PATH: Path = ARTIFACTS_DIR / "evaluation_metrics.json"
MODEL_METADATA_PATH: Path = ARTIFACTS_DIR / "model_metadata.json"

TOP_K_PREDICTIONS: int = 3

# Input limits protect the service from oversized requests.
MAX_SYMPTOMS_PER_REQUEST: int = 50
MAX_SYMPTOM_LENGTH: int = 100

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED: int = 42
