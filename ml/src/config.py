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
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED: int = 42
