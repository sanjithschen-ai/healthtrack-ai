"""Download the Diseases and Symptoms dataset via KaggleHub and verify it.

The script:
1. Downloads the dataset into the KaggleHub cache.
2. Copies the CSV into ``ml/data/raw/`` (the cache is never modified).
3. Computes a SHA-256 checksum so later runs can detect a changed upstream file.
4. Verifies structure: dimensions, header duplicates, missing values, binary
   features and class count, and compares them with the author's claims.
5. Writes a JSON manifest to ``ml/reports/dataset_manifest.json``.

Nothing is filtered or modified here; cleaning decisions belong after EDA.

Usage (from the project root):
    python -m ml.src.download_data
    python -m ml.src.download_data --force      # re-copy even if present
    python -m ml.src.download_data --skip-download --csv path/to/file.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import shutil
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.src import config
from ml.src.utils import setup_logging

logger = logging.getLogger(__name__)


@dataclass
class VerificationReport:
    """Structural facts about the raw dataset, measured rather than assumed."""

    n_rows: int
    n_columns: int
    n_features: int
    n_classes: int
    target_column: str
    duplicate_header_names: list[str]
    missing_values_features: int
    missing_values_target: int
    empty_string_targets: int
    non_binary_cells: int
    features_are_binary: bool
    in_memory_mb_float32: float
    matches_expected: dict[str, bool] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# File helpers
# ---------------------------------------------------------------------------
def download_dataset(handle: str) -> Path:
    """Download (or reuse the cached copy of) a Kaggle dataset via KaggleHub."""
    import kagglehub  # imported lazily so tests don't need network access

    logger.info("Downloading '%s' via KaggleHub...", handle)
    path = Path(kagglehub.dataset_download(handle))
    logger.info("KaggleHub cache path: %s", path)
    return path


def find_csv_files(directory: Path) -> list[Path]:
    """Return all CSV files under ``directory``, sorted for determinism."""
    return sorted(p for p in directory.rglob("*.csv") if p.is_file())


def select_csv(directory: Path) -> Path:
    """Pick the single CSV in a download; fail loudly if ambiguous."""
    csv_files = find_csv_files(directory)
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found under {directory}")
    if len(csv_files) > 1:
        listing = "\n".join(f"  - {p}" for p in csv_files)
        raise RuntimeError(
            "Multiple CSV files found; pass one explicitly with --csv:\n" + listing
        )
    return csv_files[0]


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute the SHA-256 hex digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_to_raw(source: Path, raw_dir: Path, force: bool = False) -> Path:
    """Copy the source CSV into the raw data folder unless an identical copy exists."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    destination = raw_dir / source.name
    if destination.exists() and not force:
        if sha256_file(destination) == sha256_file(source):
            logger.info("Identical raw copy already present: %s", destination)
            return destination
        logger.warning("Raw copy differs from source; overwriting %s", destination)
    shutil.copy2(source, destination)
    logger.info("Copied dataset to %s", destination)
    return destination


def read_header(path: Path) -> list[str]:
    """Read the raw header row without pandas' automatic de-duplication."""
    with path.open("r", encoding="utf-8", newline="") as handle:
        return next(csv.reader(handle))


# ---------------------------------------------------------------------------
# Loading and verification
# ---------------------------------------------------------------------------
def resolve_target_column(path: Path, preferred: str) -> str:
    """Return the label column name, detecting it if the preferred one is absent."""
    header = read_header(path)
    if preferred in header:
        return preferred
    sample = pd.read_csv(path, nrows=1000)
    non_numeric = [
        col for col in sample.columns if not pd.api.types.is_numeric_dtype(sample[col])
    ]
    if len(non_numeric) != 1:
        raise ValueError(
            f"Target column '{preferred}' not found and could not infer a single "
            f"non-numeric column (candidates: {non_numeric})"
        )
    logger.warning(
        "Target column '%s' not found; using detected column '%s'",
        preferred,
        non_numeric[0],
    )
    return non_numeric[0]


def load_raw_dataset(path: Path, target_column: str) -> pd.DataFrame:
    """Load the CSV with memory-conscious dtypes.

    Features are read as float32 rather than uint8 so that missing or
    non-binary values are *preserved for inspection* instead of raising.
    Downcasting to a compact binary type happens in preprocessing, after EDA.
    """
    header = read_header(path)
    dtypes: dict[str, Any] = {col: np.float32 for col in header if col != target_column}
    dtypes[target_column] = "string"
    return pd.read_csv(path, dtype=dtypes, keep_default_na=True)


def verify_dataset(
    df: pd.DataFrame,
    target_column: str,
    raw_header: list[str],
    expected_rows: int | None = None,
    expected_features: int | None = None,
    expected_classes: int | None = None,
) -> VerificationReport:
    """Measure structural properties of the raw dataset."""
    features = df.drop(columns=[target_column])
    target = df[target_column]
    values = features.to_numpy(dtype=np.float32, copy=False)

    finite = ~np.isnan(values)
    non_binary = int(np.count_nonzero(finite & (values != 0.0) & (values != 1.0)))
    missing_features = int(np.count_nonzero(~finite))

    header_counts = Counter(raw_header)
    duplicate_headers = sorted(name for name, n in header_counts.items() if n > 1)

    report = VerificationReport(
        n_rows=int(df.shape[0]),
        n_columns=int(df.shape[1]),
        n_features=int(features.shape[1]),
        n_classes=int(target.nunique(dropna=True)),
        target_column=target_column,
        duplicate_header_names=duplicate_headers,
        missing_values_features=missing_features,
        missing_values_target=int(target.isna().sum()),
        empty_string_targets=int((target.str.strip() == "").sum()),
        non_binary_cells=non_binary,
        features_are_binary=(non_binary == 0 and missing_features == 0),
        in_memory_mb_float32=round(df.memory_usage(deep=True).sum() / 1024**2, 1),
    )

    checks = {
        "n_rows": (report.n_rows, expected_rows),
        "n_features": (report.n_features, expected_features),
        "n_classes": (report.n_classes, expected_classes),
    }
    for name, (actual, expected) in checks.items():
        if expected is None:
            continue
        report.matches_expected[name] = actual == expected
        if actual != expected:
            logger.warning("%s: expected %s, observed %s", name, expected, actual)
    return report


def write_manifest(
    path: Path,
    source_csv: Path,
    raw_csv: Path,
    checksum: str,
    report: VerificationReport,
) -> None:
    """Persist provenance and verification results as JSON."""
    try:
        import kagglehub

        kagglehub_version = kagglehub.__version__
    except ImportError:
        kagglehub_version = None

    manifest = {
        "dataset_handle": config.KAGGLE_DATASET_HANDLE,
        "dataset_url": config.KAGGLE_DATASET_URL,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "kagglehub_version": kagglehub_version,
        "source_path": str(source_csv),
        "raw_file": raw_csv.name,
        "file_size_bytes": raw_csv.stat().st_size,
        "sha256": checksum,
        "verification": asdict(report),
        # Filled in by the developer after checking the Kaggle page by hand.
        "licence": None,
        "licence_verified_by_developer": False,
        "provenance_notes": None,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Wrote manifest to %s", path)


def log_report(report: VerificationReport) -> None:
    """Log the verification report in a readable block."""
    logger.info("---- Dataset verification ----")
    for key, value in asdict(report).items():
        logger.info("%-26s %s", key, value)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--force", action="store_true", help="Overwrite raw copy.")
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Do not call KaggleHub; requires --csv.",
    )
    parser.add_argument("--csv", type=Path, help="Use this CSV instead of auto-detect.")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()

    if args.skip_download:
        if args.csv is None:
            raise SystemExit("--skip-download requires --csv")
        source_csv = args.csv
    else:
        download_dir = download_dataset(config.KAGGLE_DATASET_HANDLE)
        source_csv = args.csv or select_csv(download_dir)

    logger.info("Source CSV: %s", source_csv)
    raw_csv = copy_to_raw(source_csv, config.RAW_DATA_DIR, force=args.force)
    checksum = sha256_file(raw_csv)
    logger.info("SHA-256: %s", checksum)

    target_column = resolve_target_column(raw_csv, config.TARGET_COLUMN)
    df = load_raw_dataset(raw_csv, target_column)
    report = verify_dataset(
        df,
        target_column,
        raw_header=read_header(raw_csv),
        expected_rows=config.EXPECTED_N_ROWS,
        expected_features=config.EXPECTED_N_FEATURES,
        expected_classes=config.EXPECTED_N_CLASSES,
    )
    log_report(report)
    write_manifest(config.DATASET_MANIFEST_PATH, source_csv, raw_csv, checksum, report)


if __name__ == "__main__":
    main()
