"""Tests for dataset acquisition and structural verification (no network)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from ml.src.download_data import (
    copy_to_raw,
    load_raw_dataset,
    read_header,
    resolve_target_column,
    select_csv,
    sha256_file,
    verify_dataset,
)


def _write_csv(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture()
def clean_csv(tmp_path: Path) -> Path:
    return _write_csv(
        tmp_path / "data.csv",
        "diseases,fever,cough,fatigue\n"
        "flu,1,1,1\n"
        "cold,0,1,0\n"
        "flu,1,0,1\n",
    )


def test_verify_clean_dataset(clean_csv: Path) -> None:
    df = load_raw_dataset(clean_csv, "diseases")
    report = verify_dataset(
        df, "diseases", read_header(clean_csv),
        expected_rows=3, expected_features=3, expected_classes=2,
    )
    assert report.n_rows == 3
    assert report.n_features == 3
    assert report.n_classes == 2
    assert report.features_are_binary
    assert all(report.matches_expected.values())


def test_verify_detects_non_binary_and_missing(tmp_path: Path) -> None:
    path = _write_csv(
        tmp_path / "bad.csv",
        "diseases,fever,cough\nflu,2,\ncold,0.5,1\n,1,0\n",
    )
    df = load_raw_dataset(path, "diseases")
    report = verify_dataset(df, "diseases", read_header(path), expected_rows=10)
    assert report.non_binary_cells == 2
    assert report.missing_values_features == 1
    assert report.missing_values_target == 1
    assert not report.features_are_binary
    assert report.matches_expected["n_rows"] is False


def test_duplicate_header_detected(tmp_path: Path) -> None:
    path = _write_csv(tmp_path / "dup.csv", "diseases,fever,fever\nflu,1,0\n")
    df = load_raw_dataset(path, "diseases")
    report = verify_dataset(df, "diseases", read_header(path))
    assert report.duplicate_header_names == ["fever"]


def test_target_column_fallback(tmp_path: Path) -> None:
    path = _write_csv(tmp_path / "alt.csv", "label,fever\nflu,1\ncold,0\n")
    assert resolve_target_column(path, "diseases") == "label"


def test_select_csv_rejects_ambiguity(tmp_path: Path) -> None:
    _write_csv(tmp_path / "a.csv", "x\n1\n")
    _write_csv(tmp_path / "b.csv", "x\n1\n")
    with pytest.raises(RuntimeError):
        select_csv(tmp_path)


def test_select_csv_requires_a_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        select_csv(tmp_path)


def test_copy_preserves_content(clean_csv: Path, tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    copied = copy_to_raw(clean_csv, raw_dir)
    assert sha256_file(copied) == sha256_file(clean_csv)
    # Second call is a no-op on identical content.
    assert copy_to_raw(clean_csv, raw_dir) == copied


def test_loader_keeps_labels_as_strings(clean_csv: Path) -> None:
    df = load_raw_dataset(clean_csv, "diseases")
    assert pd.api.types.is_string_dtype(df["diseases"])
