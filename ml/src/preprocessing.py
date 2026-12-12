"""Preprocessing pipeline for HealthTrack AI.

Every step implements a decision recorded in ``ml/reports/eda_report.md``:

1. Load the verified raw CSV with compact ``uint8`` features.
2. Merge columns that record the same symptom (logical OR).
3. Standardise symptom names to snake_case, keeping the original display names.
4. Assign each row a *pattern ID* (identical symptom vectors share an ID).
5. Exclude classes with too few distinct patterns to appear in every split.
6. Split 70/15/15 by pattern group, stratified by each group's majority label,
   so no symptom pattern appears in more than one split.
7. Fit on the training split only: constant-feature removal and label encoding.
8. Save sparse matrices, labels, groups, schema, label mapping and a report.

Usage (from the project root):
    python -m ml.src.preprocessing
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from ml.src import config
from ml.src.utils import setup_logging

logger = logging.getLogger(__name__)

SPLITS: tuple[str, ...] = ("train", "val", "test")


@dataclass
class ProcessedData:
    """In-memory result of the pipeline, before saving."""

    X: dict[str, sparse.csr_matrix]
    y: dict[str, np.ndarray]
    groups: dict[str, np.ndarray]
    feature_names: list[str]
    display_names: dict[str, str]
    class_names: list[str]
    report: dict[str, Any]


# ---------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------
def normalise_symptom_name(name: str) -> str:
    """Lowercase, trim and replace runs of non-alphanumerics with one underscore.

    The same function is used at inference time to normalise user input.
    """
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


# ---------------------------------------------------------------------------
# Loading and column handling
# ---------------------------------------------------------------------------
def load_raw(path: Path, target_column: str) -> pd.DataFrame:
    """Load the raw CSV with uint8 features (binary values verified in Phase 1)."""
    header = pd.read_csv(path, nrows=0).columns.tolist()
    dtypes: dict[str, Any] = {c: np.uint8 for c in header if c != target_column}
    df = pd.read_csv(path, dtype=dtypes)
    df[target_column] = df[target_column].astype(str).str.strip()
    features = df.drop(columns=[target_column])
    if not np.isin(features.to_numpy(), (0, 1)).all():
        raise ValueError("Non-binary feature values found; re-run Phase 1 verification")
    return df


def merge_duplicate_columns(
    df: pd.DataFrame, merge_map: dict[str, list[str]]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Combine columns that encode the same symptom with logical OR."""
    stats: dict[str, Any] = {}
    for keep, sources in merge_map.items():
        missing = [c for c in sources if c not in df.columns]
        if missing:
            raise KeyError(f"Columns to merge not found: {missing}")
        merged = df[sources].max(axis=1).astype(np.uint8)
        stats[keep] = {
            "sources": sources,
            "rows_per_source": {c: int(df[c].sum()) for c in sources},
            "rows_after_merge": int(merged.sum()),
        }
        df = df.drop(columns=[c for c in sources if c != keep])
        df[keep] = merged
        logger.info("Merged %s -> %s (%d rows)", sources, keep, stats[keep]["rows_after_merge"])
    return df, stats


def standardise_columns(
    df: pd.DataFrame, target_column: str
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Rename symptom columns to snake_case; return {new_name: original_name}."""
    originals = [c for c in df.columns if c != target_column]
    new_names = [normalise_symptom_name(c) for c in originals]
    if len(set(new_names)) != len(new_names):
        dupes = sorted({n for n in new_names if new_names.count(n) > 1})
        raise ValueError(f"Name standardisation created collisions: {dupes}")
    df = df.rename(columns=dict(zip(originals, new_names)))
    return df, dict(zip(new_names, originals))


# ---------------------------------------------------------------------------
# Patterns and class filtering
# ---------------------------------------------------------------------------
def compute_pattern_ids(X: np.ndarray) -> np.ndarray:
    """Give identical binary rows the same integer ID."""
    packed = np.packbits(X, axis=1)
    keys = np.array([row.tobytes() for row in packed], dtype=object)
    pattern_ids, _ = pd.factorize(keys)
    return pattern_ids.astype(np.int64)


def find_classes_to_exclude(
    labels: pd.Series, pattern_ids: np.ndarray, min_patterns: int
) -> list[str]:
    """Classes with fewer than ``min_patterns`` distinct symptom patterns."""
    per_class = (
        pd.DataFrame({"label": labels.to_numpy(), "pattern": pattern_ids})
        .drop_duplicates()
        .groupby("label")["pattern"]
        .nunique()
    )
    return sorted(per_class[per_class < min_patterns].index.tolist())


# ---------------------------------------------------------------------------
# Grouped, stratified split
# ---------------------------------------------------------------------------
def majority_label_per_group(labels: np.ndarray, groups: np.ndarray) -> pd.Series:
    """Most frequent label for each group (ties broken by the smallest label code)."""
    counts = (
        pd.DataFrame({"group": groups, "label": labels})
        .groupby(["group", "label"])
        .size()
        .rename("n")
        .reset_index()
        .sort_values(["group", "n", "label"], ascending=[True, False, True])
    )
    return counts.drop_duplicates("group").set_index("group")["label"]


def grouped_stratified_split(
    labels: np.ndarray,
    groups: np.ndarray,
    fractions: dict[str, float],
    seed: int,
) -> np.ndarray:
    """Assign every row to a split so that no group spans two splits.

    Groups are stratified by their majority label. Within each stratum, groups
    are taken largest first (random order among equal sizes) and each goes to
    the split furthest below its target row count. If a stratum has at least
    as many groups as splits but one split received none, its smallest group
    is moved there from a split holding several, so the class appears everywhere.

    Returns an array of split names, one per row.
    """
    split_names = list(fractions)
    targets = np.array([fractions[s] for s in split_names], dtype=np.float64)
    if not np.isclose(targets.sum(), 1.0):
        raise ValueError("Split fractions must sum to 1")

    rng = np.random.default_rng(seed)
    group_sizes = np.bincount(groups)
    stratum = majority_label_per_group(labels, groups)

    group_split = np.empty(len(group_sizes), dtype=np.int8)
    n_splits = len(split_names)
    for _, group_ids in stratum.groupby(stratum).groups.items():
        gids = np.asarray(group_ids)
        gids = gids[rng.permutation(len(gids))]
        gids = gids[np.argsort(-group_sizes[gids], kind="stable")]
        total = group_sizes[gids].sum()
        assigned = np.zeros(n_splits)
        for gid in gids:
            choice = int(np.argmax(targets * total - assigned))
            group_split[gid] = choice
            assigned[choice] += group_sizes[gid]

        # Guarantee every split sees the stratum when it has enough groups:
        # move the smallest group from a split that holds several.
        if len(gids) >= n_splits:
            for missing in range(n_splits):
                if (group_split[gids] == missing).any():
                    continue
                donors = np.bincount(group_split[gids], minlength=n_splits)
                movable = [g for g in gids[::-1] if donors[group_split[g]] > 1]
                group_split[movable[0]] = missing

    repair_class_coverage(labels, groups, group_split, group_sizes, n_splits)
    return np.array(split_names, dtype=object)[group_split[groups]]


def repair_class_coverage(
    labels: np.ndarray,
    groups: np.ndarray,
    group_split: np.ndarray,
    group_sizes: np.ndarray,
    n_splits: int,
    max_passes: int = 3,
) -> int:
    """Move small groups so each class with enough groups appears in every split.

    Stratifying by majority label can leave a class absent from a split when
    its rows sit in groups dominated by other classes. For each class missing
    from a split, the smallest group containing that class is moved from a
    split where the class has more than one group. A move is skipped if it
    would remove the last occurrence of another class from the donor split.
    Modifies ``group_split`` in place and returns the number of moves made.
    """
    pairs = pd.DataFrame({"label": labels, "group": groups}).drop_duplicates()
    groups_of_class = pairs.groupby("label")["group"].apply(np.asarray).to_dict()
    labels_of_group = pairs.groupby("group")["label"].apply(np.asarray).to_dict()

    def presence(label) -> np.ndarray:
        return np.bincount(group_split[groups_of_class[label]], minlength=n_splits)

    moves = 0
    for _ in range(max_passes):
        moved_this_pass = 0
        for label, gids in groups_of_class.items():
            if len(gids) < n_splits:
                continue
            for missing in np.flatnonzero(presence(label) == 0):
                counts = presence(label)
                candidates = sorted(
                    (g for g in gids if counts[group_split[g]] > 1),
                    key=lambda g: group_sizes[g],
                )
                for g in candidates:
                    donor = group_split[g]
                    if all(presence(other)[donor] > 1 for other in labels_of_group[g]
                           if other != label):
                        group_split[g] = missing
                        moved_this_pass += 1
                        break
        moves += moved_this_pass
        if moved_this_pass == 0:
            break
    logger.info("Coverage repair moved %d groups", moves)
    return moves


# ---------------------------------------------------------------------------
# Fitted transformations (training split only)
# ---------------------------------------------------------------------------
def fit_constant_features(X_train: sparse.csr_matrix) -> np.ndarray:
    """Boolean mask of features that vary in the training split."""
    column_sums = np.asarray(X_train.sum(axis=0)).ravel()
    return (column_sums > 0) & (column_sums < X_train.shape[0])


def fit_label_encoding(train_labels: np.ndarray) -> list[str]:
    """Sorted class list learned from the training split."""
    return sorted(pd.unique(train_labels).tolist())


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def run_preprocessing(raw_path: Path, target_column: str) -> ProcessedData:
    """Run every preprocessing step and return the processed splits in memory."""
    report: dict[str, Any] = {"raw_file": raw_path.name}

    df = load_raw(raw_path, target_column)
    report["raw_shape"] = list(df.shape)

    df, report["merged_columns"] = merge_duplicate_columns(df, config.MERGE_COLUMNS)
    df, display_names = standardise_columns(df, target_column)

    feature_names = [c for c in df.columns if c != target_column]
    X = df[feature_names].to_numpy()
    labels = df[target_column].to_numpy()
    pattern_ids = compute_pattern_ids(X)

    report["label_named_features"] = label_named_features(
        X, labels, feature_names, display_names
    )

    excluded = find_classes_to_exclude(
        df[target_column], pattern_ids, config.MIN_UNIQUE_PATTERNS_PER_CLASS
    )
    keep = ~np.isin(labels, excluded)
    report["class_filter"] = {
        "min_unique_patterns": config.MIN_UNIQUE_PATTERNS_PER_CLASS,
        "classes_before": int(pd.unique(labels).size),
        "classes_excluded": len(excluded),
        "rows_removed": int((~keep).sum()),
        "excluded_classes": excluded,
    }
    logger.info("Excluding %d classes (%d rows)", len(excluded), int((~keep).sum()))

    X, labels = X[keep], labels[keep]
    groups, _ = pd.factorize(pattern_ids[keep])
    groups = groups.astype(np.int64)

    split_of_row = grouped_stratified_split(
        labels, groups, config.SPLIT_FRACTIONS, config.RANDOM_SEED
    )

    X_csr = sparse.csr_matrix(X)
    parts = {s: np.flatnonzero(split_of_row == s) for s in SPLITS}

    # --- fitted on train only -------------------------------------------------
    feature_mask = fit_constant_features(X_csr[parts["train"]])
    removed_constant = [f for f, k in zip(feature_names, feature_mask) if not k]
    kept_features = [f for f, k in zip(feature_names, feature_mask) if k]
    class_names = fit_label_encoding(labels[parts["train"]])
    code_of = {name: i for i, name in enumerate(class_names)}

    # Rows whose class never reached train cannot be scored; drop and report.
    unseen = {s: sorted(set(labels[idx]) - set(code_of)) for s, idx in parts.items() if s != "train"}
    for s in ("val", "test"):
        if unseen[s]:
            logger.warning("%s: %d classes absent from train; rows dropped", s, len(unseen[s]))
            parts[s] = parts[s][np.isin(labels[parts[s]], class_names)]

    out_X, out_y, out_groups = {}, {}, {}
    for s, idx in parts.items():
        out_X[s] = X_csr[idx][:, feature_mask].tocsr()
        out_y[s] = np.array([code_of[l] for l in labels[idx]], dtype=np.int32)
        out_groups[s] = groups[idx]

    report["features"] = {
        "after_merge": len(feature_names),
        "removed_constant_in_train": removed_constant,
        "final_count": len(kept_features),
    }
    report["splits"] = split_statistics(out_y, out_groups, len(class_names))
    report["classes_absent_from_train_dropped"] = unseen

    return ProcessedData(
        X=out_X,
        y=out_y,
        groups=out_groups,
        feature_names=kept_features,
        display_names={f: display_names[f] for f in kept_features},
        class_names=class_names,
        report=report,
    )


def split_statistics(
    y: dict[str, np.ndarray], groups: dict[str, np.ndarray], n_classes: int
) -> dict[str, Any]:
    """Sizes, fractions, class coverage and group-overlap checks for the splits."""
    total = sum(len(v) for v in y.values())
    stats: dict[str, Any] = {}
    for s in SPLITS:
        present = np.unique(y[s])
        stats[s] = {
            "rows": int(len(y[s])),
            "fraction": round(len(y[s]) / total, 4),
            "groups": int(np.unique(groups[s]).size),
            "classes_present": int(present.size),
            "classes_missing": int(n_classes - present.size),
        }
    overlaps = {
        f"{a}&{b}": int(np.intersect1d(groups[a], groups[b]).size)
        for i, a in enumerate(SPLITS)
        for b in SPLITS[i + 1:]
    }
    stats["group_overlap"] = overlaps
    stats["n_classes"] = n_classes
    if any(overlaps.values()):
        raise AssertionError(f"Pattern groups leak across splits: {overlaps}")
    return stats


def label_named_features(
    X: np.ndarray,
    labels: np.ndarray,
    feature_names: list[str],
    display_names: dict[str, str],
) -> list[dict[str, Any]]:
    """Describe symptom columns whose name equals a disease label (possible leakage)."""
    label_set = {l.lower() for l in pd.unique(labels)}
    findings = []
    for j, feature in enumerate(feature_names):
        original = display_names[feature]
        if original.lower() not in label_set:
            continue
        present = X[:, j] == 1
        own = labels == original
        findings.append({
            "feature": original,
            "rows_with_feature": int(present.sum()),
            "share_of_own_disease_rows_with_feature": round(float(present[own].mean()), 3)
            if own.any() else None,
            "share_of_feature_rows_that_are_own_disease": round(float(own[present].mean()), 3)
            if present.any() else None,
        })
    return findings


def save_processed(data: ProcessedData, out_dir: Path, report_path: Path) -> None:
    """Write matrices, labels, groups, schema, label mapping and report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for s in SPLITS:
        sparse.save_npz(out_dir / f"X_{s}.npz", data.X[s])
        np.save(out_dir / f"y_{s}.npy", data.y[s])
        np.save(out_dir / f"groups_{s}.npy", data.groups[s])

    schema = {
        "n_features": len(data.feature_names),
        "features": data.feature_names,
        "display_names": data.display_names,
        "merged_columns": {k: v["sources"] for k, v in data.report["merged_columns"].items()},
        "normalisation": "lowercase, trim, non-alphanumeric runs -> '_'",
    }
    config.FEATURE_SCHEMA_PATH.write_text(json.dumps(schema, indent=2), encoding="utf-8")
    config.LABEL_MAPPING_PATH.write_text(
        json.dumps({"n_classes": len(data.class_names), "classes": data.class_names}, indent=2),
        encoding="utf-8",
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(data.report, indent=2, default=str), encoding="utf-8")
    logger.info("Saved processed data to %s and report to %s", out_dir, report_path)


def load_processed(
    split: str, in_dir: Path = config.PROCESSED_DATA_DIR
) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    """Load (X, y, groups) for one split."""
    return (
        sparse.load_npz(in_dir / f"X_{split}.npz").tocsr(),
        np.load(in_dir / f"y_{split}.npy"),
        np.load(in_dir / f"groups_{split}.npy"),
    )


def main() -> None:
    setup_logging()
    manifest = json.loads(config.DATASET_MANIFEST_PATH.read_text(encoding="utf-8"))
    raw_path = config.RAW_DATA_DIR / manifest["raw_file"]
    target = manifest["verification"]["target_column"]

    data = run_preprocessing(raw_path, target)
    save_processed(data, config.PROCESSED_DATA_DIR, config.PREPROCESSING_REPORT_PATH)

    splits = data.report["splits"]
    for s in SPLITS:
        logger.info("%-5s %s", s, splits[s])
    logger.info("group overlap: %s", splits["group_overlap"])
    logger.info("features: %d | classes: %d", len(data.feature_names), len(data.class_names))


if __name__ == "__main__":
    main()
