"""Robustness testing, training-time masking and abstention (Phase 7).

Real users usually enter only a few symptoms, while training rows average 5.3.
A 0 in this dataset means "not in the generated subset", so the model cannot
tell an unreported symptom from a confirmed absent one; leaving symptoms out
of held-out rows simulates incomplete reporting.

Decisions (whether to use masked training, the abstention threshold) are made
on the validation split. The test split is used only to report the outcome.

Usage (from the project root):
    python -m ml.src.robustness
"""

from __future__ import annotations

import json
import logging
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import sparse

from ml.src import config
from ml.src.calibration import BUCKETS, SymptomCountCalibrator, fit_temperature
from ml.src.evaluate import fit_candidate
from ml.src.metrics import (
    compute_metrics,
    expected_calibration_error,
    multiclass_log_loss,
    top_k_accuracy,
)
from ml.src.preprocessing import load_processed
from ml.src.train import full_width_proba
from ml.src.utils import setup_logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Input perturbations (operate on 0/1 CSR rows; never modify the input)
# ---------------------------------------------------------------------------
def _rebuild(rows: list[np.ndarray], n_features: int) -> sparse.csr_matrix:
    indptr = np.concatenate([[0], np.cumsum([len(r) for r in rows])])
    indices = np.concatenate(rows) if rows else np.array([], dtype=np.int32)
    data = np.ones(len(indices), dtype=np.float32)
    return sparse.csr_matrix((data, indices, indptr), shape=(len(rows), n_features))


def _row_indices(X: sparse.csr_matrix) -> list[np.ndarray]:
    return [X.indices[X.indptr[i]:X.indptr[i + 1]] for i in range(X.shape[0])]


def keep_k_symptoms(X: sparse.csr_matrix, k: int, rng: np.random.Generator
                    ) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Keep k random symptoms per row. Returns the new matrix and the mask of
    rows that had at least k symptoms (only those are a fair test of k)."""
    rows = _row_indices(X)
    eligible = np.array([len(r) >= k for r in rows])
    kept = [rng.choice(r, size=k, replace=False) if len(r) >= k else r for r in rows]
    return _rebuild(kept, X.shape[1]), eligible


def drop_symptoms(X: sparse.csr_matrix, p: float, rng: np.random.Generator) -> sparse.csr_matrix:
    """Drop each symptom with probability p, always keeping at least one."""
    kept = []
    for r in _row_indices(X):
        keep = r[rng.random(len(r)) >= p]
        kept.append(keep if len(keep) else rng.choice(r, size=1))
    return _rebuild(kept, X.shape[1])


def add_irrelevant(X: sparse.csr_matrix, n: int, rng: np.random.Generator) -> sparse.csr_matrix:
    """Add n random symptoms each row does not already have."""
    n_features = X.shape[1]
    out = []
    for r in _row_indices(X):
        candidates = np.setdiff1d(np.arange(n_features), r, assume_unique=True)
        out.append(np.sort(np.concatenate([r, rng.choice(candidates, size=n, replace=False)])))
    return _rebuild(out, n_features)


def short_input_set(X: sparse.csr_matrix, rng: np.random.Generator, max_keep: int = 3
                    ) -> sparse.csr_matrix:
    """Realistic app input: each row keeps a random 1..max_keep of its symptoms."""
    kept = []
    for r in _row_indices(X):
        k = int(rng.integers(1, min(max_keep, len(r)) + 1))
        kept.append(rng.choice(r, size=k, replace=False))
    return _rebuild(kept, X.shape[1])


def masked_augmentation(X: sparse.csr_matrix, y: np.ndarray, copies: int, max_keep: int,
                        rng: np.random.Generator) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Training rows plus shortened copies (from training rows only)."""
    rows = _row_indices(X)
    extra, extra_y = [], []
    for _ in range(copies):
        for r, label in zip(rows, y):
            if len(r) < 2:
                continue
            k = int(rng.integers(1, min(max_keep, len(r) - 1) + 1))
            extra.append(rng.choice(r, size=k, replace=False))
            extra_y.append(label)
    X_aug = sparse.vstack([X.astype(np.float32), _rebuild(extra, X.shape[1])]).tocsr()
    return X_aug, np.concatenate([y, np.asarray(extra_y, dtype=y.dtype)])


# ---------------------------------------------------------------------------
# Scenario evaluation
# ---------------------------------------------------------------------------
def scenario_table(
    predict: Callable[[sparse.csr_matrix], np.ndarray],
    X: sparse.csr_matrix, y: np.ndarray, rare_mask: np.ndarray, seed: int,
) -> pd.DataFrame:
    """Top-1/top-3 accuracy and confidence under each perturbation."""
    rng = np.random.default_rng(seed)
    rows = []

    def record(scenario: str, X_s: sparse.csr_matrix, y_s: np.ndarray) -> None:
        proba = predict(X_s)
        top3_sum = np.sort(proba, axis=1)[:, -3:].sum(axis=1)
        rows.append({"scenario": scenario, "rows": len(y_s),
                     "top1_accuracy": top_k_accuracy(y_s, proba, 1),
                     "top3_accuracy": top_k_accuracy(y_s, proba, 3),
                     "median_top1_confidence": float(np.median(proba.max(axis=1))),
                     "median_top3_confidence": float(np.median(top3_sum))})

    record("full input", X, y)
    for k in config.KEEP_K_VALUES:
        X_k, eligible = keep_k_symptoms(X, k, rng)
        record(f"keep {k} symptom{'s' if k > 1 else ''}", X_k[eligible], y[eligible])
    for p in config.DROP_PROBABILITIES:
        record(f"drop {int(p * 100)}% of symptoms", drop_symptoms(X, p, rng), y)
    for n in config.IRRELEVANT_ADDITIONS:
        record(f"add {n} irrelevant", add_irrelevant(X, n, rng), y)
    has_rare = np.asarray(X[:, rare_mask].sum(axis=1)).ravel() > 0
    if has_rare.any():
        record("rows with a rare symptom", X[has_rare], y[has_rare])
    record("short input (1-3 symptoms)", short_input_set(X, rng), y)
    return pd.DataFrame(rows).set_index("scenario")


# ---------------------------------------------------------------------------
# Abstention
# ---------------------------------------------------------------------------
def coverage_curve(y: np.ndarray, proba: np.ndarray, thresholds: np.ndarray) -> pd.DataFrame:
    """For each threshold on the top-3 probability sum: share answered and accuracy when answered."""
    order = np.argsort(-proba, axis=1)[:, :3]
    top3_sum = np.take_along_axis(proba, order, axis=1).sum(axis=1)
    in_top3 = (order == y[:, None]).any(axis=1)
    top1_ok = order[:, 0] == y
    rows = []
    for t in thresholds:
        answered = top3_sum >= t
        rows.append({"threshold": float(t), "coverage": float(answered.mean()),
                     "top3_accuracy_answered": float(in_top3[answered].mean()) if answered.any() else np.nan,
                     "top1_accuracy_answered": float(top1_ok[answered].mean()) if answered.any() else np.nan})
    return pd.DataFrame(rows)


def choose_threshold(curve: pd.DataFrame, target: float) -> float:
    """Lowest threshold whose answered top-3 accuracy meets the target."""
    ok = curve[curve["top3_accuracy_answered"] >= target]
    if ok.empty:
        raise ValueError(f"No threshold reaches top-3 accuracy {target}")
    return float(ok["threshold"].min())


def choose_low_threshold(y: np.ndarray, proba: np.ndarray, confident_threshold: float,
                         target: float, thresholds: np.ndarray) -> float:
    """Lowest cut-off whose band [cut-off, confident_threshold) reaches the target
    top-3 accuracy. Returns the confident threshold if no band qualifies."""
    order = np.argsort(-proba, axis=1)[:, :3]
    score = np.take_along_axis(proba, order, axis=1).sum(axis=1)
    in_top3 = (order == y[:, None]).any(axis=1)
    for t in np.sort(thresholds[thresholds < confident_threshold]):
        band = (score >= t) & (score < confident_threshold)
        if band.any() and in_top3[band].mean() >= target:
            return float(t)
    return float(confident_threshold)


def confidence_level(score: np.ndarray, confident: float, low: float) -> np.ndarray:
    """Map top-3 scores to 'confident', 'low_confidence' or 'insufficient'."""
    return np.where(score >= confident, "confident",
                    np.where(score >= low, "low_confidence", "insufficient"))


def level_table(y: np.ndarray, proba: np.ndarray, confident: float, low: float) -> pd.DataFrame:
    """Share of inputs and top-3 accuracy at each confidence level."""
    order = np.argsort(-proba, axis=1)[:, :3]
    score = np.take_along_axis(proba, order, axis=1).sum(axis=1)
    in_top3 = (order == y[:, None]).any(axis=1)
    levels = confidence_level(score, confident, low)
    rows = []
    for level in ("confident", "low_confidence", "insufficient"):
        mask = levels == level
        rows.append({"level": level, "share": float(mask.mean()),
                     "top3_accuracy": float(in_top3[mask].mean()) if mask.any() else np.nan})
    return pd.DataFrame(rows).set_index("level")


def calibration_sets(X: sparse.csr_matrix, y: np.ndarray, rng: np.random.Generator
                     ) -> dict[str, tuple[sparse.csr_matrix, np.ndarray]]:
    """Held-out inputs grouped by symptom-count bucket."""
    sets = {}
    for k in (1, 2, 3):
        X_k, eligible = keep_k_symptoms(X, k, rng)
        sets[str(k)] = (X_k[eligible], y[eligible])
    long_rows = np.diff(X.indptr) >= 4
    parts, labels = [X[long_rows]], [y[long_rows]]
    for k in (4, 5):
        X_k, eligible = keep_k_symptoms(X, k, rng)
        parts.append(X_k[eligible])
        labels.append(y[eligible])
    sets["4+"] = (sparse.vstack(parts).tocsr(), np.concatenate(labels))
    return sets


def calibration_report(raw_predict: Callable[[sparse.csr_matrix], np.ndarray],
                       calibrator: SymptomCountCalibrator,
                       sets: dict[str, tuple[sparse.csr_matrix, np.ndarray]]) -> pd.DataFrame:
    """ECE and log loss per bucket, before and after calibration."""
    rows = []
    for bucket, (X_b, y_b) in sets.items():
        raw = raw_predict(X_b)
        cal = calibrator.calibrate(raw, np.diff(X_b.indptr))
        rows.append({"bucket": bucket, "rows": len(y_b),
                     "temperature": calibrator.temperatures[bucket],
                     "top1_accuracy": top_k_accuracy(y_b, raw, 1),
                     "median_top1_conf_before": float(np.median(raw.max(axis=1))),
                     "median_top1_conf_after": float(np.median(cal.max(axis=1))),
                     "ece_before": expected_calibration_error(y_b, raw),
                     "ece_after": expected_calibration_error(y_b, cal),
                     "log_loss_before": multiclass_log_loss(y_b, raw),
                     "log_loss_after": multiclass_log_loss(y_b, cal)})
    return pd.DataFrame(rows).set_index("bucket")


def single_symptom_table(
    predict: Callable[[sparse.csr_matrix], np.ndarray],
    feature_names: list[str], X_train: sparse.csr_matrix, y_train: np.ndarray, n_classes: int,
) -> pd.DataFrame:
    """Prediction confidence when the user enters exactly one symptom."""
    n_features = len(feature_names)
    proba = predict(sparse.identity(n_features, format="csr", dtype=np.float32))
    # Number of diseases in which the symptom appears in >= 1% of training rows.
    onehot = sparse.csr_matrix((np.ones(len(y_train)), (y_train, np.arange(len(y_train)))),
                               shape=(n_classes, len(y_train)))
    prevalence = (onehot @ X_train).toarray() / np.bincount(y_train, minlength=n_classes)[:, None]
    top3 = np.sort(proba, axis=1)[:, -3:]
    return pd.DataFrame({
        "symptom": feature_names,
        "diseases_with_symptom": (prevalence >= 0.01).sum(axis=0),
        "top1_confidence": top3[:, -1],
        "top3_confidence": top3.sum(axis=1),
    }).sort_values("top3_confidence")


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    setup_logging()
    out = config.ROBUSTNESS_DIR
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config.RANDOM_SEED)

    class_names = json.loads(config.LABEL_MAPPING_PATH.read_text(encoding="utf-8"))["classes"]
    features = json.loads(config.FEATURE_SCHEMA_PATH.read_text(encoding="utf-8"))["features"]
    n_classes = len(class_names)
    params = json.loads((config.TUNING_DIR / "best_params.json").read_text(
        encoding="utf-8"))[config.FINAL_MODEL]

    X_train, y_train, _ = load_processed("train")
    X_val, y_val, _ = load_processed("val")
    X_train, X_val = X_train.astype(np.float32), X_val.astype(np.float32)
    rare_mask = np.asarray(X_train.mean(axis=0)).ravel() < config.RARE_SYMPTOM_MAX_PREVALENCE

    # ---- standard vs masked training, compared on validation --------------
    X_aug, y_aug = masked_augmentation(X_train, y_train, config.MASK_AUGMENT_COPIES,
                                       config.MASK_AUGMENT_MAX_KEEP, rng)
    logger.info("Masked augmentation: %d -> %d training rows", X_train.shape[0], X_aug.shape[0])

    variants = {
        "standard": {"X_train": X_train, "y_train": y_train, "X_val": X_val, "y_val": y_val},
        "masked": {"X_train": X_aug, "y_train": y_aug, "X_val": X_val, "y_val": y_val},
    }
    models, val_tables, full_metrics = {}, {}, {}
    for variant, data in variants.items():
        logger.info("=== training %s %s ===", variant, config.FINAL_MODEL)
        model, _ = fit_candidate(config.FINAL_MODEL, params, data, n_classes)
        models[variant] = model
        predict = lambda X, m=model: full_width_proba(m, X, n_classes)  # noqa: E731
        val_tables[variant] = scenario_table(predict, X_val, y_val, rare_mask, config.RANDOM_SEED)
        full_metrics[variant] = compute_metrics(y_val, predict(X_val))
        logger.info("%s\n%s", variant, val_tables[variant].round(4))

    short_gain = (val_tables["masked"].loc["short input (1-3 symptoms)", "top3_accuracy"]
                  - val_tables["standard"].loc["short input (1-3 symptoms)", "top3_accuracy"])
    full_loss = full_metrics["standard"]["macro_f1"] - full_metrics["masked"]["macro_f1"]
    use_masked = (short_gain >= config.MASK_MIN_SHORT_INPUT_GAIN
                  and full_loss <= config.MASK_MAX_FULL_INPUT_LOSS)
    chosen = "masked" if use_masked else "standard"
    logger.info("Short-input top-3 gain %.4f, full-input macro F1 loss %.4f -> use %s training",
                short_gain, full_loss, chosen)
    model = models[chosen]
    raw_predict = lambda X: full_width_proba(model, X, n_classes)  # noqa: E731

    # ---- calibration by symptom count, fitted on validation ---------------
    val_sets = calibration_sets(X_val, y_val, np.random.default_rng(config.RANDOM_SEED + 3))
    temperatures = {b: fit_temperature(val_sets[b][1], raw_predict(val_sets[b][0]))
                    for b in BUCKETS}
    calibrator = SymptomCountCalibrator(temperatures)
    logger.info("Temperatures by symptom count: %s",
                {b: round(t, 3) for b, t in temperatures.items()})
    predict = lambda X: calibrator.calibrate(raw_predict(X), np.diff(X.indptr))  # noqa: E731

    # ---- confidence levels on realistic validation input ------------------
    thresholds = np.round(np.arange(0.0, 1.0001, 0.01), 2)
    val_app = short_input_set(X_val, np.random.default_rng(config.RANDOM_SEED + 1),
                              max_keep=config.APP_INPUT_MAX_SYMPTOMS)
    val_app_proba = predict(val_app)
    val_curve = coverage_curve(y_val, val_app_proba, thresholds)
    confident = choose_threshold(val_curve, config.CONFIDENT_TARGET_TOP3_ACCURACY)
    low = choose_low_threshold(y_val, val_app_proba, confident,
                               config.LOW_CONFIDENCE_TARGET_TOP3_ACCURACY, thresholds)
    logger.info("Confidence cut-offs (calibrated top-3 sum): confident >= %.2f, "
                "low confidence >= %.2f, otherwise insufficient", confident, low)

    # ---- report on test ----------------------------------------------------
    X_test, y_test, _ = load_processed("test")
    X_test = X_test.astype(np.float32)
    test_sets = calibration_sets(X_test, y_test, np.random.default_rng(config.RANDOM_SEED + 4))
    calib_val = calibration_report(raw_predict, calibrator, val_sets)
    calib_test = calibration_report(raw_predict, calibrator, test_sets)
    test_table = scenario_table(predict, X_test, y_test, rare_mask, config.RANDOM_SEED)
    test_app = short_input_set(X_test, np.random.default_rng(config.RANDOM_SEED + 2),
                               max_keep=config.APP_INPUT_MAX_SYMPTOMS)
    test_app_proba = predict(test_app)
    test_full_proba = predict(X_test)
    levels = pd.concat({
        f"test, 1-{config.APP_INPUT_MAX_SYMPTOMS} symptoms": level_table(y_test, test_app_proba, confident, low),
        "test, full input": level_table(y_test, test_full_proba, confident, low),
    }, axis=1)

    singles = single_symptom_table(predict, features, X_train, y_train, n_classes)
    singles["level"] = confidence_level(singles["top3_confidence"].to_numpy(), confident, low)

    # ---- save ---------------------------------------------------------------
    for variant, table in val_tables.items():
        table.to_csv(out / f"scenarios_val_{variant}.csv")
    test_table.to_csv(out / "scenarios_test.csv")
    calib_val.to_csv(out / "calibration_val.csv")
    calib_test.to_csv(out / "calibration_test.csv")
    levels.to_csv(out / "confidence_levels_test.csv")
    val_curve.to_csv(out / "coverage_val_app.csv", index=False)
    coverage_curve(y_test, test_app_proba, thresholds).to_csv(out / "coverage_test_app.csv", index=False)
    coverage_curve(y_test, test_full_proba, thresholds).to_csv(out / "coverage_test_full.csv", index=False)
    singles.to_csv(out / "single_symptom_confidence.csv", index=False)
    decision = {
        "model": config.FINAL_MODEL,
        "training_variant": chosen,
        "mask_augmentation": {"copies": config.MASK_AUGMENT_COPIES,
                              "max_keep": config.MASK_AUGMENT_MAX_KEEP,
                              "train_rows_after": int(X_aug.shape[0])},
        "val_short_input_top3_gain": short_gain,
        "val_full_input_macro_f1": {v: m["macro_f1"] for v, m in full_metrics.items()},
        "val_full_input_metrics": full_metrics,
        "confidence": {
            "calibration": {"method": "temperature scaling per symptom-count bucket",
                            "temperatures": temperatures},
            "score": "calibrated probability held by the top three suggestions",
            "confident_threshold": confident,
            "low_confidence_threshold": low,
            "targets": {"confident_top3_accuracy": config.CONFIDENT_TARGET_TOP3_ACCURACY,
                        "low_confidence_band_top3_accuracy":
                            config.LOW_CONFIDENCE_TARGET_TOP3_ACCURACY,
                        "app_input_max_symptoms": config.APP_INPUT_MAX_SYMPTOMS},
            "test_levels": json.loads(levels.to_json()),
            "single_symptom_levels": singles["level"].value_counts(normalize=True).to_dict(),
        },
    }
    (out / "robustness_decision.json").write_text(
        json.dumps(decision, indent=2, default=float), encoding="utf-8")
    logger.info("Calibration on test\n%s", calib_test.round(3))
    logger.info("Test scenarios (%s training, calibrated)\n%s", chosen, test_table.round(4))
    logger.info("Confidence levels on test\n%s", levels.round(4))
    logger.info("Single-symptom inputs by level: %s",
                {k: round(v, 3) for k, v in decision["confidence"]["single_symptom_levels"].items()})


if __name__ == "__main__":
    main()
