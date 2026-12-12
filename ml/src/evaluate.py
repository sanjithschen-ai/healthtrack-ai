"""Final model evaluation (Phase 6).

1. Retrain each tuned candidate (``config.FINAL_CANDIDATES``) on the training
   split with its best parameters from ``ml/reports/tuning/best_params.json``.
2. Compare them on the validation split, including CPU inference latency
   (how the web app will run them) and probability quality.
3. Evaluate only the chosen model (``config.FINAL_MODEL``) on the test split,
   once, and write the final report files to ``ml/reports/final/``.

Usage (from the project root):
    python -m ml.src.evaluate
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from ml.src import config
from ml.src.metrics import (
    compute_metrics,
    confused_pairs,
    pattern_ceiling,
    per_class_f1,
    reliability_table,
)
from ml.src.preprocessing import load_processed
from ml.src.train import MODELS, full_width_proba, measure_latency_ms
from ml.src.utils import set_seed, setup_logging

logger = logging.getLogger(__name__)


def fit_candidate(
    name: str, params: dict[str, Any], data: dict[str, Any], n_classes: int
) -> tuple[Any, float]:
    """Train one tuned model on the training split; return it and the training time."""
    set_seed(config.RANDOM_SEED)
    spec = MODELS[name]
    model = spec.build(n_classes, params)
    start = time.perf_counter()
    spec.fit(model, data["X_train"], data["y_train"], data["X_val"], data["y_val"],
             params=params)
    seconds = time.perf_counter() - start
    if name == "mlp":
        model.to_device("cpu")  # the app serves on CPU, so measure it there
    return model, seconds


def describe_split(
    name: str, model: Any, X: sparse.csr_matrix, y: np.ndarray, groups: np.ndarray,
    n_classes: int, class_names: list[str],
) -> tuple[dict[str, Any], np.ndarray]:
    """Metrics, ceiling, calibration and confidence summary for one split."""
    proba = full_width_proba(model, X, n_classes)
    top1_conf = proba.max(axis=1)
    summary = {
        **compute_metrics(y, proba),
        "ceiling": pattern_ceiling(y, groups),
        "reliability": reliability_table(y, proba),
        "confused_pairs": confused_pairs(y, proba, class_names),
        "confidence_top1_quantiles": {
            q: float(np.quantile(top1_conf, float(q))) for q in ("0.05", "0.25", "0.5", "0.75", "0.95")
        },
    }
    logger.info("%s | top1 %.4f (ceiling %.4f) | top3 %.4f (ceiling %.4f) | macroF1 %.4f",
                name, summary["top1_accuracy"], summary["ceiling"]["top1"],
                summary["top3_accuracy"], summary["ceiling"]["top3"], summary["macro_f1"])
    return summary, proba


def per_class_table(
    y: np.ndarray, proba: np.ndarray, class_names: list[str], y_train: np.ndarray
) -> pd.DataFrame:
    """F1, top-3 recall and support per disease, sorted worst first."""
    n_classes = len(class_names)
    top3 = np.argpartition(-proba, 2, axis=1)[:, :3]
    hit3 = (top3 == y[:, None]).any(axis=1)
    support = np.bincount(y, minlength=n_classes)
    top3_recall = np.bincount(y, weights=hit3, minlength=n_classes) / np.maximum(support, 1)
    return pd.DataFrame({
        "disease": class_names,
        "f1": per_class_f1(y, proba),
        "top3_recall": top3_recall,
        "support": support,
        "train_rows": np.bincount(y_train, minlength=n_classes),
    }).sort_values(["f1", "support"], ascending=[True, False]).reset_index(drop=True)


def confidence_samples(y: np.ndarray, proba: np.ndarray) -> dict[str, np.ndarray]:
    """Small arrays for plotting confidence distributions without storing all probabilities."""
    order = np.argsort(-proba, axis=1)[:, :3]
    return {
        "top1_confidence": proba[np.arange(len(y)), order[:, 0]].astype(np.float32),
        "top3_confidence_sum": np.take_along_axis(proba, order, axis=1).sum(axis=1).astype(np.float32),
        "top1_correct": order[:, 0] == y,
        "in_top3": (order == y[:, None]).any(axis=1),
        "y_true": y.astype(np.int32),
        "y_pred": order[:, 0].astype(np.int32),
    }


def main() -> None:
    setup_logging()
    out = config.FINAL_DIR
    out.mkdir(parents=True, exist_ok=True)

    class_names = json.loads(config.LABEL_MAPPING_PATH.read_text(encoding="utf-8"))["classes"]
    n_classes = len(class_names)
    best_params = json.loads((config.TUNING_DIR / "best_params.json").read_text(encoding="utf-8"))

    X_train, y_train, _ = load_processed("train")
    X_val, y_val, g_val = load_processed("val")
    data = {"X_train": X_train.astype(np.float32), "y_train": y_train,
            "X_val": X_val.astype(np.float32), "y_val": y_val}

    # ---- 1-2. validation comparison of tuned candidates --------------------
    comparison, models = {}, {}
    for name in config.FINAL_CANDIDATES:
        if name not in best_params:
            logger.warning("No tuned parameters for %s; skipping", name)
            continue
        logger.info("=== %s (tuned) ===", name)
        model, train_seconds = fit_candidate(name, best_params[name], data, n_classes)
        summary, proba = describe_split(name, model, data["X_val"], y_val, g_val,
                                        n_classes, class_names)
        start = time.perf_counter()
        full_width_proba(model, data["X_val"], n_classes)
        batch_seconds = time.perf_counter() - start
        comparison[name] = {
            **summary,
            "train_seconds": train_seconds,
            "val_rows_per_second_cpu": X_val.shape[0] / batch_seconds,
            **measure_latency_ms(lambda X: full_width_proba(model, X, n_classes),
                                 data["X_val"], config.LATENCY_SAMPLES, config.RANDOM_SEED),
            "model_size_mb": MODELS[name].size_bytes(model) / 1024**2,
            "params": best_params[name],
        }
        models[name] = model
        if name == config.FINAL_MODEL:
            per_class_table(y_val, proba, class_names, y_train).to_csv(
                out / "per_class_val.csv", index=False)
            np.savez_compressed(out / "confidence_val.npz", **confidence_samples(y_val, proba))

    (out / "validation_comparison.json").write_text(
        json.dumps(comparison, indent=2, default=float), encoding="utf-8")

    # ---- 3. single test-set evaluation of the chosen model ----------------
    final = config.FINAL_MODEL
    if final not in models:
        raise RuntimeError(f"FINAL_MODEL '{final}' was not trained; check FINAL_CANDIDATES")
    logger.info("=== TEST SET: %s (evaluated once) ===", final)
    X_test, y_test, g_test = load_processed("test")
    test_summary, test_proba = describe_split(
        final, models[final], X_test.astype(np.float32), y_test, g_test, n_classes, class_names)
    test_summary["model"] = final
    test_summary["params"] = best_params[final]
    test_summary["test_rows"] = int(len(y_test))
    (out / "test_metrics.json").write_text(
        json.dumps(test_summary, indent=2, default=float), encoding="utf-8")
    per_class = per_class_table(y_test, test_proba, class_names, y_train)
    per_class.to_csv(out / "per_class_test.csv", index=False)
    np.savez_compressed(out / "confidence_test.npz", **confidence_samples(y_test, test_proba))

    headline = ["top1_accuracy", "top3_accuracy", "top5_accuracy", "macro_f1",
                "weighted_f1", "log_loss", "ece"]
    table = pd.DataFrame({
        **{f"{m} (val)": {k: comparison[m][k] for k in headline} for m in comparison},
        f"{final} (TEST)": {k: test_summary[k] for k in headline},
    })
    with pd.option_context("display.precision", 4, "display.width", 200):
        logger.info("\n%s", table)
    logger.info("Test ceiling: %s", {k: round(v, 4) for k, v in test_summary["ceiling"].items()})
    logger.info("Diseases with test F1 = 0: %d of %d", int((per_class["f1"] == 0).sum()), n_classes)


if __name__ == "__main__":
    main()
