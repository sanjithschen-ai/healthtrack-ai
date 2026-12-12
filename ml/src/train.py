"""Baseline model benchmark (Phase 4).

Trains every model on the same training split, scores it on the same validation
split, and records quality, training time, inference latency and memory. The
test split is never loaded here.

Usage (from the project root):
    python -m ml.src.train                                  # all models
    python -m ml.src.train --models bernoulli_nb lightgbm   # a subset
    python -m ml.src.train --max-train-rows 20000           # quick smoke run
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd
import psutil
from scipy import sparse

from ml.src import config
from ml.src.evaluate import compute_metrics, per_class_f1
from ml.src.preprocessing import load_processed
from ml.src.utils import set_seed, setup_logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Resource measurement
# ---------------------------------------------------------------------------
class PeakMemorySampler:
    """Samples this process's resident memory in a background thread."""

    def __init__(self, interval_s: float = 0.2) -> None:
        self.interval_s = interval_s
        self.process = psutil.Process(os.getpid())
        self.baseline = 0
        self.peak = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak = max(self.peak, self.process.memory_info().rss)
            time.sleep(self.interval_s)

    def __enter__(self) -> "PeakMemorySampler":
        self.baseline = self.peak = self.process.memory_info().rss
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()

    @property
    def peak_increase_mb(self) -> float:
        return (self.peak - self.baseline) / 1024**2


def measure_latency_ms(
    predict_proba: Callable[[Any], np.ndarray], X: sparse.csr_matrix, n_samples: int, seed: int
) -> dict[str, float]:
    """Time single-row predictions, the way the app will call the model."""
    rng = np.random.default_rng(seed)
    rows = rng.choice(X.shape[0], size=min(n_samples, X.shape[0]), replace=False)
    predict_proba(X[rows[:1]])  # warm-up
    timings = []
    for r in rows:
        start = time.perf_counter()
        predict_proba(X[r:r + 1])
        timings.append((time.perf_counter() - start) * 1000)
    return {
        "latency_ms_p50": float(np.percentile(timings, 50)),
        "latency_ms_p95": float(np.percentile(timings, 95)),
    }


# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------
# A progress hook receives (step, score) where higher scores are better.
# Tuning uses it to report intermediate values to Optuna for pruning.
ProgressHook = Callable[[int, float], None]


@dataclass
class ModelSpec:
    """How to build, fit and size one model.

    ``build(n_classes, params)`` returns an unfitted model.
    ``fit(model, X, y, X_val, y_val, params, progress)`` trains it; ``X_val``
    is used only by models with early stopping.
    """

    name: str
    build: Callable[[int, dict[str, Any]], Any]
    fit: Callable[..., None]
    size_bytes: Callable[[Any], int]


def _sklearn_fit(model: Any, X: sparse.csr_matrix, y: np.ndarray, *_: Any, **__: Any) -> None:
    model.fit(X, y)


def _pickle_size(model: Any) -> int:
    return len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))


def _build_prior(_: int, __: dict[str, Any]) -> Any:
    from sklearn.dummy import DummyClassifier

    return DummyClassifier(strategy="prior")


def _build_bernoulli_nb(_: int, params: dict[str, Any]) -> Any:
    from sklearn.naive_bayes import BernoulliNB

    return BernoulliNB(**params)


def _build_logistic_regression(_: int, params: dict[str, Any]) -> Any:
    from sklearn.linear_model import LogisticRegression

    # No n_jobs: lbfgs fits all classes jointly (newer scikit-learn removed the argument).
    return LogisticRegression(**params, random_state=config.RANDOM_SEED)


def _build_extra_trees(_: int, params: dict[str, Any]) -> Any:
    from sklearn.ensemble import ExtraTreesClassifier

    return ExtraTreesClassifier(**params, n_jobs=config.N_JOBS, random_state=config.RANDOM_SEED)


def _build_lightgbm(_: int, params: dict[str, Any]) -> Any:
    import lightgbm as lgb

    model_params = {k: v for k, v in params.items() if k != "early_stopping_rounds"}
    return lgb.LGBMClassifier(
        **model_params, objective="multiclass", n_jobs=config.N_JOBS,
        random_state=config.RANDOM_SEED, verbose=-1,
    )


def _fit_lightgbm(model: Any, X: sparse.csr_matrix, y: np.ndarray,
                  X_val: sparse.csr_matrix, y_val: np.ndarray,
                  params: dict[str, Any], progress: ProgressHook | None = None) -> None:
    import lightgbm as lgb

    callbacks = [lgb.early_stopping(params["early_stopping_rounds"], verbose=False),
                 lgb.log_evaluation(10)]
    if progress is not None:
        def report(env: Any) -> None:
            # evaluation_result_list: (dataset, metric, value, higher_is_better)
            progress(env.iteration, -env.evaluation_result_list[0][2])
        callbacks.append(report)
    model.fit(X, y, eval_set=[(X_val, y_val)], eval_metric="multi_logloss",
              callbacks=callbacks)


def _build_mlp(n_classes: int, params: dict[str, Any]) -> Any:
    from ml.src.mlp import TorchMLPClassifier

    return TorchMLPClassifier(n_classes=n_classes, **params, seed=config.RANDOM_SEED)


def _fit_mlp(model: Any, X: sparse.csr_matrix, y: np.ndarray,
             X_val: sparse.csr_matrix, y_val: np.ndarray,
             params: dict[str, Any], progress: ProgressHook | None = None) -> None:
    model.fit(X, y, X_val, y_val, on_epoch_end=progress)


MODELS: dict[str, ModelSpec] = {
    "prior": ModelSpec("prior", _build_prior, _sklearn_fit, _pickle_size),
    "bernoulli_nb": ModelSpec("bernoulli_nb", _build_bernoulli_nb, _sklearn_fit, _pickle_size),
    "logistic_regression": ModelSpec(
        "logistic_regression", _build_logistic_regression, _sklearn_fit, _pickle_size),
    "extra_trees": ModelSpec("extra_trees", _build_extra_trees, _sklearn_fit, _pickle_size),
    "lightgbm": ModelSpec("lightgbm", _build_lightgbm, _fit_lightgbm, _pickle_size),
    "mlp": ModelSpec("mlp", _build_mlp, _fit_mlp, lambda m: m.serialized_size_bytes()),
}


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------
def full_width_proba(model: Any, X: sparse.csr_matrix, n_classes: int) -> np.ndarray:
    """Probabilities with one column per encoded class, even if a model saw fewer."""
    proba = model.predict_proba(X)
    classes = getattr(model, "classes_", None)
    if classes is None or len(classes) == n_classes:
        return proba
    full = np.zeros((proba.shape[0], n_classes), dtype=proba.dtype)
    full[:, classes] = proba
    return full


def extra_details(name: str, model: Any) -> dict[str, Any]:
    """Model-specific facts worth recording (iterations, history, tree sizes)."""
    if name == "logistic_regression":
        return {"n_iter": int(np.max(model.n_iter_)),
                "converged": bool(np.max(model.n_iter_) < model.max_iter)}
    if name == "lightgbm":
        history = model.evals_result_.get("valid_0", {}).get("multi_logloss", [])
        return {"best_iteration": int(model.best_iteration_ or len(history)),
                "val_logloss_history": [round(v, 5) for v in history]}
    if name == "extra_trees":
        nodes = [e.tree_.node_count for e in model.estimators_]
        return {"mean_nodes_per_tree": float(np.mean(nodes))}
    if name == "mlp":
        return {"best_epoch": model.best_epoch, "history": model.history,
                "device": str(model.device)}
    return {}


def benchmark_model(
    name: str,
    X_train: sparse.csr_matrix, y_train: np.ndarray,
    X_val: sparse.csr_matrix, y_val: np.ndarray,
    n_classes: int,
    params: dict[str, Any] | None = None,
    progress: ProgressHook | None = None,
    measure_latency: bool = True,
) -> tuple[dict[str, Any], np.ndarray | None]:
    """Fit one model and return its result row and per-class validation F1.

    ``params`` defaults to the baseline settings in ``config.BASELINE_PARAMS``.
    """
    spec = MODELS[name]
    set_seed(config.RANDOM_SEED)
    logger.info("=== %s ===", name)
    params = config.BASELINE_PARAMS.get(name, {}) if params is None else params
    model = spec.build(n_classes, params)

    gpu_peak_mb = None
    try:
        import torch

        if name == "mlp" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        torch = None  # type: ignore[assignment]

    with PeakMemorySampler() as memory:
        start = time.perf_counter()
        spec.fit(model, X_train, y_train, X_val, y_val, params=params, progress=progress)
        train_seconds = time.perf_counter() - start

    if name == "mlp" and torch is not None and torch.cuda.is_available():
        gpu_peak_mb = torch.cuda.max_memory_allocated() / 1024**2

    start = time.perf_counter()
    proba = full_width_proba(model, X_val, n_classes)
    batch_seconds = time.perf_counter() - start

    result: dict[str, Any] = {
        "model": name,
        **compute_metrics(y_val, proba),
        "train_seconds": train_seconds,
        "val_rows_per_second": X_val.shape[0] / batch_seconds,
        **(measure_latency_ms(
            lambda X: full_width_proba(model, X, n_classes), X_val,
            config.LATENCY_SAMPLES, config.RANDOM_SEED) if measure_latency else {}),
        "model_size_mb": spec.size_bytes(model) / 1024**2,
        "train_peak_ram_increase_mb": memory.peak_increase_mb,
        "train_peak_gpu_mb": gpu_peak_mb,
        "details": extra_details(name, model),
    }
    logger.info(
        "%s | top1 %.4f | top3 %.4f | macroF1 %.4f | train %.1fs | size %.1f MB",
        name, result["top1_accuracy"], result["top3_accuracy"], result["macro_f1"],
        train_seconds, result["model_size_mb"],
    )
    return result, per_class_f1(y_val, proba)


def subsample(X: sparse.csr_matrix, y: np.ndarray, n: int, seed: int
              ) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Random row subset for smoke runs (keeps at least one row per class if possible)."""
    if n >= X.shape[0]:
        return X, y
    rng = np.random.default_rng(seed)
    first_of_class = np.unique(y, return_index=True)[1]
    rest = np.setdiff1d(np.arange(len(y)), first_of_class)
    extra = rng.choice(rest, size=max(0, n - len(first_of_class)), replace=False)
    rows = np.sort(np.concatenate([first_of_class, extra]))
    return X[rows], y[rows]


def run_benchmark(model_names: list[str], max_train_rows: int | None) -> pd.DataFrame:
    """Train and score every requested model; save results to ml/reports/baseline/."""
    X_train, y_train, _ = load_processed("train")
    X_val, y_val, _ = load_processed("val")
    classes = json.loads(config.LABEL_MAPPING_PATH.read_text(encoding="utf-8"))["classes"]
    n_classes = len(classes)

    X_train = X_train.astype(np.float32)
    X_val = X_val.astype(np.float32)
    if max_train_rows:
        X_train, y_train = subsample(X_train, y_train, max_train_rows, config.RANDOM_SEED)
    logger.info("train %s | val %s | classes %d", X_train.shape, X_val.shape, n_classes)

    out_dir = config.BASELINE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "baseline_results.json"
    previous = (json.loads(results_path.read_text(encoding="utf-8"))
                if results_path.exists() else {})
    per_class_path = out_dir / "per_class_f1_val.csv"
    per_class = (pd.read_csv(per_class_path, index_col=0)
                 if per_class_path.exists() else pd.DataFrame(index=classes))

    run_info = {"train_rows": int(X_train.shape[0]), "val_rows": int(X_val.shape[0]),
                "n_features": int(X_train.shape[1]), "n_classes": n_classes,
                "smoke_run": bool(max_train_rows)}
    for name in model_names:
        try:
            result, f1 = benchmark_model(name, X_train, y_train, X_val, y_val, n_classes)
            per_class[name] = f1
        except MemoryError as exc:
            logger.error("%s ran out of memory: %s", name, exc)
            result = {"model": name, "error": f"MemoryError: {exc}"}
        result["run_info"] = run_info
        result["params"] = config.BASELINE_PARAMS.get(name, {})
        previous[name] = result
        # Save after every model so a later failure does not lose earlier results.
        results_path.write_text(json.dumps(previous, indent=2, default=float), encoding="utf-8")
        per_class.to_csv(per_class_path)

    table = pd.DataFrame(
        [{k: v for k, v in r.items() if k not in ("details", "params", "run_info")}
         for r in previous.values()]
    ).set_index("model")
    table.to_csv(out_dir / "baseline_comparison.csv")
    return table


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 4 baseline benchmark")
    parser.add_argument("--models", nargs="+", default=list(MODELS),
                        choices=list(MODELS), help="Models to train (default: all)")
    parser.add_argument("--max-train-rows", type=int, default=None,
                        help="Subsample training rows for a quick smoke run")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    table = run_benchmark(args.models, args.max_train_rows)
    columns = ["top1_accuracy", "top3_accuracy", "macro_f1", "log_loss", "ece",
               "train_seconds", "latency_ms_p50", "model_size_mb"]
    shown = [c for c in columns if c in table.columns]
    with pd.option_context("display.width", 200, "display.precision", 4):
        logger.info("\n%s", table[shown].sort_values("macro_f1", ascending=False))


if __name__ == "__main__":
    main()
