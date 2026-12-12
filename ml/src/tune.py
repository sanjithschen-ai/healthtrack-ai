"""Hyperparameter tuning with Optuna (Phase 5).

Each selected model gets its own Optuna study (TPE sampler, median pruner)
that maximises validation macro F1. Studies are stored in SQLite, so an
interrupted run resumes where it stopped. The test split is never loaded.

Usage (from the project root):
    python -m ml.src.tune                              # models in config.TUNING_MODELS
    python -m ml.src.tune --models mlp --n-trials 10   # override the budget
"""

from __future__ import annotations

import argparse
import json
import logging
from typing import Any, Callable

import numpy as np
import optuna
import pandas as pd

from ml.src import config
from ml.src.preprocessing import load_processed
from ml.src.train import benchmark_model
from ml.src.utils import setup_logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Search spaces: each returns a full parameter dict for ml.src.train builders
# ---------------------------------------------------------------------------
def space_bernoulli_nb(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "alpha": trial.suggest_float("alpha", 1e-4, 10.0, log=True),
        "fit_prior": trial.suggest_categorical("fit_prior", [True, False]),
    }


def space_logistic_regression(trial: optuna.Trial) -> dict[str, Any]:
    # Solver is fixed to lbfgs: newton-cholesky would build a Hessian over
    # 322 x 698 coefficients (far too large) and saga is much slower here.
    return {
        "alpha": trial.suggest_float("alpha", 1e-4, 10.0, log=True),  # alpha = 1 / C
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        "solver": "lbfgs",
        "max_iter": 500,
        "tol": 1e-4,
    }


def space_lightgbm(trial: optuna.Trial) -> dict[str, Any]:
    # Every boosting round adds 698 trees (one per disease), so model size and
    # memory grow with rounds x leaves. A smoke test with up to 1,000 rounds and
    # 63 leaves ran out of memory; these bounds keep the model deployable
    # (the baseline converged in ~100 rounds at learning rate 0.1).
    return {
        "n_estimators": 400,  # upper bound; early stopping picks the count
        "learning_rate": trial.suggest_float("learning_rate", 0.05, 0.3, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 7, 31, log=True),
        "max_depth": trial.suggest_categorical("max_depth", [-1, 4, 6, 8, 12]),
        "min_child_samples": trial.suggest_int("min_child_samples", 2, 50, log=True),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "subsample_freq": 1,
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 1.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "max_delta_step": trial.suggest_float("max_delta_step", 0.5, 5.0, log=True),
        "early_stopping_rounds": 15,
    }


def space_mlp(trial: optuna.Trial) -> dict[str, Any]:
    n_layers = trial.suggest_int("n_layers", 1, 3)
    first = trial.suggest_categorical("first_width", [256, 512, 1024])
    # Each further layer halves the width, matching the baseline's funnel shape.
    hidden = [max(first // (2 ** i), 64) for i in range(n_layers)]
    return {
        "hidden_dims": hidden,
        "dropout": trial.suggest_float("dropout", 0.0, 0.5),
        "batch_norm": trial.suggest_categorical("batch_norm", [True, False]),
        "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [256, 512, 1024, 2048]),
        "max_epochs": 100,  # baseline hit its 60-epoch limit while still improving
        "early_stopping_patience": 6,
        "lr_scheduler_patience": 2,
        "lr_scheduler_factor": 0.5,
    }


SEARCH_SPACES: dict[str, Callable[[optuna.Trial], dict[str, Any]]] = {
    "bernoulli_nb": space_bernoulli_nb,
    "logistic_regression": space_logistic_regression,
    "lightgbm": space_lightgbm,
    "mlp": space_mlp,
}

# Steps before pruning may start (MLP epochs / LightGBM rounds).
PRUNER_WARMUP: dict[str, int] = {"mlp": 10, "lightgbm": 30}


# ---------------------------------------------------------------------------
# Optimisation
# ---------------------------------------------------------------------------
def make_objective(
    name: str, data: dict[str, Any], n_classes: int
) -> Callable[[optuna.Trial], float]:
    """Objective: train with suggested params and return validation macro F1."""

    def objective(trial: optuna.Trial) -> float:
        params = SEARCH_SPACES[name](trial)

        def progress(step: int, score: float) -> None:
            trial.report(score, step)
            if trial.should_prune():
                raise optuna.TrialPruned()

        result, _ = benchmark_model(
            name, data["X_train"], data["y_train"], data["X_val"], data["y_val"],
            n_classes, params=params, progress=progress, measure_latency=False,
        )
        for key in ("top1_accuracy", "top3_accuracy", "macro_f1", "log_loss", "ece",
                    "train_seconds", "model_size_mb"):
            trial.set_user_attr(key, result[key])
        trial.set_user_attr("params", json.dumps(params))
        return result[config.TUNING_METRIC]

    return objective


def tune_model(
    name: str, data: dict[str, Any], n_classes: int, n_trials: int, timeout_minutes: int
) -> optuna.Study:
    """Run (or resume) one model's study and save its trial history."""
    study = optuna.create_study(
        study_name=f"healthtrack_{name}",
        storage=config.OPTUNA_STORAGE,
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=config.RANDOM_SEED),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=5, n_warmup_steps=PRUNER_WARMUP.get(name, 0)),
    )
    finished = sum(t.state.is_finished() for t in study.trials)
    remaining = max(0, n_trials - finished)
    logger.info("%s: %d trials already done, running up to %d more (timeout %d min)",
                name, finished, remaining, timeout_minutes)
    if remaining:
        study.optimize(
            make_objective(name, data, n_classes),
            n_trials=remaining, timeout=timeout_minutes * 60,
            catch=(MemoryError,), gc_after_trial=True,
        )
    history = study.trials_dataframe(attrs=("number", "value", "state", "params",
                                            "user_attrs", "duration"))
    history.to_csv(config.TUNING_DIR / f"trials_{name}.csv", index=False)
    return study


def summarise(studies: dict[str, optuna.Study]) -> pd.DataFrame:
    """Best trial per model, compared with its baseline."""
    baseline_path = config.BASELINE_DIR / "baseline_results.json"
    baseline = (json.loads(baseline_path.read_text(encoding="utf-8"))
                if baseline_path.exists() else {})
    best_params: dict[str, Any] = {}
    rows = []
    for name, study in studies.items():
        completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if not completed:
            logger.warning("%s: no completed trials", name)
            continue
        best = study.best_trial
        best_params[name] = json.loads(best.user_attrs["params"])
        base = baseline.get(name, {})
        rows.append({
            "model": name,
            "trials_completed": len(completed),
            "trials_pruned": sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials),
            "best_trial": best.number,
            **{f"tuned_{k}": best.user_attrs[k]
               for k in ("macro_f1", "top3_accuracy", "top1_accuracy", "log_loss", "ece",
                         "train_seconds", "model_size_mb")},
            **{f"baseline_{k}": base.get(k, np.nan)
               for k in ("macro_f1", "top3_accuracy", "log_loss", "ece")},
        })
    (config.TUNING_DIR / "best_params.json").write_text(
        json.dumps(best_params, indent=2), encoding="utf-8")
    table = pd.DataFrame(rows).set_index("model")
    table.to_csv(config.TUNING_DIR / "tuned_comparison.csv")
    return table


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 5 hyperparameter tuning")
    parser.add_argument("--models", nargs="+", default=config.TUNING_MODELS,
                        choices=list(SEARCH_SPACES))
    parser.add_argument("--n-trials", type=int, help="Override trials per model")
    parser.add_argument("--timeout-minutes", type=int, help="Override timeout per model")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    args = parse_args()
    config.TUNING_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y_train, _ = load_processed("train")
    X_val, y_val, _ = load_processed("val")
    classes = json.loads(config.LABEL_MAPPING_PATH.read_text(encoding="utf-8"))["classes"]
    data = {"X_train": X_train.astype(np.float32), "y_train": y_train,
            "X_val": X_val.astype(np.float32), "y_val": y_val}

    studies = {}
    for name in args.models:
        budget = config.TUNING_BUDGET[name]
        studies[name] = tune_model(
            name, data, len(classes),
            n_trials=args.n_trials or budget["n_trials"],
            timeout_minutes=args.timeout_minutes or budget["timeout_minutes"],
        )
        logger.info("%s best %s = %.4f with %s", name, config.TUNING_METRIC,
                    studies[name].best_value, studies[name].best_params)

    # Summarise every study in storage, so models tuned in separate runs all appear.
    all_studies = {
        n.removeprefix("healthtrack_"): optuna.load_study(study_name=n, storage=config.OPTUNA_STORAGE)
        for n in optuna.get_all_study_names(storage=config.OPTUNA_STORAGE)
        if n.removeprefix("healthtrack_") in SEARCH_SPACES
    }
    for name, study in all_studies.items():
        if name not in studies:
            study.trials_dataframe(attrs=("number", "value", "state", "params", "user_attrs",
                                          "duration")).to_csv(
                config.TUNING_DIR / f"trials_{name}.csv", index=False)
    table = summarise(all_studies)
    with pd.option_context("display.width", 200, "display.precision", 4):
        logger.info("\n%s", table)


if __name__ == "__main__":
    main()
