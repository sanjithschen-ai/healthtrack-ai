"""Tests that every tuning search space yields parameters its model accepts."""

from __future__ import annotations

import optuna
import pytest

from ml.src.train import MODELS
from ml.src.tune import SEARCH_SPACES


@pytest.mark.parametrize("name", sorted(SEARCH_SPACES))
def test_search_space_builds_model(name: str) -> None:
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    for _ in range(5):  # several random draws per space
        trial = study.ask()
        params = SEARCH_SPACES[name](trial)
        model = MODELS[name].build(10, params)
        assert model is not None
        study.tell(trial, 0.0)


def test_mlp_layers_shrink() -> None:
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=1))
    for _ in range(10):
        params = SEARCH_SPACES["mlp"](study.ask())
        dims = params["hidden_dims"]
        assert all(a >= b for a, b in zip(dims, dims[1:]))
