# Phase 5: Hyperparameter Tuning Report

Produced by `python -m ml.src.tune`; trial histories are in `trials_*.csv`, best parameters are
in `best_params.json`, and charts are in `ml/notebooks/04_hyperparameter_tuning.ipynb`.

## Setup

| Setting | Choice | Reason |
|---|---|---|
| Models | MLP, logistic regression, LightGBM | The three best on baseline validation quality |
| Search | Optuna, TPE sampler (seed 42) | Learns from earlier trials which settings work; reproducible |
| Objective | Validation macro F1 (maximised) | Top-3 accuracy was already close to the data's limit, so it could not separate models; macro F1 rewards performance on small diseases |
| Early stopping of trials | Median pruner: MLP after 10 epochs, LightGBM after 30 rounds | Stops trials that fall below the median of earlier ones, saving time |
| Budget | MLP 30 trials / 45 min; logistic regression 15 / 40 min; LightGBM 10 / 45 min | Set in `config.TUNING_BUDGET`; whichever limit is reached first |
| Test split | Not used | Kept untouched for the final evaluation |

Search spaces:
- **MLP:** 1–3 hidden layers (each halving in width), dropout, batch normalisation, learning
  rate, weight decay, batch size, up to 100 epochs.
- **Logistic regression:** `alpha` (= 1/C) and class weighting. The solver stays at lbfgs: a
  newton-type solver would need a 225,000-coefficient Hessian, and saga is much slower here.
- **LightGBM:** learning rate, leaves, depth, minimum leaf size, row and column sampling, L1/L2
  regularisation and the leaf-output cap. Ranges are bounded because each round adds 698 trees:
  an early test with up to 1,000 rounds and 63 leaves ran out of memory.

## Results (validation)

| Model | Trials (pruned) | Macro F1 | Top-3 | Log loss | ECE |
|---|---|---|---|---|---|
| **Logistic regression** | 15 (0) | 0.828 → **0.869** | 0.9859 → **0.9887** | 0.275 → **0.180** | 0.067 → 0.007 |
| MLP | 30 (18) | 0.850 → 0.857 | 0.9862 → 0.9872 | 0.197 → 0.183 | 0.005 → 0.007 |
| LightGBM | 3 completed | 0.791 → 0.807 | — | — | — |

Best parameters:
- **Logistic regression:** `alpha = 0.0277`, `class_weight = "balanced"`, lbfgs, 500 iterations.
- **MLP:** one hidden layer of 256 units, dropout 0.45, batch normalisation, learning rate
  2.2e-4, weight decay 5.1e-5, batch size 512.

## Findings

- **Logistic regression gained the most.**
  - Weaker regularisation (`alpha` 1.0 → 0.028) fixed its under-confidence: calibration error
    fell from 0.067 to 0.007.
  - Balanced class weights raised macro F1 by giving small diseases more weight.
  - Both very weak and very strong regularisation hurt, so the best `alpha` lies in the middle
    of the searched range.
- **The best MLP is much smaller than the baseline** (one layer instead of three), which fits
  the finding that this data is close to linear. Aggressive pruning (18 of 30 trials) kept the
  search within budget.
- **LightGBM is too expensive for its quality:** about 15 minutes per trial, and still well
  behind after 3 trials. It was not taken further.
- Each model's best result was chosen from many trials scored on the same validation split, so
  these validation scores are slightly optimistic. That is why the final model is scored once on
  the untouched test split.

**Taken to final evaluation:** logistic regression and the MLP (`config.FINAL_CANDIDATES`).
