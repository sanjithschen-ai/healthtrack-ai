# Phase 4 — Baseline Model Comparison

All models were trained on the same training split (172,531 rows, 322 symptoms, 698 diseases)
and scored on the same validation split (37,147 rows). The test split was not used.
Source: `ml/reports/baseline/baseline_results.json`, produced by `python -m ml.src.train`.

## Results (validation)

| Model | Top-1 | Top-3 | Macro F1 | Log loss | ECE | Train (s) | Latency p50 (ms) | Size (MB) |
|---|---|---|---|---|---|---|---|---|
| MLP (PyTorch, GPU) | 0.9182 | **0.9862** | **0.8498** | **0.197** | **0.005** | 53.8 | 1.3 | 1.6 |
| Logistic regression | 0.9161 | 0.9859 | 0.8282 | 0.275 | 0.067 | 116.9 | **0.2** | **0.9** |
| LightGBM | 0.9020 | 0.9789 | 0.7909 | 0.272 | 0.013 | 221.3 | 18.6 | 119.1 |
| Extra Trees | 0.8868 | 0.9739 | 0.7293 | 0.964 | 0.424 | 14.5 | 29.8 | 2,167.0 |
| Bernoulli NB | 0.8930 | 0.9663 | 0.6655 | 0.441 | 0.010 | 2.5 | 5.5 | 3.4 |
| Prior (no symptoms) | 0.0036 | 0.0117 | 0.0000 | 6.062 | 0.002 | 0.1 | 0.1 | 0.0 |

ECE = expected calibration error (gap between stated confidence and actual accuracy; lower is better).

## Findings

1. **Top-3 accuracy is at the data's ceiling.** The EDA estimated that, because identical symptom
   patterns carry different diseases, no model can exceed about 98.6% top-3. The MLP (98.62%) and
   logistic regression (98.59%) are there. Remaining top-3 errors are mostly irreducible ambiguity,
   so tuning should target macro F1 (performance on smaller diseases) and calibration instead.
2. **The MLP leads on every quality metric** and is extremely well calibrated (ECE 0.005), so its
   confidence scores can be shown almost at face value. Its best epoch equalled the 60-epoch limit,
   so it had not finished improving.
3. **Logistic regression is nearly as accurate and the cheapest to serve** (0.2 ms, 0.9 MB). It is
   under-confident (ECE 0.067), consistent with the default regularisation (alpha = 1) shrinking
   its probabilities; alpha is the main tuning target.
4. **Boosting does not pay off here.** LightGBM trails both, needs a 119 MB model and 18.6 ms per
   prediction (about 70,000 trees, one per disease per round), and required a leaf-output cap to
   train at all (without it, validation loss diverged after one round).
5. **Extra Trees is impractical with 698 classes**: every tree node stores a 698-class
   probability vector, giving a 2.2 GB model, 30 ms latency and severe under-confidence (ECE 0.42),
   because capped leaves average many diseases together.
6. **Bernoulli NB's top-1 (89%) hides weak small-disease performance** (macro F1 0.67; wide
   per-class F1 spread). Default Laplace smoothing (alpha = 1) dominates the estimates for
   diseases with few training rows.
7. Simple models are competitive, as the EDA predicted from the data's structure (each disease
   is a fixed list of ~7 symptoms sampled per row).

## Selection for Phase 5

Ranked on validation quality, then efficiency:

- **MLP**: best quality and calibration; small and fast.
- **Logistic regression**: near-best quality, cheapest to deploy, clear tuning target (alpha).
- **LightGBM**: third on quality; tuned with a smaller trial budget because each fit takes ~4 min.

Not taken forward: Extra Trees (size, latency, calibration) and Bernoulli NB (lowest macro F1).
**XGBoost and CatBoost are not added**: they share LightGBM's one-tree-per-class cost, and boosting
already trails the MLP and logistic regression on this data.
**MLflow is not used**: Optuna's SQLite study storage plus the JSON/CSV reports already record every
trial, so it would add a dependency without new information.
