# Phase 7: Robustness, Calibration and Confidence Levels

Produced by `python -m ml.src.robustness`; tables and curves are in this folder, and charts are
in `ml/notebooks/06_robustness.ipynb`. Every decision was made on the validation split; the test
split only reports results.

## Why this matters

Training records contain 5.3 symptoms on average, but app users often enter only 1–3. In this
dataset a 0 means "not part of the generated record", so the model cannot tell an
**unreported** symptom from a **confirmed absent** one. Removing symptoms from held-out records
simulates incomplete reporting.

## Accuracy under realistic input (test, final model)

| Scenario | Top-1 | Top-3 |
|---|---|---|
| Full record | 0.925 | 0.988 |
| Keep 1 symptom | 0.040 | 0.125 |
| Keep 2 symptoms | 0.309 | 0.579 |
| Keep 3 symptoms | 0.609 | 0.851 |
| Keep 4 symptoms | 0.792 | 0.948 |
| Keep 5 symptoms | 0.882 | 0.979 |
| Drop 10% / 30% / 50% of symptoms | 0.860 / 0.686 / 0.466 | 0.960 / 0.853 / 0.665 |
| Add 1 / 2 / 3 unrelated symptoms | 0.913 / 0.900 / 0.888 | 0.985 / 0.981 / 0.976 |
| Records with a rare symptom (672) | 0.994 | 1.000 |

- **The number of symptoms dominates.** One symptom is shared by a median of 7 diseases (up to
  135), so it cannot identify a condition. This is a limit of the information, not of the model.
- **Unrelated symptoms do little harm:** three extra symptoms cost about 1 point of top-3
  accuracy.
- **Rare symptoms are highly specific.**

## Training with hidden symptoms: tested and rejected

**Variant tested:** one extra copy of every training row (with at least 2 symptoms) that keeps
only 1–3 of its symptoms. The copies are built from training rows only, giving 344,708 rows in
total.

**Rule, fixed in advance:** adopt the variant if top-3 accuracy on 1–3-symptom validation input
improves by at least 1 point, while full-input macro F1 falls by at most 1 point.

**Result:** short-input top-3 accuracy fell by 0.6 points, so the standard model was kept.

A linear model gives each symptom a fixed weight. Shortened training rows therefore mainly
change how confident it is, not how it ranks diseases.

## Calibration by number of symptoms

The raw model was well calibrated for full records but overconfident on short inputs: with one
symptom, its median confidence was 28% while top-1 accuracy was 4%.

**Method:** one temperature per symptom count, fitted on validation data by minimising log loss.
Probabilities are raised to the power 1/T and renormalised over all 698 diseases, so the
ranking never changes.

| Symptoms | Temperature | Median top-1 confidence (before → after) | Top-1 accuracy | ECE (before → after) |
|---|---|---|---|---|
| 1 | 1.43 | 0.280 → 0.128 | 0.039 | 0.283 → 0.133 |
| 2 | 1.29 | 0.484 → 0.366 | 0.302 | 0.224 → 0.119 |
| 3 | 1.20 | 0.768 → 0.687 | 0.610 | 0.103 → 0.059 |
| 4+ | 1.10 | 0.997 → 0.994 | 0.871 | 0.027 → 0.024 |

(Test split.) Calibration error roughly halves for 1–3 symptoms. A single temperature per
bucket cannot remove all of it; the remainder is documented as a limitation.

## Confidence levels

The score is the calibrated probability held by the three suggestions together.

| Level | Rule | App behaviour |
|---|---|---|
| Confident | score ≥ 0.64 | Show the three suggestions |
| Low confidence | between the cut-offs | Show the suggestions with a warning |
| Insufficient information | below the lower cut-off | Show no suggestions; ask for more symptoms |

How the cut-offs were chosen, on validation inputs with 1–5 symptoms:

- **Confident cut-off:** the lowest score at which at least 90% of answered inputs have the true
  disease in the top 3.
- **Low-confidence cut-off:** the lowest score at which the band below the confident cut-off
  still has the true disease in its top 3 at least half the time.

**No band qualified.** Below 0.64, the true disease is in the top 3 only 22% of the time, so both
cut-offs are 0.64 and the middle level is empty. Showing suggestions that are wrong about four
times out of five, even with a warning, would mislead users. The setting remains in
`config.LOW_CONFIDENCE_TARGET_TOP3_ACCURACY`.

| Test input | Answered | Top-3 accuracy when answered |
|---|---|---|
| 1–5 symptoms (typical app use) | 65.8% | 89.9% |
| Full records | 99.0% | 99.2% |
| A single symptom | 15.5% | — |

Compared with the earlier, uncalibrated cut-off (0.91), the app now answers 66% of realistic
inputs instead of 36%, with about the same top-3 accuracy.

## Input handling

Empty, duplicate, unknown and oversized input is handled in `ml/src/inference.py` and tested in
`ml/tests/test_inference.py` and `app/tests/test_api.py`.

## Limitations carried forward

- Short inputs remain hard: at most about 58% top-3 accuracy with two symptoms.
- Some overconfidence remains on very short inputs after calibration.
- Unreported and absent symptoms cannot be distinguished.
- Suggestions follow the synthetic dataset, not real-world disease frequency. For example,
  fever, cough and fatigue map to white blood cell disease, the only disease whose records
  contain all three.
