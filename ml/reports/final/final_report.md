# Phase 6 — Final Evaluation Report

**Selected model:** logistic regression (lbfgs, `alpha=0.0277`, `class_weight="balanced"`),
trained on the training split (172,531 rows, 322 symptoms, 698 diseases).
Source: `ml/reports/final/`, produced by `python -m ml.src.evaluate`.

## Why logistic regression

Tuned candidates compared on validation (CPU inference):

| Model | Top-1 | Top-3 | Macro F1 | Log loss | ECE | Latency p50 | Size |
|---|---|---|---|---|---|---|---|
| **Logistic regression** | **0.9251** | **0.9887** | **0.8690** | **0.180** | 0.0072 | **0.1 ms** | **0.9 MB** |
| MLP (1 × 256) | 0.9188 | 0.9872 | 0.8568 | 0.183 | 0.0067 | 0.2 ms | 1.0 MB |

Logistic regression is best on top-1, top-3, macro F1 and log loss, ties on calibration, is the
cheapest to serve, needs no PyTorch at inference time, and its per-symptom weights make each
prediction explainable.

## Test-set result (evaluated once)

| Metric | Validation | Test | Test ceiling |
|---|---|---|---|
| Top-1 accuracy | 0.9251 | 0.9252 | 0.9785 |
| Top-3 accuracy | 0.9887 | 0.9882 | 0.9989 |
| Top-5 accuracy | 0.9960 | 0.9961 | 0.9998 |
| Macro F1 | 0.8690 | 0.8799 | |
| Weighted F1 | 0.9257 | 0.9254 | |
| Macro precision / recall | 0.858 / 0.901 | 0.868 / 0.910 | |
| Log loss | 0.180 | 0.178 | |
| ECE | 0.0072 | 0.0070 | |

- **Validation and test agree**, so the tuning did not overfit the validation split.
- **Ceiling.** Computed within the test split from identical-pattern groups. Because the grouped
  split placed the largest, most ambiguous pattern groups mostly in training, the test split is
  dominated by patterns seen once (36,920 rows in 32,498 patterns). For such patterns the
  within-split ceiling is an optimistic upper bound, so the 5.3-point top-1 gap and 1.1-point top-3
  gap are partly irreducible ambiguity and partly model error. (The EDA's full-dataset ceiling of
  91.6% top-1 / 98.6% top-3 described the whole dataset, not this split.)
- **Macro recall exceeds macro precision**, an expected effect of balanced class weights: rare
  diseases are predicted more readily.

## Calibration and confidence

- ECE 0.007 on test. The reliability curve follows the diagonal, with slight over-confidence in
  the 0.3–0.85 confidence range. About 30,000 of 37,000 test predictions have top-1 confidence
  of at least 0.93, and those are almost always correct.
- Correct predictions concentrate near confidence 1.0; wrong predictions spread across 0.2–0.9.
  This separation supports a confidence-based abstention rule (Phase 7).

## Weakest diseases and confusions

- Median per-disease F1 0.941; median top-3 recall 1.0.
- 24 diseases have test F1 = 0 and 33 have F1 < 0.5. All F1 = 0 cases have 1–9 training rows and
  1–9 test rows; several still reach the top 3 for every test case (top-3 recall 1.0).
- The most frequent confusions are clinically related pairs: infectious vs noninfectious
  gastroenteritis, psychotic disorder vs schizophrenia, dry eye of unknown cause vs corneal
  disorder, benign blood in urine vs bladder disorder, acute bronchitis vs COPD, and skin polyp vs
  skin disorder (skin polyp has the lowest recall, 34%).

## Limitations carried forward

- Training records contain 5.3 symptoms on average; real users often enter 1–3. Performance on
  short inputs is measured in Phase 7.
- Rare diseases have too little data for reliable per-disease estimates.
- All results come from a synthetic dataset; they say nothing about clinical accuracy.
