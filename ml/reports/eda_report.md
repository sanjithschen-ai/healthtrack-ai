# EDA Data Quality Report — HealthTrack AI

Source: `ml/notebooks/01_eda.ipynb`, values from `ml/reports/eda_summary.json`
(dataset SHA-256 `8de90603…a0c21320`). All figures below are measured, not assumed.

## 1. Structure and integrity

| Check | Result | Implication |
|---|---|---|
| Dimensions | 246,945 rows × 377 symptoms, 773 diseases | Matches the author's published figures |
| Missing values / invalid entries | None; every feature is 0 or 1 | No imputation needed |
| Rows with no symptoms | 0 (min 1 symptom per row) | No invalid rows to remove |
| Label text issues | No whitespace, case or encoding problems | Labels can be used as-is |
| Symptom-name issues | 1 column name ends in a `.1`-style suffix | Inspect before deciding (see §6) |
| Memory | 89 MB as dense `uint8`; 7.2 MB as CSR sparse | Both fit easily in RAM and VRAM |

## 2. Duplicates and conflicting labels

- **169,888 unique symptom patterns** across 246,945 rows; **49.1% of rows share their pattern with another row**.
- 57,298 rows are exact duplicates (same pattern and same disease).
- **12,634 patterns map to more than one disease** (up to 26), covering 39,728 rows (16.1%).
- **Accuracy ceiling** (the best any model could do, even one that memorises every pattern):
  **top-1 91.6% · top-3 98.6% · top-5 99.6%**.

**Interpretation.** Identical inputs with different labels are real, irreducible ambiguity in this
dataset. Top-1 accuracy cannot reach 100%, while top-3 nearly can, which supports the app's
top-three design. A reported top-1 accuracy above ~92% would indicate leakage or a bug.

**Decisions.**
- **Keep duplicates.** They encode how often each pattern occurs with each disease, which is the
  information a calibrated probability needs. Removing them would distort class priors and
  confidence scores.
- **Keep conflicting rows.** They are the source of genuine uncertainty, not errors to clean.
- **Split by pattern group.** With half the rows sharing a pattern, a random split would put
  identical inputs in train and test and inflate scores. All rows with the same pattern (whatever
  their label) must land in the same split.

## 3. Class distribution and rare classes

- Rows per class: min 1 · median 168 · mean 319.5 · max 1,219 (cystitis). Imbalance ratio 1,219:1.
- 19 classes have a single row (including typhoid fever); 73 have fewer than 7; 166 fewer than 20.
- **75 classes have fewer than 3 distinct symptom patterns**; 46 have exactly one.

**Interpretation.** Under a grouped split, a class needs at least 3 distinct patterns to appear in
train, validation and test. Those 75 classes cannot be evaluated, and most have too few examples to
learn from. The extreme imbalance ratio comes almost entirely from these tiny classes; above them the
distribution is moderately imbalanced.

**Decisions.**
- Apply an evidence-based minimum: a class must have **≥ 3 distinct patterns** to be included
  (pending confirmation; see §7). Excluded classes are listed in the processed-data metadata and
  documented as unsupported.
- Handle the remaining imbalance with **class weights** treated as a tuning option (Phase 5), and
  report **macro F1** alongside accuracy. No oversampling: synthetic copies of synthetic binary rows
  add nothing and risk leakage.

## 4. Features

- **49 symptoms never occur** in any row; 0 always occur. 56 occur in fewer than 10 rows.
- Density 1.4%; each row has 1–12 symptoms (mean 5.3, median 5). **Only 13.1% of rows have ≤ 3
  symptoms.**
- No redundant symptom pairs: max |phi| = 0.77, only 2 pairs ≥ 0.5, none ≥ 0.8.

**Decisions.**
- **Remove constant features**, determined on the training split only (expected ≈ 49, possibly a few
  more once rare classes are excluded). The app will treat these symptoms as unknown inputs.
- **Keep rare symptoms**: they are often the most specific clue for a rare disease.
- **No feature merging or dimensionality reduction**: correlations are weak.
- **No scaling**: features are binary, and none of the selected models need it (the MLP takes 0/1
  inputs directly).
- **Store features as sparse CSR** (`.npz`). Models that need dense input convert per batch; the full
  dense matrix (~90 MB) also fits in GPU memory for the MLP.

## 5. How the data was generated

- Each disease uses a small, fixed symptom set: median 7 symptoms (min 2, max 12).
- 144 diseases have a symptom present in 100% of their rows; the median disease's most common symptom
  appears in 80% of its rows.
- Symptoms are shared by a median of 7 diseases (max 135). 40 symptoms belong to a single disease,
  and 2.4% of rows contain one.

**Interpretation.** Rows look like random subsets drawn from each disease's symptom list. The
problem is highly structured, so **simple models (Bernoulli NB, logistic regression) may perform close
to the complex ones**; the baseline comparison in Phase 4 should test this rather than assume it.

**Robustness implication.** Users will typically enter 1–3 symptoms, a range that covers only 13% of
training rows. Expect lower accuracy on short inputs; Phase 7 measures this with symptom masking.
Also, a 0 in this dataset means "not in the generated subset", not "confirmed absent", so the model
cannot distinguish an unreported symptom from an absent one.

## 6. Leakage review

| Risk | Finding | Mitigation |
|---|---|---|
| Duplicate patterns across splits | 49.1% of rows share a pattern | Grouped split by pattern |
| Symptom columns named after a disease | `depression`, `drug abuse`, `lymphedema`, `diaper rash` | Inspect (pending) |
| Single symptoms that perfectly predict a disease | 4 | Inspect (pending); likely the same 4 columns |
| Suffixed column name | 1 column ending `.N` | Inspect whether it duplicates another symptom |

**Resolved after preprocessing** (`preprocessing_report.json`):

- `regurgitation` is a strict subset of `regurgitation.1` (all 2,490 rows also have `.1`), so the two
  were merged with logical OR without information loss.
- The four disease-named columns are **not** label leakage: only 4.3% (`depression`), 6.1%
  (`drug abuse`), 12.2% (`lymphedema`) and 49.7% (`diaper rash`) of rows with the symptom belong to the
  same-named disease, and each appears in about half to two-thirds of that disease's rows. They are kept
  as ordinary symptoms.

**Class filter outcome:** 75 classes (347 rows, 0.14%) were excluded. They include common real-world
conditions such as diabetes, high blood pressure, HIV, dengue fever, typhoid fever and obesity, which
the app therefore cannot suggest. This must be stated in the README and model card.

**Features:** 54 symptoms were removed as constant in the training split (49 never present anywhere,
5 present only in excluded classes or outside the training split), leaving 322.

## 7. Recommended preprocessing strategy (Phase 3)

1. Standardise symptom names (lowercase, trimmed, spaces → `_`) while keeping a mapping to display
   names. Resolve the suffixed column after inspection.
2. Exclude classes with < 3 distinct patterns (pending confirmation).
3. Assign a pattern ID to every row and split **70 / 15 / 15** with stratified grouped splitting
   (`StratifiedGroupKFold`), keeping every pattern in exactly one split. Verify that no pattern
   crosses splits and that every kept class appears in all three.
4. Fit on the training split only: constant-feature removal and label encoding.
5. Save sparse feature matrices, labels, the feature schema, label mapping, excluded classes and split
   statistics to `ml/data/processed/`.
6. Leave the test split untouched until final evaluation.
