# HealthTrack AI — Symptom Checker

> **Medical disclaimer.** HealthTrack AI is an educational demonstration built for a
> fictional health-tech startup and trained on a **synthetic** dataset. It does not diagnose
> diseases, prescribe treatment or replace a healthcare professional. Confidence scores are
> model outputs, not clinically validated probabilities. If you feel unwell, contact a
> doctor; in an emergency, call your local emergency number.

A patient enters their symptoms and receives up to three conditions that a machine-learning
model associates with them, each with a confidence score, so they can better understand their
symptoms before visiting a healthcare provider.

| Part | Status |
|---|---|
| ML pipeline: data, EDA, training, tuning, evaluation, robustness, inference | Complete |
| Web application: symptom form, results page, saved results | Complete |

## Contents

1. [Quick start](#quick-start)
2. [Using the app](#using-the-app)
3. [Project structure](#project-structure)
4. [Web application design](#web-application-design)
5. [Security](#security)
6. [Dataset](#dataset)
7. [Key findings from the data](#key-findings-from-the-data)
8. [Preprocessing decisions](#preprocessing-decisions)
9. [Model selection](#model-selection)
10. [Evaluation results](#evaluation-results)
11. [Robustness and confidence handling](#robustness-and-confidence-handling)
12. [Using the model (inference)](#using-the-model-inference)
13. [Testing](#testing)
14. [Reproducing the pipeline](#reproducing-the-pipeline)
15. [Known limitations](#known-limitations)
16. [Future improvements](#future-improvements)
17. [AI usage](#ai-usage)

---

## Quick start

The trained model is committed in `ml/artifacts/`, so predictions work straight after cloning:
there's no need to download data or retrain.

```powershell
git clone https://github.com/sanjithschen-ai/healthtrack-ai.git
cd healthtrack-ai
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

python -m app                                    # start the web app
```

Open <http://127.0.0.1:8000> in a browser. Run the tests with `python -m pytest`; try the model
from the command line with `python -m ml.src.inference fever cough fatigue`.

On macOS or Linux, use `python3.12 -m venv .venv` and `source .venv/bin/activate`.
PyTorch is not needed to use the model; it is only used for the MLP experiments (see
[Reproducing the pipeline](#reproducing-the-pipeline)).

> **Windows note.** If Windows App Control / Smart App Control blocks `pip.exe` or other
> launchers inside the virtual environment, run tools through Python instead
> (`python -m pip`, `python -m pytest`, `python -m jupyterlab`). All commands in this README
> use that form.

Optional settings (environment variables): `HEALTHTRACK_PORT` (default 8000),
`HEALTHTRACK_HOST` (default 127.0.0.1), `HEALTHTRACK_DB_PATH` (default `instance/healthtrack.db`)
and `HEALTHTRACK_ARTIFACTS_DIR` (default `ml/artifacts`). Interactive API docs are at
<http://127.0.0.1:8000/docs>.

## Using the app

1. **Enter symptoms.** Type in the box and pick from the suggestions; press Enter or **Add**.
   Each symptom appears as a chip that you can remove. The 322 supported symptoms come from the
   model, so only symptoms it understands can be added.
2. **Check symptoms.** With no symptoms, the form shows *"Please enter at least one symptom"*
   and nothing is sent. Otherwise you get one of two results:
   - **Up to three possible conditions,** each with a confidence bar and an explanation of
     what the confidence means.
   - **"These symptoms are not specific enough…",** when the input doesn't carry enough
     information (see [confidence levels](#robustness-and-confidence-handling)).
3. **Save results.** Add an optional note and save. **Saved results** lists everything saved
   on this computer, newest first, and each entry can be deleted.

If the model can't make a prediction, the page shows *"Unable to predict conditions at this
time"*. If the server can't be reached, it says so.

![Symptom input form](docs/screenshots/symptom-form.png)

![Results for ankle pain, ankle swelling and ankle weakness](docs/screenshots/results.png)

## Project structure

```text
healthtrack-ai/
├── app/
│   ├── main.py               FastAPI app factory: model loading, error handlers, security headers
│   ├── routes.py             HTTP endpoints (thin: validate, call inference/storage, respond)
│   ├── schemas.py            request/response models (Pydantic)
│   ├── storage.py            SQLite store for saved results
│   ├── config.py             settings from environment variables
│   ├── static/               index.html, saved.html, styles.css, api.js, app.js, saved.js
│   └── tests/                API and storage tests
├── ml/
│   ├── data/                 raw/ and processed/ (not committed; recreated by the pipeline)
│   ├── notebooks/            01_eda → 06_robustness: analysis and result review
│   ├── src/
│   │   ├── config.py         every path, setting and decision threshold
│   │   ├── download_data.py  KaggleHub download, checksum, structural verification
│   │   ├── preprocessing.py  cleaning, class filter, grouped stratified split
│   │   ├── train.py          baseline benchmark of all models
│   │   ├── tune.py           Optuna hyperparameter tuning
│   │   ├── evaluate.py       final comparison and single test-set evaluation
│   │   ├── robustness.py     short-input tests, calibration, confidence levels
│   │   ├── calibration.py    temperature scaling by number of symptoms
│   │   ├── export_model.py   trains and saves the final model and its metadata
│   │   ├── inference.py      validated prediction module used by the app
│   │   ├── metrics.py, mlp.py, utils.py, check_env.py
│   ├── artifacts/            final model and metadata (committed, < 1 MB)
│   ├── reports/              JSON/CSV results, Markdown reports, figures
│   └── tests/                ML pipeline and inference tests
├── docs/screenshots/         images used in this README
├── requirements.txt
└── README.md
```

Notebooks are for exploration and for reviewing results. Every result is produced by a script
in `ml/src`, so the whole pipeline can be rerun from the command line.

## Web application design

```text
Browser (HTML + JavaScript) ──JSON──▶ FastAPI routes ──▶ ml/src/inference.py ──▶ model.joblib
                                            │
                                            └──▶ storage.py ──▶ SQLite (instance/healthtrack.db)
```

| Endpoint | Purpose |
|---|---|
| `GET /` and `GET /saved` | The two pages |
| `GET /api/symptoms` | Supported symptoms, for the input suggestions |
| `POST /api/predict` | `{"symptoms": [...]}` → top three conditions, or an explanation |
| `POST /api/results` | Save a result (optional `note`) |
| `GET /api/results`, `GET /api/results/{id}`, `DELETE /api/results/{id}` | List, read and delete saved results |
| `GET /api/health` | Whether the model is loaded |

Key decisions:

- **One prediction module, used everywhere.** The API calls `inference.py`, the same code the
  tests and the command line use, so validation, normalisation and confidence handling can't
  drift between the model and the app.
- **Thin routes, separate layers.** Routes only translate HTTP. Prediction logic lives in
  `inference.py`, persistence in `storage.py`, and settings in `config.py`. `create_app()` is a
  factory, so tests inject a small model and a temporary database.
- **Saved results are recomputed on the server.** The client sends symptoms, never
  predictions, so a saved result always comes from the model and can't be edited by the
  browser.
- **Errors are user-friendly and never leak details:**
  - invalid input → `400` with the brief's message;
  - model failure → `503` with *"Unable to predict conditions at this time"*;
  - anything unexpected → a generic `500`.
  
  The full error is written to the server log.
- **The app still starts if the model is missing or broken.** `/api/health` reports it, and
  predictions return the failure message instead of crashing the server.
- **Security for a local app:**
  - input limits (50 symptoms, 100 characters each, 200-character notes);
  - parameterised SQL;
  - user text inserted with `textContent` only, never as HTML;
  - a strict Content-Security-Policy and other security headers.
  
  There are no secrets to manage, and no authentication or deployment, as the brief does not
  require them.
- **Plain HTML, CSS and JavaScript, served by FastAPI.** No build step or framework: the brief
  asks for a simple UI, and this keeps the whole app in one Python process that is easy to run
  and review.
- **SQLite for saved results.** It ships with Python, needs no server, and keeps data on the
  user's machine. The database file is git-ignored.

## Security

| Area | Measure |
|---|---|
| Input validation | Checked in the browser (for the user), in the API schema (strict types, at most 50 symptoms, 200-character notes, invalid JSON rejected) and in `inference.py` (blank, oversized and unknown input). The server never relies on the browser's checks. |
| Injection | SQLite queries are parameterised. User text is inserted into pages with `textContent` only, never as HTML, and a Content-Security-Policy allows only the app's own scripts. |
| Error handling | Users see short messages; exceptions and stack traces go to the server log only. |
| Data integrity | Saved results are recomputed on the server; predictions sent by the browser are ignored. |
| Secrets | None in the code or the repository. The Kaggle token (needed only to download the data) stays in the user's home folder, and `.env`, `kaggle.json` and database files are git-ignored. |
| Exposure | The server listens on `127.0.0.1` by default, so it is not reachable from other computers. Authentication is out of scope for this brief. |
| Headers | `Content-Security-Policy`, `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`. |

Each of these is covered by a test in `app/tests/test_api.py`, including a forged prediction
and an SQL injection attempt.


## Dataset

| | |
|---|---|
| Source | [Diseases and Symptoms Dataset](https://www.kaggle.com/datasets/dhivyeshrk/diseases-and-symptoms-dataset), `dhivyeshrk/diseases-and-symptoms-dataset`, downloaded with KaggleHub |
| Size (verified) | 246,945 rows · 377 binary symptom columns · 773 diseases |
| File checksum | SHA-256 `8de90603ebada467fc2703db2ee4292856e52d64e94982ef926df22fa0c21320` |
| Nature | Synthetic: rows are generated from disease–symptom lists, not real patient records |
| Licence | **TODO (developer):** confirm on the Kaggle page and state it here. The author's Hugging Face copy of the dataset is MIT-licensed, but the Kaggle licence has not been confirmed. |

Raw data is not committed. `python -m ml.src.download_data` downloads it, records the checksum,
checks the structure against the author's published figures (all three matched), and writes
`ml/reports/dataset_manifest.json`.

## Key findings from the data

Full analysis: `ml/notebooks/01_eda.ipynb` and `ml/reports/eda_report.md`.

- **The data is clean:** no missing values, every cell is 0 or 1, and every row has at least
  one symptom.
- **Duplicates matter:** 49% of rows repeat a symptom pattern found in another row (169,888
  unique patterns in 246,945 rows). A random train/test split would put identical inputs on both
  sides and inflate the scores.
- **Built-in ambiguity:** 12,634 patterns are labelled with more than one disease (up to 26),
  covering 16% of rows. No model can be right on all of them.
- **Very uneven class sizes:** 1 to 1,219 rows per disease (median 168). 75 diseases have
  fewer than 3 distinct symptom patterns.
- **Each disease is a short list of symptoms:** a median of 7 symptoms per disease, and each
  row is a random subset of 1–12 of them (mean 5.3). Only 13% of rows have 3 or fewer symptoms,
  while real users often enter only 1–3.
- **No redundant features**, apart from one duplicated column (`regurgitation` /
  `regurgitation.1`). 49 symptoms never occur at all.

## Preprocessing decisions

Implemented in `ml/src/preprocessing.py` (`ml/reports/preprocessing_report.json`).

| Decision | Reason |
|---|---|
| Merge `regurgitation` and `regurgitation.1` (logical OR) | Same symptom recorded twice; every `regurgitation` row also has `.1`, so nothing is lost |
| Standardise symptom names to snake_case and keep display names | The same function normalises user input at inference time |
| **Exclude 75 diseases with fewer than 3 distinct patterns** (347 rows, 0.14%) | They can't appear in train, validation and test, so they can't be evaluated, and most have too little data to learn from. This includes diabetes, high blood pressure, HIV, dengue and typhoid, which the app therefore can't suggest |
| Keep duplicates and conflicting labels | They carry how often each pattern occurs with each disease, which calibrated probabilities need |
| **Split 70/15/15 by symptom pattern**, stratified by each pattern's majority disease | No pattern appears in more than one split; a repair pass ensures all 698 diseases appear in every split |
| Remove constant features, fitted on the training split only | 54 removed (49 never present, 5 only in excluded or non-training rows), leaving 322 |
| No scaling, no dimensionality reduction | Binary features; none of the chosen models needs them |

Result: 172,531 / 37,147 / 36,920 rows (69.96% / 15.06% / 14.97%), 322 symptoms, 698 diseases,
and no pattern shared between splits. The test split was not used until final evaluation.

## Model selection

### Baseline (validation split)

Five model families from different traditions were trained on identical splits
(`python -m ml.src.train`, `ml/reports/baseline/baseline_report.md`):

| Model | Top-1 | Top-3 | Macro F1 | Log loss | ECE | Latency | Size |
|---|---|---|---|---|---|---|---|
| MLP (PyTorch, 512-256-128) | 0.918 | 0.986 | 0.850 | 0.197 | 0.005 | 1.3 ms | 1.6 MB |
| Logistic regression | 0.916 | 0.986 | 0.828 | 0.275 | 0.067 | 0.2 ms | 0.9 MB |
| LightGBM | 0.902 | 0.979 | 0.791 | 0.272 | 0.013 | 18.6 ms | 119 MB |
| Extra Trees | 0.887 | 0.974 | 0.729 | 0.964 | 0.424 | 29.8 ms | 2,167 MB |
| Bernoulli Naive Bayes | 0.893 | 0.966 | 0.666 | 0.441 | 0.010 | 5.5 ms | 3.4 MB |
| Prior (ignores symptoms) | 0.004 | 0.012 | 0.000 | 6.062 | — | — | — |

ECE = expected calibration error: how far confidence differs from actual accuracy (lower is
better).

- Simple models are competitive, because the data is highly structured.
- **Extra Trees** stores 698 class probabilities in every tree node (2.2 GB, badly calibrated).
- **LightGBM** builds one tree per disease per boosting round. It needed a leaf-output cap to
  train at all: without it, validation loss diverged after the first round.
- **XGBoost and CatBoost** were not added, because they have the same per-class cost as
  LightGBM.
- **MLflow** was not used: Optuna's study database plus the JSON/CSV reports already record
  every experiment.

### Tuning (Optuna, TPE sampler, median pruning, objective = validation macro F1)

`python -m ml.src.tune` (`ml/reports/tuning/`). Macro F1 was the objective because top-3
accuracy was already close to its limit.

| Model | Macro F1 (baseline → tuned) | Notes |
|---|---|---|
| **Logistic regression** | 0.828 → **0.869** | `alpha = 0.028` (weaker regularisation fixed under-confidence), `class_weight = "balanced"` |
| MLP | 0.850 → 0.857 | Best network was much smaller: one hidden layer of 256 units |
| LightGBM | 0.791 → 0.807 | ~15 min per trial; only 3 trials fit in the time budget |

### Final choice: logistic regression

On validation, logistic regression was best on top-1, top-3, macro F1 and log loss, and tied on
calibration with the MLP. It is also the cheapest to serve (0.1 ms per prediction on CPU,
0.9 MB), needs no PyTorch at inference time, and its per-symptom weights make each prediction
explainable.

## Evaluation results

The chosen model was evaluated **once** on the untouched test split
(`python -m ml.src.evaluate`, `ml/reports/final/final_report.md`):

| Metric | Validation | Test |
|---|---|---|
| Top-1 accuracy | 0.925 | 0.925 |
| **Top-3 accuracy** | 0.989 | **0.988** |
| Top-5 accuracy | 0.996 | 0.996 |
| **Macro F1** | 0.869 | **0.880** |
| Weighted F1 | 0.926 | 0.925 |
| Log loss | 0.180 | 0.178 |
| ECE | 0.007 | 0.007 |

- **Validation and test agree,** so tuning did not overfit the validation split.
- **Calibration is excellent for full records:** the reliability curve follows the diagonal.
- **Mistakes are between related conditions:** infectious vs noninfectious gastroenteritis,
  psychotic disorder vs schizophrenia, dry eye vs corneal disorder.
- **Rare diseases are the weak spot:** the median per-disease F1 is 0.94, but 24 diseases
  with 1–9 training rows score F1 = 0 (many still appear in the top 3).
- **Accuracy limit:** in the test split, identical symptoms with different diseases cap top-1
  accuracy at 97.9% and top-3 at 99.9%.

## Robustness and confidence handling

`python -m ml.src.robustness` (`ml/notebooks/06_robustness.ipynb`). All decisions were made
on validation data; the test split only reports results.

**Accuracy depends on how many symptoms are entered** (test, top-3 accuracy):

| Symptoms | 1 | 2 | 3 | 4 | 5 | Full record |
|---|---|---|---|---|---|---|
| Top-3 accuracy | 12.5% | 57.9% | 85.1% | 94.8% | 97.9% | 98.8% |

One symptom is shared by a median of 7 diseases, so it cannot identify a condition. This is a
limit of the information available, not of the model.

- Adding up to 3 unrelated symptoms costs about 1 point of top-3 accuracy.
- Rows that contain a rare symptom reach 100% top-3 accuracy.
- **Training with randomly hidden symptoms was tested and rejected.** It lowered short-input
  top-3 accuracy by 0.6 points instead of improving it. A linear model gives each symptom a
  fixed weight, so shortened training rows mainly change its confidence, not its ranking.

**Calibration by number of symptoms.** The raw model was overconfident on short inputs (with
one symptom: 28% median confidence, 4% top-1 accuracy). One temperature per symptom count
(1, 2, 3, 4+), fitted on validation data, softens the probabilities without changing their
ranking. Calibration error on test dropped from 0.283 to 0.133 (1 symptom), from 0.224 to
0.119 (2) and from 0.103 to 0.059 (3).

**Confidence levels.** The score is the calibrated probability held by the three suggestions
together:

- **Confident (score ≥ 0.64):** results are shown. The cut-off is the lowest score at which at
  least 90% of answered realistic validation inputs (1–5 symptoms) have the true disease in the
  top 3.
- **Insufficient information (score < 0.64):** no results are shown, and the user is asked to
  add symptoms. Below the cut-off, the true disease is in the top 3 only 22% of the time.
- **No low-confidence middle level.** The pipeline also looks for a band where suggestions
  could be shown with a warning, requiring at least 50% top-3 accuracy within the band. No
  band qualified, so showing such suggestions would mislead users. The setting stays in
  `config.py`.

| Test input | Answered | Top-3 accuracy when answered |
|---|---|---|
| 1–5 symptoms (typical app use) | 66% | 89.9% |
| Full records | 99% | 99.2% |
| A single symptom | 16% | — |

## Using the model (inference)

`ml/src/inference.py` is the only interface the web app needs:

```python
from ml.src.inference import SymptomPredictor

predictor = SymptomPredictor.load()                 # load once at startup
result = predictor.predict(["fever", "cough", "fatigue"])
print(result.to_dict())
```

It works in this order:

1. **Validates the input:** it must be a list of text, at most 50 symptoms of up to 100
   characters each.
2. **Normalises names** (`"Sharp Abdominal Pain"` → `sharp_abdominal_pain`).
3. **Removes duplicates.**
4. **Separates recognised from unknown symptoms.**
5. **Calibrates the probabilities and returns the top three** as percentages. Probabilities are
   never renormalised over the top three.

Real outputs from the final model:

```jsonc
// python -m ml.src.inference fever cough fatigue
{
  "status": "ok",
  "predictions": [
    {"condition": "white blood cell disease", "confidence": 76.9},
    {"condition": "chickenpox", "confidence": 1.9},
    {"condition": "aplastic anemia", "confidence": 1.8}
  ],
  "recognised_symptoms": ["fever", "cough", "fatigue"],
  "unknown_symptoms": [],
  "message": null
}

// python -m ml.src.inference "sharp abdominal pain" vomiting nausea fever
{
  "status": "insufficient_information",
  "predictions": [],
  "recognised_symptoms": ["sharp abdominal pain", "vomiting", "nausea", "fever"],
  "unknown_symptoms": [],
  "message": "These symptoms are not specific enough to suggest likely conditions. Try adding more symptoms."
}
```

The first example shows the main limitation of synthetic data. In real life, fever, cough and
fatigue usually point to flu or a cold. But in this dataset, white blood cell disease is the
only disease whose records contain all three symptoms together (34 training rows), so the
model reports what the data says.

| Situation | Behaviour |
|---|---|
| Empty input | `InvalidInputError`: **"Please enter at least one symptom"** |
| Model failure | `PredictionError`: **"Unable to predict conditions at this time"** (details are logged, never shown to the user) |
| Unknown symptom | Reported in `unknown_symptoms`; recognised symptoms are still used |
| Only unknown symptoms | `InvalidInputError`: "None of the entered symptoms are recognised" |
| Duplicates / different casing | Counted once |
| Low score | `status: "insufficient_information"`, with no suggestions |

`predictor.available_symptoms()` lists the 322 supported symptoms for the input form.

## Testing

```powershell
python -m pytest
```

100 tests cover:

| Area | Covered |
|---|---|
| Data | Dataset schema verification |
| Preprocessing | Correctness, column merging, name normalisation |
| Leakage | No pattern shared between splits; every class in every split |
| Metrics | Top-k accuracy, log loss, calibration error, accuracy limit |
| Tuning and robustness | Every search space builds a valid model; input perturbations; masked augmentation that never uses validation or test rows; confidence cut-off selection |
| Calibration | Temperature scaling |
| Inference | Loading and schema mismatch; valid predictions; empty, unknown, duplicate, oversized and wrongly typed input; model failure and invalid probabilities; probability validity and no top-3 renormalisation; top-3 ordering; reproducibility; feature order |
| Web API | Pages and security headers; empty, wrongly typed, oversized and invalid JSON input; unknown symptoms; model failure and missing or corrupt model (safe 503 message); save, list, read and delete; forged predictions ignored; SQL injection attempt stored as plain text |

Inference and API tests build a tiny model and a temporary database, so they don't depend on
the real artifacts. Two extra tests also run the real exported model end to end.

## Reproducing the pipeline

Tested on Windows 11, Python 3.12, AMD Ryzen 7 260, 24 GB RAM and an NVIDIA RTX 5050 Laptop
GPU (8 GB, used only by the MLP baseline and tuning). For GPU training, install PyTorch first:
`python -m pip install torch --index-url https://download.pytorch.org/whl/cu128`.

```powershell
python -m ml.src.check_env        # environment and GPU check
python -m ml.src.download_data    # ~3 MB download, checksum, verification
python -m ml.src.preprocessing    # cleaning, class filter, grouped split    (~15 s)
python -m ml.src.train            # baseline benchmark of all models          (~10 min)
python -m ml.src.tune --models mlp
python -m ml.src.tune --models logistic_regression
python -m ml.src.tune --models lightgbm   #                                 (~2 h total)
python -m ml.src.evaluate         # final comparison + single test evaluation (~3 min)
python -m ml.src.robustness       # robustness, calibration, confidence levels (~6 min)
python -m ml.src.export_model     # trains and saves the final model          (~1 min)
```

Every setting and decision threshold lives in `ml/src/config.py`. Random seeds are fixed (42),
and the exported model is checked by reloading it and comparing its predictions.

Each phase also has a written report:

| Report | Covers |
|---|---|
| `ml/reports/eda_report.md` | Data quality, findings and the preprocessing plan |
| `ml/reports/baseline/baseline_report.md` | Baseline comparison and the models selected for tuning |
| `ml/reports/tuning/tuning_report.md` | Tuning setup, results and best parameters |
| `ml/reports/final/final_report.md` | Final model choice and the single test-set evaluation |
| `ml/reports/robustness/robustness_report.md` | Short inputs, masked training, calibration and confidence levels |

## Known limitations

- **Synthetic data, no clinical validation.** Records come from disease–symptom lists, not
  real patients, so suggestions follow the dataset rather than real-world disease frequency
  (see the fever/cough/fatigue example).
- **Few symptoms, little information.** With 1–2 symptoms the app usually asks for more. When
  it does answer a short input, the true condition is among the three suggestions about 9 times
  in 10, not always.
- **Unreported vs absent.** A symptom the user didn't enter is treated as absent; the dataset
  cannot tell the two apart.
- **Remaining overconfidence.** Calibration reduces, but does not remove, overconfidence on
  very short inputs.
- **Unsupported diseases.** 75 diseases, including diabetes, high blood pressure, HIV, dengue
  and typhoid, were excluded for lack of data.
- **Rare diseases are unreliable:** some with fewer than 10 training rows are never the top
  suggestion.
- **Overlapping conditions** (for example psychotic disorder vs schizophrenia) are often
  confused, as their records share symptoms.

## Future improvements

- Train on real, de-identified clinical data with disease prevalence, age and sex.
- Let users mark symptoms as confirmed absent rather than just not entered.
- Ask follow-up questions that best separate the current top candidates.
- Use a more flexible calibration method than one temperature per symptom count.
- Group related conditions (for example the gastroenteritis pair) when they can't be told
  apart.

## AI usage

### Tools

**Claude** (Anthropic), model Claude Opus 5.5, used through the Claude app as a
pair-programming assistant throughout the project. No other AI tools were used.

### What the AI did

- **Planning:** turned my written specification (phases, models, metrics, constraints, exact
  error messages) into a step-by-step plan, one phase at a time.
- **Code:** drafted the Python modules in `ml/src/` and `app/`, the frontend in `app/static/`,
  the notebooks and the pytest suites. It tested the code on synthetic data shaped like the real
  dataset before handing it over, because it had no access to the real data or my GPU.

### What I did

- **Analysis:** interpreted the results sent back after each run and proposed the next
  decision, with the evidence for it.

- **Documentation:** drafted this README and the phase reports in `ml/reports/`, using the
  numbers from my runs.

- **Wrote the specification** that the whole project followed, including the hardware
  constraints, the medical-safety requirements and the rule that no statistics or results may be
  invented.
- **Ran everything on my own machine** (Windows 11, Python 3.12, RTX 5050):
  - every pipeline script: download, preprocessing, baseline training, about 2 hours of Optuna
    tuning, evaluation, robustness testing and export;
  - every notebook and the full test suite;
  - the web app itself.

  Every number in this README and in the reports comes from these runs, not from the AI.
- **Made the project decisions**, after reviewing the evidence and alternatives the AI laid out:
  - excluding the 75 diseases with fewer than 3 distinct symptom patterns;
  - choosing tuned logistic regression as the final model;
  - adding calibration by number of symptoms with confidence levels, instead of the original
    single cut-off;
  - the plain HTML/JavaScript frontend with FastAPI and SQLite.
- **Checked the outputs and pushed back when something looked wrong.** I ran the model on
  real-looking inputs. When fever, cough and fatigue returned white blood cell disease at 89.8%
  and four abdominal symptoms returned no answer at all, I flagged it and ran a query on the
  training data to find the cause. That led to the calibration and confidence-level redesign.
- **Set up and fixed my environment:**
  - the CUDA build of PyTorch for my GPU;
  - Windows Smart App Control blocking `pip`, `jupyter` and compiled libraries;
  - a breaking change in scikit-learn 1.10 (removed `n_jobs`, deprecated `C`);
  - files that were not replaced correctly when I updated the project.
- **Managed version control:** organised the work into the commit history in this repository.

### Problems found and corrected along the way

The AI's suggestions were not always right first time. These are the cases where the drafted
work was wrong and was corrected after testing or after I ran it:

- **Correlation overflow (EDA):** the first correlation code overflowed on 8-bit counts and
  produced wrong values. This was caught in testing and fixed before I ran it.
- **LightGBM divergence:** LightGBM's default settings diverged on 698 classes (validation loss
  jumped from 4.8 to 34). A leaf-output cap fixed it, and the reason is documented in
  `config.py`.
- **LightGBM memory:** the first tuning search space allowed models large enough to run out of
  memory, so it was narrowed.
- **Accuracy limit:** an early claim that top-3 accuracy had "reached the data's limit" was
  wrong. Once the limit was measured on the test split itself, it was higher, and the reports
  were corrected.
- **Short-input confidence:** the first rule for declining to answer used uncalibrated scores
  that were overconfident on short inputs. It was replaced by calibrated confidence levels
  after my testing.
- **Tests:** several drafted tests had wrong expected values and were fixed. Some code needed
  changes for my newer library versions.

### Responsibility

I understand and can explain the code and the decisions in this repository, and I take
responsibility for the submission. The model is an educational demonstration on synthetic data,
as stated in the disclaimer at the top of this README.
