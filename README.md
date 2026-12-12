# HealthTrack AI — ML Pipeline

> **Medical disclaimer:** HealthTrack AI is an educational demonstration trained on a
> synthetic dataset. It does not diagnose diseases, prescribe treatment or replace a
> healthcare professional. Model confidence scores are not clinically validated
> probabilities.

Symptom-based condition suggestion: given a set of symptoms, return the top three
candidate conditions with model confidence scores.

_Status: Phase 1 (project setup and dataset acquisition). Sections marked TBD are
filled in as each phase is completed with real results._

## Dataset

- **Source:** [Diseases and Symptoms Dataset](https://www.kaggle.com/datasets/dhivyeshrk/diseases-and-symptoms-dataset) (`dhivyeshrk/diseases-and-symptoms-dataset`)
- **Licence:** TBD — confirm on the Kaggle page before redistribution.
- **Nature:** Reported by mirrors of the dataset as artificially generated. TBD — confirm.
- **Verified figures:** TBD — see `ml/reports/dataset_manifest.json`.

Raw data is not committed to Git; run the download script to reproduce it.

## Installation (Windows 11, PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -m ipykernel install --user --name healthtrack-ai
```

## Reproducing Phase 1

```powershell
python -m ml.src.check_env        # Python, packages, GPU check
python -m ml.src.download_data    # download, copy to ml/data/raw, verify, write manifest
python -m pytest                  # unit tests
```

## Project structure

```text
ml/
├── data/{raw,processed}/   # not committed
├── notebooks/              # EDA and experiments
├── src/                    # reproducible pipeline code
├── artifacts/              # exported model + metadata
├── reports/                # manifest, figures, evaluation reports
└── tests/                  # pytest suite
```

## EDA findings · Preprocessing · Models · Evaluation

TBD — added after each phase, using only measured results.

## Known limitations

TBD — expanded after EDA and robustness testing.

## AI usage disclosure

TBD — to be written by the developer, listing the AI tools used, which components
they assisted with, and what was personally reviewed, modified or verified.
