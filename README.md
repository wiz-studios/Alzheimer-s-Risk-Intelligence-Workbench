# Alzheimer Risk Prediction - Part B Practical

This folder contains the practical system for Part B. It is separate from the report/documentation.

This is the browser-upload-safe deploy-ready web version for Streamlit Cloud. Read `DEPLOY_STREAMLIT_CLOUD.md` and `BROWSER_UPLOAD_NOTE.md` before uploading to GitHub.

## Current Scope

- Predict Alzheimer/dementia risk probability, not confirmed diagnosis.
- Support multiple CSV datasets named `data1.csv`, `data2.csv`, and `data3.csv`.
- Train and compare Random Forest, XGBoost, and KNN.
- Produce real evaluation metrics: accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrix.
- Provide a Streamlit UI for non-Python users with holdout-row selection, manual/editable input, validation, model charts, ROC/PR/calibration curves, calibration comparison, feature importance, optional SHAP explanations, uncertainty notes, prediction history, fairness checks, and confusion matrix display.

## Folder Structure

```text
part_b_practical/
  app.py
  run_app.bat
  CLIENT_RUN_GUIDE.md
  VERSION.txt
  requirements.txt
  data/
    raw/
      data1.csv
      data2.csv
      data3.csv
    processed/
  models/
  results/
  scripts/
    make_sample_data.py
  src/
    config.py
    data_loader.py
    evaluate.py
    predict.py
    preprocess.py
    train_models.py
```

## Expected Dataset Format

Each CSV should include patient/risk-factor columns and one target column.

Default target column:

```text
target
```

The target should be binary:

```text
0 = low/no Alzheimer risk
1 = high Alzheimer risk
```

If a dataset uses another target name, update `TARGET_COLUMN` in `src/config.py`.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Prepare Real Public Datasets

```powershell
python scripts\prepare_real_data.py
python -m src.train_models --dataset data1.csv
```

The prepared files are:

```text
data1.csv = Kaggle Alzheimer's Prediction Dataset (Global)
data2.csv = OASIS-1 demographic and clinical data
data3.csv = UCI DARWIN handwriting Alzheimer classification data
```

Read `data/source_notes.md` before writing the report because the datasets have different limitations.

## Train All Datasets

```powershell
python -m src.train_models --dataset data1.csv
python -m src.train_models --dataset data2.csv
python -m src.train_models --dataset data3.csv
```

Run the UI:

```powershell
streamlit run app.py
```

Or double-click:

```text
run_app.bat
```

## Temporary Pipeline Test

This creates synthetic development data only. It is not a replacement for real results.

```powershell
python scripts\make_sample_data.py
python -m src.train_models --dataset data1.csv
```

## Version 2 Status

- Real datasets are prepared.
- Models are trained.
- Metrics are saved in `results/`.
- UI supports dataset/model selection, manual input editing, risk output, charts, confusion matrix, and source notes.
- The remaining work is report/documentation integration and any supervisor-requested dataset replacement.

## Version 3 Status

- Dataset-specific metadata is configured in `src/config.py`.
- Saved estimators are full sklearn pipelines with preprocessing and classifier steps.
- Input rows are validated and aligned before prediction.
- Model metadata files are saved for reproducibility.
- ROC and precision-recall curve artifacts are included in the metrics JSON.
- Calibration artifacts and Brier score are included in the metrics JSON.
- Lightweight subgroup fairness metrics are generated where suitable subgroup columns exist.
- The UI includes multi-mode model recommendation, risk gauge, patient summary cards, explainability, prediction history, fairness checks, and downloads.

## Final Version 4 Status

- Optional SHAP explanations are available for supported tree models after running a prediction.
- Prediction output includes uncertainty level and explanation.
- Model Results includes calibration comparison across all models.
- This is the final practical package unless the client requests a specific dataset or visual change.

## Version 5 Dataset Requirement Fix

- Prepared total rows now equal exactly `10,000`.
- `data1.csv` is a stratified sample of `9,591` rows from the Kaggle Global Alzheimer's Prediction Dataset.
- `data2.csv` remains `235` rows from OASIS-1.
- `data3.csv` remains `174` rows from UCI DARWIN.
- Aggregate training rows equal exactly `8,000`.
- Aggregate testing rows equal exactly `2,000`.
- The system still uses three different sources and is not Kaggle-only.

## Guided UI Redesign

- Replaced the earlier technical tab layout with a task-led decision-support workflow.
- Main pages are now `Home`, `Assess Risk`, `Understand Prediction`, `Evaluate Models`, `Trust & Transparency`, and `About Data`.
- Prediction and interpretation are the primary user journey.
- Existing v5 functionality is preserved, including holdout/manual prediction, calibration, Brier score, ROC/PR curves, SHAP, uncertainty, fairness reporting, metadata, exports, and dataset-source notes.
- Expanded the interface into a larger workbench-style experience with a command-center landing area, page-level banners, status strips, workflow nodes, model leaderboard framing, stronger typography, and responsive layout behavior.
