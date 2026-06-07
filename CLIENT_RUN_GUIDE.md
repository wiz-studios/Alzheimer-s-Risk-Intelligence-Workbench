# Client Run Guide - Part B Practical v5

## What This Version Does

This is a practical machine-learning prototype for Alzheimer/dementia risk classification.

It includes:

- Three data sources.
- Exactly 10,000 prepared rows across `data1.csv`, `data2.csv`, and `data3.csv`.
- Exact aggregate split of 8,000 training rows and 2,000 testing rows.
- Random Forest, XGBoost, KNN, and Hybrid voting models.
- Model metrics: accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrix.
- ROC and precision-recall curve views.
- Calibration curve and Brier score.
- Calibration comparison across all trained models.
- Feature importance for compatible tree models.
- Optional SHAP local explanation for supported tree models.
- Prediction uncertainty level and explanation note.
- Lightweight subgroup fairness/bias checks.
- A guided user interface for selecting data, editing input values, validating input, and predicting risk probability.
- Prediction history and CSV export.

## Start the App

Double-click:

```text
run_app.bat
```

Or run:

```powershell
streamlit run app.py
```

## Main Screens

- `Home`: dataset overview, recommended model, workflow guide, system status cards, class balance chart, and data preview.
- `Assess Risk`: select a holdout/test row or edit values manually, validate input, generate a risk probability, view the risk gauge, uncertainty indicator, interpretation summary, export output, and review session prediction history.
- `Understand Prediction`: inspect local explanation text, optional SHAP visualization for supported tree models, feature importance, and risk-driver guidance.
- `Evaluate Models`: compare metrics, view ROC curves, precision-recall curves, calibration curves, calibration comparison, and confusion matrices.
- `Trust & Transparency`: review metadata, pipeline details, calibration methodology, fairness/subgroup reporting, model parameters, and prototype limitations.
- `About Data`: review dataset descriptions, source notes, target definitions, source files, and dataset limitations.

## Important Limitation

This is an academic prototype. The output is a machine-learning estimate and must not be used as a clinical diagnosis or medical decision.
