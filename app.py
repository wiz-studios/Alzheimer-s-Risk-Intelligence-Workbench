import json
from datetime import datetime

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from src.config import DATA_RAW_DIR, DATASET_CONFIG, MODEL_INFO, MODELS_DIR, RESULTS_DIR
from src.data_loader import get_target_column, list_available_datasets
from src.inspection import (
    extract_feature_importance,
    local_interpretation_text,
    model_family,
    pipeline_summary,
    shap_available,
    shap_explanation,
)
from src.predict import predict_risk, risk_explanation


st.set_page_config(page_title="Alzheimer's Risk Decision Support", layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:wght@600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] {
        font-family: 'Space Grotesk', sans-serif;
    }
    .stApp {
        background:
            radial-gradient(circle at top left, rgba(10, 92, 110, 0.13), transparent 34rem),
            radial-gradient(circle at 85% 20%, rgba(180, 83, 9, 0.12), transparent 28rem),
            linear-gradient(180deg, #f4f8f7 0%, #eef3f0 44%, #f7f3ea 100%);
    }
    .main .block-container {padding-top: 1.15rem; max-width: 1480px;}
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0e2f36 0%, #143d45 58%, #1e4e4d 100%);
        color: #f7fbf8;
        border-right: 1px solid rgba(255,255,255,0.12);
    }
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] .stMarkdown,
    section[data-testid="stSidebar"] .stCaption,
    section[data-testid="stSidebar"] p {color: #eef8f3 !important;}
    div[data-testid="stTabs"] button {
        border-radius: 999px;
        padding: 0.55rem 1rem;
        font-weight: 700;
    }
    .hero {
        position: relative;
        overflow: hidden;
        border-radius: 32px;
        padding: 2.2rem 2.4rem;
        margin-bottom: 1.15rem;
        color: #09252c;
        background:
            linear-gradient(120deg, rgba(255,255,255,0.92) 0%, rgba(239,248,243,0.86) 50%, rgba(255,244,220,0.84) 100%),
            radial-gradient(circle at 8% 16%, rgba(15,118,110,0.30), transparent 26%),
            radial-gradient(circle at 88% 18%, rgba(217,119,6,0.22), transparent 28%);
        border: 1px solid rgba(20, 83, 88, 0.16);
        box-shadow: 0 24px 70px rgba(15, 48, 56, 0.16);
    }
    .hero:after {
        content: "";
        position: absolute;
        inset: auto -4rem -8rem auto;
        width: 20rem;
        height: 20rem;
        border-radius: 50%;
        background: repeating-linear-gradient(135deg, rgba(15,76,82,0.10) 0 8px, transparent 8px 18px);
    }
    .hero-eyebrow {
        display: inline-flex;
        gap: 0.45rem;
        align-items: center;
        padding: 0.38rem 0.75rem;
        border-radius: 999px;
        background: rgba(14, 47, 54, 0.09);
        color: #0e4c52;
        font-size: 0.78rem;
        font-weight: 800;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 0.75rem;
    }
    .hero h1 {
        font-family: 'Source Serif 4', serif;
        font-size: clamp(2.1rem, 4.2vw, 4.45rem);
        line-height: 0.94;
        max-width: 940px;
        margin-bottom: 0.8rem;
    }
    .hero-subtitle {
        max-width: 900px;
        color: #37545a;
        font-size: 1.08rem;
        line-height: 1.55;
    }
    .hero-metrics {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.85rem;
        margin-top: 1.35rem;
        max-width: 1060px;
    }
    .hero-metric {
        border: 1px solid rgba(14, 76, 82, 0.12);
        border-radius: 18px;
        padding: 0.9rem 1rem;
        background: rgba(255,255,255,0.68);
        backdrop-filter: blur(10px);
    }
    .hero-metric .label {color: #64748b; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em;}
    .hero-metric .value {font-size: 1.42rem; font-weight: 800; color: #0e2f36;}
    .card {
        border: 1px solid rgba(42, 65, 88, 0.14);
        border-radius: 22px;
        padding: 1.12rem 1.18rem;
        background: rgba(255,255,255,0.92);
        box-shadow: 0 16px 44px rgba(36, 54, 78, 0.08);
        min-height: 124px;
    }
    .card-small {
        border: 1px solid rgba(42, 65, 88, 0.12);
        border-radius: 18px;
        padding: 0.85rem 1rem;
        background: #ffffff;
    }
    .page-banner {
        border-radius: 24px;
        padding: 1.25rem 1.35rem;
        margin: 0.35rem 0 1rem 0;
        background: linear-gradient(135deg, rgba(14,47,54,0.95), rgba(24,83,82,0.90));
        color: #f8fafc;
        box-shadow: 0 18px 46px rgba(14,47,54,0.18);
    }
    .page-banner h2 {margin: 0 0 0.3rem 0; color: #ffffff;}
    .page-banner p {margin: 0; color: rgba(248,250,252,0.82);}
    .section-card {
        border: 1px solid rgba(14, 76, 82, 0.12);
        border-radius: 24px;
        padding: 1.2rem;
        background: rgba(255,255,255,0.86);
        box-shadow: 0 14px 38px rgba(15, 48, 56, 0.07);
        margin-bottom: 1rem;
    }
    .command-strip {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.85rem;
        margin: 0.4rem 0 1rem 0;
    }
    .command-item {
        border-radius: 18px;
        padding: 0.95rem 1rem;
        background: #0f343b;
        color: white;
        border: 1px solid rgba(255,255,255,0.14);
    }
    .command-item b {display:block; font-size: 0.98rem; margin-bottom: 0.15rem;}
    .command-item span {color: rgba(255,255,255,0.70); font-size: 0.85rem;}
    .workflow-map {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.75rem;
        margin: 0.75rem 0 0.25rem 0;
    }
    .workflow-node {
        min-height: 130px;
        border-radius: 20px;
        padding: 1rem;
        background: linear-gradient(180deg, #ffffff, #f5faf8);
        border: 1px solid rgba(15,76,82,0.14);
        box-shadow: 0 12px 34px rgba(15, 48, 56, 0.07);
    }
    .workflow-node .num {
        width: 2rem;
        height: 2rem;
        border-radius: 999px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        background: #0f766e;
        color: white;
        font-weight: 800;
        margin-bottom: 0.6rem;
    }
    .workflow-node b {display:block; color:#0e2f36; margin-bottom:0.35rem;}
    .workflow-node span {color:#667085; font-size:0.88rem;}
    .badge-row {display:flex; gap:0.55rem; flex-wrap:wrap; margin-top:0.8rem;}
    .badge {
        border-radius: 999px;
        padding: 0.42rem 0.72rem;
        background: rgba(15,118,110,0.10);
        color: #0f5f5a;
        font-size: 0.82rem;
        font-weight: 700;
    }
    .leader-card {
        border-radius: 24px;
        padding: 1.25rem;
        color: white;
        background:
            radial-gradient(circle at 90% 12%, rgba(255,255,255,0.23), transparent 22%),
            linear-gradient(135deg, #0e2f36, #0f766e);
        box-shadow: 0 18px 48px rgba(15, 48, 56, 0.18);
    }
    .leader-card h3 {color:white; margin-bottom:0.25rem;}
    .leader-card .big {font-size:2.1rem; font-weight:900;}
    .status-ok {color: #0f766e; font-weight: 700;}
    .status-warn {color: #b45309; font-weight: 700;}
    .muted {color: #667085; font-size: 0.92rem;}
    .step {
        border-left: 4px solid #2f6f73;
        padding: 0.6rem 0.85rem;
        background: #f5faf8;
        border-radius: 10px;
        margin-bottom: 0.55rem;
    }
    .risk-low {border-left: 8px solid #16a34a;}
    .risk-mid {border-left: 8px solid #d97706;}
    .risk-high {border-left: 8px solid #dc2626;}
    @media (max-width: 900px) {
        .hero {padding: 1.4rem;}
        .hero-metrics,
        .command-strip,
        .workflow-map {
            grid-template-columns: 1fr;
        }
        .hero h1 {font-size: 2.35rem;}
    }
    </style>
    """,
    unsafe_allow_html=True,
)


REQUIRED_METRIC_KEYS = {
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "roc_auc",
    "average_precision",
    "brier_score",
    "confusion_matrix",
}


def dataset_label(filename: str) -> str:
    return DATASET_CONFIG.get(filename, {}).get("label", filename)


def model_key_from_filename(dataset_name: str, model_filename: str) -> str:
    prefix = f"{dataset_name.replace('.csv', '')}_"
    return model_filename.replace(prefix, "").replace(".joblib", "")


def load_json(path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        st.error(f"Invalid JSON file: {path.name}")
        return {}


def load_metrics(dataset_name: str) -> dict:
    metrics = load_json(RESULTS_DIR / f"{dataset_name.replace('.csv', '')}_metrics.json")
    return {name: values for name, values in metrics.items() if REQUIRED_METRIC_KEYS.issubset(values.keys())}


def load_metadata(dataset_name: str) -> dict:
    return load_json(RESULTS_DIR / f"{dataset_name.replace('.csv', '')}_model_metadata.json")


def metrics_table(metrics: dict) -> pd.DataFrame:
    rows = []
    for model_name, values in metrics.items():
        rows.append(
            {
                "model": model_name,
                "accuracy": values["accuracy"],
                "precision": values["precision"],
                "recall": values["recall"],
                "f1_score": values["f1_score"],
                "roc_auc": values["roc_auc"],
                "average_precision": values["average_precision"],
                "brier_score": values["brier_score"],
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("roc_auc", ascending=False).set_index("model")


def recommended_model(metrics: dict, purpose: str = "overall") -> str | None:
    if not metrics:
        return None
    if purpose == "sensitivity":
        return max(metrics, key=lambda name: metrics[name]["recall"])
    if purpose == "precision":
        return max(metrics, key=lambda name: metrics[name]["precision"])
    if purpose == "calibration":
        return min(metrics, key=lambda name: metrics[name].get("brier_score", 1))
    if purpose == "balanced":
        return max(
            metrics,
            key=lambda name: (
                metrics[name]["roc_auc"]
                + metrics[name]["f1_score"]
                + metrics[name]["recall"]
                + metrics[name]["precision"]
            )
            / 4,
        )
    return max(metrics, key=lambda name: metrics[name]["roc_auc"])


def render_card(title: str, value: str, note: str = "", status: str | None = None) -> None:
    status_html = f"<div class='{status}'>{value}</div>" if status else f"<b>{value}</b>"
    st.markdown(
        f"""
        <div class="card">
          <div class="muted">{title}</div>
          <div style="font-size:1.4rem; margin-top:0.2rem;">{status_html}</div>
          <div class="muted" style="margin-top:0.35rem;">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_banner(title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="page-banner">
          <h2>{title}</h2>
          <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_command_strip(items: list[tuple[str, str]]) -> None:
    html = "<div class='command-strip'>"
    for title, note in items:
        html += f"<div class='command-item'><b>{title}</b><span>{note}</span></div>"
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def render_workflow_map() -> None:
    steps = [
        ("1", "Prepare Context", "Select dataset, goal, and model before inference."),
        ("2", "Assess Risk", "Use holdout cases or edited inputs to estimate probability."),
        ("3", "Explain Output", "Review uncertainty, drivers, feature importance, and SHAP."),
        ("4", "Audit Evidence", "Check metrics, calibration, fairness, and metadata."),
    ]
    html = "<div class='workflow-map'>"
    for number, title, note in steps:
        html += (
            f"<div class='workflow-node'><div class='num'>{number}</div>"
            f"<b>{title}</b><span>{note}</span></div>"
        )
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def validate_and_align_input(input_row: pd.DataFrame, feature_template: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in feature_template.columns if column not in input_row.columns]
    extra = [column for column in input_row.columns if column not in feature_template.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing[:8])}")
    if extra:
        input_row = input_row.drop(columns=extra)

    input_row = input_row[feature_template.columns].copy()
    for column, dtype in feature_template.dtypes.items():
        if pd.api.types.is_numeric_dtype(dtype):
            input_row[column] = pd.to_numeric(input_row[column], errors="raise")
        else:
            input_row[column] = input_row[column].astype("string")

    if "Age" in input_row.columns:
        age = float(input_row["Age"].iloc[0])
        if age < 0 or age > 120:
            raise ValueError("Age must be between 0 and 120.")
    if "BMI" in input_row.columns:
        bmi = float(input_row["BMI"].iloc[0])
        if bmi < 10 or bmi > 80:
            raise ValueError("BMI must be between 10 and 80.")
    if "Cognitive Test Score" in input_row.columns:
        score = float(input_row["Cognitive Test Score"].iloc[0])
        if score < 0 or score > 100:
            raise ValueError("Cognitive Test Score must be between 0 and 100.")

    return input_row


def build_manual_input(features: pd.DataFrame, base_index: int) -> pd.DataFrame:
    return st.data_editor(features.loc[[base_index]].copy(), num_rows="fixed", width="stretch", key="manual_input")


def patient_summary(input_row: pd.DataFrame) -> None:
    preferred = [
        "Age",
        "Gender",
        "BMI",
        "Cognitive Test Score",
        "MMSE",
        "CDR",
        "Diabetes",
        "Hypertension",
        "Family History of Alzheimer’s",
    ]
    columns = [column for column in preferred if column in input_row.columns] or list(input_row.columns[:6])
    st.markdown("#### Input summary")
    cards = st.columns(min(4, len(columns)))
    for index, column in enumerate(columns[:8]):
        with cards[index % len(cards)]:
            st.markdown(
                f"<div class='card-small'><span class='muted'>{column}</span><br><b>{input_row[column].iloc[0]}</b></div>",
                unsafe_allow_html=True,
            )


def risk_visual(probability: float) -> None:
    percent = probability * 100
    st.progress(min(max(probability, 0), 1), text=f"Model-estimated probability: {percent:.2f}%")
    if probability < 0.33:
        st.success("Low model-estimated probability")
    elif probability < 0.66:
        st.warning("Moderate model-estimated probability")
    else:
        st.error("Elevated model-estimated probability")


def chart_metric(table: pd.DataFrame, metric: str):
    chart_data = table.reset_index().sort_values(metric, ascending=False)
    return (
        alt.Chart(chart_data)
        .mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8)
        .encode(
            x=alt.X("model:N", sort="-y", title="Model"),
            y=alt.Y(f"{metric}:Q", title=metric.replace("_", " ").title()),
            color=alt.Color("model:N", legend=None),
            tooltip=["model", alt.Tooltip(f"{metric}:Q", format=".3f")],
        )
        .properties(height=320)
    )


def roc_chart(metrics: dict, model_name: str):
    curve = metrics.get(model_name, {}).get("roc_curve")
    if not curve:
        return None
    df = pd.DataFrame({"False Positive Rate": curve["fpr"], "True Positive Rate": curve["tpr"]})
    baseline = pd.DataFrame({"False Positive Rate": [0, 1], "True Positive Rate": [0, 1]})
    roc = alt.Chart(df).mark_line(size=3, color="#2f6f73").encode(x="False Positive Rate", y="True Positive Rate")
    base = alt.Chart(baseline).mark_line(strokeDash=[5, 5], color="gray").encode(
        x="False Positive Rate", y="True Positive Rate"
    )
    return (roc + base).properties(height=320)


def pr_chart(metrics: dict, model_name: str):
    curve = metrics.get(model_name, {}).get("precision_recall_curve")
    if not curve:
        return None
    df = pd.DataFrame({"Recall": curve["recall"], "Precision": curve["precision"]})
    return alt.Chart(df).mark_line(size=3, color="#2563eb").encode(x="Recall", y="Precision").properties(height=320)


def calibration_chart(metrics: dict, model_name: str):
    curve = metrics.get(model_name, {}).get("calibration_curve")
    if not curve:
        return None
    df = pd.DataFrame(
        {
            "Predicted Probability": curve["predicted_probability"],
            "Observed Frequency": curve["observed_frequency"],
        }
    )
    baseline = pd.DataFrame({"Predicted Probability": [0, 1], "Observed Frequency": [0, 1]})
    line = alt.Chart(df).mark_line(point=True, size=3, color="#0f766e").encode(
        x="Predicted Probability",
        y="Observed Frequency",
        tooltip=[
            alt.Tooltip("Predicted Probability:Q", format=".3f"),
            alt.Tooltip("Observed Frequency:Q", format=".3f"),
        ],
    )
    base = alt.Chart(baseline).mark_line(strokeDash=[5, 5], color="gray").encode(
        x="Predicted Probability", y="Observed Frequency"
    )
    return (line + base).properties(height=320)


def calibration_comparison_chart(metrics: dict):
    rows = []
    for name, values in metrics.items():
        curve = values.get("calibration_curve", {})
        rows.extend(
            {"model": name, "Predicted Probability": pred, "Observed Frequency": obs}
            for pred, obs in zip(curve.get("predicted_probability", []), curve.get("observed_frequency", []))
        )
    if not rows:
        return None
    df = pd.DataFrame(rows)
    baseline = pd.DataFrame({"Predicted Probability": [0, 1], "Observed Frequency": [0, 1]})
    curves = alt.Chart(df).mark_line(point=True).encode(
        x="Predicted Probability",
        y="Observed Frequency",
        color="model:N",
        tooltip=[
            "model",
            alt.Tooltip("Predicted Probability:Q", format=".3f"),
            alt.Tooltip("Observed Frequency:Q", format=".3f"),
        ],
    )
    base = alt.Chart(baseline).mark_line(strokeDash=[5, 5], color="gray").encode(
        x="Predicted Probability", y="Observed Frequency"
    )
    return (curves + base).properties(height=360)


def normalized_confusion_matrix(metrics: dict, model_name: str) -> pd.DataFrame:
    cm = pd.DataFrame(
        metrics[model_name]["confusion_matrix"],
        index=["Actual 0", "Actual 1"],
        columns=["Predicted 0", "Predicted 1"],
    )
    return cm.div(cm.sum(axis=1), axis=0).fillna(0)


def add_prediction_history(dataset_name: str, model_name: str, prediction: pd.DataFrame) -> None:
    if "prediction_history" not in st.session_state:
        st.session_state.prediction_history = []
    st.session_state.prediction_history.append(
        {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "dataset": dataset_name,
            "model": model_name,
            "risk_percent": float(prediction.loc[0, "risk_percent"]),
            "risk_level": prediction.loc[0, "risk_level"],
        }
    )


def holdout_options(features: pd.DataFrame, model_meta: dict) -> list[int]:
    indices = model_meta.get("holdout_indices") or []
    valid = [int(index) for index in indices if int(index) in features.index]
    return valid if valid else list(features.index)


def render_workflow() -> None:
    st.markdown(
        """
        <div class="step"><b>1. Select context</b><br><span class="muted">Choose dataset, recommendation goal, and model.</span></div>
        <div class="step"><b>2. Assess risk</b><br><span class="muted">Use a holdout row or edit values manually, then run prediction.</span></div>
        <div class="step"><b>3. Interpret result</b><br><span class="muted">Review risk drivers, uncertainty, feature importance, and SHAP where available.</span></div>
        <div class="step"><b>4. Validate trust</b><br><span class="muted">Check metrics, calibration, metadata, fairness, and limitations.</span></div>
        """,
        unsafe_allow_html=True,
    )


datasets = list_available_datasets()
if not datasets:
    st.warning("No datasets found. Add data1.csv, data2.csv, and data3.csv to data/raw.")
    st.stop()

st.sidebar.header("Setup")
selected_dataset = st.sidebar.selectbox(
    "Dataset",
    datasets,
    format_func=lambda name: f"{name} - {dataset_label(name)}",
)

target_column = get_target_column(selected_dataset)
df = pd.read_csv(DATA_RAW_DIR / selected_dataset)
if target_column not in df.columns:
    st.error(f"Target column `{target_column}` is missing from {selected_dataset}.")
    st.stop()

features = df.drop(columns=[target_column])
metrics = load_metrics(selected_dataset)
metadata = load_metadata(selected_dataset)
table = metrics_table(metrics)

recommendation_mode = st.sidebar.selectbox(
    "Recommendation goal",
    ["overall", "balanced", "sensitivity", "precision", "calibration"],
    format_func=lambda value: {
        "overall": "Best overall ROC-AUC",
        "balanced": "Balanced metrics",
        "sensitivity": "Best sensitivity/recall",
        "precision": "Best precision",
        "calibration": "Best calibrated probability",
    }[value],
)
recommended = recommended_model(metrics, recommendation_mode)

model_files = sorted(MODELS_DIR.glob(f"{selected_dataset.replace('.csv', '')}_*.joblib"))
if not model_files:
    st.warning("No trained models found for this dataset. Run training first.")
    st.code(f"python -m src.train_models --dataset {selected_dataset}", language="powershell")
    st.stop()

model_names = [path.name for path in model_files]
default_index = 0
if recommended:
    recommended_filename = f"{selected_dataset.replace('.csv', '')}_{recommended}.joblib"
    if recommended_filename in model_names:
        default_index = model_names.index(recommended_filename)

selected_model = st.sidebar.selectbox("Model", model_names, index=default_index)
model_key = model_key_from_filename(selected_dataset, selected_model)
model = joblib.load(MODELS_DIR / selected_model)
model_info = MODEL_INFO.get(model_family(model_key), {})
model_meta = metadata.get(model_key, {})

st.sidebar.divider()
if recommended:
    st.sidebar.success(f"Recommended: {MODEL_INFO.get(model_family(recommended), {}).get('display_name', recommended)}")
st.sidebar.caption("Recommendation can prioritize discrimination, sensitivity, precision, balance, or calibration.")

st.markdown(
    f"""
    <div class="hero">
      <div class="hero-eyebrow">Academic ML Decision-Support System</div>
      <h1>Alzheimer's Risk Intelligence Workbench</h1>
      <div class="hero-subtitle">
        A guided multi-dataset machine-learning environment for holdout risk assessment, explainable model behavior,
        calibration review, fairness visibility, and reproducibility audit. This is an academic prototype, not a
        clinical diagnostic tool.
      </div>
      <div class="badge-row">
        <span class="badge">Full sklearn pipelines</span>
        <span class="badge">Holdout inference</span>
        <span class="badge">SHAP explanations</span>
        <span class="badge">Calibration + Brier score</span>
        <span class="badge">Fairness reporting</span>
      </div>
      <div class="hero-metrics">
        <div class="hero-metric"><div class="label">Selected dataset</div><div class="value">{selected_dataset}</div></div>
        <div class="hero-metric"><div class="label">Prepared rows</div><div class="value">{len(df):,}</div></div>
        <div class="hero-metric"><div class="label">Available models</div><div class="value">{len(model_files)}</div></div>
        <div class="hero-metric"><div class="label">Recommended</div><div class="value">{recommended or "N/A"}</div></div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

home_tab, assess_tab, understand_tab, evaluate_tab, trust_tab, data_tab = st.tabs(
    ["Home", "Assess Risk", "Understand Prediction", "Evaluate Models", "Trust & Transparency", "About Data"]
)

with home_tab:
    render_page_banner(
        "Home Command Center",
        "Start with the dataset context, recommended model, operating status, and the end-to-end workflow.",
    )
    render_command_strip(
        [
            ("Data layer", "Three-source prepared dataset structure"),
            ("Model layer", "Random Forest, XGBoost, KNN, and hybrid voting"),
            ("Evidence layer", "ROC, PR, calibration, metadata, and fairness"),
            ("Interpretation layer", "Risk drivers, feature importance, and SHAP"),
        ]
    )
    top = st.columns(4)
    with top[0]:
        render_card("Dataset", dataset_label(selected_dataset), selected_dataset)
    with top[1]:
        render_card("Rows", f"{len(df):,}", "Prepared records in selected dataset")
    with top[2]:
        render_card("Recommended model", recommended or "Unavailable", recommendation_mode, "status-ok")
    with top[3]:
        render_card("System status", "Ready", "Models, metrics and metadata loaded", "status-ok")

    st.markdown("### Guided workflow")
    render_workflow_map()
    left, right = st.columns([1.05, 1])
    with left:
        st.markdown("#### Operating sequence")
        render_workflow()
    with right:
        st.markdown("#### Dataset overview")
        st.info(DATASET_CONFIG.get(selected_dataset, {}).get("prediction_context", "Dataset metadata unavailable."))
        stat_cols = st.columns(3)
        stat_cols[0].metric("Features", f"{len(features.columns):,}")
        stat_cols[1].metric("Positive target rate", f"{df[target_column].mean() * 100:.1f}%")
        stat_cols[2].metric("Models", f"{len(model_files)}")

        target_counts = df[target_column].value_counts().rename_axis("target").reset_index(name="count")
        st.altair_chart(
            alt.Chart(target_counts)
            .mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8, color="#2f6f73")
            .encode(x="target:N", y="count:Q", tooltip=["target", "count"])
            .properties(height=230),
            width="stretch",
        )

    with st.expander("Preview selected dataset"):
        selected_columns = st.multiselect(
            "Columns to preview",
            list(df.columns),
            default=list(df.columns[: min(8, len(df.columns))]),
            key="home_columns",
        )
        st.dataframe(df[selected_columns].head(50), width="stretch")

with assess_tab:
    render_page_banner(
        "Assess Risk",
        "Primary user journey: select a holdout case or edit values, validate inputs, estimate risk, interpret uncertainty, and export the result.",
    )
    render_command_strip(
        [
            ("1. Case source", "Holdout/test rows or editable manual input"),
            ("2. Validation", "Schema, order, dtype, and clinical-range checks"),
            ("3. Risk output", "Probability, risk band, and uncertainty note"),
            ("4. Export", "Prediction result and session history"),
        ]
    )

    row_options = holdout_options(features, model_meta)
    input_cols = st.columns([1, 1])
    with input_cols[0]:
        base_index = st.selectbox("Select holdout/demo row", row_options, format_func=lambda idx: f"Row {idx}")
    with input_cols[1]:
        input_mode = st.radio("Input mode", ["Use selected row", "Manual/editable input"], horizontal=True)

    input_row = features.loc[[base_index]] if input_mode == "Use selected row" else build_manual_input(features, base_index)

    try:
        input_row = validate_and_align_input(input_row, features)
    except Exception as exc:
        st.error(f"Invalid input values: {exc}")
        st.stop()

    st.markdown("### Case workspace")
    patient_summary(input_row)
    with st.expander("Raw model input"):
        st.dataframe(input_row, width="stretch")

    if st.button("Predict risk", type="primary", width="stretch"):
        prediction = predict_risk(model, input_row)
        add_prediction_history(selected_dataset, model_key, prediction)
        st.session_state.last_prediction_input = input_row.copy()
        st.session_state.last_prediction_model = model_key
        st.session_state.last_prediction = prediction.copy()

    if st.session_state.get("last_prediction") is not None and st.session_state.get("last_prediction_model") == model_key:
        prediction = st.session_state.last_prediction
        probability = float(prediction.loc[0, "risk_probability"])
        risk_percent = prediction.loc[0, "risk_percent"]
        risk_class = "risk-low" if probability < 0.33 else "risk-mid" if probability < 0.66 else "risk-high"

        st.markdown("### Decision-support output")
        out_cols = st.columns(3)
        out_cols[0].metric("Risk probability", f"{risk_percent}%")
        out_cols[1].metric("Risk level", prediction.loc[0, "risk_level"])
        out_cols[2].metric("Uncertainty", prediction.loc[0, "uncertainty_level"])
        st.markdown(f"<div class='card {risk_class}'>", unsafe_allow_html=True)
        risk_visual(probability)
        st.write(risk_explanation(probability))
        st.caption(prediction.loc[0, "uncertainty_note"])
        st.warning(
            "Interpretation: a higher probability indicates similarity to patterns in the training data. "
            "It does not confirm Alzheimer's disease and must not replace medical assessment."
        )
        st.markdown("</div>", unsafe_allow_html=True)

        importance = extract_feature_importance(model)
        st.info(local_interpretation_text(st.session_state.last_prediction_input, importance))

        st.download_button(
            "Download prediction CSV",
            prediction.to_csv(index=False).encode("utf-8"),
            file_name="prediction_result.csv",
            mime="text/csv",
        )

    if st.session_state.get("prediction_history"):
        with st.expander("Session prediction history", expanded=True):
            history_df = pd.DataFrame(st.session_state.prediction_history)
            st.dataframe(history_df, width="stretch")
            st.download_button(
                "Download prediction history",
                history_df.to_csv(index=False).encode("utf-8"),
                file_name="prediction_history.csv",
                mime="text/csv",
            )

with understand_tab:
    render_page_banner(
        "Understand Prediction",
        "Move beyond the probability by reviewing local drivers, SHAP directionality, global feature importance, and interpretation limits.",
    )
    render_command_strip(
        [
            ("Local narrative", "Plain-language explanation for the last prediction"),
            ("SHAP", "Per-feature direction and contribution where supported"),
            ("Importance", "Global tree-model feature influence"),
            ("Boundaries", "Model behavior, not medical causation"),
        ]
    )

    importance = extract_feature_importance(model)
    if st.session_state.get("last_prediction_input") is not None and st.session_state.get("last_prediction_model") == model_key:
        st.markdown("### Interpretation summary")
        st.info(local_interpretation_text(st.session_state.last_prediction_input, importance))
    else:
        st.info("Run a prediction in Assess Risk to show local interpretation for the selected model.")

    shap_col, feature_col = st.columns([1, 1])
    with shap_col:
        st.markdown("### Local SHAP explanation")
        if not shap_available():
            st.info("SHAP is optional. Install `shap` from requirements.txt to enable local SHAP explanations.")
        elif st.session_state.get("last_prediction_input") is None:
            st.info("Run a prediction first to generate a local SHAP explanation.")
        elif st.session_state.get("last_prediction_model") != model_key:
            st.info("Run a prediction with the currently selected model to refresh SHAP.")
        else:
            shap_df, shap_message = shap_explanation(model, features, st.session_state.last_prediction_input)
            st.caption(shap_message)
            if shap_df.empty:
                st.info(shap_message)
            else:
                st.altair_chart(
                    alt.Chart(shap_df)
                    .mark_bar(cornerRadiusTopLeft=5, cornerRadiusBottomLeft=5)
                    .encode(
                        y=alt.Y("feature:N", sort="-x", title="Feature"),
                        x=alt.X("shap_value:Q", title="SHAP value"),
                        color=alt.condition(alt.datum.shap_value >= 0, alt.value("#dc2626"), alt.value("#2563eb")),
                        tooltip=["feature", alt.Tooltip("shap_value:Q", format=".4f")],
                    )
                    .properties(height=390),
                    width="stretch",
                )

    with feature_col:
        st.markdown("### Global feature importance")
        if importance.empty:
            st.info("Feature importance is not available for this model type.")
        else:
            st.altair_chart(
                alt.Chart(importance)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusBottomLeft=5, color="#2f6f73")
                .encode(
                    y=alt.Y("feature:N", sort="-x", title="Feature"),
                    x=alt.X("importance:Q", title="Importance"),
                    tooltip=["feature", alt.Tooltip("importance:Q", format=".4f")],
                )
                .properties(height=390),
                width="stretch",
            )

    with st.expander("How to read this page"):
        st.write(
            "SHAP and feature importance explain model behavior, not clinical causation. "
            "Positive SHAP values push the selected prediction higher; negative values push it lower."
        )

with evaluate_tab:
    render_page_banner(
        "Evaluate Models",
        "Compare model performance across discrimination, sensitivity, precision, calibration, and error patterns.",
    )
    if table.empty:
        st.info("No valid metrics file found for this dataset.")
    else:
        best_overall = recommended_model(metrics, "overall")
        best_recall = recommended_model(metrics, "sensitivity")
        best_calibrated = recommended_model(metrics, "calibration")
        st.markdown(
            f"""
            <div class="leader-card">
              <h3>Model leaderboard snapshot</h3>
              <div class="big">{MODEL_INFO.get(model_family(best_overall), {}).get('display_name', best_overall)}</div>
              <div>Best ROC-AUC: {metrics[best_overall]['roc_auc']:.3f} &nbsp; | &nbsp;
              Best recall: {MODEL_INFO.get(model_family(best_recall), {}).get('display_name', best_recall)} &nbsp; | &nbsp;
              Best calibration: {MODEL_INFO.get(model_family(best_calibrated), {}).get('display_name', best_calibrated)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        score_cols = st.columns(4)
        score_cols[0].metric("Selected model ROC-AUC", f"{metrics[model_key]['roc_auc']:.3f}")
        score_cols[1].metric("Recall", f"{metrics[model_key]['recall']:.3f}")
        score_cols[2].metric("F1-score", f"{metrics[model_key]['f1_score']:.3f}")
        score_cols[3].metric("Brier score", f"{metrics[model_key]['brier_score']:.3f}")

        st.markdown("### Metrics comparison")
        st.dataframe(table.style.format("{:.3f}"), width="stretch")
        st.download_button(
            "Download metrics CSV",
            table.reset_index().to_csv(index=False).encode("utf-8"),
            file_name=f"{selected_dataset.replace('.csv', '')}_metrics.csv",
            mime="text/csv",
        )

        selected_metric = st.selectbox(
            "Metric chart", ["roc_auc", "accuracy", "precision", "recall", "f1_score", "brier_score"]
        )
        st.altair_chart(chart_metric(table, selected_metric), width="stretch")

        st.markdown("### Curves and calibration")
        chart_cols = st.columns(3)
        roc = roc_chart(metrics, model_key)
        pr = pr_chart(metrics, model_key)
        calibration = calibration_chart(metrics, model_key)
        if roc is not None:
            chart_cols[0].altair_chart(roc, width="stretch")
        if pr is not None:
            chart_cols[1].altair_chart(pr, width="stretch")
        if calibration is not None:
            chart_cols[2].altair_chart(calibration, width="stretch")

        comparison = calibration_comparison_chart(metrics)
        if comparison is not None:
            st.markdown("### Calibration comparison across models")
            st.altair_chart(comparison, width="stretch")

        st.markdown("### Confusion matrices")
        cm = pd.DataFrame(
            metrics[model_key]["confusion_matrix"],
            index=["Actual 0", "Actual 1"],
            columns=["Predicted 0", "Predicted 1"],
        )
        c1, c2 = st.columns(2)
        c1.dataframe(cm, width="stretch")
        c2.dataframe(normalized_confusion_matrix(metrics, model_key).style.format("{:.2%}"), width="stretch")

with trust_tab:
    render_page_banner(
        "Trust & Transparency",
        "Audit the system architecture, reproducibility metadata, calibration method, fairness summaries, parameters, and limitations.",
    )
    render_command_strip(
        [
            ("Reproducibility", "Train/test split, seed, features, metadata"),
            ("Pipeline integrity", "Saved preprocessing plus classifier pipeline"),
            ("Responsible ML", "Fairness/subgroup reporting where available"),
            ("Limitations", "Academic prototype, not clinical deployment"),
        ]
    )

    meta_cols = st.columns(4)
    meta_cols[0].metric("Train rows", f"{model_meta.get('train_rows', 'N/A')}")
    meta_cols[1].metric("Test rows", f"{model_meta.get('test_rows', 'N/A')}")
    meta_cols[2].metric("Features", f"{model_meta.get('feature_count', 'N/A')}")
    meta_cols[3].metric("Random seed", f"{model_meta.get('random_state', 'N/A')}")

    with st.expander("Pipeline and metadata", expanded=True):
        st.json(
            {
                "pipeline": pipeline_summary(model),
                "metadata": {
                    "dataset": model_meta.get("dataset_label"),
                    "model_class": model_meta.get("model_class"),
                    "target_column": model_meta.get("target_column"),
                    "test_size": model_meta.get("test_size"),
                    "test_fraction": model_meta.get("test_fraction"),
                    "saved_as_pipeline": model_meta.get("saved_as_pipeline"),
                    "pipeline_steps": model_meta.get("pipeline_steps"),
                    "preprocessing": model_meta.get("preprocessing"),
                    "trained_at_utc": model_meta.get("trained_at_utc"),
                    "holdout_rows_saved": len(model_meta.get("holdout_indices", [])),
                },
            }
        )

    with st.expander("Calibration methodology", expanded=True):
        st.write(
            "The system reports Brier score and calibration curves from the generated metrics artifacts. "
            "Lower Brier score indicates better probability reliability. Calibration curves compare predicted "
            "probability against observed frequency."
        )

    st.markdown("### Fairness / subgroup review")
    subgroup_data = metrics.get(model_key, {}).get("subgroup_metrics", {})
    if not subgroup_data:
        st.info("No subgroup metrics were generated for this model/dataset.")
    else:
        subgroup_name = st.selectbox("Subgroup field", list(subgroup_data.keys()))
        subgroup_df = pd.DataFrame(subgroup_data[subgroup_name])
        st.dataframe(subgroup_df, width="stretch")
        st.altair_chart(
            alt.Chart(subgroup_df)
            .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, color="#b45309")
            .encode(
                x=alt.X("group:N", title=subgroup_name),
                y=alt.Y("recall:Q", title="Recall"),
                tooltip=["group", "count", alt.Tooltip("recall:Q", format=".3f")],
            )
            .properties(height=320),
            width="stretch",
        )
        st.download_button(
            "Download subgroup metrics CSV",
            subgroup_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{selected_dataset.replace('.csv', '')}_{model_key}_{subgroup_name}_fairness.csv",
            mime="text/csv",
        )

    with st.expander("Limitations", expanded=True):
        st.warning(
            "This prototype supports academic risk estimation only. It is not clinically validated, does not prove "
            "causation, and must not be used as a diagnostic or medical decision system."
        )

    with st.expander("Classifier parameters"):
        if model_meta.get("classifier_params"):
            st.json(model_meta["classifier_params"])
        elif hasattr(model, "get_params"):
            st.json(model.get_params())
        else:
            st.info("Parameters are not available for this model.")

with data_tab:
    render_page_banner(
        "About Data",
        "Inspect dataset provenance, source notes, target definitions, prepared files, and known limitations.",
    )
    render_command_strip(
        [
            ("data1.csv", "Kaggle Global Alzheimer's Prediction Dataset"),
            ("data2.csv", "OASIS-1 demographic and clinical data"),
            ("data3.csv", "UCI DARWIN handwriting classification data"),
            ("Prepared format", "Standardized data1/data2/data3 interface"),
        ]
    )

    source_notes = DATA_RAW_DIR.parent / "source_notes.md"
    if source_notes.exists():
        st.markdown(source_notes.read_text(encoding="utf-8"))
    else:
        st.info("No source notes file found.")

    st.markdown("### Dataset configuration")
    st.json(DATASET_CONFIG.get(selected_dataset, {}))

    st.markdown("### Data preview")
    selected_columns = st.multiselect(
        "Columns to preview",
        list(df.columns),
        default=list(df.columns[: min(8, len(df.columns))]),
        key="data_columns",
    )
    st.dataframe(df[selected_columns].head(100), width="stretch")
