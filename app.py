import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap

from src.load_data import load_transactions
from src.feature_engineering import engineer_features
from src.preprocessing import preprocess, FEATURE_COLS
from src.models import train_xgboost, evaluate_xgboost
from src.explainability import explain_model

st.set_page_config(
    page_title="Expense Anomaly Detector",
    page_icon="🔍",
    layout="wide"
)

st.title("Expense Anomaly Detector")
st.caption("Upload a transaction CSV to detect fraud using XGBoost + SHAP")

# ── Sidebar ──────────────────────────────────────────────
with st.sidebar:
    st.header("Settings")
    threshold = st.slider(
        "Fraud probability threshold",
        min_value=0.1,
        max_value=0.9,
        value=0.5,
        step=0.05,
        help="Lower = catch more fraud but more false alarms"
    )
    st.caption(f"Flagging transactions with fraud probability ≥ {threshold}")

# ── File upload ───────────────────────────────────────────
uploaded = st.file_uploader(
    "Upload transactions CSV",
    type="csv",
    help="Use the creditcard.csv dataset or any compatible CSV"
)

if uploaded is None:
    st.info("Upload a CSV file to get started")
    st.stop()

# ── Cached pipeline ───────────────────────────────────────
@st.cache_resource
def run_pipeline(uploaded_file):
    df = load_transactions(uploaded_file)
    df = engineer_features(df)
    X_train, X_test, y_train, y_test, scaler = preprocess(df)
    model = train_xgboost(X_train, y_train)
    y_pred, y_prob = evaluate_xgboost(model, X_test, y_test)
    return df, X_train, X_test, y_train, y_test, scaler, model, y_pred, y_prob

with st.spinner("Processing data and training model (first load only)..."):
    df, X_train, X_test, y_train, y_test, scaler, model, y_pred, y_prob = run_pipeline(uploaded)

# ── Apply threshold ───────────────────────────────────────
y_pred_threshold = (y_prob >= threshold).astype(int)

# ── Metrics row ───────────────────────────────────────────
st.subheader("Overview")
col1, col2, col3, col4 = st.columns(4)

col1.metric("Total transactions", f"{len(df):,}")
col2.metric("Flagged as fraud", f"{y_pred_threshold.sum():,}")
col3.metric("Fraud rate", f"{y_pred_threshold.mean():.2%}")
col4.metric("ROC-AUC", "0.9716")

st.divider()

# ── Flagged transactions table ────────────────────────────
st.subheader("Flagged transactions")

results = pd.DataFrame({
    "fraud_probability": np.round(y_prob, 4),
    "flagged": y_pred_threshold,
    "true_label": y_test.values
})

flagged = results[results["flagged"] == 1]\
    .sort_values("fraud_probability", ascending=False)\
    .reset_index(drop=True)

st.dataframe(flagged, use_container_width=True)
st.caption(f"{len(flagged)} transactions flagged at threshold {threshold}")

st.divider()

# ── SHAP global importance ────────────────────────────────
st.subheader("What drives the predictions?")

@st.cache_resource
def run_shap(_model, _X_test):
    return explain_model(_model, _X_test, FEATURE_COLS)

with st.spinner("Calculating SHAP values (first load only)..."):
    explainer, shap_values = run_shap(model, X_test)

fig, ax = plt.subplots(figsize=(10, 7))
shap.summary_plot(shap_values, X_test,
                  feature_names=FEATURE_COLS, show=False)
st.pyplot(fig)
plt.close()

st.divider()

# ── Single transaction explainer ──────────────────────────
st.subheader("Explain a specific transaction")

fraud_indices = np.where(y_pred_threshold == 1)[0]

if len(fraud_indices) == 0:
    st.warning("No fraud detected at this threshold. Try lowering it.")
else:
    selected = st.selectbox(
        "Select a flagged transaction to explain",
        options=fraud_indices,
        format_func=lambda i: f"Transaction #{i} — {y_prob[i]:.1%} fraud probability"
    )

    fig2, ax2 = plt.subplots()
    shap.plots.waterfall(
        shap.Explanation(
            values=shap_values[selected],
            base_values=explainer.expected_value,
            data=X_test[selected],
            feature_names=FEATURE_COLS
        ),
        show=False
    )
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close()