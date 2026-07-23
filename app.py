"""
Streamlit UI for the Credit Card Fraud Detection project.

Run with:
    streamlit run app.py

Provides three ways to try out the trained model:
1. Single transaction - manually enter feature values (or randomize) and see
   the fraud probability + explanation.
2. Batch scoring - upload a CSV of transactions and download scored results.
3. Model report - view the saved evaluation metrics/plots from evaluate.py
   without having to dig through the reports/ folder.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.utils.config import load_config

st.set_page_config(page_title="Fraud Detection Demo", page_icon="💳", layout="wide")

CONFIG = load_config("config/config.yaml")
MODEL_DIR = Path(CONFIG["paths"]["model_dir"])
REPORTS_DIR = Path(CONFIG["paths"]["reports_dir"])
FIGURES_DIR = Path(CONFIG["paths"]["figures_dir"])
RAW_DATA_PATH = Path(CONFIG["paths"]["raw_data"])


@st.cache_resource
def load_model():
    model_path = MODEL_DIR / "best_model.joblib"
    if not model_path.exists():
        return None
    return joblib.load(model_path)


@st.cache_data
def load_report():
    report_path = REPORTS_DIR / "evaluation_report.json"
    if not report_path.exists():
        return None
    with open(report_path) as f:
        return json.load(f)


@st.cache_data
def load_sample_data(n=200):
    if not RAW_DATA_PATH.exists():
        return None
    df = pd.read_csv(RAW_DATA_PATH)
    return df.sample(min(n, len(df)), random_state=1).reset_index(drop=True)


def get_threshold(report):
    return report.get("recommended_threshold", 0.5) if report else 0.5


pipeline = load_model()
report = load_report()

st.title("💳 Credit Card Fraud Detection")
st.caption("Interactive demo for the fraud detection ML pipeline")

if pipeline is None:
    st.error(
        "No trained model found yet. Run the training pipeline first:\n\n"
        "```\npython main.py\n```\n\n"
        "or, if you don't have the real Kaggle dataset yet, generate a synthetic "
        "one to try the whole pipeline end-to-end:\n\n"
        "```\npython -m src.data.generate_synthetic\npython main.py\n```"
    )
    st.stop()

tab_single, tab_batch, tab_report = st.tabs(["🔍 Single Transaction", "📂 Batch Scoring", "📊 Model Report"])

# -----------------------------------------------------------------------
# TAB 1: Single transaction scoring
# -----------------------------------------------------------------------
with tab_single:
    st.subheader("Score a single transaction")
    st.write(
        "Enter feature values manually, or load a random real row from the "
        "dataset (including a random known fraud case) to see how the model reacts."
    )

    sample_df = load_sample_data()

    col_a, col_b, col_c = st.columns(3)
    if col_a.button("🎲 Load random transaction"):
        if sample_df is not None:
            st.session_state["row"] = sample_df.sample(1).iloc[0].to_dict()
    if col_b.button("🚩 Load a known fraud example"):
        if sample_df is not None:
            fraud_rows = sample_df[sample_df["Class"] == 1]
            if len(fraud_rows) > 0:
                st.session_state["row"] = fraud_rows.sample(1).iloc[0].to_dict()
            else:
                st.warning("No fraud rows in the cached sample -- click again or increase sample size.")
    if col_c.button("🧹 Clear / reset to zeros"):
        st.session_state.pop("row", None)

    default_row = st.session_state.get("row", {})

    with st.form("single_txn_form"):
        st.markdown("**Transaction fields**")
        c1, c2 = st.columns(2)
        time_val = c1.number_input("Time (seconds since first transaction)", value=float(default_row.get("Time", 50000.0)))
        amount_val = c2.number_input("Amount ($)", value=float(default_row.get("Amount", 100.0)), min_value=0.0)

        st.markdown("**PCA components (V1-V28)** — anonymized features from the original dataset")
        v_cols = st.columns(4)
        v_values = {}
        for i in range(1, 29):
            default_v = float(default_row.get(f"V{i}", 0.0))
            v_values[f"V{i}"] = v_cols[(i - 1) % 4].number_input(f"V{i}", value=default_v, key=f"v_{i}", format="%.4f")

        submitted = st.form_submit_button("🔎 Score this transaction", type="primary")

    if submitted:
        input_df = pd.DataFrame([{**v_values, "Time": time_val, "Amount": amount_val}])
        # Reorder to match training schema (Time, V1..V28, Amount)
        ordered_cols = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
        input_df = input_df[ordered_cols]

        proba = pipeline.predict_proba(input_df)[:, 1][0]
        threshold = get_threshold(report)
        is_flagged = proba >= threshold

        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Fraud probability", f"{proba:.2%}")
        m2.metric("Decision threshold", f"{threshold:.2%}")
        m3.metric("Prediction", "🚨 FRAUD" if is_flagged else "✅ Legitimate")

        st.progress(min(float(proba), 1.0))

        if is_flagged:
            st.error("This transaction would be flagged for manual review / blocked.")
        else:
            st.success("This transaction would be approved automatically.")

# -----------------------------------------------------------------------
# TAB 2: Batch scoring
# -----------------------------------------------------------------------
with tab_batch:
    st.subheader("Score a batch of transactions from a CSV")
    st.write(
        "Upload a CSV with the same columns as the training data "
        "(`Time, V1...V28, Amount`, optionally `Class`)."
    )

    uploaded = st.file_uploader("Upload transactions CSV", type=["csv"])

    use_sample = st.checkbox("...or just use a random sample from the raw dataset", value=uploaded is None)

    batch_df = None
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
    elif use_sample:
        batch_df = load_sample_data(n=500)

    if batch_df is not None:
        true_labels = batch_df["Class"] if "Class" in batch_df.columns else None
        features_only = batch_df.drop(columns=["Class"]) if "Class" in batch_df.columns else batch_df

        proba = pipeline.predict_proba(features_only)[:, 1]
        threshold = get_threshold(report)
        result = batch_df.copy()
        result["fraud_probability"] = proba
        result["is_fraud_flagged"] = (proba >= threshold).astype(int)

        n_flagged = result["is_fraud_flagged"].sum()
        st.write(f"**{len(result)}** transactions scored — **{n_flagged}** flagged as potential fraud "
                  f"(threshold = {threshold:.2%}).")

        if true_labels is not None:
            from sklearn.metrics import average_precision_score, f1_score
            ap = average_precision_score(true_labels, proba)
            f1 = f1_score(true_labels, result["is_fraud_flagged"])
            c1, c2 = st.columns(2)
            c1.metric("PR-AUC on this batch", f"{ap:.4f}")
            c2.metric("F1 on this batch", f"{f1:.4f}")

        st.dataframe(
            result.sort_values("fraud_probability", ascending=False).head(200),
            use_container_width=True,
        )

        st.download_button(
            "⬇️ Download scored results (CSV)",
            data=result.to_csv(index=False).encode("utf-8"),
            file_name="scored_transactions.csv",
            mime="text/csv",
        )
    else:
        st.info("Upload a CSV, or check the box above to use a sample from the raw dataset.")

# -----------------------------------------------------------------------
# TAB 3: Model report
# -----------------------------------------------------------------------
with tab_report:
    st.subheader("Held-out test set evaluation")

    if report is None:
        st.warning("No evaluation report found yet. Run `python main.py` (or the evaluate stage) first.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("PR-AUC", f"{report['pr_auc']:.4f}")
        c2.metric("ROC-AUC", f"{report['roc_auc']:.4f}")
        m = report["metrics_at_recommended_threshold"]
        c3.metric("Precision @ threshold", f"{m['precision']:.2%}")
        c4.metric("Recall @ threshold", f"{m['recall']:.2%}")

        st.write(
            f"At the recommended, cost-optimized decision threshold of "
            f"**{report['recommended_threshold']:.2f}**, the model produces "
            f"**{m['true_positives']}** true positives, **{m['false_positives']}** false positives, "
            f"and **{m['false_negatives']}** false negatives on the test set "
            f"(estimated business cost: **${m['expected_business_cost']:,.0f}**)."
        )

        fig_col1, fig_col2 = st.columns(2)
        pr_roc_path = FIGURES_DIR / "pr_roc_curves.png"
        cm_path = FIGURES_DIR / "confusion_matrix.png"
        if pr_roc_path.exists():
            fig_col1.image(str(pr_roc_path), caption="Precision-Recall & ROC curves", use_container_width=True)
        if cm_path.exists():
            fig_col2.image(str(cm_path), caption="Confusion matrix at recommended threshold", use_container_width=True)

        with st.expander("Full JSON report"):
            st.json(report)

    training_results_path = MODEL_DIR / "training_results.json"
    if training_results_path.exists():
        with open(training_results_path) as f:
            training_results = json.load(f)
        st.subheader("Model comparison (validation set)")
        st.write(f"Imbalance strategy used: `{training_results['imbalance_strategy_used']}`")
        results_df = pd.DataFrame(training_results["results"]).sort_values("val_pr_auc", ascending=False)
        st.dataframe(results_df[["model", "val_pr_auc"]], use_container_width=True)
        st.bar_chart(results_df.set_index("model")["val_pr_auc"])
