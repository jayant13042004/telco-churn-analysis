"""ChurnIQ inference dashboard. This app loads artifacts; it never trains a model."""
import json
from io import BytesIO
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.modeling import predict_customers, rank_retention
from src.analysis import estimate_ltv, add_segments

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

st.set_page_config(page_title="ChurnIQ | Customer Retention Intelligence", page_icon="📉", layout="wide")


@st.cache_resource(show_spinner=False)
def load_model(path, modified):
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def load_json(path, modified):
    return json.loads(Path(path).read_text())


@st.cache_data(show_spinner=False)
def load_csv(path, modified):
    return pd.read_csv(path)


def risk_color(value):
    return {"High": "🔴", "Medium": "🟠", "Low": "🟢"}.get(str(value), "⚪")


st.title("ChurnIQ | Customer Retention Intelligence")
st.caption("Pre-trained churn prediction, customer intelligence and retention prioritization.")

required = ["churn_model.joblib", "metrics.json", "feature_schema.json", "training_customers_scored.csv", "model_comparison.csv", "feature_importance.csv", "calibration.csv", "training_data_quality.csv"]
missing_artifacts = [name for name in required if not (MODEL_DIR / name).exists()]
if missing_artifacts:
    st.error("Pre-trained model artifacts are missing: " + ", ".join(missing_artifacts))
    st.code("python train.py --data data/Telco-Customer-Churn.csv")
    st.stop()

try:
    model_path = MODEL_DIR / "churn_model.joblib"
    model = load_model(str(model_path), model_path.stat().st_mtime)
    metrics_path = MODEL_DIR / "metrics.json"
    metrics = load_json(str(metrics_path), metrics_path.stat().st_mtime)
    schema_path = MODEL_DIR / "feature_schema.json"
    schema = load_json(str(schema_path), schema_path.stat().st_mtime)
    scored_path = MODEL_DIR / "training_customers_scored.csv"
    training_customers = load_csv(str(scored_path), scored_path.stat().st_mtime)
    comparison_path = MODEL_DIR / "model_comparison.csv"
    comparison = load_csv(str(comparison_path), comparison_path.stat().st_mtime)
    importance_path = MODEL_DIR / "feature_importance.csv"
    importance = load_csv(str(importance_path), importance_path.stat().st_mtime)
    calibration_path = MODEL_DIR / "calibration.csv"
    calibration = load_csv(str(calibration_path), calibration_path.stat().st_mtime)
    quality_path = MODEL_DIR / "training_data_quality.csv"
    quality = load_csv(str(quality_path), quality_path.stat().st_mtime)
except Exception as exc:
    st.error(f"Could not load saved model artifacts: {exc}")
    st.stop()

with st.sidebar:
    st.header("Pre-trained model")
    st.success("Model loaded — no training on app startup")
    st.write(f"**Selected model:** {metrics['selected_model']}")
    st.write(f"**Training records:** {metrics['training_rows']:,}")
    st.divider()
    st.header("Business assumptions")
    margin = st.slider("Gross margin assumption", 0.10, 0.90, 0.65, 0.05)
    horizon = st.slider("LTV forecast horizon (months)", 3, 48, 24)

baseline = add_segments(estimate_ltv(training_customers, margin=margin, horizon=horizon))
kpis = st.columns(5)
kpis[0].metric("Training customers", f"{metrics['training_rows']:,}")
kpis[1].metric("Observed churn rate", f"{metrics['churn_rate']:.1%}")
kpis[2].metric("Test ROC-AUC", f"{metrics['roc_auc']:.3f}")
kpis[3].metric("Test recall", f"{metrics['recall']:.1%}")
kpis[4].metric("Test precision", f"{metrics['precision']:.1%}")

overview, performance, intelligence, predict, predictions_tab, retention, data_quality = st.tabs([
    "Executive overview", "Model performance", "Customer intelligence",
    "Predict churn", "Prediction results", "Retention strategy", "Data quality",
])

with overview:
    st.subheader("Training customer portfolio")
    left, right = st.columns(2)
    with left:
        st.write("**Training customers by predicted risk band**")
        st.bar_chart(baseline["risk_band"].value_counts().reindex(["Low", "Medium", "High"], fill_value=0))
    with right:
        st.write("**Average predicted churn risk by contract**")
        if "Contract" in baseline:
            st.bar_chart(baseline.groupby("Contract")["churn_probability"].mean())
    st.write("**Highest-risk training customers**")
    show_cols = [c for c in ["customerID", "tenure", "Contract", "MonthlyCharges", "churn_probability", "risk_band", "estimated_ltv", "segment"] if c in baseline]
    st.dataframe(baseline.sort_values("churn_probability", ascending=False)[show_cols].head(15), use_container_width=True)

with performance:
    st.subheader("Saved held-out test-set evaluation")
    metric_cols = st.columns(4)
    for col, label, key, fmt in zip(metric_cols, ["Accuracy", "Precision", "Recall", "F1-score"], ["accuracy", "precision", "recall", "f1"], [".1%", ".1%", ".1%", ".3f"]):
        col.metric(label, format(metrics[key], fmt))
    metric_cols2 = st.columns(4)
    for col, label, key in zip(metric_cols2, ["ROC-AUC", "PR-AUC", "Brier score", "Balanced accuracy"], ["roc_auc", "pr_auc", "brier", "balanced_accuracy"]):
        col.metric(label, f"{metrics[key]:.3f}" if key != "balanced_accuracy" else f"{metrics[key]:.1%}")
    st.write(f"**Selected model:** {metrics['selected_model']} · **Decision threshold:** {metrics['threshold']:.2f}")
    st.dataframe(comparison.style.format(precision=3), use_container_width=True)
    confusion = pd.DataFrame([[metrics["true_negative"], metrics["false_positive"]], [metrics["false_negative"], metrics["true_positive"]]], index=["Actual: No churn", "Actual: Churn"], columns=["Predicted: No churn", "Predicted: Churn"])
    st.write("**Confusion matrix**")
    st.dataframe(confusion, use_container_width=True)
    st.write("**Probability calibration**")
    st.line_chart(calibration.set_index("mean_predicted")["fraction_positive"])
    st.write("**Global permutation feature importance**")
    st.bar_chart(importance.head(15).set_index("feature")["importance"])
    st.caption("Metrics are from a held-out test set. Validation/threshold selection uses training-only cross-validation.")

with intelligence:
    st.subheader("Training customer intelligence")
    selected_risks = st.multiselect("Risk bands", ["Low", "Medium", "High"], default=["Medium", "High"])
    view = baseline[baseline["risk_band"].astype(str).isin(selected_risks)]
    st.metric("Customers in selected risk bands", f"{len(view):,}")
    show_cols = [c for c in ["customerID", "tenure", "Contract", "MonthlyCharges", "TotalCharges", "churn_probability", "risk_band", "estimated_ltv", "segment"] if c in view]
    st.dataframe(view.sort_values("churn_probability", ascending=False)[show_cols], use_container_width=True)
    st.write("**Customer segments**")
    st.bar_chart(baseline["segment"].value_counts())
    st.metric("Estimated portfolio customer value", f"${baseline['estimated_ltv'].sum():,.0f}")
    st.caption("LTV is an illustrative proxy based on monthly charges, assumed margin and forecast horizon — not verified financial LTV.")

with predict:
    st.subheader("Predict churn for new customers")
    st.caption("The saved model and preprocessing pipeline are used. New rows are never used for training.")
    single_tab, batch_tab = st.tabs(["Single customer", "Batch CSV upload"])
    with single_tab:
        with st.form("single_customer_form"):
            customer_id = st.text_input("Customer ID (optional)")
            values = {}
            cols = st.columns(2)
            for index, (column, info) in enumerate(schema.items()):
                with cols[index % 2]:
                    if info["type"] == "numeric":
                        lo, hi, default = info["min"], info["max"], info["default"]
                        if info.get("integer"):
                            values[column] = st.number_input(column, min_value=int(lo), max_value=int(max(hi, lo)), value=int(min(max(default, lo), max(hi, lo))), step=1)
                        else:
                            values[column] = st.number_input(column, min_value=float(lo), max_value=float(max(hi, lo)), value=float(min(max(default, lo), max(hi, lo))), step=0.1)
                    else:
                        options = info.get("options", [])
                        if not options:
                            st.error(f"No known training values for {column}.")
                        else:
                            values[column] = st.selectbox(column, options)
            submitted = st.form_submit_button("Predict churn", type="primary", use_container_width=True)
        if submitted:
            one = pd.DataFrame([values])
            if customer_id.strip():
                one.insert(0, "customerID", customer_id.strip())
            try:
                predicted = predict_customers(model, one, metrics["feature_columns"], metrics["numeric_columns"], metrics["threshold"])
                predicted.insert(0, "prediction_source", "Single customer")
                predicted.insert(1, "prediction_time", pd.Timestamp.now().isoformat(timespec="seconds"))
                st.session_state.setdefault("churniq_prediction_history", [])
                st.session_state["churniq_prediction_history"].append(predicted)
                p = float(predicted.iloc[0]["churn_probability"])
                st.success("Prediction completed")
                a, b, c = st.columns(3)
                a.metric("Churn probability", f"{p:.1%}")
                b.metric("Risk band", f"{risk_color(predicted.iloc[0]['risk_band'])} {predicted.iloc[0]['risk_band']}")
                c.metric("Predicted churn", predicted.iloc[0]["predicted_churn"])
                st.dataframe(predicted, use_container_width=True)
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
    with batch_tab:
        batch_file = st.file_uploader("Upload new customers CSV (without Churn)", type=["csv"], key="batch_prediction_csv")
        if batch_file is not None:
            try:
                batch = pd.read_csv(BytesIO(batch_file.getvalue()))
                st.write(f"Loaded **{len(batch):,} rows**")
                st.dataframe(batch.head(10), use_container_width=True)
                missing_columns = [c for c in metrics["feature_columns"] if c not in batch.columns]
                if missing_columns:
                    st.error("CSV is missing required columns: " + ", ".join(missing_columns))
                elif st.button("Predict batch", type="primary"):
                    predicted = predict_customers(model, batch, metrics["feature_columns"], metrics["numeric_columns"], metrics["threshold"])
                    predicted.insert(0, "prediction_source", "Batch CSV")
                    predicted.insert(1, "prediction_time", pd.Timestamp.now().isoformat(timespec="seconds"))
                    st.session_state.setdefault("churniq_prediction_history", [])
                    st.session_state["churniq_prediction_history"].append(predicted)
                    st.success(f"Predictions completed for {len(predicted):,} customers.")
                    st.dataframe(predicted, use_container_width=True)
                    st.download_button("Download batch predictions", predicted.to_csv(index=False), "churn_predictions.csv", "text/csv")
            except Exception as exc:
                st.error(f"Could not process batch CSV: {exc}")

with predictions_tab:
    st.subheader("New prediction results")
    history = st.session_state.get("churniq_prediction_history", [])
    if not history:
        st.info("No new predictions yet. Use the Predict churn section to score a customer or upload a batch.")
    else:
        all_predictions = pd.concat(history, ignore_index=True)
        high = int((all_predictions["risk_band"] == "High").sum())
        a, b, c = st.columns(3)
        a.metric("Customers predicted", f"{len(all_predictions):,}")
        b.metric("High-risk customers", f"{high:,}")
        c.metric("Average churn probability", f"{all_predictions['churn_probability'].mean():.1%}")
        st.dataframe(all_predictions, use_container_width=True)
        st.download_button("Download all prediction results", all_predictions.to_csv(index=False), "all_churn_predictions.csv", "text/csv")
        if st.button("Clear prediction history"):
            st.session_state["churniq_prediction_history"] = []
            st.rerun()

with retention:
    st.subheader("Retention prioritization — training portfolio")
    st.write("Prioritization is a descriptive proxy combining predicted churn probability and estimated customer value, minus an assumed contact cost.")
    contact_cost = st.number_input("Estimated cost per retention contact ($)", min_value=0.0, value=25.0, step=5.0)
    queue = rank_retention(baseline, contact_cost=contact_cost)
    limit = min(500, len(queue))
    count = st.slider("Customers to show", 1, limit, min(100, limit))
    st.dataframe(queue.head(count), use_container_width=True)
    st.download_button("Download retention priority queue", queue.head(count).to_csv(index=False), "retention_priority_queue.csv", "text/csv")

with data_quality:
    st.subheader("Original training dataset quality")
    st.write(f"Rows: {metrics['training_rows']:,} · Columns: {len(quality):,}")
    st.dataframe(quality, use_container_width=True)
    st.caption("Data quality report is generated during offline training. New prediction data is validated separately.")

st.divider()
st.caption("ChurnIQ | Pre-trained inference application • Python • pandas • scikit-learn • Streamlit")
