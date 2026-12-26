"""Churn model training and inference utilities."""
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss,
    f1_score, precision_score, recall_score, accuracy_score,
    confusion_matrix, balanced_accuracy_score,
)
from sklearn.inspection import permutation_importance

DROP = {"Churn", "customerID"}


def _target(y):
    values = y.astype(str).str.strip().str.lower()
    mapping = {"yes": 1, "no": 0, "true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0}
    result = values.map(mapping)
    if result.isna().any():
        raise ValueError(f"Unexpected Churn values: {values[result.isna()].unique().tolist()}")
    return result.astype(int)


def _prepare_features(df):
    X = df.drop(columns=[c for c in DROP if c in df.columns], errors="ignore").copy()
    for col in X.select_dtypes(include=["object"]).columns:
        X[col] = X[col].replace(r"^\s*$", np.nan, regex=True)
    if "TotalCharges" in X.columns:
        X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce")
    return X


def prepare_prediction_features(df, feature_columns, numeric_columns):
    """Validate and order incoming customer features for the saved pipeline."""
    X = df.drop(columns=["Churn", "customerID"], errors="ignore").copy()
    missing = [column for column in feature_columns if column not in X.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    X = X[feature_columns].copy()
    for column in numeric_columns:
        X[column] = pd.to_numeric(X[column], errors="coerce")
    for column in X.select_dtypes(include=["object"]).columns:
        X[column] = X[column].replace(r"^\s*$", np.nan, regex=True)
    return X


def predict_customers(model, df, feature_columns, numeric_columns, threshold=0.5):
    X = prepare_prediction_features(df, feature_columns, numeric_columns)
    output = df.copy()
    probabilities = model.predict_proba(X)[:, 1]
    output["churn_probability"] = probabilities
    output["risk_band"] = pd.cut(
        probabilities, [-0.001, 0.25, 0.55, 1.001],
        labels=["Low", "Medium", "High"],
    ).astype(str)
    output["predicted_churn"] = np.where(probabilities >= threshold, "Yes", "No")
    return output


def train_churn_models(df):
    if "Churn" not in df.columns:
        raise ValueError("Dataset must contain a 'Churn' column.")
    y = _target(df["Churn"])
    X = _prepare_features(df)
    if X.empty:
        raise ValueError("No usable customer features found.")
    if y.nunique() != 2 or y.value_counts().min() < 8:
        raise ValueError("Churn must contain two classes with at least 8 rows each.")

    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical))
    preprocessing = ColumnTransformer(transformers)
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=260, min_samples_leaf=3, class_weight="balanced_subsample", random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=130, learning_rate=0.045, max_depth=2, random_state=42),
    }

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    comparison_rows = []
    for name, estimator in candidates.items():
        pipeline = Pipeline([("preprocessing", preprocessing), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        probability = pipeline.predict_proba(X_test)[:, 1]
        comparison_rows.append({
            "model": name,
            "roc_auc": roc_auc_score(y_test, probability),
            "pr_auc": average_precision_score(y_test, probability),
            "brier": brier_score_loss(y_test, probability),
        })
    comparison = pd.DataFrame(comparison_rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    best_name = comparison.iloc[0]["model"]
    calibrated = CalibratedClassifierCV(
        Pipeline([("preprocessing", preprocessing), ("model", candidates[best_name])]),
        method="sigmoid", cv=StratifiedKFold(3, shuffle=True, random_state=42),
    )
    calibrated.fit(X_train, y_train)
    probabilities = calibrated.predict_proba(X_test)[:, 1]

    # Threshold selection uses training-only out-of-fold predictions.
    oof = cross_val_predict(
        CalibratedClassifierCV(
            Pipeline([("preprocessing", preprocessing), ("model", candidates[best_name])]),
            method="sigmoid", cv=3,
        ), X_train, y_train, cv=3, method="predict_proba",
    )[:, 1]
    thresholds = np.linspace(0.10, 0.90, 81)
    threshold = float(thresholds[int(np.argmax([
        f1_score(y_train, oof >= t, zero_division=0) for t in thresholds
    ]))])
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
    metrics = {
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "pr_auc": float(average_precision_score(y_test, probabilities)),
        "brier": float(brier_score_loss(y_test, probabilities)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "true_negative": int(tn), "false_positive": int(fp),
        "false_negative": int(fn), "true_positive": int(tp),
    }
    observed, predicted = calibration_curve(y_test, probabilities, n_bins=10, strategy="quantile")
    calibration = pd.DataFrame({"mean_predicted": predicted, "fraction_positive": observed})
    permutation = permutation_importance(
        calibrated, X_test, y_test, n_repeats=4, random_state=42,
        scoring="average_precision", n_jobs=-1,
    )
    importance = pd.DataFrame({"feature": X.columns, "importance": permutation.importances_mean}).sort_values("importance", ascending=False).reset_index(drop=True)
    return {
        "model": calibrated, "best_name": best_name, "comparison": comparison,
        "metrics": metrics, "threshold": threshold, "calibration": calibration,
        "importance": importance, "feature_columns": X.columns.tolist(),
        "numeric_columns": numeric,
    }


def score_customers(result, df):
    X = prepare_prediction_features(df, result["feature_columns"], result["numeric_columns"])
    output = df.copy()
    probability = result["model"].predict_proba(X)[:, 1]
    output["churn_probability"] = probability
    output["risk_band"] = pd.cut(probability, [-0.001, 0.25, 0.55, 1.001], labels=["Low", "Medium", "High"]).astype(str)
    output["predicted_churn"] = np.where(probability >= result["threshold"], "Yes", "No")
    return output


def rank_retention(df, contact_cost=25.0):
    output = df.copy()
    if "estimated_ltv" not in output:
        output["estimated_ltv"] = 0.0
    ltv = pd.to_numeric(output["estimated_ltv"], errors="coerce").fillna(0)
    output["value_at_risk"] = output["churn_probability"] * ltv
    output["expected_net_value_proxy"] = output["value_at_risk"] - float(contact_cost)
    return output.sort_values("expected_net_value_proxy", ascending=False).reset_index(drop=True)
