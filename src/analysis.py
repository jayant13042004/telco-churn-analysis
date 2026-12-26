"""Business-oriented customer value estimation and descriptive segmentation."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def estimate_ltv(df, margin=0.65, horizon=24):
    output = df.copy()
    monthly = pd.to_numeric(
        output.get("MonthlyCharges", pd.Series(0, index=output.index)),
        errors="coerce",
    ).fillna(0)
    # A transparent proxy, not a contractual or discounted-cash-flow valuation.
    remaining_months = np.minimum(
        horizon, np.maximum(1, horizon * (1 - output["churn_probability"]))
    )
    output["estimated_ltv"] = (
        monthly * float(margin) * remaining_months
    ).round(2)
    return output


def add_segments(df, n_clusters=4):
    output = df.copy()
    columns = []
    for column in ["tenure", "MonthlyCharges", "TotalCharges", "churn_probability"]:
        if column in output:
            numeric = pd.to_numeric(output[column], errors="coerce")
            if numeric.notna().any():
                output[column] = numeric
                columns.append(column)

    if len(output) < n_clusters or not columns:
        output["segment"] = "General"
        return output

    matrix = output[columns].replace([np.inf, -np.inf], np.nan)
    matrix = matrix.fillna(matrix.median())
    labels = KMeans(
        n_clusters=n_clusters, random_state=42, n_init=10
    ).fit_predict(StandardScaler().fit_transform(matrix))

    risk_order = (
        pd.DataFrame({"cluster": labels, "risk": output["churn_probability"]})
        .groupby("cluster")["risk"].mean().sort_values()
    )
    names = ["Loyal value", "Growth opportunity", "Watchlist", "At-risk value"]
    mapping = {
        cluster: names[min(index, len(names) - 1)]
        for index, cluster in enumerate(risk_order.index)
    }
    output["segment"] = [mapping[label] for label in labels]
    return output
