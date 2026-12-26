"""Train ChurnIQ offline and save everything needed for inference."""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from src.modeling import train_churn_models, score_customers, rank_retention
from src.analysis import estimate_ltv, add_segments


def build_feature_schema(df, feature_columns, numeric_columns):
    schema = {}
    for column in feature_columns:
        series = df[column]
        if column in numeric_columns:
            clean = pd.to_numeric(series, errors="coerce").dropna()
            schema[column] = {
                "type": "numeric",
                "integer": bool(pd.api.types.is_integer_dtype(series)),
                "min": float(clean.min()) if not clean.empty else 0.0,
                "max": float(clean.max()) if not clean.empty else 100.0,
                "default": float(clean.median()) if not clean.empty else 0.0,
            }
        else:
            values = sorted(series.dropna().astype(str).unique().tolist())
            schema[column] = {"type": "categorical", "options": values}
    return schema


def main():
    parser = argparse.ArgumentParser(description="Train the ChurnIQ model offline.")
    parser.add_argument("--data", default="data/Telco-Customer-Churn.csv")
    parser.add_argument("--out", default="models")
    parser.add_argument("--margin", type=float, default=0.65)
    parser.add_argument("--horizon", type=int, default=24)
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Training CSV not found: {data_path}")
    raw = pd.read_csv(data_path)
    result = train_churn_models(raw)
    scored = score_customers(result, raw)
    enriched = add_segments(estimate_ltv(scored, margin=args.margin, horizon=args.horizon))
    queue = rank_retention(enriched)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # The complete fitted pipeline (imputation + encoding + scaling + model) is saved.
    joblib.dump(result["model"], out / "churn_model.joblib")
    queue.to_csv(out / "training_customers_scored.csv", index=False)
    result["comparison"].to_csv(out / "model_comparison.csv", index=False)
    result["importance"].to_csv(out / "feature_importance.csv", index=False)
    result["calibration"].to_csv(out / "calibration.csv", index=False)

    metrics = {
        "selected_model": result["best_name"],
        "threshold": result["threshold"],
        "feature_columns": result["feature_columns"],
        "numeric_columns": result["numeric_columns"],
        "training_rows": int(len(raw)),
        "churn_rate": float(raw["Churn"].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0, "true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0}).mean()),
        **result["metrics"],
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    schema = build_feature_schema(raw, result["feature_columns"], result["numeric_columns"])
    (out / "feature_schema.json").write_text(json.dumps(schema, indent=2))

    quality = pd.DataFrame({
        "data_type": raw.dtypes.astype(str),
        "missing_values": raw.isna().sum(),
        "missing_percent": (raw.isna().mean() * 100).round(2),
        "unique_values": raw.nunique(dropna=True),
    })
    quality.to_csv(out / "training_data_quality.csv", index_label="feature")
    print(json.dumps(metrics, indent=2))
    print(f"\nSaved trained model and inference artifacts to: {out.resolve()}")


if __name__ == "__main__":
    main()
