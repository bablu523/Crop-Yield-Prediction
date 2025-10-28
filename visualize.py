"""Visualize predicted vs actual Production for a small sample.

Usage: python model\visualize.py
"""

import os
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from data_preprocessing import preprocess_for_predict


def main():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    saved_dir = os.path.join(repo_root, "saved_model")
    model_path = os.path.join(saved_dir, "model.joblib")
    encoder_path = os.path.join(saved_dir, "encoder.joblib")
    dataset_path = os.path.join(repo_root, "dataset", "Agriculture In India.csv")

    model = joblib.load(model_path)
    encoder = joblib.load(encoder_path)

    df = pd.read_csv(dataset_path)
    # Keep a small sample for plotting to keep the chart readable
    df = df.dropna(subset=["Production"]).head(100)

    X = preprocess_for_predict(df, encoder)
    preds = model.predict(X)

    actual = pd.to_numeric(df["Production"], errors="coerce").fillna(0).values

    plt.figure(figsize=(10, 5))
    plt.plot(actual, label="Actual", marker='o', markersize=3)
    plt.plot(preds, label="Predicted", marker='x', markersize=3)
    plt.title("Actual vs Predicted Production (first 100 rows)")
    plt.xlabel("Sample index")
    plt.ylabel("Production")
    plt.legend()

    os.makedirs(saved_dir, exist_ok=True)
    out_path = os.path.join(saved_dir, "predictions.png")
    plt.tight_layout()
    plt.savefig(out_path)
    print(f"Saved visualization to {out_path}")


if __name__ == "__main__":
    main()
