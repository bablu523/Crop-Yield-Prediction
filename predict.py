("""Small prediction helper to load saved model and encoder and predict on testData.csv""")

import os
import pandas as pd
import joblib
from data_preprocessing import preprocess_for_predict


def main():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    model = joblib.load(os.path.join(repo_root, "saved_model", "model.joblib"))
    encoder = joblib.load(os.path.join(repo_root, "saved_model", "encoder.joblib"))
    test = pd.read_csv(os.path.join(repo_root, "dataset", "testData.csv"))
    # limit rows for speed
    test_small = test.head(20)
    X = preprocess_for_predict(test_small, encoder)
    preds = model.predict(X)
    print("Predictions (first 10):", preds[:10])


if __name__ == "__main__":
    main()

