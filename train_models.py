("""Train a simple model and save it to disk.

Usage: python train_models.py
""")

from data_preprocessing import load_and_preprocess
from model_builder import build_and_train, save_model
import os


def main():
    # Resolve paths relative to this script file so the script works when run
    # from any working directory.
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    dataset = os.path.join(repo_root, "dataset", "Agriculture In India.csv")
    X, y, encoder = load_and_preprocess(dataset)
    model = build_and_train(X, y)
    saved_dir = os.path.join(repo_root, "saved_model")
    os.makedirs(saved_dir, exist_ok=True)
    save_model(model, os.path.join(saved_dir, "model.joblib"))
    # Save encoder
    import joblib
    joblib.dump(encoder, os.path.join(saved_dir, "encoder.joblib"))
    print("Training complete. Model saved to saved_model/model.joblib")


if __name__ == "__main__":
    main()

