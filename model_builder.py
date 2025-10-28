("""Tiny model builder that trains a RandomForestRegressor and saves it.""")

from sklearn.ensemble import RandomForestRegressor
from joblib import dump, load


def build_and_train(X, y):
    model = RandomForestRegressor(n_estimators=50, random_state=42)
    model.fit(X, y)
    return model


def save_model(model, path: str):
    dump(model, path)


def load_model(path: str):
    return load(path)


if __name__ == "__main__":
    print("model_builder module")

