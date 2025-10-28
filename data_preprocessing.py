("""Minimal data preprocessing for the Crop Yield project.

This file implements a tiny pipeline that reads the provided CSV, selects a
few columns, does light cleaning and encodes categorical columns with
scikit-learn's OrdinalEncoder so a simple model can be trained quickly.
""")

from typing import Tuple
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder


def load_and_preprocess(path: str) -> Tuple[pd.DataFrame, pd.Series, OrdinalEncoder]:
    df = pd.read_csv(path)
    # Keep a small set of features that exist in the dataset
    df = df[["State_Name", "District_Name", "Crop_Year", "Season", "Crop", "Area", "Production"]]
    # Drop rows with missing target
    df = df.dropna(subset=["Production"])  
    # Fill simple numeric gaps
    df["Area"] = pd.to_numeric(df["Area"], errors="coerce").fillna(0)
    df["Production"] = pd.to_numeric(df["Production"], errors="coerce").fillna(0)

    cat_cols = ["State_Name", "District_Name", "Season", "Crop"]
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    X_cat = encoder.fit_transform(df[cat_cols])
    X_num = df[["Crop_Year", "Area"]].to_numpy()

    import numpy as np
    X = np.hstack([X_cat, X_num])
    y = df["Production"].to_numpy()
    return pd.DataFrame(X), pd.Series(y), encoder


def preprocess_for_predict(df: pd.DataFrame, encoder: OrdinalEncoder):
    # Accepts a small dataframe and returns numpy features compatible with training
    cat_cols = ["State_Name", "District_Name", "Season", "Crop"]
    X_cat = encoder.transform(df[cat_cols])
    X_num = df[["Crop_Year", "Area"]].to_numpy()
    import numpy as np
    return np.hstack([X_cat, X_num])


if __name__ == "__main__":
    # quick smoke test
    X, y, enc = load_and_preprocess("..\\dataset\\Agriculture In India.csv")
    print("Loaded rows:", len(X))

import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import MinMaxScaler

def load_data_from_csv(path, date_col=None, drop_cols=None):
    df = pd.read_csv(path, parse_dates=[date_col] if date_col else None)
    if drop_cols:
        df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    df = df.dropna().reset_index(drop=True)
    return df

def fit_and_save_scaler(values, scaler_path):
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(values.reshape(-1,1))
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    return scaler, scaled

def load_scaler(scaler_path):
    with open(scaler_path, 'rb') as f:
        return pickle.load(f)

def prepare_timeseries_windows(series, window_size=12):
    X, y = [], []
    for i in range(len(series) - window_size):
        X.append(series[i:i+window_size])
        y.append(series[i+window_size])
    X = np.array(X)
    y = np.array(y)
    X = X.reshape((X.shape[0], X.shape[1], 1))
    return X, y
