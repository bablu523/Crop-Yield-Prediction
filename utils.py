("""Utility helpers for the model package.""")

import os


def saved_model_path(filename: str) -> str:
    return os.path.join("..", "saved_model", filename)

import pickle
import os

def save_pickle(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(obj, f)

def load_pickle(path):
    with open(path, 'rb') as f:
        return pickle.load(f)
