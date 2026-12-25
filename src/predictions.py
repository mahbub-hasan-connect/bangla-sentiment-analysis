"""Collect the probabilities of every model, for the hybrid and the final test."""

import json
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd

from load_data import DATA_DIR
from score import NAMES
from train_simple import MODEL_FILE

KAGGLE_FILE = DATA_DIR / "phase5_predictions.zip"
BANGLABERT_MODELS = ["banglabert", "banglabert_small"]


def read_kaggle_file(split, path=KAGGLE_FILE):
    """Return the table the Kaggle notebook made for "val" or "test"."""
    if not path.exists():
        raise SystemExit(f"Put phase5_predictions.zip from Kaggle here first:\n{path}")
    with ZipFile(path) as bundle, bundle.open(f"predictions_{split}.csv") as file:
        return pd.read_csv(file, encoding="utf-8", keep_default_na=False)


def read_kaggle_speed(path=KAGGLE_FILE):
    with ZipFile(path) as bundle:
        return json.loads(bundle.read("speed.json"))


def load_simple_model():
    if not MODEL_FILE.exists():
        raise SystemExit("The simple model is missing. Run src\\train_simple.py first.")
    return joblib.load(MODEL_FILE)


def all_probabilities(texts, kaggle_table, simple_model):
    """Return {model name: one row per comment, one column per label}."""
    if kaggle_table["text"].tolist() != list(texts):
        raise SystemExit(
            "The comments from Kaggle are not the same as the ones in data\\clean.\n"
            "Run src\\make_test_zip.py, upload that new file to Kaggle and predict again."
        )
    table = {"simple model": simple_model.predict_proba(texts)}
    for model in BANGLABERT_MODELS:
        table[model] = kaggle_table[[f"{model} {name}" for name in NAMES]].to_numpy()
    return table


def average(probabilities, members):
    """The hybrid: the plain average of what its members say."""
    return np.mean([probabilities[name] for name in members], axis=0)


def resampled_macro_f1(true, predicted, rounds=1000, seed=42):
    """Macro-F1 on many random re-draws of the same comments.

    The spread shows how much a score could change by luck. The same seed gives
    every model the same re-draws, so two models can be compared round by round.
    """
    true, predicted = np.asarray(true), np.asarray(predicted)
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(rounds):
        rows = rng.integers(0, len(true), len(true))
        counts = np.bincount(true[rows] * 3 + predicted[rows], minlength=9).reshape(3, 3)
        total = counts.sum(axis=0) + counts.sum(axis=1)
        scores.append(np.mean(2 * counts.diagonal() / np.maximum(total, 1)))
    return np.array(scores)
