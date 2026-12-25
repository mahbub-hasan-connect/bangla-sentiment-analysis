"""Train the simple model: TF-IDF features with logistic regression.

Run:  python src/train_simple.py   (takes a few minutes)

Learns from data/clean/train.csv and chooses its settings on val.csv.
The test file is never opened here. Writes:
  results/simple_model.json              every setting tried, and the scores
  results/simple_model_confusion.png     where the chosen model goes wrong
  models/simple_model.joblib             the chosen model, for the web app
  data/simple_model_mistakes.csv         validation mistakes, surest first
"""

import json

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

from confusion import save_confusion_picture
from load_data import DATA_DIR, LABEL_NAMES
from prepare_data import CLEAN_DIR
from score import score

ROOT = DATA_DIR.parent
RESULTS = ROOT / "results"
MODEL_FILE = ROOT / "models" / "simple_model.joblib"

# How strongly the model is held back from memorising. Bigger = simpler model.
ALPHAS = [10, 3, 1, 0.3]
# "balanced" makes mistakes on the rarer labels cost more during training.
CLASS_WEIGHTS = [None, "balanced"]


def word_features():
    """Single words and pairs of neighbouring words."""
    # The default pattern breaks Bangla words at vowel signs, so split on spaces.
    return TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 2), sublinear_tf=True)


def character_features():
    """Pieces of 2 to 5 characters inside words, found in at least 2 comments."""
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)


FEATURES = {
    "words": word_features,
    "characters": character_features,
    "words + characters": lambda: make_union(word_features(), character_features()),
}


def load_clean(name):
    return pd.read_csv(CLEAN_DIR / f"{name}.csv", encoding="utf-8", keep_default_na=False)


def try_all_settings(train, val):
    """Train once per combination. Return the results and the best model."""
    tried, best_model, best_f1 = [], None, -1
    for name, make_features in FEATURES.items():
        features = make_features()
        train_x = features.fit_transform(train["text"])  # learns words from train only
        val_x = features.transform(val["text"])
        for alpha in ALPHAS:
            for class_weight in CLASS_WEIGHTS:
                classifier = LogisticRegression(
                    alpha=alpha, class_weight=class_weight, max_iter=1000
                ).fit(train_x, train["label"])
                result = score(val["label"], classifier.predict(val_x))
                tried.append(
                    {
                        "features": name,
                        "alpha": alpha,
                        "class_weight": class_weight,
                        "accuracy": result["accuracy"],
                        "macro_f1": result["macro_f1"],
                    }
                )
                print(
                    f"{name:<20} alpha={alpha:<4} weight={class_weight or 'none':<9}"
                    f" macro-F1 {result['macro_f1']:.4f}"
                )
                if result["macro_f1"] > best_f1:
                    best_f1 = result["macro_f1"]
                    best_model = make_pipeline(features, classifier)
    return tried, best_model


def save_mistakes(model, val, path):
    """Save the wrong answers, with the ones the model was surest about on top."""
    table = val.assign(
        true=val["label"].map(LABEL_NAMES),
        predicted=pd.Series(model.predict(val["text"]), index=val.index).map(LABEL_NAMES),
        confidence=model.predict_proba(val["text"]).max(axis=1).round(3),
    )
    wrong = table[table["true"] != table["predicted"]]
    wrong = wrong.sort_values("confidence", ascending=False)
    # utf-8-sig lets Excel show Bangla correctly
    wrong[["text", "true", "predicted", "confidence"]].to_csv(
        path, index=False, encoding="utf-8-sig"
    )


def main():
    train, val = load_clean("train"), load_clean("val")

    baseline = DummyClassifier(strategy="most_frequent").fit(train["text"], train["label"])
    baseline_score = score(val["label"], baseline.predict(val["text"]))

    tried, model = try_all_settings(train, val)
    best = max(tried, key=lambda row: row["macro_f1"])
    model_score = score(val["label"], model.predict(val["text"]))

    report = {
        "scored on": "validation set (the test set was not used)",
        "always guess the most common label": baseline_score,
        "best simple model": {
            "settings": {key: best[key] for key in ("features", "alpha", "class_weight")},
            **model_score,
            "macro_f1 on its own training data": score(
                train["label"], model.predict(train["text"])
            )["macro_f1"],
        },
        "all settings tried": sorted(tried, key=lambda row: -row["macro_f1"]),
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "simple_model.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    save_confusion_picture(
        model_score["confusion_matrix"],
        RESULTS / "simple_model_confusion.png",
        "Simple model",
    )
    save_mistakes(model, val, DATA_DIR / "simple_model_mistakes.csv")
    MODEL_FILE.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_FILE, compress=3)

    print("\nValidation scores          accuracy  macro-F1")
    for name, row in [("most common label", baseline_score), ("best simple model", model_score)]:
        print(f"{name:<26} {row['accuracy']:.4f}    {row['macro_f1']:.4f}")
    print(f"\nBest settings: {report['best simple model']['settings']}")


if __name__ == "__main__":
    main()
