"""The final test: score every finished model on the test set, once.

Run:  python src/final_test.py

Needs data/phase5_predictions.zip from Kaggle and models/simple_model.joblib.
It refuses to run twice, because changing a model after seeing its test score
would make that score unfair. Writes:
  results/final_test.json             all scores, speed and size
  results/final_test_confusion.png    where the main model goes wrong
  data/test_predictions.csv           what every model said about every comment
  data/test_mistakes_50.csv           50 random mistakes of the main model
  data/phase5_results.zip             all of the above in one file
"""

import json
import time
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from confusion import save_confusion_picture
from load_data import DATA_DIR, LABEL_NAMES
from predictions import (
    all_probabilities,
    average,
    load_simple_model,
    read_kaggle_file,
    read_kaggle_speed,
    resampled_macro_f1,
)
from score import score
from train_simple import MODEL_FILE, RESULTS, load_clean
from try_hybrid import FINAL_FILE, HYBRID_FILE

SEED = 42
SPEED_COMMENTS = 200
BANDS = [0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]  # confidence, from unsure to sure


def measure_simple_model(model, texts):
    """Time the simple model on one comment at a time, like the web app will."""
    model.predict_proba(texts[:1])  # the first call is always slower
    times = []
    for text in texts[:SPEED_COMMENTS]:
        start = time.perf_counter()
        model.predict_proba([text])
        times.append(time.perf_counter() - start)
    return {
        "milliseconds per comment": round(float(np.median(times)) * 1000, 2),
        "size in MB": round(MODEL_FILE.stat().st_size / 1e6, 1),
        "measured on": "own PC",
    }


def confidence_check(true, probabilities):
    """For each confidence band: how many comments, and how often the model was right."""
    right = probabilities.argmax(axis=1) == np.asarray(true)
    band = pd.cut(probabilities.max(axis=1), BANDS)
    table = pd.DataFrame({"band": band, "right": right}).groupby("band", observed=True)["right"]
    return [
        {
            "confidence": f"{b.left:.0%} to {b.right:.0%}",
            "comments": int(n),
            "right": round(float(r), 3),
        }
        for b, n, r in zip(table.size().index, table.size(), table.mean())
    ]


def final_report(true, probabilities, common_label, main_model):
    """Score every model, and compare the main model with each of the others."""
    predicted = {name: p.argmax(axis=1) for name, p in probabilities.items()}
    rounds = {name: resampled_macro_f1(true, p) for name, p in predicted.items()}
    models = {}
    for name, p in predicted.items():
        low, high = np.percentile(rounds[name], [2.5, 97.5])
        models[name] = {
            **score(true, p),
            "macro_f1 95% range": [round(float(low), 3), round(float(high), 3)],
            "main model beats it in this share of re-draws": None
            if name == main_model
            else round(float((rounds[main_model] > rounds[name]).mean()), 3),
            "confidence check": confidence_check(true, probabilities[name]),
        }
    return {
        "scored on": "test set, once",
        "main model (chosen on validation)": main_model,
        "always guess the most common training label": score(true, [common_label] * len(true)),
        "models": models,
    }


def prediction_table(test, probabilities):
    """One row per comment: the true label, then each model's answer and confidence."""
    table = pd.DataFrame({"text": test["text"], "true": test["label"].map(LABEL_NAMES)})
    for name, p in probabilities.items():
        table[name] = [LABEL_NAMES[number] for number in p.argmax(axis=1)]
        for number, label in LABEL_NAMES.items():
            table[f"{name} {label}"] = p[:, number].round(4)
    return table


def main():
    if FINAL_FILE.exists():
        raise SystemExit(f"The final test has already been run. The scores are in:\n{FINAL_FILE}")

    # Check that everything is ready before the test labels are used.
    test = load_clean("test")
    simple_model = load_simple_model()
    probabilities = all_probabilities(test["text"], read_kaggle_file("test"), simple_model)
    speed = {
        "simple model": measure_simple_model(simple_model, load_clean("val")["text"].tolist()),
        **read_kaggle_speed(),
    }
    main_model = "banglabert"
    if HYBRID_FILE.exists():
        members = json.loads(HYBRID_FILE.read_text(encoding="utf-8"))["chosen"]
        if members:
            main_model = "hybrid"
            probabilities["hybrid"] = average(probabilities, members)
    common_label = int(load_clean("train")["label"].mode()[0])

    report = final_report(test["label"], probabilities, common_label, main_model)
    if main_model == "hybrid":
        report["hybrid members"] = members
    report["speed and size"] = speed

    table = prediction_table(test, probabilities)
    wrong = table[table["true"] != table[main_model]]
    fifty = wrong.sample(min(50, len(wrong)), random_state=SEED).assign(group="")

    predictions_file = DATA_DIR / "test_predictions.csv"
    mistakes_file = DATA_DIR / "test_mistakes_50.csv"
    picture = RESULTS / "final_test_confusion.png"
    # utf-8-sig lets Excel show Bangla correctly
    table.to_csv(predictions_file, index=False, encoding="utf-8-sig")
    fifty.to_csv(mistakes_file, index=False, encoding="utf-8-sig")
    matrix = report["models"][main_model]["confusion_matrix"]
    save_confusion_picture(matrix, picture, main_model, split="test")
    FINAL_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")

    with ZipFile(DATA_DIR / "phase5_results.zip", "w", ZIP_DEFLATED) as bundle:
        for path in (FINAL_FILE, HYBRID_FILE, picture, predictions_file, mistakes_file):
            if path.exists():
                bundle.write(path, path.name)

    print("Test scores          accuracy  macro-F1  95% range        ms per comment  MB")
    row = report["always guess the most common training label"]
    print(f"{'most common label':<20} {row['accuracy']:.4f}    {row['macro_f1']:.4f}")
    for name, row in report["models"].items():
        low, high = row["macro_f1 95% range"]
        cost = speed.get(name, {})
        print(
            f"{name:<20} {row['accuracy']:.4f}    {row['macro_f1']:.4f}    {low:.3f} to {high:.3f}"
            f"   {cost.get('milliseconds per comment', '-'):<15} {cost.get('size in MB', '-')}"
        )
    print(f"\nSend this file next: {DATA_DIR / 'phase5_results.zip'}")


if __name__ == "__main__":
    main()
