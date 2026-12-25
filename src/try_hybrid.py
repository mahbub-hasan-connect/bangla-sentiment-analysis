"""Optional: check on the validation set if averaging models helps.

Run:  python src/try_hybrid.py   (before final_test.py)

A hybrid averages the probabilities of several models. It joins the final test
only if it beats BanglaBERT alone on validation. The test set is not opened.
Writes results/hybrid.json, which final_test.py reads.
"""

import json

from predictions import (
    all_probabilities,
    average,
    load_simple_model,
    read_kaggle_file,
    resampled_macro_f1,
)
from score import score
from train_simple import RESULTS, load_clean

HYBRID_FILE = RESULTS / "hybrid.json"
FINAL_FILE = RESULTS / "final_test.json"
CANDIDATES = [
    ["banglabert", "simple model"],
    ["banglabert", "banglabert_small"],
    ["banglabert", "banglabert_small", "simple model"],
]


def choose_hybrid(true, probabilities):
    """Score every candidate. Return the scores and the winner's members, or None."""
    alone = probabilities["banglabert"].argmax(axis=1)
    alone_rounds = resampled_macro_f1(true, alone)
    alone_f1 = score(true, alone)["macro_f1"]

    tried = []
    for members in CANDIDATES:
        predicted = average(probabilities, members).argmax(axis=1)
        result = score(true, predicted)
        wins = (resampled_macro_f1(true, predicted) > alone_rounds).mean()
        tried.append(
            {
                "members": members,
                "accuracy": result["accuracy"],
                "macro_f1": result["macro_f1"],
                "beats banglabert in this share of re-draws": round(float(wins), 3),
            }
        )
    best = max(tried, key=lambda row: row["macro_f1"])
    return tried, best["members"] if best["macro_f1"] > alone_f1 else None


def main():
    if FINAL_FILE.exists():
        raise SystemExit("The final test has already been run, so it is too late to choose.")
    val = load_clean("val")
    probabilities = all_probabilities(val["text"], read_kaggle_file("val"), load_simple_model())
    single = {
        name: {key: score(val["label"], p.argmax(axis=1))[key] for key in ("accuracy", "macro_f1")}
        for name, p in probabilities.items()
    }
    tried, chosen = choose_hybrid(val["label"], probabilities)

    report = {
        "scored on": "validation set (the test set was not used)",
        "single models": single,
        "hybrids tried": tried,
        "chosen": chosen,
    }
    HYBRID_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("Validation scores                                   accuracy  macro-F1")
    for name, row in single.items():
        print(f"{name:<51} {row['accuracy']:.4f}    {row['macro_f1']:.4f}")
    for row in tried:
        name = " + ".join(row["members"])
        wins = row["beats banglabert in this share of re-draws"]
        print(
            f"{name:<51} {row['accuracy']:.4f}    {row['macro_f1']:.4f}"
            f"   beats banglabert in {wins:.0%} of re-draws"
        )
    if chosen:
        print(f"\nThe hybrid {' + '.join(chosen)} will join the final test.")
    else:
        print("\nNo hybrid beats banglabert alone, so none joins the final test.")


if __name__ == "__main__":
    main()
