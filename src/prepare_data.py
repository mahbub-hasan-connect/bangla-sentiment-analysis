"""Clean every comment and make sure no comment sits in two splits.

Run once:  python src/prepare_data.py
Writes data/clean/train.csv, val.csv and test.csv, used by all later phases,
and data/before_after_20.csv to check the cleaning by eye.
"""

import json

from clean_text import clean_text, compare_key
from load_data import DATA_DIR, load_split

CLEAN_DIR = DATA_DIR / "clean"
REPORT = DATA_DIR.parent / "results" / "cleaning_report.json"
SEED = 42


def add_clean_columns(df):
    """Keep the original text and add the cleaned text and the compare key."""
    return df.assign(
        original=df["text"],
        text=df["text"].map(clean_text),
        key=df["text"].map(compare_key),
    )


def remove_overlap(train, val, test):
    """Drop from train anything in val or test, and from val anything in test.

    Test keeps all its rows, so it is still the official test set.
    """
    val = val[~val["key"].isin(test["key"])]
    train = train[~train["key"].isin(test["key"]) & ~train["key"].isin(val["key"])]
    return train, val


def keep_one_copy(train):
    """Keep one row per comment, with the label most of its copies have.

    If the labels are tied, nobody knows which one is right, so drop them all.
    """
    votes = train.groupby(["key", "label"]).size().rename("votes").reset_index()
    top = votes[votes["votes"] == votes.groupby("key")["votes"].transform("max")]
    winner = top.drop_duplicates("key", keep=False).set_index("key")["label"]

    one = train[train["key"].isin(winner.index)].drop_duplicates("key")
    return one.assign(label=one["key"].map(winner))


def save_examples(train):
    """Save 20 training comments that cleaning changed in a visible way."""
    before = train["original"].str.split().str.join(" ")
    # Most rows only change in how ড়, ঢ় and য় are stored, which looks identical.
    before = before.str.normalize("NFC")
    changed = train[before != train["text"]].sample(20, random_state=SEED)
    changed = changed.rename(columns={"original": "before", "text": "after"})
    # utf-8-sig lets Excel show Bangla correctly
    changed[["before", "after"]].to_csv(
        DATA_DIR / "before_after_20.csv", index=False, encoding="utf-8-sig"
    )


def main():
    raw = {name: add_clean_columns(load_split(name)) for name in ("train", "val", "test")}
    train, val, test = raw["train"], raw["val"], raw["test"]

    fair_train, fair_val = remove_overlap(train, val, test)
    final_train = keep_one_copy(fair_train)

    labels_per_comment = fair_train.groupby("key")["label"].nunique()
    report = {
        "rows before": {name: len(df) for name, df in raw.items()},
        "test comments also in train": int(test["key"].isin(train["key"]).sum()),
        "validation comments also in train": int(val["key"].isin(train["key"]).sum()),
        "test comments also in validation": int(test["key"].isin(val["key"]).sum()),
        "train rows dropped, also in validation or test": len(train) - len(fair_train),
        "validation rows dropped, also in test": len(val) - len(fair_val),
        "train comments with more than one label": int((labels_per_comment > 1).sum()),
        "of those, dropped because labels tied": int(
            fair_train["key"].nunique() - len(final_train)
        ),
        "rows after": {"train": len(final_train), "val": len(fair_val), "test": len(test)},
        "train labels after": {
            str(k): int(v) for k, v in final_train["label"].value_counts().sort_index().items()
        },
    }

    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in [("train", final_train), ("val", fair_val), ("test", test)]:
        df[["text", "label"]].to_csv(CLEAN_DIR / f"{name}.csv", index=False, encoding="utf-8")
    save_examples(train)

    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
