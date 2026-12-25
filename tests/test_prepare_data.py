import pandas as pd

from prepare_data import add_clean_columns, keep_one_copy, remove_overlap


def make(rows):
    return add_clean_columns(pd.DataFrame(rows, columns=["text", "label"]))


def test_no_comment_is_left_in_two_splits():
    test = make([("খাবার ভালো", 1)])
    val = make([("খাবার ভালো !", 1), ("দাম বেশি", 2)])
    train = make([("খাবার  ভালো", 1), ("দাম বেশি ।", 2), ("আবার আসব", 1)])

    new_train, new_val = remove_overlap(train, val, test)

    assert new_val["text"].tolist() == ["দাম বেশি"]
    assert new_train["text"].tolist() == ["আবার আসব"]


def test_copies_take_the_majority_label_and_ties_are_dropped():
    train = make(
        [
            ("খাবার ভালো", 0),
            ("খাবার ভালো", 1),
            ("খাবার ভালো !", 1),
            ("দাম বেশি", 0),
            ("দাম বেশি", 2),
            ("আবার আসব", 1),
        ]
    )

    result = keep_one_copy(train)

    assert dict(zip(result["text"], result["label"])) == {"খাবার ভালো": 1, "আবার আসব": 1}
