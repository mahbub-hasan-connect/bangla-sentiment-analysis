import pytest

from score import score
from train_simple import word_features


def test_macro_f1_counts_every_label_equally():
    # Always answering "positive" is right 4 times out of 6, but is useless
    # for the other two labels, and macro-F1 shows it.
    result = score([1, 1, 1, 1, 0, 2], [1, 1, 1, 1, 1, 1])

    assert result["accuracy"] == pytest.approx(4 / 6, abs=1e-4)
    assert result["f1_per_label"] == {"neutral": 0, "positive": 0.8, "negative": 0}
    assert result["macro_f1"] == pytest.approx(0.8 / 3, abs=1e-4)


def test_confusion_matrix_rows_are_true_labels():
    result = score([0, 0, 1, 2], [2, 0, 1, 2])

    assert result["confusion_matrix"] == [[1, 0, 1], [0, 1, 0], [0, 0, 1]]


def test_word_features_keep_bangla_words_and_emojis_whole():
    split = word_features().build_analyzer()

    assert split("খাবার ভালো 😍") == ["খাবার", "ভালো", "😍", "খাবার ভালো", "ভালো 😍"]
