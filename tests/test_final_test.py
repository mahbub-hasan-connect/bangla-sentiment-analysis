from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

import final_test
import try_hybrid
from make_test_zip import pack
from predictions import BANGLABERT_MODELS, all_probabilities, average, resampled_macro_f1
from score import NAMES, score


class FakeModel:
    def predict_proba(self, texts):
        return np.tile([0.2, 0.5, 0.3], (len(texts), 1))


def kaggle_table(texts):
    table = pd.DataFrame({"text": texts})
    for model in BANGLABERT_MODELS:
        for name, value in zip(NAMES, [0.6, 0.1, 0.3]):
            table[f"{model} {name}"] = value
    return table


def sure(labels, confidence=0.9):
    """Probabilities that put most of the weight on the given labels."""
    rest = (1 - confidence) / 2
    return np.where(np.eye(3)[labels] == 1, confidence, rest)


def test_test_labels_never_go_to_kaggle(tmp_path):
    rows = pd.DataFrame({"text": ["খাবার ভালো", "দাম বেশি"], "label": [1, 2]})
    pack(rows, rows, tmp_path / "out.zip")

    with ZipFile(tmp_path / "out.zip") as bundle:
        assert "test.csv" not in bundle.namelist()
        lines = bundle.read("test_text.csv").decode("utf-8").split()
    assert lines[0] == "text"


def test_comments_in_another_order_are_refused():
    texts = ["ক", "খ"]
    assert set(all_probabilities(texts, kaggle_table(texts), FakeModel())) == {
        "simple model",
        *BANGLABERT_MODELS,
    }
    with pytest.raises(SystemExit):
        all_probabilities(texts, kaggle_table(["খ", "ক"]), FakeModel())


def test_average_is_a_plain_mean():
    both = {"a": np.array([[1.0, 0, 0]]), "b": np.array([[0, 1.0, 0]])}
    assert average(both, ["a", "b"]).tolist() == [[0.5, 0.5, 0]]


def test_resampling_uses_the_same_macro_f1_as_score():
    rng = np.random.default_rng(0)
    true, predicted = rng.integers(0, 3, 3000), rng.integers(0, 3, 3000)
    middle = resampled_macro_f1(true, predicted).mean()
    assert middle == pytest.approx(score(true, predicted)["macro_f1"], abs=0.005)


def test_hybrid_joins_only_if_it_beats_banglabert():
    true = np.array([0, 1, 2] * 20)
    wrong = (true + 1) % 3
    helpful = {
        "banglabert": np.where(np.arange(60)[:, None] < 10, sure(wrong, 0.4), sure(true)),
        "banglabert_small": sure(true),
        "simple model": sure(true),
    }
    harmful = {
        "banglabert": sure(true),
        "banglabert_small": sure(wrong, 0.99),
        "simple model": sure(wrong, 0.99),
    }

    assert try_hybrid.choose_hybrid(true, helpful)[1] is not None
    assert try_hybrid.choose_hybrid(true, harmful)[1] is None


def test_the_final_test_refuses_to_run_twice(tmp_path, monkeypatch):
    done = tmp_path / "final_test.json"
    done.write_text("{}")
    monkeypatch.setattr(final_test, "FINAL_FILE", done)
    with pytest.raises(SystemExit, match="already been run"):
        final_test.main()
