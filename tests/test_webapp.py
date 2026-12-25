import json
import re

import numpy as np
import pytest

import app
from load_data import LABEL_NAMES
from webapp import classifiers as classifiers_module
from webapp import render, texts
from webapp.classifiers import (
    MODEL_REPO,
    MODELS_DIR,
    BanglaBertSmallClassifier,
    SimpleClassifier,
    download_missing,
    load_classifiers,
    softmax,
)
from webapp.page import MAX_CHARACTERS, analyze, build_page
from webapp.scores import load_scores
from webapp.texts import Text, percent

SURE = {"positive": 0.93, "neutral": 0.05, "negative": 0.02}
UNSURE = {"positive": 0.25, "neutral": 0.30, "negative": 0.45}


class FakeClassifier:
    """Stands in for a trained model, so the tests need no model files."""

    def __init__(self, name, results_key, probabilities):
        self.name = name
        self.results_key = results_key
        self.probabilities = probabilities
        self.seen = []

    def predict(self, comment):
        self.seen.append(comment)
        return self.probabilities


@pytest.fixture
def classifiers():
    return {
        "BanglaBERT small": FakeClassifier("BanglaBERT small", "banglabert_small", SURE),
        "Simple model": FakeClassifier("Simple model", "simple model", UNSURE),
    }


@pytest.fixture(scope="module")
def scores():
    return load_scores()


def test_scores_are_the_ones_in_the_results_file(scores):
    saved = json.loads((MODELS_DIR.parent / "results/final_test.json").read_text("utf-8"))

    for name, model in saved["models"].items():
        assert scores[name].macro_f1 == model["macro_f1"]
        assert scores[name].accuracy == model["accuracy"]
        assert scores[name].comments == 1586


@pytest.mark.parametrize(
    ("confidence", "low", "high"),
    [(0.34, 0, 50), (0.4999, 0, 50), (0.5, 50, 60), (0.8999, 80, 90), (0.9, 90, 100), (1, 90, 100)],
)
def test_confidence_falls_in_the_right_band(scores, confidence, low, high):
    band = scores["simple model"].band_for(confidence)

    assert (band.low, band.high) == (low, high)


def test_numbers_use_the_digits_of_each_language():
    assert percent(0.904) == Text("90%", "৯০%")
    assert Text("{n} of 100", "১০০টার {n}টা").fill(n="98") == Text("98 of 100", "১০০টার ৯৮টা")


def test_every_label_has_a_text_and_a_face():
    assert set(texts.LABELS) == set(render.MOUTHS) == set(LABEL_NAMES.values())


def test_sure_result_shows_the_label_without_a_warning(scores):
    html = render.result({"Simple model": SURE}, "Simple model", scores["simple model"])

    assert 'class="verdict positive"' in html
    assert "98 of 100" in html
    assert texts.NOT_SURE.en not in html


def test_unsure_result_says_so_in_both_languages(scores):
    html = render.result({"Simple model": UNSURE}, "Simple model", scores["simple model"])

    assert 'class="verdict negative"' in html
    assert "46 of 100" in html
    assert texts.NOT_SURE.en in html
    assert texts.NOT_SURE.bn in html


def test_the_chosen_model_answers_and_the_other_one_is_shown_below(classifiers, scores):
    html = analyze(classifiers, scores, "খাবার ভালো", "Simple model")
    chosen, other = html.split(texts.OTHER_MODEL.en)

    assert 'class="verdict negative"' in chosen
    assert "BanglaBERT small" in other
    assert 'class="pill positive"' in other


def test_there_is_no_box_for_other_models_when_there_is_only_one(classifiers, scores):
    only = {"Simple model": classifiers["Simple model"]}

    assert texts.OTHER_MODEL.en not in analyze(only, scores, "খাবার ভালো", "Simple model")


def test_chart_bars_are_as_high_as_the_scores(scores):
    models = {
        "BanglaBERT small": scores["banglabert_small"],
        "Simple model": scores["simple model"],
    }
    html = render.comparison(models, scores["banglabert"])
    heights = [float(height) for height in re.findall(r"height:([\d.]+)%", html)]

    values = [model.accuracy for model in models.values()]
    values += [model.macro_f1 for model in models.values()]
    assert heights == pytest.approx([value / render.CHART_TOP * 100 for value in values], abs=0.1)
    assert max(heights) <= 100


@pytest.mark.parametrize(
    ("comment", "message"),
    [
        ("", texts.RESULT_EMPTY),
        ("  \n ", texts.RESULT_EMPTY),
        (None, texts.RESULT_EMPTY),
        ("very good food", texts.RESULT_NOT_BANGLA),
        ("😍 100", texts.RESULT_NOT_BANGLA),
    ],
)
def test_nothing_is_predicted_without_bangla_text(classifiers, scores, comment, message):
    html = analyze(classifiers, scores, comment, "Simple model")

    assert message.en in html
    assert "pill" not in html
    assert classifiers["Simple model"].seen == []


def test_long_comments_are_cut_on_the_server_too(classifiers, scores):
    analyze(classifiers, scores, "ক" * 5000, "Simple model")

    assert len(classifiers["Simple model"].seen[0]) == MAX_CHARACTERS


def test_visitor_text_never_reaches_the_html(classifiers, scores):
    html = analyze(classifiers, scores, "ভালো <script>alert(1)</script>", "Simple model")

    assert "<script" not in html


def test_page_builds_with_one_model(classifiers):
    build_page({"Simple model": classifiers["Simple model"]})


def test_softmax_adds_up_to_one_and_survives_big_numbers():
    probabilities = softmax(np.array([1000.0, 1001.0, 999.0]))

    assert probabilities.sum() == pytest.approx(1)
    assert probabilities.argmax() == 1


@pytest.fixture
def hub(monkeypatch):
    """Replaces Hugging Face. Files in hub.files can be downloaded, all others are missing."""

    class FakeHub:
        def download(self, repo, filename, local_dir):
            self.asked.append((repo, filename))
            if filename not in self.files:
                raise FileNotFoundError(filename)
            local_dir.mkdir(parents=True, exist_ok=True)
            (local_dir / filename).write_text("downloaded")

    fake = FakeHub()
    fake.files, fake.asked = set(), []
    monkeypatch.setattr(classifiers_module, "hf_hub_download", fake.download)
    return fake


def test_only_missing_files_are_downloaded(hub, tmp_path):
    hub.files = {"tokenizer.json"}
    folder = tmp_path / "banglabert_small"
    folder.mkdir()
    (folder / "model.onnx").write_text("already here")

    download_missing(BanglaBertSmallClassifier.files, tmp_path)

    assert hub.asked == [(MODEL_REPO, "tokenizer.json")]
    assert (folder / "tokenizer.json").read_text() == "downloaded"
    assert (folder / "model.onnx").read_text() == "already here"


def test_app_goes_on_without_any_model(hub, tmp_path, scores):
    assert load_classifiers(tmp_path) == {}

    build_page({})
    assert texts.RESULT_NO_MODEL.en in analyze({}, scores, "খাবার ভালো", None)


def test_a_missing_or_damaged_model_does_not_stop_the_other_one(hub, tmp_path, monkeypatch):
    class Working(FakeClassifier):
        files = ("working.bin",)
        name = "Working"

        def __init__(self, models_dir):
            super().__init__(self.name, "simple model", SURE)

    hub.files = {"working.bin", "simple_model.joblib"}  # the downloaded joblib file is not valid
    kinds = (BanglaBertSmallClassifier, SimpleClassifier, Working)
    monkeypatch.setattr(classifiers_module, "CLASSIFIER_KINDS", kinds)

    assert list(load_classifiers(tmp_path)) == ["Working"]


def test_page_names_the_model_that_is_left_out(classifiers):
    def page_html(loaded):
        return json.dumps(build_page(loaded).get_config_file(), ensure_ascii=False)

    only = {"BanglaBERT small": classifiers["BanglaBERT small"]}

    assert "Not available right now: Simple model" in page_html(only)
    assert "Not available right now" not in page_html(classifiers)


@pytest.mark.parametrize(
    ("settings", "address"),
    [
        ({}, ("127.0.0.1", 7860)),
        ({"PORT": "10000"}, ("0.0.0.0", 10000)),
        ({"PORT": "10000", "HOST": "127.0.0.1"}, ("127.0.0.1", 10000)),
    ],
)
def test_app_is_public_only_on_a_hosting_service(monkeypatch, settings, address):
    for name in ("HOST", "PORT"):
        monkeypatch.delenv(name, raising=False)
    for name, value in settings.items():
        monkeypatch.setenv(name, value)

    assert app.server_address() == address


@pytest.mark.skipif(
    not all((MODELS_DIR / name).exists() for name in BanglaBertSmallClassifier.files),
    reason="needs the files from notebooks/04_export.ipynb",
)
def test_banglabert_small_handles_short_long_and_odd_comments():
    model = BanglaBertSmallClassifier(MODELS_DIR)

    for comment in ("ভালো", "খুব ভালো খাবার " * 100, "ভালো\u200c 😍 https://example.com"):
        probabilities = model.predict(comment)
        assert set(probabilities) == set(LABEL_NAMES.values())
        assert sum(probabilities.values()) == pytest.approx(1)
