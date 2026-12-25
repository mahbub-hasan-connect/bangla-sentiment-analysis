"""Load the trained models behind one shared interface.

Every classifier takes a raw comment and returns the probability of each label.
Each one prepares the text exactly as it was prepared in training.
Model files that are not in models/ are downloaded from Hugging Face.
"""

import logging
from pathlib import Path
from typing import Protocol

import joblib
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from normalizer import normalize
from tokenizers import Tokenizer

from clean_text import clean_text
from load_data import LABEL_NAMES

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
MODEL_REPO = "mahbub-hasan-connect/bangla_sentiment_classifier"  # on Hugging Face
MAX_TOKENS = 128  # the same limit as in training


class Classifier(Protocol):
    """What the page needs from a model."""

    name: str  # shown on the page
    results_key: str  # its name in results/final_test.json

    def predict(self, comment: str) -> dict[str, float]:
        """Return {label name: probability}. The probabilities add up to 1."""


class SimpleClassifier:
    """TF-IDF with logistic regression, made by src/train_simple.py."""

    name = "Simple model"
    results_key = "simple model"
    files = ("simple_model.joblib",)

    def __init__(self, models_dir: Path):
        self._model = joblib.load(models_dir / self.files[0])

    def predict(self, comment: str) -> dict[str, float]:
        probabilities = self._model.predict_proba([clean_text(comment)])[0]
        return {
            LABEL_NAMES[number]: float(probability)
            for number, probability in zip(self._model.classes_, probabilities, strict=True)
        }


class BanglaBertSmallClassifier:
    """BanglaBERT small in the ONNX format, made by notebooks/04_export.ipynb.

    ONNX runs without PyTorch, which keeps the app small enough for free hosting.
    """

    name = "BanglaBERT small"
    results_key = "banglabert_small"
    files = ("banglabert_small/model.onnx", "banglabert_small/tokenizer.json")

    def __init__(self, models_dir: Path):
        model_file, tokenizer_file = (str(models_dir / name) for name in self.files)
        self._tokenizer = Tokenizer.from_file(tokenizer_file)
        self._tokenizer.enable_truncation(MAX_TOKENS)
        self._session = ort.InferenceSession(model_file, providers=["CPUExecutionProvider"])

    def predict(self, comment: str) -> dict[str, float]:
        tokens = self._tokenizer.encode(normalize(clean_text(comment)))
        inputs = {
            "input_ids": tokens.ids,
            "attention_mask": tokens.attention_mask,
            "token_type_ids": tokens.type_ids,
        }
        batch = {name: np.array([values], dtype=np.int64) for name, values in inputs.items()}
        logits = self._session.run(["logits"], batch)[0][0]
        return {
            LABEL_NAMES[number]: float(probability)
            for number, probability in enumerate(softmax(logits))
        }


def softmax(logits: np.ndarray) -> np.ndarray:
    """Turn raw model outputs into probabilities that add up to 1."""
    exponents = np.exp(logits - logits.max())
    return exponents / exponents.sum()


CLASSIFIER_KINDS = (BanglaBertSmallClassifier, SimpleClassifier)  # best first


def download_missing(files: tuple[str, ...], models_dir: Path) -> None:
    """Fetch the files that are not in models_dir yet.

    The Hugging Face repo has no folders, so only the last part of each path is its name there.
    """
    for path in (models_dir / name for name in files):
        if not path.exists():
            logger.info("Downloading %s from %s", path.name, MODEL_REPO)
            hf_hub_download(MODEL_REPO, path.name, local_dir=path.parent)


def load_classifiers(models_dir: Path = MODELS_DIR) -> dict[str, Classifier]:
    """Return {name: classifier} for every model that could be loaded, best first.

    A model that fails is left out, so one bad file or download never stops the app.
    """
    classifiers: dict[str, Classifier] = {}
    for kind in CLASSIFIER_KINDS:
        try:
            download_missing(kind.files, models_dir)
            classifiers[kind.name] = kind(models_dir)
        except Exception as error:  # network, missing file or damaged file
            logger.warning("%s is left out. %s: %s", kind.name, type(error).__name__, error)
    if classifiers:
        logger.info("Models ready: %s", ", ".join(classifiers))
    else:
        logger.error("No model could be loaded. See 'Web app' in README.md.")
    return classifiers
