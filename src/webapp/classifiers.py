"""Load the trained models behind one shared interface.

Every classifier takes a raw comment and returns the probability of each label.
Each one prepares the text exactly as it was prepared in training.
"""

import logging
from pathlib import Path
from typing import Protocol

import joblib
import numpy as np
import onnxruntime as ort
from normalizer import normalize
from tokenizers import Tokenizer

from clean_text import clean_text
from load_data import LABEL_NAMES

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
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


def load_classifiers(models_dir: Path = MODELS_DIR) -> dict[str, Classifier]:
    """Return {name: classifier} for every model whose files are present, best first."""
    classifiers: dict[str, Classifier] = {}
    for kind in (BanglaBertSmallClassifier, SimpleClassifier):
        missing = [name for name in kind.files if not (models_dir / name).exists()]
        if missing:
            logger.warning("%s is left out. Missing in models: %s", kind.name, ", ".join(missing))
        else:
            classifiers[kind.name] = kind(models_dir)
    if not classifiers:
        raise SystemExit(f"No model found in {models_dir}. See 'Web app' in README.md.")
    logger.info("Models ready: %s", ", ".join(classifiers))
    return classifiers
