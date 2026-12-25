"""Read the final test scores that the page shows next to each prediction."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

RESULTS_FILE = Path(__file__).resolve().parents[2] / "results" / "final_test.json"


@dataclass(frozen=True)
class ConfidenceBand:
    """How often a model was right when its confidence was in one range."""

    low: int  # in percent
    high: int
    right: float  # share of correct answers, from 0 to 1


@dataclass(frozen=True)
class TestScores:
    __test__ = False  # not a test class, although pytest would think so

    macro_f1: float
    accuracy: float
    comments: int  # how many test comments there were
    bands: tuple[ConfidenceBand, ...]

    def band_for(self, confidence: float) -> ConfidenceBand:
        """Return the band that holds a confidence between 0 and 1."""
        percent = confidence * 100
        for band in self.bands:
            if percent < band.high:
                return band
        return self.bands[-1]  # exactly 100%


def load_scores(path: Path = RESULTS_FILE) -> dict[str, TestScores]:
    """Return {name in the results file: scores}."""
    models = json.loads(path.read_text(encoding="utf-8"))["models"]
    return {name: _read_model(entry) for name, entry in models.items()}


def _read_model(entry: dict) -> TestScores:
    bands = []
    for row in entry["confidence check"]:
        low, high = map(int, re.findall(r"\d+", row["confidence"]))
        bands.append(ConfidenceBand(low, high, row["right"]))
    comments = sum(map(sum, entry["confusion_matrix"]))
    return TestScores(entry["macro_f1"], entry["accuracy"], comments, tuple(bands))
