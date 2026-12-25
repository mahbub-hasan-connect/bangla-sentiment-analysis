"""One scoring function, so every model in the project is measured the same way."""

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from load_data import LABEL_NAMES

LABELS = list(LABEL_NAMES)
NAMES = list(LABEL_NAMES.values())


def score(true, predicted):
    """Return accuracy, macro-F1, the F1 of each label and the confusion matrix.

    In the confusion matrix, rows are the true labels and columns are the
    predicted ones, both in the order neutral, positive, negative.
    """
    each = f1_score(true, predicted, labels=LABELS, average=None, zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(true, predicted)), 4),
        "macro_f1": round(float(each.mean()), 4),
        "f1_per_label": {name: round(float(f1), 4) for name, f1 in zip(NAMES, each)},
        "confusion_matrix": confusion_matrix(true, predicted, labels=LABELS).tolist(),
    }
