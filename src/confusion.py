"""Draw a confusion matrix, in the same style for every model."""

import matplotlib

matplotlib.use("Agg")  # draw to a file, no window needed
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from score import NAMES


def save_confusion_picture(matrix, path, model_name, split="validation"):
    """Draw the confusion matrix. Darker means a bigger share of that true label."""
    matrix = pd.DataFrame(matrix, index=NAMES, columns=NAMES)
    share = matrix.div(matrix.sum(axis=1), axis=0)
    blues = LinearSegmentedColormap.from_list("blues", ["#eef5fd", "#2a78d6", "#0d366b"])

    figure, axes = plt.subplots(figsize=(5.6, 5))
    axes.imshow(share, cmap=blues, vmin=0, vmax=1)
    for row in range(3):
        for column in range(3):
            axes.text(
                column,
                row,
                f"{share.iloc[row, column]:.0%}\n({matrix.iloc[row, column]})",
                ha="center",
                va="center",
                color="white" if share.iloc[row, column] > 0.45 else "#0b0b0b",
            )
    axes.set_xticks(range(3), NAMES)
    axes.set_yticks(range(3), NAMES)
    axes.set_xticks([0.5, 1.5], minor=True)
    axes.set_yticks([0.5, 1.5], minor=True)
    axes.grid(which="minor", color="white", linewidth=2)
    axes.tick_params(which="both", length=0)
    axes.spines[:].set_visible(False)
    axes.set_xlabel("Predicted label")
    axes.set_ylabel("True label")
    axes.set_title(f"{model_name} on the {split} set\n% of each true label (comments)")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
