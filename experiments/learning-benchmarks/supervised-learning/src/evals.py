import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, f1_score, balanced_accuracy_score,
    classification_report, ConfusionMatrixDisplay,
)

LABELS = [1, 2, 3, 4, 5]


def get_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
    }


def get_class_report(y_true, y_pred):
    report = classification_report(
        y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0
    )
    return pd.DataFrame(report).T.loc[[str(label) for label in LABELS]]


def plot_confusion(y_true, y_pred, title="Confusion matrix"):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, normalize in zip(axes, [None, "true"]):
        ConfusionMatrixDisplay.from_predictions(
            y_true, y_pred, labels=LABELS, normalize=normalize,
            cmap="cividis", colorbar=False, ax=ax,
            values_format="d" if normalize is None else ".2f",
        )
        ax.set_title("Counts" if normalize is None else "Row proportions")
    fig.suptitle(title)
    fig.tight_layout()
    return fig
