from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import classification_report, confusion_matrix

from src.data_loader import load_split
from src.train_baseline import make_dataset


def plot_history(history: dict, save_path: Path | None = None) -> None:
    epochs = range(1, len(history["accuracy"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(epochs, history["accuracy"], label="train")
    axes[0].plot(epochs, history["val_accuracy"], label="val")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(epochs, history["loss"], label="train")
    axes[1].plot(epochs, history["val_loss"], label="val")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    axes[0].xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[1].xaxis.set_major_locator(MaxNLocator(integer=True))

    best_epoch = int(np.argmin(history["val_loss"])) + 1
    for ax in axes:
        ax.axvline(best_epoch, color="gray", linestyle="--", linewidth=1)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    plt.show()


def predict_split(model, split_name: str, scale: bool = False):
    ds = make_dataset(split_name, shuffle=False, scale=scale)
    probs = model.predict(ds, verbose=0)
    y_pred = probs.argmax(axis=1)
    items = load_split()["splits"][split_name]
    y_true = np.array([item["label"] for item in items])
    return y_true, y_pred


def plot_confusion_matrix(
    y_true, y_pred, class_names, save_path: Path | None = None
) -> None:
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix")

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    plt.show()


def report_text(y_true, y_pred, class_names) -> str:
    return classification_report(y_true, y_pred, target_names=class_names, digits=3)
