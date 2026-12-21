from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.ticker import MaxNLocator
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src.data_loader import load_image, load_split
from src.train_baseline import make_dataset


def plot_history(history: dict, save_path: Path | None = None) -> None:
    epochs = range(1, len(history["accuracy"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(epochs, history["accuracy"], label="train")
    axes[0].plot(epochs, history["val_accuracy"], label="val")
    axes[0].set_title("Akurasi")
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
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_title("Matriks konfusi")

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    plt.show()


def report_text(y_true, y_pred, class_names) -> str:
    return classification_report(y_true, y_pred, target_names=class_names, digits=3)


def summarize(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "wrong": int((y_true != y_pred).sum()),
    }


def compare_paired(y_true, pred_a, pred_b) -> dict:
    right_a = pred_a == y_true
    right_b = pred_b == y_true
    only_a = int((right_a & ~right_b).sum())
    only_b = int((~right_a & right_b).sum())
    p_value = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return {
        "both_right": int((right_a & right_b).sum()),
        "only_a_right": only_a,
        "only_b_right": only_b,
        "both_wrong": int((~right_a & ~right_b).sum()),
        "p_value": float(p_value),
    }


def plot_errors(
    split_name: str,
    y_true,
    y_pred,
    class_names,
    max_images: int = 8,
    save_path: Path | None = None,
) -> None:
    items = load_split()["splits"][split_name]
    wrong = np.flatnonzero(y_true != y_pred)[:max_images]

    cols = 4
    rows = max(1, -(-len(wrong) // cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, idx in zip(axes.ravel(), wrong):
        ax.imshow(load_image(items[idx]["path"]))
        ax.set_title(
            f"aktual: {class_names[y_true[idx]]}\nprediksi: {class_names[y_pred[idx]]}",
            fontsize=9,
        )

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    plt.show()
