"""
utils.py
--------
Plotting and helper utilities shared by train.py and predict.py.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

from . import config


def plot_training_history(history, save_path=None):
    """
    Plots accuracy and loss curves for training and validation sets.

    Parameters
    ----------
    history : keras.callbacks.History or dict with keys
              'accuracy', 'val_accuracy', 'loss', 'val_loss'
    save_path : str, optional. If given, the figure is saved to disk.
    """
    hist = history.history if hasattr(history, "history") else history

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(hist["accuracy"], label="Train Accuracy", linewidth=2)
    axes[0].plot(hist["val_accuracy"], label="Validation Accuracy", linewidth=2)
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.3)

    axes[1].plot(hist["loss"], label="Train Loss", linewidth=2)
    axes[1].plot(hist["val_loss"], label="Validation Loss", linewidth=2)
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved training history plot -> {save_path}")
    plt.show()
    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, class_names, save_path=None):
    """
    Plots a confusion matrix heatmap.

    Parameters
    ----------
    y_true, y_pred : array-like of int class indices
    class_names : list of str
    save_path : str, optional
    """
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Annotate cells for small matrices (e.g. 10x10 MNIST) for readability.
    if len(class_names) <= 15:
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j, i, format(cm[i, j], "d"),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=8,
                )

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved confusion matrix -> {save_path}")
    plt.show()
    plt.close(fig)


def plot_sample_predictions(images, true_labels, pred_labels, class_names,
                             num_samples=16, save_path=None):
    """
    Displays a grid of handwritten images alongside the model's predicted
    label and the true label. Correct predictions are shown in green,
    incorrect ones in red.

    Parameters
    ----------
    images : np.ndarray shape (N, H, W) or (N, H, W, 1), pixel range [0,1] or [0,255]
    true_labels, pred_labels : array-like of int class indices
    class_names : list of str
    num_samples : int, how many images to display (perfect square preferred)
    save_path : str, optional
    """
    n = min(num_samples, len(images))
    grid_size = int(np.ceil(np.sqrt(n)))

    fig, axes = plt.subplots(grid_size, grid_size, figsize=(2.2 * grid_size, 2.4 * grid_size))
    axes = np.array(axes).reshape(-1)

    for idx in range(grid_size * grid_size):
        ax = axes[idx]
        ax.axis("off")
        if idx >= n:
            continue

        img = images[idx]
        if img.ndim == 3:
            img = img.squeeze(-1)

        true_c = class_names[int(true_labels[idx])]
        pred_c = class_names[int(pred_labels[idx])]
        correct = true_c == pred_c

        ax.imshow(img, cmap="gray")
        ax.set_title(
            f"Pred: {pred_c} | True: {true_c}",
            color="green" if correct else "red",
            fontsize=10,
        )

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved sample predictions grid -> {save_path}")
    plt.show()
    plt.close(fig)


def plot_single_prediction(image, predicted_class, confidence, class_names,
                            probabilities=None, save_path=None):
    """
    Displays a single handwritten character image next to a bar chart of
    the model's class probabilities (useful for a "live demo" feel).

    Parameters
    ----------
    image : np.ndarray (H, W) or (H, W, 1)
    predicted_class : int
    confidence : float (0-1)
    class_names : list of str
    probabilities : np.ndarray shape (num_classes,), optional
    save_path : str, optional
    """
    if image.ndim == 3:
        image = image.squeeze(-1)

    fig, axes = plt.subplots(1, 2 if probabilities is not None else 1,
                              figsize=(9, 4) if probabilities is not None else (4, 4))

    if probabilities is not None:
        ax_img, ax_bar = axes
    else:
        ax_img = axes

    ax_img.imshow(image, cmap="gray")
    ax_img.axis("off")
    ax_img.set_title(
        f"Prediction: {class_names[predicted_class]}\nConfidence: {confidence*100:.2f}%",
        fontsize=12,
    )

    if probabilities is not None:
        bars = ax_bar.bar(class_names, probabilities, color="#4C72B0")
        bars[predicted_class].set_color("#DD3333")
        ax_bar.set_ylim(0, 1)
        ax_bar.set_ylabel("Probability")
        ax_bar.set_title("Class Probabilities")
        ax_bar.tick_params(axis="x", rotation=0)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved single prediction plot -> {save_path}")
    plt.show()
    plt.close(fig)
