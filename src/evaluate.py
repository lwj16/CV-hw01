from __future__ import annotations

from pathlib import Path

import numpy as np

from .data import BatchIterator
from .model import MLPClassifier


FASHION_LABELS = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


def predict(model: MLPClassifier, data_loader: BatchIterator) -> tuple[np.ndarray, np.ndarray]:
    predictions: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for batch_x, batch_y in data_loader:
        logits = model(batch_x).data
        predictions.append(np.argmax(logits, axis=1))
        labels.append(batch_y)
    return np.concatenate(predictions), np.concatenate(labels)


def accuracy_score(predictions: np.ndarray, labels: np.ndarray) -> float:
    return float((predictions == labels).mean())


def cross_entropy_from_logits(logits: np.ndarray, labels: np.ndarray) -> float:
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True) + 1e-12)
    return float(-log_probs[np.arange(labels.shape[0]), labels].mean())


def evaluate_loss_and_accuracy(model: MLPClassifier, data_loader: BatchIterator) -> tuple[float, float, np.ndarray, np.ndarray]:
    predictions: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    batch_losses: list[float] = []

    for batch_x, batch_y in data_loader:
        logits = model(batch_x).data
        predictions.append(np.argmax(logits, axis=1))
        labels_list.append(batch_y)
        batch_losses.append(cross_entropy_from_logits(logits, batch_y))

    predictions_array = np.concatenate(predictions)
    labels_array = np.concatenate(labels_list)
    return float(np.mean(batch_losses)), accuracy_score(predictions_array, labels_array), predictions_array, labels_array


def confusion_matrix(predictions: np.ndarray, labels: np.ndarray, num_classes: int = 10) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for true_label, predicted_label in zip(labels, predictions, strict=False):
        matrix[true_label, predicted_label] += 1
    return matrix


def load_checkpoint(path: str | Path) -> dict[str, np.ndarray]:
    checkpoint = np.load(path, allow_pickle=False)
    return {key: checkpoint[key] for key in checkpoint.files}


def format_confusion_matrix(matrix: np.ndarray) -> str:
    header = "      " + " ".join(f"{idx:>5}" for idx in range(matrix.shape[1]))
    rows = [header]
    for index, row in enumerate(matrix):
        rows.append(f"{index:>5} " + " ".join(f"{value:>5}" for value in row))
    return "\n".join(rows)
