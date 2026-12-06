"""Evaluation metrics that keep class-level failures visible."""

from __future__ import annotations

import numpy as np


def topk_accuracy(targets: np.ndarray, probabilities: np.ndarray, k: int = 1) -> float:
    targets = np.asarray(targets, dtype=np.int64)
    probabilities = np.asarray(probabilities)
    if probabilities.ndim != 2 or probabilities.shape[0] != targets.size:
        raise ValueError("probabilities must be (N, C) and match targets")
    k = min(k, probabilities.shape[1])
    top = np.argpartition(-probabilities, kth=k - 1, axis=1)[:, :k]
    return float(np.mean(np.any(top == targets[:, None], axis=1)))


def confusion_matrix(targets: np.ndarray, predictions: np.ndarray, n_classes: int) -> np.ndarray:
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    for target, prediction in zip(targets, predictions, strict=True):
        matrix[int(target), int(prediction)] += 1
    return matrix


def per_class_report(
    targets: np.ndarray,
    predictions: np.ndarray,
    labels: list[str],
) -> list[dict[str, float | int | str]]:
    matrix = confusion_matrix(targets, predictions, len(labels))
    result: list[dict[str, float | int | str]] = []
    for index, label in enumerate(labels):
        true_positive = int(matrix[index, index])
        support = int(matrix[index].sum())
        predicted = int(matrix[:, index].sum())
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        result.append(
            {
                "label": label,
                "support": support,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
            }
        )
    return result


def macro_f1(report: list[dict[str, float | int | str]]) -> float:
    return float(np.mean([float(item["f1"]) for item in report])) if report else 0.0


def summarize(
    targets: np.ndarray,
    probabilities: np.ndarray,
    labels: list[str],
) -> dict[str, object]:
    predictions = np.argmax(probabilities, axis=1)
    report = per_class_report(targets, predictions, labels)
    return {
        "n": len(targets),
        "top1": round(topk_accuracy(targets, probabilities, 1), 4),
        "top5": round(topk_accuracy(targets, probabilities, 5), 4),
        "macro_f1": round(macro_f1(report), 4),
        "per_class": report,
        "confusion": confusion_matrix(targets, predictions, len(labels)).tolist(),
    }
