from __future__ import annotations

import numpy as np

from signbridge.metrics import confusion_matrix, summarize, topk_accuracy


def test_topk_accuracy_counts_a_correct_second_choice():
    targets = np.array([0, 1])
    probabilities = np.array([[0.2, 0.8], [0.9, 0.1]], dtype=np.float32)
    assert topk_accuracy(targets, probabilities, 1) == 0.0
    assert topk_accuracy(targets, probabilities, 2) == 1.0


def test_confusion_matrix_and_summary():
    targets = np.array([0, 0, 1, 1])
    predictions = np.array([0, 1, 1, 1])
    matrix = confusion_matrix(targets, predictions, 2)
    assert matrix.tolist() == [[1, 1], [0, 2]]
    probabilities = np.eye(2)[predictions]
    report = summarize(targets, probabilities, ["zero", "one"])
    assert report["n"] == 4
    assert report["top1"] == 0.75
    assert report["per_class"][0]["recall"] == 0.5
    assert report["per_class"][1]["recall"] == 1.0
