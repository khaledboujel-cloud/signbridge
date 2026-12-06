"""Python port of the Apache-2.0 open LSF alphabet model.

Original model and JavaScript implementation:
https://github.com/CodeEliott/lsf-alphabet (Montagnon & Leonardo, 2026).

The model is a 60 -> 128 -> 64 -> 26 MLP over MediaPipe hand landmarks. It is
an external baseline: SignBridge did not train it, has no access to its
training hand points, and reports the authors' held-out-signer numbers as
external evidence rather than as our own evaluation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).resolve().parents[3] / "assets" / "alphabet" / "letters.json"
SMOOTH = 8


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values)
    exponent = np.exp(shifted)
    return exponent / exponent.sum()


def hand_features(hand: np.ndarray, aspect: float, left_handed: bool = False) -> np.ndarray:
    """Convert 21 MediaPipe hand points into the model's 60 invariant features.

    The wrist is the origin, the hand size is the 3D wrist-to-middle-knuckle
    distance, and x is corrected by the frame aspect ratio. This matches the
    reference JavaScript function bit-for-bit in its arithmetic order as far
    as NumPy floating point allows.
    """

    points = np.asarray(hand, dtype=np.float64)
    if points.shape != (21, 3):
        raise ValueError(f"expected hand landmarks (21, 3), got {points.shape}")
    if not np.isfinite(points).all():
        raise ValueError("hand landmarks contain NaN or infinity")
    wrist = points[0]
    middle = points[9]
    sign = -1.0 if left_handed else 1.0
    delta = middle - wrist
    size = (
        float(np.sqrt((delta[0] * aspect) ** 2 + delta[1] ** 2 + (delta[2] * aspect) ** 2)) or 1e-6
    )
    output = np.empty(60, dtype=np.float64)
    for index, point in enumerate(points[1:], start=0):
        output[index * 3 + 0] = sign * (point[0] - wrist[0]) * aspect / size
        output[index * 3 + 1] = (point[1] - wrist[1]) / size
        output[index * 3 + 2] = (point[2] - wrist[2]) * aspect / size
    return output.astype(np.float32)


@dataclass(frozen=True, slots=True)
class AlphabetPrediction:
    letter: str
    confidence: float
    top3: tuple[tuple[str, float], ...]


class AlphabetClassifier:
    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        payload = json.loads(model_path.read_text(encoding="utf-8"))
        self.letters = [str(letter) for letter in payload["letters"]]
        if len(self.letters) != 26:
            raise ValueError("alphabet model must contain 26 letters")
        self.mean = np.asarray(payload["mean"], dtype=np.float32)
        self.scale = np.asarray(payload["scale"], dtype=np.float32)
        self.layers = [
            (np.asarray(layer["w"], dtype=np.float32), np.asarray(layer["b"], dtype=np.float32))
            for layer in payload["layers"]
        ]
        if self.mean.shape != (60,) or self.scale.shape != (60,):
            raise ValueError("alphabet model normalization arrays must have 60 values")
        self._recent: list[np.ndarray] = []

    def predict_proba(
        self, hand: np.ndarray, aspect: float, left_handed: bool = False
    ) -> np.ndarray:
        x = hand_features(hand, aspect, left_handed)
        z = (x - self.mean) / self.scale
        for index, (weights, bias) in enumerate(self.layers):
            z = z @ weights + bias
            if index < len(self.layers) - 1:
                z = np.maximum(z, 0.0)
        return _softmax(z).astype(np.float32)

    def predict(
        self,
        hand: np.ndarray,
        aspect: float,
        *,
        left_handed: bool = False,
        smooth: bool = True,
    ) -> AlphabetPrediction:
        probability = self.predict_proba(hand, aspect, left_handed)
        if smooth:
            self._recent.append(probability)
            if len(self._recent) > SMOOTH:
                self._recent.pop(0)
            probability = np.mean(self._recent, axis=0)
        order = np.argsort(probability)[::-1][:3]
        top3 = tuple((self.letters[int(index)], float(probability[index])) for index in order)
        return AlphabetPrediction(top3[0][0].upper(), top3[0][1], top3)

    def reset(self) -> None:
        self._recent.clear()
