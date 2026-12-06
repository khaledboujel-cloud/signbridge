"""Prediction buffering and smoothing shared by the webcam demo."""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from signbridge.alphabet.model import AlphabetClassifier, AlphabetPrediction
from signbridge.keypoints import PoseClip, normalize_clip


@dataclass(frozen=True, slots=True)
class SignPrediction:
    label: str
    confidence: float
    top3: tuple[tuple[str, float], ...]


class ProbabilitySmoother:
    """Average recent probabilities and report a top-1 label."""

    def __init__(self, labels: list[str], window: int = 8) -> None:
        if window < 1:
            raise ValueError("window must be positive")
        self.labels = labels
        self.window = window
        self._recent: deque[np.ndarray] = deque(maxlen=window)

    def reset(self) -> None:
        self._recent.clear()

    def update(self, probability: np.ndarray) -> SignPrediction:
        values = np.asarray(probability, dtype=np.float32)
        if values.shape != (len(self.labels),):
            raise ValueError(f"expected {len(self.labels)} probabilities, got {values.shape}")
        self._recent.append(values)
        mean = np.mean(self._recent, axis=0)
        order = np.argsort(mean)[::-1][:3]
        top3 = tuple((self.labels[int(index)], float(mean[index])) for index in order)
        return SignPrediction(top3[0][0], top3[0][1], top3)


class SignSession:
    """Sliding-window isolated-sign classifier for a live pose stream."""

    def __init__(
        self,
        model: Any,
        labels: list[str],
        seq_len: int,
        *,
        use_z: bool = True,
        window: int = 8,
        predict_every: int = 4,
        confidence_threshold: float = 0.0,
    ) -> None:
        self.model = model
        self.labels = labels
        self.seq_len = seq_len
        self.use_z = use_z
        self.predict_every = max(1, predict_every)
        self.confidence_threshold = confidence_threshold
        self.smoother = ProbabilitySmoother(labels, window=window)
        self._poses: deque[np.ndarray] = deque(maxlen=seq_len)
        self._left: deque[np.ndarray | None] = deque(maxlen=seq_len)
        self._right: deque[np.ndarray | None] = deque(maxlen=seq_len)
        self._frame_index = 0

    def reset(self) -> None:
        self._poses.clear()
        self._left.clear()
        self._right.clear()
        self._frame_index = 0
        self.smoother.reset()

    def push(
        self, pose: np.ndarray, left: np.ndarray | None, right: np.ndarray | None
    ) -> SignPrediction | None:
        self._poses.append(pose)
        self._left.append(left)
        self._right.append(right)
        self._frame_index += 1
        if len(self._poses) < self.seq_len or self._frame_index % self.predict_every:
            return None
        clip = PoseClip(
            pose=np.stack(self._poses),
            left_hand=_stack_optional(self._left),
            right_hand=_stack_optional(self._right),
        )
        features = normalize_clip(clip, seq_len=self.seq_len, use_z=self.use_z)
        import torch

        with torch.no_grad():
            logits = self.model(torch.from_numpy(features[None]).float())
            probability = torch.softmax(logits, dim=1)[0].numpy()
        prediction = self.smoother.update(probability)
        if prediction.confidence < self.confidence_threshold:
            return None
        return prediction


def _stack_optional(values: deque[np.ndarray | None]) -> np.ndarray:
    present = [value for value in values if value is not None]
    if not present:
        return np.zeros((len(values), 21, 3), dtype=np.float32)
    template = np.asarray(present[0], dtype=np.float32)
    result = np.zeros((len(values), *template.shape), dtype=np.float32)
    for index, value in enumerate(values):
        if value is not None:
            result[index] = value
    return result


class AlphabetSession:
    def __init__(
        self, classifier: AlphabetClassifier | None = None, *, left_handed: bool = False
    ) -> None:
        self.classifier = classifier or AlphabetClassifier()
        self.left_handed = left_handed

    def reset(self) -> None:
        self.classifier.reset()

    def push(self, hand: np.ndarray, aspect: float) -> AlphabetPrediction:
        return self.classifier.predict(hand, aspect, left_handed=self.left_handed, smooth=True)


class Speaker:
    """Optional local TTS; absence of the optional package is not an error."""

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = enabled
        self._engine = None
        self._lock = threading.Lock()
        if not enabled:
            return
        try:
            import pyttsx3

            self._engine = pyttsx3.init()
            self._engine.setProperty("rate", 170)
        except Exception:  # optional dependency or broken local audio
            self._engine = None

    @property
    def available(self) -> bool:
        return self._engine is not None

    def say(self, text: str) -> None:
        if not text or self._engine is None:
            return

        def run() -> None:
            with self._lock:
                self._engine.say(text)
                self._engine.runAndWait()

        threading.Thread(target=run, daemon=True).start()
