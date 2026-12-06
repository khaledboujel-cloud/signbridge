from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from signbridge.demo.webcam import choose_hand, landmarks_to_array


@dataclass
class Point:
    x: float
    y: float
    z: float


def test_landmarks_to_array_matches_expected_shape():
    points = [Point(0.1, 0.2, 0.0) for _ in range(21)]
    array = landmarks_to_array(points, 21)
    assert array is not None
    assert array.shape == (21, 3)
    assert landmarks_to_array(None, 21) is None
    assert landmarks_to_array(points[:3], 21) is None


def test_choose_hand_prefers_higher_hand():
    left = np.zeros((21, 3), dtype=np.float32)
    right = np.zeros((21, 3), dtype=np.float32)
    left[0, 1] = 0.8
    right[0, 1] = 0.2
    assert choose_hand({"left": left, "right": right}) is right
    assert choose_hand({"left": None, "right": left}) is left
    assert choose_hand({"left": None, "right": None}) is None
