from __future__ import annotations

import numpy as np

from signbridge.demo.engine import ProbabilitySmoother, _stack_optional


def test_probability_smoother_returns_top3_and_reset():
    smoother = ProbabilitySmoother(["a", "b", "c"], window=2)
    first = smoother.update(np.array([0.1, 0.8, 0.1], dtype=np.float32))
    assert first.label == "b"
    second = smoother.update(np.array([0.9, 0.05, 0.05], dtype=np.float32))
    assert second.label == "a"
    assert len(second.top3) == 3
    smoother.reset()
    third = smoother.update(np.array([0.1, 0.1, 0.8], dtype=np.float32))
    assert third.label == "c"


def test_stack_optional_fills_missing_hand_frames_with_zeros():
    values = [
        np.ones((21, 3), dtype=np.float32),
        None,
        np.full((21, 3), 2.0, dtype=np.float32),
    ]
    stacked = _stack_optional(__import__("collections").deque(values, maxlen=3))
    assert stacked.shape == (3, 21, 3)
    assert stacked[1].sum() == 0
