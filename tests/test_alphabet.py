from __future__ import annotations

import numpy as np

from signbridge.alphabet.model import AlphabetClassifier, hand_features


def make_hand() -> np.ndarray:
    rng = np.random.default_rng(7)
    hand = rng.normal(0.0, 0.02, size=(21, 3)).astype(np.float32)
    hand += np.array([0.5, 0.5, 0.0], dtype=np.float32)
    return hand


def test_hand_features_are_translation_and_scale_invariant():
    hand = make_hand()
    base = hand_features(hand, 4 / 3)
    translated = hand + np.array([0.2, -0.1, 0.05], dtype=np.float32)
    np.testing.assert_allclose(base, hand_features(translated, 4 / 3), atol=1e-5)
    scaled = (hand - hand[0]) * 2.5 + hand[0]
    np.testing.assert_allclose(base, hand_features(scaled, 4 / 3), atol=1e-5)


def test_hand_features_flip_x_for_left_handed_signer():
    hand = make_hand()
    right = hand_features(hand, 1.0, left_handed=False).reshape(20, 3)
    left = hand_features(hand, 1.0, left_handed=True).reshape(20, 3)
    np.testing.assert_allclose(left[:, 0], -right[:, 0], atol=1e-5)
    np.testing.assert_allclose(left[:, 1:], right[:, 1:], atol=1e-5)


def test_classifier_returns_normalized_probabilities_and_top3():
    classifier = AlphabetClassifier()
    prediction = classifier.predict(make_hand(), 4 / 3, smooth=False)
    assert prediction.letter in {letter.upper() for letter in classifier.letters}
    assert 0 <= prediction.confidence <= 1
    assert len(prediction.top3) == 3
    assert abs(sum(score for _, score in prediction.top3)) <= 1.0001
