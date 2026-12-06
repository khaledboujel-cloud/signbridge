from __future__ import annotations

import numpy as np

from signbridge.keypoints import (
    NUM_HAND,
    NUM_POSE,
    PoseClip,
    feature_dim,
    mirror_features,
    normalize_clip,
    resample,
)


def make_clip(frames: int = 8, *, left: bool = True, right: bool = True) -> PoseClip:
    pose = np.zeros((frames, NUM_POSE, 3), dtype=np.float32)
    pose[:, 0] = [0.5, 0.3, 0.0]
    pose[:, 11] = [0.4, 0.5, 0.0]
    pose[:, 12] = [0.6, 0.5, 0.0]
    pose[:, 23] = [0.42, 0.8, 0.0]
    pose[:, 24] = [0.58, 0.8, 0.0]
    left_hand = np.zeros((frames, NUM_HAND, 3), dtype=np.float32) if left else None
    right_hand = np.zeros((frames, NUM_HAND, 3), dtype=np.float32) if right else None
    if left:
        left_hand[:] = np.linspace(0.35, 0.45, NUM_HAND, dtype=np.float32)[:, None]
        left_hand[..., 1] = 0.45
    if right:
        right_hand[:] = np.linspace(0.55, 0.65, NUM_HAND, dtype=np.float32)[:, None]
        right_hand[..., 1] = 0.45
    return PoseClip(pose=pose, left_hand=left_hand, right_hand=right_hand)


def test_feature_dim_matches_normalization():
    clip = make_clip()
    for use_z in (True, False):
        features = normalize_clip(clip, seq_len=None, use_z=use_z)
        assert features.shape == (8, feature_dim(use_z))
        assert features.dtype == np.float32


def test_shoulder_translation_and_scale_are_removed():
    clip = make_clip()
    base = normalize_clip(clip, seq_len=None)
    moved = PoseClip(
        pose=clip.pose + np.array([0.2, -0.1, 0.0], dtype=np.float32),
        left_hand=clip.left_hand + np.array([0.2, -0.1, 0.0], dtype=np.float32),
        right_hand=clip.right_hand + np.array([0.2, -0.1, 0.0], dtype=np.float32),
    )
    np.testing.assert_allclose(base, normalize_clip(moved, seq_len=None), atol=1e-5)

    wider_pose = clip.pose.copy()
    wider_pose[:, 11, 0] = 0.3
    wider_pose[:, 12, 0] = 0.7
    center = np.array([0.5, 0.5, 0.0], dtype=np.float32)
    wider = PoseClip(
        pose=(clip.pose - center) * 2.0 + center,
        left_hand=(clip.left_hand - center) * 2.0 + center,
        right_hand=(clip.right_hand - center) * 2.0 + center,
    )
    np.testing.assert_allclose(base, normalize_clip(wider, seq_len=None), atol=1e-5)


def test_missing_hands_have_zero_mask():
    clip = make_clip(left=False, right=False)
    features = normalize_clip(clip, seq_len=None)
    assert features[:, -2:].sum() == 0
    pose_dim = 15 * 3
    assert features[:, pose_dim:].max() == 0


def test_resample_preserves_endpoints():
    features = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 4.0]], dtype=np.float32)
    out = resample(features, 7)
    assert out.shape == (7, 2)
    np.testing.assert_allclose(out[0], features[0])
    np.testing.assert_allclose(out[-1], features[-1])


def test_mirror_swaps_hands_and_flips_x():
    features = normalize_clip(make_clip(), seq_len=None)
    mirrored = mirror_features(features)
    pose_end = 15 * 3
    hand_size = 21 * 3
    mirrored_left = mirrored[:, pose_end : pose_end + hand_size].reshape(-1, 21, 3)
    original_right = features[:, pose_end + hand_size : pose_end + 2 * hand_size].reshape(-1, 21, 3)
    np.testing.assert_allclose(mirrored_left[..., 0], -original_right[..., 0], atol=1e-5)
    np.testing.assert_allclose(mirrored_left[..., 1:], original_right[..., 1:], atol=1e-5)
    assert np.all(mirrored[:, -2] == 1)
    assert np.all(mirrored[:, -1] == 1)


def test_augmentation_is_deterministic_for_a_seed_and_keeps_shape():
    features = normalize_clip(make_clip(), seq_len=16)
    rng = np.random.default_rng(4)
    first = __import__("signbridge.keypoints", fromlist=["augment_features"]).augment_features(
        features, rng
    )
    second = __import__("signbridge.keypoints", fromlist=["augment_features"]).augment_features(
        features, np.random.default_rng(4)
    )
    assert first.shape == features.shape
    np.testing.assert_allclose(first, second)
    assert not np.allclose(first, features)
