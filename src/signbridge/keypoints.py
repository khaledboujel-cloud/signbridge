"""Keypoint normalization and augmentations.

The public LSFB-ISOL corpus stores MediaPipe Holistic landmarks as three
arrays per clip: ``pose`` (33 landmarks), ``left_hand`` and ``right_hand``
(21 each). The model must not learn where a signer stands in the studio or how
large they are, so every frame is translated to the mid-shoulder point and
scaled by the shoulder width before the features are passed to the network.

Missing hands are encoded as zeros plus an explicit presence bit. They are not
silently interpolated: a model should be able to tell "no hand detected" from a
hand resting at the body centre.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

NUM_POSE = 33
NUM_HAND = 21
POSE_UPPER = (0, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24)
POSE_LR_PAIRS = ((11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22), (23, 24))
SHOULDER_LEFT = 11
SHOULDER_RIGHT = 12
MIDDLE_FINGER = 9


def feature_dim(use_z: bool = True) -> int:
    coordinates = 3 if use_z else 2
    return len(POSE_UPPER) * coordinates + 2 * NUM_HAND * coordinates + 2


@dataclass(frozen=True, slots=True)
class PoseClip:
    """Raw LSFB clip arrays, before normalization."""

    pose: np.ndarray
    left_hand: np.ndarray | None = None
    right_hand: np.ndarray | None = None

    @property
    def frames(self) -> int:
        return int(self.pose.shape[0]) if self.pose.ndim == 3 else 0


def as_landmarks(value: Any, expected: int) -> np.ndarray:
    """Return a validated ``(T, expected, 3)`` float32 array.

    LSFB sometimes stores an empty array for a hand that was never detected.
    Such a clip is represented as a zero array plus a presence mask by the
    normalizer; this helper deliberately does not invent coordinates.
    """

    if value is None:
        return np.zeros((0, expected, 3), dtype=np.float32)
    array = np.asarray(value, dtype=np.float32)
    if array.size == 0:
        return np.zeros((0, expected, 3), dtype=np.float32)
    if array.ndim != 3 or array.shape[1] != expected or array.shape[2] != 3:
        raise ValueError(f"expected (T, {expected}, 3), got {array.shape}")
    return np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _body_reference(pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if pose.shape[0] == 0 or pose.shape[1] <= SHOULDER_RIGHT:
        return np.zeros(2, dtype=np.float32), np.float32(1.0)
    left = pose[:, SHOULDER_LEFT, :2]
    right = pose[:, SHOULDER_RIGHT, :2]
    center = (left + right) / 2.0
    width = np.linalg.norm(left - right, axis=1)
    valid = np.isfinite(width) & (width > 1e-4)
    fallback = float(np.median(width[valid])) if valid.any() else 1.0
    width = np.where(valid, width, fallback)
    return center.astype(np.float32), np.maximum(width, 1e-4).astype(np.float32)


def resample(features: np.ndarray, length: int) -> np.ndarray:
    """Linearly resample a ``(T, D)`` sequence to exactly ``length`` frames."""

    if length < 1:
        raise ValueError("length must be positive")
    array = np.asarray(features, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"expected (T, D), got {array.shape}")
    if array.shape[0] == length:
        return array.copy()
    if array.shape[0] == 0:
        return np.zeros((length, array.shape[1]), dtype=np.float32)
    positions = np.linspace(0.0, array.shape[0] - 1, length)
    lower = np.floor(positions).astype(np.int64)
    upper = np.ceil(positions).astype(np.int64)
    weight = (positions - lower).astype(np.float32)[:, None]
    return (array[lower] * (1.0 - weight) + array[upper] * weight).astype(np.float32)


def normalize_clip(
    clip: PoseClip,
    *,
    seq_len: int | None = 32,
    use_z: bool = True,
) -> np.ndarray:
    """Convert raw landmarks into a position/scale-normalized feature matrix.

    The three landmark groups share one body frame: mid-shoulder translation and
    shoulder-width scale. This keeps the relationship between hand shape and
    body location, which matters for signs, while removing camera framing.
    """

    pose = as_landmarks(clip.pose, NUM_POSE)
    left = as_landmarks(clip.left_hand, NUM_HAND)
    right = as_landmarks(clip.right_hand, NUM_HAND)
    frames = pose.shape[0]
    coordinates = 3 if use_z else 2
    dim = feature_dim(use_z)
    if frames == 0:
        return np.zeros((seq_len or 1, dim), dtype=np.float32)

    center, scale = _body_reference(pose)
    selected = pose[:, POSE_UPPER]
    pose_features = (
        selected - np.concatenate([center, np.zeros((frames, 1), np.float32)], axis=1)[:, None, :]
    ) / scale[:, None, None]
    if not use_z:
        pose_features = pose_features[..., :2]

    def hand_features(hand: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        present = np.zeros(frames, dtype=np.float32)
        output = np.zeros((frames, NUM_HAND, coordinates), dtype=np.float32)
        if hand.shape[0] == 0:
            return output.reshape(frames, -1), present
        count = min(frames, hand.shape[0])
        translated = (
            hand[:count]
            - np.concatenate([center[:count], np.zeros((count, 1), np.float32)], axis=1)[:, None, :]
        )
        normalized = translated / scale[:count, None, None]
        if not use_z:
            normalized = normalized[..., :2]
        output[:count] = normalized
        # LSFB stores an undetected hand as all-zero landmarks. Treat those as
        # missing too, so live frames with a dropped hand are not called real
        # hand coordinates at the body centre.
        present[:count] = np.any(np.abs(hand[:count]) > 1e-6, axis=(1, 2)).astype(np.float32)
        return output.reshape(frames, -1), present

    left_features, left_present = hand_features(left)
    right_features, right_present = hand_features(right)
    features = np.concatenate(
        [
            pose_features.reshape(frames, -1),
            left_features,
            right_features,
            left_present[:, None],
            right_present[:, None],
        ],
        axis=1,
    ).astype(np.float32)
    if features.shape[1] != dim:
        raise AssertionError(f"feature dimension {features.shape[1]} != {dim}")
    return resample(features, seq_len) if seq_len else features


def _reshape_groups(features: np.ndarray, use_z: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    coordinates = 3 if use_z else 2
    pose_end = len(POSE_UPPER) * coordinates
    hand_end = pose_end + NUM_HAND * coordinates
    pose = features[:, :pose_end].reshape(features.shape[0], len(POSE_UPPER), coordinates)
    left = features[:, pose_end:hand_end].reshape(features.shape[0], NUM_HAND, coordinates)
    right = features[:, hand_end : 2 * hand_end - pose_end].reshape(
        features.shape[0], NUM_HAND, coordinates
    )
    return pose, left, right


def mirror_features(features: np.ndarray, use_z: bool = True) -> np.ndarray:
    """Mirror a normalized sequence and swap left/right hands.

    This changes meaning for signs whose handedness or movement direction is
    lexical. It is therefore opt-in and disabled in the training config.
    """

    array = np.asarray(features, dtype=np.float32).copy()
    pose, left, right = _reshape_groups(array, use_z)
    pose = pose.copy()
    for left_index, right_index in POSE_LR_PAIRS:
        left_pos = POSE_UPPER.index(left_index)
        right_pos = POSE_UPPER.index(right_index)
        pose[:, [left_pos, right_pos]] = pose[:, [right_pos, left_pos]]
    pose[..., 0] *= -1.0
    left, right = right, left
    left[..., 0] *= -1.0
    right[..., 0] *= -1.0
    pose_end = len(POSE_UPPER) * (3 if use_z else 2)
    hand_size = NUM_HAND * (3 if use_z else 2)
    array[:, :pose_end] = pose.reshape(features.shape[0], -1)
    array[:, pose_end : pose_end + hand_size] = left.reshape(features.shape[0], -1)
    array[:, pose_end + hand_size : pose_end + 2 * hand_size] = right.reshape(features.shape[0], -1)
    if array.shape[1] >= 2:
        array[:, -2], array[:, -1] = array[:, -1].copy(), array[:, -2].copy()
    return array


def augment_features(
    features: np.ndarray,
    rng: np.random.Generator,
    *,
    use_z: bool = True,
    rotation_deg: float = 10.0,
    scale_range: float = 0.10,
    noise_std: float = 0.01,
    speed_range: tuple[float, float] = (0.85, 1.15),
    mirror: bool = False,
) -> np.ndarray:
    """Apply mild, label-preserving augmentations to normalized features.

    Rotation, global scale and Gaussian noise are applied to landmark
    coordinates only. Presence masks and the temporal length stay intact.
    Mirroring is opt-in because it can change a sign's meaning.
    """

    array = np.asarray(features, dtype=np.float32).copy()
    if array.ndim != 2 or array.shape[0] < 2:
        return array
    coordinates = 3 if use_z else 2
    landmark_dim = len(POSE_UPPER) * coordinates + 2 * NUM_HAND * coordinates
    landmarks = array[:, :landmark_dim].reshape(array.shape[0], -1, coordinates)
    if speed_range[0] != 1.0 or speed_range[1] != 1.0:
        speed = float(rng.uniform(*speed_range))
        target = max(2, round(array.shape[0] * speed))
        array = resample(array, target)
        array = resample(array, features.shape[0])
        landmarks = array[:, :landmark_dim].reshape(array.shape[0], -1, coordinates)
    if rotation_deg:
        angle = np.deg2rad(float(rng.uniform(-rotation_deg, rotation_deg)))
        cosine, sine = np.cos(angle), np.sin(angle)
        x, y = landmarks[..., 0].copy(), landmarks[..., 1].copy()
        landmarks[..., 0] = cosine * x - sine * y
        landmarks[..., 1] = sine * x + cosine * y
    if scale_range:
        landmarks *= float(rng.uniform(1.0 - scale_range, 1.0 + scale_range))
    if noise_std:
        landmarks += rng.normal(0.0, noise_std, size=landmarks.shape).astype(np.float32)
    array[:, :landmark_dim] = landmarks.reshape(array.shape[0], -1)
    if mirror:
        array = mirror_features(array, use_z)
    return array.astype(np.float32)
