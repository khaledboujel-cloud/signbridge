#!/usr/bin/env python
"""Render a skeleton-only demo GIF from one held-out LSFB clip.

This is intentionally not a webcam recording: it uses the anonymized pose
arrays from the signer-disjoint test split, so no RGB video or face is
redistributed. The label is the model's prediction, not a curated claim.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from signbridge.config import load_config
from signbridge.data.lsfb import LSFBDataset, load_cache, load_clip
from signbridge.evaluation import load_checkpoint, load_model_from_checkpoint, predict_arrays

HAND_CONNECTIONS = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (0, 17),
)
POSE_CONNECTIONS = (
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (11, 23),
    (12, 24),
    (23, 24),
)


def render_frame(
    pose: np.ndarray,
    left: np.ndarray | None,
    right: np.ndarray | None,
    *,
    label: str,
    confidence: float,
    signer: str,
    frame_index: int,
    frames: int,
) -> Image.Image:
    width, height = 640, 480
    canvas = np.full((height, width, 3), 246, dtype=np.uint8)

    # Studio coordinates are normalized to [0, 1]; fit the upper body.
    def project(points: np.ndarray) -> np.ndarray:
        x = (points[:, 0] * 0.7 + 0.15) * width
        y = (points[:, 1] * 0.8 + 0.08) * height
        return np.stack([x, y], axis=1).astype(np.int32)

    pose_points = project(pose)
    for start, end in POSE_CONNECTIONS:
        if end < len(pose_points):
            cv2.line(canvas, tuple(pose_points[start]), tuple(pose_points[end]), (120, 150, 180), 3)
    for index in (11, 12, 13, 14, 15, 16):
        cv2.circle(canvas, tuple(pose_points[index]), 4, (80, 110, 150), -1)
    for hand, colour in ((left, (80, 170, 90)), (right, (200, 140, 70))):
        if hand is None:
            continue
        points = project(hand)
        for start, end in HAND_CONNECTIONS:
            cv2.line(canvas, tuple(points[start]), tuple(points[end]), colour, 3)
        for point in points:
            cv2.circle(canvas, tuple(point), 3, colour, -1)
    cv2.rectangle(canvas, (0, 0), (width, 92), (35, 39, 45), -1)
    cv2.putText(
        canvas,
        f"SignBridge  |  held-out LSFB signer {signer}",
        (18, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"{label}  ({confidence:.0%})",
        (18, 72),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        (120, 220, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"skeleton only  |  frame {frame_index}/{frames}",
        (18, height - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (80, 80, 80),
        1,
        cv2.LINE_AA,
    )
    return Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", type=Path, default=Path("configs/signs_lsfb.yaml"))
    parser.add_argument("--checkpoint", type=Path, default=Path("models/signs_lsfb.pt"))
    parser.add_argument("--out", type=Path, default=Path("assets/demo.gif"))
    parser.add_argument("--clip", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    checkpoint = load_checkpoint(args.checkpoint)
    model = load_model_from_checkpoint(checkpoint, config)
    labels = [str(label) for label in checkpoint["labels"]]
    payload = load_cache(config.data.cache, "test")
    dataset = LSFBDataset(config.data.cache, "test")
    probabilities = predict_arrays(model, payload["x"].astype(np.float32))
    if args.clip:
        matches = np.where(dataset.instance_id == args.clip)[0]
        if not len(matches):
            raise SystemExit(f"clip not found in test cache: {args.clip}")
        index = int(matches[0])
    else:
        # Pick a correct, confident, deterministic example. This is explicitly
        # illustrative; the full held-out report is not filtered.
        correct = np.argmax(probabilities, axis=1) == dataset.y
        confident = probabilities.max(axis=1) >= 0.60
        candidates = np.where(correct & confident)[0]
        index = int(candidates[0]) if len(candidates) else int(np.argmax(dataset.y == dataset.y[0]))
    clip_id = str(dataset.instance_id[index])
    signer = str(dataset.signer[index])
    target = labels[int(dataset.y[index])]
    predicted = labels[int(np.argmax(probabilities[index]))]
    confidence = float(np.max(probabilities[index]))
    clip = load_clip(config.data.root, clip_id)
    pose = clip.pose
    left = clip.left_hand if clip.left_hand is not None and clip.left_hand.size else None
    right = clip.right_hand if clip.right_hand is not None and clip.right_hand.size else None
    frames: list[Image.Image] = []
    for frame_index in range(len(pose)):
        left_frame = left[frame_index] if left is not None and frame_index < len(left) else None
        right_frame = right[frame_index] if right is not None and frame_index < len(right) else None
        frames.append(
            render_frame(
                pose[frame_index],
                left_frame,
                right_frame,
                label=predicted,
                confidence=confidence,
                signer=signer,
                frame_index=frame_index + 1,
                frames=len(pose),
            )
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        args.out,
        save_all=True,
        append_images=frames[1:],
        duration=90,
        loop=0,
        optimize=True,
    )
    print(f"clip={clip_id} target={target} predicted={predicted} confidence={confidence:.3f}")
    print(f"gif: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
