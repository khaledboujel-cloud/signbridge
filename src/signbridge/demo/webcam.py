"""OpenCV webcam demo: MediaPipe Holistic -> SignBridge predictions."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from signbridge.alphabet.model import AlphabetClassifier
from signbridge.demo.engine import AlphabetSession, SignSession, Speaker
from signbridge.evaluation import load_checkpoint, load_model_from_checkpoint

HOLISTIC_URL = (
    "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/"
    "holistic_landmarker/float16/1/holistic_landmarker.task"
)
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
    (23, 25),
    (24, 26),
)


def ensure_task_model(path: Path = Path("models/holistic_landmarker.task")) -> Path:
    if path.is_file() and path.stat().st_size > 0:
        return path
    import requests

    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading MediaPipe Holistic task model to {path}")
    response = requests.get(HOLISTIC_URL, timeout=120)
    response.raise_for_status()
    path.write_bytes(response.content)
    return path


def landmarks_to_array(landmarks: list[Any] | None, expected: int) -> np.ndarray | None:
    if not landmarks:
        return None
    if len(landmarks) != expected:
        return None
    return np.asarray([[item.x, item.y, item.z] for item in landmarks], dtype=np.float32)


class HolisticDetector:
    def __init__(self, model_path: Path) -> None:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        options = vision.HolisticLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            min_face_detection_confidence=0.5,
            min_pose_detection_confidence=0.5,
            min_hand_landmarks_confidence=0.5,
            output_face_blendshapes=False,
            output_pose_segmentation_masks=False,
        )
        self._detector = vision.HolisticLandmarker.create_from_options(options)
        self._last_timestamp = -1

    def process(self, frame: np.ndarray, timestamp_ms: int) -> dict[str, np.ndarray | None]:
        timestamp = max(int(timestamp_ms), self._last_timestamp + 1)
        self._last_timestamp = timestamp
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._detector.detect_for_video(image, timestamp)
        return {
            "pose": landmarks_to_array(result.pose_landmarks, 33),
            "left": landmarks_to_array(result.left_hand_landmarks, 21),
            "right": landmarks_to_array(result.right_hand_landmarks, 21),
        }

    def close(self) -> None:
        self._detector.close()


def _points(frame: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    return np.stack(
        [landmarks[:, 0] * width, landmarks[:, 1] * height],
        axis=1,
    ).astype(np.int32)


def draw_landmarks(frame: np.ndarray, result: dict[str, np.ndarray | None]) -> None:
    pose = result.get("pose")
    if pose is not None:
        points = _points(frame, pose)
        for start, end in POSE_CONNECTIONS:
            cv2.line(frame, tuple(points[start]), tuple(points[end]), (80, 170, 255), 2)
        for index in (11, 12, 13, 14, 15, 16):
            cv2.circle(frame, tuple(points[index]), 3, (80, 170, 255), -1)
    for key, colour in (("left", (120, 220, 120)), ("right", (240, 160, 80))):
        hand = result.get(key)
        if hand is None:
            continue
        points = _points(frame, hand)
        for start, end in HAND_CONNECTIONS:
            cv2.line(frame, tuple(points[start]), tuple(points[end]), colour, 2)
        for point in points:
            cv2.circle(frame, tuple(point), 2, colour, -1)


def choose_hand(result: dict[str, np.ndarray | None]) -> np.ndarray | None:
    left, right = result.get("left"), result.get("right")
    candidates = [hand for hand in (left, right) if hand is not None]
    if not candidates:
        return None
    return min(candidates, key=lambda hand: float(hand[0, 1]))


def _status_text(mode: str, prediction: Any, extra: str = "") -> list[str]:
    if prediction is None:
        return [f"mode: {mode}", "show your hand / sign", extra]
    if hasattr(prediction, "top3"):
        top = "  ".join(f"{label} {score:.0%}" for label, score in prediction.top3)
        return [f"mode: {mode}", f"{prediction.label}  ({prediction.confidence:.0%})", top, extra]
    return [f"mode: {mode}", str(prediction), extra]


def _overlay(frame: np.ndarray, lines: list[str]) -> None:
    y = 28
    for line in lines:
        if not line:
            continue
        cv2.putText(
            frame,
            line,
            (14, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            line,
            (14, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (20, 20, 20),
            1,
            cv2.LINE_AA,
        )
        y += 28


def run_demo(
    *,
    checkpoint: Path | None,
    mode: str = "alphabet",
    camera: int = 0,
    video: Path | None = None,
    task_model: Path = Path("models/holistic_landmarker.task"),
    tts: bool = False,
    left_handed: bool = False,
    save: Path | None = None,
    max_frames: int = 0,
    show_window: bool = True,
) -> int:
    if mode not in {"alphabet", "signs"}:
        raise ValueError("mode must be 'alphabet' or 'signs'")
    detector = HolisticDetector(ensure_task_model(task_model))
    alphabet = AlphabetSession(AlphabetClassifier(), left_handed=left_handed)
    sign_session: SignSession | None = None
    labels: list[str] = []
    if mode == "signs":
        if checkpoint is None or not checkpoint.is_file():
            detector.close()
            raise SystemExit("signs mode needs --checkpoint; run `signbridge train` first")
        payload = load_checkpoint(checkpoint)
        model = load_model_from_checkpoint(payload)
        labels = [str(label) for label in payload["labels"]]
        sign_session = SignSession(
            model, labels, int(payload["seq_len"]), use_z=bool(payload.get("use_z", True))
        )
    speaker = Speaker(enabled=tts)
    source = str(video) if video is not None else camera
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        detector.close()
        raise SystemExit(f"cannot open video source: {source}")
    writer = None
    if save is not None:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        writer = cv2.VideoWriter(str(save), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (width, height))
    frame_index = 0
    frame_interval = 1.0 / 20.0
    last_letter = ""
    last_spoken = 0.0
    try:
        while True:
            started = time.monotonic()
            ok, frame = capture.read()
            if not ok:
                break
            frame_index += 1
            result = detector.process(frame, int(frame_index * 33))
            draw_landmarks(frame, result)
            prediction = None
            extra = ""
            if mode == "alphabet":
                hand = choose_hand(result)
                if hand is not None:
                    prediction = alphabet.push(hand, frame.shape[1] / max(frame.shape[0], 1))
                else:
                    alphabet.reset()
                if (
                    prediction is not None
                    and prediction.label != last_letter
                    and prediction.confidence >= 0.55
                ):
                    last_letter = prediction.label
                    if speaker.available and time.monotonic() - last_spoken > 1.2:
                        speaker.say(prediction.label)
                        last_spoken = time.monotonic()
            elif sign_session is not None:
                pose = result.get("pose")
                if pose is not None:
                    prediction = sign_session.push(pose, result.get("left"), result.get("right"))
                extra = f"buffer {len(sign_session._poses)}/{sign_session.seq_len}"
                if (
                    prediction is not None
                    and speaker.available
                    and prediction.label != last_letter
                    and prediction.confidence >= 0.55
                ):
                    last_letter = prediction.label
                    if time.monotonic() - last_spoken > 1.2:
                        speaker.say(prediction.label)
                        last_spoken = time.monotonic()
            _overlay(
                frame,
                _status_text(mode, prediction, "a=alphabet  s=signs  r=reset  t=tts  q=quit")
                + ([extra] if extra else []),
            )
            if writer is not None:
                writer.write(frame)
            key = -1
            if show_window:
                cv2.imshow("SignBridge", frame)
                key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                alphabet.reset()
                if sign_session is not None:
                    sign_session.reset()
                last_letter = ""
            elif key == ord("a"):
                mode = "alphabet"
            elif key == ord("s"):
                if sign_session is None:
                    print("signs mode requires --checkpoint; restart with it")
                else:
                    mode = "signs"
            elif key == ord("t"):
                speaker = Speaker(enabled=not speaker.enabled)
            if max_frames and frame_index >= max_frames:
                break
            remaining = frame_interval - (time.monotonic() - started)
            if remaining > 0:
                time.sleep(remaining)
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        detector.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/signs_lsfb.pt"))
    parser.add_argument("--mode", choices=["alphabet", "signs"], default="alphabet")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("--task-model", type=Path, default=Path("models/holistic_landmarker.task"))
    parser.add_argument("--tts", action="store_true")
    parser.add_argument("--left-handed", action="store_true")
    parser.add_argument("--save", type=Path, default=None)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--no-window", action="store_true", help="process a video without GUI")
    args = parser.parse_args(argv)
    return run_demo(
        checkpoint=args.checkpoint,
        mode=args.mode,
        camera=args.camera,
        video=args.video,
        task_model=args.task_model,
        tts=args.tts,
        left_handed=args.left_handed,
        save=args.save,
        max_frames=args.max_frames,
        show_window=not args.no_window,
    )
