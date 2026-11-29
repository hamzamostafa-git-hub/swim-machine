"""Thin wrapper around the MediaPipe Tasks PoseLandmarker (mediapipe >= 0.10 / 1.x).

The old `mp.solutions.pose` API no longer exists in mediapipe 1.x, so we use
the Tasks API, which needs a `.task` model file. It is downloaded once into
the `models/` folder the first time you run the program.
"""

from __future__ import annotations

import contextlib
import os
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

MODEL_URLS = {
    "lite": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "heavy": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
}

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "models"

# MediaPipe's C++ core prints a lot of harmless INFO/WARNING lines straight to
# the console (model loading, XNNPACK, a projection warning on the first
# frames). They can't be switched off from Python, so we temporarily point the
# process's stderr at the null device while that code runs. Set
# STROKE_MIRROR_VERBOSE=1 (or pass --verbose) to see them.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

# The first few frames still trigger one-off warnings; keep them quiet too.
_QUIET_FIRST_FRAMES = 5


def _verbose() -> bool:
    return os.environ.get("STROKE_MIRROR_VERBOSE", "") not in ("", "0")


@contextlib.contextmanager
def quiet_native_stderr():
    """Silence output written to stderr by C/C++ code (and Python) inside the block."""
    if _verbose():
        yield
        return
    try:
        sys.stderr.flush()
        saved = os.dup(2)
    except (OSError, ValueError):  # no real stderr (e.g. some IDEs): nothing to hide
        yield
        return
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        sys.stderr.flush()
        os.dup2(saved, 2)
        os.close(saved)
        os.close(devnull)


def ensure_model(variant: str = "lite", model_dir: Path = DEFAULT_MODEL_DIR) -> Path:
    """Return the path to the model file, downloading it if it isn't there yet."""
    if variant not in MODEL_URLS:
        raise ValueError(f"Unknown model '{variant}'. Choose from: {', '.join(MODEL_URLS)}")
    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / f"pose_landmarker_{variant}.task"
    if path.exists() and path.stat().st_size > 0:
        return path
    print(f"Downloading the '{variant}' pose model (one time only)...")
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(MODEL_URLS[variant], tmp)
    tmp.replace(path)
    print(f"Saved to {path}")
    return path


@dataclass
class PoseFrame:
    """Pose result for one frame. Arrays are (33, N); None if no person was found."""

    image: np.ndarray | None  # (33, 4): x, y (0..1 of image size), z, visibility
    world: np.ndarray | None  # (33, 3): x, y, z in metres, origin between hips

    @property
    def detected(self) -> bool:
        return self.image is not None


class PoseTracker:
    """Runs pose detection frame by frame on a video or webcam stream."""

    def __init__(
        self,
        model: str = "lite",
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_model(model))),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        with quiet_native_stderr():
            self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._last_ts = -1
        self._frames = 0

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> PoseFrame:
        """Detect the pose in one BGR frame (as read by OpenCV)."""
        # MediaPipe needs strictly increasing timestamps in VIDEO mode.
        ts = max(int(timestamp_ms), self._last_ts + 1)
        self._last_ts = ts

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self._frames < _QUIET_FIRST_FRAMES:
            with quiet_native_stderr():
                result = self._landmarker.detect_for_video(image, ts)
        else:
            result = self._landmarker.detect_for_video(image, ts)
        self._frames += 1

        if not result.pose_landmarks:
            return PoseFrame(None, None)
        img = np.array(
            [[lm.x, lm.y, lm.z, lm.visibility or 0.0] for lm in result.pose_landmarks[0]],
            dtype=float,
        )
        world = np.array([[lm.x, lm.y, lm.z] for lm in result.pose_world_landmarks[0]], dtype=float)
        return PoseFrame(img, world)

    def close(self) -> None:
        with quiet_native_stderr():
            self._landmarker.close()

    def __enter__(self) -> "PoseTracker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
