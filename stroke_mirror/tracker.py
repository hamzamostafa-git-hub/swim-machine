"""The main processing loop: read frames, track the pose, measure, draw, save."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable
from pathlib import Path

import cv2

from .angles import compute_angles
from .overlay import draw_joint_labels, draw_panel, draw_pose
from .pose import PoseTracker
from .recording import CsvRecorder

ROTATIONS = {
    0: None,
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}

WINDOW = "Stroke Mirror (press Q to stop)"


@dataclass
class RunOptions:
    source: str | int            # video file path, or webcam index
    out_dir: Path = Path("output")
    model: str = "lite"
    max_width: int = 960         # frames wider than this are scaled down (0 = keep size)
    rotate: int = 0
    preview: bool = True
    save_video: bool = True
    progress: Callable[[int, int], None] | None = None   # called with (frames done, total or 0)
    stem: str | None = None      # output file name prefix (default: video name)


def _resize(frame, max_width: int):
    h, w = frame.shape[:2]
    if max_width and w > max_width:
        frame = cv2.resize(frame, (max_width, int(h * max_width / w)), interpolation=cv2.INTER_AREA)
    return frame


def run(opts: RunOptions) -> tuple[Path | None, Path]:
    """Process a whole video (or a webcam session). Returns (video_path, csv_path)."""
    is_webcam = isinstance(opts.source, int)
    cap = cv2.VideoCapture(opts.source)
    if not cap.isOpened():
        what = f"webcam {opts.source}" if is_webcam else f"video '{opts.source}'"
        raise RuntimeError(f"Could not open {what}.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1 or fps > 240:
        fps = 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not is_webcam else 0

    stem = opts.stem or (time.strftime("webcam_%Y%m%d_%H%M%S") if is_webcam else Path(opts.source).stem)
    opts.out_dir.mkdir(parents=True, exist_ok=True)
    video_path = opts.out_dir / f"{stem}_annotated.mp4"
    csv_path = opts.out_dir / f"{stem}_data.csv"

    writer = None
    frame_idx = 0
    detected = 0
    t_start = time.perf_counter()

    try:
        with PoseTracker(model=opts.model) as tracker, CsvRecorder(csv_path) as rec:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if ROTATIONS.get(opts.rotate) is not None:
                    frame = cv2.rotate(frame, ROTATIONS[opts.rotate])
                frame = _resize(frame, opts.max_width)

                if is_webcam:
                    t_s = time.perf_counter() - t_start
                else:
                    t_s = frame_idx / fps

                pose = tracker.process(frame, int(t_s * 1000))
                angles = compute_angles(pose.world) if pose.detected else None
                rec.write(frame_idx, t_s, pose, angles)

                if pose.detected:
                    detected += 1
                    draw_pose(frame, pose.image)
                    draw_joint_labels(frame, pose.image, angles)
                draw_panel(frame, angles, f"frame {frame_idx}  t={t_s:6.2f}s")

                if opts.save_video:
                    if writer is None:
                        h, w = frame.shape[:2]
                        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                    writer.write(frame)

                if opts.preview:
                    cv2.imshow(WINDOW, frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), ord("Q"), 27):
                        break

                frame_idx += 1
                if opts.progress is not None:
                    opts.progress(frame_idx, total)
                if not opts.preview and frame_idx % 30 == 0:
                    elapsed = time.perf_counter() - t_start
                    progress = f"{frame_idx}/{total}" if total else str(frame_idx)
                    print(f"  processed {progress} frames ({frame_idx / elapsed:.1f} fps)", flush=True)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if opts.preview:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - t_start
    print(f"Done: {frame_idx} frames in {elapsed:.1f}s ({frame_idx / max(elapsed, 1e-9):.1f} fps), "
          f"person found in {detected} of them.")
    return (video_path if writer is not None else None), csv_path
