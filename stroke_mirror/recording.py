"""Saving per-frame results to CSV."""

from __future__ import annotations

import csv
import math
from pathlib import Path

from .angles import ANGLE_COLUMNS
from .landmarks import LANDMARK_NAMES
from .pose import PoseFrame


def csv_header() -> list[str]:
    cols = ["frame", "time_s", "pose_detected"]
    cols += [f"{a}_deg" for a in ANGLE_COLUMNS]
    for n in LANDMARK_NAMES:
        cols += [f"{n}_x", f"{n}_y", f"{n}_z", f"{n}_vis"]
    for n in LANDMARK_NAMES:
        cols += [f"{n}_wx", f"{n}_wy", f"{n}_wz"]
    return cols


class CsvRecorder:
    """Writes one row per frame.

    Columns:
      frame, time_s, pose_detected
      <angle>_deg                 joint angles and rotation estimates, degrees
      <landmark>_x/_y             position as a fraction of image width/height (0..1)
      <landmark>_z                relative depth (smaller = closer to camera)
      <landmark>_vis              how confident MediaPipe is the point is visible (0..1)
      <landmark>_wx/_wy/_wz       3D "world" position in metres, origin between the hips
    Missing values (no person found) are left empty.
    """

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(path, "w", newline="", encoding="utf-8")
        self._w = csv.writer(self._f)
        self._w.writerow(csv_header())
        self._n_lm = len(LANDMARK_NAMES)

    def write(self, frame_idx: int, time_s: float, pose: PoseFrame,
              angles: dict[str, float] | None) -> None:
        row: list = [frame_idx, f"{time_s:.3f}", int(pose.detected)]
        if angles is None:
            row += [""] * len(ANGLE_COLUMNS)
        else:
            row += ["" if math.isnan(angles[a]) else f"{angles[a]:.2f}" for a in ANGLE_COLUMNS]
        if pose.detected:
            row += [f"{v:.5f}" for v in pose.image.flatten()]
            row += [f"{v:.5f}" for v in pose.world.flatten()]
        else:
            row += [""] * (self._n_lm * 7)
        self._w.writerow(row)

    def close(self) -> None:
        self._f.close()

    def __enter__(self) -> "CsvRecorder":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
