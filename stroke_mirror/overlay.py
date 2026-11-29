"""Drawing the skeleton and angle read-outs on video frames."""

from __future__ import annotations

import math

import cv2
import numpy as np

from .angles import JOINT_ANGLES
from .landmarks import CONNECTIONS, IDX, LEFT_SIDE, RIGHT_SIDE

# BGR colours
LEFT_COLOR = (255, 160, 0)    # blue-ish
RIGHT_COLOR = (0, 140, 255)   # orange
CENTER_COLOR = (230, 230, 230)
TEXT_BG = (0, 0, 0)

FACE_POINTS = set(range(1, 11))  # skip small face points to keep the overlay clean


def _color(i: int):
    if i in LEFT_SIDE:
        return LEFT_COLOR
    if i in RIGHT_SIDE:
        return RIGHT_COLOR
    return CENTER_COLOR


def _fmt(v: float) -> str:
    return "--" if v is None or math.isnan(v) else f"{v:5.1f}"


def draw_pose(frame: np.ndarray, image_lms: np.ndarray, min_visibility: float = 0.3) -> None:
    """Draw skeleton lines and joint dots in place."""
    h, w = frame.shape[:2]
    pts = [(int(x * w), int(y * h)) for x, y, *_ in image_lms]
    vis = image_lms[:, 3]
    thick = max(2, w // 400)

    for a, b in CONNECTIONS:
        ia, ib = IDX[a], IDX[b]
        if vis[ia] < min_visibility or vis[ib] < min_visibility:
            continue
        color = _color(ia) if _color(ia) == _color(ib) else CENTER_COLOR
        cv2.line(frame, pts[ia], pts[ib], color, thick, cv2.LINE_AA)

    for i, p in enumerate(pts):
        if i in FACE_POINTS or vis[i] < min_visibility:
            continue
        cv2.circle(frame, p, thick + 2, _color(i), -1, cv2.LINE_AA)


def draw_joint_labels(frame: np.ndarray, image_lms: np.ndarray, angles: dict[str, float],
                      min_visibility: float = 0.3) -> None:
    """Write each joint angle next to its joint."""
    h, w = frame.shape[:2]
    scale = max(0.4, w / 1600)
    for j in JOINT_ANGLES:
        i = IDX[j.b]
        if image_lms[i, 3] < min_visibility or math.isnan(angles[j.name]):
            continue
        x, y = int(image_lms[i, 0] * w), int(image_lms[i, 1] * h)
        _text(frame, f"{_fmt(angles[j.name]).strip()}", (x + 8, y - 8), scale, _color(i))


def draw_panel(frame: np.ndarray, angles: dict[str, float] | None, info: str) -> None:
    """Draw a semi-transparent table of all angles in the top-left corner."""
    h, w = frame.shape[:2]
    scale = max(0.45, w / 1800)
    line_h = int(26 * scale / 0.6)
    rows = [info]
    if angles is None:
        rows.append("no person detected")
    else:
        rows.append(f"{'':10s}{'left':>7s}{'right':>7s}")
        for joint in ("elbow", "shoulder", "hip", "knee"):
            rows.append(f"{joint:10s}{_fmt(angles[f'left_{joint}']):>7s}{_fmt(angles[f'right_{joint}']):>7s}")
        rows.append(f"shoulder rot {_fmt(angles['shoulder_rotation'])}")
        rows.append(f"hip rot      {_fmt(angles['hip_rotation'])}")

    pw = int(330 * scale / 0.6)
    ph = line_h * len(rows) + 10
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (pw, ph), TEXT_BG, -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, dst=frame)
    for k, row in enumerate(rows):
        cv2.putText(frame, row, (8, line_h * (k + 1)), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (255, 255, 255), 1, cv2.LINE_AA)


def _text(frame, text, org, scale, color):
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
