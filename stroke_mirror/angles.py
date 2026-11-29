"""Joint-angle maths.

Everything here is plain geometry: it measures angles and says nothing about
whether an angle is good or bad. Technique models come in a later step.

Angles are computed from MediaPipe *world* landmarks (3D, metres, origin
between the hips), so they don't depend on how far the person is from the
camera. The camera's depth estimate is the noisiest part, so treat 3D-based
values (especially rotation) as estimates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .landmarks import IDX


@dataclass(frozen=True)
class JointAngle:
    """An angle at joint `b`, between segments b->a and b->c."""

    name: str
    a: str
    b: str
    c: str


# The joint angles measured every frame. Add new ones here and they appear in
# the CSV and overlay automatically.
JOINT_ANGLES = [
    JointAngle("left_elbow", "left_shoulder", "left_elbow", "left_wrist"),
    JointAngle("right_elbow", "right_shoulder", "right_elbow", "right_wrist"),
    JointAngle("left_shoulder", "left_hip", "left_shoulder", "left_elbow"),
    JointAngle("right_shoulder", "right_hip", "right_shoulder", "right_elbow"),
    JointAngle("left_hip", "left_shoulder", "left_hip", "left_knee"),
    JointAngle("right_hip", "right_shoulder", "right_hip", "right_knee"),
    JointAngle("left_knee", "left_hip", "left_knee", "left_ankle"),
    JointAngle("right_knee", "right_hip", "right_knee", "right_ankle"),
]

ROTATION_NAMES = ["shoulder_rotation", "hip_rotation"]

ANGLE_COLUMNS = [j.name for j in JOINT_ANGLES] + ROTATION_NAMES


def angle_between(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle ABC in degrees (0..180). Returns NaN if a segment has zero length."""
    v1 = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    v2 = np.asarray(c, dtype=float) - np.asarray(b, dtype=float)
    if np.isnan(v1).any() or np.isnan(v2).any():
        return math.nan
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 == 0 or n2 == 0:
        return math.nan
    cos = float(np.dot(v1, v2) / (n1 * n2))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def rotation_about_spine(left: np.ndarray, right: np.ndarray, spine: np.ndarray) -> float:
    """Signed rotation (degrees) of the left->right line around the spine axis.

    0 means the line is parallel to the camera's image plane (chest square to
    the camera). Positive means the right point is further from the camera than
    the left one. Works whether the body is upright (dry land) or horizontal
    (pool), as long as the spine isn't pointing straight at the camera.
    Returns NaN when that's the case.
    """
    axis = np.asarray(spine, dtype=float)
    n = np.linalg.norm(axis)
    if n == 0 or np.isnan(n) or np.isnan(np.asarray(left, dtype=float)).any() \
            or np.isnan(np.asarray(right, dtype=float)).any():
        return math.nan
    axis = axis / n

    line = np.asarray(right, dtype=float) - np.asarray(left, dtype=float)
    line = line - np.dot(line, axis) * axis  # remove the part along the spine

    depth = np.array([0.0, 0.0, 1.0])  # camera viewing direction (MediaPipe z)
    depth = depth - np.dot(depth, axis) * axis
    dn = np.linalg.norm(depth)
    if dn < 1e-6 or np.linalg.norm(line) == 0:
        return math.nan
    depth = depth / dn
    across = np.cross(axis, depth)  # in-plane direction perpendicular to spine

    deg = math.degrees(math.atan2(np.dot(line, depth), np.dot(line, across)))
    # Fold so that "square to camera" is 0 regardless of which way the person faces.
    if deg > 90:
        deg -= 180
    elif deg < -90:
        deg += 180
    return deg


def compute_angles(world: np.ndarray) -> dict[str, float]:
    """Compute all angles for one frame.

    `world` is a (33, 3) array of world-landmark coordinates.
    """
    out: dict[str, float] = {}
    for j in JOINT_ANGLES:
        out[j.name] = angle_between(world[IDX[j.a]], world[IDX[j.b]], world[IDX[j.c]])

    mid_hip = (world[IDX["left_hip"]] + world[IDX["right_hip"]]) / 2
    mid_sh = (world[IDX["left_shoulder"]] + world[IDX["right_shoulder"]]) / 2
    spine = mid_sh - mid_hip
    out["shoulder_rotation"] = rotation_about_spine(
        world[IDX["left_shoulder"]], world[IDX["right_shoulder"]], spine
    )
    out["hip_rotation"] = rotation_about_spine(
        world[IDX["left_hip"]], world[IDX["right_hip"]], spine
    )
    return out
