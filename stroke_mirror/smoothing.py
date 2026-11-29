"""Cleaning up tracked landmarks after the fact (offline, whole video at once).

MediaPipe looks at each frame almost on its own, so points jitter from frame
to frame and sometimes jump when a joint is hidden. Because we analyse a
recorded video, we can use past *and* future frames to clean this up:

1. Confidence filter: a point MediaPipe isn't sure of (visibility below
   MIN_VISIBILITY) is treated as missing.
2. Gap filling: short gaps (up to MAX_GAP frames) are filled by straight-line
   interpolation from the frames either side. Longer gaps stay missing.
3. Smoothing: a Savitzky-Golay filter (fits a small curve through a sliding
   window) removes jitter without flattening the motion's peaks much and
   without the delay a live filter would add.

Angles are then recomputed from the cleaned 3D points. These are tracking
settings, not swimming values.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .angles import ANGLE_COLUMNS, compute_angles
from .landmarks import IDX, LANDMARK_NAMES
from .recording import csv_header

MIN_VISIBILITY = 0.5
MAX_GAP = 6            # frames (~0.2 s at 30 fps)
SG_WINDOW = 7          # frames, odd
SG_ORDER = 2

N = len(LANDMARK_NAMES)


@dataclass
class Track:
    t: np.ndarray          # (F,)
    detected: np.ndarray   # (F,) bool
    img: np.ndarray        # (F, 33, 4) x, y, z, visibility  (NaN when missing)
    world: np.ndarray      # (F, 33, 3)
    raw_vis: np.ndarray    # (F, 33) visibility before cleaning (0 when not detected)


def read_track(path: Path) -> Track:
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    F = len(rows)
    img = np.full((F, N, 4), np.nan)
    world = np.full((F, N, 3), np.nan)
    t = np.zeros(F)
    det = np.zeros(F, dtype=bool)
    for i, r in enumerate(rows):
        t[i] = float(r["time_s"])
        det[i] = r["pose_detected"] == "1"
        if not det[i]:
            continue
        for j, n in enumerate(LANDMARK_NAMES):
            img[i, j] = [float(r[f"{n}_{a}"]) for a in ("x", "y", "z", "vis")]
            world[i, j] = [float(r[f"{n}_w{a}"]) for a in "xyz"]
    raw_vis = np.nan_to_num(img[:, :, 3], nan=0.0)
    return Track(t, det, img, world, raw_vis)


def _fill_short_gaps(x: np.ndarray, max_gap: int) -> np.ndarray:
    """Linear interpolation across NaN runs no longer than max_gap (1-D)."""
    x = x.copy()
    ok = ~np.isnan(x)
    if ok.sum() < 2:
        return x
    idx = np.arange(len(x))
    filled = np.interp(idx, idx[ok], x[ok])
    i = 0
    while i < len(x):
        if not ok[i]:
            j = i
            while j < len(x) and not ok[j]:
                j += 1
            inside = i > 0 and j < len(x)
            if inside and (j - i) <= max_gap:
                x[i:j] = filled[i:j]
            i = j
        else:
            i += 1
    return x


def _sg_coeffs(window: int, order: int) -> np.ndarray:
    half = window // 2
    A = np.vander(np.arange(-half, half + 1), order + 1, increasing=True)
    return np.linalg.pinv(A)[0]


def _smooth_1d(x: np.ndarray, window: int, order: int) -> np.ndarray:
    """Savitzky-Golay smoothing applied to each run of valid (non-NaN) values."""
    out = x.copy()
    c = _sg_coeffs(window, order)
    half = window // 2
    ok = ~np.isnan(x)
    i = 0
    while i < len(x):
        if not ok[i]:
            i += 1
            continue
        j = i
        while j < len(x) and ok[j]:
            j += 1
        seg = x[i:j]
        if len(seg) >= window:
            padded = np.pad(seg, half, mode="reflect", reflect_type="odd")
            out[i:j] = np.convolve(padded, c[::-1], mode="valid")
        i = j
    return out


def clean(track: Track, min_visibility: float = MIN_VISIBILITY, max_gap: int = MAX_GAP,
          window: int = SG_WINDOW, order: int = SG_ORDER) -> Track:
    img = track.img.copy()
    world = track.world.copy()
    low = ~(track.raw_vis >= min_visibility)          # (F, 33); undetected frames count as low
    img[:, :, :3][low] = np.nan
    world[low] = np.nan
    for j in range(N):
        for k in range(3):
            img[:, j, k] = _smooth_1d(_fill_short_gaps(img[:, j, k], max_gap), window, order)
            world[:, j, k] = _smooth_1d(_fill_short_gaps(world[:, j, k], max_gap), window, order)
    img[:, :, 3] = track.raw_vis
    return Track(track.t, track.detected, img, world, track.raw_vis)


def arm_confidence(track: Track, side: str) -> np.ndarray:
    """Per-frame confidence (0..1) for one arm: the weakest of its shoulder, elbow and wrist."""
    ids = [IDX[f"{side}_{p}"] for p in ("shoulder", "elbow", "wrist")]
    return track.raw_vis[:, ids].min(axis=1)


def write_track(track: Track, path: Path) -> None:
    """Write a cleaned track in the same CSV format as the tracker, with recomputed angles."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(csv_header())
        for i in range(len(track.t)):
            world = track.world[i]
            usable = track.detected[i] and not np.isnan(track.img[i, :, :2]).all()
            row = [i, f"{track.t[i]:.3f}", int(bool(usable))]
            if usable:
                ang = compute_angles(world)
                row += ["" if (v is None or math.isnan(v)) else f"{v:.2f}" for v in (ang[a] for a in ANGLE_COLUMNS)]
                row += ["" if math.isnan(v) else f"{v:.5f}" for v in track.img[i].flatten()]
                row += ["" if math.isnan(v) else f"{v:.5f}" for v in world.flatten()]
            else:
                row += [""] * (len(ANGLE_COLUMNS) + N * 7)
            w.writerow(row)


def frame_angles(track: Track, i: int) -> dict[str, float] | None:
    if not track.detected[i]:
        return None
    return compute_angles(track.world[i])
