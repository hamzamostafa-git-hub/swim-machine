"""Stroke phase detection for a side view (dry land on a bench, or underwater side view).

Phases follow the coach's approved definitions (technique_models/):
    entry    hand arrives at its most-forward position, in front of the shoulder
    glide    hand stays forward before the pull starts (distance; ~0 in sprint)
    pull     hand travels backward toward the hip
    finish   hand is at its rearmost point, beside the body
    recovery hand travels forward again to the next entry

How it works (pure geometry, no technique thresholds):
  For one arm, take the wrist's position along the body line (mid-hip ->
  mid-shoulder), divided by torso length so the camera distance doesn't matter.
  +1 is one torso length in front of the shoulders, -1 behind. Each stroke is a
  swing from a forward peak (entry) to a rear trough (finish) and back.
  While the hand is within HOLD_BAND of a peak it is in entry/glide; within
  HOLD_BAND of a trough it is in the finish; otherwise it's pull (moving back)
  or recovery (moving forward).

The settings below are signal-processing settings, not swimming knowledge.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# --- detection settings (tunable; not technique values) ---
MAX_UNTRACKED_GAP = 6    # frames: shorter tracking gaps are bridged, longer ones break the stroke
MIN_TRACKED_SHARE = 0.8  # a stroke needs the arm tracked in at least this share of its frames
SMOOTH_FRAMES = 5        # moving-average window to remove tracking jitter
MIN_SWING = 0.5          # a stroke must move the hand at least this far (torso lengths)
HOLD_BAND = 0.10         # how close to a peak/trough counts as "holding" there (torso lengths)

PHASES = ["entry_glide", "pull", "finish", "recovery"]


def _col(rows, name):
    return np.array([float(r[name]) if r[name] != "" else np.nan for r in rows])


def _interp_nan(x: np.ndarray) -> np.ndarray:
    x = x.copy()
    ok = ~np.isnan(x)
    if ok.sum() < 2:
        return x
    x[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), x[ok])
    return x


def _nanmin(x: np.ndarray) -> float:
    x = x[~np.isnan(x)]
    return float(x.min()) if len(x) else math.nan


def _smooth(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return x
    pad = k // 2
    xp = np.pad(x, pad, mode="edge")
    return np.convolve(xp, np.ones(k) / k, mode="valid")


@dataclass
class ArmSignals:
    side: str
    t: np.ndarray
    forward: np.ndarray        # wrist position along the body line, torso lengths
    down: np.ndarray           # wrist distance below the body line (+ = toward floor)
    elbow_down: np.ndarray     # elbow distance below the body line
    elbow_deg: np.ndarray
    shoulder_deg: np.ndarray   # hip-shoulder-elbow angle (0 = upper arm along the body)
    torso_m: np.ndarray        # mid-hip -> mid-shoulder length, metres (3D)
    hand_thigh_m: np.ndarray   # 3D distance from the hand to the thigh's centre line, metres
    visibility: np.ndarray


def load_arm(csv_path: Path, side: str) -> ArmSignals:
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    t = _col(rows, "time_s")

    def pt(name):
        return np.stack([_col(rows, f"{name}_x"), _col(rows, f"{name}_y")], axis=1)

    def wpt(name):
        return np.stack([_col(rows, f"{name}_w{a}") for a in "xyz"], axis=1)

    sh = (pt("left_shoulder") + pt("right_shoulder")) / 2
    hp = (pt("left_hip") + pt("right_hip")) / 2
    axis = sh - hp
    length = np.linalg.norm(axis, axis=1)
    u = axis / length[:, None]
    n = np.stack([-u[:, 1], u[:, 0]], axis=1)
    # make "down" point toward the floor (image +y) whichever way the swimmer faces
    n *= np.sign(n[:, 1:2] + 1e-9)

    def project(p):
        rel = p - sh
        return (rel * u).sum(1) / length, (rel * n).sum(1) / length

    fwd, down = project(pt(f"{side}_wrist"))
    _, elbow_down = project(pt(f"{side}_elbow"))
    w_sh = (wpt("left_shoulder") + wpt("right_shoulder")) / 2
    w_hp = (wpt("left_hip") + wpt("right_hip")) / 2
    torso_m = np.linalg.norm(w_sh - w_hp, axis=1)
    hand_thigh = np.min(
        [_dist_to_segment(wpt(f"{side}_{p}"), wpt(f"{side}_hip"), wpt(f"{side}_knee"))
         for p in ("wrist", "pinky", "index", "thumb")], axis=0)

    return ArmSignals(
        side=side, t=t,
        forward=fwd, down=down, elbow_down=elbow_down,
        elbow_deg=_col(rows, f"{side}_elbow_deg"),
        shoulder_deg=_col(rows, f"{side}_shoulder_deg"),
        torso_m=torso_m,
        hand_thigh_m=hand_thigh,
        visibility=_col(rows, f"{side}_wrist_vis"),
    )


def _dist_to_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-row distance from points p to segments a-b (all (N, 3))."""
    ab = b - a
    t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


def pick_near_side(csv_path: Path) -> str:
    """The arm nearer the camera is the one MediaPipe sees best."""
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    vis = {s: np.nanmean(_col(rows, f"{s}_wrist_vis")) for s in ("left", "right")}
    return max(vis, key=vis.get)


def _turning_points(x: np.ndarray, min_swing: float):
    """Alternating peaks and troughs that differ by at least min_swing (zigzag)."""
    pts = []  # (index, "peak"|"trough")
    hi = lo = 0          # running max / min since the last turning point
    direction = 0        # +1 rising toward a peak, -1 falling toward a trough
    for i in range(1, len(x)):
        if x[i] > x[hi]:
            hi = i
        if x[i] < x[lo]:
            lo = i
        if direction >= 0 and x[hi] - x[i] >= min_swing:
            if direction == 0 and lo < hi:
                pts.append((lo, "trough"))
            pts.append((hi, "peak"))
            direction, lo = -1, i
        elif direction <= 0 and x[i] - x[lo] >= min_swing:
            if direction == 0 and hi < lo:
                pts.append((hi, "peak"))
            pts.append((lo, "trough"))
            direction, hi = 1, i
    return pts


@dataclass
class Cycle:
    """One stroke of one arm, entry to next entry."""

    side: str
    entry_t: float
    glide_s: float
    pull_s: float
    finish_t: float
    finish_hold_s: float
    recovery_s: float
    cycle_s: float
    mid_pull_elbow_deg: float
    finish_past_hip_cm: float
    finish_hand_thigh_line_cm: float
    recovery_elbow_above_wrist_pct: float
    finish_t_end: float = math.nan            # last frame of the finish block (for overlays)
    end_t: float = math.nan                   # next entry
    finish_elbow_deg: float = math.nan        # at the rearmost point
    finish_shoulder_deg: float = math.nan     # at the rearmost point
    mid_recovery_elbow_deg: float = math.nan
    mid_recovery_elbow_above_wrist: bool | None = None
    extra: dict = field(default_factory=dict)


def detect(arm: ArmSignals, min_visibility: float = 0.5):
    """Return (per-frame phase labels, list of complete cycles)."""
    f = arm.forward.copy()
    f[~(arm.visibility >= min_visibility)] = np.nan
    # Frames where the arm is actually tracked (short gaps bridged). Phases are
    # never reported for frames outside this, so nothing is invented where the
    # tracker lost the swimmer.
    tracked = ~np.isnan(f)
    gap_start = None
    for i in range(len(f) + 1):
        if i < len(f) and not tracked[i]:
            gap_start = i if gap_start is None else gap_start
        elif gap_start is not None:
            if 0 < gap_start and i < len(f) and i - gap_start <= MAX_UNTRACKED_GAP:
                tracked[gap_start:i] = True
            gap_start = None
    raw = _interp_nan(f)
    f = _smooth(raw, SMOOTH_FRAMES)
    labels = np.array([""] * len(f), dtype=object)
    if np.isnan(f).all() or tracked.sum() < 2:
        return labels, []

    pts = _turning_points(f, MIN_SWING)
    # Label each frame by the segment it lies in.
    for (i0, k0), (i1, _) in zip(pts, pts[1:]):
        lo, hi = (i0, i1)
        if k0 == "peak":   # moving backward: entry/glide -> pull -> finish
            peak, trough = f[i0], f[i1]
            for i in range(lo, hi + 1):
                if f[i] >= peak - HOLD_BAND:
                    labels[i] = "entry_glide"
                elif f[i] <= trough + HOLD_BAND:
                    labels[i] = "finish"
                else:
                    labels[i] = "pull"
        else:              # moving forward: finish -> recovery -> entry
            trough, peak = f[i0], f[i1]
            for i in range(lo, hi + 1):
                if f[i] <= trough + HOLD_BAND:
                    labels[i] = "finish"
                elif f[i] >= peak - HOLD_BAND:
                    labels[i] = "entry_glide"
                else:
                    labels[i] = "recovery"

    labels[~tracked] = ""

    t = arm.t
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
    cycles: list[Cycle] = []
    peaks = [i for i, k in pts if k == "peak"]
    for p0, p1 in zip(peaks, peaks[1:]):
        seg = slice(p0, p1)
        # entry = first frame of the entry/glide block around p0
        e = p0
        while e > 0 and labels[e - 1] == "entry_glide":
            e -= 1
        if e == 0 or not tracked[p0]:
            continue  # the entry may have started before the video did; incomplete stroke
        if tracked[p0:p1].mean() < MIN_TRACKED_SHARE:
            continue  # the tracker lost the arm for part of this stroke
        e_next = p1
        while e_next > 0 and labels[e_next - 1] == "entry_glide":
            e_next -= 1
        block = labels[e:e_next]
        count = {ph: int((block == ph).sum()) for ph in PHASES}

        pull_idx = np.flatnonzero(block == "pull") + e
        if len(pull_idx):
            mid = int(pull_idx[len(pull_idx) // 2])
            mid_elbow = float(arm.elbow_deg[mid])
        else:
            mid_elbow = math.nan
        troughs = [i for i, k in pts if k == "trough" and p0 < i < p1]
        tr = troughs[0] if troughs else int(np.argmin(f[seg])) + p0
        rec_idx = np.flatnonzero(block == "recovery") + e
        if len(rec_idx):
            above = arm.elbow_down[rec_idx] < arm.down[rec_idx]  # elbow further from floor
            above_pct = 100.0 * float(np.mean(above))
            mid_rec = int(rec_idx[len(rec_idx) // 2])
            mid_rec_elbow = float(arm.elbow_deg[mid_rec])
            mid_rec_above = bool(above[len(rec_idx) // 2])
        else:
            above_pct, mid_rec_elbow, mid_rec_above = math.nan, math.nan, None
        fin_idx = np.flatnonzero(block == "finish") + e
        fin_end = float(t[fin_idx[-1]]) if len(fin_idx) else float(t[tr])
        cycles.append(Cycle(
            side=arm.side,
            entry_t=float(t[e]),
            glide_s=count["entry_glide"] * dt,
            pull_s=count["pull"] * dt,
            finish_t=float(t[tr]),
            finish_hold_s=count["finish"] * dt,
            recovery_s=count["recovery"] * dt,
            cycle_s=float(t[e_next] - t[e]),
            mid_pull_elbow_deg=mid_elbow,
            # Along the body line the hips sit at -1 torso length, so (-1 - f) is how
            # far past hip level (toward the feet) the hand got. Negative = short of the hip.
            # Use the unsmoothed signal here: smoothing flattens the extreme point.
            finish_past_hip_cm=float(
                (-1.0 - raw[max(0, tr - SMOOTH_FRAMES // 2): tr + SMOOTH_FRAMES // 2 + 1].min())
                * np.nanmedian(arm.torso_m) * 100),
            # Closest the hand gets to the thigh's centre line (hip-knee) around the finish.
            # This is NOT the skin gap: the line runs through the middle of the thigh.
            finish_hand_thigh_line_cm=_nanmin(
                arm.hand_thigh_m[max(0, tr - SMOOTH_FRAMES): tr + SMOOTH_FRAMES + 1]) * 100,
            recovery_elbow_above_wrist_pct=above_pct,
            finish_t_end=fin_end,
            end_t=float(t[e_next]),
            finish_elbow_deg=float(arm.elbow_deg[tr]),
            finish_shoulder_deg=float(arm.shoulder_deg[tr]),
            mid_recovery_elbow_deg=mid_rec_elbow,
            mid_recovery_elbow_above_wrist=mid_rec_above,
        ))
    return labels, cycles


def write_outputs(out_dir: Path, stem: str, arm: ArmSignals, labels, cycles) -> tuple[Path, Path]:
    phases_path = out_dir / f"{stem}_phases.csv"
    cycles_path = out_dir / f"{stem}_cycles.csv"
    with open(phases_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "time_s", f"{arm.side}_phase"])
        for i, (t, lab) in enumerate(zip(arm.t, labels)):
            w.writerow([i, f"{t:.3f}", lab])
    cols = ["side", "entry_t", "glide_s", "pull_s", "finish_t", "finish_hold_s",
            "recovery_s", "cycle_s", "mid_pull_elbow_deg", "finish_past_hip_cm", "finish_hand_thigh_line_cm",
            "recovery_elbow_above_wrist_pct", "finish_elbow_deg", "finish_shoulder_deg",
            "mid_recovery_elbow_deg", "mid_recovery_elbow_above_wrist"]
    with open(cycles_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for c in cycles:
            row = [getattr(c, k) for k in cols]
            w.writerow([f"{v:.2f}" if isinstance(v, float) else v for v in row])
    return phases_path, cycles_path
