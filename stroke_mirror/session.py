"""One analysis session: track a video, find strokes for both arms, judge, summarise.

This is the "lab" layer the app and the PDF report are built on. It adds no
swimming knowledge of its own: judging comes from feedback.py, which only uses
rules the coach approved in technique_models/.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .feedback import CheckResult, check_cycle, load_model, mark_low_confidence, not_checked, summarise
from .overlay import draw_joint_labels, draw_pose
from .phases import PHASES, ArmSignals, Cycle, detect, load_arm, write_outputs
from .render import render_lab, to_browser_mp4
from .smoothing import Track, arm_confidence, clean, frame_angles, read_track, write_track
from .tracker import ROTATIONS, RunOptions, _resize, run

# A far arm whose wrist the tracker is less sure of than this (on average) is
# shown as "low confidence". Tracking setting, not a swimming value.
RELIABLE_VISIBILITY = 0.65
# A stroke whose arm the tracker was, on average, less sure of than this is
# shown but not judged. Tracking setting, not a swimming value.
STROKE_MIN_CONFIDENCE = 0.6


@dataclass
class ArmAnalysis:
    side: str
    arm: ArmSignals
    labels: np.ndarray
    cycles: list[Cycle]
    results: list[list[CheckResult]]
    mean_visibility: float
    near: bool
    confidence: np.ndarray = None          # per frame, 0..1
    stroke_confidence: list = None         # per cycle, 0..1

    @property
    def reliable(self) -> bool:
        return self.near or self.mean_visibility >= RELIABLE_VISIBILITY


@dataclass
class Session:
    run_dir: Path
    created: str
    style: str
    tracking: str
    profile: dict
    video_name: str
    fps: float
    duration_s: float
    near_side: str
    arms: dict[str, ArmAnalysis]
    video_raw: Path
    video_web: Path
    keyframes: dict[str, Path] = field(default_factory=dict)
    not_checked: list[tuple[str, str]] = field(default_factory=list)
    model: dict = field(default_factory=dict)
    track: Track | None = None
    found_pct: float = 0.0          # frames where a person was found
    arm_tracked_pct: float = 0.0    # frames where the analysed arm was clearly tracked
    warnings: list[str] = field(default_factory=list)

    @property
    def near(self) -> ArmAnalysis:
        return self.arms[self.near_side]


# ---------------------------------------------------------------- metrics

def _mean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.mean(xs)) if xs else math.nan


def _sd(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.std(xs, ddof=1)) if len(xs) > 1 else math.nan


def arm_metrics(a: ArmAnalysis) -> dict:
    """Plain numbers describing one arm's strokes in this session."""
    cs = a.cycles
    m: dict = {"strokes": len(cs)}
    if not cs:
        return m
    cyc = [c.cycle_s for c in cs]
    m["cycle_s"] = _mean(cyc)
    m["cycle_sd_s"] = _sd(cyc)
    m["stroke_rate_per_min"] = 60.0 / m["cycle_s"] if m["cycle_s"] else math.nan
    m["consistency_cv_pct"] = 100 * m["cycle_sd_s"] / m["cycle_s"] if len(cs) > 1 else math.nan
    total = {ph: 0.0 for ph in PHASES}
    for c in cs:
        total["entry_glide"] += c.glide_s
        total["pull"] += c.pull_s
        total["finish"] += c.finish_hold_s
        total["recovery"] += c.recovery_s
    s = sum(total.values()) or 1.0
    m["phase_pct"] = {k: 100 * v / s for k, v in total.items()}
    for key in ("glide_s", "pull_s", "recovery_s", "mid_pull_elbow_deg", "finish_elbow_deg",
                "finish_shoulder_deg", "mid_recovery_elbow_deg", "finish_past_hip_cm"):
        vals = [getattr(c, key) for c in cs]
        m[key] = _mean(vals)
        m[key + "_sd"] = _sd(vals)
    return m


def score(a: ArmAnalysis) -> dict:
    sm = summarise(a.results)
    return {
        "judged": sm.judged,
        "passed": sm.passed,
        "pct": (100.0 * sm.passed / sm.judged) if sm.judged else None,
        "per_check": {k: {"passed": p, "judged": n, "pct": 100.0 * p / n} for k, (p, n) in sm.per_check.items()},
    }


def coach_feedback(a: ArmAnalysis) -> dict:
    """Coach-style sentences built only from the check results.

    Returns {"work_on": [...], "good": [...], "info": [...]}; each item is a string.
    """
    by_key: dict[str, list[CheckResult]] = {}
    for stroke in a.results:
        for r in stroke:
            by_key.setdefault(r.label, []).append(r)
    work, good, info = [], [], []
    n_strokes = len(a.results)
    rows = []
    skipped = sum(1 for stroke in a.results if any(r.status == "skipped" for r in stroke))
    for label, rs in by_key.items():
        rs = [r for r in rs if r.status != "skipped"]
        if not rs:
            continue
        approved = rs[0].approved
        fails = [r for r in rs if r.status == "fail"]
        target = rs[0].target_text
        values = ", ".join(r.value_text for r in rs)
        if approved:
            rows.append((len(fails) / len(rs), label, fails, rs, target, values))
        else:
            info.append(f"{label}: {values} across the strokes (proposed target {target}, not judged).")
    rows.sort(key=lambda r: -r[0])
    for frac, label, fails, rs, target, values in rows:
        if fails:
            # describe the direction using the wording from the first failing stroke
            how = fails[0].message.split(", ", 1)[1].split(" (target")[0] if ", " in fails[0].message else ""
            work.append(f"{label}: {len(fails)} of {len(rs)} strokes outside the target "
                        f"({how}). Measured {values}; target {target}.")
        else:
            good.append(f"{label}: on target in all {len(rs)} strokes ({values}; target {target}).")
    if skipped:
        info.insert(0, f"{skipped} of {n_strokes} strokes were not judged because the tracking "
                       "confidence was low (arm hidden or blurred).")
    if n_strokes and not rows and not skipped:
        info.insert(0, "No approved rule for this style can be measured from a side view yet, so nothing is judged.")
    return {"work_on": work, "good": good, "info": info}


# ---------------------------------------------------------------- key frames

def _representative(cycles: list[Cycle]) -> Cycle | None:
    if not cycles:
        return None
    med = float(np.median([c.cycle_s for c in cycles]))
    return min(cycles, key=lambda c: abs(c.cycle_s - med))


def grab_keyframes(video: Path, a: ArmAnalysis, track: Track, out_dir: Path,
                   rotate: int = 0, max_width: int = 0) -> dict[str, Path]:
    """Save one frame (with the cleaned skeleton) per phase moment of the most typical stroke."""
    c = _representative([cy for cy, conf in zip(a.cycles, a.stroke_confidence)
                         if conf >= STROKE_MIN_CONFIDENCE] or a.cycles)
    if c is None:
        return {}
    t = a.arm.t
    lab = a.labels

    def middle(ph):
        idx = [i for i in range(len(t)) if c.entry_t <= t[i] < c.end_t and lab[i] == ph]
        return idx[len(idx) // 2] if idx else None

    moments = {
        "Entry": int(np.searchsorted(t, c.entry_t)),
        "Mid-pull": middle("pull"),
        "Finish": int(np.searchsorted(t, c.finish_t)),
        "Mid-recovery": middle("recovery"),
    }
    cap = cv2.VideoCapture(str(video))
    out = {}
    for name, idx in moments.items():
        if idx is None:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        if ROTATIONS.get(rotate) is not None:
            frame = cv2.rotate(frame, ROTATIONS[rotate])
        frame = _resize(frame, max_width)
        lms = track.img[idx].copy()
        missing = np.isnan(lms[:, :2]).any(axis=1)
        lms[missing, :2] = 0.0
        lms[missing, 3] = 0.0
        ang = frame_angles(track, idx)
        if ang is not None:
            draw_pose(frame, lms, 0.5)
            draw_joint_labels(frame, lms, ang, 0.5)
        p = out_dir / f"key_{name.lower().replace('-', '_')}.jpg"
        cv2.imwrite(str(p), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        out[name] = p
    cap.release()
    return out


# ---------------------------------------------------------------- video check

POOR_FOUND_PCT = 60.0   # tracking settings, not swimming values
POOR_ARM_PCT = 50.0


def video_warnings(found_pct: float, arm_pct: float, strokes: int) -> list[str]:
    """Plain-language warnings when a video can't be analysed well."""
    out = []
    if found_pct < POOR_FOUND_PCT or arm_pct < POOR_ARM_PCT:
        out.append(
            f"The tracker found the swimmer in only {found_pct:.0f}% of the frames, and saw the arm "
            f"clearly in {arm_pct:.0f}%. The results below are incomplete or empty.")
        out.append(
            "This usually happens when the swimmer is small in the frame, mostly under the water surface "
            "seen from above, hidden by splash, or the camera pans. The body tracker is trained on people "
            "on land, so it needs a clear view of the whole body: a dry-land bench video, or an underwater "
            "side view with the camera still and close enough that the swimmer fills most of the frame.")
    elif strokes == 0:
        out.append("No complete strokes were found. Check that the video is a side view with the whole arm "
                   "visible for at least two strokes.")
    return out


# ---------------------------------------------------------------- main entry

def analyse(video: Path, run_dir: Path, style: str, profile: dict, tracking: str = "heavy",
            rotate: int = 0, max_width: int = 960,
            progress: Callable[[str, float], None] | None = None) -> Session:
    """Run the whole pipeline on one video and return a Session.

    1. track every frame (MediaPipe)          -> video_data.csv (raw)
    2. confidence filter + gap fill + smooth   -> video_smooth.csv
    3. phases and checks for both arms (from the smoothed data)
    4. draw everything on the original video   -> video_feedback.mp4
    """
    run_dir.mkdir(parents=True, exist_ok=True)

    def report(text, frac):
        if progress:
            progress(text, frac)

    def on_frames(done, total):
        if total and done % 5 == 0:
            report(f"Tracking the body: frame {done} of {total}", 0.75 * done / total)

    _, raw_csv = run(RunOptions(source=str(video), out_dir=run_dir, model=tracking, max_width=max_width,
                                rotate=rotate, preview=False, save_video=False, progress=on_frames,
                                stem="video"))
    report("Cleaning up the tracking (smoothing, confidence filter)", 0.77)
    raw_track = read_track(raw_csv)
    track = clean(raw_track)
    smooth_csv = run_dir / "video_smooth.csv"
    write_track(track, smooth_csv)

    report("Finding the strokes", 0.8)
    model = load_model(style)
    conf = {side: arm_confidence(raw_track, side) for side in ("left", "right")}
    near = max(conf, key=lambda sd: float(np.mean(conf[sd])))
    arms = {}
    for side in ("left", "right"):
        arm = load_arm(smooth_csv, side)
        labels, cycles = detect(arm)
        results, sconf = [], []
        for c in cycles:
            in_stroke = (arm.t >= c.entry_t) & (arm.t < c.end_t)
            sc = float(np.mean(conf[side][in_stroke])) if in_stroke.any() else 0.0
            sconf.append(sc)
            res = check_cycle(c, model)
            if sc < STROKE_MIN_CONFIDENCE:
                res = mark_low_confidence(res, sc)
            results.append(res)
        arms[side] = ArmAnalysis(side, arm, labels, cycles, results, float(np.mean(conf[side])),
                                 side == near, conf[side], sconf)
    a = arms[near]
    write_outputs(run_dir, "video", a.arm, a.labels, a.cycles)

    report("Drawing the results on the video", 0.85)
    raw = run_dir / "video_feedback_raw.mp4"
    render_lab(video, raw, track, a.labels, near, a.confidence, a.cycles, a.results,
               rotate=rotate, max_width=max_width, low_conf=STROKE_MIN_CONFIDENCE)
    report("Preparing the video for the browser", 0.95)
    web = to_browser_mp4(raw, run_dir / "video_feedback.mp4")
    keys = grab_keyframes(video, a, track, run_dir, rotate, max_width)

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    found = 100.0 * float(np.mean(raw_track.detected)) if len(raw_track.t) else 0.0
    arm_ok = 100.0 * float(np.mean(a.confidence >= 0.5)) if len(a.confidence) else 0.0
    warnings = video_warnings(found, arm_ok, len(a.cycles))

    s = Session(
        run_dir=run_dir, created=time.strftime("%Y-%m-%d %H:%M"), style=style, tracking=tracking,
        profile=dict(profile), video_name=video.name, fps=fps,
        duration_s=float(a.arm.t[-1]) if len(a.arm.t) else 0.0, near_side=near, arms=arms,
        video_raw=raw, video_web=web, keyframes=keys, not_checked=not_checked(model), model=model,
        track=track, found_pct=found, arm_tracked_pct=arm_ok, warnings=warnings,
    )
    report("Done", 1.0)
    return s


# ---------------------------------------------------------------- history

def history_entry(s: Session) -> dict:
    a = s.near
    m = arm_metrics(a)
    sc = score(a)
    return {
        "date": s.created, "style": s.style, "video": s.video_name,
        "swimmer": s.profile.get("name", ""), "run_dir": str(s.run_dir),
        "strokes": m.get("strokes", 0),
        "stroke_rate_per_min": m.get("stroke_rate_per_min"),
        "cycle_s": m.get("cycle_s"),
        "mid_pull_elbow_deg": m.get("mid_pull_elbow_deg"),
        "glide_s": m.get("glide_s"),
        "score_pct": sc["pct"],
    }


def append_history(path: Path, entry: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in entry.items()}
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(clean) + "\n")


def load_history(path: Path) -> list[dict]:
    try:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except OSError:
        return []
