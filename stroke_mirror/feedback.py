"""Compare each detected stroke with a technique model.

Only rules the coach APPROVED (status: coach) are judged. Rules whose numbers
are still PROPOSED are shown as information, never as right/wrong. Rules with
no number yet, or that can't be seen from a side view, are listed as "not
checked". When the coach approves a number in technique_models/*.yaml, the
matching check becomes judged automatically; no code change needed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import yaml

from .phases import Cycle

MODEL_DIR = Path(__file__).resolve().parent.parent / "technique_models"

STYLES = {
    "Freestyle - sprint": "freestyle_sprint.yaml",
    "Freestyle - distance": "freestyle_distance.yaml",
}


def load_model(style: str) -> dict:
    with open(MODEL_DIR / STYLES[style], encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@dataclass(frozen=True)
class CheckDef:
    key: str
    label: str
    path: tuple[str, str]       # where the number lives in the model YAML
    metric: str                 # Cycle attribute holding the measurement
    unit: str = ""
    kind: str = "range"         # "range" (min/max/value-as-max) or "bool"
    low_word: str = "too low"   # how to describe a value under the minimum
    high_word: str = "too high" # ... over the maximum


# Measurable from a side view. Order = order shown to the swimmer.
CHECKS = [
    CheckDef("glide", "Glide before the pull", ("glide", "glide_time_s"), "glide_s", " s",
             low_word="too short", high_word="too long"),
    CheckDef("glide_max", "Glide before the pull", ("glide", "max_glide_time_s"), "glide_s", " s",
             low_word="too short", high_word="too long"),
    CheckDef("pull_elbow", "Elbow angle at mid-pull", ("pull", "elbow_angle_deg"), "mid_pull_elbow_deg", "°",
             low_word="too bent", high_word="too straight"),
    CheckDef("finish_elbow", "Elbow at the finish", ("finish", "elbow_angle_deg"), "finish_elbow_deg", "°",
             low_word="too bent", high_word="too straight"),
    CheckDef("finish_shoulder", "Upper arm vs body at the finish", ("finish", "shoulder_angle_deg"),
             "finish_shoulder_deg", "°", low_word="too close", high_word="too far from the body"),
    CheckDef("recovery_elbow", "Elbow angle mid-recovery", ("recovery", "elbow_angle_deg"),
             "mid_recovery_elbow_deg", "°", low_word="too bent", high_word="too straight"),
    CheckDef("recovery_high_elbow", "Elbow above the hand in recovery", ("recovery", "elbow_above_wrist"),
             "mid_recovery_elbow_above_wrist", kind="bool"),
]

# Rules in the model that a side view can't measure (yet).
NOT_MEASURABLE = [
    (("entry", "max_sideways_offset_m"), "Hand enters in front of the shoulder",
     "sideways position needs a front view or an underwater view from below"),
    (("finish", "hand_to_thigh_gap_m"), "Hand-to-thigh gap at the finish",
     "the gap is depth from the side; needs a front view or an underwater view from below"),
    (("body_rotation", "peak_shoulder_rotation_deg"), "Body rotation",
     "not reliable from a side view on a bench yet"),
    (("kick", "kicks_per_cycle"), "Kicks per cycle", "kick counting isn't built yet (legs must be in view)"),
    (("hand_shape", "rule"), "Hand open, fingers together", "needs a separate hand tracker"),
]


@dataclass
class CheckResult:
    key: str
    label: str
    status: str          # "pass" | "fail" | "info" | "skipped" (low tracking confidence)
    approved: bool
    value_text: str
    target_text: str
    message: str


def _spec(model: dict, path):
    node = model.get(path[0], {})
    return node.get(path[1]) if isinstance(node, dict) else None


def _target_text(spec: dict, unit: str) -> str:
    lo, hi = spec.get("min"), spec.get("max")
    if lo is None and hi is None and spec.get("value") is not None:
        hi = spec["value"]
    if lo is not None and hi is not None:
        return f"{lo:g}–{hi:g}{unit}"
    if lo is not None:
        return f"at least {lo:g}{unit}"
    return f"at most {hi:g}{unit}"


def _bounds(spec: dict):
    lo, hi = spec.get("min"), spec.get("max")
    if lo is None and hi is None and spec.get("value") is not None:
        hi = spec["value"]
    return lo, hi


def check_cycle(cycle: Cycle, model: dict) -> list[CheckResult]:
    out = []
    for c in CHECKS:
        spec = _spec(model, c.path)
        if not isinstance(spec, dict):
            continue
        status = str(spec.get("status", "")).lower()
        if status not in ("coach", "proposed"):
            continue
        approved = status == "coach"
        v = getattr(cycle, c.metric)

        if c.kind == "bool":
            want = bool(spec.get("value"))
            if v is None:
                continue
            ok = bool(v) == want
            value_text = "yes" if v else "no"
            target_text = "yes" if want else "no"
            msg = f"{c.label}: {value_text} (target {target_text})"
        else:
            if v is None or (isinstance(v, float) and math.isnan(v)):
                continue
            lo, hi = _bounds(spec)
            if lo is None and hi is None:
                continue
            ok = (lo is None or v >= lo) and (hi is None or v <= hi)
            value_text = f"{v:.2f}{c.unit}" if c.unit == " s" else f"{v:.0f}{c.unit}"
            target_text = _target_text(spec, c.unit)
            if ok:
                msg = f"{c.label}: {value_text} (target {target_text})"
            elif lo is not None and v < lo:
                msg = f"{c.label}: {value_text}, {c.low_word} (target {target_text})"
            else:
                msg = f"{c.label}: {value_text}, {c.high_word} (target {target_text})"

        if approved:
            result = "pass" if ok else "fail"
        else:
            result = "info"
            msg += " (proposed number, not judged)"
        out.append(CheckResult(c.key, c.label, result, approved, value_text, target_text, msg))
    return out


def not_checked(model: dict) -> list[tuple[str, str]]:
    """Rules in the model that aren't measured, with the reason."""
    rows = []
    for path, label, why in NOT_MEASURABLE:
        if path[0] in model:
            rows.append((label, why))
    if "mistakes_file" in model:
        rows.append(("Common mistakes (arm timing, head, crossover, breathing)", "not built yet"))
    return rows


@dataclass
class Summary:
    strokes: int
    judged: int
    passed: int
    per_check: dict      # label -> (passed, judged)


def summarise(results: list[list[CheckResult]]) -> Summary:
    per: dict[str, list[int]] = {}
    judged = passed = 0
    for stroke in results:
        for r in stroke:
            if not r.approved or r.status not in ("pass", "fail"):
                continue
            judged += 1
            passed += r.status == "pass"
            p = per.setdefault(r.label, [0, 0])
            p[0] += r.status == "pass"
            p[1] += 1
    return Summary(len(results), judged, passed, {k: tuple(v) for k, v in per.items()})


def mark_low_confidence(results: list[CheckResult], confidence: float) -> list[CheckResult]:
    """Turn judged results into 'skipped' for a stroke the tracker wasn't sure about."""
    out = []
    for r in results:
        if r.status in ("pass", "fail"):
            r = CheckResult(r.key, r.label, "skipped", r.approved, r.value_text, r.target_text,
                            f"{r.message.split(' (target')[0]} (not judged: tracking confidence {confidence:.0%})")
        out.append(r)
    return out
