"""Stroke Mirror: detect stroke phases from a tracked video (side view).

Run track.py on the video first, then:
    python analyze.py --video my_clip.mp4

It reads output/<name>_data.csv and writes:
    output/<name>_phases.csv   phase of the arm nearest the camera, every frame
    output/<name>_cycles.csv   one row per stroke: timings and measurements
    output/<name>_phases.mp4   the annotated video with the phase written on it

Measurements only. Nothing is scored against the technique models yet.
"""

import argparse
import math
import sys
from pathlib import Path

from stroke_mirror.feedback import STYLES, check_cycle, load_model, not_checked, summarise
from stroke_mirror.phases import detect, load_arm, pick_near_side, write_outputs
from stroke_mirror.render import render

def _f(v, unit=""):
    return "--" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.2f}{unit}"


def main(argv=None) -> int:
    try:  # don't crash on consoles that can't print the degree sign
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass
    p = argparse.ArgumentParser(description="Detect stroke phases from track.py output (side view).")
    p.add_argument("--video", type=Path, required=True, help="the same video you gave track.py")
    p.add_argument("--out-dir", type=Path, default=Path("output"), help="where track.py saved results")
    p.add_argument("--side", choices=["auto", "left", "right"], default="auto",
                   help="which arm to analyse (auto = the one nearest the camera)")
    p.add_argument("--style", choices=["sprint", "distance"],
                   help="also compare each stroke with this freestyle technique model")
    p.add_argument("--no-video", action="store_true", help="skip making the phase video")
    args = p.parse_args(argv)

    stem = args.video.stem
    data = args.out_dir / f"{stem}_data.csv"
    if not data.exists():
        print(f"Can't find {data}. Run track.py on this video first.", file=sys.stderr)
        return 1

    side = pick_near_side(data) if args.side == "auto" else args.side
    arm = load_arm(data, side)
    labels, cycles = detect(arm)
    phases_csv, cycles_csv = write_outputs(args.out_dir, stem, arm, labels, cycles)

    print(f"Arm analysed: {side} (nearest the camera)" if args.side == "auto" else f"Arm analysed: {side}")
    print(f"Complete strokes found: {len(cycles)}")
    if cycles:
        print(f"{'#':>2} {'entry s':>8} {'glide s':>8} {'pull s':>7} {'recov s':>8} {'cycle s':>8} "
              f"{'mid-pull elbow':>15} {'finish past hip':>16} {'hand-thigh line':>16} {'recov elbow>wrist':>18}")
        for k, c in enumerate(cycles, 1):
            print(f"{k:>2} {c.entry_t:>8.2f} {c.glide_s:>8.2f} {c.pull_s:>7.2f} {c.recovery_s:>8.2f} "
                  f"{c.cycle_s:>8.2f} {_f(c.mid_pull_elbow_deg, ' deg'):>15} "
                  f"{_f(c.finish_past_hip_cm, ' cm'):>16} {_f(c.finish_hand_thigh_line_cm, ' cm'):>16} "
                  f"{_f(c.recovery_elbow_above_wrist_pct, ' %'):>18}")
    results = None
    if args.style and cycles:
        style = f"Freestyle - {args.style}"
        model = load_model(style)
        results = [check_cycle(c, model) for c in cycles]
        print(f"\nFeedback ({style}). OK/X = approved rule, i = proposed number, not judged")
        for k, res in enumerate(results, 1):
            print(f"Stroke {k}:")
            for r in res:
                mark = {"pass": "OK", "fail": "X ", "info": "i "}[r.status]
                print(f"   {mark} {r.message}")
        sm = summarise(results)
        print(f"Approved checks passed: {sm.passed} of {sm.judged}")
        for label, why in not_checked(model):
            print(f"   not checked: {label} ({why})")
    print(f"Phases per frame: {phases_csv}")
    print(f"Strokes: {cycles_csv}")

    if not args.no_video:
        src = args.out_dir / f"{stem}_annotated.mp4"
        if not src.exists():
            src = args.video
        out = args.out_dir / f"{stem}_phases.mp4"
        render(src, out, labels, arm.t, side, cycles, results)
        print(f"Phase video: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
