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

import cv2

from stroke_mirror.phases import detect, load_arm, pick_near_side, write_outputs

PHASE_TEXT = {
    "entry_glide": "ENTRY / GLIDE",
    "pull": "PULL",
    "finish": "FINISH",
    "recovery": "RECOVERY",
    "": "",
}
PHASE_COLOR = {  # BGR
    "entry_glide": (80, 200, 255),
    "pull": (60, 200, 60),
    "finish": (255, 120, 60),
    "recovery": (200, 80, 220),
    "": (128, 128, 128),
}


def render(video_in: Path, video_out: Path, labels, side: str) -> None:
    cap = cv2.VideoCapture(str(video_in))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    writer = None
    n = len(labels)
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok or i >= n:
            break
        h, w = frame.shape[:2]
        if writer is None:
            writer = cv2.VideoWriter(str(video_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        lab = labels[i]
        scale = max(0.6, w / 1000)
        text = f"{side} arm: {PHASE_TEXT[lab]}" if lab else f"{side} arm: --"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        x, y = w - tw - 16, int(th + 16)
        cv2.rectangle(frame, (x - 8, y - th - 8), (w - 8, y + 10), (0, 0, 0), -1)
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, PHASE_COLOR[lab], 2, cv2.LINE_AA)
        # timeline bar along the bottom
        bar_h = max(8, h // 40)
        for j in range(n):
            x0, x1 = int(j * w / n), int((j + 1) * w / n)
            cv2.rectangle(frame, (x0, h - bar_h), (x1, h), PHASE_COLOR[labels[j]], -1)
        cx = int((i + 0.5) * w / n)
        cv2.rectangle(frame, (cx - 2, h - bar_h - 6), (cx + 2, h), (255, 255, 255), -1)
        writer.write(frame)
        i += 1
    cap.release()
    if writer is not None:
        writer.release()


def _f(v, unit=""):
    return "--" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.2f}{unit}"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Detect stroke phases from track.py output (side view).")
    p.add_argument("--video", type=Path, required=True, help="the same video you gave track.py")
    p.add_argument("--out-dir", type=Path, default=Path("output"), help="where track.py saved results")
    p.add_argument("--side", choices=["auto", "left", "right"], default="auto",
                   help="which arm to analyse (auto = the one nearest the camera)")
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
    print(f"Phases per frame: {phases_csv}")
    print(f"Strokes: {cycles_csv}")

    if not args.no_video:
        src = args.out_dir / f"{stem}_annotated.mp4"
        if not src.exists():
            src = args.video
        out = args.out_dir / f"{stem}_phases.mp4"
        render(src, out, labels, side)
        print(f"Phase video: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
