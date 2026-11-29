"""Stroke Mirror, step 1: track a swimmer's pose and measure joint angles.

Examples (run inside the activated venv):
    python track.py --video my_clip.mp4
    python track.py --webcam
    python track.py --video my_clip.mp4 --no-preview --model full
"""

import argparse
import os
import sys
from pathlib import Path

# Must be decided before mediapipe is imported (it happens inside stroke_mirror).
if "--verbose" in sys.argv:
    os.environ["STROKE_MIRROR_VERBOSE"] = "1"

from stroke_mirror.pose import MODEL_URLS
from stroke_mirror.tracker import ROTATIONS, RunOptions, run


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Track pose and measure joint angles in a video or webcam feed.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", type=Path, help="path to a video file (mp4, mov, avi...)")
    src.add_argument("--webcam", type=int, nargs="?", const=0, metavar="INDEX",
                     help="use a webcam (default index 0)")
    p.add_argument("--out-dir", type=Path, default=Path("output"), help="where results are saved (default: output)")
    p.add_argument("--model", choices=list(MODEL_URLS), default="lite",
                   help="pose model: lite is fastest, heavy is most accurate (default: lite)")
    p.add_argument("--max-width", type=int, default=960,
                   help="scale frames down to this width for speed; 0 keeps the original (default: 960)")
    p.add_argument("--rotate", type=int, choices=sorted(ROTATIONS), default=0,
                   help="rotate frames clockwise by this many degrees (for sideways phone videos)")
    p.add_argument("--no-preview", action="store_true", help="don't open a preview window (faster)")
    p.add_argument("--verbose", action="store_true", help="show MediaPipe's internal log messages (for debugging)")
    p.add_argument("--no-video", action="store_true", help="only save the CSV, not the annotated video")
    args = p.parse_args(argv)

    if args.video is not None and not args.video.exists():
        print(f"Video not found: {args.video}", file=sys.stderr)
        return 1

    opts = RunOptions(
        source=args.webcam if args.webcam is not None else str(args.video),
        out_dir=args.out_dir,
        model=args.model,
        max_width=args.max_width,
        rotate=args.rotate,
        preview=not args.no_preview,
        save_video=not args.no_video,
    )
    try:
        video_path, csv_path = run(opts)
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return 1

    if video_path:
        print(f"Annotated video: {video_path}")
    print(f"Angles and landmarks CSV: {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
