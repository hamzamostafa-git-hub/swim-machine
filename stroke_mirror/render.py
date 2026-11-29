"""Draw phases and per-stroke feedback onto a video, and make browser-friendly copies."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2

from .feedback import CheckResult
from .phases import Cycle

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
STATUS_STYLE = {  # marker, BGR colour
    "pass": ("OK", (90, 220, 90)),
    "fail": ("X ", (80, 80, 255)),
    "info": ("i ", (190, 190, 190)),
}


def _box_text(frame, lines, org, scale, align_right=False):
    """Draw coloured lines of text on a dark box. lines = [(text, colour)]."""
    if not lines:
        return
    font = cv2.FONT_HERSHEY_SIMPLEX
    sizes = [cv2.getTextSize(t, font, scale, 1)[0] for t, _ in lines]
    lh = max(h for _, h in sizes) + int(10 * scale)
    bw = max(w for w, _ in sizes) + 16
    bh = lh * len(lines) + 8
    x, y = org
    if align_right:
        x = frame.shape[1] - bw - 8
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + bw, y + bh), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, dst=frame)
    for k, (t, col) in enumerate(lines):
        cv2.putText(frame, t, (x + 8, y + lh * (k + 1) - 4), font, scale, col, 1, cv2.LINE_AA)


def render(video_in: Path, video_out: Path, labels, times, side: str,
           cycles: list[Cycle] | None = None, results: list[list[CheckResult]] | None = None) -> None:
    """Write video_out = video_in + phase label + timeline + feedback for the current stroke."""
    cap = cv2.VideoCapture(str(video_in))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    writer = None
    n = len(labels)
    cycles = cycles or []
    results = results or [[] for _ in cycles]
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok or i >= n:
            break
        h, w = frame.shape[:2]
        if writer is None:
            writer = cv2.VideoWriter(str(video_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        scale = max(0.5, w / 1400)
        lab = labels[i]
        phase = f"{side} arm: {PHASE_TEXT[lab]}" if lab else f"{side} arm: --"
        _box_text(frame, [(phase, PHASE_COLOR[lab])], (0, 4), scale * 1.3, align_right=True)

        t = times[i]
        for k, (c, res) in enumerate(zip(cycles, results), 1):
            if c.entry_t <= t < c.end_t:
                lines = [(f"Stroke {k}", (255, 255, 255))]
                info = 0
                for r in res:
                    if r.status == "info":
                        info += 1
                        continue
                    mark, col = STATUS_STYLE[r.status]
                    val = r.value_text.replace("°", "")
                    tgt = r.target_text.replace("°", "").replace("–", "-")
                    lines.append((f"{mark} {r.label}: {val} ({tgt})", col))
                if info:
                    lines.append((f"+ {info} proposed (not judged)", STATUS_STYLE["info"][1]))
                bar_h = max(8, h // 40)
                lh = cv2.getTextSize("Ag", cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][1] + int(10 * scale)
                _box_text(frame, lines, (0, h - bar_h - 14 - lh * len(lines)), scale, align_right=True)
                break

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


def to_browser_mp4(src: Path, dst: Path) -> Path:
    """Re-encode to H.264 so browsers can play it. Returns src unchanged if ffmpeg isn't available."""
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return src
    cmd = [exe, "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(dst)]
    try:
        subprocess.run(cmd, check=True, capture_output=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (subprocess.CalledProcessError, OSError):
        return src
    return dst
