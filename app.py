"""Stroke Mirror web app (runs on your own computer).

Start it with:
    .venv\\Scripts\\python.exe -m streamlit run app.py

It opens in your browser. Nothing is uploaded to the internet: the video is
processed on this computer and results are saved in the output folder.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from stroke_mirror.feedback import STYLES, check_cycle, load_model, not_checked, summarise
from stroke_mirror.phases import detect, load_arm, pick_near_side, write_outputs
from stroke_mirror.render import render, to_browser_mp4
from stroke_mirror.tracker import RunOptions, run

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / "app"
PROFILE_FILE = ROOT / "output" / "profile.json"

ACCURACY = {
    "Fast (lite model)": "lite",
    "Balanced (full model)": "full",
    "Most accurate, slowest (heavy model)": "heavy",
}

st.set_page_config(page_title="Stroke Mirror", layout="wide")


def load_profile() -> dict:
    try:
        return json.loads(PROFILE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_profile(p: dict) -> None:
    PROFILE_FILE.parent.mkdir(parents=True, exist_ok=True)
    PROFILE_FILE.write_text(json.dumps(p, indent=2), encoding="utf-8")


# ---------------- sidebar: swimmer profile and settings ----------------
prof = load_profile()
with st.sidebar:
    st.header("Swimmer")
    name = st.text_input("Name (optional)", prof.get("name", ""))
    age = st.number_input("Age", 5, 100, int(prof.get("age", 20)))
    genders = ["Male", "Female", "Prefer not to say"]
    gender = st.selectbox("Gender", genders, index=genders.index(prof.get("gender", "Male"))
                          if prof.get("gender") in genders else 0)
    height = st.number_input("Height (cm)", 100, 230, int(prof.get("height_cm", 175)))
    span = st.number_input("Arm span (cm)", 100, 250, int(prof.get("arm_span_cm", 180)))
    if st.button("Save profile"):
        save_profile({"name": name, "age": age, "gender": gender, "height_cm": height, "arm_span_cm": span})
        st.success("Saved.")
    st.caption("The profile is stored on this computer only. It isn't used in the checks yet.")

    st.header("Settings")
    style = st.radio("Technique model", list(STYLES), index=1)
    accuracy = st.selectbox("Tracking", list(ACCURACY), index=1)
    rotate = st.selectbox("Rotate video", [0, 90, 180, 270], index=0,
                          help="Use this if a phone video comes out sideways.")

# ---------------- main page ----------------
st.title("Stroke Mirror")
st.write("Upload a **side-view** video of freestyle arm strokes (lying on a bench, or underwater "
         "from the side). Whole body in frame, camera still.")

video = st.file_uploader("Video", type=["mp4", "mov", "avi", "m4v", "mkv"])
go = st.button("Analyse", type="primary", disabled=video is None)

if go and video is not None:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(video.name).stem)[:40] + "_" + stamp
    run_dir = OUT / stem
    run_dir.mkdir(parents=True, exist_ok=True)
    src = run_dir / f"input{Path(video.name).suffix.lower()}"
    src.write_bytes(video.getbuffer())

    bar = st.progress(0.0, text="Tracking the body…")

    def on_progress(done: int, total: int) -> None:
        if total and done % 5 == 0:
            bar.progress(min(done / total, 1.0), text=f"Tracking the body… frame {done} of {total}")

    try:
        _, data_csv = run(RunOptions(
            source=str(src), out_dir=run_dir, model=ACCURACY[accuracy], max_width=640,
            rotate=rotate, preview=False, save_video=True, progress=on_progress, stem="video",
        ))
    except RuntimeError as e:
        st.error(str(e))
        st.stop()

    bar.progress(1.0, text="Finding the strokes…")
    side = pick_near_side(data_csv)
    arm = load_arm(data_csv, side)
    labels, cycles = detect(arm)
    write_outputs(run_dir, "video", arm, labels, cycles)
    model = load_model(style)
    results = [check_cycle(c, model) for c in cycles]

    bar.progress(1.0, text="Drawing the results on the video…")
    raw = run_dir / "video_feedback_raw.mp4"
    render(run_dir / "video_annotated.mp4", raw, labels, arm.t, side, cycles, results)
    playable = to_browser_mp4(raw, run_dir / "video_feedback.mp4")
    bar.empty()

    st.session_state["result"] = {
        "dir": str(run_dir), "video": str(playable), "side": side, "style": style,
        "cycles": cycles, "results": results, "not_checked": not_checked(model),
        "detected": int(sum(1 for x in labels if x)), "frames": len(labels),
    }

res = st.session_state.get("result")
if res:
    cycles, results = res["cycles"], res["results"]
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Video")
        st.video(res["video"])
        st.caption(f"Analysed the {res['side']} arm (the one nearest the camera). "
                   "Colours on the bottom bar: yellow entry/glide, green pull, blue finish, purple recovery.")
        with open(res["video"], "rb") as fh:
            st.download_button("Download video", fh, file_name="stroke_mirror_feedback.mp4")

    with right:
        st.subheader(f"Summary: {res['style']}")
        if not cycles:
            st.warning("No complete strokes found. Check the video is a side view with the whole "
                       "arm visible, and try 'Most accurate' tracking.")
        else:
            sm = summarise(results)
            avg = sum(c.cycle_s for c in cycles) / len(cycles)
            a, b = st.columns(2)
            a.metric("Complete strokes", len(cycles))
            b.metric("Average stroke time", f"{avg:.2f} s")
            if sm.judged:
                st.metric("Approved checks passed", f"{sm.passed} of {sm.judged}")
                for label, (p, n) in sm.per_check.items():
                    icon = "✅" if p == n else ("⚠️" if p else "❌")
                    st.write(f"{icon} **{label}**: {p} of {n} strokes")
            else:
                st.info("This model has no approved numbers that can be measured from the side yet, "
                        "so nothing is judged. The measurements below are information only.")

        with st.expander("Not checked in this video"):
            for label, why in res["not_checked"]:
                st.write(f"- **{label}**: {why}")

    if cycles:
        st.subheader("Stroke by stroke")
        st.caption("✅ / ❌ = approved rule.  ℹ️ = proposed number, shown for information, not judged.")
        for k, (c, rs) in enumerate(zip(cycles, results), 1):
            with st.expander(f"Stroke {k}: starts at {c.entry_t:.2f} s, lasts {c.cycle_s:.2f} s",
                             expanded=k == 1):
                for r in rs:
                    icon = {"pass": "✅", "fail": "❌", "info": "ℹ️"}[r.status]
                    st.write(f"{icon} {r.message}")

        st.subheader("Measurements")
        df = pd.DataFrame([{
            "stroke": k, "start s": round(c.entry_t, 2), "glide s": round(c.glide_s, 2),
            "pull s": round(c.pull_s, 2), "recovery s": round(c.recovery_s, 2),
            "stroke s": round(c.cycle_s, 2), "mid-pull elbow °": round(c.mid_pull_elbow_deg),
            "finish elbow °": round(c.finish_elbow_deg), "finish upper arm °": round(c.finish_shoulder_deg),
            "mid-recovery elbow °": round(c.mid_recovery_elbow_deg),
            "elbow above hand (mid-recovery)": c.mid_recovery_elbow_above_wrist,
            "hand past hip cm": round(c.finish_past_hip_cm, 1),
        } for k, c in enumerate(cycles, 1)])
        st.dataframe(df, hide_index=True, use_container_width=True)
        st.download_button("Download measurements (CSV)", df.to_csv(index=False), "strokes.csv", "text/csv")

    st.caption(f"All files for this run: {res['dir']}")
