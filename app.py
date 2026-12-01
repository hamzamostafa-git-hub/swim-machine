"""Stroke Mirror lab (runs on your own computer).

Start it with:
    .venv\\Scripts\\python.exe -m streamlit run app.py

It opens in your browser. Nothing is uploaded to the internet: the video is
processed on this computer and results are saved in the output folder.
"""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from stroke_mirror import charts
from stroke_mirror.feedback import STYLES
from stroke_mirror.report import build_pdf
from stroke_mirror.session import (STROKE_MIN_CONFIDENCE, analyse, append_history, arm_metrics, coach_feedback,
                                   history_entry, load_history, score)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / "app"
PROFILE_FILE = ROOT / "output" / "profile.json"
HISTORY_FILE = ROOT / "output" / "history.jsonl"

TRACKING = {
    "Most accurate (heavy model, slower)": "heavy",
    "Balanced (full model)": "full",
    "Fast (lite model)": "lite",
}
QUALITY = {"Standard (960 px wide)": 960, "High (1280 px, slower)": 1280, "Fast (640 px)": 640}

st.set_page_config(page_title="Stroke Mirror Lab", page_icon="🏊", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 3.2rem;}
.lab-band {background:#0B3954;color:#fff;padding:14px 20px;border-radius:10px;margin-bottom:14px;
           display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:6px}
.lab-band b {font-size:1.25rem;letter-spacing:.04em}
.lab-band span {opacity:.85;font-size:.9rem}
.fb {border-left:5px solid #ccc;padding:6px 10px;margin:4px 0;background:#F7F8FA;border-radius:4px}
.fb.bad {border-color:#D64545} .fb.good {border-color:#2FA84F} .fb.info {border-color:#C9CED6}
@media (prefers-color-scheme: dark) { .fb {background:#1E232B} }
</style>""", unsafe_allow_html=True)


def fmt(v, nd=1, unit=""):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    return f"{v:.{nd}f}{unit}"


def load_profile() -> dict:
    try:
        return json.loads(PROFILE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_profile(p: dict) -> None:
    PROFILE_FILE.parent.mkdir(parents=True, exist_ok=True)
    PROFILE_FILE.write_text(json.dumps(p, indent=2), encoding="utf-8")


# ---------------- sidebar ----------------
prof = load_profile()
with st.sidebar:
    st.header("Swimmer")
    name = st.text_input("Name", prof.get("name", ""))
    age = st.number_input("Age", 5, 100, int(prof.get("age", 20)))
    genders = ["Male", "Female", "Prefer not to say"]
    gender = st.selectbox("Gender", genders, index=genders.index(prof.get("gender")) if prof.get("gender") in genders else 0)
    height = st.number_input("Height (cm)", 100, 230, int(prof.get("height_cm", 175)))
    span = st.number_input("Arm span (cm)", 100, 250, int(prof.get("arm_span_cm", 180)))
    profile = {"name": name, "age": age, "gender": gender, "height_cm": height, "arm_span_cm": span}
    if st.button("Save profile"):
        save_profile(profile)
        st.success("Saved on this computer.")

    st.header("Analysis")
    style = st.radio("Technique model", list(STYLES), index=1)
    tracking = st.selectbox("Tracking accuracy", list(TRACKING), index=0)
    quality = st.selectbox("Video resolution used", list(QUALITY), index=0)
    rotate = st.selectbox("Rotate video", [0, 90, 180, 270], index=0,
                          help="Use this if a phone video comes out sideways.")
    st.caption("On a laptop without a graphics card, 'Most accurate' takes roughly 3–10 seconds "
               "per second of video.")

# ---------------- header + upload ----------------
st.markdown("<div class='lab-band'><b>STROKE MIRROR · LAB</b>"
            "<span>Freestyle technique analysis from a side-view video</span></div>", unsafe_allow_html=True)

up_col, tip_col = st.columns([3, 2])
with up_col:
    video = st.file_uploader("Upload a side-view video (bench or underwater from the side)",
                             type=["mp4", "mov", "avi", "m4v", "mkv"])
    go = st.button("Analyse", type="primary", disabled=video is None)
with tip_col:
    st.markdown("**For the best tracking**\n- Whole body in frame, camera still and level\n"
                "- Good light, plain background, fitted clothes\n- 5–20 s is plenty (3+ strokes)")

if go and video is not None:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(video.name).stem)[:40] + "_" + stamp
    run_dir = OUT / stem
    run_dir.mkdir(parents=True, exist_ok=True)
    src = run_dir / f"input{Path(video.name).suffix.lower()}"
    src.write_bytes(video.getbuffer())
    bar = st.progress(0.0, text="Starting…")
    try:
        sess = analyse(src, run_dir, style, profile, tracking=TRACKING[tracking], rotate=rotate,
                       max_width=QUALITY[quality], progress=lambda t, f: bar.progress(min(f, 1.0), text=t))
    except RuntimeError as e:
        bar.empty()
        st.error(str(e))
        st.stop()
    sess.video_name = video.name
    bar.progress(1.0, text="Making charts and the PDF report…")
    ch = charts.make_all(sess, run_dir / "charts")
    pdf = build_pdf(sess, ch, run_dir / "lab_report.pdf")
    append_history(HISTORY_FILE, history_entry(sess))
    bar.empty()
    st.session_state["lab"] = {"session": sess, "charts": ch, "pdf": pdf}

lab = st.session_state.get("lab")
if not lab:
    hist = load_history(HISTORY_FILE)
    if hist:
        st.subheader("Previous sessions")
        st.dataframe(pd.DataFrame(hist)[["date", "swimmer", "style", "video", "strokes",
                                         "stroke_rate_per_min", "score_pct"]],
                     hide_index=True, use_container_width=True)
    st.stop()

sess, ch, pdf = lab["session"], lab["charts"], lab["pdf"]
a = sess.near
m = arm_metrics(a)
sc = score(a)
fb = coach_feedback(a)

st.markdown(f"#### {sess.profile.get('name') or 'Swimmer'} · {sess.style} · {sess.created}")
if sess.warnings:
    st.warning(f"⚠️ Swimmer found in only {sess.found_pct:.0f}% of frames. See the Overview tab.")
d1, d2, _ = st.columns([1, 1, 3])
with open(pdf, "rb") as fh:
    d1.download_button("⬇ PDF lab report", fh, file_name=f"stroke_mirror_{sess.created[:10]}.pdf",
                       mime="application/pdf", type="primary")
with open(sess.video_web, "rb") as fh:
    d2.download_button("⬇ Analysed video", fh, file_name="stroke_mirror_video.mp4")

tabs = st.tabs(["Overview", "Video", "Timing", "Angles", "Hand path", "Strokes", "Left vs right", "History"])

# ---------------- overview
with tabs[0]:
    if sess.warnings:
        st.error("**This video could not be analysed well.**\n\n" + "\n\n".join(sess.warnings))
    k = st.columns(6)
    k[0].metric("Technique score", f"{sc['pct']:.0f}%" if sc["pct"] is not None else "–",
                help="Share of approved checks passed. Only rules the coach approved count.")
    k[1].metric("Strokes", m.get("strokes", 0))
    k[2].metric("Stroke rate", fmt(m.get("stroke_rate_per_min"), 1, " /min"))
    k[3].metric("Cycle time", fmt(m.get("cycle_s"), 2, " s"), help=f"± {fmt(m.get('cycle_sd_s'), 2)} s")
    k[4].metric("Consistency", fmt(m.get("consistency_cv_pct"), 1, "%"),
                help="How much the cycle time varies between strokes. Lower = steadier.")
    k[5].metric("Swimmer found", f"{sess.found_pct:.0f}%",
                help=f"Share of frames where the swimmer was found. Arm clearly tracked in {sess.arm_tracked_pct:.0f}% of frames. "
                     f"Strokes below {STROKE_MIN_CONFIDENCE:.0%} confidence are shown but not judged.")

    if sc["pct"] is None and a.cycles:
        st.info("No approved rule for this style can be measured from a side view yet, so nothing is judged. "
                "Everything below is information.")
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Coach feedback")
        for title, items, cls in (("Work on", fb["work_on"], "bad"), ("Doing well", fb["good"], "good"),
                                  ("For information", fb["info"], "info")):
            if items:
                st.markdown(f"**{title}**")
                for it in items:
                    st.markdown(f"<div class='fb {cls}'>{it}</div>", unsafe_allow_html=True)
    with right:
        st.subheader("Approved checks")
        if sc["per_check"]:
            for label, v in sc["per_check"].items():
                st.progress(v["pct"] / 100, text=f"{label}: {v['passed']} of {v['judged']} strokes")
        else:
            st.caption("None judged in this session.")
        ph = m.get("phase_pct", {})
        if ph:
            st.subheader("Phase split")
            st.bar_chart(pd.DataFrame({"% of stroke": [ph["entry_glide"], ph["pull"], ph["finish"], ph["recovery"]]},
                                      index=["1 Entry/glide", "2 Pull", "3 Finish", "4 Recovery"]),
                         horizontal=True, height=180)
    if sess.keyframes:
        st.subheader("Key positions (most typical stroke)")
        cols = st.columns(len(sess.keyframes))
        for col, (nm, p) in zip(cols, sess.keyframes.items()):
            col.image(str(p), caption=nm, use_container_width=True)
    with st.expander("Not checked in this video"):
        for label, why in sess.not_checked:
            st.write(f"- **{label}**: {why}")

# ---------------- video
with tabs[1]:
    st.video(str(sess.video_web))
    st.caption(f"Smoothed skeleton, angles, the {sess.near_side} arm's phase and each stroke's checks. "
               "Bottom bar: yellow entry/glide, green pull, blue finish, purple recovery. "
               "'LOW TRACKING CONFIDENCE' marks frames where the arm was hard to see.")

# ---------------- charts
with tabs[2]:
    for key in ("timeline", "strokes"):
        if key in ch:
            st.image(str(ch[key]), use_container_width=True)
with tabs[3]:
    if "profiles" in ch:
        st.image(str(ch["profiles"]), use_container_width=True)
        st.caption("Each stroke stretched to 0–100% (entry to next entry). Green box = approved target; "
                   "hatched = proposed, not judged.")
    if "checks" in ch:
        st.image(str(ch["checks"]), use_container_width=True)
with tabs[4]:
    if "hand_path" in ch:
        c1, c2 = st.columns([3, 2])
        c1.image(str(ch["hand_path"]), use_container_width=True)
        c2.markdown("The hand's path relative to the shoulder, seen from the side, coloured by phase. "
                    "Lines that sit on top of each other mean a repeatable stroke.")

# ---------------- strokes
with tabs[5]:
    for i, (c, rs, conf) in enumerate(zip(a.cycles, a.results, a.stroke_confidence), 1):
        flag = "" if conf >= STROKE_MIN_CONFIDENCE else " · ⚠️ low tracking confidence, not judged"
        with st.expander(f"Stroke {i}: {c.entry_t:.2f} s, lasts {c.cycle_s:.2f} s · confidence {conf:.0%}{flag}",
                         expanded=i == 1):
            for r in rs:
                icon = {"pass": "✅", "fail": "❌", "info": "ℹ️", "skipped": "⚠️"}[r.status]
                st.write(f"{icon} {r.message}")
    df = pd.DataFrame([{
        "stroke": i, "start s": round(c.entry_t, 2), "glide s": round(c.glide_s, 2), "pull s": round(c.pull_s, 2),
        "finish s": round(c.finish_hold_s, 2), "recovery s": round(c.recovery_s, 2), "cycle s": round(c.cycle_s, 2),
        "mid-pull elbow °": round(c.mid_pull_elbow_deg), "finish elbow °": round(c.finish_elbow_deg),
        "upper arm at finish °": round(c.finish_shoulder_deg), "mid-recovery elbow °": round(c.mid_recovery_elbow_deg),
        "elbow above hand": c.mid_recovery_elbow_above_wrist, "hand past hip cm": round(c.finish_past_hip_cm, 1),
        "confidence %": round(100 * conf),
    } for i, (c, conf) in enumerate(zip(a.cycles, a.stroke_confidence), 1)])
    st.dataframe(df, hide_index=True, use_container_width=True)
    st.download_button("⬇ Measurements (CSV)", df.to_csv(index=False), "strokes.csv", "text/csv")

# ---------------- left vs right
with tabs[6]:
    rows = []
    for side in ("left", "right"):
        arm = sess.arms[side]
        mm = arm_metrics(arm)
        rows.append({
            "arm": side.title(),
            "status": "nearest the camera" if arm.near else ("reliable" if arm.reliable else "mostly hidden"),
            "tracking confidence %": round(100 * arm.mean_visibility),
            "strokes": mm.get("strokes", 0),
            "stroke rate /min": fmt(mm.get("stroke_rate_per_min"), 1),
            "mid-pull elbow °": fmt(mm.get("mid_pull_elbow_deg"), 0),
            "glide s": fmt(mm.get("glide_s"), 2),
            "pull s": fmt(mm.get("pull_s"), 2),
            "recovery s": fmt(mm.get("recovery_s"), 2),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    far = [s for s in sess.arms.values() if not s.near][0]
    if not far.reliable:
        st.warning(f"The {far.side} arm is mostly behind the body in this video, so its numbers aren't "
                   "trustworthy and it isn't judged. Film the other side and analyse that video for a real "
                   "left/right comparison.")

# ---------------- history
with tabs[7]:
    hist = load_history(HISTORY_FILE)
    hc = charts.history(hist, sess.run_dir / "charts" / "history.png")
    if hc:
        st.image(str(hc), use_container_width=True)
    else:
        st.caption("Analyse more sessions to see progress over time.")
    if hist:
        st.dataframe(pd.DataFrame(hist).drop(columns=["run_dir"], errors="ignore"), hide_index=True,
                     use_container_width=True)

st.caption(f"All files for this session: {sess.run_dir}")
