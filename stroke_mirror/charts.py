"""Lab-style charts (PNG) for the app and the PDF report. Uses matplotlib."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from .feedback import CHECKS, _bounds, _spec  # noqa: E402

PHASE_RGB = {
    "entry_glide": "#F2B33D",
    "pull": "#2FA84F",
    "finish": "#3B7DDD",
    "recovery": "#C04FC0",
}
PHASE_NAME = {"entry_glide": "Entry / glide", "pull": "Pull", "finish": "Finish", "recovery": "Recovery"}
INK = "#1F2A37"
MUTED = "#6B7785"
GRID = "#E3E7EC"
APPROVED = "#2FA84F"
PROPOSED = "#9AA5B1"
ACCENT = "#0B6E99"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.titlecolor": INK,
    "axes.titlelocation": "left",
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})


def _phase_legend(ax, loc="upper right"):
    handles = [Patch(color=PHASE_RGB[p], label=PHASE_NAME[p]) for p in PHASE_RGB]
    if loc == "below":
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4,
                  frameon=False, fontsize=7.5)
    else:
        ax.legend(handles=handles, loc=loc, ncol=4, frameon=False, fontsize=7.5)


def _cycle_slices(a):
    t = a.arm.t
    out = []
    for c in a.cycles:
        idx = np.flatnonzero((t >= c.entry_t) & (t < c.end_t))
        if len(idx) > 3:
            out.append(idx)
    return out


def _resample(y, n=101):
    x = np.linspace(0, 1, len(y))
    xs = np.linspace(0, 1, n)
    ok = ~np.isnan(y)
    if ok.sum() < 2:
        return np.full(n, np.nan)
    return np.interp(xs, x[ok], y[ok])


def _mean_phase_bounds(a):
    """Average share of the cycle for each phase -> list of (phase, start%, end%)."""
    tot = {p: 0.0 for p in PHASE_RGB}
    for c in a.cycles:
        tot["entry_glide"] += c.glide_s
        tot["pull"] += c.pull_s
        tot["finish"] += c.finish_hold_s
        tot["recovery"] += c.recovery_s
    s = sum(tot.values()) or 1
    out, x = [], 0.0
    for p in ("entry_glide", "pull", "finish", "recovery"):
        w = 100 * tot[p] / s
        out.append((p, x, x + w))
        x += w
    return out


def timeline(session, path: Path) -> Path:
    a = session.near
    t = a.arm.t
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(9, 3.6), sharex=True,
                                   gridspec_kw={"height_ratios": [1, 3.2], "hspace": 0.08})
    # phase band
    for i in range(len(t) - 1):
        lab = a.labels[i]
        if lab:
            ax0.axvspan(t[i], t[i + 1], color=PHASE_RGB[lab], lw=0)
    for k, c in enumerate(a.cycles, 1):
        ax0.text((c.entry_t + c.end_t) / 2, 0.5, f"S{k}", ha="center", va="center", fontsize=7.5,
                 color="white", fontweight="bold")
    ax0.set_yticks([])
    ax0.set_ylim(0, 1)
    ax0.grid(False)
    ax0.set_title(f"Phase timeline and joint angles: {session.near_side} arm")
    # angles
    ax1.plot(t, a.arm.elbow_deg, color=ACCENT, lw=1.6, label="Elbow")
    ax1.plot(t, a.arm.shoulder_deg, color="#E07A1F", lw=1.2, label="Shoulder (upper arm vs body)")
    low = a.confidence < 0.6
    if low.any():
        ax1.fill_between(t, 0, 185, where=low, color="#D0D5DB", alpha=0.6, lw=0, label="Low tracking confidence")
    for c in a.cycles:
        ax1.axvline(c.entry_t, color=GRID, lw=1)
    ax1.set_ylim(0, 185)
    ax1.set_ylabel("Angle (°)")
    ax1.set_xlabel("Time (s)")
    ax1.legend(loc="lower right", frameon=False, fontsize=7.5, ncol=3)
    fig.savefig(path)
    plt.close(fig)
    return path


def angle_profiles(session, path: Path) -> Path:
    a = session.near
    model = session.model
    sl = _cycle_slices(a)
    bounds = _mean_phase_bounds(a)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    specs = [
        ("Elbow angle through the stroke", a.arm.elbow_deg,
         [(("pull", "elbow_angle_deg"), "pull"), (("finish", "elbow_angle_deg"), "finish"),
          (("recovery", "elbow_angle_deg"), "recovery")]),
        ("Upper arm vs body through the stroke", a.arm.shoulder_deg,
         [(("finish", "shoulder_angle_deg"), "finish")]),
    ]
    for ax, (title, sig, targets) in zip(axes, specs):
        for p, x0, x1 in bounds:
            ax.axvspan(x0, x1, color=PHASE_RGB[p], alpha=0.10, lw=0)
        curves = [_resample(sig[idx]) for idx in sl]
        x = np.linspace(0, 100, 101)
        for cv in curves:
            ax.plot(x, cv, color=ACCENT, lw=0.8, alpha=0.35)
        if curves:
            ax.plot(x, np.nanmean(curves, axis=0), color=ACCENT, lw=2.2, label="Average stroke")
        for path_, phase in targets:
            spec = _spec(model, path_)
            if not isinstance(spec, dict):
                continue
            st = str(spec.get("status", "")).lower()
            if st not in ("coach", "proposed"):
                continue
            lo, hi = _bounds(spec)
            lo = 0 if lo is None else lo
            hi = 180 if hi is None else hi
            x0, x1 = next((b0, b1) for p, b0, b1 in bounds if p == phase)
            if st == "coach":
                ax.fill_between([x0, x1], lo, hi, color=APPROVED, alpha=0.22, lw=0)
                ax.plot([x0, x1, x1, x0, x0], [lo, lo, hi, hi, lo], color=APPROVED, lw=1)
            else:
                ax.fill_between([x0, x1], lo, hi, facecolor="none", edgecolor=PROPOSED, hatch="///", lw=0.8)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 185)
        ax.set_title(title)
        ax.set_xlabel("% of stroke (0 = entry)")
        ax.set_ylabel("Angle (°)")
    handles = [plt.Line2D([], [], color=ACCENT, lw=2.2, label="Average stroke"),
               plt.Line2D([], [], color=ACCENT, lw=0.8, alpha=0.4, label="Each stroke"),
               Patch(facecolor=APPROVED, alpha=0.3, label="Approved target"),
               Patch(facecolor="none", edgecolor=PROPOSED, hatch="///", label="Proposed (not judged)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def hand_path(session, path: Path) -> Path:
    a = session.near
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    f, d = a.arm.forward, a.arm.down
    for idx in _cycle_slices(a):
        for i in idx[:-1]:
            lab = a.labels[i]
            if lab and not (np.isnan(f[i]) or np.isnan(f[i + 1])):
                ax.plot(f[i:i + 2], d[i:i + 2], color=PHASE_RGB[lab], lw=1.6, alpha=0.85,
                        solid_capstyle="round")
    ax.scatter([0], [0], s=60, color=INK, zorder=5)
    ax.annotate("shoulder", (0, 0), xytext=(6, -10), textcoords="offset points", fontsize=7.5, color=INK)
    ax.scatter([-1], [0], s=60, color=MUTED, zorder=5)
    ax.annotate("hip", (-1, 0), xytext=(6, -10), textcoords="offset points", fontsize=7.5, color=MUTED)
    ax.axhline(0, color=MUTED, lw=0.8, ls="--")
    ax.invert_yaxis()
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("← feet          along the body (torso lengths)          head →")
    ax.set_ylabel("below body line ↓")
    ax.set_title("Hand path (side view)")
    _phase_legend(ax, loc="below")
    fig.savefig(path)
    plt.close(fig)
    return path


def stroke_bars(session, path: Path) -> Path:
    a = session.near
    n = len(a.cycles)
    fig, ax = plt.subplots(figsize=(9, 0.45 * max(n, 2) + 1.0))
    for k, c in enumerate(a.cycles):
        y = n - k
        x = 0.0
        for p, dur in (("entry_glide", c.glide_s), ("pull", c.pull_s), ("finish", c.finish_hold_s),
                       ("recovery", c.recovery_s)):
            ax.barh(y, dur, left=x, color=PHASE_RGB[p], height=0.6, edgecolor="white", lw=1)
            if dur > 0.12:
                ax.text(x + dur / 2, y, f"{dur:.2f}", ha="center", va="center", fontsize=7, color="white")
            x += dur
        conf = a.stroke_confidence[k] if a.stroke_confidence else 1.0
        flag = "" if conf >= 0.6 else "  low confidence"
        ax.text(x + 0.03, y, f"{c.cycle_s:.2f} s  ·  conf {conf:.0%}{flag}", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(range(n, 0, -1), [f"Stroke {k}" for k in range(1, n + 1)])
    ax.set_xlabel("Time from entry (s)")
    ax.set_title("Phase durations per stroke")
    ax.xaxis.set_label_coords(0.5, -0.12)
    ax.grid(axis="y", visible=False)
    xmax = max((c.cycle_s for c in a.cycles), default=1)
    ax.set_xlim(0, xmax * 1.45)
    _phase_legend(ax, loc="below")
    fig.savefig(path)
    plt.close(fig)
    return path


def check_dots(session, path: Path) -> Path | None:
    """One small panel per numeric check: each stroke's value against the target band."""
    a = session.near
    model = session.model
    panels = []
    for c in CHECKS:
        if c.kind != "range":
            continue
        spec = _spec(model, c.path)
        if not isinstance(spec, dict) or str(spec.get("status", "")).lower() not in ("coach", "proposed"):
            continue
        vals = [getattr(cy, c.metric) for cy in a.cycles]
        if not any(v is not None and not (isinstance(v, float) and math.isnan(v)) for v in vals):
            continue
        panels.append((c, spec, vals))
    if not panels:
        return None
    cols = min(3, len(panels))
    rows = math.ceil(len(panels) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(9, 2.3 * rows), squeeze=False)
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    for ax, (c, spec, vals) in zip(axes.flat, panels):
        approved = str(spec.get("status")).lower() == "coach"
        lo, hi = _bounds(spec)
        xs = np.arange(1, len(vals) + 1)
        finite = [v for v in vals if v is not None and not math.isnan(v)]
        limits = [x for x in (lo, hi) if x is not None]
        ymin = min(finite + limits)
        ymax = max(finite + limits)
        pad = (ymax - ymin) * 0.25 + (5 if c.unit == "°" else 0.05)
        band_lo = lo if lo is not None else ymin - pad
        band_hi = hi if hi is not None else ymax + pad
        if approved:
            ax.axhspan(band_lo, band_hi, color=APPROVED, alpha=0.18, lw=0)
        else:
            ax.axhspan(band_lo, band_hi, facecolor="none", edgecolor=PROPOSED, hatch="///", lw=0)
        for x, v, conf in zip(xs, vals, a.stroke_confidence):
            if v is None or math.isnan(v):
                continue
            inside = (lo is None or v >= lo) and (hi is None or v <= hi)
            col = (APPROVED if inside else "#D64545") if approved else MUTED
            mk = "o" if conf >= 0.6 else "x"
            ax.scatter([x], [v], color=col, s=28, marker=mk, zorder=3)
        ax.set_xticks(xs)
        ax.set_ylim(ymin - pad, ymax + pad)
        ax.set_title(c.label, fontsize=8.5)
        ax.set_xlabel("Stroke", fontsize=7.5)
        tag = "approved" if approved else "proposed, not judged"
        ax.text(0.99, 0.02, tag, transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5,
                color=APPROVED if approved else MUTED)
        unit = c.unit.strip()
        if unit:
            ax.set_ylabel(unit)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def history(entries: list[dict], path: Path) -> Path | None:
    pts = [e for e in entries if e.get("stroke_rate_per_min")]
    if len(pts) < 2:
        return None
    fig, ax = plt.subplots(figsize=(9, 2.6))
    x = np.arange(len(pts))
    ax.plot(x, [e["stroke_rate_per_min"] for e in pts], marker="o", color=ACCENT, label="Stroke rate (/min)")
    ax.set_ylabel("Stroke rate (/min)")
    ax2 = ax.twinx()
    sc = [e.get("score_pct") for e in pts]
    if any(s is not None for s in sc):
        ax2.plot(x, [s if s is not None else np.nan for s in sc], marker="s", color=APPROVED,
                 label="Approved checks passed (%)")
        ax2.set_ylim(0, 105)
        ax2.set_ylabel("Checks passed (%)")
    ax2.grid(False)
    ax.set_xticks(x, [f"{e['date'][5:10]}\n{e['style'].split('- ')[-1]}" for e in pts], fontsize=7)
    ax.set_title("Progress across sessions")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False, fontsize=7.5)
    fig.savefig(path)
    plt.close(fig)
    return path


def make_all(session, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    charts = {}
    if session.near.cycles:
        charts["timeline"] = timeline(session, out_dir / "timeline.png")
        charts["profiles"] = angle_profiles(session, out_dir / "angle_profiles.png")
        charts["hand_path"] = hand_path(session, out_dir / "hand_path.png")
        charts["strokes"] = stroke_bars(session, out_dir / "stroke_phases.png")
        dots = check_dots(session, out_dir / "checks.png")
        if dots:
            charts["checks"] = dots
    return charts
