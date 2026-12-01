"""PDF lab report for one session (reportlab)."""

from __future__ import annotations

import math
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

from .session import STROKE_MIN_CONFIDENCE, arm_metrics, coach_feedback, score

INK = colors.HexColor("#1F2A37")
MUTED = colors.HexColor("#6B7785")
LINE = colors.HexColor("#E3E7EC")
BAND = colors.HexColor("#0B3954")
ACCENT = colors.HexColor("#0B6E99")
GOOD = colors.HexColor("#2FA84F")
BAD = colors.HexColor("#D64545")
SOFT = colors.HexColor("#F4F6F8")

PAGE_W, PAGE_H = A4
MARGIN = 14 * mm
CONTENT_W = PAGE_W - 2 * MARGIN

ss = getSampleStyleSheet()
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=12, textColor=INK,
                    spaceBefore=8, spaceAfter=4)
BODY = ParagraphStyle("body", parent=ss["BodyText"], fontName="Helvetica", fontSize=9, leading=12.5, textColor=INK)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=7.5, leading=10, textColor=MUTED)
LABEL = ParagraphStyle("label", parent=BODY, fontSize=7, leading=9, textColor=MUTED)
BIG = ParagraphStyle("big", parent=BODY, fontName="Helvetica-Bold", fontSize=16, leading=19, textColor=INK)
SCORE = ParagraphStyle("score", parent=BODY, fontName="Helvetica-Bold", fontSize=30, leading=34,
                       textColor=ACCENT, alignment=TA_CENTER)
CENTER_SMALL = ParagraphStyle("cs", parent=SMALL, alignment=TA_CENTER)


def _fmt(v, nd=1, unit=""):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    return f"{v:.{nd}f}{unit}"


def _img(path: Path, width: float) -> Image:
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(str(path)).getSize()
    return Image(str(path), width=width, height=width * ih / iw)


def _header_footer(session):
    def draw(canvas, doc):
        canvas.saveState()
        canvas.setFillColor(BAND)
        canvas.rect(0, PAGE_H - 18 * mm, PAGE_W, 18 * mm, stroke=0, fill=1)
        canvas.setFillColor(colors.white)
        canvas.setFont("Helvetica-Bold", 13)
        canvas.drawString(MARGIN, PAGE_H - 11 * mm, "STROKE MIRROR")
        canvas.setFont("Helvetica", 9)
        canvas.drawString(MARGIN + 44 * mm, PAGE_H - 11 * mm, "Technique lab report")
        canvas.drawRightString(PAGE_W - MARGIN, PAGE_H - 11 * mm, f"{session.style}  ·  {session.created}")
        canvas.setFillColor(MUTED)
        canvas.setFont("Helvetica", 7)
        canvas.drawString(MARGIN, 8 * mm, "Judged only against rules approved by the coach. "
                          "Proposed numbers are shown for information.")
        canvas.drawRightString(PAGE_W - MARGIN, 8 * mm, f"Page {doc.page}")
        canvas.restoreState()
    return draw


def _card(title: str, rows: list[tuple[str, str]], width: float) -> Table:
    data = [[Paragraph(title.upper(), LABEL), ""]]
    data += [[Paragraph(k, SMALL), Paragraph(v, BODY)] for k, v in rows]
    t = Table(data, colWidths=[width * 0.42, width * 0.58])
    t.setStyle(TableStyle([
        ("SPAN", (0, 0), (1, 0)),
        ("BACKGROUND", (0, 0), (-1, -1), SOFT),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
    ]))
    return t


def _tiles(items: list[tuple[str, str, str]]) -> Table:
    """items = (label, value, sub)"""
    cells = []
    for label, value, sub in items:
        cells.append([Paragraph(label.upper(), LABEL), Paragraph(value, BIG), Paragraph(sub, SMALL)])
    w = CONTENT_W / len(items)
    t = Table([[c for c in cells]], colWidths=[w] * len(items))
    t.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.5, LINE),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, LINE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return t


def _bullets(items, color) -> list:
    out = []
    for text in items:
        t = Table([["", Paragraph(text, BODY)]], colWidths=[3 * mm, CONTENT_W - 3 * mm])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, 0), color),
            ("LEFTPADDING", (1, 0), (1, 0), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        out += [t, Spacer(1, 2)]
    return out


def build_pdf(session, charts: dict[str, Path], path: Path) -> Path:
    a = session.near
    m = arm_metrics(a)
    sc = score(a)
    fb = coach_feedback(a)
    p = session.profile
    story = []

    # ---------------- page 1: summary
    half = (CONTENT_W - 6 * mm) / 2
    swimmer = _card("Swimmer", [
        ("Name", p.get("name") or "–"), ("Age", str(p.get("age", "–"))), ("Gender", p.get("gender", "–")),
        ("Height", f"{p.get('height_cm', '–')} cm"), ("Arm span", f"{p.get('arm_span_cm', '–')} cm"),
    ], half)
    sess = _card("Session", [
        ("Video", session.video_name), ("Length", f"{session.duration_s:.1f} s"),
        ("Model", session.style), ("Tracking", f"{session.tracking} model, smoothed"),
        ("Arm analysed", f"{session.near_side} (nearest the camera), confidence {a.mean_visibility:.0%}"),
        ("Swimmer found", f"{session.found_pct:.0f}% of frames"),
    ], half)
    t = Table([[swimmer, "", sess]], colWidths=[half, 6 * mm, half])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
    story += [Spacer(1, 4 * mm), t, Spacer(1, 5 * mm)]
    if session.warnings:
        wt = Table([[Paragraph("<b>This video could not be analysed well</b><br/>" +
                               "<br/>".join(session.warnings), BODY)]], colWidths=[CONTENT_W])
        wt.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FDF3E1")),
                                ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#E08A1F")),
                                ("LEFTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 6),
                                ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
        story += [wt, Spacer(1, 5 * mm)]

    if sc["pct"] is not None:
        score_txt = f"{sc['pct']:.0f}%"
        score_sub = f"{sc['passed']} of {sc['judged']} approved checks passed"
    else:
        score_txt = "–"
        score_sub = "No approved rule measurable from the side for this style yet"
    rows = [[Paragraph("TECHNIQUE SCORE", LABEL)], [Paragraph(score_txt, SCORE)], [Paragraph(score_sub, CENTER_SMALL)]]
    score_box = Table(rows, colWidths=[52 * mm])
    score_box.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 1, ACCENT), ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                                   ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    per = [[Paragraph("<b>Approved check</b>", SMALL), Paragraph("<b>Strokes on target</b>", SMALL)]]
    for label, v in sc["per_check"].items():
        col = "#2FA84F" if v["passed"] == v["judged"] else ("#D64545" if v["passed"] == 0 else "#E08A1F")
        per.append([Paragraph(label, BODY),
                    Paragraph(f"<font color='{col}'><b>{v['passed']} of {v['judged']}</b></font>", BODY)])
    if len(per) == 1:
        per.append([Paragraph("None judged in this session", SMALL), ""])
    per_t = Table(per, colWidths=[CONTENT_W - 52 * mm - 6 * mm - 30 * mm, 30 * mm])
    per_t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    t = Table([[score_box, "", per_t]], colWidths=[52 * mm, 6 * mm, CONTENT_W - 58 * mm])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    story += [t, Spacer(1, 5 * mm)]

    ph = m.get("phase_pct", {})
    story.append(_tiles([
        ("Strokes", str(m.get("strokes", 0)), f"{session.near_side} arm, complete"),
        ("Stroke rate", _fmt(m.get("stroke_rate_per_min"), 1), "cycles per minute"),
        ("Cycle time", _fmt(m.get("cycle_s"), 2, " s"), f"± {_fmt(m.get('cycle_sd_s'), 2)} s"),
        ("Consistency", _fmt(m.get("consistency_cv_pct"), 1, "%"), "cycle-time variation (lower = steadier)"),
        ("Phase split", f"{_fmt(ph.get('pull'), 0)}% pull",
         f"glide {_fmt(ph.get('entry_glide'), 0)}% · finish {_fmt(ph.get('finish'), 0)}% · "
         f"recovery {_fmt(ph.get('recovery'), 0)}%"),
    ]))

    story.append(Paragraph("Coach feedback", H2))
    if fb["work_on"]:
        story.append(Paragraph("<b>Work on</b>", BODY))
        story += _bullets(fb["work_on"], BAD)
    if fb["good"]:
        story.append(Paragraph("<b>Doing well</b>", BODY))
        story += _bullets(fb["good"], GOOD)
    if fb["info"]:
        story.append(Paragraph("<b>For information</b>", BODY))
        story += _bullets(fb["info"], LINE)

    if session.keyframes:
        n = len(session.keyframes)
        w = (CONTENT_W - (n - 1) * 3 * mm) / n
        imgs = [_img(pth, w) for pth in session.keyframes.values()]
        caps = [Paragraph(name, CENTER_SMALL) for name in session.keyframes]
        kt = Table([imgs, caps], colWidths=[w + 3 * mm] * n)
        kt.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("ALIGN", (0, 0), (-1, -1), "CENTER")]))
        story += [KeepTogether([Paragraph("Key positions (most typical stroke)", H2), kt])]

    # ---------------- page 2: timing
    story.append(PageBreak())
    story.append(Paragraph("Stroke timing", H2))
    for key in ("timeline", "strokes"):
        if key in charts:
            story += [_img(charts[key], CONTENT_W), Spacer(1, 4 * mm)]

    # ---------------- page 3: angles
    story.append(PageBreak())
    story.append(Paragraph("Joint angles", H2))
    story.append(Paragraph("Each stroke is stretched to 0–100% (entry to the next entry) so strokes can be "
                           "laid on top of each other. Shaded columns are the average phases.", SMALL))
    if "profiles" in charts:
        story += [_img(charts["profiles"], CONTENT_W), Spacer(1, 4 * mm)]
    if "checks" in charts:
        story.append(Paragraph("Checks, stroke by stroke", H2))
        story.append(Paragraph("Green band = approved target, hatched = proposed (not judged). "
                               "A cross marks a stroke with low tracking confidence.", SMALL))
        story += [_img(charts["checks"], CONTENT_W)]

    # ---------------- page 4: path, both arms, details
    story.append(PageBreak())
    if "hand_path" in charts:
        story.append(Paragraph("Hand path", H2))
        story.append(_img(charts["hand_path"], CONTENT_W * 0.62))

    story.append(Paragraph("Left and right arm", H2))
    lr = [[Paragraph(f"<b>{h}</b>", SMALL) for h in
           ("Arm", "Tracking confidence", "Strokes", "Stroke rate", "Mid-pull elbow", "Glide", "Status")]]
    for side in ("left", "right"):
        arm = session.arms[side]
        mm_ = arm_metrics(arm)
        status = "nearest the camera" if arm.near else (
            "reliable" if arm.reliable else "mostly hidden: low confidence, not judged")
        lr.append([Paragraph(side.title(), BODY), Paragraph(f"{arm.mean_visibility:.0%}", BODY),
                   Paragraph(str(mm_.get("strokes", 0)), BODY),
                   Paragraph(_fmt(mm_.get("stroke_rate_per_min"), 1), BODY),
                   Paragraph(_fmt(mm_.get("mid_pull_elbow_deg"), 0, "°"), BODY),
                   Paragraph(_fmt(mm_.get("glide_s"), 2, " s"), BODY), Paragraph(status, SMALL)])
    lrt = Table(lr, colWidths=[16 * mm, 26 * mm, 16 * mm, 22 * mm, 26 * mm, 18 * mm, CONTENT_W - 124 * mm])
    lrt.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    story += [lrt, Paragraph("From the side, the far arm is behind the body. Film the other side to analyse "
                             "it properly.", SMALL)]

    story.append(Paragraph("Stroke by stroke", H2))
    hdr = ("#", "Start", "Glide", "Pull", "Recov.", "Cycle", "Mid-pull elbow", "Finish elbow",
           "Upper arm at finish", "Conf.")
    rows = [[Paragraph(f"<b>{h}</b>", SMALL) for h in hdr]]
    for k, (c, conf) in enumerate(zip(a.cycles, a.stroke_confidence), 1):
        rows.append([str(k), f"{c.entry_t:.2f}", f"{c.glide_s:.2f}", f"{c.pull_s:.2f}", f"{c.recovery_s:.2f}",
                     f"{c.cycle_s:.2f}", _fmt(c.mid_pull_elbow_deg, 0, "°"), _fmt(c.finish_elbow_deg, 0, "°"),
                     _fmt(c.finish_shoulder_deg, 0, "°"),
                     f"{conf:.0%}" + ("" if conf >= STROKE_MIN_CONFIDENCE else " (low)")])
    st = Table(rows, repeatRows=1)
    st.setStyle(TableStyle([("FONTSIZE", (0, 1), (-1, -1), 8), ("TEXTCOLOR", (0, 1), (-1, -1), INK),
                            ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE), ("ALIGN", (1, 1), (-1, -1), "RIGHT")]))
    story += [st, Paragraph("Times in seconds.", SMALL)]

    if session.not_checked:
        story.append(Paragraph("Not checked in this video", H2))
        for label, why in session.not_checked:
            story.append(Paragraph(f"<b>{label}</b>: {why}", BODY))

    story.append(KeepTogether([Paragraph("How this was measured", H2), Paragraph(
        "Body points are tracked in every frame with MediaPipe Pose. Points the tracker is unsure of are "
        "dropped, short gaps are filled, and the motion is smoothed using the frames before and after. "
        "Phases come from the hand's position along the body line. Angles are measured in 3D. "
        f"Strokes with average tracking confidence below {STROKE_MIN_CONFIDENCE:.0%} are shown but not judged.",
        SMALL)]))

    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
                            topMargin=24 * mm, bottomMargin=16 * mm,
                            title="Stroke Mirror lab report", author="Stroke Mirror")
    hf = _header_footer(session)
    doc.build(story, onFirstPage=hf, onLaterPages=hf)
    return path
