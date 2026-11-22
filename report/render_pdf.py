"""Render report blocks to a PDF with ReportLab (A4, running footer, outline bookmarks)."""
from __future__ import annotations

import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfgen import canvas
from reportlab.platypus import (BaseDocTemplate, Frame, HRFlowable, Image, KeepTogether, ListFlowable, ListItem, PageBreak,
                                PageTemplate, Paragraph, Preformatted, Spacer, Table, TableStyle)

NAVY, TEAL, AMBER, GREY, LIGHT, RED = (colors.HexColor(c) for c in ("#1F3A5F", "#2A9D8F", "#E9A23B", "#6B7A8F", "#EEF2F7", "#D1495B"))
INK = colors.HexColor("#222B36")
PAGE_W, PAGE_H = A4
MARGIN_X, MARGIN_T, MARGIN_B = 1.75 * cm, 1.55 * cm, 1.6 * cm
FRAME_W = PAGE_W - 2 * MARGIN_X

ST = {
    "p": ParagraphStyle("p", fontName="Helvetica", fontSize=8.9, leading=11.9, textColor=INK, spaceAfter=4.2, alignment=TA_LEFT),
    "h1": ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=13.5, leading=16, textColor=NAVY, spaceBefore=9, spaceAfter=2, keepWithNext=1),
    "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=10, leading=12.5, textColor=colors.HexColor("#13665C"), spaceBefore=5.5, spaceAfter=2.5, keepWithNext=1),
    "bullet": ParagraphStyle("bullet", fontName="Helvetica", fontSize=8.9, leading=11.7, textColor=INK, spaceAfter=1.8),
    "cell": ParagraphStyle("cell", fontName="Helvetica", fontSize=7.5, leading=9.4, textColor=INK),
    "cellh": ParagraphStyle("cellh", fontName="Helvetica-Bold", fontSize=7.5, leading=9.4, textColor=colors.white),
    "caption": ParagraphStyle("caption", fontName="Helvetica-Oblique", fontSize=7.7, leading=9.6, textColor=GREY, spaceBefore=2, spaceAfter=6, alignment=TA_LEFT),
    "figcap": ParagraphStyle("figcap", fontName="Helvetica-Oblique", fontSize=7.7, leading=9.6, textColor=GREY, spaceBefore=1, spaceAfter=6, alignment=TA_CENTER),
    "code": ParagraphStyle("code", fontName="Courier", fontSize=7.3, leading=9.2, textColor=INK, backColor=LIGHT, borderPadding=(5, 6, 5, 6),
                           leftIndent=6, rightIndent=6, spaceBefore=3, spaceAfter=7),
    "ref": ParagraphStyle("ref", fontName="Helvetica", fontSize=7.6, leading=9.6, textColor=INK, leftIndent=10, firstLineIndent=-10, spaceAfter=1.5),
}


def _md(text: str) -> str:
    """Our markup -> ReportLab markup (<code> -> Courier font; links coloured)."""
    text = re.sub(r"<code>(.*?)</code>", r'<font face="Courier" size="8" color="#13304F">\1</font>', text, flags=re.S)
    text = re.sub(r'<link href="([^"]+)">(.*?)</link>', r'<a href="\1" color="#1565C0"><u>\2</u></a>', text)
    return text


def _para(text, style):
    return Paragraph(_md(text), style)


class NumberedCanvas(canvas.Canvas):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._saved = []

    def showPage(self):
        self._saved.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total = len(self._saved)
        for state in self._saved:
            self.__dict__.update(state)
            if self._pageNumber > 1:
                self.setFont("Helvetica", 7.4)
                self.setFillColor(GREY)
                self.drawString(MARGIN_X, 0.9 * cm, "Production Fraud Detection System  |  MLME Graded Assignment 1  |  2025EM1200253")
                self.drawRightString(PAGE_W - MARGIN_X, 0.9 * cm, f"Page {self._pageNumber} of {total}")
                self.setStrokeColor(colors.HexColor("#D5DBE3"))
                self.setLineWidth(0.5)
                self.line(MARGIN_X, 1.25 * cm, PAGE_W - MARGIN_X, 1.25 * cm)
            super().showPage()
        super().save()


class Doc(BaseDocTemplate):
    def __init__(self, path, title, author):
        super().__init__(str(path), pagesize=A4, leftMargin=MARGIN_X, rightMargin=MARGIN_X, topMargin=MARGIN_T, bottomMargin=MARGIN_B,
                         title=title, author=author, subject="Machine Learning Model Engineering - Graded Assignment 1")
        self.addPageTemplates([PageTemplate(id="all", frames=[Frame(MARGIN_X, MARGIN_B, FRAME_W, PAGE_H - MARGIN_T - MARGIN_B, id="f",
                                                                    leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)])])
        self._n = 0

    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph) and flowable.style.name in ("h1", "h2"):
            self._n += 1
            key = f"h{self._n}"
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(re.sub(r"<[^>]+>", "", flowable.text), key, level=0 if flowable.style.name == "h1" else 1, closed=False)


def _img(path, width):
    from PIL import Image as PILImage

    w, h = PILImage.open(path).size
    return Image(str(path), width=width, height=width * h / w)


def _table(blk):
    head, rows, widths = blk["head"], blk["rows"], blk["widths"]
    align = blk.get("align") or ["l"] * len(head)
    cw = [FRAME_W * w for w in widths]

    def cell(txt, style, a):
        st = ParagraphStyle("x", parent=style, alignment={"l": 0, "c": 1, "r": 2}[a])
        return Paragraph(_md(str(txt)), st)

    data = [[cell(h, ST["cellh"], a if a != "r" else "r") for h, a in zip(head, align)]]
    data += [[cell(c, ST["cell"], a) for c, a in zip(r, align)] for r in rows]
    t = Table(data, colWidths=cw, repeatRows=1)
    style = [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("LEFTPADDING", (0, 0), (-1, -1), 3.5), ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
             ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6),
             ("LINEBELOW", (0, 0), (-1, -1), 0.35, colors.HexColor("#D5DBE3")), ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#B9C3D0"))]
    for i in range(2, len(data), 2):
        style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#F5F8FB")))
    for i, r in enumerate(rows, start=1):  # colour PASS/FAIL cells
        for j, c in enumerate(r):
            if str(c) == "PASS":
                style.append(("BACKGROUND", (j, i), (j, i), colors.HexColor("#DDF3EF")))
            elif str(c) == "FAIL":
                style.append(("BACKGROUND", (j, i), (j, i), colors.HexColor("#FBE1E5")))
    t.setStyle(TableStyle(style))
    return t


def _flowables(blk):
    k = blk["t"]
    if k == "h1":
        return [_para(blk["text"], ST["h1"]), HRFlowable(width="100%", thickness=0.9, color=TEAL, spaceBefore=0, spaceAfter=4)]
    if k == "h2":
        return [_para(blk["text"], ST["h2"])]
    if k == "p":
        return [_para(blk["text"], ST["p"])]
    if k == "bullets":
        return [ListFlowable([ListItem(_para(i, ST["bullet"]), leftIndent=11, value="circle") for i in blk["items"]], bulletType="bullet",
                             start="\u2022", bulletFontSize=8, leftIndent=11, bulletColor=TEAL), Spacer(1, 3)]
    if k == "table":
        out = [_table(blk)]
        if blk.get("caption"):
            out.append(_para(blk["caption"], ST["caption"]))
        return [KeepTogether(out)] if len(blk["rows"]) <= 9 else out
    if k == "fig":
        return [KeepTogether([_img(blk["path"], FRAME_W * blk["width"]), _para(blk["caption"], ST["figcap"])])]
    if k == "figrow":
        w = FRAME_W * 0.485
        t = Table([[_img(p, w) for p in blk["paths"]]], colWidths=[FRAME_W / 2] * 2)
        t.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
        return [KeepTogether([t, _para(blk["caption"], ST["figcap"])])]
    if k == "side":
        tb = dict(blk["table"], caption=None)
        left_w = FRAME_W * blk["fig_width"]
        right_w = FRAME_W - left_w - 8
        tb_flow = _table({**tb, "widths": tb["widths"]})
        tb_flow._argW = [right_w * w for w in tb["widths"]]
        t = Table([[_img(blk["fig"], left_w), tb_flow]], colWidths=[left_w + 4, right_w + 4])
        t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
        return [KeepTogether([t, _para(blk["caption"], ST["figcap"])])]
    if k == "link_box":
        t = Table([[Paragraph(f'<font size="8" color="#1F3A5F"><b>{blk["label"]}</b></font><br/>'
                              f'<a href="{blk["url"]}" color="#1565C0"><u><font size="10.5">{blk["url"]}</font></u></a>', ST["p"])]],
                  colWidths=[FRAME_W])
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#E9F6F4")), ("BOX", (0, 0), (-1, -1), 1, TEAL),
                               ("LEFTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
        return [t, Spacer(1, 5)]
    if k == "code":
        return [Preformatted(blk["text"], ST["code"])]
    if k == "refs":
        return [Spacer(1, 2), _para("<b>References</b>", ST["p"])] + [_para(f"[{i}] {r}", ST["ref"]) for i, r in enumerate(blk["items"], 1)]
    raise ValueError(k)


def _cover(cv):
    st = lambda **kw: ParagraphStyle("c", **kw)
    out = [Spacer(1, 1.2 * cm),
           Paragraph("BITS PILANI  |  WORK INTEGRATED LEARNING PROGRAMMES", st(fontName="Helvetica-Bold", fontSize=9, textColor=TEAL, leading=12)),
           Paragraph("MSc ML Model Engineering  |  Graded Assignment 1 (20 marks)", st(fontName="Helvetica", fontSize=9, textColor=GREY, leading=12, spaceAfter=22)),
           Paragraph(cv["title"], st(fontName="Helvetica-Bold", fontSize=29, textColor=NAVY, leading=33, spaceAfter=8)),
           HRFlowable(width="38%", thickness=3, color=AMBER, spaceAfter=10, hAlign="LEFT"),
           Paragraph(cv["subtitle"], st(fontName="Helvetica", fontSize=12, textColor=INK, leading=16, spaceAfter=20))]
    s = cv["student"]
    info = Table([[Paragraph("<b>Student ID</b>", ST["p"]), Paragraph(s["id"], ST["p"])],
                  [Paragraph("<b>Student name</b>", ST["p"]), Paragraph(s["name"], ST["p"])],
                  [Paragraph("<b>Submission date</b>", ST["p"]), Paragraph(s["date"], ST["p"])]], colWidths=[3.4 * cm, 8 * cm], hAlign="LEFT")
    info.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#D5DBE3")), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                              ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    out += [info, Spacer(1, 14)]
    link = Table([[Paragraph('<font size="8.5" color="#1F3A5F"><b>Code repository (public)</b></font><br/>'
                             f'<a href="{cv["repo"]}" color="#1565C0"><u><font size="12">{cv["repo"]}</font></u></a>', ST["p"])]], colWidths=[FRAME_W])
    link.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#E9F6F4")), ("BOX", (0, 0), (-1, -1), 1.2, TEAL),
                              ("LEFTPADDING", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    out += [link, Spacer(1, 22), Paragraph("RESULTS AT A GLANCE", st(fontName="Helvetica-Bold", fontSize=8.5, textColor=GREY, leading=12, spaceAfter=5))]
    cells = []
    for big, label, sub in cv["kpis"]:
        cells.append([Paragraph(f'<font size="21" color="#1F3A5F"><b>{big}</b></font>', st(fontName="Helvetica", leading=24)),
                      Paragraph(f'<b>{label}</b>', st(fontName="Helvetica", fontSize=8.5, leading=11, textColor=INK)),
                      Paragraph(sub, st(fontName="Helvetica", fontSize=7.4, leading=9.5, textColor=GREY))])
    cw = FRAME_W / 4
    kp = Table([cells], colWidths=[cw] * 4)
    kp.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), LIGHT), ("LINEAFTER", (0, 0), (-2, -1), 3, colors.white), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                            ("LEFTPADDING", (0, 0), (-1, -1), 9), ("TOPPADDING", (0, 0), (-1, -1), 9), ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
                            ("LINEABOVE", (0, 0), (-1, 0), 2.5, TEAL)]))
    out += [kp, Spacer(1, 24)]
    out.append(Paragraph(
        "<b>Contents</b><br/>Executive summary  |  1 Problem formulation, scope and data  |  2 Leakage-free splitting and preprocessing  |  "
        "3 Model engineering and evaluation  |  4 Production system architecture  |  5 Operational analysis, profiling and monitoring  |  "
        "6 Code repository, reproducibility and traceability  |  7 Limitations and conclusion",
        st(fontName="Helvetica", fontSize=8.3, leading=12.6, textColor=INK)))
    out.append(PageBreak())
    return out


def render_pdf(blocks, cover, path: Path):
    for b in blocks:  # catch glyphs the base-14 fonts cannot draw before they turn into black boxes
        for v in ([b.get("text", "")] + list(b.get("items", [])) + [b.get("caption") or ""]
                  + [str(c) for r in b.get("rows", []) for c in r]):
            try:
                v.encode("cp1252")
            except UnicodeEncodeError as exc:
                raise ValueError(f"Unsupported character {exc.object[exc.start]!r} in: {v[:60]}") from exc
    doc = Doc(path, cover["title"], cover["student"]["name"])
    story = _cover(cover)
    for blk in blocks:
        story += _flowables(blk)
    doc.build(story, canvasmaker=NumberedCanvas)
