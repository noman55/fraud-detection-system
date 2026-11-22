"""Render the same report blocks to an editable DOCX (Google Docs / Word)."""
from __future__ import annotations

import html
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

NAVY, TEAL, GREY, INK = "1F3A5F", "13665C", "6B7A8F", "222B36"
TAG = re.compile(r'(<b>|</b>|<i>|</i>|<code>|</code>|<link href="[^"]+">|</link>)')


def _shade(cell_or_par, fill):
    el = cell_or_par._tc.get_or_add_tcPr() if hasattr(cell_or_par, "_tc") else cell_or_par._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"), shd.set(qn("w:fill"), fill)
    el.append(shd)


def _hyperlink(par, label, url, size=None):
    rid = par.part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True)
    h = OxmlElement("w:hyperlink")
    h.set(qn("r:id"), rid)
    r = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    c = OxmlElement("w:color")
    c.set(qn("w:val"), "1565C0")
    u = OxmlElement("w:u")
    u.set(qn("w:val"), "single")
    rpr.append(c), rpr.append(u)
    if size:
        sz = OxmlElement("w:sz")
        sz.set(qn("w:val"), str(int(size * 2)))
        rpr.append(sz)
    r.append(rpr)
    t = OxmlElement("w:t")
    t.text = label
    r.append(t)
    h.append(r)
    par._p.append(h)


def _runs(par, text, size=None, color=None, bold=False):
    b = i = code = False
    link = None
    buf_link = ""
    for tok in TAG.split(text):
        if tok == "<b>": b = True
        elif tok == "</b>": b = False
        elif tok == "<i>": i = True
        elif tok == "</i>": i = False
        elif tok == "<code>": code = True
        elif tok == "</code>": code = False
        elif tok.startswith("<link"):
            link, buf_link = re.search(r'href="([^"]+)"', tok).group(1), ""
        elif tok == "</link>":
            _hyperlink(par, buf_link, link, size)
            link = None
        elif tok:
            s = html.unescape(re.sub(r"<[^>]+>", "", tok))
            if link:
                buf_link += s
                continue
            run = par.add_run(s)
            run.bold, run.italic = b or bold, i
            if size: run.font.size = Pt(size)
            if code:
                run.font.name, run.font.size = "Courier New", Pt((size or 10) - 1)
            if color: run.font.color.rgb = RGBColor.from_string(color)


def render_docx(blocks, cover, path: Path):
    d = Document()
    sec = d.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(1.9)
    sec.top_margin, sec.bottom_margin = Cm(1.8), Cm(1.8)
    st = d.styles["Normal"]
    st.font.name, st.font.size = "Arial", Pt(10)
    st.paragraph_format.space_after = Pt(5)
    for name, size, col in (("Heading 1", 16, NAVY), ("Heading 2", 12, TEAL)):
        h = d.styles[name]
        h.font.name, h.font.size, h.font.bold = "Arial", Pt(size), True
        h.font.color.rgb = RGBColor.from_string(col)
        h.paragraph_format.space_before, h.paragraph_format.space_after = Pt(14 if name == "Heading 1" else 9), Pt(4)
    d.core_properties.title, d.core_properties.author = cover["title"], cover["student"]["name"]
    width_cm = 17.2

    # cover
    p = d.add_paragraph(); p.paragraph_format.space_before = Pt(60)
    _runs(p, "BITS PILANI | WORK INTEGRATED LEARNING PROGRAMMES", 10, TEAL, True)
    p = d.add_paragraph(); _runs(p, "MSc ML Model Engineering | Graded Assignment 1 (20 marks)", 10, GREY)
    p = d.add_paragraph(); p.paragraph_format.space_before = Pt(30); _runs(p, cover["title"], 28, NAVY, True)
    p = d.add_paragraph(); _runs(p, cover["subtitle"], 13, INK)
    p = d.add_paragraph(); p.paragraph_format.space_before = Pt(26)
    s = cover["student"]
    for k, v in (("Student ID", s["id"]), ("Student name", s["name"]), ("Submission date", s["date"])):
        _runs(p, f"{k}: ", 11, NAVY, True); _runs(p, v + "\n", 11)
    p = d.add_paragraph(); p.paragraph_format.space_before = Pt(14)
    _runs(p, "Code repository (public): ", 11, NAVY, True)
    _hyperlink(p, cover["repo"], cover["repo"], 11)
    p = d.add_paragraph(); p.paragraph_format.space_before = Pt(26); _runs(p, "RESULTS AT A GLANCE", 9, GREY, True)
    t = d.add_table(rows=1, cols=4)
    for cell, (big, label, sub) in zip(t.rows[0].cells, cover["kpis"]):
        _shade(cell, "EEF2F7")
        cell.paragraphs[0].text = ""
        _runs(cell.paragraphs[0], big, 18, NAVY, True)
        q = cell.add_paragraph(); _runs(q, label, 9, INK, True)
        q = cell.add_paragraph(); _runs(q, sub, 8, GREY)
    d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def table(blk, width=width_cm):
        head, rows = blk["head"], blk["rows"]
        align = blk.get("align") or ["l"] * len(head)
        t = d.add_table(rows=1, cols=len(head))
        t.style, t.alignment = "Table Grid", WD_TABLE_ALIGNMENT.CENTER
        for c, h, a in zip(t.rows[0].cells, head, align):
            _shade(c, NAVY)
            c.paragraphs[0].text = ""
            _runs(c.paragraphs[0], str(h), 8, "FFFFFF", True)
        for ri, r in enumerate(rows):
            cells = t.add_row().cells
            for c, v, a in zip(cells, r, align):
                c.paragraphs[0].text = ""
                _runs(c.paragraphs[0], str(v), 8)
                c.paragraphs[0].paragraph_format.space_after = Pt(1)
                if a == "r": c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
                if str(v) == "PASS": _shade(c, "DDF3EF")
                elif ri % 2: _shade(c, "F5F8FB")
        for row in t.rows:
            for c, w in zip(row.cells, blk["widths"]):
                c.width = Cm(width * w)
        return t

    def caption(text):
        p = d.add_paragraph()
        _runs(p, text, 8.5, GREY)
        for r in p.runs: r.italic = True

    for b in blocks:
        k = b["t"]
        if k == "h1": d.add_heading(html.unescape(re.sub(r"<[^>]+>", "", b["text"])), 1)
        elif k == "h2": d.add_heading(html.unescape(re.sub(r"<[^>]+>", "", b["text"])), 2)
        elif k == "p": _runs(d.add_paragraph(), b["text"], 10)
        elif k == "bullets":
            for it in b["items"]:
                _runs(d.add_paragraph(style="List Bullet"), it, 10)
        elif k == "table":
            table(b)
            if b.get("caption"): caption(b["caption"])
        elif k == "fig":
            d.add_picture(str(b["path"]), width=Cm(width_cm * b["width"]))
            d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            caption(b["caption"])
        elif k == "figrow":
            t = d.add_table(rows=1, cols=2)
            for c, pth in zip(t.rows[0].cells, b["paths"]):
                c.paragraphs[0].add_run().add_picture(str(pth), width=Cm(8.4))
            caption(b["caption"])
        elif k == "side":
            d.add_picture(str(b["fig"]), width=Cm(9))
            d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            table({**b["table"]}, width=11)
            caption(b["caption"])
        elif k == "link_box":
            p = d.add_paragraph(); _shade(p, "E9F6F4")
            _runs(p, b["label"] + " ", 10, NAVY, True)
            _hyperlink(p, b["url"], b["url"], 10.5)
        elif k == "code":
            p = d.add_paragraph(); _shade(p, "EEF2F7")
            r = p.add_run(b["text"]); r.font.name, r.font.size = "Courier New", Pt(8)
        elif k == "refs":
            _runs(d.add_paragraph(), "<b>References</b>", 10)
            for i, ref in enumerate(b["items"], 1):
                _runs(d.add_paragraph(), f"[{i}] {ref}", 8.5)
    d.save(path)
