"""Build the submission report (PDF + editable DOCX) from saved artifacts.

Run:  python -m report.build_report [--no-figures]
Outputs (repo root): MLME_Assignment_<ID>_MOHAMMED_NOMAN_RAZVI.pdf and .docx
"""
from __future__ import annotations

import argparse

from report import content, make_figures
from report.render_docx import render_docx
from report.render_pdf import render_pdf
from src import config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-figures", action="store_true", help="reuse existing report/figures")
    ap.add_argument("--no-docx", action="store_true")
    args = ap.parse_args()
    if not args.no_figures:
        make_figures.main()
    data = content.load_all()
    blocks, cover = content.build_blocks(data), content.cover_data(data)
    pdf = config.ROOT / f"{content.FILENAME}.pdf"
    render_pdf(blocks, cover, pdf)
    print("wrote", pdf)
    if not args.no_docx:
        docx = config.ROOT / f"{content.FILENAME}.docx"
        render_docx(blocks, cover, docx)
        print("wrote", docx)


if __name__ == "__main__":
    main()
