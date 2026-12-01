#!/usr/bin/env python3
"""
Generate research_paper/report.docx from a copy of research_paper/report_template.docx
using research_paper/paper.tex, research_paper/reference.bib, and verified PNGs in
research_paper/figures/ as the sole sources of truth.

Includes MedSAM and SAM/MedSAM references while strictly excluding
MedSAM (Zero-Shot) metrics and figures.
Preserves all SRM University-AP crests, margins, section breaks, headers/footers,
page numbering formats, and styles from report_template.docx.
"""

from __future__ import annotations

import copy
import math
import os
import re
import shutil
from pathlib import Path

from PIL import Image
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
TEMPLATE_PATH = ROOT / "report_template.docx"
OUTPUT_PATH = ROOT / "report.docx"
BIB_PATH = ROOT / "reference.bib"
FIG_DIR = ROOT / "figures"

PROJECT_TITLE = (
    "Motion-Guided Self-Supervised Learning for Label-Efficient "
    "Cardiac Cine MRI Segmentation"
)
TEAM_MEMBERS = [
    ("Nishant Kumar", "AP23110010593"),
    ("Saket Mishra", "AP23110010660"),
    ("Ashok Kumar", "AP23110010599"),
]
GUIDE_NAME = "Dr. Pandu Sowkuntla"
HOD_NAME = "Dr. V M Manikandan"
FONT_NAME = "Palatino Linotype"
TEXT_WIDTH_DXA = 7920  # 11906 - 2160 - 1826 = 5.5 inches


# ---------------------------------------------------------------------------
# BibTeX parser (reads research_paper/reference.bib; no entries excluded)
# ---------------------------------------------------------------------------

EXCLUDED_BIB_KEYS: set[str] = set()


def _clean_tex(text: str) -> str:
    text = text.replace('{\\"a}', "ä").replace('\\"a', "ä")
    text = text.replace('{\\c{s}}', "ş").replace('\\c{s}', "ş")
    text = text.replace('{\\c{c}}', "ç").replace('\\c{c}', "ç")
    text = text.replace("{\\'a}", "á").replace("\\'a", "á")
    text = text.replace("{\\i}", "ı").replace("\\i", "ı")
    text = text.replace("{", "").replace("}", "")
    text = text.replace("--", "–")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _format_authors(raw_authors: str) -> str:
    parts = [p.strip() for p in raw_authors.split(" and ") if p.strip()]
    if not parts:
        return ""
    formatted = []
    for p in parts:
        if p.lower() == "others":
            formatted.append("et al.")
            continue
        if "," in p:
            last, first = [x.strip() for x in p.split(",", 1)]
            initials = " ".join(f"{tok[0]}." for tok in first.replace("-", " ").split() if tok)
            formatted.append(f"{initials} {last}".strip())
        else:
            formatted.append(p)
    if len(formatted) > 4:
        return f"{formatted[0]} et al."
    if formatted and formatted[-1] == "et al.":
        return ", ".join(formatted[:-1]) + " et al."
    if len(formatted) == 1:
        return formatted[0]
    if len(formatted) == 2:
        return f"{formatted[0]} and {formatted[1]}"
    return ", ".join(formatted[:-1]) + f", and {formatted[-1]}"


def load_bib_entries(bib_path: Path) -> dict[str, dict[str, str]]:
    raw = bib_path.read_text(encoding="utf-8")
    entries: dict[str, dict[str, str]] = {}
    blocks = re.split(r"(?=@\w+\s*\{)", raw)
    for blk in blocks:
        blk = blk.strip()
        if not blk.startswith("@"):
            continue
        m = re.match(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", blk)
        if not m:
            continue
        entry_type = m.group(1).lower()
        key = m.group(2).strip()
        if key in EXCLUDED_BIB_KEYS:
            continue
        fields: dict[str, str] = {"_type": entry_type, "_key": key}
        pos = m.end()
        blen = len(blk)
        while pos < blen:
            fm = re.search(r"(\w+)\s*=\s*\{", blk[pos:])
            if not fm:
                break
            fname = fm.group(1).lower()
            val_start = pos + fm.end()
            depth = 1
            j = val_start
            while j < blen and depth > 0:
                if blk[j] == "{":
                    depth += 1
                elif blk[j] == "}":
                    depth -= 1
                j += 1
            fields[fname] = _clean_tex(blk[val_start:j - 1])
            pos = j
        entries[key] = fields
    return entries


class CitationManager:
    """Assigns sequential citation numbers in order of first appearance."""

    def __init__(self, bib_entries: dict[str, dict[str, str]]):
        self.bib = bib_entries
        self.order: list[str] = []
        self.key_to_num: dict[str, int] = {}

    def cite(self, *keys: str) -> str:
        nums = []
        for k in keys:
            if k not in self.bib:
                raise KeyError(f"Citation key '{k}' missing or excluded from reference.bib")
            if k not in self.key_to_num:
                self.order.append(k)
                self.key_to_num[k] = len(self.order)
            nums.append(self.key_to_num[k])
        nums_sorted = sorted(set(nums))
        return "[" + ", ".join(str(n) for n in nums_sorted) + "]"

    def ensure_all_included(self):
        for k in self.bib:
            if k not in self.key_to_num:
                self.order.append(k)
                self.key_to_num[k] = len(self.order)


# ---------------------------------------------------------------------------
# Low-level XML & formatting helpers
# ---------------------------------------------------------------------------

def set_run_font(run, font_name: str = FONT_NAME, bold=None, italic=None, size_pt=None,
                 sub=False, sup=False, color_hex: str | None = None):
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), font_name)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if size_pt is not None:
        run.font.size = Pt(size_pt)
    if sub:
        run.font.subscript = True
    if sup:
        run.font.superscript = True
    if color_hex:
        run.font.color.rgb = RGBColor.from_string(color_hex)


def clear_paragraph_runs(p):
    el = p._element
    for child in list(el):
        if child.tag.endswith("}r") or child.tag.endswith("}hyperlink"):
            el.remove(child)


def replace_run_text(run, new_text: str):
    for child in list(run._r):
        if child.tag.endswith("}t"):
            child.text = new_text
            child.set(qn("xml:space"), "preserve")
            return
    t = OxmlElement("w:t")
    t.text = new_text
    t.set(qn("xml:space"), "preserve")
    run._r.append(t)


def add_rich_runs(p, text: str, base_size: float | None = None, base_bold: bool = False,
                  base_italic: bool = False, base_sub: bool = False, base_sup: bool = False):
    """
    Parse inline markup sequentially, supporting nested bold/italic inside sub/sup:
      **bold**, *italic*, `code`, _{sub}, ^{sup}, \\* (literal asterisk)
    """
    i = 0
    n = len(text)
    bold = base_bold
    italic = base_italic
    buf: list[str] = []

    def flush():
        if buf:
            r = p.add_run("".join(buf))
            set_run_font(r, bold=bold, italic=italic, size_pt=base_size,
                         sub=base_sub, sup=base_sup)
            buf.clear()

    while i < n:
        if text.startswith("\\*", i):
            buf.append("*")
            i += 2
        elif text.startswith("**", i):
            flush()
            bold = not bold
            i += 2
        elif text[i] == "*" and (text.find("*", i + 1) != -1 or italic != base_italic):
            flush()
            italic = not italic
            i += 1
        elif text[i] == "`":
            end = text.find("`", i + 1)
            if end != -1:
                flush()
                r = p.add_run(text[i + 1:end])
                set_run_font(r, font_name="Consolas", bold=bold,
                             size_pt=(base_size - 1.0 if base_size else 10.5),
                             sub=base_sub, sup=base_sup)
                i = end + 1
                continue
            buf.append(text[i])
            i += 1
        elif text.startswith("_{", i) or text.startswith("^{", i):
            is_sub = text[i] == "_"
            depth = 1
            j = i + 2
            while j < n and depth > 0:
                if text[j] == "{":
                    depth += 1
                elif text[j] == "}":
                    depth -= 1
                j += 1
            if depth == 0:
                flush()
                inner = text[i + 2:j - 1]
                add_rich_runs(p, inner, base_size=base_size, base_bold=bold,
                              base_italic=italic, base_sub=is_sub, base_sup=(not is_sub))
                i = j
                continue
            buf.append(text[i])
            i += 1
        else:
            buf.append(text[i])
            i += 1
    flush()


STYLE_ID_TO_NAME = {
    "Normal": "Normal",
    "Heading1": "Heading 1",
    "Heading2": "Heading 2",
    "Heading3": "Heading 3",
    "FrontBody": "Front Matter Body",
    "FrontTitle": "Front Matter Title",
    "TOCEntry": "Contents Entry",
    "Caption": "Caption",
    "Figure": "Figure",
    "TableText": "Table Text",
    "ListItem": "List Item",
    "RefEntry": "Reference Entry",
    "BlockText": "Block Text",
    "Spacer": "Spacer",
    "FooterNum": "Page Number Footer",
}


def make_p_element(doc: Document, style_id: str | None = None) -> tuple[object, object]:
    """Create a new paragraph element inside doc and detach it for controlled insertion."""
    p = doc.add_paragraph()
    if style_id:
        style_name = STYLE_ID_TO_NAME.get(style_id)
        if style_name and style_name in doc.styles:
            p.style = doc.styles[style_name]
        else:
            pPr = p._element.get_or_add_pPr()
            pStyle = OxmlElement("w:pStyle")
            pStyle.set(qn("w:val"), style_id)
            pPr.insert(0, pStyle)
    doc.element.body.remove(p._element)
    return p, p._element


def set_p_spacing(p, before_dxa=None, after_dxa=None, line_dxa=None, line_rule="exact"):
    pPr = p._element.get_or_add_pPr()
    sp = pPr.find(qn("w:spacing"))
    if sp is None:
        sp = OxmlElement("w:spacing")
        pPr.append(sp)
    if before_dxa is not None:
        sp.set(qn("w:before"), str(before_dxa))
    if after_dxa is not None:
        sp.set(qn("w:after"), str(after_dxa))
    if line_dxa is not None:
        sp.set(qn("w:line"), str(line_dxa))
        sp.set(qn("w:lineRule"), line_rule)


def set_p_indent(p, first_line=None, left=None, hanging=None):
    pPr = p._element.get_or_add_pPr()
    ind = pPr.find(qn("w:ind"))
    if ind is None:
        ind = OxmlElement("w:ind")
        pPr.append(ind)
    if first_line is not None:
        ind.set(qn("w:firstLine"), str(first_line))
    if left is not None:
        ind.set(qn("w:left"), str(left))
    if hanging is not None:
        ind.set(qn("w:hanging"), str(hanging))


def set_keep_next(p):
    pPr = p._element.get_or_add_pPr()
    if pPr.find(qn("w:keepNext")) is None:
        pPr.append(OxmlElement("w:keepNext"))


def add_tab_stops(p, stops: list[tuple[str, int, str | None]]):
    """stops: [(val='left'|'right'|'center', pos_dxa, leader='dot'|None)]"""
    pPr = p._element.get_or_add_pPr()
    tabs = pPr.find(qn("w:tabs"))
    if tabs is None:
        tabs = OxmlElement("w:tabs")
        pPr.append(tabs)
    for val, pos, leader in stops:
        t = OxmlElement("w:tab")
        t.set(qn("w:val"), val)
        t.set(qn("w:pos"), str(pos))
        if leader:
            t.set(qn("w:leader"), leader)
        tabs.append(t)


def add_tab_run(p, size_pt=None, bold=False):
    r = OxmlElement("w:r")
    if size_pt or bold:
        rPr = OxmlElement("w:rPr")
        rFonts = OxmlElement("w:rFonts")
        for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            rFonts.set(qn(attr), FONT_NAME)
        rPr.append(rFonts)
        if bold:
            rPr.append(OxmlElement("w:b"))
        if size_pt:
            sz = OxmlElement("w:sz")
            sz.set(qn("w:val"), str(int(size_pt * 2)))
            rPr.append(sz)
        r.append(rPr)
    r.append(OxmlElement("w:tab"))
    p._element.append(r)


# ---------------------------------------------------------------------------
# Pagination Estimator (for accurate Contents / List of Tables / List of Figures)
# ---------------------------------------------------------------------------

PRINTABLE_HEIGHT_PT = (16838 - 1440 - 2320) / 20.0  # 653.9 pt per page
CHAR_PER_LINE_12PT = 78.0


class PageTracker:
    """Tracks estimated page numbers across front matter and main chapters."""

    def __init__(self):
        self.chapter_entries: list[tuple[str, str, int, int]] = []  # (level, label, title, page)
        self.table_entries: list[tuple[str, str, int]] = []         # (num, title, page)
        self.figure_entries: list[tuple[str, str, int]] = []        # (num, title, page)
        self.current_page = 10  # Template counts Cover=1 .. LOF=9, Chapter 1 starts on p.10
        self.y_pt = 0.0

    def start_chapter(self, chap_num: int, chap_title: str):
        if chap_num > 1 and self.y_pt > 0:
            self.current_page += 1
        self.y_pt = 46.0 + 38.0 + 19.0  # Spacer + Heading 1 + after spacing
        self.chapter_entries.append(("H1", f"Chapter {chap_num}.", chap_title, self.current_page))
        return self.current_page

    def start_references(self):
        # References follows Chapter 8 continuously (no section break in template)
        self._advance(18.0 + 20.0 + 19.0)
        self.chapter_entries.append(("H1", "REFERENCES", "", self.current_page))
        return self.current_page

    def _advance(self, height_pt: float):
        if self.y_pt + height_pt > PRINTABLE_HEIGHT_PT:
            self.current_page += 1
            self.y_pt = height_pt
        else:
            self.y_pt += height_pt

    def add_heading2(self, num: str, title: str):
        lines = max(1, math.ceil(len(f"{num}  {title}") / 62.0))
        self._advance(20.0 + lines * 18.0 + 12.6)
        self.chapter_entries.append(("H2", num, title, self.current_page))

    def add_heading3(self, num: str, title: str):
        lines = max(1, math.ceil(len(f"{num}  {title}") / 68.0))
        self._advance(17.75 + lines * 14.5 + 8.35)
        self.chapter_entries.append(("H3", num, title, self.current_page))

    def add_paragraph(self, text: str):
        clean_len = len(re.sub(r"[*`_{}^]", "", text))
        lines = max(1, math.ceil(clean_len / CHAR_PER_LINE_12PT))
        self._advance(lines * 14.45 + 3.0)

    def add_list_item(self, text: str):
        clean_len = len(re.sub(r"[*`_{}^]", "", text))
        lines = max(1, math.ceil(clean_len / 72.0))
        self._advance(9.95 + lines * 14.45)

    def add_equation(self):
        self._advance(10.0 + 16.0 + 10.0)

    def add_figure(self, fig_num: str, short_title: str, img_path: Path, width_in: float):
        with Image.open(img_path) as im:
            w, h = im.size
        height_pt = (width_in * 72.0) * (h / w) + 14.0 + 28.0
        self._advance(height_pt)
        self.figure_entries.append((fig_num, short_title, self.current_page))

    def add_table(self, tab_num: str, short_title: str, n_rows: int, font_pt: float = 9.0,
                  has_note: bool = False):
        row_h = font_pt * 1.85 + 6.0
        height_pt = 26.0 + (n_rows + 1) * row_h + (24.0 if has_note else 0.0) + 12.0
        self._advance(height_pt)
        self.table_entries.append((tab_num, short_title, self.current_page))


# ---------------------------------------------------------------------------
# Section Builder helper (inserts clean elements before chapter's sectPr)
# ---------------------------------------------------------------------------

class ChapterWriter:
    def __init__(self, doc: Document, anchor_p_elem, tracker: PageTracker, citer: CitationManager):
        self.doc = doc
        self.anchor = anchor_p_elem
        self.tracker = tracker
        self.citer = citer

    def _insert(self, elem):
        self.anchor.addprevious(elem)

    def add_spacer(self, line_dxa: int = 916):
        p, el = make_p_element(self.doc, "Spacer")
        set_keep_next(p)
        set_p_spacing(p, before_dxa=0, after_dxa=0, line_dxa=line_dxa, line_rule="exact")
        self._insert(el)

    def add_chapter_heading(self, chap_num: int, title: str):
        self.add_spacer(916)
        p, el = make_p_element(self.doc, "Heading1")
        set_p_spacing(p, before_dxa=0, after_dxa=382, line_dxa=398, line_rule="exact")
        r1 = p.add_run(f"Chapter {chap_num}")
        set_run_font(r1)
        br_run = p.add_run()
        set_run_font(br_run)
        br_run._r.append(OxmlElement("w:br"))
        r2 = p.add_run(title.upper())
        set_run_font(r2)
        self._insert(el)
        self.tracker.start_chapter(chap_num, title.upper())

    def add_references_heading(self):
        p, el = make_p_element(self.doc, "Heading1")
        set_p_spacing(p, before_dxa=400, after_dxa=379, line_dxa=398, line_rule="exact")
        r = p.add_run("REFERENCES")
        set_run_font(r)
        self._insert(el)
        self.tracker.start_references()

    def add_h2(self, num: str, title: str):
        p, el = make_p_element(self.doc, "Heading2")
        r1 = p.add_run(num)
        set_run_font(r1)
        add_tab_run(p)
        r2 = p.add_run(title.upper())
        set_run_font(r2)
        self._insert(el)
        self.tracker.add_heading2(num, title)

    def add_h3(self, num: str, title: str):
        p, el = make_p_element(self.doc, "Heading3")
        r1 = p.add_run(num)
        set_run_font(r1)
        add_tab_run(p)
        r2 = p.add_run(title)
        set_run_font(r2)
        self._insert(el)
        self.tracker.add_heading3(num, title)

    def add_p(self, text: str, no_first_indent: bool = False):
        p, el = make_p_element(self.doc, "Normal")
        if no_first_indent:
            set_p_indent(p, first_line=0)
        set_p_spacing(p, before_dxa=0, after_dxa=80, line_dxa=289, line_rule="exact")
        add_rich_runs(p, text, base_size=12.0)
        self._insert(el)
        self.tracker.add_paragraph(text)

    def add_bullet(self, text: str):
        p, el = make_p_element(self.doc, "ListItem")
        pPr = p._element.get_or_add_pPr()
        numPr = OxmlElement("w:numPr")
        ilvl = OxmlElement("w:ilvl")
        ilvl.set(qn("w:val"), "0")
        numId = OxmlElement("w:numId")
        numId.set(qn("w:val"), "2")
        numPr.append(ilvl)
        numPr.append(numId)
        pPr.append(numPr)
        set_p_spacing(p, before_dxa=120, after_dxa=60, line_dxa=289, line_rule="exact")
        add_rich_runs(p, text, base_size=12.0)
        self._insert(el)
        self.tracker.add_list_item(text)

    def add_equation(self, eq_markup: str, eq_num: str, size_pt: float = 11.5):
        p, el = make_p_element(self.doc, "Normal")
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        set_p_indent(p, first_line=0)
        set_p_spacing(p, before_dxa=120, after_dxa=120, line_dxa=300, line_rule="exact")
        add_tab_stops(p, [("center", TEXT_WIDTH_DXA // 2, None),
                          ("right", TEXT_WIDTH_DXA, None)])
        add_tab_run(p, size_pt=size_pt)
        add_rich_runs(p, eq_markup, base_size=size_pt)
        add_tab_run(p, size_pt=size_pt)
        r_num = p.add_run(f"({eq_num})")
        set_run_font(r_num, size_pt=size_pt)
        self._insert(el)
        self.tracker.add_equation()

    def add_figure(self, fig_num: str, img_filename: str, caption: str, short_title: str,
                   width_in: float = 5.3):
        img_path = FIG_DIR / img_filename
        if not img_path.exists():
            raise FileNotFoundError(f"Verified figure missing: {img_path}")
        p_img, el_img = make_p_element(self.doc, "Figure")
        set_keep_next(p_img)
        set_p_spacing(p_img, before_dxa=200, after_dxa=0, line_dxa=240, line_rule="auto")
        r_img = p_img.add_run()
        r_img.add_picture(str(img_path), width=Inches(width_in))
        self._insert(el_img)

        p_cap, el_cap = make_p_element(self.doc, "Caption")
        set_p_spacing(p_cap, before_dxa=120, after_dxa=200, line_dxa=270, line_rule="exact")
        add_rich_runs(p_cap, f"**Figure {fig_num}:** {caption}", base_size=10.5)
        self._insert(el_cap)
        self.tracker.add_figure(fig_num, short_title, img_path, width_in)

    def add_table(self, tab_num: str, caption: str, short_title: str,
                  headers: list[str], rows: list[list[str]], col_widths_dxa: list[int],
                  font_pt: float = 9.0, left_align_cols: set[int] | None = None,
                  bold_rows: set[int] | None = None, subheader_rows: set[int] | None = None,
                  note: str | None = None):
        left_align_cols = left_align_cols or {0}
        bold_rows = bold_rows or set()
        subheader_rows = subheader_rows or set()

        # Table caption above table (with keepNext)
        p_cap, el_cap = make_p_element(self.doc, "Caption")
        set_keep_next(p_cap)
        set_p_spacing(p_cap, before_dxa=180, after_dxa=100, line_dxa=260, line_rule="exact")
        add_rich_runs(p_cap, f"**Table {tab_num}:** {caption}", base_size=10.5)
        self._insert(el_cap)

        tbl = self.doc.add_table(rows=1 + len(rows), cols=len(headers))
        tbl_el = tbl._tbl
        self.doc.element.body.remove(tbl_el)

        total_w = sum(col_widths_dxa)
        tblPr = parse_xml(
            f'<w:tblPr {nsdecls("w")}>'
            f'  <w:tblW w:type="dxa" w:w="{total_w}"/>'
            f'  <w:jc w:val="center"/>'
            f'  <w:tblBorders>'
            f'    <w:top w:val="double" w:color="000000" w:sz="4"/>'
            f'    <w:left w:val="double" w:color="000000" w:sz="4"/>'
            f'    <w:bottom w:val="double" w:color="000000" w:sz="4"/>'
            f'    <w:right w:val="double" w:color="000000" w:sz="4"/>'
            f'    <w:insideH w:val="single" w:color="888888" w:sz="4"/>'
            f'    <w:insideV w:val="single" w:color="BBBBBB" w:sz="4"/>'
            f'  </w:tblBorders>'
            f'  <w:tblLayout w:type="fixed"/>'
            f'</w:tblPr>'
        )
        old_tblPr = tbl_el.tblPr
        if old_tblPr is not None:
            tbl_el.replace(old_tblPr, tblPr)

        # Fix tblGrid column widths
        tblGrid = tbl_el.find(qn("w:tblGrid"))
        if tblGrid is not None:
            for gc, w_val in zip(tblGrid.findall(qn("w:gridCol")), col_widths_dxa):
                gc.set(qn("w:w"), str(w_val))

        def format_cell(cell, text: str, col_idx: int, col_w: int, is_hdr: bool = False,
                        is_bold_row: bool = False, align_left: bool = False,
                        colspan: int | None = None, shade_hex: str | None = None):
            tcPr = cell._tc.get_or_add_tcPr()
            for child in list(tcPr):
                if child.tag in (qn("w:tcW"), qn("w:tcMar"), qn("w:vAlign"),
                                 qn("w:shd"), qn("w:tcBorders")):
                    tcPr.remove(child)
            tcW = OxmlElement("w:tcW")
            tcW.set(qn("w:type"), "dxa")
            tcW.set(qn("w:w"), str(col_w))
            tcPr.append(tcW)
            if colspan and colspan > 1:
                gs = OxmlElement("w:gridSpan")
                gs.set(qn("w:val"), str(colspan))
                tcPr.append(gs)
            if is_hdr:
                tcPr.append(parse_xml(
                    f'<w:tcBorders {nsdecls("w")}>'
                    f'  <w:bottom w:val="double" w:color="000000" w:sz="4"/>'
                    f'</w:tcBorders>'
                ))
            if shade_hex:
                tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{shade_hex}"/>'))
            tcPr.append(parse_xml(
                f'<w:tcMar {nsdecls("w")}>'
                f'  <w:top w:w="50" w:type="dxa"/>'
                f'  <w:left w:w="70" w:type="dxa"/>'
                f'  <w:bottom w:w="50" w:type="dxa"/>'
                f'  <w:right w:w="70" w:type="dxa"/>'
                f'</w:tcMar>'
            ))
            tcPr.append(parse_xml(f'<w:vAlign {nsdecls("w")} w:val="center"/>'))

            p = cell.paragraphs[0]
            p.style = self.doc.styles["Table Text"]
            clear_paragraph_runs(p)
            set_p_indent(p, first_line=0)
            set_p_spacing(p, before_dxa=0, after_dxa=0, line_dxa=220, line_rule="auto")
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if align_left else WD_ALIGN_PARAGRAPH.CENTER
            add_rich_runs(p, text, base_size=font_pt, base_bold=(is_hdr or is_bold_row))

        # Format Header Row
        hdr_row = tbl.rows[0]
        hdr_trPr = hdr_row._tr.get_or_add_trPr()
        hdr_trPr.append(OxmlElement("w:tblHeader"))
        hdr_trPr.append(OxmlElement("w:cantSplit"))
        for ci, h_txt in enumerate(headers):
            format_cell(hdr_row.cells[ci], h_txt, ci, col_widths_dxa[ci],
                        is_hdr=True, align_left=(ci in left_align_cols), shade_hex="EBF0F7")

        # Format Data Rows
        for ri, row_vals in enumerate(rows):
            row = tbl.rows[1 + ri]
            trPr = row._tr.get_or_add_trPr()
            trPr.append(OxmlElement("w:cantSplit"))
            if ri in subheader_rows:
                # Merge full row for family subheader
                merged_cell = row.cells[0]
                for ci in range(1, len(headers)):
                    row._tr.remove(row.cells[-1]._tc)
                format_cell(merged_cell, row_vals[0], 0, total_w,
                            is_hdr=False, is_bold_row=False, align_left=True,
                            colspan=len(headers), shade_hex="F4F6F9")
                for run in merged_cell.paragraphs[0].runs:
                    run.italic = True
                continue

            for ci, val in enumerate(row_vals):
                format_cell(
                    row.cells[ci], str(val), ci, col_widths_dxa[ci],
                    is_hdr=False,
                    is_bold_row=(ri in bold_rows),
                    align_left=(ci in left_align_cols),
                )

        self._insert(tbl_el)

        if note:
            p_n, el_n = make_p_element(self.doc, "Normal")
            set_p_indent(p_n, first_line=0)
            set_p_spacing(p_n, before_dxa=60, after_dxa=140, line_dxa=230, line_rule="exact")
            add_rich_runs(p_n, note, base_size=9.5, base_italic=True)
            self._insert(el_n)
        else:
            p_sp, el_sp = make_p_element(self.doc, "Spacer")
            set_p_spacing(p_sp, before_dxa=0, after_dxa=120, line_dxa=120, line_rule="exact")
            self._insert(el_sp)

        self.tracker.add_table(tab_num, short_title, len(rows), font_pt=font_pt, has_note=bool(note))

    def add_bib_entry(self, num: int, entry: dict[str, str]):
        p, el = make_p_element(self.doc, "RefEntry")
        set_p_spacing(p, before_dxa=140, after_dxa=40, line_dxa=265, line_rule="exact")
        add_tab_run(p, size_pt=11.0)
        r_num = p.add_run(f"[{num}]")
        set_run_font(r_num, size_pt=11.0)
        add_tab_run(p, size_pt=11.0)

        authors = _format_authors(entry.get("author", ""))
        title = entry.get("title", "")
        venue = entry.get("journal") or entry.get("booktitle") or ""
        year = entry.get("year", "")
        vol = entry.get("volume", "")
        no = entry.get("number", "")
        pages = entry.get("pages", "")
        doi = entry.get("doi", "")
        publisher = entry.get("publisher", "")

        r_auth = p.add_run(authors)
        set_run_font(r_auth, bold=True, size_pt=11.0)

        r_title = p.add_run(f', "{title}," ')
        set_run_font(r_title, size_pt=11.0)

        if venue:
            r_ven = p.add_run(venue)
            set_run_font(r_ven, italic=True, size_pt=11.0)

        details = []
        if entry.get("series"):
            details.append(entry["series"])
        if vol:
            details.append(f"vol. {vol}")
        if no:
            details.append(f"no. {no}")
        if pages:
            p_prefix = "pp." if ("–" in pages or "-" in pages) else "p."
            details.append(f"{p_prefix} {pages}")
        if publisher and entry.get("_type") == "inproceedings":
            details.append(publisher)
        if year:
            details.append(year)
        if doi:
            details.append(f"doi: {doi}")

        suffix = (", " + ", ".join(details) + ".") if details else "."
        r_suf = p.add_run(suffix)
        set_run_font(r_suf, size_pt=11.0)

        self._insert(el)


# ---------------------------------------------------------------------------
# Front Matter Replacements
# ---------------------------------------------------------------------------

def update_front_matter(doc: Document, citer: CitationManager):
    """Update Cover Page, Declaration, Certificate, Acknowledgment, Abstract cleanly."""
    # --- Title Page (P[001], P[010]..P[012], P[014]) ---
    #Slightly reduce top spacer before 'Project Report Submitted...' so 2-line title fits Page 1 cleanly
    set_p_spacing(doc.paragraphs[0], line_dxa=320, line_rule="exact")
    set_p_spacing(doc.paragraphs[2], before_dxa=240, line_dxa=340, line_rule="exact")
    set_p_spacing(doc.paragraphs[15], before_dxa=240)
    set_p_spacing(doc.paragraphs[16], before_dxa=320, line_dxa=340, line_rule="exact")

    replace_run_text(doc.paragraphs[1].runs[0], PROJECT_TITLE)
    set_run_font(doc.paragraphs[1].runs[0], bold=True, size_pt=14.0)

    for idx, (name, reg) in enumerate(TEAM_MEMBERS):
        p = doc.paragraphs[10 + idx]
        replace_run_text(p.runs[0], f"{name} ({reg})")
        set_run_font(p.runs[0], bold=True, size_pt=13.0)

    p_guide = doc.paragraphs[14]
    replace_run_text(p_guide.runs[0], GUIDE_NAME)
    set_run_font(p_guide.runs[0], bold=True, size_pt=13.0)

    # --- Declaration Body (P[024]) & Floating Table 0 ---
    p_decl = doc.paragraphs[24]
    clear_paragraph_runs(p_decl)
    add_rich_runs(
        p_decl,
        f"We, the undersigned, hereby declare that the project report **{PROJECT_TITLE}** "
        f"submitted for partial fulfillment of the requirements for the award of degree of "
        f"Bachelor of Technology in Computer Science & Engineering, SRM University-AP, is a "
        f"bonafide work carried out by us under the supervision of {GUIDE_NAME}. This submission "
        f"represents our own work and ideas, and where ideas or results from external sources have "
        f"been incorporated, they have been accurately cited and referenced. We declare that we "
        f"have adhered to academic honesty and integrity and have not misrepresented or fabricated "
        f"any data, metric, or source in this submission. This report has not previously formed "
        f"the basis for the award of any degree at any other University or Institute.",
        base_size=12.0,
    )

    tbl_decl = doc.tables[0]
    replace_run_text(tbl_decl.rows[0].cells[3].paragraphs[0].runs[0], ": November 26, 2026")
    for r_i, (name, _) in enumerate(TEAM_MEMBERS):
        replace_run_text(tbl_decl.rows[1 + r_i].cells[1].paragraphs[0].runs[0], f": {name}")

    # --- Certificate Header (P[028]): keep single dept line and compact pin code ---
    p_dept = doc.paragraphs[28]
    clear_paragraph_runs(p_dept)
    for idx_line, line_txt in enumerate([
        "DEPARTMENT OF COMPUTER SCIENCE & ENGINEERING",
        "SRM University-AP",
        "Neerukonda, Mangalgiri, Guntur",
        "Amaravati, Andhra Pradesh - 522240",
    ]):
        if idx_line > 0:
            br_r = p_dept.add_run()
            br_r._r.append(OxmlElement("w:br"))
        r_line = p_dept.add_run(line_txt)
        set_run_font(r_line, bold=True, size_pt=14.0)

    # --- Certificate Body (P[031]) & Floating Table 1 ---
    p_cert = doc.paragraphs[31]
    clear_paragraph_runs(p_cert)
    team_str = ", ".join(f"{n} ({r})" for n, r in TEAM_MEMBERS)
    add_rich_runs(
        p_cert,
        f"This is to certify that the report entitled **{PROJECT_TITLE}** submitted by "
        f"**{team_str}** to SRM University-AP in partial fulfillment of the requirements "
        f"for the award of the Degree of Bachelor of Technology in the Department of Computer "
        f"Science & Engineering is a bonafide record of the project work carried out under our "
        f"guidance and supervision. This report in any form has not been submitted to any other "
        f"University or Institute for any purpose.",
        base_size=12.0,
    )

    tbl_cert = doc.tables[1]
    # Replace Row 0 (single spanned cell -> 2 spanned cells: Project Guide | Head of the Department)
    r0_tr = tbl_cert.rows[0]._tr
    for old_tc in list(r0_tr.findall(qn("w:tc"))):
        r0_tr.remove(old_tc)
    for label, w_dxa in [("Project Guide", 4200), ("Head of the Department", 3600)]:
        tc = parse_xml(
            f'<w:tc {nsdecls("w")}>'
            f'  <w:tcPr><w:tcW w:type="dxa" w:w="{w_dxa}"/><w:gridSpan w:val="2"/>'
            f'  <w:tcMar><w:top w:type="dxa" w:w="0"/><w:left w:type="dxa" w:w="0"/>'
            f'  <w:bottom w:type="dxa" w:w="0"/><w:right w:type="dxa" w:w="0"/></w:tcMar>'
            f'  <w:vAlign w:val="bottom"/></w:tcPr>'
            f'  <w:p><w:pPr><w:pStyle w:val="BlockText"/>'
            f'  <w:spacing w:after="0" w:before="0" w:line="433" w:lineRule="exact"/><w:jc w:val="left"/></w:pPr>'
            f'  <w:r><w:rPr><w:rFonts w:ascii="{FONT_NAME}" w:hAnsi="{FONT_NAME}" w:cs="{FONT_NAME}" w:eastAsia="{FONT_NAME}"/><w:b/></w:rPr>'
            f'  <w:t xml:space="preserve">{label}</w:t></w:r></w:p>'
            f'</w:tc>'
        )
        r0_tr.append(tc)

    # Row 1 guide & HOD names
    replace_run_text(tbl_cert.rows[1].cells[1].paragraphs[0].runs[0], f": {GUIDE_NAME}")
    replace_run_text(tbl_cert.rows[1].cells[3].paragraphs[0].runs[0], f": {HOD_NAME}")

    # Row 2 split into left and right signatures matching col pairs
    r2_tr = tbl_cert.rows[2]._tr
    for old_tc in list(r2_tr.findall(qn("w:tc"))):
        r2_tr.remove(old_tc)
    for w_dxa in (4200, 3600):
        tc = parse_xml(
            f'<w:tc {nsdecls("w")}>'
            f'  <w:tcPr><w:tcW w:type="dxa" w:w="{w_dxa}"/><w:gridSpan w:val="2"/>'
            f'  <w:tcMar><w:top w:type="dxa" w:w="0"/><w:left w:type="dxa" w:w="0"/>'
            f'  <w:bottom w:type="dxa" w:w="0"/><w:right w:type="dxa" w:w="0"/></w:tcMar>'
            f'  <w:vAlign w:val="bottom"/></w:tcPr>'
            f'  <w:p><w:pPr><w:pStyle w:val="BlockText"/>'
            f'  <w:spacing w:after="0" w:before="0" w:line="432" w:lineRule="exact"/><w:jc w:val="left"/></w:pPr>'
            f'  <w:r><w:rPr><w:rFonts w:ascii="{FONT_NAME}" w:hAnsi="{FONT_NAME}" w:cs="{FONT_NAME}" w:eastAsia="{FONT_NAME}"/></w:rPr>'
            f'  <w:t xml:space="preserve">Signature: .......................</w:t></w:r></w:p>'
            f'</w:tc>'
        )
        r2_tr.append(tc)

    # --- Acknowledgment (P[036]..P[039] & Floating Table 2) ---
    # Compact top Spacer above ACKNOWLEDGMENT and remove instruction line P[036]
    set_p_spacing(doc.paragraphs[34], before_dxa=0, after_dxa=0, line_dxa=680, line_rule="exact")
    doc.element.body.remove(doc.paragraphs[36]._element)

    # Note: indices shifted by -1 after removing P[036], so look up by style/content safely
    ack_paras = []
    ack_post_spacers = []
    in_ack = False
    for p in doc.paragraphs:
        if p.style.style_id == "Heading1" and "ACKNOWLEDGMENT" in p.text:
            in_ack = True
            continue
        if in_ack:
            if p.style.style_id == "Spacer":
                ack_post_spacers.append(p)
                if p._element.find(".//" + qn("w:pageBreakBefore")) is not None:
                    break
                continue
            if p.style.style_id == "FrontBody":
                ack_paras.append(p)

    ack_texts = [
        f'We thank all those who helped us carry out our project, "{PROJECT_TITLE}," '
        f"and prepare this report.",
        f"We express our sincere thanks to {GUIDE_NAME} in the Department of "
        f"Computer Science & Engineering, SRM University-AP, for supervising the project and "
        f"reviewing our experimental design. We also thank {HOD_NAME}, Head of the Department "
        f"of Computer Science & Engineering, for arranging access to computing resources.",
        f"All cardiac cine MRI evaluations used the public ACDC 2017 dataset released by the "
        f"University of Burgundy {citer.cite('bernard2018deep')}. Model training and testing ran "
        f"on Kaggle GPU machines alongside SRM University-AP computing systems.",
    ]
    for p, txt in zip(ack_paras, ack_texts):
        clear_paragraph_runs(p)
        set_p_spacing(p, before_dxa=0, after_dxa=80, line_dxa=340, line_rule="exact")
        add_rich_runs(p, txt, base_size=12.0)

    # Prevent trailing Spacer after Table 2 from creating a blank page 5 before Abstract
    if len(ack_post_spacers) >= 2:
        anchor_sp = ack_post_spacers[0]
        anchor_pPr = anchor_sp._element.find(qn("w:pPr"))
        if anchor_pPr is not None:
            kn = anchor_pPr.find(qn("w:keepNext"))
            if kn is not None:
                anchor_pPr.remove(kn)
        set_p_spacing(anchor_sp, before_dxa=0, after_dxa=0, line_dxa=20, line_rule="exact")
        set_p_spacing(ack_post_spacers[1], before_dxa=0, after_dxa=0, line_dxa=680, line_rule="exact")

    tbl_ack = doc.tables[2]
    replace_run_text(tbl_ack.rows[0].cells[0].paragraphs[0].runs[0],
                     "Nishant Kumar, Saket Mishra, Ashok Kumar,")
    replace_run_text(tbl_ack.rows[1].cells[0].paragraphs[0].runs[0],
                     "(Reg. No. AP23110010593, AP23110010660, AP23110010599)")

    # --- Abstract (concise prose, includes MedSAM, excludes Zero-Shot) ---
    abs_p = None
    for idx, p in enumerate(doc.paragraphs):
        if p.style.style_id == "Heading1" and p.text.strip() == "ABSTRACT":
            abs_p = doc.paragraphs[idx + 1]
            break
    if abs_p is not None:
        clear_paragraph_runs(abs_p)
        set_p_spacing(abs_p, before_dxa=0, after_dxa=120, line_dxa=310, line_rule="exact")
        add_rich_runs(
            abs_p,
            "Standard short-axis cardiac cine MRI datasets supply manual contours only at end-diastole "
            "and end-systole, so intermediate cardiac frames remain unlabeled. Here we evaluate CineMo-Net, "
            "a 2.01M-parameter 2D residual U-Net trained with motion-guided self-supervision and filtered "
            "pseudo-labels when annotations are scarce. To keep noisy early motion out of learned image "
            "features, encoder pretraining runs separately from optical flow: a four-stage residual encoder "
            "learns from unlabeled slices using masked patch reconstruction (*r* = 0.50) and adjacent-frame "
            "embedding alignment, while a separate 0.12M-parameter network (`SimpleFlowNet`) predicts dense "
            "displacement via differentiable bilinear warping. During segmentation fine-tuning, "
            "`SimpleFlowNet` stays frozen. It aligns softmax probability maps across consecutive frames and "
            "discards offline teacher pseudo-label pixels whose product of maximum confidence and warped "
            "temporal agreement is below 0.90. On the 100-subject ACDC 2017 cohort (split by patient into "
            "70 training, 10 validation, and 20 test scans; 398 test slices), CineMo-Net raises mean Dice "
            "over a matching supervised U-Net from 0.5807 to 0.6786 at 10% labels (7 patients, +16.9% "
            "relative, Holm-adjusted *p* = 7.63 × 10^{-6}), from 0.6608 to 0.7316 at 25% labels "
            "(17 patients, +10.7%, *p* = 5.72 × 10^{-6}), and from 0.7293 to 0.7547 at 50% labels "
            "(35 patients, +3.5%, *p* = 0.0010). Using 100% training labels, CineMo-Net scores 0.8295 mean "
            "Dice (0.8898 LV, 0.8215 MYO, and 0.7773 RV), compared with 0.8064 for supervised U-Net, "
            "0.8189 for TransUNet (98.40M parameters), 0.8038 for SegFormer (3.71M), 0.7994 for Swin-Unet "
            "(48.32M), and 0.4897 for MedSAM (93.74M parameters). With 25% and 50% labeled "
            "patients, it reaches 90.7% and 93.6% of the 100%-supervised U-Net Dice and uses no optical "
            "flow computation at test time.",
            base_size=11.5,
        )
        # Add Keywords line below Abstract
        p_kw, el_kw = make_p_element(doc, "FrontBody")
        set_p_spacing(p_kw, before_dxa=80, after_dxa=0, line_dxa=310, line_rule="exact")
        add_rich_runs(
            p_kw,
            "**Keywords:** Cardiac Cine MRI, Self-Supervised Learning, Optical Flow, Label Efficiency, "
            "Spatial Transformer Networks, Pseudo-Labeling.",
            base_size=11.5,
        )
        abs_p._element.addnext(el_kw)


def rebuild_toc_lot_lof(doc: Document, tracker: PageTracker):
    """Rebuild CONTENTS, LIST OF TABLES, and LIST OF FIGURES dynamically."""
    body = doc.element.body

    def replace_entries_between(start_heading_text: str, end_check_fn, entries: list[tuple[str, str, str, int, bool, int]]):
        """
        entries: [(kind, num, title, page, bold_flag, indent_level)]
        kind in ('FRONT', 'H1', 'H2', 'H3', 'TLF')
        """
        start_p = None
        end_p = None
        to_remove = []
        for p in doc.paragraphs:
            if start_p is None:
                if p.text.strip() == start_heading_text:
                    start_p = p
                continue
            if end_check_fn(p):
                end_p = p
                break
            to_remove.append(p._element)
        if start_p is None or end_p is None:
            raise RuntimeError(f"Could not locate bounds for {start_heading_text}")
        for el in to_remove:
            body.remove(el)

        for kind, num, title, page, is_bold, _ in entries:
            p, el = make_p_element(doc, "TOCEntry")
            set_p_spacing(p, before_dxa=20, after_dxa=20, line_dxa=250, line_rule="exact")
            if kind in ("FRONT", "H1"):
                add_tab_stops(p, [("right", TEXT_WIDTH_DXA, "dot" if kind == "H1" else None)])
                label = num if not title else f"{num}  {title}"
                r1 = p.add_run(label)
                set_run_font(r1, bold=True, size_pt=11.0)
                add_tab_run(p, size_pt=11.0, bold=True)
                r2 = p.add_run(str(page))
                set_run_font(r2, bold=True, size_pt=11.0)
            elif kind in ("H2", "TLF"):
                # Use 1296 dxa (0.90 in) for LOT/LOF so 'Figure 4.1' / 'Table 7.7' never collide with titles
                pos_l = 1200 if kind == "H2" else 1296
                hang_l = 480 if kind == "H2" else 1296
                add_tab_stops(p, [("left", pos_l, None), ("right", TEXT_WIDTH_DXA, "dot")])
                set_p_indent(p, left=pos_l, hanging=hang_l)
                r1 = p.add_run(num)
                set_run_font(r1, size_pt=10.5)
                add_tab_run(p, size_pt=10.5)
                r2 = p.add_run(title)
                set_run_font(r2, size_pt=10.5)
                add_tab_run(p, size_pt=10.5)
                r3 = p.add_run(str(page))
                set_run_font(r3, size_pt=10.5)
            elif kind == "H3":
                pos_l = 1850
                add_tab_stops(p, [("left", pos_l, None), ("right", TEXT_WIDTH_DXA, "dot")])
                set_p_indent(p, left=pos_l, hanging=540)
                r1 = p.add_run(num)
                set_run_font(r1, size_pt=10.0)
                add_tab_run(p, size_pt=10.0)
                r2 = p.add_run(title)
                set_run_font(r2, size_pt=10.0)
                add_tab_run(p, size_pt=10.0)
                r3 = p.add_run(str(page))
                set_run_font(r3, size_pt=10.0)
            end_p._element.addprevious(el)

    # Front matter pages align with template continuous numbering:
    # Cover=1, Declaration=2, Certificate=3, Acknowledgment=4, Abstract=5, Contents=6-7, LOT=8, LOF=9
    toc_entries: list[tuple[str, str, str, str, bool, int]] = [
        ("FRONT", "ACKNOWLEDGMENT", "", "4", True, 0),
        ("FRONT", "ABSTRACT", "", "5", True, 0),
        ("FRONT", "LIST OF TABLES", "", "8", True, 0),
        ("FRONT", "LIST OF FIGURES", "", "9", True, 0),
    ]
    for lvl, num, title, pg in tracker.chapter_entries:
        toc_entries.append((lvl, num, title, str(pg), lvl == "H1", 0))

    replace_entries_between(
        "CONTENTS",
        lambda p: p.style.style_id == "Spacer",
        toc_entries,
    )

    lot_entries = [
        ("TLF", f"Table {num}", title, str(pg), False, 0)
        for num, title, pg in tracker.table_entries
    ]
    replace_entries_between(
        "LIST OF TABLES",
        lambda p: p.style.style_id == "Spacer",
        lot_entries,
    )

    lof_entries = [
        ("TLF", f"Figure {num}", title, str(pg), False, 0)
        for num, title, pg in tracker.figure_entries
    ]
    replace_entries_between(
        "LIST OF FIGURES",
        lambda p: p._element.find(".//" + qn("w:sectPr")) is not None,
        lof_entries,
    )


# ---------------------------------------------------------------------------
# Chapter Populators (strictly paper.tex + reference.bib, MedSAM only)
# ---------------------------------------------------------------------------

def populate_all_chapters(doc: Document, citer: CitationManager) -> PageTracker:
    body = doc.element.body
    tracker = PageTracker()

    # Locate the section-break paragraphs (w:sectPr inside w:p/w:pPr) for Ch 1..7, plus final w:sectPr for Ch 8
    sect_p_elems = []
    for child in list(body):
        if child.tag == qn("w:p") and child.find(".//" + qn("w:sectPr")) is not None:
            sect_p_elems.append(child)

    # Expect 11 section paragraphs (Sec 0 Cover, Sec 1 Decl, Sec 2 Cert, Sec 3 Front, Sec 4..10 Ch1..Ch7)
    # Sec 11 ends with body's trailing <w:sectPr>
    if len(sect_p_elems) != 11:
        raise RuntimeError(f"Expected 11 section-break paragraphs in template, got {len(sect_p_elems)}")

    final_sectPr = body.find(qn("w:sectPr"))
    if final_sectPr is None:
        raise RuntimeError("Missing final body sectPr")

    # Section boundaries for Chapters 1..8:
    # Ch 1 lives between sect_p_elems[3] and sect_p_elems[4]
    # Ch 2 lives between sect_p_elems[4] and sect_p_elems[5]
    # ...
    # Ch 7 lives between sect_p_elems[9] and sect_p_elems[10]
    # Ch 8 + References lives between sect_p_elems[10] and final_sectPr
    boundaries = [
        (sect_p_elems[3], sect_p_elems[4]),
        (sect_p_elems[4], sect_p_elems[5]),
        (sect_p_elems[5], sect_p_elems[6]),
        (sect_p_elems[6], sect_p_elems[7]),
        (sect_p_elems[7], sect_p_elems[8]),
        (sect_p_elems[8], sect_p_elems[9]),
        (sect_p_elems[9], sect_p_elems[10]),
        (sect_p_elems[10], final_sectPr),
    ]

    # Clear sample content inside each chapter boundary
    for prev_anchor, next_anchor in boundaries:
        curr = prev_anchor.getnext()
        while curr is not None and curr is not next_anchor:
            nxt = curr.getnext()
            body.remove(curr)
            curr = nxt

    def writer_for(chap_idx_0: int) -> ChapterWriter:
        return ChapterWriter(doc, boundaries[chap_idx_0][1], tracker, citer)

    # -----------------------------------------------------------------------
    # CHAPTER 1: INTRODUCTION TO THE PROJECT
    # -----------------------------------------------------------------------
    w = writer_for(0)
    w.add_chapter_heading(1, "INTRODUCTION TO THE PROJECT")

    w.add_h2("1.1", "Clinical context and problem statement")
    w.add_p(
        f"Short-axis cardiac cine magnetic resonance imaging (MRI) records ventricular contraction and "
        f"relaxation across the cardiac cycle, allowing clinicians to quantify end-diastolic volume, "
        f"end-systolic volume, stroke volume, ejection fraction, and myocardial mass "
        f"{citer.cite('bernard2018deep', 'chen2020deep')}. Measuring these parameters requires voxel-wise "
        f"delineation of three ventricular compartments: the left ventricular (LV) endocardial cavity, "
        f"the LV myocardium (MYO), and the right ventricular (RV) cavity {citer.cite('petitjean2011review')}."
    )
    w.add_p(
        f"Manual contouring across full 4D cine examinations takes substantial clinical time. A routine "
        f"short-axis acquisition spans 10 to 15 slice levels and 28 to 40 temporal phases, and tracing "
        f"endocardial and epicardial borders across an entire stack requires roughly 30 to 45 minutes of "
        f"expert cardiologist review per subject {citer.cite('chen2020deep')}. Benchmarks such as the "
        f"Automated Cardiac Diagnosis Challenge (ACDC 2017) dataset {citer.cite('bernard2018deep')} "
        f"therefore supply manual ground-truth masks only at end-diastole (ED) and end-systole (ES), "
        f"leaving 26 to 38 intermediate frames per slice unlabeled."
    )
    w.add_p(
        f"Standard supervised pipelines, including U-Net {citer.cite('ronneberger2015u')}, nnU-Net "
        f"{citer.cite('isensee2021nnu')}, TransUNet {citer.cite('chen2021transunet')}, and Swin-Unet "
        f"{citer.cite('cao2022swin')}, segment each 2D slice independently. Processing slices in isolation "
        f"ignores the smooth myocardial displacement visible between neighboring cardiac phases. When labeled "
        f"training sets drop to 7 or 17 patients, supervised models often overfit annotated ED and ES slices "
        f"and produce disconnected extra-cardiac false positives or contour drift near basal valve planes and "
        f"apical slices. Promptable medical foundation models such as MedSAM "
        f"{citer.cite('ma2024medsam', 'kirillov2023segment')} likewise assume per-slice bounding-box prompts "
        f"and static 2D processing rather than autonomous unprompted multi-structure inference."
    )

    w.add_h2("1.2", "Objectives of the project")
    w.add_p(
        f"This project builds and evaluates CineMo-Net in three training stages. First, we pretrain a "
        f"four-stage shared residual encoder on unannotated ACDC cine sequences using masked patch "
        f"reconstruction (*r* = 0.50) paired with unmasked adjacent-frame embedding alignment, keeping this "
        f"stage separate from optical flow estimation so early flow noise does not enter learned image features. "
        f"Second, we train a standalone 0.12M-parameter optical flow network (`SimpleFlowNet`) with a "
        f"differentiable spatial transformer on consecutive frame pairs, then freeze its weights during "
        f"downstream segmentation to enforce warped softmax probability consistency across adjacent phases."
    )
    w.add_p(
        f"Third, we generate offline intermediate-phase pseudo-labels from a label-matched supervised teacher "
        f"and filter out uncertain border pixels where the product of maximum softmax probability and warped "
        f"temporal agreement falls below 0.90. We evaluate CineMo-Net across 10%, 25%, 50%, and 100% training "
        f"label budgets against a matched supervised 2D residual U-Net, three vision transformers (TransUNet, "
        f"SegFormer, and Swin-Unet), and MedSAM (ViT-B) {citer.cite('ma2024medsam')} under strict "
        f"patient-level splits and Holm-Bonferroni corrected Wilcoxon signed-rank tests, without adding "
        f"test-time flow computation or runtime frame tracking."
    )

    w.add_h2("1.3", "Scope and contributions")
    w.add_p(
        "All experiments operate on 2D short-axis slices extracted from the 100-patient ACDC 2017 dataset "
        "acquired on 1.5T and 3.0T Siemens scanners, using fixed patient-level partitions of 70 training, "
        "10 validation, and 20 unseen test subjects (398 test slices). Optical flow estimation runs only "
        "during training and offline pseudo-label filtering. At inference time, single test slices pass solely "
        "through the 2.01M-parameter 2D residual `SegmentationUNet`."
    )
    w.add_p(
        "The work makes three main contributions. It combines masked patch reconstruction with adjacent-frame "
        "projection alignment inside a decoupled encoder pretraining stage separated from `SimpleFlowNet`. It "
        "introduces an offline intermediate-frame pseudo-labeling pipeline that gates teacher predictions with "
        "frozen flow-warped temporal agreement (*p*_{max} · *A*_{temp} ≥ 0.90) prior to joint fine-tuning. "
        "Finally, it benchmarks CineMo-Net against a supervised 2D residual U-Net, TransUNet, SegFormer, "
        "Swin-Unet, and MedSAM on the 20 unseen test subjects alongside 32 paired Wilcoxon tests, "
        "component ablations, and noise and intensity scaling perturbations."
    )

    # -----------------------------------------------------------------------
    # CHAPTER 2: MOTIVATION
    # -----------------------------------------------------------------------
    w = writer_for(1)
    w.add_chapter_heading(2, "MOTIVATION")

    w.add_h2("2.1", "Annotation cost and unlabeled intermediate cine phases")
    w.add_p(
        f"Delineating myocardial boundaries across every slice and cardiac phase in clinical practice imposes "
        f"high annotation cost {citer.cite('chen2020deep')}. In ACDC 2017, expert masks cover only ED and ES "
        f"frames {citer.cite('bernard2018deep')}. Across our 70-patient training split, 1,392 ED and ES slices "
        f"have manual annotations while 15,860 intermediate cine slices have none. Ignoring over 90% of "
        f"acquired frames discards densely sampled views of ventricular wall motion through systole and diastole."
    )

    w.add_h2("2.2", "Overfitting in static supervised and transformer baselines")
    w.add_p(
        f"Static 2D supervised models treat each annotated slice independently. When labels drop to 10% "
        f"(7 patients, 140 slices) or 25% (17 patients, 340 slices), a 2D residual U-Net trained from scratch "
        f"achieves only 0.5807 Mean Dice (50.78 mm HD95) and 0.6608 Mean Dice (35.50 mm HD95). Predictions "
        f"degrade sharpest in the thin RV wall (0.4281 Dice at 10% labels) and introduce isolated false-positive "
        f"islands outside the pericardium. Transformer baselines such as TransUNet (98.40M parameters, 1.18 GB "
        f"checkpoint) and Swin-Unet (48.32M parameters, 580 MB) carry steep memory requirements, while "
        f"tuning only the mask decoder of a frozen ViT-B MedSAM foundation model (93.74M parameters) yields "
        f"0.4897 Mean Dice even with full training labels and oracle 3-box slice prompts {citer.cite('ma2024medsam')}."
    )

    w.add_h2("2.3", "Motivation for decoupled motion guidance")
    w.add_p(
        f"Adjacent cardiac cine frames share real anatomical correspondence driven by cyclic myocardial "
        f"deformation {citer.cite('bai2019self', 'morales2021self')}. Differentiable optical flow and spatial "
        f"transformer warping {citer.cite('dosovitskiy2015flownet', 'jaderberg2015spatial', 'balakrishnan2019voxelmorph')} "
        f"allow probability maps at frame *t* to be aligned with frame *t* + 1. However, training an optical "
        f"flow network and a representation encoder together from random initialization can inject noisy flow "
        f"gradients into early visual features. Keeping encoder pretraining separate from `SimpleFlowNet`, "
        f"and freezing `SimpleFlowNet` during downstream fine-tuning and pseudo-label filtering, incorporates "
        f"temporal cardiac continuity without enlarging the 2.01M-parameter test model."
    )

    # -----------------------------------------------------------------------
    # CHAPTER 3: LITERATURE SURVEY
    # -----------------------------------------------------------------------
    w = writer_for(2)
    w.add_chapter_heading(3, "LITERATURE SURVEY")

    w.add_h2("3.1", "Cardiac cine MRI segmentation architectures")
    w.add_p(
        f"Automated cardiac cine MRI segmentation moved from active contours and atlas registration to "
        f"encoder-decoder convolutional networks {citer.cite('petitjean2011review', 'chen2020deep')}. In ACDC "
        f"2017 {citer.cite('bernard2018deep')}, 2D and 3D U-Net variants {citer.cite('ronneberger2015u')} "
        f"became standard baselines for LV, MYO, and RV delineation. Follow-up architectures refined skip "
        f"routing and multi-scale context, including Attention U-Net {citer.cite('oktay2018attention')}, "
        f"UNet++ {citer.cite('zhou2018unetplus')}, CE-Net {citer.cite('gu2019cenet')}, and self-configuring "
        f"nnU-Net {citer.cite('isensee2021nnu')}."
    )
    w.add_p(
        f"Vision transformers later broadened global spatial modeling. TransUNet {citer.cite('chen2021transunet')} "
        f"prepends a ResNet-50 and 12-layer ViT-B/16 backbone before a convolutional decoder (98.40M parameters "
        f"in our configuration). Swin-Unet {citer.cite('cao2022swin')} builds a shifted-window hierarchical "
        f"transformer U-Net (48.32M parameters), while SegFormer {citer.cite('xie2021segformer')} links a "
        f"lightweight Mix Transformer encoder (3.71M parameters in MiT-B0) to an all-MLP decoder. Promptable "
        f"vision foundation models such as Segment Anything (SAM) {citer.cite('kirillov2023segment')} and "
        f"MedSAM {citer.cite('ma2024medsam')} extend large ViT-B image encoders (89.67M encoder parameters, "
        f"93.74M total) to box-prompted 2D medical mask prediction on 1024 × 1024 inputs, requiring decoder "
        f"adaptation for multi-structure short-axis MRI. CineMo-Net retains a compact 2.01M-parameter 2D "
        f"residual U-Net pretrained on unannotated cine frames so low-label cardiac segmentation avoids heavy "
        f"transformer parameter counts and per-slice bounding-box prompts."
    )

    w.add_h2("3.2", "Self-supervised learning in medical imaging")
    w.add_p(
        f"Self-supervised pretraining initializes visual encoders from unlabeled scans before downstream "
        f"adaptation. Contrastive methods such as SimCLR {citer.cite('chen2020simple')} pull together augmented "
        f"views of the same slice, whereas Masked Autoencoders (MAE) {citer.cite('he2022masked')} reconstruct "
        f"masked patches to capture fine image structure. In medical MRI, Chaitanya et al. "
        f"{citer.cite('chaitanya2020contrastive')} paired global volume-level and local region-level contrastive "
        f"losses for semi-supervised segmentation. For dynamic cardiac MRI, Bai et al. {citer.cite('bai2019self')} "
        f"predicted anatomical slice positions without manual contours, and Morales et al. "
        f"{citer.cite('morales2021self')} learned temporal cardiac motion representations over cine cycles. "
        f"CineMo-Net joins masked patch reconstruction in image space with adjacent-frame embedding alignment "
        f"in an L_{{2}}-normalized projection space."
    )

    w.add_h2("3.3", "Optical flow and motion-guided temporal modeling")
    w.add_p(
        f"Early myocardial motion tracking relied on non-rigid B-spline registration or variational optical "
        f"flow {citer.cite('zheng2019motion')}. FlowNet {citer.cite('dosovitskiy2015flownet')} replaced "
        f"iterative solvers with direct convolutional displacement regression from paired frames. Spatial "
        f"Transformer Networks (STN) {citer.cite('jaderberg2015spatial')} enabled differentiable bilinear grid "
        f"resampling, which VoxelMorph {citer.cite('balakrishnan2019voxelmorph')} adopted for unsupervised "
        f"deformable medical registration with photometric and smoothness penalties. CineMo-Net trains a compact "
        f"standalone flow U-Net (`SimpleFlowNet`, 117,490 parameters) using L_{{1}} photometric error and "
        f"total-variation regularization, then freezes it during downstream segmentation to enforce probability "
        f"consistency and filter pseudo-labels."
    )

    w.add_h2("3.4", "Semi-supervised learning and confidence-filtered pseudo-labeling")
    w.add_p(
        f"Semi-supervised segmentation extracts training signal from unlabeled frames via consistency losses "
        f"or self-training {citer.cite('tarvainen2017mean', 'lee2013pseudo')}. Unfiltered teacher masks can "
        f"reinforce early misclassifications, so selective gating is commonly applied. FixMatch "
        f"{citer.cite('sohn2020fixmatch')} keeps predictions only when maximum probability exceeds a high "
        f"threshold (*p*_{{max}} ≥ τ), and Sedai et al. {citer.cite('sedai2019uncertainty')} rejected high-entropy "
        f"pixels in retinal OCT segmentation. In cardiac cine MRI, blood-myocardium boundary artifacts can "
        f"produce confident yet temporally unstable predictions on single slices. CineMo-Net suppresses these "
        f"regions by multiplying maximum softmax confidence with flow-warped adjacent-frame cosine agreement "
        f"(*p*_{{max}} · *A*_{{temp}} ≥ 0.90) across offline intermediate-frame predictions."
    )

    # -----------------------------------------------------------------------
    # CHAPTER 4: DESIGN AND METHODOLOGY
    # -----------------------------------------------------------------------
    w = writer_for(3)
    w.add_chapter_heading(4, "DESIGN AND METHODOLOGY")

    w.add_h2("4.1", "Overview of the CineMo-Net pipeline")
    w.add_p(
        "CineMo-Net runs in four training stages after patient-level volume standardization: "
        "(1) self-supervised pretraining of a four-stage residual encoder (`SharedEncoder`) on unlabeled "
        "cine frames via masked patch reconstruction and adjacent-frame embedding alignment; "
        "(2) standalone training of the optical flow network (`SimpleFlowNet`) paired with a "
        "differentiable spatial transformer on adjacent unlabeled frames; (3) offline generation and "
        "motion-gated confidence filtering of intermediate-frame pseudo-labels from a label-matched "
        "supervised teacher checkpoint; and (4) joint semi-supervised fine-tuning of `SegmentationUNet` "
        "with labeled ED/ES supervision, frozen-flow softmax probability consistency, and hard-masked "
        "pseudo-label cross-entropy. At test time, `SimpleFlowNet` is excluded and segmentation runs "
        "solely on single 2D slices."
    )

    w.add_h2("4.2", "Data standardization and cine sequence preparation")
    w.add_p(
        "Raw 4D cine examinations are standardized before representation learning or baseline training "
        "(`src/preprocess.py`, configured in `configs/preprocessing_config.yaml`). Intensity "
        "normalization applies volume-level z-score standardization across each 4D study:"
    )
    w.add_equation("*I*_{norm}(**x**) = (*I*(**x**) - μ_{V}) / (σ_{V} + ε)", "4.1")
    w.add_p(
        "where μ_{V} and σ_{V} denote the intensity mean and standard deviation over the full 4D "
        "volume and ε = 10^{-8}. Each 2D short-axis slice is resampled to isotropic 1.5 × 1.5 mm² "
        "in-plane spacing via bicubic spline interpolation (order 3) for images and nearest-neighbor "
        "interpolation (order 0) for masks, then center-cropped or zero-padded to 256 × 256 pixels. "
        "Ground-truth ACDC masks use four classes: background (0), LV cavity (1), LV myocardium (2), "
        "and RV cavity (3). Unannotated intermediate cardiac phases carry sentinel mask value -1 so "
        "they contribute only to unsupervised pretraining, motion consistency, and pseudo-labeling "
        "without label contamination. Figure 4.1 shows a standardized contraction sequence from ED "
        "to ES."
    )
    w.add_figure(
        "4.1",
        "fig_cine_motion.png",
        "Preprocessed ACDC short-axis cine contraction sequence (`patient084`, slice 06) spanning "
        "Frame 01 (ED) through Frame 10 (ES) alongside pixelwise absolute intensity differences "
        "|*I*_{t} - *I*_{ref}| concentrated along LV, myocardium, and RV boundaries.",
        "Preprocessed ACDC cine contraction sequence and inter-frame intensity differences.",
        width_in=5.3,
    )

    w.add_h2("4.3", "Shared residual encoder architecture")
    w.add_p(
        "Feature extraction uses a four-stage residual convolutional encoder (`SharedEncoder` in "
        "`src/encoder.py`). Single-channel inputs *I* ∈ **R**^{1×H×W} pass through four resolution levels "
        "with channel widths [32, 64, 128, 256]. Each stage *l* ∈ {1, 2, 3, 4} applies a residual "
        "block (`ResConvBlock`) pairing a two-layer convolutional body *F*(·) (two 3 × 3 bias-free "
        "convolutions, batch normalization, LeakyReLU activation with α = 0.01, and 2D spatial dropout "
        "*p* = 0.1 after the first activation for *l* ≥ 2) with a 1 × 1 projection shortcut *W*_{s}:"
    )
    w.add_equation("*F*_{l} = *F*(*F*_{l-1}) + *W*_{s} *F*_{l-1},    *l* ∈ {1, 2, 3, 4}", "4.2")
    w.add_p(
        "Three 2 × 2 max-pooling layers downsample spatial resolution by a factor of two between "
        "stages. For 256 × 256 slices, `SharedEncoder` produces multi-scale skip feature maps at "
        "256 × 256, 128 × 128, and 64 × 64 resolutions plus a bottleneck tensor *F*_{4} ∈ **R**^{256×32×32}. "
        "The encoder holds 1,215,680 trainable parameters and forms the 2,012,580-parameter "
        "`SegmentationUNet` when paired with the symmetric four-stage `UNetDecoder`."
    )

    w.add_h2("4.4", "Self-supervised encoder pretraining")
    w.add_p(
        "Before segmentation fine-tuning, `SharedEncoder` (*E*_{θ}) is pretrained on all unlabeled "
        "training cine frames under two self-supervised objectives (`SSLModel` in "
        "`src/ssl_pretraining.py`, configured in `configs/ssl.yaml`). First, masked image "
        "reconstruction trains the encoder to recover local myocardial intensity structure. Each "
        "slice *I*_{t} is split into non-overlapping 16 × 16 patches, and `PatchMasker` zeroes out a "
        "random subset at masking ratio *r* = 0.50, yielding binary mask *M* ∈ {0, 1}^{H×W} and "
        "corrupted input *I*_{t}^{mask} = *I*_{t} ⊙ (1 - *M*). A lightweight transposed-convolution "
        "`ReconstructionDecoder` *D*_{recon} decodes *E*_{θ}(*I*_{t}^{mask}) without lateral skip "
        "connections so the bottleneck must encode spatial structure. Loss is evaluated only on masked pixels:"
    )
    w.add_equation("*L*_{recon} = (1 / |*M*|) ∑_{i ∈ *M*} | *I*_{t}(*i*) - *I*_{t}^{recon}(*i*) |", "4.3")
    w.add_p(
        "Second, adjacent-frame temporal feature alignment encourages smooth representation trajectories "
        "across consecutive cardiac phases (*I*_{t}, *I*_{t+1}) from the same subject and slice depth. "
        "Unmasked frames pass through shared weights *E*_{θ} and a `ProjectionHead` (global average "
        "pooling, two-layer ReLU MLP, and L_{2} normalization) to yield unit-norm embeddings "
        "*z*_{t}, *z*_{t+1} ∈ **R**^{d} (*d* = 128):"
    )
    w.add_equation(
        "*L*_{temporal} = (1 / *d*) || *z*_{t} - *z*_{t+1} ||_{2}^{2} = (2 / *d*)(1 - ⟨*z*_{t}, *z*_{t+1}⟩)",
        "4.4",
    )
    w.add_p(
        "Minimizing squared Euclidean distance on the unit hypersphere maximizes cosine similarity "
        "between consecutive phases. The combined pretraining objective is:"
    )
    w.add_equation("*L*_{SSL} = *L*_{recon} + λ_{temporal} *L*_{temporal},    λ_{temporal} = 0.1", "4.5")
    w.add_p(
        "Optical flow warping is excluded during this stage so early displacement noise cannot alter "
        "encoder representations."
    )

    w.add_h2("4.5", "Standalone motion estimation and frozen fine-tuning consistency")
    w.add_p(
        "Inter-frame ventricular motion is modeled separately by `MotionEstimator` (`src/motion.py`, "
        "`configs/motion.yaml`), pairing a compact convolutional U-Net (`SimpleFlowNet`) with a "
        "differentiable `SpatialTransformer` *W*. `SimpleFlowNet` uses three encoder stages and two "
        "transposed-convolution decoder stages with channel widths [16, 32, 64, 32] (117,490 parameters, "
        "zero-initialized flow head for identity startup) and shares no weights with *E*_{θ}. Given "
        "concatenated adjacent frames [*I*_{t}, *I*_{t+1}] ∈ **R**^{2×H×W}, it predicts a dense pixel "
        "displacement field φ_{t→t+1} ∈ **R**^{2×H×W}:"
    )
    w.add_equation("φ_{t→t+1} = SimpleFlowNet(*I*_{t}, *I*_{t+1})", "4.6")
    w.add_p(
        "`SpatialTransformer` resamples source frame *I*_{t} toward frame *t* + 1 using bilinear grid "
        "sampling with border padding and aligned corners:"
    )
    w.add_equation("*I*_{t+1}^{warp}(**x**) = *W*(*I*_{t}, φ_{t→t+1})(**x**) = *I*_{t}(**x** + φ_{t→t+1}(**x**))", "4.7")
    w.add_p(
        "`MotionEstimator` is trained standalone on unlabeled adjacent training frame pairs using L_{1} "
        "photometric reconstruction error regularized by first-order total-variation smoothness:"
    )
    w.add_equation(
        "*L*_{motion}^{pre} = (1 / *HW*) ∑_{**x**} | *I*_{t+1}(**x**) - *I*_{t+1}^{warp}(**x**) | + "
        "γ_{smooth}(*D*_{x}φ + *D*_{y}φ)",
        "4.8",
        size_pt=10.5,
    )
    w.add_p(
        "where *D*_{x}φ and *D*_{y}φ denote mean absolute finite differences along horizontal and "
        "vertical axes, and γ_{smooth} = 0.1. Figure 4.2 shows a learned displacement field (`patient001`, "
        "slice 00, *t* = 4 → 5, peak displacement 3.54 px), which lowers mean photometric L_{1} residual "
        "from 0.0510 to 0.0309."
    )
    w.add_figure(
        "4.2",
        "fig_motion_flow.png",
        "Trained `SimpleFlowNet` visualization on an adjacent training pair (`patient001`, slice 00, "
        "*t* = 4 → 5). Warping *I*_{t} by displacement field φ_{t→t+1} (max magnitude 3.54 px) reduces "
        "mean photometric L_{1} error from 0.0510 to 0.0309.",
        "SimpleFlowNet optical flow displacement and photometric warping residual.",
        width_in=5.4,
    )
    w.add_p(
        "During downstream fine-tuning (`src/experiment_runner.py`), `MotionEstimator` stays frozen in "
        "evaluation mode with gradients disabled. For every unlabeled adjacent pair (*I*_{t}, *I*_{t+1}), "
        "frozen flow warps softmax probabilities *P*_{t} = softmax(*f*_{θ}(*I*_{t})) toward "
        "*P*_{t+1} = softmax(*f*_{θ}(*I*_{t+1})) to enforce temporal probability consistency:"
    )
    w.add_equation(
        "*L*_{motion}^{ft} = (1 / *CHW*) || *W*(*P*_{t}, φ_{t→t+1}) - *P*_{t+1} ||_{2}^{2}",
        "4.9",
    )

    w.add_h2("4.6", "Offline pseudo-label filtering and joint fine-tuning")
    w.add_p(
        "Downstream segmentation (`SegmentationUNet` in `src/segmentation_model.py`) initializes "
        "`SharedEncoder` from SSL weights and links three skip pathways to `UNetDecoder`. To keep early "
        "decoder gradients from overwriting pretrained encoder filters, *E*_{θ} remains frozen for the "
        "first 5 fine-tuning epochs and then updates at one-tenth of the decoder learning rate "
        "(η_{enc} = 10^{-5} versus η_{dec} = 10^{-4})."
    )
    w.add_p(
        "To use unlabeled intermediate cardiac phases (sentinel mask -1) without online confirmation "
        "bias or cross-fraction leakage, pseudo-labels *y*^{pseudo} are generated offline "
        "(`src/pseudo_labels.py`, `configs/pseudo_labels.yaml`) by the supervised baseline checkpoint "
        "trained exclusively on the matching label fraction (10%, 25%, 50%, or 100%). Each pixel score "
        "multiplies Maximum Softmax Probability (MSP) by frozen-flow temporal cosine agreement:"
    )
    w.add_equation("*p*_{max}(**x**) = max_{c ∈ {0,1,2,3}} *P*_{t}(*y* = *c* | *I*_{t}(**x**))", "4.10")
    w.add_equation(
        "*A*_{temp}(**x**) = clip( ⟨*P*_{t}^{warp}(**x**), *P*_{t+1}(**x**)⟩ / "
        "(||*P*_{t}^{warp}(**x**)||_{2} ||*P*_{t+1}(**x**)||_{2} + ε), 0, 1 )",
        "4.11",
        size_pt=10.5,
    )
    w.add_p(
        "where *P*_{t}^{warp} = *W*(*P*_{t}, φ_{t→t+1}). Pixels failing *p*_{max}(**x**) · *A*_{temp}(**x**) "
        "< 0.90, along with slices containing fewer than 30 accepted foreground pixels, are masked out via "
        "`ignore_index = -1`. Alternative config keys in `configs/pseudo_labels.yaml` "
        "(`entropy_threshold: 0.25`, `temporal_consistency_threshold: 0.80`) remain inactive under "
        "this multiplicative `max_probability` rule. Joint fine-tuning optimizes:"
    )
    w.add_equation(
        "*L*_{total} = *L*_{sup}(*y*_{gt}, *y*_{pred}) + λ_{motion} *L*_{motion}^{ft} + "
        "(λ_{pseudo} / *N*_{valid}) ∑_{**x**: *w*(**x**)=1} *L*_{CE}(*y*_{unlab}(**x**), *y*^{pseudo}(**x**))",
        "4.12",
        size_pt=10.5,
    )
    w.add_p(
        "where *L*_{sup} = *L*_{Dice} + *L*_{CE} computes soft Dice over the three foreground compartments "
        "(excluding background), *w*(**x**) = **1**[*p*_{max}(**x**) · *A*_{temp}(**x**) ≥ 0.90 ∧ "
        "*y*^{pseudo}(**x**) ≠ -1], *N*_{valid} = ∑_{**x**} *w*(**x**), λ_{motion} = 0.1, and "
        "λ_{pseudo} = 0.25. Figure 4.3 illustrates how multiplicative gating masks uncertain "
        "myocardial and RV border pixels."
    )
    w.add_figure(
        "4.3",
        "fig_pseudo_filtering.png",
        "Offline pseudo-label filtering on an unlabeled intermediate cine frame (`patient003`, frame 28, "
        "slice 02). Unfiltered teacher argmax predictions (second panel) show reduced confidence × temporal "
        "agreement along borders (third panel); thresholding at τ = 0.90 accepts 99.49% pixels and "
        "rejects 0.51% uncertain border pixels as `ignore_index = -1` (light gray, fourth panel).",
        "Offline pseudo-label filtering with multiplicative confidence-and-agreement gating.",
        width_in=5.4,
    )

    # -----------------------------------------------------------------------
    # CHAPTER 5: IMPLEMENTATION
    # -----------------------------------------------------------------------
    w = writer_for(4)
    w.add_chapter_heading(5, "IMPLEMENTATION")

    w.add_h2("5.1", "Dataset and patient-level partitioning")
    w.add_p(
        f"Experiments use the public ACDC 2017 cardiac cine MRI dataset {citer.cite('bernard2018deep')}, "
        f"containing 100 patient exams acquired on 1.5T (Siemens Magnetom Aera) and 3.0T (Siemens "
        f"Magnetom Trio) scanners across five balanced clinical subgroups of 20 patients each: normal "
        f"controls (NOR), previous myocardial infarction (MINF), dilated cardiomyopathy (DCM), "
        f"hypertrophic cardiomyopathy (HCM), and abnormal right ventricle (ARV). Short-axis stacks cover "
        f"base to apex with 5 to 8 mm slice thickness, 0.70 × 0.70 to 1.90 × 1.90 mm² native in-plane "
        f"resolution, and 28 to 40 temporal phases per cycle, with ground truth provided only at ED "
        f"and ES."
    )
    w.add_p(
        "To prevent subject overlap across splits, the cohort is partitioned by patient into 70 "
        "training patients (1,392 labeled slices), 10 validation patients (200 slices), and 20 unseen "
        "test patients (398 slices). Nested label budgets of 10% (7 patients, 140 slices), 25% "
        "(17 patients, 340 slices), and 50% (35 patients, 700 slices) test progressive annotation "
        "scarcity while keeping validation and test splits fixed (Table 5.1)."
    )
    w.add_table(
        "5.1",
        "ACDC 2017 Patient-Level Split Partitioning and Labeled Slice Counts",
        "ACDC 2017 patient-level split partitioning and labeled slice counts.",
        headers=["Split Partition", "Patients", "Slices", "Share", "Role"],
        rows=[
            ["Training Set (Full)", "70", "1,392", "70%", "Pretraining and full tuning"],
            ["  10% Label Subset", "7", "140", "10% of Train", "Low-label fine-tuning"],
            ["  25% Label Subset", "17", "340", "25% of Train", "Moderate-label fine-tuning"],
            ["  50% Label Subset", "35", "700", "50% of Train", "Half-label fine-tuning"],
            ["Validation Set", "10", "200", "10%", "Checkpoint selection"],
            ["Test Set (Held-Out)", "20", "398", "20%", "Final unseen benchmark"],
            ["Total Cohort", "100", "1,990", "100%", "Complete balanced cohort"],
        ],
        col_widths_dxa=[2100, 950, 950, 1320, 2600],
        left_align_cols={0, 4},
        bold_rows={6},
        font_pt=9.5,
    )

    w.add_h2("5.2", "Training protocol and hyperparameters")
    w.add_p(
        f"Custom networks are implemented in PyTorch with CUDA automatic mixed precision "
        f"(`mixed_precision: true`), while `monai` {citer.cite('cardoso2022monai')} appears only as an "
        f"optional dependency in `requirements.txt` and is not imported by core `src/` modules. Random "
        f"seed 42 governs every split, initialization, and evaluation run. Table 5.2 summarizes exact "
        f"training hyperparameters across all pipeline stages."
    )
    w.add_table(
        "5.2",
        "Training Hyperparameters Across Pipeline Stages (Seed 42)",
        "Training hyperparameters across pretraining, flow estimation, and fine-tuning.",
        headers=["Training Stage", "Epochs", "Batch", "Optimizer & LR Schedule", "Key Objective Settings"],
        rows=[
            [
                "SSL Encoder Pretraining (`SSLModel`)",
                "100",
                "16",
                "AdamW (lr = 10^{-4}, wd = 10^{-5}); Cosine + 5 warmup",
                "16 × 16 patches, mask ratio *r* = 0.50; λ_{temporal} = 0.1",
            ],
            [
                "Standalone Flow (`SimpleFlowNet`)",
                "50",
                "16",
                "AdamW (lr = 10^{-4}, wd = 10^{-5}); Cosine",
                "L_{1} photometric + TV smoothness (γ_{smooth} = 0.1)",
            ],
            [
                "Downstream Fine-Tuning (`SegmentationUNet`)",
                "≤ 200",
                "8",
                "AdamW (wd = 10^{-5}); η_{dec} = 10^{-4}, η_{enc} = 10^{-5}",
                "5-epoch enc. freeze; 30-ep early stop; λ_{motion} = 0.1, λ_{pseudo} = 0.25",
            ],
            [
                "Offline Pseudo-Label Gate",
                "---",
                "---",
                "Frozen matching-fraction supervised teacher",
                "*p*_{max} · *A*_{temp} ≥ 0.90; min 30 foreground px/slice",
            ],
        ],
        col_widths_dxa=[2000, 720, 680, 2100, 2420],
        left_align_cols={0, 3, 4},
        font_pt=8.5,
    )

    w.add_h2("5.3", "Evaluation metrics and baseline models")
    w.add_p(
        f"Accuracy is evaluated per patient using two metrics {citer.cite('taha2015metrics', 'bernard2018deep')}: "
        f"the Dice Similarity Coefficient (DSC) for volumetric overlap and the 95th-percentile Hausdorff "
        f"Distance (HD95, in mm) for boundary accuracy:"
    )
    w.add_equation("DSC(*A*, *B*) = (2 |*A* ∩ *B*|) / (|*A*| + |*B*|)", "5.1")
    w.add_equation(
        "HD95(*A*, *B*) = max { *P*_{95%} min_{b ∈ *B*} *d*(a, b),  *P*_{95%} min_{a ∈ *A*} *d*(b, a) }",
        "5.2",
    )
    w.add_p(
        f"Both metrics are computed per slice at 1.5 × 1.5 mm² resolution across LV, MYO, and RV "
        f"compartments, averaged over all short-axis slices per test patient, and reported across all "
        f"*n* = 20 unseen test subjects (398 slices). Under identical splits and preprocessing, CineMo-Net "
        f"is compared against five baselines: the matching custom 2D Residual U-Net (`SegmentationUNet`, "
        f"2.01M parameters) trained from random initialization {citer.cite('ronneberger2015u')}, TransUNet "
        f"(ResNet-50 + ViT-B/16, 98.40M parameters) {citer.cite('chen2021transunet')}, SegFormer "
        f"(ImageNet-pretrained MiT-B0 + 4-class MLP head, 3.71M parameters) {citer.cite('xie2021segformer')}, "
        f"Swin-Unet (Swin-Tiny hierarchical encoder-decoder, 48.32M parameters) {citer.cite('cao2022swin')}, "
        f"and MedSAM (ViT-B) {citer.cite('ma2024medsam', 'kirillov2023segment')} with 93.74M "
        f"parameters (89.67M frozen ViT-B encoder, 0.01M prompt encoder, and 4.06M tuned mask decoder) "
        f"evaluated using 1024 × 1024 3-box `SamPredictor` prompts per slice. Test-time perturbation "
        f"experiments also test 100%-label checkpoints under deterministic additive Gaussian noise "
        f"(σ ∈ {{0.05, 0.10}}) and intensity scaling (0.9×, 1.1×)."
    )

    w.add_h2("5.4", "Statistical testing protocol")
    w.add_p(
        "Paired statistical testing (`src/statistical_analysis.py`) operates on matched *n* = 20 "
        "patient-level vectors for Mean Dice and Mean HD95 using two-sided paired Wilcoxon signed-rank "
        "tests (`scipy.stats.wilcoxon`, `zero_method=\"wilcox\"`) at significance level α = 0.05. "
        "Step-down Holm-Bonferroni adjusted *p*-values (*p*_{Holm}) control family-wise error independently "
        "within four families per metric: (i) label efficiency at 10%, 25%, and 50% labels (*m* = 3); "
        "(ii) 100%-label component ablations (*m* = 4); (iii) CineMo-Net perturbed versus clean inference "
        "(*m* = 4); and (iv) CineMo-Net versus the handoff `supervised_100pct_seed42` checkpoint across "
        "clean and perturbed conditions (*m* = 5, used because the historical 0.8064 baseline run lacks "
        "an archived per-patient JSON file)."
    )

    # -----------------------------------------------------------------------
    # CHAPTER 6: HARDWARE AND SOFTWARE TOOLS USED
    # -----------------------------------------------------------------------
    w = writer_for(5)
    w.add_chapter_heading(6, "HARDWARE AND SOFTWARE TOOLS USED")

    w.add_h2("6.1", "Hardware environment and timing protocol")
    w.add_p(
        "Training and evaluation ran on Linux GPU nodes equipped with NVIDIA Tesla T4 (16 GB VRAM) and "
        "NVIDIA Tesla P100 (16 GB VRAM) accelerators with CUDA automatic mixed precision enabled. "
        "Single-GPU inference latencies in Table 6.1 were measured on an NVIDIA Tesla T4 using batch "
        "size 1, `model.eval()`, and `torch.no_grad()` bracketed by `torch.cuda.synchronize()`: 20 warmup "
        "and 100 timed passes at 256 × 256 for CineMo-Net and the four 256 × 256 baselines, and 20 warmup "
        "and 50 timed iterations for MedSAM (`medsam_vit_b.pth`) using 1024 × 1024 3-box `SamPredictor` inputs."
    )

    w.add_h2("6.2", "Software stack and repository modules")
    w.add_p(
        "The codebase runs on Python 3.11 with PyTorch (CUDA AMP), NumPy, and SciPy "
        "(`scipy.stats.wilcoxon` for paired non-parametric tests). Data standardization is implemented in "
        "`src/preprocess.py` (`configs/preprocessing_config.yaml`), which handles NIfTI I/O, 4D z-score "
        "normalization, bicubic and nearest-neighbor resampling, and label remapping."
    )
    w.add_p(
        "Network components reside in `src/encoder.py` (`SharedEncoder`), `src/ssl_pretraining.py` "
        "(`SSLModel`, `PatchMasker`, `ProjectionHead`), `src/motion.py` (`MotionEstimator`, `SimpleFlowNet`, "
        "`SpatialTransformer`), and `src/segmentation_model.py` (`SegmentationUNet`). Offline "
        "pseudo-labeling, training orchestration, and significance testing run through `src/pseudo_labels.py`, "
        "`src/experiment_runner.py`, and `src/statistical_analysis.py`."
    )

    w.add_h2("6.3", "Model parameter footprint and inference latency")
    w.add_p(
        f"Table 6.1 compares parameter count, on-disk checkpoint size, and measured NVIDIA Tesla T4 "
        f"per-slice latency across CineMo-Net and the five baselines, including MedSAM (ViT-B) "
        f"{citer.cite('ma2024medsam')}."
    )
    w.add_table(
        "6.1",
        "Model Parameter Count, Checkpoint Footprint, and Measured Tesla T4 Latency",
        "Model parameter count, checkpoint footprint, and Tesla T4 inference latency.",
        headers=["Method", "Params (M)", "Checkpoint Size", "Latency^{c} (ms/slice)"],
        rows=[
            ["CineMo-Net", "2.01^{a}", "24.3 MB^{b}", "5.93 ± 0.23"],
            ["Supervised U-Net", "2.01^{a}", "24.3 MB^{b}", "5.93 ± 0.06"],
            ["SegFormer (MiT-B0)", "3.71", "44.8 MB^{b}", "9.25 ± 0.44"],
            ["Swin-Unet (Swin-Tiny)", "48.32", "580 MB^{b}", "22.73 ± 1.62"],
            ["TransUNet (R50-ViT-B/16)", "98.40", "1.18 GB^{b}", "22.42 ± 0.56"],
            ["MedSAM (ViT-B)", "93.74^{d}", "375 MB^{d}", "393.53 ± 4.19^{d}"],
        ],
        col_widths_dxa=[2620, 1300, 1900, 2100],
        bold_rows={0},
        font_pt=9.5,
        note=(
            "^{a}Test-time SegmentationUNet has 2,012,580 parameters (encoder: 1,215,680); training-only "
            "SimpleFlowNet (117,490, 0.12M) is excluded at test time. "
            "^{b}Full .pth checkpoint with AdamW state is 24.3 MB (23.16 MiB; raw FP32 weights 8.05 MB); "
            "baseline checkpoints are 42.8 MiB (SegFormer), 553 MiB (Swin-Unet), and 1.13 GiB (TransUNet). "
            "^{c}Measured single-GPU NVIDIA Tesla T4 latencies (mean ± std, batch size 1, 256 × 256 input, "
            "20 warmup and 100 timed passes with torch.cuda.synchronize()). "
            "^{d}Official medsam_vit_b.pth weights (375 MB; 93.74M parameters: 89.67M ViT-B encoder, "
            "0.01M prompt encoder, 4.06M mask decoder), timed on NVIDIA Tesla T4 using 1024 × 1024 3-box "
            "SamPredictor over 50 iterations (20 warmup)."
        ),
    )

    # -----------------------------------------------------------------------
    # CHAPTER 7: RESULTS & DISCUSSION
    # -----------------------------------------------------------------------
    w = writer_for(6)
    w.add_chapter_heading(7, "RESULTS AND DISCUSSION")

    w.add_h2("7.1", "Architectural benchmark on 100% labeled data")
    w.add_p(
        f"Table 7.1 summarizes test accuracy across all evaluated models trained on the full 70-patient "
        f"training cohort (20 unseen test subjects, 398 slices). Under 100% supervision, CineMo-Net reaches "
        f"the highest Mean Dice (0.8295; LV: 0.8898, MYO: 0.8215, RV: 0.7773) and lowest Hausdorff boundary "
        f"distance (3.26 mm HD95), ahead of TransUNet (0.8189 Mean Dice, 3.70 mm HD95), Supervised U-Net "
        f"(0.8064 Mean Dice, 6.23 mm HD95), SegFormer MiT-B0 (0.8038 Mean Dice, 3.77 mm HD95), Swin-Unet "
        f"(0.7994 Mean Dice, 4.25 mm HD95), and MedSAM (ViT-B) {citer.cite('ma2024medsam')} "
        f"(0.4897 Mean Dice, 20.94 mm HD95 with frozen ViT-B encoder and 3-box slice prompts). "
        f"Figure 7.1 shows qualitative test predictions across all six 100%-label models on "
        f"representative mid-ventricular end-diastolic and end-systolic slices."
    )
    w.add_table(
        "7.1",
        "Main Segmentation Results on the Canonical ACDC Test Cohort (20 Patients, 398 Slices, 100% Labels)",
        "Main segmentation results on the ACDC test cohort using 100% training labels.",
        headers=["Method", "LV Dice", "RV Dice", "MYO Dice", "Mean Dice", "HD95 (mm)", "Configuration"],
        rows=[
            ["TransUNet", "0.8776", "0.7637", "0.8152", "0.8189", "3.70", "Hybrid R50-ViT-B/16"],
            ["Supervised U-Net", "0.8644", "0.7554", "0.7992", "0.8064", "6.23", "Canonical 2D ResUNet"],
            ["SegFormer", "0.8680", "0.7558", "0.7878", "0.8038", "3.77", "MiT-B0 Hierarchical"],
            ["Swin-Unet", "0.8789", "0.7133", "0.8061", "0.7994", "4.25", "Swin-Tiny Pure Transformer"],
            ["MedSAM", "0.6090", "0.4090", "0.4511", "0.4897", "20.94", "Frozen ViT-B + Tuned Decoder"],
            ["CineMo-Net", "0.8898", "0.7773", "0.8215", "0.8295", "3.26", "Motion-Guided SSL 2D ResUNet"],
        ],
        col_widths_dxa=[1520, 820, 820, 850, 920, 890, 2100],
        left_align_cols={0, 6},
        bold_rows={5},
        font_pt=9.0,
    )
    w.add_figure(
        "7.1",
        "fig_all_baselines_comparison.png",
        "Qualitative comparison across all six 100%-label models (LV cavity in red, myocardium in "
        "green, RV cavity in blue) on representative mid-ventricular end-diastolic (rows 1 and 3) "
        "and end-systolic (rows 2 and 4) test slices.",
        "Qualitative 100%-label comparison across all six evaluated models.",
        width_in=5.4,
    )

    w.add_h2("7.2", "Label-efficiency evaluation across annotation budgets")
    w.add_p(
        "Tables 7.2 and 7.3 quantify segmentation accuracy under reduced training label fractions. At 10% "
        "labels (7 patients, 140 slices), CineMo-Net scores 0.6786 Mean Dice and 32.52 mm HD95 compared with "
        "0.5807 Mean Dice and 50.78 mm HD95 for the supervised U-Net baseline (+0.0979 Dice, +16.9% relative, "
        "-18.26 mm HD95). At 25% labels (17 patients, 340 slices), Mean Dice increases to 0.7316 (22.24 mm "
        "HD95) versus 0.6608 (35.50 mm HD95; +0.0708 absolute, +10.7% relative). At 50% labels (35 patients, "
        "700 slices), CineMo-Net reaches 0.7547 Mean Dice (17.62 mm HD95) versus 0.7293 (22.74 mm HD95; "
        "+0.0254 absolute, +3.5% relative)."
    )
    w.add_p(
        "Relative to the 100%-supervised U-Net benchmark (0.8064 Mean Dice), the 25% CineMo-Net model "
        "retains 90.7% of full-supervision accuracy and surpasses the 50% supervised U-Net (0.7293), the 50% "
        "CineMo-Net retains 93.6%, and the 10% CineMo-Net (0.6786) exceeds the 25% supervised baseline "
        "(0.6608). Across label fractions, MedSAM (ViT-B) progresses from 0.3382 Mean Dice at 10% "
        "labels to 0.3838 at 25%, 0.4398 at 50%, and 0.4897 at 100% labels (20.94 mm HD95), trailing "
        "CineMo-Net by more than 0.30 Mean Dice at every budget. Within CineMo-Net, the largest gains under "
        "scarce labels occur in harder compartments: RV Dice rises by +0.1380 (+32.2%: 0.5661 vs. 0.4281) at "
        "10%, +0.1058 (+19.9%: 0.6364 vs. 0.5306) at 25%, and +0.0286 (+4.5%: 0.6584 vs. 0.6299) at 50%, "
        "while MYO relative gains (+12.6%, +9.3%, and +3.5%) exceed LV gains (+11.2%, +5.6%, and +2.7%)."
    )
    w.add_table(
        "7.2",
        "Label-Efficiency Comparison Across 10%, 25%, 50%, and 100% Training Label Budgets",
        "Label-efficiency comparison across 10%, 25%, 50%, and 100% label budgets.",
        headers=["Method", "10% Labels", "25% Labels", "50% Labels", "100% Labels", "HD95 @ 100%", "Evaluation Regime"],
        rows=[
            ["CineMo-Net", "0.6786", "0.7316", "0.7547", "0.8295", "3.26 mm", "Motion-guided SSL + filtered pseudo"],
            ["Supervised U-Net Baseline", "0.5807", "0.6608", "0.7293", "0.8064", "6.23 mm", "Custom PyTorch 2D ResUNet"],
            ["TransUNet", "0.6936", "0.7925", "0.8192", "0.8189", "3.70 mm", "Hybrid R50–ViT-B/16"],
            ["SegFormer", "0.7095", "0.7584", "0.7966", "0.8038", "3.77 mm", "MiT-B0 Hierarchical"],
            ["Swin-Unet", "0.6633", "0.7557", "0.7988", "0.7994", "4.25 mm", "Swin-Tiny Pure Transformer"],
            ["MedSAM", "0.3382", "0.3838", "0.4398", "0.4897", "20.94 mm", "Frozen ViT-B + tuned decoder"],
        ],
        col_widths_dxa=[1650, 880, 880, 880, 920, 920, 1790],
        left_align_cols={0, 6},
        bold_rows={0},
        font_pt=8.5,
    )
    w.add_table(
        "7.3",
        "CineMo-Net Per-Structure Performance Across Label Fractions",
        "CineMo-Net per-structure performance across 10%, 25%, 50%, and 100% label fractions.",
        headers=["Budget", "LV Dice", "MYO Dice", "RV Dice", "Mean Dice", "HD95 (mm)", "Train Cohort"],
        rows=[
            ["10%", "0.7883", "0.6814", "0.5661", "0.6786", "32.52", "7 pt (140 sl)"],
            ["25%", "0.8217", "0.7367", "0.6364", "0.7316", "22.24", "17 pt (340 sl)"],
            ["50%", "0.8394", "0.7664", "0.6584", "0.7547", "17.62", "35 pt (700 sl)"],
            ["100%", "0.8898", "0.8215", "0.7773", "0.8295", "3.26", "70 pt (1,392 sl)"],
        ],
        col_widths_dxa=[850, 950, 980, 950, 1050, 1040, 2100],
        bold_rows={3},
        font_pt=9.5,
    )
    w.add_p(
        "Figure 7.2 plots the label-efficiency curves across 10%, 25%, 50%, and 100% budgets, while "
        "Figures 7.3 and 7.4 show qualitative segmentation masks and fine-tuning convergence curves. At 10% "
        "labels, the supervised baseline predicts extra-cardiac false-positive islands, whereas CineMo-Net "
        "removes those artifacts and recovers contiguous biventricular contours. Optimization curves track "
        "steady loss reduction after the 5-epoch encoder freeze."
    )
    w.add_figure(
        "7.2",
        "fig2_label_efficiency.png",
        "Test Mean Dice across 10%, 25%, 50%, and 100% training label budgets comparing CineMo-Net against "
        "Supervised U-Net, TransUNet, SegFormer, Swin-Unet, and MedSAM.",
        "Label-efficiency Mean Dice curves across 10%, 25%, 50%, and 100% budgets.",
        width_in=5.2,
    )
    w.add_figure(
        "7.3",
        "fig_baseline_vs_ssl.png",
        "Qualitative comparison between Supervised U-Net and CineMo-Net on representative test slices "
        "under 10% and 100% training labels. At 10% labels, CineMo-Net suppresses extra-cardiac "
        "false-positive islands and recovers contiguous biventricular contours.",
        "Qualitative segmentation comparison under 10% and 100% training labels.",
        width_in=5.2,
    )
    w.add_figure(
        "7.4",
        "fig_training_curves.png",
        "Fine-tuning Dice + CE loss (left) and validation Mean Dice trajectories (right) across epochs "
        "prior to early stopping for CineMo-Net (100%), the 10% pipeline, and the 100% supervised baseline.",
        "Fine-tuning loss and validation Mean Dice convergence curves.",
        width_in=5.3,
    )

    w.add_h2("7.3", "Component-wise ablation study")
    w.add_p(
        "Six 100%-label configurations were evaluated on the 20-patient test set to isolate SSL "
        "initialization, frozen-flow consistency, pseudo-label supervision, and multiplicative confidence "
        "filtering (Table 7.4 and Figure 7.5). Training from scratch (Row 1) reaches 0.8064 Mean Dice and "
        "6.23 mm HD95. SSL pretraining alone (Row 2) gives 0.7898 Mean Dice and 8.42 mm HD95. Adding "
        "frozen-flow probability consistency (Row 3) lowers Mean Dice to 0.7723 (RV dropping from 0.7348 "
        "to 0.6871, HD95 10.34 mm), while MYO stays close (0.7855 vs. 0.7838). Adding unfiltered offline "
        "pseudo-labels (Row 4) raises Mean Dice to 0.7868 (HD95 9.19 mm). Enabling multiplicative "
        "confidence filtering (*p*_{max} · *A*_{temp} ≥ 0.90) in Row 5 (CineMo-Net) achieves 0.8295 Mean "
        "Dice (LV: 0.8898, MYO: 0.8215, RV: 0.7773) and 3.26 mm HD95, surpassing both the Supervised "
        "Baseline and the motion-free Alt. SSL + Filtered Pseudo variant (0.7941 Mean Dice, 7.17 mm HD95)."
    )
    w.add_table(
        "7.4",
        "Component-Wise Ablation Study on the Canonical ACDC Test Cohort (100% Labels, 20 Patients)",
        "Component-wise ablation study across six 100%-label configurations.",
        headers=["Variant", "Base", "SSL", "Mot", "Pse", "Filt", "Mean Dice", "LV", "MYO", "RV", "HD95"],
        rows=[
            ["1. Baseline Only", "✓", "---", "---", "---", "---", "0.8064", "0.8644", "0.7992", "0.7554", "6.23"],
            ["2. + SSL", "✓", "✓", "---", "---", "---", "0.7898", "0.8507", "0.7838", "0.7348", "8.42"],
            ["3. + Motion", "✓", "✓", "✓", "---", "---", "0.7723", "0.8441", "0.7855", "0.6871", "10.34"],
            ["4. + Pseudo (Unfiltered)", "✓", "✓", "✓", "✓", "---", "0.7868", "0.8530", "0.7961", "0.7113", "9.19"],
            ["Alt. SSL + Filtered Pseudo", "✓", "✓", "---", "✓", "✓", "0.7941", "0.8507", "0.7888", "0.7428", "7.17"],
            ["5. + Conf Filter (CineMo-Net)", "✓", "✓", "✓", "✓", "✓", "0.8295", "0.8898", "0.8215", "0.7773", "3.26"],
        ],
        col_widths_dxa=[1560, 500, 480, 480, 480, 480, 860, 740, 740, 740, 860],
        bold_rows={5},
        font_pt=8.2,
        note="Note: HD95 values in mm.",
    )
    w.add_figure(
        "7.5",
        "fig3_ablation.png",
        "Component ablation metrics showing (a) per-structure Dice scores and (b) 95th-percentile "
        "Hausdorff boundary distances across the six evaluated 100%-label configurations.",
        "Component ablation Dice scores and HD95 distances across six configurations.",
        width_in=5.3,
    )

    w.add_h2("7.4", "Offline pseudo-label filtering analysis")
    w.add_p(
        "Table 7.5 summarizes pseudo-label filtering counts across the 15,860 unlabeled intermediate cine "
        "slices in the 100% training cohort. Applying the multiplicative threshold (*p*_{max} · *A*_{temp} "
        "≥ 0.90) with a 30-pixel minimum foreground check retains 98.50% of pixels across the 15,860 "
        "intermediate slices and masks out 1.50% of ambiguous border pixels via `ignore_index = -1`. Relative "
        "to unfiltered surrogate targets (0.7868 Mean Dice, 9.19 mm HD95), confidence filtering with motion "
        "regularization improves Mean Dice to 0.8295 (+0.0427), lifts RV Dice by +0.0660, and reduces HD95 "
        "to 3.26 mm."
    )
    w.add_table(
        "7.5",
        "Offline Pseudo-Label Filtering Statistics and Downstream Test Impact (15,860 Intermediate Slices)",
        "Offline pseudo-label filtering statistics over 15,860 intermediate slices.",
        headers=["Filtering Configuration", "Slices", "Accept.", "Reject.", "Thresh.", "Temp.", "Mean Dice", "HD95 (mm)", "Mechanism"],
        rows=[
            ["No Pseudo-Labels (+ Motion)", "0", "---", "---", "---", "---", "0.7723", "10.34", "ED/ES + motion reg. only"],
            ["Raw / Unfiltered (+ Motion)", "15,860", "100.0%", "0.0%", "0.00", "No", "0.7868", "9.19", "Direct argmax; no masking"],
            ["Alt. SSL + Filtered Pseudo", "15,860", "98.50%", "1.50%", "0.90", "Yes", "0.7941", "7.17", "Filtered pool; no motion reg."],
            ["CineMo-Net (Filtered)", "15,860", "98.50%", "1.50%", "0.90", "Yes", "0.8295", "3.26", "*p*_{max}·*A*_{temp} ≥ 0.90 + motion"],
        ],
        col_widths_dxa=[1460, 640, 740, 680, 700, 620, 780, 740, 1560],
        left_align_cols={0, 8},
        bold_rows={3},
        font_pt=8.0,
    )

    w.add_h2("7.5", "Per-patient test distribution")
    w.add_p(
        "Figure 7.6 shows box-and-whisker Dice distributions across all 20 unseen test patients for the "
        "100%-label CineMo-Net checkpoint. Patient-level median Dice scores reached 0.884 for the LV "
        "cavity, 0.835 for the myocardium, and 0.737 for the RV cavity. Spread was widest in the RV "
        "compartment (interquartile range 0.64-0.79), reflecting its thin crescentic wall, trabeculations, "
        "and complex inflow/outflow anatomy."
    )
    w.add_figure(
        "7.6",
        "fig5_per_patient_distribution.png",
        "Per-patient Dice score distributions across all 20 unseen test subjects for the 100%-label "
        "CineMo-Net model.",
        "Per-patient Dice score distributions across 20 test subjects.",
        width_in=4.7,
    )

    w.add_h2("7.6", "Test-time perturbation robustness")
    w.add_p(
        "Table 7.6 compares clean and perturbed inference across deterministic additive Gaussian noise "
        "(σ ∈ {0.05, 0.10}) and intensity scaling (0.9×, 1.1×) over all 398 test slices, pairing "
        "CineMo-Net against the handoff `supervised_100pct_seed42` checkpoint (0.7692 clean Mean Dice). "
        "Under strong noise (σ = 0.10), CineMo-Net drops by -0.0120 Mean Dice (to 0.7785, 13.73 mm HD95) "
        "versus -0.0176 (to 0.7516, 21.91 mm HD95) for the supervised checkpoint. Under intensity "
        "scaling (0.9× and 1.1×), both models stay within ±0.0020 Mean Dice of clean performance, with "
        "CineMo-Net keeping +0.0122 to +0.0269 higher Mean Dice and 3.72 to 8.93 mm lower HD95."
    )
    w.add_table(
        "7.6",
        "Test-Time Perturbation Robustness on the ACDC Test Cohort (20 Patients, 398 Slices, Seed 42)",
        "Test-time noise and intensity-scaling perturbation robustness.",
        headers=["Condition", "Sup. Dice*", "Sup. HD95 (mm)", "CineMo-Net Dice", "CineMo-Net HD95 (mm)", "CineMo-Net Δ"],
        rows=[
            ["Clean (σ = 0, 1.0×)", "0.7692", "21.98", "0.8295", "3.26", "+0.0000"],
            ["Noise (σ = 0.05)", "0.7692", "20.32", "0.7814", "16.60", "-0.0091"],
            ["Noise (σ = 0.10)", "0.7516", "21.91", "0.7785", "13.73", "-0.0120"],
            ["Scale (0.9×)", "0.7708", "20.75", "0.7915", "12.47", "+0.0010"],
            ["Scale (1.1×)", "0.7685", "22.87", "0.7885", "13.94", "-0.0020"],
        ],
        col_widths_dxa=[1640, 1140, 1280, 1340, 1400, 1120],
        font_pt=9.0,
        note="*Uses the handoff supervised_100pct_seed42 checkpoint (0.7692 clean Mean Dice) with archived per-patient JSON for paired testing, distinct from the historical 0.8064 baseline in Table 7.1.",
    )

    w.add_h2("7.7", "Paired statistical significance analysis")
    w.add_p(
        "Table 7.7 reports all 32 two-sided paired Wilcoxon signed-rank tests (16 on Mean Dice and 16 "
        "on Mean HD95) across the four comparison families on the *n* = 20 test patients. Within Family 1 "
        "(label efficiency, *m* = 3), CineMo-Net improvements over label-matched supervised U-Net baselines "
        "remain statistically significant after step-down Holm-Bonferroni correction for both Mean Dice "
        "(*p*_{Holm} ≤ 0.0010) and Mean HD95 (*p*_{Holm} ≤ 0.0296) across 10%, 25%, and 50% labels."
    )
    w.add_p(
        "Within Family 2 (100%-label component ablations, *m* = 4), Mean Dice differences do not reach "
        "Holm-Bonferroni significance (*p*_{Holm} ≥ 0.0769), remaining within ~0.10 inter-patient "
        "standard deviation, while associated HD95 shifts (+4.08 mm at *p*_{Holm} = 0.0012 and -6.09 mm "
        "for Alt. SSL+Filt vs. CineMo-Net at *p*_{Holm} = 0.0002) are significant. In Family 3 (*m* = 4), "
        "perturbations produce no statistically significant drop in Mean Dice (*p*_{Holm} ≥ 0.1449) or Mean "
        "HD95 (*p*_{Holm} ≥ 0.5309). In Family 4 (*m* = 5), CineMo-Net significantly outperforms the "
        "handoff supervised checkpoint across all five clean and perturbed conditions (*p*_{Holm} ≤ 0.0153 "
        "for Dice; *p*_{Holm} ≤ 0.0107 for HD95)."
    )
    w.add_table(
        "7.7",
        "Paired Two-Sided Wilcoxon Signed-Rank Tests with Holm-Bonferroni Correction (n = 20, α = 0.05)",
        "Paired Wilcoxon signed-rank tests with Holm-Bonferroni correction across four families.",
        headers=["Comparison (A vs. B)", "Mean A ± Std A", "Mean B ± Std B", "Paired Δ", "W-stat", "Raw p", "Holm p"],
        rows=[
            ["Family 1: Label Efficiency - Mean Dice (m = 3)"],
            ["CineMo-Net (10%) vs. Sup. (10%)", "0.6786 ± 0.1491", "0.5807 ± 0.1780", "+0.0979", "1.0", "3.81×10^{-6}", "**7.63×10^{-6}**^{\\*}"],
            ["CineMo-Net (25%) vs. Sup. (25%)", "0.7316 ± 0.1256", "0.6608 ± 0.1589", "+0.0708", "0.0", "1.91×10^{-6}", "**5.72×10^{-6}**^{\\*}"],
            ["CineMo-Net (50%) vs. Sup. (50%)", "0.7547 ± 0.1298", "0.7293 ± 0.1247", "+0.0254", "22.0", "0.0010", "**0.0010**^{\\*}"],
            ["Family 1: Label Efficiency - Mean HD95 (mm, m = 3)"],
            ["CineMo-Net (10%) vs. Sup. (10%)", "32.52 ± 26.05", "50.78 ± 33.59", "-18.26", "24.0", "0.0014", "**0.0043**^{\\*}"],
            ["CineMo-Net (25%) vs. Sup. (25%)", "22.24 ± 20.04", "35.50 ± 27.60", "-13.26", "35.0", "0.0073", "**0.0146**^{\\*}"],
            ["CineMo-Net (50%) vs. Sup. (50%)", "17.62 ± 16.83", "22.74 ± 18.34", "-5.12", "47.0", "0.0296", "**0.0296**^{\\*}"],
            ["Family 2: Component Ablation (100% Labels) - Mean Dice (m = 4)"],
            ["+Motion vs. +SSL", "0.7723 ± 0.1177", "0.7898 ± 0.1043", "-0.0175", "43.0", "0.0192", "0.0769"],
            ["+Pseudo Raw vs. +Motion", "0.7868 ± 0.0978", "0.7723 ± 0.1177", "+0.0145", "46.0", "0.0266", "0.0799"],
            ["CineMo-Net vs. +Pseudo Raw", "0.8298 ± 0.0935", "0.7868 ± 0.0978", "+0.0037", "81.0", "0.3884", "0.4049"],
            ["Alt. SSL+Filt vs. CineMo-Net", "0.7941 ± 0.1064", "0.8298 ± 0.0935", "+0.0036", "70.0", "0.2024", "0.4049"],
            ["Family 2: Component Ablation (100% Labels) - Mean HD95 (mm, m = 4)"],
            ["+Motion vs. +SSL", "10.34 ± 11.67", "8.42 ± 10.88", "+1.92", "43.0", "0.0192", "**0.0385**^{\\*}"],
            ["+Pseudo Raw vs. +Motion", "9.19 ± 12.27", "10.34 ± 11.67", "-1.16", "65.0", "0.1429", "0.1429"],
            ["CineMo-Net vs. +Pseudo Raw", "3.26 ± 12.78", "9.19 ± 12.27", "+4.08", "17.0", "0.0004", "**0.0012**^{\\*}"],
            ["Alt. SSL+Filt vs. CineMo-Net", "7.17 ± 8.33", "3.26 ± 12.78", "-6.09", "8.0", "4.77×10^{-5}", "**0.0002**^{\\*}"],
            ["Family 3: Perturbation vs. Clean CineMo-Net - Mean Dice (m = 4)"],
            ["Noise (σ = 0.05) vs. Clean", "0.7814 ± 0.1037", "0.8298 ± 0.0935", "-0.0091", "57.0", "0.0759", "0.2276"],
            ["Noise (σ = 0.10) vs. Clean", "0.7785 ± 0.0943", "0.8298 ± 0.0935", "-0.0120", "49.0", "0.0362", "0.1449"],
            ["Scale (0.9×) vs. Clean", "0.7915 ± 0.0968", "0.8298 ± 0.0935", "+0.0010", "104.0", "0.9854", "1.0000"],
            ["Scale (1.1×) vs. Clean", "0.7885 ± 0.0931", "0.8298 ± 0.0935", "-0.0020", "89.0", "0.5706", "1.0000"],
            ["Family 3: Perturbation vs. Clean CineMo-Net - Mean HD95 (mm, m = 4)"],
            ["Noise (σ = 0.05) vs. Clean", "16.60 ± 21.07", "3.26 ± 12.78", "+3.34", "104.0", "0.9854", "1.0000"],
            ["Noise (σ = 0.10) vs. Clean", "13.73 ± 14.86", "3.26 ± 12.78", "+0.47", "84.0", "0.4524", "1.0000"],
            ["Scale (0.9×) vs. Clean", "12.47 ± 12.71", "3.26 ± 12.78", "-0.80", "92.0", "0.6477", "1.0000"],
            ["Scale (1.1×) vs. Clean", "13.94 ± 13.62", "3.26 ± 12.78", "+0.68", "64.0", "0.1327", "0.5309"],
            ["Family 4: CineMo-Net vs. Handoff Supervised - Mean Dice (m = 5)"],
            ["Clean: CineMo-Net vs. Sup.", "0.8298 ± 0.0935", "0.7692 ± 0.0888", "+0.0213", "21.0", "0.0009", "**0.0034**^{\\*}"],
            ["Noise (0.05): CineMo-Net vs. Sup.", "0.7814 ± 0.1037", "0.7692 ± 0.0919", "+0.0122", "41.0", "0.0153", "**0.0153**^{\\*}"],
            ["Noise (0.10): CineMo-Net vs. Sup.", "0.7785 ± 0.0943", "0.7516 ± 0.0948", "+0.0269", "25.0", "0.0017", "**0.0051**^{\\*}"],
            ["Scale (0.9×): CineMo-Net vs. Sup.", "0.7915 ± 0.0968", "0.7708 ± 0.0885", "+0.0207", "25.0", "0.0017", "**0.0051**^{\\*}"],
            ["Scale (1.1×): CineMo-Net vs. Sup.", "0.7885 ± 0.0931", "0.7685 ± 0.0907", "+0.0200", "15.0", "0.0003", "**0.0013**^{\\*}"],
            ["Family 4: CineMo-Net vs. Handoff Supervised - Mean HD95 (mm, m = 5)"],
            ["Clean: CineMo-Net vs. Sup.", "3.26 ± 12.78", "21.98 ± 16.96", "-8.72", "13.0", "0.0002", "**0.0005**^{\\*}"],
            ["Noise (0.05): CineMo-Net vs. Sup.", "16.60 ± 21.07", "20.32 ± 18.42", "-3.72", "38.0", "0.0107", "**0.0107**^{\\*}"],
            ["Noise (0.10): CineMo-Net vs. Sup.", "13.73 ± 14.86", "21.91 ± 19.66", "-8.18", "12.0", "0.0001", "**0.0005**^{\\*}"],
            ["Scale (0.9×): CineMo-Net vs. Sup.", "12.47 ± 12.71", "20.75 ± 15.90", "-8.28", "12.0", "0.0001", "**0.0005**^{\\*}"],
            ["Scale (1.1×): CineMo-Net vs. Sup.", "13.94 ± 13.62", "22.87 ± 18.01", "-8.93", "11.0", "0.0001", "**0.0005**^{\\*}"],
        ],
        col_widths_dxa=[2120, 1280, 1280, 780, 620, 900, 940],
        subheader_rows={0, 4, 8, 13, 18, 23, 28, 34},
        font_pt=7.8,
        note="Note: Bold Holm p values marked with * indicate statistical significance (p_Holm < 0.05). Negative HD95 Δ reflects lower boundary error in model A.",
    )

    w.add_h2("7.8", "Analysis of efficiency and failure modes")
    w.add_p(
        "Across all evaluated budgets, motion-guided self-supervision raises accuracy over purely supervised "
        "training, with the widest margins when annotations are scarce. At 10% labels (7 patients), the "
        "supervised U-Net drops to 0.5807 Mean Dice and 50.78 mm HD95 because training exposure across "
        "patient anatomies is limited. Masked pretraining, frozen-flow consistency, and confidence-filtered "
        "pseudo-labels bring Mean Dice up to 0.6786 (+16.9% relative) and lower HD95 by 18.26 mm, with "
        "significant gains continuing at 25% (+10.7%) and 50% (+3.5%). At 100% labels, CineMo-Net achieves "
        "0.8295 Mean Dice and 3.26 mm HD95, beating TransUNet (+0.0106 Mean Dice, 0.44 mm lower HD95) "
        "while running with 49× fewer parameters (2.01M vs. 98.40M), a 24.3 MB checkpoint instead of 1.18 GB, "
        "and 5.93 ms/slice Tesla T4 latency."
    )
    w.add_p(
        "Comparing CineMo-Net against MedSAM (ViT-B) also clarifies the role of domain-specific "
        "pretraining versus prompted general foundation models. Even when given oracle 3-box slice prompts at "
        "1024 × 1024 input resolution and a fine-tuned 4.06M-parameter mask decoder over its frozen 89.67M-parameter "
        "ViT-B encoder (93.74M total parameters, 375 MB checkpoint), MedSAM reaches 0.4897 Mean Dice "
        "(20.94 mm HD95) at 100% labels and takes 393.53 ± 4.19 ms/slice on Tesla T4, over 66× slower than "
        "CineMo-Net (5.93 ± 0.23 ms/slice). Adapting only the decoder head over a frozen ViT-B backbone "
        "does not match unprompted 256 × 256 encoders trained directly on cardiac cine contrast."
    )
    w.add_p(
        "Inspection of worst-performing test slices (Figure 7.7) reveals two recurring anatomical error "
        "modes. On basal valve-plane slices (`patient094` and `patient084`, slice 00), longitudinal systolic "
        "descent produces out-of-plane tissue motion and partial-volume blurring that in-plane 2D+t optical "
        "flow cannot capture. On extreme apical slices (`patient077`, slice 07), small contracting lumen cross "
        "sections weaken displacement estimates, causing missed chamber tips or minor peripheral false "
        "positives that inflate HD95."
    )
    w.add_figure(
        "7.7",
        "fig_failure_cases.png",
        "Lowest-Dice and highest-HD95 outlier slices from the 100%-label `seed42` run on the "
        "20-patient test set, marking false negatives (cyan) and false positives (red) at an extreme "
        "apex (`patient077`, slice 07) and basal valve planes (`patient094` and `patient084`, slice 00).",
        "Outlier failure cases at apical and basal short-axis slices.",
        width_in=5.1,
    )

    # -----------------------------------------------------------------------
    # CHAPTER 8: CONCLUSION AND SCOPE FOR FURTHER WORK + REFERENCES
    # -----------------------------------------------------------------------
    w = writer_for(7)
    w.add_chapter_heading(8, "CONCLUSION AND SCOPE FOR FURTHER WORK")

    w.add_h2("8.1", "Conclusion")
    w.add_p(
        "Decoupling masked-reconstruction and adjacent-frame self-supervised pretraining from standalone "
        "optical flow estimation allows a 2.01M-parameter 2D residual U-Net (`CineMo-Net`) to learn useful "
        "supervision from unannotated intermediate cardiac cine frames when labels are scarce. Paired "
        "Wilcoxon signed-rank tests with Holm-Bonferroni correction across the 20 unseen ACDC test patients "
        "confirm significant Dice gains and HD95 reductions at 10% (+16.9%), 25% (+10.7%), and 50% (+3.5%) "
        "label budgets, recovering over 90% of 100%-supervised U-Net Dice with one quarter of the labeled "
        "subjects and yielding largest relative improvements in RV and MYO compartments. With 100% labels, "
        "CineMo-Net attains 0.8295 Mean Dice and 3.26 mm HD95 at 5.93 ms/slice on Tesla T4, outperforming "
        "supervised convolutional, vision-transformer, and MedSAM (ViT-B) baselines."
    )

    w.add_h2("8.2", "Limitations and threats to validity")
    w.add_p(
        "Several practical constraints qualify these results. All training, validation, and testing relied on "
        "ACDC 2017 scans from Siemens 1.5T and 3.0T systems, so generalization across external hospitals' "
        "scanners and acquisition protocols remains untested. Processing 2D slices individually keeps test-time "
        "footprint at 2.01M parameters and 5.93 ms/slice, yet misses out-of-plane systolic descent across "
        "basal mitral and tricuspid valve planes."
    )
    w.add_p(
        "In earlier scripts where `medpy` was unavailable (such as the historical 100% supervised baseline "
        "run), fallback Euclidean distance transforms produced minor numerical HD95 offsets compared with "
        "canonical `medpy` runs without changing model rankings. In addition, the MedSAM "
        "baseline requires oracle 3-box slice prompts at 1024 × 1024 input resolution rather than unprompted "
        "256 × 256 inference, and combinatorial ablations omitting motion regularization with filtered "
        "pseudo-labels were run at 100% labels rather than across reduced 10% and 25% subsets due to "
        "compute quota limits."
    )

    w.add_h2("8.3", "Scope of further work")
    w.add_p(
        "Future extensions can extend optical flow estimation to 3D+t volumetric displacement fields to "
        "capture basal longitudinal descent and reduce slice 00 boundary error, test the pretrained encoder "
        "and multiplicative confidence gate across multi-vendor external cardiac MRI cohorts with varying "
        "field strengths and slice thicknesses, and run motion-free filtered pseudo-label ablations at 10% "
        "and 25% label budgets to isolate frozen-flow gains across scarce-label regimes."
    )

    # REFERENCES section inside Section 11 (matching template)
    citer.ensure_all_included()
    w.add_references_heading()
    for idx, key in enumerate(citer.order, start=1):
        w.add_bib_entry(idx, citer.bib[key])

    return tracker


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------

def main():
    if not TEMPLATE_PATH.exists():
        raise FileNotFoundError(f"Template not found: {TEMPLATE_PATH}")

    bib_entries = load_bib_entries(BIB_PATH)
    citer = CitationManager(bib_entries)

    # Copy template verbatim so crests, page geometry, styles, and headers/footers stay intact
    shutil.copy2(TEMPLATE_PATH, OUTPUT_PATH)
    doc = Document(str(OUTPUT_PATH))

    # Clear unused sample paragraphs inside TOC / LOT / LOF temporarily or let rebuild handle it;
    # first update front matter (cover, declaration, certificate, acknowledgment, abstract)
    update_front_matter(doc, citer)

    # Populate Chapters 1-8 and References (also estimates pagination)
    tracker = populate_all_chapters(doc, citer)

    # Update Contents, List of Tables, List of Figures using tracked headings/tables/figures
    rebuild_toc_lot_lof(doc, tracker)

    doc.save(str(OUTPUT_PATH))
    print(f"Generated {OUTPUT_PATH} ({OUTPUT_PATH.stat().st_size / 1024:.1f} KB)")
    print(f"References count: {len(citer.order)}")
    print(f"Tables count: {len(tracker.table_entries)}")
    print(f"Figures count: {len(tracker.figure_entries)}")


if __name__ == "__main__":
    main()
