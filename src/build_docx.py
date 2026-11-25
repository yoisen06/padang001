"""Build report/report.docx from report/report.md with a cover page and report formatting.

Formatting: A4, 2.54 cm margins, Times New Roman 12 pt, 1.5 line spacing, page numbers in the
footer (not on the cover), bordered tables, figures scaled to the text width.

Usage: python src/build_docx.py
"""
import tempfile
from pathlib import Path

import pypandoc
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "report"
FONT = "Times New Roman"
TEAM = [("Muhammad Fatih Rizki Herianto", "2802539135"),
        ("Winsen Cristiano Sun", "2802402483"),
        ("Raihan Satya Natha Hamzah", "2802468113")]
COVER_FIELDS = [("Class", "[isi di sini]"), ("Lecturer", "[isi di sini]"), ("Submission date", "[isi di sini]")]


def set_font(style_or_run, name=FONT, size=None, bold=None, color=None):
    font = style_or_run.font
    font.name = name
    rpr = style_or_run.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(attr), name)
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        rfonts.attrib.pop(qn(attr), None)
    if size is not None:
        font.size = Pt(size)
    if bold is not None:
        font.bold = bold
    if color is not None:
        font.color.rgb = color


def style_document(doc):
    styles = {s.name: s for s in doc.styles}
    normal = styles["Normal"]
    set_font(normal, size=12)
    normal.paragraph_format.line_spacing = 1.5
    for name in ("Body Text", "First Paragraph", "Compact", "Block Text", "Image Caption", "Table Caption",
                 "Caption", "Title", "Subtitle"):
        if name in styles:
            set_font(styles[name])
            styles[name].paragraph_format.line_spacing = 1.5
    for level, size in ((1, 16), (2, 14), (3, 12), (4, 12)):
        name = f"Heading {level}"
        if name in styles:
            set_font(styles[name], size=size, bold=True, color=RGBColor(0, 0, 0))
            styles[name].paragraph_format.space_before = Pt(12)
            styles[name].paragraph_format.space_after = Pt(6)
    if "Source Code" in styles:
        styles["Source Code"].paragraph_format.line_spacing = 1.0
    if "Verbatim Char" in styles:
        set_font(styles["Verbatim Char"], name="Consolas", size=9)
    if "Hyperlink" in styles:
        styles["Hyperlink"].font.color.rgb = RGBColor(0x1F, 0x4E, 0x99)


def set_page(doc):
    for section in doc.sections:
        section.page_width, section.page_height = Cm(21), Cm(29.7)
        for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
            setattr(section, side, Cm(2.54))
        section.different_first_page_header_footer = True  # no page number on the cover
        footer = section.footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = footer.add_run()
        for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
            if kind:
                el = OxmlElement("w:fldChar")
                el.set(qn("w:fldCharType"), kind)
            else:
                el = OxmlElement("w:instrText")
                el.set(qn("xml:space"), "preserve")
                el.text = text
            run._r.append(el)
        set_font(run, size=11)


def border_table(table):
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:color"), "808080")
        borders.append(el)
    tbl_pr.append(borders)


def style_tables(doc):
    for table in doc.tables:
        border_table(table)
        for row in table.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.line_spacing = 1.0
                    p.paragraph_format.space_after = Pt(1)
                    for run in p.runs:
                        if run.style is None or run.style.name != "Verbatim Char":
                            run.font.size = Pt(10)


def fit_images(doc):
    section = doc.sections[0]
    max_width = section.page_width - section.left_margin - section.right_margin
    for shape in doc.inline_shapes:
        if shape.width > max_width:
            ratio = max_width / shape.width
            shape.width = int(shape.width * ratio)
            shape.height = int(shape.height * ratio)


def add_cover(doc, title):
    first = doc.paragraphs[0]

    def line(text="", size=12, bold=False, space_after=6, italic=False):
        p = first.insert_paragraph_before()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.line_spacing = 1.15
        if text:
            run = p.add_run(text)
            set_font(run, size=size, bold=bold)
            run.italic = italic
        return p

    logo = line(space_after=24)
    logo.add_run().add_picture(str(REPORT / "binus_logo.png"), width=Cm(7))
    line("ASSESSMENT OF LEARNING", size=14, bold=True, space_after=2)
    line("Operating Systems", size=13, space_after=30)
    line(title, size=18, bold=True, space_after=12)
    line("Topic: (c) Concurrency", size=13, italic=True, space_after=36)
    line("Prepared by:", size=12, bold=True, space_after=6)

    table = doc.add_table(rows=1 + len(TEAM), cols=2)
    table.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for c, text in enumerate(("Name", "Student ID")):
        cell = table.rows[0].cells[c]
        set_font(cell.paragraphs[0].add_run(text), size=12, bold=True)
    for r, (name, nim) in enumerate(TEAM, start=1):
        set_font(table.rows[r].cells[0].paragraphs[0].add_run(name), size=12)
        set_font(table.rows[r].cells[1].paragraphs[0].add_run(nim), size=12)
    for row in table.rows:
        row.cells[0].width, row.cells[1].width = Cm(8.5), Cm(4)
        for cell in row.cells:
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    border_table(table)
    first._p.addprevious(table._tbl)

    line(space_after=30)
    for label, value in COVER_FIELDS:
        p = line(space_after=2)
        set_font(p.add_run(f"{label}: "), size=12, bold=True)
        set_font(p.add_run(value), size=12)
    line(space_after=40)
    line("BINUS University", size=14, bold=True, space_after=2)
    end = line("2026", size=12)
    end.add_run().add_break(WD_BREAK.PAGE)


def break_before(doc, heading_text):
    for p in doc.paragraphs:
        if p.style.name.startswith("Heading") and p.text.strip().startswith(heading_text):
            p.paragraph_format.page_break_before = True
            return


def main():
    text = (REPORT / "report.md").read_text(encoding="utf-8")
    title = text.splitlines()[0].lstrip("# ").strip()
    body = text[text.index("## Table of Contents"):]  # the cover replaces the Markdown header
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw.docx"
        pypandoc.convert_text(body, "docx", format="markdown+gfm_auto_identifiers", outputfile=str(raw),
                              extra_args=[f"--resource-path={REPORT}"])
        doc = Document(str(raw))
    style_document(doc)
    set_page(doc)
    style_tables(doc)  # before the cover so the cover table keeps its own size
    fit_images(doc)
    add_cover(doc, title)
    for heading in ("1. Background", "5. Case Study", "7. References"):
        break_before(doc, heading)
    out = REPORT / "report.docx"
    doc.save(str(out))
    print(out, f"{len(doc.inline_shapes)} images, {len(doc.tables)} tables")


if __name__ == "__main__":
    main()
