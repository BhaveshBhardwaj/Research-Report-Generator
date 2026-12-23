"""Turn a report's Markdown into PDF and DOCX files."""

import io
import re
import unicodedata
from datetime import date
from pathlib import Path

import docx
from fpdf import FPDF
from fpdf.enums import XPos, YPos

FONTS = Path(__file__).parent.parent / "dejavu-sans"
SUBTITLE = "An AI-generated research report. Check it before relying on it."


def clean(text: str) -> str:
    """Drop control characters, which break the file formats, and keep accents intact."""
    text = unicodedata.normalize("NFC", text)
    return "".join(c for c in text if c in "\n\t" or unicodedata.category(c)[0] != "C")


def blocks(markdown: str) -> list[tuple[str, int, str]]:
    """Return `(kind, level, text)` blocks. Kinds: heading, bullet, number, text."""
    result: list[tuple[str, int, str]] = []
    paragraph: list[str] = []

    def flush() -> None:
        if paragraph:
            result.append(("text", 0, " ".join(paragraph)))
            paragraph.clear()

    for raw in clean(markdown).splitlines():
        line = raw.strip()
        if heading := re.match(r"(#{1,6})\s+(.*)", line):
            flush()
            result.append(("heading", len(heading[1]), heading[2].strip("# ")))
        elif bullet := re.match(r"[-*+]\s+(.*)", line):
            flush()
            result.append(("bullet", 0, bullet[1]))
        elif number := re.match(r"(\d+)[.)]\s+(.*)", line):
            flush()
            result.append(("number", int(number[1]), number[2]))
        elif not line or re.fullmatch(r"[-*_]{3,}", line):
            flush()
        elif line.startswith("|"):
            flush()
            if not re.fullmatch(r"[|\s:-]+", line):
                result.append(
                    ("text", 0, "  |  ".join(c.strip() for c in line.strip("|").split("|")))
                )
        else:
            paragraph.append(line)
    flush()
    return result


def spans(text: str) -> list[tuple[str, bool, bool]]:
    """Split inline Markdown into `(text, bold, italic)` runs."""
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", r"\1 (\2)", text)
    result = []
    for part in re.split(r"(\*\*.+?\*\*|(?<![\w*])\*[^*\s](?:[^*]*[^*\s])?\*(?![\w*]))", text):
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            result.append((part[2:-2], True, False))
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            result.append((part[1:-1], False, True))
        elif part:
            result.append((part, False, False))
    return result


class _Pdf(FPDF):
    def __init__(self, title: str):
        super().__init__()
        self.report_title = title
        for style, name in (
            ("", "DejaVuSans"),
            ("B", "DejaVuSans-Bold"),
            ("I", "DejaVuSans-Oblique"),
        ):
            self.add_font("DejaVu", style, str(FONTS / f"{name}.ttf"))
        self.set_auto_page_break(True, margin=22)
        self.set_title(title)

    def header(self) -> None:
        if self.page_no() > 1:
            self.set_font("DejaVu", "", 8)
            title = self.report_title
            self.cell(0, 8, title if len(title) < 90 else title[:87] + "...")
            self.ln(12)

    def footer(self) -> None:
        if self.page_no() > 1:
            self.set_y(-15)
            self.set_font("DejaVu", "", 8)
            self.cell(0, 8, str(self.page_no() - 1), align="C")

    def rich(self, text: str, size: float = 11) -> None:
        for part, bold, italic in spans(text):
            self.set_font("DejaVu", "B" if bold else "I" if italic else "", size)
            self.write(6, part)
        self.ln(8)

    def line_of(self, text: str, height: float, align: str = "L") -> None:
        self.multi_cell(0, height, text, align=align, new_x=XPos.LMARGIN, new_y=YPos.NEXT)


def to_pdf(title: str, markdown: str) -> bytes:
    title = clean(title)
    pdf = _Pdf(title)
    pdf.add_page()
    pdf.ln(70)
    pdf.set_font("DejaVu", "B", 24)
    pdf.line_of(title, 12, "C")
    pdf.ln(8)
    pdf.set_font("DejaVu", "", 11)
    pdf.line_of(SUBTITLE, 7, "C")
    pdf.line_of(date.today().isoformat(), 7, "C")
    pdf.add_page()
    for kind, level, text in blocks(markdown):
        if kind == "heading" and level == 1:
            continue  # already on the title page
        if kind == "heading":
            if pdf.get_y() > pdf.h - 50:
                pdf.add_page()
            pdf.ln(4)
            pdf.set_font("DejaVu", "B", 15 if level == 2 else 12)
            pdf.line_of("".join(part for part, _, _ in spans(text)), 8)
            pdf.ln(2)
        elif kind == "bullet":
            pdf.rich(f"\u2022 {text}")
        elif kind == "number":
            pdf.rich(f"{level}. {text}")
        else:
            pdf.rich(text)
    return bytes(pdf.output())


def to_docx(title: str, markdown: str) -> bytes:
    document = docx.Document()
    document.add_heading(clean(title), level=0)
    document.add_paragraph(SUBTITLE)
    for kind, level, text in blocks(markdown):
        if kind == "heading":
            if level > 1:
                plain = "".join(part for part, _, _ in spans(text))
                document.add_heading(plain, level=min(level - 1, 9))
            continue
        paragraph = document.add_paragraph(style="List Bullet" if kind == "bullet" else None)
        if kind == "number":
            text = f"{level}. {text}"
        for part, bold, italic in spans(text):
            run = paragraph.add_run(part)
            run.bold, run.italic = bold or None, italic or None
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()
