import io
import re
from pathlib import Path

import docx
import numpy as np
import pymupdf
import pytesseract
import pytest
from streamlit.testing.v1 import AppTest

from report_bot import documents
from report_bot.documents import Passage, read_pdfs, split_text
from report_bot.export import blocks, spans, to_docx, to_pdf
from report_bot.retrieval import PassageIndex
from report_bot.writer import parse_outline, write_report

WORDS = ["solar", "wind", "battery"]


def embed(texts):
    return np.array([[t.lower().count(w) + 0.01 for w in WORDS] for t in texts])


def make_pdf(*pages):
    document = pymupdf.open()
    for text in pages:
        document.new_page().insert_text((72, 72), text)
    return document.tobytes()


def test_split_covers_all_text_with_overlap():
    text = " ".join(f"word{i}" for i in range(500))
    chunks = split_text(text)
    assert all(len(chunk) <= 1000 for chunk in chunks)
    assert set(re.findall(r"word\d+\b", " ".join(chunks))) >= set(text.split())
    assert split_text("x" * 2500)[-1].endswith("x")
    assert split_text("  ") == []


def test_pdfs_keep_page_numbers_and_report_bad_files():
    good = make_pdf("Solar power", "Wind power")
    result = read_pdfs([("a.pdf", good), ("bad.pdf", b"nope"), ("blank.pdf", make_pdf(""))])
    assert [p.source for p in result.passages] == ["a.pdf, page 1", "a.pdf, page 2"]
    assert len(result.warnings) == 2


def test_missing_tesseract_is_reported_once(monkeypatch):
    def missing(*args):
        raise pytesseract.TesseractNotFoundError

    monkeypatch.setattr(documents, "_page_ocr", missing)
    result = read_pdfs([("a.pdf", make_pdf("One", "Two"))])
    assert len(result.passages) == 2
    assert result.warnings == ["Tesseract is not installed, so text inside images was not read."]


def test_search_is_relevant_and_avoids_repeats():
    texts = ["solar solar", "solar solar", "solar wind", "battery"]
    index = PassageIndex([Passage(t, str(i)) for i, t in enumerate(texts)], embed)
    assert [p.source for p in index.search("solar", count=2)] == ["0", "2"]
    assert len(index.search("solar", count=99)) == 3


@pytest.mark.parametrize(
    "text",
    [
        "Intro\nCosts",
        "1. Intro\n2. Costs",
        "Table of Contents\n- **Intro**\n- Costs",
        "## Intro\n1.1 Costs",
    ],
)
def test_outline_formats(text):
    assert parse_outline(text, 5) == ["Intro", "Costs"]


def test_outline_keeps_titles_that_start_with_a_number():
    assert parse_outline("2030 targets", 5) == ["2030 targets"]


def test_report_cites_numbered_sources():
    index = PassageIndex(
        [Passage("solar", "a.pdf, page 1"), Passage("wind", "b.pdf, page 9")], embed
    )
    calls = []

    def ask(system, user):
        calls.append((system, user))
        return "Solar\nWind" if len(calls) == 1 else "Body [1]"

    markdown = write_report(ask, "Energy {2030}", 2, "Use {braces}", index).markdown()
    assert "only the numbered passages" in calls[1][0]
    assert "[1] solar" in calls[1][1]
    assert markdown.startswith("# Energy {2030}\n\n## Solar\n\nBody [1]")
    assert "1. a.pdf, page 1\n2. b.pdf, page 9" in markdown


def test_empty_outline_is_an_error():
    with pytest.raises(ValueError, match="outline"):
        write_report(lambda system, user: " ", "T", 1)


def test_markdown_parsing():
    assert blocks("## A\ntwo\nlines\n\n- b\n3. c") == [
        ("heading", 2, "A"),
        ("text", 0, "two lines"),
        ("bullet", 0, "b"),
        ("number", 3, "c"),
    ]
    assert spans("a **b** *c* 2 * 3") == [
        ("a ", False, False),
        ("b", True, False),
        (" ", False, False),
        ("c", False, True),
        (" 2 * 3", False, False),
    ]


def test_exports_contain_the_text():
    markdown = (
        "# T\n\n## Résumé\n\nCost is **high** \x07 in Zürich.\n\n- Point\n\n" + "word " * 2000
    )
    pdf = pymupdf.open(stream=to_pdf("Tïtle", markdown), filetype="pdf")
    text = "".join(page.get_text() for page in pdf)
    assert pdf.page_count > 3
    assert all(expected in text for expected in ["Tïtle", "Résumé", "Zürich", "Point"])
    assert "**" not in text
    document = docx.Document(io.BytesIO(to_docx("Tïtle", markdown)))
    assert "Cost is high  in Zürich." in [p.text for p in document.paragraphs]


def test_app_checks_input(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    path = str(Path(__file__).parent.parent / "app.py")
    app = AppTest.from_file(path, default_timeout=60).run()
    app.button[0].click().run()
    assert not app.exception
    assert "topic" in app.error[0].value
