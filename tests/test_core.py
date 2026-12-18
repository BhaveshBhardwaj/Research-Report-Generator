from types import SimpleNamespace

from core.exporters import create_download_html
from core.utils import (
    assemble_report_markdown,
    compute_report_stats,
    deep_clean_text,
    format_section_sources,
    parse_toc_sections,
    slugify_filename,
    strip_inline_markdown,
)


def test_deep_clean_text_removes_control_chars():
    assert deep_clean_text("Hello\x00 World\x07!") == "Hello World!"
    assert deep_clean_text(None) == ""


def test_strip_inline_markdown():
    text = "This is **bold**, *italic*, and `code`."
    assert strip_inline_markdown(text) == "This is bold, italic, and code."


def test_slugify_filename():
    assert slugify_filename("The Future of Renewable Energy!", "pdf") == "the_future_of_renewable_energy.pdf"
    assert slugify_filename("", "md") == "research_report.md"


def test_parse_toc_sections_mixed_formats():
    toc = """
    Table of Contents
    1. **Executive Summary**
    2. Market Trends
    - Key Drivers
    ## 3. Conclusion
    """
    sections = parse_toc_sections(toc)
    assert sections == [
        "1. Executive Summary",
        "2. Market Trends",
        "Key Drivers",
        "3. Conclusion",
    ]


def test_format_section_sources_deduplicates():
    docs = [
        SimpleNamespace(metadata={"source": "a.pdf", "page": 1}, page_content="First chunk"),
        SimpleNamespace(metadata={"source": "a.pdf", "page": 1}, page_content="Duplicate page"),
        SimpleNamespace(metadata={"source": "b.pdf", "page": 3}, page_content="Second file"),
    ]
    sources = format_section_sources(docs)
    assert len(sources) == 2
    assert sources[0]["source"] == "a.pdf"
    assert sources[1]["page"] == 3


def test_assemble_report_markdown_with_references():
    sections = [
        {
            "title": "1. Intro",
            "content": "Body text.",
            "sources": [{"source": "paper.pdf", "page": 2, "snippet": "..."}],
        }
    ]
    md = assemble_report_markdown("Solar Power", sections, is_rag_mode=True)
    assert "# Solar Power" in md
    assert "*Sources: paper.pdf (p. 2)*" in md
    assert "## References" in md
    assert "1. **paper.pdf** — Pages: 2" in md


def test_compute_report_stats():
    stats = compute_report_stats("word " * 400, sections_count=4)
    assert stats["words"] == 400
    assert stats["est_pages"] == 1.0
    assert stats["reading_mins"] == 2
    assert stats["sections"] == 4


def test_create_download_html():
    md = "# My Report\n\n## 1. Overview\n\nSome **bold** text.\n\n- Item A\n- Item B"
    html_bytes = create_download_html(md, topic="My <Report>")
    html_str = html_bytes.decode("utf-8")
    assert "<title>My &lt;Report&gt;</title>" in html_str
    assert "<h2>1. Overview</h2>" in html_str
    assert "<strong>bold</strong>" in html_str
    assert "<ul>" in html_str and "<li>Item A</li>" in html_str
