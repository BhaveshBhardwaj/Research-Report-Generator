import re
import unicodedata


def deep_clean_text(text):
    """
    Performs a deep cleaning of the text to remove all non-printable and problematic
    Unicode characters that can cause crashes in PDF generation libraries.
    """
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize('NFKD', text)
    cleaned_chars = []
    for char in text:
        category = unicodedata.category(char)
        if category.startswith(('L', 'N', 'P', 'S', 'Z')):
            cleaned_chars.append(char)
    return "".join(cleaned_chars)


def strip_inline_markdown(text):
    """Removes inline markdown markers (**bold**, *italic*, `code`) for plain-text PDF rendering."""
    text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
    text = re.sub(r'\*(.+?)\*', r'\1', text)
    text = re.sub(r'`(.+?)`', r'\1', text)
    return text


def slugify_filename(topic, ext):
    """Builds a safe download filename from a report topic."""
    slug = re.sub(r'[^a-zA-Z0-9]+', '_', (topic or "research_report").strip().lower()).strip('_')
    slug = slug[:60] or "research_report"
    return f"{slug}.{ext.lstrip('.')}"


def parse_toc_sections(toc_text):
    """
    Extracts clean section titles from an LLM-generated Table of Contents.
    Supports numbered lists, markdown headings, and bullet points.
    """
    if not toc_text or not isinstance(toc_text, str):
        return []
    sections = []
    seen = set()
    for raw_line in toc_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if re.match(r'^(#*\s*)?(table of contents|outline|contents)\s*:?$', line, re.IGNORECASE):
            continue
        is_structured = bool(
            re.match(r'^(?:\d+(?:\.\d+)*[.)]|[IVXivx]+[.)]|#{1,4}\s+|[-*•]\s+)', line)
        )
        if not is_structured:
            continue
        cleaned = re.sub(r'^(?:#{1,4}\s+|[-*•]\s+)', '', line)
        cleaned = re.sub(r'^\*{1,2}(.*?)\*{1,2}$', r'\1', cleaned).strip()
        cleaned = re.sub(r'\*{1,2}', '', cleaned).strip()
        if len(cleaned) > 2 and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            sections.append(cleaned)
    if not sections:
        sections = [
            line.strip() for line in toc_text.splitlines()
            if len(line.strip()) > 5
        ]
    return sections


def format_section_sources(context_docs):
    """Extracts deduplicated source citations and snippets from retrieved Documents."""
    sources = []
    seen = set()
    for doc in context_docs or []:
        meta = getattr(doc, "metadata", {}) or {}
        src = meta.get("source", "Unknown")
        page = meta.get("page", 1)
        key = (src, page)
        snippet = (getattr(doc, "page_content", "") or "").strip().replace("\n", " ")
        if key not in seen:
            seen.add(key)
            sources.append({"source": src, "page": page, "snippet": snippet[:280]})
    return sources


def assemble_report_markdown(topic, report_sections, is_rag_mode=False):
    """Assembles the full Markdown report from sections and optional RAG references."""
    header = f"# {topic}" if is_rag_mode else f"# Your In-Depth Research Report: {topic}"
    body_parts = []
    all_refs = {}
    for sec in report_sections:
        sec_text = f"## {sec['title']}\n\n{sec['content']}"
        sec_sources = sec.get("sources") or []
        if sec_sources:
            cite_labels = [f"{s['source']} (p. {s['page']})" for s in sec_sources]
            sec_text += "\n\n*Sources: " + ", ".join(cite_labels) + "*"
            for s in sec_sources:
                all_refs.setdefault(s["source"], set()).add(s["page"])
        body_parts.append(sec_text)

    if all_refs:
        ref_lines = ["## References", ""]
        for idx, (src, pages) in enumerate(sorted(all_refs.items()), start=1):
            sorted_pages = ", ".join(str(p) for p in sorted(pages))
            ref_lines.append(f"{idx}. **{src}** — Pages: {sorted_pages}")
        body_parts.append("\n".join(ref_lines))

    return f"{header}\n\n" + "\n\n".join(body_parts)


def compute_report_stats(report_text, sections_count=0):
    """Computes word count, estimated page count (~400 words/page), and reading time."""
    words = len(re.findall(r'\b\w+\b', report_text or ""))
    est_pages = max(1, round(words / 400, 1)) if words else 0
    reading_mins = max(1, round(words / 200)) if words else 0
    return {
        "words": words,
        "est_pages": est_pages,
        "reading_mins": reading_mins,
        "sections": sections_count,
    }
