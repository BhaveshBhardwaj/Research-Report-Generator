import html as html_lib
import io
import re
import time

from core.utils import deep_clean_text, strip_inline_markdown


def _format_inline_html(text):
    """Escapes HTML and converts inline markdown (**bold**, *italic*, `code`) to HTML tags."""
    escaped = html_lib.escape(text)
    escaped = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', escaped)
    escaped = re.sub(r'\*(.+?)\*', r'<em>\1</em>', escaped)
    escaped = re.sub(r'`(.+?)`', r'<code>\1</code>', escaped)
    return escaped


def create_download_html(report_content, topic="AI Research Report"):
    """Generates a standalone styled HTML document from the markdown report."""
    safe_topic = html_lib.escape(topic or "AI Research Report")
    body_lines = re.sub(r'^#.*?\n+', '', report_content or "", count=1).strip().splitlines()
    html_parts = []
    in_ul = False
    in_ol = False

    def close_lists():
        nonlocal in_ul, in_ol
        if in_ul:
            html_parts.append("</ul>")
            in_ul = False
        if in_ol:
            html_parts.append("</ol>")
            in_ol = False

    for raw_line in body_lines:
        line = raw_line.strip()
        if not line:
            close_lists()
            continue
        if line.startswith('#### '):
            close_lists()
            html_parts.append(f"<h4>{_format_inline_html(line[5:])}</h4>")
        elif line.startswith('### '):
            close_lists()
            html_parts.append(f"<h3>{_format_inline_html(line[4:])}</h3>")
        elif line.startswith('## '):
            close_lists()
            html_parts.append(f"<h2>{_format_inline_html(line[3:])}</h2>")
        elif re.match(r'^[-*]\s+', line):
            if in_ol:
                html_parts.append("</ol>")
                in_ol = False
            if not in_ul:
                html_parts.append("<ul>")
                in_ul = True
            item = re.sub(r'^[-*]\s+', '', line)
            html_parts.append(f"<li>{_format_inline_html(item)}</li>")
        elif re.match(r'^\d+[.)]\s+', line):
            if in_ul:
                html_parts.append("</ul>")
                in_ul = False
            if not in_ol:
                html_parts.append("<ol>")
                in_ol = True
            item = re.sub(r'^\d+[.)]\s+', '', line)
            html_parts.append(f"<li>{_format_inline_html(item)}</li>")
        else:
            close_lists()
            html_parts.append(f"<p>{_format_inline_html(line)}</p>")

    close_lists()
    body_html = "\n".join(html_parts)
    doc_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{safe_topic}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; max-width: 860px; margin: 40px auto; padding: 0 24px; line-height: 1.7; color: #1f2937; background: #ffffff; }}
    h1 {{ font-size: 2.1rem; border-bottom: 2px solid #e5e7eb; padding-bottom: 12px; color: #111827; }}
    h2 {{ font-size: 1.5rem; margin-top: 2rem; color: #1e3a8a; }}
    h3 {{ font-size: 1.2rem; margin-top: 1.4rem; color: #374151; }}
    p {{ margin: 0.75rem 0; }}
    ul, ol {{ padding-left: 1.5rem; margin: 0.75rem 0; }}
    code {{ background: #f3f4f6; padding: 2px 6px; border-radius: 4px; font-size: 0.9em; }}
    .meta {{ color: #6b7280; font-size: 0.9rem; margin-bottom: 2rem; }}
  </style>
</head>
<body>
  <h1>{safe_topic}</h1>
  <div class="meta">AI-Generated Research Report &middot; {time.strftime('%Y-%m-%d')}</div>
  {body_html}
</body>
</html>"""
    return doc_html.encode("utf-8")


def create_download_pdf(report_content, topic="AI Research Report", on_error=None):
    """
    Generates a well-formatted, Unicode-aware PDF with a title page, TOC page,
    headers, footers, headings, lists, and proper page breaks.
    """
    from fpdf import FPDF

    class PDF(FPDF):
        def __init__(self, font_family='DejaVu', report_topic=""):
            super().__init__()
            self.font_family = font_family
            self.report_topic = report_topic

        def header(self):
            if self.page_no() == 1:
                return
            self.set_font(self.font_family, '', 9)
            self.cell(0, 10, self.report_topic, 0, 0, 'L')
            self.ln(10)

        def footer(self):
            if self.page_no() == 1:
                return
            self.set_y(-15)
            self.set_font(self.font_family, 'I', 8)
            self.cell(0, 10, f'Page {self.page_no() - 1}', 0, 0, 'C')

    cleaned_topic = deep_clean_text(topic)
    pdf = PDF(report_topic=cleaned_topic)

    try:
        pdf.add_font('DejaVu', '', 'dejavu-sans/DejaVuSans.ttf', uni=True)
        pdf.add_font('DejaVu', 'B', 'dejavu-sans/DejaVuSans-Bold.ttf', uni=True)
        pdf.add_font('DejaVu', 'I', 'dejavu-sans/DejaVuSans-Oblique.ttf', uni=True)
    except RuntimeError:
        if on_error:
            on_error("CRITICAL: DejaVu font files not found. Please ensure 'dejavu-sans' folder exists with the required .ttf files.")
        return None

    pdf.add_page()
    pdf.set_font('DejaVu', 'B', 24)
    pdf.ln(60)
    pdf.multi_cell(0, 15, cleaned_topic, 0, 'C')
    pdf.ln(10)
    pdf.set_font('DejaVu', '', 14)
    pdf.multi_cell(0, 10, "An AI-Generated Research Analysis", 0, 'C')
    pdf.set_y(-30)
    pdf.set_font('DejaVu', '', 10)
    pdf.multi_cell(0, 10, f"Generated on: {time.strftime('%Y-%m-%d')}", 0, 'C')

    headings = [deep_clean_text(strip_inline_markdown(h)) for h in re.findall(r'^##\s+(.+)$', report_content, re.MULTILINE)]
    if headings:
        pdf.add_page()
        pdf.set_font('DejaVu', 'B', 18)
        pdf.multi_cell(0, 10, "Table of Contents", 0, 'L')
        pdf.ln(6)
        pdf.set_font('DejaVu', '', 11)
        for h in headings:
            pdf.multi_cell(0, 7, f"• {h}", 0, 'L')
            pdf.ln(1)

    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=25)

    report_body = re.sub(r'^#.*?\n+', '', report_content, count=1).strip()
    for raw_line in report_body.splitlines():
        line = raw_line.strip()
        if not line:
            pdf.ln(3)
            continue
        cleaned = deep_clean_text(line)

        if cleaned.startswith('#### '):
            pdf.ln(3)
            pdf.set_font('DejaVu', 'B', 12)
            pdf.multi_cell(0, 7, strip_inline_markdown(cleaned[5:]), 0, 'L')
            pdf.ln(1)
        elif cleaned.startswith('### '):
            pdf.ln(5)
            pdf.set_font('DejaVu', 'B', 14)
            pdf.multi_cell(0, 7, strip_inline_markdown(cleaned[4:]), 0, 'L')
            pdf.ln(2)
        elif cleaned.startswith('## '):
            if pdf.get_y() > (297 - 50):
                pdf.add_page()
            pdf.ln(7)
            pdf.set_font('DejaVu', 'B', 16)
            pdf.multi_cell(0, 8, strip_inline_markdown(cleaned[3:]), 0, 'L')
            pdf.ln(3)
        elif re.match(r'^[-*]\s+', cleaned):
            bullet_text = strip_inline_markdown(re.sub(r'^[-*]\s+', '', cleaned))
            pdf.set_font('DejaVu', '', 11)
            pdf.multi_cell(0, 6.5, f"  •  {bullet_text}", 0, 'L')
        elif re.match(r'^\d+[.)]\s+', cleaned):
            pdf.set_font('DejaVu', '', 11)
            pdf.multi_cell(0, 6.5, f"  {strip_inline_markdown(cleaned)}", 0, 'L')
        else:
            pdf.set_font('DejaVu', '', 11)
            pdf.multi_cell(0, 6.5, strip_inline_markdown(cleaned), 0, 'L')

    return bytes(pdf.output())


def add_formatted_runs(paragraph, text):
    """Adds runs with bold/italic formatting parsed from inline markdown to a python-docx paragraph."""
    tokens = re.split(r'(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)', text)
    for token in tokens:
        if not token:
            continue
        if token.startswith('**') and token.endswith('**') and len(token) > 4:
            run = paragraph.add_run(token[2:-2])
            run.bold = True
        elif token.startswith('*') and token.endswith('*') and len(token) > 2:
            run = paragraph.add_run(token[1:-1])
            run.italic = True
        elif token.startswith('`') and token.endswith('`') and len(token) > 2:
            run = paragraph.add_run(token[1:-1])
            run.font.name = 'Courier New'
        else:
            paragraph.add_run(token)


def create_download_docx(report_content, topic="AI Research Report"):
    """
    Generates a styled .docx file from the markdown report string and returns its bytes.
    Supports headings (H2-H4), bullet/numbered lists, and inline bold/italic formatting.
    """
    import docx

    document = docx.Document()
    cleaned_topic = deep_clean_text(topic)

    document.add_heading(cleaned_topic, level=0)
    subtitle = document.add_paragraph(f"An AI-Generated Research Analysis — Generated on {time.strftime('%Y-%m-%d')}")
    subtitle.runs[0].italic = True

    headings = [deep_clean_text(strip_inline_markdown(h)) for h in re.findall(r'^##\s+(.+)$', report_content, re.MULTILINE)]
    if headings:
        document.add_heading("Table of Contents", level=1)
        for h in headings:
            document.add_paragraph(h, style='List Bullet')
        document.add_page_break()

    report_body = re.sub(r'^#.*?\n+', '', report_content, count=1).strip()
    for raw_line in report_body.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        cleaned = deep_clean_text(line)

        if cleaned.startswith('#### '):
            document.add_heading(strip_inline_markdown(cleaned[5:]), level=4)
        elif cleaned.startswith('### '):
            document.add_heading(strip_inline_markdown(cleaned[4:]), level=3)
        elif cleaned.startswith('## '):
            document.add_heading(strip_inline_markdown(cleaned[3:]), level=2)
        elif re.match(r'^[-*]\s+', cleaned):
            p = document.add_paragraph(style='List Bullet')
            add_formatted_runs(p, re.sub(r'^[-*]\s+', '', cleaned))
        elif re.match(r'^\d+[.)]\s+', cleaned):
            p = document.add_paragraph(style='List Number')
            add_formatted_runs(p, re.sub(r'^\d+[.)]\s+', '', cleaned))
        else:
            p = document.add_paragraph()
            add_formatted_runs(p, cleaned)

    buffer = io.BytesIO()
    document.save(buffer)
    buffer.seek(0)
    return buffer.getvalue()
