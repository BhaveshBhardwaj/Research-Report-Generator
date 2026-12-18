import streamlit as st
import os
import time
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain.chains.retrieval import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
import re
import fitz  # PyMuPDF
from PIL import Image
import pytesseract
import io
from fpdf import FPDF
import unicodedata
import docx
import html as html_lib
from dotenv import load_dotenv

try:
    from langchain_core.documents import Document
except ImportError:
    from langchain.schema import Document

load_dotenv()

AVAILABLE_MODELS = [
    "meta-llama/llama-4-maverick-17b-128e-instruct",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "qwen/qwen3-32b",
    "Custom...",
]

REPORT_TONES = {
    "Academic / Research": "Write in a formal, objective academic style with rigorous analysis and clear structure.",
    "Executive Summary": "Write in a concise, decision-oriented executive style highlighting key takeaways and business impact.",
    "Technical Deep-Dive": "Write in a detailed technical style covering architecture, mechanisms, trade-offs, and implementation details.",
    "Market Analysis": "Write in an analytical market-research style focusing on trends, competitive landscape, and data-backed insights.",
}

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

class PDF(FPDF):
    def __init__(self, font_family='DejaVu', topic=""):
        super().__init__()
        self.font_family = font_family
        self.topic = topic

    def header(self):
        if self.page_no() == 1:
            return
        self.set_font(self.font_family, '', 9)
        self.cell(0, 10, self.topic, 0, 0, 'L')
        self.ln(10)

    def footer(self):
        if self.page_no() == 1:
            return
        self.set_y(-15)
        self.set_font(self.font_family, 'I', 8)
        self.cell(0, 10, f'Page {self.page_no() - 1}', 0, 0, 'C')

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

def create_download_pdf(report_content, topic="AI Research Report"):
    """
    Generates a well-formatted, Unicode-aware PDF with a title page, TOC page,
    headers, footers, headings, lists, and proper page breaks.
    """
    cleaned_topic = deep_clean_text(topic)
    pdf = PDF(topic=cleaned_topic)
    
    try:
        pdf.add_font('DejaVu', '', 'dejavu-sans/DejaVuSans.ttf', uni=True)
        pdf.add_font('DejaVu', 'B', 'dejavu-sans/DejaVuSans-Bold.ttf', uni=True)
        pdf.add_font('DejaVu', 'I', 'dejavu-sans/DejaVuSans-Oblique.ttf', uni=True)
    except RuntimeError:
        st.error("CRITICAL: DejaVu font files not found. Please ensure 'dejavu-sans' folder exists with the required .ttf files.")
        return None

    # Title page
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

    # Table of Contents page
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
    lines = report_body.splitlines()

    for raw_line in lines:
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

def create_download_docx(report_content, topic="AI Research Report"):
    """
    Generates a styled .docx file from the markdown report string and returns its bytes.
    Supports headings (H2-H4), bullet/numbered lists, and inline bold/italic formatting.
    """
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

def is_tesseract_available():
    """Returns True if the Tesseract OCR binary is accessible."""
    try:
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False

def process_documents(uploaded_files, enable_ocr=True):
    """
    Extracts text from PDF, DOCX, TXT, and MD files into chunked LangChain Documents
    preserving source filename and page number metadata.
    """
    if not uploaded_files:
        return []

    ocr_active = enable_ocr and is_tesseract_available()
    if enable_ocr and not ocr_active:
        st.warning("Tesseract OCR binary not found on PATH. Continuing with native text extraction only.")

    raw_docs = []
    status_label = "Extracting text and performing OCR on images..." if ocr_active else "Extracting text from documents..."
    st.write(status_label)
    progress_bar = st.progress(0)

    for i, uploaded_file in enumerate(uploaded_files):
        filename = uploaded_file.name
        ext = os.path.splitext(filename)[1].lower()
        try:
            file_bytes = uploaded_file.read()
            if ext == ".pdf":
                doc = fitz.open(stream=file_bytes, filetype="pdf")
                for page_num in range(len(doc)):
                    page = doc.load_page(page_num)
                    page_text = page.get_text() or ""
                    if ocr_active:
                        for img in page.get_images(full=True):
                            xref = img[0]
                            base_image = doc.extract_image(xref)
                            try:
                                image = Image.open(io.BytesIO(base_image["image"]))
                                ocr_text = pytesseract.image_to_string(image)
                                if ocr_text.strip():
                                    page_text += f"\n[OCR Text from Image on page {page_num + 1}]:\n{ocr_text}\n"
                            except Exception:
                                pass
                    if page_text.strip():
                        raw_docs.append(Document(page_content=page_text, metadata={"source": filename, "page": page_num + 1}))
                doc.close()
            elif ext == ".docx":
                word_doc = docx.Document(io.BytesIO(file_bytes))
                paragraphs = [p.text for p in word_doc.paragraphs if p.text.strip()]
                for table in word_doc.tables:
                    for row in table.rows:
                        row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                        if row_text:
                            paragraphs.append(row_text)
                full_text = "\n".join(paragraphs)
                if full_text.strip():
                    raw_docs.append(Document(page_content=full_text, metadata={"source": filename, "page": 1}))
            elif ext in (".txt", ".md"):
                text_content = file_bytes.decode("utf-8", errors="replace")
                if text_content.strip():
                    raw_docs.append(Document(page_content=text_content, metadata={"source": filename, "page": 1}))
            else:
                st.warning(f"Unsupported file type skipped: {filename}")
        except Exception as e:
            st.error(f"Error processing {filename}: {e}")
        progress_bar.progress((i + 1) / len(uploaded_files))

    if not raw_docs:
        return []
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, length_function=len)
    return text_splitter.split_documents(raw_docs)

def get_vector_store(doc_chunks):
    if not doc_chunks:
        return None
    try:
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        return FAISS.from_documents(doc_chunks, embedding=embeddings)
    except Exception as e:
        st.error(f"Failed to create vector store: {e}")
        return None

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
        # Skip generic TOC header lines
        if re.match(r'^(#*\s*)?(table of contents|outline|contents)\s*:?$', line, re.IGNORECASE):
            continue
        # Match numbered items (1., 1.1., I.), markdown headings (##, ###), or bullets (-, *)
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

def create_rag_chain(vector_store, groq_api_key, prompt_template, model_name, temperature=0.3):
    llm = ChatGroq(groq_api_key=groq_api_key, model_name=model_name, temperature=temperature)
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "input"])
    retriever = vector_store.as_retriever(search_type="mmr", search_kwargs={"k": 5})
    combine_docs_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, combine_docs_chain)

def main():
    st.set_page_config(page_title="Advanced RAG Report Generator", layout="wide")
    st.title("📚 Advanced AI Research Report Generator")
    st.markdown("""
    Welcome! This tool generates detailed research reports with PDF download and OCR capabilities.
    1.  **RAG Mode:** Upload PDFs to generate a report from their content.
    2.  **Generative Mode:** Leave the file uploader empty and provide a topic to generate a report from scratch.
    """)

    if 'report_generated' not in st.session_state:
        st.session_state.report_generated = False
        st.session_state.final_report = ""
        st.session_state.report_topic = ""
    if 'toc_sections_text' not in st.session_state:
        st.session_state.toc_sections_text = ""
        st.session_state.vector_store = None
        st.session_state.is_rag_mode = False
        st.session_state.pending_topic = ""
        st.session_state.report_sections = []
        st.session_state.qa_history = []
        st.session_state.report_history = []

    with st.sidebar:
        st.header("⚙️ Configuration")
        env_api_key = os.getenv("GROQ_API_KEY", "")
        groq_api_key = st.text_input(
            "Enter your Groq API Key:",
            value=env_api_key,
            type="password",
            help="Auto-loaded from GROQ_API_KEY environment variable or .env if set.",
        )
        selected_model = st.selectbox("Select Groq Model:", AVAILABLE_MODELS, index=0)
        if selected_model == "Custom...":
            model_name = st.text_input("Custom Model ID:", value="meta-llama/llama-4-maverick-17b-128e-instruct")
        else:
            model_name = selected_model
        temperature = st.slider("Creativity (Temperature):", min_value=0.0, max_value=1.0, value=0.3, step=0.05)
        report_tone = st.selectbox("Report Tone / Style:", list(REPORT_TONES.keys()), index=0)
        page_count = st.number_input("Desired Number of Pages:", min_value=1, max_value=200, value=10, step=1)
        enable_ocr = st.checkbox("Enable OCR for PDF images", value=True, help="Extract text from embedded images in PDFs using Tesseract.")
        user_instructions = st.text_area("Optional Instructions:", height=150, placeholder="e.g., 'Focus on financial analysis.'")

        if st.session_state.get("report_history"):
            st.divider()
            st.subheader("🕘 Session Report History")
            for idx, item in enumerate(reversed(st.session_state.report_history)):
                label = f"{item['topic'][:32]} ({item['timestamp']})"
                if st.button(label, key=f"history_btn_{idx}", use_container_width=True):
                    st.session_state.final_report = item["report"]
                    st.session_state.report_topic = item["topic"]
                    st.session_state.report_sections = item["sections"]
                    st.session_state.is_rag_mode = item["is_rag_mode"]
                    st.session_state.qa_history = []
                    st.session_state.report_generated = True
                    st.rerun()

    st.subheader("Step 1: Provide Content Source")
    report_topic = st.text_input("Report Topic / Title (optional when uploading files)", placeholder="e.g., 'The Future of Renewable Energy'")
    uploaded_files = st.file_uploader(
        "OR Upload Document(s) — PDF, DOCX, TXT, MD (Optional)",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
    )

    tone_instruction = REPORT_TONES.get(report_tone, "")
    instruction_parts = [tone_instruction]
    if user_instructions:
        instruction_parts.append(f'USER INSTRUCTIONS: "{user_instructions}"')
    instruction_addition = " ".join(part for part in instruction_parts if part)

    if st.button("1️⃣ Generate Outline (TOC)"):
        if not groq_api_key:
            st.error("A Groq API Key is required.")
            return
        if not uploaded_files and not report_topic:
            st.error("Please upload document(s) or enter a topic.")
            return

        if uploaded_files:
            with st.spinner("Processing documents and generating outline..."):
                doc_chunks = process_documents(uploaded_files, enable_ocr=enable_ocr)
                if doc_chunks:
                    vector_store = get_vector_store(doc_chunks)
                    if vector_store:
                        outline_prompt = f"""Based on the provided context, generate a clean numbered table of contents (one section per line, no extra commentary) for a research report of about {page_count} pages. {instruction_addition} CONTEXT: {{context}} QUERY: {{input}}"""
                        outline_chain = create_rag_chain(vector_store, groq_api_key, outline_prompt, model_name, temperature)
                        toc = outline_chain.invoke({"input": "Generate a table of contents."})['answer']
                        sections = parse_toc_sections(toc)
                        st.session_state.vector_store = vector_store
                        st.session_state.is_rag_mode = True
                        st.session_state.pending_topic = report_topic.strip() if report_topic.strip() else "RAG-Generated Research Report"
                        st.session_state.toc_sections_text = "\n".join(sections)
                        st.session_state.report_generated = False
        else:
            with st.spinner(f"Generating outline for '{report_topic}'..."):
                llm = ChatGroq(groq_api_key=groq_api_key, model_name=model_name, temperature=temperature)
                outline_prompt = PromptTemplate.from_template(
                    f"Generate a clean numbered table of contents (one section per line, no extra commentary) for a report of about {page_count} pages on the topic: '{{topic}}'. {instruction_addition}"
                )
                toc = (outline_prompt | llm).invoke({"topic": report_topic}).content
                sections = parse_toc_sections(toc)
                st.session_state.vector_store = None
                st.session_state.is_rag_mode = False
                st.session_state.pending_topic = report_topic.strip()
                st.session_state.toc_sections_text = "\n".join(sections)
                st.session_state.report_generated = False

    if st.session_state.toc_sections_text:
        st.subheader("Step 2: Review & Edit Outline")
        edited_toc = st.text_area(
            "Edit, reorder, add, or remove sections (one section per line):",
            value=st.session_state.toc_sections_text,
            height=220,
            key="toc_editor_area",
        )
        st.session_state.toc_sections_text = edited_toc

        if st.button("2️⃣ Generate Detailed Report", type="primary"):
            if not groq_api_key:
                st.error("A Groq API Key is required.")
                return
            section_titles = [line.strip() for line in edited_toc.splitlines() if line.strip()]
            if not section_titles:
                st.error("Please include at least one section in the outline.")
                return

            words_per_section = (page_count * 400) // len(section_titles)
            report_sections = []
            progress_bar = st.progress(0, text="Generating report sections...")
            current_topic = st.session_state.pending_topic or "AI Research Report"

            if st.session_state.is_rag_mode and st.session_state.vector_store is not None:
                section_prompt = f"""As a research analyst, write a comprehensive section on: "{{input}}". Write about {words_per_section} words. Use the CONTEXT to elaborate. {instruction_addition} DO NOT write a title. CONTEXT: {{context}} QUERY: {{input}}"""
                section_chain = create_rag_chain(st.session_state.vector_store, groq_api_key, section_prompt, model_name, temperature)
                for i, title in enumerate(section_titles):
                    clean_title = re.sub(r'^\s*[\d\w]+\.\s*', '', title).strip()
                    st.write(f"-> Generating: {clean_title}")
                    response = section_chain.invoke({"input": clean_title})
                    sec_sources = format_section_sources(response.get("context", []))
                    report_sections.append({"title": title, "content": response['answer'], "sources": sec_sources})
                    progress_bar.progress((i + 1) / len(section_titles), text=f"Generated: {clean_title}")
                final_report = assemble_report_markdown(current_topic, report_sections, is_rag_mode=True)
            else:
                llm = ChatGroq(groq_api_key=groq_api_key, model_name=model_name, temperature=temperature)
                section_prompt = PromptTemplate.from_template(
                    f"As a research analyst, write a comprehensive section on: '{{section}}'. The main report topic is '{current_topic}'. Write about {words_per_section} words. {instruction_addition} DO NOT write a title."
                )
                section_chain = section_prompt | llm
                for i, title in enumerate(section_titles):
                    clean_title = re.sub(r'^\s*[\d\w]+\.\s*', '', title).strip()
                    st.write(f"-> Generating: {clean_title}")
                    response = section_chain.invoke({"section": clean_title})
                    report_sections.append({"title": title, "content": response.content, "sources": []})
                    progress_bar.progress((i + 1) / len(section_titles), text=f"Generated: {clean_title}")
                final_report = assemble_report_markdown(current_topic, report_sections, is_rag_mode=False)

            if final_report:
                st.session_state.report_sections = report_sections
                st.session_state.final_report = final_report
                st.session_state.report_topic = current_topic
                st.session_state.qa_history = []
                st.session_state.report_history.append({
                    "topic": current_topic,
                    "report": final_report,
                    "sections": report_sections,
                    "is_rag_mode": st.session_state.is_rag_mode,
                    "timestamp": time.strftime("%H:%M:%S"),
                })
                st.session_state.report_generated = True
                st.rerun()

    if st.session_state.report_generated:
        st.subheader("🎉 Your Detailed Research Report is Ready!")

        stats = compute_report_stats(st.session_state.final_report, len(st.session_state.get("report_sections", [])))
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Word Count", f"{stats['words']:,}")
        m2.metric("Est. Pages", stats["est_pages"])
        m3.metric("Reading Time", f"~{stats['reading_mins']} min")
        m4.metric("Sections", stats["sections"])

        tab_report, tab_refine, tab_qa = st.tabs(["📄 Full Report", "✏️ Refine Sections", "💬 Ask Follow-up Questions"])

        with tab_report:
            st.markdown(st.session_state.final_report)
            if any(sec.get("sources") for sec in st.session_state.get("report_sections", [])):
                with st.expander("📚 Source Citations & Retrieved Evidence", expanded=False):
                    for sec in st.session_state.report_sections:
                        if sec.get("sources"):
                            st.markdown(f"**{sec['title']}**")
                            for s in sec["sources"]:
                                st.caption(f"📄 `{s['source']}` (Page {s['page']}): {s['snippet']}...")

        with tab_refine:
            sections = st.session_state.get("report_sections", [])
            if sections:
                sec_labels = [s["title"] for s in sections]
                selected_idx = st.selectbox("Select a section to regenerate or refine:", range(len(sec_labels)), format_func=lambda idx: sec_labels[idx])
                refine_feedback = st.text_input("Refinement instructions (optional):", placeholder="e.g., 'Add more concrete examples and make it more concise.'")
                if st.button("🔄 Regenerate Selected Section"):
                    if not groq_api_key:
                        st.error("A Groq API Key is required.")
                    else:
                        target_sec = sections[selected_idx]
                        clean_title = re.sub(r'^\s*[\d\w]+\.\s*', '', target_sec["title"]).strip()
                        extra_note = f"REFINEMENT FEEDBACK: {refine_feedback}" if refine_feedback.strip() else ""
                        with st.spinner(f"Regenerating '{clean_title}'..."):
                            if st.session_state.is_rag_mode and st.session_state.vector_store is not None:
                                regen_prompt = f"""As a research analyst, rewrite a comprehensive section on: "{{input}}". {instruction_addition} {extra_note} DO NOT write a title. CONTEXT: {{context}} QUERY: {{input}}"""
                                regen_chain = create_rag_chain(st.session_state.vector_store, groq_api_key, regen_prompt, model_name, temperature)
                                resp = regen_chain.invoke({"input": clean_title})
                                sections[selected_idx]["content"] = resp["answer"]
                                sections[selected_idx]["sources"] = format_section_sources(resp.get("context", []))
                            else:
                                llm = ChatGroq(groq_api_key=groq_api_key, model_name=model_name, temperature=temperature)
                                regen_prompt = PromptTemplate.from_template(
                                    f"As a research analyst, rewrite a comprehensive section on: '{{section}}'. Report topic: '{st.session_state.report_topic}'. {instruction_addition} {extra_note} DO NOT write a title."
                                )
                                resp = (regen_prompt | llm).invoke({"section": clean_title})
                                sections[selected_idx]["content"] = resp.content
                            st.session_state.report_sections = sections
                            st.session_state.final_report = assemble_report_markdown(
                                st.session_state.report_topic, sections, is_rag_mode=st.session_state.is_rag_mode
                            )
                            st.rerun()

        with tab_qa:
            for msg in st.session_state.qa_history:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])
            user_question = st.chat_input("Ask a question about this report or the uploaded documents...")
            if user_question:
                if not groq_api_key:
                    st.error("A Groq API Key is required.")
                else:
                    st.session_state.qa_history.append({"role": "user", "content": user_question})
                    with st.spinner("Thinking..."):
                        if st.session_state.is_rag_mode and st.session_state.vector_store is not None:
                            qa_prompt = "Answer the user's question accurately using the provided CONTEXT. Cite sources when possible.\nCONTEXT: {context}\nQUESTION: {input}"
                            qa_chain = create_rag_chain(st.session_state.vector_store, groq_api_key, qa_prompt, model_name, temperature)
                            ans = qa_chain.invoke({"input": user_question})["answer"]
                        else:
                            llm = ChatGroq(groq_api_key=groq_api_key, model_name=model_name, temperature=temperature)
                            qa_prompt = PromptTemplate.from_template(
                                "Answer the question based on the research report below.\nREPORT:\n{report}\n\nQUESTION: {question}"
                            )
                            ans = (qa_prompt | llm).invoke({
                                "report": st.session_state.final_report[:12000],
                                "question": user_question,
                            }).content
                    st.session_state.qa_history.append({"role": "assistant", "content": ans})
                    st.rerun()
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            pdf_bytes = create_download_pdf(st.session_state.final_report, st.session_state.report_topic)
            if pdf_bytes:
                st.download_button(
                    label="⬇️ Download as PDF", 
                    data=pdf_bytes, 
                    file_name=slugify_filename(st.session_state.report_topic, "pdf"), 
                    mime="application/pdf",
                    use_container_width=True
                )
        
        with col2:
            docx_bytes = create_download_docx(st.session_state.final_report, st.session_state.report_topic)
            if docx_bytes:
                st.download_button(
                    label="⬇️ Download as DOCX",
                    data=docx_bytes,
                    file_name=slugify_filename(st.session_state.report_topic, "docx"),
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    use_container_width=True
                )
        
        with col3:
            st.download_button(
                label="⬇️ Download as Markdown",
                data=st.session_state.final_report.encode('utf-8'),
                file_name=slugify_filename(st.session_state.report_topic, "md"),
                mime="text/markdown",
                use_container_width=True
            )

        with col4:
            html_bytes = create_download_html(st.session_state.final_report, st.session_state.report_topic)
            st.download_button(
                label="⬇️ Download as HTML",
                data=html_bytes,
                file_name=slugify_filename(st.session_state.report_topic, "html"),
                mime="text/html",
                use_container_width=True
            )

if __name__ == "__main__":
    main()