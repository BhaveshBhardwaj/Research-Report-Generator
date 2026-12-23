"""Research report generator. Run with: streamlit run app.py"""

import os

import streamlit as st

from report_bot.documents import read_pdfs
from report_bot.export import to_docx, to_pdf
from report_bot.retrieval import PassageIndex, load_embedder
from report_bot.writer import groq_client, write_report

DEFAULT_MODEL = "openai/gpt-oss-120b"
WORD_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

embedder = st.cache_resource(show_spinner="Loading the search model...")(load_embedder)


def generate(key: str, model: str, title: str, pages: int, instructions: str, uploads) -> None:
    index = None
    if uploads:
        with st.spinner("Reading documents..."):
            extraction = read_pdfs([(upload.name, upload.getvalue()) for upload in uploads])
            for warning in extraction.warnings:
                st.warning(warning)
            if not extraction.passages:
                st.error("None of the documents had readable text.")
                return
            index = PassageIndex(extraction.passages, embedder())
    progress = st.progress(0.0, text="Planning the report...")
    report = write_report(
        groq_client(key, model),
        title,
        pages,
        instructions,
        index,
        lambda share, label: progress.progress(share, text=label),
    )
    progress.empty()
    markdown = report.markdown()
    st.session_state["report"] = {
        "title": title,
        "markdown": markdown,
        "pdf": to_pdf(title, markdown),
        "docx": to_docx(title, markdown),
    }


def main() -> None:
    st.set_page_config(page_title="Research report generator")
    st.title("Research report generator")
    st.write("Write a report from your own PDFs, or from a topic alone.")

    with st.form("request"):
        title = st.text_input("Topic", placeholder="The future of renewable energy")
        uploads = st.file_uploader(
            "PDF documents (optional)",
            type="pdf",
            accept_multiple_files=True,
            help="With documents, the report uses only them and cites file and page.",
        )
        pages = st.number_input("Approximate pages", min_value=1, max_value=50, value=5)
        instructions = st.text_area("Extra instructions (optional)")
        with st.expander("Model", expanded=not os.getenv("GROQ_API_KEY")):
            key = st.text_input("Groq API key", type="password")
            model = st.text_input("Groq model", value=os.getenv("GROQ_MODEL", DEFAULT_MODEL))
        submitted = st.form_submit_button("Generate report", type="primary")

    if submitted:
        key = key.strip() or os.getenv("GROQ_API_KEY", "")
        if not title.strip():
            st.error("Enter a topic. It becomes the report's title.")
        elif not key:
            st.error("Enter a Groq API key.")
        else:
            try:
                generate(key, model, title.strip(), int(pages), instructions.strip(), uploads)
            except Exception as error:
                st.error(f"The report could not be generated: {error}")

    if report := st.session_state.get("report"):
        columns = st.columns(3)
        columns[0].download_button("Download PDF", report["pdf"], "report.pdf", "application/pdf")
        columns[1].download_button("Download DOCX", report["docx"], "report.docx", WORD_TYPE)
        columns[2].download_button(
            "Download Markdown", report["markdown"], "report.md", "text/markdown"
        )
        st.caption("AI-generated. Check facts and citations before relying on them.")
        st.markdown(report["markdown"])


main()
