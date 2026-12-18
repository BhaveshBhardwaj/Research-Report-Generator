# Advanced AI Research Report Generator

An interactive Streamlit application powered by **LangChain**, **Groq LLMs**, **FAISS**, and **PyMuPDF + Tesseract OCR** to generate structured, multi-page research reports either from uploaded documents (**RAG Mode**) or from scratch (**Generative Mode**).

## Features

- **Model & Tone Controls:** Choose from Groq models (Llama 4 Maverick, Llama 3.3 70B, Llama 3.1 8B, Qwen 3 32B, or custom), adjust temperature, and select a report style (*Academic / Research*, *Executive Summary*, *Technical Deep-Dive*, or *Market Analysis*).
- **Multi-Format Document Ingestion & Smart OCR:** Upload `.pdf`, `.docx`, `.txt`, and `.md` files with an optional Tesseract OCR toggle for scanned PDFs and embedded images, preserving filename and page metadata.
- **Interactive Two-Step TOC Editor:** Generate an outline first, then edit, reorder, add, or remove sections before generating the full report.
- **Source Citations & Evidence Panel (RAG Mode):** Automatically appends per-section source citations, a consolidated **References** section, and an expandable retrieved-evidence viewer.
- **Report Analytics, Section Refinement & Follow-Up Q&A:** View word count, estimated pages, and reading time; regenerate individual sections with custom feedback; and ask follow-up questions in a built-in chat tab.
- **Multi-Format Exports:** Download reports as **PDF** (with title page, TOC, headers/footers, and DejaVu Unicode fonts), **DOCX**, **Markdown**, or standalone styled **HTML**.
- **Session Report History:** Switch between reports generated during the current session from the sidebar.

## Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/BhaveshBhardwaj/Research-Report-Generator.git
   cd Research-Report-Generator
   ```

2. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **(Optional) Install Tesseract OCR:**
   Required only if you enable OCR for scanned PDFs/images:
   - **Windows:** Install from [UB Mannheim Tesseract](https://github.com/UB-Mannheim/tesseract/wiki) and add it to `PATH`.
   - **macOS:** `brew install tesseract`
   - **Linux (Debian/Ubuntu):** `sudo apt-get install tesseract-ocr`

4. **Configure Groq API Key (optional):**
   You can enter your Groq API key in the sidebar, or set `GROQ_API_KEY` in a `.env` file.

5. **Run the app:**
   ```bash
   streamlit run rag_langchain_report_bot.py
   ```

## Running Tests

```bash
pytest
```
