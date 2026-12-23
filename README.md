# Research Report Generator

Writes a structured research report from your own PDFs or from a topic, and exports it as PDF, DOCX
or Markdown.

- **From documents**: extracts text from PDFs, including text inside images (OCR), finds the
  passages relevant to each section, and cites the file and page it used
- **From a topic**: writes from the model's general knowledge, without sources

## Run it

You need Python 3.10+ and a [Groq](https://console.groq.com) API key. OCR also needs
[Tesseract](https://tesseract-ocr.github.io/tessdoc/Installation.html). Without it, everything else
works and the app tells you that images were skipped.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Enter the key in the app, or set `GROQ_API_KEY`. Set `GROQ_MODEL` to change the default model. The
first run with documents downloads a small search model (about 90 MB).

## How it works

| Step | File |
| --- | --- |
| Read PDFs and split them into passages with page numbers | `report_bot/documents.py` |
| Find relevant, non-repeating passages (MiniLM embeddings, MMR) | `report_bot/retrieval.py` |
| Plan the outline, then write each section | `report_bot/writer.py` |
| Export to PDF and DOCX | `report_bot/export.py` |

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests use stand-ins for Groq and the search model.

## Limits

- Passages from your documents are sent to Groq
- The page count is a target. The result is often shorter
- Models make mistakes, including wrong citations. Check facts before relying on them

The bundled DejaVu fonts are under their own licence, in `dejavu-sans/`.
