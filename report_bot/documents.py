"""Read PDFs (with OCR for images) and split them into passages."""

import io
from dataclasses import dataclass, field

import pymupdf
import pytesseract
from PIL import Image

MIN_IMAGE_SIDE = 100  # pixels; smaller images are icons and rules


@dataclass
class Passage:
    text: str
    source: str  # for example "paper.pdf, page 3"


@dataclass
class Extraction:
    passages: list[Passage] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def split_text(text: str, size: int = 1000, overlap: int = 200) -> list[str]:
    """Split into overlapping chunks, preferring to break between words."""
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            space = text.rfind(" ", start + overlap + 1, end)
            end = space if space > 0 else end
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = end - overlap
    return chunks


def _page_ocr(document: pymupdf.Document, page: pymupdf.Page) -> str:
    texts = []
    for image in page.get_images(full=True):
        data = document.extract_image(image[0])
        if not data or min(data["width"], data["height"]) < MIN_IMAGE_SIDE:
            continue
        try:
            with Image.open(io.BytesIO(data["image"])) as picture:
                texts.append(pytesseract.image_to_string(picture))
        except (OSError, pytesseract.TesseractError) as error:
            if isinstance(error, pytesseract.TesseractNotFoundError):
                raise
    return "\n".join(texts)


def read_pdfs(files: list[tuple[str, bytes]]) -> Extraction:
    """Extract passages from `(name, bytes)` pairs. Problems are reported, not hidden."""
    result = Extraction()
    ocr_available = True
    for name, data in files:
        try:
            document = pymupdf.open(stream=data, filetype="pdf")
        except (pymupdf.FileDataError, pymupdf.EmptyFileError):
            result.warnings.append(f"{name} is not a readable PDF and was skipped.")
            continue
        with document:
            if document.needs_pass:
                result.warnings.append(f"{name} is password-protected and was skipped.")
                continue
            before = len(result.passages)
            for number, page in enumerate(document, start=1):
                text = page.get_text()
                if ocr_available:
                    try:
                        text += "\n" + _page_ocr(document, page)
                    except pytesseract.TesseractNotFoundError:
                        ocr_available = False
                        result.warnings.append(
                            "Tesseract is not installed, so text inside images was not read."
                        )
                result.passages += [
                    Passage(chunk, f"{name}, page {number}") for chunk in split_text(text)
                ]
            if len(result.passages) == before:
                result.warnings.append(f"No text was found in {name}.")
    return result
