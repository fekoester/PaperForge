from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import fitz


@dataclass(frozen=True)
class PageText:
    """
    Text extracted from one PDF page.

    page_number is 1-indexed because this is what users expect when checking
    evidence against a PDF.
    """

    page_number: int
    text: str


@dataclass(frozen=True)
class DocumentText:
    """
    Text representation of a PDF document.

    This is intentionally simple for v1. Later we can extend it with title,
    author, section headings, tables, page dimensions, or block coordinates.
    """

    source_path: Path
    pages: list[PageText]

    @property
    def num_pages(self) -> int:
        return len(self.pages)

    @property
    def full_text(self) -> str:
        return "\n\n".join(page.text for page in self.pages)


class PDFLoadError(RuntimeError):
    """Raised when a PDF cannot be loaded or parsed."""


def load_pdf_text(pdf_path: str | Path) -> DocumentText:
    """
    Load text from a PDF while preserving page numbers.

    Parameters
    ----------
    pdf_path:
        Path to a PDF file.

    Returns
    -------
    DocumentText
        Extracted text grouped by page.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file is not a PDF.
    PDFLoadError
        If the PDF cannot be opened or parsed.
    """
    path = Path(pdf_path).expanduser().resolve()

    if not path.exists():
        raise FileNotFoundError(f"PDF file does not exist: {path}")

    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {path}")

    try:
        doc = fitz.open(path)
    except Exception as exc:
        raise PDFLoadError(f"Could not open PDF: {path}") from exc

    pages: list[PageText] = []

    try:
        for page_index in range(doc.page_count):
            page = doc.load_page(page_index)

            # "text" gives a simple reading-order approximation.
            # Later we can experiment with "blocks" for better layout handling.
            text = page.get_text("text")

            pages.append(
                PageText(
                    page_number=page_index + 1,
                    text=text.strip(),
                )
            )
    except Exception as exc:
        raise PDFLoadError(f"Could not extract text from PDF: {path}") from exc
    finally:
        doc.close()

    return DocumentText(source_path=path, pages=pages)


def save_extracted_text(document: DocumentText, output_path: str | Path) -> None:
    """
    Save extracted text to a plain .txt file with page markers.

    This is useful for debugging PDF extraction quality.
    """
    out_path = Path(output_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    parts: list[str] = []

    for page in document.pages:
        parts.append(f"\n\n--- Page {page.page_number} ---\n\n")
        parts.append(page.text)

    out_path.write_text("".join(parts).strip() + "\n", encoding="utf-8")