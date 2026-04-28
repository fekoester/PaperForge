from pathlib import Path

import pytest

from doc_extractor.pdf_loader import load_pdf_text


def test_load_pdf_rejects_missing_file() -> None:
    with pytest.raises(FileNotFoundError):
        load_pdf_text("does_not_exist.pdf")


def test_load_pdf_rejects_non_pdf(tmp_path: Path) -> None:
    path = tmp_path / "not_a_pdf.txt"
    path.write_text("hello", encoding="utf-8")

    with pytest.raises(ValueError):
        load_pdf_text(path)