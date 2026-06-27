from pathlib import Path

import pytest

fitz = pytest.importorskip("fitz")

from utils.loader import PDFLoadError, PDFLoader, load_pdfs


def _create_pdf(path: Path, page_texts: list[str]) -> None:
    pdf = fitz.open()
    for text in page_texts:
        page = pdf.new_page()
        if text:
            page.insert_text((72, 72), text)
    pdf.save(path)
    pdf.close()


def test_load_file_extracts_page_text_and_metadata(tmp_path: Path) -> None:
    pdf_path = tmp_path / "policy.pdf"
    _create_pdf(pdf_path, ["Security policy page one", "Retention policy page two"])

    documents = PDFLoader(tmp_path).load_file(pdf_path)

    assert len(documents) == 2
    assert documents[0].page_content == "Security policy page one"
    assert documents[0].metadata["document"] == "policy.pdf"
    assert documents[0].metadata["page"] == 1
    assert documents[0].metadata["page_index"] == 0
    assert documents[0].metadata["total_pages"] == 2
    assert documents[0].metadata["source"].endswith("policy.pdf")


def test_load_skips_corrupted_pdf_and_loads_valid_files(tmp_path: Path) -> None:
    _create_pdf(tmp_path / "valid.pdf", ["Readable content"])
    (tmp_path / "broken.pdf").write_bytes(b"not a real pdf")

    documents = load_pdfs(tmp_path)

    assert len(documents) == 1
    assert documents[0].metadata["document"] == "valid.pdf"


def test_load_returns_empty_list_when_no_pdfs_exist(tmp_path: Path) -> None:
    assert PDFLoader(tmp_path).load() == []


def test_load_raises_when_pdfs_have_no_readable_text(tmp_path: Path) -> None:
    _create_pdf(tmp_path / "empty.pdf", [""])

    with pytest.raises(PDFLoadError):
        PDFLoader(tmp_path).load()
