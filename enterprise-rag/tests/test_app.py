from pathlib import Path

from app import response_to_dict, save_uploaded_pdfs
from rag import RAGResponse, SourceCitation


class FakeUpload:
    def __init__(self, name: str, content: bytes) -> None:
        self.name = name
        self._content = content

    def getbuffer(self) -> bytes:
        return self._content


def test_response_to_dict_serializes_sources() -> None:
    response = RAGResponse(
        answer="Use MFA.",
        confidence=0.91,
        sources=[SourceCitation(document="security.pdf", page=2, confidence=0.91)],
    )

    payload = response_to_dict(response)

    assert payload == {
        "answer": "Use MFA.",
        "confidence": 0.91,
        "sources": [
            {
                "document": "security.pdf",
                "page": 2,
                "confidence": 0.91,
            }
        ],
    }


def test_save_uploaded_pdfs_saves_only_pdf_files(tmp_path: Path) -> None:
    uploads = [
        FakeUpload("policy.pdf", b"%PDF-1.7"),
        FakeUpload("notes.txt", b"not a pdf"),
    ]

    saved_count = save_uploaded_pdfs(uploads, data_dir=tmp_path)

    assert saved_count == 1
    assert (tmp_path / "policy.pdf").read_bytes() == b"%PDF-1.7"
    assert not (tmp_path / "notes.txt").exists()
