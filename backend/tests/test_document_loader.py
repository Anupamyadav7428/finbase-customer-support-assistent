import pymupdf
import pytest

from app.services.document_loader import load_document


def test_load_document_reads_matching_pdf_pages_with_page_metadata(tmp_path):
    pdf_path = tmp_path / "nested" / "sample.pdf"
    pdf_path.parent.mkdir()
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Loan repayment details")
    pdf.save(pdf_path)
    pdf.close()

    documents = load_document(str(tmp_path))

    assert len(documents) == 1
    assert documents[0].page_content.strip() == "Loan repayment details"
    assert documents[0].metadata == {
        "source": str(pdf_path),
        "file_path": str(pdf_path),
        "page": 0,
        "total_pages": 1,
    }


def test_load_document_reports_missing_directory(tmp_path):
    missing_directory = tmp_path / "missing"

    with pytest.raises(FileNotFoundError, match="PDF data directory"):
        load_document(str(missing_directory))
