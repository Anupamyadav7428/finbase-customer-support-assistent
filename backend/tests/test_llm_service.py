from langchain_core.documents import Document

from app.services.llm_service import format_docs


def test_format_docs_includes_available_source_metadata():
    document = Document(
        page_content="Annual fee is waived after eligible annual spend.",
        metadata={"source": "sample_3.pdf", "section": "Card Fees", "page": 4},
    )

    assert format_docs([document]) == (
        "Source: sample_3.pdf\n"
        "Section: Card Fees\n"
        "Page: 4\n"
        "Content: Annual fee is waived after eligible annual spend."
    )


def test_format_docs_omits_unknown_metadata():
    document = Document(
        page_content="The card has no annual fee.",
        metadata={"source": "sample_3.pdf", "section": "Unknown", "page": None},
    )

    result = format_docs([document])

    assert result == "Source: sample_3.pdf\nContent: The card has no annual fee."
    assert "Unknown" not in result
