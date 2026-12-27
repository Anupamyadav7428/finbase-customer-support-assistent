
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from .document_loader import load_document
from .preprocessing import preprocess_text, inspect_documents

from ..config import (
    CHUNK_ADD_START_INDEX,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
)


def create_chunks(
    docs: list[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """Split cleaned documents into overlapping chunks."""

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=CHUNK_ADD_START_INDEX,
    )

    chunks = splitter.split_documents(docs)

    for part_no, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = part_no

    return chunks


def load_and_chunk_documents() -> list[Document]:
    """Load PDFs, preprocess their contents and create chunks."""

    print("[Ingestion] Loading PDF documents...")

    docs = load_document()

    if not docs:
        raise RuntimeError(
            "No PDF documents found. Check DATA_DIR and DOCUMENT_GLOB."
        )

    print(f"[Ingestion] Loaded pages: {len(docs)}")

    print("[Ingestion] Preprocessing documents...")

    cleaned_docs = preprocess_text(docs)

    if not cleaned_docs:
        raise RuntimeError("No documents available after preprocessing.")

    inspect_documents(cleaned_docs)

    print("[Ingestion] Creating chunks...")

    chunks = create_chunks(cleaned_docs)

    if not chunks:
        raise RuntimeError("No chunks generated from PDF documents.")

    print(f"[Ingestion] Generated chunks: {len(chunks)}")

    return chunks
