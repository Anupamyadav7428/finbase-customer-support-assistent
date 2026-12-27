from langchain_text_splitters import RecursiveCharacterTextSplitter
from .document_loader import load_document
from langchain_core.documents import Document
from .preprocessing import (
    preprocess_text,
    inspect_documents,
)
from ..config import CHUNK_ADD_START_INDEX, CHUNK_OVERLAP, CHUNK_SIZE

docs = load_document()

cleaned_docs = preprocess_text(docs)

inspect_documents(cleaned_docs)

def create_chunks(
    docs: list[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=CHUNK_ADD_START_INDEX,
    )

    chunks = splitter.split_documents(docs)

    for part_no, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = part_no

    return chunks