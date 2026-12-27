import hashlib

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document

from ..config import (
    CHROMA_DB_PATH,
    CHROMA_DISTANCE_METRIC,
    COLLECTION_NAME,
)

chroma_client = chromadb.PersistentClient(path=str(CHROMA_DB_PATH))
chroma_collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": CHROMA_DISTANCE_METRIC},
)


def get_vector_store(embedding_function) -> Chroma:
    """Create a LangChain adapter for the configured persistent collection."""
    return Chroma(
        client=chroma_client,
        collection_name=COLLECTION_NAME,
        embedding_function=embedding_function,
    )


def _document_id(document: Document) -> str:
    unique_text = (
        f"{document.metadata.get('source', '')}"
        f"{document.metadata.get('page', '')}"
        f"{document.metadata.get('start_index', '')}"
        f"{document.page_content}"
    )
    return hashlib.sha256(unique_text.encode("utf-8")).hexdigest()


def store_documents(
    documents: list[Document],
    embedding_function,
) -> Chroma:
    """Embed and persist documents with stable content-derived IDs."""
    vector_store = get_vector_store(embedding_function)
    vector_store.add_documents(
        documents=documents,
        ids=[_document_id(document) for document in documents],
    )
    print(f"Stored documents: {chroma_collection.count()}")
    return vector_store
