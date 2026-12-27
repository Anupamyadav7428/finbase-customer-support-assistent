
import hashlib

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document

from ..config import (
    CHROMA_DB_PATH,
    CHROMA_DISTANCE_METRIC,
    COLLECTION_NAME,
)


# Initialize persistent ChromaDB client
chroma_client = chromadb.PersistentClient(
    path=str(CHROMA_DB_PATH)
)

# Get or create collection
chroma_collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": CHROMA_DISTANCE_METRIC},
)


# Log database initialization
print(f"[ChromaDB] Database path: {CHROMA_DB_PATH}")
print(f"[ChromaDB] Collection: {chroma_collection.name}")
print(
    f"[ChromaDB] Initial document count: "
    f"{chroma_collection.count()}"
)


def get_vector_store(embedding_function) -> Chroma:
    """Create a LangChain adapter for the configured collection."""
    return Chroma(
        client=chroma_client,
        collection_name=COLLECTION_NAME,
        embedding_function=embedding_function,
    )


def _document_id(document: Document) -> str:
    """Generate a stable ID based on document content and metadata."""
    unique_text = (
        f"{document.metadata.get('source', '')}"
        f"{document.metadata.get('page', '')}"
        f"{document.metadata.get('start_index', '')}"
        f"{document.page_content}"
    )

    return hashlib.sha256(
        unique_text.encode("utf-8")
    ).hexdigest()


def store_documents(
    documents: list[Document],
    embedding_function,
) -> Chroma:
    """Generate embeddings and persist documents in ChromaDB."""

    if not documents:
        print("[ChromaDB] No documents received for ingestion.")
        return get_vector_store(embedding_function)

    vector_store = get_vector_store(embedding_function)

    # Generate embeddings and store documents
    vector_store.add_documents(
        documents=documents,
        ids=[
            _document_id(document)
            for document in documents
        ],
    )

    # Verify stored documents
    document_count = chroma_collection.count()

    print(
        f"[ChromaDB] Documents stored: {document_count}"
    )

    # Verify that embedding vectors exist
    sample = chroma_collection.get(
        include=["embeddings"],
        limit=1,
    )

    embeddings = sample.get("embeddings")

    has_embeddings = (
        embeddings is not None
        and len(embeddings) > 0
    )

    print(
        f"[ChromaDB] Embeddings available: {has_embeddings}"
    )

    if has_embeddings:
        print(
            f"[ChromaDB] Embedding dimensions: "
            f"{len(embeddings[0])}"
        )

    return vector_store
