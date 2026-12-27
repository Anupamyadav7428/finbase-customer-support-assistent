from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

from ..config import (
    EMBEDDING_MODEL,
    EMBEDDING_NORMALIZE,
)
from ..vector_store import store_documents


embedding_model = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL,
    encode_kwargs={
        "normalize_embeddings": EMBEDDING_NORMALIZE,
    },
)


def create_embedding(docs: list[Document]):
    """Embed and persist documents using the configured vector store."""
    return store_documents(docs, embedding_function=embedding_model)