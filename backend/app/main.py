
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import FRONTEND_URL
from .routes import chat

from .services.chunking import load_and_chunk_documents
from .services.embeddings import create_embedding
from .vector_store.store import chroma_collection


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and populate ChromaDB before serving requests."""

    document_count = chroma_collection.count()

    print(
        f"[Startup] Existing ChromaDB documents: {document_count}"
    )

    if document_count == 0:
        print("[Startup] ChromaDB is empty. Starting ingestion...")

        chunks = load_and_chunk_documents()

        create_embedding(chunks)

        document_count = chroma_collection.count()

        if document_count == 0:
            raise RuntimeError(
                "Document ingestion failed. ChromaDB is still empty."
            )

        print(
            f"[Startup] Ingestion completed. "
            f"Stored documents: {document_count}"
        )

    else:
        print(
            f"[Startup] Existing documents found: {document_count}. "
            "Skipping ingestion."
        )

    yield

    print("[Shutdown] Application shutting down.")


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[FRONTEND_URL],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

app.include_router(chat.router)


@app.get("/")
def read_root():
    return {"message": "Hello, FastAPI!"}


@app.get("/items/{item_id}")
def read_item(item_id: int, q: str | None = None):
    return {"item_id": item_id, "query": q}
