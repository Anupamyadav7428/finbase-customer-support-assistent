import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = BASE_DIR / "backend"
load_dotenv(BACKEND_DIR / ".env")


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default

    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False

    raise ValueError(f"{name} must be a boolean value")


def _first_env(*names: str, default: str | None = None) -> str | None:
    for name in names:
        value = os.getenv(name)
        if value is not None and value.strip():
            return value.strip()
    return default


DATA_DIR = Path(os.getenv("DATA_DIR", str(BACKEND_DIR / "data"))).resolve()
DOCUMENT_GLOB = os.getenv("DOCUMENT_GLOB", "**/*.pdf")

VECTOR_DB_PATH = Path(
    _first_env(
        "VECTOR_DB_PATH",
        "CHROMA_DB_PATH",
        default=str(BASE_DIR / "chroma_db"),
    )
    or str(BASE_DIR / "chroma_db")
).resolve()
CHROMA_DB_PATH = VECTOR_DB_PATH
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "loan_documents")
CHROMA_DISTANCE_METRIC = os.getenv("CHROMA_DISTANCE_METRIC", "cosine")

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)
EMBEDDING_NORMALIZE = _env_bool("EMBEDDING_NORMALIZE", True)

LLM_API_KEY_ENV_VAR = "LLM_API_KEY"
LEGACY_GEMINI_API_KEY_ENV_VAR = "GEMINI_API_KEY"
LLM_API_KEY = _first_env(
    LLM_API_KEY_ENV_VAR,
    LEGACY_GEMINI_API_KEY_ENV_VAR,
)
GEMINI_API_KEY = LLM_API_KEY
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))
FRONTEND_URL = (
    _first_env("FRONTEND_URL", default="http://localhost:5173")
    or "http://localhost:5173"
).rstrip("/")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "700"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))
CHUNK_ADD_START_INDEX = _env_bool("CHUNK_ADD_START_INDEX", True)

RETRIEVER_SEARCH_TYPE = os.getenv("RETRIEVER_SEARCH_TYPE", "mmr")
RETRIEVER_K = int(os.getenv("RETRIEVER_K", "8"))
RETRIEVER_FETCH_K = int(os.getenv("RETRIEVER_FETCH_K", "60"))
RETRIEVER_LAMBDA_MULT = float(os.getenv("RETRIEVER_LAMBDA_MULT", "0.5"))

UNKNOWN_SOURCE = "unknown.pdf"
UNKNOWN_CATEGORY = "Unknown"
PRODUCT_CATEGORIES = {
    "sample_1.pdf": "Fixed Deposits & Wealth",
    "sample_2.pdf": "Payments & UPI",
    "sample_3.pdf": "Credit Cards",
    "sample_4.pdf": "Savings Accounts",
    "sample_5.pdf": "Personal Loans",
    "sample_6.pdf": "KYC & Security",
}

INSPECTION_SAMPLES_PER_SOURCE = int(
    os.getenv("INSPECTION_SAMPLES_PER_SOURCE", "2")
)
INSPECTION_CONTENT_PREVIEW_LENGTH = int(
    os.getenv("INSPECTION_CONTENT_PREVIEW_LENGTH", "1000")
)
INSPECTION_SEPARATOR_WIDTH = int(os.getenv("INSPECTION_SEPARATOR_WIDTH", "60"))