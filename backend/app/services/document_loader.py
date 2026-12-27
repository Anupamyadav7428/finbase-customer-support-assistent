from langchain_community.document_loaders import DirectoryLoader, PyMuPDFLoader
from langchain_core.documents import Document

from ..config import DATA_DIR, DOCUMENT_GLOB


def load_document(data_dir: str = str(DATA_DIR)) -> list[Document]:
    loader = DirectoryLoader(
        data_dir,
        glob=DOCUMENT_GLOB,
        loader_cls=PyMuPDFLoader
    )
    pages = loader.load()
    return pages
