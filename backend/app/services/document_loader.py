from pathlib import Path

import pymupdf
from langchain_core.documents import Document

from ..config import DATA_DIR, DOCUMENT_GLOB


def load_document(data_dir: str = str(DATA_DIR)) -> list[Document]:
    directory = Path(data_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"PDF data directory does not exist: {directory}")

    documents = []
    for file_path in sorted(directory.glob(DOCUMENT_GLOB)):
        if not file_path.is_file():
            continue

        with pymupdf.open(file_path) as pdf:
            total_pages = len(pdf)
            for page_number, page in enumerate(pdf):
                documents.append(
                    Document(
                        page_content=page.get_text(sort=True),
                        metadata={
                            "source": str(file_path),
                            "file_path": str(file_path),
                            "page": page_number,
                            "total_pages": total_pages,
                        },
                    )
                )

    return documents
