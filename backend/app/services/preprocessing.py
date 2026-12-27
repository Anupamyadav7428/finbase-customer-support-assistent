import re
import hashlib
from collections import defaultdict

from langchain_core.documents import Document
import sys
from ..config import (
    INSPECTION_CONTENT_PREVIEW_LENGTH,
    INSPECTION_SAMPLES_PER_SOURCE,
    INSPECTION_SEPARATOR_WIDTH,
    PRODUCT_CATEGORIES,
    UNKNOWN_CATEGORY,
    UNKNOWN_SOURCE,
)

sys.stdout.reconfigure(encoding="utf-8")

SECTION_PATTERN = re.compile(
    r"(?m)^(Section\s+[\w.-]+:.*|"
    r"\d+(?:\.\d+)*\s+[A-Z][^\n]*)$"
)

CLAUSE_PATTERN = re.compile(
    r"\bClause\s+([A-Z]+(?:-[A-Z]+)*-\d{3,4})\b"
)

POLICY_PATTERN = re.compile(
    r"\b(?:Policy|Rule|Protocol|Standard)\s*"
    r"(?:ID|Code|No\.?)?\s*[:#-]?\s*"
    r"([A-Z0-9-]+)\b",
    re.IGNORECASE,
)

# Common PDF page numbering patterns
PAGE_NUMBER_PATTERN = re.compile(
    r"^\s*(?:Page\s+)?\d+\s*(?:of\s+\d+)?\s*$",
    re.IGNORECASE,
)

# Financial information: used to avoid accidentally removing
# important financial data during cleanup.
FINANCIAL_PATTERN = re.compile(
    r"₹[\d,]+(?:\.\d+)?"
    r"|\d+(?:\.\d+)?%"
    r"|\bT\s*\+\s*\d+\b"
    r"|\b\d+(?:\.\d+)?\s*(?:months?|years?|days?)\b",
    re.IGNORECASE,
)


# -------------------- Text Cleaning --------------------

def clean_whitespace(text: str) -> str:
    """Normalize spaces while preserving paragraph structure."""

    text = text.replace("\xa0", " ")
    text = text.replace("\u200b", "")

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def remove_page_numbers(text: str) -> str:
    """Remove standalone page numbering lines."""

    lines = text.splitlines()

    return "\n".join(
        line
        for line in lines
        if not PAGE_NUMBER_PATTERN.fullmatch(line)
    )


def fix_broken_words(text: str) -> str:
    """
    Join words broken by PDF line wrapping.

    Example:
    interest calcu-
    lation -> interest calculation
    """

    return re.sub(
        r"([a-zA-Z])-\n([a-zA-Z])",
        r"\1\2",
        text,
    )


def fix_currency_symbols(text: str) -> str:
    """Fix rupee symbol extraction errors."""

    return re.sub(
        r"(?<![A-Za-z0-9])I(?=\d)",
        "₹",
        text,
    )


def join_wrapped_lines(text: str) -> str:
    """
    Join wrapped sentences without merging headings,
    paragraphs, questions or table rows blindly.
    """

    lines = text.splitlines()
    result = []

    for line in lines:
        line = line.strip()

        if not line:
            if result and result[-1] != "":
                result.append("")
            continue

        previous = result[-1] if result else ""

        is_heading = bool(SECTION_PATTERN.match(line))
        is_table_row = "|" in line or "\t" in line
        is_bullet = line.startswith(("•", "-", "*"))
        is_new_question = bool(re.match(r"Q\d{3}:", line))

        can_join = (
            previous
            and previous != ""
            and not previous.endswith((".", ":", "]"))
            and not is_heading
            and not is_table_row
            and not is_bullet
            and not is_new_question
        )

        if can_join:
            result[-1] += " " + line
        else:
            result.append(line)

    return "\n".join(result)


def clean_text(text: str) -> str:
    """Apply all text-cleaning operations."""

    text = fix_broken_words(text)
    text = fix_currency_symbols(text)
    text = remove_page_numbers(text)
    text = clean_whitespace(text)
    text = join_wrapped_lines(text)

    return clean_whitespace(text)


# -------------------- Metadata Extraction --------------------

def extract_section(text: str) -> str:
    """Extract the first section heading."""

    match = SECTION_PATTERN.search(text)

    return match.group(1).strip() if match else ""


def extract_clause(text: str) -> str:
    """Extract policy clause identifier."""

    match = CLAUSE_PATTERN.search(text)

    return match.group(1) if match else ""


def extract_policy_code(text: str) -> str:
    """Extract policy code when available."""

    match = POLICY_PATTERN.search(text)

    return match.group(1) if match else ""


def get_product_category(source: str) -> str:
    """Return category based on PDF filename."""

    return PRODUCT_CATEGORIES.get(source, UNKNOWN_CATEGORY)


# -------------------- Duplicate Detection --------------------

def get_duplicate_key(text: str) -> str:
    """
    Generate a fingerprint for exact normalized duplicates.

    Documents are tagged, not deleted.
    """

    normalized = re.sub(r"\s+", " ", text).strip().lower()

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


# -------------------- Main Preprocessing --------------------

def preprocess_text(docs: list[Document]) -> list[Document]:
    """
    Clean extracted PDF documents and enrich metadata.

    Input:
        Extracted LangChain Documents.

    Output:
        Cleaned LangChain Documents with source references.
    """

    processed_docs = []
    duplicate_groups = defaultdict(list)

    for doc in docs:

        source = doc.metadata.get("source", UNKNOWN_SOURCE)
        source = source.replace("\\", "/").split("/")[-1]

        page = doc.metadata.get("page", 0)

        cleaned_text = clean_text(doc.page_content)

        if not cleaned_text:
            continue

        section = extract_section(cleaned_text)
        clause = extract_clause(cleaned_text)
        policy_code = extract_policy_code(cleaned_text)

        duplicate_key = get_duplicate_key(cleaned_text)

        metadata = {
            **doc.metadata,
            "source": source,
            "page": page + 1,
            "section": section,
            "clause": clause,
            "policy_code": policy_code,
            "product_category": get_product_category(source),
            "duplicate_key": duplicate_key,
        }

        cleaned_doc = Document(
            page_content=cleaned_text,
            metadata=metadata,
        )

        processed_docs.append(cleaned_doc)

        duplicate_groups[duplicate_key].append(cleaned_doc)

    # -------------------- Duplicate Report --------------------

    duplicate_candidates = {
        key: group
        for key, group in duplicate_groups.items()
        if len(group) > 1
    }

    print(f"Original documents: {len(docs)}")
    print(f"Processed documents: {len(processed_docs)}")
    print(f"Duplicate groups: {len(duplicate_candidates)}")

    return processed_docs


# -------------------- Data Quality Inspection --------------------

def inspect_documents(
    docs: list[Document],
    samples_per_source: int = INSPECTION_SAMPLES_PER_SOURCE,
) -> None:
    """Print sample cleaned records from each PDF."""

    source_samples = defaultdict(list)

    for doc in docs:
        source = doc.metadata["source"]

        if len(source_samples[source]) < samples_per_source:
            source_samples[source].append(doc)

    for source, samples in source_samples.items():

        print(f"\n{'=' * INSPECTION_SEPARATOR_WIDTH}")
        print(f"Source: {source}")
        print(f"{'=' * INSPECTION_SEPARATOR_WIDTH}")

        for doc in samples:
            print(f"Page: {doc.metadata['page']}")
            print(f"Section: {doc.metadata['section']}")
            print(f"Clause: {doc.metadata['clause']}")
            print(f"Category: {doc.metadata['product_category']}")
            print(
                "Content:\n"
                f"{doc.page_content[:INSPECTION_CONTENT_PREVIEW_LENGTH]}"
            )
            print("-" * INSPECTION_SEPARATOR_WIDTH)