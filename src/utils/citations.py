"""Citation formatting and evidence validation utilities."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


SOURCE_LINE_PATTERN = re.compile(
    r"(?:\*\*Source:\*\*|Source:)\s*(.+?)\s*[—–-]+\s*PDF\s+Pages?\s*(\d+(?:\s*,\s*\d+)*)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CitationValidationResult:
    """Result of validating citations against retrieved evidence and PDF metadata."""

    is_valid: bool
    valid_citations: list[dict[str, Any]]
    invalid_citations: list[dict[str, Any]]
    errors: list[str]


def format_citation(document_title: str, pdf_page: int | list[int]) -> str:
    """Format a standardized textbook citation using 1-based PDF page numbers."""
    if isinstance(pdf_page, list):
        if len(pdf_page) == 1:
            page_str = f"PDF Page {pdf_page[0]}"
        else:
            pages = ", ".join(str(p) for p in pdf_page)
            page_str = f"PDF Pages {pages}"
    else:
        page_str = f"PDF Page {pdf_page}"
    return f"**Source:** {document_title} — {page_str}."


def extract_citations_from_text(answer_text: str) -> list[tuple[str, int]]:
    """Extract (document_title, pdf_page) pairs from formatted citation lines."""
    found: list[tuple[str, int]] = []
    for match in SOURCE_LINE_PATTERN.finditer(answer_text or ""):
        title = match.group(1).strip().rstrip(".")
        pages_raw = match.group(2)
        for num_str in re.findall(r"\d+", pages_raw):
            found.append((title, int(num_str)))
    return found


def build_retrieved_page_index(
    retrieved_chunks: list[dict[str, Any]],
) -> dict[str, set[int]]:
    """Map normalized document titles (and IDs) to sets of retrieved PDF pages."""
    index: dict[str, set[int]] = {}
    for chunk in retrieved_chunks:
        title = str(chunk.get("document_title", "")).strip()
        doc_id = str(chunk.get("document_id", "")).strip()
        pages = [int(p) for p in chunk.get("pdf_pages", []) if str(p).isdigit()]
        for key in (title, title.lower(), doc_id, doc_id.lower()):
            if key:
                index.setdefault(key, set()).update(pages)
    return index


def validate_citations(
    cited_sources: list[dict[str, Any]],
    retrieved_chunks: list[dict[str, Any]],
    document_page_counts: dict[str, int] | None = None,
) -> CitationValidationResult:
    """Validate that every cited source exists in the corpus and retrieved evidence.

    Checks:
    1. Cited document exists in retrieved chunks (and in document_page_counts if given).
    2. Cited PDF page is a positive integer within the textbook's actual page count.
    3. Cited (document, page) matches at least one retrieved chunk's metadata.
    """
    retrieved_index = build_retrieved_page_index(retrieved_chunks)
    normalized_counts: dict[str, int] = {}
    if document_page_counts:
        for title, count in document_page_counts.items():
            normalized_counts[title.strip().lower()] = int(count)

    valid: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []
    errors: list[str] = []

    for item in cited_sources:
        doc_title = str(item.get("document_title", "")).strip()
        raw_page = item.get("pdf_page")
        try:
            page_num = int(raw_page)
        except (TypeError, ValueError):
            errors.append(f"Invalid PDF page number {raw_page!r} for {doc_title!r}.")
            invalid.append(item)
            continue

        title_key = doc_title.lower()
        if normalized_counts:
            if title_key not in normalized_counts:
                errors.append(f"Cited document {doc_title!r} does not exist in corpus.")
                invalid.append(item)
                continue
            max_pages = normalized_counts[title_key]
            if page_num < 1 or page_num > max_pages:
                errors.append(
                    f"Cited PDF page {page_num} is out of range (1..{max_pages}) for {doc_title!r}."
                )
                invalid.append(item)
                continue

        if title_key not in retrieved_index:
            errors.append(f"Cited document {doc_title!r} was not in retrieved evidence.")
            invalid.append(item)
            continue

        if page_num not in retrieved_index[title_key]:
            errors.append(
                f"Cited PDF page {page_num} for {doc_title!r} does not match retrieved chunks."
            )
            invalid.append(item)
            continue

        valid.append({"document_title": doc_title, "pdf_page": page_num})

    return CitationValidationResult(
        is_valid=len(invalid) == 0 and len(errors) == 0,
        valid_citations=valid,
        invalid_citations=invalid,
        errors=errors,
    )


def validate_answer_citations(
    answer_text: str,
    retrieved_chunks: list[dict[str, Any]],
    document_page_counts: dict[str, int] | None = None,
) -> CitationValidationResult:
    """Parse citation lines from an LLM answer and validate them against evidence."""
    parsed = extract_citations_from_text(answer_text)
    cited_dicts = [{"document_title": t, "pdf_page": p} for t, p in parsed]
    return validate_citations(cited_dicts, retrieved_chunks, document_page_counts)
