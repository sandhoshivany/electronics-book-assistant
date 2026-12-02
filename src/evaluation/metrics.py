"""Retrieval evaluation metrics (Top-5 Hit Rate and comparison summaries)."""

from __future__ import annotations

from typing import Any


def is_top_k_hit(
    retrieved_chunks: list[dict[str, Any]],
    expected_document_id: str,
    expected_pages: list[int],
    k: int = 5,
) -> bool:
    """Return True if any of the first k chunks matches expected document and page."""
    expected_set = {int(p) for p in expected_pages}
    for ch in retrieved_chunks[:k]:
        if ch.get("document_id") != expected_document_id:
            continue
        chunk_pages = {int(p) for p in ch.get("pdf_pages", [])}
        if expected_set & chunk_pages:
            return True
    return False


def compute_hit_rate(hits: list[bool]) -> float:
    """Compute Top-K Hit Rate percentage = (hits / total) * 100."""
    if not hits:
        return 0.0
    return (sum(1 for h in hits if h) / len(hits)) * 100.0


def first_relevant_rank(
    retrieved_chunks: list[dict[str, Any]],
    expected_document_id: str,
    expected_pages: list[int],
    k: int = 5,
) -> int | None:
    """Return 1-based rank of the first relevant chunk within top k, or None."""
    expected_set = {int(p) for p in expected_pages}
    for rank, ch in enumerate(retrieved_chunks[:k], start=1):
        if ch.get("document_id") != expected_document_id:
            continue
        chunk_pages = {int(p) for p in ch.get("pdf_pages", [])}
        if expected_set & chunk_pages:
            return rank
    return None


def compute_mrr(ranks: list[int | None]) -> float:
    """Compute Mean Reciprocal Rank (MRR@K)."""
    if not ranks:
        return 0.0
    return sum((1.0 / r) if r else 0.0 for r in ranks) / len(ranks)
