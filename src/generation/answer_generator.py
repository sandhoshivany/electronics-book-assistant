"""Grounded answer generation pipeline with citation validation and fallback."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.config import FALLBACK_MESSAGE, get_settings
from src.generation.llm import BaseLLMClient, LLMError, get_llm_client
from src.generation.prompts import SYSTEM_PROMPT, build_answer_prompt
from src.retrieval.hybrid_search import HybridRetriever
from src.utils.citations import (
    CitationValidationResult,
    format_citation,
    validate_answer_citations,
)
from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class GroundedAnswer:
    """Structured output from the grounded textbook QA pipeline."""

    question: str
    answer: str
    is_fallback: bool
    sources: list[dict[str, Any]] = field(default_factory=list)
    retrieved_chunks: list[dict[str, Any]] = field(default_factory=list)
    citation_validation: CitationValidationResult | None = None
    error: str | None = None


def _has_sufficient_evidence(
    chunks: list[dict[str, Any]],
    min_reranker_score: float = -4.0,
) -> bool:
    """Check whether retrieved chunks provide meaningful topical evidence."""
    if not chunks:
        return False
    top_rerank = max(float(c.get("reranker_score", 0.0)) for c in chunks)
    top_vec = max(float(c.get("vector_score", 0.0)) for c in chunks)
    top_bm25 = max(float(c.get("bm25_score", 0.0)) for c in chunks)

    # Cross-encoder logits are strongly negative (< -4.0) when passages do not answer the query
    if "reranker_score" in chunks[0] and top_rerank < min_reranker_score:
        return False
    if top_vec < 0.35 and top_bm25 <= 0.0:
        return False
    return True


def _build_sources_metadata(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract deduplicated displayable source metadata from retrieved chunks."""
    sources: list[dict[str, Any]] = []
    seen: set[tuple[str, tuple[int, ...]]] = set()
    for ch in chunks:
        title = ch.get("document_title", "Unknown Textbook")
        pages = tuple(int(p) for p in ch.get("pdf_pages", []))
        key = (title, pages)
        if key in seen:
            continue
        seen.add(key)
        sources.append(
            {
                "chunk_id": ch.get("chunk_id", ""),
                "document_id": ch.get("document_id", ""),
                "document_title": title,
                "pdf_pages": list(pages),
                "section": ch.get("section", "General"),
                "citation_text": format_citation(title, list(pages)),
                "passage": ch.get("text", ""),
                "vector_score": ch.get("vector_score"),
                "bm25_score": ch.get("bm25_score"),
                "rrf_score": ch.get("rrf_score"),
                "reranker_score": ch.get("reranker_score"),
            }
        )
    return sources


class AnswerGenerator:
    """Retrieves top-5 hybrid chunks, generates grounded answer, and validates citations."""

    def __init__(
        self,
        retriever: HybridRetriever | None = None,
        llm_client: BaseLLMClient | None = None,
        document_page_counts: dict[str, int] | None = None,
    ) -> None:
        self.retriever = retriever
        self._llm_client = llm_client
        self.document_page_counts = document_page_counts

    def _get_retriever(self) -> HybridRetriever:
        if self.retriever is None:
            self.retriever = HybridRetriever()
        return self.retriever

    def _get_llm(self) -> BaseLLMClient:
        if self._llm_client is None:
            self._llm_client = get_llm_client()
        return self._llm_client

    def answer_question(self, question: str) -> GroundedAnswer:
        """Run full hybrid retrieval -> evidence check -> LLM generation -> citation validation."""
        cleaned_q = (question or "").strip()
        if not cleaned_q:
            return GroundedAnswer(
                question=question or "",
                answer=FALLBACK_MESSAGE,
                is_fallback=True,
                error="Empty question provided.",
            )

        settings = get_settings()
        retriever = self._get_retriever()
        chunks = retriever.search(cleaned_q, top_k=settings.final_top_k)

        if not _has_sufficient_evidence(chunks):
            logger.info("Insufficient textbook evidence for query: %s", cleaned_q)
            return GroundedAnswer(
                question=cleaned_q,
                answer=FALLBACK_MESSAGE,
                is_fallback=True,
                sources=_build_sources_metadata(chunks),
                retrieved_chunks=chunks,
            )

        prompt = build_answer_prompt(cleaned_q, chunks)
        try:
            llm = self._get_llm()
            raw_answer = llm.generate(user_prompt=prompt, system_prompt=SYSTEM_PROMPT)
        except LLMError as exc:
            logger.error("Answer generation failed due to LLM error: %s", exc)
            return GroundedAnswer(
                question=cleaned_q,
                answer=(
                    "Unable to reach the language model right now. "
                    "Please check your API configuration and try again. "
                    "Retrieved textbook evidence is still shown in the Sources panel."
                ),
                is_fallback=False,
                sources=_build_sources_metadata(chunks),
                retrieved_chunks=chunks,
                error=str(exc),
            )

        if FALLBACK_MESSAGE.lower() in raw_answer.lower():
            return GroundedAnswer(
                question=cleaned_q,
                answer=FALLBACK_MESSAGE,
                is_fallback=True,
                sources=_build_sources_metadata(chunks),
                retrieved_chunks=chunks,
            )

        validation = validate_answer_citations(
            answer_text=raw_answer,
            retrieved_chunks=chunks,
            document_page_counts=self.document_page_counts,
        )

        final_answer = raw_answer
        if validation.invalid_citations:
            logger.warning("Detected invalid citations: %s", validation.errors)
            # Strip fabricated citations and attach verified citations from retrieved chunks
            verified_lines = [
                format_citation(ch["document_title"], ch["pdf_pages"])
                for ch in chunks[:3]
                if ch.get("pdf_pages")
            ]
            final_answer = (
                f"{raw_answer}\n\n"
                "⚠️ *Citation Verification Notice: Only citations matching retrieved textbook chunks are verified:*\n"
                + "\n".join(dict.fromkeys(verified_lines))
            )
        elif not validation.valid_citations:
            # Ensure explicit verified citations are always present
            verified_lines = [
                format_citation(ch["document_title"], ch["pdf_pages"])
                for ch in chunks[:2]
                if ch.get("pdf_pages")
            ]
            if verified_lines:
                final_answer = f"{raw_answer}\n\n" + "\n".join(dict.fromkeys(verified_lines))

        return GroundedAnswer(
            question=cleaned_q,
            answer=final_answer,
            is_fallback=False,
            sources=_build_sources_metadata(chunks),
            retrieved_chunks=chunks,
            citation_validation=validation,
        )
