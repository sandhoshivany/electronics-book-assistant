"""Unified end-to-end Electronics Book Assistant orchestration pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from src.calculator.numerical_pipeline import (
    NumericalPipeline,
    NumericalPipelineResult,
    QuestionCategory,
    classify_question,
)
from src.config import FALLBACK_MESSAGE, get_settings
from src.generation.answer_generator import AnswerGenerator, GroundedAnswer, _build_sources_metadata
from src.generation.llm import BaseLLMClient
from src.retrieval.hybrid_search import HybridRetriever
from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class AssistantResponse:
    """Unified response returned to Streamlit UI and tests."""

    question: str
    category: QuestionCategory
    answer_markdown: str
    numerical_markdown: str | None = None
    is_fallback: bool = False
    needs_clarification: bool = False
    sources: list[dict[str, Any]] = field(default_factory=list)
    retrieved_chunks: list[dict[str, Any]] = field(default_factory=list)
    calculation_steps: list[str] = field(default_factory=list)
    error: str | None = None


def load_document_page_counts() -> dict[str, int]:
    """Load exact textbook titles and page counts from pages.jsonl if present."""
    settings = get_settings()
    if not settings.pages_path.exists():
        return {}
    counts: dict[str, int] = {}
    with settings.pages_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            title = rec.get("document_title", "")
            total = int(rec.get("total_pages", 0))
            if title and total > 0:
                counts[title] = total
    return counts


class ElectronicsAssistantPipeline:
    """Routes student queries through hybrid retrieval, grounded LLM QA, and SymPy solver."""

    def __init__(
        self,
        retriever: HybridRetriever | None = None,
        llm_client: BaseLLMClient | None = None,
        document_page_counts: dict[str, int] | None = None,
    ) -> None:
        self.retriever = retriever or HybridRetriever()
        self.doc_counts = document_page_counts if document_page_counts is not None else load_document_page_counts()
        self.answer_generator = AnswerGenerator(
            retriever=self.retriever,
            llm_client=llm_client,
            document_page_counts=self.doc_counts,
        )
        self.numerical_pipeline = NumericalPipeline(retriever=self.retriever)

    def ask(self, question: str) -> AssistantResponse:
        """Process any student question (conceptual, numerical, or mixed)."""
        cleaned = (question or "").strip()
        if not cleaned or len(cleaned) < 2:
            return AssistantResponse(
                question=question or "",
                category="conceptual",
                answer_markdown="Please enter a valid electronics question.",
                is_fallback=True,
                error="Empty or invalid question.",
            )

        category = classify_question(cleaned)
        logger.info("Classified query (%s): %s", category, cleaned)

        if category == "numerical":
            num_res: NumericalPipelineResult = self.numerical_pipeline.solve(cleaned)
            if num_res.answered and num_res.calculation is not None:
                return AssistantResponse(
                    question=cleaned,
                    category=category,
                    answer_markdown=num_res.formatted_response,
                    numerical_markdown=num_res.formatted_response,
                    is_fallback=False,
                    sources=_build_sources_metadata(num_res.retrieved_chunks),
                    retrieved_chunks=num_res.retrieved_chunks,
                    calculation_steps=num_res.calculation.calculation_steps,
                )
            if num_res.needs_clarification:
                return AssistantResponse(
                    question=cleaned,
                    category=category,
                    answer_markdown=num_res.formatted_response,
                    needs_clarification=True,
                    sources=_build_sources_metadata(num_res.retrieved_chunks),
                    retrieved_chunks=num_res.retrieved_chunks,
                )
            # Fall back to textbook-grounded QA if outside deterministic SymPy registry
            qa_res: GroundedAnswer = self.answer_generator.answer_question(cleaned)
            return AssistantResponse(
                question=cleaned,
                category=category,
                answer_markdown=qa_res.answer,
                is_fallback=qa_res.is_fallback,
                sources=qa_res.sources,
                retrieved_chunks=qa_res.retrieved_chunks,
                error=qa_res.error,
            )

        if category == "mixed":
            num_res = self.numerical_pipeline.solve(cleaned)
            qa_res = self.answer_generator.answer_question(cleaned)
            if num_res.answered and num_res.calculation is not None:
                combined_sources = _build_sources_metadata(
                    num_res.retrieved_chunks + qa_res.retrieved_chunks
                )
                return AssistantResponse(
                    question=cleaned,
                    category=category,
                    answer_markdown=qa_res.answer if not qa_res.error else num_res.formatted_response,
                    numerical_markdown=num_res.formatted_response,
                    is_fallback=False,
                    sources=combined_sources,
                    retrieved_chunks=qa_res.retrieved_chunks or num_res.retrieved_chunks,
                    calculation_steps=num_res.calculation.calculation_steps,
                    error=qa_res.error,
                )
            return AssistantResponse(
                question=cleaned,
                category=category,
                answer_markdown=qa_res.answer,
                numerical_markdown=num_res.formatted_response if num_res.needs_clarification else None,
                is_fallback=qa_res.is_fallback,
                needs_clarification=num_res.needs_clarification,
                sources=qa_res.sources,
                retrieved_chunks=qa_res.retrieved_chunks,
                error=qa_res.error,
            )

        # Conceptual query
        qa_res = self.answer_generator.answer_question(cleaned)
        return AssistantResponse(
            question=cleaned,
            category=category,
            answer_markdown=qa_res.answer,
            is_fallback=qa_res.is_fallback,
            sources=qa_res.sources,
            retrieved_chunks=qa_res.retrieved_chunks,
            error=qa_res.error,
        )
