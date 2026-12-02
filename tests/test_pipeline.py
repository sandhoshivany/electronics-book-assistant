"""End-to-end tests for the Electronics Book Assistant pipeline (Phases 5, 6, 9)."""

from __future__ import annotations

import pytest

from src.calculator.numerical_pipeline import classify_question
from src.config import FALLBACK_MESSAGE, get_settings
from src.generation.llm import LLMError
from src.pipeline import ElectronicsAssistantPipeline


class _FakeGroundedLLM:
    """Deterministic mock LLM that echoes grounded citations from provided prompt."""

    def generate(self, user_prompt: str, system_prompt: str = "", temperature: float = 0.1) -> str:
        # Extract the first chunk's document title and first page from prompt context
        import re
        m = re.search(r"Document:\s*(.+?)\s*\|\s*PDF Page\(s\):\s*(\d+)", user_prompt)
        if m:
            doc_title, page = m.group(1).strip(), int(m.group(2))
            return (
                "### Direct Answer\n"
                "Ohm's law states that voltage equals current multiplied by resistance.\n\n"
                "### Explanation\n"
                "Current is directly proportional to voltage and inversely proportional to resistance.\n\n"
                "### Relevant Formula\n"
                "`V = I * R`\n\n"
                "### Citations & Supporting Evidence\n"
                f"**Source:** {doc_title} — PDF Page {page}."
            )
        return FALLBACK_MESSAGE


class _FailingLLM:
    def generate(self, user_prompt: str, system_prompt: str = "", temperature: float = 0.1) -> str:
        raise LLMError("Simulated API outage")


def test_question_classification():
    assert classify_question("What is Kirchhoff's voltage law?") == "conceptual"
    assert classify_question("Calculate the current for a 9 V battery and 40 Ω resistor.") == "numerical"
    assert classify_question("Explain Ohm's law and calculate the current for 12 V and 6 Ω.") == "mixed"


def test_end_to_end_pipeline_with_real_indexes():
    settings = get_settings()
    if not settings.faiss_index_path.exists() or not settings.bm25_index_path.exists():
        pytest.skip("Indexes not built yet")

    pipeline = ElectronicsAssistantPipeline(llm_client=_FakeGroundedLLM())

    # 1. Empty / invalid question
    empty_res = pipeline.ask("   ")
    assert empty_res.is_fallback
    assert empty_res.error is not None

    # 2. Conceptual question grounded in retrieved chunks
    conc_res = pipeline.ask("What is Ohm's law?")
    assert not conc_res.is_fallback
    assert len(conc_res.retrieved_chunks) == 5
    assert "**Source:**" in conc_res.answer_markdown

    # 3. Numerical Ohm's Law calculation via SymPy with textbook citation
    num_res = pipeline.ask("Calculate the current when a 9 V battery powers a 40 Ω resistor.")
    assert not num_res.is_fallback
    assert not num_res.needs_clarification
    assert num_res.numerical_markdown is not None
    assert "0.225 A" in num_res.numerical_markdown
    assert "**Textbook Reference:**" in num_res.numerical_markdown

    # 4. Numerical missing information triggers clarification
    clarify_res = pipeline.ask("Calculate the current connected to a 12 V source.")
    assert clarify_res.needs_clarification

    # 5. Missing-evidence out-of-domain question triggers exact fallback
    oob_res = pipeline.ask("What is the recipe for chocolate chip cookies in quantum baking?")
    assert oob_res.is_fallback
    assert oob_res.answer_markdown == FALLBACK_MESSAGE

    # 6. API failure handled gracefully without crashing
    failing_pipeline = ElectronicsAssistantPipeline(
        retriever=pipeline.retriever,
        llm_client=_FailingLLM(),
    )
    api_err_res = failing_pipeline.ask("Explain the depletion region in a PN junction.")
    assert api_err_res.error is not None
    assert len(api_err_res.sources) > 0
