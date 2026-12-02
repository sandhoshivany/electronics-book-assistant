"""Streamlit UI tests for example-question population, submission, and empty validation."""

from __future__ import annotations

import re
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

from src.config import get_settings


class _GroundedMockLLM:
    """Mock LLM returning a citation-valid answer from the retrieved context."""

    def generate(self, user_prompt: str, system_prompt: str = "", temperature: float = 0.1) -> str:
        m = re.search(r"Document:\s*(.+?)\s*\|\s*PDF Page\(s\):\s*(\d+)", user_prompt)
        doc_title = m.group(1).strip() if m else "DC Electrical Circuit Analysis: A Practical Approach"
        page = int(m.group(2)) if m else 78
        return (
            "### Direct Answer\n"
            "Grounded textbook answer based on retrieved evidence.\n\n"
            "### Citations & Supporting Evidence\n"
            f"**Source:** {doc_title} — PDF Page {page}."
        )


def test_example_questions_populate_submit_and_empty_rejected():
    settings = get_settings()
    if not settings.faiss_index_path.exists() or not settings.bm25_index_path.exists():
        pytest.skip("Indexes not built yet")

    with patch("src.generation.answer_generator.get_llm_client", return_value=_GroundedMockLLM()):
        at = AppTest.from_file("app.py", default_timeout=60)
        at.run()
        assert not at.exception

        # 1. Empty question must still be rejected
        at.button("FormSubmitter:ask_form-Ask").click().run()
        assert any(
            "Please enter a valid electronics question before submitting." in w.value
            for w in at.warning
        )

        # Whitespace-only question must also be rejected
        at.text_input("question_input").set_value("   ").run()
        at.button("FormSubmitter:ask_form-Ask").click().run()
        assert any(
            "Please enter a valid electronics question before submitting." in w.value
            for w in at.warning
        )

        # 2. All three example questions populate the input and reach the pipeline
        for idx in range(3):
            btn_key = f"example_btn_{idx}"
            expected_q = at.button(btn_key).label

            at.button(btn_key).click().run()
            assert not at.exception
            assert at.text_input("question_input").value == expected_q
            assert not any(
                "Please enter a valid electronics question" in w.value for w in at.warning
            )

            at.button("FormSubmitter:ask_form-Ask").click().run()
            assert not at.exception
            assert not any(
                "Please enter a valid electronics question" in w.value for w in at.warning
            )

            # Verify the question reached the pipeline and rendered in history
            markdown_text = "\n".join(m.value for m in at.markdown)
            assert expected_q in markdown_text

        # Confirm the numerical example (button 1: 9 V, 40 ohm) produced SymPy's 0.225 A result
        full_md = "\n".join(m.value for m in at.markdown)
        assert "0.225 A" in full_md
