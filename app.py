"""Streamlit user interface for the Electronics Book Assistant."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import streamlit as st

from src.config import get_settings
from src.pipeline import AssistantResponse, ElectronicsAssistantPipeline, load_document_page_counts

st.set_page_config(
    page_title="Electronics Book Assistant",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle, clean academic styling
st.markdown(
    """
    <style>
    .stApp {
        font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    }
    .answer-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #1e40af;
        border-radius: 8px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.75rem;
    }
    .calc-card {
        background-color: #f0fdf4;
        border: 1px solid #bbf7d0;
        border-left: 4px solid #15803d;
        border-radius: 8px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.75rem;
    }
    .source-card {
        background-color: #ffffff;
        border: 1px solid #cbd5e1;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.65rem;
    }
    .badge {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background-color: #e0e7ff;
        color: #1e3a8a;
        margin-right: 0.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading retrieval indexes and BGE models...")
def load_pipeline() -> ElectronicsAssistantPipeline:
    """Load and cache the retrieval + generation + SymPy pipeline once per session."""
    return ElectronicsAssistantPipeline()


def load_evaluation_results() -> dict[str, Any] | None:
    """Load actual retrieval evaluation results if generated."""
    settings = get_settings()
    if not settings.eval_results_path.exists():
        return None
    with settings.eval_results_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def render_source_cards(sources: list[dict[str, Any]]) -> None:
    """Render structured, verifiable textbook source cards."""
    if not sources:
        st.info("No supporting textbook passages were retrieved for this query.")
        return

    for idx, src in enumerate(sources, start=1):
        pages = ", ".join(str(p) for p in src.get("pdf_pages", []))
        title = src.get("document_title", "Unknown Textbook")
        section = src.get("section", "General")

        vec_s = src.get("vector_score")
        bm25_s = src.get("bm25_score")
        rrf_s = src.get("rrf_score")
        rerank_s = src.get("reranker_score")

        score_parts = []
        if rerank_s is not None:
            score_parts.append(f"Reranker: {rerank_s:.3f}")
        if rrf_s is not None:
            score_parts.append(f"RRF: {rrf_s:.5f}")
        if vec_s is not None:
            score_parts.append(f"Vector: {vec_s:.3f}")
        if bm25_s is not None:
            score_parts.append(f"BM25: {bm25_s:.2f}")
        score_line = " | ".join(score_parts)

        with st.container(border=True):
            st.markdown(f"**[{idx}] {title}** — **PDF Page {pages}**")
            st.caption(f"Section: {section}" + (f"  •  {score_line}" if score_line else ""))
            st.text(src.get("passage", "").strip())


def render_sidebar() -> None:
    """Display project metadata, supported textbooks, and retrieval info."""
    settings = get_settings()
    doc_counts = load_document_page_counts()

    with st.sidebar:
        st.header("About the Assistant")
        st.write(
            "An evidence-grounded AI study assistant for diploma and B.E. electronics "
            "students. Answers are retrieved from James M. Fiore's textbooks, cited by "
            "exact 1-based PDF page number, and numerical problems are verified with SymPy."
        )

        st.divider()
        st.subheader("Supported Textbooks")
        if doc_counts:
            for title, pages in doc_counts.items():
                st.markdown(f"- **{title}** ({pages} PDF pages)")
        else:
            st.warning("Run PDF extraction first to inspect textbook page counts.")

        st.divider()
        st.subheader("Search & Retrieval Pipeline")
        st.markdown(
            f"- **Embeddings:** `{settings.embedding_model}` (FAISS)\n"
            f"- **Keyword Search:** BM25Okapi\n"
            f"- **Hybrid Fusion:** RRF (`k = {settings.rrf_k}`) → Top {settings.rerank_candidates}\n"
            f"- **Reranker:** `{settings.reranker_model}` → Top {settings.final_top_k}\n"
            f"- **Calculator:** SymPy symbolic solver (no LLM arithmetic)"
        )

        st.divider()
        if st.button("Clear Conversation", width="stretch"):
            st.session_state.history = []
            st.rerun()


def render_evaluation_tab() -> None:
    """Render reproducible Vector-only vs Hybrid + Reranking evaluation metrics."""
    st.subheader("Retrieval Evaluation: Baseline vs. Hybrid + Reranking")
    results = load_evaluation_results()
    if not results:
        st.warning(
            "Evaluation results not found yet. Run `python -m src.evaluation.evaluator` "
            "to generate `data/evaluation/results.json`."
        )
        return

    summary = results["summary"]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Questions Tested", summary["questions_tested"])
    col2.metric(
        "Vector-Only Top-5 Hit Rate",
        f"{summary['vector_top5_hit_rate']:.2f}%",
        f"{summary['vector_top5_hits']}/{summary['questions_tested']} hits",
    )
    col3.metric(
        "Hybrid + Rerank Top-5 Hit Rate",
        f"{summary['hybrid_top5_hit_rate']:.2f}%",
        f"{summary['hybrid_top5_hits']}/{summary['questions_tested']} hits",
    )
    col4.metric(
        "Improvement",
        f"{summary['improvement_percentage_points']:+.2f} pp",
    )

    st.markdown("### Summary Comparison")
    summary_df = pd.DataFrame(
        [
            {
                "Metric": "Questions tested",
                "Vector-only": str(summary["questions_tested"]),
                "Hybrid + Reranking": str(summary["questions_tested"]),
            },
            {
                "Metric": "Top-5 hits",
                "Vector-only": str(summary["vector_top5_hits"]),
                "Hybrid + Reranking": str(summary["hybrid_top5_hits"]),
            },
            {
                "Metric": "Top-5 hit rate (%)",
                "Vector-only": f"{summary['vector_top5_hit_rate']:.2f}%",
                "Hybrid + Reranking": f"{summary['hybrid_top5_hit_rate']:.2f}%",
            },
            {
                "Metric": "Top-1 hit rate (%)",
                "Vector-only": f"{summary.get('vector_top1_hit_rate', 0.0):.2f}%",
                "Hybrid + Reranking": f"{summary.get('hybrid_top1_hit_rate', 0.0):.2f}%",
            },
            {
                "Metric": "MRR@5",
                "Vector-only": f"{summary.get('vector_mrr_at_5', 0.0):.4f}",
                "Hybrid + Reranking": f"{summary.get('hybrid_mrr_at_5', 0.0):.4f}",
            },
        ]
    )
    st.table(summary_df)

    st.markdown("### Question-wise Comparison")
    rows = []
    for q in results["questions"]:
        rows.append(
            {
                "ID": q["id"],
                "Topic": q["topic"],
                "Question": q["question"],
                "Expected Book": q["expected_document_title"],
                "Expected Page(s)": ", ".join(str(p) for p in q["expected_pages"]),
                "Vector-only Hit": "✅" if q["vector_hit"] else "❌",
                "Hybrid Hit": "✅" if q["hybrid_hit"] else "❌",
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _select_example(example_text: str) -> None:
    """Populate the question input when an example button is clicked."""
    st.session_state["question_input"] = example_text


def main() -> None:
    render_sidebar()

    st.title("⚡ Electronics Book Assistant")
    st.caption(
        "Grounded Q&A and SymPy Numerical Problem Solver using James M. Fiore's "
        "DC Electrical Circuit Analysis & Semiconductor Devices textbooks."
    )

    if "history" not in st.session_state:
        st.session_state.history = []
    if "question_input" not in st.session_state:
        st.session_state.question_input = ""

    tab_chat, tab_eval = st.tabs(["Ask the Textbooks", "Evaluation Results"])

    with tab_chat:
        with st.expander("Example Questions", expanded=False):
            ex_cols = st.columns(3)
            examples = [
                "State Ohm's law and explain the relationship between voltage, current, and resistance.",
                "Calculate the current when a 9 V battery powers a 40 Ω resistor.",
                "How does a depletion region form at a PN junction?",
            ]
            for idx, (col, ex) in enumerate(zip(ex_cols, examples)):
                col.button(
                    ex,
                    key=f"example_btn_{idx}",
                    width="stretch",
                    on_click=_select_example,
                    args=(ex,),
                )

        with st.form("ask_form", clear_on_submit=True):
            question_input = st.text_input(
                "Ask a theoretical or numerical electronics question:",
                key="question_input",
                placeholder="e.g., What is Kirchhoff's Voltage Law? or Calculate current for 12 V and 470 Ω",
            )
            submitted = st.form_submit_button("Ask", type="primary")

        if submitted:
            query_text = (question_input or "").strip()
            if not query_text:
                st.warning("Please enter a valid electronics question before submitting.")
            else:
                try:
                    pipeline = load_pipeline()
                    with st.spinner("Searching textbooks and verifying evidence..."):
                        response: AssistantResponse = pipeline.ask(query_text)
                    st.session_state.history.append(response)
                except FileNotFoundError as exc:
                    st.error(
                        f"Indexes not found: {exc}. Run `python -m src.retrieval.build_indexes` first."
                    )
                except Exception as exc:
                    st.error(f"An unexpected error occurred: {exc}")

        # Display conversation history (newest first)
        for idx, item in enumerate(reversed(st.session_state.history)):
            st.markdown("---")
            st.markdown(
                f"#### Q: {item.question}  "
                f"<span class='badge'>{item.category.upper()}</span>",
                unsafe_allow_html=True,
            )

            col_ans, col_src = st.columns([3, 2], gap="large")
            with col_ans:
                if item.numerical_markdown:
                    st.markdown("**SymPy Numerical Calculation**")
                    st.markdown(item.numerical_markdown)
                    if item.calculation_steps:
                        with st.expander("SymPy Symbolic Steps", expanded=False):
                            for step in item.calculation_steps:
                                st.markdown(f"- {step}")

                if not item.numerical_markdown or item.category == "mixed":
                    st.markdown("**Textbook-Grounded Answer**")
                    st.markdown(item.answer_markdown)

                if item.error:
                    st.warning(f"API / Runtime Notice: {item.error}")

            with col_src:
                st.markdown("**Supporting Textbook Sources**")
                render_source_cards(item.sources)

    with tab_eval:
        render_evaluation_tab()


if __name__ == "__main__":
    main()
