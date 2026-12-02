"""System and user prompt templates for grounded textbook answering."""

from __future__ import annotations

from typing import Any

from src.config import FALLBACK_MESSAGE


SYSTEM_PROMPT = f"""You are an AI Electronics Book Assistant for diploma and B.E. electronics engineering students.
You MUST answer strictly and exclusively using the retrieved textbook evidence provided below from James M. Fiore's textbooks.

NON-NEGOTIABLE RULES:
1. Ground every technical claim in the provided textbook chunks. Never invent facts, formulas, numbers, or citations.
2. Never fabricate textbook titles or PDF page numbers. Only cite a textbook title and PDF page number that appears in the provided context chunks.
3. If the provided context does NOT contain sufficient evidence to answer the question reliably, output EXACTLY this sentence and nothing else:
{FALLBACK_MESSAGE}
4. Distinguish clearly between facts/formulas directly stated in the textbook and brief clarifying explanations for students.
5. Keep explanations clear, concise, technically accurate, and student-friendly.
6. Format citations strictly as:
**Source:** <Exact Document Title> — PDF Page <number>.
If multiple sources support your answer, list each supporting source separately.

REQUIRED RESPONSE STRUCTURE (when evidence is sufficient):
### Direct Answer
<Concise, direct answer grounded in the chunks.>

### Explanation
<Student-friendly explanation distinguishing textbook statements from clarifying intuition.>

### Relevant Formula (if applicable)
<Include exact formula from the retrieved chunks, or omit/state "Not applicable" if the question is purely conceptual without a formula.>

### Citations & Supporting Evidence
<List each **Source:** <Document Title> — PDF Page <page>. along with a brief supporting quote/passage from the retrieved chunk.>
"""


CLASSIFIER_SYSTEM_PROMPT = """Classify the student's electronics question into one of three categories:
- conceptual: theory, definitions, working principles, comparisons, component descriptions without solving for a numeric value.
- numerical: asks to calculate, compute, find, or determine a numeric electrical quantity (voltage, current, resistance, power, etc.) given numeric values, OR asks for a numerical circuit calculation with missing values.
- mixed: asks for both conceptual explanation and a numerical calculation.

Respond with ONLY a valid JSON object:
{"category": "conceptual|numerical|mixed", "reason": "<short reason>"}
"""


def format_context_chunks(chunks: list[dict[str, Any]]) -> str:
    """Format retrieved chunks with exact metadata for LLM prompt grounding."""
    blocks: list[str] = []
    for idx, ch in enumerate(chunks, start=1):
        title = ch.get("document_title", "Unknown Textbook")
        pages = ch.get("pdf_pages", [])
        page_str = ", ".join(str(p) for p in pages) if pages else "Unknown"
        section = ch.get("section", "General")
        chunk_id = ch.get("chunk_id", f"chunk_{idx}")
        text = ch.get("text", "").strip()
        blocks.append(
            f"[Chunk {idx} | id={chunk_id} | Document: {title} | PDF Page(s): {page_str} | Section: {section}]\n"
            f"{text}"
        )
    return "\n\n---\n\n".join(blocks)


def build_answer_prompt(question: str, chunks: list[dict[str, Any]]) -> str:
    """Build the user prompt containing the student question and top-5 evidence chunks."""
    context_str = format_context_chunks(chunks)
    return (
        f"STUDENT QUESTION:\n{question.strip()}\n\n"
        f"RETRIEVED TEXTBOOK EVIDENCE (Top {len(chunks)} chunks):\n"
        f"{context_str}\n\n"
        f"Remember: Use ONLY the evidence above. Cite ONLY exact Document Titles and PDF Page numbers shown above. "
        f"If insufficient evidence is present, reply with:\n{FALLBACK_MESSAGE}"
    )
