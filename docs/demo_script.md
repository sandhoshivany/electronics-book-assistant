# Demo Recording Script — Electronics Book Assistant

**Target duration:** ~3–4 minutes  
**Audience:** EDIO Labs Technical Reviewers

---

## 1. Introduction (0:00 – 0:30)
- Launch the app:
  ```powershell
  streamlit run app.py
  ```
- Show the main **Electronics Book Assistant** header and sidebar.
- Highlight the two loaded textbooks (*DC Electrical Circuit Analysis: A Practical Approach* — 374 pages; *Semiconductor Devices: Theory and Application, 2E* — 485 pages) and the hybrid retrieval configuration (BGE + BM25 + RRF `k=60` → Top 15 → Cross-Encoder → Top 5).

## 2. Conceptual Grounded Q&A & Citation Verification (0:30 – 1:30)
- Ask: *"State Ohm's law and explain the relationship between voltage, current, and resistance."*
- Point out:
  - The **Direct Answer**, **Explanation**, and **Relevant Formula**.
  - The exact textbook citation (`**Source:** DC Electrical Circuit Analysis: A Practical Approach — PDF Page 78 / 79`).
  - The **Supporting Textbook Sources** panel on the right showing the exact retrieved passage, section name, and Vector / BM25 / RRF / Reranker scores.
- Ask a second conceptual question from the second textbook: *"How does a depletion region form at a PN junction?"*
- Verify the citation points to *Semiconductor Devices: Theory and Application, 2E* — PDF Page 30.

## 3. SymPy Numerical Problem Solving (1:30 – 2:30)
- Ask: *"Calculate the current when a 9 V battery powers a 40 Ω resistor."*
- Highlight:
  - Automatic classification badge (`NUMERICAL`).
  - Structured display: **Given**, **Required**, **Formula**, **Substitution**, **SymPy Symbolic Steps**, **Final Answer with units (`0.225 A / 225 mA`)**, and **Textbook Reference**.
- Ask a missing-information problem: *"Calculate the current connected to a 12 V source."*
- Show that the assistant asks for clarification instead of guessing missing parameters.

## 4. Missing-Evidence Honest Fallback (2:30 – 3:00)
- Ask an out-of-scope question: *"What is the recipe for chocolate chip cookies?"*
- Show the exact required fallback response:
  > *"I couldn't find sufficient supporting information in the provided textbooks to answer this question reliably."*

## 5. Retrieval Evaluation Comparison (3:00 – 3:45)
- Switch to the **Evaluation Results** tab.
- Show the reproducible 15-question comparison between **Vector-only** baseline and **Hybrid (Vector + BM25 + RRF + Cross-Encoder Reranking)**, including Top-5 hit rates and the question-wise table.
