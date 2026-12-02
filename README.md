# Electronics Book Assistant

An evidence-grounded AI study assistant and symbolic numerical solver for **diploma and B.E. electronics students**, built on James M. Fiore's open-access textbooks (*DC Electrical Circuit Analysis: A Practical Approach* and *Semiconductor Devices: Theory and Application, 2E*).

---

## 1. Project Overview

The **Electronics Book Assistant** retrieves passages directly from the provided textbooks using a true hybrid retrieval pipeline (dense BGE vector search + sparse BM25 + Reciprocal Rank Fusion + Cross-Encoder reranking), generates answers grounded strictly in the retrieved evidence with verifiable 1-based PDF page citations, refuses unsupported claims with an explicit fallback message, and solves numerical DC circuit problems symbolically using **SymPy**—never trusting an LLM to perform raw arithmetic.

## 2. Problem Statement

General-purpose AI chatbots frequently hallucinate electronics formulas, misquote textbook page numbers, or make silent arithmetic errors in unit conversions (e.g., `mA`, `kΩ`, `uA`). Students need an assistant where every theoretical statement can be verified directly against an exact textbook title, section, PDF page number, and supporting passage, and where every numerical solution shows verified formulas, substitutions, and units.

## 3. Features

- **Dual-Textbook PDF Extraction (`PyMuPDF`):** Extracts 859 total pages across both James M. Fiore textbooks with 1-based PDF page tracking, faux-bold heading deduplication, Markdown table extraction, and stacked fraction/exponent reconstruction.
- **Section-Aware Chunking:** Groups paragraphs into 1,988 metadata-rich chunks (`chunks.jsonl`) keeping equations paired with their variable definitions.
- **Hybrid Retrieval + Reranking:** Combines FAISS dense vector search (`BAAI/bge-small-en-v1.5`) and `BM25Okapi` keyword search via Reciprocal Rank Fusion (`k = 60`), selects the top 15 unique candidates, and reranks them with a Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) to select the best 5 chunks.
- **Grounded Answer Generation & Citation Validation:** Enforces evidence-only answering, checks citation validity against retrieved chunk metadata, and returns `"I couldn't find sufficient supporting information in the provided textbooks to answer this question reliably."` when evidence is insufficient.
- **SymPy Numerical Problem Solver:** Classifies questions (`conceptual`, `numerical`, `mixed`), extracts quantities with SI prefixes (`mA`, `kΩ`, `μA`, `mW`, etc.), verifies the supporting textbook formula, solves symbolically with SymPy, and outputs Given / Required / Formula / Substitution / Calculation / Final Answer with units + textbook reference.
- **Reproducible Evaluation Suite:** Compares Vector-only baseline vs. Hybrid + Reranking on a fixed 15-question dataset (`data/evaluation/questions.json`, `data/evaluation/results.json`).
- **Streamlit Web Interface (`app.py`):** Displays answers, SymPy steps, verifiable source cards with retrieval scores, and live evaluation tables.

## 4. Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.13 |
| PDF Extraction | PyMuPDF (`pymupdf`) |
| Embeddings | `BAAI/bge-small-en-v1.5` (`sentence-transformers`, CPU) |
| Vector Store | FAISS (`faiss-cpu`, `IndexFlatIP`) |
| Keyword Search | BM25 (`rank-bm25`) |
| Hybrid Fusion | Reciprocal Rank Fusion (`k = 60`) |
| Reranking | Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) |
| Numerical Solver | SymPy (`sympy`) |
| LLM Provider | Google Gemini API (`google-genai`, configurable) |
| UI | Streamlit |
| Testing | Pytest |

## 5. System Architecture

```mermaid
flowchart TD
    PDF["Textbook PDFs (data/raw)"] --> EXT["PyMuPDF Extractor"]
    EXT --> CHUNK["Section-Aware Chunker (chunks.jsonl)"]
    CHUNK --> VEC_IDX["FAISS Index (BGE-small)"]
    CHUNK --> BM25_IDX["BM25Okapi Index"]

    Q["Student Question"] --> CLS{"Classifier"}
    Q --> VEC["Vector Top-15"]
    Q --> BM25["BM25 Top-15"]
    VEC_IDX --> VEC
    BM25_IDX --> BM25

    VEC --> RRF["Reciprocal Rank Fusion (k=60) → Top 15"]
    BM25 --> RRF
    RRF --> RERANK["Cross-Encoder Reranker → Top 5"]

    CLS -->|Conceptual / Mixed| LLM["Grounded Gemini Answer + Citation Validator"]
    CLS -->|Numerical / Mixed| SYM["Formula Verifier + SymPy Solver"]
    RERANK --> LLM
    RERANK --> SYM

    LLM --> UI["Streamlit UI (app.py)"]
    SYM --> UI
    RERANK --> UI
```

See [docs/architecture.md](docs/architecture.md) for module-level details.

## 6. Project Folder Structure

```text
electronics-book-assistant/
├── app.py
├── pytest.ini
├── requirements.txt
├── .env.example
├── .gitignore
├── PROJECT_STATUS.md
├── README.md
├── data/
│   ├── raw/                  # Local textbook PDFs (gitignored)
│   ├── processed/            # chunks.jsonl
│   └── evaluation/           # questions.json & results.json
├── indexes/                  # Locally generated FAISS & BM25 indexes (gitignored)
├── docs/
│   ├── architecture.md
│   ├── evaluation.md
│   └── demo_script.md
├── src/
│   ├── config.py
│   ├── pipeline.py
│   ├── ingestion/            # pdf_extractor.py, text_cleaner.py, chunker.py
│   ├── retrieval/            # embeddings.py, vector_store.py, bm25_search.py, reranker.py, hybrid_search.py, build_indexes.py
│   ├── generation/           # llm.py, prompts.py, answer_generator.py
│   ├── calculator/           # formula_extractor.py, sympy_solver.py, numerical_pipeline.py
│   ├── evaluation/           # dataset.py, metrics.py, evaluator.py
│   └── utils/                # citations.py, logging.py
└── tests/                    # Pytest unit & integration tests
```

## 7. Installation Instructions

```powershell
git clone <your-repo-url>
cd electronics-book-assistant
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 8. Environment Variable Setup

Copy `.env.example` to `.env` and add your Gemini API key:

```powershell
Copy-Item .env.example .env
```

Edit `.env`:
```env
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_actual_api_key_here
GEMINI_MODEL=gemini-2.5-flash
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
```

> Never commit `.env` or API keys to Git.

## 9. PDF Placement Instructions

Place the two James M. Fiore PDFs locally inside `data/raw/` (they are excluded from Git via `.gitignore`):
1. `DC Electrical Circuit Analysis: A Practical Approach` (374 pages)
2. `Semiconductor Devices: Theory and Application, 2E` (485 pages)

## 10. Index-Building Instructions

Run extraction, chunking, and index generation in order:

```powershell
python -m src.ingestion.pdf_extractor
python -m src.ingestion.chunker
python -m src.retrieval.build_indexes
```

## 11. Application Execution & Testing

Start the Streamlit web application:

```powershell
streamlit run app.py
```

Run the retrieval evaluation benchmark:

```powershell
python -m src.evaluation.evaluator
```

Run the Pytest suite:

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"
python -m pytest tests/ --assert=plain -v
```

## 12. Hybrid Retrieval Explanation

1. **Vector Search:** Encodes the query with `BAAI/bge-small-en-v1.5` (L2-normalized) and retrieves top 15 semantic matches from FAISS `IndexFlatIP`.
2. **BM25 Keyword Search:** Tokenizes electronics terms (`Ω` → `ohm`, `VCE`, `KVL`, `R1`, etc.) and retrieves top 15 lexical matches via `BM25Okapi`.
3. **Reciprocal Rank Fusion (RRF):** Combines both ranked lists using $\text{RRF}(d) = \sum \frac{1}{k + \text{rank}(d)}$ ($k = 60$) and selects the top 15 unique candidate chunks.
4. **Cross-Encoder Reranking:** Scores all 15 `(query, passage)` pairs using `cross-encoder/ms-marco-MiniLM-L-6-v2` and passes the top 5 chunks to generation/calculation.

## 13. SymPy Calculator Explanation

- Queries are classified as `conceptual`, `numerical`, or `mixed`.
- For numerical queries, `extract_quantities_from_question` and `parse_quantity` normalize SI prefixes (`m`, `u`/`μ`, `k`, `M`, etc.) to base SI units.
- `find_supporting_formula_chunk` verifies that retrieved textbook chunks actually support the selected equation (Ohm's Law, Power Laws, Series/Parallel Resistance, Voltage/Current Divider Rules, Charge/Current, Energy/Voltage, Efficiency, Conductance).
- `solve_symbolic_equation` uses `sympy.sympify` (whitelisted symbols only—no arbitrary `eval`/`exec`) and `sympy.solve` to compute verified answers with units and textbook citations.
- Missing parameters trigger a clear clarification prompt instead of guessing.

## 14. Citation & Evidence Validation

- Every chunk tracks its `document_title`, `section`, and 1-based `pdf_pages`.
- `src/utils/citations.py` parses generated `**Source:** <Document Title> — PDF Page <N>.` lines and verifies that the document exists, the page is within valid bounds, and the `(document, page)` pair matches the retrieved evidence chunks.
- Off-topic queries failing the cross-encoder relevance gate trigger the exact fallback message.

## 15. Evaluation Methodology & Actual Results

All 15 fixed questions (`data/evaluation/questions.json`) were evaluated against both the **Vector-only** baseline (top 5) and **Hybrid + Reranking** (top 15 RRF candidates → top 5 reranked):

| Metric | Vector-only | Hybrid + Reranking |
|---|---:|---:|
| Questions tested | 15 | 15 |
| Top-5 hits | 15 | 15 |
| Top-5 hit rate | **100.00%** | **100.00%** |
| Top-1 hit rate | 73.33% | 60.00% |
| MRR@5 | 0.8333 | 0.7778 |

- **Top-5 Hit Rate Improvement:** `+0.00` percentage points (both achieved 15/15).
- Full per-question results, observations, and raw scores are documented in [docs/evaluation.md](docs/evaluation.md) and `data/evaluation/results.json`.

## 16. UI Preview & Demo

See [docs/demo_script.md](docs/demo_script.md) for a step-by-step demo walkthrough covering grounded Q&A, SymPy calculations, missing-input clarification, out-of-scope fallback, and the Evaluation Results tab. *(Capture local screenshots while running `streamlit run app.py` for final portfolio submission.)*

## 17. Limitations

- The deterministic SymPy solver covers core DC resistive, power, charge/energy, conductance, VDR/CDR, and efficiency formulas; multi-loop mesh/nodal systems and AC/transistor small-signal calculations fall back to textbook-grounded explanations.
- Diagram-only information without caption/body text (such as complex schematic images) is not OCR-parsed.
- CPU embedding generation takes ~5.5 minutes once when building `faiss.index` from scratch on an 8 GB RAM laptop (cached indexes load in seconds afterward).

## 18. Future Improvements

- Add interactive circuit schematic OCR / multimodal diagram parsing.
- Expand the SymPy symbolic solver to AC impedance, reactance, and BJT/MOSFET DC biasing equations.
- Fine-tune or upgrade to a domain-adapted reranker so *Review Questions* chunks do not outrank primary explanatory sections at rank 1.
