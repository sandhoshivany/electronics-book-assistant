# System Architecture — Electronics Book Assistant

## Overview

The **Electronics Book Assistant** is a modular, evidence-grounded Retrieval-Augmented Generation (RAG) and symbolic calculation system built for diploma and B.E. electronics students. It indexes two James M. Fiore textbooks (*DC Electrical Circuit Analysis: A Practical Approach* and *Semiconductor Devices: Theory and Application, 2E*) and enforces strict citation traceability using exact 1-based PDF page numbers and SymPy-verified arithmetic.

## Architecture Diagram

```mermaid
flowchart TD
    subgraph Ingestion ["Phase 1–2: PDF Extraction & Chunking"]
        PDF["Raw Textbooks (PDFs in data/raw)"] --> EXT["PyMuPDF Extractor (pdf_extractor.py)"]
        EXT --> CLEAN["Text & Math Cleaner (text_cleaner.py)"]
        CLEAN --> CHUNK["Section-Aware Chunker (chunker.py)"]
        CHUNK --> JSONL["chunks.jsonl (1,988 chunks)"]
    end

    subgraph Indexing ["Phase 3–4: Dual Index Construction"]
        JSONL --> BGE["BGE Embeddings (BAAI/bge-small-en-v1.5)"]
        BGE --> FAISS["FAISS IndexFlatIP (faiss.index)"]
        JSONL --> BM25B["BM25Okapi Tokenizer"]
        BM25B --> BM25["BM25 Index (bm25.pkl)"]
    end

    subgraph Query ["Phase 4–6: Query Routing, Hybrid Retrieval & Solving"]
        Q["Student Question"] --> CLS{"Question Classifier"}
        Q --> VEC["Vector Search (Top 15)"]
        Q --> KW["BM25 Search (Top 15)"]
        FAISS --> VEC
        BM25 --> KW
        VEC --> RRF["Reciprocal Rank Fusion (k=60) → Top 15"]
        KW --> RRF
        RRF --> RERANK["Cross-Encoder Reranker → Top 5"]

        CLS -->|Conceptual| GEN["Grounded LLM Answer Generator"]
        CLS -->|Numerical| NUM["Formula Verifier + SymPy Solver"]
        CLS -->|Mixed| GEN
        CLS -->|Mixed| NUM
        RERANK --> GEN
        RERANK --> NUM
        GEN --> VAL["Citation Validator & Fallback Gate"]
    end

    subgraph UI ["Phase 7: Presentation"]
        VAL --> ST["Streamlit Interface (app.py)"]
        NUM --> ST
        RERANK --> ST
    end
```

## Module Responsibilities

| Module | Responsibility |
|---|---|
| `src/config.py` | Centralized environment configuration, paths, model names, and retrieval hyperparameters |
| `src/ingestion/pdf_extractor.py` | PyMuPDF page-wise extraction, faux-bold heading deduplication, table extraction, stacked fraction reconstruction, and 1-based PDF page preservation |
| `src/ingestion/text_cleaner.py` | Unicode normalization, whitespace cleanup, and math symbol normalization |
| `src/ingestion/chunker.py` | Section-aware paragraph grouping keeping formulas paired with variable definitions |
| `src/retrieval/embeddings.py` | CPU-cached BGE embedding wrapper with L2 normalization and query instruction prefix |
| `src/retrieval/vector_store.py` | FAISS `IndexFlatIP` cosine-similarity index persistence and search |
| `src/retrieval/bm25_search.py` | Electronics-aware BM25Okapi keyword indexing and scoring |
| `src/retrieval/reranker.py` | Cross-Encoder relevance scoring on top-15 fused candidates |
| `src/retrieval/hybrid_search.py` | Reciprocal Rank Fusion (`k=60`) + Cross-Encoder reranking to select final 5 chunks |
| `src/generation/prompts.py` | Strict evidence-only system prompt and context formatting |
| `src/generation/llm.py` | Configurable Gemini API client (`google-genai`) with error wrapping |
| `src/generation/answer_generator.py` | Evidence sufficiency check, LLM generation, fallback enforcement, and citation validation |
| `src/calculator/formula_extractor.py` | Verified textbook formula registry, regex quantity extraction, and chunk evidence matching |
| `src/calculator/sympy_solver.py` | SI prefix unit parser and safe symbolic equation solving via SymPy |
| `src/calculator/numerical_pipeline.py` | Numerical problem routing, missing-input clarification, and formatted solution output |
| `src/utils/citations.py` | Standardized citation formatting and post-generation verification against retrieved metadata |
| `src/evaluation/` | Fixed 15-question dataset, Top-5 Hit Rate metric, and baseline-vs-hybrid evaluator |
| `src/pipeline.py` | Unified orchestration entry point for Streamlit and integration tests |
| `app.py` | Academic Streamlit UI with Q&A history, SymPy steps, source cards, and evaluation dashboard |
