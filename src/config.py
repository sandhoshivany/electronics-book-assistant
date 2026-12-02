"""Central configuration for the Electronics Book Assistant."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

FALLBACK_MESSAGE = (
    "I couldn't find sufficient supporting information in the provided textbooks "
    "to answer this question reliably."
)


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables with safe defaults."""

    # Directories and files
    project_root: Path = PROJECT_ROOT
    raw_data_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_data_dir: Path = PROJECT_ROOT / "data" / "processed"
    pages_path: Path = PROJECT_ROOT / "data" / "processed" / "pages.jsonl"
    chunks_path: Path = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
    evaluation_dir: Path = PROJECT_ROOT / "data" / "evaluation"
    eval_questions_path: Path = PROJECT_ROOT / "data" / "evaluation" / "questions.json"
    eval_results_path: Path = PROJECT_ROOT / "data" / "evaluation" / "results.json"
    indexes_dir: Path = PROJECT_ROOT / "indexes"
    faiss_index_path: Path = PROJECT_ROOT / "indexes" / "faiss.index"
    faiss_metadata_path: Path = PROJECT_ROOT / "indexes" / "chunks_metadata.json"
    bm25_index_path: Path = PROJECT_ROOT / "indexes" / "bm25.pkl"

    # LLM configuration
    llm_provider: str = os.getenv("LLM_PROVIDER", "gemini")
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    # CPU-friendly BGE & Cross-Encoder models
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    reranker_model: str = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

    # Chunking and retrieval hyperparameters
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "900"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    vector_top_k: int = int(os.getenv("VECTOR_TOP_K", "15"))
    bm25_top_k: int = int(os.getenv("BM25_TOP_K", "15"))
    rrf_k: int = int(os.getenv("RRF_K", "60"))
    rerank_candidates: int = int(os.getenv("RERANK_CANDIDATES", "15"))
    final_top_k: int = int(os.getenv("FINAL_TOP_K", "5"))

    # Logging
    log_level: str = os.getenv("LOG_LEVEL", "INFO")


def get_settings() -> Settings:
    """Return a fresh Settings instance reflecting current environment variables."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "gemini"),
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
        reranker_model=os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
        chunk_size=int(os.getenv("CHUNK_SIZE", "900")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "150")),
        vector_top_k=int(os.getenv("VECTOR_TOP_K", "15")),
        bm25_top_k=int(os.getenv("BM25_TOP_K", "15")),
        rrf_k=int(os.getenv("RRF_K", "60")),
        rerank_candidates=int(os.getenv("RERANK_CANDIDATES", "15")),
        final_top_k=int(os.getenv("FINAL_TOP_K", "5")),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
    )
