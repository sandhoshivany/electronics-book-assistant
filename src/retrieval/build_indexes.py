"""CLI script to build or rebuild FAISS vector and BM25 keyword indexes."""

from __future__ import annotations

import json
from pathlib import Path

from src.config import get_settings
from src.retrieval.bm25_search import BM25Retriever
from src.retrieval.vector_store import VectorStore
from src.utils.logging import get_logger

logger = get_logger(__name__)


def load_chunks(chunks_path: Path | None = None) -> list[dict]:
    """Load chunk records from chunks.jsonl."""
    settings = get_settings()
    path = chunks_path or settings.chunks_path
    if not path.exists():
        raise FileNotFoundError(f"Chunks file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_all_indexes(chunks_path: Path | None = None) -> tuple[VectorStore, BM25Retriever]:
    """Build and persist both FAISS vector index and BM25 keyword index."""
    chunks = load_chunks(chunks_path)
    logger.info("Loaded %d chunks for indexing", len(chunks))

    vector_store = VectorStore()
    vector_store.build_from_chunks(chunks)
    vector_store.save()

    bm25 = BM25Retriever()
    bm25.build_from_chunks(chunks)
    bm25.save()

    return vector_store, bm25


if __name__ == "__main__":
    vs, bm = build_all_indexes()
    print(f"Built indexes for {len(vs.metadata)} chunks.")
