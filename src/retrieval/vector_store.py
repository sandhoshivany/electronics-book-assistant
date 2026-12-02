"""FAISS vector store for normalized BGE chunk embeddings."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from src.config import get_settings
from src.retrieval.embeddings import BGEEmbedder
from src.utils.logging import get_logger

logger = get_logger(__name__)


class VectorStore:
    """Local FAISS cosine-similarity index paired with chunk metadata."""

    def __init__(
        self,
        index: faiss.Index | None = None,
        metadata: list[dict[str, Any]] | None = None,
        embedder: BGEEmbedder | None = None,
    ) -> None:
        self.index = index
        self.metadata = metadata or []
        self._embedder = embedder

    @property
    def embedder(self) -> BGEEmbedder:
        if self._embedder is None:
            self._embedder = BGEEmbedder()
        return self._embedder

    def build_from_chunks(
        self,
        chunks: list[dict[str, Any]],
        batch_size: int = 32,
        show_progress_bar: bool = True,
    ) -> None:
        """Compute normalized embeddings for chunks and populate FAISS IndexFlatIP."""
        if not chunks:
            raise ValueError("Cannot build vector index from empty chunk list.")

        texts = [ch["text"] for ch in chunks]
        embeddings = self.embedder.encode_passages(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
        )
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

        self.index = index
        self.metadata = chunks
        logger.info("Built FAISS index with %d vectors (dim=%d)", index.ntotal, dim)

    def save(
        self,
        index_path: Path | None = None,
        metadata_path: Path | None = None,
    ) -> None:
        """Persist FAISS index and chunk metadata to disk."""
        if self.index is None:
            raise RuntimeError("No FAISS index built to save.")
        settings = get_settings()
        index_path = index_path or settings.faiss_index_path
        metadata_path = metadata_path or settings.faiss_metadata_path

        index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_path))
        with metadata_path.open("w", encoding="utf-8") as f:
            json.dump(self.metadata, f, ensure_ascii=False)
        logger.info("Saved FAISS index to %s and metadata to %s", index_path, metadata_path)

    @classmethod
    def load(
        cls,
        index_path: Path | None = None,
        metadata_path: Path | None = None,
        embedder: BGEEmbedder | None = None,
    ) -> "VectorStore":
        """Load persisted FAISS index and chunk metadata from disk."""
        settings = get_settings()
        index_path = index_path or settings.faiss_index_path
        metadata_path = metadata_path or settings.faiss_metadata_path

        if not index_path.exists() or not metadata_path.exists():
            raise FileNotFoundError(
                f"FAISS index or metadata missing: {index_path}, {metadata_path}"
            )

        index = faiss.read_index(str(index_path))
        with metadata_path.open("r", encoding="utf-8") as f:
            metadata = json.load(f)
        return cls(index=index, metadata=metadata, embedder=embedder)

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Search vector index and return top-k chunks with cosine similarity scores."""
        if self.index is None or not self.metadata:
            raise RuntimeError("VectorStore is not initialized or loaded.")
        if not query or not query.strip():
            return []

        k = min(top_k, len(self.metadata))
        q_vec = self.embedder.encode_query(query)
        scores, indices = self.index.search(q_vec, k)

        results: list[dict[str, Any]] = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if idx < 0 or idx >= len(self.metadata):
                continue
            chunk = dict(self.metadata[idx])
            chunk["vector_score"] = float(score)
            chunk["vector_rank"] = rank
            results.append(chunk)
        return results
