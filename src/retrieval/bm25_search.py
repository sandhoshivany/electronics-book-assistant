"""BM25 keyword retrieval with electronics-aware tokenization."""

from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from src.config import get_settings
from src.utils.logging import get_logger

logger = get_logger(__name__)


def tokenize_electronics(text: str) -> list[str]:
    """Tokenize text while preserving electronics symbols, equations, and identifiers."""
    if not text:
        return []
    normalized = text.lower()
    normalized = normalized.replace("ω", " ohm ").replace("μ", "u").replace("µ", "u")
    normalized = normalized.replace("’", "'").replace("‘", "'")
    # Remove possessive 's so "ohm's" and "kirchhoff's" match "ohm" / "kirchhoff"
    normalized = re.sub(r"'s\b", "", normalized)
    tokens = re.findall(r"[a-z0-9]+(?:[._][a-z0-9]+)*", normalized)
    return tokens


class BM25Retriever:
    """BM25Okapi keyword index over textbook chunks."""

    def __init__(
        self,
        bm25: BM25Okapi | None = None,
        metadata: list[dict[str, Any]] | None = None,
    ) -> None:
        self.bm25 = bm25
        self.metadata = metadata or []

    def build_from_chunks(self, chunks: list[dict[str, Any]]) -> None:
        """Build BM25Okapi index from chunk texts and section headers."""
        if not chunks:
            raise ValueError("Cannot build BM25 index from empty chunk list.")
        corpus = [
            tokenize_electronics(f"{ch.get('section', '')} {ch.get('text', '')}")
            for ch in chunks
        ]
        self.bm25 = BM25Okapi(corpus)
        self.metadata = chunks
        logger.info("Built BM25 index for %d chunks", len(chunks))

    def save(self, index_path: Path | None = None) -> None:
        """Persist BM25 index and chunk metadata to disk."""
        if self.bm25 is None:
            raise RuntimeError("No BM25 index built to save.")
        settings = get_settings()
        index_path = index_path or settings.bm25_index_path
        index_path.parent.mkdir(parents=True, exist_ok=True)
        with index_path.open("wb") as f:
            pickle.dump({"bm25": self.bm25, "metadata": self.metadata}, f)
        logger.info("Saved BM25 index to %s", index_path)

    @classmethod
    def load(cls, index_path: Path | None = None) -> "BM25Retriever":
        """Load BM25 index and metadata from disk."""
        settings = get_settings()
        index_path = index_path or settings.bm25_index_path
        if not index_path.exists():
            raise FileNotFoundError(f"BM25 index not found: {index_path}")
        with index_path.open("rb") as f:
            payload = pickle.load(f)
        return cls(bm25=payload["bm25"], metadata=payload["metadata"])

    def search(self, query: str, top_k: int = 15) -> list[dict[str, Any]]:
        """Retrieve top-k keyword-matching chunks with BM25 scores."""
        if self.bm25 is None or not self.metadata:
            raise RuntimeError("BM25Retriever is not initialized or loaded.")
        tokens = tokenize_electronics(query)
        if not tokens:
            return []

        scores = self.bm25.get_scores(tokens)
        # Sort indices descending by BM25 score
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: float(scores[i]),
            reverse=True,
        )[: min(top_k, len(self.metadata))]

        results: list[dict[str, Any]] = []
        for rank, idx in enumerate(ranked_indices, start=1):
            score = float(scores[idx])
            if score <= 0.0:
                continue
            chunk = dict(self.metadata[idx])
            chunk["bm25_score"] = score
            chunk["bm25_rank"] = rank
            results.append(chunk)
        return results
