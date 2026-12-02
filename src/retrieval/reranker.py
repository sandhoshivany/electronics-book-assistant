"""Cross-encoder reranker for candidate textbook chunks."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from sentence_transformers import CrossEncoder

from src.config import get_settings
from src.utils.logging import get_logger

logger = get_logger(__name__)


@lru_cache(maxsize=2)
def _load_cross_encoder(model_name: str) -> CrossEncoder:
    logger.info("Loading CrossEncoder reranker: %s (device=cpu)", model_name)
    try:
        return CrossEncoder(model_name, device="cpu", local_files_only=True)
    except Exception:
        return CrossEncoder(model_name, device="cpu")


class CrossEncoderReranker:
    """Reranks retrieved candidate chunks using a CPU-compatible CrossEncoder."""

    def __init__(self, model_name: str | None = None) -> None:
        settings = get_settings()
        self.model_name = model_name or settings.reranker_model
        self._model = _load_cross_encoder(self.model_name)

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Score (query, chunk_text) pairs and return top-k chunks sorted by relevance."""
        if not candidates:
            return []

        pairs = [(query, ch.get("text", "")) for ch in candidates]
        raw_scores = self._model.predict(pairs, show_progress_bar=False)

        scored: list[dict[str, Any]] = []
        for cand, score in zip(candidates, raw_scores):
            item = dict(cand)
            item["reranker_score"] = float(score)
            scored.append(item)

        scored.sort(key=lambda x: x["reranker_score"], reverse=True)
        return scored[:top_k]
