"""BGE sentence-transformer embedding wrapper with CPU-friendly caching."""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import get_settings
from src.utils.logging import get_logger

logger = get_logger(__name__)

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=2)
def _load_sentence_transformer(model_name: str) -> SentenceTransformer:
    logger.info("Loading embedding model: %s (device=cpu)", model_name)
    try:
        return SentenceTransformer(model_name, device="cpu", local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name, device="cpu")


class BGEEmbedder:
    """Wrapper around BAAI BGE SentenceTransformer models with L2 normalization."""

    def __init__(self, model_name: str | None = None) -> None:
        settings = get_settings()
        self.model_name = model_name or settings.embedding_model
        self._model = _load_sentence_transformer(self.model_name)

    def encode_passages(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """Encode document passages into L2-normalized float32 embeddings."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        embeddings = self._model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=show_progress_bar,
            convert_to_numpy=True,
        )
        return np.asarray(embeddings, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query into an L2-normalized float32 vector."""
        text = query.strip()
        if "bge-" in self.model_name.lower() and not text.startswith(BGE_QUERY_INSTRUCTION):
            text = BGE_QUERY_INSTRUCTION + text
        vec = self._model.encode(
            [text],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vec, dtype=np.float32)
