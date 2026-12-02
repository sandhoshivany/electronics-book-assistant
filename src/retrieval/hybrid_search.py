"""Hybrid retrieval pipeline: Vector + BM25 -> RRF (top 15) -> Cross-Encoder (top 5)."""

from __future__ import annotations

from typing import Any

from src.config import get_settings
from src.retrieval.bm25_search import BM25Retriever
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.vector_store import VectorStore
from src.utils.logging import get_logger

logger = get_logger(__name__)


def reciprocal_rank_fusion(
    vector_results: list[dict[str, Any]],
    bm25_results: list[dict[str, Any]],
    rrf_k: int = 60,
    top_n: int = 15,
) -> list[dict[str, Any]]:
    """Fuse vector and BM25 rankings using Reciprocal Rank Fusion (RRF).

    RRF Score(d) = sum_r 1 / (rrf_k + rank_r(d))
    """
    fused_by_id: dict[str, dict[str, Any]] = {}

    for rank, item in enumerate(vector_results, start=1):
        cid = item["chunk_id"]
        entry = fused_by_id.setdefault(cid, dict(item))
        entry["vector_score"] = float(item.get("vector_score", 0.0))
        entry.setdefault("bm25_score", 0.0)
        entry["rrf_score"] = entry.get("rrf_score", 0.0) + (1.0 / (rrf_k + rank))

    for rank, item in enumerate(bm25_results, start=1):
        cid = item["chunk_id"]
        if cid not in fused_by_id:
            entry = dict(item)
            entry.setdefault("vector_score", 0.0)
            fused_by_id[cid] = entry
        else:
            entry = fused_by_id[cid]
        entry["bm25_score"] = float(item.get("bm25_score", 0.0))
        entry["rrf_score"] = entry.get("rrf_score", 0.0) + (1.0 / (rrf_k + rank))

    ranked = sorted(
        fused_by_id.values(),
        key=lambda x: (x.get("rrf_score", 0.0), x.get("vector_score", 0.0), x.get("bm25_score", 0.0)),
        reverse=True,
    )
    return ranked[:top_n]


class HybridRetriever:
    """End-to-end hybrid retriever with RRF fusion and Cross-Encoder reranking."""

    def __init__(
        self,
        vector_store: VectorStore | None = None,
        bm25_retriever: BM25Retriever | None = None,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self.vector_store = vector_store or VectorStore.load()
        self.bm25_retriever = bm25_retriever or BM25Retriever.load()
        self.reranker = reranker or CrossEncoderReranker()

    def search(
        self,
        query: str,
        top_k: int | None = None,
        rerank_candidates: int | None = None,
        rrf_k: int | None = None,
        return_debug: bool = False,
    ) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], dict[str, Any]]:
        """Execute vector + BM25 -> RRF (top 15) -> cross-encoder rerank (top 5)."""
        settings = get_settings()
        final_k = top_k or settings.final_top_k
        cand_k = rerank_candidates or settings.rerank_candidates
        k_val = rrf_k or settings.rrf_k

        if not query or not query.strip():
            return ([], {"candidates": []}) if return_debug else []

        vec_hits = self.vector_store.search(query, top_k=max(settings.vector_top_k, cand_k))
        bm25_hits = self.bm25_retriever.search(query, top_k=max(settings.bm25_top_k, cand_k))

        fused_candidates = reciprocal_rank_fusion(
            vector_results=vec_hits,
            bm25_results=bm25_hits,
            rrf_k=k_val,
            top_n=cand_k,
        )

        final_results = self.reranker.rerank(query, fused_candidates, top_k=final_k)

        if return_debug:
            debug_info = {
                "vector_count": len(vec_hits),
                "bm25_count": len(bm25_hits),
                "rrf_candidate_count": len(fused_candidates),
                "candidates": fused_candidates,
            }
            return final_results, debug_info
        return final_results
