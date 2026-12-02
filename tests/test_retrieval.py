"""Tests for Phase 3 & Phase 4 retrieval components (Vector, BM25, RRF, Reranker)."""

from __future__ import annotations

import pytest

from src.config import get_settings
from src.evaluation.metrics import compute_hit_rate, is_top_k_hit
from src.retrieval.bm25_search import BM25Retriever, tokenize_electronics
from src.retrieval.hybrid_search import HybridRetriever, reciprocal_rank_fusion
from src.retrieval.vector_store import VectorStore


def test_electronics_tokenizer():
    tokens = tokenize_electronics("Ohm's Law: R = 10 kΩ, VCE = 5V, KVL & KCL")
    assert "ohm" in tokens
    assert "law" in tokens
    assert "k" in tokens or "10" in tokens
    assert "vce" in tokens
    assert "kvl" in tokens
    assert "kcl" in tokens


def test_reciprocal_rank_fusion_math():
    vec = [
        {"chunk_id": "c1", "text": "a", "vector_score": 0.9},
        {"chunk_id": "c2", "text": "b", "vector_score": 0.8},
        {"chunk_id": "c3", "text": "c", "vector_score": 0.7},
    ]
    bm25 = [
        {"chunk_id": "c2", "text": "b", "bm25_score": 12.0},
        {"chunk_id": "c4", "text": "d", "bm25_score": 10.0},
        {"chunk_id": "c1", "text": "a", "bm25_score": 8.0},
    ]
    fused = reciprocal_rank_fusion(vec, bm25, rrf_k=60, top_n=15)
    ids = [c["chunk_id"] for c in fused]
    # c2 appears at rank 2 (vec) and rank 1 (bm25) => 1/62 + 1/61
    # c1 appears at rank 1 (vec) and rank 3 (bm25) => 1/61 + 1/63
    assert len(fused) == 4
    assert ids[0] == "c2"
    assert ids[1] == "c1"
    assert fused[0]["rrf_score"] == pytest.approx(1.0 / 62.0 + 1.0 / 61.0)


def test_indexes_search_and_hybrid_rerank():
    settings = get_settings()
    if not settings.faiss_index_path.exists() or not settings.bm25_index_path.exists():
        pytest.skip("Indexes not built yet")

    vs = VectorStore.load()
    vec_5 = vs.search("What is Ohm's law?", top_k=5)
    vec_15 = vs.search("What is Ohm's law?", top_k=15)
    assert len(vec_5) == 5
    assert len(vec_15) == 15
    assert all("vector_score" in r and r["pdf_pages"] for r in vec_5)

    bm = BM25Retriever.load()
    bm_hits = bm.search("Kirchhoff's Voltage Law KVL", top_k=15)
    assert len(bm_hits) > 0
    assert all("bm25_score" in r for r in bm_hits)

    hybrid = HybridRetriever(vector_store=vs, bm25_retriever=bm)
    results, debug = hybrid.search("What is Ohm's law formula V = I R?", return_debug=True)
    assert debug["rrf_candidate_count"] == 15
    assert len(results) == 5
    for r in results:
        assert "rrf_score" in r
        assert "reranker_score" in r
        assert "document_title" in r
        assert "pdf_pages" in r


def test_evaluation_hit_rate_metrics():
    chunks = [
        {"document_id": "semiconductor_devices", "pdf_pages": [78]},
        {"document_id": "dc_electrical_circuit_analysis", "pdf_pages": [78, 79]},
    ]
    assert is_top_k_hit(chunks, "dc_electrical_circuit_analysis", [78], k=5)
    assert not is_top_k_hit(chunks, "dc_electrical_circuit_analysis", [78], k=1)
    assert compute_hit_rate([True, False, True, True]) == pytest.approx(75.0)
