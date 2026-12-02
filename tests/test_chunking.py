"""Tests for Phase 2 text cleaning and section-aware chunking."""

from __future__ import annotations

import json

import pytest

from src.config import get_settings
from src.ingestion.text_cleaner import clean_extracted_text, normalize_math_symbols


def _load_chunks() -> list[dict]:
    settings = get_settings()
    if not settings.chunks_path.exists():
        pytest.skip("chunks.jsonl not generated yet")
    with settings.chunks_path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_text_cleaner_preserves_equations_and_paragraphs():
    raw = "Line one\u00a0with  spaces.\n\n\n\nR = V / I\r\n"
    cleaned = clean_extracted_text(raw)
    assert "\u00a0" not in cleaned
    assert "\n\n\n" not in cleaned
    assert "R = V / I" in cleaned
    assert normalize_math_symbols("V = I×R − 0.7") == "V = I*R - 0.7"


def test_chunks_schema_and_metadata():
    chunks = _load_chunks()
    assert len(chunks) > 200

    required_keys = {
        "chunk_id",
        "document_id",
        "document_title",
        "section",
        "pdf_pages",
        "text",
    }
    ids = set()
    doc_ids = set()

    for ch in chunks:
        assert required_keys.issubset(ch.keys())
        assert ch["chunk_id"] not in ids
        ids.add(ch["chunk_id"])
        doc_ids.add(ch["document_id"])
        assert isinstance(ch["pdf_pages"], list)
        assert len(ch["pdf_pages"]) >= 1
        assert ch["pdf_pages"] == sorted(set(ch["pdf_pages"]))
        assert all(isinstance(p, int) and p >= 1 for p in ch["pdf_pages"])
        assert len(ch["text"].strip()) > 0

    assert "dc_electrical_circuit_analysis" in doc_ids
    assert "semiconductor_devices" in doc_ids


def test_page_ranges_and_cross_page_chunks():
    chunks = _load_chunks()
    cross_page = [ch for ch in chunks if len(ch["pdf_pages"]) > 1]
    assert len(cross_page) > 10

    for ch in chunks:
        if ch["document_id"] == "dc_electrical_circuit_analysis":
            assert max(ch["pdf_pages"]) <= 374
        elif ch["document_id"] == "semiconductor_devices":
            assert max(ch["pdf_pages"]) <= 485
