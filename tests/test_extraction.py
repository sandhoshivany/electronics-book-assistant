"""Tests for Phase 1 PDF extraction pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.config import get_settings


def _load_pages() -> list[dict]:
    settings = get_settings()
    if not settings.pages_path.exists():
        pytest.skip("pages.jsonl not generated yet")
    with settings.pages_path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_both_textbooks_extracted_with_exact_page_counts():
    pages = _load_pages()
    by_doc: dict[str, list[dict]] = {}
    for p in pages:
        by_doc.setdefault(p["document_id"], []).append(p)

    assert "dc_electrical_circuit_analysis" in by_doc
    assert "semiconductor_devices" in by_doc

    t1_pages = by_doc["dc_electrical_circuit_analysis"]
    t2_pages = by_doc["semiconductor_devices"]

    assert len(t1_pages) == 374
    assert len(t2_pages) == 485
    assert [p["pdf_page"] for p in t1_pages] == list(range(1, 375))
    assert [p["pdf_page"] for p in t2_pages] == list(range(1, 486))


def test_titles_and_section_metadata_preserved():
    pages = _load_pages()
    by_key = {(p["document_id"], p["pdf_page"]): p for p in pages}

    p78 = by_key[("dc_electrical_circuit_analysis", 78)]
    assert p78["document_title"] == "DC Electrical Circuit Analysis: A Practical Approach"
    assert "Ohm's Law" in p78["section"]
    assert p78["text"].count("3.5 Ohm's Law") == 1

    p30_t2 = by_key[("semiconductor_devices", 30)]
    assert p30_t2["document_title"] == "Semiconductor Devices: Theory and Application, 2E"
    assert "PN Junction" in p30_t2["section"]
    assert p30_t2["text"].count("2.2 The PN Junction") == 1


def test_equations_and_tables_extracted():
    pages = _load_pages()
    by_key = {(p["document_id"], p["pdf_page"]): p for p in pages}

    # Equation 2.11: R = rho * l / A on page 48 of textbook_1
    p48 = by_key[("dc_electrical_circuit_analysis", 48)]
    assert "(2.11)" in p48["text"]
    assert "/" in p48["text"]

    # Equation 3.3 & V/I on page 79 of textbook_1
    p79 = by_key[("dc_electrical_circuit_analysis", 79)]
    assert "V = I × R" in p79["text"] or "V = I×R" in p79["text"]
    assert "R = V / I" in p79["text"]

    # Table on page 15 (metric prefixes) and page 49 (resistivity)
    p15 = by_key[("dc_electrical_circuit_analysis", 15)]
    assert len(p15["tables"]) >= 1
    assert "| Exponent | Name | Abbreviation |" in p15["text"]

    p49 = by_key[("dc_electrical_circuit_analysis", 49)]
    assert len(p49["tables"]) >= 1
    assert "Silver" in p49["text"] and "Copper" in p49["text"]


def test_footer_page_numbers_removed():
    pages = _load_pages()
    by_key = {(p["document_id"], p["pdf_page"]): p for p in pages}

    p52 = by_key[("dc_electrical_circuit_analysis", 52)]
    assert not p52["text"].strip().endswith("\n52")
    assert p52["text"].strip() != "52"
