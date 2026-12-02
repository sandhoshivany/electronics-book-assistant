"""Tests for citation formatting and evidence validation."""

from __future__ import annotations

from src.utils.citations import (
    extract_citations_from_text,
    format_citation,
    validate_answer_citations,
    validate_citations,
)


def test_format_and_extract_citations():
    line = format_citation("DC Electrical Circuit Analysis: A Practical Approach", 78)
    assert line == "**Source:** DC Electrical Circuit Analysis: A Practical Approach — PDF Page 78."
    parsed = extract_citations_from_text(line)
    assert parsed == [("DC Electrical Circuit Analysis: A Practical Approach", 78)]


def test_validate_citations_catches_fabricated_page_and_doc():
    retrieved = [
        {
            "document_title": "DC Electrical Circuit Analysis: A Practical Approach",
            "document_id": "dc_electrical_circuit_analysis",
            "pdf_pages": [78, 79],
            "text": "Ohm's Law relates voltage, current, and resistance: I = V / R.",
        }
    ]
    counts = {
        "DC Electrical Circuit Analysis: A Practical Approach": 374,
        "Semiconductor Devices: Theory and Application, 2E": 485,
    }

    ok = validate_citations(
        [{"document_title": "DC Electrical Circuit Analysis: A Practical Approach", "pdf_page": 78}],
        retrieved,
        counts,
    )
    assert ok.is_valid
    assert len(ok.valid_citations) == 1

    bad_page = validate_citations(
        [{"document_title": "DC Electrical Circuit Analysis: A Practical Approach", "pdf_page": 250}],
        retrieved,
        counts,
    )
    assert not bad_page.is_valid
    assert len(bad_page.invalid_citations) == 1

    bad_range = validate_citations(
        [{"document_title": "DC Electrical Circuit Analysis: A Practical Approach", "pdf_page": 999}],
        retrieved,
        counts,
    )
    assert not bad_range.is_valid

    bad_doc = validate_citations(
        [{"document_title": "Invented Electronics Book", "pdf_page": 10}],
        retrieved,
        counts,
    )
    assert not bad_doc.is_valid


def test_validate_answer_citations_end_to_end():
    retrieved = [
        {
            "document_title": "Semiconductor Devices: Theory and Application, 2E",
            "document_id": "semiconductor_devices",
            "pdf_pages": [30],
            "text": "The depletion region forms at the PN junction.",
        }
    ]
    answer = (
        "A depletion region forms where N and P materials meet.\n\n"
        "**Source:** Semiconductor Devices: Theory and Application, 2E — PDF Page 30."
    )
    res = validate_answer_citations(answer, retrieved)
    assert res.is_valid
    assert res.valid_citations == [
        {"document_title": "Semiconductor Devices: Theory and Application, 2E", "pdf_page": 30}
    ]
