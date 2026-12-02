"""Tests for Phase 6 SymPy numerical calculator components."""

from __future__ import annotations

import pytest

from src.calculator.formula_extractor import extract_quantities_from_question
from src.calculator.numerical_pipeline import NumericalPipeline, classify_question
from src.calculator.sympy_solver import (
    format_engineering_value,
    parse_quantity,
    solve_parallel_resistance,
    solve_series_resistance,
    solve_symbolic_equation,
)


class _StubRetriever:
    def search(self, query: str, top_k: int = 5):
        return [
            {
                "chunk_id": "stub_ohms_79",
                "document_id": "dc_electrical_circuit_analysis",
                "document_title": "DC Electrical Circuit Analysis: A Practical Approach",
                "section": "3.5 Ohm's Law",
                "pdf_pages": [79, 82, 112, 115],
                "text": (
                    "Ohm's law V = I * R. Power law P = I * V and P = I^2 * R. "
                    "Voltage divider rule VDR series circuit. Current divider rule CDR parallel circuit. "
                    "RParallel = 1 / (1/R1 + 1/R2). Efficiency output power input power."
                ),
            }
        ]


def test_parse_quantity_si_prefixes():
    v = parse_quantity("12 V")
    assert v.si_value == pytest.approx(12.0)
    assert v.si_unit == "V"

    ma = parse_quantity("250 mA")
    assert ma.si_value == pytest.approx(0.25)
    assert ma.si_unit == "A"

    kohm = parse_quantity("4.7 kΩ")
    assert kohm.si_value == pytest.approx(4700.0)
    assert kohm.si_unit == "Ω"

    ua = parse_quantity("15 uA")
    assert ua.si_value == pytest.approx(15e-6)
    assert ua.si_unit == "A"


def test_ohms_law_and_power_sympy_solver():
    res = solve_symbolic_equation(
        equation_lhs="V",
        equation_rhs="I * R",
        target_symbol="I",
        known_values={"V": parse_quantity("9 V"), "R": parse_quantity("40 Ω")},
        target_unit="A",
        formula_display="I = V / R",
        required_display="Current (I)",
    )
    assert res.error is None
    assert res.numeric_value == pytest.approx(0.225)
    assert "A" in res.formatted_answer

    res_p = solve_symbolic_equation(
        equation_lhs="P",
        equation_rhs="I**2 * R",
        target_symbol="R",
        known_values={"P": parse_quantity("24 W"), "I": parse_quantity("2 A")},
        target_unit="Ω",
        formula_display="R = P / I^2",
        required_display="Resistance (R)",
    )
    assert res_p.error is None
    assert res_p.numeric_value == pytest.approx(6.0)
    assert "Ω" in res_p.formatted_answer


def test_series_and_parallel_resistance_sympy():
    r_list = [parse_quantity("100 Ω"), parse_quantity("200 Ω"), parse_quantity("300 Ω")]
    s_res = solve_series_resistance(r_list)
    assert s_res.numeric_value == pytest.approx(600.0)

    p_res = solve_parallel_resistance([parse_quantity("100 Ω"), parse_quantity("100 Ω")])
    assert p_res.numeric_value == pytest.approx(50.0)
    assert "Ω" in format_engineering_value(50.0, "Ω")


def test_numerical_pipeline_vdr_cdr_and_clarification():
    pipe = NumericalPipeline(retriever=_StubRetriever())

    # Voltage divider: 12 V across R1=2 kΩ and R2=4 kΩ -> across R2 = 8 V
    vdr_res = pipe.solve("Use voltage divider rule for 12 V source with R1 = 2 kΩ and R2 = 4 kΩ, find voltage across R2.")
    assert vdr_res.answered
    assert vdr_res.calculation is not None
    assert vdr_res.calculation.numeric_value == pytest.approx(8.0)
    assert "V" in vdr_res.calculation.formatted_answer

    # Current divider: 6 A total, R1=10 Ω, R2=20 Ω -> through R1 = 6 * 20 / 30 = 4 A
    cdr_res = pipe.solve("Use current divider rule with 6 A total current, R1 = 10 Ω and R2 = 20 Ω, find current through R1.")
    assert cdr_res.answered
    assert cdr_res.calculation is not None
    assert cdr_res.calculation.numeric_value == pytest.approx(4.0)

    # Missing parameter triggers clarification
    miss_res = pipe.solve("Calculate the power dissipated by a 10 Ω resistor.")
    assert not miss_res.answered
    assert miss_res.needs_clarification

    # Question classification
    assert classify_question("What is resistance?") == "conceptual"
    assert classify_question("Calculate power for 12 V and 2 A.") == "numerical"
    assert len(extract_quantities_from_question("12 V and 4.7 kΩ")["resistance"]) == 1
