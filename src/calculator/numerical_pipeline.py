"""Numerical problem-solving pipeline combining retrieval, formula verification, and SymPy."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from src.calculator.formula_extractor import (
    FORMULA_REGISTRY,
    FormulaSpec,
    extract_quantities_from_question,
    find_supporting_formula_chunk,
)
from src.calculator.sympy_solver import (
    QuantityValue,
    SympyCalculationResult,
    parse_quantity,
    solve_parallel_resistance,
    solve_series_resistance,
    solve_symbolic_equation,
)
from src.config import FALLBACK_MESSAGE
from src.retrieval.hybrid_search import HybridRetriever
from src.utils.citations import format_citation
from src.utils.logging import get_logger

logger = get_logger(__name__)

QuestionCategory = Literal["conceptual", "numerical", "mixed"]


@dataclass
class NumericalPipelineResult:
    """Output of the numerical problem-solving pipeline."""

    category: QuestionCategory
    answered: bool
    needs_clarification: bool
    formatted_response: str
    calculation: SympyCalculationResult | None = None
    supporting_chunk: dict[str, Any] | None = None
    retrieved_chunks: list[dict[str, Any]] = field(default_factory=list)


def classify_question(question: str) -> QuestionCategory:
    """Classify a student query as conceptual, numerical, or mixed."""
    q = (question or "").strip().lower()
    if not q:
        return "conceptual"

    quantities = extract_quantities_from_question(question)
    has_numeric_quantities = any(bool(v) for v in quantities.values())

    calc_verbs = bool(
        re.search(
            r"\b(calculate|compute|find|determine|solve|evaluate|what is the total|"
            r"how much current|how much voltage|how much power|equivalent resistance)\b",
            q,
        )
    )
    conceptual_cues = bool(
        re.search(
            r"\b(explain|define|describe|why|what are|difference between|compare|state|how does)\b",
            q,
        )
    )

    if (has_numeric_quantities and calc_verbs) or (
        has_numeric_quantities
        and re.search(r"\b(what is|what will be|value of|resulting)\b", q)
    ):
        return "mixed" if conceptual_cues else "numerical"

    # Numerical question missing numbers (e.g., "Calculate the current across a resistor with 12 V")
    if calc_verbs and re.search(
        r"\b(current|voltage|resistance|power|equivalent resistance|resistors? in (?:series|parallel))\b",
        q,
    ) and not conceptual_cues:
        return "numerical"

    return "conceptual"


def _detect_target_quantity(question: str) -> str | None:
    """Identify which unknown electrical quantity the student wants to solve for."""
    q = question.lower()
    if re.search(r"\b(parallel\s+(?:equivalent\s+)?resistance|resistors?\s+in\s+parallel)\b", q):
        return "parallel_resistance"
    if re.search(r"\b(series\s+(?:equivalent\s+)?resistance|resistors?\s+in\s+series|total\s+resistance)\b", q):
        return "series_resistance"
    if re.search(r"\b(voltage divider|vdr)\b", q):
        return "voltage_divider"
    if re.search(r"\b(current divider|cdr)\b", q):
        return "current_divider"
    if re.search(r"\b(efficiency)\b", q):
        return "efficiency"
    if re.search(r"\b(conductance)\b", q):
        return "conductance"
    if re.search(r"\b(power|watts|dissipated|dissipation)\b", q):
        return "power"
    if re.search(r"\b(current|amps|amperes)\b", q):
        return "current"
    if re.search(r"\b(voltage|potential difference|drop)\b", q):
        return "voltage"
    if re.search(r"\b(resistance|resistor value|ohms)\b", q):
        return "resistance"
    if re.search(r"\b(charge|coulombs)\b", q):
        return "charge"
    if re.search(r"\b(energy|joules)\b", q):
        return "energy"
    return None


def _select_formula_and_inputs(
    target: str,
    parsed: dict[str, list[QuantityValue]],
    question: str,
) -> tuple[FormulaSpec | None, dict[str, Any], str | None]:
    """Choose the right formula and check whether required quantities are present.

    Returns (formula_spec, execution_payload, clarification_message_if_missing).
    """
    v_list = parsed["voltage"]
    i_list = parsed["current"]
    r_list = parsed["resistance"]
    p_list = parsed["power"]
    q_list = parsed["charge"]
    t_list = parsed["time"]
    w_list = parsed["energy"]

    if target == "series_resistance":
        spec = FORMULA_REGISTRY["series_resistance"]
        if len(r_list) < 2:
            return spec, {}, (
                "To calculate total series resistance, please provide at least two resistor values "
                "(for example: R1 = 100 Ω and R2 = 220 Ω)."
            )
        return spec, {"mode": "series", "resistors": r_list}, None

    if target == "parallel_resistance":
        spec = FORMULA_REGISTRY["parallel_resistance"]
        if len(r_list) < 2:
            return spec, {}, (
                "To calculate equivalent parallel resistance, please provide at least two resistor values "
                "(for example: R1 = 100 Ω and R2 = 100 Ω)."
            )
        return spec, {"mode": "parallel", "resistors": r_list}, None

    if target == "voltage_divider":
        spec = FORMULA_REGISTRY["voltage_divider"]
        if len(v_list) >= 1 and len(r_list) >= 2:
            # Determine target resistor (if question says "across R2" or "across 4 kΩ")
            total_r_val = sum(r.si_value for r in r_list)
            total_r_q = QuantityValue(
                raw_text=" + ".join(r.raw_text for r in r_list),
                value=total_r_val,
                unit="Ω",
                si_value=total_r_val,
                si_unit="Ω",
                quantity_type="resistance",
            )
            rx_q = r_list[-1]
            m_idx = re.search(r"\bacross\s+R(\d+)\b", question, re.IGNORECASE)
            if m_idx:
                idx = int(m_idx.group(1)) - 1
                if 0 <= idx < len(r_list):
                    rx_q = r_list[idx]
            else:
                m_across = re.search(r"across\s+(?:the\s+)?([0-9.]+\s*[a-zA-ZΩµμ]+)", question, re.IGNORECASE)
                if m_across:
                    try:
                        cand_q = parse_quantity(m_across.group(1))
                        for rq in r_list:
                            if abs(rq.si_value - cand_q.si_value) < 1e-9:
                                rx_q = rq
                                break
                    except ValueError:
                        pass
            return spec, {
                "mode": "equation",
                "target_symbol": "V_x",
                "target_unit": "V",
                "required_display": "Voltage across target resistor (V_x)",
                "known": {"V_source": v_list[0], "R_x": rx_q, "R_Total": total_r_q},
            }, None
        return spec, {}, (
            "To use the Voltage Divider Rule, please provide the source voltage and all series resistor values."
        )

    if target == "current_divider":
        spec = FORMULA_REGISTRY["current_divider"]
        if len(i_list) >= 1 and len(r_list) == 2:
            # Compute current in R1 by default (or R2 if specified)
            r1_q, r2_q = r_list[0], r_list[1]
            m_idx = re.search(r"\bthrough\s+R(\d+)\b", question, re.IGNORECASE)
            if m_idx and int(m_idx.group(1)) == 2:
                r1_q, r2_q = r_list[1], r_list[0]
            return spec, {
                "mode": "equation",
                "target_symbol": "I_1",
                "target_unit": "A",
                "required_display": "Branch Current (I_1)",
                "known": {"I_Total": i_list[0], "R_1": r1_q, "R_2": r2_q},
            }, None
        return spec, {}, (
            "To use the two-resistor Current Divider Rule, please provide the total current and both parallel resistor values."
        )

    if target == "efficiency":
        spec = FORMULA_REGISTRY["efficiency"]
        if len(p_list) >= 2:
            return spec, {
                "mode": "equation",
                "target_symbol": "eta",
                "target_unit": "%",
                "required_display": "Efficiency (η)",
                "known": {"P_out": p_list[0], "P_in": p_list[1]},
            }, None
        return spec, {}, "To calculate efficiency, please provide both output power (P_out) and input power (P_in)."

    if target == "conductance":
        spec = FORMULA_REGISTRY["conductance"]
        if r_list:
            return spec, {
                "mode": "equation",
                "target_symbol": "G",
                "target_unit": "S",
                "required_display": "Conductance (G)",
                "known": {"R": r_list[0]},
            }, None
        return spec, {}, "To calculate conductance, please provide the resistance (R) in ohms."

    if target == "current":
        if v_list and r_list:
            return FORMULA_REGISTRY["ohms_law"], {
                "mode": "equation",
                "target_symbol": "I",
                "target_unit": "A",
                "required_display": "Current (I)",
                "known": {"V": v_list[0], "R": r_list[0]},
            }, None
        if p_list and v_list:
            return FORMULA_REGISTRY["power_vi"], {
                "mode": "equation",
                "target_symbol": "I",
                "target_unit": "A",
                "required_display": "Current (I)",
                "known": {"P": p_list[0], "V": v_list[0]},
            }, None
        if p_list and r_list:
            return FORMULA_REGISTRY["power_i2r"], {
                "mode": "equation",
                "target_symbol": "I",
                "target_unit": "A",
                "required_display": "Current (I)",
                "known": {"P": p_list[0], "R": r_list[0]},
            }, None
        if q_list and t_list:
            return FORMULA_REGISTRY["charge_current"], {
                "mode": "equation",
                "target_symbol": "I",
                "target_unit": "A",
                "required_display": "Current (I)",
                "known": {"Q": q_list[0], "t": t_list[0]},
            }, None
        return FORMULA_REGISTRY["ohms_law"], {}, (
            "To calculate current (I), please provide two compatible known quantities "
            "(for example, Voltage and Resistance, or Power and Voltage, or Charge and Time)."
        )

    if target == "voltage":
        if i_list and r_list:
            return FORMULA_REGISTRY["ohms_law"], {
                "mode": "equation",
                "target_symbol": "V",
                "target_unit": "V",
                "required_display": "Voltage (V)",
                "known": {"I": i_list[0], "R": r_list[0]},
            }, None
        if p_list and i_list:
            return FORMULA_REGISTRY["power_vi"], {
                "mode": "equation",
                "target_symbol": "V",
                "target_unit": "V",
                "required_display": "Voltage (V)",
                "known": {"P": p_list[0], "I": i_list[0]},
            }, None
        if p_list and r_list:
            return FORMULA_REGISTRY["power_v2r"], {
                "mode": "equation",
                "target_symbol": "V",
                "target_unit": "V",
                "required_display": "Voltage (V)",
                "known": {"P": p_list[0], "R": r_list[0]},
            }, None
        if w_list and q_list:
            return FORMULA_REGISTRY["voltage_energy"], {
                "mode": "equation",
                "target_symbol": "V",
                "target_unit": "V",
                "required_display": "Voltage (V)",
                "known": {"W": w_list[0], "Q": q_list[0]},
            }, None
        return FORMULA_REGISTRY["ohms_law"], {}, (
            "To calculate voltage (V), please provide two compatible known quantities "
            "(for example, Current and Resistance, or Power and Current)."
        )

    if target == "resistance":
        if v_list and i_list:
            return FORMULA_REGISTRY["ohms_law"], {
                "mode": "equation",
                "target_symbol": "R",
                "target_unit": "Ω",
                "required_display": "Resistance (R)",
                "known": {"V": v_list[0], "I": i_list[0]},
            }, None
        if p_list and i_list:
            return FORMULA_REGISTRY["power_i2r"], {
                "mode": "equation",
                "target_symbol": "R",
                "target_unit": "Ω",
                "required_display": "Resistance (R)",
                "known": {"P": p_list[0], "I": i_list[0]},
            }, None
        if p_list and v_list:
            return FORMULA_REGISTRY["power_v2r"], {
                "mode": "equation",
                "target_symbol": "R",
                "target_unit": "Ω",
                "required_display": "Resistance (R)",
                "known": {"P": p_list[0], "V": v_list[0]},
            }, None
        return FORMULA_REGISTRY["ohms_law"], {}, (
            "To calculate resistance (R), please provide Voltage and Current, or Power and Current/Voltage."
        )

    if target == "power":
        if v_list and i_list:
            return FORMULA_REGISTRY["power_vi"], {
                "mode": "equation",
                "target_symbol": "P",
                "target_unit": "W",
                "required_display": "Power (P)",
                "known": {"V": v_list[0], "I": i_list[0]},
            }, None
        if i_list and r_list:
            return FORMULA_REGISTRY["power_i2r"], {
                "mode": "equation",
                "target_symbol": "P",
                "target_unit": "W",
                "required_display": "Power (P)",
                "known": {"I": i_list[0], "R": r_list[0]},
            }, None
        if v_list and r_list:
            return FORMULA_REGISTRY["power_v2r"], {
                "mode": "equation",
                "target_symbol": "P",
                "target_unit": "W",
                "required_display": "Power (P)",
                "known": {"V": v_list[0], "R": r_list[0]},
            }, None
        return FORMULA_REGISTRY["power_vi"], {}, (
            "To calculate electrical power (P), please provide Voltage and Current, Current and Resistance, or Voltage and Resistance."
        )

    if target == "charge" and i_list and t_list:
        return FORMULA_REGISTRY["charge_current"], {
            "mode": "equation",
            "target_symbol": "Q",
            "target_unit": "C",
            "required_display": "Charge (Q)",
            "known": {"I": i_list[0], "t": t_list[0]},
        }, None

    if target == "energy" and v_list and q_list:
        return FORMULA_REGISTRY["voltage_energy"], {
            "mode": "equation",
            "target_symbol": "W",
            "target_unit": "J",
            "required_display": "Energy (W)",
            "known": {"V": v_list[0], "Q": q_list[0]},
        }, None

    return None, {}, None


def format_numerical_answer(
    calc: SympyCalculationResult,
    supporting_chunk: dict[str, Any],
) -> str:
    """Format the verified SymPy result and textbook citation in the required structure."""
    given_bullets = "\n".join(f"- {item}" for item in calc.given_display)
    steps_bullets = "\n".join(f"{idx}. {st}" for idx, st in enumerate(calc.calculation_steps, start=1))
    ref_line = format_citation(supporting_chunk["document_title"], supporting_chunk["pdf_pages"])

    return (
        f"**Given:**\n{given_bullets}\n\n"
        f"**Required:** {calc.required_display}\n\n"
        f"**Formula:**\n`{calc.formula_display}`\n\n"
        f"**Substitution:**\n`{calc.substitution_display}`\n\n"
        f"**Calculation (SymPy):**\n{steps_bullets}\n\n"
        f"**Final Answer:**\n`{calc.formatted_answer}`\n\n"
        f"**Textbook Reference:**\n{ref_line}"
    )


class NumericalPipeline:
    """Grounded numerical calculator using hybrid retrieval + formula verification + SymPy."""

    def __init__(self, retriever: HybridRetriever | None = None) -> None:
        self.retriever = retriever

    def _get_retriever(self) -> HybridRetriever:
        if self.retriever is None:
            self.retriever = HybridRetriever()
        return self.retriever

    def solve(self, question: str) -> NumericalPipelineResult:
        """Process a numerical or mixed question with verified textbook formulas and SymPy."""
        category = classify_question(question)
        target = _detect_target_quantity(question)
        raw_grouped = extract_quantities_from_question(question)

        parsed_grouped: dict[str, list[QuantityValue]] = {}
        for dim, vals in raw_grouped.items():
            parsed_grouped[dim] = []
            for raw_val in vals:
                try:
                    parsed_grouped[dim].append(parse_quantity(raw_val))
                except ValueError:
                    pass

        if target is None:
            return NumericalPipelineResult(
                category=category,
                answered=False,
                needs_clarification=True,
                formatted_response=(
                    "Please clarify which electrical quantity you want to solve for "
                    "(e.g., voltage, current, resistance, power, series/parallel resistance) "
                    "along with the known values and units."
                ),
            )

        spec, payload, clarification = _select_formula_and_inputs(target, parsed_grouped, question)
        if clarification:
            return NumericalPipelineResult(
                category=category,
                answered=False,
                needs_clarification=True,
                formatted_response=clarification,
            )

        if spec is None:
            return NumericalPipelineResult(
                category=category,
                answered=False,
                needs_clarification=True,
                formatted_response=FALLBACK_MESSAGE,
            )

        # Retrieve supporting textbook evidence for the formula
        retriever = self._get_retriever()
        chunks = retriever.search(f"{question} {spec.search_query}", top_k=5)
        supporting_chunk = find_supporting_formula_chunk(spec, chunks)

        if supporting_chunk is None:
            logger.warning("No supporting textbook evidence found for formula %s", spec.formula_id)
            return NumericalPipelineResult(
                category=category,
                answered=False,
                needs_clarification=False,
                formatted_response=FALLBACK_MESSAGE,
                retrieved_chunks=chunks,
            )

        # Execute verified SymPy computation
        mode = payload.get("mode")
        if mode == "series":
            calc = solve_series_resistance(payload["resistors"])
        elif mode == "parallel":
            calc = solve_parallel_resistance(payload["resistors"])
        else:
            calc = solve_symbolic_equation(
                equation_lhs=spec.lhs,
                equation_rhs=spec.rhs,
                target_symbol=payload["target_symbol"],
                known_values=payload["known"],
                target_unit=payload["target_unit"],
                formula_display=spec.formula_display,
                required_display=payload["required_display"],
            )

        if calc.error:
            return NumericalPipelineResult(
                category=category,
                answered=False,
                needs_clarification=True,
                formatted_response=f"Could not complete calculation: {calc.error}",
                calculation=calc,
                supporting_chunk=supporting_chunk,
                retrieved_chunks=chunks,
            )

        formatted = format_numerical_answer(calc, supporting_chunk)
        return NumericalPipelineResult(
            category=category,
            answered=True,
            needs_clarification=False,
            formatted_response=formatted,
            calculation=calc,
            supporting_chunk=supporting_chunk,
            retrieved_chunks=chunks,
        )
