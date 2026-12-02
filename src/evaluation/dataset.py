"""Fixed 15-question evaluation dataset grounded in both James M. Fiore textbooks."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from src.config import get_settings


@dataclass(frozen=True)
class EvaluationQuestion:
    """Single ground-truth evaluation query with expected textbook and PDF pages."""

    id: str
    topic: str
    question: str
    expected_document_id: str
    expected_document_title: str
    expected_pages: list[int]


DEFAULT_EVAL_QUESTIONS: list[EvaluationQuestion] = [
    EvaluationQuestion(
        id="Q01",
        topic="Engineering Notation",
        question="What is the difference between scientific notation and engineering notation, and what exponent rule does engineering notation require?",
        expected_document_id="dc_electrical_circuit_analysis",
        expected_document_title="DC Electrical Circuit Analysis: A Practical Approach",
        expected_pages=[14, 15],
    ),
    EvaluationQuestion(
        id="Q02",
        topic="Charge and Current",
        question="How is electric current defined in terms of charge and time, and how many electrons make up one coulomb?",
        expected_document_id="dc_electrical_circuit_analysis",
        expected_document_title="DC Electrical Circuit Analysis: A Practical Approach",
        expected_pages=[34, 35],
    ),
    EvaluationQuestion(
        id="Q03",
        topic="Energy and Voltage",
        question="How is voltage defined in terms of energy in joules and charge in coulombs?",
        expected_document_id="dc_electrical_circuit_analysis",
        expected_document_title="DC Electrical Circuit Analysis: A Practical Approach",
        expected_pages=[36],
    ),
    EvaluationQuestion(
        id="Q04",
        topic="Power and Efficiency",
        question="What is the formula for electrical power efficiency using output power and input power?",
        expected_document_id="dc_electrical_circuit_analysis",
        expected_document_title="DC Electrical Circuit Analysis: A Practical Approach",
        expected_pages=[39, 40],
    ),
    EvaluationQuestion(
        id="Q05",
        topic="Resistivity Formula",
        question="What is Equation 2.11 for resistance in terms of resistivity rho, length l, and cross-sectional area A?",
        expected_document_id="dc_electrical_circuit_analysis",
        expected_document_title="DC Electrical Circuit Analysis: A Practical Approach",
        expected_pages=[48],
    ),
    EvaluationQuestion(
        id="Q06",
        topic="Resistor Color Code",
        question="How does the four-band resistor color code represent resistance value and tolerance?",
        expected_document_id="dc_electrical_circuit_analysis",
        expected_document_title="DC Electrical Circuit Analysis: A Practical Approach",
        expected_pages=[54, 55],
    ),
    EvaluationQuestion(
        id="Q07",
        topic="Ohm's Law",
        question="State Ohm's law (Equation 3.3) relating voltage, current, and resistance, and show how to calculate current for a 9 V battery and 40 ohm resistor.",
        expected_document_id="dc_electrical_circuit_analysis",
        expected_document_title="DC Electrical Circuit Analysis: A Practical Approach",
        expected_pages=[78, 79],
    ),
    EvaluationQuestion(
        id="Q08",
        topic="Kirchhoff's Voltage Law & VDR",
        question="State Kirchhoff's Voltage Law (KVL) and explain the Voltage Divider Rule (VDR) in series circuits.",
        expected_document_id="dc_electrical_circuit_analysis",
        expected_document_title="DC Electrical Circuit Analysis: A Practical Approach",
        expected_pages=[82, 83],
    ),
    EvaluationQuestion(
        id="Q09",
        topic="Parallel Equivalent Resistance",
        question="What is Equation 4.3 for the equivalent resistance RParallel of N resistors connected in parallel?",
        expected_document_id="dc_electrical_circuit_analysis",
        expected_document_title="DC Electrical Circuit Analysis: A Practical Approach",
        expected_pages=[112, 113],
    ),
    EvaluationQuestion(
        id="Q10",
        topic="Kirchhoff's Current Law & CDR",
        question="State Kirchhoff's Current Law (KCL) and the Current Divider Rule (CDR) for parallel resistive networks.",
        expected_document_id="dc_electrical_circuit_analysis",
        expected_document_title="DC Electrical Circuit Analysis: A Practical Approach",
        expected_pages=[115, 116],
    ),
    EvaluationQuestion(
        id="Q11",
        topic="Maximum Power Transfer",
        question="What condition achieves maximum power transfer to a load resistor in a DC circuit?",
        expected_document_id="dc_electrical_circuit_analysis",
        expected_document_title="DC Electrical Circuit Analysis: A Practical Approach",
        expected_pages=[188, 189],
    ),
    EvaluationQuestion(
        id="Q12",
        topic="PN Junction Depletion Region",
        question="How is the depletion region formed at a PN junction when N-type and P-type semiconductor materials meet?",
        expected_document_id="semiconductor_devices",
        expected_document_title="Semiconductor Devices: Theory and Application, 2E",
        expected_pages=[30, 31],
    ),
    EvaluationQuestion(
        id="Q13",
        topic="Zener Diode",
        question="How does a Zener diode operate under reverse bias and avalanche or Zener breakdown?",
        expected_document_id="semiconductor_devices",
        expected_document_title="Semiconductor Devices: Theory and Application, 2E",
        expected_pages=[47, 48],
    ),
    EvaluationQuestion(
        id="Q14",
        topic="Half-Wave Rectification",
        question="Explain how half-wave rectification removes the negative portion of an AC waveform using a diode.",
        expected_document_id="semiconductor_devices",
        expected_document_title="Semiconductor Devices: Theory and Application, 2E",
        expected_pages=[64, 65],
    ),
    EvaluationQuestion(
        id="Q15",
        topic="BJT Voltage Divider Bias",
        question="How does voltage divider bias stabilize the Q-point of a Bipolar Junction Transistor (BJT)?",
        expected_document_id="semiconductor_devices",
        expected_document_title="Semiconductor Devices: Theory and Application, 2E",
        expected_pages=[123, 124],
    ),
]


def save_default_dataset(path: Path | None = None) -> Path:
    """Write the fixed evaluation questions to data/evaluation/questions.json."""
    settings = get_settings()
    target = path or settings.eval_questions_path
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(q) for q in DEFAULT_EVAL_QUESTIONS]
    with target.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return target


def load_evaluation_dataset(path: Path | None = None) -> list[EvaluationQuestion]:
    """Load evaluation questions from JSON, creating the fixed default file if absent."""
    settings = get_settings()
    target = path or settings.eval_questions_path
    if not target.exists():
        save_default_dataset(target)
    with target.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    return [EvaluationQuestion(**item) for item in raw]
