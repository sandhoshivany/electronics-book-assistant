"""Textbook formula registry and evidence verifier grounded in Fiore textbooks."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FormulaSpec:
    """Verified electronics formula linked to textbook search keywords."""

    formula_id: str
    name: str
    formula_display: str
    lhs: str
    rhs: str
    variables: dict[str, tuple[str, str]]  # symbol -> (label, unit)
    search_query: str
    evidence_keywords: tuple[str, ...]
    required_doc_hint: str = "dc_electrical_circuit_analysis"


FORMULA_REGISTRY: dict[str, FormulaSpec] = {
    "ohms_law": FormulaSpec(
        formula_id="ohms_law",
        name="Ohm's Law",
        formula_display="V = I * R  (or  I = V / R,  R = V / I)",
        lhs="V",
        rhs="I * R",
        variables={
            "V": ("Voltage (V)", "V"),
            "I": ("Current (I)", "A"),
            "R": ("Resistance (R)", "Ω"),
        },
        search_query="Ohm's law V = I * R I = V / R resistance voltage current",
        evidence_keywords=("ohm", "v = i", "i = v", "r = v"),
    ),
    "power_vi": FormulaSpec(
        formula_id="power_vi",
        name="Electrical Power Law (P = I * V)",
        formula_display="P = I * V",
        lhs="P",
        rhs="I * V",
        variables={
            "P": ("Power (P)", "W"),
            "I": ("Current (I)", "A"),
            "V": ("Voltage (V)", "V"),
        },
        search_query="Power law P = I * V watts voltage current",
        evidence_keywords=("power", "p = i", "p = v"),
    ),
    "power_i2r": FormulaSpec(
        formula_id="power_i2r",
        name="Electrical Power Law (P = I^2 * R)",
        formula_display="P = I^2 * R",
        lhs="P",
        rhs="I**2 * R",
        variables={
            "P": ("Power (P)", "W"),
            "I": ("Current (I)", "A"),
            "R": ("Resistance (R)", "Ω"),
        },
        search_query="Power law P = I^2 * R power dissipated resistor",
        evidence_keywords=("power", "i^2", "24 w", "r = p"),
    ),
    "power_v2r": FormulaSpec(
        formula_id="power_v2r",
        name="Electrical Power Law (P = V^2 / R)",
        formula_display="P = V^2 / R",
        lhs="P",
        rhs="V**2 / R",
        variables={
            "P": ("Power (P)", "W"),
            "V": ("Voltage (V)", "V"),
            "R": ("Resistance (R)", "Ω"),
        },
        search_query="Power law P = V^2 / R power dissipation voltage resistance",
        evidence_keywords=("power", "v^2", "v2/r"),
    ),
    "charge_current": FormulaSpec(
        formula_id="charge_current",
        name="Charge and Current Relation",
        formula_display="I = Q / t",
        lhs="I",
        rhs="Q / t",
        variables={
            "I": ("Current (I)", "A"),
            "Q": ("Charge (Q)", "C"),
            "t": ("Time (t)", "s"),
        },
        search_query="Charge and current I = Q / t coulombs per second",
        evidence_keywords=("charge", "coulomb", "q", "t"),
    ),
    "voltage_energy": FormulaSpec(
        formula_id="voltage_energy",
        name="Voltage, Energy, and Charge",
        formula_display="V = W / Q",
        lhs="V",
        rhs="W / Q",
        variables={
            "V": ("Voltage (V)", "V"),
            "W": ("Energy (W)", "J"),
            "Q": ("Charge (Q)", "C"),
        },
        search_query="Voltage energy charge V = W / Q joules per coulomb",
        evidence_keywords=("voltage", "energy", "joule", "coulomb"),
    ),
    "efficiency": FormulaSpec(
        formula_id="efficiency",
        name="Power Efficiency",
        formula_display="eta = (P_out / P_in) * 100%",
        lhs="eta",
        rhs="(P_out / P_in) * 100",
        variables={
            "eta": ("Efficiency (η)", "%"),
            "P_out": ("Output Power (P_out)", "W"),
            "P_in": ("Input Power (P_in)", "W"),
        },
        search_query="Power and efficiency output power input power eta",
        evidence_keywords=("efficiency", "output", "input", "power"),
    ),
    "series_resistance": FormulaSpec(
        formula_id="series_resistance",
        name="Series Equivalent Resistance",
        formula_display="R_Total = R1 + R2 + ... + RN",
        lhs="R_Total",
        rhs="R1 + R2",
        variables={"R_Total": ("Total Resistance (R_Total)", "Ω")},
        search_query="Combining series components resistors in series R_Total = R1 + R2",
        evidence_keywords=("series", "resistor", "add", "sum"),
    ),
    "parallel_resistance": FormulaSpec(
        formula_id="parallel_resistance",
        name="Parallel Equivalent Resistance",
        formula_display="R_Parallel = 1 / (1/R1 + 1/R2 + ... + 1/RN)",
        lhs="R_Parallel",
        rhs="1 / (1/R1 + 1/R2)",
        variables={"R_Parallel": ("Parallel Resistance (R_Parallel)", "Ω")},
        search_query="Resistors in parallel R_Parallel = 1 / (1/R1 + 1/R2)",
        evidence_keywords=("parallel", "conductance", "rparallel", "1 / r1"),
    ),
    "voltage_divider": FormulaSpec(
        formula_id="voltage_divider",
        name="Voltage Divider Rule (VDR)",
        formula_display="V_x = V_source * (R_x / R_Total)",
        lhs="V_x",
        rhs="V_source * (R_x / R_Total)",
        variables={
            "V_x": ("Resistor Voltage (V_x)", "V"),
            "V_source": ("Source Voltage (V_source)", "V"),
            "R_x": ("Target Resistance (R_x)", "Ω"),
            "R_Total": ("Total Series Resistance (R_Total)", "Ω"),
        },
        search_query="Voltage Divider Rule VDR series circuit voltage across resistor",
        evidence_keywords=("voltage divider", "vdr", "series"),
    ),
    "current_divider": FormulaSpec(
        formula_id="current_divider",
        name="Current Divider Rule (CDR)",
        formula_display="I_1 = I_Total * (R_2 / (R_1 + R_2))",
        lhs="I_1",
        rhs="I_Total * (R_2 / (R_1 + R_2))",
        variables={
            "I_1": ("Branch Current (I_1)", "A"),
            "I_Total": ("Total Current (I_Total)", "A"),
            "R_1": ("Target Branch Resistance (R_1)", "Ω"),
            "R_2": ("Other Branch Resistance (R_2)", "Ω"),
        },
        search_query="Current Divider Rule CDR parallel circuit branch current",
        evidence_keywords=("current divider", "cdr", "parallel"),
    ),
    "conductance": FormulaSpec(
        formula_id="conductance",
        name="Conductance and Resistance",
        formula_display="G = 1 / R",
        lhs="G",
        rhs="1 / R",
        variables={
            "G": ("Conductance (G)", "S"),
            "R": ("Resistance (R)", "Ω"),
        },
        search_query="Conductance G reciprocal of resistance siemens",
        evidence_keywords=("conductance", "reciprocal", "siemens"),
    ),
}


def find_supporting_formula_chunk(
    formula_spec: FormulaSpec,
    retrieved_chunks: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Verify which retrieved textbook chunk actually supports the selected formula."""
    if not retrieved_chunks:
        return None

    best_chunk: dict[str, Any] | None = None
    best_hits = 0

    for ch in retrieved_chunks:
        text_lower = f"{ch.get('section', '')} {ch.get('text', '')}".lower()
        hits = sum(1 for kw in formula_spec.evidence_keywords if kw in text_lower)
        # Bonus if chunk is from the primary DC circuits textbook
        if ch.get("document_id") == formula_spec.required_doc_hint:
            hits += 1
        if hits > best_hits:
            best_hits = hits
            best_chunk = ch

    # Require at least one genuine keyword match in the chunk text itself
    if best_chunk is not None:
        raw_lower = f"{best_chunk.get('section', '')} {best_chunk.get('text', '')}".lower()
        if any(kw in raw_lower for kw in formula_spec.evidence_keywords):
            return best_chunk
    return None


def extract_quantities_from_question(question: str) -> dict[str, list[str]]:
    """Extract electrical quantity strings grouped by physical dimension."""
    pattern = re.compile(
        r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*"
        r"(kΩ|MΩ|mΩ|Ω|kohm|kohms|Mohm|Mohms|ohm|ohms|mV|kV|MV|V|volts|volt|"
        r"uA|µA|μA|mA|kA|A|amps|amp|amperes|ampere|"
        r"mW|kW|MW|W|watts|watt|ms|us|µs|s|secs|sec|seconds|second|"
        r"uC|mC|C|coulombs|coulomb|mJ|kJ|J|joules|joule|S|siemens)\b",
        re.IGNORECASE,
    )

    grouped: dict[str, list[str]] = {
        "voltage": [],
        "current": [],
        "resistance": [],
        "power": [],
        "charge": [],
        "time": [],
        "energy": [],
        "conductance": [],
    }

    for match in pattern.finditer(question):
        num_str, unit_str = match.group(1), match.group(2)
        u_low = unit_str.lower()
        raw_q = f"{num_str} {unit_str}"
        if u_low.endswith(("v", "volt", "volts")):
            grouped["voltage"].append(raw_q)
        elif u_low.endswith(("a", "amp", "amps", "ampere", "amperes")):
            grouped["current"].append(raw_q)
        elif u_low.endswith(("ω", "ohm", "ohms")):
            grouped["resistance"].append(raw_q)
        elif u_low.endswith(("w", "watt", "watts")):
            grouped["power"].append(raw_q)
        elif u_low.endswith(("c", "coulomb", "coulombs")):
            grouped["charge"].append(raw_q)
        elif u_low.endswith(("s", "sec", "secs", "second", "seconds")):
            grouped["time"].append(raw_q)
        elif u_low.endswith(("j", "joule", "joules")):
            grouped["energy"].append(raw_q)
        elif u_low in ("s", "siemens"):
            grouped["conductance"].append(raw_q)

    return grouped
