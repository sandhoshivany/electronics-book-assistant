"""Safe SymPy-based symbolic equation solver with SI unit handling."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import sympy as sp

from src.utils.logging import get_logger

logger = get_logger(__name__)

SI_PREFIXES: dict[str, float] = {
    "p": 1e-12,
    "n": 1e-9,
    "u": 1e-6,
    "µ": 1e-6,
    "μ": 1e-6,
    "m": 1e-3,
    "k": 1e3,
    "K": 1e3,
    "M": 1e6,
    "G": 1e9,
}

BASE_UNIT_ALIASES: dict[str, tuple[str, str]] = {
    # alias_lower -> (canonical_unit, quantity_type)
    "v": ("V", "voltage"),
    "volt": ("V", "voltage"),
    "volts": ("V", "voltage"),
    "a": ("A", "current"),
    "amp": ("A", "current"),
    "amps": ("A", "current"),
    "ampere": ("A", "current"),
    "amperes": ("A", "current"),
    "ω": ("Ω", "resistance"),
    "ohm": ("Ω", "resistance"),
    "ohms": ("Ω", "resistance"),
    "w": ("W", "power"),
    "watt": ("W", "power"),
    "watts": ("W", "power"),
    "s": ("s", "time"),
    "sec": ("s", "time"),
    "secs": ("s", "time"),
    "second": ("s", "time"),
    "seconds": ("s", "time"),
    "c": ("C", "charge"),
    "coulomb": ("C", "charge"),
    "coulombs": ("C", "charge"),
    "j": ("J", "energy"),
    "joule": ("J", "energy"),
    "joules": ("J", "energy"),
    "siemens": ("S", "conductance"),
    "hz": ("Hz", "frequency"),
    "%": ("%", "percentage"),
}


@dataclass(frozen=True)
class QuantityValue:
    """Parsed physical quantity with original value/unit and SI base value."""

    raw_text: str
    value: float
    unit: str
    si_value: float
    si_unit: str
    quantity_type: str


@dataclass
class SympyCalculationResult:
    """Complete verified symbolic & numerical calculation output."""

    formula_display: str
    symbolic_equation: str
    given_display: list[str] = field(default_factory=list)
    required_display: str = ""
    substitution_display: str = ""
    calculation_steps: list[str] = field(default_factory=list)
    numeric_value: float = 0.0
    unit: str = ""
    formatted_answer: str = ""
    error: str | None = None


def parse_quantity(value_str: str) -> QuantityValue:
    """Parse a numerical string with optional engineering/SI prefix and unit."""
    raw = value_str.strip()
    m = re.match(
        r"^\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*([a-zA-ZΩµμ%]*)\s*$",
        raw,
    )
    if not m:
        raise ValueError(f"Could not parse quantity: {value_str!r}")

    num = float(m.group(1))
    unit_raw = m.group(2).strip()
    if not unit_raw:
        return QuantityValue(
            raw_text=raw,
            value=num,
            unit="",
            si_value=num,
            si_unit="",
            quantity_type="dimensionless",
        )

    # Check exact base unit first (e.g., "V", "m" vs "mA", "M" vs "MΩ")
    lower = unit_raw.lower()
    if lower in BASE_UNIT_ALIASES:
        canon, qtype = BASE_UNIT_ALIASES[lower]
        return QuantityValue(
            raw_text=raw,
            value=num,
            unit=canon,
            si_value=num,
            si_unit=canon,
            quantity_type=qtype,
        )

    # Check SI prefix + base unit (e.g., mA, kΩ, uA, MW, ms)
    prefix = unit_raw[0]
    rest = unit_raw[1:].lower()
    if prefix in SI_PREFIXES and rest in BASE_UNIT_ALIASES:
        scale = SI_PREFIXES[prefix]
        canon, qtype = BASE_UNIT_ALIASES[rest]
        return QuantityValue(
            raw_text=raw,
            value=num,
            unit=unit_raw,
            si_value=num * scale,
            si_unit=canon,
            quantity_type=qtype,
        )

    # Fallback: keep original unit unscaled
    return QuantityValue(
        raw_text=raw,
        value=num,
        unit=unit_raw,
        si_value=num,
        si_unit=unit_raw,
        quantity_type="unknown",
    )


def format_engineering_value(si_value: float, unit: str) -> str:
    """Format an SI value concisely, adding engineering prefix form when helpful."""
    if abs(si_value) < 1e-15:
        return f"0 {unit}".strip()

    abs_val = abs(si_value)
    base_str = f"{si_value:.6g} {unit}".strip()

    if not unit or unit == "%":
        return base_str

    pref_list = [
        (1e9, "G"),
        (1e6, "M"),
        (1e3, "k"),
        (1.0, ""),
        (1e-3, "m"),
        (1e-6, "μ"),
        (1e-9, "n"),
        (1e-12, "p"),
    ]
    for scale, prefix in pref_list:
        scaled = abs_val / scale
        if 1.0 <= scaled < 1000.0:
            if prefix == "":
                return base_str
            eng_num = si_value / scale
            return f"{base_str} ({eng_num:.6g} {prefix}{unit})"
    return base_str


def solve_symbolic_equation(
    equation_lhs: str,
    equation_rhs: str,
    target_symbol: str,
    known_values: dict[str, QuantityValue],
    target_unit: str,
    formula_display: str,
    required_display: str,
) -> SympyCalculationResult:
    """Solve lhs = rhs symbolically for target_symbol and substitute known SI values."""
    # Whitelist allowed algebraic symbols only (never execute arbitrary Python)
    all_names = sorted(set(re.findall(r"\b[A-Za-z][A-Za-z0-9_]*\b", f"{equation_lhs} {equation_rhs} {target_symbol}")))
    sym_map: dict[str, sp.Symbol] = {
        name: sp.Symbol(name, real=True, positive=False) for name in all_names
    }

    try:
        lhs_expr = sp.sympify(equation_lhs, locals=sym_map)
        rhs_expr = sp.sympify(equation_rhs, locals=sym_map)
        target_sym = sym_map[target_symbol]
    except Exception as exc:
        return SympyCalculationResult(
            formula_display=formula_display,
            symbolic_equation=f"{equation_lhs} = {equation_rhs}",
            error=f"Invalid symbolic expression: {exc}",
        )

    eq = sp.Eq(lhs_expr, rhs_expr)
    solutions = sp.solve(eq, target_sym)
    if not solutions:
        return SympyCalculationResult(
            formula_display=formula_display,
            symbolic_equation=f"{equation_lhs} = {equation_rhs}",
            error=f"SymPy could not solve symbolically for {target_symbol}.",
        )

    # Prefer positive physical solution when solving quadratic equations (e.g., I^2 * R = P)
    chosen_expr = solutions[-1] if len(solutions) > 1 else solutions[0]
    subs_dict = {sym_map[k]: sp.Float(v.si_value) for k, v in known_values.items() if k in sym_map}

    # Verify all required variables in chosen_expr have known values
    missing_syms = [str(s) for s in chosen_expr.free_symbols if s not in subs_dict]
    if missing_syms:
        return SympyCalculationResult(
            formula_display=formula_display,
            symbolic_equation=str(eq),
            error=f"Missing required variable(s): {', '.join(missing_syms)}",
        )

    try:
        evaluated_candidates = [
            complex(sol.evalf(subs=subs_dict)) for sol in solutions
        ]
        # Filter real physical values (prefer positive for resistance/current/voltage magnitude)
        real_vals = [c.real for c in evaluated_candidates if abs(c.imag) < 1e-12]
        if not real_vals:
            return SympyCalculationResult(
                formula_display=formula_display,
                symbolic_equation=str(eq),
                error="Symbolic solution yielded a non-real value.",
            )
        if len(real_vals) > 1:
            pos_vals = [v for v in real_vals if v >= 0]
            numeric_val = pos_vals[0] if pos_vals else real_vals[0]
        else:
            numeric_val = real_vals[0]
    except ZeroDivisionError:
        return SympyCalculationResult(
            formula_display=formula_display,
            symbolic_equation=str(eq),
            error="Division by zero encountered during SymPy evaluation.",
        )
    except Exception as exc:
        return SympyCalculationResult(
            formula_display=formula_display,
            symbolic_equation=str(eq),
            error=f"SymPy numerical evaluation failed: {exc}",
        )

    given_list = [
        f"{k} = {v.raw_text}" + (f" ({v.si_value:.6g} {v.si_unit})" if v.unit != v.si_unit else "")
        for k, v in known_values.items()
    ]

    sub_expr_str = str(chosen_expr)
    for k, v in known_values.items():
        sub_expr_str = re.sub(rf"\b{re.escape(k)}\b", f"({v.si_value:.6g} {v.si_unit})".strip(), sub_expr_str)

    formatted_ans = format_engineering_value(numeric_val, target_unit)
    steps = [
        f"Start with equation: {equation_lhs} = {equation_rhs}",
        f"Solve symbolically for {target_symbol}: {target_symbol} = {chosen_expr}",
        f"Substitute SI values: {target_symbol} = {sub_expr_str}",
        f"Evaluate with SymPy: {target_symbol} = {formatted_ans}",
    ]

    return SympyCalculationResult(
        formula_display=formula_display,
        symbolic_equation=f"{target_symbol} = {chosen_expr}",
        given_display=given_list,
        required_display=required_display,
        substitution_display=f"{target_symbol} = {sub_expr_str}",
        calculation_steps=steps,
        numeric_value=numeric_val,
        unit=target_unit,
        formatted_answer=formatted_ans,
    )


def solve_series_resistance(resistors: list[QuantityValue]) -> SympyCalculationResult:
    """Compute equivalent resistance of resistors in series using SymPy."""
    symbols = [sp.Symbol(f"R{i+1}", positive=True) for i in range(len(resistors))]
    expr = sum(symbols)
    subs = {sym: sp.Float(r.si_value) for sym, r in zip(symbols, resistors)}
    total = float(expr.evalf(subs=subs))
    formatted = format_engineering_value(total, "Ω")

    sym_terms = " + ".join(str(s) for s in symbols)
    val_terms = " + ".join(f"{r.si_value:.6g} Ω" for r in resistors)
    return SympyCalculationResult(
        formula_display="R_Total = R1 + R2 + ... + RN",
        symbolic_equation=f"R_Total = {sym_terms}",
        given_display=[f"R{i+1} = {r.raw_text}" for i, r in enumerate(resistors)],
        required_display="Total Series Resistance (R_Total)",
        substitution_display=f"R_Total = {val_terms}",
        calculation_steps=[
            f"Series resistance formula: R_Total = {sym_terms}",
            f"Substitute SI values: R_Total = {val_terms}",
            f"Evaluate with SymPy: R_Total = {formatted}",
        ],
        numeric_value=total,
        unit="Ω",
        formatted_answer=formatted,
    )


def solve_parallel_resistance(resistors: list[QuantityValue]) -> SympyCalculationResult:
    """Compute equivalent resistance of resistors in parallel using SymPy."""
    if any(r.si_value <= 0 for r in resistors):
        return SympyCalculationResult(
            formula_display="R_Parallel = 1 / (1/R1 + 1/R2 + ... + 1/RN)",
            symbolic_equation="1 / R_Parallel = sum(1/Ri)",
            error="All resistor values must be positive (> 0 Ω) for parallel combination.",
        )

    symbols = [sp.Symbol(f"R{i+1}", positive=True) for i in range(len(resistors))]
    recip_sum = sum(1 / s for s in symbols)
    expr = 1 / recip_sum
    subs = {sym: sp.Float(r.si_value) for sym, r in zip(symbols, resistors)}
    total = float(expr.evalf(subs=subs))
    formatted = format_engineering_value(total, "Ω")

    sym_terms = " + ".join(f"1/{s}" for s in symbols)
    val_terms = " + ".join(f"1/({r.si_value:.6g} Ω)" for r in resistors)
    return SympyCalculationResult(
        formula_display="R_Parallel = 1 / (1/R1 + 1/R2 + ... + 1/RN)",
        symbolic_equation=f"R_Parallel = 1 / ({sym_terms})",
        given_display=[f"R{i+1} = {r.raw_text}" for i, r in enumerate(resistors)],
        required_display="Equivalent Parallel Resistance (R_Parallel)",
        substitution_display=f"R_Parallel = 1 / ({val_terms})",
        calculation_steps=[
            f"Parallel resistance formula: R_Parallel = 1 / ({sym_terms})",
            f"Substitute SI values: R_Parallel = 1 / ({val_terms})",
            f"Evaluate with SymPy: R_Parallel = {formatted}",
        ],
        numeric_value=total,
        unit="Ω",
        formatted_answer=formatted,
    )
