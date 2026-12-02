"""Text cleaning and normalization utilities for extracted textbook content."""

from __future__ import annotations

import re
import unicodedata


def clean_extracted_text(text: str) -> str:
    """Clean extracted PDF page text while preserving equations, units, and paragraphs."""
    if not text:
        return ""

    # Normalize compatibility unicode (keeps Greek letters, Omega, arrows, etc.)
    cleaned = unicodedata.normalize("NFKC", text)

    # Replace non-breaking and zero-width characters
    cleaned = cleaned.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")

    # Normalize line endings
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")

    # Collapse spaces/tabs within lines while preserving paragraph newlines
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in cleaned.split("\n")]
    cleaned = "\n".join(lines)

    # Collapse 3+ consecutive newlines to paragraph break
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    return cleaned.strip()


def normalize_math_symbols(text: str) -> str:
    """Normalize mathematical symbols to ASCII equivalents for formula parsing."""
    if not text:
        return ""
    replacements = {
        "−": "-",
        "–": "-",
        "—": "-",
        "×": "*",
        "·": "*",
        "÷": "/",
        "≈": "=",
        "μ": "u",
        "µ": "u",
    }
    out = text
    for src, dst in replacements.items():
        out = out.replace(src, dst)
    return out
