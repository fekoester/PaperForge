from __future__ import annotations

import re

from rapidfuzz import fuzz


def normalize_text(text: str) -> str:
    """
    Normalize text for evidence quote matching.

    This handles many PDF extraction artifacts:
    - lowercase conversion
    - line breaks
    - hyphenated line breaks
    - repeated whitespace
    - extra quotes
    - unicode minus variants
    """
    text = text.lower()

    text = text.replace("-\n", "")
    text = text.replace("\n", " ")
    text = text.replace("−", "-")
    text = text.replace("–", "-")
    text = text.replace("—", "-")
    text = text.replace("“", '"').replace("”", '"')

    # Remove surrounding quotes often added by the model.
    text = text.strip().strip('"').strip("'")

    # Normalize whitespace.
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def normalize_mathish_text(text: str) -> str:
    """
    More aggressive normalization for equations.

    Removes most spacing and punctuation noise while keeping letters,
    numbers, and common math symbols.
    """
    text = normalize_text(text)

    # Normalize common unicode math-ish symbols.
    replacements = {
        "Σ": "sum",
        "∑": "sum",
        "·": "*",
        "×": "*",
        "∈": "in",
        "≤": "<=",
        "≥": ">=",
    }

    for src, dst in replacements.items():
        text = text.replace(src.lower(), dst)

    # Keep alphanumeric and common math symbols.
    text = re.sub(r"[^a-z0-9_+\-*/=().,^<>]+", "", text)

    return text


def evidence_match_score(quote: str, page_text: str) -> float:
    """
    Return fuzzy evidence match score in [0, 1].
    """
    quote_norm = normalize_text(quote)
    page_norm = normalize_text(page_text)

    if not quote_norm:
        return 0.0

    # Exact normalized substring match.
    if quote_norm in page_norm:
        return 1.0

    # Fuzzy prose match.
    prose_score = fuzz.partial_ratio(quote_norm, page_norm) / 100.0

    # Fuzzy math-style match.
    quote_math = normalize_mathish_text(quote)
    page_math = normalize_mathish_text(page_text)

    if quote_math and quote_math in page_math:
        return max(prose_score, 0.95)

    math_score = fuzz.partial_ratio(quote_math, page_math) / 100.0 if quote_math else 0.0

    return max(prose_score, math_score)


def verify_quote_on_page(
    quote: str,
    page_text: str,
    threshold: float = 0.78,
) -> bool:
    return evidence_match_score(quote, page_text) >= threshold