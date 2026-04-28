from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal


Category = Literal[
    "title",
    "research_problem",
    "contribution",
    "method",
    "equation",
    "definition",
    "assumption",
    "metric",
    "dataset",
    "result",
    "limitation",
    "implementation_detail",
    "open_question",
    "other",
]


ALLOWED_CATEGORIES = {
    "title",
    "research_problem",
    "contribution",
    "method",
    "equation",
    "definition",
    "assumption",
    "metric",
    "dataset",
    "result",
    "limitation",
    "implementation_detail",
    "open_question",
    "other",
}


@dataclass
class RawCard:
    title: str
    text: str
    category: str
    importance: float
    confidence: float
    evidence_quote: str


def parse_card_blocks(raw_text: str) -> list[RawCard]:
    """
    Parse model output in BEGIN_ITEM / END_ITEM block format.

    This parser is intentionally forgiving:
    - ignores text outside item blocks
    - accepts missing fields with defaults
    - clips scores
    - normalizes category
    """
    blocks = re.findall(
        r"BEGIN_ITEM(.*?)END_ITEM",
        raw_text,
        flags=re.DOTALL | re.IGNORECASE,
    )

    cards: list[RawCard] = []

    for block in blocks:
        fields = _parse_fields(block)

        title = fields.get("TITLE", "").strip()
        text = fields.get("TEXT", "").strip()
        category = normalize_category(fields.get("CATEGORY", "other"))
        importance = parse_score(fields.get("IMPORTANCE", "0.5"))
        confidence = parse_score(fields.get("CONFIDENCE", "0.5"))
        evidence_quote = fields.get("EVIDENCE", "").strip()

        # Minimal quality gate. Skip useless cards.
        if not title and not text:
            continue

        if not evidence_quote:
            # Keep the card, but confidence will later be penalized.
            evidence_quote = ""

        cards.append(
            RawCard(
                title=title or text[:80],
                text=text,
                category=category,
                importance=importance,
                confidence=confidence,
                evidence_quote=evidence_quote,
            )
        )

    return cards


def _parse_fields(block: str) -> dict[str, str]:
    """
    Parse fields like:

    TITLE: ...
    TEXT: ...
    EVIDENCE: ...

    Supports multi-line field values until the next FIELD: line.
    """
    field_names = {
        "TITLE",
        "CATEGORY",
        "IMPORTANCE",
        "CONFIDENCE",
        "TEXT",
        "EVIDENCE",
    }

    result: dict[str, str] = {}
    current_key: str | None = None
    current_lines: list[str] = []

    for raw_line in block.splitlines():
        line = raw_line.rstrip()

        match = re.match(r"^\s*([A-Z_]+)\s*:\s*(.*)$", line)

        if match and match.group(1) in field_names:
            if current_key is not None:
                result[current_key] = "\n".join(current_lines).strip()

            current_key = match.group(1)
            current_lines = [match.group(2).strip()]
        else:
            if current_key is not None:
                current_lines.append(line.strip())

    if current_key is not None:
        result[current_key] = "\n".join(current_lines).strip()

    return result


def normalize_category(category: str) -> str:
    normalized = category.strip().lower().replace(" ", "_").replace("-", "_")

    if normalized in ALLOWED_CATEGORIES:
        return normalized

    return "other"


def parse_score(value: str) -> float:
    match = re.search(r"\d+(?:\.\d+)?", value)

    if not match:
        return 0.5

    score = float(match.group(0))

    # Accept both 0.87 and 87.
    if score > 1.0:
        score = score / 100.0

    return max(0.0, min(1.0, score))