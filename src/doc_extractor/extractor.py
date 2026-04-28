from __future__ import annotations

from pathlib import Path

from rich.progress import track

from doc_extractor.card_parser import RawCard, parse_card_blocks
from doc_extractor.evidence import evidence_match_score
from doc_extractor.llm_client import LLMClientError, OpenRouterClient
from doc_extractor.pdf_loader import DocumentText, PageText
from doc_extractor.schemas import DocumentCardExtraction, Evidence, ExtractedCard


class ExtractionError(RuntimeError):
    pass


def extract_research_paper_pages(
    document: DocumentText,
    llm: OpenRouterClient | None = None,
    max_page_chars: int = 8000,
    extraction_goal: str = "",
    max_items_per_page: int = 4,
) -> DocumentCardExtraction:
    llm = llm or OpenRouterClient()

    all_items: list[ExtractedCard] = []

    for page in track(document.pages, description="Extracting pages..."):
        if not page.text.strip():
            continue

        try:
            raw_cards = extract_single_page_raw_cards(
                page=page,
                llm=llm,
                max_page_chars=max_page_chars,
                extraction_goal=extraction_goal,
                max_items=max_items_per_page,
            )

            page_cards = build_cards_from_raw_cards(
                raw_cards=raw_cards,
                page=page,
                source_stem=document.source_path.stem,
            )

            all_items.extend(page_cards)

        except (ExtractionError, LLMClientError) as exc:
            print(f"[warning] Page {page.page_number} failed: {exc}")

    allowed_categories = infer_allowed_categories(extraction_goal)

    if allowed_categories is not None:
        all_items = [item for item in all_items if item.category in allowed_categories]

    sorted_items = sort_cards(all_items)

    return DocumentCardExtraction(
        source_path=str(document.source_path),
        num_pages=document.num_pages,
        extraction_goal=extraction_goal,
        items=sorted_items,
    )


def extract_single_page_raw_cards(
    page: PageText,
    llm: OpenRouterClient,
    max_page_chars: int = 8000,
    extraction_goal: str = "",
    max_items: int = 4,
) -> list[RawCard]:
    text = page.text.strip()

    if len(text) > max_page_chars:
        text = text[:max_page_chars] + "\n\n[TRUNCATED PAGE TEXT]"

    system_prompt = _card_text_system_prompt()
    user_prompt = _card_text_user_prompt(
        page_number=page.page_number,
        page_text=text,
        extraction_goal=extraction_goal,
        max_items=max_items,
    )

    raw_output = llm.generate_text(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.0,
        max_tokens=1600,
    )

    cards = parse_card_blocks(raw_output)

    if not cards and "BEGIN_ITEM" in raw_output:
        raise ExtractionError(
            f"Model appeared to return item blocks, but parser found no valid cards.\n"
            f"Raw output:\n{raw_output}"
        )

    return cards


def build_cards_from_raw_cards(
    raw_cards: list[RawCard],
    page: PageText,
    source_stem: str,
) -> list[ExtractedCard]:
    cards: list[ExtractedCard] = []

    for local_index, raw in enumerate(raw_cards, start=1):
        match_score = evidence_match_score(
            quote=raw.evidence_quote,
            page_text=page.text,
        )

        evidence_verified = match_score >= 0.78

        adjusted_confidence = raw.confidence

        if not evidence_verified:
            adjusted_confidence = min(adjusted_confidence, 0.35)
        else:
            # Blend model confidence with actual evidence match.
            adjusted_confidence = 0.5 * raw.confidence + 0.5 * match_score

        card = ExtractedCard(
            item_id=f"{source_stem}_p{page.page_number:03d}_{local_index:02d}",
            title=raw.title.strip(),
            text=raw.text.strip(),
            category=raw.category,  # type: ignore[arg-type]
            importance=clip_score(raw.importance),
            confidence=clip_score(adjusted_confidence),
            evidence=Evidence(
                page=page.page_number,
                quote=raw.evidence_quote.strip(),
            ),
            evidence_verified=evidence_verified,
            evidence_match_score=clip_score(match_score),
        )

        cards.append(card)

    return cards


def clip_score(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def sort_cards(items: list[ExtractedCard]) -> list[ExtractedCard]:
    return sorted(
        items,
        key=lambda x: (x.importance * 0.7 + x.confidence * 0.3),
        reverse=True,
    )


def infer_allowed_categories(extraction_goal: str) -> set[str] | None:
    goal = extraction_goal.lower()

    if "only return equation" in goal or "only equation" in goal:
        return {"equation"}

    if "only return metric" in goal or "only metric" in goal:
        return {"metric"}

    if "only return dataset" in goal or "only dataset" in goal:
        return {"dataset"}

    return None

def save_document_extraction(
    extraction: DocumentCardExtraction,
    output_path: str | Path,
) -> None:
    out_path = Path(output_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    out_path.write_text(
        extraction.model_dump_json(indent=2),
        encoding="utf-8",
    )


def _card_text_system_prompt() -> str:
    return """
You are an information extraction engine.

CRITICAL OUTPUT RULES:
- Do not explain your reasoning.
- Do not write analysis.
- Do not write introductions.
- Do not write JSON.
- Do not write markdown.
- Output only one of these two things:
  1. NO_RELEVANT_ITEMS
  2. One or more complete BEGIN_ITEM ... END_ITEM blocks

Required item block format:

BEGIN_ITEM
TITLE: short title
CATEGORY: one allowed category
IMPORTANCE: number from 0.0 to 1.0
CONFIDENCE: number from 0.0 to 1.0
TEXT: 1-2 sentence extracted information
EVIDENCE: short exact quote copied from the page
END_ITEM

Allowed categories:
title, research_problem, contribution, method, equation, definition,
assumption, metric, dataset, result, limitation, implementation_detail,
open_question, other

Rules:
- Each item must be short and useful as a UI card.
- Use only information explicitly present on this page.
- Do not invent equations, metrics, assumptions, or results.
- Evidence must be copied from the page.
- If the user asks for an equation and this page has no equation, output NO_RELEVANT_ITEMS.
- Never output partial BEGIN_ITEM blocks.
""".strip()


def _card_text_user_prompt(
    page_number: int,
    page_text: str,
    extraction_goal: str,
    max_items: int,
) -> str:
    goal = extraction_goal.strip() or "Extract the most important technical information from this page."

    return f"""
TASK:
{goal}

PAGE:
{page_number}

MAX ITEMS:
{max_items}

OUTPUT:
Return only NO_RELEVANT_ITEMS or complete BEGIN_ITEM ... END_ITEM blocks.
Do not explain your reasoning.

PAGE TEXT:
{page_text}
""".strip()