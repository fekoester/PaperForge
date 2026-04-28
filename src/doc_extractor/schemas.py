from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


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


class Evidence(BaseModel):
    page: int
    quote: str


class ExtractedCard(BaseModel):
    item_id: str
    title: str
    text: str
    category: Category
    importance: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    evidence: Evidence
    evidence_verified: bool = False
    evidence_match_score: float = Field(0.0, ge=0.0, le=1.0)


class DocumentCardExtraction(BaseModel):
    document_type: str = "technical_document"
    source_path: str
    num_pages: int
    extraction_goal: str
    items: list[ExtractedCard] = Field(default_factory=list)