from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel

from doc_extractor.extractor import extract_research_paper_pages, save_document_extraction
from doc_extractor.pdf_loader import load_pdf_text, save_extracted_text

app = typer.Typer(help="Technical document extraction CLI.")
console = Console()


@app.command()
def inspect_pdf(
    pdf_path: Path = typer.Argument(..., help="Path to a PDF file."),
    out: Optional[Path] = typer.Option(
        None,
        "--out",
        "-o",
        help="Optional path to save extracted text.",
    ),
    preview_chars: int = typer.Option(
        1200,
        "--preview-chars",
        help="Number of characters to show from the beginning of the document.",
    ),
) -> None:
    document = load_pdf_text(pdf_path)

    console.print(
        Panel.fit(
            f"[bold]Source:[/bold] {document.source_path}\n"
            f"[bold]Pages:[/bold] {document.num_pages}\n"
            f"[bold]Characters:[/bold] {len(document.full_text)}",
            title="PDF Loaded",
        )
    )

    preview = document.full_text[:preview_chars]
    console.print(Panel(preview, title="Text Preview"))

    if out is not None:
        save_extracted_text(document, out)
        console.print(f"[green]Saved extracted text to:[/green] {out}")


@app.command()
def extract_research_pages(
    pdf_path: Path = typer.Argument(..., help="Path to a research paper PDF."),
    out: Path = typer.Option(
        Path("outputs/research_cards.json"),
        "--out",
        "-o",
        help="Path to save extracted JSON.",
    ),
    max_page_chars: int = typer.Option(
        8000,
        "--max-page-chars",
        help="Maximum number of characters to send per page.",
    ),
    goal: str = typer.Option(
        "",
        "--goal",
        "-g",
        help="Specific extraction goal.",
    ),
    max_items_per_page: int = typer.Option(
        3,
        "--max-items-per-page",
        help="Maximum number of extracted cards per page.",
    ),
) -> None:
    """
    Extract structured research-paper information page by page.
    """
    document = load_pdf_text(pdf_path)

    console.print(
        Panel.fit(
            f"[bold]Source:[/bold] {document.source_path}\n"
            f"[bold]Pages:[/bold] {document.num_pages}\n"
            f"[bold]Characters:[/bold] {len(document.full_text)}\n"
            f"[bold]Max chars per page:[/bold] {max_page_chars}\n"
            f"[bold]Goal:[/bold] {goal if goal else 'default technical extraction'}\n"
            f"[bold]Max items per page:[/bold] {max_items_per_page}",
            title="Running Page-by-Page Research Extraction",
        )
    )

    result = extract_research_paper_pages(
        document=document,
        max_page_chars=max_page_chars,
        extraction_goal=goal,
        max_items_per_page=max_items_per_page,
    )

    save_document_extraction(result, out)

    console.print(f"[green]Saved extraction to:[/green] {out}")

    preview = {
        "document_type": result.document_type,
        "source_path": result.source_path,
        "num_pages": result.num_pages,
        "num_items": len(result.items),
        "top_items": [item.model_dump() for item in result.items[:5]],
    }

    console.print(
        Panel(
            json.dumps(preview, indent=2, ensure_ascii=False),
            title="Top Extracted Cards",
        )
    )