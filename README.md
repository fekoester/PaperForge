# PaperForge

**Turn a research-paper PDF into short, evidence-checked "cards" (methods, equations, results, limitations, …) with an LLM, where every card carries a quote that is verified against the page it came from.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![Status](https://img.shields.io/badge/status-early%20prototype-orange.svg)](#status)
[![LLM](https://img.shields.io/badge/LLM-OpenRouter%20(OpenAI--compatible)-6f42c1.svg)](https://openrouter.ai)

```mermaid
flowchart LR
    A[PDF] -->|PyMuPDF| B[page texts<br/>with page numbers]
    B --> C{for each page}
    C -->|prompt + optional goal| D[LLM via OpenRouter]
    D -->|BEGIN_ITEM ... END_ITEM blocks| E[card parser]
    E --> F[evidence check<br/>fuzzy quote match on that page]
    F --> G[Pydantic cards<br/>importance, confidence, verified flag]
    G --> H[filter by goal, rank]
    H --> I[(research_cards.json)]
```

## What and why

Important information in technical PDFs (assumptions, methods, equations, metrics, results, limitations,
open questions) is buried in dense pages. PaperForge asks an LLM to pull it out **page by page** as small,
typed cards that are easy to scan in a UI. LLMs invent things, so each card must quote its evidence, and the
quote is checked against the text of that page. Cards whose quote cannot be found are kept but flagged, and
their confidence is capped.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env            # then set OPENROUTER_API_KEY (and optionally OPENROUTER_MODEL)

doc-extract inspect-pdf paper.pdf --out paper.txt            # text extraction only, no LLM
doc-extract extract-research-pages paper.pdf \
    --goal "only return equations" --max-items-per-page 3 \
    --out outputs/research_cards.json                         # LLM card extraction
```

## Status

This is an early prototype. What exists today, and what is planned:

| feature | status |
|---|---|
| PDF text extraction with page numbers (PyMuPDF), `doc-extract inspect-pdf` | ✅ implemented |
| page-by-page LLM card extraction through any OpenRouter model, `doc-extract extract-research-pages` | ✅ implemented |
| robust parsing of the LLM's `BEGIN_ITEM … END_ITEM` text blocks (no JSON mode needed) | ✅ implemented |
| evidence verification: exact or fuzzy (`rapidfuzz`) match of the quote on its page, with a math-aware normalisation for equations | ✅ implemented |
| Pydantic schemas, confidence adjustment, ranking, goal-based category filter ("only equations / metrics / datasets") | ✅ implemented |
| unit tests | ⚠️ only the PDF loader |
| paragraph-aware chunking | planned |
| semantic retrieval with embeddings and FAISS (the "RAG" part) | planned |
| extraction mode for requirement documents | planned |
| FastAPI service, Docker image, evaluation pipeline | planned |

## How it works

1. **Load** (`pdf_loader.py`): PyMuPDF reads each page's text and keeps the page number.
2. **Extract** (`extractor.py`, `llm_client.py`): for each non-empty page, the LLM gets a strict system prompt
   and returns up to `--max-items-per-page` blocks:

   ```text
   BEGIN_ITEM
   TITLE: short title
   CATEGORY: one allowed category
   IMPORTANCE: number from 0.0 to 1.0
   CONFIDENCE: number from 0.0 to 1.0
   TEXT: 1-2 sentence extracted information
   EVIDENCE: short exact quote copied from the page
   END_ITEM
   ```

   The extraction uses this plain-text block format rather than a JSON mode. `card_parser.py` parses the
   blocks and normalises categories and scores.
3. **Verify** (`evidence.py`): the quote is normalised and searched on its page. An exact match scores 1;
   otherwise the score is the best `rapidfuzz.partial_ratio` of a prose normalisation and a math-aware one
   (which keeps symbols like `= + - ^ ( )`). A card is *verified* if the score is ≥ 0.78. Verified cards get
   confidence = ½ · model confidence + ½ · match score. Unverified cards keep at most 0.35.
4. **Rank and save**: cards are sorted by 0.7 · importance + 0.3 · confidence and written as JSON.

Card categories: `title`, `research_problem`, `contribution`, `method`, `equation`, `definition`,
`assumption`, `metric`, `dataset`, `result`, `limitation`, `implementation_detail`, `open_question`, `other`.

Each card in the output has the fields `item_id` (`<pdf-stem>_p<page>_<n>`), `title`, `text`, `category`,
`importance`, `confidence`, `evidence` (`page`, `quote`), `evidence_verified` and `evidence_match_score`.

## Configuration

| variable | meaning |
|---|---|
| `OPENROUTER_API_KEY` | required; read from the environment or `.env` |
| `OPENROUTER_MODEL` | any OpenRouter model id. Free models come and go, so this is configurable. |

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check src tests
```

## Related projects

- [QuantCryptoKaggle](https://github.com/fekoester/QuantCryptoKaggle): walk-forward crypto return forecasting.
- [PowerForecastMLOps](https://github.com/fekoester/PowerForecastMLOps): live electricity-demand forecasting with an end-to-end MLOps pipeline.
- [gfx1010-tuned-rocblas](https://github.com/fekoester/gfx1010-tuned-rocblas): tuned rocBLAS kernels for RDNA1 GPUs.

## Licence

MIT, see [`LICENSE`](LICENSE).
