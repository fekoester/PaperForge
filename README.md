# Technical Document Extractor

An RAG pipeline for extracting structured information from technical PDFs like science paper.

The project is motivated by research and engineering workflows where important information is buried in dense PDF documents: assumptions, methods, requirements, constraints, metrics, risks, limitations, and open questions.

## Planned Features

- PDF parsing with page-level metadata
- Paragraph-aware chunking
- Semantic retrieval with embeddings and FAISS
- Extraction modes for research papers and requirement documents
- Pydantic schema validation
- Evidence quote verification
- CLI and FastAPI interfaces
- Evaluation pipeline
- Docker support

## Current Status

Implemented:

- PDF text extraction with page metadata
- CLI command for inspecting extracted text

## Usage

```bash
doc-extract inspect-pdf examples/sample.pdf