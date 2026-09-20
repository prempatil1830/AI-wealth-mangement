"""
document_loader_tool.py
────────────────────────
LangChain-compatible tools for loading and querying financial documents
through the RAG (Retrieval-Augmented Generation) pipeline.

Supported document types:
  - PDF  → financial reports, prospectuses, 10-K/10-Q filings
  - TXT  → research notes, strategy documents
  - CSV  → historical data, portfolio exports

These tools are used by the RAG pipeline and the Financial Agent to
answer questions grounded in uploaded documents rather than just
the LLM's training data.

Note: The vector_store and retriever (FAISS) are built in the rag/ module.
This tool handles the document → text extraction → ingestion flow.
"""

import json
import logging
import os
from pathlib import Path
from langchain_core.tools import tool

logger = logging.getLogger(__name__)

# Directory where uploaded documents are stored
DOCS_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")


def _ensure_dirs():
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def _load_pdf(filepath: Path) -> str:
    """
    Extract text from a PDF using PyMuPDF (fitz).
    Iterates over each page and concatenates extracted text.

    PyMuPDF is chosen over pdfplumber for speed and reliability
    with financial documents that often have complex layouts.
    """
    try:
        import fitz   # PyMuPDF
        doc = fitz.open(str(filepath))
        pages = []
        for page in doc:
            pages.append(page.get_text())
        doc.close()
        return "\n".join(pages)
    except ImportError:
        # Fallback: try pdfplumber
        try:
            import pdfplumber
            with pdfplumber.open(str(filepath)) as pdf:
                return "\n".join(
                    page.extract_text() or "" for page in pdf.pages
                )
        except ImportError:
            return f"PDF extraction requires PyMuPDF or pdfplumber. Install with: pip install pymupdf"


def _load_txt(filepath: Path) -> str:
    """Read plain text file with UTF-8 encoding."""
    return filepath.read_text(encoding="utf-8", errors="replace")


def _load_csv(filepath: Path) -> str:
    """
    Load CSV and convert to a text representation.
    Limits to 200 rows to avoid overwhelming the context window.
    """
    import csv
    rows = []
    with open(filepath, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if i >= 200:
                rows.append("... (truncated at 200 rows)")
                break
            rows.append(str(dict(row)))
    return "\n".join(rows)


def _chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> list[str]:
    """
    Split text into overlapping chunks for FAISS vector storage.

    Why overlap?
    If a key fact sits near a chunk boundary, overlap ensures it appears
    in at least one complete chunk, preventing retrieval gaps.

    chunk_size:  characters per chunk (≈250 tokens for most text)
    overlap:     characters shared between consecutive chunks
    """
    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunks.append(text[start:end])
        start += chunk_size - overlap   # Step forward by (chunk_size - overlap)

    return [c for c in chunks if c.strip()]   # Drop empty chunks


# ─── LangChain tools ──────────────────────────────────────────────────────────

@tool
async def load_document(filename: str) -> str:
    """
    Load a financial document (PDF, TXT, or CSV) from the data/raw directory,
    extract its text content, chunk it, and ingest it into the FAISS vector store
    so it can be retrieved by the RAG pipeline.

    Use this tool when the user says:
    - 'Load my portfolio report'
    - 'Ingest this PDF into the knowledge base'
    - 'Add this document so you can answer questions about it'

    Supported formats: .pdf, .txt, .csv

    Args:
        filename: Name of the file in data/raw/, e.g. 'annual_report_2024.pdf'

    Returns:
        Confirmation with document stats (pages, chunks, characters).
    """
    try:
        _ensure_dirs()
        filepath = DOCS_DIR / filename

        if not filepath.exists():
            available = [f.name for f in DOCS_DIR.iterdir() if f.is_file()]
            return (
                f"File '{filename}' not found in data/raw/. "
                f"Available files: {available if available else 'none'}"
            )

        suffix = filepath.suffix.lower()
        if suffix == ".pdf":
            text = _load_pdf(filepath)
        elif suffix in (".txt", ".md"):
            text = _load_txt(filepath)
        elif suffix == ".csv":
            text = _load_csv(filepath)
        else:
            return f"Unsupported file type: {suffix}. Supported: .pdf, .txt, .csv"

        if not text.strip():
            return f"No text could be extracted from '{filename}'."

        chunks = _chunk_text(text)

        # Ingest chunks into FAISS vector store via RAG pipeline
        from app.rag.rag_pipeline import ingest_chunks
        ingest_result = await ingest_chunks(chunks, source=filename)

        # Save processed text for inspection
        processed_path = PROCESSED_DIR / f"{filepath.stem}.txt"
        processed_path.write_text(text, encoding="utf-8")

        result = {
            "status": "success",
            "filename": filename,
            "file_size_kb": round(filepath.stat().st_size / 1024, 1),
            "characters_extracted": len(text),
            "chunks_created": len(chunks),
            "vectors_added": ingest_result.get("vectors_added", 0),
            "index_total": ingest_result.get("index_total", 0),
            "processed_path": str(processed_path),
        }
        return json.dumps(result, indent=2)
    except Exception as e:
        logger.error(f"load_document error for {filename}: {e}")
        return f"Error loading document '{filename}': {str(e)}"


@tool
async def list_loaded_documents() -> str:
    """
    List all documents currently available in the data/raw directory
    and show which ones have been processed into the vector store.

    Use this tool when the user asks:
    - 'What documents do you have access to?'
    - 'What files have been uploaded?'
    - 'Show me the knowledge base contents'

    Returns:
        List of raw files and processed files with sizes.
    """
    try:
        _ensure_dirs()

        raw_files = [
            {
                "filename": f.name,
                "size_kb": round(f.stat().st_size / 1024, 1),
                "type": f.suffix.lower(),
            }
            for f in DOCS_DIR.iterdir() if f.is_file()
        ]

        processed_files = [f.name for f in PROCESSED_DIR.iterdir() if f.is_file()]

        output = {
            "raw_documents": raw_files,
            "processed_documents": processed_files,
            "total_raw": len(raw_files),
            "total_processed": len(processed_files),
        }
        return json.dumps(output, indent=2)
    except Exception as e:
        logger.error(f"list_loaded_documents error: {e}")
        return f"Error listing documents: {str(e)}"


@tool
async def query_documents(question: str, top_k: int = 3) -> str:
    """
    Search the FAISS vector store for document chunks most relevant to
    a question. Returns the top-k most semantically similar passages.

    Use this tool when the user asks questions that require document knowledge:
    - 'What does the annual report say about revenue?'
    - 'Find information about the company's debt in the uploaded PDF'
    - 'What are the key risk factors mentioned in the prospectus?'

    Args:
        question: Natural language question to search for
        top_k:    Number of relevant chunks to retrieve (default: 3)

    Returns:
        Top-k most relevant document passages with source attribution.
    """
    try:
        from app.rag.rag_pipeline import query as rag_query
        result = await rag_query(question=question, k=top_k)

        output = {
            "question":    question,
            "has_context": result["has_context"],
            "sources":     result["sources"],
            "answer":      result["answer"],
            "chunks":      [
                {
                    "source": c.get("source"),
                    "score":  c.get("score"),
                    "text":   c.get("text", "")[:300] + "..."
                    if len(c.get("text", "")) > 300 else c.get("text", ""),
                }
                for c in result.get("chunks", [])
            ],
        }
        return json.dumps(output, indent=2)
    except Exception as e:
        logger.error(f"query_documents error: {e}")
        return f"Error querying documents: {str(e)}"
