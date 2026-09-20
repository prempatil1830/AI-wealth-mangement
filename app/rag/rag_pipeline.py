"""
rag_pipeline.py
────────────────
The full Retrieval-Augmented Generation (RAG) pipeline.

RAG in one sentence:
  Instead of relying solely on the LLM's training data, we retrieve
  relevant passages from the user's own documents and inject them
  into the LLM's context before generating an answer.

Why RAG for wealth management?
  - Financial reports, 10-K/10-Q filings, portfolio notes change constantly
  - The LLM cannot know about the user's specific documents
  - RAG grounds answers in the user's actual data rather than hallucinations
  - Sources are cited so users can verify every claim

Pipeline architecture:

  ┌─────────────────── INGEST PATH ──────────────────────────┐
  │                                                           │
  │  raw file → extract text → chunk → embed → FAISS store   │
  │                                                           │
  └───────────────────────────────────────────────────────────┘

  ┌─────────────────── QUERY PATH ───────────────────────────┐
  │                                                           │
  │  question → embed → FAISS search → top-k chunks          │
  │                                          │                │
  │                          inject into LLM prompt          │
  │                                          │                │
  │                            LLM generates answer          │
  │                          with source citations           │
  └───────────────────────────────────────────────────────────┘

This file is the top-level orchestrator — it coordinates:
  embeddings.py    → text to vector conversion
  vector_store.py  → FAISS storage and search
  retriever.py     → query-time retrieval and formatting
  document_loader_tool.py → text extraction from PDFs/TXTs/CSVs
"""

import logging
from pathlib import Path
from langchain_core.messages import SystemMessage, HumanMessage
from app.rag.embeddings import embedding_service
from app.rag.vector_store import vector_store
from app.rag.retriever import retriever
from app.agents.base_agent import build_llm
from app.config.constants import DEFAULT_LOOKBACK_DAYS

logger = logging.getLogger(__name__)

# Chunking parameters
CHUNK_SIZE    = 1000   # Characters per chunk
CHUNK_OVERLAP = 200    # Overlap between consecutive chunks

# RAG generation settings
RAG_TEMPERATURE = 0.1  # Low temperature: factual, grounded answers
MAX_RAG_TOKENS  = 1500


# ─── Text chunking ────────────────────────────────────────────────────────────

def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
    source: str = "unknown",
) -> list[dict]:
    """
    Split a document's text into overlapping chunks with metadata.

    Why overlap?
      If a key sentence sits at a chunk boundary, it might be split
      across two chunks and missed by the retriever. Overlap ensures
      every sentence appears complete in at least one chunk.

    Steps:
      1. Split by sentences (rough approximation via '. ' splits)
         → actually use character sliding window for simplicity/speed
      2. Slide a window of chunk_size chars, stepping by (chunk_size - overlap)
      3. Attach metadata: source filename, chunk index, char position

    Args:
        text:       Full document text
        chunk_size: Characters per chunk (default: 1000 ≈ 250 tokens)
        overlap:    Characters shared between adjacent chunks (default: 200)
        source:     Source filename for attribution

    Returns:
        List of chunk dicts:
          text:        The chunk's raw text
          source:      Source filename
          chunk_index: Sequential position (0-indexed)
          start_char:  Starting character position in original document
          end_char:    Ending character position
    """
    chunks = []
    text_len = len(text)
    start = 0
    idx = 0

    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk_text = text[start:end].strip()

        if chunk_text:
            chunks.append({
                "text":        chunk_text,
                "source":      source,
                "chunk_index": idx,
                "start_char":  start,
                "end_char":    end,
            })
            idx += 1

        # Step forward by (chunk_size - overlap) to create the overlap
        start += chunk_size - overlap

    logger.debug(f"Chunked '{source}': {len(chunks)} chunks from {text_len} chars")
    return chunks


# ─── Text extraction ──────────────────────────────────────────────────────────

def extract_text(filepath: Path) -> str:
    """
    Extract raw text from a supported file type.

    Supported formats:
      .pdf → PyMuPDF (fitz) with pdfplumber fallback
      .txt → direct read
      .csv → csv.DictReader → text representation
      .md  → direct read (Markdown treated as plain text)

    Returns empty string on failure rather than raising — the pipeline
    can skip unreadable documents gracefully.
    """
    suffix = filepath.suffix.lower()

    try:
        if suffix == ".pdf":
            return _extract_pdf(filepath)
        elif suffix in (".txt", ".md"):
            return filepath.read_text(encoding="utf-8", errors="replace")
        elif suffix == ".csv":
            return _extract_csv(filepath)
        elif suffix in (".xlsx", ".xls"):
            return _extract_excel(filepath)
        elif suffix == ".docx":
            return _extract_docx(filepath)
        else:
            logger.warning(f"Unsupported file type: {suffix}")
            return ""
    except Exception as e:
        logger.error(f"Text extraction failed for {filepath}: {e}")
        return ""


def _extract_pdf(filepath: Path) -> str:
    """Extract text from PDF using PyMuPDF, with pdfplumber fallback."""
    try:
        import fitz
        doc = fitz.open(str(filepath))
        pages = [page.get_text() for page in doc]
        doc.close()
        return "\n\n".join(pages)
    except ImportError:
        pass

    try:
        import pdfplumber
        with pdfplumber.open(str(filepath)) as pdf:
            return "\n\n".join(p.extract_text() or "" for p in pdf.pages)
    except ImportError:
        logger.error("PDF extraction requires PyMuPDF or pdfplumber: pip install pymupdf")
        return ""


def _extract_csv(filepath: Path) -> str:
    """Convert CSV to a readable text representation (max 200 rows)."""
    import csv
    rows = []
    try:
        with open(filepath, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                if i >= 200:
                    rows.append("[Truncated at 200 rows]")
                    break
                rows.append(str(dict(row)))
        return "\n".join(rows)
    except Exception as e:
        logger.error(f"CSV extraction failed: {e}")
        return ""


def _extract_excel(filepath: Path) -> str:
    """Convert Excel all sheets to a readable text representation."""
    import pandas as pd
    try:
        # Load all sheets
        sheets = pd.read_excel(filepath, sheet_name=None, engine="openpyxl")
        text_content = []
        for sheet_name, df in sheets.items():
            text_content.append(f"--- Sheet: {sheet_name} ---")
            # Drop empty rows/cols
            df.dropna(how="all", inplace=True)
            df.dropna(axis=1, how="all", inplace=True)
            text_content.append(df.to_string(index=False))
        return "\n\n".join(text_content)
    except Exception as e:
        logger.error(f"Excel extraction failed: {e}")
        return ""


def _extract_docx(filepath: Path) -> str:
    """Extract text from a Word document using python-docx."""
    try:
        import docx
        doc = docx.Document(filepath)
        full_text = []
        for para in doc.paragraphs:
            full_text.append(para.text)
        return "\n".join(full_text)
    except Exception as e:
        logger.error(f"Word extraction failed: {e}")
        return ""


# ─── Ingest path ──────────────────────────────────────────────────────────────

async def ingest_file(filepath: str | Path) -> dict:
    """
    Full ingest pipeline for a single document file.
    """
    filepath = Path(filepath)
    source = filepath.name

    logger.info(f"Ingesting document: {source}")

    try:
        # Step 1: Extract text
        text = extract_text(filepath)
        if not text.strip():
            return {"source": source, "status": "failed", "reason": "No text extracted from file."}

        # Step 2: Chunk
        chunks = chunk_text(text, source=source)
        if not chunks:
            return {"source": source, "status": "failed", "reason": "Document split into zero chunks."}

        # Step 3: Embed all chunks
        chunk_texts = [c["text"] for c in chunks]
        try:
            embeddings = await embedding_service.embed_batch(chunk_texts)
        except Exception as embed_err:
            logger.error(f"Embedding failed: {embed_err}")
            return {"source": source, "status": "failed", "reason": f"AI Embedding failed: {str(embed_err)}"}

        if len(embeddings) != len(chunks):
            return {"source": source, "status": "failed", "reason": "Embedding count mismatch."}

        # Step 4: Add to FAISS
        n_added = await vector_store.add(embeddings, chunks)

        # Step 5: Save to disk
        vector_store.save()

        report = {
            "source":         source,
            "status":         "success",
            "chunks_created": len(chunks),
            "vectors_added":  n_added,
            "total_chars":    len(text),
            "index_total":    vector_store.total_vectors,
        }
        logger.info(f"Ingest complete: {report}")
        return report
    except Exception as e:
        logger.error(f"Unexpected ingest error: {e}", exc_info=True)
        return {"source": source, "status": "failed", "reason": f"System error: {str(e)}"}


async def ingest_chunks(chunks: list[str], source: str = "manual") -> dict:
    """
    Ingest pre-split text chunks directly (used by document_loader_tool).

    This bypasses file extraction — useful when text has already been
    extracted and chunked by another component (e.g. the document_loader_tool).

    Args:
        chunks: List of raw text strings
        source: Source identifier for attribution

    Returns:
        Same ingestion report as ingest_file().
    """
    if not chunks:
        return {"source": source, "status": "failed", "reason": "No chunks provided."}

    # Build metadata for each chunk
    chunk_meta = [
        {"text": c, "source": source, "chunk_index": i}
        for i, c in enumerate(chunks) if c.strip()
    ]

    embeddings = await embedding_service.embed_batch([m["text"] for m in chunk_meta])
    n_added = await vector_store.add(embeddings, chunk_meta)
    vector_store.save()

    return {
        "source": source,
        "status": "success",
        "chunks_created": len(chunk_meta),
        "vectors_added": n_added,
        "index_total": vector_store.total_vectors,
    }


# ─── Query path ───────────────────────────────────────────────────────────────

# System prompt for RAG-grounded answers
RAG_SYSTEM_PROMPT = """You are a financial document analyst AI assistant.

Answer the user's question using ONLY the information provided in the document context below.
If the context does not contain enough information to answer the question fully, say so clearly.

Rules:
- Ground every claim in the provided context
- Cite the source document when referencing specific data (e.g. "According to annual_report_2024.pdf...")
- Use exact numbers and figures from the context — do not estimate or hallucinate
- If multiple sources contradict each other, note the discrepancy
- Keep answers clear, concise, and professionally formatted
- Do not use information from your training data unless it is general financial knowledge
  needed to interpret the documents (e.g. explaining what "EBITDA" means)

Document context:
{context}
"""


async def query(
    question: str,
    k: int = 5,
    score_threshold: float = 0.30,
) -> dict:
    """
    Full RAG query pipeline: retrieve relevant chunks, generate grounded answer.

    Steps:
    1. Retrieve top-k relevant document chunks via retriever
    2. Format chunks into a context string
    3. Build a prompt: system (context) + user (question)
    4. Call LLM to generate a grounded answer
    5. Return answer + cited sources + retrieved chunks

    Args:
        question:        User's natural language question
        k:               Number of chunks to retrieve
        score_threshold: Minimum similarity score for retrieval

    Returns:
        {
          answer:   LLM-generated answer grounded in documents
          sources:  List of source filenames cited
          chunks:   Raw retrieved chunks (for debugging / UI display)
          has_context: bool — False if no relevant chunks found
        }
    """
    if vector_store.is_empty:
        return {
            "answer": (
                "No documents have been ingested yet. "
                "Please upload a financial document first using the document loader."
            ),
            "sources": [],
            "chunks": [],
            "has_context": False,
        }

    # Step 1 & 2: Retrieve and format context
    context_str, sources = await retriever.retrieve_and_format(
        query=question,
        k=k,
        score_threshold=score_threshold,
    )

    if not context_str:
        return {
            "answer": (
                "I couldn't find relevant information in the loaded documents "
                f"to answer: '{question}'. "
                "Try rephrasing or uploading a more relevant document."
            ),
            "sources": [],
            "chunks": [],
            "has_context": False,
        }

    # Step 3: Build prompt
    llm = build_llm(temperature=RAG_TEMPERATURE)
    system_prompt = RAG_SYSTEM_PROMPT.format(context=context_str)

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=question),
    ]

    # Step 4: Generate answer
    logger.info(f"RAG query: '{question[:60]}...' | sources: {sources}")
    response = await llm.ainvoke(messages)
    answer = response.content

    # Step 5: Return full result
    raw_chunks = await retriever.retrieve(question, k=k, score_threshold=score_threshold)

    return {
        "answer":      answer,
        "sources":     sources,
        "chunks":      raw_chunks,
        "has_context": True,
    }


async def list_indexed_documents() -> list[str]:
    """Return all source documents currently indexed in the vector store."""
    return await retriever.get_sources()


async def delete_document(source: str) -> dict:
    """
    Remove a document from the vector store by source name.
    Rebuilds the FAISS index excluding the deleted document.
    """
    removed = vector_store.delete_by_source(source)
    vector_store.save()
    return {
        "source":        source,
        "chunks_removed": removed,
        "index_total":   vector_store.total_vectors,
    }