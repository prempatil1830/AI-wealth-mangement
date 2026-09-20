"""
rag_routes.py
──────────────
FastAPI routes for the RAG (document intelligence) pipeline.

Endpoints:
  POST /ingest/file      → upload and ingest a document file
  POST /ingest/text      → ingest raw text directly
  POST /query            → ask a question grounded in documents
  GET  /documents        → list all indexed source documents
  DELETE /documents/{source} → remove a document from the index
  GET  /status           → vector store health and stats
"""

import logging
import shutil
from pathlib import Path
from fastapi import APIRouter, HTTPException, UploadFile, File, Depends
from pydantic import BaseModel, Field
from app.rag.rag_pipeline import (
    ingest_file,
    ingest_chunks,
    query,
    list_indexed_documents,
    delete_document,
)
from app.rag.vector_store import vector_store
from app.rag.rag_pipeline import chunk_text

logger = logging.getLogger(__name__)
router = APIRouter()

UPLOAD_DIR = Path("data/raw")


# ─── Request / Response schemas ───────────────────────────────────────────────

class IngestTextRequest(BaseModel):
    text: str = Field(..., min_length=1)
    source: str = Field(..., min_length=1, description="Name/label for this document")


class RAGQueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=20)
    score_threshold: float = Field(default=0.30, ge=0.0, le=1.0)


class RAGQueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[str]
    has_context: bool
    chunks_used: int


class IngestResponse(BaseModel):
    source: str
    status: str
    chunks_created: int
    vectors_added: int
    total_chars: int
    index_total: int


# ─── Routes ───────────────────────────────────────────────────────────────────

@router.post("/ingest/file", response_model=IngestResponse, status_code=201)
async def ingest_document_file(file: UploadFile = File(...)):
    """
    Upload a document file (PDF, TXT, CSV) and ingest it into the FAISS vector store.

    The file is saved to data/raw/, extracted, chunked, embedded, and indexed.
    After ingestion, it is immediately available for RAG queries.

    Supported formats: .pdf, .txt, .csv, .md
    """
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    # Accept any file type — no extension restriction
    suffix = Path(file.filename).suffix.lower()

    # Save uploaded file to disk
    dest_path = UPLOAD_DIR / file.filename
    with dest_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    logger.info(f"File uploaded: {file.filename} ({dest_path.stat().st_size} bytes)")

    # Run full ingest pipeline
    result = await ingest_file(dest_path)

    if result["status"] == "failed":
        raise HTTPException(status_code=422, detail=result.get("reason", "Ingest failed."))

    return IngestResponse(**result)


@router.post("/ingest/text", response_model=IngestResponse, status_code=201)
async def ingest_raw_text(req: IngestTextRequest):
    """
    Ingest raw text directly into the vector store without a file upload.
    Useful for ingesting text extracted by other means (e.g. web scraping).
    """
    chunks = chunk_text(req.text, source=req.source)
    chunk_texts = [c["text"] for c in chunks]

    result = await ingest_chunks(chunk_texts, source=req.source)

    if result["status"] == "failed":
        raise HTTPException(status_code=422, detail=result.get("reason", "Ingest failed."))

    return IngestResponse(**result)


@router.post("/query", response_model=RAGQueryResponse)
async def rag_query(req: RAGQueryRequest):
    """
    Ask a question grounded in the ingested documents.

    The pipeline:
    1. Embeds the question
    2. Retrieves the most relevant document chunks from FAISS
    3. Injects chunks into the LLM prompt as context
    4. Returns an answer with cited sources

    Returns a clear message if no relevant documents are found.
    """
    result = await query(
        question=req.question,
        k=req.k,
        score_threshold=req.score_threshold,
    )

    return RAGQueryResponse(
        question=req.question,
        answer=result["answer"],
        sources=result["sources"],
        has_context=result["has_context"],
        chunks_used=len(result.get("chunks", [])),
    )


@router.get("/documents")
async def list_documents():
    """List all source documents currently indexed in the vector store."""
    sources = await list_indexed_documents()
    return {
        "documents": sources,
        "count": len(sources),
        "total_vectors": vector_store.total_vectors,
    }


@router.delete("/documents/{source}")
async def remove_document(source: str):
    """
    Remove a document from the vector store by its source name.
    Marks its chunks as deleted and rebuilds the metadata list.
    """
    result = await delete_document(source)
    return {
        "message": f"Document '{source}' removed from index.",
        **result,
    }


@router.get("/status")
async def rag_status():
    """Return vector store health statistics."""
    from app.rag.embeddings import embedding_service
    from app.config.settings import settings

    sources = await list_indexed_documents()
    return {
        "status": "ready",
        "total_vectors": vector_store.total_vectors,
        "indexed_documents": len(sources),
        "documents": sources,
        "embedding_model": settings.EMBEDDING_MODEL,
        "vector_dimension": embedding_service.dimension,
        "index_type": "IndexFlatL2",
    }