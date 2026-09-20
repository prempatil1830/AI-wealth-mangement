"""
embeddings.py
─────────────
Handles text → vector embedding conversion for the FAISS vector store.

What are embeddings?
  An embedding is a dense numerical vector (e.g. 384 floats for
  all-MiniLM-L6-v2) that captures the semantic meaning of text.
  Texts with similar meaning produce vectors that are geometrically
  close in high-dimensional space.

  This is what makes RAG work:
    - At ingest time:  document chunks → embeddings → stored in FAISS
    - At query time:   user question  → embedding  → FAISS similarity search
    - Result:          top-k most semantically similar chunks retrieved

Why HuggingFace / sentence-transformers?
  - 100% free — no API key or billing required
  - Runs locally — no network calls, works offline
  - Fast inference — all-MiniLM-L6-v2 is ~80MB, extremely lightweight
  - High quality — trained specifically for semantic similarity tasks
  - No rate limits — embed as many documents as you want

Model options (all from sentence-transformers):
  ┌──────────────────────────┬──────┬────────┬────────────────────────┐
  │ Model                    │ Dims │  Size  │ Best for               │
  ├──────────────────────────┼──────┼────────┼────────────────────────┤
  │ all-MiniLM-L6-v2         │  384 │  80 MB │ Fast, good quality     │
  │ all-mpnet-base-v2        │  768 │ 420 MB │ Best quality (general) │
  │ BAAI/bge-small-en-v1.5   │  384 │ 130 MB │ State-of-the-art small │
  │ BAAI/bge-base-en-v1.5    │  768 │ 440 MB │ State-of-the-art base  │
  └──────────────────────────┴──────┴────────┴────────────────────────┘

Default: all-MiniLM-L6-v2 (384d) — best speed/quality tradeoff.
Change via EMBEDDING_MODEL in .env or settings.py.
"""

import logging
import asyncio
import numpy as np
from langchain_community.embeddings import HuggingFaceEmbeddings

from app.config.settings import settings

logger = logging.getLogger(__name__)

# Embedding model config
EMBEDDING_MODEL = settings.EMBEDDING_MODEL   # e.g., "all-MiniLM-L6-v2"
BATCH_SIZE      = 256


class EmbeddingService:
    """
    Embedding service using HuggingFace / sentence-transformers.
    """

    def __init__(self):
        self.model_name = EMBEDDING_MODEL
        self._model = None
        self.dimension = 384  # Standard dim for all-MiniLM-L6-v2
        logger.info(f"EmbeddingService initialized (lazy): model={self.model_name}")

    @property
    def model(self):
        if self._model is None:
            logger.info(f"Loading HuggingFace embedding model: {self.model_name}")
            self._model = HuggingFaceEmbeddings(
                model_name=self.model_name,
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True}
            )
        return self._model

    async def embed_text(self, text: str) -> list[float]:
        if not text or not text.strip():
            return [0.0] * self.dimension
        try:
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(None, self.model.embed_query, text.strip())
        except Exception as e:
            logger.error(f"embed_text failed: {e}")
            raise

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        cleaned = [t.strip() if t and t.strip() else " " for t in texts]
        
        try:
            loop = asyncio.get_event_loop()
            all_embeddings = await loop.run_in_executor(None, self.model.embed_documents, cleaned)
            return all_embeddings
        except Exception as e:
            logger.error(f"embed_batch failed: {e}")
            raise

    async def embed_query(self, query: str) -> list[float]:
        return await self.embed_text(query)

embedding_service = EmbeddingService()
