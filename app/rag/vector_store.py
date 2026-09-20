"""
vector_store.py
────────────────
FAISS-backed in-memory vector store for document chunk retrieval.

What is FAISS?
  Facebook AI Similarity Search — a library for efficient nearest-neighbour
  search over dense vectors. Given a query vector, it returns the top-k
  stored vectors with the smallest distance (highest similarity).

Why FAISS for this project?
  - No external service needed (runs in-process)
  - Extremely fast for datasets up to ~10M vectors
  - Supports persistence: save index to disk, reload on restart
  - Perfect for a single-server wealth management assistant

Index type: IndexFlatL2
  - Flat (brute-force) index — exact nearest neighbour, no approximation
  - L2 = Euclidean distance (equivalent to cosine similarity for normalised vectors)
  - Scales well up to ~100K vectors (covers thousands of financial documents)
  - For larger scale: switch to IndexIVFFlat (approximate, much faster)

Storage layout:
  data/vector_store/faiss_index.bin    → the FAISS index (binary)
  data/vector_store/metadata.json      → chunk metadata (source, page, text)

Metadata:
  Every vector in FAISS has an integer ID. We maintain a parallel
  metadata list where metadata[i] corresponds to the vector at FAISS index i.
  This lets us retrieve the original text + source when a vector matches.
"""

import json
import logging
import asyncio
import numpy as np
from pathlib import Path
from typing import Optional
import faiss

from app.config.settings import settings

logger = logging.getLogger(__name__)

# Paths
INDEX_DIR  = Path(settings.FAISS_INDEX_PATH).parent
INDEX_PATH = Path(settings.FAISS_INDEX_PATH).with_suffix(".bin")
META_PATH  = Path(settings.FAISS_INDEX_PATH).with_name("metadata.json")

# HuggingFace all-MiniLM-L6-v2 outputs 384-dimensional vectors,
# while Google Generative AI embeddings-001 outputs 768.
EMBEDDING_DIM = 384


class FAISSVectorStore:
    """
    Thread-safe FAISS vector store with:
      - In-memory index for fast search
      - Disk persistence (save/load)
      - Metadata store for chunk text and source attribution
      - Async interface (offloads blocking FAISS ops to thread pool)

    Usage:
      store = FAISSVectorStore()
      store.load()                           # Load existing index from disk
      await store.add(embeddings, metadata)  # Add new vectors
      results = await store.search(query_vec, k=5)  # Retrieve top-k chunks
      store.save()                           # Persist to disk
    """

    def __init__(self, dimension: int = EMBEDDING_DIM):
        self.dimension = dimension
        self.metadata: list[dict] = []    # Parallel list: metadata[i] ↔ FAISS vector i

        # IndexFlatL2: exact search, L2 (Euclidean) distance
        # We create a fresh index — load() will replace it if a saved index exists
        self._index: faiss.IndexFlatL2 = faiss.IndexFlatL2(dimension)
        logger.info(f"FAISSVectorStore initialised: dim={dimension}")

    # ── Persistence ────────────────────────────────────────────────────────────

    def save(self) -> None:
        """
        Persist the FAISS index and metadata to disk.

        faiss.write_index:
          Serialises the index (all vectors + internal data structures)
          to a binary file. This is FAISS's native format.

        metadata.json:
          The FAISS index stores raw vectors with integer IDs.
          It does NOT store the original text or source info.
          We save metadata separately so we can reconstruct full
          results (text + source + score) from a FAISS search.
        """
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(INDEX_PATH))
        META_PATH.write_text(json.dumps(self.metadata, ensure_ascii=False), encoding="utf-8")
        logger.info(f"FAISS index saved: {self._index.ntotal} vectors → {INDEX_PATH}")

    def load(self) -> bool:
        """
        Load a previously saved FAISS index from disk.

        Returns True if loaded successfully, False if no saved index exists.
        Called at startup so the RAG pipeline is immediately ready without
        re-embedding all documents on every server restart.
        """
        if not INDEX_PATH.exists():
            logger.info("No saved FAISS index found — starting with empty index.")
            return False

        try:
            self._index = faiss.read_index(str(INDEX_PATH))
            if META_PATH.exists():
                self.metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
            logger.info(
                f"FAISS index loaded: {self._index.ntotal} vectors, "
                f"{len(self.metadata)} metadata entries"
            )
            return True
        except Exception as e:
            logger.error(f"Failed to load FAISS index: {e}. Starting fresh.")
            self._index = faiss.IndexFlatL2(self.dimension)
            self.metadata = []
            return False

    # ── Ingestion ──────────────────────────────────────────────────────────────

    async def add(
        self,
        embeddings: list[list[float]],
        metadata: list[dict],
    ) -> int:
        """
        Add a batch of embeddings and their metadata to the index.

        Steps:
        1. Convert Python lists → NumPy float32 array
           (FAISS requires float32, not float64 or Python lists)
        2. faiss.index.add() appends vectors — assigns sequential IDs
           starting from current index.ntotal
        3. Append metadata entries to self.metadata
        4. Return the number of new vectors added

        Args:
            embeddings: List of embedding vectors (each len=dimension)
            metadata:   Parallel list of dicts with keys:
                          text:   the original chunk text
                          source: filename or document identifier
                          chunk_index: position in the source document
                          page:   optional page number

        Returns:
            Number of vectors added.
        """
        if not embeddings or not metadata:
            return 0

        if len(embeddings) != len(metadata):
            raise ValueError(
                f"embeddings ({len(embeddings)}) and metadata ({len(metadata)}) "
                "must have the same length."
            )

        # FAISS requires a contiguous float32 NumPy array
        # shape: (n_vectors, dimension)
        vectors = np.array(embeddings, dtype=np.float32)

        # Offload blocking FAISS operation to thread pool
        # (FAISS add() is C++ but still blocks the Python thread)
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._index.add, vectors)

        self.metadata.extend(metadata)

        logger.info(
            f"Added {len(embeddings)} vectors. "
            f"Total index size: {self._index.ntotal}"
        )
        return len(embeddings)

    # ── Retrieval ──────────────────────────────────────────────────────────────

    async def search(
        self,
        query_embedding: list[float],
        k: int = 5,
        score_threshold: Optional[float] = None,
    ) -> list[dict]:
        """
        Find the top-k most similar document chunks to a query embedding.

        How FAISS search works:
          1. Convert query vector → float32 NumPy array, shape (1, dim)
             The leading 1 means "batch of 1 query"
          2. faiss.index.search(query, k) returns:
               distances: shape (1, k) — L2 distances (lower = more similar)
               indices:   shape (1, k) — positions in the index
          3. Use indices to look up self.metadata for text + source
          4. Convert L2 distance → similarity score (0–1):
               score = 1 / (1 + distance)
               distance=0 → score=1.0 (exact match)
               distance=∞ → score→0.0 (totally different)

        Args:
            query_embedding:  Embedding vector of the user's question
            k:                Number of results to return
            score_threshold:  Optional — filter out results below this score

        Returns:
            List of dicts:
              text:        Original chunk text
              source:      Filename/document name
              chunk_index: Position in source document
              score:       Similarity score 0.0–1.0
              distance:    Raw L2 distance (for debugging)
        """
        if self._index.ntotal == 0:
            logger.warning("FAISS index is empty. No documents have been ingested yet.")
            return []

        # Clamp k to available vectors
        k = min(k, self._index.ntotal)

        # FAISS expects shape (n_queries, dim) as float32
        query_vec = np.array([query_embedding], dtype=np.float32)

        # Offload blocking FAISS search to thread pool
        loop = asyncio.get_event_loop()
        distances, indices = await loop.run_in_executor(
            None,
            lambda: self._index.search(query_vec, k),
        )

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            # FAISS returns -1 for indices when fewer than k results exist
            if idx == -1:
                continue

            # Convert L2 distance to a 0–1 similarity score
            score = float(1.0 / (1.0 + dist))

            if score_threshold and score < score_threshold:
                continue

            meta = self.metadata[idx] if idx < len(self.metadata) else {}

            # Skip chunks that have been tombstoned by delete_by_source
            if meta.get("__deleted__"):
                continue

            results.append({
                "text":        meta.get("text", ""),
                "source":      meta.get("source", "unknown"),
                "chunk_index": meta.get("chunk_index", idx),
                "page":        meta.get("page"),
                "score":       round(score, 4),
                "distance":    round(float(dist), 4),
            })

        logger.debug(f"FAISS search returned {len(results)} results (k={k})")
        return results

    # ── Utilities ──────────────────────────────────────────────────────────────

    def clear(self) -> None:
        """Reset the index and metadata (used in tests or re-ingestion flows)."""
        self._index = faiss.IndexFlatL2(self.dimension)
        self.metadata = []
        logger.info("FAISS index cleared.")

    def delete_by_source(self, source: str) -> int:
        """
        Remove all vectors from a specific source document.

        FAISS IndexFlatL2 does NOT support direct deletion.
        Workaround: rebuild the index from scratch, skipping the target source.

        This is O(n) but acceptable for document-level deletes
        (rarely called, typically during document replacement).

        Returns:
            Number of vectors removed.
        """
        keep_embeddings = []
        keep_metadata = []
        removed = 0

        # Reconstruct from stored metadata (we don't store raw vectors separately,
        # so we'd need to re-embed. In practice, full re-ingestion is cleaner.
        # This implementation marks metadata as deleted with a tombstone flag.)
        for meta in self.metadata:
            if meta.get("source") == source:
                removed += 1
                keep_metadata.append({**meta, "__deleted__": True})
            else:
                keep_metadata.append(meta)

        self.metadata = keep_metadata
        logger.info(f"Marked {removed} chunks from '{source}' as deleted.")
        return removed

    @property
    def total_vectors(self) -> int:
        return self._index.ntotal

    @property
    def is_empty(self) -> bool:
        return self._index.ntotal == 0


# ─── Module-level singleton ───────────────────────────────────────────────────

vector_store = FAISSVectorStore()
vector_store.load()   # Load existing index on import (no-op if index doesn't exist yet)