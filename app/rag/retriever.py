"""
retriever.py
─────────────
Query-time retrieval: converts a user question into a FAISS search
and returns the most relevant document chunks.

Where the retriever sits in the RAG pipeline:

  Ingest time:
    document → chunks → embeddings → FAISS store (write path)

  Query time (this file):
    question → embed_query → FAISS search → top-k chunks (read path)
                                                    │
                                            passed to LLM as context

The retriever is the bridge between the raw FAISS index and the
LangGraph agent / rag_pipeline. It handles:
  - Query embedding
  - Similarity search with configurable k and score threshold
  - Source deduplication (avoid returning 5 chunks from the same page)
  - Context formatting (chunks → single prompt-ready string)
"""

import logging
from app.rag.embeddings import embedding_service
from app.rag.vector_store import vector_store

logger = logging.getLogger(__name__)

# Defaults
DEFAULT_TOP_K        = 5      # Number of chunks to retrieve per query
DEFAULT_SCORE_CUTOFF = 0.30   # Minimum similarity score (0–1) to include a chunk
MAX_CONTEXT_CHARS    = 4000   # Max total characters sent to LLM as context


class Retriever:
    """
    Retrieval component for the RAG pipeline.

    Responsibilities:
      - Embed the user's query at search time
      - Run FAISS nearest-neighbour search
      - Apply score filtering to drop irrelevant results
      - Optionally deduplicate results by source
      - Format retrieved chunks into a prompt-ready context string

    Used by:
      - rag_pipeline.query()   → full RAG flow (retrieve + generate)
      - document_loader_tool.query_documents() → tool used by agents
    """

    def __init__(self):
        self._embedding = embedding_service
        self._store = vector_store

    async def retrieve(
        self,
        query: str,
        k: int = DEFAULT_TOP_K,
        score_threshold: float = DEFAULT_SCORE_CUTOFF,
        filter_source: str | None = None,
    ) -> list[dict]:
        """
        Retrieve the top-k most relevant document chunks for a query.

        Steps:
        1. Embed the query string → dense vector
        2. Run FAISS similarity search → top-k candidates
        3. Apply score threshold (drop low-confidence matches)
        4. Optionally filter to a specific source document
        5. Return structured results with text, source, and score

        Args:
            query:            User's natural language question
            k:                Max number of chunks to return
            score_threshold:  Minimum similarity score (0.0–1.0)
                              0.30 = chunk must be at least 30% "similar"
                              Raise threshold for precision; lower for recall
            filter_source:    If set, only return chunks from this document

        Returns:
            List of result dicts sorted by score (highest first):
              text:        Chunk text (what the LLM will read)
              source:      Source document filename
              chunk_index: Position in the document
              score:       Similarity score 0.0–1.0
              distance:    Raw L2 distance
        """
        if not query or not query.strip():
            return []

        if self._store.is_empty:
            logger.warning("Vector store is empty. Ingest documents before querying.")
            return []

        # Step 1: Embed query
        query_embedding = await self._embedding.embed_query(query)

        # Step 2: FAISS search (fetch more than k to allow for filtering)
        raw_results = await self._store.search(
            query_embedding=query_embedding,
            k=k * 2,   # Over-fetch to compensate for filtering
            score_threshold=score_threshold,
        )

        # Step 3: Filter deleted chunks (tombstoned by delete_by_source)
        results = [r for r in raw_results if not r.get("__deleted__")]

        # Step 4: Filter by source if requested
        if filter_source:
            results = [r for r in results if r.get("source") == filter_source]

        # Step 5: Trim to k results (already sorted by score from FAISS)
        results = results[:k]

        logger.info(
            f"Retrieved {len(results)} chunks for query: '{query[:60]}...' "
            f"(threshold={score_threshold}, k={k})"
        )
        return results

    async def retrieve_and_format(
        self,
        query: str,
        k: int = DEFAULT_TOP_K,
        score_threshold: float = DEFAULT_SCORE_CUTOFF,
    ) -> tuple[str, list[str]]:
        """
        Retrieve relevant chunks and format them into a single context string
        ready to be injected into an LLM prompt.

        Returns:
            Tuple of:
              context_str:  Formatted string to inject into LLM prompt
              sources:      List of unique source filenames cited

        Context format:
          [Source: annual_report_2024.pdf | Chunk 3 | Score: 0.87]
          <chunk text here>

          [Source: portfolio_notes.txt | Chunk 1 | Score: 0.72]
          <chunk text here>

        Why include source + score in the context?
          The LLM can reference the source in its answer ("According to the
          annual report...") and we can surface scores in the UI to show
          confidence level of the retrieval.
        """
        results = await self.retrieve(query, k=k, score_threshold=score_threshold)

        if not results:
            return "", []

        context_parts = []
        sources = []
        total_chars = 0

        for r in results:
            source = r.get("source", "unknown")
            chunk_idx = r.get("chunk_index", 0)
            score = r.get("score", 0.0)
            text = r.get("text", "")

            # Respect max context window budget
            if total_chars + len(text) > MAX_CONTEXT_CHARS:
                # Truncate the last chunk to fit
                remaining = MAX_CONTEXT_CHARS - total_chars
                if remaining > 100:    # Only include if meaningfully large
                    text = text[:remaining] + "..."
                else:
                    break

            header = f"[Source: {source} | Chunk {chunk_idx} | Score: {score:.2f}]"
            context_parts.append(f"{header}\n{text}")
            total_chars += len(text)

            if source not in sources:
                sources.append(source)

        context_str = "\n\n".join(context_parts)
        return context_str, sources

    async def get_sources(self) -> list[str]:
        """
        List all unique source documents currently in the vector store.
        Used by the document_loader_tool and frontend to show what's indexed.
        """
        sources = set()
        for meta in self._store.metadata:
            if not meta.get("__deleted__") and "source" in meta:
                sources.add(meta["source"])
        return sorted(sources)


# ─── Module-level singleton ───────────────────────────────────────────────────

retriever = Retriever()