"""Hybrid search engine combining FTS and vector search."""

from __future__ import annotations

from mdrack.embeddings.provider import EmbeddingProvider
from mdrack.storage.sqlite.fts import FTSIndex
from mdrack.storage.sqlite.vector import VectorIndex


class SearchEngine:
    """Search engine supporting text, semantic, and hybrid modes."""

    def __init__(
        self,
        fts: FTSIndex,
        vector_index: VectorIndex,
        embedding_provider: EmbeddingProvider,
    ) -> None:
        self._fts = fts
        self._vector_index = vector_index
        self._embedding_provider = embedding_provider

    def search(
        self,
        query: str,
        mode: str = "hybrid",
        limit: int = 8,
    ) -> list[tuple[str, float]]:
        """Search indexed chunks.

        Args:
            query: Search query string.
            mode: One of "text", "semantic", "hybrid".
            limit: Maximum number of results.

        Returns:
            List of (chunk_id, score) tuples sorted by descending score.
        """
        if not query.strip():
            return []

        if mode == "text":
            return self._text_search(query, limit)
        elif mode == "semantic":
            return self._semantic_search(query, limit)
        elif mode == "hybrid":
            return self._hybrid_search(query, limit)
        else:
            raise ValueError(f"Unknown search mode: {mode!r}")

    def _text_search(self, query: str, limit: int) -> list[tuple[str, float]]:
        """Full-text search via FTS5."""
        rows = self._fts.search(query, limit=limit)
        return [(str(r["chunk_id"]), abs(float(r["rank"]))) for r in rows]

    def _semantic_search(self, query: str, limit: int) -> list[tuple[str, float]]:
        """Vector similarity search via embeddings."""
        query_vector = self._embedding_provider.embed_query(query)
        hits = self._vector_index.search(query_vector, limit=limit)
        return [(h.chunk_id, h.score) for h in hits]

    def _hybrid_search(self, query: str, limit: int) -> list[tuple[str, float]]:
        """Combine FTS and vector results using Reciprocal Rank Fusion.

        RRF formula: score = sum(1 / (k + rank_i)) where k=60 is standard.
        """
        k = 60

        fts_rows = self._fts.search(query, limit=limit * 2)
        fts_scores: dict[str, float] = {}
        for rank, row in enumerate(fts_rows):
            chunk_id = str(row["chunk_id"])
            fts_scores[chunk_id] = 1.0 / (k + rank + 1)

        query_vector = self._embedding_provider.embed_query(query)
        vec_hits = self._vector_index.search(query_vector, limit=limit * 2)
        vec_scores: dict[str, float] = {}
        for rank, hit in enumerate(vec_hits):
            vec_scores[hit.chunk_id] = 1.0 / (k + rank + 1)

        all_ids = set(fts_scores) | set(vec_scores)
        combined: list[tuple[str, float]] = []
        for chunk_id in all_ids:
            score = fts_scores.get(chunk_id, 0.0) + vec_scores.get(chunk_id, 0.0)
            combined.append((chunk_id, score))

        combined.sort(key=lambda x: x[1], reverse=True)
        return combined[:limit]
