"""Embedding provider protocol and types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class EmbeddingProviderHealth:
    """Health check result for an embedding provider."""

    ok: bool
    provider: str
    model: str
    dimensions: int
    error: str | None = None


class EmbeddingProvider(Protocol):
    """Protocol for embedding providers (LM Studio, fake, etc.)."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document texts."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query text."""
        ...

    def healthcheck(self) -> EmbeddingProviderHealth:
        """Check provider health."""
        ...
