"""Fake embedding provider for tests."""

from __future__ import annotations

import hashlib
import struct

from mdrack.embeddings.provider import EmbeddingProviderHealth


class FakeEmbeddingProvider:
    """Deterministic fake embedding provider for tests.

    Produces vectors by hashing text content — same text always produces
    the same vector. No external dependencies required.
    """

    def __init__(self, dimensions: int = 1024) -> None:
        self.dimensions = dimensions

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._hash_to_vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._hash_to_vector(text)

    def healthcheck(self) -> EmbeddingProviderHealth:
        return EmbeddingProviderHealth(
            ok=True,
            provider="fake",
            model="fake-embedding",
            dimensions=self.dimensions,
        )

    def _hash_to_vector(self, text: str) -> list[float]:
        """Generate a deterministic vector from text via repeated hashing."""
        seed = hashlib.sha256(text.encode("utf-8")).digest()
        vec: list[float] = []
        counter = 0
        while len(vec) < self.dimensions:
            data = seed + struct.pack(">I", counter)
            chunk = hashlib.sha256(data).digest()
            # Extract 8 floats per 32-byte hash
            for i in range(0, len(chunk) - 3 and len(vec) < self.dimensions, 4):
                raw = struct.unpack(">I", chunk[i : i + 4])[0]
                vec.append((raw / 0xFFFFFFFF) * 2 - 1)  # normalize to [-1, 1]
            counter += 1
        return vec[: self.dimensions]
