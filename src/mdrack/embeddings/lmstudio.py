"""LM Studio embedding provider via HTTP API."""

from __future__ import annotations

import httpx

from mdrack.embeddings.provider import EmbeddingProviderHealth


class LMStudioProvider:
    """Embedding provider using LM Studio's local HTTP API."""

    def __init__(
        self,
        base_url: str = "http://localhost:1234/v1",
        model: str = "qwen3-embedding-0.6b",
        dimensions: int = 1024,
        batch_size: int = 16,
        timeout_seconds: int = 120,
        query_instruction: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.dimensions = dimensions
        self.batch_size = batch_size
        self.timeout_seconds = timeout_seconds
        self.query_instruction = query_instruction

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document texts."""
        all_embeddings: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            embeddings = self._call_api(batch)
            all_embeddings.extend(embeddings)
        return all_embeddings

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query text, prepending query_instruction if set."""
        input_text = f"{self.query_instruction} {text}" if self.query_instruction else text
        embeddings = self._call_api([input_text])
        return embeddings[0]

    def healthcheck(self) -> EmbeddingProviderHealth:
        """Check LM Studio connectivity."""
        try:
            response = httpx.get(
                f"{self.base_url}/models",
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            return EmbeddingProviderHealth(
                ok=True,
                provider="lmstudio",
                model=self.model,
                dimensions=self.dimensions,
            )
        except (httpx.HTTPError, httpx.ConnectError, httpx.TimeoutException) as e:
            return EmbeddingProviderHealth(
                ok=False,
                provider="lmstudio",
                model=self.model,
                dimensions=self.dimensions,
                error=str(e),
            )

    def _call_api(self, texts: list[str]) -> list[list[float]]:
        """Call the LM Studio embeddings API."""
        try:
            response = httpx.post(
                f"{self.base_url}/embeddings",
                json={"model": self.model, "input": texts},
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
        except (httpx.HTTPError, httpx.ConnectError, httpx.TimeoutException) as e:
            raise RuntimeError(f"LM Studio API request failed: {e}") from e

        data = response.json()
        embeddings_data = data.get("data", [])

        if len(embeddings_data) != len(texts):
            raise ValueError(
                f"Expected {len(texts)} embeddings, got {len(embeddings_data)}"
            )

        embeddings: list[list[float]] = []
        for item in sorted(embeddings_data, key=lambda x: x["index"]):
            vec = item["embedding"]
            if len(vec) != self.dimensions:
                raise ValueError(
                    f"Expected embedding dimension {self.dimensions}, got {len(vec)}"
                )
            embeddings.append(vec)

        return embeddings
