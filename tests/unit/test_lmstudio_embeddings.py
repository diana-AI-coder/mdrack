"""Tests for LM Studio embedding provider."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import httpx
import pytest

from mdrack.embeddings.lmstudio import LMStudioProvider


def _make_embeddings_response(texts: list[str], dimensions: int = 1024) -> dict:
    """Create a mock embeddings API response."""
    return {
        "data": [
            {"embedding": [0.1] * dimensions, "index": i} for i, _ in enumerate(texts)
        ]
    }


class TestEmbedDocuments:
    """Tests for embed_documents method."""

    @patch("mdrack.embeddings.lmstudio.httpx.post")
    def test_embed_documents_single(self, mock_post: MagicMock) -> None:
        provider = LMStudioProvider(dimensions=4)
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "data": [{"embedding": [0.1, 0.2, 0.3, 0.4], "index": 0}]
        }
        mock_response.raise_for_status = MagicMock()
        mock_post.return_value = mock_response

        result = provider.embed_documents(["hello"])

        assert result == [[0.1, 0.2, 0.3, 0.4]]
        mock_post.assert_called_once_with(
            "http://localhost:1234/v1/embeddings",
            json={"model": "qwen3-embedding-0.6b", "input": ["hello"]},
            timeout=120,
        )

    @patch("mdrack.embeddings.lmstudio.httpx.post")
    def test_embed_documents_batch(self, mock_post: MagicMock) -> None:
        provider = LMStudioProvider(dimensions=4, batch_size=2)
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "data": [
                {"embedding": [0.1, 0.2, 0.3, 0.4], "index": 0},
                {"embedding": [0.5, 0.6, 0.7, 0.8], "index": 1},
            ]
        }
        mock_response.raise_for_status = MagicMock()
        mock_post.return_value = mock_response

        result = provider.embed_documents(["hello", "world"])

        assert len(result) == 2
        assert result[0] == [0.1, 0.2, 0.3, 0.4]
        assert result[1] == [0.5, 0.6, 0.7, 0.8]

    @patch("mdrack.embeddings.lmstudio.httpx.post")
    def test_batch_chunking(self, mock_post: MagicMock) -> None:
        provider = LMStudioProvider(dimensions=4, batch_size=2)

        def side_effect(*args: object, **kwargs: object) -> MagicMock:
            input_texts = kwargs.get("json", {}).get("input", [])
            mock_response = MagicMock()
            mock_response.json.return_value = {
                "data": [
                    {"embedding": [0.1] * 4, "index": i} for i in range(len(input_texts))
                ]
            }
            mock_response.raise_for_status = MagicMock()
            return mock_response

        mock_post.side_effect = side_effect

        texts = ["a", "b", "c", "d", "e"]
        result = provider.embed_documents(texts)

        assert mock_post.call_count == 3
        assert len(result) == 5


class TestEmbedQuery:
    """Tests for embed_query method."""

    @patch("mdrack.embeddings.lmstudio.httpx.post")
    def test_embed_query_with_instruction(self, mock_post: MagicMock) -> None:
        provider = LMStudioProvider(
            dimensions=4, query_instruction="Represent this query:"
        )
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "data": [{"embedding": [0.1, 0.2, 0.3, 0.4], "index": 0}]
        }
        mock_response.raise_for_status = MagicMock()
        mock_post.return_value = mock_response

        result = provider.embed_query("search term")

        assert result == [0.1, 0.2, 0.3, 0.4]
        call_args = mock_post.call_args
        assert call_args[1]["json"]["input"] == ["Represent this query: search term"]

    @patch("mdrack.embeddings.lmstudio.httpx.post")
    def test_embed_query_without_instruction(self, mock_post: MagicMock) -> None:
        provider = LMStudioProvider(dimensions=4)
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "data": [{"embedding": [0.1, 0.2, 0.3, 0.4], "index": 0}]
        }
        mock_response.raise_for_status = MagicMock()
        mock_post.return_value = mock_response

        result = provider.embed_query("search term")

        assert result == [0.1, 0.2, 0.3, 0.4]
        call_args = mock_post.call_args
        assert call_args[1]["json"]["input"] == ["search term"]


class TestHealthcheck:
    """Tests for healthcheck method."""

    @patch("mdrack.embeddings.lmstudio.httpx.get")
    def test_healthcheck_success(self, mock_get: MagicMock) -> None:
        provider = LMStudioProvider(dimensions=1024)
        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response

        health = provider.healthcheck()

        assert health.ok is True
        assert health.provider == "lmstudio"
        assert health.model == "qwen3-embedding-0.6b"
        assert health.dimensions == 1024
        assert health.error is None

    @patch("mdrack.embeddings.lmstudio.httpx.get")
    def test_healthcheck_failure(self, mock_get: MagicMock) -> None:
        provider = LMStudioProvider(dimensions=1024)
        mock_get.side_effect = httpx.ConnectError("Connection refused")

        health = provider.healthcheck()

        assert health.ok is False
        assert health.error is not None
        assert "Connection refused" in health.error


class TestValidation:
    """Tests for dimension and error validation."""

    @patch("mdrack.embeddings.lmstudio.httpx.post")
    def test_dimension_validation(self, mock_post: MagicMock) -> None:
        provider = LMStudioProvider(dimensions=4)
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "data": [{"embedding": [0.1, 0.2, 0.3], "index": 0}]
        }
        mock_response.raise_for_status = MagicMock()
        mock_post.return_value = mock_response

        with pytest.raises(ValueError, match="Expected embedding dimension 4"):
            provider.embed_documents(["hello"])

    @patch("mdrack.embeddings.lmstudio.httpx.post")
    def test_timeout_handling(self, mock_post: MagicMock) -> None:
        provider = LMStudioProvider(dimensions=4)
        mock_post.side_effect = httpx.TimeoutException("Request timed out")

        with pytest.raises(RuntimeError, match="LM Studio API request failed"):
            provider.embed_documents(["hello"])
