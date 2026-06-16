"""Tests for fake embedding provider."""

from mdrack.embeddings.fake import FakeEmbeddingProvider


def test_deterministic_output() -> None:
    provider = FakeEmbeddingProvider(dimensions=128)
    vec1 = provider.embed_query("hello world")
    vec2 = provider.embed_query("hello world")
    assert vec1 == vec2


def test_different_texts_different_vectors() -> None:
    provider = FakeEmbeddingProvider(dimensions=128)
    vec1 = provider.embed_query("hello")
    vec2 = provider.embed_query("world")
    assert vec1 != vec2


def test_correct_dimensions() -> None:
    provider = FakeEmbeddingProvider(dimensions=256)
    vec = provider.embed_query("test")
    assert len(vec) == 256


def test_batch_embed() -> None:
    provider = FakeEmbeddingProvider(dimensions=64)
    vecs = provider.embed_documents(["a", "b", "c"])
    assert len(vecs) == 3
    assert all(len(v) == 64 for v in vecs)


def test_healthcheck() -> None:
    provider = FakeEmbeddingProvider(dimensions=128)
    health = provider.healthcheck()
    assert health.ok is True
    assert health.provider == "fake"
    assert health.dimensions == 128


def test_vector_values_in_range() -> None:
    provider = FakeEmbeddingProvider(dimensions=100)
    vec = provider.embed_query("test")
    assert all(-1.0 <= v <= 1.0 for v in vec)
