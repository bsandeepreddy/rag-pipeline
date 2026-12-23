from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from app.config import Settings


class EmbeddingProvider(ABC):
    dim: int

    @abstractmethod
    async def embed(self, texts: List[str]) -> List[List[float]]:
        raise NotImplementedError

    @abstractmethod
    async def embed_query(self, text: str) -> List[float]:
        raise NotImplementedError


class OpenAIEmbeddingProvider(EmbeddingProvider):
    def __init__(self, api_key: str | None, model: str, dim: int):
        from openai import AsyncOpenAI

        self._client = AsyncOpenAI(api_key=api_key)
        self._model = model
        self.dim = dim

    async def embed(self, texts: List[str]) -> List[List[float]]:
        # OpenAI's embeddings endpoint accepts a batch of inputs in one call;
        # batching here instead of one-request-per-chunk is the difference
        # between ingesting 10k chunks in minutes vs. hours.
        resp = await self._client.embeddings.create(model=self._model, input=texts)
        return [d.embedding for d in resp.data]

    async def embed_query(self, text: str) -> List[float]:
        return (await self.embed([text]))[0]


class LocalEmbeddingProvider(EmbeddingProvider):
    """CPU-friendly sentence-transformers fallback -- no API key, no network
    call per query, useful for offline dev or cost-sensitive ingestion of
    very large corpora."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)
        self.dim = self._model.get_sentence_embedding_dimension()

    async def embed(self, texts: List[str]) -> List[List[float]]:
        import asyncio

        loop = asyncio.get_event_loop()
        vectors = await loop.run_in_executor(None, lambda: self._model.encode(texts, normalize_embeddings=True))
        return [v.tolist() for v in vectors]

    async def embed_query(self, text: str) -> List[float]:
        return (await self.embed([text]))[0]


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    if settings.embedding_backend == "openai":
        return OpenAIEmbeddingProvider(settings.openai_api_key, settings.openai_embedding_model, settings.embedding_dim)
    return LocalEmbeddingProvider(settings.local_embedding_model)
