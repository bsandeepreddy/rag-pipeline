from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from typing import List

from app.config import Settings
from app.models import ScoredChunk


class Reranker(ABC):
    @abstractmethod
    async def rerank(self, query: str, candidates: List[ScoredChunk], top_k: int) -> List[ScoredChunk]:
        raise NotImplementedError


class CrossEncoderReranker(Reranker):
    """Cross-encoder reranking: unlike dense/BM25 retrieval, which score each
    chunk independently of the query (a bi-encoder dot product, or term
    overlap), a cross-encoder runs the (query, chunk) pair *together*
    through one model, which captures interaction between query and chunk
    tokens that neither retrieval leg can see -- this is what fixes cases
    where hybrid fusion's top candidates are topically related but don't
    actually answer the question.
    """

    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(model_name)

    async def rerank(self, query: str, candidates: List[ScoredChunk], top_k: int) -> List[ScoredChunk]:
        if not candidates:
            return []
        pairs = [(query, c.chunk.text) for c in candidates]
        loop = asyncio.get_event_loop()
        scores = await loop.run_in_executor(None, lambda: self._model.predict(pairs))

        rescored = sorted(zip(candidates, scores), key=lambda pair: pair[1], reverse=True)
        out = []
        for rank, (scored_chunk, score) in enumerate(rescored[:top_k], start=1):
            out.append(
                ScoredChunk(chunk=scored_chunk.chunk, score=float(score), rank=rank, source_signal="reranked")
            )
        return out


class NoOpReranker(Reranker):
    """Passes fused results through unchanged, truncated to top_k. Useful
    offline/in tests where downloading a cross-encoder model isn't
    desirable, and as an explicit "reranking disabled" config option."""

    async def rerank(self, query: str, candidates: List[ScoredChunk], top_k: int) -> List[ScoredChunk]:
        return candidates[:top_k]


def build_reranker(settings: Settings) -> Reranker:
    if settings.reranker_backend == "cross_encoder":
        return CrossEncoderReranker(settings.cross_encoder_model)
    return NoOpReranker()
