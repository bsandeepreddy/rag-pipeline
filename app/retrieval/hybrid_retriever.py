from __future__ import annotations

from typing import List, Tuple

from app.models import Chunk, ScoredChunk


def reciprocal_rank_fusion(
    dense_results: List[Tuple[Chunk, float]],
    bm25_results: List[Tuple[Chunk, float]],
    k: int = 60,
) -> List[ScoredChunk]:
    """Combine a dense-similarity ranking and a BM25 ranking into one list
    using Reciprocal Rank Fusion: each chunk's fused score is the sum of
    1/(k + rank) across every list it appears in (rank is 1-indexed within
    that list; a chunk absent from a list contributes 0 for it).

    RRF is used here instead of a weighted sum of raw scores because dense
    cosine similarities and BM25 scores live on completely different,
    non-comparable scales -- a weighted sum needs per-corpus score
    normalization to not be dominated by whichever signal happens to have
    larger numbers, while RRF only looks at rank position, so it needs no
    tuning to combine the two fairly.
    """
    scores: dict[str, float] = {}
    chunk_by_id: dict[str, Chunk] = {}
    signal_by_id: dict[str, set] = {}

    for rank, (chunk, _score) in enumerate(dense_results, start=1):
        scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)
        chunk_by_id[chunk.chunk_id] = chunk
        signal_by_id.setdefault(chunk.chunk_id, set()).add("dense")

    for rank, (chunk, _score) in enumerate(bm25_results, start=1):
        scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)
        chunk_by_id[chunk.chunk_id] = chunk
        signal_by_id.setdefault(chunk.chunk_id, set()).add("bm25")

    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)

    fused: List[ScoredChunk] = []
    for rank, (chunk_id, score) in enumerate(ordered, start=1):
        signals = signal_by_id[chunk_id]
        label = "fused" if len(signals) > 1 else next(iter(signals))
        fused.append(ScoredChunk(chunk=chunk_by_id[chunk_id], score=score, rank=rank, source_signal=label))

    return fused


class HybridRetriever:
    """Orchestrates the two retrieval legs and fuses them. Reranking is a
    separate step (see reranker.py) applied by the caller to this method's
    output, not baked in here, so the fusion logic stays testable in
    isolation from any ML model."""

    def __init__(self, vector_store, embedding_provider, bm25_index, dense_top_k: int, bm25_top_k: int, rrf_k: int):
        self._vector_store = vector_store
        self._embeddings = embedding_provider
        self._bm25 = bm25_index
        self._dense_top_k = dense_top_k
        self._bm25_top_k = bm25_top_k
        self._rrf_k = rrf_k

    async def retrieve(self, query: str) -> Tuple[List[ScoredChunk], dict]:
        query_vector = await self._embeddings.embed_query(query)
        dense_results = await self._vector_store.search(query_vector, self._dense_top_k)
        bm25_results = self._bm25.search(query, self._bm25_top_k)

        fused = reciprocal_rank_fusion(dense_results, bm25_results, k=self._rrf_k)
        diagnostics = {
            "dense_hits": len(dense_results),
            "bm25_hits": len(bm25_results),
            "fused_count": len(fused),
        }
        return fused, diagnostics
