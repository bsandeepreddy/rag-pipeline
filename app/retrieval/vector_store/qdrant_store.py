from __future__ import annotations

import asyncio
from typing import List, Tuple

from app.models import Chunk
from .base import VectorStore


class QdrantVectorStore(VectorStore):
    def __init__(self, url: str, collection: str, dim: int):
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, VectorParams

        self._client = QdrantClient(url=url)
        self._collection = collection
        if not self._client.collection_exists(collection):
            self._client.create_collection(
                collection_name=collection,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )

    async def upsert(self, chunks: List[Chunk], vectors: List[List[float]]) -> None:
        from qdrant_client.models import PointStruct

        points = [
            PointStruct(
                id=_stable_point_id(chunk.chunk_id),
                vector=vector,
                payload={
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "source": chunk.source,
                    "title": chunk.title,
                    "text": chunk.text,
                    "chunk_index": chunk.chunk_index,
                },
            )
            for chunk, vector in zip(chunks, vectors)
        ]
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None, lambda: self._client.upsert(collection_name=self._collection, points=points)
        )

    async def search(self, query_vector: List[float], top_k: int) -> List[Tuple[Chunk, float]]:
        loop = asyncio.get_event_loop()
        results = await loop.run_in_executor(
            None,
            lambda: self._client.query_points(
                collection_name=self._collection, query=query_vector, limit=top_k
            ),
        )
        out: List[Tuple[Chunk, float]] = []
        for point in results.points:
            payload = point.payload or {}
            chunk = Chunk(
                chunk_id=payload["chunk_id"],
                document_id=payload["document_id"],
                source=payload["source"],
                title=payload.get("title"),
                text=payload["text"],
                chunk_index=payload["chunk_index"],
            )
            out.append((chunk, point.score))
        return out

    async def delete_document(self, document_id: str) -> None:
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None,
            lambda: self._client.delete(
                collection_name=self._collection,
                points_selector=Filter(
                    must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]
                ),
            ),
        )


def _stable_point_id(chunk_id: str) -> str:
    import uuid

    # Qdrant point IDs must be an unsigned int or a UUID; derive a stable
    # UUID5 from our own chunk_id so re-ingesting the same chunk overwrites
    # rather than duplicates it.
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))
