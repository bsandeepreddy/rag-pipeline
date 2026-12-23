from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Tuple

from app.models import Chunk


class VectorStore(ABC):
    """Common interface so the rest of the pipeline (hybrid retriever,
    ingestion) doesn't care whether dense vectors live in Qdrant or
    Postgres/pgvector -- swap `RAG_VECTOR_STORE_BACKEND` and nothing else
    changes."""

    @abstractmethod
    async def upsert(self, chunks: List[Chunk], vectors: List[List[float]]) -> None:
        raise NotImplementedError

    @abstractmethod
    async def search(self, query_vector: List[float], top_k: int) -> List[Tuple[Chunk, float]]:
        """Returns (chunk, similarity_score) pairs, highest similarity first."""
        raise NotImplementedError

    @abstractmethod
    async def delete_document(self, document_id: str) -> None:
        raise NotImplementedError
