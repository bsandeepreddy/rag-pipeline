from __future__ import annotations

import logging
from typing import List

from app.config import Settings
from app.models import Chunk
from app.retrieval.bm25_index import BM25Index
from app.retrieval.embeddings import EmbeddingProvider
from app.retrieval.vector_store.base import VectorStore

from .chunker import chunk_elements
from .loader import document_id_for, load_document

logger = logging.getLogger(__name__)


class IngestionPipeline:
    def __init__(
        self,
        vector_store: VectorStore,
        embedding_provider: EmbeddingProvider,
        bm25_index: BM25Index,
        settings: Settings,
    ):
        self._vector_store = vector_store
        self._embeddings = embedding_provider
        self._bm25 = bm25_index
        self._settings = settings

    async def ingest_file(self, path: str) -> List[Chunk]:
        document_id = document_id_for(path)

        # drop any existing chunks for this document first, so re-ingesting
        # an edited file doesn't leave stale chunks from the old version
        # alongside the new ones in either index
        await self._vector_store.delete_document(document_id)
        self._bm25.remove_document(document_id)

        elements = load_document(path)
        chunks = chunk_elements(
            elements,
            document_id=document_id,
            source=path,
            max_tokens=self._settings.chunk_max_tokens,
            overlap_tokens=self._settings.chunk_overlap_tokens,
        )
        if not chunks:
            logger.warning("no chunks produced for %s", path)
            return []

        vectors = await self._embeddings.embed([c.text for c in chunks])
        await self._vector_store.upsert(chunks, vectors)
        self._bm25.add_chunks(chunks)

        logger.info("ingested %s: %d chunks", path, len(chunks))
        return chunks

    async def ingest_files(self, paths: List[str]) -> tuple[int, int, List[str]]:
        total_chunks = 0
        documents_ingested = 0
        skipped: List[str] = []
        for path in paths:
            try:
                chunks = await self.ingest_file(path)
                total_chunks += len(chunks)
                documents_ingested += 1
            except Exception as e:  # noqa: BLE001 -- one bad file shouldn't abort the whole batch
                logger.exception("failed to ingest %s", path)
                skipped.append(f"{path}: {e}")

        self._bm25.save(self._settings.bm25_index_path)
        return documents_ingested, total_chunks, skipped
