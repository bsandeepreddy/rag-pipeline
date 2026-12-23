from __future__ import annotations

from typing import List, Tuple

from app.models import Chunk
from .base import VectorStore


class PgVectorStore(VectorStore):
    """Postgres + the pgvector extension. Schema is created lazily on first
    use so there's no separate migration step for the demo; a real
    deployment would manage this table with its normal migration tooling.
    """

    def __init__(self, dsn: str, table: str, dim: int):
        self._dsn = dsn
        self._table = table
        self._dim = dim
        self._pool = None

    async def _get_conn(self):
        import psycopg
        from pgvector.psycopg import register_vector_async

        if self._pool is None:
            self._pool = await psycopg.AsyncConnection.connect(self._dsn, autocommit=True)
            await self._pool.execute("CREATE EXTENSION IF NOT EXISTS vector")
            await register_vector_async(self._pool)
            await self._pool.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self._table} (
                    chunk_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    source TEXT NOT NULL,
                    title TEXT,
                    body TEXT NOT NULL,
                    chunk_index INT NOT NULL,
                    embedding VECTOR({self._dim})
                )
                """
            )
            await self._pool.execute(
                f"CREATE INDEX IF NOT EXISTS {self._table}_doc_idx ON {self._table} (document_id)"
            )
            # HNSW cosine-distance index; built lazily, fine for demo-scale corpora.
            await self._pool.execute(
                f"""
                CREATE INDEX IF NOT EXISTS {self._table}_embedding_idx
                ON {self._table} USING hnsw (embedding vector_cosine_ops)
                """
            )
        return self._pool

    async def upsert(self, chunks: List[Chunk], vectors: List[List[float]]) -> None:
        conn = await self._get_conn()
        async with conn.cursor() as cur:
            for chunk, vector in zip(chunks, vectors):
                await cur.execute(
                    f"""
                    INSERT INTO {self._table}
                        (chunk_id, document_id, source, title, body, chunk_index, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (chunk_id) DO UPDATE SET
                        document_id = EXCLUDED.document_id,
                        source = EXCLUDED.source,
                        title = EXCLUDED.title,
                        body = EXCLUDED.body,
                        chunk_index = EXCLUDED.chunk_index,
                        embedding = EXCLUDED.embedding
                    """,
                    (chunk.chunk_id, chunk.document_id, chunk.source, chunk.title, chunk.text, chunk.chunk_index, vector),
                )

    async def search(self, query_vector: List[float], top_k: int) -> List[Tuple[Chunk, float]]:
        conn = await self._get_conn()
        async with conn.cursor() as cur:
            # cosine distance operator <=> ; convert to a similarity score
            # (1 - distance) so callers get the same "higher is better"
            # semantics as the Qdrant backend's cosine score.
            await cur.execute(
                f"""
                SELECT chunk_id, document_id, source, title, body, chunk_index,
                       1 - (embedding <=> %s) AS similarity
                FROM {self._table}
                ORDER BY embedding <=> %s
                LIMIT %s
                """,
                (query_vector, query_vector, top_k),
            )
            rows = await cur.fetchall()

        out: List[Tuple[Chunk, float]] = []
        for chunk_id, document_id, source, title, body, chunk_index, similarity in rows:
            chunk = Chunk(
                chunk_id=chunk_id,
                document_id=document_id,
                source=source,
                title=title,
                text=body,
                chunk_index=chunk_index,
            )
            out.append((chunk, float(similarity)))
        return out

    async def delete_document(self, document_id: str) -> None:
        conn = await self._get_conn()
        await conn.execute(f"DELETE FROM {self._table} WHERE document_id = %s", (document_id,))
