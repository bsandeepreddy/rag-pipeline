from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from app.config import get_settings
from app.generation.answer_service import AnswerService
from app.generation.llm_provider import build_llm_provider
from app.ingestion.pipeline import IngestionPipeline
from app.models import IngestRequest, IngestResponse, QueryRequest, QueryResponse
from app.retrieval.bm25_index import BM25Index
from app.retrieval.embeddings import build_embedding_provider
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.reranker import build_reranker
from app.retrieval.vector_store import PgVectorStore, QdrantVectorStore

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rag-pipeline")

settings = get_settings()


def build_vector_store():
    if settings.vector_store_backend == "pgvector":
        return PgVectorStore(settings.postgres_dsn, settings.pgvector_table, settings.embedding_dim)
    return QdrantVectorStore(settings.qdrant_url, settings.qdrant_collection, settings.embedding_dim)


@asynccontextmanager
async def lifespan(app: FastAPI):
    embedding_provider = build_embedding_provider(settings)
    vector_store = build_vector_store()

    bm25_index = BM25Index()
    bm25_index.load(settings.bm25_index_path)

    retriever = HybridRetriever(
        vector_store=vector_store,
        embedding_provider=embedding_provider,
        bm25_index=bm25_index,
        dense_top_k=settings.dense_top_k,
        bm25_top_k=settings.bm25_top_k,
        rrf_k=settings.rrf_k,
    )
    reranker = build_reranker(settings)
    llm_provider = build_llm_provider(settings)

    app.state.ingestion_pipeline = IngestionPipeline(vector_store, embedding_provider, bm25_index, settings)
    app.state.answer_service = AnswerService(retriever, reranker, llm_provider, settings)

    logger.info(
        "rag-pipeline started: vector_store=%s embeddings=%s llm=%s reranker=%s bm25_chunks=%d",
        settings.vector_store_backend,
        settings.embedding_backend,
        settings.llm_backend,
        settings.reranker_backend,
        len(bm25_index),
    )
    yield


app = FastAPI(title="RAG Pipeline with Hybrid Search", version="0.1.0", lifespan=lifespan)


@app.get("/healthz")
async def healthz():
    return {"status": "ok"}


@app.post("/ingest", response_model=IngestResponse)
async def ingest(body: IngestRequest, request: Request):
    documents_ingested, chunks_indexed, skipped = await request.app.state.ingestion_pipeline.ingest_files(body.paths)
    return IngestResponse(documents_ingested=documents_ingested, chunks_indexed=chunks_indexed, skipped=skipped)


@app.post("/query", response_model=QueryResponse)
async def query(body: QueryRequest, request: Request):
    if not body.question.strip():
        raise HTTPException(status_code=422, detail="question must not be empty")
    return await request.app.state.answer_service.answer(body.question, body.top_k)
