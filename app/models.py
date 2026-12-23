from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """A single retrievable unit: one section-bounded, token-limited slice
    of a source document, produced by the ingestion pipeline."""

    chunk_id: str
    document_id: str
    source: str  # filename or URI of the original document
    title: Optional[str] = None  # nearest section heading, from unstructured's partition
    text: str
    chunk_index: int  # position within the document, for citation display
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ScoredChunk(BaseModel):
    chunk: Chunk
    score: float
    rank: int
    source_signal: str  # "dense" | "bm25" | "fused" | "reranked"


class IngestRequest(BaseModel):
    paths: List[str] = Field(..., description="Absolute file paths to ingest")


class IngestResponse(BaseModel):
    documents_ingested: int
    chunks_indexed: int
    skipped: List[str] = Field(default_factory=list)


class QueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = None  # override settings.final_top_k for this query


class Citation(BaseModel):
    marker: str  # e.g. "[1]"
    document_id: str
    source: str
    title: Optional[str] = None
    chunk_index: int
    text: str
    score: float


class QueryResponse(BaseModel):
    answer: str
    citations: List[Citation]
    retrieval: Dict[str, Any] = Field(default_factory=dict)
    """diagnostics: dense_hits, bm25_hits, fused_count, reranked_count, latency_ms"""
