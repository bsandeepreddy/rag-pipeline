from __future__ import annotations

from functools import lru_cache
from typing import Literal, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    # --- chunking ---
    chunk_max_tokens: int = 400
    chunk_overlap_tokens: int = 60
    # unstructured's title-aware chunker groups text under section headings
    # before the token splitter runs, so chunks don't straddle unrelated
    # sections even when a section is longer than chunk_max_tokens.

    # --- embeddings ---
    embedding_backend: Literal["openai", "local"] = "openai"
    openai_embedding_model: str = "text-embedding-3-small"
    local_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 1536  # must match the embedding_backend's model output dim

    # --- vector store ---
    vector_store_backend: Literal["qdrant", "pgvector"] = "qdrant"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "rag_chunks"
    postgres_dsn: str = "postgresql://rag:rag@localhost:5432/rag"
    pgvector_table: str = "rag_chunks"

    # --- hybrid retrieval ---
    dense_top_k: int = 20
    bm25_top_k: int = 20
    rrf_k: int = 60  # reciprocal rank fusion damping constant
    fused_top_k: int = 15  # candidates handed to the reranker
    final_top_k: int = 5  # chunks handed to the LLM after reranking

    # --- reranking ---
    reranker_backend: Literal["cross_encoder", "none"] = "cross_encoder"
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # --- generation ---
    llm_backend: Literal["openai", "anthropic"] = "openai"
    openai_model: str = "gpt-4o"
    anthropic_model: str = "claude-sonnet-4-5"
    generation_timeout_s: float = 60.0
    max_answer_tokens: int = 1024

    openai_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None

    # --- misc ---
    bm25_index_path: str = "data/bm25_index.pkl"
    log_level: str = "INFO"


@lru_cache()
def get_settings() -> Settings:
    return Settings()
