from __future__ import annotations

import time

from app.config import Settings
from app.models import QueryResponse
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.reranker import Reranker

from .llm_provider import LLMProvider
from .prompt import SYSTEM_PROMPT, build_context_block, build_user_prompt, extract_used_citations


class AnswerService:
    """End-to-end: hybrid retrieve -> rerank -> grounded generation with
    citations. This is the orchestration layer the /query endpoint calls."""

    def __init__(self, retriever: HybridRetriever, reranker: Reranker, llm: LLMProvider, settings: Settings):
        self._retriever = retriever
        self._reranker = reranker
        self._llm = llm
        self._settings = settings

    async def answer(self, question: str, top_k: int | None = None) -> QueryResponse:
        start = time.monotonic()
        final_top_k = top_k or self._settings.final_top_k

        fused, diagnostics = await self._retriever.retrieve(question)
        candidates = fused[: self._settings.fused_top_k]
        reranked = await self._reranker.rerank(question, candidates, final_top_k)

        if not reranked:
            return QueryResponse(
                answer="I couldn't find anything relevant in the indexed documents.",
                citations=[],
                retrieval={**diagnostics, "reranked_count": 0, "latency_ms": round((time.monotonic() - start) * 1000, 1)},
            )

        context_block, all_citations = build_context_block(reranked)
        user_prompt = build_user_prompt(question, context_block)

        raw_answer = await self._llm.generate(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            max_tokens=self._settings.max_answer_tokens,
            timeout_s=self._settings.generation_timeout_s,
        )
        used_citations = extract_used_citations(raw_answer, all_citations)

        return QueryResponse(
            answer=raw_answer,
            citations=used_citations,
            retrieval={
                **diagnostics,
                "reranked_count": len(reranked),
                "latency_ms": round((time.monotonic() - start) * 1000, 1),
            },
        )
