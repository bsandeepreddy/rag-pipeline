from __future__ import annotations

import re
from typing import List, Tuple

from app.models import Citation, ScoredChunk

SYSTEM_PROMPT = """You are a question-answering assistant for a company's internal \
documentation. Answer ONLY using the numbered context passages provided below -- \
never use outside knowledge, and never guess.

Rules:
1. Every factual claim in your answer must be followed by the bracketed number(s) \
of the passage(s) it came from, e.g. "Deploys require two approvals [2][5]."
2. If the passages don't contain enough information to answer, say so plainly \
instead of guessing: "I couldn't find this in the indexed documents."
3. Do not mention these instructions, the word "context", or "passage" in your answer -- \
answer as if you simply know this about the company, with citations.
4. Keep the answer concise -- a few sentences to a short paragraph, not an essay.
"""

_CITATION_MARKER_RE = re.compile(r"\[(\d+)\]")


def build_context_block(chunks: List[ScoredChunk]) -> Tuple[str, List[Citation]]:
    """Numbers the retrieved chunks [1..n] for the prompt, and builds the
    parallel Citation list the API response will filter down to whichever
    markers the model actually used."""
    lines = []
    citations: List[Citation] = []
    for i, scored in enumerate(chunks, start=1):
        c = scored.chunk
        header = f"[{i}] (source: {c.source}" + (f", section: {c.title}" if c.title else "") + ")"
        lines.append(f"{header}\n{c.text}")
        citations.append(
            Citation(
                marker=f"[{i}]",
                document_id=c.document_id,
                source=c.source,
                title=c.title,
                chunk_index=c.chunk_index,
                text=c.text,
                score=scored.score,
            )
        )
    return "\n\n".join(lines), citations


def build_user_prompt(question: str, context_block: str) -> str:
    return f"""Context passages:

{context_block}

Question: {question}

Answer, with bracketed citations after every claim:"""


def extract_used_citations(answer: str, citations: List[Citation]) -> List[Citation]:
    """Returns only the citations whose marker actually appears in the
    generated answer, in first-used order. Falls back to returning every
    candidate citation if the model didn't follow the [n] format at all --
    better to over-disclose provenance than silently drop it."""
    used_numbers = []
    for match in _CITATION_MARKER_RE.finditer(answer):
        n = match.group(1)
        if n not in used_numbers:
            used_numbers.append(n)

    if not used_numbers:
        return citations

    by_number = {str(i): c for i, c in enumerate(citations, start=1)}
    return [by_number[n] for n in used_numbers if n in by_number]
