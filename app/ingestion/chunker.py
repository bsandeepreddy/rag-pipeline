from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import List, Optional

from app.models import Chunk

from .tokenizer import tokenizer


def count_tokens(text: str) -> int:
    return tokenizer.count(text)


def _split_oversized(text: str, max_tokens: int, overlap_tokens: int) -> List[str]:
    """Hard-split a single element's text into token windows. Used only for
    the rare element (a big table, a wall of text with no sub-structure)
    that alone exceeds max_tokens."""
    return list(tokenizer.windows(text, window_tokens=max_tokens, step_tokens=max_tokens - overlap_tokens))


@dataclass
class RawElement:
    """A normalized, library-agnostic view of one parsed document element.

    `loader.py` is responsible for converting `unstructured`'s own Element
    objects into this shape, so the chunker itself has no dependency on
    `unstructured` and can be unit tested with plain Python fixtures.
    """

    text: str
    category: str  # "Title" | "NarrativeText" | "ListItem" | "Table" | ...
    metadata: dict = field(default_factory=dict)


def chunk_elements(
    elements: List[RawElement],
    document_id: str,
    source: str,
    max_tokens: int = 400,
    overlap_tokens: int = 60,
) -> List[Chunk]:
    """Title-aware, token-bounded chunking.

    Pass 1 groups elements into sections, each starting at a "Title" element
    (or the start of the document). This keeps a chunk from silently
    straddling two unrelated sections just because both are short.

    Pass 2 walks each section's elements, accumulating text until adding the
    next element would exceed `max_tokens`, then emits a chunk and starts the
    next one by carrying over the last `overlap_tokens` worth of text -- so a
    sentence that got cut at a chunk boundary still has its immediate context
    in the following chunk, which materially helps both dense and BM25 recall
    for queries that land near a boundary.
    """
    sections: List[List[RawElement]] = []
    current_title: Optional[str] = None
    current_section: List[RawElement] = []

    for el in elements:
        if el.category == "Title":
            if current_section:
                sections.append(current_section)
            current_title = el.text
            current_section = [el]
        else:
            current_section.append(el)
    if current_section:
        sections.append(current_section)

    chunks: List[Chunk] = []
    chunk_index = 0

    for section in sections:
        section_title = section[0].text if section and section[0].category == "Title" else current_title
        buffer_parts: List[str] = []
        buffer_tokens = 0

        def flush(carry_overlap: bool) -> None:
            nonlocal buffer_parts, buffer_tokens, chunk_index
            if not buffer_parts:
                return
            text = "\n".join(buffer_parts).strip()
            if not text:
                return
            chunks.append(
                Chunk(
                    chunk_id=f"{document_id}-{uuid.uuid4().hex[:8]}",
                    document_id=document_id,
                    source=source,
                    title=section_title,
                    text=text,
                    chunk_index=chunk_index,
                )
            )
            chunk_index += 1
            if carry_overlap and overlap_tokens > 0:
                # keep trailing tokens' worth of text as the seed for the next chunk
                tail_text = tokenizer.tail(text, overlap_tokens)
                buffer_parts = [tail_text]
                buffer_tokens = count_tokens(tail_text)
            else:
                buffer_parts = []
                buffer_tokens = 0

        for el in section:
            el_tokens = count_tokens(el.text)

            if el_tokens > max_tokens:
                # A single element (e.g. a large table dumped as one block by
                # unstructured) is bigger than a whole chunk on its own --
                # flush whatever's buffered, then hard-split this element by
                # token windows so it still produces bounded chunks instead
                # of one oversized one.
                flush(carry_overlap=True)
                for piece in _split_oversized(el.text, max_tokens, overlap_tokens):
                    buffer_parts = [piece]
                    buffer_tokens = count_tokens(piece)
                    flush(carry_overlap=False)
                continue

            if buffer_tokens + el_tokens > max_tokens and buffer_parts:
                flush(carry_overlap=True)
            buffer_parts.append(el.text)
            buffer_tokens += el_tokens

        flush(carry_overlap=False)

    return chunks
