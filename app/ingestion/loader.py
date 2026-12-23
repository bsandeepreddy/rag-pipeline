from __future__ import annotations

import logging
from pathlib import Path
from typing import List

from .chunker import RawElement

logger = logging.getLogger(__name__)

# Categories unstructured emits that carry no useful retrieval text on their
# own (page numbers, headers/footers duplicated on every page, etc.).
_SKIP_CATEGORIES = {"PageBreak", "Header", "Footer", "UncategorizedText"}


def load_document(path: str) -> List[RawElement]:
    """Parse one file into normalized elements using `unstructured`'s
    format-detecting `partition()`. Supports PDF, DOCX, HTML, Markdown,
    plain text, PPTX, and more -- see the `unstructured` docs for the full
    list; format is detected from content, not just the file extension.
    """
    from unstructured.partition.auto import partition  # imported lazily: heavy, optional deps per filetype

    elements = partition(filename=path)
    raw: List[RawElement] = []
    for el in elements:
        category = el.category or "NarrativeText"
        if category in _SKIP_CATEGORIES:
            continue
        text = (el.text or "").strip()
        if not text:
            continue
        raw.append(
            RawElement(
                text=text,
                category=category,
                metadata={"page_number": getattr(el.metadata, "page_number", None)},
            )
        )
    logger.info("loaded %s: %d elements (%d kept)", path, len(elements), len(raw))
    return raw


def document_id_for(path: str) -> str:
    """Stable id derived from the file path, so re-ingesting the same file
    updates existing chunks instead of duplicating them."""
    return Path(path).stem.lower().replace(" ", "-")
