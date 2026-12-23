from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import List, Tuple

from rank_bm25 import BM25Okapi

from app.models import Chunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    """Lexical/keyword leg of hybrid search. Pure Python, no external
    service required -- the whole corpus's tokenized chunks live in memory
    and get re-scored per query. Fine up to tens of thousands of chunks;
    past that, swap for a real inverted-index engine (OpenSearch/Elastic)
    behind the same `search()` signature.
    """

    def __init__(self):
        self._chunks: List[Chunk] = []
        self._bm25: BM25Okapi | None = None

    def add_chunks(self, chunks: List[Chunk]) -> None:
        # Replace-by-chunk_id semantics: drop any existing chunk with the
        # same id before appending, so re-ingestion doesn't duplicate.
        existing_ids = {c.chunk_id for c in chunks}
        self._chunks = [c for c in self._chunks if c.chunk_id not in existing_ids] + chunks
        self._rebuild()

    def remove_document(self, document_id: str) -> None:
        self._chunks = [c for c in self._chunks if c.document_id != document_id]
        self._rebuild()

    def _rebuild(self) -> None:
        if not self._chunks:
            self._bm25 = None
            return
        corpus = [tokenize(c.text) for c in self._chunks]
        self._bm25 = BM25Okapi(corpus)

    def search(self, query: str, top_k: int) -> List[Tuple[Chunk, float]]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(zip(self._chunks, scores), key=lambda pair: pair[1], reverse=True)
        # Filter out chunks with literally zero query-term overlap, not
        # merely "score > 0". rank_bm25's IDF can legitimately go negative
        # on a small/degenerate corpus (e.g. a query term present in every
        # document in a tiny corpus floors to a negative epsilon), so a
        # relevant chunk with real term overlap can score < 0 -- excluding
        # on score > 0 would silently drop it. A chunk with no overlapping
        # terms at all scores exactly 0.0 under this formula, so that's the
        # correct exclusion condition instead.
        return [(chunk, float(score)) for chunk, score in ranked[:top_k] if score != 0]

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self._chunks, f)

    def load(self, path: str) -> None:
        p = Path(path)
        if not p.exists():
            return
        with open(p, "rb") as f:
            self._chunks = pickle.load(f)
        self._rebuild()

    def __len__(self) -> int:
        return len(self._chunks)
