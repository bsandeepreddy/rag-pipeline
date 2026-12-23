from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"\S+")


class _TiktokenTokenizer:
    def __init__(self, encoding):
        self._encoding = encoding

    def count(self, text: str) -> int:
        return len(self._encoding.encode(text))

    def tail(self, text: str, n_tokens: int) -> str:
        tokens = self._encoding.encode(text)
        return self._encoding.decode(tokens[-n_tokens:]) if n_tokens > 0 else ""

    def windows(self, text: str, window_tokens: int, step_tokens: int):
        tokens = self._encoding.encode(text)
        step = max(1, step_tokens)
        for start in range(0, len(tokens), step):
            chunk = tokens[start : start + window_tokens]
            yield self._encoding.decode(chunk)
            if start + window_tokens >= len(tokens):
                break


class _ApproxWordTokenizer:
    """Whitespace-token-count fallback for environments where tiktoken can't
    reach its encoding file (e.g. restricted egress with no access to
    openaipublic.blob.core.windows.net). Counts are approximate -- real
    subword token counts run roughly 1.3x word counts for English prose --
    so `max_tokens` effectively becomes a slightly looser bound in this mode.
    Good enough to keep chunking functional offline; for an exact token
    budget against a specific LLM's tokenizer, ensure tiktoken can reach its
    encoding file (vendor it or allow the host) instead of relying on this
    fallback.
    """

    def count(self, text: str) -> int:
        return len(_WORD_RE.findall(text))

    def tail(self, text: str, n_tokens: int) -> str:
        words = _WORD_RE.findall(text)
        return " ".join(words[-n_tokens:]) if n_tokens > 0 else ""

    def windows(self, text: str, window_tokens: int, step_tokens: int):
        words = _WORD_RE.findall(text)
        step = max(1, step_tokens)
        for start in range(0, len(words), step):
            yield " ".join(words[start : start + window_tokens])
            if start + window_tokens >= len(words):
                break


def _build_tokenizer():
    try:
        import tiktoken

        encoding = tiktoken.get_encoding("cl100k_base")
        return _TiktokenTokenizer(encoding)
    except Exception as e:  # noqa: BLE001 -- any failure to reach/load tiktoken's data file
        logger.warning(
            "tiktoken encoding unavailable (%s); falling back to approximate "
            "whitespace-based token counting for chunking. See tokenizer.py.",
            e,
        )
        return _ApproxWordTokenizer()


tokenizer = _build_tokenizer()
