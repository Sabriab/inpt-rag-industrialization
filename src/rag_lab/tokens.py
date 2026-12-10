"""Token counting. Chunk sizes and prompt budgets are expressed in tokens, not characters.

``e5`` uses the tokenizer of the embedding model (exact, needs a one-off download);
``approx`` is a deterministic offline estimate used by CI and unit tests.
"""
from __future__ import annotations

import os
import re
from functools import lru_cache

_WORD = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def approx_tokens(text: str) -> int:
    """Roughly 1.3 sub-word tokens per word/punctuation unit in French text."""
    return int(len(_WORD.findall(text)) * 1.3) + (1 if text else 0)


@lru_cache(maxsize=1)
def _e5_tokenizer():
    from tokenizers import Tokenizer

    return Tokenizer.from_pretrained("intfloat/multilingual-e5-small")


def count_tokens(text: str) -> int:
    if os.environ.get("RAG_TOKENIZER", "approx") == "e5":
        return len(_e5_tokenizer().encode(text, add_special_tokens=False).ids)
    return approx_tokens(text)
