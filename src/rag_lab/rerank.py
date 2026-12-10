"""CPU-compatible cross-encoder reranking (optional stage after dense/hybrid retrieval)."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Protocol

from rag_lab.index import Hit

DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-v2-m3-int8"


class Reranker(Protocol):
    def rerank(self, query: str, hits: list[Hit], top_k: int) -> list[Hit]: ...


class CrossEncoderReranker:
    """Multilingual INT8 ONNX cross-encoder via FastEmbed (CPU, ~570 MB)."""

    def __init__(self, model_name: str = DEFAULT_RERANK_MODEL, cache_dir: Path | str = ".cache/fastembed"):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model_name = model_name
        self._model = TextCrossEncoder(model_name=model_name, cache_dir=str(cache_dir))

    def rerank(self, query: str, hits: list[Hit], top_k: int) -> list[Hit]:
        if not hits:
            return []
        scores = list(self._model.rerank(query, [h.chunk.embed_text for h in hits]))
        rescored = [Hit(chunk=h.chunk, score=float(s)) for h, s in zip(hits, scores)]
        rescored.sort(key=lambda h: h.score, reverse=True)
        return rescored[:top_k]


class LexicalOverlapReranker:
    """Zero-dependency offline reranker for unit tests."""

    def rerank(self, query: str, hits: list[Hit], top_k: int) -> list[Hit]:
        q_terms = set(re.findall(r"\w{3,}", query.lower()))
        rescored = []
        for h in hits:
            terms = set(re.findall(r"\w{3,}", h.chunk.embed_text.lower()))
            score = len(q_terms & terms) / max(len(q_terms), 1)
            rescored.append(Hit(chunk=h.chunk, score=score))
        rescored.sort(key=lambda h: h.score, reverse=True)
        return rescored[:top_k]
