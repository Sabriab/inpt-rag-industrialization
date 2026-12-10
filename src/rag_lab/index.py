"""In-memory dense index (exact search). Replaced by Qdrant in session 3; same contract."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rag_lab.chunking import Chunk


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class DenseIndex:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray):
        assert len(chunks) == len(vectors)
        self.chunks, self.vectors = chunks, vectors

    def search(self, query_vector: np.ndarray, k: int = 4) -> list[Hit]:
        """Top-k by cosine similarity (vectors are L2-normalized, so a dot product)."""
        # <SOLUTION: scores = vectors @ q ; argsort descending ; return the k best as Hit>
        scores = self.vectors @ query_vector
        order = np.argsort(-scores)[:k]
        return [Hit(self.chunks[i], float(scores[i])) for i in order]
        # </SOLUTION>
