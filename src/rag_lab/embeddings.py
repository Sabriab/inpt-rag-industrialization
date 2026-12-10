"""One encoder for documents and queries: same model, explicit E5 prefixes, normalized vectors."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Protocol

import numpy as np

E5_MODEL = "intfloat/multilingual-e5-small"
QUERY_PREFIX, PASSAGE_PREFIX = "query: ", "passage: "


class Encoder(Protocol):
    dim: int
    model_name: str

    def encode_passages(self, texts: list[str]) -> np.ndarray: ...
    def encode_queries(self, texts: list[str]) -> np.ndarray: ...


class E5Encoder:
    """multilingual-e5-small through FastEmbed (ONNX, CPU). Verified identical to
    SentenceTransformers (cosine 1.0, max abs diff < 1e-7), see docs/verification.md."""

    dim = 384
    model_name = E5_MODEL

    def __init__(self, cache_dir: Path | str = ".cache/fastembed"):
        from fastembed import TextEmbedding
        from fastembed.common.model_description import ModelSource, PoolingType

        try:
            TextEmbedding.add_custom_model(
                model=E5_MODEL, pooling=PoolingType.MEAN, normalization=True,
                sources=ModelSource(hf=E5_MODEL), dim=384, model_file="onnx/model.onnx",
            )
        except ValueError:  # already registered in this process
            pass
        self._model = TextEmbedding(E5_MODEL, cache_dir=str(cache_dir))

    def _encode(self, texts: list[str], prefix: str) -> np.ndarray:
        return np.array(list(self._model.embed([prefix + t for t in texts])), dtype=np.float32)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, PASSAGE_PREFIX)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, QUERY_PREFIX)


class HashEncoder:
    """Deterministic bag-of-words hashing encoder. Offline tests only: no semantics, no download."""

    dim = 384
    model_name = "hash-bow-384"

    def _one(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for w in re.findall(r"\w+", text.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return np.array([self._one(t) for t in texts])

    encode_queries = encode_passages
