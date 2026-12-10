"""Probe: load multilingual-e5-small through FastEmbed (ONNX, CPU) and dump reference vectors."""
import json
import sys
import time

import numpy as np
from fastembed import TextEmbedding
from fastembed.common.model_description import ModelSource, PoolingType

MODEL = "intfloat/multilingual-e5-small"
TEXTS = [
    "passage: La pompe centrifuge doit être purgée avant le démarrage.",
    "query: Comment démarrer la pompe ?",
    "query: What is the maximum discharge pressure?",
]

t0 = time.perf_counter()
TextEmbedding.add_custom_model(
    model=MODEL, pooling=PoolingType.MEAN, normalization=True,
    sources=ModelSource(hf=MODEL), dim=384, model_file="onnx/model.onnx",
)
m = TextEmbedding(MODEL, cache_dir=".cache/fastembed")
vecs = np.array(list(m.embed(TEXTS)))
print(f"load+embed: {time.perf_counter() - t0:.1f}s shape={vecs.shape} norms={np.linalg.norm(vecs, axis=1)}")
if len(sys.argv) > 1:
    with open(sys.argv[1], "w", encoding="utf-8") as f:
        json.dump(vecs.tolist(), f)
