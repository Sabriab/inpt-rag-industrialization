"""Persistent Qdrant vector store (dense E5 + sparse BM25 + RRF) with incremental sync manifest.

Works identically with:
- QdrantClient(":memory:")       -> offline unit tests
- QdrantClient(path=".qdrant")   -> local persistent disk (no Docker required)
- QdrantClient(url="http://...") -> Docker Qdrant Server or Qdrant Cloud
"""
from __future__ import annotations

import hashlib
import json
import re
import uuid
from pathlib import Path
from typing import Literal, Protocol

from qdrant_client import QdrantClient, models

from rag_lab.chunking import Chunk
from rag_lab.embeddings import Encoder
from rag_lab.index import Hit
from rag_lab.ingest import blocks_to_chunks, discover_files, file_sha256, parse_file

DENSE_VEC, SPARSE_VEC = "dense", "bm25"
SearchMode = Literal["dense", "sparse", "hybrid"]


class SparseEncoder(Protocol):
    def encode_passages(self, texts: list[str]) -> list[models.SparseVector]: ...
    def encode_queries(self, texts: list[str]) -> list[models.SparseVector]: ...


class BM25Encoder:
    """FastEmbed Qdrant/bm25 sparse encoder (CPU, lightweight)."""

    def __init__(self, cache_dir: Path | str = ".cache/fastembed", language: str = "french"):
        from fastembed import SparseTextEmbedding

        self._model = SparseTextEmbedding("Qdrant/bm25", language=language, cache_dir=str(cache_dir))

    def encode_passages(self, texts: list[str]) -> list[models.SparseVector]:
        return [
            models.SparseVector(indices=v.indices.tolist(), values=v.values.tolist())
            for v in self._model.embed(texts)
        ]

    def encode_queries(self, texts: list[str]) -> list[models.SparseVector]:
        return [
            models.SparseVector(indices=v.indices.tolist(), values=v.values.tolist())
            for v in self._model.query_embed(texts)
        ]


class HashSparseEncoder:
    """Offline deterministic sparse encoder for unit tests (zero download)."""

    def _one(self, text: str) -> models.SparseVector:
        counts: dict[int, float] = {}
        for tok in re.findall(r"\w+", text.lower()):
            idx = int(hashlib.md5(tok.encode()).hexdigest(), 16) % 50_000
            counts[idx] = counts.get(idx, 0.0) + 1.0
        items = sorted(counts.items())
        return models.SparseVector(indices=[i for i, _ in items], values=[v for _, v in items])

    def encode_passages(self, texts: list[str]) -> list[models.SparseVector]:
        return [self._one(t) for t in texts]

    encode_queries = encode_passages


class CloudDenseEncoder:
    """Qdrant Cloud Inference dense encoder (zero local ONNX/RAM overhead)."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small", dim: int = 384):
        self.model_name = model_name
        self.dim = dim

    def encode_passages(self, texts: list[str]) -> list[models.Document]:
        return [models.Document(text=t, model=self.model_name) for t in texts]

    encode_queries = encode_passages


class CloudSparseEncoder:
    """Qdrant Cloud Inference BM25 sparse encoder (zero local RAM overhead)."""

    def __init__(self, language: str = "french"):
        self.language = language

    def encode_passages(self, texts: list[str]) -> list[models.Document]:
        return [
            models.Document(text=t, model="qdrant/bm25", options={"language": self.language})
            for t in texts
        ]

    encode_queries = encode_passages


def point_id(chunk_id: str) -> str:
    """Stable UUID5 derived from chunk_id so upserts are idempotent."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"rag-lab:{chunk_id}"))


class QdrantStore:
    def __init__(
        self,
        client: QdrantClient,
        collection: str,
        dense_encoder: Encoder,
        sparse_encoder: SparseEncoder,
    ):
        self.client = client
        self.collection = collection
        self.dense_encoder = dense_encoder
        self.sparse_encoder = sparse_encoder

    @classmethod
    def from_settings(cls, settings, dense_encoder: Encoder, sparse_encoder: SparseEncoder) -> QdrantStore:
        if settings.qdrant_url:
            client = QdrantClient(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key or None,
                timeout=60,
                cloud_inference=(settings.embedding_inference == "server"),
            )
        else:
            client = QdrantClient(path=str(settings.qdrant_path))
        return cls(client, settings.qdrant_collection, dense_encoder, sparse_encoder)

    def ensure_collection(self, recreate: bool = False) -> None:
        exists = self.client.collection_exists(self.collection)
        if exists and recreate:
            self.client.delete_collection(self.collection)
            exists = False
        if not exists:
            self.client.create_collection(
                self.collection,
                vectors_config={
                    DENSE_VEC: models.VectorParams(size=self.dense_encoder.dim, distance=models.Distance.COSINE)
                },
                sparse_vectors_config={
                    SPARSE_VEC: models.SparseVectorParams(modifier=models.Modifier.IDF)
                },
            )
        # Payload indexes are required by Qdrant Cloud for filtered search and delete_by_source
        for field_name in ("status", "equipment", "source_path"):
            try:
                self.client.create_payload_index(
                    self.collection,
                    field_name=field_name,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )
            except (NotImplementedError, ValueError):
                pass

    def upsert(self, chunks: list[Chunk], batch_size: int = 32) -> int:
        if not chunks:
            return 0
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            texts = [c.embed_text for c in batch]
            dense = self.dense_encoder.encode_passages(texts)
            sparse = self.sparse_encoder.encode_passages(texts)
            points = [
                models.PointStruct(
                    id=point_id(c.chunk_id),
                    vector={DENSE_VEC: d.tolist() if hasattr(d, "tolist") else d, SPARSE_VEC: sp},
                    payload=c.to_payload(),
                )
                for c, d, sp in zip(batch, dense, sparse)
            ]
            self.client.upsert(self.collection, points=points, wait=True)
        return len(chunks)

    def delete_by_source(self, source_path: str) -> None:
        """Remove all points belonging to a source file (prevents stale chunks on update/delete)."""
        self.client.delete(
            self.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[models.FieldCondition(key="source_path", match=models.MatchValue(value=source_path))]
                )
            ),
            wait=True,
        )

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count

    def search(
        self,
        query: str,
        k: int = 4,
        mode: SearchMode = "hybrid",
        active_only: bool = True,
        equipment: str | None = None,
    ) -> list[Hit]:
        conditions = []
        if active_only:
            conditions.append(models.FieldCondition(key="status", match=models.MatchValue(value="active")))
        if equipment:
            conditions.append(models.FieldCondition(key="equipment", match=models.MatchValue(value=equipment)))
        qfilter = models.Filter(must=conditions) if conditions else None

        raw_dense = self.dense_encoder.encode_queries([query])[0] if mode != "sparse" else None
        dense_q = raw_dense.tolist() if hasattr(raw_dense, "tolist") else raw_dense
        sparse_q = self.sparse_encoder.encode_queries([query])[0] if mode != "dense" else None

        if mode == "dense":
            res = self.client.query_points(
                self.collection, query=dense_q, using=DENSE_VEC, query_filter=qfilter, limit=k, with_payload=True
            )
        elif mode == "sparse":
            res = self.client.query_points(
                self.collection, query=sparse_q, using=SPARSE_VEC, query_filter=qfilter, limit=k, with_payload=True
            )
        else:
            res = self.client.query_points(
                self.collection,
                prefetch=[
                    models.Prefetch(query=dense_q, using=DENSE_VEC, filter=qfilter, limit=k * 4),
                    models.Prefetch(query=sparse_q, using=SPARSE_VEC, filter=qfilter, limit=k * 4),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=k,
                with_payload=True,
            )
        return [Hit(chunk=Chunk.from_payload(p.payload), score=float(p.score)) for p in res.points]

    def sync_directory(
        self,
        directory: Path,
        manifest_path: Path,
        max_tokens: int = 160,
        overlap: int = 0,
        recreate: bool = False,
        enable_ocr: bool = True,
    ) -> dict[str, list[str]]:
        """Incremental ingestion driven by a JSON manifest (no-op / add / update / delete).

        Refuses to silently mix vectors if the embedding model or chunk size changed.
        """
        # <SOLUTION: load manifest, verify model/chunk_tokens match unless recreate, diff sha256, upsert/delete, save manifest>
        meta = {
            "embedding_model": self.dense_encoder.model_name,
            "embedding_dim": self.dense_encoder.dim,
            "chunk_tokens": max_tokens,
            "chunk_overlap": overlap,
        }
        old_manifest: dict = {"meta": meta, "files": {}}
        if manifest_path.exists() and not recreate:
            old_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            prev_meta = old_manifest.get("meta", {})
            if prev_meta and prev_meta != meta:
                raise ValueError(
                    f"Index config changed ({prev_meta} -> {meta}). Re-run with recreate=True to rebuild safely."
                )

        self.ensure_collection(recreate=recreate)
        old_files: dict[str, dict] = {} if recreate else dict(old_manifest.get("files", {}))
        new_files: dict[str, dict] = {}
        report: dict[str, list[str]] = {"added": [], "updated": [], "unchanged": [], "deleted": []}

        current_paths = {p.name: p for p in discover_files(directory)}
        for name, path in current_paths.items():
            digest = file_sha256(path)
            if name in old_files and old_files[name]["sha256"] == digest:
                new_files[name] = old_files[name]
                report["unchanged"].append(name)
                continue
            if name in old_files:
                self.delete_by_source(name)
                report["updated"].append(name)
            else:
                report["added"].append(name)
            blocks = parse_file(path, enable_ocr=enable_ocr)
            chunks = blocks_to_chunks(blocks, max_tokens=max_tokens, overlap=overlap)
            self.upsert(chunks)
            new_files[name] = {
                "sha256": digest,
                "chunks": len(chunks),
                "source_types": sorted({c.source_type for c in chunks}),
            }

        for gone in sorted(set(old_files) - set(current_paths)):
            self.delete_by_source(gone)
            report["deleted"].append(gone)

        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps({"meta": meta, "files": new_files}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return report
        # </SOLUTION>
