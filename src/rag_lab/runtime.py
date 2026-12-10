"""Shared runtime wiring for both FastAPI and Streamlit Cloud (no FastAPI dependency)."""
from __future__ import annotations

from rag_lab.config import Settings
from rag_lab.embeddings import E5Encoder
from rag_lab.engine import RagEngine
from rag_lab.llm import ExtractiveLLM, GroqClient
from rag_lab.store import BM25Encoder, CloudDenseEncoder, CloudSparseEncoder, QdrantStore


def build_default_runtime(settings: Settings | None = None) -> tuple[RagEngine, QdrantStore, Settings]:
    """Build RagEngine + QdrantStore using server-side Qdrant Cloud inference or local FastEmbed."""
    s = settings or Settings.from_env()
    use_server = s.embedding_inference == "server"
    if not use_server and s.qdrant_url:
        try:
            import fastembed  # noqa: F401
        except ImportError:
            use_server = True
    if use_server and s.qdrant_url:
        dense = CloudDenseEncoder(s.embedding_model, s.embedding_dim)
        sparse = CloudSparseEncoder()
    else:
        dense = E5Encoder(s.cache_dir / "fastembed")
        sparse = BM25Encoder(s.cache_dir / "fastembed")
    store = QdrantStore.from_settings(s, dense, sparse)
    llm = GroqClient(s) if (s.groq_api_key and s.groq_model) else ExtractiveLLM()
    engine = RagEngine(dense, store, llm, top_k=s.top_k, context_budget=s.context_token_budget)
    return engine, store, s
