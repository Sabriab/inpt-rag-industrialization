"""FastAPI service exposing the RAG engine (/health, /query).

Never runs ingestion at startup: the Qdrant collection is built offline by scripts/s03_ingest.py.
"""
from __future__ import annotations

import resource
import sys
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag_lab.analytics import IncidentAnalytics
from rag_lab.config import Settings
from rag_lab.embeddings import E5Encoder
from rag_lab.engine import RagEngine
from rag_lab.llm import ExtractiveLLM, GroqClient
from rag_lab.store import BM25Encoder, CloudDenseEncoder, CloudSparseEncoder, QdrantStore
from rag_lab.tracing import TraceLogger


def current_rss_mb() -> float:
    """Process resident memory in MB (Linux ru_maxrss is in KB; macOS in bytes)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024, 1)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)
    top_k: int = Field(default=4, ge=1, le=12)
    mode: Literal["hybrid", "dense", "sparse"] = "hybrid"
    equipment: str | None = None
    active_only: bool = True


class EvidenceItem(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    version: str
    section: str
    page: int | None
    source_type: str
    score: float
    text: str


class QueryResponse(BaseModel):
    status: str
    answer: str
    detail: str
    cited_chunk_ids: list[str]
    evidence: list[EvidenceItem]
    timings: dict[str, float]
    usage: dict[str, int]


def build_default_runtime(settings: Settings | None = None) -> tuple[RagEngine, QdrantStore, Settings]:
    s = settings or Settings.from_env()
    if s.embedding_inference == "server" and s.qdrant_url:
        dense = CloudDenseEncoder(s.embedding_model, s.embedding_dim)
        sparse = CloudSparseEncoder()
    else:
        dense = E5Encoder(s.cache_dir / "fastembed")
        sparse = BM25Encoder(s.cache_dir / "fastembed")
    store = QdrantStore.from_settings(s, dense, sparse)
    llm = GroqClient(s) if (s.groq_api_key and s.groq_model) else ExtractiveLLM()
    engine = RagEngine(dense, store, llm, top_k=s.top_k, context_budget=s.context_token_budget)
    return engine, store, s


def create_app(engine: RagEngine | None = None, store: QdrantStore | None = None) -> FastAPI:
    state: dict = {"engine": engine, "store": store, "settings": Settings.from_env()}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if state["engine"] is None:
            eng, st, s = build_default_runtime(state["settings"])
            state["engine"], state["store"], state["settings"] = eng, st, s
        yield

    app = FastAPI(title="Atlas RAG Assistant API", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict:
        st: QdrantStore | None = state["store"]
        s: Settings = state["settings"]
        points = st.count() if (st and st.client.collection_exists(st.collection)) else 0
        llm_mode = "groq" if (s.groq_api_key and s.groq_model) else "offline-extractive"
        return {
            "status": "ok",
            "collection": st.collection if st else s.qdrant_collection,
            "points": points,
            "embedding_model": s.embedding_model,
            "llm_mode": llm_mode,
            "rss_mb": current_rss_mb(),
        }

    tracer = TraceLogger()
    analytics = IncidentAnalytics()

    @app.get("/analytics/incidents")
    def incident_analytics(equipment: str | None = None, severity: str | None = None, top: int = 5) -> dict:
        summary = analytics.summary_by_equipment(equipment=equipment, severity=severity)
        top_rows = analytics.top_incidents(limit=top, equipment=equipment)
        tracer.log(route="analytics", question=f"equipment={equipment},severity={severity}", status="answered")
        return {"summary": summary, "top_incidents": top_rows}

    @app.post("/query", response_model=QueryResponse)
    def query(req: QueryRequest) -> QueryResponse:
        eng: RagEngine = state["engine"]
        if eng is None:
            raise HTTPException(status_code=503, detail="Engine not initialized")
        eng.top_k = req.top_k
        eng.search_mode = req.mode
        eng.active_only = req.active_only
        resp = eng.ask(req.question, equipment=req.equipment)
        tracer.log(
            route="rag",
            question=req.question,
            status=resp.answer.status,
            retrieved_chunk_ids=[h.chunk.chunk_id for h in resp.used_hits],
            cited_chunk_ids=resp.cited_chunk_ids,
            timings={k: round(v, 4) for k, v in resp.timings.items()},
            usage=resp.usage,
            error_class=resp.answer.status if resp.answer.status not in {"answered", "abstained"} else None,
        )
        return QueryResponse(
            status=resp.answer.status,
            answer=resp.answer.text,
            detail=resp.answer.detail,
            cited_chunk_ids=resp.cited_chunk_ids,
            evidence=[
                EvidenceItem(
                    chunk_id=h.chunk.chunk_id,
                    doc_id=h.chunk.doc_id,
                    title=h.chunk.title,
                    version=h.chunk.version,
                    section=h.chunk.section,
                    page=h.chunk.page,
                    source_type=h.chunk.source_type,
                    score=round(h.score, 4),
                    text=h.chunk.text,
                )
                for h in resp.used_hits
            ],
            timings={k: round(v, 4) for k, v in resp.timings.items()},
            usage=resp.usage,
        )

    return app


app = create_app()
