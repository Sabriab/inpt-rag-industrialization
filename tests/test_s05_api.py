"""Offline FastAPI contract tests for Session 5 (no network, no API keys)."""
from __future__ import annotations

import json

from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from rag_lab.api import create_app
from rag_lab.config import ROOT
from rag_lab.embeddings import HashEncoder
from rag_lab.engine import RagEngine
from rag_lab.llm import ScriptedLLM
from rag_lab.store import HashSparseEncoder, QdrantStore


def _build_test_client(tmp_path, llm_outputs: list[str]) -> TestClient:
    store = QdrantStore(QdrantClient(":memory:"), "api_test_kb", HashEncoder(), HashSparseEncoder())
    store.sync_directory(ROOT / "data" / "corpus", tmp_path / "manifest.json", enable_ocr=False)
    engine = RagEngine(HashEncoder(), store, ScriptedLLM(*llm_outputs), top_k=4)
    return TestClient(create_app(engine=engine, store=store))


def test_health_reports_status_without_leaking_secrets(tmp_path):
    client = _build_test_client(tmp_path, [])
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["points"] > 0
    assert body["rss_mb"] > 0
    assert "api_key" not in json.dumps(body).lower()


def test_query_returns_citations_and_evidence(tmp_path):
    out = json.dumps({"answer": "La pression maximale est de 16 bar.", "sources": [1], "insufficient_evidence": False})
    client = _build_test_client(tmp_path, [out])
    r = client.post("/query", json={"question": "Pression max PC-200 ?", "top_k": 3, "equipment": "PC-200"})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "answered"
    assert len(body["cited_chunk_ids"]) == 1
    assert len(body["evidence"]) >= 1
    assert all(ev["doc_id"] in {"PC200-MAN", "PROC-PURGE", "INC-2024-031"} for ev in body["evidence"])


def test_query_validation_rejects_empty_question(tmp_path):
    client = _build_test_client(tmp_path, [])
    r = client.post("/query", json={"question": "a"})
    assert r.status_code == 422
