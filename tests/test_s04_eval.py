"""Offline unit tests for Session 4 (Recall@K, MRR@K, reranking, generation eval)."""
from __future__ import annotations

from qdrant_client import QdrantClient

from rag_lab.chunking import Chunk
from rag_lab.config import ROOT
from rag_lab.embeddings import HashEncoder
from rag_lab.engine import RagEngine
from rag_lab.evaluate import (
    evaluate_generation,
    evaluate_retrieval,
    load_questions,
    mrr_at_k,
    recall_at_k,
)
from rag_lab.index import Hit
from rag_lab.llm import ExtractiveLLM
from rag_lab.rerank import LexicalOverlapReranker
from rag_lab.store import HashSparseEncoder, QdrantStore


def _hit(doc_id: str, text: str, version: str = "A") -> Hit:
    return Hit(Chunk(f"{doc_id}#000", doc_id, doc_id, version, "S", 0, text), score=0.5)


def test_recall_and_mrr_metrics():
    hits = [_hit("DOC-X", "bruit"), _hit("PC200-MAN", "pression 16 bar", version="C")]
    gold = [{"doc_id": "PC200-MAN", "version": "C", "must_contain": "16 bar"}]

    assert recall_at_k(hits, gold, k=1) == 0.0
    assert recall_at_k(hits, gold, k=2) == 1.0
    assert mrr_at_k(hits, gold, k=2) == 0.5
    # Obsolete version must not match version C gold
    wrong_ver = [_hit("PC200-MAN", "pression 16 bar", version="B")]
    assert recall_at_k(wrong_ver, gold, k=1) == 0.0


def test_lexical_reranker_promotes_relevant_hit():
    hits = [
        _hit("DOC-A", "maintenance generale station"),
        _hit("TB400-MAN", "seuil alarme vibratoire soufflante TB-400 4,5 mm/s"),
    ]
    ranked = LexicalOverlapReranker().rerank("alarme vibratoire TB-400", hits, top_k=1)
    assert len(ranked) == 1
    assert ranked[0].chunk.doc_id == "TB400-MAN"


def test_evaluate_retrieval_and_generation_offline(tmp_path):
    store = QdrantStore(QdrantClient(":memory:"), "eval_kb", HashEncoder(), HashSparseEncoder())
    store.sync_directory(ROOT / "data" / "corpus", tmp_path / "manifest.json", enable_ocr=False)

    questions = load_questions(ROOT / "data" / "eval" / "questions.jsonl", split="dev")
    ret = evaluate_retrieval(questions, lambda q: store.search(q, k=4, mode="hybrid"), k=4)
    assert ret["n_questions"] >= 10
    assert 0.0 <= ret["recall_at_k"] <= 1.0
    assert 0.0 <= ret["mrr_at_k"] <= 1.0

    engine = RagEngine(HashEncoder(), store, ExtractiveLLM(), top_k=4)
    gen = evaluate_generation(questions, engine, max_questions=4)
    assert gen["n_evaluated"] == 4
    assert 0.0 <= gen["citation_valid_rate"] <= 1.0
