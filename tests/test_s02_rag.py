"""Offline unit & integration tests for Session 2 (no network, no API keys)."""
from __future__ import annotations

import json

from rag_lab.answer import parse_answer
from rag_lab.chunking import chunk_document
from rag_lab.config import ROOT
from rag_lab.documents import load_markdown_corpus
from rag_lab.embeddings import HashEncoder
from rag_lab.engine import RagEngine, build_index
from rag_lab.llm import ExtractiveLLM, LLMError, ScriptedLLM
from rag_lab.prompt import build_context


def test_load_corpus_has_expected_docs_and_metadata():
    docs = load_markdown_corpus(ROOT / "data" / "corpus")
    assert len(docs) >= 10
    ids = {d.doc_id for d in docs}
    assert {"PC200-MAN", "AC55-DS", "PROC-CONS", "VR12-MAN-EN"}.issubset(ids)
    assert all(d.title and d.version and d.text for d in docs)


def test_chunking_preserves_provenance_and_respects_strategy():
    docs = load_markdown_corpus(ROOT / "data" / "corpus")
    pc200 = next(d for d in docs if d.doc_id == "PC200-MAN")

    sec_chunks = chunk_document(pc200, strategy="section", max_tokens=160)
    fix_chunks = chunk_document(pc200, strategy="fixed", max_tokens=60, overlap=10)

    assert len(sec_chunks) >= 4
    assert all(c.doc_id == "PC200-MAN" and c.version == "C" for c in sec_chunks)
    assert sec_chunks[0].chunk_id == "PC200-MAN#000"
    assert len(fix_chunks) > len(sec_chunks)
    assert all(c.section == "-" for c in fix_chunks)


def test_build_context_enforces_token_budget():
    docs = load_markdown_corpus(ROOT / "data" / "corpus")
    encoder = HashEncoder()
    index = build_index(docs, encoder, strategy="section", max_tokens=160)
    hits = index.search(encoder.encode_queries(["pompe PC-200 pression"])[0], k=6)

    ctx_small, used_small = build_context(hits, token_budget=120)
    _ctx_large, used_large = build_context(hits, token_budget=2000)

    assert 1 <= len(used_small) < len(used_large)
    assert "[1]" in ctx_small


def test_parse_answer_validates_citations_and_abstention():
    ok = parse_answer('{"answer": "16 bar", "sources": [1], "insufficient_evidence": false}', 3)
    assert ok.status == "answered" and ok.sources == [1]

    abstain = parse_answer('{"answer": "", "sources": [], "insufficient_evidence": true}', 3)
    assert abstain.status == "abstained"

    bad_id = parse_answer('{"answer": "16 bar", "sources": [5], "insufficient_evidence": false}', 3)
    assert bad_id.status == "invalid_citation"

    no_src = parse_answer('{"answer": "16 bar", "sources": [], "insufficient_evidence": false}', 3)
    assert no_src.status == "invalid_citation"

    bad_json = parse_answer("La pression est 16 bar.", 3)
    assert bad_json.status == "parse_error"


def test_engine_end_to_end_with_scripted_and_extractive_llm():
    docs = load_markdown_corpus(ROOT / "data" / "corpus")
    encoder = HashEncoder()
    index = build_index(docs, encoder, strategy="section", max_tokens=160)

    scripted = ScriptedLLM(
        json.dumps({"answer": "La pression max est 16 bar.", "sources": [1], "insufficient_evidence": False})
    )
    engine = RagEngine(encoder, index, scripted, top_k=3, context_budget=800)
    resp = engine.ask("Quelle est la pression maximale au refoulement de la pompe PC-200 ?")

    assert resp.answer.status == "answered"
    assert len(resp.cited_chunk_ids) == 1
    assert resp.cited_chunk_ids[0] == resp.used_hits[0].chunk.chunk_id
    assert "retrieve_s" in resp.timings and "generate_s" in resp.timings

    offline_engine = RagEngine(encoder, index, ExtractiveLLM(), top_k=4, context_budget=1000)
    r_ans = offline_engine.ask("Quelle est la pression maximale au refoulement de la pompe PC-200 ?")
    assert r_ans.answer.status == "answered"
    assert "16 bar" in r_ans.answer.text

    r_unans = offline_engine.ask("Quel est le prix du billet de train pour Rabat ?")
    assert r_unans.answer.status == "abstained"


def test_engine_handles_llm_error_gracefully():
    class FailingLLM:
        def chat(self, messages):
            raise LLMError("timeout", "> 30s")

    docs = load_markdown_corpus(ROOT / "data" / "corpus")
    encoder = HashEncoder()
    index = build_index(docs, encoder)
    resp = RagEngine(encoder, index, FailingLLM()).ask("Test")
    assert resp.answer.status == "llm_error"
    assert resp.answer.detail == "timeout"


def test_eval_questions_are_consistent_with_corpus():
    corpus_dir = ROOT / "data" / "corpus"
    lines = (ROOT / "data" / "eval" / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) >= 15
    for line in lines:
        item = json.loads(line)
        assert {"id", "question", "category", "answerable", "gold", "split"}.issubset(item)
        for g in item["gold"]:
            matches = list(corpus_dir.glob(f"{g['doc_id']}.*"))
            assert matches, f"No corpus file found for {g['doc_id']}"
