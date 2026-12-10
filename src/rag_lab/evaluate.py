"""Deterministic retrieval evaluation (Recall@K, MRR@K) and bounded generation evaluation.

No API calls are required for retrieval metrics.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

from rag_lab.engine import RagEngine
from rag_lab.index import Hit


def load_questions(path: Path, split: str | None = None) -> list[dict]:
    rows = [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    if split:
        rows = [r for r in rows if r.get("split") == split]
    return rows


def evidence_matched(hit: Hit, gold_item: dict) -> bool:
    c = hit.chunk
    if c.doc_id != gold_item["doc_id"]:
        return False
    if "version" in gold_item and c.version != gold_item["version"]:
        return False
    return gold_item["must_contain"].lower() in c.text.lower()


def recall_at_k(hits: list[Hit], gold: list[dict], k: int) -> float:
    """1.0 if ALL required gold evidence items appear in hits[:k], else fraction found."""
    # <SOLUTION: count how many gold items are matched by at least one hit in hits[:k]>
    if not gold:
        return 1.0
    top = hits[:k]
    found = sum(1 for g in gold if any(evidence_matched(h, g) for h in top))
    return found / len(gold)
    # </SOLUTION>


def mrr_at_k(hits: list[Hit], gold: list[dict], k: int) -> float:
    """Reciprocal rank (1 / rank) of the first hit matching any gold item in hits[:k], else 0.0."""
    # <SOLUTION: scan hits[:k] with 1-based rank, return 1/rank on first match>
    for rank, h in enumerate(hits[:k], start=1):
        if any(evidence_matched(h, g) for g in gold):
            return 1.0 / rank
    return 0.0
    # </SOLUTION>


def evaluate_retrieval(
    questions: list[dict],
    search_fn: Callable[[str], list[Hit]],
    k: int = 4,
) -> dict:
    """Run retrieval metrics on all answerable questions without calling any LLM."""
    recalls, mrrs, latencies_ms, missed = [], [], [], []
    for q in questions:
        if not q.get("answerable", True):
            continue
        t0 = time.perf_counter()
        hits = search_fn(q["question"])
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        rec = recall_at_k(hits, q["gold"], k)
        mrr = mrr_at_k(hits, q["gold"], k)
        recalls.append(rec)
        mrrs.append(mrr)
        if rec < 1.0:
            missed.append(q["id"])
    n = max(len(recalls), 1)
    return {
        "n_questions": len(recalls),
        "recall_at_k": round(sum(recalls) / n, 4),
        "mrr_at_k": round(sum(mrrs) / n, 4),
        "mean_latency_ms": round(sum(latencies_ms) / n, 1),
        "missed": missed,
    }


def evaluate_generation(
    questions: list[dict],
    engine: RagEngine,
    max_questions: int | None = None,
) -> dict:
    """Bounded end-to-end generation check: citation validity, abstention, keyword containment, tokens."""
    subset = questions[:max_questions] if max_questions else questions
    valid_citations, abstention_ok, abstention_n = 0, 0, 0
    answer_ok, answer_n = 0, 0
    prompt_tokens, completion_tokens = 0, 0
    latencies_ms = []

    for q in subset:
        t0 = time.perf_counter()
        resp = engine.ask(q["question"])
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        prompt_tokens += resp.usage.get("prompt_tokens", 0)
        completion_tokens += resp.usage.get("completion_tokens", 0)

        if resp.answer.status in ("answered", "abstained"):
            valid_citations += 1

        if q["answerable"]:
            answer_n += 1
            text_l = resp.answer.text.lower()
            expected = q.get("answer_contains", [])
            if resp.answer.status == "answered" and all(kw.lower() in text_l for kw in expected):
                answer_ok += 1
        else:
            abstention_n += 1
            if resp.answer.status == "abstained":
                abstention_ok += 1

    n = max(len(subset), 1)
    return {
        "n_evaluated": len(subset),
        "citation_valid_rate": round(valid_citations / n, 4),
        "answer_match_rate": round(answer_ok / max(answer_n, 1), 4),
        "abstention_rate": round(abstention_ok / max(abstention_n, 1), 4),
        "mean_latency_ms": round(sum(latencies_ms) / n, 1),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }
