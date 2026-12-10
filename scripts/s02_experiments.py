"""Session 2 experiments: measure how chunking, overlap, top-k, and distractors break a RAG.

Run:
  uv run python scripts/s02_experiments.py
"""
from __future__ import annotations

import json

from rag_lab.config import Settings
from rag_lab.documents import load_markdown_corpus
from rag_lab.embeddings import E5Encoder
from rag_lab.engine import build_index
from rag_lab.tokens import count_tokens


def evidence_recall(index, encoder, questions, k: int) -> tuple[int, int, list[str]]:
    """Return (found, total_answerable, missed_ids) requiring all gold (doc_id, must_contain) in top-k."""
    found, total, missed = 0, 0, []
    for q in questions:
        if not q["answerable"]:
            continue
        total += 1
        hits = index.search(encoder.encode_queries([q["question"]])[0], k=k)
        ok = all(
            any(h.chunk.doc_id == g["doc_id"] and g["must_contain"] in h.chunk.text for h in hits)
            for g in q["gold"]
        )
        if ok:
            found += 1
        else:
            missed.append(q["id"])
    return found, total, missed


def main() -> None:
    s = Settings.from_env()
    docs = load_markdown_corpus(s.corpus_dir)
    questions = [json.loads(ln) for ln in s.eval_path.read_text(encoding="utf-8").splitlines()]
    encoder = E5Encoder(s.cache_dir / "fastembed")

    full_corpus_tokens = sum(count_tokens(d.text) for d in docs)
    print(f"Corpus : {len(docs)} documents, ~{full_corpus_tokens} tokens au total.\n")

    configs = [
        ("fixed-30-ov0", {"strategy": "fixed", "max_tokens": 30, "overlap": 0}, 3),
        ("fixed-60-ov0", {"strategy": "fixed", "max_tokens": 60, "overlap": 0}, 3),
        ("fixed-60-ov15", {"strategy": "fixed", "max_tokens": 60, "overlap": 15}, 3),
        ("section-160", {"strategy": "section", "max_tokens": 160, "overlap": 0}, 3),
        ("section-160-k5", {"strategy": "section", "max_tokens": 160, "overlap": 0}, 5),
    ]
    print(f"{'Config':16s} | {'Chunks':6s} | {'Recall@k (evidence)':20s} | Manquées")
    print("-" * 72)
    for name, cfg, k in configs:
        idx = build_index(docs, encoder, **cfg)
        found, total, missed = evidence_recall(idx, encoder, questions, k=k)
        print(f"{name:16s} | {len(idx.chunks):6d} | {found:2d}/{total:2d} ({found/total:5.1%})         | {missed}")


if __name__ == "__main__":
    main()
