"""Session 4 benchmark: compare dense, sparse (BM25), hybrid (RRF), and hybrid + rerank.

Usage:
  uv run python scripts/s04_benchmark.py
  uv run python scripts/s04_benchmark.py --no-rerank --check-thresholds
  uv run python scripts/s04_benchmark.py --with-generation --max-gen 6 --offline
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from qdrant_client import QdrantClient

from rag_lab.config import ROOT, Settings
from rag_lab.embeddings import E5Encoder, HashEncoder
from rag_lab.engine import RagEngine
from rag_lab.evaluate import evaluate_generation, evaluate_retrieval, load_questions
from rag_lab.llm import ExtractiveLLM, GroqClient
from rag_lab.rerank import CrossEncoderReranker
from rag_lab.store import BM25Encoder, HashSparseEncoder, QdrantStore


def main() -> None:
    p = argparse.ArgumentParser(description="Session 4 retrieval & generation benchmark")
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--candidates", type=int, default=12, help="Candidates fetched before reranking")
    p.add_argument("--split", default=None, choices=[None, "dev", "heldout"])
    p.add_argument("--no-rerank", action="store_true", help="Skip cross-encoder reranker")
    p.add_argument("--hash-encoder", action="store_true", help="Offline hash encoders (CI smoke)")
    p.add_argument("--with-generation", action="store_true", help="Also run bounded generation eval")
    p.add_argument("--max-gen", type=int, default=6, help="Cap generation calls (Groq quota guardrail)")
    p.add_argument("--offline", action="store_true", help="Use ExtractiveLLM for generation eval")
    p.add_argument("--out", default=str(ROOT / "artifacts" / "benchmark_s04.csv"))
    p.add_argument("--check-thresholds", action="store_true", help="Fail with exit 1 if hybrid Recall@k < 0.85")
    args = p.parse_args()

    s = Settings.from_env()
    questions = load_questions(s.eval_path, split=args.split)

    dense = HashEncoder() if args.hash_encoder else E5Encoder(s.cache_dir / "fastembed")
    sparse = HashSparseEncoder() if args.hash_encoder else BM25Encoder(s.cache_dir / "fastembed")
    if args.hash_encoder:
        store = QdrantStore(QdrantClient(":memory:"), "ci_smoke", dense, sparse)
        store.sync_directory(s.corpus_dir, s.cache_dir / "ci_smoke_manifest.json", recreate=True)
    else:
        store = QdrantStore.from_settings(s, dense, sparse)
        if not store.client.collection_exists(s.qdrant_collection) or store.count() == 0:
            store.sync_directory(s.corpus_dir, s.cache_dir / "ingest_manifest.json", recreate=True)

    configs: list[tuple[str, object]] = [
        ("dense", lambda q: store.search(q, k=args.k, mode="dense")),
        ("sparse_bm25", lambda q: store.search(q, k=args.k, mode="sparse")),
        ("hybrid_rrf", lambda q: store.search(q, k=args.k, mode="hybrid")),
    ]
    if not args.no_rerank and not args.hash_encoder:
        reranker = CrossEncoderReranker(cache_dir=s.cache_dir / "fastembed")
        configs.append(
            (
                f"hybrid+rerank({args.candidates})",
                lambda q: reranker.rerank(q, store.search(q, k=args.candidates, mode="hybrid"), top_k=args.k),
            )
        )

    rows = []
    print(f"{'Config':24s} | {'Recall@'+str(args.k):9s} | {'MRR@'+str(args.k):7s} | {'Lat (ms)':8s} | Missed")
    print("-" * 82)
    for name, fn in configs:
        res = evaluate_retrieval(questions, fn, k=args.k)
        rows.append({"config": name, **res})
        print(
            f"{name:24s} | {res['recall_at_k']:9.3f} | {res['mrr_at_k']:7.3f} | "
            f"{res['mean_latency_ms']:8.1f} | {res['missed']}"
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["config", "n_questions", "recall_at_k", "mrr_at_k", "mean_latency_ms", "missed"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved report -> {out_path}")

    if args.with_generation:
        llm = ExtractiveLLM() if (args.offline or not s.groq_api_key) else GroqClient(s)
        engine = RagEngine(dense, store, llm, top_k=args.k, context_budget=s.context_token_budget)
        gen = evaluate_generation(questions, engine, max_questions=args.max_gen)
        print("Generation eval:", gen)

    if args.check_thresholds:
        hybrid_row = next(r for r in rows if r["config"] == "hybrid_rrf")
        if hybrid_row["recall_at_k"] < 0.85:
            print(f"THRESHOLD FAILED: hybrid Recall@{args.k} = {hybrid_row['recall_at_k']} < 0.85", file=sys.stderr)
            sys.exit(1)
        print(f"THRESHOLD OK: hybrid Recall@{args.k} = {hybrid_row['recall_at_k']} >= 0.85")


if __name__ == "__main__":
    main()
