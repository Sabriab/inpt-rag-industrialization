"""Session 2 CLI: query the corpus or run the mini baseline benchmark.

Usage:
  uv run python scripts/s02_ask.py "Quelle est la pression max de la pompe PC-200 ?"
  uv run python scripts/s02_ask.py --offline "Quelle est la pression max de la pompe PC-200 ?"
  uv run python scripts/s02_ask.py --eval --offline
"""
from __future__ import annotations

import argparse
import json

from rag_lab.config import Settings
from rag_lab.documents import load_markdown_corpus
from rag_lab.embeddings import E5Encoder, HashEncoder
from rag_lab.engine import RagEngine, build_index
from rag_lab.llm import ExtractiveLLM, GroqClient


def main() -> None:
    p = argparse.ArgumentParser(description="Session 2 minimal RAG CLI")
    p.add_argument("question", nargs="?", help="Question to ask")
    p.add_argument("--eval", action="store_true", help="Run the 16-question baseline")
    p.add_argument("--offline", action="store_true", help="Use ExtractiveLLM (no Groq API call)")
    p.add_argument("--hash-encoder", action="store_true", help="Use HashEncoder (no E5 download)")
    p.add_argument("--strategy", default="section", choices=["section", "fixed"])
    p.add_argument("--chunk-tokens", type=int, default=160)
    p.add_argument("--overlap", type=int, default=0)
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--budget", type=int, default=1200)
    args = p.parse_args()

    s = Settings.from_env()
    docs = load_markdown_corpus(s.corpus_dir)
    encoder = HashEncoder() if args.hash_encoder else E5Encoder(s.cache_dir / "fastembed")
    index = build_index(
        docs, encoder, strategy=args.strategy, max_tokens=args.chunk_tokens, overlap=args.overlap
    )
    llm = ExtractiveLLM() if (args.offline or not s.groq_api_key) else GroqClient(s)
    engine = RagEngine(encoder, index, llm, top_k=args.top_k, context_budget=args.budget)

    if args.eval:
        rows = [json.loads(ln) for ln in s.eval_path.read_text(encoding="utf-8").splitlines()]
        hits_ok = 0
        answerable_n = 0
        for row in rows:
            resp = engine.ask(row["question"])
            retrieved_docs = {h.chunk.doc_id for h in resp.used_hits}
            gold_docs = {g["doc_id"] for g in row["gold"]}
            found = bool(gold_docs and gold_docs.issubset(retrieved_docs))
            if row["answerable"]:
                answerable_n += 1
                hits_ok += int(found)
            print(
                f"{row['id']} [{row['category']:13s}] status={resp.answer.status:16s} "
                f"gold_in_ctx={found!s:5s} cited={resp.cited_chunk_ids}"
            )
        print(f"\nDoc-level Recall@{args.top_k} (answerable): {hits_ok}/{answerable_n}")
        return

    if not args.question:
        p.error("Provide a question or --eval")

    resp = engine.ask(args.question)
    print("=== CONTEXTE RÉCUPÉRÉ ===")
    print(resp.context)
    print("\n=== RÉPONSE ===")
    print(f"Statut  : {resp.answer.status} ({resp.answer.detail})")
    print(f"Réponse : {resp.answer.text}")
    print(f"Sources : {resp.cited_chunk_ids}")
    print(f"Timings : {resp.timings} | Usage : {resp.usage}")


if __name__ == "__main__":
    main()
