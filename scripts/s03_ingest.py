"""Session 3 CLI: ingest heterogeneous documents into persistent Qdrant & run filtered searches.

Examples:
  uv run python scripts/s03_ingest.py
  uv run python scripts/s03_ingest.py --recreate
  uv run python scripts/s03_ingest.py --query "seuil alarme vibratoire TB-400"
  uv run python scripts/s03_ingest.py --query "graissage PC-200" --include-obsolete
"""
from __future__ import annotations

import argparse

from rag_lab.config import Settings
from rag_lab.embeddings import E5Encoder, HashEncoder
from rag_lab.store import BM25Encoder, HashSparseEncoder, QdrantStore


def main() -> None:
    p = argparse.ArgumentParser(description="Session 3 heterogeneous ingestion into Qdrant")
    p.add_argument("--recreate", action="store_true", help="Drop and rebuild the collection")
    p.add_argument("--no-ocr", action="store_true", help="Disable Tesseract OCR on scanned PDFs")
    p.add_argument("--hash-encoder", action="store_true", help="Offline hash encoders (fast smoke check)")
    p.add_argument("--query", help="Run a search query right after ingestion")
    p.add_argument("--mode", default="hybrid", choices=["dense", "sparse", "hybrid"])
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--include-obsolete", action="store_true", help="Do not filter out obsolete revisions")
    p.add_argument("--equipment", default=None, help="Optional equipment metadata filter (e.g. PC-200)")
    args = p.parse_args()

    s = Settings.from_env()
    dense = HashEncoder() if args.hash_encoder else E5Encoder(s.cache_dir / "fastembed")
    sparse = HashSparseEncoder() if args.hash_encoder else BM25Encoder(s.cache_dir / "fastembed")
    store = QdrantStore.from_settings(s, dense, sparse)

    manifest_path = s.cache_dir / "ingest_manifest.json"
    if not args.query or args.recreate:
        report = store.sync_directory(
            s.corpus_dir,
            manifest_path=manifest_path,
            max_tokens=s.chunk_tokens,
            overlap=s.chunk_overlap,
            recreate=args.recreate,
            enable_ocr=not args.no_ocr,
        )
        print("Sync report:", report)
        print(f"Total points in Qdrant ({s.qdrant_collection}): {store.count()}")

    if args.query:
        hits = store.search(
            args.query,
            k=args.top_k,
            mode=args.mode,
            active_only=not args.include_obsolete,
            equipment=args.equipment,
        )
        for i, h in enumerate(hits, start=1):
            c = h.chunk
            page_info = f" p.{c.page}" if c.page else ""
            print(
                f"[{i}] score={h.score:.4f} | {c.chunk_id} ({c.source_type}{page_info}, "
                f"rev {c.version}, {c.status}) | {c.section}"
            )
            print("    " + c.text.splitlines()[0][:110])


if __name__ == "__main__":
    main()
