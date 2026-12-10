"""Session 6 — Zero-downtime collection migration & instant rollback via Qdrant aliases.

Pattern:
  1. Build a new versioned collection (e.g. `atlas_kb_v2`) with new chunking / model params.
  2. Validate that the new collection passes retrieval checks.
  3. Atomically switch the stable alias (`atlas_kb`) to `atlas_kb_v2`.
  4. If production degrades, rollback instantaneously to `atlas_kb_v1` without re-indexing.

Usage:
  uv run python scripts/s06_migrate.py --target atlas_kb_v2 --chunk-size 160
  uv run python scripts/s06_migrate.py --rollback atlas_kb_v1
"""
from __future__ import annotations

import argparse
from pathlib import Path

from qdrant_client import QdrantClient, models

from rag_lab.config import Settings
from rag_lab.embeddings import E5Encoder
from rag_lab.store import BM25Encoder, QdrantStore


def switch_alias(client: QdrantClient, alias: str, target_collection: str) -> None:
    """Atomically point `alias` to `target_collection` (creating or replacing it)."""
    existing = {a.alias_name for a in client.get_aliases().aliases}
    actions: list = []
    if alias in existing:
        actions.append(models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=alias)))
    actions.append(
        models.CreateAliasOperation(
            create_alias=models.CreateAlias(collection_name=target_collection, alias_name=alias)
        )
    )
    client.update_collection_aliases(change_aliases_operations=actions)


def resolve_alias(client: QdrantClient, alias: str) -> str | None:
    for a in client.get_aliases().aliases:
        if a.alias_name == alias:
            return a.collection_name
    return None


def main() -> None:
    p = argparse.ArgumentParser(description="Migrate or rollback a Qdrant collection via alias")
    p.add_argument("--alias", default="atlas_kb")
    p.add_argument("--target", help="New versioned collection name to build and switch to (e.g. atlas_kb_v2)")
    p.add_argument("--rollback", help="Existing collection name to restore immediately")
    p.add_argument("--chunk-size", type=int, default=160)
    p.add_argument("--corpus", type=Path, default=Path("data/corpus"))
    args = p.parse_args()

    s = Settings.from_env()
    if not s.qdrant_url:
        raise SystemExit("Alias migration requires Qdrant Server (set QDRANT_URL=http://localhost:6333).")

    client = QdrantClient(url=s.qdrant_url, api_key=s.qdrant_api_key)

    if args.rollback:
        switch_alias(client, args.alias, args.rollback)
        print(f"Rollback complete: alias '{args.alias}' -> '{resolve_alias(client, args.alias)}'")
        return

    if not args.target:
        current = resolve_alias(client, args.alias)
        print(f"Alias '{args.alias}' currently points to: {current}")
        return

    dense = E5Encoder(s.cache_dir / "fastembed")
    sparse = BM25Encoder(s.cache_dir / "fastembed")
    store = QdrantStore(client, args.target, dense, sparse)
    store.ensure_collection(recreate=True)
    store.sync_directory(
        args.corpus,
        manifest_path=Path(f".qdrant_manifest_{args.target}.json"),
        max_tokens=args.chunk_size,
    )
    points = store.count()
    if points == 0:
        raise SystemExit("Validation failed: 0 points indexed. Alias NOT switched.")

    switch_alias(client, args.alias, args.target)
    print(f"Migrated: '{args.target}' ({points} pts) | alias '{args.alias}' -> '{args.target}'")


if __name__ == "__main__":
    main()
