"""Session 6 offline tests: migration/rollback pattern and compose/CI config hygiene."""
from pathlib import Path

from qdrant_client import QdrantClient

from rag_lab.embeddings import HashEncoder
from rag_lab.store import HashSparseEncoder, QdrantStore

ROOT = Path(__file__).resolve().parents[1]


def test_versioned_reindex_and_rollback_logic(tmp_path: Path):
    """Demonstrates side-by-side v1 / v2 collections (blue/green index) and instant fallback."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "doc.md").write_text(
        "---\ndoc_id: D1\ntitle: Pompe\nequipment: PC-200\nversion: C\nstatus: active\n---\n\n"
        "## Specs\nPression maximale 16 bar.\n",
        encoding="utf-8",
    )
    client = QdrantClient(":memory:")
    dense, sparse = HashEncoder(), HashSparseEncoder()

    # v1 index (chunk_size=160)
    v1 = QdrantStore(client, "atlas_kb_v1", dense, sparse)
    r1 = v1.sync_directory(corpus, manifest_path=tmp_path / "m_v1.json", max_tokens=160)
    assert len(r1["added"]) == 1 and v1.count() >= 1

    # v2 index built side-by-side without touching v1
    v2 = QdrantStore(client, "atlas_kb_v2", dense, sparse)
    r2 = v2.sync_directory(corpus, manifest_path=tmp_path / "m_v2.json", max_tokens=80)
    assert len(r2["added"]) == 1 and v2.count() >= 1

    # Both collections remain queryable -> instant switch or rollback by collection name/alias
    assert v1.search("pression 16 bar", k=1)
    assert v2.search("pression 16 bar", k=1)


def test_ci_and_docker_files_exist_without_secrets():
    for rel in ["Dockerfile", "compose.yaml", ".dockerignore", ".github/workflows/ci.yml"]:
        content = (ROOT / rel).read_text(encoding="utf-8")
        assert content.strip()
        assert "gsk_" not in content
