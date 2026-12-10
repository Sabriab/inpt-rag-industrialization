"""Offline unit & integration tests for Session 3 (parsing, OCR, Qdrant, manifest sync)."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from rag_lab.config import ROOT
from rag_lab.embeddings import HashEncoder
from rag_lab.ingest import blocks_to_chunks, parse_file
from rag_lab.store import HashSparseEncoder, QdrantStore


def _mem_store() -> QdrantStore:
    return QdrantStore(QdrantClient(":memory:"), "test_kb", HashEncoder(), HashSparseEncoder())


def test_parse_native_pdf_preserves_pages():
    blocks = parse_file(ROOT / "data" / "corpus" / "TB400-MAN.pdf")
    assert len(blocks) == 2
    assert blocks[0].page == 1 and blocks[0].source_type == "pdf"
    assert "4,5 mm/s" in blocks[0].text
    assert blocks[1].page == 2 and "S-04" in blocks[1].text


@pytest.mark.skipif(not shutil.which("tesseract"), reason="tesseract CLI not installed")
def test_parse_scanned_pdf_uses_tesseract_ocr():
    # Without OCR, an image-only PDF yields zero blocks
    assert parse_file(ROOT / "data" / "corpus" / "NT-2024-09-SCAN.pdf", enable_ocr=False) == []
    # With OCR, Tesseract recovers the text
    blocks = parse_file(ROOT / "data" / "corpus" / "NT-2024-09-SCAN.pdf", enable_ocr=True)
    assert len(blocks) == 1
    assert blocks[0].source_type == "pdf_ocr"
    assert "VR-12" in blocks[0].text and "6 mois" in blocks[0].text


def test_parse_docx_keeps_table_intact():
    blocks = parse_file(ROOT / "data" / "corpus" / "PROC-HYDRO.docx")
    chunks = blocks_to_chunks(blocks, max_tokens=160)
    table_chunks = [c for c in chunks if "24 bar (348 psi)" in c.text]
    assert len(table_chunks) == 1
    assert "37,5 bar (544 psi)" in table_chunks[0].text  # entire table kept in one chunk


def test_obsolete_revision_filtered_by_default():
    store = _mem_store()
    store.ensure_collection()
    for name in ("PC200-MAN.md", "PC200-MAN-revB.md"):
        chunks = blocks_to_chunks(parse_file(ROOT / "data" / "corpus" / name))
        store.upsert(chunks)

    active_hits = store.search("graissage paliers PC-200", k=5, mode="hybrid", active_only=True)
    assert active_hits
    assert all(h.chunk.status == "active" for h in active_hits)
    assert all("GR-LI1" not in h.chunk.text for h in active_hits)

    all_hits = store.search("graissage paliers GR-LI1", k=5, mode="sparse", active_only=False)
    assert any(h.chunk.status == "obsolete" for h in all_hits)


def test_incremental_sync_noop_update_delete_and_model_guard(tmp_path: Path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    f1 = corpus / "DOC-1.md"
    f1.write_text("---\ndoc_id: DOC-1\ntitle: Doc 1\nversion: A\n---\n## Info\nValeur initiale 10 bar.\n")
    manifest = tmp_path / "manifest.json"
    store = _mem_store()

    # 1. First run adds DOC-1
    r1 = store.sync_directory(corpus, manifest)
    assert r1["added"] == ["DOC-1.md"] and store.count() == 1

    # 2. Second run unchanged -> no-op, no duplicate points
    r2 = store.sync_directory(corpus, manifest)
    assert r2["unchanged"] == ["DOC-1.md"] and r2["added"] == [] and store.count() == 1

    # 3. Modify DOC-1 -> old text gone, new text indexed
    f1.write_text("---\ndoc_id: DOC-1\ntitle: Doc 1\nversion: B\n---\n## Info\nNouvelle valeur 99 bar.\n")
    r3 = store.sync_directory(corpus, manifest)
    assert r3["updated"] == ["DOC-1.md"] and store.count() == 1
    hits = store.search("99 bar", k=3, mode="sparse")
    assert len(hits) == 1 and "99 bar" in hits[0].chunk.text
    assert store.search("initiale", k=3, mode="sparse") == []

    # 4. Changing chunk_tokens without recreate raises ValueError
    with pytest.raises(ValueError, match="recreate=True"):
        store.sync_directory(corpus, manifest, max_tokens=80)

    # 5. Delete DOC-1 -> stale chunks removed
    f1.unlink()
    r4 = store.sync_directory(corpus, manifest)
    assert r4["deleted"] == ["DOC-1.md"] and store.count() == 0
