"""Heterogeneous document ingestion: Markdown, native PDF, scanned PDF (Tesseract OCR), Word (.docx).

Every format is normalized into Block objects with explicit provenance before chunking.
Structured tables in CSV/Excel are intentionally NOT ingested here (handled via DuckDB in Session 7).
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from rag_lab.chunking import Chunk, pack_units, split_sections
from rag_lab.documents import parse_front_matter

SUPPORTED_EXTS = {".md", ".txt", ".pdf", ".docx"}


@dataclass(frozen=True)
class Block:
    doc_id: str
    title: str
    version: str
    status: str
    equipment: str
    section: str
    page: int | None
    text: str
    source_path: str
    source_type: str


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ocr_png_bytes(png_bytes: bytes, lang: str = "fra+eng") -> str:
    """Run local Tesseract CLI on an image. Returns empty string if tesseract is unavailable."""
    if not shutil.which("tesseract"):
        return ""
    proc = subprocess.run(
        ["tesseract", "stdin", "stdout", "-l", lang, "--psm", "6"],
        input=png_bytes,
        capture_output=True,
        check=False,
    )
    return proc.stdout.decode("utf-8", errors="ignore").strip()


def _parse_markdown(path: Path) -> list[Block]:
    meta, body = parse_front_matter(path.read_text(encoding="utf-8"))
    doc_id = meta.get("doc_id", path.stem)
    title = meta.get("title", path.stem)
    version = meta.get("version", "A")
    status = meta.get("status", "active")
    equipment = meta.get("equipment", "")
    return [
        Block(doc_id, title, version, status, equipment, sec, None, txt, path.name, "md")
        for sec, txt in split_sections(body)
    ]


def _parse_pdf(path: Path, enable_ocr: bool = True) -> list[Block]:
    """Extract text page by page with PyMuPDF; fall back to Tesseract OCR on scanned pages."""
    import pymupdf

    # <SOLUTION: open PDF, iterate pages; if get_text().strip() is short and enable_ocr, render PNG and OCR>
    blocks: list[Block] = []
    with pymupdf.open(path) as doc:
        meta = doc.metadata or {}
        title = meta.get("title") or path.stem
        equipment = meta.get("subject") or ""
        doc_id = path.stem
        for idx, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            source_type = "pdf"
            if len(text) < 25 and enable_ocr:
                pix = page.get_pixmap(dpi=200)
                text = ocr_png_bytes(pix.tobytes("png"))
                source_type = "pdf_ocr"
            if text:
                blocks.append(
                    Block(
                        doc_id=doc_id,
                        title=title,
                        version="A",
                        status="active",
                        equipment=equipment,
                        section=f"Page {idx}",
                        page=idx,
                        text=text,
                        source_path=path.name,
                        source_type=source_type,
                    )
                )
    return blocks
    # </SOLUTION>


def _parse_docx(path: Path) -> list[Block]:
    """Extract headings, paragraphs, and tables (as Markdown tables) from a Word document."""
    import docx

    doc = docx.Document(str(path))
    title = path.stem
    section = "Introduction"
    blocks: list[Block] = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            blocks.append(
                Block(path.stem, title, "A", "active", "", section, None, "\n".join(buf), path.name, "docx")
            )
            buf.clear()

    # Walk body elements in document order so tables stay attached to their heading.
    for child in doc.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            para = docx.text.paragraph.Paragraph(child, doc)
            txt = para.text.strip()
            if not txt:
                continue
            style = (para.style.name or "").lower()
            if "heading 1" in style:
                title = txt
            elif "heading" in style:
                flush()
                section = txt
            else:
                buf.append(txt)
        elif tag == "tbl":
            tbl = docx.table.Table(child, doc)
            rows = [[c.text.strip().replace("\n", " ") for c in r.cells] for r in tbl.rows]
            if rows:
                md_lines = ["| " + " | ".join(rows[0]) + " |", "| " + " | ".join(["---"] * len(rows[0])) + " |"]
                md_lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
                buf.append("\n".join(md_lines))
    flush()
    return blocks


def parse_file(path: Path, enable_ocr: bool = True) -> list[Block]:
    ext = path.suffix.lower()
    if ext in (".md", ".txt"):
        return _parse_markdown(path)
    if ext == ".pdf":
        return _parse_pdf(path, enable_ocr=enable_ocr)
    if ext == ".docx":
        return _parse_docx(path)
    return []


def blocks_to_chunks(blocks: list[Block], max_tokens: int = 160, overlap: int = 0) -> list[Chunk]:
    """Convert normalized blocks into citable Chunks with stable IDs per file."""
    chunks: list[Chunk] = []
    pos = 0
    for b in blocks:
        lines = [ln for ln in b.text.splitlines() if ln.strip()]
        # Keep Markdown tables intact when possible; otherwise pack by lines.
        windows = [b.text] if any(ln.startswith("|") for ln in lines) else pack_units(lines, max_tokens, overlap)
        for win in windows:
            # Include version suffix when obsolete so rev B never collides with rev C's chunk_id.
            id_base = b.doc_id if b.status == "active" else f"{b.doc_id}-rev{b.version}"
            chunks.append(
                Chunk(
                    chunk_id=f"{id_base}#{pos:03d}",
                    doc_id=b.doc_id,
                    title=b.title,
                    version=b.version,
                    section=b.section,
                    position=pos,
                    text=win,
                    status=b.status,
                    equipment=b.equipment,
                    page=b.page,
                    source_path=b.source_path,
                    source_type=b.source_type,
                )
            )
            pos += 1
    return chunks


def discover_files(directory: Path) -> list[Path]:
    return sorted(p for p in Path(directory).iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS)
