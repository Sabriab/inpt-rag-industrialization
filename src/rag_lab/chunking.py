"""Source-aware chunking: every chunk keeps its document, section and version."""
from __future__ import annotations

import re
from dataclasses import dataclass

from rag_lab.documents import Document
from rag_lab.tokens import count_tokens


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # e.g. "PC200-MAN#003": stable, human readable, citable
    doc_id: str
    title: str
    version: str
    section: str
    position: int
    text: str
    status: str = "active"
    equipment: str = ""
    page: int | None = None
    source_path: str = ""
    source_type: str = "md"

    @property
    def embed_text(self) -> str:
        """What is encoded: the text plus its context (title and section)."""
        return f"{self.title} — {self.section}\n{self.text}"

    def to_payload(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "title": self.title,
            "version": self.version,
            "section": self.section,
            "position": self.position,
            "text": self.text,
            "status": self.status,
            "equipment": self.equipment,
            "page": self.page,
            "source_path": self.source_path,
            "source_type": self.source_type,
        }

    @classmethod
    def from_payload(cls, p: dict) -> Chunk:
        return cls(
            chunk_id=p["chunk_id"],
            doc_id=p["doc_id"],
            title=p.get("title", ""),
            version=p.get("version", "?"),
            section=p.get("section", "-"),
            position=int(p.get("position", 0)),
            text=p["text"],
            status=p.get("status", "active"),
            equipment=p.get("equipment", ""),
            page=p.get("page"),
            source_path=p.get("source_path", ""),
            source_type=p.get("source_type", "md"),
        )


def split_sections(body: str) -> list[tuple[str, str]]:
    """Return (section_title, section_text) pairs from ``##`` headings."""
    sections, current_title, lines = [], "Introduction", []
    for line in body.splitlines():
        if line.startswith("## "):
            if "".join(lines).strip():
                sections.append((current_title, "\n".join(lines).strip()))
            current_title, lines = line[3:].strip(), []
        elif line.startswith("# "):
            continue
        else:
            lines.append(line)
    if "".join(lines).strip():
        sections.append((current_title, "\n".join(lines).strip()))
    return sections


def pack_units(units: list[str], max_tokens: int, overlap: int = 0, sep: str = "\n") -> list[str]:
    """Greedily group units (lines or words) into windows of at most ``max_tokens`` tokens.

    ``overlap`` is a number of trailing *units* repeated at the start of the next window.
    """
    # <SOLUTION: accumulate units until max_tokens is exceeded, emit a window, restart with the last `overlap` units>
    windows, current = [], []
    for unit in units:
        candidate = current + [unit]
        if current and count_tokens(sep.join(candidate)) > max_tokens:
            windows.append(sep.join(current))
            current = current[-overlap:] if overlap else []
        current.append(unit)
    if current:
        windows.append(sep.join(current))
    return windows
    # </SOLUTION>


def chunk_document(doc: Document, strategy: str = "section", max_tokens: int = 160,
                   overlap: int = 0) -> list[Chunk]:
    """strategy='fixed': sliding window over words, blind to structure.
    strategy='section': one chunk per section, packed by lines if a section is too long."""
    # <SOLUTION: 'fixed' -> pack_units(words, sep=' ') with section='-'; 'section' -> per section, pack_units(lines)>
    pieces: list[tuple[str, str]] = []
    if strategy == "fixed":
        flat = re.sub(r"\s+", " ", re.sub(r"^#+ .*$", "", doc.text, flags=re.MULTILINE)).strip()
        pieces = [("-", w) for w in pack_units(flat.split(" "), max_tokens, overlap, sep=" ")]
    elif strategy == "section":
        for title, text in split_sections(doc.text):
            lines = [ln for ln in text.splitlines() if ln.strip()]
            pieces += [(title, w) for w in pack_units(lines, max_tokens, overlap)]
    else:
        raise ValueError(f"unknown strategy {strategy!r}")
    return [
        Chunk(f"{doc.doc_id}#{i:03d}", doc.doc_id, doc.title, doc.version, sec, i, txt)
        for i, (sec, txt) in enumerate(pieces)
    ]
    # </SOLUTION>


def chunk_corpus(docs: list[Document], **kwargs) -> list[Chunk]:
    return [c for d in docs for c in chunk_document(d, **kwargs)]
