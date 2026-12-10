"""Load source documents with their metadata (the provenance starts here)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    version: str
    date: str
    lang: str
    equipment: str
    text: str
    source_path: str
    status: str = "active"


def parse_front_matter(raw: str) -> tuple[dict[str, str], str]:
    """Split a ``---`` delimited ``key: value`` header from the Markdown body."""
    if not raw.startswith("---"):
        return {}, raw
    _, header, body = raw.split("---", 2)
    meta = {}
    for line in header.strip().splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    return meta, body.strip()


def load_markdown_corpus(directory: Path, active_only: bool = True) -> list[Document]:
    docs = []
    for path in sorted(Path(directory).glob("*.md")):
        meta, body = parse_front_matter(path.read_text(encoding="utf-8"))
        status = meta.get("status", "active")
        if active_only and status != "active":
            continue
        docs.append(
            Document(
                doc_id=meta["doc_id"],
                title=meta.get("title", path.stem),
                version=meta.get("version", "?"),
                date=meta.get("date", ""),
                lang=meta.get("lang", "fr"),
                equipment=meta.get("equipment", ""),
                text=body,
                source_path=path.name,
                status=status,
            )
        )
    return docs
