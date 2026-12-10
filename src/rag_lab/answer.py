"""Parse and validate what the model returned. Never trust a citation you have not checked."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

# status values: answered | abstained | invalid_citation | parse_error


@dataclass
class ParsedAnswer:
    text: str = ""
    sources: list[int] = field(default_factory=list)
    insufficient: bool = False
    status: str = "answered"
    detail: str = ""


def extract_json(raw: str) -> dict | None:
    """Tolerate code fences or prose around the JSON object."""
    for candidate in (raw, *re.findall(r"\{.*\}", raw, re.DOTALL)):
        try:
            data = json.loads(candidate)
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            continue
    return None


def parse_answer(raw: str, n_evidence: int) -> ParsedAnswer:
    """Turn raw model output into a validated answer.

    Rules: unparsable -> parse_error; insufficient_evidence=true -> abstained;
    a cited number outside 1..n_evidence, or no citation at all -> invalid_citation.
    """
    # <SOLUTION: extract_json, then check insufficient flag, then every cited number in 1..n_evidence>
    data = extract_json(raw)
    if data is None or "answer" not in data:
        return ParsedAnswer(status="parse_error", detail=raw[:200])
    sources = [s for s in data.get("sources", []) if isinstance(s, int)]
    parsed = ParsedAnswer(text=str(data["answer"]), sources=sources,
                          insufficient=bool(data.get("insufficient_evidence", False)))
    if parsed.insufficient:
        parsed.status = "abstained"
    elif not sources:
        parsed.status, parsed.detail = "invalid_citation", "answer without any source"
    elif any(not 1 <= s <= n_evidence for s in sources):
        parsed.status, parsed.detail = "invalid_citation", f"cited {sources}, evidence 1..{n_evidence}"
    return parsed
    # </SOLUTION>
