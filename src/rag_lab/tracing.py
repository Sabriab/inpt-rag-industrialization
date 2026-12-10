"""Lightweight structured JSONL tracing + optional Langfuse Cloud export (with secret redaction)."""
from __future__ import annotations

import json
import os
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

_SECRET_RE = re.compile(r"(gsk_[A-Za-z0-9_-]{10,}|sk-[A-Za-z0-9_-]{10,}|Bearer\s+\S+)")


def redact_secrets(text: str) -> str:
    return _SECRET_RE.sub("[REDACTED]", text)


class TraceLogger:
    """Append-only local JSONL trace sink + optional Langfuse Cloud HTTP export."""

    def __init__(
        self,
        log_path: Path | None = None,
        *,
        langfuse_public_key: str | None = None,
        langfuse_secret_key: str | None = None,
        langfuse_base_url: str | None = None,
    ) -> None:
        self.log_path = log_path or Path("logs/traces.jsonl")
        self.lf_pk = langfuse_public_key if langfuse_public_key is not None else os.environ.get("LANGFUSE_PUBLIC_KEY", "")
        self.lf_sk = langfuse_secret_key if langfuse_secret_key is not None else os.environ.get("LANGFUSE_SECRET_KEY", "")
        self.lf_url = (langfuse_base_url or os.environ.get("LANGFUSE_BASE_URL", "https://cloud.langfuse.com")).rstrip("/")

    def _send_langfuse(self, record: dict[str, Any]) -> bool:
        """Best-effort export to Langfuse Cloud v4 OTLP HTTP/JSON endpoint (zero extra SDK)."""
        if not (self.lf_pk and self.lf_sk):
            return False
        now_ns = int(datetime.now(UTC).timestamp() * 1e9)
        total_ms = sum(record.get("timings", {}).values()) * 1000
        start_ns = max(0, now_ns - int(total_ms * 1e6))
        attrs = [
            {"key": "langfuse.trace.name", "value": {"stringValue": f"atlas-{record['route']}"}},
            {"key": "langfuse.trace.input", "value": {"stringValue": json.dumps({"question": record["question"]}, ensure_ascii=False)}},
            {"key": "langfuse.trace.output", "value": {"stringValue": json.dumps({"status": record["status"], "cited_chunk_ids": record["cited_chunk_ids"]}, ensure_ascii=False)}},
            {"key": "langfuse.trace.tags", "value": {"arrayValue": {"values": [{"stringValue": t} for t in ("atlas-rag", record["route"], record["status"])]}}},
            {"key": "atlas.request_id", "value": {"stringValue": record["request_id"]}},
            {"key": "atlas.retrieved_chunks", "value": {"stringValue": ",".join(record["retrieved_chunk_ids"])}},
        ]
        if record.get("error_class"):
            attrs.append({"key": "atlas.error_class", "value": {"stringValue": str(record["error_class"])}})
        payload = {
            "resourceSpans": [
                {
                    "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "atlas-rag"}}]},
                    "scopeSpans": [
                        {
                            "scope": {"name": "rag_lab.tracing"},
                            "spans": [
                                {
                                    "traceId": uuid.uuid4().hex,
                                    "spanId": uuid.uuid4().hex[:16],
                                    "name": f"atlas-{record['route']}",
                                    "kind": 1,
                                    "startTimeUnixNano": str(start_ns),
                                    "endTimeUnixNano": str(now_ns),
                                    "attributes": attrs,
                                }
                            ],
                        }
                    ],
                }
            ]
        }
        try:
            r = httpx.post(
                f"{self.lf_url}/api/public/otel/v1/traces",
                json=payload,
                auth=(self.lf_pk, self.lf_sk),
                timeout=5.0,
            )
            return r.status_code in (200, 201, 202)
        except httpx.HTTPError:
            return False

    def log(
        self,
        *,
        route: str,
        question: str,
        status: str,
        retrieved_chunk_ids: list[str] | None = None,
        cited_chunk_ids: list[str] | None = None,
        timings: dict[str, float] | None = None,
        usage: dict[str, int] | None = None,
        error_class: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> str:
        request_id = uuid.uuid4().hex[:12]
        record = {
            "request_id": request_id,
            "ts": datetime.now(UTC).isoformat(),
            "route": route,
            "question": redact_secrets(question),
            "status": status,
            "retrieved_chunk_ids": retrieved_chunk_ids or [],
            "cited_chunk_ids": cited_chunk_ids or [],
            "timings": timings or {},
            "usage": usage or {},
            "error_class": error_class,
        }
        if extra:
            record["extra"] = extra
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._send_langfuse(record)
        return request_id
