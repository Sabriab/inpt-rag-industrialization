"""LLM access. Groq's OpenAI-compatible endpoint through plain httpx, plus offline fakes."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass

import httpx

from rag_lab.config import Settings


@dataclass
class LLMResult:
    text: str
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    attempts: int = 1


class LLMError(Exception):
    """kind: auth | rate_limit | timeout | server | bad_request | network"""

    def __init__(self, kind: str, message: str = ""):
        super().__init__(f"{kind}: {message}")
        self.kind = kind


class GroqClient:
    def __init__(self, settings: Settings, client: httpx.Client | None = None, sleep=time.sleep):
        if not settings.groq_api_key or not settings.groq_model:
            raise LLMError("auth", "GROQ_API_KEY and GROQ_MODEL must be set")
        self.s, self._sleep = settings, sleep
        self._http = client or httpx.Client(timeout=settings.llm_timeout)

    def chat(self, messages: list[dict]) -> LLMResult:
        payload = {
            "model": self.s.groq_model, "messages": messages, "temperature": 0,
            "max_tokens": self.s.llm_max_tokens, "response_format": {"type": "json_object"},
        }
        headers = {"Authorization": f"Bearer {self.s.groq_api_key}"}
        last: LLMError | None = None
        for attempt in range(1, self.s.llm_retries + 2):
            t0 = time.perf_counter()
            try:
                r = self._http.post(f"{self.s.groq_base_url}/chat/completions",
                                    json=payload, headers=headers)
            except httpx.TimeoutException:
                last = LLMError("timeout", f"> {self.s.llm_timeout}s")
            except httpx.HTTPError as exc:
                last = LLMError("network", type(exc).__name__)
            else:
                if r.status_code == 200:
                    body = r.json()
                    usage = body.get("usage", {})
                    return LLMResult(
                        text=body["choices"][0]["message"]["content"] or "",
                        model=body.get("model", self.s.groq_model),
                        prompt_tokens=usage.get("prompt_tokens", 0),
                        completion_tokens=usage.get("completion_tokens", 0),
                        latency_s=time.perf_counter() - t0, attempts=attempt)
                kind = {401: "auth", 403: "auth", 429: "rate_limit"}.get(
                    r.status_code, "server" if r.status_code >= 500 else "bad_request")
                last = LLMError(kind, f"HTTP {r.status_code} {r.text[:200]}")
                if kind in ("auth", "bad_request"):
                    raise last  # retrying cannot help
                retry_after = r.headers.get("retry-after")
                if retry_after and attempt <= self.s.llm_retries:
                    self._sleep(min(float(retry_after), 30))
                    continue
            if attempt <= self.s.llm_retries:
                self._sleep(2 ** (attempt - 1))  # 1 s, 2 s, ...
        assert last is not None
        raise last


class ScriptedLLM:
    """Test double: returns the given texts in order (and records the messages it received)."""

    def __init__(self, *texts: str):
        self.texts, self.calls = list(texts), []

    def chat(self, messages: list[dict]) -> LLMResult:
        self.calls.append(messages)
        return LLMResult(text=self.texts.pop(0), model="scripted")


class ExtractiveLLM:
    """Offline fallback: answers with the evidence sentence sharing the most words with the question.

    Not a language model. It lets the whole pipeline run without any API key.
    """

    def chat(self, messages: list[dict]) -> LLMResult:
        user = messages[-1]["content"]
        question = user.rsplit("Question :", 1)[1].strip().lower()
        qwords = set(re.findall(r"\w{4,}", question))
        best, best_score = (0, ""), 0
        for m in re.finditer(r"\[(\d+)\] [^\n]*\n(.*?)(?=\n\n\[|\n</evidence>)", user, re.DOTALL):
            for sentence in re.split(r"(?<=[.!?])\s+|\n", m.group(2)):
                score = len(qwords & set(re.findall(r"\w{4,}", sentence.lower())))
                if score > best_score:
                    best, best_score = (int(m.group(1)), sentence.strip()), score
        if best_score < 2:
            out = {"answer": "", "sources": [], "insufficient_evidence": True}
        else:
            out = {"answer": best[1], "sources": [best[0]], "insufficient_evidence": False}
        return LLMResult(text=json.dumps(out, ensure_ascii=False), model="extractive-offline")
