"""The explicit RAG engine: retrieve -> assemble context -> generate -> validate."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from rag_lab.answer import ParsedAnswer, parse_answer
from rag_lab.chunking import Chunk, chunk_corpus
from rag_lab.documents import Document
from rag_lab.embeddings import Encoder
from rag_lab.index import DenseIndex, Hit
from rag_lab.llm import LLMError, LLMResult
from rag_lab.prompt import build_context, build_messages
from rag_lab.tokens import count_tokens


@dataclass
class RagResponse:
    question: str
    answer: ParsedAnswer
    hits: list[Hit]  # everything retrieved
    used_hits: list[Hit]  # what reached the prompt (citation n -> used_hits[n-1])
    context: str
    raw_output: str
    cited_chunk_ids: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    usage: dict[str, int] = field(default_factory=dict)


def build_index(docs: list[Document], encoder: Encoder, **chunk_kwargs) -> DenseIndex:
    chunks: list[Chunk] = chunk_corpus(docs, **chunk_kwargs)
    return DenseIndex(chunks, encoder.encode_passages([c.embed_text for c in chunks]))


class RagEngine:
    def __init__(self, encoder: Encoder | None, index, llm, top_k: int = 4,
                 context_budget: int = 1200, search_mode: str = "hybrid",
                 active_only: bool = True):
        self.encoder, self.index, self.llm = encoder, index, llm
        self.top_k, self.context_budget = top_k, context_budget
        self.search_mode, self.active_only = search_mode, active_only

    def retrieve(self, question: str, k: int | None = None, equipment: str | None = None) -> list[Hit]:
        top_k = k or self.top_k
        if isinstance(self.index, DenseIndex):
            assert self.encoder is not None
            qv = self.encoder.encode_queries([question])[0]
            return self.index.search(qv, top_k)
        return self.index.search(
            question, k=top_k, mode=self.search_mode, active_only=self.active_only, equipment=equipment
        )

    def ask(self, question: str, equipment: str | None = None) -> RagResponse:
        t0 = time.perf_counter()
        hits = self.retrieve(question, equipment=equipment)
        t1 = time.perf_counter()
        context, used = build_context(hits, self.context_budget)
        try:
            result: LLMResult = self.llm.chat(build_messages(question, context))
        except (LLMError, TimeoutError) as exc:
            from rag_lab.answer import ParsedAnswer
            kind = exc.kind if isinstance(exc, LLMError) else "timeout"
            err = ParsedAnswer(status="llm_error", detail=kind)
            return RagResponse(question, err, hits, used, context, "",
                               timings={"retrieve_s": t1 - t0, "generate_s": time.perf_counter() - t1})
        t2 = time.perf_counter()
        parsed = parse_answer(result.text, len(used))
        cited = [used[n - 1].chunk.chunk_id for n in parsed.sources if 1 <= n <= len(used)]
        return RagResponse(
            question, parsed, hits, used, context, result.text, cited,
            {"retrieve_s": t1 - t0, "generate_s": t2 - t1},
            {"prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens,
             "context_tokens": count_tokens(context)},
        )
