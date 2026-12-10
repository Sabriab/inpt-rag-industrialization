"""Configuration: everything comes from environment variables (see .env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    corpus_dir: Path = ROOT / "data" / "corpus"
    eval_path: Path = ROOT / "data" / "eval" / "questions.jsonl"
    cache_dir: Path = ROOT / ".cache"
    embedding_model: str = "intfloat/multilingual-e5-small"
    embedding_dim: int = 384
    chunk_tokens: int = 160
    chunk_overlap: int = 0
    top_k: int = 4
    context_token_budget: int = 1200
    groq_api_key: str = field(default="", repr=False)  # never printed
    groq_model: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"
    llm_timeout: float = 30.0
    llm_max_tokens: int = 400
    llm_retries: int = 2
    qdrant_url: str = ""
    qdrant_api_key: str = field(default="", repr=False)
    qdrant_path: Path = ROOT / ".qdrant"
    qdrant_collection: str = "atlas_kb"
    embedding_inference: str = "client"  # "client" (FastEmbed CPU) | "server" (Qdrant Cloud Inference)
    langfuse_public_key: str = ""
    langfuse_secret_key: str = field(default="", repr=False)
    langfuse_base_url: str = "https://cloud.langfuse.com"

    @classmethod
    def from_env(cls) -> Settings:
        load_dotenv(ROOT / ".env")
        e = os.environ.get
        q_url = e("QDRANT_URL", "")
        default_inf = "server" if "cloud.qdrant.io" in q_url else "client"
        return cls(
            corpus_dir=Path(e("RAG_CORPUS_DIR", str(ROOT / "data" / "corpus"))),
            cache_dir=Path(e("RAG_CACHE_DIR", str(ROOT / ".cache"))),
            chunk_tokens=int(e("RAG_CHUNK_TOKENS", "160")),
            chunk_overlap=int(e("RAG_CHUNK_OVERLAP", "0")),
            top_k=int(e("RAG_TOP_K", "4")),
            context_token_budget=int(e("RAG_CONTEXT_BUDGET", "1200")),
            groq_api_key=e("GROQ_API_KEY", ""),
            groq_model=e("GROQ_MODEL", ""),
            groq_base_url=e("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
            llm_timeout=float(e("LLM_TIMEOUT", "30")),
            llm_max_tokens=int(e("LLM_MAX_TOKENS", "400")),
            llm_retries=int(e("LLM_RETRIES", "2")),
            qdrant_url=q_url,
            qdrant_api_key=e("QDRANT_API_KEY", ""),
            qdrant_path=Path(e("QDRANT_PATH", str(ROOT / ".qdrant"))),
            qdrant_collection=e("QDRANT_COLLECTION", "atlas_kb"),
            embedding_inference=e("EMBEDDING_INFERENCE", default_inf),
            langfuse_public_key=e("LANGFUSE_PUBLIC_KEY", ""),
            langfuse_secret_key=e("LANGFUSE_SECRET_KEY", ""),
            langfuse_base_url=e("LANGFUSE_BASE_URL", "https://cloud.langfuse.com"),
        )
