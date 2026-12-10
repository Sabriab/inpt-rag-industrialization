"""Streamlit UI for the Atlas RAG Assistant.

Two deployment modes using the exact same engine:
1. API client mode (local / Docker Compose): set RAG_API_URL=http://localhost:8000
2. Direct mode (Streamlit Community Cloud free tier): leave RAG_API_URL empty -> calls RagEngine directly.

Run locally:
  uv run streamlit run apps/streamlit_app.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import httpx
import streamlit as st

# Allow running directly from repo root or Streamlit Cloud without editable install
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from streamlit.errors import StreamlitSecretNotFoundError

from rag_lab.analytics import IncidentAnalytics, route_question
from rag_lab.config import Settings
from rag_lab.runtime import build_default_runtime
from rag_lab.tracing import TraceLogger

# Load Streamlit Cloud secrets into os.environ when deployed remotely
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, str) and _k not in os.environ:
            os.environ[_k] = _v
except (StreamlitSecretNotFoundError, FileNotFoundError, KeyError):
    _ = None

st.set_page_config(page_title="Atlas — Assistant Maintenance RAG", layout="wide")
st.title("Assistant Maintenance — Station Atlas")

API_URL = os.environ.get("RAG_API_URL", "").rstrip("/")


@st.cache_resource
def _load_local_engine():
    import importlib.util

    s = Settings.from_env()
    if s.qdrant_url and importlib.util.find_spec("fastembed") is None:
        from dataclasses import replace

        s = replace(s, embedding_inference="server")
    engine, store, settings = build_default_runtime(s)
    tracer = TraceLogger(
        langfuse_public_key=s.langfuse_public_key,
        langfuse_secret_key=s.langfuse_secret_key,
        langfuse_base_url=s.langfuse_base_url,
    )
    return engine, store, settings, tracer


with st.sidebar:
    st.header("Paramètres")
    equipment = st.selectbox("Équipement", ["Tous", "PC-200", "AC-55", "TB-400", "VR-12"])
    mode = st.selectbox("Mode de recherche", ["hybrid", "dense", "sparse"])
    top_k = st.slider("Top-K extraits", min_value=1, max_value=8, value=4)
    active_only = st.checkbox("Révisions actives uniquement", value=True)
    if API_URL:
        st.caption(f"Backend : FastAPI ({API_URL})")
    else:
        import importlib.util

        _s = Settings.from_env()
        _use_cloud = bool(_s.qdrant_url and (_s.embedding_inference == "server" or importlib.util.find_spec("fastembed") is None))
        _inf = "Qdrant Cloud Inference" if _use_cloud else "Local FastEmbed"
        _llm = f"Groq ({_s.groq_model})" if _s.groq_api_key else "ExtractiveLLM (offline)"
        st.caption(f"Backend : Direct — {_inf} | {_llm}")
        if not _s.qdrant_url:
            st.warning("Configurez `QDRANT_URL`, `QDRANT_API_KEY`, `GROQ_API_KEY` et `EMBEDDING_INFERENCE = \"server\"` dans Settings → Secrets.")


def ask_backend(question: str) -> dict:
    eq = None if equipment == "Tous" else equipment
    if API_URL:
        r = httpx.post(
            f"{API_URL}/query",
            json={
                "question": question,
                "top_k": top_k,
                "mode": mode,
                "equipment": eq,
                "active_only": active_only,
            },
            timeout=60.0,
        )
        r.raise_for_status()
        return r.json()

    if route_question(question) == "analytics":
        summary = IncidentAnalytics().summary_by_equipment(equipment=eq)
        lines = [
            f"- **{r['equipment']}** : {r['incident_count']} incidents, {r['total_downtime_min']} min d'arrêt (moy. {r['avg_downtime_min']} min)"
            for r in summary
        ]
        s = Settings.from_env()
        TraceLogger(
            langfuse_public_key=s.langfuse_public_key,
            langfuse_secret_key=s.langfuse_secret_key,
            langfuse_base_url=s.langfuse_base_url,
        ).log(route="analytics", question=question, status="answered", extra={"summary": summary})
        return {
            "status": "answered",
            "answer": "Agrégation exacte (DuckDB — `incidents.csv`) :\n" + "\n".join(lines),
            "detail": "",
            "cited_chunk_ids": ["incidents.csv (DuckDB)"],
            "evidence": [],
            "timings": {},
        }

    engine, _store, _s, tracer = _load_local_engine()

    engine.top_k = top_k
    engine.search_mode = mode
    engine.active_only = active_only
    resp = engine.ask(question, equipment=eq)
    tracer.log(
        route="rag",
        question=question,
        status=resp.answer.status,
        retrieved_chunk_ids=[h.chunk.chunk_id for h in resp.used_hits],
        cited_chunk_ids=resp.cited_chunk_ids,
        timings={k: round(v, 4) for k, v in resp.timings.items()},
        usage=resp.usage,
        error_class=resp.answer.status if resp.answer.status not in {"answered", "abstained"} else None,
    )
    return {
        "status": resp.answer.status,
        "answer": resp.answer.text,
        "detail": resp.answer.detail,
        "cited_chunk_ids": resp.cited_chunk_ids,
        "evidence": [
            {
                "chunk_id": h.chunk.chunk_id,
                "title": h.chunk.title,
                "version": h.chunk.version,
                "section": h.chunk.section,
                "page": h.chunk.page,
                "source_type": h.chunk.source_type,
                "score": round(h.score, 4),
                "text": h.chunk.text,
            }
            for h in resp.used_hits
        ],
        "timings": {k: round(v, 3) for k, v in resp.timings.items()},
    }


question = st.chat_input("Posez une question technique (ex: pression max PC-200, alarme TB-400)...")
if question:
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        try:
            data = ask_backend(question)
        except (httpx.HTTPError, RuntimeError, ValueError) as exc:
            st.error(f"Erreur backend : {exc}")
        else:
            status = data["status"]
            if status == "answered":
                st.write(data["answer"])
                st.caption(f"Sources citées : {', '.join(data['cited_chunk_ids'])} | Timings : {data['timings']}")
            elif status == "abstained":
                st.warning("Preuves insuffisantes dans la base documentaire pour répondre de façon fiable.")
            else:
                st.error(f"Réponse non valide ({status}) : {data.get('detail', '')}")

            with st.expander(f"Preuves récupérées ({len(data['evidence'])})"):
                for ev in data["evidence"]:
                    page = f" p.{ev['page']}" if ev.get("page") else ""
                    st.markdown(
                        f"**{ev['chunk_id']}** ({ev['source_type']}{page}, rév. {ev['version']}, score `{ev['score']}`) — *{ev['section']}*"
                    )
                    st.code(ev["text"], language=None)
