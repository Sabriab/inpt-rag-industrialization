# Cloud Validation & Step-by-Step Deployment Guide (Free Tiers)

This guide documents **every step** required to reproduce the complete cloud deployment of the **INPT Master Data & IA — Atlas RAG Assistant** from scratch using **100% free tiers** and **CPU-only execution**, along with the **measured results** from our real cloud validation.

---

## 1. Live URLs & Verified Cloud Resources

| Resource | URL / Identifier | Status | Notes |
|---|---|---|---|
| **GitHub Repository (Public, Student Edition)** | https://github.com/Sabriab/inpt-rag-industrialization | Verified live | Orphan `main` branch: 84 student files, **0** `instructor.md` / `correction.md` / `.env` leaks |
| **GitHub Actions CI (`RAG CI`)** | https://github.com/Sabriab/inpt-rag-industrialization/actions/runs/48650218725 | **Passing (38s)** | Ruff + 23 Pytest + real E5+BM25 `Recall@4 >= 0.85` gate |
| **Streamlit Community Cloud** | https://inpt-rag-industrialization.streamlit.app/ | Verified live (Python 3.12) | Lightweight `apps/requirements.txt` (no `fastembed`, no `fastapi`); DuckDB analytics verified live |
| **Qdrant Cloud (GCP `europe-west3`, Free Tier)** | Collection `atlas_kb` | Verified live | 14 files → 43 points, payload indexes (`status`, `equipment`, `source_path`), server-side Cloud Inference (`cloud_inference=True`); isolated from existing `knowledge_base` |
| **Groq Cloud (Free Tier)** | Model `openai/gpt-oss-20b` | Verified live | Real grounded generation + strict JSON citations + honest abstention |
| **Langfuse Cloud (EU Free Tier)** | `https://cloud.langfuse.com` (`/api/public/otel/v1/traces`) | Verified live | Langfuse v4 OTLP HTTP/JSON export verified via `GET /api/public/v2/observations` |

---

## 2. Measured Resource Consumption & Latency

| Runtime Configuration | Peak RSS Memory | Cold Query Retrieval | Warm Query / E2E | Fits Streamlit Free Tier (1 GB)? |
|---|---:|---:|---:|---|
| Local FastEmbed (`E5 + BM25`, CPU) | **960.3 MB** | 18.3 ms | 13.5 ms (retrieve) | **Risky / OOM** |
| **Qdrant Cloud Inference (`EMBEDDING_INFERENCE=server`)** | **131.0 MB** | ~280 ms (network) | ~450–700 ms (incl. Groq) | **Yes (7.3x lighter!)** |
| Docker Compose `qdrant` (`qdrant/qdrant:v1.13.6`) | **134.1 MiB** | — | Healthy | Local Docker |
| Docker Compose `api` (`uvicorn rag_lab.api:app`) | **877.0 MiB** | 62.1 ms | 475 ms (incl. Groq) | Local Docker |
| Docker Compose `ui` (`streamlit`, API client mode) | **53.2 MiB** | — | `/_stcore/health` OK | Local Docker |

> **Key Engineering Lesson (Session 5):** Running `intfloat/multilingual-e5-small` + `Qdrant/bm25` inside Streamlit Community Cloud consumes ~960 MB RSS — right at the 1 GB container ceiling. Setting `EMBEDDING_INFERENCE=server` delegates both dense E5 and sparse BM25 encoding to **Qdrant Cloud Inference** (`cloud_inference=True`), dropping Python process RAM to **131.0 MB** and removing `fastembed`/`onnxruntime` from `apps/requirements.txt`.

---

## 3. Step-by-Step Reproduction Guide (From Scratch)

### Step 1 — GitHub Repository & GitHub Actions CI
1. Create a **public** repository on https://github.com/new (e.g., `inpt-rag-industrialization`), empty (no README/gitignore).
2. If you maintain private instructor files (`sessions/*/instructor.md`, `sessions/*/correction.md`) locally on `master`, publish a clean **orphan** branch so private files never appear in public Git history:
   ```bash
   git checkout --orphan public-main
   git rm -rf --cached sessions/*/instructor.md sessions/*/correction.md
   git commit -m "feat: INPT RAG Industrialization (student edition)"
   git push -u origin public-main:main
   git checkout -f master
   ```
3. Open the **Actions** tab on GitHub and confirm **RAG CI** runs and passes:
   - `uv run ruff check src tests scripts apps`
   - `uv run pytest -q` (23 tests)
   - `uv run python scripts/s04_benchmark.py --gate 0.85` (real E5+BM25 benchmark gate).

### Step 2 — Groq Cloud (Free Tier LLM)
1. Create a free account at https://console.groq.com.
2. Go to **API Keys → Create API Key** and copy `gsk_...` into your local `.env` (never commit `.env`):
   ```env
   GROQ_API_KEY=gsk_...
   GROQ_MODEL=openai/gpt-oss-20b
   ```
3. Verify real inference:
   ```bash
   uv run python -c "from rag_lab.config import Settings; from rag_lab.llm import GroqClient; print(GroqClient(Settings.from_env()).generate('Réponds OK.', 'Test'))"
   ```
   > **2026 Gotcha:** `llama-3.1-8b-instant` was retired on Groq (HTTP 404 `model_not_found`). Use an active free-tier model such as `openai/gpt-oss-20b` (check `GET https://api.groq.com/openai/v1/models`).

### Step 3 — Qdrant Cloud (Free Tier Vector DB + Cloud Inference)
1. Create a free account at https://cloud.qdrant.io and create a **Free Tier** cluster (1 GB RAM, 4 GB disk, e.g. GCP `europe-west3`).
2. Copy the cluster **URL** (`https://<cluster-id>.europe-west3-0.gcp.cloud.qdrant.io`) and create a scoped **API Key**.
3. Configure `.env` with a **dedicated collection name** (`atlas_kb`) so other projects on the same cluster remain untouched:
   ```env
   QDRANT_URL=https://<cluster-id>.europe-west3-0.gcp.cloud.qdrant.io
   QDRANT_API_KEY=...
   QDRANT_COLLECTION=atlas_kb
   EMBEDDING_INFERENCE=server
   ```
4. Ingest the 14 heterogeneous corpus documents (Markdown, native PDF, scanned OCR PDF, Word DOCX) into Qdrant Cloud:
   ```bash
   uv run python scripts/s03_ingest.py
   ```
   - Expected first run: `14 added, 0 updated, 0 unchanged, 0 deleted | total_points=43`.
   - Expected second run (idempotent): `0 added, 0 updated, 14 unchanged, 0 deleted | total_points=43`.
   - `QdrantStore.ensure_collection()` automatically creates the keyword payload indexes (`status`, `equipment`, `source_path`) required by Qdrant Cloud for metadata filtering and incremental deletes.

### Step 4 — Langfuse Cloud (Free Tier Observability)
1. Create a free account at https://cloud.langfuse.com (EU region, 50k observations/month free).
2. Create a project (e.g., `inpt-rag-industrialization`) and go to **Settings → API Keys → Create new API keys**.
3. Add to `.env`:
   ```env
   LANGFUSE_HOST=https://cloud.langfuse.com
   LANGFUSE_PUBLIC_KEY=pk-lf-...
   LANGFUSE_SECRET_KEY=sk-lf-...
   ```
4. > **2026 Gotcha:** Langfuse Cloud retired the legacy v3 `/api/public/ingestion` and `/api/public/traces` endpoints (HTTP 410). `src/rag_lab/tracing.py` exports traces using **Langfuse v4 OTLP HTTP/JSON** (`POST /api/public/otel/v1/traces`) with HTTP Basic auth (`pk:sk`) and zero extra SDK dependencies. Verify landed traces in the dashboard or via `GET /api/public/v2/observations?fields=core,basic&fromStartTime=...`.

### Step 5 — Streamlit Community Cloud (Free Tier Public UI)
1. Go to https://share.streamlit.io and click **Create app → Deploy a public app from GitHub**.
2. Click **Paste GitHub URL** and enter:
   `https://github.com/<your-user>/inpt-rag-industrialization/blob/main/apps/streamlit_app.py`
3. Set **App URL** (e.g., `inpt-rag-industrialization`).
4. Open **Advanced settings**:
   - Select **Python version: `3.12`** (avoid `3.14` default for wheel compatibility).
   - Paste your TOML secrets (never committed to Git):
     ```toml
     GROQ_API_KEY = "gsk_..."
     GROQ_MODEL = "openai/gpt-oss-20b"
     QDRANT_URL = "https://<cluster-id>.europe-west3-0.gcp.cloud.qdrant.io"
     QDRANT_API_KEY = "..."
     QDRANT_COLLECTION = "atlas_kb"
     EMBEDDING_INFERENCE = "server"
     LANGFUSE_HOST = "https://cloud.langfuse.com"
     LANGFUSE_PUBLIC_KEY = "pk-lf-..."
     LANGFUSE_SECRET_KEY = "sk-lf-..."
     ```
5. Click **Save** and **Deploy**.
   - Streamlit automatically detects `apps/requirements.txt` next to `apps/streamlit_app.py`, installing only 7 lightweight packages (~131 MB RAM at runtime).
   - `apps/streamlit_app.py` imports `build_default_runtime` from `rag_lab.runtime` (decoupled from `rag_lab.api` so `fastapi` is not required on Streamlit Cloud).

### Step 6 — Full Local Docker Compose Stack
1. Ensure `.env` exists (optional; without `GROQ_API_KEY`, falls back cleanly to `ExtractiveLLM`).
2. Start Qdrant, run one-shot ingestion, then start API and UI:
   ```bash
   docker compose up -d qdrant
   docker compose --profile ingest run --rm ingest
   docker compose up -d api ui
   docker compose ps
   ```
3. Verify all endpoints:
   ```bash
   curl -sf http://localhost:8000/health
   curl -sf -X POST http://localhost:8000/query \
     -H "Content-Type: application/json" \
     -d '{"question":"Quelle est la pression maximale admissible sur la pompe PC-200 ?","equipment":"PC-200"}'
   curl -sf "http://localhost:8000/analytics/incidents?equipment=PC-200"
   curl -sf http://localhost:8501/_stcore/health
   ```
4. Tear down cleanly: `docker compose down`.

---

## 4. Real Cloud End-to-End Test Matrix

| Test Case | Service Tested | Result |
|---|---|---|
| Remote ingestion of 14 heterogeneous files (MD/PDF/OCR/DOCX) | Qdrant Cloud (`atlas_kb`) | **PASS** — 43 points, 2nd run idempotent (14 unchanged) |
| Remote incremental add → update → delete | Qdrant Cloud (`atlas_kb`) | **PASS** — 43 → 44 → 44 → 43 points |
| Metadata filtering (`active_only=True`, `equipment="PC-200"`) | Qdrant Cloud (`atlas_kb`) | **PASS** — rev B obsolete excluded, rev C returned |
| Non-breaking isolation of previous project | Qdrant Cloud (`knowledge_base`) | **PASS** — existing collection untouched |
| `"Quelle est la pression maximale admissible sur la pompe PC-200 ?"` | Qdrant Cloud Inference + Groq | **PASS** — `"16 bar"`, cited `PC200-MAN#000`, RSS 131.0 MB |
| `"Quelle est la périodicité de contrôle de la vanne VR-12 ?"` (OCR PDF) | Qdrant Cloud Inference + Groq | **PASS** — `"Tous les 6 mois"`, cited `NT-2024-09-SCAN#000` |
| `"Quelle est la pression d'épreuve hydrostatique pour la pompe PC-200 ?"` (DOCX table) | Qdrant Cloud Inference + Groq | **PASS** — `"24 bar (348 psi)"`, cited `PROC-HYDRO#000` |
| `"Quelle est la pression maximale de la pompe PC-300 ?"` (out-of-scope) | Qdrant Cloud Inference + Groq | **PASS** — honest abstention (`status="abstained"`) |
| Trace export + remote query verification | Langfuse Cloud v4 OTLP | **PASS** — HTTP 200 + verified via `/api/public/v2/observations` |
| Full local Docker Compose (`qdrant` + `ingest` + `api` + `ui`) | Docker Compose + Groq | **PASS** — all 3 containers healthy, `/health`, `/query`, `/analytics/incidents`, `:8501` verified |
| Public GitHub Actions CI (`ruff` + `pytest` + Recall@4 gate) | GitHub Actions | **PASS** — Runs `#48649043873` (40s) and `#48650218725` (38s) green |
| Public Streamlit Cloud UI + DuckDB analytics (`Combien d'incidents sur PC-200 ?`) | Streamlit Community Cloud | **PASS** — live at `https://inpt-rag-industrialization.streamlit.app/`, returns exact `PC-200: 7 incidents, 1025 min` |
| Public Streamlit Cloud live RAG + Groq + Langfuse via `st.secrets` | Streamlit Community Cloud | **Pending user secret paste** in Streamlit Settings → Secrets (kept out of browser automation for security) |

---

## 5. Troubleshooting (Real Issues Encountered & Fixed)

1. **`ModuleNotFoundError: No module named 'fastapi'` on Streamlit Cloud**
   - *Cause:* `apps/streamlit_app.py` imported `build_default_runtime` from `rag_lab.api`, which imported `fastapi` at top level.
   - *Fix:* Extracted `build_default_runtime` into `src/rag_lab/runtime.py` (no FastAPI import) and re-exported it from `api.py`.
2. **Qdrant Cloud `Index required but not found for "status"`**
   - *Cause:* Remote Qdrant requires explicit keyword payload indexes for filtered search / delete-by-filter (local `:memory:` / disk mode does not).
   - *Fix:* `QdrantStore.ensure_collection()` now creates keyword indexes on `status`, `equipment`, and `source_path`.
3. **Groq HTTP 404 `model_not_found` for `llama-3.1-8b-instant`**
   - *Fix:* Updated default `GROQ_MODEL` to `openai/gpt-oss-20b`.
4. **Langfuse HTTP 410 on `/api/public/ingestion`**
   - *Fix:* Migrated `TraceLogger` to Langfuse v4 OTLP HTTP/JSON (`/api/public/otel/v1/traces`).
5. **Streamlit Cloud OOM (~960 MB RSS with local FastEmbed)**
   - *Fix:* Enabled Qdrant Cloud Inference (`EMBEDDING_INFERENCE=server`, `cloud_inference=True`) and placed minimal `apps/requirements.txt` next to `apps/streamlit_app.py` → **131.0 MB RSS**.
