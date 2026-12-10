# PROGRESS — INPT Agents LLM et industrialisation des RAG (Séances 2 à 7)

## Audit initial (2026-12-10)
- **Workspace** : `/home/ak-sabri/Documents/pg/formation`
  - `01_RAG.ipynb` / `01_RAG_corrige.ipynb` : Séance 1 couverte jusqu'aux exercices 24–25 (tokens, `intfloat/multilingual-e5-small` via SentenceTransformers, BM25, dense, RRF, HNSW/FAISS).
  - `inpt-agentic-rag-lab/` : dépôt précédent conservé intact (aucune modification ni suppression). Il utilise déjà `uv`, `fastembed`, `qdrant-client`, FastAPI, Streamlit et des guides de setup réutilisables en référence.
- **Décision d'architecture** : création d'un dépôt propre et cumulatif `inpt-rag-industrialization/` à côté de l'existant, afin de construire progressivement Séance 2 -> Séance 7 avec des checkpoints Git clairs (`s02-end` .. `s07-end`), un code minimaliste orienté pédagogie, et une séparation stricte entre supports étudiants et corrections/notes intervenant.
- **Environnement vérifié** : Python 3.12.3, `uv 0.13.7`, Docker `29.1.3` + Compose `2.40.3`, Tesseract `5.3.4` (`fra`, `eng`), `pdftoppm`, 31 Go RAM, accès réseau PyPI/HF/Groq.
- **Parité embeddings vérifiée** : `fastembed` ONNX (`intfloat/multilingual-e5-small`) vs `sentence-transformers` -> cosinus `1.000000`, écart max `8.94e-08`.

## Périmètre Cœur vs Optionnel
- **Cœur obligatoire (100 % gratuit, CPU, fonctionne hors ligne + Groq gratuit)** :
  - S2 : Corpus synthétique maintenance (station Atlas), chunking avec provenance, recherche dense NumPy, prompt borné avec citations vérifiées et abstention, expériences d'échec.
  - S3 : Ingestion hétérogène (MD, PDF natif, PDF scanné + OCR Tesseract, DOCX), blocs normalisés, gestion de versions/obsolescence, manifeste incrémental (no-op / update / delete), Qdrant persistant (dense + BM25 sparse).
  - S4 : Jeu d'évaluation versionné (dev/heldout, multi-doc, conflits de versions, sans réponse), métriques retrieval (Recall@K, MRR) sans API, comparaison dense/lexical/RRF, reranker cross-encoder CPU léger, évaluation génération bornée + profilage latence/tokens.
  - S5 : Séparation ingestion / moteur / API FastAPI (`/health`, `/query`) / UI Streamlit avec filtres et preuves visibles, mesure RSS/cold-start, guide de déploiement gratuit (Streamlit Cloud + Qdrant Cloud + Groq) et fallback local.
  - S6 : Dockerfile + `compose.yaml` (Qdrant + API + UI + ingestion one-shot), suite pytest complète hors ligne, GitHub Actions CI (ruff + pytest + régression retrieval), gestion des migrations d'embeddings/index.
  - S7 : Traces structurées JSONL + intégration Langfuse optionnelle, résilience (retry, timeout, dégradation explicite), route analytique contrôlée DuckDB sur CSV d'incidents (sans SQL arbitraire), mitigations prompt injection + filtres d'accès, challenge final de diagnostic.
- **Optionnel / Démonstrateur** :
  - Audio Groq Whisper (démonstration courte ou fixture), diagrammes visuels (limites de l'OCR), LangGraph/agent, hébergement FastAPI séparé (uniquement si budget RAM validé).

## Avancement par séance
| Séance | Statut | Checkpoint Git | Validation |
|---|---|---|---|
| Audit & socle | Terminé | `init` | `uv sync`, parité E5, Tesseract OK |
| Séance 2 — Premier RAG fiable | Terminé | `s02-end` | `pytest` 7/7 OK, `s02_experiments.py` + `s02_ask.py --eval --offline` OK (E5) |
| Séance 3 — Ingestion hétérogène & Qdrant | Terminé | `s03-end` | `pytest` 12/12 OK (incl. Tesseract OCR), sync Qdrant 43 pts + no-op OK |
| Séance 4 — Évaluation & optimisation | Terminé | `s04-end` | `pytest` 15/15 OK, benchmark réel (dense 0.941 / hybrid 1.000 à 13.7ms / rerank 1999ms) |
| Séance 5 — Service API/UI & déploiement | Terminé | `s05-end` | `pytest` 18/18 OK, live `/health` & `/query` OK, RSS mesurée = 960,3 Mo (cold 18,3 ms / warm 13,5 ms) |
| Séance 6 — Industrialisation & CI | Terminé | `s06-end` | `pytest` 20/20 OK, `compose.yaml` validé, build Docker `atlas-rag:runtime` OK, CI gate Recall@4=1.0 OK |
| Séance 7 — Production, traces & DuckDB | Terminé | `s07-end` | `pytest` 23/23 OK, `s07_challenge.py` 5/5 PASS (traces JSONL redacted, DuckDB, injection guard, mode dégradé) |

## Commandes testées et résultats
- `sudo -A apt-get install -y tesseract-ocr tesseract-ocr-fra tesseract-ocr-eng` -> OK (`tesseract 5.3.4`, `fra/eng`).
- `uv sync --all-extras` -> OK (fastembed 0.9.1, qdrant-client, pymupdf, python-docx, openpyxl, duckdb, fastapi, streamlit, pytest, ruff).
- `uv run python scripts/probes/e5_fastembed.py /tmp/fe_vecs.json` + comparaison ST -> OK (cosinus 1.0, diff max `8.94e-08`).
- `uv run ruff check src` -> OK (0 erreur).

## Validation Cloud réelle (2026-12-10)
- **GitHub public (student edition)** : `https://github.com/Sabriab/inpt-rag-industrialization` (branche orpheline `public-main -> main`, 0 fuite `instructor.md`/`correction.md`/`.env`).
- **GitHub Actions CI (`RAG CI`)** : Vert (`https://github.com/Sabriab/inpt-rag-industrialization/actions/runs/48650218725`, 38 s — Ruff + 23 Pytest + Recall@4 >= 0.85).
- **Qdrant Cloud (`atlas_kb`, free tier GCP `europe-west3`)** : Ingestion distante 14 fichiers -> 43 points, no-op idempotent, incrémental add/update/delete (43 -> 44 -> 44 -> 43), filtres métadonnées (`active_only`, `equipment`), collection `knowledge_base` existante intacte.
- **Qdrant Cloud Inference (`EMBEDDING_INFERENCE=server`)** : RSS mesurée **131,0 Mo** (7,3x plus léger que FastEmbed local à 960,3 Mo).
- **Groq Cloud (`openai/gpt-oss-20b`)** : Inférence réelle vérifiée (PC-200 = `16 bar`, OCR VR-12 = `Tous les 6 mois`, DOCX hydro = `24 bar (348 psi)`, abstention honnête sur `PC-300`).
- **Langfuse Cloud (v4 OTLP `/api/public/otel/v1/traces`)** : Export HTTP 200 vérifié via `GET /api/public/v2/observations`.
- **Docker Compose complet local (`qdrant` + `ingest` + `api` + `ui`)** : Tous les conteneurs healthy (`qdrant` 134,1 MiB, `api` 877 MiB, `ui` 53,2 MiB), `/health`, `/query`, `/analytics/incidents` et `:8501/_stcore/health` validés, puis arrêt propre (`docker compose down`).
- **Streamlit Community Cloud** : Déployé et vérifié en ligne sur `https://inpt-rag-industrialization.streamlit.app/` (Python 3.12, `apps/requirements.txt` sans `fastembed`/`fastapi`, DuckDB analytics vérifié en direct). Voir `docs/cloud-validation.md`.

## Bloqueurs / Points ouverts
- **Secrets Streamlit Community Cloud** : Pour respecter la séparation de sécurité (aucune saisie automatisée de clés API dans le navigateur), l'intervenant doit coller les clés TOML (`GROQ_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`, `QDRANT_COLLECTION="atlas_kb"`, `EMBEDDING_INFERENCE="server"`, `LANGFUSE_*`) dans **Manage app → Settings → Secrets** sur `https://inpt-rag-industrialization.streamlit.app/` afin d'activer la recherche Qdrant Cloud + Groq + Langfuse directement dans l'UI publique.
