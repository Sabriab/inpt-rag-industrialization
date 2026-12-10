# INPT — Agents LLMs et industrialisation des RAGs (Séances 2 à 7)

Projet pédagogique cumulatif (Master Data & IA, Option Data Engineering) construisant pas-à-pas un **assistant documentaire de maintenance industrielle ("Station Atlas")** : 100 % gratuit, CPU, sans framework inutile, testé hors ligne et prêt pour Docker + CI.

## Démarrage rapide (3 commandes)

```bash
# 1. Installer les dépendances
uv sync --all-extras

# 2. Vérifier la suite complète hors ligne (23 tests, 0 clé API)
uv run ruff check src tests scripts apps && uv run pytest -v

# 3. Lancer l'API + l'UI en local (ou le diagnostic complet S7)
uv run python scripts/s03_ingest.py --recreate
uv run uvicorn rag_lab.api:app --port 8000
# Dans un 2e terminal :
RAG_API_URL=http://localhost:8000 uv run streamlit run apps/streamlit_app.py
```

Pour activer les appels LLM en ligne (optionnel, 0 €), copier `.env.example` vers `.env` et renseigner `GROQ_API_KEY`.

## Parcours cumulatif et checkpoints Git

| Séance | Thème | Tutoriel | TP Étudiant | Slides (Marp) | Tag Git |
|---|---|---|---|---|---|
| **S2** | Premier RAG fiable (chunking, citations, abstention) | `sessions/02/README.md` | `sessions/02/exercises.md` | `sessions/02/slides/slides.md` | `s02-end` |
| **S3** | Ingestion hétérogène (PDF, OCR, DOCX) & Qdrant persistant | `sessions/03/README.md` | `sessions/03/exercises.md` | `sessions/03/slides/slides.md` | `s03-end` |
| **S4** | Évaluation chiffrée (Recall@K, MRR, latence) & hybride RRF | `sessions/04/README.md` | `sessions/04/exercises.md` | `sessions/04/slides/slides.md` | `s04-end` |
| **S5** | Service FastAPI, UI Streamlit, budget RAM & déploiement | `sessions/05/README.md` | `sessions/05/exercises.md` | `sessions/05/slides/slides.md` | `s05-end` |
| **S6** | Docker multi-stage, Compose, GitHub Actions CI & migration | `sessions/06/README.md` | `sessions/06/exercises.md` | `sessions/06/slides/slides.md` | `s06-end` |
| **S7** | Observabilité JSONL, sécurité, mode dégradé & DuckDB | `sessions/07/README.md` | `sessions/07/exercises.md` | `sessions/07/slides/slides.md` | `s07-end` |

### Restaurer une séance sans perdre votre travail (`git worktree`)
```bash
git worktree add ../atlas-s03 s03-end
# Pour nettoyer ensuite :
git worktree remove ../atlas-s03
```

## Architecture du dépôt

- `src/rag_lab/` — Moteur RAG modulaire (`ingest.py`, `chunking.py`, `embeddings.py`, `store.py`, `rerank.py`, `engine.py`, `evaluate.py`, `api.py`, `tracing.py`, `analytics.py`).
- `apps/streamlit_app.py` — Interface utilisateur avec preuves visibles et filtres (mode API ou mode direct Cloud).
- `data/corpus/` — 14 documents hétérogènes (Markdown, PDF natif, PDF scanné OCR, DOCX avec tableau, révision obsolète).
- `data/structured/incidents.csv` — Données tabulaires interrogées en lecture seule via DuckDB (Séance 7).
- `data/eval/questions.jsonl` — Jeu d'évaluation versionné (`dev` + `heldout`, 20 questions).
- `docs/` — Vérifications des limites gratuites (`verification.md`) et guide de déploiement (`deployment.md`).
- `Dockerfile`, `compose.yaml`, `.github/workflows/ci.yml` — Stack conteneurisée et pipeline CI.
