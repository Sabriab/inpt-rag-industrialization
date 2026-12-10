---
marp: true
theme: default
paginate: true
---

# Séance 6 — Industrialisation et automatisation
**INPT — Master Data & IA (Option Data Engineering)**
*Docker, Docker Compose, GitHub Actions CI et réindexation sans coupure*

---

## 1. Le problème du jour
> « Ça marche sur ma machine » ≠ prêt pour une équipe ou la production.

3 risques classiques d'un RAG non industrialisé :
1. **Environnement fragile** : versions Python/Tesseract/Qdrant différentes d'un poste à l'autre.
2. **Régressions silencieuses** : un changement de chunking casse le Recall sans que personne ne le voie.
3. **Réindexation risquée** : `recreate=True` vide la base en direct et empêche tout retour arrière.

---

## 2. Docker multi-stage (`Dockerfile`)
Un seul `Dockerfile`, **deux cibles** :
- `target: runtime` (API + UI) : Python 3.12-slim + `uv` + `--extra api --extra ui --extra sql` + `USER appuser`.
- `target: ingest` (batch offline) : ajoute `tesseract-ocr` et `--extra ingest`.

**Bonnes pratiques** :
- `.dockerignore` exclut `.env`, `.venv`, `.qdrant`, `.git`.
- Volume `fastembed_cache` : évite de re-télécharger 465 Mo d'ONNX au redémarrage.

---

## 3. Stack multi-services (`compose.yaml`)
```text
ingest (profile: ingest, one-shot) ──► qdrant (:6333, volume qdrant_data)
                                              ▲
                                       api (:8000, healthcheck /health)
                                              ▲
                                       ui  (:8501, RAG_API_URL=http://api:8000)
```
- `qdrant` en mode serveur -> **fin du verrou mono-processus** `.qdrant` !
- `depends_on: condition: service_healthy` garantit l'ordre de démarrage.

---

## 4. Pipeline CI gratuit (`.github/workflows/ci.yml`)
Exécuté automatiquement à chaque `push` / `pull_request` (**0 €**, **0 clé API**) :
1. `uv run ruff check src tests scripts apps` — qualité du code.
2. `uv run pytest -v` — 20 tests unitaires & d'intégration (parsing, OCR, API, migration).
3. `uv run python scripts/s04_benchmark.py --no-rerank --check-thresholds` — **garde-fou anti-régression** (`hybrid Recall@4 >= 0.85`).

---

## 5. Réindexation sans coupure & Rollback (`s06_migrate.py`)
Principe **Blue/Green par alias Qdrant** :
1. Construire `atlas_kb_v2` à côté de `atlas_kb_v1` (sans toucher la prod).
2. Vérifier que la nouvelle collection est non vide et valide.
3. Basculer l'alias `atlas_kb` atomiquement vers `atlas_kb_v2`.
4. En cas d'incident -> `--rollback atlas_kb_v1` (**instantané**).

---

## 6. À retenir & prochaine séance
- Un RAG industrialisé est **conteneurisé**, **testé automatiquement** et **réversible**.
- **Séance 7 (finale)** : observabilité (traces JSONL / Langfuse), sécurité (prompt injection, mode dégradé), **limites du RAG** (requêtes tabulaires avec DuckDB) et défi de diagnostic.
