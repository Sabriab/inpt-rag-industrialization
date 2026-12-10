# Séance 6 — TP Étudiant : Industrialisation et automatisation

## Problème du jour
« Ça marche sur ma machine » ne tient pas en équipe ni en production : un changement de chunking ou de modèle casse silencieusement le retrieval, et un `recreate=True` en direct coupe le service pendant la réindexation.

---

## Partie 1 — Conteneurisation multi-stage (`Dockerfile` & `compose.yaml`) (55 min)

### Exercice 6.1 — Lire et auditer le `Dockerfile`
1. Ouvrez `Dockerfile` et `.dockerignore`.
2. Quelles sont les différences entre les targets `runtime` et `ingest` ?
3. Pourquoi utilise-t-on `USER appuser` et un volume `fastembed_cache` dans `compose.yaml` ?
4. Pourquoi `.env`, `.venv` et `.qdrant` sont-ils exclus dans `.dockerignore` ?

### Exercice 6.2 — Démarrer la stack complète avec Docker Compose
```bash
docker compose config --quiet
docker compose up -d qdrant
docker compose --profile ingest run --rm ingest
docker compose up -d api ui
curl -s http://localhost:8000/health
```
1. Vérifiez que l'API retourne `points: 43` et que l'UI répond sur `http://localhost:8501`.
2. Redémarrez le conteneur `qdrant` (`docker compose restart qdrant`) : les 43 points sont-ils conservés ? Pourquoi ?

---

## Partie 2 — CI reproductible sans clé API (`.github/workflows/ci.yml`) (45 min)

### Exercice 6.3 — Reproduire le pipeline CI en local
Exécutez les 3 étapes de `.github/workflows/ci.yml` :
```bash
uv run ruff check src tests scripts apps
uv run pytest -v
uv run python scripts/s04_benchmark.py --no-rerank --check-thresholds
```
1. Pourquoi la CI n'appelle-t-elle pas l'API Groq ?
2. Cassez volontairement un seuil (ou filtrez mal un document dans `store.py`) et observez la CI échouer localement ; puis annulez votre modification.

---

## Partie 3 — Réindexation sans coupure et rollback (40 min)

### Exercice 6.4 — Blue/Green sur Qdrant via alias (`scripts/s06_migrate.py`)
1. Lisez `scripts/s06_migrate.py` et `tests/test_s06_industrial.py`.
2. Exécutez `uv run pytest tests/test_s06_industrial.py -v`.
3. Avec Qdrant Server actif (`QDRANT_URL=http://localhost:6333`), créez `atlas_kb_v1`, puis migrez l'alias `atlas_kb` vers `atlas_kb_v2`, puis faites un `--rollback atlas_kb_v1`.
4. Pourquoi est-ce préférable à `s03_ingest.py --recreate` sur la collection en production ?
