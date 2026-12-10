# Séance 6 — Industrialisation et automatisation (Tutoriel pas-à-pas)

**Objectif** : rendre le projet reproductible sur n'importe quelle machine via **Docker + Docker Compose**, automatiser les garde-fous qualité dans **GitHub Actions CI**, et maîtriser la **réindexation sans coupure + rollback** par alias Qdrant.

**Durée** : 3 heures (30 min Docker multi-stage, 45 min Compose multi-services, 45 min CI GitHub Actions, 40 min migration/rollback, 20 min synthèse).

---

## 1. Architecture Docker Compose (`compose.yaml`)

```text
docker compose --profile ingest run --rm ingest
          │ (one-shot: PDF + OCR + DOCX)
          ▼
   [qdrant :6333] ◄──── volume persistant `qdrant_data`
          ▲
          │ HTTP
   [api :8000]   ◄──── volume cache `fastembed_cache` (évite de re-télécharger E5)
          ▲
          │ HTTP (RAG_API_URL=http://api:8000)
   [ui :8501]
```

Pourquoi `Dockerfile` a **deux cibles (`runtime` et `ingest`)** ?
- `runtime` (API + UI) n'installe ni Tesseract, ni PyMuPDF, ni python-docx -> image plus légère et démarrage plus rapide.
- `ingest` (profil `ingest`) ajoute Tesseract OCR et tourne en **tâche ponctuelle (`run --rm`)** puis s'arrête.
- Le serveur **Qdrant** supprime le verrou mono-processus de `.qdrant` local : l'ingestion et l'API peuvent enfin partager la même base.

---

## 2. Commandes pas-à-pas

### Étape A — Valider la configuration Compose et lancer la stack
```bash
docker compose config --quiet
docker compose up -d qdrant
docker compose --profile ingest run --rm ingest
docker compose up -d api ui
```
Vérifier :
```bash
curl -s http://localhost:8000/health
```
Puis ouvrir l'interface sur `http://localhost:8501`.

### Étape B — Arrêter proprement (en gardant les données)
```bash
docker compose down          # garde qdrant_data et fastembed_cache
# docker compose down -v     # réinitialise tout (volumes inclus)
```

### Étape C — Exécuter localement exactement ce que lance la CI (`.github/workflows/ci.yml`)
```bash
uv run ruff check src tests scripts apps
uv run pytest -v
uv run python scripts/s04_benchmark.py --no-rerank --check-thresholds
```
Zéro clé API requise : la CI vérifie le lint, les tests unitaires/d'intégration et le seuil minimal de rappel (`hybrid Recall@4 >= 0.85`).

### Étape D — Migration d'index sans coupure et rollback (alias Qdrant)
Avec Qdrant Server lancé (`QDRANT_URL=http://localhost:6333`) :
```bash
QDRANT_URL=http://localhost:6333 uv run python scripts/s06_migrate.py --target atlas_kb_v1 --chunk-size 160
QDRANT_URL=http://localhost:6333 uv run python scripts/s06_migrate.py --target atlas_kb_v2 --chunk-size 120
# Retour arrière instantané (0 s de réindexation) :
QDRANT_URL=http://localhost:6333 uv run python scripts/s06_migrate.py --rollback atlas_kb_v1
```
