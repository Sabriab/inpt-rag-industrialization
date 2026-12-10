# Séance 5 — Service applicatif et premier déploiement (Tutoriel pas-à-pas)

**Objectif** : transformer le moteur Python en une vraie application découpée (**ingestion offline**, **moteur `rag_lab`**, **API FastAPI**, **UI Streamlit**), mesurer son empreinte mémoire réelle et préparer le déploiement gratuit.

**Durée** : 3 heures (25 min architecture, 45 min FastAPI, 35 min Streamlit, 50 min mesures RAM & déploiement, 25 min vérifications/secrets/correction).

---

## 1. Séparation des responsabilités

| Couche | Fichier | Exécution | Dépendances lourdes (PDF/OCR) ? |
|---|---|---|---|
| Ingestion offline | `scripts/s03_ingest.py` | À la demande / batch | Oui (`pymupdf`, `python-docx`, `tesseract`) |
| Moteur RAG | `src/rag_lab/engine.py` | Importé par CLI, API ou UI | Non |
| Service API | `src/rag_lab/api.py` | `uvicorn` (stateless) | Non |
| Interface UI | `apps/streamlit_app.py` | `streamlit run` | Non (`apps/requirements-streamlit.txt`) |

**Règle d'or** : l'API ne lance **jamais** d'ingestion au démarrage (`lifespan` charge uniquement l'encodeur et le client Qdrant une seule fois).

---

## 2. Commandes pas-à-pas

### Étape A — Vérifier les tests de contrat API (hors ligne)
```bash
uv run pytest tests/test_s05_api.py -v
```
Sortie attendue : `3 passed` (`/health` sans fuite de secret, `/query` avec citations + preuves, erreur `422` sur question invalide).

### Étape B — Mesurer la RAM et la latence réelle (cold vs warm)
```bash
uv run python scripts/s05_measure_ram.py
```
Mesures relevées sur ce poste :
- RSS avant chargement : **132,8 Mo**
- RSS après chargement E5 + BM25 : **960,3 Mo** (init : `1,66 s`)
- Requête cold : `18,3 ms` · Requête warm : `13,5 ms`

### Étape C — Lancer l'API + l'UI en local
Terminal 1 :
```bash
uv run uvicorn rag_lab.api:app --port 8000
```
Terminal 2 :
```bash
curl -s http://localhost:8000/health
curl -s -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Quelle est la pression maximale de la pompe PC-200 ?", "top_k": 3}'
RAG_API_URL=http://localhost:8000 uv run streamlit run apps/streamlit_app.py
```

### Étape D — Déploiement gratuit (optionnel avec comptes personnels)
Suivre le guide détaillé dans `docs/deployment.md` (Qdrant Cloud Free + Streamlit Community Cloud + Groq Free).
