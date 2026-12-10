# Guide de déploiement (Local et Cloud gratuit)

## 1. Budget mémoire mesuré (`scripts/s05_measure_ram.py`)

Mesure réelle sur Linux x86_64 (CPU, Python 3.12, `fastembed` 0.9.1) :

| Étape | Temps | RAM résidente (RSS) |
|---|---:|---:|
| Avant chargement modèle | — | 132,8 Mo |
| Chargement E5 ONNX + BM25 + client Qdrant | 1,66 s | **960,3 Mo** |
| 1re requête (cold) | 18,3 ms | 960,3 Mo |
| Requête suivante (warm) | 13,5 ms | 960,3 Mo |

**Conséquence directe sur le choix d'hébergement** :
- Une instance gratuite limitée à **512 Mo RAM** (ex. Render Free) **ne peut pas** charger FastEmbed E5 en local (OOM garanti à ~960 Mo).
- Le reranker cross-encoder (`bge-reranker-v2-m3-int8`) ajoute encore ~570 Mo -> à exclure du chemin gratuit en ligne.
- L'ingestion (`pymupdf`, `python-docx`, `tesseract`) reste **strictement hors ligne**.

---

## 2. Mode 1 — Déploiement local complet (référence reproductible)

1. Ingérer le corpus une fois (hors ligne) :
   ```bash
   uv run python scripts/s03_ingest.py --recreate
   ```
2. Terminal 1 — Lancer l'API FastAPI (réutilise l'index `.qdrant`) :
   ```bash
   uv run uvicorn rag_lab.api:app --host 0.0.0.0 --port 8000
   ```
   Vérifier : `curl -s http://localhost:8000/health`
3. Terminal 2 — Lancer l'UI Streamlit en mode client API :
   ```bash
   RAG_API_URL=http://localhost:8000 uv run streamlit run apps/streamlit_app.py
   ```
   Ouvrir `http://localhost:8501`.

> **Attention** : ne lancez pas `s03_ingest.py` en même temps que l'API si vous utilisez Qdrant embarqué (`.qdrant`). En Séance 6, Docker Compose lance un vrai serveur Qdrant multi-clients.

---

## 3. Mode 2 — Démo Cloud gratuite (0 €, sans carte bancaire)

Architecture allégée : **Streamlit Community Cloud** (mode direct `RagEngine`, sans serveur FastAPI séparé) + **Qdrant Cloud Free** (1 Go RAM) + **Groq Free**.

### Étape 1 — Créer le cluster Qdrant Cloud Free
1. Aller sur https://cloud.qdrant.io -> *Create Cluster* -> sélectionner **Free** (1 Go RAM, sans CB).
2. Créer une clé API (*API Keys*) et noter `QDRANT_URL` et `QDRANT_API_KEY`.
3. Rappel : un cluster gratuit est suspendu après 7 jours d'inactivité et supprimé après 28 jours.

### Étape 2 — Ingérer le corpus vers Qdrant Cloud depuis votre poste (offline)
```bash
QDRANT_URL="https://<votre-cluster>.qdrant.io" \
QDRANT_API_KEY="<votre-cle>" \
uv run python scripts/s03_ingest.py --recreate
```

### Étape 3 — Déployer sur Streamlit Community Cloud
1. Pousser le code (sans `.env`, sans `sessions/*/instructor.md` ni `correction.md`) sur un dépôt GitHub.
2. Aller sur https://share.streamlit.io -> *Create app* :
   - **Main file path** : `apps/streamlit_app.py`
   - **Requirements** : copier ou pointer `apps/requirements-streamlit.txt` comme `requirements.txt` à la racine du dépôt de déploiement.
   - **Advanced settings -> Secrets** (format TOML) :
     ```toml
     GROQ_API_KEY = "gsk_..."
     GROQ_MODEL = "llama-3.1-8b-instant"
     QDRANT_URL = "https://<votre-cluster>.qdrant.io"
     QDRANT_API_KEY = "..."
     QDRANT_COLLECTION = "atlas_kb"
     ```
3. Cliquer sur *Deploy* et vérifier une requête + l'affichage des preuves.

> **Statut de validation** : le mode local (API + UI + mesure RSS) est vérifié directement dans ce dépôt. Le déploiement Streamlit Community Cloud + Qdrant Cloud nécessite un compte personnel et des clés : il est documenté et prêt, à valider lors du TP avec les comptes étudiants. Si la RAM Streamlit (~690 Mo min – 2,7 Go max) atteint sa borne basse avec E5 local (960 Mo), basculer sur le mode local Docker Compose (Séance 6) ou sur Qdrant Cloud Inference.
