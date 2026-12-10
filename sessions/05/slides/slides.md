---
marp: true
theme: default
paginate: true
---

# Séance 5 — Service applicatif et premier déploiement
**INPT — Master Data & IA (Option Data Engineering)**
*De scripts locaux à une application API + UI sous contrainte mémoire*

---

## 1. Le problème du jour
> Un code qui marche dans un notebook n'est pas un service déployable.

Ce qui casse au premier déploiement :
1. L'ingestion lourde (PDF, OCR) est mélangée au serveur web.
2. Le modèle d'embeddings est rechargé à chaque requête (ou fait exploser la RAM).
3. Les clés API finissent dans le dépôt Git ou dans les logs.
4. L'utilisateur voit une réponse sans pouvoir vérifier les sources.

---

## 2. Séparation propre des responsabilités
```text
[Offline]  scripts/s03_ingest.py (PDF, OCR, DOCX) ──► Qdrant (persistant)
                                                           ▲
[Online]   Streamlit UI ──(HTTP)──► FastAPI (/query) ──────┘
                                       │
                                       ▼
                                   Groq API (JSON cité)
```

- **Ingestion** : batch indépendant, dépendances lourdes.
- **API FastAPI** : stateless, initialise E5 + Qdrant **une fois** dans `lifespan`.
- **UI Streamlit** : appelle l'API en local (`RAG_API_URL`), ou le même `RagEngine` en direct sur Streamlit Cloud gratuit.

---

## 3. Contrats d'API (`src/rag_lab/api.py`)
- `GET /health` : état de la collection, nombre de points, modèle d'embeddings, mode LLM, **RAM RSS** — **zéro secret**.
- `POST /query` :
  - Entrée validée par Pydantic (`question`, `top_k`, `mode`, `equipment`, `active_only`).
  - Sortie typée : `status`, `answer`, `cited_chunk_ids`, `evidence[]`, `timings`, `usage`.
- Tests de contrat hors ligne (`TestClient` + `QdrantClient(":memory:")`).

---

## 4. Mesurer le budget RAM avant de déployer
Résultats réels mesurés (`scripts/s05_measure_ram.py`, CPU) :

| Étape | Latence | RAM (RSS) |
|---|---:|---:|
| Avant chargement modèle | — | 132,8 Mo |
| E5 ONNX + BM25 + Qdrant | 1,66 s | **960,3 Mo** |
| Requête à chaud | 13,5 ms | 960,3 Mo |

- **512 Mo RAM (ex. Render Free)** : **OOM garanti** avec E5 local !
- **Reranker (+570 Mo)** : gardé désactivé en hébergement gratuit.

---

## 5. Architecture locale vs démo Cloud gratuite
| | Local (référence) | Cloud gratuit (démo) |
|---|---|---|
| Vector DB | Qdrant local / Docker | Qdrant Cloud Free (1 Go, veille 7 j) |
| API + UI | FastAPI + Streamlit | Streamlit Cloud seul (`requirements-streamlit.txt`) |
| LLM | Groq Free (ou `--offline`) | Groq Free (`st.secrets`) |
| Coût | 0 € | 0 € (sans CB) |

---

## 6. À retenir & prochaine séance
- Toujours séparer ingestion offline et service online léger.
- Toujours mesurer la RAM réelle avant de promettre un hébergement.
- **Séance 6** : Docker, Docker Compose (Qdrant Server + API + UI), tests automatisés et pipeline **GitHub Actions CI**.
