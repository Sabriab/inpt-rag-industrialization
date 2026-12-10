---
marp: true
theme: default
paginate: true
---

# Séance 7 — Production et limites du RAG
**INPT — Master Data & IA (Option Data Engineering)**
*Observabilité, sécurité, résilience et quand NE PAS utiliser le RAG*

---

## 1. Le problème du jour
> En production, tout finit par dériver : les données, les requêtes utilisateurs, et les API externes.

4 exigences avant de livrer un RAG réel :
1. **Observer** chaque requête (sans fuiter de secrets).
2. **Résister** aux pannes LLM et aux documents hostiles (prompt injection).
3. **Reconnaître les limites du RAG** (agrégations tabulaires exactes).
4. **Savoir diagnostiquer** rapidement d'où vient une mauvaise réponse.

---

## 2. Observabilité légère (`src/rag_lab/tracing.py`)
Chaque appel écrit une trace JSONL (`logs/traces.jsonl`) :
- `request_id`, `ts`, `route` (`rag` / `analytics`)
- `retrieved_chunk_ids` vs `cited_chunk_ids` -> **distingue bug de retrieval vs bug de génération**
- `timings`, `usage`, `error_class`
- **`redact_secrets()`** : masque automatiquement `gsk_...`, `sk-...`, `Bearer ...`.
- *Option cloud gratuite* : **Langfuse Hobby** (50k unités/mois, sans CB).

---

## 3. Sécurité & mode dégradé
- **Prompt injection indirecte** :
  - Les extraits sont isolés dans `<evidence>` comme données non fiables.
  - Le parseur rejette toute citation hors `[1..K]` (`status="invalid_citation"`).
- **Mode dégradé (`429` / timeout Groq)** :
  - L'application ne plante pas : elle retourne `status="llm_error"` **avec les extraits trouvés**.
- **Pas de SQL libre généré par LLM** : uniquement des fonctions paramétrées en lecture seule.

---

## 4. Quand NE PAS utiliser le RAG (`src/rag_lab/analytics.py`)
Question : *« Combien d'incidents et quel temps d'arrêt total sur PC-200 ? »*
- **RAG vectoriel (`top_k=4`)** : ne voit que 4 lignes sur 18 -> **résultat faux**.
- **Routeur + DuckDB en lecture seule** (`incidents.csv`) :
  - `PC-200` : **7 incidents**, **1 025 min** d'arrêt, moyenne **146,4 min** -> **exact en < 5 ms**.

```text
Question ──► route_question() ──┬── "analytics" ──► DuckDB (paramétré, read-only)
                                └── "rag"       ──► Qdrant Hybride + LLM cité
```

---

## 5. Défi final — 5 scénarios de production (`scripts/s07_challenge.py`)
1. Conflit révision obsolète (`rev C` vs `rev B`) -> filtre `status="active"` (S3)
2. PDF scanné -> OCR Tesseract (S3)
3. Agrégation tabulaire -> DuckDB (S7)
4. Question hors corpus -> abstention explicite (S2)
5. Prompt injection -> citation invalide bloquée (S2 + S7)

---

## 6. Synthèse du cours (Séances 2 -> 7)
- **S2** : Chunking avec provenance, contexte borné, JSON cité, abstention.
- **S3** : PDF, OCR, DOCX, Qdrant persistant, sync incrémentale SHA-256.
- **S4** : Évaluation chiffrée (Recall@K, MRR, latence), hybride RRF, arbitrage reranker.
- **S5** : Séparation offline/online, FastAPI + Streamlit, budget RAM mesuré (960 Mo).
- **S6** : Docker multi-stage, Compose, GitHub Actions CI, migration sans coupure.
- **S7** : Traces JSONL, sécurité, mode dégradé, DuckDB pour le structuré.
