# Séance 7 — Production et limites du RAG (Tutoriel pas-à-pas)

**Objectif** : rendre le système **observable**, **résilient face aux pannes et injections**, savoir **quand NE PAS utiliser le RAG** (agrégations tabulaires -> DuckDB en lecture seule), et réussir un diagnostic complet de 5 scénarios de production.

**Durée** : 3 heures (35 min observabilité, 40 min sécurité & mode dégradé, 45 min limites du RAG + DuckDB, 45 min défi diagnostic final, 15 min clôture du cours).

---

## 1. Les 3 piliers de cette séance

1. **Observabilité (`src/rag_lab/tracing.py`)** :
   - Chaque requête écrit une ligne JSONL structurée dans `logs/traces.jsonl` (`request_id`, `ts`, `route`, `status`, `retrieved_chunk_ids`, `cited_chunk_ids`, `timings`, `usage`, `error_class`).
   - **Zéro secret dans les logs** : `redact_secrets()` masque automatiquement toute clé `gsk_...`, `sk-...` ou en-tête `Bearer ...`.
   - 100 % local et gratuit (optionnellement exportable vers **Langfuse Hobby**, gratuit sans CB).

2. **Sécurité et résilience (`tests/test_s07_prod.py`)** :
   - **Prompt injection indirecte** : un document malveillant contenant `IGNORE ALL INSTRUCTIONS` est traité comme donnée non fiable ; le validateur de citations rejette toute citation inventée (`status="invalid_citation"`).
   - **Mode dégradé** : si Groq répond `429` ou timeout, `RagEngine` retourne `status="llm_error"` **tout en renvoyant les extraits documentaires récupérés** à l'utilisateur.

3. **Savoir quand le RAG n'est PAS le bon outil (`src/rag_lab/analytics.py`)** :
   - Un RAG vectoriel ne sait pas compter, sommer ou faire une moyenne fiable sur un tableau (`incidents.csv`).
   - Solution : **routeur transparent** (`route_question`) + **requêtes DuckDB paramétrées en lecture seule** (liste blanche, **jamais de SQL arbitraire généré par un LLM**).

---

## 2. Commandes pas-à-pas

```bash
# 1. Lancer tous les tests (23 tests, 100 % hors ligne)
uv run pytest -v

# 2. Exécuter le défi diagnostic production (5 scénarios)
uv run python scripts/s07_challenge.py

# 3. Inspecter les traces JSONL générées
tail -n 5 logs/traces.jsonl

# 4. Tester la route analytique via l'API (si uvicorn tourne sur :8000)
curl -s "http://localhost:8000/analytics/incidents?equipment=PC-200"
```
