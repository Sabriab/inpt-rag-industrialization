# Séance 4 — Évaluation et optimisation (Tutoriel pas-à-pas)

**Objectif** : construire une boucle d'évaluation reproductible (retrieval sans API + génération bornée), comparer `dense`, `sparse (BM25)`, `hybrid (RRF)` et `hybrid + rerank` sur CPU, puis choisir la configuration de production sur la base de **mesures réelles**.

**Durée** : 3 heures (25 min jeu d'évaluation, 45 min métriques retrieval, 40 min reranker CPU, 40 min évaluation génération + profilage, 30 min rapport/décision).

---

## 1. Jeu d'évaluation versionné (`data/eval/questions.jsonl` — v2)

20 questions réparties en `dev` et `heldout` :
- `factoid`, `distractor` (`AC-55` vs `AC-58`), `cross_lingual` (FR -> doc EN `VR12-MAN-EN`), `multi_doc` (`INC-2024-031` + `PLAN-MAINT`).
- `pdf_native` (`TB400-MAN`), `pdf_ocr` (`NT-2024-09-SCAN`), `docx_table` (`PROC-HYDRO`).
- `version_conflict` (`PC200-MAN` rév. C active vs rév. B obsolète).
- `unanswerable` (`PC-300`, coût garniture) et `ambiguous` (graissage sans préciser la pompe).

> **Distinction fondamentale** : ne pas confondre le **recall ANN** (HNSW vs recherche exacte, vu en Séance 1) et le **Recall@K de pertinence** (est-ce que les preuves attendues figurent dans les `K` chunks renvoyés ?).

---

## 2. Nouveaux modules (`src/rag_lab/`)

- **`evaluate.py`** :
  - `recall_at_k(hits, gold, k)` et `mrr_at_k(hits, gold, k)` : déterministes, 0 appel API.
  - `evaluate_retrieval(questions, search_fn, k)` : agrège Recall@K, MRR@K, latence moyenne et liste les questions manquées.
  - `evaluate_generation(questions, engine, max_questions)` : mesure validité des citations, taux d'abstention, présence des mots-clés attendus, latence et tokens (plafonné par `--max-gen` pour respecter les quotas Groq).
- **`rerank.py`** :
  - `CrossEncoderReranker` (`BAAI/bge-reranker-v2-m3-int8`, ONNX INT8 CPU multilingue via FastEmbed).
  - `LexicalOverlapReranker` (double hors ligne pour les tests unitaires).

---

## 3. Commandes pas-à-pas

### Étape A — Tests unitaires des métriques et du reranker
```bash
uv run pytest -v
```
Sortie attendue : `15 passed`.

### Étape B — Lancer le benchmark complet (dense, BM25, hybride RRF, hybride + reranker)
```bash
uv run python scripts/s04_benchmark.py --k 4 --candidates 12 --check-thresholds
```

Résultats mesurés sur CPU (20 questions, 17 répondables, corpus v2 de 43 chunks) :
```text
Config                   | Recall@4  | MRR@4   | Lat (ms) | Missed
----------------------------------------------------------------------------------
dense                    |     0.941 |   0.941 |     12.2 | ['q04']
sparse_bm25              |     1.000 |   0.971 |      2.4 | []
hybrid_rrf               |     1.000 |   0.971 |     13.7 | []
hybrid+rerank(12)        |     1.000 |   1.000 |   1999.0 | []
```
Le rapport CSV est écrit dans `artifacts/benchmark_s04.csv`.

### Étape C — Évaluation génération bornée (hors ligne ou Groq)
```bash
# Hors ligne (0 quota)
uv run python scripts/s04_benchmark.py --no-rerank --with-generation --max-gen 8 --offline

# Avec Groq (capé à 6 questions pour rester sous les limites RPM/TPM)
uv run python scripts/s04_benchmark.py --no-rerank --with-generation --max-gen 6
```

---

## 4. Décision d'architecture issue des mesures
- **Configuration retenue en ligne** : `hybrid_rrf` (`Recall@4 = 1.000`, `MRR@4 = 0.971`, **13,7 ms/requête**).
- **Reranker cross-encoder (`bge-reranker-v2-m3-int8`)** : améliore `MRR@4` à `1.000`, mais multiplie la latence par **~145×** (`~2 000 ms` sur CPU) et ajoute ~570 Mo en mémoire. Il reste donc **optionnel** (désactivé par défaut pour l'hébergement gratuit de la Séance 5).
- **Seuil de régression CI** (réutilisé en Séance 6) : `hybrid_rrf Recall@4 >= 0.85` (`--check-thresholds`).
