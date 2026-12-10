# Séance 4 — TP Étudiant : Évaluation et optimisation

## Problème du jour
Modifier un modèle d'embeddings, un chunking ou un prompt **sans mesure** peut dégrader silencieusement le produit sur des cas que vous ne testez pas à la main.

---

## Partie 1 — Jeu d'évaluation et métriques retrieval (70 min)

### Exercice 4.1 — Inspecter `questions.jsonl` (v2)
1. Ouvrez `data/eval/questions.jsonl` et comptez les questions par `category` et par `split` (`dev` vs `heldout`).
2. Pourquoi garde-t-on un split `heldout` séparé du `dev` ?
3. Expliquez la différence entre **ANN recall** (Séance 1) et **Recall@K de pertinence**.

### Exercice 4.2 — Implémenter `recall_at_k` et `mrr_at_k`
Dans `src/rag_lab/evaluate.py`, implémentez :
- `recall_at_k(hits, gold, k)` : fraction des éléments `gold` présents dans `hits[:k]` (via `evidence_matched`).
- `mrr_at_k(hits, gold, k)` : `1 / rang` du premier hit correspondant à un élément `gold` dans `hits[:k]` (sinon `0.0`).

Vérifiez avec :
```bash
uv run pytest tests/test_s04_eval.py -v
```

### Exercice 4.3 — Comparer dense, BM25 et hybride RRF (sans LLM)
Exécutez :
```bash
uv run python scripts/s04_benchmark.py --no-rerank --k 4
```
1. Quelle question échoue en `dense` seul et réussit en `sparse_bm25` / `hybrid_rrf` ? Pourquoi ?
2. Pourquoi ne pas utiliser `sparse_bm25` seul en production ? (Pensez aux paraphrases et au cross-lingual FR -> EN.)

---

## Partie 2 — Reranking cross-encoder sur CPU (40 min)

### Exercice 4.4 — Mesurer le gain et le coût du reranker
1. **Prédiction** : que va-t-il arriver à `MRR@4` et à la latence moyenne si on ajoute un cross-encoder sur 12 candidats sur CPU ?
2. Exécutez :
   ```bash
   uv run python scripts/s04_benchmark.py --k 4 --candidates 12
   ```
3. Comparez avec `--candidates 6` : comment évolue la latence ?
4. **Décision** : activeriez-vous ce reranker par défaut sur un hébergement gratuit (690 Mo – 2,7 Go RAM, CPU partagé) ? Justifiez avec vos chiffres.

---

## Partie 3 — Évaluation génération bornée et seuils de régression (40 min)

### Exercice 4.5 — Évaluer la génération sans exploser les quotas
```bash
uv run python scripts/s04_benchmark.py --no-rerank --with-generation --max-gen 6 --offline
```
Si vous avez une clé Groq dans `.env`, relancez **sans `--offline`** sur `--max-gen 6`.
1. Comparez `abstention_rate`, `citation_valid_rate` et `answer_match_rate`.
2. Vérifiez manuellement 3 réponses : le contrôle par mots-clés (`answer_contains`) suffit-il toujours ? Quels sont les biais d'un « LLM-as-a-Judge » ?

### Exercice 4.6 — Porte de non-régression
```bash
uv run python scripts/s04_benchmark.py --no-rerank --check-thresholds
```
Expliquez comment cette commande servira de garde-fou automatique dans GitHub Actions en Séance 6.
