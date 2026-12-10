---
marp: true
theme: default
paginate: true
---

# Séance 4 — Évaluation et optimisation
**INPT — Master Data & IA (Option Data Engineering)**
*Mesurer avant d'optimiser : qualité, latence, mémoire et quotas*

---

## 1. Le problème du jour
> Sans mesure reproductible, changer un retriever, un chunking ou un modèle peut dégrader le produit silencieusement.

- « Ça a l'air mieux sur mes 2 questions de test » ≠ ingénierie.
- Objectif : un **benchmark versionné**, exécutable en 1 commande, qui sépare clairement :
  1. **Retrieval** (déterministe, 0 appel LLM, gratuit).
  2. **Génération** (bornée, coûteuse en tokens/quotas).

---

## 2. Construire un jeu d'évaluation utile (`questions.jsonl` v2)
20 questions structurées avec `dev` / `heldout` et preuves attendues `(doc_id, version, must_contain)` :
- **Factuelles & distracteurs** (`AC-55` vs `AC-58`)
- **Multi-documents & cross-lingual** (FR -> `VR12-MAN-EN`)
- **Multi-formats** (PDF natif, scan OCR, tableau Word)
- **Conflits de révisions** (rév. C active vs rév. B obsolète)
- **Sans réponse & ambiguës** (tester l'abstention !)

*Rappel* : **ANN recall** (HNSW vs exact, S1) ≠ **Recall@K de pertinence** (preuve retrouvée).

---

## 3. Métriques retrieval (0 appel API)
- **Recall@K** : proportion des preuves attendues présentes dans le top-K.
- **MRR@K** (*Mean Reciprocal Rank*) : `1 / rang` de la première bonne preuve (récompense le rang 1 vs rang 4).
- **Latence moyenne** (ms/requête) : indispensable pour les choix de déploiement.

---

## 4. Résultats mesurés sur CPU (`s04_benchmark.py`)
Corpus hétérogène (43 chunks, 17 questions répondables, `k=4`) :

| Configuration | Recall@4 | MRR@4 | Latence (ms) | Manquées |
|---|---:|---:|---:|---|
| `dense` (E5 seul) | 0,941 | 0,941 | 12,2 | `q04` |
| `sparse_bm25` | 1,000 | 0,971 | 2,4 | — |
| **`hybrid_rrf`** | **1,000** | **0,971** | **13,7** | — |
| `hybrid + rerank(12)` | 1,000 | **1,000** | **1 999,0** | — |

---

## 5. Décision d'ingénierie (compromis mesuré)
- Le reranker cross-encoder (`bge-reranker-v2-m3-int8`) porte le MRR à `1,000`...
- ...mais coûte **+2 secondes/requête sur CPU** (~145× plus lent) et **+570 Mo de RAM**.
- **Choix retenu** : `hybrid_rrf` par défaut en ligne ; reranker **optionnel** (off sur hébergement gratuit).

---

## 6. Évaluation génération & garde-fou CI
- **Génération** (échantillon capé `--max-gen`) : validité des citations, abstention sur questions hors corpus, présence des faits clés, tokens consommés + relecture humaine.
- *Biais LLM-as-a-Judge* : préfère les réponses longues, variance entre modèles, consomme du quota.
- **Seuil de régression** : `--check-thresholds` échoue si `Recall@4 < 0.85` -> prêt pour la CI (Séance 6).
- **Séance 5** : exposer ce moteur via FastAPI + Streamlit et mesurer son empreinte RAM au déploiement.
