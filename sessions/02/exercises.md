# Séance 2 — TP Étudiant : Premier RAG fiable

## Contexte
Vous construisez l'assistant de documentation technique de la **station industrielle Atlas** (`data/corpus/` : 10 documents de maintenance, manuels, procédures, rapports d'incidents).
Le corpus complet ne fait que ~2 600 tokens aujourd'hui, mais il grandira en Séance 3 (PDF, scans, Word, nouvelles révisions).

> **Règle d'or** : avant chaque expérience, **prédisez** ce qui va se passer, puis **observez** et **diagnostiquez** si l'erreur vient du *retrieval*, de l'*assemblage du contexte* ou de la *génération*.

---

## Partie 1 — Découpage avec provenance (45 min)

### Exercice 2.1 — Inspecter le corpus et implémenter `pack_units`
1. Ouvrez 2 fichiers dans `data/corpus/` (`PC200-MAN.md` et `AC55-DS.md`). Notez les métadonnées en en-tête (`doc_id`, `version`, `equipment`).
2. Dans `src/rag_lab/chunking.py`, implémentez `pack_units(units, max_tokens, overlap, sep)` :
   - Regrouper les unités (mots ou lignes) sans dépasser `max_tokens` (via `count_tokens`).
   - Si `overlap > 0`, reprendre les `overlap` dernières unités au début de la fenêtre suivante.
3. Implémentez `chunk_document(doc, strategy, max_tokens, overlap)` pour supporter :
   - `strategy="fixed"` : fenêtre glissante sur les mots (section = `"-"`).
   - `strategy="section"` : découpage par titre `##`, puis `pack_units` par lignes si une section est trop longue.
   - Chaque chunk reçoit un identifiant stable `f"{doc.doc_id}#{i:03d}"`.
4. **Question** : pourquoi `Chunk.embed_text` préfixe-t-il le texte avec `title` et `section` ?

### Exercice 2.2 — Recherche dense exacte
1. Dans `src/rag_lab/index.py`, implémentez `DenseIndex.search(query_vector, k)`.
   - Indice : les vecteurs E5 sont L2-normalisés -> le cosinus est un simple produit matriciel `self.vectors @ query_vector`.
2. Vérifiez avec `uv run pytest tests/test_s02_rag.py -k "chunking or corpus"`.

---

## Partie 2 — Contexte borné, citations vérifiées et abstention (45 min)

### Exercice 2.3 — Assemblage sous budget de tokens
Dans `src/rag_lab/prompt.py`, implémentez `build_context(hits, token_budget)` :
- Numérotez chaque extrait `[1]`, `[2]`, ... dans l'ordre du classement.
- Arrêtez d'ajouter des extraits dès que le budget serait dépassé (en gardant au moins 1 extrait si `hits` est non vide).
- Retournez `(context_str, used_hits)`.

### Exercice 2.4 — Validation stricte des réponses
Dans `src/rag_lab/answer.py`, implémentez `parse_answer(raw, n_evidence)` :
- JSON invalide ou sans clé `"answer"` -> `status="parse_error"`.
- `"insufficient_evidence": true` -> `status="abstained"`.
- `sources` vide ou contenant un numéro hors `1..n_evidence` -> `status="invalid_citation"`.
- Sinon -> `status="answered"`.

Vérifiez tous les tests unitaires :
```bash
uv run pytest -v
```

### Exercice 2.5 — Premier appel de bout en bout
Exécutez :
```bash
uv run python scripts/s02_ask.py "Quelle est la pression maximale au refoulement de la pompe PC-200 ?"
uv run python scripts/s02_ask.py "Quelle est la pression maximale de la pompe PC-300 ?"
```
(Ajoutez `--offline` si vous n'avez pas encore de clé Groq.)

**Observation** : comparez les extraits récupérés et la réponse pour `PC-200` vs `PC-300`. Que se passe-t-il avec `--offline` sur `PC-300` ? Pourquoi ?

---

## Partie 3 — Expériences et diagnostic d'échecs (40 min)

### Exercice 2.6 — Impact de la stratégie de chunking et de `top_k`
1. **Prédiction** : entre `fixed-30-ov0`, `fixed-60-ov15` et `section-160`, quelle stratégie aura le meilleur Recall@3 sur les 13 questions répondables ?
2. **Exécution** :
   ```bash
   uv run python scripts/s02_experiments.py
   ```
3. **Diagnostic** : inspectez la question `q04` (*« Quelle est la cause de l'incident 2024-031 ? »*) en lançant :
   ```bash
   uv run python scripts/s02_ask.py --offline --top-k 3 "Quelle est la cause de l'incident 2024-031 ?"
   ```
   Pourquoi `q04` échoue-t-elle à `k=3` et réussit-elle à `k=5` ? Est-ce une erreur de retrieval, de contexte ou de génération ?

### Exercice 2.7 — RAG vs tout envoyer dans le prompt (Long Context)
Notre corpus actuel fait ~2 624 tokens : il tient largement dans la fenêtre de 131K tokens de Groq.
1. Citez **3 raisons concrètes** pour lesquelles envoyer tout le corpus dans le prompt cesse de fonctionner en production (coût/TPM, latence, provenance, droits d'accès, mise à jour).
2. Calculez combien de requêtes par minute vous pourriez envoyer sur le free tier Groq (`llama-3.1-8b-instant` = 6 000 TPM) si chaque prompt contenait 2 600 tokens de corpus.

### Exercice 2.8 — Injection d'un distracteur et question ambiguë
Testez :
```bash
uv run python scripts/s02_ask.py "Quelle est la pression de service maximale du compresseur AC-55 ?"
uv run python scripts/s02_ask.py "Quelle est la fréquence de graissage de la pompe ?"
```
- Sur `AC-55`, le tableau contient aussi `AC-58` (13 bar). Le modèle confond-il les deux ?
- Sur la fréquence de graissage *sans préciser le modèle*, le document `FAQ-MAINT` indique que cela dépend du modèle. Que répond votre système ?

---

## Livrable de fin de séance
- `uv run pytest -v` passe (7/7).
- Un court tableau de vos observations (chunking, `q04`, `PC-300`, calcul TPM).
