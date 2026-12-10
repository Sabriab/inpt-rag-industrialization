# Séance 2 — Premier RAG fiable (Tutoriel pas-à-pas)

**Objectif** : passer de la recherche sémantique (Séance 1) à un pipeline RAG complet, reproductible, qui cite ses sources vérifiées et sait s'abstenir quand la preuve manque.

**Durée** : 3 heures (20 min cadrage, 45 min ingestion/recherche, 45 min prompt/génération/validation, 40 min expériences d'échec, 30 min correction/bilan).

---

## 1. Prérequis et installation (depuis zéro)

```bash
cd inpt-rag-industrialization
uv sync --all-extras
cp .env.example .env
```

Dans `.env`, renseigner `GROQ_API_KEY` (compte gratuit sur https://console.groq.com, sans carte bancaire) et laisser `GROQ_MODEL=llama-3.1-8b-instant`.
**Sans clé Groq** : tous les scripts acceptent `--offline` (mode extractif local) et `uv run pytest` tourne 100 % hors ligne.

Vérifier l'installation :
```bash
uv run pytest -v
```
Sortie attendue : `7 passed` en moins de 1 seconde.

---

## 2. Architecture minimale du socle (`src/rag_lab/`)

Aucun framework d'orchestration : uniquement des fonctions Python lisibles et testables.

| Fichier | Rôle | Contrat clé |
|---|---|---|
| `documents.py` | Charge `data/corpus/*.md` avec front-matter YAML | `load_markdown_corpus(dir) -> list[Document]` |
| `tokens.py` | Compte les tokens (estimation rapide ou tokenizer E5) | `count_tokens(text) -> int` |
| `chunking.py` | Découpage `fixed` vs `section` avec provenance | `Chunk(chunk_id="PC200-MAN#000", doc_id, version, section, text)` |
| `embeddings.py` | Encodeur unique `intfloat/multilingual-e5-small` (FastEmbed ONNX CPU) | Préfixes `passage: ` et `query: `, vecteurs L2-normalisés |
| `index.py` | Index dense exact en mémoire (NumPy) | `DenseIndex.search(qv, k) -> list[Hit]` |
| `prompt.py` | Assemblage du contexte numéroté sous budget de tokens | `build_context(hits, budget) -> (context, used_hits)` |
| `llm.py` | Appel Groq (`httpx` + timeout + retry) + doubles hors ligne | `GroqClient`, `ExtractiveLLM`, `ScriptedLLM` |
| `answer.py` | Parsing JSON et validation stricte des citations | `parse_answer(raw, n) -> answered \| abstained \| invalid_citation \| parse_error` |
| `engine.py` | Chaîne explicite : `retrieve -> build_context -> chat -> parse_answer` | `RagEngine.ask(question) -> RagResponse` |

### Décisions techniques importantes
1. **Pourquoi FastEmbed ONNX au lieu de SentenceTransformers ?** Même modèle `intfloat/multilingual-e5-small`, vecteurs strictement identiques (cosinus `1.000000`, vérifié dans `docs/verification.md`), mais sans PyTorch (~2 Go économisés pour le futur déploiement).
2. **Pourquoi `embed_text` inclut-il le titre et la section ?** Sans titre/section, un chunk contenant « Pression max : 16 bar » ne mentionne parfois plus le nom de l'équipement (`PC-200`).
3. **Pourquoi un JSON strict et une validation des IDs ?** Un LLM peut inventer `[5]` quand on ne lui a envoyé que 3 extraits, ou répondre sans source. `parse_answer()` rejette systématiquement ces cas.

---

## 3. Exécuter le pipeline pas-à-pas

### Étape A — Poser une question (contexte et réponse séparés)
```bash
# Avec Groq (si GROQ_API_KEY est défini dans .env)
uv run python scripts/s02_ask.py "Quelle est la pression maximale au refoulement de la pompe PC-200 ?"

# Sans clé API (mode hors ligne)
uv run python scripts/s02_ask.py --offline "Quelle est la pression maximale au refoulement de la pompe PC-200 ?"
```

Vérifier :
- Le contexte affiche des blocs `[1] PC200-MAN#000 | ...`.
- La réponse indique `Statut : answered` et `Sources : ['PC200-MAN#000']`.

### Étape B — Tester l'abstention (question hors corpus)
```bash
uv run python scripts/s02_ask.py "Quelle est la pression maximale de la pompe PC-300 ?"
```
Avec Groq, le modèle doit répondre `abstained` (`insufficient_evidence: true`), même si les chunks de la pompe `PC-200` sont récupérés dans le contexte.

### Étape C — Mesurer l'impact du découpage et de `top_k`
```bash
uv run python scripts/s02_experiments.py
```

Résultats mesurés sur le corpus de référence (10 documents, ~2 624 tokens, 13 questions répondables) :
```text
Config           | Chunks | Recall@k (evidence)  | Manquées
------------------------------------------------------------------------
fixed-30-ov0     |     85 | 10/13 (76.9%)         | ['q04', 'q07', 'q10']
fixed-60-ov0     |     43 | 10/13 (76.9%)         | ['q04', 'q05', 'q10']
fixed-60-ov15    |     65 | 10/13 (76.9%)         | ['q03', 'q04', 'q10']
section-160      |     36 | 12/13 (92.3%)         | ['q04']
section-160-k5   |     36 | 13/13 (100.0%)        | []
```

### Étape D — Lancer la baseline complète (16 questions)
```bash
uv run python scripts/s02_ask.py --eval --offline
```

---

## 4. Dépannage fréquent

| Symptôme | Cause | Correctif |
|---|---|---|
| Premier lancement lent (~60 s) | Téléchargement unique du modèle ONNX E5 (465 Mo) dans `.cache/fastembed` | Normal ; les appels suivants prennent < 1 s |
| `LLMError: auth` | `GROQ_API_KEY` vide ou invalide | Vérifier `.env` ou passer `--offline` |
| `LLMError: rate_limit` (HTTP 429) | Quota Groq atteint (30 RPM / 6K TPM sur `llama-3.1-8b-instant`) | Attendre quelques secondes ou réduire le nombre de questions |
| `invalid_citation` | Le LLM a cité un numéro hors `1..n` ou omis `sources` | Vérifier le prompt système et la longueur du contexte |
