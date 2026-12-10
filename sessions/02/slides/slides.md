---
marp: true
theme: default
paginate: true
---

# Séance 2 — Premier RAG fiable
**INPT — Master Data & IA (Option Data Engineering)**
*De la recherche sémantique à une réponse citée, vérifiée et bornée*

---

## 1. Le problème du jour
> Une recherche sémantique qui renvoie de « bons » scores ne garantit pas une réponse correcte.

- Question posée : *« Quelle est la pression maximale de la pompe **PC-300** ? »*
- Le retriever renvoie `PC200-MAN#000` (score cosinus > 0.85).
- Un LLM non cadré répond : **« 16 bar »** — faux, c'est la PC-200 !

**Réflexe d'ingénieur** : face à une mauvaise réponse, toujours distinguer :
1. **Retrieval** (la bonne preuve a-t-elle été trouvée ?)
2. **Contexte** (est-elle arrivée intacte dans le prompt ?)
3. **Génération** (le LLM l'a-t-il respectée et citée ?)

---

## 2. Cas d'étude : Station industrielle Atlas
- Un seul projet cumulatif de la Séance 2 à la Séance 7.
- Corpus initial (`data/corpus/`) : **10 documents Markdown** (~2 600 tokens) :
  - Manuels (`PC200-MAN`, `AC55-DS`, `VR12-MAN-EN`)
  - Procédures (`PROC-CONS`, `PROC-PURGE`, `HSE-RULES`)
  - Incidents et maintenance (`INC-2024-031`, `INC-2024-047`, `PLAN-MAINT`, `FAQ-MAINT`)
- Pièges réalistes : tableaux comparatifs (`AC-55` vs `AC-58`), bilingue FR/EN, questions multi-documents, questions sans réponse (`PC-300`), questions ambiguës.

---

## 3. Pourquoi un RAG plutôt que tout mettre dans le prompt ?
Notre corpus tient dans 131K tokens. Alors pourquoi un RAG ?

| Critère | Tout dans le prompt | RAG (`top_k=4`) |
|---|---|---|
| Tokens / requête | ~3 000+ (croît avec le corpus) | ~500 (constant) |
| Débit Groq Free (6 000 TPM) | **~2 req/min max** | **~10 req/min** |
| Passage à 10 000 documents | Impossible | Identique |
| Provenance & droits d'accès | Difficile | Native par chunk |

*Le Long Context complète le RAG, il ne remplace pas l'architecture d'accès aux données.*

---

## 4. Architecture minimale (`src/rag_lab/`)
Pas de framework magique — 4 étapes explicites et testables :

```text
Documents (.md) ──► Chunking + Provenance (PC200-MAN#000)
                        │
                        ▼  E5-small (FastEmbed ONNX, préfixes passage:/query:)
                   Index dense (NumPy)
                        │  top-k
                        ▼
              Contexte numéroté [1]..[n] (budget tokens)
                        │
                        ▼  Groq API (JSON strict, temp=0)
              Validation citations + Abstention
```

---

## 5. Deux garde-fous indispensables
1. **Provenance dès le chunking** :
   - ID stable (`PC200-MAN#002`), version, section.
   - `embed_text = titre + section + texte` pour ne pas perdre l'équipement.
2. **Validation côté code (`parse_answer`)** :
   - Format JSON strict : `{"answer", "sources", "insufficient_evidence"}`.
   - Statuts explicites : `answered`, `abstained`, `invalid_citation`, `parse_error`, `llm_error`.
   - **Ne jamais faire confiance à une citation non vérifiée.**

---

## 6. Expériences mesurées en TP
Comparaison sur 13 questions répondables (`scripts/s02_experiments.py`) :

| Config | Chunks | Recall@k (preuve exacte) | Manquées |
|---|---:|---:|---|
| `fixed-30-ov0` (k=3) | 85 | 10/13 (76,9 %) | `q04`, `q07`, `q10` |
| `fixed-60-ov15` (k=3) | 65 | 10/13 (76,9 %) | `q03`, `q04`, `q10` |
| `section-160` (k=3) | 36 | **12/13 (92,3 %)** | `q04` |
| `section-160` (k=5) | 36 | **13/13 (100 %)** | — |

- Couper à taille fixe casse les tableaux et sépare la cause de l'équipement.
- L'overlap excessif peut remplir le top-3 avec des quasi-doublons.

---

## 7. À retenir & prochaine séance
- Le code vit dans un paquet Python (`src/rag_lab/`) avec tests hors ligne (`pytest`).
- Toujours inspecter **le contexte envoyé** avant de retoucher le prompt.
- **Limites actuelles** : corpus 100 % Markdown propre, index recalculé en mémoire à chaque lancement, pas de gestion des mises à jour ni des révisions obsolètes.
- **Séance 3** : PDF natifs, scans (OCR Tesseract), Word, versions contradictoires et index persistant **Qdrant**.
