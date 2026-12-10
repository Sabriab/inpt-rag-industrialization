---
marp: true
theme: default
paginate: true
---

# Séance 3 — Ingestion hétérogène et index persistant
**INPT — Master Data & IA (Option Data Engineering)**
*De fichiers bruts et révisions contradictoires à un index Qdrant fiable*

---

## 1. Le problème du jour
> Des entrées mal extraites ou un index périmé font échouer même le meilleur modèle.

Quatre pannes réelles en entreprise :
1. **PDF scanné** : `get_text()` renvoie une chaîne vide — document invisible !
2. **Tableau Word/PDF coupé** : on perd la colonne et l'unité (`24 bar` vs `348 psi`).
3. **Révision obsolète** : `PC200-MAN` rév. B (`14 bar`) contredit la rév. C (`16 bar`).
4. **Chunks fantômes** : ré-ingérer un document modifié ou supprimé sans nettoyer ses anciens points.

---

## 2. Pipeline d'ingestion unifié (`ingest.py`)
Tous les formats convergent vers un même contrat `Block` -> `Chunk` :

```text
.md   ──► front-matter + sections ##
.pdf  ──► PyMuPDF page/page ──► si texte < 25 car. ──► OCR Tesseract (CPU)
.docx ──► titres + paragraphes + tableaux en Markdown intact
.csv  ──► EXCLU du vectoriel (gardé structuré pour DuckDB, Séance 7)
```

Chaque `Chunk` transporte sa **provenance** : `chunk_id`, `doc_id`, `version`, `status`, `equipment`, `page`, `source_path`, `source_type`.

*Attention licence : PyMuPDF est AGPL-3.0 / commercial — acceptable en cours, à vérifier en entreprise.*

---

## 3. Limites de l'OCR (à ne pas confondre)
- **Tesseract CPU** suffit pour une note technique scannée propre (`NT-2024-09-SCAN.pdf`, < 1 s/page).
- L'OCR reste **offline** (jamais dans le serveur API online).
- **L'OCR ne comprend pas un schéma** (plan P&ID, courbes, flèches) : les documents visuels nécessitent un pipeline distinct (VLM ou métadonnées manuelles).

---

## 4. Index persistant Qdrant (`store.py`)
Un même code Python pour 3 déploiements :
- `:memory:` (tests `pytest`) · `path=".qdrant"` (local) · `url=...` (Docker / Qdrant Cloud Free 1 Go).

Chaque point contient :
- **ID déterministe** : `uuid5("rag-lab:" + chunk_id)`
- **Vecteur dense** : `intfloat/multilingual-e5-small` (384 dim, Cosinus, HNSW vu en S1)
- **Vecteur creux** : `Qdrant/bm25` (IDF) -> recherche hybride **RRF** native
- **Payload filtrable** : `status="active"`, `equipment="PC-200"`

---

## 5. Ingestion incrémentale & hygiène d'index
Pilotée par `.cache/ingest_manifest.json` (SHA-256 par fichier + config d'index) :

| Cas | Action | Résultat |
|---|---|---|
| Fichier inchangé | **No-op** | 0 ré-encodage, 0 doublon |
| Fichier modifié | `delete_by_source` + `upsert` | Anciens chunks purgés |
| Fichier supprimé | `delete_by_source` | Zéro chunk fantôme |
| Modèle ou `chunk_tokens` modifié | **Blocage explicite** | Impose `--recreate` |

---

## 6. Résultats vérifiés & suite
- 14 fichiers hétérogènes -> **43 points** persistés dans `.qdrant`.
- 2e exécution -> 14 `unchanged`, toujours 43 points.
- PDF natif, scan OCR et tableau Word remontent en rang 1 ; la rév. B obsolète est filtrée par défaut.
- **Séance 4** : évaluer quantitativement (Recall@K, MRR, reranker CPU, fidélité, latence) avant d'optimiser.
