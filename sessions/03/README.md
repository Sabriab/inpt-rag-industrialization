# Séance 3 — Ingestion hétérogène et index persistant (Tutoriel pas-à-pas)

**Objectif** : ingérer des documents réalistes (Markdown, PDF natif, PDF scanné via OCR Tesseract, Word `.docx` avec tableaux, révision obsolète) dans un index **Qdrant persistant** (dense + BM25), avec manifeste incrémental (ajout / mise à jour / suppression sans chunks fantômes).

**Durée** : 3 heures (25 min formats/OCR, 40 min blocs/versions, 50 min Qdrant, 40 min manifeste incrémental, 25 min vérification/correction).

---

## 1. Nouveaux fichiers ajoutés au corpus (`data/corpus/`)

Reproductibles à tout moment avec `uv run python scripts/build_heterogeneous_data.py` :
- `TB400-MAN.pdf` : PDF natif (2 pages, texte extractible par PyMuPDF).
- `NT-2024-09-SCAN.pdf` : PDF scanné (image uniquement, zéro couche texte -> requiert Tesseract OCR).
- `PROC-HYDRO.docx` : document Word contenant un tableau de pressions d'épreuve (`bar` et `psi`).
- `PC200-MAN-revB.md` : **révision B obsolète** (`status: obsolete`, 14 bar, graisse `GR-LI1` / 1000 h) en contradiction directe avec `PC200-MAN.md` (révision C active, 16 bar, `GR-PU2` / 2000 h).
- `data/structured/incidents.csv` : volontairement **exclu** de l'index vectoriel (conservé tabulaire pour DuckDB en Séance 7).

---

## 2. Nouveaux modules (`src/rag_lab/`)

- **`ingest.py`** : parse `.md`, `.pdf` (PyMuPDF + fallback OCR `tesseract stdin stdout -l fra+eng`), `.docx` (`python-docx`, tableaux convertis en Markdown et gardés intacts) en objets `Block` normalisés, puis en `Chunk` avec provenance (`page`, `version`, `status`, `equipment`, `source_path`, `source_type`).
- **`store.py`** : `QdrantStore` (compatible `:memory:`, disque `.qdrant`, Docker `http://localhost:6333` et Qdrant Cloud) :
  - Vecteur nommé `dense` (`intfloat/multilingual-e5-small`, 384 dim, cosinus) + vecteur creux `bm25` (`Qdrant/bm25`, modificateur IDF).
  - IDs déterministes `uuid5("rag-lab:" + chunk_id)`.
  - Filtrage par métadonnées (`status == "active"`, `equipment`).
  - `sync_directory()` piloté par `.cache/ingest_manifest.json` (SHA-256 par fichier + garde-fou si le modèle ou `chunk_tokens` change).

> **Note licence** : PyMuPDF est sous double licence AGPL-3.0 / commerciale (`docs/verification.md`). Adapté à un cours open-source ; pour un logiciel propriétaire exposé en réseau, utiliser une licence commerciale ou un parseur permissif (`pypdf`, `pdfplumber`).

---

## 3. Commandes pas-à-pas

### Étape A — Vérifier les tests hors ligne (parsing, OCR, Qdrant, sync)
```bash
uv run pytest -v
```
Sortie attendue : `12 passed`.

### Étape B — Ingérer tout le corpus dans Qdrant local (`.qdrant`)
```bash
uv run python scripts/s03_ingest.py --recreate
```
Sortie attendue : 14 fichiers `added`, **43 points** dans la collection `atlas_kb`.

### Étape C — Relancer sans changement (idempotence / no-op)
```bash
uv run python scripts/s03_ingest.py
```
Sortie attendue : 14 fichiers `unchanged`, 0 `added`, toujours **43 points** (aucun doublon, aucun ré-encodage).

### Étape D — Interroger chaque format et tester le filtre de révision
```bash
# PDF natif (page 1)
uv run python scripts/s03_ingest.py --query "seuil alarme vibratoire TB-400" --top-k 2

# PDF scanné (OCR Tesseract)
uv run python scripts/s03_ingest.py --query "test etancheite vanne VR-12" --top-k 2

# Word (.docx) avec tableau
uv run python scripts/s03_ingest.py --query "pression epreuve hydraulique PC-200" --top-k 2

# Comparer avec et sans révisions obsolètes
uv run python scripts/s03_ingest.py --query "graissage paliers PC-200 GR-LI1" --mode sparse --top-k 3
uv run python scripts/s03_ingest.py --query "graissage paliers PC-200 GR-LI1" --mode sparse --top-k 3 --include-obsolete
```

---

## 4. Dépannage fréquent

| Symptôme | Cause | Correctif |
|---|---|---|
| `Storage folder .qdrant is already accessed by another instance` | Qdrant local embarqué ne supporte qu'un processus à la fois | Fermer l'autre script/notebook, ou passer à Qdrant Docker (`QDRANT_URL=http://localhost:6333`) |
| `NT-2024-09-SCAN.pdf` ne produit 0 chunk | `tesseract` absent du `PATH` ou `--no-ocr` activé | `sudo apt install tesseract-ocr tesseract-ocr-fra` |
| `ValueError: Index config changed` | `chunk_tokens` ou modèle d'embeddings modifié | Relancer avec `--recreate` pour reconstruire proprement |
