# Séance 3 — TP Étudiant : Ingestion hétérogène et Qdrant persistant

## Problème du jour
Des données mal extraites, des tableaux cassés ou des révisions obsolètes font échouer même le meilleur LLM.

---

## Partie 1 — Extraction multi-formats et OCR (45 min)

### Exercice 3.1 — Comparer PDF natif vs PDF scanné
1. Ouvrez `src/rag_lab/ingest.py` et implémentez `_parse_pdf(path, enable_ocr=True)` :
   - Extraire le texte page par page avec `pymupdf.open(path)`.
   - Si le texte extrait fait moins de 25 caractères et `enable_ocr=True`, rendre la page en PNG (`page.get_pixmap(dpi=200).tobytes("png")`) et appeler `ocr_png_bytes(...)`.
   - Conserver `page` (numéro 1-based) et `source_type` (`"pdf"` ou `"pdf_ocr"`).
2. Testez sur `TB400-MAN.pdf` puis sur `NT-2024-09-SCAN.pdf` avec `enable_ocr=False` puis `enable_ocr=True`.
3. **Question** : pourquoi l'OCR doit-il rester dans le pipeline d'ingestion *offline* et jamais dans l'API de requête *online* ?

### Exercice 3.2 — Tableaux Word et unités
1. Inspectez `_parse_docx` et `blocks_to_chunks` dans `src/rag_lab/ingest.py`.
2. Que se passe-t-il si on découpe le tableau de `PROC-HYDRO.docx` ligne par ligne sans conserver l'en-tête ?
3. Vérifiez le test `uv run pytest tests/test_s03_ingestion.py -k "pdf or docx"`.

---

## Partie 2 — Index persistant Qdrant et filtres (50 min)

### Exercice 3.3 — Collection hybride (dense + BM25) et payloads
1. Lisez `QdrantStore.ensure_collection`, `upsert` et `search` dans `src/rag_lab/store.py`.
2. Expliquez le rôle de :
   - `point_id(chunk_id)` (UUID5 déterministe) vs un UUID aléatoire `uuid4()`.
   - `vectors_config={"dense": ...}` et `sparse_vectors_config={"bm25": ...}`.
   - `query_filter` sur `status == "active"`.
3. Lancez l'ingestion :
   ```bash
   uv run python scripts/s03_ingest.py --recreate
   ```
4. Testez l'impact d'une révision obsolète :
   ```bash
   uv run python scripts/s03_ingest.py --query "graissage PC-200 GR-LI1" --mode sparse
   uv run python scripts/s03_ingest.py --query "graissage PC-200 GR-LI1" --mode sparse --include-obsolete
   ```

---

## Partie 3 — Manifeste incrémental : no-op, update, delete (40 min)

### Exercice 3.4 — Implémenter `sync_directory`
Dans `src/rag_lab/store.py`, implémentez `QdrantStore.sync_directory(...)` :
1. Charger le manifeste existant (`.cache/ingest_manifest.json`). Si `embedding_model` ou `chunk_tokens` a changé sans `recreate=True`, lever une `ValueError`.
2. Pour chaque fichier supporté : calculer `file_sha256(path)`.
   - Hash identique -> `unchanged` (ne rien ré-encoder).
   - Fichier modifié -> `delete_by_source(name)`, re-parser, `upsert`, classer `updated`.
   - Nouveau fichier -> parser, `upsert`, classer `added`.
3. Pour chaque fichier présent dans l'ancien manifeste mais supprimé du disque -> `delete_by_source(name)`, classer `deleted`.
4. Sauvegarder le nouveau manifeste.

### Exercice 3.5 — Validation complète
```bash
uv run pytest -v
uv run python scripts/s03_ingest.py
```
Vérifiez que la 2e exécution indique `unchanged` pour les 14 fichiers et conserve exactement **43 points**.

### Extension facultative (si en avance)
- Pourquoi `data/structured/incidents.csv` n'est-il **pas** dans `data/corpus/` ? Essayez d'imaginer ce que donnerait « combien d'incidents PC-200 en 2024 ? » avec un `top_k=4` vectoriel.
- Limite des schémas/diagrammes : pourquoi Tesseract échoue-t-il sur un schéma hydraulique avec flèches ?
