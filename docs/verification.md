# Vérifications techniques et limites gratuites

Date de vérification : **2026-12-10** (poste Linux x86_64, Python 3.12.3, CPU uniquement, 31 Go RAM, Docker 29.1.3).

## 1. Parité d'embeddings (Session 1 -> Sessions 2–7)

- Modèle retenu : `intfloat/multilingual-e5-small` (384 dimensions, normalisation L2, préfixes obligatoires `query: ` et `passage: `).
- Exécution : `fastembed` 0.9.1 (ONNX Runtime sur CPU, pas de PyTorch requis dans le projet).
- Test de parité exécuté (`scripts/probes/e5_fastembed.py` vs `sentence-transformers` sur CPU) :
  - Cosinus sur 3 textes FR/EN : `[1.0, 1.0, 1.0]`
  - Différence absolue maximale : `8.94e-08`
  - Taille du cache ONNX local : `465 Mo` (`.cache/fastembed`), chargement à froid ~60 s (téléchargement inclus), puis < 1 s en cache.
- Conclusion : les vecteurs FastEmbed ONNX sont strictement compatibles avec ceux produits en Séance 1 avec SentenceTransformers, à condition de conserver les préfixes `query: ` et `passage: `.

## 2. Services gratuits (sans carte bancaire)

| Service | Offre gratuite vérifiée | Limites clés | Source officielle |
|---|---|---|---|
| **Groq API** | Free tier (sans CB) | `llama-3.1-8b-instant` : 30 RPM, 14 400 RPD, 6K TPM, 500K TPD.<br>`llama-3.3-70b-versatile` : 30 RPM, 1 000 RPD, 12K TPM, 100K TPD.<br>`whisper-large-v3-turbo` : 20 RPM, 2 000 RPD, 7 200 s audio/h. | https://console.groq.com/docs/rate-limits |
| **Qdrant Cloud** | Free tier (sans CB) | 1 nœud, 1 Go RAM. Suspension après **7 jours** d'inactivité, suppression après **28 jours**. Alternative locale : Qdrant embarqué (`path=.qdrant`) ou Docker (`qdrant/qdrant`). | https://qdrant.tech/documentation/cloud/create-cluster/ |
| **Streamlit Community Cloud** | Free (sans CB) | 0,078 à 2 vCPU, **690 Mo min – 2,7 Go max RAM** (non garanti, sujet à changement), mise en veille après 12 h d'inactivité, 1 app privée. | https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app |
| **Langfuse Cloud** | Hobby (Free, sans CB) | 50 000 unités/mois, rétention 30 jours, 30 req/min API Observations. Alternative locale : traces JSONL (`artifacts/traces.jsonl`). | https://langfuse.com/pricing |
| **GitHub Actions** | Free tier | Illimité sur dépôts publics ; 2 000 min/mois sur dépôts privés (Ubuntu). Ne jamais pousser `.env` ni les notes intervenant. | https://docs.github.com/en/billing/managing-billing-for-products/about-billing-for-github-actions |

## 3. Licences et outils locaux

- **PyMuPDF (`pymupdf`)** : double licence **AGPL-3.0** ou commerciale (https://pymupdf.io/licensing). Adapté à un cours open-source / académique ; pour un produit propriétaire exposé en réseau, prévoir une licence commerciale ou un parseur permissif (`pypdf`, `pdfplumber`).
- **Tesseract OCR** : installé localement (`tesseract 5.3.4`, langues `fra`, `eng`, `osd`), Apache 2.0.
- **DuckDB** : MIT, exécution embarquée CPU, lecture seule supportée.

## 4. Limites connues et modes hors ligne

- Tous les tests unitaires et d'intégration (`uv run pytest`) s'exécutent **100 % hors ligne** sans clé API (`HashEncoder`, `ScriptedLLM`/`ExtractiveLLM`, Qdrant en mémoire).
- Les tests marqués `@pytest.mark.live` nécessitent une clé `GROQ_API_KEY` (et optionnellement `QDRANT_URL`/`LANGFUSE_*`) et ne sont lancés qu'explicitement (`pytest -m live`).
