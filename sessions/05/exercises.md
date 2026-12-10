# Séance 5 — TP Étudiant : Service applicatif et déploiement

## Problème du jour
Un code qui tourne dans un notebook n'est pas une application : au déploiement, la séparation offline/online, les contrats d'API, les secrets et le **budget RAM** décident si le service tient debout.

---

## Partie 1 — API FastAPI stateless (45 min)

### Exercice 5.1 — Contrats Pydantic et `/health`
1. Lisez `src/rag_lab/api.py` (`QueryRequest`, `EvidenceItem`, `QueryResponse`, `create_app`).
2. Pourquoi `create_app(engine=None, store=None)` accepte-t-elle des dépendances injectées ?
3. Vérifiez que `/health` expose la configuration utile (`collection`, `points`, `embedding_model`, `llm_mode`, `rss_mb`) **sans jamais exposer `GROQ_API_KEY` ni `QDRANT_API_KEY`**.
4. Lancez les tests de contrat :
   ```bash
   uv run pytest tests/test_s05_api.py -v
   ```

### Exercice 5.2 — Tester l'API en local
1. Lancez `uv run uvicorn rag_lab.api:app --port 8000`.
2. Interrogez `GET /health`, puis `POST /query` avec `curl` (une question répondable `PC-200`, une question filtrée `equipment="TB-400"`, et une question hors corpus `PC-300`).
3. Ouvrez `http://localhost:8000/docs` (Swagger généré automatiquement par FastAPI).

---

## Partie 2 — Interface Streamlit avec preuves visibles (35 min)

### Exercice 5.3 — Lancer l'UI en mode client API
1. Lisez `apps/streamlit_app.py` et identifiez comment l'UI bascule entre :
   - Mode **API** (`RAG_API_URL=http://localhost:8000`)
   - Mode **Direct** (`@st.cache_resource`, pour Streamlit Community Cloud)
2. Lancez :
   ```bash
   RAG_API_URL=http://localhost:8000 uv run streamlit run apps/streamlit_app.py
   ```
3. Vérifiez dans le navigateur : réponse, citations, dépliage des preuves, filtre équipement et case *« Révisions actives uniquement »*.

---

## Partie 3 — Budget mémoire et déploiement gratuit (50 min)

### Exercice 5.4 — Mesurer avant de choisir l'hébergeur
Exécutez :
```bash
uv run python scripts/s05_measure_ram.py
```
1. Notez la RAM RSS avant et après chargement d'E5 + BM25.
2. Pouvez-vous déployer cette API avec E5 local sur une instance gratuite de **512 Mo RAM** ? Pourquoi ?
3. Comparez `pyproject.toml` et `apps/requirements-streamlit.txt` : quels paquets ont été retirés pour l'exécution en ligne, et pourquoi ?

### Exercice 5.5 — Déploiement Cloud gratuit (ou validation locale)
Suivez `docs/deployment.md` pour déployer sur **Streamlit Community Cloud + Qdrant Cloud Free + Groq Free** (si vous avez vos comptes gratuits), sinon validez le parcours complet en local (`API + Streamlit`).
