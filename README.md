# Customer operations platform (core build)
    python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    cp .env.example .env        # then set your own APP_API_KEY
    python -m app.ml            # metrics + 5 charts
    python -m pytest -q
    uvicorn app.main:app        # open http://127.0.0.1:8000

## Done vs. still to do for the assessment
| Area | In this zip | Still missing |
|---|---|---|
| Data | synthetic data, dedup, imputation, 5 charts | CSV/Excel/JSON loaders, external API, joins, report, notebook |
| ML | LogReg vs Forest, Ridge, KMeans(3) | Lasso, Tree, XGBoost, tuning, elbow |
| Tickets | TF-IDF baseline, regex entities, rule-based priority/sentiment | DistilBERT, PyTorch, Word2Vec |
| RAG | BM25 + TF-IDF + RRF, citations, fallback, 4 sample docs | 50+ docs, pgvector/Qdrant, embeddings, HyDE, rewriting, reranker, RAGAS |
| Agent | rule-based planner, approval, audit, basic guardrails | LLM ReAct, vector memory, external API tool, cost caps |
| Backend | auth, rate limit, word-by-word output, SQLite | LLM streaming, PostgreSQL history, /analyze/document |
