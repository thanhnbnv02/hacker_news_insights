### Plan: Hacker News Insights — Feature & Model Improvements


Context
You have a time-series classification pipeline (data_playground.ipynb) that predicts whether a HN story will exceed 100 points ("hit"). Your current model is LogisticRegression with metadata one-hot + title TF-IDF, achieving PR-AUC 0.119, ROC-AUC 0.730. A RAG system over viral posts sits alongside it. You want to improve both the classifier and the RAG, using only the daily Algolia snapshots you already scrape (no early-vote/Firebase data).

The goal is higher-precision hit detection and more useful topical retrieval, achievable with better feature engineering and model upgrades on existing data.

Phase 1 — Classifier Feature Expansion (Notebook cells 12–16)

1.1 Author history features (no leakage)
For each post, compute rolling author stats using only prior posts (group by author, sorted by time):

- `author_hit_rate` = past hits / past total (expanding mean, shift(1))
- `author_median_points` = past median points (expanding median, shift(1))
- `author_post_count` = past post count (expanding count, shift(1))
- `author_days_active` = distinct dates seen so far
- `author_recency` = hours since author's last post (first post → large default) This is the highest-lift non-text signal; power users dominate front page.

1.2 Cyclical time features
Replace/augment one-hot hour/weekday with:
- `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos` (day_of_week)
- `is_peak` binary (8–11 UTC, HN traffic peak)
- `days_since_start` = (date − 2025-01-01).days (trend)

1.3 Title / URL structure
- `title_len` (chars), `title_words`, `caps_ratio`
- URL flags: `is_github`, `is_arxiv`, `is_youtube`, `is_pdf`, `path_depth`
- Explicit prefix flags: `is_show`, `is_ask`, `is_launch`, `is_hn_who` (regex on title)

1.4 Dense title embeddings (reuse infra) - CONSIDERING
- Embed all titles with a local small model (sentence-transformers, model BAAI/bge-small-en-v1.5, 384-dim), cache to .npy keyed by id.
- Concatenate 384-dim vectors with sparse features in ColumnTransformer (FunctionTransformer + TfidfVectorizer can't do dense, so use a custom FunctionTransformer that returns the cached matrix per-split).
- Expect PR-AUC 0.17–0.20.

1.5 Model upgrade
- Swap LogisticRegression → LightGBM (or XGBoost) with scale_pos_weight for class imbalance.
- Use expanding-window CV (3 folds: train≤2025-Q1, ≤Q2, ≤Q3; val = next quarter) instead of single split.
- Calibrate probabilities (isotonic regression) for reliable precision@k.
- Files: data_playground.ipynb cells 12–16; optionally extract feature engineering to src/hacker_news_insights/features.py for reuse between notebook and any future API.

Phase 2 — RAG Upgrade (Notebook cells 19–22)
- 2.1 Local embeddings (faster, free, higher quality)
Replace nvidia/nemotron-3.5-embed-1b:free with sentence-transformers BAAI/bge-small-en-v1.5 (384-dim, runs locally via sentence-transformers + langchain-community HuggingFaceEmbeddings).
Rebuild hn_recent collection (note: dimension changes 2048 → 384, so drop & recreate).
- 2.2 Hybrid retrieval
Add BM25 keyword index alongside vector store (e.g., rank_bm25 or langchain_community.retrievers.BM25Retriever).
Fuse with Reciprocal Rank Fusion (RRF) — top-k from each, weighted sum.
This fixes exact-match queries (domain names, acronyms) that pure vector misses.
- 2.3 Reranker
Add cross-encoder rerank: cross-encoder/ms-marco-MiniLM-L-6-v2 on top-50 hybrid candidates → final top-25.
- 2.4 Query expansion (optional)
One LLM call to rewrite ask(question) into 2–3 sub-queries; retrieve for each; merge.
Files: data_playground.ipynb cells 19–22; chroma_openrouter/ will be replaced.

### Verification
- Classifier: Re-run cells 12–16; compare PR-AUC / ROC-AUC / Precision@20 against baseline table (0.077 / 0.119). Target ≥ 0.17 PR-AUC.
- Leakage check: Assert author_* features at row i only use rows with index < i (shift(1) before groupby-expanding).
- RAG: Run ask("What are common topics in viral AI posts?") and a domain-exact query; confirm hybrid retrieval returns relevant posts.
- Latency: Measure embeddings build time (one-time) and per-query time (should be <2s local).

### Critical Files
- data_playground.ipynb — all experimentation (cells 12–16 classifier, 19–22 RAG)
- raw_data/hacker_news_data_30_11.json — data source (639K rows)
- chroma_openrouter/ — vector store (will be recreated)
- (new) src/hacker_news_insights/features.py — if extracting feature logic
- pyproject.toml — add sentence-transformers, lightgbm, rank-bm25 if extracting deps

### Notes / Constraints
- No Firebase/early-vote data → cannot add velocity features; author-history is the strongest available proxy for "will this hit".
- All features must be computed time-aware (only prior data per author) to avoid leakage in the time-split validation.
- Embedding dimension change requires dropping the existing Chroma collection before re-adding.
