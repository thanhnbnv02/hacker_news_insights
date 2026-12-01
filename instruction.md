# Plan: Hacker News Insights: feature and model improvements

## Context
`data_playground.ipynb` predicts whether a HN story will be **viral** (`points > 100`, base rate ≈ 4.5%) from the
daily Algolia snapshots. There is no early-vote or Firebase data. Current measured baseline (logistic, TF-IDF title +
one-hot metadata, val Jul–Aug 2026): **PR-AUC 0.119, ROC-AUC 0.730, P@20/day 0.188**.

A mock runs (on a different split, so treat them as **reference only**) suggest these targets:
- best PR-AUC 0.154: LightGBM + DistilBERT blend
- best daily top-10: 3.0 viral posts/day, 6.8× lift: LightGBM classifier on metadata + history + queue + MiniLM
- best daily Spearman: 0.39, LightGBM regression on `log1p(points)`

Already in the repo:
- `src/hacker_news_insights/`: `pipeline.py` holds the single raw-frame entry point `build_features(raw, p0)`; `keywords.py` the keyword tables, `features.py` title/URL/time features, `history.py` queue and history features, `modeling.py` the model contract and preprocessing, `embeddings.py` the title-embedding cache. `build_features` derives UTC timestamps, engineers title/URL/time/queue/history features, and returns feature columns without labels or raw outcomes. The notebook is not required to prepare features.
- Notebook: LightGBM, expanding-window CV, a fine-tuned DistilBERT model and a stacking blend are written but **never run**. The
  LightGBM cell's `NUM_FEATURES` uses column names nothing creates, so its `assert` fails.
- `pyproject.toml` already has `lightgbm`, `torch` and `transformers`.

**Evaluation split (unchanged):** train < 2026-07-01, val 2026-07-01 → 2026-09-01, test ≥ 2026-09-01 excluding the
last 3 days (scores still moving). Tune on val and touch test once, at the end.

---

## Non-negotiable: no leakage
1. **Never in X:** `points`, `num_comments`, `y`, `is_hit`, or any column derived from them without the settle lag.
   Enforce this with an `assert_no_leak(frame)` call inside `model_frame()`.
2. **Settle lag = 3 days.** Any feature built from *outcomes* (points or viral) of other posts may only use posts with
   `t_prev + 3d ≤ t`. The scores are scraped weeks later, so a post from an hour ago has a "final" score the model
   couldn't have known when the new post went up. `shift(1)` alone is **not** enough.
3. **Label-free history** (counts, recency, distinct days) may use *all* earlier posts (`t_prev < t`).
4. **Time-ordered splits only.** Never use random K-fold. Reposts and same-author posts would leak across folds.
5. **"Today" means earlier today.** Queue features count posts with `t_prev < t` on the same day, never the whole calendar day.
6. **Smoothed rates use the *train* base rate** `p0`, passed in as an argument, not computed on the full frame.

---

## Phase 1: Features (package `src/hacker_news_insights/`; transforms preserve the input index)

### 1.1 Raw input and shared preprocessing
- `build_features(raw, p0)` owns raw timestamp parsing, chronological processing, and feature composition; callers pass the raw scraped frame and the train-only base rate. It preserves the caller's row order/index and does not depend on notebook-prepared columns.
- Do not hand-roll `prefix`; use the case-insensitive title features. `url_domain` is the only domain column (the notebook builds its own `domain` for RAG).
- **Do not URL-deduplicate input rows.** All 639K ids are unique, so the 83K duplicate-URL rows are genuine reposts (median gap 64 h, hit rate 4.8% vs 4.5% overall). Reposts are needed by URL-history features and occur in production.

### 1.2 Title additions to `engineer_title_features` in `features.py`
- `is_question`: the title ends with `?`
- `has_number`: the title contains a digit
- `topic_<name>`: multi-hot flags (keyword count > 0) taken from the `scores` frame the function already computes, so
  "AI regulation" gets both AI/ML and Law/Regulation instead of only the argmax.

The advisor's other keyword groups are already covered: politics, AI and death through `main_topic`; "old" and pdf through `title_tag` / `url_is_pdf`.

### 1.3 History features (author / domain / URL)
`add_history_features(key="author")` in `history.py` provides author history. Keep its label-free parts as-is:
`author_post_count`, `author_days_active`, `author_recency`, `author_is_new`. Required changes:
1. `author_hit_rate` and `author_median_points` must use the 3-day settle lag: a `merge_asof` on `settled_at = t + 3d`
   against cumulative per-author `n`, `hits` and `sum(log1p(points))`. Replace the median with the **mean of
   `log1p(points)`**: a settled expanding median can't be vectorised, and the per-group lambda is slow.
2. Smooth the hit rate: `(hits + m·p0) / (n + m)`, m ≈ 10.
3. No `fillna(0)`. It makes "new author" look the same as "0% hit rate". Leave NaN, since LightGBM handles it.
4. Return only the new columns on the original index. Don't re-sort or `reset_index` the caller's frame.
5. Don't add `is_hit` to the frame.
6. Add `author_ever_viral` (settled hits > 0) and `author_settled_posts` (n).

Then generalise the key, so the same function with `key="url_domain"` and `key="url"` produces:
- domain: `domain_n_posts` (log1p), smoothed `domain_hit_rate` (settled)
- URL: `url_n_prior_posts`, `hours_since_url_first_posted` (label-free), `url_best_prior_points` (log1p, settled; NaN
  for reposts within 3 days, which is about half of them)

A reference implementation, checked against a brute-force recomputation, is in the appendix.

### 1.4 Queue features: `engineer_queue_features(df)`
Implement in `history.py`. The queue transform accepts the canonical internal frame and returns only new columns on the same index; it must not mutate or reorder the input. `build_features` creates the timezone-aware `datetime_utc` and `url_domain` columns before calling it. The transform itself requires timezone-aware `datetime_utc`, `url_domain`, `url`, and `author`.

- `queue_1h`, `queue_6h`: count all stories submitted in the trailing intervals `[t - 1 hour, t)` and `[t - 6 hours, t)`, respectively, then apply `log1p`. Include a story exactly on the lower boundary; exclude the current story and all stories with the same timestamp. Thus same-second posts do not count one another.
- `same_domain_today`, `same_url_today`, `same_author_today`: count stories with the same key and UTC calendar date whose timestamp is strictly earlier than the current story, then apply `log1p`. UTC day boundaries must be used. Missing and blank keys are not shared identities. Exclude the case-insensitive placeholders `"none"`, `"no_url"`, and `"[deleted]"` across key columns, plus the configurable domain-only `no_domain_sentinel` (default `"none"`). For `same_url_today`, use a comparison key that treats HTTP and HTTPS as equivalent, lowercases the hostname and strips a leading `www.`, removes trailing path slashes and fragments, drops `utm_*` query parameters and sorts the remaining ones; preserve path case. The same key is used for the URL-history features. Do not modify the input `url` column.
- These are label-free features: do not use `points`, `num_comments`, or any outcome-derived field.

Rationale: volume rose from about 710 to 1000 posts/day in early 2026 while the hit rate fell from 4.5% to 3.6%. Competition matters.

### 1.5 Time
Implement in `features.py`, using the canonical, timezone-aware `datetime_utc` created by `build_features`. Return only new columns on the input index without mutating or reordering the input.

- `engineer_time_features(df)` returns integer `hour` (0–23) and `dow` (0–6), using UTC and Monday=0 (pandas `dayofweek`). LightGBM consumes these integer columns directly. For LogisticRegression, one-hot encode `hour` and `dow` (called `weekday` in the existing notebook if that naming is retained) in the model preprocessing pipeline; apply `StandardScaler` to numeric model features there. Do not expand categories or scale values in the time feature function.
- Circular `hour_sin`/`hour_cos`/`dow_sin`/`dow_cos` features are not provided. Add them next to `engineer_time_features` only when a time-based DummyModel baseline exists; never feed them to the main LogisticRegression or LightGBM models.
- Do not add `is_peak` or `days_since_start`. Trees can split on `hour` directly, and a trend feature extrapolates badly on validation and test data where values fall outside the training range.

### 1.6 Title embeddings for LightGBM
- `sentence-transformers/all-MiniLM-L6-v2`, 384-d, normalised. Embed once and cache to a single `.npz` (vectors, `id` order and model name)
  order, then look rows up by `id` (never by position). `hstack` the result onto the sparse matrix.
- Add `sentence-transformers` to `pyproject.toml`.

---

## Phase 2: Models and evaluation

### 2.1 Metrics: extend `evaluate()`
Report on every model:
- viral posts in the daily top 10 (mean per day)
- lift (= top-10 precision / base rate)
- mean daily Spearman between score and `points`
- PR-AUC (keep ROC-AUC as secondary)
- DummyRegression

Add **95% CIs by bootstrapping over days**. Gaps like 3.0 vs 2.9 posts/day are likely noise.
On test, report twice: all rows, and **first-time URLs only**. A large gap means the gains come from memorising reposts.

### 2.2 Models (in this order)
1. Logistic baselines, re-run with the new metrics: metadata only, TF-IDF only, TF-IDF + metadata, then + history.
2. **LightGBM classifier**: fix `NUM_FEATURES` / `CAT_FEATURES` to the real column names, add MiniLM, history and queue features.
   Try `scale_pos_weight` ∈ {1, √(neg/pos), neg/pos}.
3. **LightGBM regressor** on `log1p(points)`: same features, `objective="regression"`. Use it for full-list ranking and keep
   the classifier for top-10 picking.
4. **DistilBERT fine-tuned** on titles plus the **blend** with LightGBM (cells already written; run as-is).
5. Expanding-window CV: keep the three 2025 folds and **add a 2026 fold** (train < 2026-04-01, val 2026-04 → 2026-07),
   since 2026 is a different regime (more volume, lower hit rate).

### 2.3 Dropped (with reason)
- **Isotonic calibration**: monotone, so it changes no ranking metric. Add it only if you need real probabilities.
- **LightGBM lambdarank**: in the advisor's runs it did worse than both the classifier and the regressor.
- **Two-tower (DistilBERT + features)**: more expensive than the blend and no better (0.142 vs 0.154 PR-AUC).
- **Haiku title score**: ~556K LLM calls, and a leakage risk, since a recent model may have seen these posts and how they did.

### 2.4 Optional, only after Phase 1–2.2 are measured
- **Topic trend**: per `main_topic`, its 14-day share, rise (log ratio of the last 14 d vs the prior 14 d) and smoothed viral
  rate (settled). Try k-means on MiniLM only if `main_topic` shows signal.
- **Same event**: the highest cosine similarity to posts from the prior 48 h, a count of neighbours above a threshold, and a
  `first_of_event` flag. Use a blocked, windowed matrix product, not all pairs.

---

## Phase 3: RAG (right-sized)
The vector store holds about 156 viral posts (14-day window), so hybrid BM25 + RRF and cross-encoder reranking aren't worth it.
- Build `recent` from `df` with an explicit window, **not** from `test`: the LightGBM cell redefines `test`, so
  the window currently depends on the order cells were run.
- Add `main_topic` and `url_origin` to the Document metadata.
- **Aggregate questions** ("what are the common topics?"): skip retrieval and send every viral title, grouped by
  `main_topic` with counts (about 3–4K tokens).
- **Specific questions**: keep vector search, with an optional `main_topic` metadata filter.
- Switching to a local embedding model is fine if the free OpenRouter tier is a pain. Write to a new collection name instead of
  dropping the old one. Revisit hybrid retrieval only if the corpus grows past a few thousand docs.

---

## Verification
- **History leak test:** for ~50 sampled rows, recompute the author, domain and URL stats by brute force (only prior posts with
  `t_prev + 3d ≤ t`) and assert they equal the function's output.
- **Queue leak test:** assert that `same_author_today` at row i only counts rows with `t < t_i`.
- **`assert_no_leak`** passes on the real feature set and fails when `num_comments` is deliberately added.
- **Index check:** every `engineer_*` function returns the input's index, and `df.join(...)` adds no NaN rows.
- **Feature pipeline end to end:** call `build_features` directly on raw data, then `model_frame`; this must work without notebook state. Produce the Phase 1 leakage, index, history, queue, and ID-keyed embedding checks.
- **Model evaluation (Phase 2):** the notebook may consume the pipeline output for the val ablation table (top-10/day ± CI, lift, Spearman, PR-AUC) and final one-time test run; it is optional and not a feature-pipeline dependency.
- **RAG:** `ask("what are the common topics?")` should agree with the `main_topic` counts, and a domain-specific query
  (e.g. "GitHub projects") should return matching posts.

## Critical files
- `src/hacker_news_insights/`: the standalone Phase 1 feature package (`pipeline.py` entry point, `features.py`, `history.py`, `modeling.py` leak guard and preprocessing, `embeddings.py`, `keywords.py`)
- `data_playground.ipynb`: optional Phase 2 model/evaluation and RAG consumer; feature generation does not depend on it
- `pyproject.toml`: add `sentence-transformers`
- `raw_data/hacker_news_data_30_11.json`: data source (639K rows, all ids unique)

---

## Appendix: reference implementation for settled author history
Checked against a brute-force recomputation on 60 sampled rows (including heavy posters). Runs in ~2 s on all 639K rows.
```python
import numpy as np
import pandas as pd


def add_author_history_features(df, p0, hit_threshold=100, settle="3D", m=10):
    """p0 = train base rate, e.g. (train["points"] > 100).mean()."""
    t = df["datetime_utc"]
    out = pd.DataFrame(index=df.index)

    # Label-free: all prior posts are allowed
    s = df.sort_values(["author", "datetime_utc", "id"])
    g = s.groupby("author", sort=False)
    out["author_post_count"] = g.cumcount()
    out["author_recency"] = g["datetime_utc"].diff().dt.total_seconds() / 3600
    first_day = ~s.assign(d=s["datetime_utc"].dt.date).duplicated(["author", "d"])
    out["author_days_active"] = first_day.groupby(s["author"]).cumsum() - first_day
    out["author_is_new"] = (out["author_post_count"] == 0).astype(int)

    # Outcome-based: only posts that settled at least `settle` before this one
    hist = pd.DataFrame({
        "author": df["author"],
        "settled_at": t + pd.Timedelta(settle),
        "hit": (df["points"] > hit_threshold).astype(int),
        "logp": np.log1p(df["points"]),
    }).sort_values("settled_at")
    hg = hist.groupby("author")
    hist["n"] = hg.cumcount() + 1
    hist["hits"] = hg["hit"].cumsum()
    hist["sum_logp"] = hg["logp"].cumsum()

    q = pd.DataFrame({"author": df["author"], "t": t}).sort_values("t").reset_index()
    q = pd.merge_asof(q, hist[["author", "settled_at", "n", "hits", "sum_logp"]],
                      left_on="t", right_on="settled_at", by="author").set_index("index")

    n, hits = q["n"].fillna(0), q["hits"].fillna(0)
    out["author_settled_posts"] = n
    out["author_hit_rate"] = (hits + m * p0) / (n + m)              # smoothed toward p0
    out["author_mean_log_points"] = q["sum_logp"] / n.where(n > 0)  # NaN when no settled history
    out["author_ever_viral"] = (hits > 0).astype(int)
    return out
```
