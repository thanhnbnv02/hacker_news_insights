# Hacker News Insights

Predicts which new Hacker News stories will go viral (pass 100 points), and shows why.

![The Predict page: today's stories with their points, model score and status](assets/predict.png)

- **Predict:** a day of stories, each with a model score and a status.
- **Story analysis:** what pushed a story's score up or down.
- **Ask HN:** questions answered from the viral stories of the last 14 days.

> **This project is no longer maintained, and the hosted version is retired.** The repo includes a
> snapshot of real data from 20 December 2026, so you can still run everything on your own computer.

## Quick start

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and
[Node.js](https://nodejs.org/) 22.12 or newer (22, 24 or 26), on macOS or Linux. uv installs Python 3.12
if you don't have it. On Linux, LightGBM also needs OpenMP (`apt install libgomp1`).

```sh
git clone <your fork's URL>
cd <the new folder>
make run-local
```

Open <http://localhost:5173>. Press Ctrl-C to stop. The first run installs about 640 MB of Python packages.
You don't need a cloud account or an API key.

**Ask HN** shows saved answers to the five suggested questions. To ask your own, get a key from
[OpenRouter](https://openrouter.ai/) (a paid service) and pass it in:

```sh
OPENROUTER_API_KEY=your-key make run-local
```

## How it works

```
Hacker News search API
   │  hackernews/            Scrapy spider
   ▼
daily job                    src/hacker_news_insights/serving/score_new.py
   │  builds features, scores new stories, explains each score (SHAP)
   ▼
parquet files                sample_data/serving/ (snapshot) or raw_data/serving/ (your own data)
   │
   ▼
API                          api/fast.py, read-only, never loads the model
   │
   ▼
web app                      web/ (TypeScript, no framework)
```

A story's status follows one rule:

| Status | Meaning |
|---|---|
| Already viral | More than 100 points |
| Likely viral | 100 points or fewer so far, and the model scores it above the cutoff |
| Not likely viral | 100 points or fewer so far, and the model scores it below the cutoff |
| Not viral | 100 points or fewer, at least 3 days after it was posted |

The model is LightGBM. Its 36 inputs cover the title, the link, the posting time, how busy the site was, and the
past results of the author, website and link. Past results only count stories that were at least 3 days old
at the time, so the model never sees points it couldn't have known.

## How good is it?

From [`card.json`](models/lightgbm_extended/card.json), for a model trained on stories from January 2025 to June 2026:

| | Validation (Jul–Aug 2026) | Test (from Sep 2026) |
|---|---|---|
| Stories flagged a day | 80 | 83.8 |
| Flagged stories that went viral | 16.9% | 16.1% |
| PR-AUC | 0.159 | not recorded |
| ROC-AUC | 0.780 | not recorded |

For comparison, 4.5% of all the training stories went viral. So flagged stories do much better than average, but
about five in six of them still don't go viral. The score ranks stories; a score of 0.70 does not mean a 70% chance.

## Use fresh data

The trained model and the full story history are not in the repo, so you rebuild both from public data.

```sh
export UV_NO_DEV=1        # skip the notebook packages (PyTorch, Jupyter)

# 1. Download every story from January 2025 to 30 November 2026
(cd hackernews && uv run scrapy crawl hackernews_scaper -a END_DATE=2026-11-30 \
    -O ../raw_data/hacker_news_data_30_11.json)

# 2. Train the model (writes models/lightgbm_extended/)
make train

# 3. Fetch everything since then and score the last 14 days (writes raw_data/serving/)
make score-new

# 4. Serve it, in two terminals
make run-api
make run-web
```

- **Time:** on a laptop, training took about 2 minutes. The first `make score-new` took 23 minutes, because it explains about
  16,000 stories. Later runs only score new stories. We haven't timed the full download in step 1.
- **Keep it current:** run `make score-new` daily. Ask HN needs `OPENROUTER_API_KEY` set for both `score-new` and `run-api`.
- **Your model will differ a little from ours**, because points have changed since we downloaded them.
- **Training rewrites `card.json`**, which holds the cutoff. To go back to the snapshot's cutoff, run
  `git checkout models/lightgbm_extended/card.json`.
- **To train on newer stories**, change `RAW_PATH`, `VAL_START` and `TEST_START` in
  [`training_data.py`](src/hacker_news_insights/serving/training_data.py), and `SNAPSHOT_PATH` in
  [`score_new.py`](src/hacker_news_insights/serving/score_new.py).

## What's in the repo

| Path | What it is |
|---|---|
| `web/` | The web app ([README](web/README.md)) |
| `api/fast.py` | The API. With it running, see <http://localhost:8000/docs> |
| `src/hacker_news_insights/extended_features/` | Feature building, with checks against leaking future data |
| `src/hacker_news_insights/serving/` | Training, the daily job and the snapshot |
| `hackernews/` | The spider |
| `sample_data/serving/` | The snapshot, without author names |
| `frontend/` | An older Streamlit app over the same API |
| `data_playground.ipynb` | The research notebook. It needs the full history, so it won't run as is |
| `instruction.md` | The original modelling plan |

**Not included:** the trained model file, the full story history, and the test suites. `make test` and
`make test-web` therefore find no tests.

| Command | What it does |
|---|---|
| `make run-local` | API and web app on the snapshot |
| `make run-streamlit` | The Streamlit app on <http://localhost:8501>; start `make run-local` first |
| `make run-api`, `make run-web` | API and web app on your own data |
| `make train`, `make score-new` | Train the model; run the daily job |

To add another kind of model, start with
[`serving/kinds/__init__.py`](src/hacker_news_insights/serving/kinds/__init__.py).

## Run it on Google Cloud

The hosted version ran on Cloud Run, with a daily job and files in a storage bucket. The `make` targets for this are
still in the [`Makefile`](Makefile), under "Cloud". They read these settings from a `.env` file: `GCP_PROJECT`,
`GCP_REGION`, `BUCKET_NAME`, `DOCKER_REPO_NAME`, `CLOUD_RUN_SERVICE` and `CLOUD_RUN_JOB`. Train a model first, because
the job's image needs it. The deployed API is public, and each Ask HN question spends your OpenRouter credit.

## License

The code is under the [MIT License](LICENSE). The story titles and links in `sample_data/` come from Hacker News
and belong to their authors. This project is not affiliated with Hacker News or Y Combinator.
