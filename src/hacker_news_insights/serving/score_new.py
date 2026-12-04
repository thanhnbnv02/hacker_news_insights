"""Daily job: fetch new stories, refresh unsettled points, score what is unscored.

Run ``python -m hacker_news_insights.serving.score_new`` from the repo root.

It keeps two files in ``raw_data/serving/``, each replaced atomically:

- ``stories.parquet``: every story, with ``fetched_at``, the last time it was
  fetched. Seeded from the snapshot JSON on the first run.
- ``predictions.parquet``: one row per scored story: ``id``, ``probability``,
  ``shap`` (a JSON object, one key per ``model_frame`` column), ``model_version``
  and ``scored_at``.

History features use the points of stories settled for 3 days, so a story is
re-fetched until one fetch happens at age >= 3 days. That holds for any
schedule, including missed runs.
"""

import json
import logging
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit

from hacker_news_insights.extended_features.history import SETTLE_LAG
from hacker_news_insights.extended_features.modeling import MODEL_FEATURE_COLUMNS

from .scoring import load_model, score_stories

SERVING_DIR = Path("raw_data/serving")
STORIES_FILE = "stories.parquet"
PREDICTIONS_FILE = "predictions.parquet"
SNAPSHOT_PATH = Path("raw_data/hacker_news_data_30_11.json")
SPIDER_DIR = Path("hackernews")
SPIDER_NAME = "hackernews_scaper"
SCORE_WINDOW = pd.Timedelta(days=14)
# base_value + sum(shap) should equal the log-odds; shap's TreeExplainer keeps LightGBM
# thresholds in float32, so a feature value within ~3e-8 of a split can break it slightly.
ADDITIVITY_TOLERANCE = 1e-4
STORY_DTYPES = {
    "id": object,
    "title": object,
    "url": object,
    "points": "int64",
    "num_comments": "int64",
    "author": object,
    "created_at_i": "int64",
}
STORY_COLUMNS = list(STORY_DTYPES)
FETCHED_AT_DTYPE = "datetime64[ns, UTC]"
PREDICTION_DTYPES = {
    "id": object,
    "probability": "float64",
    "shap": object,
    "model_version": object,
    "scored_at": "datetime64[ns, UTC]",
}

logger = logging.getLogger(__name__)


def _created_at(stories: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(stories["created_at_i"], unit="s", utc=True)


def _as_stories(raw: pd.DataFrame) -> pd.DataFrame:
    """Return ``STORY_COLUMNS`` with their stored dtypes and string ids.

    Algolia returns null points or comments for some stories (flagged or
    deleted ones); they count as 0.
    """
    missing = set(STORY_COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"stories are missing columns {sorted(missing)}")
    stories = raw[STORY_COLUMNS].fillna({"points": 0, "num_comments": 0})
    return stories.astype({**STORY_DTYPES, "id": str}).reset_index(drop=True)


def read_spider_output(path: Path) -> pd.DataFrame:
    """Return the spider's JSON lines as ``STORY_COLUMNS`` with string ids, one row per id.

    A crawl that found nothing may leave no file or an empty one.
    """
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=STORY_COLUMNS).astype(STORY_DTYPES)
    fetched = _as_stories(pd.read_json(path, lines=True, dtype={"id": str}))
    return fetched.drop_duplicates("id", keep="last").reset_index(drop=True)


def seed_stories(snapshot: pd.DataFrame) -> pd.DataFrame:
    """Turn the training snapshot into the first ``stories`` table.

    The snapshot's scrape time isn't recorded, so ``fetched_at`` is set to its
    newest story. That is earlier than the real scrape, so the next fetch
    re-fetches a little more than needed, never less.
    """
    stories = _as_stories(snapshot)
    if not stories["id"].is_unique:
        raise ValueError("snapshot ids must be unique")
    fetched_at = pd.Series(_created_at(stories).max(), index=stories.index).astype(
        FETCHED_AT_DTYPE
    )
    return stories.assign(fetched_at=fetched_at).reset_index(drop=True)


def fetch_start(stories: pd.DataFrame) -> pd.Timestamp:
    """Return where the next fetch must start.

    That is the oldest story whose last fetch happened before it was settled
    (``fetched_at - created < SETTLE_LAG``), or the newest story if all are settled.
    """
    if stories.empty:
        raise ValueError("stories is empty; seed it from the snapshot first")
    created = _created_at(stories)
    unsettled = created[stories["fetched_at"] - created < SETTLE_LAG]
    return unsettled.min() if not unsettled.empty else created.max()


def upsert_stories(
    stories: pd.DataFrame,
    fetched: pd.DataFrame,
    start: pd.Timestamp,
    fetched_at: pd.Timestamp,
) -> pd.DataFrame:
    """Add new stories, replace fetched ones, and mark the whole fetched window as fetched.

    Stories created in ``[start, fetched_at)`` that the fetch didn't return (for
    example deleted ones) keep their points but get the new ``fetched_at``, so
    they don't hold every later fetch open. Sorted by ``created_at_i`` and ``id``.
    """
    created = _created_at(stories)
    kept = stories[~stories["id"].isin(fetched["id"])].copy()
    in_window = (created.loc[kept.index] >= start) & (
        created.loc[kept.index] < fetched_at
    )
    kept.loc[in_window, "fetched_at"] = fetched_at
    merged = pd.concat([kept, fetched.assign(fetched_at=fetched_at)], ignore_index=True)
    return (
        merged.astype({**STORY_DTYPES, "fetched_at": FETCHED_AT_DTYPE})
        .sort_values(["created_at_i", "id"])
        .reset_index(drop=True)
    )


def select_targets(
    stories: pd.DataFrame,
    predictions: pd.DataFrame,
    model_version: str,
    now: pd.Timestamp,
) -> pd.Series:
    """Return ids of stories from the last ``SCORE_WINDOW`` without a prediction from ``model_version``."""
    is_recent = _created_at(stories) >= now - SCORE_WINDOW
    current = predictions.loc[predictions["model_version"] == model_version, "id"]
    return stories.loc[is_recent & ~stories["id"].isin(current), "id"]


def find_non_additive(scored: pd.DataFrame, base_value: float) -> pd.Series:
    """Return ``id`` -> gap for stories where ``base_value + sum(shap)`` misses the log-odds.

    The gap is the log-odds of ``probability`` minus the SHAP total; only gaps
    larger than ``ADDITIVITY_TOLERANCE`` are returned.
    """
    total = base_value + scored[MODEL_FEATURE_COLUMNS].sum(axis=1)
    gap = pd.Series(
        logit(scored["probability"].to_numpy(dtype=float)) - total.to_numpy(),
        index=scored["id"].to_numpy(),
    )
    return gap[np.abs(gap) > ADDITIVITY_TOLERANCE]


def to_predictions(
    scored: pd.DataFrame, model_version: str, scored_at: pd.Timestamp
) -> pd.DataFrame:
    """Turn ``score_stories`` output into prediction rows, with SHAP as one JSON object per story."""
    if scored.empty:
        return empty_predictions()
    shap = scored[MODEL_FEATURE_COLUMNS].astype(float)
    return pd.DataFrame(
        {
            "id": scored["id"].to_numpy(),
            "probability": scored["probability"].to_numpy(dtype=float),
            "shap": [json.dumps(row) for row in shap.to_dict(orient="records")],
            "model_version": model_version,
            "scored_at": scored_at,
        }
    ).astype(PREDICTION_DTYPES)


def empty_predictions() -> pd.DataFrame:
    """Return a predictions table with no rows and the stored column types."""
    return pd.DataFrame(columns=list(PREDICTION_DTYPES)).astype(PREDICTION_DTYPES)


def merge_predictions(predictions: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Return one row per id; a re-scored story's new row replaces its old one."""
    if new.empty:
        return predictions
    if predictions.empty:
        return new
    return (
        pd.concat([predictions, new], ignore_index=True)
        .drop_duplicates("id", keep="last")
        .reset_index(drop=True)
    )


def _write_atomic(frame: pd.DataFrame, path: Path) -> None:
    """Write ``frame`` next to ``path``, then rename it over ``path``, so readers never see half a file."""
    tmp = path.with_suffix(".tmp")
    frame.to_parquet(tmp, index=False)
    tmp.replace(path)


def _run_spider(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Fetch stories created in ``[start, end)`` with the existing scrapy spider."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        out = Path(tmp_dir) / "stories.jsonl"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "scrapy",
                "crawl",
                SPIDER_NAME,
                "-a",
                f"START_DATE={start.isoformat()}",
                "-a",
                f"END_DATE={end.isoformat()}",
                "-O",
                str(out),
                "-L",
                "WARNING",
            ],
            cwd=SPIDER_DIR,
            check=True,
        )
        return read_spider_output(out)


def main() -> None:
    """Fetch, upsert, score and store; log what changed."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    now = pd.Timestamp.now(tz="UTC").floor("s")
    SERVING_DIR.mkdir(parents=True, exist_ok=True)
    stories_path, predictions_path = (
        SERVING_DIR / STORIES_FILE,
        SERVING_DIR / PREDICTIONS_FILE,
    )

    if stories_path.exists():
        stories = pd.read_parquet(stories_path)
    else:
        stories = seed_stories(pd.read_json(SNAPSHOT_PATH, dtype={"id": str}))
        logger.info("seeded %d stories from %s", len(stories), SNAPSHOT_PATH)
    start = fetch_start(stories)
    fetched = _run_spider(start, now)
    stories = upsert_stories(stories, fetched, start, now)
    logger.info("fetched %d stories created since %s", len(fetched), start)

    model, card = load_model()
    predictions = (
        pd.read_parquet(predictions_path)
        if predictions_path.exists()
        else empty_predictions()
    )
    ids = select_targets(stories, predictions, card["model_version"], now)
    logger.info("scoring %d stories with %s", len(ids), card["model_version"])
    scored = score_stories(model, card["p0"], stories, ids)
    gaps = find_non_additive(scored, card["base_value"])
    if not gaps.empty:
        logger.warning(
            "%d stories' SHAP values miss their log-odds by more than %g (largest %.4f): %s",
            len(gaps),
            ADDITIVITY_TOLERANCE,
            gaps.abs().max(),
            gaps.round(4).to_dict(),
        )
    predictions = merge_predictions(
        predictions, to_predictions(scored, card["model_version"], now)
    )

    _write_atomic(stories, stories_path)
    _write_atomic(predictions, predictions_path)
    logger.info("wrote %d stories and %d predictions", len(stories), len(predictions))


if __name__ == "__main__":
    main()
