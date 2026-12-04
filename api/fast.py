"""Read-only API over the daily job's output.

The API never loads the model. The daily job (``serving.score_new``) scores
stories and writes them where ``store.SERVING_URI`` points (a local folder or
a Cloud Storage folder); this app only reads those files, so the job can run
while the API keeps serving.

Run: ``uv run uvicorn api.fast:app --reload``
"""

import json
from functools import lru_cache
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from hacker_news_insights.extended_features.history import HIT_THRESHOLD, SETTLE_LAG
from hacker_news_insights.serving import store
from hacker_news_insights.serving.model_card import MODELS_DIR, read_card
from hacker_news_insights.serving.score_new import PREDICTIONS_FILE, STORIES_FILE
from hacker_news_insights.serving.scoring import CURRENT_MODEL

_CARD = read_card(MODELS_DIR / CURRENT_MODEL)
# Both come from the served model's card, written by code (model_card.py), never typed in.
THRESHOLD: float = _CARD["threshold"]
BASE_VALUE: float = _CARD["base_value"]
LIST_WINDOW = pd.Timedelta(hours=24)

VIRAL_RULE = (
    f"A story is viral if it is settled (we hold its points from at least "
    f"{SETTLE_LAG.days} days after posting) and has more than {HIT_THRESHOLD} points, "
    f"or, while fresh, if the model's probability is at least the threshold "
    f"(chosen so about 20 stories a day are flagged on validation)."
)

app = FastAPI(title="Hacker News viral stories", description=VIRAL_RULE)


class StorySummary(BaseModel):
    """One story in the list."""

    id: str
    title: str | None
    url: str | None
    points: int = Field(description="Points when the story was last fetched.")
    created_at_i: int = Field(description="Posting time, Unix seconds (UTC).")
    probability: float = Field(
        description="Model score in [0, 1]. It ranks stories well but is not a calibrated chance."
    )
    viral: bool = Field(description=VIRAL_RULE)
    viral_source: Literal["points", "model"] = Field(
        description="'points' if the story is settled and judged on its real points, "
        "'model' if it is fresh and judged on the model's probability."
    )


class Prediction(BaseModel):
    """The model's output for one story."""

    probability: float
    base_value: float = Field(
        description="Log-odds every explanation starts from: the model's average raw score."
    )
    shap: dict[str, float] = Field(
        description="Contribution of each model input, in log-odds. Positive pushes toward "
        "viral. base_value + sum(shap) is the story's log-odds; its sigmoid is probability."
    )


class StoryDetail(StorySummary):
    """One story with its full explanation."""

    prediction: Prediction


@lru_cache(maxsize=1)
def _read_scored_stories(stories_key: str, predictions_key: str) -> pd.DataFrame:
    """Read the job's files; their version keys are the cache key, so a new run triggers a reload."""
    predictions = store.read_parquet(PREDICTIONS_FILE)
    stories = store.read_parquet(
        STORIES_FILE,
        columns=["id", "title", "url", "points", "created_at_i", "fetched_at"],
    )
    return predictions.merge(stories, on="id", how="inner", validate="one_to_one")


def get_scored_stories() -> pd.DataFrame:
    """Return every scored story joined with its latest fetched fields."""
    names = [STORIES_FILE, PREDICTIONS_FILE]
    if not all(store.exists(name) for name in names):
        raise HTTPException(
            503, "no predictions yet: run the daily job (make score-new)"
        )
    return _read_scored_stories(*(store.version_key(name) for name in names))


ScoredStories = Annotated[pd.DataFrame, Depends(get_scored_stories)]


def label_viral(stories: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Add ``viral`` and ``viral_source`` using the viral rule.

    A story is settled when its stored points were fetched at least
    ``SETTLE_LAG`` after posting: it is then viral if ``points > HIT_THRESHOLD``.
    Otherwise it is fresh, and viral if ``probability >= threshold``. Settledness
    comes from the stored data, not the clock, so a late job run never judges a
    story on points that were still climbing.
    """
    created = pd.to_datetime(stories["created_at_i"], unit="s", utc=True)
    is_settled = stories["fetched_at"] - created >= SETTLE_LAG
    return stories.assign(
        viral=(is_settled & (stories["points"] > HIT_THRESHOLD))
        | (~is_settled & (stories["probability"] >= threshold)),
        viral_source=is_settled.map({True: "points", False: "model"}),
    )


def _summary(row: pd.Series) -> dict:
    """Return the row's StorySummary fields as plain Python values (NaN becomes None)."""
    fields = {}
    for field in StorySummary.model_fields:
        value = row[field]
        if pd.isna(value):
            value = None
        elif isinstance(value, np.generic):
            value = value.item()
        fields[field] = value
    return fields


@app.get("/")
def root() -> dict[str, str]:
    """Health check."""
    return {"status": "ok"}


@app.get("/stories")
def list_stories(stories: ScoredStories) -> list[StorySummary]:
    """Stories posted in the 24 h before the newest scored story, newest first, without SHAP.

    The window is anchored to the newest story rather than the clock, so a late
    job run shows the last day of data instead of an empty list. A story exactly
    24 h older than the newest is left out.
    """
    if stories.empty:
        return []
    created = stories["created_at_i"]
    window_start = created.max() - LIST_WINDOW.total_seconds()
    recent = stories[created > window_start].sort_values(
        ["created_at_i", "id"], ascending=[False, True]
    )
    return [
        StorySummary(**_summary(row))
        for _, row in label_viral(recent, THRESHOLD).iterrows()
    ]


@app.get("/stories/{story_id}")
def get_story(story_id: str, stories: ScoredStories) -> StoryDetail:
    """One scored story with its probability, viral label and SHAP explanation."""
    match = stories[stories["id"] == story_id]
    if match.empty:
        raise HTTPException(404, f"story {story_id} is not scored")
    row = label_viral(match, THRESHOLD).iloc[0]
    return StoryDetail(
        **_summary(row),
        prediction=Prediction(
            probability=row["probability"],
            base_value=BASE_VALUE,
            shap=json.loads(row["shap"]),
        ),
    )
