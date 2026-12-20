"""Read-only API over the daily job's output.

The API never loads the model. The daily job (``serving.score_new``) scores
stories and writes them where ``store.SERVING_URI`` points (a local folder or
a Cloud Storage folder); this app only reads those files, so the job can run
while the API keeps serving.

Run: ``uv run uvicorn api.fast:app --reload``
"""

import json
from datetime import datetime
from functools import lru_cache
from typing import Annotated, Literal

import numpy as np
import openai
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException
from openai import OpenAI
from pydantic import BaseModel, Field

from hacker_news_insights.extended_features.history import HIT_THRESHOLD, SETTLE_LAG
from hacker_news_insights.serving import store
from hacker_news_insights.serving.embeddings import (
    ASK_WINDOW,
    CHAT_MODEL,
    EMBED_MODEL,
    EMBEDDINGS_FILE,
    MAX_ANSWER_TOKENS,
    NO_MATCH_ANSWER,
    REASONING_EFFORT,
    SYSTEM_PROMPT,
    build_prompt,
    embed_texts,
    make_client,
    top_k,
)
from hacker_news_insights.serving.model_card import MODELS_DIR, read_served_card
from hacker_news_insights.serving.score_new import PREDICTIONS_FILE, STORIES_FILE
from hacker_news_insights.serving.scoring import CURRENT_MODEL
from hacker_news_insights.serving.viral import LIST_WINDOW, label_viral

# Refuses a stale card (picked for another FLAGGED_PER_DAY), so a bad image fails to start.
_CARD = read_served_card(MODELS_DIR / CURRENT_MODEL)
# These come from the served model's card, written by code (model_card.py), never typed in.
THRESHOLD: float = _CARD["threshold"]
BASE_VALUE: float = _CARD["base_value"]
ANSWERS_FILE = "answers.parquet"
"""Answers recorded by ``api/record_answers.py``, served when there is no OpenRouter key."""
DEFAULT_K = 25

VIRAL_RULE = (
    f"A story is viral if it has more than {HIT_THRESHOLD} points, whatever its age. "
    f"A story at or under {HIT_THRESHOLD} points is not viral once settled (we hold its "
    f"points from at least {SETTLE_LAG.days} days after posting); while fresh, it is viral "
    f"if the model's probability is at least the threshold (chosen so about "
    f"{_CARD['flagged_per_day_target']} stories a day are flagged on validation; live "
    f"counts drift with the scores)."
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
        description=f"'points' if the story is judged on its real points (more than "
        f"{HIT_THRESHOLD}, or settled), 'model' if it is fresh, at or under "
        f"{HIT_THRESHOLD} points, and judged on the model's probability."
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


class AskRequest(BaseModel):
    """A question about the recent viral stories (more than ``HIT_THRESHOLD`` points)."""

    question: str = Field(min_length=1, max_length=500)
    k: int = Field(
        DEFAULT_K, ge=1, le=50, description="How many stories to answer from."
    )


class AskResponse(BaseModel):
    """The answer and the stories it was drawn from, most similar first."""

    answer: str
    sources: list[StorySummary]
    recorded_at: datetime | None = Field(
        None,
        description="When the answer was recorded, or null if it was generated for this request.",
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
        columns=[
            "id",
            "title",
            "url",
            "points",
            "num_comments",
            "created_at_i",
            "fetched_at",
        ],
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


@lru_cache(maxsize=1)
def _read_embeddings(embeddings_key: str) -> pd.DataFrame:
    """Read the job's embeddings; the file's version key is the cache key."""
    return store.read_parquet(EMBEDDINGS_FILE)


def get_embeddings() -> pd.DataFrame:
    """Return the stored story embeddings."""
    if not store.exists(EMBEDDINGS_FILE):
        raise HTTPException(
            503,
            "no embeddings yet: set OPENROUTER_API_KEY and run the daily job (make score-new)",
        )
    return _read_embeddings(store.version_key(EMBEDDINGS_FILE))


Embeddings = Annotated[pd.DataFrame, Depends(get_embeddings)]


def get_openrouter() -> OpenAI | None:
    """Return the OpenRouter client, or ``None`` without a key; tests override this dependency."""
    return make_client()


OpenRouter = Annotated[OpenAI | None, Depends(get_openrouter)]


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


def _find_recorded_answer(request: AskRequest, stories: pd.DataFrame) -> AskResponse:
    """Return the recorded answer to ``request``; a 503 says how to ask anything else.

    Answers were recorded with ``DEFAULT_K`` stories, so another ``k`` has none.
    """
    if request.k == DEFAULT_K and store.exists(ANSWERS_FILE):
        answers = store.read_parquet(ANSWERS_FILE).set_index("question")
        if request.question in answers.index:
            recorded = answers.loc[request.question]
            sources = stories.set_index("id", drop=False).loc[recorded["source_ids"]]
            return AskResponse(
                answer=recorded["answer"],
                sources=[
                    StorySummary(**_summary(row))
                    for _, row in label_viral(sources, THRESHOLD).iterrows()
                ],
                recorded_at=recorded["recorded_at"],
            )
    raise HTTPException(
        503,
        "no saved answer to this question: set OPENROUTER_API_KEY and restart the API to ask your own",
    )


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


@app.post("/ask")
def ask(
    request: AskRequest,
    stories: ScoredStories,
    embeddings: Embeddings,
    client: OpenRouter,
) -> AskResponse:
    """Answer a question from the stories over ``HIT_THRESHOLD`` points of the 14 days before the newest story.

    Only points count, whatever the story's age or score, so every source is
    viral by points in ``/stories`` too. The window is anchored to the newest
    scored story, as in ``/stories``: a story exactly 14 days older is left out. Only stories embedded with the current ``EMBED_MODEL`` are
    searched. Any OpenRouter failure (outage, spent credit, moderation) or a reply
    without an answer is a 502; the upstream message is not passed on.
    Without ``OPENROUTER_API_KEY``, only recorded answers are available.
    """
    if client is None:
        return _find_recorded_answer(request, stories)
    # The job keeps embeddings from its own clock (now - 14 days, inclusive), which starts
    # minutes later than this window; stories in that gap have no embedding, so aren't searched.
    window_start = stories["created_at_i"].max() - ASK_WINDOW.total_seconds()
    current = embeddings.loc[
        embeddings["embed_model"] == EMBED_MODEL, ["id", "embedding"]
    ]
    candidates = stories.merge(current, on="id", how="inner", validate="one_to_one")
    is_candidate = (candidates["created_at_i"] > window_start) & (
        candidates["points"] > HIT_THRESHOLD
    )
    # label_viral only fills the sources' viral fields (all "points"), as /stories shows them.
    candidates = label_viral(candidates[is_candidate], THRESHOLD)
    if candidates.empty:
        return AskResponse(answer=NO_MATCH_ANSWER, sources=[])
    try:
        query_vector = embed_texts(client, [request.question])[0]
        hits = top_k(query_vector, candidates, request.k)
        reply = client.chat.completions.create(
            model=CHAT_MODEL,
            temperature=0.1,
            max_tokens=MAX_ANSWER_TOKENS,
            # OpenRouter's own form; it maps the effort onto each provider's setting.
            extra_body={"reasoning": {"effort": REASONING_EFFORT}},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(request.question, hits)},
            ],
        )
    except openai.APIError as error:
        raise HTTPException(
            502, f"OpenRouter request failed: {type(error).__name__}"
        ) from error
    # OpenRouter can answer 200 without choices (or a message) when the provider fails.
    message = reply.choices[0].message if reply.choices else None
    answer = message.content if message is not None else None
    if not answer:
        raise HTTPException(502, "OpenRouter returned no answer")
    return AskResponse(
        answer=answer,
        sources=[StorySummary(**_summary(row)) for _, row in hits.iterrows()],
    )
