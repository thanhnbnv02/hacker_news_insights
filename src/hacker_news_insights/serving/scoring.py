"""Load the served model and score stories with it."""

import math
from pathlib import Path
from typing import Any

import pandas as pd

from hacker_news_insights.extended_features.modeling import model_frame
from hacker_news_insights.extended_features.pipeline import build_features

from .kinds import KINDS, ViralModel
from .model_card import MODELS_DIR, model_version, read_served_card

CURRENT_MODEL = "lightgbm_extended"
"""The served model: the folder under ``models/`` that the job scores with and
whose card the API reads. Changing this line (then running the job and
restarting the API) is how a new model is deployed. See ``kinds/__init__.py``."""


def load_model(
    name: str = CURRENT_MODEL, models_dir: Path = MODELS_DIR
) -> tuple[ViralModel, dict[str, Any]]:
    """Return the model saved in ``models_dir/<name>/`` and its card.

    Raises if the files changed after the card was written, so a swapped model
    can't be served with another model's threshold or ``base_value``, and if
    the card was picked for another ``FLAGGED_PER_DAY`` (a stale card).
    """
    model_dir = models_dir / name
    card = read_served_card(model_dir)
    if card["kind"] not in KINDS:
        raise ValueError(
            f"{model_dir}: unknown kind {card['kind']!r}, expected one of {sorted(KINDS)}"
        )
    if model_version(card["kind"], model_dir) != card["model_version"]:
        raise ValueError(
            f"{model_dir} changed since it was carded; run serving.model_card {card['kind']}"
        )
    model = KINDS[card["kind"]].load(model_dir)
    if not math.isclose(model.base_value, card["base_value"], abs_tol=1e-9):
        raise ValueError(f"{model_dir}: base_value does not match its card")
    return model, card


def score_stories(
    model: ViralModel, p0: float, history: pd.DataFrame, ids: pd.Series
) -> pd.DataFrame:
    """Return ``id``, ``probability`` and one SHAP column per ``model_frame`` column for ``ids``.

    ``history`` holds raw story rows: the stories in ``ids`` and every story
    posted before them, because history features only see rows in the frame.
    """
    if not history.index.is_unique:
        raise ValueError("history needs a unique index")
    missing = set(ids) - set(history["id"])
    if missing:
        raise ValueError(
            f"{len(missing)} ids are not in history, e.g. {sorted(missing)[:3]}"
        )
    features = model_frame(build_features(history, p0))
    targets = features[history["id"].isin(ids).to_numpy()]
    return (
        history.loc[targets.index, ["id"]]
        .assign(probability=model.predict_proba(targets))
        .join(model.explain(targets))
    )
