"""The labelled snapshot that models are trained and carded on."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from hacker_news_insights.base_features.base_features_pipeline import to_datetime_utc
from hacker_news_insights.extended_features.history import HIT_THRESHOLD
from hacker_news_insights.extended_features.modeling import model_frame
from hacker_news_insights.extended_features.pipeline import build_features

RAW_PATH = Path("raw_data/hacker_news_data_30_11.json")
# Train is before VAL_START, validation up to TEST_START, test after. Move both
# forward to retrain on more data.
VAL_START = "2026-07-01"
TEST_START = "2026-09-01"


@dataclass(frozen=True)
class TrainingData:
    """``model_frame`` rows and their outcomes, on the same index."""

    features: pd.DataFrame
    outcomes: pd.DataFrame  # datetime_utc, points, y
    p0: float


def label_stories(raw: pd.DataFrame, val_start: str = VAL_START) -> TrainingData:
    """Build features and labels for raw snapshot rows.

    ``p0`` is the viral base rate of the stories before ``val_start``, so no
    validation or test outcome leaks into the history features.
    """
    stories = to_datetime_utc(raw)
    outcomes = stories[["datetime_utc", "points"]].assign(
        y=(stories["points"] > HIT_THRESHOLD).astype(int)
    )
    is_train = outcomes["datetime_utc"] < pd.Timestamp(val_start, tz="UTC")
    if not is_train.any():
        raise ValueError(f"no stories before val_start {val_start}")
    p0 = float(outcomes.loc[is_train, "y"].mean())
    return TrainingData(model_frame(build_features(stories, p0)), outcomes, p0)


def load_training_data(raw_path: Path = RAW_PATH) -> TrainingData:
    """Read the snapshot JSON and label it with the default split."""
    return label_stories(pd.read_json(raw_path))
