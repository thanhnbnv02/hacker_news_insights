"""Basic Hacker News virality pipeline, following the taxifare design.

Frame-level steps (:func:`to_datetime_utc`, :func:`drop_duplicate_urls`,
:func:`time_split`) are plain functions chained with ``DataFrame.pipe``. The
sklearn part (:func:`make_preprocessor`, :func:`make_model`) takes raw
``title``/``url``/``datetime_utc`` columns, so a fitted model can be saved
whole with ``joblib.dump`` and used on raw rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

VIRAL_POINTS = 100
CAT_COLS = ["domain", "hour", "weekday", "prefix"]
FEATURES = CAT_COLS + ["title"]


def to_datetime_utc(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with ``datetime_utc`` parsed from ``created_at_i``."""
    return df.assign(
        datetime_utc=pd.to_datetime(df["created_at_i"], unit="s", utc=True)
    )


def drop_duplicate_urls(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the earliest story of each URL; rows without a URL are kept.

    Requires ``datetime_utc`` (see :func:`to_datetime_utc`). The result is
    sorted by ``datetime_utc``.
    """
    df = df.sort_values("datetime_utc")
    is_repost = df["url"].notnull() & df["url"].duplicated(keep="first")
    return df.loc[~is_repost]


def time_split(
    df: pd.DataFrame, val_start: str, test_start: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split ``df`` by ``datetime_utc`` into train, validation and test frames.

    Train is before ``val_start``, validation from ``val_start`` up to
    ``test_start`` and test from ``test_start`` on. Bounds are UTC dates.
    """
    ts = df["datetime_utc"]
    val_cut = pd.Timestamp(val_start, tz="UTC")
    test_cut = pd.Timestamp(test_start, tz="UTC")
    return (
        df[ts < val_cut],
        df[(ts >= val_cut) & (ts < test_cut)],
        df[ts >= test_cut],
    )


def transform_features(X: pd.DataFrame) -> pd.DataFrame:
    """Build the model features from raw ``title``, ``url`` and ``datetime_utc``."""
    title = X["title"].fillna("")
    domain = (
        X["url"]
        .fillna("")
        .str.extract(r"https?://(?:www\.)?([^/:?#]+)", expand=False)
        .str.lower()
        .fillna("no_url")
    )
    prefix = np.select(
        [title.str.startswith("Show HN"), title.str.startswith("Ask HN")],
        ["show_hn", "ask_hn"],
        default="other",
    )
    datetime_utc = pd.to_datetime(X["datetime_utc"], utc=True)
    return pd.DataFrame(
        {
            "domain": domain,
            "hour": datetime_utc.dt.hour.astype(str),
            "weekday": datetime_utc.dt.dayofweek.astype(str),
            "prefix": prefix,
            "title": title,
        },
        index=X.index,
    )


def make_preprocessor(with_title: bool = True) -> Pipeline:
    """Return the feature pipeline: raw columns in, one-hot (+ TF-IDF) matrix out."""
    transformers: list[tuple[str, BaseEstimator, str | list[str]]] = [
        (
            "cat",
            OneHotEncoder(min_frequency=100, handle_unknown="infrequent_if_exist"),
            CAT_COLS,
        )
    ]
    if with_title:
        transformers.append(
            (
                "word",
                TfidfVectorizer(ngram_range=(1, 2), min_df=5, sublinear_tf=True),
                "title",
            )
        )
    return make_pipeline(
        FunctionTransformer(transform_features), ColumnTransformer(transformers)
    )


def make_model(preprocessor: BaseEstimator, estimator: BaseEstimator) -> Pipeline:
    """Chain ``preprocessor`` and a classifier into one pipeline.

    ``estimator`` is cloned, so the same instance can be plugged into several
    models without them sharing fitted state.
    """
    return Pipeline([("prep", preprocessor), ("clf", clone(estimator))])
