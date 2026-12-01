"""Model input contract: approved columns, leak guard and train-fitted preprocessing."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .keywords import TOPIC_COLUMN_NAMES

LEAKAGE_COLUMNS = frozenset({"points", "num_comments", "y", "is_hit"})

TIME_FEATURES = ["hour", "dow"]
TIME_CATEGORIES = [np.arange(24), np.arange(7)]
NUMERIC_FEATURES = [
    "is_hn_who",
    "title_len",
    "title_words",
    "caps_ratio",
    "is_question",
    "has_number",
    "has_url",
    "url_path_depth",
    "url_is_homepage",
    "url_year",
    "url_is_pdf",
    "queue_1h",
    "queue_6h",
    "same_domain_today",
    "same_url_today",
    "same_author_today",
    "author_post_count",
    "author_recency",
    "author_days_active",
    "author_is_new",
    "author_settled_posts",
    "author_hit_rate",
    "author_mean_log_points",
    "author_ever_viral",
    "domain_n_posts",
    "domain_hit_rate",
    "url_n_prior_posts",
    "hours_since_url_first_posted",
    "url_best_prior_points",
    *[f"topic_{name}" for name in TOPIC_COLUMN_NAMES.values()],
]
CATEGORICAL_FEATURES = [
    "prefix",
    "title_tag",
    "main_topic",
    "url_domain",
    "url_tld",
    "url_origin",
]
TEXT_FEATURE = "title"
MODEL_FEATURE_COLUMNS = [
    TEXT_FEATURE,
    *NUMERIC_FEATURES,
    *TIME_FEATURES,
    *CATEGORICAL_FEATURES,
]
ALLOWED_FEATURE_COLUMNS = frozenset(MODEL_FEATURE_COLUMNS)


def assert_no_leak(frame: pd.DataFrame) -> None:
    """Reject targets, raw outcomes, and columns outside the feature allowlist."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    leaked = sorted(set(frame.columns) & LEAKAGE_COLUMNS)
    if leaked:
        raise ValueError(f"leakage columns are not allowed in model features: {leaked}")
    unapproved = sorted(set(frame.columns) - ALLOWED_FEATURE_COLUMNS)
    if unapproved:
        raise ValueError(f"unapproved model feature columns: {unapproved}")


def model_frame(features: pd.DataFrame) -> pd.DataFrame:
    """Select approved model columns and enforce the no-leak contract."""
    assert_no_leak(features)
    missing = [column for column in MODEL_FEATURE_COLUMNS if column not in features]
    if missing:
        raise ValueError(f"Missing model feature columns: {missing}")
    frame = features.loc[:, MODEL_FEATURE_COLUMNS].copy()
    frame[NUMERIC_FEATURES] = frame[NUMERIC_FEATURES].astype("float32")
    return frame


def make_preprocessor(
    model: Literal["logistic", "lightgbm"],
    *,
    category_min_frequency: int = 100,
) -> ColumnTransformer:
    """Build train-fitted preprocessing for LogisticRegression or LightGBM.

    Many numeric features are NaN by design (no history yet). LightGBM handles
    NaN natively, so it gets them unchanged. LogisticRegression cannot, so its
    numeric block is median-imputed with missing-value indicators, then scaled.
    """
    if model not in {"logistic", "lightgbm"}:
        raise ValueError("model must be 'logistic' or 'lightgbm'")
    if category_min_frequency < 1:
        raise ValueError("category_min_frequency must be a positive integer")

    logistic = model == "logistic"
    # Unlike "passthrough", this always emits sparse output and keeps feature names.
    sparse_passthrough = FunctionTransformer(csr_matrix, feature_names_out="one-to-one")
    numeric = (
        Pipeline(
            [
                (
                    "impute",
                    SimpleImputer(
                        strategy="median", add_indicator=True, keep_empty_features=True
                    ),
                ),
                ("scale", StandardScaler()),
            ]
        )
        if logistic
        else sparse_passthrough
    )
    time = (
        OneHotEncoder(categories=TIME_CATEGORIES, handle_unknown="ignore")
        if logistic
        else sparse_passthrough
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, NUMERIC_FEATURES),
            ("time", time, TIME_FEATURES),
            (
                "categorical",
                OneHotEncoder(
                    min_frequency=category_min_frequency,
                    handle_unknown="infrequent_if_exist",
                ),
                CATEGORICAL_FEATURES,
            ),
            (
                "title_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=5 if logistic else 20,
                    max_features=None if logistic else 5000,
                    sublinear_tf=True,
                ),
                TEXT_FEATURE,
            ),
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )
