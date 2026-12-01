"""Leakage-safe Phase 1 feature engineering for Hacker News stories.

:func:`build_features` accepts raw Algolia snapshot rows and returns a
feature-only DataFrame with the input's index and row order. It owns timestamp
parsing, so callers do not depend on notebook state. Outcome-derived histories
only use stories settled at least three days before the story being scored.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import (
    engineer_time_features,
    engineer_title_features,
    engineer_url_features,
)
from .history import (
    HISTORY_KEYS,
    HIT_THRESHOLD,
    SETTLE_LAG,
    SMOOTHING_M,
    add_history_features,
    engineer_queue_features,
)

REQUIRED_RAW_COLUMNS = ["id", "title", "url", "points", "author", "created_at_i"]


def build_features(
    raw: pd.DataFrame,
    p0: float,
    *,
    hit_threshold: int = HIT_THRESHOLD,
    settle: str | pd.Timedelta = SETTLE_LAG,
    smoothing_m: float = SMOOTHING_M,
) -> pd.DataFrame:
    """Build all Phase 1 features directly from raw Algolia story rows.

    ``p0`` must be the viral base rate (``points > hit_threshold``) from the
    chronological training split. Raw outcomes are used internally only to
    calculate settled history and are omitted from the returned feature-only
    DataFrame. The caller's input is not mutated; output rows keep its order
    and index.

    History features only see rows inside ``raw``. Call this once on the full
    chronological frame (train, validation and test together) and split the
    result by time afterwards. Building each split separately resets every
    author, domain and URL history at the split boundary. This does not leak
    because outcome features already require a 3-day settle lag.
    """
    if not isinstance(raw, pd.DataFrame):
        raise TypeError("raw must be a pandas DataFrame")
    missing = set(REQUIRED_RAW_COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"Missing required raw columns: {sorted(missing)}")
    if raw["id"].isna().any() or raw["id"].astype(str).duplicated().any():
        raise ValueError("id values must be present and unique")
    if not np.isfinite(p0) or not 0 <= p0 <= 1:
        raise ValueError("p0 must be the finite training base rate in [0, 1]")
    settle_delta = pd.Timedelta(settle)
    if settle_delta < SETTLE_LAG:
        raise ValueError("settle cannot be shorter than the required 3-day lag")
    if not np.isfinite(smoothing_m) or smoothing_m <= 0:
        raise ValueError("smoothing_m must be finite and greater than zero")

    working = raw[REQUIRED_RAW_COLUMNS].reset_index(drop=True)
    working["datetime_utc"] = pd.to_datetime(
        working["created_at_i"], unit="s", utc=True, errors="coerce"
    )
    if working["datetime_utc"].isna().any():
        raise ValueError("created_at_i must contain valid Unix timestamps")

    url_features = engineer_url_features(working)
    working["url_domain"] = url_features["url_domain"]
    histories = [
        add_history_features(
            working,
            p0=p0,
            key=key,
            hit_threshold=hit_threshold,
            settle=settle_delta,
            m=smoothing_m,
        )
        for key in HISTORY_KEYS
    ]
    features = pd.concat(
        [
            working["title"].fillna("").astype(str),
            engineer_title_features(working),
            url_features,
            engineer_time_features(working),
            engineer_queue_features(working),
            *histories,
        ],
        axis=1,
    )
    features.index = raw.index
    return features
