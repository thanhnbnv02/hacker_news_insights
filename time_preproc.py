"""Time and queue feature engineering for Hacker News story frames.

The input frame is expected to be in the canonical feature-engineering form:
``datetime_utc`` is timezone-aware, and queue features can use ``url_domain``,
``url`` and ``author`` from the earlier pipeline stages. These functions do
not mutate the input and return only new columns on the input index.

Typical composition::

    from time_preproc import engineer_queue_features, engineer_time_features

    features = df.join(engineer_time_features(df)).join(engineer_queue_features(df))

For logistic models, encode ``hour`` and ``dow`` as categorical columns in the
model pipeline and scale numeric features there. Circular time features are
available separately for a dummy baseline via ``engineer_dummy_time_features``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _get_utc_times(data: pd.DataFrame, time_col: str) -> pd.Series:
    """Return a validated UTC timestamp Series without changing ``data``."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if time_col not in data.columns:
        raise KeyError(f"required time column {time_col!r} is missing")

    times = data[time_col]
    if not isinstance(times.dtype, pd.DatetimeTZDtype):
        raise TypeError(
            f"{time_col!r} must contain timezone-aware datetimes; "
            "derive it from the raw timestamp in the upstream pipeline"
        )
    if times.isna().any():
        raise ValueError(f"{time_col!r} cannot contain missing timestamps")

    return times.dt.tz_convert("UTC")


def _strict_prior_same_day_counts(
    keys: pd.Series,
    utc_times: pd.Series,
    *,
    exclude_no_domain: bool = False,
) -> np.ndarray:
    """Count rows with the same key and UTC date at a strictly earlier time.

    Rows sharing a timestamp are considered simultaneous, so none of them
    count one another. Missing keys are not treated as a shared identity.
    """
    n_rows = len(utc_times)
    counts = np.zeros(n_rows, dtype=np.int64)

    valid = keys.notna().to_numpy()
    if exclude_no_domain:
        # Support both the canonical URL-feature sentinel and the notebook's
        # earlier spelling, without counting self-posts as one shared domain.
        no_domain = keys.astype("string").str.casefold().isin({"none", "no_url", ""})
        valid &= ~no_domain.to_numpy()

    positions = np.flatnonzero(valid)
    if positions.size == 0:
        return counts

    times = utc_times.iloc[positions]
    days = times.dt.normalize()
    # Factorize (key, UTC date) once, then perform a stable, vectorized pass.
    group_codes, _ = pd.MultiIndex.from_arrays(
        [keys.iloc[positions].array, days.array]
    ).factorize(sort=False)
    ordered = pd.DataFrame(
        {
            "position": positions,
            "group": group_codes,
            "time": times.array,
        }
    ).sort_values(["group", "time"], kind="mergesort")

    # cumcount() counts tied rows too; subtract each row's position within its
    # tied timestamp so simultaneous posts all see the same strict-prior count.
    in_group = ordered.groupby("group", sort=False).cumcount()
    in_tie = ordered.groupby(["group", "time"], sort=False).cumcount()
    prior = (in_group - in_tie).to_numpy(dtype=np.int64)
    counts[ordered["position"].to_numpy(dtype=np.int64)] = prior
    return counts


def _log1p_counts(counts: np.ndarray, index: pd.Index, column: str) -> pd.Series:
    return pd.Series(np.log1p(counts), index=index, name=column)


def engineer_time_features(
    data: pd.DataFrame,
    time_col: str = "datetime_utc",
) -> pd.DataFrame:
    """Return integer hour and day-of-week features on ``data.index``.

    ``hour`` is in 0–23. ``dow`` follows pandas' convention (Monday=0,
    Sunday=6), matching the existing notebook's ``dayofweek`` values.
    """
    utc_times = _get_utc_times(data, time_col)
    return pd.DataFrame(
        {
            "hour": utc_times.dt.hour.astype("int8"),
            "dow": utc_times.dt.dayofweek.astype("int8"),
        },
        index=data.index,
    )


def engineer_dummy_time_features(
    data: pd.DataFrame,
    time_col: str = "datetime_utc",
) -> pd.DataFrame:
    """Return opt-in cyclic time features for a dummy baseline only.

    These features are intentionally separate from ``engineer_time_features``
    and should not be passed to the main logistic or LightGBM models.
    """
    utc_times = _get_utc_times(data, time_col)
    hour = utc_times.dt.hour.to_numpy(dtype=np.float64)
    dow = utc_times.dt.dayofweek.to_numpy(dtype=np.float64)
    hour_phase = 2.0 * np.pi * hour / 24.0
    dow_phase = 2.0 * np.pi * dow / 7.0
    return pd.DataFrame(
        {
            "hour_sin": np.sin(hour_phase),
            "hour_cos": np.cos(hour_phase),
            "dow_sin": np.sin(dow_phase),
            "dow_cos": np.cos(dow_phase),
        },
        index=data.index,
    )


def engineer_queue_features(
    data: pd.DataFrame,
    time_col: str = "datetime_utc",
    domain_col: str = "url_domain",
    url_col: str = "url",
    author_col: str = "author",
) -> pd.DataFrame:
    """Return label-free post-volume and same-day competition features.

    ``queue_1h`` and ``queue_6h`` count posts in the trailing interval
    ``[t - window, t)``. Same-day features count only posts with the same key
    and UTC date whose timestamp is strictly less than the current timestamp.
    Equal-second submissions do not count one another. Counts are transformed
    with ``log1p`` as specified in ``instruction.md``.

    The canonical upstream frame must contain ``datetime_utc``, ``url_domain``,
    ``url`` and ``author`` (or the corresponding column names passed here).
    Missing URL/domain/author values are not treated as matching identities.
    """
    utc_times = _get_utc_times(data, time_col)
    key_columns = (domain_col, url_col, author_col)
    missing = [column for column in key_columns if column not in data.columns]
    if missing:
        raise KeyError(f"required queue feature columns are missing: {missing}")

    n_rows = len(data)
    time_ns = utc_times.array.asi8
    one_hour_ns = pd.Timedelta(hours=1).value
    six_hours_ns = pd.Timedelta(hours=6).value
    sorted_time_ns = np.sort(time_ns, kind="stable")

    # searchsorted(left) excludes submissions at the current timestamp and
    # includes a post exactly on the lower boundary of each trailing window.
    queue_1h = np.searchsorted(sorted_time_ns, time_ns, side="left") - np.searchsorted(
        sorted_time_ns, time_ns - one_hour_ns, side="left"
    )
    queue_6h = np.searchsorted(sorted_time_ns, time_ns, side="left") - np.searchsorted(
        sorted_time_ns, time_ns - six_hours_ns, side="left"
    )

    same_domain = _strict_prior_same_day_counts(
        data[domain_col], utc_times, exclude_no_domain=True
    )
    same_url = _strict_prior_same_day_counts(data[url_col], utc_times)
    same_author = _strict_prior_same_day_counts(data[author_col], utc_times)

    return pd.DataFrame(
        {
            "queue_1h": np.log1p(queue_1h),
            "queue_6h": np.log1p(queue_6h),
            "same_domain_today": np.log1p(same_domain),
            "same_url_today": np.log1p(same_url),
            "same_author_today": np.log1p(same_author),
        },
        index=data.index,
    )
