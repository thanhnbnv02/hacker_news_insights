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
available separately for a dummy baseline via
``engineer_cyclic_time_features``. ``engineer_dummy_time_features`` remains as
a compatibility alias.
"""

from __future__ import annotations

from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import numpy as np
import pandas as pd


def _get_utc_times(data: pd.DataFrame, time_col: str) -> pd.Series:
    """Return a validated UTC timestamp Series without changing ``data``."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if time_col not in data.columns:
        raise KeyError(f"required time column {time_col!r} is missing")

    times = data[time_col]
    is_timezone_aware = isinstance(times.dtype, pd.DatetimeTZDtype)
    if isinstance(times.dtype, pd.ArrowDtype):
        arrow_type = times.dtype.pyarrow_dtype
        is_timezone_aware = (
            getattr(arrow_type, "unit", None) in {"s", "ms", "us", "ns"}
            and getattr(arrow_type, "tz", None) is not None
        )
    if not is_timezone_aware:
        raise TypeError(
            f"{time_col!r} must contain timezone-aware datetimes; "
            "derive it from the raw timestamp in the upstream pipeline"
        )
    if times.isna().any():
        raise ValueError(f"{time_col!r} cannot contain missing timestamps")

    utc_times = times.dt.tz_convert("UTC").dt.as_unit("ns")
    utc_values = utc_times.to_numpy(dtype="datetime64[ns]")
    return pd.Series(
        pd.to_datetime(utc_values, utc=True), index=data.index, name=times.name
    )


def _strict_prior_same_day_counts(
    keys: pd.Series,
    utc_times: pd.Series,
    *,
    missing_sentinels: tuple[str, ...] = (),
) -> np.ndarray:
    """Count rows with the same key and UTC date at a strictly earlier time.

    Rows sharing a timestamp are considered simultaneous, so none of them
    count one another. Missing keys, blank keys and configured sentinels are
    not treated as shared identities.
    """
    n_rows = len(utc_times)
    counts = np.zeros(n_rows, dtype=np.int64)

    valid = keys.notna().to_numpy()
    key_strings = keys.astype("string").str.strip()
    missing_keys = key_strings.eq("")
    normalized_sentinels = {value.strip().casefold() for value in missing_sentinels}
    if normalized_sentinels:
        missing_keys |= key_strings.str.casefold().isin(normalized_sentinels)
    valid &= ~missing_keys.fillna(False).to_numpy()

    positions = np.flatnonzero(valid)
    if positions.size == 0:
        return counts

    times = utc_times.iloc[positions]
    days = times.dt.normalize()
    # Factorize (key, UTC date) once, then sort and compute strict-prior counts.
    group_codes, _ = pd.MultiIndex.from_arrays(
        [keys.iloc[positions].array, days.array]
    ).factorize(sort=False)
    ordered = pd.DataFrame(
        {
            "position": positions,
            "group": group_codes,
            "time": times.array,
        }
    ).sort_values(["group", "time"])

    # cumcount() counts tied rows too; subtract each row's position within its
    # tied timestamp so simultaneous posts all see the same strict-prior count.
    in_group = ordered.groupby("group", sort=False).cumcount()
    in_tie = ordered.groupby(["group", "time"], sort=False).cumcount()
    prior = (in_group - in_tie).to_numpy(dtype=np.int64)
    counts[ordered["position"].to_numpy(dtype=np.int64)] = prior
    return counts


def engineer_time_features(
    data: pd.DataFrame,
    time_col: str = "datetime_utc",
) -> pd.DataFrame:
    """Return integer UTC hour and day-of-week features on ``data.index``.

    ``hour`` is in 0-23. ``dow`` follows pandas' convention (Monday=0,
    Sunday=6), matching the existing notebook's ``dayofweek`` values. UTC
    boundaries are intentional; in US time zones, a new UTC day can begin
    during the previous local calendar day.
    """
    utc_times = _get_utc_times(data, time_col)
    return pd.DataFrame(
        {
            "hour": utc_times.dt.hour.astype("int8"),
            "dow": utc_times.dt.dayofweek.astype("int8"),
        },
        index=data.index,
    )


def engineer_cyclic_time_features(
    data: pd.DataFrame,
    time_col: str = "datetime_utc",
) -> pd.DataFrame:
    """Return opt-in cyclic UTC time features for a dummy baseline only.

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


# Preserve the previous public name for existing notebook and downstream callers.
engineer_dummy_time_features = engineer_cyclic_time_features


def _canonical_url_keys(urls: pd.Series) -> pd.Series:
    """Return URL grouping keys with transport and tracking differences removed."""
    canonical_keys: list[object] = []
    for value in urls:
        if pd.isna(value):
            canonical_keys.append(pd.NA)
            continue

        raw_url = str(value).strip()
        if not raw_url:
            canonical_keys.append(pd.NA)
            continue

        try:
            parts = urlsplit(raw_url)
            hostname = parts.hostname
            port = parts.port
        except ValueError:
            canonical_keys.append(pd.NA)
            continue
        if not parts.netloc or not hostname:
            canonical_keys.append(pd.NA)
            continue

        scheme = parts.scheme.casefold()
        host = hostname.casefold()
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        if port is not None and not (
            (scheme == "http" and port == 80) or (scheme == "https" and port == 443)
        ):
            host = f"{host}:{port}"

        path = parts.path.rstrip("/")
        query = [
            (key, value)
            for key, value in parse_qsl(parts.query, keep_blank_values=True)
            if not key.casefold().startswith("utm_")
        ]
        canonical_scheme = "" if scheme in {"http", "https"} else scheme
        canonical_keys.append(
            urlunsplit((canonical_scheme, host, path, urlencode(query), ""))
        )

    return pd.Series(canonical_keys, index=urls.index, dtype="string")


def engineer_queue_features(
    data: pd.DataFrame,
    time_col: str = "datetime_utc",
    domain_col: str = "url_domain",
    url_col: str = "url",
    author_col: str = "author",
    no_domain_sentinel: str = "none",
    missing_key_sentinels: tuple[str, ...] = ("none", "no_url", "[deleted]"),
) -> pd.DataFrame:
    """Return label-free post-volume and same-day competition features.

    ``queue_1h`` and ``queue_6h`` count posts in the trailing interval
    ``[t - window, t)``. Same-day features count only posts with the same key
    and UTC date whose timestamp is strictly less than the current timestamp.
    Equal-second submissions do not count one another. HTTP and HTTPS URLs
    share a grouping key; host case, trailing slashes, fragments, and ``utm_*``
    query parameters are ignored, while path case and other query parameters
    are retained. Counts are transformed with ``log1p`` as specified in
    ``instruction.md``.

    The canonical upstream frame must contain ``datetime_utc``, ``url_domain``,
    ``url`` and ``author`` (or the corresponding column names passed here).
    Missing URL/domain/author values, blank keys, and the case-insensitive
    ``missing_key_sentinels`` (``"none"``, ``"no_url"`` and ``"[deleted]"`` by
    default) are not treated as matching identities. ``no_domain_sentinel``
    adds a configurable domain-only sentinel (``"none"`` by default).
    """
    utc_times = _get_utc_times(data, time_col)
    key_columns = (domain_col, url_col, author_col)
    missing = [column for column in key_columns if column not in data.columns]
    if missing:
        raise KeyError(f"required queue feature columns are missing: {missing}")

    time_ns = utc_times.to_numpy(dtype="datetime64[ns]").view(np.int64)
    one_hour_ns = pd.Timedelta(hours=1).value
    six_hours_ns = pd.Timedelta(hours=6).value
    sorted_time_ns = np.sort(time_ns, kind="stable")

    # searchsorted(left) excludes submissions at the current timestamp and
    # includes a post exactly on the lower boundary of each trailing window.
    current_positions = np.searchsorted(sorted_time_ns, time_ns, side="left")
    queue_1h = current_positions - np.searchsorted(
        sorted_time_ns, time_ns - one_hour_ns, side="left"
    )
    queue_6h = current_positions - np.searchsorted(
        sorted_time_ns, time_ns - six_hours_ns, side="left"
    )

    shared_sentinels = (*missing_key_sentinels, no_domain_sentinel)
    same_domain = _strict_prior_same_day_counts(
        data[domain_col], utc_times, missing_sentinels=shared_sentinels
    )
    same_url = _strict_prior_same_day_counts(
        _canonical_url_keys(data[url_col]),
        utc_times,
        missing_sentinels=missing_key_sentinels,
    )
    same_author = _strict_prior_same_day_counts(
        data[author_col], utc_times, missing_sentinels=missing_key_sentinels
    )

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
