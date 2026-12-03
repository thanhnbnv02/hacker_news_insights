"""Queue pressure and author/domain/URL history features.

Label-free counts use strictly earlier posts. Outcome statistics (hit rate, mean
log points, best log points) only use posts settled at least ``SETTLE_LAG``
before the story being scored.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import numpy as np
import pandas as pd

from .features import get_utc_times

HIT_THRESHOLD = 100
SETTLE_LAG = pd.Timedelta(days=3)
SMOOTHING_M = 10.0
MISSING_KEY_SENTINELS = ("none", "no_url", "[deleted]")
HISTORY_KEYS = ("author", "url_domain", "url")


def _canonical_url(value: object) -> str | None:
    """Return a comparison key for one URL, or ``None`` without a usable host.

    HTTP and HTTPS are equivalent, the host is lowercased without ``www.``,
    default ports, trailing path slashes and fragments are dropped, ``utm_*``
    parameters are removed and the remaining parameters are sorted. Path case is
    preserved.
    """
    if pd.isna(value):
        return None
    try:
        parts = urlsplit(str(value).strip())
        hostname, port = parts.hostname, parts.port
    except ValueError:
        return None
    if not parts.netloc or not hostname:
        return None

    scheme = parts.scheme.casefold()
    host = hostname.casefold().removeprefix("www.")
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    if port is not None and (scheme, port) not in {("http", 80), ("https", 443)}:
        host = f"{host}:{port}"
    query = sorted(
        (name, val)
        for name, val in parse_qsl(parts.query, keep_blank_values=True)
        if not name.casefold().startswith("utm_")
    )
    canonical_scheme = "" if scheme in {"http", "https"} else scheme
    return urlunsplit(
        (canonical_scheme, host, parts.path.rstrip("/"), urlencode(query), "")
    )


def _canonical_url_keys(urls: pd.Series) -> pd.Series:
    """Canonicalize full URLs; unusable values become ``<NA>``."""
    return pd.Series(
        [_canonical_url(value) for value in urls], index=urls.index, dtype="string"
    )


def _clean_identity_keys(
    keys: pd.Series,
    sentinels: Sequence[str] = MISSING_KEY_SENTINELS,
) -> pd.Series:
    """Trim keys and treat missing, blank and placeholder values as NA."""
    values = keys.astype("string").str.strip()
    invalid = values.isna() | values.eq("")
    normalized_sentinels = {value.strip().casefold() for value in sentinels}
    if normalized_sentinels:
        invalid |= values.str.casefold().isin(normalized_sentinels)
    return values.mask(invalid, pd.NA)


def _prior_counts(codes: np.ndarray, times: pd.Series) -> np.ndarray:
    """Count rows in the same group with a strictly earlier time (ties excluded).

    ``codes`` are integer group ids with ``-1`` for an unusable key. Rows with a
    ``-1`` code or a missing time count 0.
    """
    counts = np.zeros(len(codes), dtype=np.int64)
    valid = (codes >= 0) & times.notna().to_numpy()
    ranks = (
        pd.Series(times.to_numpy(dtype="datetime64[ns]")[valid])
        .groupby(codes[valid])
        .rank(method="min")
    )
    counts[valid] = ranks.to_numpy(dtype=np.int64) - 1
    return counts


def engineer_queue_features(
    data: pd.DataFrame,
    time_col: str = "datetime_utc",
    domain_col: str = "url_domain",
    url_col: str = "url",
    author_col: str = "author",
    no_domain_sentinel: str = "none",
    missing_key_sentinels: Sequence[str] = MISSING_KEY_SENTINELS,
) -> pd.DataFrame:
    """Create label-free trailing-volume and strict-prior same-day counts."""
    utc_times = get_utc_times(data, time_col)
    missing = [c for c in (domain_col, url_col, author_col) if c not in data]
    if missing:
        raise KeyError(f"required queue feature columns are missing: {missing}")

    times_ns = utc_times.to_numpy(dtype="datetime64[ns]").view(np.int64)
    sorted_times_ns = np.sort(times_ns, kind="stable")
    current_positions = np.searchsorted(sorted_times_ns, times_ns, side="left")
    features = {}
    for name, window in (
        ("queue_1h", pd.Timedelta(hours=1)),
        ("queue_6h", pd.Timedelta(hours=6)),
    ):
        window_start = np.searchsorted(
            sorted_times_ns, times_ns - window.value, side="left"
        )
        features[name] = np.log1p(current_positions - window_start)

    day_codes, days = pd.factorize(utc_times.dt.normalize())
    same_day_keys = {
        # The default "none" is already a missing-key sentinel; the parameter is for
        # callers whose URL features use another placeholder for stories without a host.
        "same_domain_today": (
            data[domain_col],
            (*missing_key_sentinels, no_domain_sentinel),
        ),
        "same_url_today": (_canonical_url_keys(data[url_col]), missing_key_sentinels),
        "same_author_today": (data[author_col], missing_key_sentinels),
    }
    for name, (keys, sentinels) in same_day_keys.items():
        key_codes, _ = pd.factorize(_clean_identity_keys(keys, sentinels))
        # One integer id per (key, UTC day), so prior counts restart every day.
        group_codes = np.where(key_codes >= 0, key_codes * len(days) + day_codes, -1)
        features[name] = np.log1p(_prior_counts(group_codes, utc_times))
    return pd.DataFrame(features, index=data.index)


def _settled_outcome_features(
    points: np.ndarray,
    codes: np.ndarray,
    times: pd.Series,
    *,
    p0: float,
    hit_threshold: int,
    settle: pd.Timedelta,
    m: float,
) -> dict[str, np.ndarray]:
    """Compute settled per-key aggregates and preserve NaN for missing keys."""
    if np.any(np.isfinite(points) & (points < 0)):
        raise ValueError("points must be non-negative when present")
    n_rows = len(points)
    output = {
        name: np.full(n_rows, np.nan, dtype=np.float64)
        for name in (
            "n",
            "hit_rate",
            "mean_log_points",
            "ever_viral",
            "best_log_points",
        )
    }
    valid_queries = (codes >= 0) & times.notna().to_numpy()
    query_positions = np.flatnonzero(valid_queries)
    output["n"][query_positions] = 0.0
    output["hit_rate"][query_positions] = p0
    output["ever_viral"][query_positions] = 0.0
    source_positions = np.flatnonzero(valid_queries & np.isfinite(points))
    if source_positions.size == 0:
        return output

    events = pd.DataFrame(
        {
            "key": codes[source_positions],
            "settled_at": (times.iloc[source_positions] + settle).array,
            "hit": (points[source_positions] > hit_threshold).astype(np.int64),
            "log_points": np.log1p(points[source_positions]),
        }
    )
    events = (
        events.groupby(["key", "settled_at"], as_index=False, sort=False)
        .agg(
            n=("hit", "size"),
            hits=("hit", "sum"),
            sum_log_points=("log_points", "sum"),
            best_log_points=("log_points", "max"),
        )
        .sort_values(["settled_at", "key"], kind="mergesort")
    )
    by_key = events.groupby("key", sort=False)
    cumulative = ["n", "hits", "sum_log_points"]
    events[cumulative] = by_key[cumulative].cumsum()
    events["best_log_points"] = by_key["best_log_points"].cummax()

    queries = pd.DataFrame(
        {
            "position": query_positions,
            "key": codes[query_positions],
            "time": times.iloc[query_positions].array,
        }
    ).sort_values(["time", "position"], kind="mergesort")
    history = pd.merge_asof(
        queries, events, left_on="time", right_on="settled_at", by="key"
    )

    rows = history["position"].to_numpy(dtype=np.int64)
    n = history["n"].fillna(0).to_numpy(dtype=np.float64)
    hits = history["hits"].fillna(0).to_numpy(dtype=np.float64)
    output["n"][rows] = n
    output["hit_rate"][rows] = (hits + m * p0) / (n + m)
    output["mean_log_points"][rows] = history["sum_log_points"].to_numpy(
        dtype=np.float64
    ) / np.where(n > 0, n, np.nan)
    output["ever_viral"][rows] = (hits > 0).astype(np.float64)
    output["best_log_points"][rows] = history["best_log_points"].to_numpy(
        dtype=np.float64
    )
    return output


def _validate_history_params(
    p0: float, settle: str | pd.Timedelta, m: float
) -> pd.Timedelta:
    """Validate the shared history parameters and return ``settle`` as a Timedelta."""
    if not np.isfinite(p0) or not 0 <= p0 <= 1:
        raise ValueError("p0 must be the finite training base rate in [0, 1]")
    if not np.isfinite(m) or m <= 0:
        raise ValueError("m (smoothing) must be finite and greater than zero")
    settle_delta = pd.Timedelta(settle)
    if settle_delta < SETTLE_LAG:
        raise ValueError("settle cannot be shorter than the required 3-day lag")
    return settle_delta


def add_history_features(
    data: pd.DataFrame,
    p0: float,
    *,
    key: Literal["author", "url_domain", "url"] = "author",
    hit_threshold: int = HIT_THRESHOLD,
    settle: str | pd.Timedelta = SETTLE_LAG,
    m: float = SMOOTHING_M,
) -> pd.DataFrame:
    """Create label-free and settled outcome history for an entity key.

    Label-free counts use strictly earlier posts. Outcome statistics only use
    scores settled at least ``settle`` before the current post. ``p0`` must be
    the viral base rate from the chronological training split. History only sees
    rows inside ``data``, so build features once on the full chronological frame
    and split by time afterwards.
    """
    if key not in HISTORY_KEYS:
        raise ValueError("key must be one of 'author', 'url_domain', or 'url'")
    required = {"datetime_utc", "points", key}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    settle_delta = _validate_history_params(p0, settle, m)

    keys = _canonical_url_keys(data[key]) if key == "url" else data[key]
    codes, _ = pd.factorize(_clean_identity_keys(keys))
    times = get_utc_times(data, "datetime_utc", allow_missing=True)
    valid = (codes >= 0) & times.notna().to_numpy()
    points = pd.to_numeric(data["points"], errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    outcomes = _settled_outcome_features(
        points,
        codes,
        times,
        p0=float(p0),
        hit_threshold=hit_threshold,
        settle=settle_delta,
        m=float(m),
    )
    prior = _prior_counts(codes, times).astype(np.float64)
    prior[~valid] = np.nan

    if key == "url_domain":
        return _domain_history(data.index, prior, outcomes)
    positions = np.flatnonzero(valid)
    activity = pd.DataFrame(
        {
            "code": codes[positions],
            "time": times.to_numpy(dtype="datetime64[ns]")[positions],
        }
    )
    if key == "author":
        return _author_history(data.index, prior, outcomes, valid, positions, activity)
    return _url_history(data.index, prior, outcomes, positions, activity)


def _domain_history(
    index: pd.Index, prior: np.ndarray, outcomes: dict[str, np.ndarray]
) -> pd.DataFrame:
    """Return the domain's prior post count (log1p) and smoothed settled hit rate."""
    output = pd.DataFrame(index=index)
    output["domain_n_posts"] = np.log1p(prior)
    output["domain_hit_rate"] = outcomes["hit_rate"]
    return output


def _author_history(
    index: pd.Index,
    prior: np.ndarray,
    outcomes: dict[str, np.ndarray],
    valid: np.ndarray,
    positions: np.ndarray,
    activity: pd.DataFrame,
) -> pd.DataFrame:
    """Return the author's activity (posts, active days, recency) and settled outcomes.

    ``activity`` holds the code and time of each usable row; ``positions`` maps
    its rows back to rows of ``index``.
    """
    days_active = np.full(len(index), np.nan)
    recency = np.full(len(index), np.nan)
    activity = activity.assign(day=activity["time"].dt.normalize())
    days_active[positions] = activity.groupby("code")["day"].rank(method="dense") - 1
    # Recency is the gap to the previous *distinct* timestamp of the same author.
    ordered = activity.sort_values(["code", "time"], kind="stable")
    first_of_time = ~ordered.duplicated(["code", "time"])
    time_id = first_of_time.cumsum()
    gaps = (
        ordered[first_of_time]
        .groupby("code")["time"]
        .diff()
        .dt.total_seconds()
        .div(3600.0)
    )
    gap_by_time = pd.Series(gaps.to_numpy(), index=time_id[first_of_time].to_numpy())
    # Posts that share an author and timestamp share a time_id, so they get the same
    # gap; ordered.index is the activity row, which positions maps back to the data row.
    recency[positions[ordered.index.to_numpy()]] = time_id.map(gap_by_time).to_numpy()
    output = pd.DataFrame(index=index)
    output["author_post_count"] = prior
    output["author_recency"] = recency
    output["author_days_active"] = days_active
    output["author_is_new"] = np.where(valid, prior == 0, np.nan)
    output["author_settled_posts"] = outcomes["n"]
    output["author_hit_rate"] = outcomes["hit_rate"]
    output["author_mean_log_points"] = outcomes["mean_log_points"]
    output["author_ever_viral"] = outcomes["ever_viral"]
    return output


def _url_history(
    index: pd.Index,
    prior: np.ndarray,
    outcomes: dict[str, np.ndarray],
    positions: np.ndarray,
    activity: pd.DataFrame,
) -> pd.DataFrame:
    """Return the URL's prior posts, hours since first post, best settled log points."""
    first_time = activity.groupby("code")["time"].transform("min")
    hours_since_first = np.full(len(index), np.nan)
    elapsed = (activity["time"] - first_time).dt.total_seconds().div(3600.0)
    hours_since_first[positions] = elapsed.where(elapsed.gt(0)).to_numpy()
    output = pd.DataFrame(index=index)
    output["url_n_prior_posts"] = prior
    output["hours_since_url_first_posted"] = hours_since_first
    output["url_best_prior_points"] = outcomes["best_log_points"]
    return output
