"""Label-free title, URL and time features for Hacker News stories."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .keywords import (
    FALLBACK_TOPIC,
    PREFIX_PATTERNS,
    TAG_PATTERNS,
    TOPIC_COLUMN_NAMES,
    TOPIC_REGEX,
    TOPIC_STRIP_REGEX,
    URL_ORIGIN_REGEX,
)


def get_utc_times(
    data: pd.DataFrame,
    time_col: str = "datetime_utc",
    *,
    allow_missing: bool = False,
) -> pd.Series:
    """Return validated nanosecond UTC timestamps on ``data``'s index."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if time_col not in data.columns:
        raise KeyError(f"required time column {time_col!r} is missing")
    times = data[time_col]
    if not isinstance(times.dtype, pd.DatetimeTZDtype):
        raise TypeError(f"{time_col!r} must contain timezone-aware datetimes")
    if times.isna().any() and not allow_missing:
        raise ValueError(f"{time_col!r} cannot contain missing timestamps")
    return times.dt.tz_convert("UTC").dt.as_unit("ns")


def engineer_title_features(
    data: pd.DataFrame,
    title_col: str = "title",
) -> pd.DataFrame:
    """Create title structure, multi-label topics, and topic argmax features."""
    if title_col not in data:
        raise KeyError(f"required title column {title_col!r} is missing")
    title = data[title_col].fillna("").astype("string").str.strip()

    prefix = np.select(
        [title.str.match(pattern, case=False) for pattern in PREFIX_PATTERNS.values()],
        list(PREFIX_PATTERNS),
        default="Other",
    )

    title_tag = pd.Series("", index=data.index, dtype="object")
    for name, pattern in TAG_PATTERNS.items():
        hit = title.str.contains(pattern, case=False, regex=True)
        title_tag = title_tag.where(~hit, title_tag + "+" + name)
    title_tag = title_tag.str.lstrip("+").replace("", "none")

    body = title.str.replace(TOPIC_STRIP_REGEX, " ", case=False, regex=True)
    scores = pd.DataFrame(
        {
            topic: body.str.count(pattern, flags=re.IGNORECASE)
            for topic, pattern in TOPIC_REGEX.items()
        },
        index=data.index,
    )
    specific = scores.drop(columns=FALLBACK_TOPIC)
    main_topic = np.select(
        [specific.max(axis=1) > 0, scores[FALLBACK_TOPIC] > 0],
        [specific.idxmax(axis=1), FALLBACK_TOPIC],
        default="Other",
    )

    letter_count = title.str.count(r"[A-Za-z]")
    caps_ratio = (
        title.str.count(r"[A-Z]")
        .div(letter_count.where(letter_count.ne(0)))
        .fillna(0.0)
        .round(3)
    )
    features: dict[str, object] = {
        "prefix": prefix,
        "is_hn_who": prefix == "HN Who",
        "title_tag": title_tag,
        "title_len": title.str.len(),
        "title_words": title.str.count(r"\S+"),
        "caps_ratio": caps_ratio,
        "is_question": title.str.endswith("?"),
        "has_number": title.str.contains(r"\d", regex=True),
        "main_topic": main_topic,
    }
    for topic, column_name in TOPIC_COLUMN_NAMES.items():
        features[f"topic_{column_name}"] = scores[topic].gt(0)
    return pd.DataFrame(features, index=data.index)


def engineer_url_features(
    data: pd.DataFrame,
    url_col: str = "url",
) -> pd.DataFrame:
    """Create URL presence, host, origin, path, year and PDF features."""
    if url_col not in data:
        raise KeyError(f"required URL column {url_col!r} is missing")
    url = data[url_col].fillna("").astype("string").str.strip()
    parts = url.str.extract(
        r"^[a-z][a-z0-9+.-]*://(?:[^/?#@]+@)?(?:www\.)?(?P<domain>[^/:?#]+)(?::\d+)?(?P<path>[^?#]*)",
        flags=re.IGNORECASE,
    )
    has_url = parts["domain"].notna()
    domain = parts["domain"].fillna("").str.lower()
    path = parts["path"].fillna("").astype("string")
    stripped_path = path.str.strip("/")
    path_depth = (stripped_path.str.count("/") + 1).where(stripped_path.ne(""), 0)
    is_homepage = has_url & path_depth.eq(0)
    url_year = pd.to_numeric(
        path.str.extract(r"/((?:19|20)\d{2})(?:/|-|_|$)", expand=False),
        errors="coerce",
    ).astype("Int64")

    conditions = [~has_url]
    conditions.extend(
        domain.str.contains(pattern, regex=True)
        for pattern in URL_ORIGIN_REGEX.values()
    )
    conditions.append(is_homepage)
    origins = ["HN Self-Post", *URL_ORIGIN_REGEX, "Homepage"]
    url_tld = domain.str.extract(r"\.([a-z0-9-]+)$", expand=False).fillna("none")
    return pd.DataFrame(
        {
            "has_url": has_url,
            "url_domain": domain.where(has_url, "none"),
            "url_tld": url_tld.where(has_url, "none"),
            "url_origin": np.select(conditions, origins, default="Other Site"),
            "url_path_depth": path_depth.astype(int),
            "url_is_homepage": is_homepage,
            "url_year": url_year,
            "url_is_pdf": path.str.lower().str.endswith(".pdf"),
        },
        index=data.index,
    )


def engineer_time_features(
    data: pd.DataFrame,
    time_col: str = "datetime_utc",
) -> pd.DataFrame:
    """Return integer UTC hour and day-of-week features on the input index."""
    utc_times = get_utc_times(data, time_col)
    return pd.DataFrame(
        {
            "hour": utc_times.dt.hour.astype("int8"),
            "dow": utc_times.dt.dayofweek.astype("int8"),
        },
        index=data.index,
    )
