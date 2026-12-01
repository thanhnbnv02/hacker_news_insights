

import numpy as np
import pandas as pd


def add_author_history_features(
    df: pd.DataFrame,
    p0: float,
    hit_threshold: int = 100,
    settle: str | pd.Timedelta = "3D",
    m: float = 10,
) -> pd.DataFrame:
    """
    Create historical author features for Hacker News posts.

    Activity features use posts with strictly earlier timestamps.
    Outcome-based features use posts settled at least `settle`
    before the current post.

    Returns only feature columns, preserving the original index
    and row order. Rows with missing authors or timestamps receive NaN for all
    features.
    """

    required = {"author", "datetime_utc", "id", "points"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if not np.isfinite(m) or m <= 0:
        raise ValueError("m must be a finite number greater than zero.")

    settle_delta = pd.Timedelta(settle)

    if settle_delta <= pd.Timedelta(0):
        raise ValueError("settle must be greater than zero.")

    if not np.isfinite(p0) or not 0 <= p0 <= 1:
        raise ValueError("p0 must be between 0 and 1.")

   # Keep original row positions and process only rows
    # with valid authors and timestamps

    valid_rows = df["author"].notna() & df["datetime_utc"].notna()

    s = df.loc[valid_rows].copy()
    s["_row"] = np.flatnonzero(valid_rows.to_numpy())

    feature_columns = [
        "author_post_count",
        "author_recency",
        "author_days_active",
        "author_is_new",
        "author_settled_posts",
        "author_hit_rate",
        "author_mean_log_points",
        "author_ever_viral",
    ]

    if s.empty:
        return pd.DataFrame(
            np.nan,
            index=df.index,
            columns=feature_columns,
        )

    s = s.sort_values(
        ["author", "datetime_utc", "id"],
        kind="mergesort",
    )

    out = pd.DataFrame(index=df.index)

    # --------------------------------------------------
    # 1. Activity-based features
    # --------------------------------------------------

    grouped = s.groupby("author", sort=False)

    same_time_count = s.groupby(
        ["author", "datetime_utc"]
    ).cumcount()

    s["author_post_count"] = (
        grouped.cumcount() - same_time_count
    )

    unique_times = (
        s[["author", "datetime_utc"]]
        .drop_duplicates()
        .sort_values(["author", "datetime_utc"])
        .copy()
    )

    unique_times["recency"] = (
        unique_times.groupby("author")["datetime_utc"]
        .diff()
        .dt.total_seconds()
        .div(3600)
    )

    recency_lookup = unique_times.set_index(
        ["author", "datetime_utc"]
    )["recency"]

    row_keys = pd.MultiIndex.from_frame(
        s[["author", "datetime_utc"]]
    )

    s["author_recency"] = recency_lookup.reindex(
        row_keys
    ).to_numpy()

    s["_date"] = s["datetime_utc"].dt.normalize()

    unique_days = (
        s[["author", "_date"]]
        .drop_duplicates()
        .sort_values(["author", "_date"])
        .copy()
    )

    unique_days["days_before"] = (
        unique_days.groupby("author").cumcount()
    )

    days_lookup = unique_days.set_index(
        ["author", "_date"]
    )["days_before"]

    day_keys = pd.MultiIndex.from_frame(
        s[["author", "_date"]]
    )

    s["author_days_active"] = days_lookup.reindex(
        day_keys
    ).to_numpy()

    s["author_is_new"] = (
        s["author_post_count"] == 0
    ).astype(int)

    # --------------------------------------------------
    # 2. Outcome-based features
    # --------------------------------------------------

    # Exclude posts without known scores
    scored = s.loc[s["points"].notna()].copy()

    hist = pd.DataFrame({
        "author": scored["author"].to_numpy(),
        "settled_at": scored["datetime_utc"] + settle_delta,
        "hit": (
            scored["points"].to_numpy() > hit_threshold
        ).astype(int),
        "logp": np.log1p(scored["points"].to_numpy()),
    })

    author_events = (
        hist.groupby(
            ["author", "settled_at"],
            as_index=False,
        )
        .agg(
            n=("hit", "size"),
            hits=("hit", "sum"),
            sum_logp=("logp", "sum"),
        )
        .sort_values(["settled_at", "author"])
    )

    author_events[["n", "hits", "sum_logp"]] = (
        author_events.groupby("author")[
            ["n", "hits", "sum_logp"]
        ].cumsum()
    )

    queries = (
        s[["_row", "author", "datetime_utc"]]
        .rename(columns={"datetime_utc": "t"})
        .sort_values("t")
    )

    author_history = pd.merge_asof(
        queries,
        author_events,
        left_on="t",
        right_on="settled_at",
        by="author",
        direction="backward",
        allow_exact_matches=True,
    )

    # --------------------------------------------------
    # 3. Fixed training-set global prior
    # --------------------------------------------------

    # p0 is calculated from the training set and passed
    # into the function to avoid data leakage.

    author_history = author_history.set_index("_row")

    n = author_history["n"].fillna(0)
    hits = author_history["hits"].fillna(0)
    sum_logp = author_history["sum_logp"]

    author_hit_rate = (
        hits + m * p0
    ) / (n + m)

    author_mean_log_points = (
        sum_logp / n.where(n > 0)
    )

    author_ever_viral = (hits > 0).astype(int)

    # --------------------------------------------------
    # 4. Assemble output in original row order
    # --------------------------------------------------

    activity_columns = [
        "author_post_count",
        "author_recency",
        "author_days_active",
        "author_is_new",
    ]

    outcome_columns = {
        "author_settled_posts": n,
        "author_hit_rate": author_hit_rate,
        "author_mean_log_points": author_mean_log_points,
        "author_ever_viral": author_ever_viral,
    }

    for column in activity_columns:
        values = np.full(len(df), np.nan)
        positions = s["_row"].to_numpy()
        values[positions] = s[column].to_numpy()
        out[column] = values

    for column, series in outcome_columns.items():
        values = np.full(len(df), np.nan)
        values[series.index.to_numpy()] = series.to_numpy()
        out[column] = values

    return out
