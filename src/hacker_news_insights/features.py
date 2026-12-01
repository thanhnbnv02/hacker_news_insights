
import numpy as np
import pandas as pd


def add_author_history_features(
    df,
    hit_threshold=100,
    settle="3D",
    m=10,
):
    """
    Create historical author features for Hacker News posts.

    Activity features use posts with strictly earlier timestamps.
    Outcome-based features use only posts settled at least `settle`
    before the current post.

    Returns only feature columns, preserving the original index
    and row order. Rows with missing authors are excluded.
    """

    required = {"author", "datetime_utc", "id", "points"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if m <= 0:
        raise ValueError("m must be greater than zero.")

    # Keep only rows with a known author for author features
    valid = df["author"].notna()
    s = df.loc[valid].copy()

    if s.empty:
        return pd.DataFrame(index=df.index[valid])

    s["_row"] = np.flatnonzero(valid.to_numpy())

    # Sort chronologically within each author
    s = s.sort_values(
        ["author", "datetime_utc", "id"],
        kind="mergesort",
    )

    out = pd.DataFrame(index=df.index[valid])

    # --------------------------------------------------
    # 1. Activity-based features
    # --------------------------------------------------

    grouped = s.groupby("author", sort=False)

    # Count only posts with strictly earlier timestamps.
    same_time_count = s.groupby(
        ["author", "datetime_utc"]
    ).cumcount()

    s["author_post_count"] = (
        grouped.cumcount() - same_time_count
    )

    # Recency: time since the previous distinct publication timestamp.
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

    # Count distinct active dates strictly before the current date.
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

    hist = pd.DataFrame({
        "author": s["author"].to_numpy(),
        "settled_at": (
            s["datetime_utc"] + pd.Timedelta(settle)
        ).to_numpy(),
        "hit": (
            s["points"].to_numpy() > hit_threshold
        ).astype(int),
        "logp": np.log1p(
            s["points"].to_numpy()
        ),
    })

    # Aggregate posts with identical settlement timestamps.
    # This avoids arbitrary selection when timestamps are tied.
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

    # Cumulative history for each author
    author_events[["n", "hits", "sum_logp"]] = (
        author_events.groupby("author")[
            ["n", "hits", "sum_logp"]
        ].cumsum()
    )

    # Query the settled history available at each post's timestamp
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
    # 3. Time-aware global prior
    # --------------------------------------------------

    # Unlike a fixed training-set base rate, this prior only
    # includes posts whose scores have already settled.
    global_events = (
        hist.groupby("settled_at", as_index=False)
        .agg(
            global_n=("hit", "size"),
            global_hits=("hit", "sum"),
        )
        .sort_values("settled_at")
    )

    global_events[["global_n", "global_hits"]] = (
        global_events[["global_n", "global_hits"]].cumsum()
    )

    global_history = pd.merge_asof(
        queries[["_row", "t"]].sort_values("t"),
        global_events,
        left_on="t",
        right_on="settled_at",
        direction="backward",
        allow_exact_matches=True,
    )

    # Align both history tables by original row position
    author_history = author_history.set_index("_row")
    global_history = global_history.set_index("_row")

    n = author_history["n"].fillna(0)
    hits = author_history["hits"].fillna(0)
    sum_logp = author_history["sum_logp"]

    global_n = global_history["global_n"].fillna(0)
    global_hits = global_history["global_hits"].fillna(0)

    p0 = global_hits.div(global_n.where(global_n > 0))

    # Smoothed author hit rate
    author_hit_rate = (
        hits + m * p0
    ) / (n + m)

    # Historical mean of log-transformed points
    author_mean_log_points = (
        sum_logp / n.where(n > 0)
    )

    # Has this author previously had at least one hit?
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

    # Use positional arrays to preserve row order and index alignment.
    row_positions = s["_row"].to_numpy()
    valid_positions = np.flatnonzero(valid.to_numpy())

    for column in activity_columns:
        values = np.full(len(df), np.nan)
        values[row_positions] = s[column].to_numpy()
        out[column] = values[valid_positions]

    for column, series in outcome_columns.items():
        values = np.full(len(df), np.nan)
        values[series.index.to_numpy()] = series.to_numpy()
        out[column] = values[valid_positions]

    return out
