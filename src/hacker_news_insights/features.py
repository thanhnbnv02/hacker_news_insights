
import pandas as pd


def add_author_history_features(df, hit_threshold=100):
    """
    Add historical author-performance features to Hacker News posts.

    Features are calculated using previous posts only to prevent data leakage.
    """

    # Work on a copy
    df = df.copy()

    # Sort by author and publication time
    df = df.sort_values(
        ["author", "datetime_utc", "id"]
    ).reset_index(drop=True)

    # Define whether each post was a hit
    df["is_hit"] = (df["points"] > hit_threshold).astype(int)

    # Group posts by author
    grouped = df.groupby("author", sort=False)

    # 1. Historical hit rate (previous posts only)
    df["author_hit_rate"] = grouped["is_hit"].transform(
        lambda s: s.shift(1).expanding().mean()
    )

    # 2. Historical median points
    df["author_median_points"] = grouped["points"].transform(
        lambda s: s.shift(1).expanding().median()
    )

    # 3. Number of previous posts
    df["author_post_count"] = grouped.cumcount()

    # 4. Number of distinct days previously active
    dates = df["datetime_utc"].dt.date

    df["author_days_active"] = (
        dates.groupby(df["author"])
        .transform(lambda s: (~s.duplicated()).cumsum().shift(1))
        .fillna(0)
        .astype(int)
    )

    # 5. Hours since the author's previous post
    df["author_recency"] = (
        grouped["datetime_utc"]
        .diff()
        .dt.total_seconds()
        .div(3600)
    )

    # 6. Whether this is the author's first observed post
    df["author_is_new"] = (
        df["author_post_count"] == 0
    ).astype(int)

    # Replace missing historical statistics for first-time authors
    df[["author_hit_rate", "author_median_points"]] = (
        df[["author_hit_rate", "author_median_points"]].fillna(0)
    )

    return df
