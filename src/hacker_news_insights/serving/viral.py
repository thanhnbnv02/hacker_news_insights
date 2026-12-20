"""The viral rule, shared by the API and the daily job."""

import pandas as pd

from hacker_news_insights.extended_features.history import HIT_THRESHOLD, SETTLE_LAG

LIST_WINDOW = pd.Timedelta(hours=24)
"""How far before the newest scored story ``/stories`` goes back."""


def label_viral(stories: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Add ``viral`` and ``viral_source`` using the viral rule.

    A story with more than ``HIT_THRESHOLD`` points is viral by its points,
    whatever its age: points only grow, so it stays a hit. A story at or under
    ``HIT_THRESHOLD`` is judged by its points too once settled (its stored
    points were fetched at least ``SETTLE_LAG`` after posting), so it is not
    viral. Otherwise it is fresh and still climbing, and the model decides:
    viral if ``probability >= threshold``. Settledness comes from the stored
    data, not the clock, so a late job run never judges a story on points that
    were still climbing.
    """
    created = pd.to_datetime(stories["created_at_i"], unit="s", utc=True)
    is_over = stories["points"] > HIT_THRESHOLD
    by_points = is_over | (stories["fetched_at"] - created >= SETTLE_LAG)
    return stories.assign(
        viral=is_over | (~by_points & (stories["probability"] >= threshold)),
        viral_source=by_points.map({True: "points", False: "model"}),
    )
