"""The viral rule, shared by the API and the daily job."""

import pandas as pd

from hacker_news_insights.extended_features.history import HIT_THRESHOLD, SETTLE_LAG


def label_viral(stories: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Add ``viral`` and ``viral_source`` using the viral rule.

    A story is settled when its stored points were fetched at least
    ``SETTLE_LAG`` after posting: it is then viral if ``points > HIT_THRESHOLD``.
    Otherwise it is fresh, and viral if ``probability >= threshold``. Settledness
    comes from the stored data, not the clock, so a late job run never judges a
    story on points that were still climbing.
    """
    created = pd.to_datetime(stories["created_at_i"], unit="s", utc=True)
    is_settled = stories["fetched_at"] - created >= SETTLE_LAG
    return stories.assign(
        viral=(is_settled & (stories["points"] > HIT_THRESHOLD))
        | (~is_settled & (stories["probability"] >= threshold)),
        viral_source=is_settled.map({True: "points", False: "model"}),
    )
