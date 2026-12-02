"""Ranking metrics for the viral-story classifier."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def precision_at_k_per_day(
    frame: pd.DataFrame, scores: np.ndarray, k: int = 20
) -> float:
    """Expected share of viral stories among each UTC day's ``k`` top-scored stories.

    Stories with equal scores are ranked in random order, so a tie at the cutoff
    contributes its average hit rate. The result does not depend on row order,
    and a constant score (e.g. ``DummyClassifier``) gives the random-pick rate.
    ``frame`` needs ``datetime_utc`` and the label ``y``.
    """
    groups = (
        pd.DataFrame(
            {
                "date": frame["datetime_utc"].dt.date.values,
                "y": frame["y"].values,
                "s": scores,
            }
        )
        .groupby(["date", "s"])
        .agg(n=("y", "size"), hits=("y", "sum"))
        .reset_index()
        .sort_values(["date", "s"], ascending=[True, False])
    )
    ranked_before = groups.groupby("date")["n"].cumsum() - groups["n"]
    taken = (k - ranked_before).clip(lower=0, upper=groups["n"])
    return float((taken * groups["hits"] / groups["n"]).sum() / taken.sum())


def evaluate(
    name: str, frame: pd.DataFrame, scores: np.ndarray
) -> dict[str, str | float]:
    """Return PR-AUC, ROC-AUC and precision@20/day of ``scores`` on ``frame``."""
    return {
        "model": name,
        "pr_auc": float(average_precision_score(frame["y"], scores)),
        "roc_auc": float(roc_auc_score(frame["y"], scores)),
        "precision_at_k/day": precision_at_k_per_day(frame, scores),
    }
