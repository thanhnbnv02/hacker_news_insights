"""Ranking metrics for the viral-story classifier."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def precision_at_k_per_day(
    frame: pd.DataFrame, scores: np.ndarray, k: int = 20
) -> float:
    """Share of viral stories among each UTC day's ``k`` highest-scored stories.

    ``frame`` needs ``datetime_utc`` and the label ``y``.
    """
    tmp = pd.DataFrame(
        {
            "date": frame["datetime_utc"].dt.date.values,
            "y": frame["y"].values,
            "s": scores,
        }
    )
    top = tmp.sort_values("s", ascending=False).groupby("date").head(k)
    return float(top["y"].mean())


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
