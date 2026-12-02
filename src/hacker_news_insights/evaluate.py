"""Evaluation metrics for the viral-story classifier."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score


def _daily_groups(frame, day_ids=None):
    if day_ids is not None:
        return np.asarray(day_ids)

    return pd.to_datetime(frame["datetime_utc"], utc=True).dt.date.to_numpy()


def _daily_top_k(frame, scores, k=20, day_ids=None):
    """Calculate expected top-k hits, treating tied scores fairly.

    Ties at the cutoff contribute their expected hit rate. Results are
    independent of the original row order.
    """
    groups = pd.DataFrame({
        "day": _daily_groups(frame, day_ids),
        "y": frame["y"].to_numpy(),
        "score": np.asarray(scores),
    })

    ranked = (
        groups.groupby(["day", "score"])
        .agg(n=("y", "size"), hits=("y", "sum"))
        .reset_index()
        .sort_values(["day", "score"], ascending=[True, False])
    )

    ranked["before"] = ranked.groupby("day")["n"].cumsum() - ranked["n"]
    ranked["taken"] = (
        (k - ranked["before"]).clip(lower=0, upper=ranked["n"])
    )
    ranked["expected_hits"] = (
        ranked["taken"] * ranked["hits"] / ranked["n"]
    )

    daily = ranked.groupby("day").agg(
        hits=("expected_hits", "sum"),
        selected=("taken", "sum"),
    )
    daily["precision"] = daily["hits"] / daily["selected"]

    return daily


def precision_at_k_per_day(frame, scores, k=20, day_ids=None):
    """Pooled precision across all stories selected in each day's top k."""
    daily = _daily_top_k(frame, scores, k, day_ids)
    return float(daily["hits"].sum() / daily["selected"].sum())


def viral_top_k_per_day(frame, scores, k=20, day_ids=None):
    """Mean number of viral stories in each day's top k."""
    daily = _daily_top_k(frame, scores, k, day_ids)
    return float(daily["hits"].mean())


def lift_at_k_per_day(frame, scores, k=20, day_ids=None):
    """Mean daily precision divided by the mean daily viral-story rate."""
    daily = _daily_top_k(frame, scores, k, day_ids)

    base_rates = (
        pd.DataFrame({
            "day": _daily_groups(frame, day_ids),
            "y": frame["y"].to_numpy(),
        })
        .groupby("day")["y"]
        .mean()
    )

    mean_base_rate = base_rates.mean()
    if mean_base_rate == 0:
        return np.nan

    return float(daily["precision"].mean() / mean_base_rate)


def mean_daily_spearman(frame, scores, day_ids=None):
    """Mean daily Spearman correlation between scores and actual points."""
    if "points" not in frame.columns:
        return np.nan

    groups = pd.DataFrame({
        "day": _daily_groups(frame, day_ids),
        "points": frame["points"].to_numpy(),
        "score": np.asarray(scores),
    })

    correlations = []

    for _, day in groups.groupby("day"):
        day = day.dropna(subset=["points", "score"])

        if day["score"].nunique() < 2 or day["points"].nunique() < 2:
            continue

        result = spearmanr(day["score"], day["points"]).statistic

        if np.isfinite(result):
            correlations.append(result)

    return float(np.mean(correlations)) if correlations else np.nan


def evaluate(name, frame, scores, k=20, day_ids=None):
    """Calculate ranking metrics for a set of predictions."""
    scores = np.asarray(scores)
    y = frame["y"].to_numpy()

    single_class = len(np.unique(y)) < 2

    return {
        "model": name,
        f"viral_top_{k}/day": viral_top_k_per_day(
            frame, scores, k, day_ids
        ),
        f"precision@{k}/day": precision_at_k_per_day(
            frame, scores, k, day_ids
        ),
        f"lift@{k}/day": lift_at_k_per_day(
            frame, scores, k, day_ids
        ),
        "daily_spearman": mean_daily_spearman(
            frame, scores, day_ids
        ),
        "pr_auc": (
            float(average_precision_score(y, scores))
            if not single_class else np.nan
        ),
        "roc_auc": (
            float(roc_auc_score(y, scores))
            if not single_class else np.nan
        ),
    }


def bootstrap_evaluate(
    name,
    frame,
    scores,
    n_bootstrap=1000,
    confidence_level=0.95,
    random_state=42,
    k=20,
):
    """Bootstrap complete days, preserving repeated sampled days as separate clusters."""
    rng = np.random.default_rng(random_state)
    scores = np.asarray(scores)
    days = _daily_groups(frame)

    day_positions = {
        day: np.flatnonzero(days == day)
        for day in np.unique(days)
    }
    unique_days = list(day_positions)

    estimates = evaluate(name, frame, scores, k=k)
    samples = {key: [] for key in estimates if key != "model"}

    for _ in range(n_bootstrap):
        sampled_days = rng.choice(
            unique_days, size=len(unique_days), replace=True
        )

        positions = []
        bootstrap_day_ids = []

        for copy_id, day in enumerate(sampled_days):
            day_rows = day_positions[day]
            positions.extend(day_rows)
            bootstrap_day_ids.extend([copy_id] * len(day_rows))

        boot_frame = frame.iloc[positions]
        boot_scores = scores[positions]

        result = evaluate(
            name,
            boot_frame,
            boot_scores,
            k=k,
            day_ids=bootstrap_day_ids,
        )

        for metric in samples:
            samples[metric].append(result[metric])

    alpha = (1 - confidence_level) / 2
    rows = []

    for metric, values in samples.items():
        values = np.asarray(values, dtype=float)
        valid = values[np.isfinite(values)]

        rows.append({
            "model": name,
            "metric": metric,
            "estimate": estimates[metric],
            "ci_low": (
                float(np.quantile(valid, alpha)) if len(valid) else np.nan
            ),
            "ci_high": (
                float(np.quantile(valid, 1 - alpha)) if len(valid) else np.nan
            ),
            "valid_bootstraps": len(valid),
            "total_bootstraps": n_bootstrap,
        })

    return pd.DataFrame(rows)
