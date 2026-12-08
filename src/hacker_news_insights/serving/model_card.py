"""Write ``card.json``: the facts about a trained model that serving needs.

Run ``python -m hacker_news_insights.serving.model_card <kind>`` to card the
model already saved in ``models/<kind>/``. ``train.py`` cards new models itself.
"""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from hacker_news_insights.base_features.base_features_pipeline import time_split
from hacker_news_insights.evaluate import evaluate
from hacker_news_insights.extended_features.history import SETTLE_LAG

from .kinds import KINDS, ViralModel
from .training_data import TEST_START, VAL_START, TrainingData, load_training_data

MODELS_DIR = Path("models")
CARD_FILE = "card.json"
# The served operating point, chosen in threshold_experiment.ipynb (see its summary).
# Models are still compared at evaluate's default of 20 a day.
FLAGGED_PER_DAY = 80


def model_version(kind: str, model_dir: Path) -> str:
    """Return ``<kind>@<hash>``, where the hash covers every file except the card."""
    digest = hashlib.md5()
    for path in sorted(model_dir.iterdir()):
        if path.is_file() and path.name != CARD_FILE:
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return f"{kind}@{digest.hexdigest()[:8]}"


def pick_threshold(
    probabilities: np.ndarray, n_days: int, flagged_per_day: float
) -> float:
    """Return the probability at or above which ``flagged_per_day`` stories a day are flagged.

    It is the k-th highest probability, with ``k = flagged_per_day * n_days``.
    If the k-th value is tied, every tied story is flagged, so slightly more
    than k can be.
    """
    if not np.isfinite(probabilities).all():
        raise ValueError("probabilities must be finite")
    k = round(flagged_per_day * n_days)
    if not 1 <= k <= len(probabilities):
        raise ValueError(
            f"need 1 <= flagged_per_day * n_days <= {len(probabilities)} stories, got {k}"
        )
    return float(np.sort(probabilities)[::-1][k - 1])


def write_model_card(
    model: ViralModel,
    kind: str,
    model_dir: Path,
    data: TrainingData,
    *,
    val_start: str = VAL_START,
    test_start: str = TEST_START,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pick the threshold on validation, check it once on test, and write ``card.json``.

    The test split leaves out its last 3 days, whose points were still moving
    when the snapshot was taken.
    """
    _, val, test = time_split(data.outcomes, val_start, test_start)
    test = test[test["datetime_utc"] < test["datetime_utc"].max() - SETTLE_LAG]
    val_proba = model.predict_proba(data.features.loc[val.index])
    threshold = pick_threshold(
        val_proba, val["datetime_utc"].dt.date.nunique(), FLAGGED_PER_DAY
    )
    test_flagged = model.predict_proba(data.features.loc[test.index]) >= threshold
    card = {
        "kind": kind,
        "model_version": model_version(kind, model_dir),
        "p0": data.p0,
        "threshold": threshold,
        "base_value": model.base_value,
        "flagged_per_day_target": FLAGGED_PER_DAY,
        "splits": {"val_start": val_start, "test_start": test_start},
        "val": {
            key: value
            for key, value in evaluate(kind, val, val_proba, k=FLAGGED_PER_DAY).items()
            if key != "model"
        },
        "test_at_threshold": {
            "flagged_per_day": float(
                test_flagged.sum() / test["datetime_utc"].dt.date.nunique()
            ),
            "precision": float(test.loc[test_flagged, "y"].mean()),
        },
        "params": params,
    }
    (model_dir / CARD_FILE).write_text(json.dumps(card, indent=2))
    return card


def read_card(model_dir: Path) -> dict[str, Any]:
    """Return the card written by :func:`write_model_card`."""
    return json.loads((model_dir / CARD_FILE).read_text())


def read_served_card(model_dir: Path) -> dict[str, Any]:
    """Return the card, refusing one picked for another ``FLAGGED_PER_DAY``.

    The card is gitignored and copied into the image at build time, so an image
    built with a stale card would otherwise serve its old threshold silently.
    """
    card = read_card(model_dir)
    if card["flagged_per_day_target"] != FLAGGED_PER_DAY:
        raise ValueError(
            f"{model_dir}: carded for {card['flagged_per_day_target']} flags a day, but the "
            f"code expects {FLAGGED_PER_DAY}; run `make card` and rebuild the image"
        )
    return card


def main() -> None:
    """Card the model saved in ``models/<kind>/``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=sorted(KINDS))
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    args = parser.parse_args()
    model_dir = args.models_dir / args.kind
    model = KINDS[args.kind].load(model_dir)
    card = write_model_card(model, args.kind, model_dir, load_training_data())
    print(json.dumps(card, indent=2))


if __name__ == "__main__":
    main()
