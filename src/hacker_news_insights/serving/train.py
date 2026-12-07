"""Train a model kind from code and card it: ``python -m hacker_news_insights.serving.train <kind>``.

Uses the kind's ``DEFAULT_PARAMS``; hyperparameter tuning still happens in the
notebook. To retrain on more data, point ``training_data.RAW_PATH`` at a newer
snapshot and move ``VAL_START`` / ``TEST_START`` forward.
"""

import argparse
import json
from pathlib import Path
from typing import Any

from hacker_news_insights.base_features.base_features_pipeline import time_split

from .kinds import KINDS
from .model_card import MODELS_DIR, write_model_card
from .training_data import TEST_START, VAL_START, TrainingData, load_training_data


def train(
    kind: str,
    data: TrainingData,
    models_dir: Path = MODELS_DIR,
    *,
    val_start: str = VAL_START,
    test_start: str = TEST_START,
) -> dict[str, Any]:
    """Fit ``kind`` on the train split, save it to ``models_dir/<kind>/`` and return its card."""
    train_set, val, _ = time_split(data.outcomes, val_start, test_start)
    params = KINDS[kind].DEFAULT_PARAMS
    model = KINDS[kind].fit(
        data.features.loc[train_set.index],
        train_set["y"],
        data.features.loc[val.index],
        val["y"],
        params,
    )
    model_dir = models_dir / kind
    model.save(model_dir)
    return write_model_card(
        model,
        kind,
        model_dir,
        data,
        val_start=val_start,
        test_start=test_start,
        params=params,
    )


def main() -> None:
    """Train, save and card one kind."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=sorted(KINDS))
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    args = parser.parse_args()
    print(json.dumps(train(args.kind, load_training_data(), args.models_dir), indent=2))


if __name__ == "__main__":
    main()
