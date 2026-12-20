"""Cut the job's files down to the small sample in ``sample_data/serving/`` that the repo ships.

Run ``python -m hacker_news_insights.serving.snapshot``. The API gives the same
answers from the sample as from the full files: it keeps the stories
``/stories`` lists and those ``/ask`` can search.
"""

import argparse
from pathlib import Path

import pandas as pd

from hacker_news_insights.extended_features.history import HIT_THRESHOLD

from .embeddings import ASK_WINDOW, EMBED_MODEL, EMBEDDINGS_FILE
from .model_card import MODELS_DIR, read_served_card
from .score_new import PREDICTIONS_FILE, STORIES_FILE
from .scoring import CURRENT_MODEL
from .viral import LIST_WINDOW

FULL_DIR = Path("raw_data/serving_cloud")
SAMPLE_DIR = Path("sample_data/serving")


def select_snapshot(
    stories: pd.DataFrame,
    predictions: pd.DataFrame,
    embeddings: pd.DataFrame,
    model_version: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return the stories, predictions and embeddings the API needs, without authors.

    Both windows end at the newest scored story and leave out their oldest
    edge, as in ``api/fast.py``. Raises if a kept prediction was not made by
    ``model_version``, because the API labels stories with that model's threshold.
    """
    scored = stories[stories["id"].isin(predictions["id"])]
    if scored.empty:
        raise ValueError("no scored stories to take a snapshot of")
    age_seconds = scored["created_at_i"].max() - scored["created_at_i"]
    is_listed = age_seconds < LIST_WINDOW.total_seconds()
    is_searchable = (age_seconds < ASK_WINDOW.total_seconds()) & (
        scored["points"] > HIT_THRESHOLD
    )
    kept = scored[is_listed | is_searchable].drop(columns="author")
    kept_predictions = predictions[predictions["id"].isin(kept["id"])]
    other_versions = set(kept_predictions["model_version"]) - {model_version}
    if other_versions:
        raise ValueError(
            f"predictions come from {sorted(other_versions)}, but the card is for {model_version}"
        )
    kept_embeddings = embeddings[
        embeddings["id"].isin(kept["id"]) & (embeddings["embed_model"] == EMBED_MODEL)
    ]
    return kept, kept_predictions, kept_embeddings


def main() -> None:
    """Write the sample files and print their row counts and sizes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=FULL_DIR,
        help="folder with the job's full parquet files (default: %(default)s)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=SAMPLE_DIR,
        help="folder to write the sample to (default: %(default)s)",
    )
    args = parser.parse_args()
    names = [STORIES_FILE, PREDICTIONS_FILE, EMBEDDINGS_FILE]
    full = [pd.read_parquet(args.source / name) for name in names]
    card = read_served_card(MODELS_DIR / CURRENT_MODEL)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, frame in zip(names, select_snapshot(*full, card["model_version"])):
        path = args.out / name
        frame.to_parquet(path, index=False, compression="zstd")
        print(f"{path}: {len(frame):,} rows, {path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
