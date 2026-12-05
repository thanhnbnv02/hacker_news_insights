"""The model contract: what any viral-story model must provide to be served.

The daily job, the API and the front-end only use the ``ViralModel`` interface
below, never a specific library. That is what makes models swappable.

A model **kind** is one module in this package, for example
``lightgbm_extended.py``. It provides a class with:

- ``fit(train, y_train, val, y_val, params)``: train on ``model_frame`` rows and
  return a ``ViralModel``. ``val`` is there for early stopping or tuning.
- ``load(model_dir)``: return the ``ViralModel`` saved in ``model_dir``.
- ``DEFAULT_PARAMS``: the hyperparameters ``train.py`` uses.

Register the class in ``KINDS`` under the kind's name.

A trained model lives in its own folder, ``models/<name>/``:

- the kind's own files, written by ``save`` (LightGBM: ``model.joblib`` and
  ``background.joblib``)
- ``card.json``, written by ``model_card.write_model_card``: ``kind``,
  ``model_version`` (a hash of the files above), ``p0``, ``threshold``,
  ``base_value``, validation metrics and params

``scoring.CURRENT_MODEL`` names the folder that is served.

To swap in a new model (for example DistilBERT + LightGBM):

1. Add ``kinds/<new_kind>.py`` with a class that implements the contract, and
   register it in ``KINDS``. Its ``explain`` may use any SHAP method, as long as
   ``base_value + sum(shap)`` equals the model's raw log-odds.
2. Run the contract tests (``tests/test_kinds.py`` covers every kind in ``KINDS``).
3. ``python -m hacker_news_insights.serving.train <new_kind>`` writes
   ``models/<new_kind>/`` and its card.
4. Set ``scoring.CURRENT_MODEL = "<new_kind>"``.
5. Run the daily job. ``model_version`` changed, so it re-scores the last 14 days.
6. Restart (or redeploy) the API so it reads the new card.
"""

from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from .lightgbm_extended import LightGBMExtended


class ViralModel(Protocol):
    """A trained model that scores and explains ``model_frame`` rows."""

    base_value: float
    """Log-odds every explanation starts from: the model's average raw score."""

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        """Return P(viral) for each row of ``features``."""

    def explain(self, features: pd.DataFrame) -> pd.DataFrame:
        """Return SHAP log-odds per row (``features``' index) and ``MODEL_FEATURE_COLUMNS`` column.

        For every row, ``base_value`` plus the row sum equals the model's raw log-odds.
        """

    def save(self, model_dir: Path) -> None:
        """Write the model's own files into ``model_dir``."""


KINDS = {"lightgbm_extended": LightGBMExtended}
