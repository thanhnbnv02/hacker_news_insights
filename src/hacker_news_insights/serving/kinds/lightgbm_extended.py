"""LightGBM on the extended features, explained with interventional TreeSHAP."""

from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from hacker_news_insights.extended_features.explain import StoryExplainer
from hacker_news_insights.extended_features.modeling import make_preprocessor

MODEL_FILE = "model.joblib"
BACKGROUND_FILE = "background.joblib"
BACKGROUND_ROWS = 100
MAX_TREES = 3000
EARLY_STOPPING_ROUNDS = 100


class LightGBMExtended:
    """A fitted ``Pipeline([("prep", ...), ("clf", LGBMClassifier)])`` and its SHAP background rows."""

    # Optuna trial 64 of 80 in data_playground.ipynb (val PR-AUC 0.159).
    DEFAULT_PARAMS: dict[str, Any] = {
        "learning_rate": 0.017572417781719064,
        "num_leaves": 167,
        "min_child_samples": 110,
        "colsample_bytree": 0.6959799108896545,
        "subsample": 0.836813146949328,
        "reg_lambda": 0.10148351321788658,
        "reg_alpha": 0.002760843642814563,
        "scale_pos_weight": "sqrt",
    }

    def __init__(self, pipeline: Pipeline, background: pd.DataFrame) -> None:
        self.pipeline = pipeline
        self.background = background
        self._explainer = StoryExplainer(pipeline, background)
        self.base_value = self._explainer.base_value

    @classmethod
    def fit(
        cls,
        train: pd.DataFrame,
        y_train: pd.Series,
        val: pd.DataFrame,
        y_val: pd.Series,
        params: dict[str, Any],
    ) -> "LightGBMExtended":
        """Fit preprocessing on ``train`` and LightGBM early-stopped on ``val`` PR-AUC.

        ``params["scale_pos_weight"]`` is ``"1"``, ``"sqrt"`` or ``"full"``: no
        reweighting, ``sqrt(neg/pos)`` or ``neg/pos`` of the training labels.
        """
        n_pos = int(y_train.sum())
        if n_pos in (0, len(y_train)):
            raise ValueError("y_train needs both viral and non-viral stories")
        imbalance = (len(y_train) - n_pos) / n_pos
        scale_pos_weight = {
            "1": 1.0,
            "sqrt": float(np.sqrt(imbalance)),
            "full": imbalance,
        }
        if params["scale_pos_weight"] not in scale_pos_weight:
            raise ValueError(
                f"scale_pos_weight must be one of {sorted(scale_pos_weight)}, "
                f"got {params['scale_pos_weight']!r}"
            )
        prep = make_preprocessor("lightgbm")
        x_train = prep.fit_transform(train)
        clf = lgb.LGBMClassifier(
            objective="binary",
            metric="average_precision",
            n_estimators=MAX_TREES,
            subsample_freq=1,
            random_state=42,
            verbose=-1,
            **{
                **params,
                "scale_pos_weight": scale_pos_weight[params["scale_pos_weight"]],
            },
        )
        clf.fit(
            x_train,
            y_train,
            eval_X=prep.transform(val),
            eval_y=y_val,
            callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
        )
        background = train.sample(BACKGROUND_ROWS, random_state=42)
        return cls(Pipeline([("prep", prep), ("clf", clf)]), background)

    @classmethod
    def load(cls, model_dir: Path) -> "LightGBMExtended":
        """Load the pipeline and background rows written by :meth:`save`."""
        return cls(
            joblib.load(model_dir / MODEL_FILE),
            joblib.load(model_dir / BACKGROUND_FILE),
        )

    def save(self, model_dir: Path) -> None:
        """Write ``model.joblib`` and ``background.joblib`` into ``model_dir``."""
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, model_dir / MODEL_FILE)
        joblib.dump(self.background, model_dir / BACKGROUND_FILE)

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        """Return P(viral) for each ``model_frame`` row."""
        if features.empty:
            return np.empty(0)
        return self.pipeline.predict_proba(features)[:, 1]

    def explain(self, features: pd.DataFrame) -> pd.DataFrame:
        """Return SHAP log-odds per row and ``model_frame`` column."""
        return self._explainer.explain(features)
