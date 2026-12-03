"""Per-story SHAP for the saved LightGBM extended-features pipeline, in log-odds."""

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from .modeling import MODEL_FEATURE_COLUMNS, TEXT_FEATURE

# Longest first, so "title_tag_none" maps to title_tag and "title_len" is not taken for title.
_SOURCE_COLUMNS = sorted(MODEL_FEATURE_COLUMNS, key=len, reverse=True)


def source_column(feature_name: str) -> str:
    """Return the model_frame column a transformed feature came from.

    For example ``categorical__url_tld_org`` -> ``url_tld``, ``title_tfidf__open`` -> ``title``.
    """
    block, _, name = feature_name.partition("__")
    if block == "title_tfidf":
        return TEXT_FEATURE
    for column in _SOURCE_COLUMNS:
        if name == column or name.startswith(f"{column}_"):
            return column
    raise ValueError(
        f"cannot map transformed feature {feature_name!r} to a model_frame column"
    )


def group_by_source(feature_shap: pd.DataFrame) -> pd.DataFrame:
    """Sum transformed-feature SHAP into one column per model_frame input.

    SHAP values add up, so a column's SHAP is the sum over its one-hot
    categories or TF-IDF words.
    """
    return feature_shap.T.groupby(source_column).sum().T


class StoryExplainer:
    """Explain the saved LightGBM pipeline's predictions: build once, then call per batch of stories.

    Uses interventional TreeSHAP against background rows. The default path-dependent
    algorithm overflows on this model's 50-150-level-deep trees (values around 1e18).
    For every story, ``base_value`` plus the row sum equals the model's raw log-odds.
    """

    def __init__(self, model: Pipeline, background: pd.DataFrame) -> None:
        if background.empty:
            raise ValueError("background needs at least one model_frame row")
        self._prep = model.named_steps["prep"]
        self._feature_names = self._prep.get_feature_names_out()
        self._explainer = shap.TreeExplainer(
            model.named_steps["clf"],
            data=self._prep.transform(background).toarray(),
            feature_perturbation="interventional",
            model_output="raw",
        )
        self.base_value = float(
            np.asarray(self._explainer.expected_value, dtype=float).ravel()[-1]
        )

    def explain_features(self, features: pd.DataFrame) -> pd.DataFrame:
        """Return SHAP per story (on ``features``' index) and transformed feature."""
        # sklearn's transform rejects 0 rows, but an empty batch is normal for the API.
        if features.empty:
            return pd.DataFrame(
                index=features.index, columns=self._feature_names, dtype=float
            )
        values = self._explainer.shap_values(self._prep.transform(features).toarray())
        return pd.DataFrame(values, index=features.index, columns=self._feature_names)

    def explain(self, features: pd.DataFrame) -> pd.DataFrame:
        """Return SHAP per story (on ``features``' index) and model_frame column."""
        return group_by_source(self.explain_features(features))
