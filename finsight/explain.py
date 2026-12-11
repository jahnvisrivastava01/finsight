"""SHAP-based global and local explanations for the tree model."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from . import config as C


def _positive_class(sv):
    if isinstance(sv, list):
        sv = sv[-1]
    sv = np.asarray(sv)
    return sv[:, :, -1] if sv.ndim == 3 else sv


def _expected(explainer) -> float:
    ev = np.atleast_1d(explainer.expected_value)
    return float(ev[-1])


def shap_matrix(pipe: Pipeline, X: pd.DataFrame):
    """Returns (shap_values [n, encoded_features], encoded feature names, base value, encoded matrix)."""
    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    Xt = prep.transform(X)
    explainer = shap.TreeExplainer(clf)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        sv = _positive_class(explainer.shap_values(Xt))
    return sv, list(prep.get_feature_names_out()), _expected(explainer), Xt


def to_original_feature(encoded_name: str) -> str:
    for cat in C.CATEGORICAL_FEATURES:
        if encoded_name.startswith(cat + "_"):
            return cat
    return encoded_name


def collapse_to_original(sv: np.ndarray, names: list[str]) -> pd.DataFrame:
    """Sum signed SHAP over one-hot levels so each ORIGINAL feature has one contribution per row."""
    orig = np.array([to_original_feature(n) for n in names])
    cols = {f: sv[:, orig == f].sum(axis=1) for f in dict.fromkeys(orig)}
    return pd.DataFrame(cols)


def global_importance(sv: np.ndarray, names: list[str]) -> pd.DataFrame:
    """Mean |SHAP| per original feature (one-hot levels collapsed first, then absolute value)."""
    collapsed = collapse_to_original(sv, names)
    return (collapsed.abs().mean().rename("mean_abs_shap").rename_axis("Feature").reset_index()
            .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))


def local_explanation(pipe: Pipeline, row: pd.DataFrame, top_k: int = 10) -> tuple[pd.DataFrame, float]:
    """Per-feature SHAP contributions (log-odds) for a single customer, one-hot levels merged."""
    sv, names, base, Xt = shap_matrix(pipe, row)
    contrib = pd.DataFrame({"Feature": [to_original_feature(n) for n in names], "shap": sv[0]})
    contrib = contrib.groupby("Feature", as_index=False)["shap"].sum()
    contrib["abs"] = contrib["shap"].abs()
    contrib = contrib.sort_values("abs", ascending=False).head(top_k).drop(columns="abs")
    contrib["Value"] = [row.iloc[0][f] for f in contrib["Feature"]]
    return contrib.reset_index(drop=True), base
