"""Model zoo, honest cross-validated benchmarking, tuning, calibration, bootstrap CIs."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, make_scorer, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from . import config as C

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=C.RANDOM_STATE)


def make_preprocessor(scale: bool, num=C.NUMERIC_FEATURES, cat=C.CATEGORICAL_FEATURES) -> ColumnTransformer:
    return ColumnTransformer(
        [("num", StandardScaler() if scale else "passthrough", list(num)),
         ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(cat))],
        verbose_feature_names_out=False,
    )


def model_zoo(pos_weight: float) -> dict[str, Pipeline]:
    rs = C.RANDOM_STATE
    return {
        "Baseline (prior)": Pipeline([("prep", make_preprocessor(False)), ("clf", DummyClassifier(strategy="prior"))]),
        "Logistic Regression": Pipeline([
            ("prep", make_preprocessor(True)),
            ("clf", LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0))]),
        "Random Forest": Pipeline([
            ("prep", make_preprocessor(False)),
            ("clf", RandomForestClassifier(n_estimators=400, min_samples_leaf=2, class_weight="balanced_subsample",
                                           n_jobs=-1, random_state=rs))]),
        "XGBoost": Pipeline([
            ("prep", make_preprocessor(False)),
            ("clf", XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.8,
                                  colsample_bytree=0.8, scale_pos_weight=pos_weight, eval_metric="logloss",
                                  n_jobs=-1, random_state=rs, verbosity=0))]),
        "LightGBM": Pipeline([
            ("prep", make_preprocessor(False)),
            ("clf", LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8,
                                   subsample_freq=1, colsample_bytree=0.8, class_weight="balanced",
                                   n_jobs=-1, random_state=rs, verbose=-1))]),
    }


SCORING = {
    "roc_auc": "roc_auc", "pr_auc": "average_precision",
    "recall": make_scorer(recall_score, zero_division=0),
    "precision": make_scorer(precision_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
}


def cross_validate_zoo(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """5-fold stratified CV on the TRAIN split only → mean ± std per metric."""
    pos_weight = float((y == 0).sum() / (y == 1).sum())
    rows = []
    for name, pipe in model_zoo(pos_weight).items():
        cv = cross_validate(pipe, X, y, cv=CV, scoring=SCORING, n_jobs=1)
        row = {"Model": name}
        for m in SCORING:
            row[f"{m}_mean"] = cv[f"test_{m}"].mean()
            row[f"{m}_std"] = cv[f"test_{m}"].std()
        rows.append(row)
    return pd.DataFrame(rows).sort_values("pr_auc_mean", ascending=False).reset_index(drop=True)


SEARCH_SPACES = {
    "LightGBM": {
        "clf__n_estimators": randint(200, 700), "clf__learning_rate": loguniform(0.01, 0.15),
        "clf__num_leaves": randint(8, 64), "clf__min_child_samples": randint(10, 60),
        "clf__subsample": uniform(0.6, 0.4), "clf__colsample_bytree": uniform(0.5, 0.5),
        "clf__reg_lambda": loguniform(1e-2, 20),
    },
    "XGBoost": {
        "clf__n_estimators": randint(200, 700), "clf__learning_rate": loguniform(0.01, 0.15),
        "clf__max_depth": randint(2, 7), "clf__min_child_weight": randint(1, 10),
        "clf__subsample": uniform(0.6, 0.4), "clf__colsample_bytree": uniform(0.5, 0.5),
        "clf__reg_lambda": loguniform(1e-2, 20),
    },
}


def tune(name: str, pipe: Pipeline, X: pd.DataFrame, y: pd.Series, n_iter: int = 25) -> RandomizedSearchCV:
    """Randomised search optimising PR-AUC (the right metric for a 16% minority class)."""
    search = RandomizedSearchCV(
        pipe, SEARCH_SPACES[name], n_iter=n_iter, cv=StratifiedKFold(4, shuffle=True, random_state=C.RANDOM_STATE),
        scoring="average_precision", n_jobs=1, random_state=C.RANDOM_STATE, refit=True,
    )
    return search.fit(X, y)


def calibrated(pipe: Pipeline) -> CalibratedClassifierCV:
    return CalibratedClassifierCV(clone(pipe), method="isotonic", cv=3)


def expected_calibration_error(y_true, proba, bins: int = 10) -> float:
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(proba, edges) - 1, 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y_true[m].mean() - proba[m].mean())
    return float(ece)


def bootstrap_ci(y_true, proba, metric, n: int = 1000, seed: int = C.RANDOM_STATE) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y_true), len(y_true))
        if y_true[i].min() == y_true[i].max():
            continue
        vals.append(metric(y_true[i], proba[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def evaluate(y_true, proba) -> dict:
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "brier": float(brier_score_loss(y_true, proba)),
        "ece": expected_calibration_error(y_true, proba),
    }
