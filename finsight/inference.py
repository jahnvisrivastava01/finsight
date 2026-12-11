"""Loading the trained bundle and scoring new customers."""
from __future__ import annotations

import json

import joblib
import pandas as pd
import sklearn

from . import config as C
from .data import normalize_categories
from .features import add_features

REQUIRED_RAW = C.NUMERIC_RAW + C.CATEGORICAL_FEATURES


def artifacts_ready() -> bool:
    return (C.ARTIFACTS / "bundle.joblib").exists() and (C.ARTIFACTS / "metrics.json").exists()


def artifacts_compatible() -> bool:
    """Pickled sklearn objects are only safe to load under the version that wrote them."""
    if not artifacts_ready():
        return False
    try:
        trained = json.loads((C.ARTIFACTS / "metrics.json").read_text())["versions"]["sklearn"]
    except Exception:
        return False
    return trained.split(".")[:2] == sklearn.__version__.split(".")[:2]


def load_bundle() -> dict:
    return joblib.load(C.ARTIFACTS / "bundle.joblib")


def load_metrics() -> dict:
    return json.loads((C.ARTIFACTS / "metrics.json").read_text())


def prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Raw customer rows (Kaggle schema or the app's form) → model-ready frame."""
    missing = [c for c in REQUIRED_RAW if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    return add_features(normalize_categories(df))


def score(bundle: dict, frame: pd.DataFrame):
    return bundle["model"].predict_proba(frame[bundle["features"]])[:, 1]


def risk_tier(p: float, thresholds: dict) -> str:
    if p >= max(thresholds["net_value"], thresholds["f2"], 0.5):
        return "High"
    if p >= min(thresholds["net_value"], thresholds["f2"]):
        return "Medium"
    return "Low"
