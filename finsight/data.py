"""Loading, cleaning, and auditing the BankChurners dataset."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


def load_raw(path: Path | str = C.DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def normalize_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Map categories to model-safe tokens (no '<', '$', '[' ... which XGBoost/LightGBM reject)."""
    out = df.copy()
    if "Income_Category" in out:
        out["Income_Category"] = out["Income_Category"].replace(C.INCOME_MAP)
    return out


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Drop IDs, leakage and redundant columns; encode the target; remove duplicate rows."""
    df = raw.copy()
    drop = [c for c in df.columns
            if c in C.ID_COLS or c in C.REDUNDANT_COLS or c.startswith(C.LEAKAGE_PREFIX)]
    df = df.drop(columns=drop)
    if C.RAW_TARGET in df:
        df[C.TARGET] = (df[C.RAW_TARGET] == "Attrited Customer").astype(int)
        df = df.drop(columns=[C.RAW_TARGET])
    df = normalize_categories(df).drop_duplicates()
    return df.reset_index(drop=True)


def data_quality_report(raw: pd.DataFrame) -> dict:
    """Facts about the raw file that justify every cleaning decision."""
    leak_cols = [c for c in raw.columns if c.startswith(C.LEAKAGE_PREFIX)]
    report = {
        "rows": int(len(raw)),
        "columns": int(raw.shape[1]),
        "duplicate_rows": int(raw.drop(columns=C.ID_COLS, errors="ignore").duplicated().sum()),
        "missing_cells": int(raw.isna().sum().sum()),
        "churn_rate": float((raw[C.RAW_TARGET] == "Attrited Customer").mean()),
        "leakage_columns_removed": leak_cols,
        "unknown_category_share": {
            c: float((raw[c] == "Unknown").mean())
            for c in ["Education_Level", "Marital_Status", "Income_Category"] if c in raw
        },
    }
    if {"Avg_Open_To_Buy", "Credit_Limit", "Total_Revolving_Bal"} <= set(raw.columns):
        report["open_to_buy_is_exact_identity"] = bool(
            np.allclose(raw["Avg_Open_To_Buy"], raw["Credit_Limit"] - raw["Total_Revolving_Bal"], atol=0.01)
        )
    if leak_cols:
        # Quantify the leak: how well would the shipped columns alone "predict" churn?
        from sklearn.metrics import roc_auc_score
        y = (raw[C.RAW_TARGET] == "Attrited Customer").astype(int)
        report["leakage_auc_if_used"] = float(roc_auc_score(y, raw[leak_cols[0]]))
    return report
