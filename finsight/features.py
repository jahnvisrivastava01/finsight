"""Deterministic, row-wise feature engineering (no fitted state → no train/test leakage)."""
from __future__ import annotations

import pandas as pd

AGE_BINS = [0, 34, 44, 54, 64, 120]
AGE_LABELS = ["<35", "35-44", "45-54", "55-64", "65+"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    trans_ct = out["Total_Trans_Ct"].clip(lower=1)
    active_months = (12 - out["Months_Inactive_12_mon"]).clip(lower=1)
    tenure_years = (out["Months_on_book"] / 12).clip(lower=0.25)

    out["Avg_Trans_Amt"] = out["Total_Trans_Amt"] / trans_ct                 # ticket size
    out["Trans_Ct_per_Active_Month"] = out["Total_Trans_Ct"] / active_months  # engagement intensity
    out["Activity_Momentum"] = out["Total_Ct_Chng_Q4_Q1"] * out["Total_Amt_Chng_Q4_Q1"]  # Q4 vs Q1 trend
    out["Service_Friction"] = out["Contacts_Count_12_mon"] + out["Months_Inactive_12_mon"]
    out["Products_per_Year"] = out["Total_Relationship_Count"] / tenure_years  # cross-sell depth
    out["Spend_to_Limit"] = out["Total_Trans_Amt"] / out["Credit_Limit"].clip(lower=1)
    out["Age_Band"] = pd.cut(out["Customer_Age"], AGE_BINS, labels=AGE_LABELS).astype(str)
    return out
