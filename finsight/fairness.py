"""Group-level performance audit at the operating threshold."""
from __future__ import annotations

import numpy as np
import pandas as pd


def audit(df: pd.DataFrame, group_col: str, y_col: str, proba_col: str, threshold: float) -> pd.DataFrame:
    rows = []
    for g, d in df.groupby(group_col):
        y, flag = d[y_col].to_numpy(), (d[proba_col].to_numpy() >= threshold)
        tp = int((flag & (y == 1)).sum())
        fp = int((flag & (y == 0)).sum())
        rows.append({
            "Group": g, "n": len(d), "Actual churn rate": y.mean(), "Flagged rate": flag.mean(),
            "Recall (TPR)": tp / max((y == 1).sum(), 1), "Precision": tp / max(flag.sum(), 1),
            "False-positive rate": fp / max((y == 0).sum(), 1),
        })
    out = pd.DataFrame(rows)
    out.insert(0, "Attribute", group_col)
    return out


def disparity_summary(tbl: pd.DataFrame, min_n: int = 50) -> dict:
    """Max gap between groups for demographic parity / equal opportunity.
    Groups with fewer than `min_n` customers are excluded: their rates are too noisy to interpret."""
    small = tbl[tbl["n"] < min_n]["Group"].astype(str).tolist()
    tbl = tbl[tbl["n"] >= min_n]
    return {
        "attribute": tbl["Attribute"].iloc[0],
        "groups_excluded_small_n": small,
        "flagged_rate_gap": float(tbl["Flagged rate"].max() - tbl["Flagged rate"].min()),
        "recall_gap": float(tbl["Recall (TPR)"].max() - tbl["Recall (TPR)"].min()),
        "fpr_gap": float(tbl["False-positive rate"].max() - tbl["False-positive rate"].min()),
    }
