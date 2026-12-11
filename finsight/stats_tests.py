"""Hypothesis testing with effect sizes and multiple-comparison control.

A p-value alone is nearly meaningless at n≈10k (everything is "significant"), so every test is
paired with an effect size, and q-values are Benjamini–Hochberg adjusted across the whole family.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from . import config as C


def _magnitude(value: float, cuts: tuple[float, float, float]) -> str:
    v = abs(value)
    return ("negligible", "small", "medium", "large")[sum(v >= c for c in cuts)]


def numeric_tests(df: pd.DataFrame, features: list[str], target: str = C.TARGET) -> pd.DataFrame:
    rows = []
    g1, g0 = df[df[target] == 1], df[df[target] == 0]
    for f in features:
        a, b = g1[f].to_numpy(float), g0[f].to_numpy(float)
        t, p = stats.ttest_ind(a, b, equal_var=False)
        pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
        d = (a.mean() - b.mean()) / pooled if pooled > 0 else 0.0
        _, p_mw = stats.mannwhitneyu(a, b, alternative="two-sided")
        rows.append({
            "Feature": f, "Test": "Welch t-test", "Statistic": t, "p_value": p,
            "p_value_MannWhitney": p_mw, "Effect Metric": "Cohen's d", "Effect Size": d,
            "Mean (churned)": a.mean(), "Mean (retained)": b.mean(),
            "Magnitude": _magnitude(d, (0.2, 0.5, 0.8)),
        })
    return pd.DataFrame(rows)


def categorical_tests(df: pd.DataFrame, features: list[str], target: str = C.TARGET) -> pd.DataFrame:
    rows = []
    for f in features:
        ct = pd.crosstab(df[f], df[target])
        chi2, p, _, _ = stats.chi2_contingency(ct)
        v = np.sqrt(chi2 / (ct.to_numpy().sum() * (min(ct.shape) - 1)))
        rows.append({
            "Feature": f, "Test": "Chi-square independence", "Statistic": chi2, "p_value": p,
            "Effect Metric": "Cramér's V", "Effect Size": v, "Magnitude": _magnitude(v, (0.1, 0.3, 0.5)),
        })
    return pd.DataFrame(rows)


def run_all(df: pd.DataFrame) -> pd.DataFrame:
    """Full battery on model features + Gender (audit variable), FDR-corrected."""
    res = pd.concat(
        [numeric_tests(df, C.NUMERIC_FEATURES),
         categorical_tests(df, C.CATEGORICAL_FEATURES + ["Gender"])],
        ignore_index=True,
    )
    res["q_value_BH"] = multipletests(res["p_value"], method="fdr_bh")[1]
    res["Significant (q<0.05)"] = res["q_value_BH"] < 0.05
    res["abs_effect"] = res["Effect Size"].abs()
    return res.sort_values("abs_effect", ascending=False).drop(columns="abs_effect").reset_index(drop=True)
