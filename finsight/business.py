"""Turn probabilities into decisions: customer value, cost-optimal thresholds, lift/gain."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BusinessAssumptions


def customer_value(df: pd.DataFrame, a: BusinessAssumptions) -> pd.Series:
    """Estimated value at stake per customer = annual revenue × horizon.
    Annual revenue = interchange on 12-month spend + interest on the revolving balance."""
    annual = a.interchange_rate * df["Total_Trans_Amt"] + a.revolving_yield * df["Total_Revolving_Bal"]
    return annual * a.horizon_years


def campaign_outcome(y_true, proba, value, threshold: float, a: BusinessAssumptions) -> dict:
    """Net value of contacting every customer whose churn probability ≥ threshold.

    gain  = save_rate × lifetime value of contacted customers who WOULD have churned
    cost  = offer_cost × all customers contacted (including false alarms)
    """
    y_true, proba, value = (np.asarray(x, dtype=float) for x in (y_true, proba, value))
    contact = proba >= threshold
    tp = contact & (y_true == 1)
    gain = a.save_rate * value[tp].sum()
    cost = a.offer_cost * contact.sum()
    return {
        "threshold": float(threshold), "contacted": int(contact.sum()),
        "churners_caught": int(tp.sum()), "churners_total": int(y_true.sum()),
        "recall": float(tp.sum() / max(y_true.sum(), 1)),
        "precision": float(tp.sum() / max(contact.sum(), 1)),
        "gain": float(gain), "cost": float(cost), "net_value": float(gain - cost),
    }


def threshold_sweep(y_true, proba, value, a: BusinessAssumptions, grid=None) -> pd.DataFrame:
    grid = np.round(np.arange(0.02, 0.98, 0.01), 2) if grid is None else grid
    return pd.DataFrame([campaign_outcome(y_true, proba, value, t, a) for t in grid])


def best_threshold(sweep: pd.DataFrame) -> float:
    return float(sweep.loc[sweep["net_value"].idxmax(), "threshold"])


def strategy_comparison(y_true, proba, value, threshold: float, a: BusinessAssumptions) -> pd.DataFrame:
    """Model-targeted vs. 'do nothing' vs. 'contact everyone' vs. random targeting at equal budget."""
    y_true, value = np.asarray(y_true, float), np.asarray(value, float)
    model = campaign_outcome(y_true, proba, value, threshold, a)
    everyone = campaign_outcome(y_true, np.ones_like(y_true), value, 0.5, a)
    # Random targeting contacting the same number of customers as the model: expected value in closed form
    frac = model["contacted"] / len(y_true)
    rand_gain = a.save_rate * value[y_true == 1].sum() * frac
    rand_net = rand_gain - a.offer_cost * model["contacted"]
    return pd.DataFrame([
        {"Strategy": "Do nothing", "Contacted": 0, "Net value": 0.0},
        {"Strategy": "Contact everyone", "Contacted": everyone["contacted"], "Net value": everyone["net_value"]},
        {"Strategy": "Random (same budget)", "Contacted": model["contacted"], "Net value": rand_net},
        {"Strategy": "FinSight model", "Contacted": model["contacted"], "Net value": model["net_value"]},
    ])


def decile_lift(y_true, proba) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(proba)})
    df["rank"] = df["p"].rank(method="first", ascending=False)
    df["Decile"] = pd.qcut(df["rank"], 10, labels=range(1, 11)).astype(int)
    base = df["y"].mean()
    g = df.groupby("Decile").agg(Customers=("y", "size"), Churners=("y", "sum")).reset_index()
    g["Churn rate"] = g["Churners"] / g["Customers"]
    g["Lift"] = g["Churn rate"] / base
    g["Cumulative capture"] = g["Churners"].cumsum() / g["Churners"].sum()
    return g
