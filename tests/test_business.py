import numpy as np
import pandas as pd
import pytest

from finsight import business
from finsight.config import BusinessAssumptions

A = BusinessAssumptions(interchange_rate=0.01, revolving_yield=0.10, horizon_years=2, offer_cost=10, save_rate=0.5)


def test_customer_value_formula():
    df = pd.DataFrame({"Total_Trans_Amt": [1000], "Total_Revolving_Bal": [500]})
    assert business.customer_value(df, A).iloc[0] == pytest.approx((0.01 * 1000 + 0.10 * 500) * 2)


def test_campaign_outcome_hand_computed():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.2, 0.8, 0.1])
    v = np.array([100.0, 100.0, 100.0, 100.0])
    r = business.campaign_outcome(y, p, v, 0.5, A)       # contacts customers 0 and 2
    assert r["contacted"] == 2 and r["churners_caught"] == 1
    assert r["gain"] == pytest.approx(0.5 * 100) and r["cost"] == pytest.approx(20)
    assert r["net_value"] == pytest.approx(30)


def test_threshold_one_contacts_nobody_and_zero_contacts_everyone():
    y, p, v = np.array([1, 0, 1]), np.array([.3, .6, .9]), np.array([10., 10., 10.])
    assert business.campaign_outcome(y, p, v, 1.01, A)["net_value"] == 0
    assert business.campaign_outcome(y, p, v, 0.0, A)["contacted"] == 3


def test_best_threshold_maximises_net_value():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = np.clip(y * 0.5 + rng.normal(0.25, 0.2, 500), 0, 1)
    sweep = business.threshold_sweep(y, p, np.full(500, 200.0), A)
    t = business.best_threshold(sweep)
    assert sweep.loc[sweep.threshold == t, "net_value"].iloc[0] == sweep["net_value"].max()


def test_decile_lift_sorted_and_capture_reaches_one():
    rng = np.random.default_rng(1)
    p = rng.random(1000)
    y = (rng.random(1000) < p).astype(int)
    lift = business.decile_lift(y, p)
    assert lift["Lift"].iloc[0] > lift["Lift"].iloc[-1]
    assert lift["Cumulative capture"].iloc[-1] == pytest.approx(1.0)
