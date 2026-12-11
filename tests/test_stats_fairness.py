import numpy as np
import pandas as pd

from finsight import fairness, stats_tests
from finsight import config as C


def test_bh_adjustment_never_decreases_p(df):
    res = stats_tests.run_all(df)
    assert (res["q_value_BH"] >= res["p_value"] - 1e-12).all()
    assert (res["q_value_BH"] <= 1).all()


def test_effect_size_detects_known_driver_and_ignores_noise(df):
    d = df.copy()
    d["noise"] = np.random.default_rng(0).normal(size=len(d))
    out = stats_tests.numeric_tests(d, ["Total_Trans_Ct", "noise"])
    eff = out.set_index("Feature")["Effect Size"].abs()
    assert eff["Total_Trans_Ct"] > 0.5 and eff["noise"] < 0.1


def test_fairness_audit_rates():
    d = pd.DataFrame({"g": ["a"] * 4 + ["b"] * 4, "y": [1, 1, 0, 0, 1, 0, 0, 0],
                      "p": [.9, .8, .1, .2, .9, .1, .1, .1]})
    t = fairness.audit(d, "g", "y", "p", 0.5).set_index("Group")
    assert t.loc["a", "Recall (TPR)"] == 1.0 and t.loc["b", "False-positive rate"] == 0.0
    assert fairness.disparity_summary(t.reset_index(), min_n=1)["recall_gap"] == 0.0


def test_small_groups_excluded_from_gap():
    t = pd.DataFrame({"Attribute": "x", "Group": ["big", "tiny"], "n": [500, 5], "Flagged rate": [.1, .9],
                      "Recall (TPR)": [.8, .0], "False-positive rate": [.01, .5]})
    s = fairness.disparity_summary(t, min_n=50)
    assert s["groups_excluded_small_n"] == ["tiny"] and s["recall_gap"] == 0
