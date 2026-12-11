import numpy as np

from finsight import config as C
from finsight import data
from finsight.features import add_features


def test_leakage_and_ids_removed(raw, df):
    assert any(c.startswith(C.LEAKAGE_PREFIX) for c in raw.columns)   # the trap exists in the raw file…
    assert not any(c.startswith(C.LEAKAGE_PREFIX) for c in df.columns)  # …and is gone after cleaning
    assert "CLIENTNUM" not in df.columns and "Avg_Open_To_Buy" not in df.columns


def test_target_is_binary_and_matches_raw_rate(raw, df):
    assert set(df[C.TARGET].unique()) == {0, 1}
    assert abs(df[C.TARGET].mean() - (raw[C.RAW_TARGET] == "Attrited Customer").mean()) < 1e-9


def test_open_to_buy_is_redundant(raw):
    assert data.data_quality_report(raw)["open_to_buy_is_exact_identity"]


def test_category_tokens_are_model_safe(df):
    bad = set("<>[]{}$:,\"")
    for col in C.CATEGORICAL_FEATURES:
        assert not any(set(v) & bad for v in df[col].unique()), col


def test_features_finite_and_complete(df):
    assert np.isfinite(df[C.NUMERIC_FEATURES].to_numpy(float)).all()
    assert set(C.MODEL_FEATURES) <= set(df.columns)


def test_feature_engineering_is_row_wise_deterministic(df):
    """No fitted state: engineering a subset must equal the subset of the engineered whole."""
    sub = df.sample(200, random_state=0)
    base_cols = [c for c in sub.columns if c not in C.NUMERIC_ENGINEERED + ["Age_Band"]]
    again = add_features(sub[base_cols])
    np.testing.assert_allclose(again[C.NUMERIC_ENGINEERED].to_numpy(float), sub[C.NUMERIC_ENGINEERED].to_numpy(float))
