import numpy as np
import pytest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from finsight import config as C
from finsight import explain, inference, modeling


@pytest.fixture(scope="module")
def fitted(df):
    sub = df.sample(3000, random_state=0)
    tr, te = train_test_split(sub, test_size=0.3, stratify=sub[C.TARGET], random_state=0)
    pipe = modeling.model_zoo(5.0)["LightGBM"].set_params(clf__n_estimators=120)
    pipe.fit(tr[C.MODEL_FEATURES], tr[C.TARGET])
    return pipe, te


def test_model_beats_chance_by_wide_margin(fitted):
    pipe, te = fitted
    p = pipe.predict_proba(te[C.MODEL_FEATURES])[:, 1]
    assert ((p >= 0) & (p <= 1)).all()
    assert roc_auc_score(te[C.TARGET], p) > 0.95


def test_shap_additivity(fitted):
    """base + Σ SHAP must reproduce the model's raw log-odds output."""
    pipe, te = fitted
    X = te[C.MODEL_FEATURES].head(50)
    sv, names, base, Xt = explain.shap_matrix(pipe, X)
    margin = pipe.named_steps["clf"].predict(Xt, raw_score=True)
    np.testing.assert_allclose(base + sv.sum(axis=1), margin, atol=1e-4)


def test_ece_perfectly_calibrated_is_small():
    rng = np.random.default_rng(0)
    p = rng.random(20000)
    y = (rng.random(20000) < p).astype(int)
    assert modeling.expected_calibration_error(y, p) < 0.02


def test_prepare_frame_rejects_missing_columns(df):
    with pytest.raises(ValueError):
        inference.prepare_frame(df.drop(columns=["Total_Trans_Ct"]))
