"""End-to-end training pipeline.   python -m finsight.train [--fast]

Order of operations (designed so the test set is touched exactly once):
  1. Clean + audit data, engineer features, stratified train/test split
  2. 5-fold CV benchmark of 5 models on TRAIN only
  3. Tune LightGBM & XGBoost on TRAIN (PR-AUC), keep the winner
  4. Isotonic calibration; out-of-fold calibrated probabilities on TRAIN → choose operating thresholds
  5. One-shot evaluation on TEST (+ bootstrap CIs), business impact, fairness audit, SHAP, segments
"""
from __future__ import annotations

import argparse
import json
import platform
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, f1_score, fbeta_score, precision_recall_curve,
                             roc_auc_score)
from sklearn.model_selection import cross_val_predict, train_test_split

from . import __version__, business, data, explain, fairness, modeling, segmentation, stats_tests
from . import config as C
from .features import add_features


def _log(msg: str) -> None:
    print(f"[finsight] {msg}", flush=True)


def f2_threshold(y, p) -> float:
    prec, rec, thr = precision_recall_curve(y, p)
    f2 = (5 * prec * rec) / np.clip(4 * prec + rec, 1e-9, None)
    return float(thr[np.argmax(f2[:-1])])


def run(fast: bool = False, n_iter: int = 25) -> dict:
    t0 = time.time()
    C.ARTIFACTS.mkdir(exist_ok=True)
    assump = C.BusinessAssumptions()

    # 1 ── data ----------------------------------------------------------------------------------
    raw = data.load_raw()
    quality = data.data_quality_report(raw)
    df = add_features(data.clean(raw))
    df["Value"] = business.customer_value(df, assump)
    _log(f"data: {len(df):,} rows, churn rate {df[C.TARGET].mean():.1%}")

    train_idx, test_idx = train_test_split(
        df.index, test_size=C.TEST_SIZE, stratify=df[C.TARGET], random_state=C.RANDOM_STATE)
    tr, te = df.loc[train_idx].reset_index(drop=True), df.loc[test_idx].reset_index(drop=True)
    X_tr, y_tr, X_te, y_te = tr[C.MODEL_FEATURES], tr[C.TARGET], te[C.MODEL_FEATURES], te[C.TARGET]

    # 2 ── CV benchmark --------------------------------------------------------------------------
    _log("5-fold CV benchmark …")
    cv_table = modeling.cross_validate_zoo(X_tr, y_tr)
    _log("\n" + cv_table[["Model", "roc_auc_mean", "pr_auc_mean", "recall_mean"]].round(4).to_string(index=False))

    # 3 ── tuning --------------------------------------------------------------------------------
    pos_weight = float((y_tr == 0).sum() / (y_tr == 1).sum())
    zoo = modeling.model_zoo(pos_weight)
    tuning = {}
    if fast:
        best_name = cv_table[cv_table["Model"].isin(["LightGBM", "XGBoost"])].iloc[0]["Model"]
        best_pipe = clone(zoo[best_name])
        tuning = {"skipped": True}
    else:
        searches = {}
        for name in ("LightGBM", "XGBoost"):
            _log(f"tuning {name} ({n_iter} iter × 4-fold) …")
            searches[name] = modeling.tune(name, zoo[name], X_tr, y_tr, n_iter=n_iter)
            tuning[name] = {"best_cv_pr_auc": float(searches[name].best_score_),
                            "best_params": {k.replace("clf__", ""): (float(v) if isinstance(v, (np.floating, float)) else int(v))
                                            for k, v in searches[name].best_params_.items()}}
        best_name = max(searches, key=lambda n: searches[n].best_score_)
        best_pipe = searches[best_name].best_estimator_
    _log(f"selected model: {best_name}")

    # 4 ── calibration + operating thresholds (train-only, out-of-fold) --------------------------
    _log("out-of-fold calibrated probabilities for threshold selection …")
    oof = cross_val_predict(modeling.calibrated(best_pipe), X_tr, y_tr, cv=modeling.CV, method="predict_proba")[:, 1]
    sweep_oof = business.threshold_sweep(y_tr, oof, tr["Value"], assump)
    thr_value = business.best_threshold(sweep_oof)
    thr_f2 = f2_threshold(y_tr, oof)

    raw_model = clone(best_pipe).fit(X_tr, y_tr)                      # for SHAP & calibration comparison
    cal_model = modeling.calibrated(best_pipe).fit(X_tr, y_tr)        # for deployed probabilities

    # 5 ── test evaluation -----------------------------------------------------------------------
    p_raw = raw_model.predict_proba(X_te)[:, 1]
    p_cal = cal_model.predict_proba(X_te)[:, 1]
    ev_raw, ev_cal = modeling.evaluate(y_te, p_raw), modeling.evaluate(y_te, p_cal)
    auc_ci = modeling.bootstrap_ci(y_te, p_cal, roc_auc_score)
    ap_ci = modeling.bootstrap_ci(y_te, p_cal, average_precision_score)

    def op_metrics(t):
        pred = p_cal >= t
        return {"threshold": t, **{k: float(v) for k, v in {
            "recall": (pred & (y_te == 1)).sum() / y_te.sum(),
            "precision": (pred & (y_te == 1)).sum() / max(pred.sum(), 1),
            "f1": f1_score(y_te, pred), "f2": fbeta_score(y_te, pred, beta=2)}.items()}}

    op = {"net_value_optimal": op_metrics(thr_value), "f2_optimal": op_metrics(thr_f2)}
    test_sweep = business.threshold_sweep(y_te, p_cal, te["Value"], assump)
    strategies = business.strategy_comparison(y_te, p_cal, te["Value"], thr_value, assump)
    lift = business.decile_lift(y_te, p_cal)
    _log(f"TEST  ROC-AUC {ev_cal['roc_auc']:.4f} {auc_ci}  PR-AUC {ev_cal['pr_auc']:.4f} {ap_ci}")

    # ablations: does the engineered feature set / excluding Gender hurt?
    def refit_auc(features) -> float:
        num = [f for f in features if f in C.NUMERIC_FEATURES]
        cat = [f for f in features if f in C.CATEGORICAL_FEATURES]
        pipe = clone(best_pipe)
        pipe.set_params(prep=modeling.make_preprocessor(False, num, cat))
        return float(roc_auc_score(y_te, pipe.fit(tr[features], y_tr).predict_proba(te[features])[:, 1]))

    ablation = {
        "all_features": refit_auc(C.MODEL_FEATURES),
        "without_engineered_features": refit_auc(C.NUMERIC_RAW + C.CATEGORICAL_FEATURES),
        "with_gender_added": None,
    }
    with_gender = clone(best_pipe)
    Xg_tr, Xg_te = tr[C.MODEL_FEATURES + ["Gender"]], te[C.MODEL_FEATURES + ["Gender"]]
    with_gender.set_params(prep=modeling.make_preprocessor(False, C.NUMERIC_FEATURES, C.CATEGORICAL_FEATURES + ["Gender"]))
    ablation["with_gender_added"] = float(roc_auc_score(y_te, with_gender.fit(Xg_tr, y_tr).predict_proba(Xg_te)[:, 1]))

    # explainability
    sv, names, base, _ = explain.shap_matrix(raw_model, X_te)
    shap_global = explain.global_importance(sv, names)
    shap_collapsed = explain.collapse_to_original(sv, names)

    # stats
    stat_tbl = stats_tests.run_all(df)

    # segmentation (unsupervised, on all customers)
    seg_model, pca, sil = segmentation.fit_segments(df)
    seg_labels = seg_model.predict(df[C.SEGMENT_FEATURES])
    seg_names = segmentation.label_segments(df, seg_labels)
    seg_profile = segmentation.profile(df, seg_labels, seg_names)
    coords = pca.transform(seg_model.named_steps["scale"].transform(df[C.SEGMENT_FEATURES]))
    seg_points = pd.DataFrame({"PC1": coords[:, 0], "PC2": coords[:, 1],
                               "Segment": pd.Series(seg_labels).map(seg_names), "Churn": df[C.TARGET]}).sample(
        3000, random_state=C.RANDOM_STATE)
    te_seg = pd.Series(seg_model.predict(te[C.SEGMENT_FEATURES])).map(seg_names)

    # fairness (test set, value-optimal threshold)
    scored = te.assign(proba=p_cal, Segment=te_seg.values)
    fair_tbls = [fairness.audit(scored, g, C.TARGET, "proba", thr_value) for g in C.AUDIT_GROUPS]
    fair_tbl = pd.concat(fair_tbls, ignore_index=True)
    fair_summary = [fairness.disparity_summary(t) for t in fair_tbls]

    # persist -----------------------------------------------------------------------------------
    bundle = {
        "model": cal_model, "explain_pipeline": raw_model, "features": C.MODEL_FEATURES,
        "segmenter": seg_model, "segment_names": seg_names, "pca": pca,
        "assumptions": assump.to_dict(), "thresholds": {"net_value": thr_value, "f2": thr_f2},
        "feature_reference": {  # for building sensible input widgets in the app
            "numeric": {f: [float(X_tr[f].min()), float(X_tr[f].median()), float(X_tr[f].max())] for f in C.NUMERIC_RAW},
            "categorical": {f: sorted(X_tr[f].unique().tolist()) for f in C.CATEGORICAL_FEATURES},
        },
        "versions": {"sklearn": sklearn.__version__, "python": platform.python_version()},
    }
    joblib.dump(bundle, C.ARTIFACTS / "bundle.joblib", compress=3)
    scored.assign(shap_base=base).to_csv(C.ARTIFACTS / "test_scored.csv", index=False)
    shap_collapsed.round(4).to_csv(C.ARTIFACTS / "test_shap.csv", index=False)
    shap_global.to_csv(C.ARTIFACTS / "shap_global.csv", index=False)
    cv_table.to_csv(C.ARTIFACTS / "cv_results.csv", index=False)
    stat_tbl.to_csv(C.ARTIFACTS / "stats_tests.csv", index=False)
    seg_profile.to_csv(C.ARTIFACTS / "segment_profile.csv", index=False)
    seg_points.to_csv(C.ARTIFACTS / "segment_points.csv", index=False)
    fair_tbl.to_csv(C.ARTIFACTS / "fairness.csv", index=False)
    lift.to_csv(C.ARTIFACTS / "lift.csv", index=False)

    metrics = {
        "version": __version__, "trained_on": time.strftime("%Y-%m-%d"), "fast_mode": fast,
        "versions": bundle["versions"], "data_quality": quality,
        "split": {"train": len(tr), "test": len(te), "test_churn_rate": float(y_te.mean())},
        "selected_model": best_name, "tuning": tuning,
        "test": {"roc_auc": ev_cal["roc_auc"], "roc_auc_ci95": auc_ci, "pr_auc": ev_cal["pr_auc"], "pr_auc_ci95": ap_ci,
                 "calibrated": ev_cal, "uncalibrated": ev_raw},
        "operating_points": op, "thresholds": bundle["thresholds"],
        "business": {"assumptions": assump.to_dict(),
                     "strategies": strategies.to_dict("records"),
                     "optimal": test_sweep.loc[test_sweep["net_value"].idxmax()].to_dict()},
        "ablation_roc_auc": ablation, "segmentation": {"silhouette_by_k": sil, "chosen_k": len(seg_names)},
        "fairness_summary": fair_summary,
        "top_shap_features": shap_global.head(8).round(4).to_dict("records"),
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (C.ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    _log(f"done in {metrics['runtime_seconds']}s → {C.ARTIFACTS}")
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="skip hyper-parameter search")
    ap.add_argument("--n-iter", type=int, default=25)
    a = ap.parse_args()
    run(fast=a.fast, n_iter=a.n_iter)
