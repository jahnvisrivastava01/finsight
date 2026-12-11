"""Static figures for the README.   python -m finsight.report"""
from __future__ import annotations

import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from . import business  # noqa: E402
from . import config as C  # noqa: E402

BLUE, ROSE, GREY = "#2563eb", "#e11d48", "#94a3b8"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": .25, "figure.dpi": 130})


def main() -> None:
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    M = json.loads((C.ARTIFACTS / "metrics.json").read_text())
    s = pd.read_csv(C.ARTIFACTS / "test_scored.csv")
    y, p = s[C.TARGET].to_numpy(), s["proba"].to_numpy()
    cv = pd.read_csv(C.ARTIFACTS / "cv_results.csv")
    shap_g = pd.read_csv(C.ARTIFACTS / "shap_global.csv").head(10).iloc[::-1]

    # 1 · model performance
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    order = cv.sort_values("pr_auc_mean")
    ax[0].barh(order["Model"], order["pr_auc_mean"], xerr=order["pr_auc_std"], color=[BLUE if m == M["selected_model"] else GREY for m in order["Model"]])
    ax[0].set_title("5-fold CV PR-AUC (train only)"); ax[0].set_xlim(0, 1)
    fpr, tpr, _ = roc_curve(y, p)
    ax[1].plot(fpr, tpr, color=BLUE, lw=2.5); ax[1].plot([0, 1], [0, 1], ":", color=GREY)
    ax[1].set_title(f"Holdout ROC  (AUC {M['test']['roc_auc']:.3f})"); ax[1].set_xlabel("FPR"); ax[1].set_ylabel("TPR")
    fp, mp = calibration_curve(y, p, n_bins=10, strategy="quantile")
    ax[2].plot(mp, fp, "o-", color=BLUE, lw=2); ax[2].plot([0, 1], [0, 1], ":", color=GREY)
    ax[2].set_title(f"Calibration  (ECE {M['test']['calibrated']['ece']:.3f})"); ax[2].set_xlabel("predicted"); ax[2].set_ylabel("observed")
    fig.tight_layout(); fig.savefig(C.FIGURES / "model_performance.png"); plt.close(fig)

    # 2 · SHAP
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(shap_g["Feature"], shap_g["mean_abs_shap"], color=BLUE)
    ax.set_title("Top churn drivers — mean |SHAP| (log-odds), holdout"); fig.tight_layout()
    fig.savefig(C.FIGURES / "shap_importance.png"); plt.close(fig)

    # 3 · business impact
    A = C.BusinessAssumptions(**M["business"]["assumptions"])
    sweep = business.threshold_sweep(y, p, business.customer_value(s, A), A)
    strat = pd.DataFrame(M["business"]["strategies"])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    cols = {"FinSight model": BLUE, "Do nothing": GREY, "Contact everyone": ROSE, "Random (same budget)": "#fda4af"}
    ax[0].bar(strat["Strategy"], strat["Net value"], color=[cols[k] for k in strat["Strategy"]])
    ax[0].set_title("Net campaign value on holdout ($)"); ax[0].tick_params(axis="x", rotation=15)
    ax[1].plot(sweep["threshold"], sweep["net_value"], color=BLUE, lw=2.5)
    t = M["thresholds"]["net_value"]; ax[1].axvline(t, color=ROSE, ls=":", label=f"chosen on train OOF = {t:.2f}")
    ax[1].set_title("Net value vs. decision threshold"); ax[1].set_xlabel("threshold"); ax[1].legend()
    fig.tight_layout(); fig.savefig(C.FIGURES / "business_impact.png"); plt.close(fig)

    # 4 · lift
    lift = business.decile_lift(y, p)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.bar(lift["Decile"], lift["Lift"], color=BLUE); ax.axhline(1, color=GREY, ls=":")
    ax.set_title("Lift by risk decile (1 = riskiest)"); ax.set_xlabel("decile"); ax.set_ylabel("× average churn rate")
    fig.tight_layout(); fig.savefig(C.FIGURES / "lift.png"); plt.close(fig)
    print("figures →", C.FIGURES)


if __name__ == "__main__":
    main()
