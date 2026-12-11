# FinSight — Explainable, Cost-Aware Credit-Card Churn Prediction

An end-to-end data-science project that predicts which credit-card customers are about to leave **and tells the business what to do about it**: calibrated risk scores, SHAP explanations, a cost-optimised retention-campaign threshold, behavioural segments, and a fairness audit — packaged as a tested Python package and a Streamlit dashboard.

**Dataset:** [BankChurners](https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers) · 10,127 customers · 16.1% churn

<p align="left">
  <a href="https://jahnvisrivastava01-finsight-app-qikqq3.streamlit.app/">
    <img src="https://img.shields.io/badge/📈_LIVE_DEMO-FINSIGHT_DS_WORKBENCH-10B981?style=for-the-badge&logo=streamlit&logoColor=white" alt="FinSight DS Workbench Live Demo" />
  </a>
  <a href="https://github.com/jahnvisrivastava01/finsight/actions">
    <img src="https://img.shields.io/github/actions/workflow/status/jahnvisrivastava01/finsight/ci.yml?style=for-the-badge&label=CI_TESTS&logo=github" alt="CI Tests Status" />
  </a>
</p>

| | |
|---|---|
| **Holdout ROC-AUC** | **0.993** (95% bootstrap CI 0.990–0.995) |
| **Holdout PR-AUC** | **0.969** (95% CI 0.957–0.979) — baseline for a random model is 0.161 |
| **At the chosen threshold (0.14)** | catches **94.8%** of churners, **78.4%** of alerts are real churners |
| **Simulated campaign value** (2,026-customer holdout) | **+$21.8K** vs **−$8.3K** for contacting everyone and **−$1.6K** for random targeting at the same budget |

![model performance](docs/figures/model_performance.png)

---

## What makes this more than a notebook

| Concern | What was done |
|---|---|
| **Data leakage** | The Kaggle file ships two pre-computed Naive-Bayes columns that *alone* score ROC-AUC 1.00. They are detected, quantified and removed; `Avg_Open_To_Buy` is dropped because it is an exact identity (`Credit_Limit − Total_Revolving_Bal`). Unit-tested. |
| **Honest evaluation** | Stratified 80/20 split. Benchmarking, tuning, calibration **and threshold selection use training data only** (5-fold CV, out-of-fold predictions). The test set is scored once, with bootstrap confidence intervals. |
| **Right metric for imbalance** | Models are compared and tuned on PR-AUC, not accuracy (a "never churns" model is 84% accurate). |
| **Calibrated probabilities** | Isotonic calibration, reported with Brier score and expected calibration error, so a "23% risk" can be used in expected-value maths. |
| **Statistics with effect sizes** | Welch t-test (+ Cohen's d, Mann–Whitney) and χ² (+ Cramér's V), all **Benjamini–Hochberg FDR-corrected**. At n≈10k every p-value is tiny, so results are ranked by effect size. |
| **Explainability** | SHAP (TreeExplainer) global + per-customer explanations; one-hot levels collapsed back to original features; additivity verified in tests. |
| **Decision layer** | Churn probability → expected value → cost-optimal contact threshold, strategy comparison, decile lift. Economic assumptions are explicit and editable in the app. |
| **Responsible ML** | Gender is **excluded** from the model (adding it changes ROC-AUC by +0.0001) and used only to audit flag-rate / recall / false-positive-rate gaps; also audited by age band. |
| **Engineering** | Package layout, one-command training, serialised artifacts, 19 pytest tests, GitHub Actions CI, Dockerfile. |

## Results

### Model benchmark (5-fold stratified CV on the training split, mean ± std)

| Model | ROC-AUC | PR-AUC | Recall |
|---|---|---|---|
| **LightGBM** | **0.9935 ± 0.0012** | **0.9711 ± 0.0062** | 0.914 |
| XGBoost | 0.9927 ± 0.0013 | 0.9679 ± 0.0056 | 0.931 |
| Random Forest | 0.9893 ± 0.0026 | 0.9469 ± 0.0150 | 0.843 |
| Logistic Regression | 0.9360 ± 0.0049 | 0.7722 ± 0.0190 | 0.864 |
| Baseline (class prior) | 0.5000 | 0.1607 | 0.000 |

Compared with the first version of this project (Random Forest 0.977 / Logistic Regression 0.916 ROC-AUC, single split, no tuning, different split), the gradient-boosted model is clearly stronger on ranking quality.

### What drives churn

Transaction behaviour dominates. Churners have far **fewer transactions** (Cohen's d = −1.09, large), a **sharper Q4-vs-Q1 drop in transaction count** (d = −0.83), lower revolving balances (d = −0.74) and more service contacts (d = +0.57). The top SHAP drivers are `Total_Trans_Ct`, `Total_Trans_Amt`, `Total_Revolving_Bal` and `Avg_Trans_Amt`.

![SHAP](docs/figures/shap_importance.png)

A behavioural segmentation (k-means, churn label *not* used) isolates a **high-spend / high-frequency segment (11% of customers) that churns at only 3.4%**, versus 17–19% in the other three segments.

### Business impact

Expected value of a retention offer = P(churn) × save-rate × customer value − offer cost. With the default assumptions (3-year horizon, 1.5% interchange, 12% revolving yield, $20 offer, 25% save rate) the rule-of-thumb break-even churn probability is ≈20% (offer cost ÷ save-rate × average churner value of ≈$396), though a sharp model makes the net-value curve flat across thresholds 0.05–0.30, so the decision is robust to the exact cut-off. The threshold chosen on training data (0.14) achieves ~97% of the value of the test-set oracle threshold.

![business](docs/figures/business_impact.png)

The top two risk deciles contain **96% of all churners** (lift 6.2× in decile 1).

### Ablations & honest negatives

| Experiment | Holdout ROC-AUC |
|---|---|
| All features | 0.9935 |
| Without engineered features | 0.9933 |
| With Gender added | 0.9935 |

- Engineered ratios (ticket size, activity per active month, Q4/Q1 momentum, service friction…) add **no measurable accuracy** — the trees already learn them — but they make explanations far more readable.
- Hyper-parameter search (25 iterations × 4-fold, PR-AUC) did not beat the untuned defaults (CV PR-AUC 0.9705 tuned vs 0.9711 untuned; fold counts differ slightly): the sensible defaults were already near the optimum.
- Isotonic calibration was roughly neutral on this model (ECE 0.010 calibrated vs 0.011 raw; Brier 0.0231 vs 0.0224). It is kept because the business layer needs trustworthy probabilities.

## Limitations (please read)

- **The public dataset is unusually separable.** Features such as 12-month transaction counts and Q4-vs-Q1 change are measured over a window that, for churned customers, includes the run-up to closing the account. In production you would define a prediction horizon and build features from a snapshot taken *before* the outcome window. Treat 0.99 AUC as an upper bound.
- **Business numbers are simulated.** Revenue, offer cost and save rate are assumptions, not data; the app exposes all of them. The conclusion that targeting beats contact-everyone is robust, the dollar figure is not.
- **Segments are a descriptive lens.** Silhouette ≈ 0.20 means modest cluster separation.
- **Fairness audit ≠ certification.** Group sizes are small (the 65+ band has n=20 and is excluded from gap statistics); there is no causal analysis of proxies.
- Single static dataset: no drift monitoring or temporal validation.

## Run it

```bash
git clone https://github.com/jahnvisrivastava01/finsight.git && cd finsight
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

python -m finsight.train          # ~2 min: CV, tuning, calibration, SHAP, segments, fairness → artifacts/
python -m finsight.train --fast   # ~40 s, skips the hyper-parameter search
python -m finsight.report         # regenerate README figures
pytest -q                         # 19 tests
streamlit run app.py              # dashboard
```

Docker: `docker build -t finsight . && docker run -p 8501:8501 finsight`

Pre-trained artifacts are committed, so the app starts instantly. If the installed scikit-learn version differs from the one used for training, the app automatically retrains in fast mode instead of loading an incompatible pickle.

## Dashboard

All money values default to **INR (₹, lakh/crore formatting)** with a sidebar toggle to USD; the ₹-per-$ rate (default 85) is an editable assumption. README figures and the numbers above are in USD.

| Tab | What it shows |
|---|---|
| About the project | Why churn matters, the predict→explain→decide approach, how to read the dashboard, limitations |
| Overview | Headline metrics with CIs, strategy comparison, top drivers, trust checklist |
| Customer drivers | Effect-size ranked statistical tests, distributions, churn rate by category |
| Model lab | CV benchmark with error bars, ROC / PR / calibration, live confusion matrix, ablations |
| Explainability | SHAP dependence plots for any feature |
| Business impact | Editable unit economics → net-value curve, optimal threshold, strategy comparison, decile lift |
| Segments & fairness | Behavioural segments with churn rates; group-wise recall / flag-rate / FPR audit |
| Score customers | Single-customer what-if with SHAP explanation and expected value; batch CSV scoring with download |

## Project structure

```text
finsight/
├── app.py                    # Streamlit dashboard
├── finsight/
│   ├── config.py             # paths, schema, business assumptions
│   ├── data.py               # loading, cleaning, leakage audit
│   ├── features.py           # deterministic feature engineering
│   ├── stats_tests.py        # t / Mann-Whitney / chi-square + effect sizes + BH-FDR
│   ├── modeling.py           # model zoo, CV, tuning, calibration, bootstrap CIs
│   ├── explain.py            # SHAP global & local
│   ├── business.py           # customer value, threshold optimisation, lift
│   ├── segmentation.py       # k-means behavioural segments
│   ├── fairness.py           # group-wise performance audit
│   ├── inference.py          # bundle loading & scoring
│   ├── train.py              # end-to-end pipeline  (python -m finsight.train)
│   └── report.py             # README figures
├── tests/                    # 19 pytest tests
├── artifacts/                # trained model + metrics.json + tables
├── data/real_dataset.csv
├── docs/figures/
├── Dockerfile · Makefile · requirements*.txt
└── .github/workflows/ci.yml
```

## Tech stack

Python · pandas · NumPy · SciPy · statsmodels · scikit-learn · LightGBM · XGBoost · SHAP · Plotly · Streamlit · pytest · GitHub Actions · Docker
