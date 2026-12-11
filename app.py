"""FinSight — credit-card churn intelligence dashboard (Streamlit)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.calibration import calibration_curve
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from finsight import business, explain, inference
from finsight import config as C

BLUE, ROSE, GREY = "#2563eb", "#e11d48", "#94a3b8"

st.set_page_config(page_title="FinSight · Churn Intelligence", page_icon="📉", layout="wide")
st.markdown(
    """<style>
    .block-container {padding-top: 1.6rem; max-width: 1250px;}
    div[data-testid="stMetric"] {background: rgba(128,128,128,.07); border: 1px solid rgba(128,128,128,.22);
        padding: 12px 16px; border-radius: 10px;}
    </style>""",
    unsafe_allow_html=True,
)


# ── artifacts ─────────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Preparing model artifacts…")
def get_bundle():
    if not inference.artifacts_compatible():
        from finsight import train
        train.run(fast=True)          # rebuild under this environment's scikit-learn version
    return inference.load_bundle(), inference.load_metrics()


@st.cache_data
def read_artifact(name: str) -> pd.DataFrame:
    return pd.read_csv(C.ARTIFACTS / name)


bundle, M = get_bundle()
scored = read_artifact("test_scored.csv")
shap_df = read_artifact("test_shap.csv")
y, p = scored[C.TARGET].to_numpy(), scored["proba"].to_numpy()
T = M["thresholds"]

# ── currency (all economics are computed in USD internally, displayed in the chosen currency) ──
with st.sidebar:
    st.header("Display currency")
    cur = st.radio("Currency", ["INR (₹)", "USD ($)"], horizontal=True)
    FX = st.number_input("₹ per $1", 50.0, 150.0, 85.0, 0.5, disabled=cur.startswith("USD")) if cur.startswith("INR") else 1.0
    st.caption("Amounts in the source data are in US dollars; the conversion rate is an editable assumption.")
SYM = "₹" if cur.startswith("INR") else "$"


def _indian_group(n: int) -> str:
    s_ = str(n)
    if len(s_) <= 3:
        return s_
    head, tail = s_[:-3], s_[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return ",".join(parts + [tail])


def money(usd: float, signed: bool = False) -> str:
    """Format a USD amount in the selected currency (₹ uses lakh/crore grouping)."""
    v = usd * FX
    r = int(round(abs(v)))
    body = _indian_group(r) if SYM == "₹" else f"{r:,}"
    sign = "-" if v < -0.5 else ("+" if signed and v > 0.5 else "")
    return f"{sign}{SYM}{body}"


st.title("FinSight · Credit-Card Churn Intelligence")
st.caption("Explainable, cost-aware churn prediction on 10,127 bank credit-card customers · "
           f"{M['selected_model']} · calibrated probabilities · evaluated on a {M['split']['test']:,}-customer holdout")

about_tab, *tabs = st.tabs(["About the project", "Overview", "Customer drivers", "Model lab", "Explainability",
                            "Business impact", "Segments & fairness", "Score customers"])

# ── 0 · About ─────────────────────────────────────────────────────────────────────────────────
with about_tab:
    dq, opn, bz = M["data_quality"], M["operating_points"]["net_value_optimal"], M["business"]
    strat_ = {r["Strategy"]: r["Net value"] for r in bz["strategies"]}
    st.header("Why this project exists")
    st.markdown(
        f"""
Credit-card issuers lose revenue every time a customer quietly stops using, or closes, their card. In this
dataset **{dq['churn_rate']:.1%} of {dq['rows']:,} customers churned**. Winning a new customer typically costs far more than
keeping an existing one, so the valuable question is not *"who left?"* but ***"who is about to leave, and is it
worth spending money to stop them?"***

Most churn projects stop at a model score. FinSight goes the whole way: **predict → explain → decide → check fairness.**
"""
    )

    c1, c2, c3 = st.columns(3)
    c1.markdown("##### 1 · Predict\nA calibrated gradient-boosting model gives each customer a churn probability, "
                f"validated on {M['split']['test']:,} held-out customers (ROC-AUC **{M['test']['roc_auc']:.3f}**).")
    c2.markdown("##### 2 · Explain\nSHAP shows *why* a customer is flagged (falling transaction counts, shrinking "
                "balances, more service contacts), so retention teams can act on a reason, not just a score.")
    c3.markdown("##### 3 · Decide\nProbabilities are converted into money: who to contact, at what threshold, and "
                "what a campaign is worth compared with doing nothing or contacting everyone.")

    st.subheader("The business problem in numbers")
    b = st.columns(3)
    b[0].metric("Contact everyone", money(strat_['Contact everyone']), "offers wasted on loyal customers", delta_color="off")
    b[1].metric("Do nothing", money(0), "churners walk away", delta_color="off")
    b[2].metric("Use the model", money(strat_['FinSight model'], signed=True), f"reaches {opn['recall']:.0%} of churners", delta_color="off")
    st.caption("Per holdout set, under simulated unit economics that you can change in the Business impact tab.")

    st.subheader("How to read this dashboard")
    st.markdown(
        """
| Tab | Question it answers |
|---|---|
| **Overview** | How good is the model, and what is it worth? |
| **Customer drivers** | What separates customers who leave from those who stay (with effect sizes, not just p-values)? |
| **Model lab** | Which algorithm wins, and can its probabilities be trusted (ROC, PR, calibration)? |
| **Explainability** | How does each feature push a customer's risk up or down? |
| **Business impact** | Whom should we contact, and what is the net value at each threshold? |
| **Segments & fairness** | Which customer groups behave differently, and does the model treat groups consistently? |
| **Score customers** | What is *this* customer's risk and why? Upload a CSV to score many at once. |
"""
    )

    st.subheader("What was done to keep it rigorous")
    st.markdown(
        f"""
- **Leakage removed.** The source file includes pre-computed classifier columns that alone reach ROC-AUC
  {dq.get('leakage_auc_if_used', float('nan')):.2f}. They would make any model look perfect, so they were dropped.
- **Clean evaluation.** Tuning, calibration and the decision threshold use training data only; the test set is scored once.
- **Right metric for imbalance.** Only {dq['churn_rate']:.0%} of customers churn, so accuracy is misleading; models are compared on PR-AUC.
- **Responsible modelling.** Gender is excluded from the model and used only to audit for unequal treatment.
"""
    )

    st.subheader("Limitations")
    st.warning(
        "The public dataset is unusually easy to separate: its activity features cover a window that, for churned "
        "customers, includes the run-up to leaving. In production, features should come from a snapshot taken *before* "
        "the prediction window, so treat these scores as an upper bound. The dollar values are simulated assumptions, "
        "not data from a bank."
    )
    st.caption("Data: BankChurners (Kaggle) · Stack: Python, scikit-learn, LightGBM, SHAP, Plotly, Streamlit")

# ── 1 · Overview ──────────────────────────────────────────────────────────────────────────────
with tabs[0]:
    t = M["test"]
    c = st.columns(4)
    c[0].metric("ROC-AUC (holdout)", f"{t['roc_auc']:.3f}",
                f"95% CI {t['roc_auc_ci95'][0]:.3f}–{t['roc_auc_ci95'][1]:.3f}", delta_color="off")
    c[1].metric("PR-AUC (holdout)", f"{t['pr_auc']:.3f}",
                f"95% CI {t['pr_auc_ci95'][0]:.3f}–{t['pr_auc_ci95'][1]:.3f}", delta_color="off")
    op = M["operating_points"]["net_value_optimal"]
    c[2].metric("Churners caught", f"{op['recall']:.0%}", f"at threshold {op['threshold']:.2f}", delta_color="off")
    c[3].metric("Precision of alerts", f"{op['precision']:.0%}", "contacted who truly churn", delta_color="off")

    st.subheader("What the model is worth")
    strat = pd.DataFrame(M["business"]["strategies"])
    strat = strat.assign(**{"Net value": strat["Net value"] * FX})
    fig = px.bar(strat, x="Strategy", y="Net value", text=strat["Net value"].map(lambda v: money(v / FX)),
                 color="Strategy", color_discrete_map={"FinSight model": BLUE, "Do nothing": GREY,
                                                         "Contact everyone": ROSE, "Random (same budget)": "#fda4af"})
    fig.update_layout(showlegend=False, yaxis_title=f"Net value on holdout ({SYM})", xaxis_title=None, height=360)
    st.plotly_chart(fig, width="stretch")
    a = M["business"]["assumptions"]
    st.caption(f"Simulated economics (adjust them in **Business impact**): {a['horizon_years']:.0f}-year horizon, "
               f"{money(a['offer_cost'])} per retention offer, {a['save_rate']:.0%} save rate. "
               "These are assumptions, not facts from the dataset.")

    left, right = st.columns(2)
    with left:
        st.subheader("Why this is trustworthy")
        dq = M["data_quality"]
        st.markdown(
            f"- **Leakage removed:** the source file ships {len(dq['leakage_columns_removed'])} pre-computed classifier "
            f"columns that alone score ROC-AUC **{dq.get('leakage_auc_if_used', float('nan')):.2f}**; they were dropped.\n"
            "- **Single-touch test set:** model selection, tuning and thresholds use training data only (5-fold CV).\n"
            "- **Calibrated** probabilities, so \"23% risk\" can be used in expected-value maths.\n"
            "- **Gender excluded** from the model and audited for disparity instead."
        )
    with right:
        st.subheader("Top churn drivers (SHAP)")
        g = read_artifact("shap_global.csv").head(8).iloc[::-1]
        f = px.bar(g, x="mean_abs_shap", y="Feature", orientation="h", color_discrete_sequence=[BLUE])
        f.update_layout(height=300, xaxis_title="mean |SHAP| (log-odds)", yaxis_title=None, margin=dict(t=10))
        st.plotly_chart(f, width="stretch")

# ── 2 · Customer drivers ──────────────────────────────────────────────────────────────────────
with tabs[1]:
    st.subheader("Which attributes separate churners from loyal customers?")
    st.caption("With ~10k rows nearly everything is 'significant', so the table ranks by **effect size** "
               "and shows Benjamini–Hochberg-adjusted q-values across all tests.")
    stt = read_artifact("stats_tests.csv")
    show = stt[["Feature", "Test", "Effect Metric", "Effect Size", "Magnitude", "q_value_BH", "Significant (q<0.05)"]].copy()
    st.dataframe(show.style.format({"Effect Size": "{:+.3f}", "q_value_BH": "{:.1e}"}),
                 width="stretch", hide_index=True, height=330)

    c1, c2 = st.columns(2)
    full = pd.concat([scored[[*C.MODEL_FEATURES, "Gender", C.TARGET]]], ignore_index=True)
    with c1:
        num_f = st.selectbox("Numeric feature", stt[stt["Effect Metric"] == "Cohen's d"]["Feature"].tolist())
        fig = px.histogram(full.assign(Status=full[C.TARGET].map({0: "Retained", 1: "Churned"})), x=num_f,
                           color="Status", barmode="overlay", opacity=.65, nbins=35, histnorm="probability density",
                           color_discrete_map={"Retained": BLUE, "Churned": ROSE})
        fig.update_layout(height=340, yaxis_title="density")
        st.plotly_chart(fig, width="stretch")
    with c2:
        cat_f = st.selectbox("Categorical feature", C.CATEGORICAL_FEATURES + ["Gender"])
        order = C.INCOME_ORDER if cat_f == "Income_Category" else None
        rate = full.groupby(cat_f)[C.TARGET].agg(["mean", "size"]).reset_index()
        if order:
            rate[cat_f] = pd.Categorical(rate[cat_f], order, ordered=True)
            rate = rate.sort_values(cat_f)
        fig = px.bar(rate, x=cat_f, y="mean", text=rate["mean"].map("{:.1%}".format), color_discrete_sequence=[BLUE])
        fig.add_hline(y=full[C.TARGET].mean(), line_dash="dot", line_color=ROSE, annotation_text="overall")
        fig.update_layout(height=340, yaxis_title="churn rate", yaxis_tickformat=".0%")
        st.plotly_chart(fig, width="stretch")

# ── 3 · Model lab ─────────────────────────────────────────────────────────────────────────────
with tabs[2]:
    st.subheader("Model benchmark (5-fold stratified CV, training data only)")
    cv = read_artifact("cv_results.csv")
    fig = go.Figure()
    for metric, name, color in [("pr_auc", "PR-AUC", BLUE), ("roc_auc", "ROC-AUC", GREY)]:
        fig.add_bar(x=cv["Model"], y=cv[f"{metric}_mean"], name=name, marker_color=color,
                    error_y=dict(type="data", array=cv[f"{metric}_std"]))
    fig.update_layout(barmode="group", height=340, yaxis_range=[0.4, 1.0], yaxis_title="score (mean ± std)")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(cv.round(4), width="stretch", hide_index=True)

    st.subheader("Holdout diagnostics")
    thr = st.slider("Decision threshold", 0.02, 0.95, float(round(T["net_value"], 2)), 0.01)
    c1, c2, c3 = st.columns(3)
    fpr, tpr, _ = roc_curve(y, p)
    f = go.Figure([go.Scatter(x=fpr, y=tpr, line=dict(color=BLUE, width=3), name="model"),
                   go.Scatter(x=[0, 1], y=[0, 1], line=dict(color=GREY, dash="dot"), name="chance")])
    f.update_layout(title="ROC curve", height=320, xaxis_title="FPR", yaxis_title="TPR", showlegend=False)
    c1.plotly_chart(f, width="stretch")
    pr, rc, _ = precision_recall_curve(y, p)
    f = go.Figure([go.Scatter(x=rc, y=pr, line=dict(color=BLUE, width=3)),
                   go.Scatter(x=[0, 1], y=[y.mean()] * 2, line=dict(color=GREY, dash="dot"))])
    f.update_layout(title="Precision–Recall curve", height=320, xaxis_title="recall", yaxis_title="precision", showlegend=False)
    c2.plotly_chart(f, width="stretch")
    frac_pos, mean_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
    f = go.Figure([go.Scatter(x=mean_pred, y=frac_pos, mode="lines+markers", line=dict(color=BLUE, width=3)),
                   go.Scatter(x=[0, 1], y=[0, 1], line=dict(color=GREY, dash="dot"))])
    f.update_layout(title=f"Calibration (ECE {M['test']['calibrated']['ece']:.3f})", height=320,
                    xaxis_title="predicted", yaxis_title="observed", showlegend=False)
    c3.plotly_chart(f, width="stretch")

    cm = confusion_matrix(y, p >= thr)
    f = px.imshow(cm, text_auto=True, x=["Predicted retained", "Predicted churn"], y=["Actually retained", "Actually churned"],
                  color_continuous_scale="Blues", aspect="auto")
    f.update_layout(height=300, coloraxis_showscale=False, title=f"Confusion matrix at threshold {thr:.2f}")
    st.plotly_chart(f, width="stretch")

    ab = M["ablation_roc_auc"]
    st.markdown(
        "**Ablations (holdout ROC-AUC)** — "
        f"all features: `{ab['all_features']:.4f}` · without engineered features: `{ab['without_engineered_features']:.4f}` · "
        f"with Gender added: `{ab['with_gender_added']:.4f}`. "
        "Engineered features and Gender add almost no accuracy, so the model keeps the engineered ratios for "
        "interpretability and leaves Gender out."
    )

# ── 4 · Explainability ────────────────────────────────────────────────────────────────────────
with tabs[3]:
    st.subheader("How features push churn risk up or down")
    st.caption("SHAP values are in log-odds on the holdout set; one-hot levels are merged per original feature.")
    imp = shap_df.abs().mean().sort_values(ascending=False)
    feat = st.selectbox("Feature", imp.index.tolist(), index=0)
    dep = pd.DataFrame({"value": scored[feat], "shap": shap_df[feat], "churned": scored[C.TARGET].map({0: "Retained", 1: "Churned"})})
    if feat in C.CATEGORICAL_FEATURES:
        f = px.box(dep, x="value", y="shap", color_discrete_sequence=[BLUE])
    else:
        f = px.scatter(dep, x="value", y="shap", color="churned", opacity=.55,
                       color_discrete_map={"Retained": BLUE, "Churned": ROSE})
    f.add_hline(y=0, line_color=GREY, line_dash="dot")
    f.update_layout(height=420, xaxis_title=feat, yaxis_title="SHAP value (log-odds toward churn)")
    st.plotly_chart(f, width="stretch")
    st.info("Reading it: dots above zero raise predicted churn risk. Low transaction counts and a falling Q4-vs-Q1 "
            "activity trend are the strongest warning signs. SHAP credit is shared between correlated features "
            "(e.g. transaction count, amount and ticket size), so read the group together rather than one bar alone.")

# ── 5 · Business impact ───────────────────────────────────────────────────────────────────────
with tabs[4]:
    st.subheader("Turn probabilities into a campaign decision")
    d = M["business"]["assumptions"]
    c = st.columns(5)
    A = business.BusinessAssumptions(
        interchange_rate=c[0].number_input("Interchange rate", 0.0, 0.05, d["interchange_rate"], 0.001, format="%.3f"),
        revolving_yield=c[1].number_input("Revolving yield", 0.0, 0.40, d["revolving_yield"], 0.01),
        horizon_years=c[2].number_input("Horizon (yrs)", 0.5, 10.0, d["horizon_years"], 0.5),
        offer_cost=c[3].number_input(f"Offer cost ({SYM})", 0.0, 500.0 * FX, d["offer_cost"] * FX, 5.0 * FX) / FX,
        save_rate=c[4].number_input("Save rate", 0.01, 1.0, d["save_rate"], 0.05),
    )
    value = business.customer_value(scored, A)
    sweep = business.threshold_sweep(y, p, value, A)
    best_t = business.best_threshold(sweep)
    be = A.offer_cost / max(A.save_rate * value[y == 1].mean(), 1e-9)
    chosen = st.slider("Contact customers with churn probability ≥", 0.02, 0.95, float(best_t), 0.01)
    res = business.campaign_outcome(y, p, value, chosen, A)

    m = st.columns(4)
    m[0].metric("Net value", money(res["net_value"]))
    m[1].metric("Customers contacted", f"{res['contacted']:,}", f"{res['contacted'] / len(y):.0%} of base", delta_color="off")
    m[2].metric("Churners reached", f"{res['recall']:.0%}", f"{res['churners_caught']} of {res['churners_total']}", delta_color="off")
    m[3].metric("Alert precision", f"{res['precision']:.0%}")

    f = go.Figure()
    f.add_scatter(x=sweep["threshold"], y=sweep["net_value"] * FX, line=dict(color=BLUE, width=3), name="net value")
    f.add_vline(x=best_t, line_dash="dot", line_color=ROSE, annotation_text=f"optimum {best_t:.2f}")
    f.add_vline(x=chosen, line_color=GREY)
    f.update_layout(height=340, xaxis_title="threshold", yaxis_title=f"net value ({SYM})")
    st.plotly_chart(f, width="stretch")
    st.caption(f"Break-even rule of thumb: contact anyone whose churn probability exceeds ≈ {be:.0%} "
               "(offer cost ÷ expected recovered value).")

    cA, cB = st.columns(2)
    strat = business.strategy_comparison(y, p, value, chosen, A)
    cA.plotly_chart(px.bar(strat.assign(**{"Net value": strat["Net value"] * FX}), x="Strategy", y="Net value", color_discrete_sequence=[BLUE]).update_layout(
        height=320, xaxis_title=None, title=f"Strategy comparison ({SYM})"), width="stretch")
    lift = business.decile_lift(y, p)
    f = go.Figure([go.Bar(x=lift["Decile"], y=lift["Lift"], marker_color=BLUE, name="lift")])
    f.update_layout(height=320, title="Lift by risk decile (1 = riskiest)", xaxis_title="decile", yaxis_title="× average churn rate")
    cB.plotly_chart(f, width="stretch")
    st.caption(f"Top 2 deciles capture **{lift['Cumulative capture'].iloc[1]:.0%}** of all churners.")

# ── 6 · Segments & fairness ───────────────────────────────────────────────────────────────────
with tabs[5]:
    st.subheader("Behavioural segments (unsupervised; churn label not used)")
    prof = read_artifact("segment_profile.csv")
    pts = read_artifact("segment_points.csv")
    c1, c2 = st.columns([3, 2])
    c1.plotly_chart(px.scatter(pts, x="PC1", y="PC2", color="Segment", opacity=.6).update_layout(height=380),
                    width="stretch")
    c2.plotly_chart(px.bar(prof, x="Churn_rate", y="Segment", orientation="h", color_discrete_sequence=[ROSE],
                           text=prof["Churn_rate"].map("{:.1%}".format)).update_layout(
        height=380, xaxis_tickformat=".0%", yaxis_title=None, xaxis_title="churn rate"), width="stretch")
    st.dataframe(prof.style.format({"Churn_rate": "{:.1%}", "Share": "{:.0%}", "Avg_Trans_Amt": "{:,.0f}",
                                    "Avg_Credit_Limit": "{:,.0f}", "Avg_Revolving_Bal": "{:,.0f}",
                                    "Avg_Tenure_Months": "{:.0f}", "Avg_Trans_Ct": "{:.0f}", "Avg_Products": "{:.1f}"}),
                 width="stretch", hide_index=True)
    sil = M["segmentation"]["silhouette_by_k"]
    st.caption(f"k = {M['segmentation']['chosen_k']} chosen by silhouette ({max(sil.values()):.2f}). That is modest "
               "cluster separation, so treat segments as a descriptive lens, not hard boundaries.")

    st.divider()
    st.subheader("Fairness audit at the net-value threshold")
    fair = read_artifact("fairness.csv")
    st.dataframe(fair.style.format({c: "{:.1%}" for c in fair.columns if c not in ("Attribute", "Group", "n")}),
                 width="stretch", hide_index=True)
    for s in M["fairness_summary"]:
        ex = f" (excluded n<50: {', '.join(s['groups_excluded_small_n'])})" if s["groups_excluded_small_n"] else ""
        st.markdown(f"- **{s['attribute']}**: max gap in flag rate {s['flagged_rate_gap']:.1%}, "
                    f"recall {s['recall_gap']:.1%}, false-positive rate {s['fpr_gap']:.1%}{ex}")
    st.caption("Small groups have wide uncertainty; this is a monitoring aid, not a legal fairness certification.")

# ── 7 · Score customers ───────────────────────────────────────────────────────────────────────
with tabs[6]:
    ref = bundle["feature_reference"]
    st.subheader("Single customer what-if")
    with st.form("customer"):
        cols = st.columns(3)
        vals = {}
        for i, f_ in enumerate(C.NUMERIC_RAW):
            lo, med, hi = ref["numeric"][f_]
            is_int = float(lo).is_integer() and float(hi).is_integer() and f_ not in ("Credit_Limit",) \
                and "Ratio" not in f_ and "Chng" not in f_
            with cols[i % 3]:
                if is_int:
                    vals[f_] = st.number_input(f_.replace("_", " "), int(lo), int(hi), int(round(med)))
                else:
                    vals[f_] = st.number_input(f_.replace("_", " "), float(lo), float(hi), float(med))
        for i, f_ in enumerate(C.CATEGORICAL_FEATURES):
            with cols[i % 3]:
                opts = ref["categorical"][f_]
                vals[f_] = st.selectbox(f_.replace("_", " "), opts, index=opts.index("Unknown") if "Unknown" in opts and f_ != "Card_Category" else 0)
        go_btn = st.form_submit_button("Score customer", type="primary")

    if go_btn:
        row = inference.prepare_frame(pd.DataFrame([vals]))
        prob = float(inference.score(bundle, row)[0])
        A0 = business.BusinessAssumptions(**bundle["assumptions"])
        val = float(business.customer_value(row, A0).iloc[0])
        ev = prob * A0.save_rate * val - A0.offer_cost
        seg = bundle["segment_names"][int(bundle["segmenter"].predict(row[C.SEGMENT_FEATURES])[0])]
        m = st.columns(4)
        m[0].metric("Churn probability", f"{prob:.1%}")
        m[1].metric("Risk tier", inference.risk_tier(prob, bundle["thresholds"]))
        m[2].metric("Value at stake", money(val))
        m[3].metric("Expected net of outreach", money(ev), "contact" if ev > 0 else "hold", delta_color="normal" if ev > 0 else "inverse")
        st.caption(f"Segment: {seg}")
        contrib, base = explain.local_explanation(bundle["explain_pipeline"], row[bundle["features"]], top_k=8)
        contrib = contrib.iloc[::-1]
        f = go.Figure(go.Bar(x=contrib["shap"], y=[f"{a} = {b:.4g}" if isinstance(b, (int, float, np.number)) else f"{a} = {b}"
                                                   for a, b in zip(contrib["Feature"], contrib["Value"])],
                             orientation="h", marker_color=[ROSE if v > 0 else BLUE for v in contrib["shap"]]))
        f.update_layout(height=360, title="Why this score (red raises risk, blue lowers it)", xaxis_title="SHAP (log-odds)")
        st.plotly_chart(f, width="stretch")

    st.divider()
    st.subheader("Batch scoring")
    st.caption("Upload a CSV in the original BankChurners format (columns such as Customer_Age, Total_Trans_Ct, Income_Category …).")
    up = st.file_uploader("CSV file", type=["csv"])
    if up is not None:
        try:
            raw = pd.read_csv(up)
            frame = inference.prepare_frame(raw)
            frame["churn_probability"] = inference.score(bundle, frame)
            frame["risk_tier"] = frame["churn_probability"].map(lambda v: inference.risk_tier(v, bundle["thresholds"]))
            keep = [c for c in ("CLIENTNUM",) if c in raw.columns]
            out = pd.concat([raw[keep], frame[["churn_probability", "risk_tier"]]], axis=1) if keep else \
                frame[["churn_probability", "risk_tier"]]
            st.write(f"Scored **{len(out):,}** customers — {int((out['risk_tier'] == 'High').sum()):,} high risk.")
            st.dataframe(out.sort_values("churn_probability", ascending=False).head(200), width="stretch", hide_index=True)
            st.download_button("Download scored CSV", out.to_csv(index=False), "finsight_scored.csv", "text/csv")
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not score this file: {e}")
