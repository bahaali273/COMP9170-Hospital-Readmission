"""Presentation-focused, read-only research sections for BCIT COMP 9170.

All numerical results represent the project team's reported experiments.
The original US cohort and public CIHI aggregate indicators are NOT equivalent.
No models are trained or predictions modified in this module.
"""
from pathlib import Path
import pandas as pd
import streamlit as st

MODEL_ROWS = [
    ("XGBoost", 0.1608, 0.1458, 0.1778),
    ("Regularized MLP", 0.1579, 0.1443, 0.1746),
    ("Random Forest", 0.1558, 0.1434, 0.1707),
    ("Logistic Regression", 0.1493, 0.1369, 0.1646),
    ("GraphSAGE", 0.1409, 0.1293, 0.1562),
]


def _image(root, filename, caption, width=820):
    path = Path(root) / "results" / filename
    if path.is_file():
        st.image(str(path), width=width)
        st.caption(caption)
    else:
        st.caption(f"Optional research figure not deployed: `{filename}`")


def overview(root):
    st.header("Research Overview & Objectives")
    st.caption("BCIT COMP 9170 · Historical US diabetes encounters · Research prototype")
    st.markdown("**Overarching research question**")
    st.info(
        "How do traditional and advanced machine learning methods compare "
        "when predicting 30-day hospital readmission?"
    )
    st.caption("One original research objective, investigated through three focused research questions.")

    a, b, c, d = st.columns(4)
    a.metric("Patients retained", "69,970")
    b.metric("Held-out test records", "13,994")
    c.metric("Positive outcome", "8.97%")
    d.metric("RF input features", "133")

    st.markdown("### Three focused research questions")
    cards = [
        ("RQ1 · Predictive Performance", "Which of five machine learning models identifies 30-day readmission, and which features influence predictions?", "MLP · GraphSAGE · PR-AUC · Bootstrap · SHAP"),
        ("RQ2 · Probability Calibration", "Are the predicted probabilities reliable, and can sigmoid or isotonic calibration improve them?", "Brier · Log loss · ECE · Reliability"),
        ("RQ3 · Canadian Context", "How would model precision change under published Canadian readmission base rates?", "CIHI benchmarks · Conditional scenarios"),
    ]
    cols = st.columns(3, gap="medium")
    for col, (title, question, methods) in zip(cols, cards):
        with col:
            with st.container(border=True):
                st.markdown(f"#### {title}")
                st.write(question)
                st.caption(methods)

    st.divider()
    st.subheader("Dataset & evaluation at a glance")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Source**")
        st.write("UCI Diabetes 130-US Hospitals (1999–2008).")
    with c2:
        st.markdown("**Outcome**")
        st.write("All-cause readmission within 30 days (`<30`); not necessarily unplanned or diabetes-specific.")
    with c3:
        st.markdown("**Primary measure**")
        st.write("PR-AUC; also ROC-AUC, precision, recall, F1, calibration and uncertainty.")
    with st.expander("Research design, exclusions & limitations", expanded=False):
        st.markdown(
            "**Cohort:** One encounter per patient (first encountered ID; chronological order not established); "
            "death/hospice discharges excluded; 69,970 records retained.\n\n"
            "**Splits:** Internal patient-level train/validation/test evaluation; consult the training notebooks "
            "for the exact feature-processing, threshold and split provenance.\n\n"
            "**Limits:** Historical US data and one-encounter selection restrict generalization. "
            "SHAP is explanatory rather than causal. CIHI reports a distinct urgent-readmission outcome."
        )
    st.warning(
        "CIHI supplies Canadian population-level context, **not external patient-level validation**. "
        "All results are research-only and not for clinical decisions."
    )


def rq1_evidence(root, load_comparison=None):
    root = Path(root)
    st.header("RQ1 · Model Performance & Explainability")
    st.markdown(
        "**Question:** How do traditional models, MLP and GraphSAGE compare in identifying "
        "patients readmitted within 30 days, and what drives predictions?"
    )
    st.caption("Main evaluation: held-out US test cohort (n = 13,994); prevalence = 8.97%.")

    st.subheader("Five-model PR-AUC comparison")
    path = root / "results" / "paired_bootstrap_models.csv"
    # Reported five-model bootstrap numbers, independent from the older comparison CSV.
    data = pd.DataFrame(MODEL_ROWS, columns=["Model", "PR-AUC", "CI lower", "CI upper"])
    if path.is_file():
        st.caption("Reproduced point estimates below; see `results/paired_bootstrap_models.csv` for the exported analysis.")
    a, b, c = st.columns(3)
    a.metric("Highest observed PR-AUC", "0.1608", "XGBoost")
    b.metric("Random Forest PR-AUC", "0.1558")
    c.metric("No-readmission baseline", "8.97%", help="Approximate PR-AUC for a prevalence-only random baseline")

    # Bar chart and summary table come from the same experimental result set.
    graph, table = st.columns([1.25, 1], gap="large")
    with graph:
        st.bar_chart(data.set_index("Model")[["PR-AUC"]], horizontal=True, height=350)
    with table:
        st.markdown("**Point estimates and 95% bootstrap intervals**")
        display = data.copy()
        display["95% CI"] = display.apply(lambda r: f"{r['CI lower']:.4f}–{r['CI upper']:.4f}", axis=1)
        st.dataframe(display[["Model", "PR-AUC", "95% CI"]], hide_index=True, width="stretch", height=260)
        st.caption("Intervals overlap: model ranking by point estimate is not proof of superiority.")

    with st.expander("Detailed metrics from the earlier model-comparison run", expanded=False):
        st.caption(
            "This is a separate saved comparison output. The serialized Random Forest's "
            "PR-AUC/ROC-AUC (0.1558/0.6455) differ slightly from the earlier run "
            "(0.1568/0.6477). Do not mix the two as if identical."
        )
        if load_comparison is not None:
            try:
                old = load_comparison()
                st.dataframe(old, hide_index=True, width="stretch")
            except (OSError, ValueError, KeyError) as exc:
                st.warning(f"Earlier comparison CSV unavailable: {exc}")

    st.divider()
    st.subheader("Model performance uncertainty")
    st.markdown(
        "The serialized Random Forest was evaluated with **1,000 bootstrap resamples** "
        "of the held-out test records, keeping the classification threshold fixed at 0.33."
    )
    small, chart = st.columns([1, 2], gap="large")
    with small:
        p = root / "results" / "rf_bootstrap_metrics.csv"
        if p.is_file():
            df = pd.read_csv(p)
            if {"Metric", "Estimate", "CI 95% Lower", "CI 95% Upper"}.issubset(df.columns):
                df["95% CI"] = df.apply(
                    lambda row: f"{row['CI 95% Lower']:.4f}–{row['CI 95% Upper']:.4f}", axis=1
                )
                st.dataframe(df[["Metric", "Estimate", "95% CI"]], hide_index=True, width="stretch")
        else:
            st.caption("RF bootstrap CSV not found in deployment.")
    with chart:
        _image(root, "rf_bootstrap_confidence_intervals.png", "Random Forest metric estimates and 95% percentile bootstrap intervals.", width=770)

    st.divider()
    st.subheader("Explainability · SHAP")
    st.write(
        "Global SHAP analysis summarizes which features influence the Random Forest's outputs; "
        "a waterfall plot illustrates one held-out record. None of these establish causality."
    )
    view = st.radio(
        "Choose an explanation", ["Global feature importance", "Beeswarm", "One example patient"],
        horizontal=True, key="rq1_shap_view"
    )
    if view == "Global feature importance":
        _image(root, "shap_importance.png", "Mean absolute SHAP values across 100 held-out test records.", width=850)
    elif view == "Beeswarm":
        _image(root, "shap_beeswarm.png", "Direction and magnitude of feature contributions in the same 100 test records.", width=850)
    else:
        _image(root, "shap_waterfall_patient_1.png", "Example explanation for the first test record; score approximately 0.0983. Not the live demo patient.", width=850)


def calibration(root):
    root = Path(root)
    st.header("RQ2 · Probability Calibration")
    st.markdown(
        "**Question:** Are the model's predicted readmission probabilities reliable, "
        "and can post-hoc calibration improve their agreement with observed outcomes?"
    )
    a, b, c = st.columns(3)
    a.metric("Original RF · mean score", "26.5%")
    b.metric("Observed readmission frequency", "8.97%")
    c.metric("Sigmoid calibrated · mean", "≈8.9%")
    st.success(
        "**Main finding:** Sigmoid calibration improved reported Brier Score and ECE "
        "on the US held-out test cohort; ROC-AUC did not improve."
    )
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        st.subheader("Reliability diagram")
        _image(root, "reliability_diagram.png", "Baseline vs sigmoid and isotonic calibration; US test records only.", width=860)
    with right:
        st.subheader("Before vs after")
        data_paths = [root / "results" / "calibration_metrics.csv", root / "Calibration_Analysis" / "calibration_metrics.csv"]
        path = next((p for p in data_paths if p.is_file()), None)
        if path:
            metrics = pd.read_csv(path)
            if "Unnamed: 0" in metrics.columns:
                metrics = metrics.rename(columns={"Unnamed: 0": "Variant"})
            cols = [x for x in ["Variant", "Brier", "LogLoss", "ECE", "PR_AUC", "ROC_AUC"] if x in metrics.columns]
            if cols:
                st.dataframe(metrics[cols].round(4), hide_index=True, width="stretch")
        else:
            st.caption("Calibration results CSV is not deployed.")
        st.markdown("**Interpretation**")
        st.write("Raw RF mean score ≈26.5%, against ≈9% observed. Sigmoid calibration lowered Brier from 0.1134 to 0.0796 and ECE from 0.1756 to 0.0054.")
    with st.expander("Method and limitations", expanded=False):
        st.write(
            "A frozen Random Forest was calibrated on a held-out validation subset and evaluated "
            "on the test set, according to the calibration script. Thresholds were selected separately "
            "for each variant. Validate model/split provenance when reproducing the paper. "
            "Probability calibration is not the same as improved discrimination or clinical usefulness."
        )


def cihi(root):
    root = Path(root)
    st.header("RQ3 · Canadian Readmission Context")
    st.markdown(
        "**Question:** How would expected precision change at Canadian readmission base rates "
        "**if sensitivity and specificity remained fixed**?"
    )
    st.caption(
        "Published CIHI 2024–25 risk-adjusted urgent-readmission indicators (team's aggregate tables). "
        "They are not equivalent to the UCI all-cause outcome."
    )
    rate_rows = [
        ("Canada · all", 9.4), ("Fraser Health · all", 9.9),
        ("Canada · medical", 13.9), ("Fraser Health · medical", 14.8),
    ]
    rates = pd.DataFrame(rate_rows, columns=["Population", "Published rate (%)"])
    sensitivity, specificity = .37, .82
    def expected_precision(prevalence):
        return 100 * sensitivity * prevalence / (
            sensitivity * prevalence + (1 - specificity) * (1 - prevalence)
        )
    scenario = pd.DataFrame(
        [("UCI test (8.97%)", expected_precision(.0897))] +
        [(name, expected_precision(rate / 100)) for name, rate in rate_rows],
        columns=["Population", "Conditional precision (%)"]
    )
    a, b, c = st.columns(3)
    a.metric("Canada · medical", "13.9%")
    b.metric("Fraser Health · medical", "14.8%")
    c.metric("Illustrative medical precision", "≈25–26%")
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("CIHI published base rates")
        st.bar_chart(rates.set_index("Population"), horizontal=True, height=360)
        st.caption("Published urgent-readmission indicators, not model predictions.")
    with right:
        st.subheader("Conditional precision scenario")
        st.bar_chart(scenario.set_index("Population"), horizontal=True, height=360)
        st.caption("Hypothetical precision if sensitivity = 0.37 and specificity = 0.82 remain fixed.")
    st.warning(
        "**Not external validation.** This is a mathematical base-rate scenario, not a test of the US "
        "model on Canadian patient records. Differences in population, period and outcome prevent "
        "direct performance claims."
    )
    with st.expander("Interpretation and assumptions", expanded=False):
        st.markdown(
            "Changing prevalence changes positive predictive value even if sensitivity and "
            "specificity stay the same. That invariance is a hypothetical assumption, not verified "
            "here. For source tables and methodology see `CIHI_Benchmark/` in the repository."
        )


def demo_intro():
    st.caption("Live Demo · Frozen Random Forest · Research only")
    st.info(
        "Prepared 133-feature CSV inference uses the saved Random Forest. "
        "The manual patient form remains an unvalidated research demonstration; "
        "do not upload identifiable patient data."
    )
