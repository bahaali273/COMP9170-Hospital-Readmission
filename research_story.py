"""Unified research-story sections for COMP 9170 Streamlit dashboard.

Read-only reporting. No model training, prediction modification, or remote downloads.
Content follows the team README and its stated limitations.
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


def _plot(path, caption, width=660):
    if path.is_file():
        st.image(str(path), width=width)
        st.caption(caption)
    else:
        st.caption(f"Figure not found in deployment: {path.name}")


def overview(root):
    st.header("Overview · One research project")
    st.caption("BCIT COMP 9170  |  Historical US diabetes encounters  |  Research prototype")
    st.markdown("### Main research question")
    st.info("How do traditional and advanced machine learning methods compare when predicting 30-day hospital readmission?")
    st.caption("The original research question sets the overall objective. The three focused questions test performance, reliability, and Canadian context.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Patients", "69,970")
    c2.metric("Test encounters", "13,994")
    c3.metric("Readmission rate", "8.97%")
    c4.metric("RF features", "133")
    st.divider()
    for label, title, question, outcome in [
        ("RQ1", "Predictive performance & explainability", "Which of five ML models best identifies readmission, and which features shape its predictions?", "Models · PR-AUC · Bootstrap · SHAP"),
        ("RQ2", "Probability calibration", "Are predicted probabilities reliable, and can sigmoid/isotonic calibration improve them?", "Brier · ECE · Reliability diagram"),
        ("RQ3", "Canadian context", "How would model precision change at the published CIHI readmission base rates?", "CIHI benchmarks · Scenario assumptions"),
    ]:
        with st.container(border=True):
            st.markdown(f"**{label} · {title}**")
            st.write(question)
            st.caption(outcome)
    st.divider()
    st.subheader("Data & evaluation design")
    left, right = st.columns(2)
    with left:
        st.markdown("**Data source** — UCI Diabetes 130-US Hospitals (1999–2008).")
        st.markdown("**Target** — all-cause readmission within 30 days (`readmitted == '<30'`), not necessarily unplanned or diabetes-specific.")
        st.markdown("**Cohort** — one encounter per patient, selected by first encountered ID, not confirmed chronologically earliest. Death/hospice exclusions; 69,970 patients retained.")
    with right:
        st.markdown("**Test** — 13,994 held-out patient records; positive rate 8.97%.")
        st.markdown("**Primary metric** — PR-AUC, supported by ROC-AUC, precision, recall and F1.")
        st.markdown("**Cautions** — historical US population; internal evaluation; preprocessing and threshold selection must avoid test leakage. See notebooks for exact protocol.")
    st.warning("All results are research-only. CIHI uses different populations and an urgent-readmission indicator; it is not patient-level validation of the US model.")


def rq1_evidence(root):
    """Supplement existing model-comparison and SHAP content, without replacing it."""
    root = Path(root)
    st.caption("RQ1 · Model discrimination, explainability and uncertainty")
    with st.expander("Five-model bootstrap comparison (reproduced experiment)", expanded=False):
        p = root / "results" / "paired_bootstrap_models.csv"
        if p.is_file():
            df = pd.read_csv(p)
            st.caption("Source: results/paired_bootstrap_models.csv")
        else:
            df = pd.DataFrame(MODEL_ROWS, columns=["Model", "PR-AUC", "95% CI lower", "95% CI upper"])
            st.caption("Source: five-model bootstrap notebook output; export its CSV to results/ for full reproducibility.")
        st.dataframe(df.round(4), hide_index=True, use_container_width=True)
        st.caption("Confidence intervals overlap. Differences in PR-AUC among leading models are small; no superiority claim follows solely from point estimates.")
        _plot(root / "results" / "rf_bootstrap_confidence_intervals.png",
              "Serialized Random Forest; 1,000 paired test-record bootstrap resamples; percentile 95% intervals.", 600)
    st.caption("Reproduction note: the older comparison CSV gives RF PR-AUC 0.1568 / ROC-AUC 0.6477, while the serialized RF yields 0.1558 / 0.6455. These are not interchangeable experimental runs.")


def calibration(root):
    root = Path(root)
    st.header("RQ2 · Probability calibration")
    st.markdown("**Question:** Are the model's predicted readmission probabilities reliable, and can post-hoc calibration improve them?")
    a, b, c = st.columns(3)
    a.metric("Uncalibrated RF · mean score", "26.5%")
    b.metric("Observed readmission frequency", "8.97%")
    c.metric("Sigmoid calibrated · mean", "≈8.9%")
    st.markdown("**Key insight:** probability reliability can improve even when discrimination (PR-AUC/ROC-AUC) does not.")
    csv_paths = [root / "results" / "calibration_metrics.csv", root / "Calibration_Analysis" / "calibration_metrics.csv"]
    path = next((p for p in csv_paths if p.is_file()), None)
    if path:
        df = pd.read_csv(path)
        if "Unnamed: 0" in df.columns:
            df = df.rename(columns={"Unnamed: 0": "Variant"})
        cols = [x for x in ["Variant", "Brier", "LogLoss", "ECE", "PR_AUC", "ROC_AUC", "Precision", "Recall"] if x in df.columns]
        if cols:
            st.dataframe(df[cols].round(4), hide_index=True, use_container_width=True)
    else:
        st.info("Upload calibration_metrics.csv to results/ to display the original experiment table.")
    _plot(root / "results" / "reliability_diagram.png",
          "Baseline vs sigmoid and isotonic calibration; held-out US test cohort (not Canadian validation).")
    with st.expander("How to interpret this result"):
        st.write("The original Random Forest mean probability (~0.265) is much higher than observed readmission (~0.090). Sigmoid calibration lowers Brier score (0.1134 to ~0.0796) and ECE (0.1756 to ~0.0054) in the reported experiment. ROC-AUC remains ~0.6455.")
        st.write("The calibrator was fitted using validation records and evaluated on held-out test records; the saved model's training/validation provenance must be maintained. Calibration cannot establish causal importance or clinical readiness.")


def cihi(root):
    root = Path(root)
    st.header("RQ3 · Canadian readmission context")
    st.markdown("**Question:** Under the published Canadian base rates, how would expected precision change **if** the model's sensitivity and specificity stayed fixed?")
    st.caption("CIHI 2024–25 risk-adjusted *urgent* readmission indicators, from the team's reported aggregate tables. Not equivalent to the UCI all-cause label.")
    rates = pd.DataFrame([
        {"Population": "Canada · all patients", "CIHI readmission (%)": 9.4},
        {"Population": "Fraser Health · all", "CIHI readmission (%)": 9.9},
        {"Population": "Canada · medical", "CIHI readmission (%)": 13.9},
        {"Population": "Fraser Health · medical", "CIHI readmission (%)": 14.8},
    ])
    left, right = st.columns(2)
    with left:
        st.subheader("Published base rates")
        st.bar_chart(rates.set_index("Population"), horizontal=True)
    with right:
        st.subheader("Conditional precision scenario")
        scenario = []
        for name, prevalence in [("UCI · 8.97%", .0897)] + list(zip(rates["Population"], rates["CIHI readmission (%)"] / 100)):
            # These are README's rounded sensitivity/specificity scenario inputs, NOT validated Canadian performance.
            sensitivity, specificity = .37, .82
            precision = sensitivity * prevalence / (sensitivity * prevalence + (1 - specificity) * (1 - prevalence))
            scenario.append({"Population": name, "Illustrative precision (%)": round(100 * precision, 2)})
        st.bar_chart(pd.DataFrame(scenario).set_index("Population"), horizontal=True)
    st.warning("This is a mathematical **scenario**, not a Canadian model test. It assumes sensitivity 0.37 and specificity 0.82 remain unchanged; the assumption is unverified. Different time periods, case mix and outcome definitions prevent direct validation.")
    with st.expander("What the CIHI analysis does—and does not—show"):
        st.markdown("**Shows:** reported Canadian urgent readmission context and the base-rate effect on positive predictive value.\n\n**Does not show:** model performance on Canadian individual patients, a new fitted Canadian neural network, subgroup model fairness, or external validation.")
        st.markdown("For full data provenance and calculations see the repository's `CIHI_Benchmark/` and project README.")


def demo_intro():
    st.caption("Live Demo · Frozen Random Forest · Research only")
    st.info("The prediction tab uses the saved RF model. Prepared 133-feature CSV inference is reproducible; manual form preprocessing has not been independently verified against the original training pipeline. No identifiable patient data.")
