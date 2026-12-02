"""COMP 9170: concise, evidence-labelled 10-minute presentation tab.

Add inside the existing `with tab_presentation:` block of app.py:
    from presentation_tab import render_presentation
    render_presentation(ROOT, load_comparison)

Only reads files and displays research findings. Does not change inference.
"""
from pathlib import Path
import pandas as pd
import streamlit as st


# Reproduced five-model run, captured in the supplied bootstrap.ipynb output.
# Prefer the exported paired_bootstrap_models.csv if it is present in results/.
REPRODUCED = pd.DataFrame([
    {"Model": "XGBoost", "PR-AUC": 0.1608, "PR-AUC CI low": 0.1458, "PR-AUC CI high": 0.1778, "ROC-AUC": 0.6429},
    {"Model": "Regularized MLP", "PR-AUC": 0.1579, "PR-AUC CI low": 0.1443, "PR-AUC CI high": 0.1746, "ROC-AUC": 0.6416},
    {"Model": "Random Forest", "PR-AUC": 0.1558, "PR-AUC CI low": 0.1434, "PR-AUC CI high": 0.1707, "ROC-AUC": 0.6455},
    {"Model": "Logistic Regression", "PR-AUC": 0.1493, "PR-AUC CI low": 0.1369, "PR-AUC CI high": 0.1646, "ROC-AUC": 0.6354},
    {"Model": "GraphSAGE", "PR-AUC": 0.1409, "PR-AUC CI low": 0.1293, "PR-AUC CI high": 0.1562, "ROC-AUC": 0.6166},
])


def _image(path: Path, caption: str, width: int = 660):
    if path.is_file():
        st.image(str(path), width=width)
        st.caption(caption)
        return True
    return False


def _confidence_table(root: Path):
    path = root / "results" / "paired_bootstrap_models.csv"
    if not path.exists():
        return REPRODUCED.copy(), "Reproduced five-model notebook output (CSV not present in this deployment)"
    df = pd.read_csv(path)
    return df, "Exported paired-bootstrap results from repository"


def _calibration_table(root: Path):
    for candidate in [root / "results" / "calibration_metrics.csv",
                      root / "Calibration_Analysis" / "calibration_metrics.csv"]:
        if candidate.exists():
            df = pd.read_csv(candidate)
            if "Unnamed: 0" in df.columns:
                df = df.rename(columns={"Unnamed: 0": "Variant"})
            return df
    return None


def _benchmark_plot():
    # Rates are READMEs published summary of CIHI 2024–25 indicators;
    # these are urgent readmission indicators, not the UCI target.
    rates = pd.DataFrame({
        "Cohort": ["Canada · all", "Fraser · all", "Canada · medical", "Fraser · medical"],
        "Readmission %": [9.4, 9.9, 13.9, 14.8],
    })
    st.bar_chart(rates.set_index("Cohort"), horizontal=True, x_label="Percent (%)")
    st.caption("CIHI 2024–25 risk-adjusted urgent-readmission indicators, as summarized in the team README. "
               "These are not equivalent to the UCI all-cause target.")


def _precision_scenarios():
    # Simple Bayes/precision formula under fixed sensitivity/specificity.
    sensitivity, specificity = 0.37, 0.82
    data = []
    for cohort, p in [("UCI cohort (8.97%)", 0.0897), ("Canada · all (9.4%)", 0.094),
                      ("Fraser · all (9.9%)", 0.099), ("Canada · medical (13.9%)", 0.139),
                      ("Fraser · medical (14.8%)", 0.148)]:
        ppv = sensitivity * p / (sensitivity * p + (1 - specificity) * (1 - p))
        data.append({"Scenario": cohort, "Estimated precision": ppv})
    d = pd.DataFrame(data)
    st.bar_chart(d.set_index("Scenario"), horizontal=True, x_label="Estimated precision")
    st.caption("Illustrative base-rate scenario only: assumes sensitivity 0.37 and specificity 0.82 stay constant. "
               "Not an external validation or a forecast of Canadian model performance.")


def render_presentation(root, load_comparison=None):
    """Render within the existing tab. No file writes, model loading, or network calls."""
    root = Path(root)
    st.title("Hospital Readmission · Research Findings")
    st.caption("BCIT COMP 9170  |  10-minute team presentation  |  historical US diabetes encounters")

    a, b, c, d = st.columns(4)
    a.metric("Study cohort", "69,970")
    b.metric("Held-out test", "13,994")
    c.metric("Readmissions", "8.97%")
    d.metric("Model families", "5")

    slides = ["01 · Questions", "02 · Data", "03 · Models", "04 · Calibration",
              "05 · Canada", "06 · Takeaways"]
    choice = st.radio("Presentation navigation", slides, horizontal=True, label_visibility="collapsed", key="comp9170_presentation_slide")
    st.divider()

    if choice == slides[0]:
        st.header("Three questions. One reproducible research study.")
        st.markdown("""
**RQ1 · Model comparison**  
How do five machine-learning approaches compare when identifying 30-day readmission?

**RQ2 · Probability reliability**  
Are model probabilities calibrated, and do sigmoid or isotonic methods improve them?

**RQ3 · Canadian context**  
How would precision change *mathematically* under the readmission base rates published by CIHI?
""")
        st.info("The third question is a base-rate benchmark—not evaluation on Canadian individual-patient data.")

    elif choice == slides[1]:
        st.header("Dataset & experimental design")
        x, y = st.columns([1.1, 1])
        with x:
            st.markdown("""
**Source:** UCI Diabetes 130-US Hospitals, 1999–2008.  
**Outcome:** all-cause return within 30 days (`readmitted == '<30'`).  
**Cohort:** one encounter per patient, retained by first encountered ID; not verified chronological first admission.  
**Exclusions:** death/hospice discharges, invalid gender records, and cohort-selection rules.  
**Predictors:** engineered structured encounter features; 133 inputs for the saved RF.
""")
        with y:
            st.markdown("""
**Evaluation rules**
- Split patients before model selection; fixed 13,994-row test set.
- Choose hyperparameters and thresholds without using test outcomes.
- Use PR-AUC as primary metric because positives are only ~9%.
- Interpret all results as *internal* validation.
""")
            st.caption("Patient-selection details and leakage safeguards should be cross-checked against the final cleaning and training notebooks.")

    elif choice == slides[2]:
        st.header("RQ1 · How do the models compare?")
        df, source = _confidence_table(root)
        st.caption(source)
        preferred = ["Model", "PR-AUC", "PR-AUC CI low", "PR-AUC CI high", "ROC-AUC"]
        if all(col in df.columns for col in preferred):
            st.dataframe(df[preferred].round(4), hide_index=True, width="stretch")
            st.bar_chart(df.set_index("Model")[["PR-AUC"]], horizontal=True)
        else:
            st.dataframe(df, hide_index=True, width="stretch")
        st.markdown("**Finding:** performance remains modest, and bootstrap intervals overlap among the leading models. "
                    "A small ranking difference alone is not proof that one is superior.")
        with st.expander("Important reproduction note"):
            st.write("The model-comparison CSV used by the existing dashboard reports RF PR-AUC 0.1568 "
                     "and ROC-AUC 0.6477. Re-evaluating the serialized Random Forest yields 0.1558 "
                     "and 0.6455. Do not silently combine these as if they came from one model run.")
        _image(root / "results" / "rf_bootstrap_confidence_intervals.png",
               "Random Forest: 1,000 bootstrap resamples and percentile 95% intervals", 600)

    elif choice == slides[3]:
        st.header("RQ2 · Do predicted probabilities mean what they say?")
        r1, r2, r3 = st.columns(3)
        r1.metric("Raw RF mean score", "26.5%")
        r2.metric("Actual readmission rate", "8.97%")
        r3.metric("Sigmoid mean score", "≈8.9%")
        tab = _calibration_table(root)
        if tab is not None:
            keep = [x for x in ["Variant", "Brier", "LogLoss", "ECE", "PR_AUC", "ROC_AUC"] if x in tab.columns]
            if keep:
                st.dataframe(tab[keep].round(4), hide_index=True, width="stretch")
        _image(root / "results" / "reliability_diagram.png",
               "Validation-fitted sigmoid and isotonic calibration compared with the baseline", 700)
        st.markdown("**Finding:** sigmoid improves Brier score and observed reliability without improving "
                    "ranking discrimination. Calibration does not make the model clinically validated.")

    elif choice == slides[4]:
        st.header("RQ3 · Canadian context: CIHI benchmarks")
        st.markdown("The team compared *published, aggregate* Canadian urgent-readmission indicators "
                    "with the prevalence in the US study cohort. They are not the same target.")
        col_l, col_r = st.columns(2)
        with col_l:
            st.subheader("Published readmission rates")
            _benchmark_plot()
        with col_r:
            st.subheader("Base-rate sensitivity analysis")
            _precision_scenarios()
        st.warning("No Canadian patient-level records were used to test the ML models. "
                   "Assuming constant sensitivity and specificity across cohorts is unverified.")
        with st.expander("Research interpretation"):
            st.markdown("Higher prevalence can increase positive predictive value, even with unchanged "
                        "sensitivity and specificity. That is a mathematical scenario, not evidence "
                        "that the model transports to Fraser Health or Canada.")

    elif choice == slides[5]:
        st.header("Conclusions · Limitations · Next steps")
        st.markdown("""
**Three takeaways**

1. Five modeling approaches have modest discrimination on an imbalanced historical test cohort; small differences require uncertainty analysis.
2. Probability calibration improves score reliability, not patient ranking.
3. CIHI indicators illustrate how the expected precision changes with prevalence; they do **not** validate the model in Canada.

**Limitations**  
Historical US inpatient diabetes cohort; nonchronological single-encounter selection; no contemporary or Canadian patient-level external validation; different CIHI outcome definitions; individual manual-input preprocessing is not independently validated.

**Next steps**  
Independent dataset evaluation only after outcome/predictor harmonization and authorized data access; more rigorous external calibration and subgroup analyses.
""")
        st.success("Live demo: switch to the existing Readmission Prediction tab for prepared-CSV or manual-input research demonstrations.")
        st.caption("Educational prototype. Do not upload identifiable patient records or use for patient care.")

    st.divider()
    st.caption("Presenter tip: use the six section selectors to navigate the full 10-minute presentation without scrolling through a long report.")
