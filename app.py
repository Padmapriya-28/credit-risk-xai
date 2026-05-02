"""Streamlit application for explainable credit risk prediction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from src.data_preprocessing import FEATURE_COLUMNS
from src.explainability import (
    compute_global_shap_importance,
    explain_single_prediction,
    shap_importance_to_text,
)
from src.model_training import ARTIFACT_PATH, METRICS_PATH, load_training_metrics, train_and_compare_models
from src.prediction import format_probability, predict_default_probability
from src.report_generator import generate_explainability_report


st.set_page_config(
    page_title="Explainable AI Credit Risk Prediction",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)


def apply_custom_styles() -> None:
    """Render a visual identity that feels polished and project-ready."""

    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
            
            .stApp {
                background:
                    radial-gradient(circle at top left, rgba(0, 245, 255, 0.16), transparent 28%),
                    radial-gradient(circle at top right, rgba(124, 58, 237, 0.14), transparent 30%),
                    radial-gradient(circle at bottom left, rgba(34, 211, 238, 0.10), transparent 26%),
                    linear-gradient(135deg, #050816 0%, #08111f 30%, #0b1a31 55%, #08111f 78%, #050816 100%);
                color: #ffffff;
                font-family: 'Inter', sans-serif;
            }

            header[data-testid="stHeader"],
            [data-testid="stToolbar"],
            #MainMenu,
            footer {
                visibility: hidden;
                height: 0;
            }

            .block-container {
                padding-top: 0.8rem;
                padding-bottom: 2rem;
                background: transparent;
            }

            [data-testid="stAppViewContainer"],
            [data-testid="stMain"],
            .main {
                background:
                    radial-gradient(circle at top left, rgba(0, 245, 255, 0.16), transparent 28%),
                    radial-gradient(circle at top right, rgba(124, 58, 237, 0.14), transparent 30%),
                    radial-gradient(circle at bottom left, rgba(34, 211, 238, 0.10), transparent 26%),
                    linear-gradient(135deg, #050816 0%, #08111f 30%, #0b1a31 55%, #08111f 78%, #050816 100%);
            }
            
            [data-testid="stSidebar"] {
                background:
                    radial-gradient(circle at top, rgba(0, 245, 255, 0.12), transparent 34%),
                    linear-gradient(180deg, #09111f 0%, #050816 100%);
                border-right: 1px solid rgba(0, 245, 255, 0.35);
                box-shadow: inset -1px 0 0 rgba(124, 58, 237, 0.25);
            }
            
            [data-testid="stSidebar"] * {
                color: #f8fbff !important;
            }
            
            [data-testid="stSidebar"] h1,
            [data-testid="stSidebar"] h2,
            [data-testid="stSidebar"] h3,
            [data-testid="stSidebar"] h4,
            [data-testid="stSidebar"] h5,
            [data-testid="stSidebar"] h6 {
                color: #00f5ff !important;
                text-shadow: 0 0 10px rgba(0, 245, 255, 0.45);
            }
            
            [data-testid="stSidebar"] [role="radiogroup"] {
                padding-top: 0.25rem;
                display: flex;
                flex-direction: column;
                gap: 0.4rem;
            }
            
            [data-testid="stSidebar"] [data-baseweb="radio"] > div {
                background: transparent;
                border: none;
                border-radius: 0;
                padding: 0.15rem 0;
                margin-bottom: 0;
                box-shadow: none;
                display: flex;
                align-items: center;
                white-space: nowrap;
            }

            [data-testid="stSidebar"] [data-baseweb="radio"] label {
                width: 100%;
                padding: 0.35rem 0.2rem;
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
                border-radius: 8px;
            }
            
            [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
            [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li,
            [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] span {
                color: #e8feff !important;
                text-shadow: 0 0 8px rgba(0, 245, 255, 0.16);
            }
            
            .hero {
                background:
                    radial-gradient(circle at 20% 20%, rgba(0, 245, 255, 0.35), transparent 18%),
                    radial-gradient(circle at 80% 30%, rgba(167, 139, 250, 0.26), transparent 22%),
                    linear-gradient(135deg, #0a1022 0%, #0b1b3b 42%, #123b78 72%, #0a1022 100%);
                padding: 3rem 2.5rem;
                border-radius: 24px;
                color: #ffffff;
                box-shadow:
                    0 0 0 1px rgba(0, 245, 255, 0.24),
                    0 0 45px rgba(0, 245, 255, 0.14),
                    0 30px 80px rgba(0, 0, 0, 0.38);
                border: 1px solid rgba(0, 245, 255, 0.22);
                position: relative;
                overflow: hidden;
            }
            
            .hero::before {
                content: '';
                position: absolute;
                top: -50%;
                right: -50%;
                width: 500px;
                height: 500px;
                background: radial-gradient(circle, rgba(255, 255, 255, 0.1) 0%, transparent 70%);
                border-radius: 50%;
            }
            
            .hero h1 {
                margin-bottom: 0.5rem;
                font-size: 2.5rem;
                font-weight: 700;
                letter-spacing: -0.5px;
                position: relative;
                z-index: 1;
                color: #f8fbff;
                text-shadow: 0 0 12px rgba(0, 245, 255, 0.45), 0 0 24px rgba(0, 245, 255, 0.25);
            }
            
            .hero p {
                margin-top: 0.25rem;
                opacity: 1;
                font-size: 1.1rem;
                font-weight: 500;
                position: relative;
                z-index: 1;
                color: #d9fbff;
                text-shadow: 0 0 10px rgba(0, 245, 255, 0.28);
            }
            
            .section-card {
                background: linear-gradient(135deg, rgba(5, 12, 28, 0.90) 0%, rgba(12, 24, 46, 0.94) 100%);
                border: 1.5px solid rgba(0, 245, 255, 0.24);
                border-radius: 18px;
                padding: 1.75rem 1.5rem;
                box-shadow:
                    0 0 0 1px rgba(0, 245, 255, 0.08),
                    0 16px 40px rgba(0, 0, 0, 0.22);
                backdrop-filter: blur(10px);
                transition: all 0.3s ease;
                color: #ffffff;
            }
            
            .section-card:hover {
                background: linear-gradient(135deg, rgba(6, 18, 38, 0.96) 0%, rgba(12, 30, 62, 0.98) 100%);
                border-color: rgba(0, 245, 255, 0.5);
                box-shadow:
                    0 0 18px rgba(0, 245, 255, 0.18),
                    0 22px 55px rgba(0, 0, 0, 0.28);
                transform: translateY(-2px);
            }
            
            .section-card strong {
                color: #00f5ff;
                font-weight: 700;
                display: block;
                margin-bottom: 0.5rem;
                font-size: 1.1rem;
                text-shadow: 0 0 10px rgba(0, 245, 255, 0.25);
            }
            
            .section-card br {
                display: block;
                content: '';
                margin: 0.25rem 0;
            }
            
            [data-testid="stMetricLabel"] {
                color: #ffffff !important;
                font-weight: 600;
                font-size: 1rem !important;
                text-shadow: 0 0 8px rgba(0, 245, 255, 0.2);
            }
            
            [data-testid="stMetricValue"] {
                color: #7dfffb !important;
                font-size: 2rem !important;
                font-weight: 700;
                text-shadow: 0 0 14px rgba(0, 245, 255, 0.45);
            }
            
            .stMarkdown {
                color: #ffffff;
            }
            
            .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4, .stMarkdown h5, .stMarkdown h6 {
                color: #7dfffb !important;
                font-weight: 700;
                text-shadow: 0 0 12px rgba(0, 245, 255, 0.35);
            }
            
            .stButton > button {
                background: linear-gradient(135deg, #00f5ff 0%, #7c3aed 55%, #2563eb 100%);
                color: #ffffff;
                border: none;
                font-weight: 600;
                border-radius: 12px;
                padding: 0.75rem 2rem;
                box-shadow:
                    0 0 0 1px rgba(0, 245, 255, 0.25),
                    0 12px 34px rgba(0, 217, 255, 0.28);
                transition: all 0.3s ease;
            }
            
            .stButton > button:hover {
                box-shadow:
                    0 0 22px rgba(0, 245, 255, 0.5),
                    0 16px 45px rgba(124, 58, 237, 0.24);
                transform: translateY(-2px);
            }
            
            .stTextInput > div > div > input,
            .stNumberInput > div > div > input,
            .stSelectbox > div > div > select {
                background-color: rgba(8, 17, 31, 0.95) !important;
                border: 1.5px solid rgba(0, 245, 255, 0.45) !important;
                color: #ffffff !important;
                border-radius: 10px !important;
                font-weight: 500 !important;
                box-shadow: inset 0 0 0 1px rgba(124, 58, 237, 0.12);
            }
            
            .stTextInput > div > div > input:focus,
            .stNumberInput > div > div > input:focus,
            .stSelectbox > div > div > select:focus {
                border-color: rgba(0, 245, 255, 1) !important;
                box-shadow: 0 0 0 3px rgba(0, 245, 255, 0.32) !important;
            }
            
            .stDataFrame {
                background-color: rgba(8, 17, 31, 0.88) !important;
                border-radius: 12px !important;
                color: #ffffff !important;
                border: 1px solid rgba(0, 245, 255, 0.2);
            }

            [data-testid="stDataFrame"] {
                background-color: rgba(8, 17, 31, 0.88) !important;
                border: 1px solid rgba(0, 245, 255, 0.2) !important;
                border-radius: 12px !important;
                overflow: hidden !important;
            }

            [data-testid="stDataFrame"] thead,
            [data-testid="stDataFrame"] th {
                background-color: rgba(0, 245, 255, 0.08) !important;
                color: #7dfffb !important;
                text-shadow: 0 0 8px rgba(0, 245, 255, 0.28);
            }

            [data-testid="stDataFrame"] td,
            [data-testid="stDataFrame"] tbody {
                background-color: rgba(8, 17, 31, 0.88) !important;
                color: #ffffff !important;
            }
            
            .stDataFrame tbody {
                color: #ffffff !important;
            }
            
            .stDataFrame thead {
                color: #7dfffb !important;
            }
            
            .small-note {
                color: #d9fbff !important;
                font-size: 0.95rem;
                font-weight: 500;
            }
            
            .stExpander {
                background-color: rgba(8, 17, 31, 0.92) !important;
                border: 1.5px solid rgba(0, 245, 255, 0.3) !important;
                border-radius: 12px !important;
                color: #ffffff !important;
            }
            
            .stExpander > details > summary {
                color: #ffffff !important;
                font-weight: 600 !important;
            }
            
            .stInfo, .stSuccess, .stWarning, .stError {
                border-radius: 12px !important;
            }
            
            label {
                color: #ffffff !important;
                font-weight: 600 !important;
                text-shadow: 0 0 6px rgba(0, 245, 255, 0.18);
            }
            
            .stCaption {
                color: #d9fbff !important;
                font-weight: 500 !important;
            }
            
            .stSubheader {
                color: #7dfffb !important;
                font-weight: 700 !important;
                text-shadow: 0 0 10px rgba(0, 245, 255, 0.3);
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def ensure_artifacts_ready() -> None:
    """Train the models on first run if the saved artifacts are missing."""

    if ARTIFACT_PATH.exists() and METRICS_PATH.exists():
        return
    with st.spinner("Training models and preparing explainability artifacts..."):
        train_and_compare_models()


def get_active_customer_profile() -> Dict[str, float]:
    """Return the most recently submitted customer profile or a default starter profile."""

    if "customer_profile" not in st.session_state:
        st.session_state.customer_profile = get_default_input()
    return st.session_state.customer_profile


def store_customer_profile(customer_input: Dict[str, float]) -> None:
    """Persist the latest customer profile for use across pages."""

    st.session_state.customer_profile = customer_input


def build_live_customer_panel(customer_input: Dict[str, float]) -> None:
    """Render a live prediction panel that reflects the current customer profile."""

    prediction = predict_default_probability(customer_input)
    explanation = explain_single_prediction(
        input_frame=prediction["input_frame"],
        scaled_input=prediction["scaled_input"],
    )

    probability = prediction["calibrated_default_probability"]
    risk_level = prediction["risk_level"]
    thresholds = prediction.get("risk_thresholds", {})
    threshold_source = prediction.get("risk_threshold_source", "fixed")

    st.markdown(
        """
        <div class='section-card' style='margin-top: 1rem; margin-bottom: 0.75rem;'>
            <strong>Live Customer Impact</strong><br>
            This panel updates from the latest submitted customer profile and shows how the current values affect the model.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Calibrated Default Probability", format_probability(probability))
    col2.metric("Risk Level", risk_level)
    col3.metric("Non-Default Probability", format_probability(prediction["non_default_probability"]))

    if thresholds:
        threshold_cols = st.columns(3)
        threshold_cols[0].metric(
            "Low to Medium Threshold",
            format_probability(thresholds.get("low_to_medium", 0.30)),
        )
        threshold_cols[1].metric(
            "Medium to High Threshold",
            format_probability(thresholds.get("medium_to_high", 0.70)),
        )
        threshold_cols[2].metric("Threshold Mode", "Tuned" if threshold_source == "tuned" else "Fixed")
        st.caption(prediction.get("risk_threshold_explanation", ""))

    if risk_level == "Low Risk":
        st.success("Current profile indicates a low default risk.")
    elif risk_level == "Medium Risk":
        st.warning("Current profile indicates a moderate default risk.")
    else:
        st.error("Current profile indicates a high default risk.")

    st.markdown("#### Reliability Note")
    st.info(prediction["reliability_note"])

    live_reason_df = pd.DataFrame(
        [
            {"Feature": feature, "Contribution": contribution, "Raw Value": raw_value}
            for feature, contribution, raw_value in explanation["shap_pairs"][:5]
        ]
    )
    st.dataframe(live_reason_df, use_container_width=True, hide_index=True)

    live_columns = st.columns(2)
    with live_columns[0]:
        st.markdown("#### Live SHAP Reasons")
        for reason in explanation["shap_reasons"]:
            st.write(f"- {reason}")

    with live_columns[1]:
        st.markdown("#### Live LIME Reasons")
        for reason in explanation["lime_reasons"]:
            st.write(f"- {reason}")

    st.caption(
        "The dashboard reacts to the latest submitted profile from the customer form. Submit a new profile on the Predict Customer page to refresh these values."
    )

    st.markdown(
        """
        <div class='section-card' style='margin-top: 0.75rem;'>
            <strong>Explainability Export</strong><br>
            Exporting SHAP and LIME explanations as a PDF helps credit teams document decisions, share findings with auditors,
            and keep a consistent record of why a customer was classified as low, medium, or high risk.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("Generate Explainability Report"):
        with st.spinner("Generating PDF report..."):
            try:
                report = generate_explainability_report(
                    customer_input=customer_input,
                    prediction=prediction,
                    explanation=explanation,
                )
                st.session_state["latest_report"] = report
                st.success("Explainability report generated successfully.")
            except Exception as exc:
                st.error(f"Unable to generate the PDF report. {exc}")

    report = st.session_state.get("latest_report")
    if report:
        st.download_button(
            "Download Explainability Report",
            data=report["bytes"],
            file_name=report["filename"],
            mime="application/pdf",
        )


def render_calibration_section(metrics: Dict[str, object]) -> None:
    """Render calibration comparison metrics and calibration curves."""

    calibration = metrics.get("calibration", {})
    comparisons = calibration.get("comparisons", [])
    if not comparisons:
        return

    flattened_comparisons = []
    for item in comparisons:
        row_metrics = item.get("metrics", {})
        flattened_comparisons.append(
            {
                "method": item.get("method", "unknown"),
                "display_name": item.get("display_name", "Calibration"),
                "brier_score": row_metrics.get("brier_score", float("inf")),
                "log_loss": row_metrics.get("log_loss", float("inf")),
                "roc_auc": row_metrics.get("roc_auc", 0.0),
                "accuracy": row_metrics.get("accuracy", 0.0),
                "precision": row_metrics.get("precision", 0.0),
                "recall": row_metrics.get("recall", 0.0),
                "f1_score": row_metrics.get("f1_score", 0.0),
                "calibration_curve": item.get("calibration_curve", {}),
            }
        )

    calibration_df = pd.DataFrame(flattened_comparisons)
    calibration_df = calibration_df.sort_values(["brier_score", "log_loss"], ascending=True)

    st.markdown(
        """
        <div class='section-card' style='margin-top: 1rem; margin-bottom: 0.75rem;'>
            <strong>Probability Calibration</strong><br>
            This section compares uncalibrated predictions with sigmoid and isotonic calibration for more reliable credit risk scoring.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.dataframe(calibration_df[["display_name", "brier_score", "log_loss", "roc_auc"]], use_container_width=True, hide_index=True)

    chart_columns = st.columns(2)
    with chart_columns[0]:
        fig, ax = plt.subplots(figsize=(8, 4.5), facecolor="#08111f")
        ax.set_facecolor("#08111f")
        chart_df = calibration_df.copy()
        x = np.arange(len(chart_df))
        width = 0.35
        ax.bar(x - width / 2, chart_df["brier_score"], width, label="Brier Score", color="#00f5ff")
        ax.bar(x + width / 2, chart_df["log_loss"], width, label="Log Loss", color="#7c3aed")
        ax.set_xticks(x)
        ax.set_xticklabels(chart_df["display_name"], rotation=18, ha="right", color="#ffffff")
        ax.set_ylabel("Score", color="#ffffff")
        ax.set_title("Calibration Metrics Comparison", color="#7dfffb", fontsize=14, fontweight="bold")
        ax.tick_params(axis="y", colors="#ffffff")
        for spine in ax.spines.values():
            spine.set_color("#00f5ff")
        ax.legend(facecolor="#08111f", edgecolor="#00f5ff", labelcolor="#ffffff")
        st.pyplot(fig, clear_figure=True)

    with chart_columns[1]:
        fig, ax = plt.subplots(figsize=(8, 4.5), facecolor="#08111f")
        ax.set_facecolor("#08111f")
        calibration_curve_data = [
            (calibration.get("uncalibrated", {}).get("calibration_curve", {}), "Uncalibrated", "#f59e0b"),
        ]
        for item in comparisons:
            curve = item.get("calibration_curve", {})
            calibration_curve_data.append((curve, item.get("display_name", "Calibration"), "#00f5ff" if "Sigmoid" in item.get("display_name", "") else "#7c3aed"))

        ax.plot([0, 1], [0, 1], color="#94a3b8", linestyle="--", linewidth=1.2, label="Perfect Calibration")
        for curve, label, color in calibration_curve_data:
            x_values = curve.get("mean_predicted_value", [])
            y_values = curve.get("fraction_of_positives", [])
            if x_values and y_values:
                ax.plot(x_values, y_values, marker="o", linewidth=2.0, color=color, label=label)
        ax.set_xlabel("Mean Predicted Probability", color="#ffffff")
        ax.set_ylabel("Fraction of Positives", color="#ffffff")
        ax.set_title("Calibration Curve", color="#7dfffb", fontsize=14, fontweight="bold")
        ax.tick_params(axis="both", colors="#ffffff")
        for spine in ax.spines.values():
            spine.set_color("#00f5ff")
        ax.legend(facecolor="#08111f", edgecolor="#00f5ff", labelcolor="#ffffff")
        st.pyplot(fig, clear_figure=True)

    best_label = calibration.get("best_display_name", "Calibrated Model")
    st.success(f"Best calibrated model selected: {best_label}. Lower Brier Score and Log Loss indicate a more reliable probability estimate.")


def render_threshold_tuning_section(metrics: Dict[str, object]) -> None:
    """Render threshold tuning visuals and comparisons."""

    tuning = metrics.get("threshold_tuning", {})
    if not tuning:
        return

    best_thresholds = tuning.get("best_thresholds", {})
    fixed_thresholds = tuning.get("fixed_thresholds", {})
    best_metrics = tuning.get("best_metrics", {})
    fixed_metrics = tuning.get("fixed_metrics", {})
    cost_curve = tuning.get("cost_curve", [])
    business_costs = tuning.get("business_costs", {})

    st.markdown(
        """
        <div class='section-card' style='margin-top: 1rem; margin-bottom: 0.75rem;'>
            <strong>Threshold Tuning for Dynamic Risk Bands</strong><br>
            Fixed thresholds can be unreliable because the default probability distribution changes across datasets and years.
            Threshold tuning searches for cutoffs that minimize business cost while protecting recall for high-risk customers.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(
        "False negatives (risky customers approved) are treated as higher cost than false positives (safe customers reviewed). "
        f"Cost weights: FN = {business_costs.get('false_negative', 10):.1f}, "
        f"FP = {business_costs.get('false_positive', 1):.1f}."
    )

    comparison_rows = [
        {
            "Strategy": "Fixed",
            "Low to Medium": fixed_thresholds.get("low_to_medium", 0.30),
            "Medium to High": fixed_thresholds.get("medium_to_high", 0.70),
            "Business Cost": fixed_metrics.get("business_cost", 0.0),
            "High-Risk Recall": fixed_metrics.get("high_risk_recall", 0.0),
            "High-Risk F1": fixed_metrics.get("high_risk_f1", 0.0),
            "False Negatives": fixed_metrics.get("false_negatives", 0),
            "False Positives": fixed_metrics.get("false_positives", 0),
        },
        {
            "Strategy": "Tuned",
            "Low to Medium": best_thresholds.get("low_to_medium", 0.30),
            "Medium to High": best_thresholds.get("medium_to_high", 0.70),
            "Business Cost": best_metrics.get("business_cost", 0.0),
            "High-Risk Recall": best_metrics.get("high_risk_recall", 0.0),
            "High-Risk F1": best_metrics.get("high_risk_f1", 0.0),
            "False Negatives": best_metrics.get("false_negatives", 0),
            "False Positives": best_metrics.get("false_positives", 0),
        },
    ]
    comparison_df = pd.DataFrame(comparison_rows)
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)

    chart_columns = st.columns(2)
    with chart_columns[0]:
        if cost_curve:
            curve_df = pd.DataFrame(cost_curve)
            fig, ax = plt.subplots(figsize=(8, 4.5), facecolor="#08111f")
            ax.set_facecolor("#08111f")
            ax.plot(
                curve_df["medium_to_high"],
                curve_df["business_cost"],
                color="#00f5ff",
                linewidth=2.0,
                marker="o",
                label="Best Cost per High-Risk Threshold",
            )
            ax.set_title("Business Cost vs High-Risk Threshold", color="#7dfffb", fontsize=14, fontweight="bold")
            ax.set_xlabel("Medium to High Threshold", color="#ffffff")
            ax.set_ylabel("Business Cost", color="#ffffff")
            ax.tick_params(axis="both", colors="#ffffff")
            ax.grid(axis="both", color="#00f5ff", alpha=0.15, linestyle="--")
            for spine in ax.spines.values():
                spine.set_color("#00f5ff")
            ax.legend(facecolor="#08111f", edgecolor="#00f5ff", labelcolor="#ffffff")
            st.pyplot(fig, clear_figure=True)
        else:
            st.info("No threshold cost curve data found. Retrain the model to generate this plot.")

    with chart_columns[1]:
        fixed_matrix = np.array(fixed_metrics.get("confusion_matrix", [[0, 0], [0, 0]]))
        tuned_matrix = np.array(best_metrics.get("confusion_matrix", [[0, 0], [0, 0]]))
        fig, axes = plt.subplots(1, 2, figsize=(8, 4.2), facecolor="#08111f")
        for ax, matrix, title in zip(
            axes,
            [fixed_matrix, tuned_matrix],
            ["Fixed Thresholds", "Tuned Thresholds"],
        ):
            ax.set_facecolor("#08111f")
            sns.heatmap(
                matrix,
                annot=True,
                fmt="d",
                cmap=sns.color_palette(["#0f172a", "#00f5ff"], as_cmap=True),
                cbar=False,
                ax=ax,
                annot_kws={"color": "#ffffff", "weight": "bold"},
                linewidths=0.8,
                linecolor="#00f5ff",
            )
            ax.set_title(title, color="#7dfffb", fontsize=12, fontweight="bold")
            ax.set_xlabel("Predicted High Risk", color="#ffffff")
            ax.set_ylabel("Actual Default", color="#ffffff")
            ax.tick_params(axis="both", colors="#ffffff")
        st.pyplot(fig, clear_figure=True)


@st.cache_resource(show_spinner=False)
def get_metrics() -> Dict[str, object]:
    """Load saved model comparison metrics for the dashboard."""

    return load_training_metrics()


@st.cache_data(show_spinner=False)
def get_global_importance() -> pd.DataFrame:
    """Compute global SHAP importance once and cache it for the dashboard."""

    return compute_global_shap_importance()


def get_default_input() -> Dict[str, float]:
    """Provide a stable starter profile that can be edited in the form."""

    return {
        "LIMIT_BAL": 200000,
        "SEX": 2,
        "EDUCATION": 2,
        "MARRIAGE": 1,
        "AGE": 35,
        "PAY_0": 0,
        "PAY_2": 0,
        "PAY_3": 0,
        "PAY_4": 0,
        "PAY_5": 0,
        "PAY_6": 0,
        "BILL_AMT1": 45000,
        "BILL_AMT2": 42000,
        "BILL_AMT3": 39000,
        "BILL_AMT4": 35000,
        "BILL_AMT5": 30000,
        "BILL_AMT6": 25000,
        "PAY_AMT1": 5000,
        "PAY_AMT2": 5000,
        "PAY_AMT3": 4000,
        "PAY_AMT4": 4000,
        "PAY_AMT5": 3000,
        "PAY_AMT6": 3000,
    }


def build_input_form() -> Dict[str, float]:
    """Render the customer form and return the entered feature values."""

    default_values = get_active_customer_profile().copy()
    repayment_options = [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]

    st.subheader("Customer Profile")
    st.caption("Change any value and the dashboard will react immediately with the latest profile.")

    col1, col2 = st.columns(2)
    with col1:
        limit_bal = st.number_input("Credit Limit (LIMIT_BAL)", min_value=0, max_value=1_000_000, value=int(default_values["LIMIT_BAL"]), step=10_000)
        sex = st.selectbox("Gender (SEX)", options=[1, 2], index=1 if default_values["SEX"] == 2 else 0, format_func=lambda value: "Male" if value == 1 else "Female")
        education = st.selectbox(
            "Education Level (EDUCATION)",
            options=[1, 2, 3, 4],
            index=[1, 2, 3, 4].index(int(default_values["EDUCATION"])),
            format_func=lambda value: {1: "Graduate School", 2: "University", 3: "High School", 4: "Others"}[value],
        )
        marriage = st.selectbox(
            "Marital Status (MARRIAGE)",
            options=[1, 2, 3],
            index=[1, 2, 3].index(int(default_values["MARRIAGE"])),
            format_func=lambda value: {1: "Married", 2: "Single", 3: "Others"}[value],
        )
        age = st.number_input("Age (AGE)", min_value=18, max_value=100, value=int(default_values["AGE"]), step=1)

    with col2:
        st.markdown("**Repayment History**")
        pay_0 = st.selectbox("September (PAY_0)", options=repayment_options, index=repayment_options.index(int(default_values["PAY_0"])))
        pay_2 = st.selectbox("August (PAY_2)", options=repayment_options, index=repayment_options.index(int(default_values["PAY_2"])))
        pay_3 = st.selectbox("July (PAY_3)", options=repayment_options, index=repayment_options.index(int(default_values["PAY_3"])))
        pay_4 = st.selectbox("June (PAY_4)", options=repayment_options, index=repayment_options.index(int(default_values["PAY_4"])))
        pay_5 = st.selectbox("May (PAY_5)", options=repayment_options, index=repayment_options.index(int(default_values["PAY_5"])))
        pay_6 = st.selectbox("April (PAY_6)", options=repayment_options, index=repayment_options.index(int(default_values["PAY_6"])))

    st.markdown("**Billing Amounts**")
    bill_columns = st.columns(3)
    bill_inputs = []
    bill_names = ["BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6"]
    for index, name in enumerate(bill_names):
        with bill_columns[index % 3]:
            bill_inputs.append(
                st.number_input(
                    name,
                    min_value=0,
                    max_value=2_000_000,
                    value=int(default_values[name]),
                    step=1_000,
                )
            )

    st.markdown("**Previous Payment Amounts**")
    pay_columns = st.columns(3)
    payment_inputs = []
    pay_names = ["PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"]
    for index, name in enumerate(pay_names):
        with pay_columns[index % 3]:
            payment_inputs.append(
                st.number_input(
                    name,
                    min_value=0,
                    max_value=2_000_000,
                    value=int(default_values[name]),
                    step=1_000,
                )
            )

    customer_input = {
        "LIMIT_BAL": float(limit_bal),
        "SEX": float(sex),
        "EDUCATION": float(education),
        "MARRIAGE": float(marriage),
        "AGE": float(age),
        "PAY_0": float(pay_0),
        "PAY_2": float(pay_2),
        "PAY_3": float(pay_3),
        "PAY_4": float(pay_4),
        "PAY_5": float(pay_5),
        "PAY_6": float(pay_6),
        "BILL_AMT1": float(bill_inputs[0]),
        "BILL_AMT2": float(bill_inputs[1]),
        "BILL_AMT3": float(bill_inputs[2]),
        "BILL_AMT4": float(bill_inputs[3]),
        "BILL_AMT5": float(bill_inputs[4]),
        "BILL_AMT6": float(bill_inputs[5]),
        "PAY_AMT1": float(payment_inputs[0]),
        "PAY_AMT2": float(payment_inputs[1]),
        "PAY_AMT3": float(payment_inputs[2]),
        "PAY_AMT4": float(payment_inputs[3]),
        "PAY_AMT5": float(payment_inputs[4]),
        "PAY_AMT6": float(payment_inputs[5]),
    }

    store_customer_profile(customer_input)
    return customer_input


def render_home_page() -> None:
    """Show project overview, objectives, and a sample input-output example."""

    st.markdown(
        """
        <div class="hero">
            <h1>Explainable AI-Based Credit Risk Prediction System</h1>
            <p>Predict default risk for credit card clients and explain each prediction with SHAP and LIME.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("<div class='section-card'><strong>Goal</strong><br>Classify a customer as Low, Medium, or High Risk based on default probability.</div>", unsafe_allow_html=True)
    with col2:
        st.markdown("<div class='section-card'><strong>Models</strong><br>Logistic Regression, Random Forest, and XGBoost are trained and compared.</div>", unsafe_allow_html=True)
    with col3:
        st.markdown("<div class='section-card'><strong>Explainability</strong><br>SHAP gives global/local insights and LIME explains individual customer predictions.</div>", unsafe_allow_html=True)




def render_prediction_page() -> None:
    """Render the prediction workflow, result cards, and explanations."""

    customer_input = build_input_form()
    if not customer_input:
        st.info("Fill the form and click Predict Risk to generate a credit risk assessment.")
        return

    build_live_customer_panel(customer_input)


def render_dashboard_page() -> None:
    """Render the model performance comparison and global explainability charts."""

    metrics = get_metrics()
    comparison_df = pd.DataFrame(metrics["comparison"])

    st.markdown(
        """
        <div class='hero' style='margin-bottom: 1rem;'>
            <h1>Model Performance Dashboard</h1>
            <p>Neon-style comparison of model accuracy, ROC-AUC, confusion matrix, and SHAP importance.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    comparison_sorted = comparison_df.sort_values("roc_auc", ascending=False)
    st.markdown(
        """
        <div class='section-card' style='margin-bottom: 0.75rem;'>
            <strong>Model Comparison Table</strong><br>
            View the performance comparison for Logistic Regression, Random Forest, and XGBoost in a neon dashboard panel.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.dataframe(comparison_sorted, use_container_width=True, hide_index=True)

    active_customer_profile = get_active_customer_profile()
    st.markdown(
        """
        <div class='section-card' style='margin-top: 1rem; margin-bottom: 0.75rem;'>
            <strong>Live Customer Profile Reaction</strong><br>
            The panel below uses the latest submitted customer values and updates the displayed prediction instantly.
        </div>
        """,
        unsafe_allow_html=True,
    )
    build_live_customer_panel(active_customer_profile)

    render_calibration_section(metrics)
    render_threshold_tuning_section(metrics)

    st.markdown("#### Best Model Metrics")
    metric_columns = st.columns(len(comparison_sorted))
    for index, row in enumerate(comparison_sorted.itertuples(index=False)):
        with metric_columns[index]:
            st.markdown(
                f"""
                <div class='section-card' style='text-align:center; min-height: 120px;'>
                    <div style='color:#7dfffb; font-size:1rem; font-weight:700; text-shadow:0 0 10px rgba(0,245,255,0.35);'>{row.model}</div>
                    <div style='color:#ffffff; font-size:0.9rem; margin-top:0.35rem;'>ROC-AUC</div>
                    <div style='color:#7dfffb; font-size:1.9rem; font-weight:800; text-shadow:0 0 14px rgba(0,245,255,0.45);'>{row.roc_auc:.3f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    chart_columns = st.columns(2)
    with chart_columns[0]:
        fig, ax = plt.subplots(figsize=(8, 4.5), facecolor="#08111f")
        ax.set_facecolor("#08111f")
        plot_df = comparison_df.sort_values("roc_auc", ascending=True)
        sns.barplot(data=plot_df, x="roc_auc", y="model", ax=ax, palette=["#7c3aed", "#2563eb", "#00f5ff"])
        ax.set_title("ROC-AUC Comparison", color="#7dfffb", fontsize=14, fontweight="bold")
        ax.set_xlabel("ROC-AUC", color="#ffffff")
        ax.set_ylabel("")
        ax.tick_params(axis="x", colors="#ffffff")
        ax.tick_params(axis="y", colors="#ffffff")
        for spine in ax.spines.values():
            spine.set_color("#00f5ff")
        ax.grid(axis="x", color="#00f5ff", alpha=0.15, linestyle="--", linewidth=0.7)
        st.pyplot(fig, clear_figure=True)

    with chart_columns[1]:
        best_model = str(metrics["best_model"])
        confusion = metrics["results"][best_model]["confusion_matrix"]
        fig, ax = plt.subplots(figsize=(5.2, 4.5), facecolor="#08111f")
        ax.set_facecolor("#08111f")
        sns.heatmap(
            confusion,
            annot=True,
            fmt="d",
            cmap=sns.color_palette(["#0f172a", "#00f5ff"], as_cmap=True),
            cbar=False,
            ax=ax,
            annot_kws={"color": "#ffffff", "weight": "bold"},
            linewidths=0.8,
            linecolor="#00f5ff",
        )
        ax.set_title(f"Confusion Matrix - {best_model}", color="#7dfffb", fontsize=14, fontweight="bold")
        ax.set_xlabel("Predicted", color="#ffffff")
        ax.set_ylabel("Actual", color="#ffffff")
        ax.tick_params(colors="#ffffff")
        st.pyplot(fig, clear_figure=True)

    st.markdown(
        """
        <div class='section-card' style='margin-top: 1rem; margin-bottom: 0.75rem;'>
            <strong>Global SHAP Importance</strong><br>
            The strongest features are highlighted here with the same neon treatment used across the dashboard.
        </div>
        """,
        unsafe_allow_html=True,
    )
    importance_df = get_global_importance()
    st.dataframe(importance_df.head(10), use_container_width=True, hide_index=True)

    fig, ax = plt.subplots(figsize=(8.5, 4.5), facecolor="#08111f")
    ax.set_facecolor("#08111f")
    top_importance = importance_df.head(10).sort_values("mean_abs_shap", ascending=True)
    sns.barplot(data=top_importance, x="mean_abs_shap", y="feature", ax=ax, palette=["#7c3aed", "#2563eb", "#00f5ff"])
    ax.set_title("Top Global SHAP Features", color="#7dfffb", fontsize=14, fontweight="bold")
    ax.set_xlabel("Mean Absolute SHAP Value", color="#ffffff")
    ax.set_ylabel("")
    ax.tick_params(axis="x", colors="#ffffff")
    ax.tick_params(axis="y", colors="#ffffff")
    for spine in ax.spines.values():
        spine.set_color("#00f5ff")
    ax.grid(axis="x", color="#00f5ff", alpha=0.15, linestyle="--", linewidth=0.7)
    st.pyplot(fig, clear_figure=True)

    st.markdown("#### Human-Readable Model Drivers")
    for statement in shap_importance_to_text(importance_df, top_n=5):
        st.write(f"- {statement}")


def render_sidebar() -> str:
    """Show navigation and project metadata in the sidebar."""

    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Home", "Predict Customer", "Model Dashboard"])

    return page


def main() -> None:
    """Run the Streamlit application."""

    apply_custom_styles()
    ensure_artifacts_ready()
    page = render_sidebar()

    if page == "Home":
        render_home_page()
    elif page == "Predict Customer":
        render_prediction_page()
    else:
        render_dashboard_page()


if __name__ == "__main__":
    main()
