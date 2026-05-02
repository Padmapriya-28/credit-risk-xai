"""PDF report generation for explainability exports."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
from fpdf import FPDF

from src.explainability import build_shap_explanation_for_report


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"


def _format_currency(value: float) -> str:
    return f"{value:,.0f}"


def _format_percentage(value: float) -> str:
    return f"{value * 100:.2f}%"


def _build_customer_input_rows(customer_input: Dict[str, float]) -> List[tuple[str, str]]:
    rows = []
    for key, value in customer_input.items():
        if key in {"LIMIT_BAL", "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6", "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"}:
            rows.append((key, _format_currency(float(value))))
        else:
            rows.append((key, str(value)))
    return rows


def _render_shap_plot(explanation: Dict[str, object], output_path: Path) -> None:
    shap_explanation = build_shap_explanation_for_report(explanation)

    import shap

    plt.figure(figsize=(7.0, 4.2))
    shap.plots.bar(shap_explanation, show=False)
    plt.title("Top SHAP Feature Impacts", fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()


def _render_lime_table(explanation: Dict[str, object], output_path: Path) -> None:
    lime_pairs = explanation.get("lime_pairs", [])
    if not lime_pairs:
        lime_pairs = [(text, weight) for text, weight in explanation.get("lime_exp").as_list(label=1)]

    table_data = [[text, f"{weight:.4f}"] for text, weight in lime_pairs]

    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    ax.axis("off")
    table = ax.table(
        cellText=table_data,
        colLabels=["LIME Explanation", "Weight"],
        cellLoc="left",
        colLoc="left",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()


def _final_recommendation(risk_level: str) -> str:
    if risk_level == "High Risk":
        return "Recommendation: Flag for manual review or decline to reduce default exposure."
    if risk_level == "Medium Risk":
        return "Recommendation: Send to analyst review with additional verification."
    return "Recommendation: Approve with standard monitoring."


def generate_explainability_report(
    customer_input: Dict[str, float],
    prediction: Dict[str, object],
    explanation: Dict[str, object],
) -> Dict[str, object]:
    """Generate a PDF explainability report and return metadata."""

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"credit_risk_explanation_report_{timestamp}.pdf"
    output_path = REPORTS_DIR / filename

    shap_image_path = REPORTS_DIR / f"shap_report_{timestamp}.png"
    lime_image_path = REPORTS_DIR / f"lime_report_{timestamp}.png"

    try:
        _render_shap_plot(explanation, shap_image_path)
        _render_lime_table(explanation, lime_image_path)
    except Exception as exc:  # pragma: no cover - matplotlib/shap runtime
        raise RuntimeError("Failed to build SHAP/LIME visuals for the PDF report.") from exc

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=12)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Explainable AI Credit Risk Prediction Report", ln=True)

    pdf.set_font("Helvetica", size=11)
    pdf.cell(0, 8, f"Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True)
    pdf.ln(2)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Customer Input Details", ln=True)
    pdf.set_font("Helvetica", size=10)
    for key, value in _build_customer_input_rows(customer_input):
        pdf.cell(0, 6, f"{key}: {value}", ln=True)

    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Prediction Summary", ln=True)
    pdf.set_font("Helvetica", size=10)

    probability = float(prediction.get("calibrated_default_probability", prediction.get("default_probability", 0.0)))
    risk_level = str(prediction.get("risk_level", "Unknown"))
    thresholds = prediction.get("risk_thresholds", {})

    pdf.cell(0, 6, f"Calibrated Default Probability: {_format_percentage(probability)}", ln=True)
    pdf.cell(0, 6, f"Tuned Risk Category: {risk_level}", ln=True)
    if thresholds:
        pdf.cell(
            0,
            6,
            f"Thresholds - Low/Medium: {_format_percentage(thresholds.get('low_to_medium', 0.3))}, "
            f"Medium/High: {_format_percentage(thresholds.get('medium_to_high', 0.7))}",
            ln=True,
        )
    pdf.multi_cell(0, 6, f"Band Explanation: {prediction.get('risk_threshold_explanation', '')}")
    pdf.multi_cell(0, 6, prediction.get("reliability_note", ""))

    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Top SHAP Feature Explanations", ln=True)
    pdf.set_font("Helvetica", size=10)
    for reason in explanation.get("shap_reasons", [])[:5]:
        pdf.multi_cell(0, 6, f"- {reason}")

    pdf.ln(2)
    if shap_image_path.exists():
        pdf.image(str(shap_image_path), w=180)

    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Top LIME Feature Explanations", ln=True)
    pdf.set_font("Helvetica", size=10)
    for reason in explanation.get("lime_reasons", [])[:5]:
        pdf.multi_cell(0, 6, f"- {reason}")

    pdf.ln(2)
    if lime_image_path.exists():
        pdf.image(str(lime_image_path), w=180)

    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Human-Readable Summary", ln=True)
    pdf.set_font("Helvetica", size=10)
    summary = " ".join(explanation.get("shap_reasons", [])[:3])
    if summary:
        pdf.multi_cell(0, 6, summary)
    else:
        pdf.multi_cell(0, 6, "The key drivers are reflected in the SHAP and LIME explanations above.")

    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Final Recommendation", ln=True)
    pdf.set_font("Helvetica", size=10)
    recommendation = prediction.get("recommendation") or _final_recommendation(risk_level)
    pdf.multi_cell(0, 6, recommendation)

    pdf.output(str(output_path))

    pdf_bytes = output_path.read_bytes()
    return {
        "path": output_path,
        "filename": filename,
        "bytes": pdf_bytes,
        "timestamp": timestamp,
    }
