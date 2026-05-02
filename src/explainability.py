"""Explainable AI helpers using SHAP and LIME."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from src.prediction import load_artifacts


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT_PATH = PROJECT_ROOT / "models" / "calibrated_model.pkl"


HUMAN_READABLE_FEATURES = {
    "LIMIT_BAL": "credit limit",
    "SEX": "gender",
    "EDUCATION": "education level",
    "MARRIAGE": "marital status",
    "AGE": "age",
    "PAY_0": "repayment status in September",
    "PAY_2": "repayment status in August",
    "PAY_3": "repayment status in July",
    "PAY_4": "repayment status in June",
    "PAY_5": "repayment status in May",
    "PAY_6": "repayment status in April",
    "BILL_AMT1": "bill amount in September",
    "BILL_AMT2": "bill amount in August",
    "BILL_AMT3": "bill amount in July",
    "BILL_AMT4": "bill amount in June",
    "BILL_AMT5": "bill amount in May",
    "BILL_AMT6": "bill amount in April",
    "PAY_AMT1": "payment amount in September",
    "PAY_AMT2": "payment amount in August",
    "PAY_AMT3": "payment amount in July",
    "PAY_AMT4": "payment amount in June",
    "PAY_AMT5": "payment amount in May",
    "PAY_AMT6": "payment amount in April",
}


def load_explainability_artifacts(artifact_path: Path | None = None) -> Dict[str, object]:
    """Load the saved model, scaler, and background data for explainability."""

    return load_artifacts(artifact_path)


def _extract_shap_vector(shap_output: object) -> np.ndarray:
    """Normalize SHAP output into a flat 1D vector."""

    values = getattr(shap_output, "values", shap_output)
    values = np.asarray(values)

    if values.ndim == 3:
        values = values[0, :, -1]
    if values.ndim == 2:
        values = values[0]
    return np.asarray(values).reshape(-1)


def _extract_base_value(shap_output: object) -> float:
    """Normalize SHAP base value into a scalar."""

    base_values = getattr(shap_output, "base_values", 0.0)
    base_values = np.asarray(base_values)
    if base_values.ndim == 0:
        return float(base_values)
    if base_values.ndim == 1:
        return float(base_values[0])
    return float(base_values.reshape(-1)[0])


def _get_shap_explainer(model: object, background_data: np.ndarray, feature_names: List[str]):
    """Create a SHAP explainer compatible with the selected model."""

    import shap

    if hasattr(model, "coef_"):
        return shap.LinearExplainer(model, background_data)
    return shap.Explainer(model, background_data, feature_names=feature_names)


def compute_global_shap_importance(
    artifact_path: Path | None = None,
    sample_size: int = 200,
) -> pd.DataFrame:
    """Calculate mean absolute SHAP values for global explanation."""

    artifacts = load_explainability_artifacts(artifact_path)
    model = artifacts.get("explanation_model", artifacts["model"])
    feature_names = artifacts["feature_names"]
    background_data = artifacts["background_data"]

    explainer = _get_shap_explainer(model, background_data, feature_names)
    sample = background_data[: min(sample_size, len(background_data))]
    shap_output = explainer(sample)
    values = np.asarray(getattr(shap_output, "values", shap_output))

    if values.ndim == 3:
        values = values[:, :, -1]
    elif values.ndim == 1:
        values = values.reshape(1, -1)

    mean_abs_values = np.mean(np.abs(values), axis=0)
    importance_df = pd.DataFrame(
        {"feature": feature_names, "mean_abs_shap": mean_abs_values}
    ).sort_values("mean_abs_shap", ascending=False)
    return importance_df


def explain_single_prediction(
    input_frame: pd.DataFrame,
    scaled_input: np.ndarray,
    artifact_path: Path | None = None,
) -> Dict[str, object]:
    """Return SHAP and LIME explanations for a single customer."""

    artifacts = load_explainability_artifacts(artifact_path)
    model = artifacts.get("explanation_model", artifacts["model"])
    feature_names = artifacts["feature_names"]
    background_data = artifacts["background_data"]

    import shap
    from lime.lime_tabular import LimeTabularExplainer

    shap_explainer = _get_shap_explainer(model, background_data, feature_names)
    shap_output = shap_explainer(scaled_input)
    shap_vector = _extract_shap_vector(shap_output)
    base_value = _extract_base_value(shap_output)

    lime_explainer = LimeTabularExplainer(
        training_data=background_data,
        feature_names=feature_names,
        class_names=["No Default", "Default"],
        mode="classification",
        discretize_continuous=False,
        random_state=42,
    )
    lime_explanation = lime_explainer.explain_instance(
        data_row=scaled_input[0],
        predict_fn=model.predict_proba,
        num_features=8,
    )

    shap_pairs = list(zip(feature_names, shap_vector, input_frame.iloc[0].tolist()))
    shap_pairs.sort(key=lambda item: abs(item[1]), reverse=True)

    local_shap_reasons = [
        build_human_reason(feature, raw_value, contribution)
        for feature, contribution, raw_value in shap_pairs[:5]
    ]

    lime_pairs = lime_explanation.as_list(label=1)
    lime_reasons = [text for text, _weight in lime_pairs]

    return {
        "shap_vector": shap_vector,
        "shap_base_value": base_value,
        "shap_pairs": shap_pairs,
        "shap_reasons": local_shap_reasons,
        "lime_reasons": lime_reasons,
        "lime_pairs": lime_pairs,
        "lime_exp": lime_explanation,
        "input_values": input_frame.iloc[0].tolist(),
        "feature_names": feature_names,
    }


def build_shap_explanation_for_report(explanation: Dict[str, object]):
    """Build a SHAP Explanation object for report plots."""

    import shap

    values = np.asarray(explanation.get("shap_vector", []))
    base_value = explanation.get("shap_base_value", 0.0)
    feature_names = explanation.get("feature_names", [])
    input_values = np.asarray(explanation.get("input_values", values))

    return shap.Explanation(
        values=values,
        base_values=np.array([base_value]),
        data=input_values,
        feature_names=feature_names,
    )


def build_human_reason(feature_name: str, raw_value: float, contribution: float) -> str:
    """Translate a technical feature contribution into a plain-language reason."""

    readable_name = HUMAN_READABLE_FEATURES.get(feature_name, feature_name.lower())
    direction = "increased" if contribution > 0 else "reduced"

    if feature_name == "LIMIT_BAL":
        return f"The {readable_name} of {raw_value:,.0f} {direction} the default risk."
    if feature_name.startswith("PAY_AMT"):
        return f"A payment amount of {raw_value:,.0f} {direction} the default risk."
    if feature_name.startswith("PAY_"):
        if raw_value > 0:
            repayment_text = f"repayment delay of {int(raw_value)} month(s)"
        elif raw_value == 0:
            repayment_text = "on-time repayment"
        else:
            repayment_text = "early or duly repayment"
        return f"A {repayment_text} {direction} the default risk."
    if feature_name.startswith("BILL_AMT"):
        return f"A bill amount of {raw_value:,.0f} {direction} the default risk."
    if feature_name == "AGE":
        return f"Age {raw_value:,.0f} years old {direction} the default risk."
    if feature_name in {"SEX", "EDUCATION", "MARRIAGE"}:
        return f"The customer's {readable_name} {direction} the default risk."
    return f"The {readable_name} {direction} the default risk."


def shap_importance_to_text(importance_df: pd.DataFrame, top_n: int = 5) -> List[str]:
    """Convert a global SHAP importance table into a short set of readable statements."""

    statements: List[str] = []
    for _, row in importance_df.head(top_n).iterrows():
        feature_name = str(row["feature"])
        readable = HUMAN_READABLE_FEATURES.get(feature_name, feature_name.lower())
        statements.append(f"{readable} is one of the strongest drivers in the model.")
    return statements
