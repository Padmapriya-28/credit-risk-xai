"""Prediction utilities for the credit risk application."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import joblib
import pandas as pd

from src.data_preprocessing import FEATURE_COLUMNS, build_customer_frame, coerce_feature_types
from src.threshold_tuning import DEFAULT_THRESHOLDS, load_thresholds


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CALIBRATED_MODEL_PATH = PROJECT_ROOT / "models" / "calibrated_model.pkl"
MODEL_PATH = PROJECT_ROOT / "models" / "credit_risk_artifacts.joblib"


RISK_THRESHOLDS = DEFAULT_THRESHOLDS


def load_artifacts(artifact_path: Path | None = None) -> Dict[str, object]:
    """Load the saved model, scaler, and supporting training metadata."""

    if artifact_path is not None:
        path = artifact_path
        if not path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {path}. Run src/model_training.py first."
            )
        return joblib.load(path)

    if CALIBRATED_MODEL_PATH.exists():
        return joblib.load(CALIBRATED_MODEL_PATH)

    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)

    raise FileNotFoundError(
        f"Model artifacts not found at {CALIBRATED_MODEL_PATH} or {MODEL_PATH}. Run src/model_training.py first."
    )


def classify_risk_level(default_probability: float, thresholds: Dict[str, float]) -> str:
    """Convert a default probability into a human-readable risk level."""

    low_to_medium = thresholds["low_to_medium"]
    medium_to_high = thresholds["medium_to_high"]

    if default_probability < low_to_medium:
        return "Low Risk"
    if default_probability < medium_to_high:
        return "Medium Risk"
    return "High Risk"


def build_threshold_explanation(
    default_probability: float,
    thresholds: Dict[str, float],
) -> str:
    """Explain why a probability maps to a specific risk band."""

    low_to_medium = thresholds["low_to_medium"]
    medium_to_high = thresholds["medium_to_high"]
    percentage = default_probability * 100

    if default_probability < low_to_medium:
        return (
            f"Default probability {percentage:.2f}% is below the low/medium threshold "
            f"({low_to_medium * 100:.1f}%), so the customer is Low Risk."
        )
    if default_probability < medium_to_high:
        return (
            f"Default probability {percentage:.2f}% sits between the low/medium threshold "
            f"({low_to_medium * 100:.1f}%) and the medium/high threshold "
            f"({medium_to_high * 100:.1f}%), so the customer is Medium Risk."
        )
    return (
        f"Default probability {percentage:.2f}% is above the medium/high threshold "
        f"({medium_to_high * 100:.1f}%), so the customer is High Risk."
    )


def load_risk_thresholds(is_calibrated: bool) -> Dict[str, object]:
    """Load tuned thresholds when calibration is available; otherwise use defaults."""

    if not is_calibrated:
        return {
            "thresholds": DEFAULT_THRESHOLDS,
            "source": "fixed",
        }

    payload = load_thresholds()
    thresholds = payload.get("best_thresholds", DEFAULT_THRESHOLDS)
    source = "tuned" if payload.get("source") != "default" else "fixed"
    return {
        "thresholds": thresholds,
        "source": source,
        "payload": payload,
    }


def prepare_prediction_input(customer_input: Dict[str, float] | pd.DataFrame) -> pd.DataFrame:
    """Validate and reorder a single prediction input."""

    if isinstance(customer_input, pd.DataFrame):
        missing_fields = [field for field in FEATURE_COLUMNS if field not in customer_input.columns]
        if missing_fields:
            raise ValueError(f"Missing input columns: {missing_fields}")
        frame = customer_input[FEATURE_COLUMNS].copy()
    else:
        frame = build_customer_frame(customer_input)

    return coerce_feature_types(frame)


def predict_default_probability(
    customer_input: Dict[str, float] | pd.DataFrame,
    artifact_path: Path | None = None,
) -> Dict[str, object]:
    """Predict default probability and return the associated risk category."""

    artifacts = load_artifacts(artifact_path)
    model = artifacts.get("prediction_model", artifacts["model"])
    scaler = artifacts["scaler"]
    calibration_method = artifacts.get("calibration_display_name", artifacts.get("calibration_method", "Uncalibrated Model"))

    input_frame = prepare_prediction_input(customer_input)
    transformed_input = scaler.transform(input_frame)
    probability = float(model.predict_proba(transformed_input)[0][1])
    non_default_probability = float(1.0 - probability)
    is_calibrated = "calibration_method" in artifacts or "calibration_display_name" in artifacts
    threshold_bundle = load_risk_thresholds(is_calibrated=is_calibrated)
    thresholds = threshold_bundle["thresholds"]
    risk_level = classify_risk_level(probability, thresholds)
    threshold_explanation = build_threshold_explanation(probability, thresholds)

    reliability_note = "This score is calibrated, so it is more reliable for credit risk interpretation."
    calibration_metrics = artifacts.get("calibration_metrics", {})
    if calibration_metrics:
        reliability_note = (
            f"Calibration method: {calibration_method}. "
            f"Brier Score: {calibration_metrics.get('brier_score', 0.0):.4f}, "
            f"Log Loss: {calibration_metrics.get('log_loss', 0.0):.4f}."
        )

    recommendation = "Approve with standard monitoring."
    if risk_level == "Medium Risk":
        recommendation = "Send to analyst review with additional verification."
    elif risk_level == "High Risk":
        recommendation = "Flag for manual review or decline to reduce default exposure."

    return {
        "calibrated_default_probability": probability,
        "default_probability": probability,
        "non_default_probability": non_default_probability,
        "risk_level": risk_level,
        "predicted_label": int(probability >= 0.5),
        "calibration_method": calibration_method,
        "is_calibrated": is_calibrated,
        "reliability_note": reliability_note,
        "risk_thresholds": thresholds,
        "risk_threshold_source": threshold_bundle["source"],
        "risk_threshold_explanation": threshold_explanation,
        "risk_threshold_payload": threshold_bundle.get("payload", {}),
        "recommendation": recommendation,
        "input_frame": input_frame,
        "scaled_input": transformed_input,
        "artifacts": artifacts,
    }


def format_probability(probability: float) -> str:
    """Format a probability as a percentage string."""

    return f"{probability * 100:.2f}%"
