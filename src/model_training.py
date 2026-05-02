"""Train, compare, evaluate, and persist the credit risk models."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.data_preprocessing import (
    FEATURE_COLUMNS,
    PROJECT_ROOT,
    clean_credit_data,
    download_dataset,
    load_raw_dataset,
    save_cleaned_data,
)
from src.threshold_tuning import save_thresholds, tune_thresholds

try:
    from xgboost import XGBClassifier
except ImportError as exc:  # pragma: no cover - dependency issue surfaced at runtime
    raise ImportError(
        "xgboost is required for this project. Install dependencies with `pip install -r requirements.txt`."
    ) from exc


LOGGER = logging.getLogger(__name__)

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
ARTIFACT_PATH = MODELS_DIR / "credit_risk_artifacts.joblib"
CALIBRATED_MODEL_PATH = MODELS_DIR / "calibrated_model.pkl"
METRICS_PATH = REPORTS_DIR / "model_metrics.json"
COMPARISON_PATH = REPORTS_DIR / "model_comparison.csv"
CALIBRATION_COMPARISON_PATH = REPORTS_DIR / "calibration_comparison.csv"


@dataclass
class TrainedModelResult:
    """Store the fitted model and its evaluation metrics."""

    name: str
    model: object
    metrics: Dict[str, float]
    confusion_matrix: List[List[int]]
    classification_report: Dict[str, object]


@dataclass
class CalibrationResult:
    """Store the fitted calibrated model and its probability-quality metrics."""

    method: str
    display_name: str
    model: object
    metrics: Dict[str, float]
    calibration_curve: Dict[str, List[float]]


def ensure_output_directories() -> None:
    """Create model and report folders if they do not already exist."""

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def build_models(random_state: int = 42) -> Dict[str, object]:
    """Instantiate the three candidate models requested in the project brief."""

    return {
        "Logistic Regression": LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_split=10,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            scale_pos_weight=1.0,
            random_state=random_state,
            eval_metric="logloss",
            n_jobs=-1,
        ),
    }


def evaluate_model(model: object, x_test_scaled: np.ndarray, y_test: pd.Series) -> Dict[str, object]:
    """Calculate the requested evaluation metrics for a fitted model."""

    probability_scores = model.predict_proba(x_test_scaled)[:, 1]
    predicted_labels = (probability_scores >= 0.5).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_test, predicted_labels),
        "precision": precision_score(y_test, predicted_labels, zero_division=0),
        "recall": recall_score(y_test, predicted_labels, zero_division=0),
        "f1_score": f1_score(y_test, predicted_labels, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probability_scores),
    }

    return {
        "metrics": metrics,
        "predicted_labels": predicted_labels,
        "probability_scores": probability_scores,
        "confusion_matrix": confusion_matrix(y_test, predicted_labels).tolist(),
        "classification_report": classification_report(y_test, predicted_labels, output_dict=True, zero_division=0),
    }


def evaluate_probability_quality(y_true: pd.Series, probability_scores: np.ndarray) -> Dict[str, float]:
    """Compute probability-focused metrics for reliable credit risk scoring."""

    clipped_scores = np.clip(probability_scores, 1e-7, 1 - 1e-7)
    predicted_labels = (probability_scores >= 0.5).astype(int)

    return {
        "accuracy": accuracy_score(y_true, predicted_labels),
        "precision": precision_score(y_true, predicted_labels, zero_division=0),
        "recall": recall_score(y_true, predicted_labels, zero_division=0),
        "f1_score": f1_score(y_true, predicted_labels, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probability_scores),
        "brier_score": brier_score_loss(y_true, probability_scores),
        "log_loss": log_loss(y_true, clipped_scores),
    }


def build_calibration_curve_data(
    y_true: pd.Series,
    probability_scores: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, List[float]]:
    """Build calibration-curve points for charting in the Streamlit dashboard."""

    fraction_of_positives, mean_predicted_value = calibration_curve(
        y_true,
        probability_scores,
        n_bins=n_bins,
        strategy="uniform",
    )
    return {
        "mean_predicted_value": [float(value) for value in mean_predicted_value],
        "fraction_of_positives": [float(value) for value in fraction_of_positives],
    }


def calibrate_best_model(
    best_result: TrainedModelResult,
    x_train_scaled: np.ndarray,
    y_train: pd.Series,
    x_test_scaled: np.ndarray,
    y_test: pd.Series,
) -> Dict[str, object]:
    """Calibrate the best base model using sigmoid and isotonic methods and compare them."""

    calibration_methods = [
        ("sigmoid", "Sigmoid Calibration / Platt Scaling"),
        ("isotonic", "Isotonic Calibration"),
    ]

    uncalibrated_probabilities = best_result.model.predict_proba(x_test_scaled)[:, 1]
    uncalibrated_metrics = evaluate_probability_quality(y_test, uncalibrated_probabilities)
    uncalibrated_curve = build_calibration_curve_data(y_test, uncalibrated_probabilities)

    calibration_results: List[CalibrationResult] = []
    calibration_rows: List[Dict[str, object]] = [
        {
            "method": "uncalibrated",
            "display_name": f"Uncalibrated {best_result.name}",
            **uncalibrated_metrics,
        }
    ]

    for method, display_name in calibration_methods:
        LOGGER.info("Calibrating %s with %s", best_result.name, display_name)
        calibrated_model = CalibratedClassifierCV(
            estimator=clone(best_result.model),
            method=method,
            cv=5,
        )
        calibrated_model.fit(x_train_scaled, y_train)

        calibrated_probabilities = calibrated_model.predict_proba(x_test_scaled)[:, 1]
        calibrated_metrics = evaluate_probability_quality(y_test, calibrated_probabilities)
        calibrated_curve = build_calibration_curve_data(y_test, calibrated_probabilities)

        calibration_results.append(
            CalibrationResult(
                method=method,
                display_name=display_name,
                model=calibrated_model,
                metrics=calibrated_metrics,
                calibration_curve=calibrated_curve,
            )
        )
        calibration_rows.append(
            {
                "method": method,
                "display_name": display_name,
                **calibrated_metrics,
            }
        )

    calibration_df = pd.DataFrame(calibration_rows).sort_values(
        by=["brier_score", "log_loss", "roc_auc"], ascending=[True, True, False]
    )
    calibration_df.to_csv(CALIBRATION_COMPARISON_PATH, index=False)

    best_calibrated_result = min(
        calibration_results,
        key=lambda result: (
            result.metrics["brier_score"],
            result.metrics["log_loss"],
            -result.metrics["roc_auc"],
        ),
    )

    return {
        "uncalibrated_metrics": uncalibrated_metrics,
        "uncalibrated_curve": uncalibrated_curve,
        "calibration_results": calibration_results,
        "calibration_dataframe": calibration_df,
        "best_calibrated_result": best_calibrated_result,
    }


def train_and_compare_models(random_state: int = 42) -> Dict[str, object]:
    """Train all requested models and return the best one plus full comparison output."""

    ensure_output_directories()

    raw_file = download_dataset()
    raw_data = load_raw_dataset(raw_file)
    cleaned_data = clean_credit_data(raw_data)
    save_cleaned_data(cleaned_data)

    features = cleaned_data[FEATURE_COLUMNS]
    target = cleaned_data["DEFAULT_PAYMENT_NEXT_MONTH"]

    x_train_val, x_test, y_train_val, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=random_state,
        stratify=target,
    )

    x_train, x_val, y_train, y_val = train_test_split(
        x_train_val,
        y_train_val,
        test_size=0.2,
        random_state=random_state,
        stratify=y_train_val,
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_val_scaled = scaler.transform(x_val)
    x_test_scaled = scaler.transform(x_test)

    results: List[TrainedModelResult] = []
    comparison_rows: List[Dict[str, object]] = []
    models = build_models(random_state=random_state)

    for model_name, model in models.items():
        LOGGER.info("Training %s", model_name)
        model.fit(x_train_scaled, y_train)
        evaluation = evaluate_model(model, x_test_scaled, y_test)

        result = TrainedModelResult(
            name=model_name,
            model=model,
            metrics=evaluation["metrics"],
            confusion_matrix=evaluation["confusion_matrix"],
            classification_report=evaluation["classification_report"],
        )
        results.append(result)

        comparison_rows.append({"model": model_name, **evaluation["metrics"]})

    comparison_df = pd.DataFrame(comparison_rows).sort_values(
        by=["roc_auc", "f1_score", "accuracy"], ascending=False
    )
    comparison_df.to_csv(COMPARISON_PATH, index=False)

    best_row = comparison_df.iloc[0]
    best_model_name = str(best_row["model"])
    best_result = next(result for result in results if result.name == best_model_name)

    calibration_bundle = calibrate_best_model(
        best_result=best_result,
        x_train_scaled=x_train_scaled,
        y_train=y_train,
        x_test_scaled=x_test_scaled,
        y_test=y_test,
    )
    best_calibrated_result: CalibrationResult = calibration_bundle["best_calibrated_result"]

    calibrated_val_probabilities = best_calibrated_result.model.predict_proba(x_val_scaled)[:, 1]
    threshold_bundle = tune_thresholds(
        probabilities=calibrated_val_probabilities,
        y_true=y_val.to_numpy(),
        false_negative_cost=10.0,
        false_positive_cost=1.0,
    )
    threshold_payload = {
        "base_model": best_result.name,
        "calibration_method": best_calibrated_result.method,
        "calibration_display_name": best_calibrated_result.display_name,
        "validation_size": len(y_val),
        "source": "tuned",
        **threshold_bundle,
    }
    save_thresholds(threshold_payload)

    background_size = min(500, len(x_train_scaled))
    background_indices = np.random.RandomState(random_state).choice(
        np.arange(len(x_train_scaled)), size=background_size, replace=False
    )
    background_data = x_train_scaled[background_indices]

    artifact = {
        "model_name": best_result.name,
        "model": best_result.model,
        "explanation_model": best_result.model,
        "scaler": scaler,
        "feature_names": FEATURE_COLUMNS,
        "background_data": background_data,
        "x_train_sample": x_train.iloc[:background_size].copy(),
        "metrics": {result.name: result.metrics for result in results},
        "confusion_matrices": {result.name: result.confusion_matrix for result in results},
    }
    joblib.dump(artifact, ARTIFACT_PATH)

    calibrated_artifact = {
        "model_name": best_result.name,
        "model": best_calibrated_result.model,
        "prediction_model": best_calibrated_result.model,
        "explanation_model": best_result.model,
        "calibration_method": best_calibrated_result.method,
        "calibration_display_name": best_calibrated_result.display_name,
        "calibration_metrics": best_calibrated_result.metrics,
        "uncalibrated_metrics": calibration_bundle["uncalibrated_metrics"],
        "uncalibrated_curve": calibration_bundle["uncalibrated_curve"],
        "calibration_results": [
            {
                "method": result.method,
                "display_name": result.display_name,
                "metrics": result.metrics,
                "calibration_curve": result.calibration_curve,
            }
            for result in calibration_bundle["calibration_results"]
        ],
        "scaler": scaler,
        "feature_names": FEATURE_COLUMNS,
        "background_data": background_data,
        "x_train_sample": x_train.iloc[:background_size].copy(),
        "base_model_metrics": best_result.metrics,
        "base_model_name": best_result.name,
        "risk_thresholds": threshold_bundle["best_thresholds"],
        "threshold_tuning": threshold_bundle,
    }
    joblib.dump(calibrated_artifact, CALIBRATED_MODEL_PATH)

    metrics_payload = {
        "best_model": best_result.name,
        "best_calibrated_model": {
            "base_model": best_result.name,
            "method": best_calibrated_result.method,
            "display_name": best_calibrated_result.display_name,
            "metrics": best_calibrated_result.metrics,
        },
        "comparison": comparison_rows,
        "calibration": {
            "uncalibrated": {
                "base_model": best_result.name,
                "metrics": calibration_bundle["uncalibrated_metrics"],
                "calibration_curve": calibration_bundle["uncalibrated_curve"],
            },
            "comparisons": [
                {
                    "method": result.method,
                    "display_name": result.display_name,
                    "metrics": result.metrics,
                    "calibration_curve": result.calibration_curve,
                }
                for result in calibration_bundle["calibration_results"]
            ],
            "best_method": best_calibrated_result.method,
            "best_display_name": best_calibrated_result.display_name,
            "best_metrics": best_calibrated_result.metrics,
        },
        "threshold_tuning": threshold_payload,
        "results": {
            result.name: {
                "metrics": result.metrics,
                "confusion_matrix": result.confusion_matrix,
                "classification_report": result.classification_report,
            }
            for result in results
        },
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as handle:
        json.dump(metrics_payload, handle, indent=2)

    return {
        "best_model_name": best_result.name,
        "best_calibrated_method": best_calibrated_result.method,
        "best_calibrated_model_path": CALIBRATED_MODEL_PATH,
        "artifact_path": ARTIFACT_PATH,
        "metrics_path": METRICS_PATH,
        "comparison_path": COMPARISON_PATH,
        "calibration_comparison_path": CALIBRATION_COMPARISON_PATH,
        "thresholds_path": PROJECT_ROOT / "models" / "risk_thresholds.json",
        "comparison_dataframe": comparison_df,
        "calibration_dataframe": calibration_bundle["calibration_dataframe"],
        "artifact": artifact,
        "calibrated_artifact": calibrated_artifact,
    }


def load_training_metrics(metrics_path: Path | None = None) -> Dict[str, object]:
    """Load the saved comparison metrics for the Streamlit dashboard."""

    path = metrics_path or METRICS_PATH
    if not path.exists():
        raise FileNotFoundError(f"Metrics file not found at {path}. Train the models first.")
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    """Train the models when the module is run as a script."""

    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    results = train_and_compare_models()
    print(f"Best model: {results['best_model_name']}")
    print(f"Best calibrated model: {results['best_calibrated_method']}")
    print(f"Saved model artifact: {results['artifact_path']}")
    print(f"Saved calibrated model: {results['best_calibrated_model_path']}")
    print(f"Saved metrics: {results['metrics_path']}")


if __name__ == "__main__":
    main()
