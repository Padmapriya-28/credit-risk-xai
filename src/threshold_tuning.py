"""Threshold tuning utilities for dynamic risk band selection."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS_PATH = PROJECT_ROOT / "models" / "risk_thresholds.json"

DEFAULT_THRESHOLDS = {
    "low_to_medium": 0.30,
    "medium_to_high": 0.70,
}


@dataclass
class ThresholdScore:
    """Store the score for a threshold pair."""

    low_to_medium: float
    medium_to_high: float
    business_cost: float
    high_risk_precision: float
    high_risk_recall: float
    high_risk_f1: float
    confusion_matrix: List[List[int]]
    false_positives: int
    false_negatives: int


def assign_risk_band(probability: float, low_to_medium: float, medium_to_high: float) -> str:
    """Map a probability to Low, Medium, or High risk band."""

    if probability < low_to_medium:
        return "Low Risk"
    if probability < medium_to_high:
        return "Medium Risk"
    return "High Risk"


def _score_threshold_pair(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    low_to_medium: float,
    medium_to_high: float,
    false_negative_cost: float,
    false_positive_cost: float,
) -> ThresholdScore:
    """Score a single threshold pair using high-risk classification metrics and cost."""

    high_risk_pred = (probabilities >= medium_to_high).astype(int)
    high_risk_true = (y_true == 1).astype(int)

    precision = precision_score(high_risk_true, high_risk_pred, zero_division=0)
    recall = recall_score(high_risk_true, high_risk_pred, zero_division=0)
    f1 = f1_score(high_risk_true, high_risk_pred, zero_division=0)

    matrix = confusion_matrix(high_risk_true, high_risk_pred).tolist()
    tn, fp, fn, tp = matrix[0][0], matrix[0][1], matrix[1][0], matrix[1][1]

    business_cost = (false_negative_cost * fn) + (false_positive_cost * fp)

    return ThresholdScore(
        low_to_medium=low_to_medium,
        medium_to_high=medium_to_high,
        business_cost=float(business_cost),
        high_risk_precision=float(precision),
        high_risk_recall=float(recall),
        high_risk_f1=float(f1),
        confusion_matrix=matrix,
        false_positives=int(fp),
        false_negatives=int(fn),
    )


def _build_threshold_candidates(
    low_candidates: Iterable[float] | None,
    high_candidates: Iterable[float] | None,
) -> Tuple[List[float], List[float]]:
    """Create candidate thresholds for the search grid."""

    if low_candidates is None:
        low_candidates = np.arange(0.10, 0.61, 0.05)
    if high_candidates is None:
        high_candidates = np.arange(0.40, 0.91, 0.05)

    low_list = [float(value) for value in low_candidates]
    high_list = [float(value) for value in high_candidates]
    return low_list, high_list


def tune_thresholds(
    probabilities: np.ndarray,
    y_true: np.ndarray,
    low_candidates: Iterable[float] | None = None,
    high_candidates: Iterable[float] | None = None,
    false_negative_cost: float = 10.0,
    false_positive_cost: float = 1.0,
) -> Dict[str, object]:
    """Search threshold combinations and select the best pair using cost and recall."""

    low_list, high_list = _build_threshold_candidates(low_candidates, high_candidates)

    scores: List[ThresholdScore] = []
    for low_threshold in low_list:
        for high_threshold in high_list:
            if low_threshold >= high_threshold:
                continue
            scores.append(
                _score_threshold_pair(
                    y_true=y_true,
                    probabilities=probabilities,
                    low_to_medium=low_threshold,
                    medium_to_high=high_threshold,
                    false_negative_cost=false_negative_cost,
                    false_positive_cost=false_positive_cost,
                )
            )

    if not scores:
        raise ValueError("No valid threshold combinations were evaluated.")

    best_score = min(
        scores,
        key=lambda result: (
            result.business_cost,
            -result.high_risk_recall,
            -result.high_risk_f1,
        ),
    )

    fixed_score = _score_threshold_pair(
        y_true=y_true,
        probabilities=probabilities,
        low_to_medium=DEFAULT_THRESHOLDS["low_to_medium"],
        medium_to_high=DEFAULT_THRESHOLDS["medium_to_high"],
        false_negative_cost=false_negative_cost,
        false_positive_cost=false_positive_cost,
    )

    cost_curve = []
    for high_threshold in high_list:
        best_for_high = min(
            (score for score in scores if score.medium_to_high == high_threshold),
            key=lambda result: (
                result.business_cost,
                -result.high_risk_recall,
                -result.high_risk_f1,
            ),
        )
        cost_curve.append(
            {
                "medium_to_high": best_for_high.medium_to_high,
                "best_low_to_medium": best_for_high.low_to_medium,
                "business_cost": best_for_high.business_cost,
                "high_risk_recall": best_for_high.high_risk_recall,
                "high_risk_f1": best_for_high.high_risk_f1,
            }
        )

    top_combinations = sorted(
        scores,
        key=lambda result: (
            result.business_cost,
            -result.high_risk_recall,
            -result.high_risk_f1,
        ),
    )[:10]

    def score_to_dict(score: ThresholdScore) -> Dict[str, object]:
        return {
            "low_to_medium": score.low_to_medium,
            "medium_to_high": score.medium_to_high,
            "business_cost": score.business_cost,
            "high_risk_precision": score.high_risk_precision,
            "high_risk_recall": score.high_risk_recall,
            "high_risk_f1": score.high_risk_f1,
            "confusion_matrix": score.confusion_matrix,
            "false_positives": score.false_positives,
            "false_negatives": score.false_negatives,
        }

    return {
        "best_thresholds": {
            "low_to_medium": best_score.low_to_medium,
            "medium_to_high": best_score.medium_to_high,
        },
        "best_metrics": score_to_dict(best_score),
        "fixed_thresholds": DEFAULT_THRESHOLDS,
        "fixed_metrics": score_to_dict(fixed_score),
        "top_combinations": [score_to_dict(score) for score in top_combinations],
        "cost_curve": cost_curve,
        "business_costs": {
            "false_negative": float(false_negative_cost),
            "false_positive": float(false_positive_cost),
        },
    }


def save_thresholds(payload: Dict[str, object], path: Path | None = None) -> Path:
    """Persist the tuned thresholds so the prediction service can reuse them."""

    output_path = path or THRESHOLDS_PATH
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return output_path


def load_thresholds(path: Path | None = None) -> Dict[str, object]:
    """Load tuned thresholds if they exist; otherwise return defaults."""

    input_path = path or THRESHOLDS_PATH
    if not input_path.exists():
        return {
            "best_thresholds": DEFAULT_THRESHOLDS,
            "fixed_thresholds": DEFAULT_THRESHOLDS,
            "source": "default",
        }

    with open(input_path, "r", encoding="utf-8") as handle:
        return json.load(handle)
