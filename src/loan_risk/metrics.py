from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import APPROVED, DENIED, FLAGGED


@dataclass(frozen=True)
class ThresholdSelectionConfig:
    approval_tolerance: float = 0.05
    min_threshold: float = 0.05
    max_threshold: float = 0.95
    grid_size: int = 241
    fallback_pool_size: int = 20

    def __post_init__(self) -> None:
        if self.approval_tolerance < 0:
            raise ValueError("approval_tolerance must be non-negative.")
        if not 0.0 <= self.min_threshold < self.max_threshold <= 1.0:
            raise ValueError("Threshold bounds must satisfy 0 <= min_threshold < max_threshold <= 1.")
        if self.grid_size < 2:
            raise ValueError("grid_size must be at least 2.")
        if self.fallback_pool_size < 1:
            raise ValueError("fallback_pool_size must be at least 1.")


@dataclass(frozen=True)
class PolicyThresholds:
    approve_threshold: float
    deny_threshold: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.approve_threshold < self.deny_threshold <= 1.0:
            raise ValueError("Thresholds must satisfy 0 <= approve_threshold < deny_threshold <= 1.")

    def to_dict(self) -> dict[str, float]:
        return {
            "approve_threshold": self.approve_threshold,
            "deny_threshold": self.deny_threshold,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, float]) -> PolicyThresholds:
        return cls(
            approve_threshold=float(payload["approve_threshold"]),
            deny_threshold=float(payload["deny_threshold"]),
        )


@dataclass(frozen=True)
class ConfusionMatrix:
    tp: int
    fp: int
    tn: int
    fn: int

    def to_dict(self) -> dict[str, int]:
        return {"tp": self.tp, "fp": self.fp, "tn": self.tn, "fn": self.fn}


@dataclass(frozen=True)
class BinaryMetrics:
    precision: float
    recall: float
    f1: float
    auc_roc: float
    false_positive_rate: float
    false_negative_rate: float
    approval_rate: float
    intervention_rate: float
    confusion_matrix: ConfusionMatrix

    def to_record(self) -> dict[str, float | dict[str, int]]:
        return {
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "auc_roc": self.auc_roc,
            "false_positive_rate": self.false_positive_rate,
            "false_negative_rate": self.false_negative_rate,
            "approval_rate": self.approval_rate,
            "intervention_rate": self.intervention_rate,
            "confusion_matrix": self.confusion_matrix.to_dict(),
        }


def roc_auc_score(y_true: np.ndarray, scores: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int).reshape(-1)
    scores = np.asarray(scores, dtype=float).reshape(-1)

    if y_true.shape[0] != scores.shape[0]:
        raise ValueError("y_true and scores must have the same length.")

    positive_mask = y_true == 1
    negative_mask = y_true == 0
    n_positive = int(positive_mask.sum())
    n_negative = int(negative_mask.sum())
    if n_positive == 0 or n_negative == 0:
        return float("nan")

    ranks = pd.Series(scores).rank(method="average").to_numpy()
    auc = (ranks[positive_mask].sum() - (n_positive * (n_positive + 1) / 2.0)) / (n_positive * n_negative)
    return float(auc)


def confusion_counts(y_true: np.ndarray, positive_predictions: np.ndarray) -> ConfusionMatrix:
    y_true = np.asarray(y_true, dtype=int).reshape(-1)
    positive_predictions = np.asarray(positive_predictions, dtype=bool).reshape(-1)

    if y_true.shape[0] != positive_predictions.shape[0]:
        raise ValueError("y_true and positive_predictions must have the same length.")

    return ConfusionMatrix(
        tp=int(np.sum((y_true == 1) & positive_predictions)),
        fp=int(np.sum((y_true == 0) & positive_predictions)),
        tn=int(np.sum((y_true == 0) & (~positive_predictions))),
        fn=int(np.sum((y_true == 1) & (~positive_predictions))),
    )


def precision_recall_f1(confusion: ConfusionMatrix) -> tuple[float, float, float]:
    precision = confusion.tp / (confusion.tp + confusion.fp) if confusion.tp + confusion.fp else 0.0
    recall = confusion.tp / (confusion.tp + confusion.fn) if confusion.tp + confusion.fn else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def evaluate_binary_classification(
    y_true: np.ndarray,
    risk_scores: np.ndarray,
    positive_predictions: np.ndarray,
) -> BinaryMetrics:
    y_true = np.asarray(y_true, dtype=int).reshape(-1)
    risk_scores = np.asarray(risk_scores, dtype=float).reshape(-1)
    positive_predictions = np.asarray(positive_predictions, dtype=bool).reshape(-1)

    if not (y_true.shape[0] == risk_scores.shape[0] == positive_predictions.shape[0]):
        raise ValueError("All metric inputs must have the same length.")

    confusion = confusion_counts(y_true, positive_predictions)
    precision, recall, f1 = precision_recall_f1(confusion)
    false_positive_rate = confusion.fp / (confusion.fp + confusion.tn) if (confusion.fp + confusion.tn) else 0.0
    false_negative_rate = confusion.fn / (confusion.fn + confusion.tp) if (confusion.fn + confusion.tp) else 0.0
    approval_rate = 1.0 - float(np.mean(positive_predictions))

    return BinaryMetrics(
        precision=precision,
        recall=recall,
        f1=f1,
        auc_roc=roc_auc_score(y_true, risk_scores),
        false_positive_rate=false_positive_rate,
        false_negative_rate=false_negative_rate,
        approval_rate=approval_rate,
        intervention_rate=1.0 - approval_rate,
        confusion_matrix=confusion,
    )


def select_policy_thresholds(
    probabilities: np.ndarray,
    y_true: np.ndarray,
    baseline_approval_rate: float,
    baseline_deny_rate: float,
    config: ThresholdSelectionConfig | None = None,
) -> tuple[PolicyThresholds, BinaryMetrics]:
    probabilities = np.asarray(probabilities, dtype=float).reshape(-1)
    y_true = np.asarray(y_true, dtype=int).reshape(-1)
    config = config or ThresholdSelectionConfig()

    if probabilities.shape[0] != y_true.shape[0]:
        raise ValueError("probabilities and y_true must have the same length.")

    lower = float(max(probabilities.min(initial=0.0), config.min_threshold))
    upper = float(min(probabilities.max(initial=1.0), config.max_threshold))
    if lower >= upper:
        threshold_grid = np.array([float(np.median(probabilities))])
    else:
        threshold_grid = np.linspace(lower, upper, config.grid_size)

    candidate_rows: list[dict[str, float | BinaryMetrics]] = []
    for threshold in threshold_grid:
        metrics = evaluate_binary_classification(y_true, probabilities, probabilities >= threshold)
        candidate_rows.append(
            {
                "threshold": float(threshold),
                "metrics": metrics,
                "approval_gap": abs(metrics.approval_rate - baseline_approval_rate),
            }
        )

    acceptable = [row for row in candidate_rows if row["approval_gap"] <= config.approval_tolerance]
    fallback_count = min(config.fallback_pool_size, len(candidate_rows))
    search_pool = acceptable if acceptable else sorted(candidate_rows, key=lambda row: row["approval_gap"])[:fallback_count]

    # Keep the business policy near the baseline's volume, then optimize for default capture.
    best_row = max(
        search_pool,
        key=lambda row: (
            row["metrics"].f1,
            row["metrics"].recall,
            row["metrics"].precision,
            -row["approval_gap"],
        ),
    )

    deny_quantile = float(np.clip(1.0 - baseline_deny_rate, 0.0, 1.0))
    deny_threshold = float(np.quantile(probabilities, deny_quantile))
    deny_threshold = max(deny_threshold, float(best_row["threshold"]) + 1e-6)
    deny_threshold = min(deny_threshold, 1.0)

    thresholds = PolicyThresholds(
        approve_threshold=float(best_row["threshold"]),
        deny_threshold=deny_threshold,
    )
    return thresholds, best_row["metrics"]


def make_policy_decisions(probabilities: np.ndarray, thresholds: PolicyThresholds) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=float).reshape(-1)
    decisions = np.full(probabilities.shape[0], FLAGGED, dtype=object)
    decisions[probabilities < thresholds.approve_threshold] = APPROVED
    decisions[probabilities >= thresholds.deny_threshold] = DENIED
    return decisions
