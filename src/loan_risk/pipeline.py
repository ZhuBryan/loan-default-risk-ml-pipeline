from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch

from .config import APPROVED, ARTIFACT_DIR, DATA_PATH, DENIED, FIGURE_DIR, FLAGGED, OUTPUT_DIR, RANDOM_SEED
from .data import (
    DatasetSplits,
    FEATURE_LABELS,
    Standardizer,
    apply_standardizer,
    build_feature_frame,
    fit_standardizer,
    generate_dataset,
    load_dataset,
    prepare_frames,
    split_resolved_frames,
)
from .inference import LoanDecisionPolicy
from .metrics import (
    BinaryMetrics,
    PolicyThresholds,
    ThresholdSelectionConfig,
    evaluate_binary_classification,
    make_policy_decisions,
    roc_auc_score,
    select_policy_thresholds,
)
from .models import LogisticRiskModel, MLPRiskModel, TrainingConfig, local_feature_attributions, predict_probabilities, train_classifier
from .reporting import (
    format_float,
    format_pct,
    markdown_table,
    save_confusion_matrices,
    save_eda_overview,
    save_fairness_plot,
    save_feature_importance,
    save_local_explanation,
    save_probability_distributions,
)


@dataclass(frozen=True)
class CandidateSelectionConfig:
    f1_tolerance: float = 0.0
    auc_tolerance: float = 0.0

    def __post_init__(self) -> None:
        if self.f1_tolerance < 0 or self.auc_tolerance < 0:
            raise ValueError("Candidate selection tolerances must be non-negative.")


@dataclass(frozen=True)
class PipelineSettings:
    threshold_selection: ThresholdSelectionConfig = field(default_factory=ThresholdSelectionConfig)
    candidate_selection: CandidateSelectionConfig = field(default_factory=CandidateSelectionConfig)
    importance_repeats: int = 5

    def __post_init__(self) -> None:
        if self.importance_repeats < 1:
            raise ValueError("importance_repeats must be at least 1.")


@dataclass(frozen=True)
class FeatureMatrices:
    standardizer: Standardizer
    feature_names: list[str]
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    full: pd.DataFrame


@dataclass(frozen=True)
class CandidateSpec:
    name: str
    model_factory: Callable[[int], torch.nn.Module]
    training_config: TrainingConfig
    selection_note: str
    explainability_rank: int


@dataclass
class CandidateResult:
    spec: CandidateSpec
    model: torch.nn.Module
    thresholds: PolicyThresholds
    validation_metrics: BinaryMetrics
    history: list[dict[str, float]]

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def selection_note(self) -> str:
        return self.spec.selection_note

    @property
    def explainability_rank(self) -> int:
        return self.spec.explainability_rank


def _ensure_output_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


def _build_candidate_specs(positive_weight: float) -> list[CandidateSpec]:
    return [
        CandidateSpec(
            name="Logistic regression",
            model_factory=LogisticRiskModel,
            training_config=TrainingConfig(
                learning_rate=0.04,
                weight_decay=0.02,
                epochs=1500,
                patience=120,
                pos_weight=positive_weight,
                seed=1,
            ),
            selection_note="Audit-friendly linear model with engineered interactions.",
            explainability_rank=0,
        ),
        CandidateSpec(
            name="MLP challenger",
            model_factory=MLPRiskModel,
            training_config=TrainingConfig(
                learning_rate=0.01,
                weight_decay=0.001,
                epochs=1200,
                patience=100,
                pos_weight=positive_weight,
                seed=2,
            ),
            selection_note="Higher-capacity nonlinear challenger used as a check on missed interactions.",
            explainability_rank=1,
        ),
    ]


def _prepare_feature_matrices(full_df: pd.DataFrame, splits: DatasetSplits) -> FeatureMatrices:
    train_raw = build_feature_frame(splits.train)
    validation_raw = build_feature_frame(splits.validation)
    test_raw = build_feature_frame(splits.test)
    full_raw = build_feature_frame(full_df)

    standardizer = fit_standardizer(train_raw)
    return FeatureMatrices(
        standardizer=standardizer,
        feature_names=train_raw.columns.tolist(),
        train=apply_standardizer(train_raw, standardizer),
        validation=apply_standardizer(validation_raw, standardizer),
        test=apply_standardizer(test_raw, standardizer),
        full=apply_standardizer(full_raw, standardizer),
    )


def _baseline_metrics(frame: pd.DataFrame) -> BinaryMetrics:
    baseline_risk_scores = 1.0 - (frame["rule_based_score"].astype(float).to_numpy() / 100.0)
    baseline_predictions = frame["rule_based_decision"].to_numpy() != APPROVED
    return evaluate_binary_classification(frame["is_default"].to_numpy(), baseline_risk_scores, baseline_predictions)


def _train_candidate(
    spec: CandidateSpec,
    matrices: FeatureMatrices,
    y_train: np.ndarray,
    y_validation: np.ndarray,
    baseline_approval_rate: float,
    baseline_deny_rate: float,
    threshold_config: ThresholdSelectionConfig,
) -> CandidateResult:
    torch.manual_seed(spec.training_config.seed)
    model = spec.model_factory(len(matrices.feature_names))
    training_run = train_classifier(
        model,
        matrices.train.to_numpy(dtype=np.float32),
        y_train,
        matrices.validation.to_numpy(dtype=np.float32),
        y_validation,
        spec.training_config,
    )

    validation_probabilities = predict_probabilities(training_run.model, matrices.validation.to_numpy(dtype=np.float32))
    thresholds, validation_metrics = select_policy_thresholds(
        validation_probabilities,
        y_validation,
        baseline_approval_rate,
        baseline_deny_rate,
        config=threshold_config,
    )
    return CandidateResult(
        spec=spec,
        model=training_run.model,
        thresholds=thresholds,
        validation_metrics=validation_metrics,
        history=training_run.history,
    )

def _choose_candidate(
    candidates: list[CandidateResult],
    selection_config: CandidateSelectionConfig,
) -> tuple[CandidateResult, str]:
    best_performing = max(candidates, key=lambda candidate: (candidate.validation_metrics.f1, candidate.validation_metrics.auc_roc))
    competitive_candidates = [
        candidate
        for candidate in candidates
        if candidate.validation_metrics.f1 >= best_performing.validation_metrics.f1 - selection_config.f1_tolerance
        and candidate.validation_metrics.auc_roc >= best_performing.validation_metrics.auc_roc - selection_config.auc_tolerance
    ]
    selected = max(
        competitive_candidates,
        key=lambda candidate: (
            candidate.validation_metrics.f1,
            candidate.validation_metrics.recall,
            candidate.validation_metrics.auc_roc,
            -candidate.explainability_rank,
        ),
    )

    if selected.name == best_performing.name and selected.explainability_rank == 0:
        reason = f"Chose {selected.name} because it had the strongest validation performance under the business-aware threshold policy while also being the cleanest model to explain."
    elif selected.name == best_performing.name:
        reason = (
            f"Chose {selected.name} because it had the strongest validation F1 and default recall under the business-aware threshold policy. "
            "I kept interpretability by pairing it with global permutation importance and applicant-level local attributions."
        )
    else:
        reason = (
            f"Chose {selected.name} because its validation performance was effectively tied with the alternative, "
            "and the simpler explanation path made it easier to defend."
        )
    return selected, reason


def _candidate_table(candidates: list[CandidateResult]) -> pd.DataFrame:
    table = pd.DataFrame(
        [
            {
                "model": candidate.name,
                "precision": candidate.validation_metrics.precision,
                "recall": candidate.validation_metrics.recall,
                "f1": candidate.validation_metrics.f1,
                "auc_roc": candidate.validation_metrics.auc_roc,
                "approval_rate": candidate.validation_metrics.approval_rate,
                "note": candidate.selection_note,
            }
            for candidate in candidates
        ]
    )
    return table.sort_values(["f1", "auc_roc"], ascending=False).reset_index(drop=True)


def _fairness_summary(scored_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    for policy_name, decision_column in [("baseline", "rule_based_decision"), ("model", "model_decision")]:
        for employment_status, group in scored_df.groupby("employment_status", observed=False):
            resolved_group = group[group["is_resolved"]]
            approved_group = group[group[decision_column] == APPROVED]
            approved_resolved = resolved_group[resolved_group[decision_column] == APPROVED]
            rows.append(
                {
                    "policy": policy_name,
                    "employment_status": employment_status,
                    "applicants": int(len(group)),
                    "approval_rate": float((group[decision_column] == APPROVED).mean()),
                    "review_rate": float((group[decision_column] == FLAGGED).mean()),
                    "denial_rate": float((group[decision_column] == DENIED).mean()),
                    "portfolio_default_rate": float(resolved_group["is_default"].mean()) if not resolved_group.empty else float("nan"),
                    "approved_book_default_rate": float(approved_resolved["is_default"].mean()) if not approved_resolved.empty else float("nan"),
                    "approved_resolved_count": int(len(approved_resolved)),
                    "approved_count": int(len(approved_group)),
                }
            )
    return pd.DataFrame(rows)


def _permutation_importance(
    model: torch.nn.Module,
    standardized_features: pd.DataFrame,
    labels: np.ndarray,
    repeats: int = 5,
    seed: int = 0,
) -> pd.DataFrame:
    feature_matrix = standardized_features.to_numpy(dtype=np.float32, copy=True)
    baseline_auc = roc_auc_score(labels, predict_probabilities(model, feature_matrix))
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | str]] = []

    # Shuffle one column in place at a time so importance stays linear in feature count instead of copying the whole frame repeatedly.
    for column_index, column_name in enumerate(standardized_features.columns):
        original_column = feature_matrix[:, column_index].copy()
        auc_drops: list[float] = []
        for _ in range(repeats):
            shuffled_column = original_column.copy()
            rng.shuffle(shuffled_column)
            feature_matrix[:, column_index] = shuffled_column
            permuted_auc = roc_auc_score(labels, predict_probabilities(model, feature_matrix))
            auc_drops.append(baseline_auc - permuted_auc)
        feature_matrix[:, column_index] = original_column
        rows.append(
            {
                "feature": column_name,
                "feature_label": FEATURE_LABELS.get(column_name, column_name),
                "importance": float(np.mean(auc_drops)),
            }
        )

    return pd.DataFrame(rows).sort_values("importance", ascending=False).reset_index(drop=True)


def _feature_phrase(feature: str, value: float, direction: str) -> str:
    if direction == "risk":
        if feature == "loan_to_stated_income":
            return f"loan request is {value:.0%} of stated monthly income"
        if feature == "loan_to_documented_income":
            return f"loan request is {value:.0%} of documented income"
        if feature == "withdrawal_to_deposit_ratio":
            return f"withdrawals consume {value:.0%} of monthly deposits"
        if feature == "documented_income_missing":
            return "documented income is missing"
        if feature == "large_income_mismatch":
            return "stated and documented income disagree materially"
        if feature == "bank_has_overdrafts_f":
            return "account shows overdrafts"
        if feature == "affordability_tight":
            return "loan request is above the 30% affordability comfort line"
        if feature == "affordability_very_tight":
            return "loan request is above the 45% affordability stress line"
        if feature == "bank_ending_balance":
            return f"ending balance is only ${value:,.0f}"
        if feature == "low_balance_flag":
            return "ending balance is below $500"
        if feature == "high_burn_rate":
            return "cash burn rate is above 80% of deposits"
        if feature == "num_documents_submitted":
            count = int(round(value))
            if count == 0:
                return "no documents were submitted"
            suffix = "document" if count == 1 else "documents"
            verb = "was" if count == 1 else "were"
            return f"only {count} {suffix} {verb} submitted"
        if feature == "employment_unemployed":
            return "the applicant is unemployed"
    else:
        if feature == "bank_has_consistent_deposits_f":
            return "deposit behavior is consistent"
        if feature == "net_cash_flow":
            return f"net monthly cash flow stays positive (${value:,.0f})"
        if feature == "bank_balance_to_loan":
            return f"ending balance still covers {value:.1f}x of the requested loan"
        if feature == "verified_income_ratio":
            return f"documented income is close to stated income ({value:.0%})"
        if feature == "documented_income_filled":
            return f"documented monthly income is ${value:,.0f}"
        if feature == "num_documents_submitted":
            count = int(round(value))
            suffix = "document" if count == 1 else "documents"
            verb = "was" if count == 1 else "were"
            return f"{count} {suffix} {verb} submitted"
        if feature == "employment_employed":
            return "the applicant is employed"
        if feature == "stated_monthly_income":
            return f"stated monthly income is ${value:,.0f}"

    label = FEATURE_LABELS.get(feature, feature.replace("_", " "))
    if abs(value) >= 1000:
        return f"{label.lower()} = ${value:,.0f}"
    return f"{label.lower()} = {value:.2f}"


def _select_explanation_row(scored_df: pd.DataFrame, thresholds: PolicyThresholds) -> pd.Series:
    flagged_rows = scored_df[scored_df["model_decision"] == FLAGGED]
    if not flagged_rows.empty:
        near_boundary = flagged_rows[flagged_rows["model_default_probability"] < thresholds.deny_threshold - 0.02]
        if not near_boundary.empty:
            return near_boundary.sort_values("model_default_probability", ascending=False).iloc[0]
        return flagged_rows.sort_values("model_default_probability", ascending=False).iloc[0]

    non_approved = scored_df[scored_df["model_decision"] != APPROVED]
    if not non_approved.empty:
        return non_approved.sort_values("model_default_probability", ascending=False).iloc[0]
    return scored_df.sort_values("model_default_probability", ascending=False).iloc[0]


def _build_explanation(
    model: torch.nn.Module,
    explanation_row: pd.Series,
    standardizer: Standardizer,
) -> tuple[pd.DataFrame, str]:
    raw_feature_frame = build_feature_frame(explanation_row.to_frame().T)
    standardized_frame = apply_standardizer(raw_feature_frame, standardizer)
    contribution_df = local_feature_attributions(
        model,
        standardized_frame.iloc[0],
        raw_feature_frame.iloc[0],
        FEATURE_LABELS,
    )

    risk_drivers = contribution_df[contribution_df["contribution"] > 0].head(3)
    if risk_drivers.empty:
        risk_drivers = contribution_df.head(3)

    protective_candidates = contribution_df[
        contribution_df["feature"].isin(
            [
                "bank_has_consistent_deposits_f",
                "net_cash_flow",
                "bank_balance_to_loan",
                "verified_income_ratio",
                "documented_income_filled",
                "num_documents_submitted",
                "employment_employed",
                "stated_monthly_income",
            ]
        )
        & (contribution_df["contribution"] < 0)
    ].sort_values("contribution").head(2)

    risk_text = "; ".join(_feature_phrase(row.feature, float(row.value), "risk") for row in risk_drivers.itertuples())
    if protective_candidates.empty:
        protective_text = "a few smaller stabilizers kept it out of an automatic denial"
    else:
        protective_text = "; ".join(
            _feature_phrase(row.feature, float(row.value), "protective") for row in protective_candidates.itertuples()
        )

    probability = float(explanation_row["model_default_probability"])
    decision = str(explanation_row["model_decision"])
    if decision == FLAGGED:
        ending = f"It stayed in manual review instead of auto-deny because {protective_text}."
    elif decision == DENIED:
        ending = f"Even with some offsets ({protective_text}), the risk stayed high enough for an automatic denial."
    else:
        ending = f"Those risks were outweighed by protective signals such as {protective_text}."

    explanation_text = (
        f"{explanation_row['applicant_id']} was assigned a {probability:.1%} default probability. "
        f"The main risk drivers were {risk_text}. "
        f"{ending}"
    )
    return contribution_df, explanation_text

def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    frame.to_csv(path, index=False)


def _metrics_row(policy: str, metrics: BinaryMetrics) -> dict[str, float | str]:
    record = metrics.to_record().copy()
    record.pop("confusion_matrix")
    record["policy"] = policy
    return record


def _write_policy_artifacts(
    policy: LoanDecisionPolicy,
    baseline_test: BinaryMetrics,
    model_test: BinaryMetrics,
    artifact_path: Path,
) -> None:
    policy.save(artifact_path)
    metadata = {
        **policy.metadata(),
        "baseline_test": _metrics_row("baseline", baseline_test),
        "model_test": _metrics_row("model", model_test),
    }
    (ARTIFACT_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def _signed_pct(value: float) -> str:
    if pd.isna(value):
        return "n/a"
    return f"{value:+.1%}"


def _fairness_row(fairness_df: pd.DataFrame, policy: str, employment_status: str) -> pd.Series:
    rows = fairness_df[
        (fairness_df["policy"] == policy) & (fairness_df["employment_status"] == employment_status)
    ]
    if rows.empty:
        return pd.Series({"approval_rate": float("nan"), "approved_book_default_rate": float("nan")})
    return rows.iloc[0]


def _write_report(
    *,
    dataset_df: pd.DataFrame,
    ongoing_df: pd.DataFrame,
    baseline_test: BinaryMetrics,
    model_test: BinaryMetrics,
    candidate_table: pd.DataFrame,
    chosen_candidate: CandidateResult,
    selection_reason: str,
    fairness_df: pd.DataFrame,
    explanation_text: str,
) -> str:
    delta_defaults_caught = model_test.confusion_matrix.tp - baseline_test.confusion_matrix.tp
    delta_false_positives = model_test.confusion_matrix.fp - baseline_test.confusion_matrix.fp

    fairness_pivot = fairness_df.pivot(index="employment_status", columns="policy", values="approval_rate")
    approval_gap_self_employed = float(fairness_pivot.loc["self_employed", "model"] - fairness_pivot.loc["employed", "model"])
    baseline_gap_self_employed = float(fairness_pivot.loc["self_employed", "baseline"] - fairness_pivot.loc["employed", "baseline"])

    metric_rows = [
        [
            "Baseline",
            format_float(baseline_test.precision),
            format_float(baseline_test.recall),
            format_float(baseline_test.f1),
            format_float(baseline_test.auc_roc),
            format_pct(baseline_test.false_positive_rate),
            format_pct(baseline_test.false_negative_rate),
            format_pct(baseline_test.approval_rate),
        ],
        [
            "Chosen model",
            format_float(model_test.precision),
            format_float(model_test.recall),
            format_float(model_test.f1),
            format_float(model_test.auc_roc),
            format_pct(model_test.false_positive_rate),
            format_pct(model_test.false_negative_rate),
            format_pct(model_test.approval_rate),
        ],
    ]

    fairness_rows = []
    for employment_status in ["employed", "self_employed", "unemployed"]:
        baseline_row = _fairness_row(fairness_df, "baseline", employment_status)
        model_row = _fairness_row(fairness_df, "model", employment_status)
        fairness_rows.append(
            [
                employment_status,
                format_pct(float(baseline_row["approval_rate"])),
                format_pct(float(model_row["approval_rate"])),
                format_pct(float(baseline_row["approved_book_default_rate"])),
                format_pct(float(model_row["approved_book_default_rate"])),
            ]
        )

    return f"""# Loan Default Risk Report

## Executive Summary
- Chosen deployment model: **{chosen_candidate.name}**.
- {selection_reason}
- On the held-out test set, the model changed default capture by **{delta_defaults_caught:+d} applicants** and false positives by **{delta_false_positives:+d} applicants** relative to the baseline, while keeping approval volume close.
- I excluded `rule_based_score` and `rule_based_decision` from training features on purpose, so the model learns from raw applicant behavior rather than inheriting the legacy policy.

## Data Handling Choices
- The dataset contains **{len(dataset_df):,} applications**, including **{len(ongoing_df):,} ongoing / unlabeled cases**.
- I trained and evaluated only on resolved outcomes (`repaid` vs `defaulted`) because `ongoing` rows are censored labels. I still scored the ongoing rows after training so the repo includes a realistic current-portfolio output.
- Missing documented income was treated as a signal, not just a nuisance: the model gets both an explicit missingness flag and a filled numeric value so it can separate "no docs" from "low income".
- Class imbalance is handled with a positive-class loss weight instead of naive oversampling, which keeps the learned coefficients more stable while still prioritizing default recall.

![EDA overview](figures/eda_overview.png)

## Model Selection
I trained two candidates:

{markdown_table(
    ["Model", "Val Precision", "Val Recall", "Val F1", "Val AUC", "Val Approval Rate"],
    [
        [
            row["model"],
            format_float(float(row["precision"])),
            format_float(float(row["recall"])),
            format_float(float(row["f1"])),
            format_float(float(row["auc_roc"])),
            format_pct(float(row["approval_rate"])),
        ]
        for row in candidate_table.to_dict(orient="records")
    ],
)}

Why {chosen_candidate.name} won:
- {selection_reason}
- I kept logistic regression as an audit-friendly benchmark, but the final choice goes to the model with the strongest validation default-capture metrics.
- The saved policy artifact includes the trained weights, feature order, standardizer, and thresholds, so offline analysis and deployment scoring use the same contract.

## Held-Out Test Comparison
{markdown_table(
    ["Policy", "Precision", "Recall", "F1", "AUC-ROC", "False Positive Rate", "False Negative Rate", "Approval Rate"],
    metric_rows,
)}

Business interpretation:
- The baseline is conservative but blunt: it blocks risk with rough thresholds and explicitly penalizes self-employed applicants.
- The model uses a business-aware threshold chosen on validation data to preserve a similar approval rate while increasing separation between safe and risky applicants.
- That makes the deployment question less about abstract accuracy and more about whether the policy catches more real defaults for comparable customer friction.

![Confusion matrices](figures/confusion_matrices.png)

![Risk distributions](figures/risk_distributions.png)

## Explainability
- Final policy thresholds were chosen on the validation split to maximize default-class F1 while keeping approval volume within five points of the baseline:
  - Approve if `p(default) < {chosen_candidate.thresholds.approve_threshold:.3f}`
  - Deny if `p(default) >= {chosen_candidate.thresholds.deny_threshold:.3f}`
  - Otherwise flag for manual review
- Because the final model is nonlinear, I added an interpretability layer: validation-set permutation importance for global behavior and gradient x input local attributions for applicant-level explanations.
- The importance chart below shows the global drivers of risk using validation-set permutation importance.
- Example applicant explanation: {explanation_text}

![Feature importance](figures/feature_importance.png)

![Local explanation](figures/local_explanation.png)

## Fairness Across Employment Status
{markdown_table(
    ["Employment group", "Baseline approval", "Model approval", "Baseline approved-book default", "Model approved-book default"],
    fairness_rows,
)}

Key takeaway:
- The baseline approval gap between self-employed and employed applicants is **{_signed_pct(baseline_gap_self_employed)}**.
- The model approval gap between self-employed and employed applicants is **{_signed_pct(approval_gap_self_employed)}**.
- That matters because the prompt says self-employed applicants default at about the same rate as employed applicants. A model that keeps widening that gap would be hard to defend.

![Fairness analysis](figures/fairness_analysis.png)

## Recommendation
- I would ship the selected model as a **challenger behind manual review**, not as a silent replacement on day one.
- The first thing likely to go wrong in production is **label delay and distribution shift**: this dataset resolves quickly, but in the real world defaults can take longer to surface and recession conditions can move the base rate fast.
- The right first-week production work is threshold monitoring, calibration drift checks, and a dashboard that breaks outcomes down by employment group and documentation status.

## What I Would Do With More Time
- Add a survival-analysis or delayed-label framework for the `ongoing` population instead of simply excluding it from supervised metrics.
- Backtest multiple business cost curves instead of matching baseline approval volume with a single operating point.
- Run a formal fairness mitigation experiment, for example comparing the current model to a version that drops `employment_status` entirely.
"""

def run_pipeline(data_path: Path = DATA_PATH, settings: PipelineSettings | None = None) -> dict[str, object]:
    settings = settings or PipelineSettings()
    _ensure_output_dirs()

    dataset_df = load_dataset(data_path) if data_path.exists() else generate_dataset(data_path)
    full_df, resolved_df, ongoing_df = prepare_frames(dataset_df)
    splits = split_resolved_frames(resolved_df)
    matrices = _prepare_feature_matrices(full_df, splits)

    y_train = splits.train["is_default"].to_numpy(dtype=np.float32)
    y_validation = splits.validation["is_default"].to_numpy(dtype=np.float32)
    y_test = splits.test["is_default"].to_numpy(dtype=np.float32)

    positive_weight = float((len(y_train) - y_train.sum()) / max(y_train.sum(), 1.0))
    baseline_approval_rate = float((splits.validation["rule_based_decision"] == APPROVED).mean())
    baseline_deny_rate = float((splits.validation["rule_based_decision"] == DENIED).mean())

    candidate_specs = _build_candidate_specs(positive_weight)
    candidates = [
        _train_candidate(
            spec,
            matrices,
            y_train,
            y_validation,
            baseline_approval_rate,
            baseline_deny_rate,
            settings.threshold_selection,
        )
        for spec in candidate_specs
    ]
    chosen_candidate, selection_reason = _choose_candidate(candidates, settings.candidate_selection)
    candidate_table = _candidate_table(candidates)

    baseline_test = _baseline_metrics(splits.test)
    chosen_probabilities_test = predict_probabilities(chosen_candidate.model, matrices.test.to_numpy(dtype=np.float32))
    chosen_decisions_test = make_policy_decisions(chosen_probabilities_test, chosen_candidate.thresholds)
    model_test = evaluate_binary_classification(
        y_test,
        chosen_probabilities_test,
        chosen_decisions_test != APPROVED,
    )

    deployed_policy = LoanDecisionPolicy(
        model_name=chosen_candidate.name,
        model=chosen_candidate.model,
        feature_names=matrices.feature_names,
        standardizer=matrices.standardizer,
        thresholds=chosen_candidate.thresholds,
        selection_reason=selection_reason,
    )
    artifact_path = ARTIFACT_DIR / "chosen_model.pt"
    _write_policy_artifacts(deployed_policy, baseline_test, model_test, artifact_path)
    loaded_policy = LoanDecisionPolicy.load(artifact_path)

    baseline_scores_full = 1.0 - full_df["rule_based_score"].astype(float).to_numpy() / 100.0
    scored_predictions = loaded_policy.score_applications(dataset_df)

    scored_df = full_df.copy()
    scored_df["baseline_risk_score"] = baseline_scores_full
    scored_df["model_default_probability"] = scored_predictions["model_default_probability"].to_numpy()
    scored_df["model_decision"] = scored_predictions["model_decision"].to_numpy()

    fairness_df = _fairness_summary(scored_df)
    importance_df = _permutation_importance(
        loaded_policy.model,
        matrices.validation,
        y_validation,
        repeats=settings.importance_repeats,
        seed=RANDOM_SEED,
    )

    explanation_row = _select_explanation_row(scored_df, loaded_policy.thresholds)
    explanation_contributions, explanation_text = _build_explanation(
        loaded_policy.model,
        explanation_row,
        matrices.standardizer,
    )

    save_eda_overview(full_df, resolved_df, FIGURE_DIR / "eda_overview.png")
    save_probability_distributions(
        y_test.astype(int),
        1.0 - splits.test["rule_based_score"].astype(float).to_numpy() / 100.0,
        chosen_probabilities_test,
        FIGURE_DIR / "risk_distributions.png",
    )
    save_confusion_matrices(
        baseline_test.confusion_matrix.to_dict(),
        model_test.confusion_matrix.to_dict(),
        FIGURE_DIR / "confusion_matrices.png",
    )
    save_feature_importance(importance_df, FIGURE_DIR / "feature_importance.png")
    save_fairness_plot(fairness_df, FIGURE_DIR / "fairness_analysis.png")
    save_local_explanation(explanation_contributions, FIGURE_DIR / "local_explanation.png", str(explanation_row["applicant_id"]))

    _write_csv(OUTPUT_DIR / "model_selection.csv", candidate_table)
    _write_csv(OUTPUT_DIR / "feature_importance.csv", importance_df)
    _write_csv(OUTPUT_DIR / "fairness_summary.csv", fairness_df)
    _write_csv(
        OUTPUT_DIR / "test_metrics.csv",
        pd.DataFrame([
            _metrics_row("baseline", baseline_test),
            _metrics_row("model", model_test),
        ]),
    )
    _write_csv(
        OUTPUT_DIR / "scored_applications.csv",
        scored_df[
            [
                "applicant_id",
                "employment_status",
                "actual_outcome",
                "rule_based_score",
                "rule_based_decision",
                "model_default_probability",
                "model_decision",
            ]
        ],
    )
    _write_csv(
        OUTPUT_DIR / "ongoing_applications_scored.csv",
        scored_df[scored_df["actual_outcome"] == "ongoing"][
            ["applicant_id", "employment_status", "model_default_probability", "model_decision"]
        ],
    )
    _write_csv(
        OUTPUT_DIR / "example_explanation.csv",
        explanation_contributions[
            ["feature", "feature_label", "value", "local_weight", "contribution", "absolute_contribution"]
        ],
    )

    report_text = _write_report(
        dataset_df=dataset_df,
        ongoing_df=ongoing_df,
        baseline_test=baseline_test,
        model_test=model_test,
        candidate_table=candidate_table,
        chosen_candidate=chosen_candidate,
        selection_reason=selection_reason,
        fairness_df=fairness_df,
        explanation_text=explanation_text,
    )
    (OUTPUT_DIR / "final_report.md").write_text(report_text, encoding="utf-8")
    (OUTPUT_DIR / "example_explanation.md").write_text(explanation_text + "\n", encoding="utf-8")

    return {
        "chosen_model": chosen_candidate.name,
        "selection_reason": selection_reason,
        "artifact_path": str(artifact_path),
        "baseline_test": baseline_test.to_record(),
        "model_test": model_test.to_record(),
        "thresholds": loaded_policy.thresholds.to_dict(),
    }
