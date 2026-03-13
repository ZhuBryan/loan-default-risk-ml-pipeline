from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    APPROVED,
    DENIED,
    FLAGGED,
    NEGATIVE_CLASS,
    POSITIVE_CLASS,
    RANDOM_SEED,
    TEST_RATIO,
    TRAIN_RATIO,
    UNLABELED_CLASS,
    VAL_RATIO,
)


APPLICATION_COLUMNS = [
    "applicant_id",
    "stated_monthly_income",
    "documented_monthly_income",
    "loan_amount",
    "employment_status",
    "bank_ending_balance",
    "bank_has_overdrafts",
    "bank_has_consistent_deposits",
    "monthly_withdrawals",
    "monthly_deposits",
    "num_documents_submitted",
]
TRAINING_ONLY_COLUMNS = [
    "rule_based_score",
    "rule_based_decision",
    "actual_outcome",
    "days_to_default",
]
REQUIRED_COLUMNS = APPLICATION_COLUMNS + TRAINING_ONLY_COLUMNS
BOOLEAN_LIKE_COLUMNS = ["bank_has_overdrafts", "bank_has_consistent_deposits"]
NON_NEGATIVE_COLUMNS = [
    "stated_monthly_income",
    "documented_monthly_income",
    "loan_amount",
    "bank_ending_balance",
    "monthly_withdrawals",
    "monthly_deposits",
    "num_documents_submitted",
]

EMPLOYMENT_ORDER = ["employed", "self_employed", "unemployed"]
DOCUMENTATION_STATUS_ORDER = ["verified_or_close", "large_mismatch", "missing_docs"]
LOAN_AMOUNT_OPTIONS = np.array([300, 500, 1000, 1500, 2000, 3000, 5000], dtype=int)
LOAN_AMOUNT_PROBABILITIES = np.array([0.1, 0.15, 0.25, 0.2, 0.15, 0.1, 0.05], dtype=float)

FEATURE_COLUMNS = [
    "stated_monthly_income",
    "documented_income_filled",
    "documented_income_missing",
    "verified_income_ratio",
    "income_gap_pct",
    "large_income_mismatch",
    "loan_amount",
    "loan_to_stated_income",
    "loan_to_documented_income",
    "affordability_tight",
    "affordability_very_tight",
    "bank_ending_balance",
    "bank_balance_to_loan",
    "bank_balance_to_income",
    "low_balance_flag",
    "bank_has_overdrafts_f",
    "bank_has_consistent_deposits_f",
    "monthly_withdrawals",
    "monthly_deposits",
    "withdrawal_to_deposit_ratio",
    "high_burn_rate",
    "net_cash_flow",
    "net_cash_flow_to_income",
    "num_documents_submitted",
    "employment_employed",
    "employment_self_employed",
    "employment_unemployed",
    "missing_docs_x_overdraft",
    "overdraft_x_high_burn",
    "unemployed_x_low_balance",
]

FEATURE_LABELS = {
    "stated_monthly_income": "Stated monthly income",
    "documented_income_filled": "Documented monthly income",
    "documented_income_missing": "Missing documented income",
    "verified_income_ratio": "Documented-to-stated income ratio",
    "income_gap_pct": "Income gap percent",
    "large_income_mismatch": "Large income mismatch flag",
    "loan_amount": "Requested loan amount",
    "loan_to_stated_income": "Loan-to-stated-income ratio",
    "loan_to_documented_income": "Loan-to-documented-income ratio",
    "affordability_tight": "Loan exceeds 30% of stated income",
    "affordability_very_tight": "Loan exceeds 45% of stated income",
    "bank_ending_balance": "Bank ending balance",
    "bank_balance_to_loan": "Bank balance to loan ratio",
    "bank_balance_to_income": "Bank balance to income ratio",
    "low_balance_flag": "Low bank balance flag",
    "bank_has_overdrafts_f": "Has overdrafts",
    "bank_has_consistent_deposits_f": "Consistent deposits",
    "monthly_withdrawals": "Monthly withdrawals",
    "monthly_deposits": "Monthly deposits",
    "withdrawal_to_deposit_ratio": "Withdrawal-to-deposit ratio",
    "high_burn_rate": "High burn-rate flag",
    "net_cash_flow": "Monthly net cash flow",
    "net_cash_flow_to_income": "Net cash flow to income ratio",
    "num_documents_submitted": "Documents submitted",
    "employment_employed": "Employment: employed",
    "employment_self_employed": "Employment: self employed",
    "employment_unemployed": "Employment: unemployed",
    "missing_docs_x_overdraft": "Missing docs plus overdrafts",
    "overdraft_x_high_burn": "Overdrafts plus high burn rate",
    "unemployed_x_low_balance": "Unemployed plus low balance",
}


@dataclass(frozen=True)
class DatasetSplits:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


@dataclass(frozen=True)
class Standardizer:
    means: pd.Series
    stds: pd.Series

    def transform(self, feature_frame: pd.DataFrame) -> pd.DataFrame:
        missing_columns = [column for column in self.means.index if column not in feature_frame.columns]
        if missing_columns:
            raise ValueError(f"Missing feature columns for standardization: {missing_columns}")
        ordered_frame = feature_frame.loc[:, self.means.index]
        return (ordered_frame - self.means) / self.stds

    def to_dict(self) -> dict[str, dict[str, float]]:
        return {
            "means": {column: float(value) for column, value in self.means.items()},
            "stds": {column: float(value) for column, value in self.stds.items()},
        }

    @classmethod
    def from_dict(cls, payload: dict[str, dict[str, float]]) -> Standardizer:
        return cls(
            means=pd.Series(payload["means"], dtype=float),
            stds=pd.Series(payload["stds"], dtype=float),
        )


def _scalar_value(value: object) -> object:
    return value.item() if isinstance(value, np.generic) else value


def _require_columns(df: pd.DataFrame, required_columns: list[str], *, context: str) -> None:
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(f"{context} is missing required columns: {missing_columns}")


def _validate_categorical_values(series: pd.Series, allowed_values: list[str], *, column_name: str) -> None:
    observed_values = {_scalar_value(value) for value in series.dropna().unique().tolist()}
    invalid_values = sorted((value for value in observed_values if value not in allowed_values), key=str)
    if invalid_values:
        raise ValueError(f"{column_name} contains unsupported values: {invalid_values}")


def _validate_boolean_like(series: pd.Series, *, column_name: str) -> None:
    observed_values = {_scalar_value(value) for value in series.dropna().unique().tolist()}
    invalid_values = sorted((value for value in observed_values if value not in {0, 1, False, True}), key=str)
    if invalid_values:
        raise ValueError(f"{column_name} must contain only boolean-like values; found {invalid_values}")


def _validate_non_negative(series: pd.Series, *, column_name: str) -> None:
    numeric = pd.to_numeric(series, errors="coerce")
    invalid_numeric = series[numeric.isna() & series.notna()]
    if not invalid_numeric.empty:
        raise ValueError(f"{column_name} must be numeric.")
    negative_values = numeric[numeric < 0]
    if not negative_values.empty:
        raise ValueError(f"{column_name} must be non-negative.")


def validate_application_schema(df: pd.DataFrame) -> None:
    _require_columns(df, APPLICATION_COLUMNS, context="Application frame")
    _validate_categorical_values(df["employment_status"], EMPLOYMENT_ORDER, column_name="employment_status")
    for column in BOOLEAN_LIKE_COLUMNS:
        _validate_boolean_like(df[column], column_name=column)
    for column in NON_NEGATIVE_COLUMNS:
        _validate_non_negative(df[column], column_name=column)


def validate_dataset_schema(df: pd.DataFrame) -> None:
    validate_application_schema(df)
    _require_columns(df, TRAINING_ONLY_COLUMNS, context="Training dataset")
    _validate_categorical_values(df["rule_based_decision"], [APPROVED, FLAGGED, DENIED], column_name="rule_based_decision")
    _validate_categorical_values(
        df["actual_outcome"],
        [NEGATIVE_CLASS, POSITIVE_CLASS, UNLABELED_CLASS],
        column_name="actual_outcome",
    )
    _validate_non_negative(df["days_to_default"], column_name="days_to_default")


def _safe_ratio(
    numerator: pd.Series,
    denominator: pd.Series,
    *,
    denominator_floor: float = 1.0,
    lower: float = 0.0,
    upper: float = 5.0,
) -> pd.Series:
    return (numerator / denominator.clip(lower=denominator_floor)).clip(lower=lower, upper=upper)


def _split_counts(group_size: int) -> tuple[int, int, int]:
    ratios = np.array([TRAIN_RATIO, VAL_RATIO, TEST_RATIO], dtype=float)
    counts = np.floor(ratios * group_size).astype(int)
    remainder = group_size - int(counts.sum())

    if remainder > 0:
        fractional = ratios * group_size - counts
        for index in np.argsort(fractional)[::-1][:remainder]:
            counts[index] += 1

    if group_size >= 3:
        for target_index in range(3):
            if counts[target_index] != 0:
                continue
            donor_index = int(np.argmax(counts))
            if counts[donor_index] > 1:
                counts[donor_index] -= 1
                counts[target_index] += 1

    return int(counts[0]), int(counts[1]), int(counts[2])


def generate_dataset(output_path: Path, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_rows = 2000

    employment = rng.choice(EMPLOYMENT_ORDER, n_rows, p=[0.6, 0.3, 0.1])
    stated_income = np.where(
        employment == "employed",
        rng.normal(5000, 1500, n_rows),
        np.where(
            employment == "self_employed",
            rng.normal(4500, 2000, n_rows),
            rng.normal(1500, 800, n_rows),
        ),
    )
    stated_income = np.clip(stated_income, 500, 25000).round(0)

    has_docs = rng.random(n_rows) > 0.15
    misrepresents = rng.random(n_rows) < 0.05
    documented_income = np.where(
        has_docs,
        np.where(
            misrepresents,
            stated_income * rng.uniform(0.2, 0.4, n_rows),
            stated_income * rng.uniform(0.9, 1.05, n_rows),
        ),
        np.nan,
    )

    loan_amount = rng.choice(LOAN_AMOUNT_OPTIONS, n_rows, p=LOAN_AMOUNT_PROBABILITIES)
    bank_balance = np.clip(rng.normal(2000, 1500, n_rows), 0, 15000).round(0)
    has_overdrafts = rng.random(n_rows) < np.where(bank_balance < 500, 0.6, 0.1)
    consistent_deposits = rng.random(n_rows) < np.where(employment == "employed", 0.8, 0.4)
    monthly_deposits = np.where(has_docs, documented_income, stated_income) * rng.uniform(0.85, 1.0, n_rows)
    monthly_withdrawals = monthly_deposits * rng.uniform(0.3, 0.95, n_rows)
    num_docs = np.where(has_docs, rng.choice([1, 2], n_rows, p=[0.4, 0.6]), 0)

    income_verification_score = np.where(
        ~has_docs,
        0,
        np.where(
            misrepresents,
            0,
            np.where(np.abs(stated_income - documented_income) / stated_income <= 0.1, 95, 40),
        ),
    )
    income_level_score = np.where(
        stated_income >= 3 * loan_amount,
        90,
        np.where(stated_income >= 2 * loan_amount, 45, 0),
    )
    account_stability_score = (
        np.where(bank_balance > 500, 40, 10)
        + np.where(~has_overdrafts, 30, 0)
        + np.where(consistent_deposits, 30, 0)
    ).clip(0, 100)
    employment_score = np.where(employment == "employed", 100, np.where(employment == "self_employed", 60, 20))
    dti_score = np.where(
        monthly_deposits > 0,
        np.clip(100 - (monthly_withdrawals / monthly_deposits * 100), 0, 100),
        50,
    )

    rule_score = (
        income_verification_score * 0.30
        + income_level_score * 0.25
        + account_stability_score * 0.20
        + employment_score * 0.15
        + dti_score * 0.10
    ).round(1)
    rule_decision = np.where(rule_score >= 75, APPROVED, np.where(rule_score >= 50, FLAGGED, DENIED))

    real_risk = (
        0.25 * np.where(has_docs & ~misrepresents, 0, 1)
        + 0.25 * np.where(loan_amount <= stated_income * 0.3, 0, 1)
        + 0.20 * np.where(has_overdrafts, 1, 0)
        + 0.10 * np.where(employment == "unemployed", 1, 0)
        + 0.10 * np.where(bank_balance < 500, 1, 0)
        + 0.10 * np.where(monthly_withdrawals / np.maximum(monthly_deposits, 1) > 0.8, 1, 0)
    )
    default_probability = 1.0 / (1.0 + np.exp(-5.0 * (real_risk - 0.45)))
    defaults = rng.random(n_rows) < default_probability
    ongoing = rng.random(n_rows) < 0.08
    actual_outcome = np.where(ongoing, UNLABELED_CLASS, np.where(defaults, POSITIVE_CLASS, NEGATIVE_CLASS))
    days_to_default = np.where(actual_outcome == POSITIVE_CLASS, rng.integers(15, 180, n_rows), np.nan)

    dataset = pd.DataFrame(
        {
            "applicant_id": [f"APP-{index:04d}" for index in range(n_rows)],
            "stated_monthly_income": stated_income,
            "documented_monthly_income": pd.Series(documented_income).round(0),
            "loan_amount": loan_amount,
            "employment_status": employment,
            "bank_ending_balance": bank_balance,
            "bank_has_overdrafts": has_overdrafts,
            "bank_has_consistent_deposits": consistent_deposits,
            "monthly_withdrawals": pd.Series(monthly_withdrawals).round(0),
            "monthly_deposits": pd.Series(monthly_deposits).round(0),
            "num_documents_submitted": num_docs,
            "rule_based_score": rule_score,
            "rule_based_decision": rule_decision,
            "actual_outcome": actual_outcome,
            "days_to_default": days_to_default,
        }
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(output_path, index=False)
    return dataset


def load_dataset(path: Path) -> pd.DataFrame:
    dataset = pd.read_csv(path)
    validate_dataset_schema(dataset)
    return dataset


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    validate_application_schema(df)
    engineered = df.copy()

    stated_income = engineered["stated_monthly_income"].astype(float).clip(lower=1.0)
    documented_income = engineered["documented_monthly_income"].astype(float)
    documented_income_filled = documented_income.fillna(stated_income)
    loan_amount = engineered["loan_amount"].astype(float).clip(lower=1.0)
    bank_balance = engineered["bank_ending_balance"].astype(float)
    monthly_deposits = engineered["monthly_deposits"].astype(float).clip(lower=1.0)
    monthly_withdrawals = engineered["monthly_withdrawals"].astype(float)

    verified_income_ratio = _safe_ratio(documented_income_filled, stated_income, upper=3.0)
    income_gap_pct = ((stated_income - documented_income_filled) / stated_income).clip(lower=-3.0, upper=3.0)
    loan_to_stated_income = _safe_ratio(loan_amount, stated_income, upper=5.0)
    loan_to_documented_income = _safe_ratio(loan_amount, documented_income_filled, upper=5.0)
    withdrawal_to_deposit_ratio = _safe_ratio(monthly_withdrawals, monthly_deposits, upper=5.0)
    net_cash_flow = monthly_deposits - monthly_withdrawals
    net_cash_flow_to_income = (net_cash_flow / stated_income).clip(lower=-5.0, upper=5.0)
    bank_balance_to_loan = _safe_ratio(bank_balance, loan_amount, upper=10.0)
    bank_balance_to_income = _safe_ratio(bank_balance, stated_income, upper=10.0)

    engineered = engineered.assign(
        documented_income_filled=documented_income_filled,
        documented_income_missing=documented_income.isna().astype(float),
        verified_income_ratio=verified_income_ratio,
        income_gap_pct=income_gap_pct,
        large_income_mismatch=(documented_income.notna() & (verified_income_ratio < 0.5)).astype(float),
        loan_to_stated_income=loan_to_stated_income,
        loan_to_documented_income=loan_to_documented_income,
        affordability_tight=(loan_to_stated_income > 0.30).astype(float),
        affordability_very_tight=(loan_to_stated_income > 0.45).astype(float),
        bank_balance_to_loan=bank_balance_to_loan,
        bank_balance_to_income=bank_balance_to_income,
        low_balance_flag=(bank_balance < 500).astype(float),
        bank_has_overdrafts_f=engineered["bank_has_overdrafts"].astype(float),
        bank_has_consistent_deposits_f=engineered["bank_has_consistent_deposits"].astype(float),
        withdrawal_to_deposit_ratio=withdrawal_to_deposit_ratio,
        high_burn_rate=(withdrawal_to_deposit_ratio > 0.80).astype(float),
        net_cash_flow=net_cash_flow,
        net_cash_flow_to_income=net_cash_flow_to_income,
        employment_employed=(engineered["employment_status"] == "employed").astype(float),
        employment_self_employed=(engineered["employment_status"] == "self_employed").astype(float),
        employment_unemployed=(engineered["employment_status"] == "unemployed").astype(float),
    )

    engineered["missing_docs_x_overdraft"] = engineered["documented_income_missing"] * engineered["bank_has_overdrafts_f"]
    engineered["overdraft_x_high_burn"] = engineered["bank_has_overdrafts_f"] * engineered["high_burn_rate"]
    engineered["unemployed_x_low_balance"] = engineered["employment_unemployed"] * engineered["low_balance_flag"]
    engineered["documentation_status"] = np.where(
        engineered["documented_income_missing"] == 1.0,
        "missing_docs",
        np.where(engineered["large_income_mismatch"] == 1.0, "large_mismatch", "verified_or_close"),
    )

    if "actual_outcome" in engineered.columns:
        engineered["is_resolved"] = engineered["actual_outcome"].isin([NEGATIVE_CLASS, POSITIVE_CLASS])
        engineered["is_default"] = (engineered["actual_outcome"] == POSITIVE_CLASS).astype(int)

    return engineered


def split_resolved_frames(
    resolved_df: pd.DataFrame,
    label_col: str = "is_default",
    seed: int = RANDOM_SEED,
) -> DatasetSplits:
    if label_col not in resolved_df.columns:
        raise ValueError(f"Resolved frame is missing label column: {label_col}")
    if resolved_df.empty:
        raise ValueError("Resolved frame must contain at least one row.")

    rng = np.random.default_rng(seed)
    train_indices: list[int] = []
    validation_indices: list[int] = []
    test_indices: list[int] = []

    for _, group in resolved_df.groupby(label_col, sort=True):
        group_indices = group.index.to_numpy(copy=True)
        rng.shuffle(group_indices)

        n_train, n_validation, _ = _split_counts(len(group_indices))
        train_indices.extend(group_indices[:n_train].tolist())
        validation_indices.extend(group_indices[n_train : n_train + n_validation].tolist())
        test_indices.extend(group_indices[n_train + n_validation :].tolist())

    return DatasetSplits(
        train=resolved_df.loc[train_indices].sample(frac=1.0, random_state=seed).reset_index(drop=True),
        validation=resolved_df.loc[validation_indices].sample(frac=1.0, random_state=seed).reset_index(drop=True),
        test=resolved_df.loc[test_indices].sample(frac=1.0, random_state=seed).reset_index(drop=True),
    )


def build_feature_frame(df: pd.DataFrame, include_employment: bool = True) -> pd.DataFrame:
    feature_columns = FEATURE_COLUMNS.copy()
    if not include_employment:
        feature_columns = [column for column in feature_columns if not column.startswith("employment_")]
        feature_columns = [column for column in feature_columns if column != "unemployed_x_low_balance"]
    return df.loc[:, feature_columns].copy()


def fit_standardizer(feature_frame: pd.DataFrame) -> Standardizer:
    means = feature_frame.mean()
    stds = feature_frame.std(ddof=0).replace(0, 1.0)
    return Standardizer(means=means, stds=stds)


def apply_standardizer(
    feature_frame: pd.DataFrame,
    means_or_standardizer: Standardizer | pd.Series,
    stds: pd.Series | None = None,
) -> pd.DataFrame:
    if isinstance(means_or_standardizer, Standardizer):
        return means_or_standardizer.transform(feature_frame)
    if stds is None:
        raise TypeError("stds is required when passing means and stds separately.")
    return Standardizer(means=means_or_standardizer, stds=stds).transform(feature_frame)


def prepare_frames(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    validate_dataset_schema(df)
    full_df = engineer_features(df)
    resolved_df = full_df[full_df["actual_outcome"].isin([NEGATIVE_CLASS, POSITIVE_CLASS])].copy()
    ongoing_df = full_df[full_df["actual_outcome"] == UNLABELED_CLASS].copy()
    return full_df, resolved_df, ongoing_df
