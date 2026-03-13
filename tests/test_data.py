from pathlib import Path
import sys
import unittest

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from loan_risk.config import APPROVED, DENIED, NEGATIVE_CLASS, POSITIVE_CLASS
from loan_risk.data import engineer_features, split_resolved_frames, validate_dataset_schema


class DataTests(unittest.TestCase):
    def _application_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "applicant_id": [f"APP-{index:04d}" for index in range(10)],
                "stated_monthly_income": [5200, 4600, 1800, 5100, 4300, 1600, 5400, 4700, 1700, 5000],
                "documented_monthly_income": [5100, 4400, None, 5000, 4200, None, 5350, 4600, None, 4950],
                "loan_amount": [1000, 1500, 500, 1200, 1800, 600, 1100, 1600, 700, 1400],
                "employment_status": [
                    "employed",
                    "self_employed",
                    "unemployed",
                    "employed",
                    "self_employed",
                    "unemployed",
                    "employed",
                    "self_employed",
                    "unemployed",
                    "employed",
                ],
                "bank_ending_balance": [1800, 900, 200, 1600, 800, 150, 2100, 1100, 250, 1700],
                "bank_has_overdrafts": [False, False, True, False, True, True, False, False, True, False],
                "bank_has_consistent_deposits": [True, True, False, True, False, False, True, True, False, True],
                "monthly_withdrawals": [3200, 2900, 1200, 3100, 3000, 1250, 3300, 2800, 1300, 3150],
                "monthly_deposits": [5000, 4300, 1500, 4900, 4100, 1450, 5200, 4500, 1550, 5000],
                "num_documents_submitted": [2, 2, 0, 2, 1, 0, 2, 2, 0, 2],
            }
        )

    def _training_frame(self) -> pd.DataFrame:
        frame = self._application_frame().copy()
        frame["rule_based_score"] = [82, 58, 36, 80, 52, 30, 84, 55, 34, 81]
        frame["rule_based_decision"] = [APPROVED, "flagged_for_review", DENIED, APPROVED, "flagged_for_review", DENIED, APPROVED, "flagged_for_review", DENIED, APPROVED]
        frame["actual_outcome"] = [NEGATIVE_CLASS, POSITIVE_CLASS, POSITIVE_CLASS, NEGATIVE_CLASS, POSITIVE_CLASS, POSITIVE_CLASS, NEGATIVE_CLASS, NEGATIVE_CLASS, POSITIVE_CLASS, NEGATIVE_CLASS]
        frame["days_to_default"] = [float("nan"), 45.0, 60.0, float("nan"), 75.0, 90.0, float("nan"), float("nan"), 35.0, float("nan")]
        return frame

    def test_engineer_features_supports_application_only_frames(self) -> None:
        engineered = engineer_features(self._application_frame())
        self.assertIn("loan_to_stated_income", engineered.columns)
        self.assertIn("documentation_status", engineered.columns)
        self.assertNotIn("is_default", engineered.columns)

    def test_validate_dataset_schema_rejects_unknown_employment_status(self) -> None:
        frame = self._training_frame()
        frame.loc[0, "employment_status"] = "contractor"
        with self.assertRaises(ValueError):
            validate_dataset_schema(frame)

    def test_split_resolved_frames_preserves_rows_and_non_empty_splits(self) -> None:
        engineered = engineer_features(self._training_frame())
        splits = split_resolved_frames(engineered)
        total_rows = len(splits.train) + len(splits.validation) + len(splits.test)
        self.assertEqual(total_rows, len(engineered))
        self.assertGreater(len(splits.train), 0)
        self.assertGreater(len(splits.validation), 0)
        self.assertGreater(len(splits.test), 0)


if __name__ == "__main__":
    unittest.main()
