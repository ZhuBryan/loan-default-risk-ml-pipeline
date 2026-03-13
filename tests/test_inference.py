from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
import torch


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from loan_risk.data import build_feature_frame, engineer_features, fit_standardizer
from loan_risk.inference import LoanDecisionPolicy
from loan_risk.metrics import PolicyThresholds
from loan_risk.models import create_model


class InferenceTests(unittest.TestCase):
    def _application_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "applicant_id": ["APP-2000", "APP-2001", "APP-2002"],
                "stated_monthly_income": [5200, 3100, 1800],
                "documented_monthly_income": [5100, 2900, None],
                "loan_amount": [1200, 1500, 700],
                "employment_status": ["employed", "self_employed", "unemployed"],
                "bank_ending_balance": [1800, 900, 200],
                "bank_has_overdrafts": [False, False, True],
                "bank_has_consistent_deposits": [True, True, False],
                "monthly_withdrawals": [3200, 2500, 1250],
                "monthly_deposits": [5000, 3300, 1450],
                "num_documents_submitted": [2, 2, 0],
            }
        )

    def test_policy_artifact_round_trip_scores_identically(self) -> None:
        applications = self._application_frame()
        engineered = engineer_features(applications)
        feature_frame = build_feature_frame(engineered)
        standardizer = fit_standardizer(feature_frame)

        model = create_model("Logistic regression", feature_frame.shape[1])
        with torch.no_grad():
            model.linear.weight.fill_(0.05)
            model.linear.bias.fill_(-0.25)

        policy = LoanDecisionPolicy(
            model_name="Logistic regression",
            model=model,
            feature_names=feature_frame.columns.tolist(),
            standardizer=standardizer,
            thresholds=PolicyThresholds(approve_threshold=0.45, deny_threshold=0.75),
            selection_reason="Round-trip test policy.",
        )
        original_scores = policy.score_applications(applications)

        artifact_path = ROOT_DIR / "outputs" / "test_policy_roundtrip.pt"
        try:
            policy.save(artifact_path)
            loaded_policy = LoanDecisionPolicy.load(artifact_path)
            loaded_scores = loaded_policy.score_applications(applications)
        finally:
            if artifact_path.exists():
                artifact_path.unlink()

        np.testing.assert_allclose(
            original_scores["model_default_probability"].to_numpy(),
            loaded_scores["model_default_probability"].to_numpy(),
            rtol=1e-6,
            atol=1e-6,
        )
        self.assertListEqual(
            original_scores["model_decision"].tolist(),
            loaded_scores["model_decision"].tolist(),
        )


if __name__ == "__main__":
    unittest.main()
