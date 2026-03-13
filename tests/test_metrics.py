from pathlib import Path
import sys
import unittest

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from loan_risk.metrics import PolicyThresholds, ThresholdSelectionConfig, make_policy_decisions, select_policy_thresholds


class MetricsTests(unittest.TestCase):
    def test_policy_thresholds_validate_order(self) -> None:
        with self.assertRaises(ValueError):
            PolicyThresholds(approve_threshold=0.8, deny_threshold=0.7)

    def test_select_policy_thresholds_returns_usable_policy(self) -> None:
        probabilities = np.array([0.05, 0.12, 0.18, 0.31, 0.42, 0.53, 0.67, 0.74, 0.88, 0.94])
        y_true = np.array([0, 0, 0, 0, 1, 0, 1, 1, 1, 1])

        thresholds, metrics = select_policy_thresholds(
            probabilities,
            y_true,
            baseline_approval_rate=0.5,
            baseline_deny_rate=0.2,
            config=ThresholdSelectionConfig(approval_tolerance=0.2, grid_size=51),
        )
        decisions = make_policy_decisions(probabilities, thresholds)

        self.assertLess(thresholds.approve_threshold, thresholds.deny_threshold)
        self.assertEqual(len(decisions), len(probabilities))
        self.assertLessEqual(abs(metrics.approval_rate - 0.5), 0.2)


if __name__ == "__main__":
    unittest.main()
