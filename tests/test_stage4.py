from __future__ import annotations

import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from ee541_rul.stage4 import decide_learning_rate, decide_single_candidate


class StageFourTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = {
            "minimum_rmse_improvement_percent": 1.0,
            "maximum_mae_deterioration_percent": 1.0,
            "near_failure_absolute_bias_tolerance_cycles": 2.0,
        }

    def test_selects_best_qualifying_learning_rate(self) -> None:
        baseline = _result(30.0, 20.0, -3.0, 0.001)
        candidates = {
            "LR_0.0003": _result(29.0, 19.8, -4.0, 0.0003),
            "LR_0.003": _result(28.0, 19.5, -3.0, 0.003),
        }
        decision = decide_learning_rate(baseline, candidates, self.config)
        self.assertEqual(decision["selected_run"], "LR_0.003")
        self.assertEqual(decision["selected_learning_rate"], 0.003)

    def test_retains_baseline_when_gain_is_too_small(self) -> None:
        baseline = _result(30.0, 20.0, -3.0, 0.001)
        candidates = {
            "LR_0.0003": _result(29.8, 19.8, -3.0, 0.0003),
            "LR_0.003": _result(30.5, 20.2, -3.0, 0.003),
        }
        decision = decide_learning_rate(baseline, candidates, self.config)
        self.assertEqual(decision["selected_run"], "BASE_LR_0.001")
        self.assertEqual(decision["selected_learning_rate"], 0.001)

    def test_single_candidate_requires_gain_and_guardrails(self) -> None:
        baseline = _result(30.0, 20.0, -3.0, 0.001)
        candidate = _result(29.0, 20.1, -4.0, 0.001)
        decision = decide_single_candidate(baseline, candidate, self.config)
        self.assertTrue(decision["select_candidate"])

        unsafe = _result(28.0, 20.5, -3.0, 0.001)
        unsafe_decision = decide_single_candidate(baseline, unsafe, self.config)
        self.assertFalse(unsafe_decision["select_candidate"])


def _result(rmse: float, mae: float, near_bias: float, learning_rate: float) -> dict:
    return {
        "learning_rate": learning_rate,
        "validation_metrics": {
            "overall": {"rmse": rmse, "mae": mae},
            "rul_bands": {
                "near_failure_0_30": {"signed_bias": near_bias},
            },
        },
    }


if __name__ == "__main__":
    unittest.main()
