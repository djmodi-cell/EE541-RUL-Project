from __future__ import annotations

import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from ee541_rul.stage5 import summarize_seed_runs


class StageFiveTests(unittest.TestCase):
    def test_seed_summary_reports_mean_and_population_deviation(self) -> None:
        runs = {
            "seed_1": _result(10.0, 8.0, -1.0, 100.0),
            "seed_2": _result(12.0, 10.0, 1.0, 300.0),
        }
        summary = summarize_seed_runs(runs)
        self.assertEqual(summary["run_count"], 2)
        self.assertEqual(summary["metrics"]["rmse"]["mean"], 11.0)
        self.assertEqual(
            summary["metrics"]["rmse"]["population_standard_deviation"], 1.0
        )
        self.assertEqual(summary["metrics"]["nasa_score"]["mean"], 200.0)


def _result(rmse: float, mae: float, bias: float, nasa: float) -> dict:
    return {
        "validation_metrics": {
            "overall": {
                "rmse": rmse,
                "mae": mae,
                "signed_bias": bias,
                "nasa_score": nasa,
            }
        }
    }


if __name__ == "__main__":
    unittest.main()
