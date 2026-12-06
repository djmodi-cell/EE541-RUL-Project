from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from ee541_rul.stage3 import (
    decide_long_window_comparison,
    decide_window_comparison,
    filter_aligned_arrays,
)


class StageThreeTests(unittest.TestCase):
    def test_filter_preserves_alignment(self) -> None:
        arrays = {
            "cycle": np.asarray([30, 49, 50, 51]),
            "target": np.asarray([4.0, 3.0, 2.0, 1.0]),
            "summary": np.arange(8).reshape(4, 2),
        }
        filtered = filter_aligned_arrays(arrays, minimum_cycle=50)
        np.testing.assert_array_equal(filtered["cycle"], [50, 51])
        np.testing.assert_array_equal(filtered["target"], [2.0, 1.0])
        np.testing.assert_array_equal(filtered["summary"], [[4, 5], [6, 7]])

    def test_w30_is_selected_within_simplicity_margin(self) -> None:
        config = {
            "shorter_window_margin_percent": 1.0,
            "minimum_w50_improvement_to_trigger_w80_percent": 2.0,
            "maximum_mae_deterioration_percent": 1.0,
            "near_failure_absolute_bias_tolerance_cycles": 2.0,
        }
        w30 = _result(rmse=10.05, mae=8.0, near_bias=1.0)
        w50 = _result(rmse=10.0, mae=8.0, near_bias=1.0)
        decision = decide_window_comparison(w30, w50, config)
        self.assertEqual(decision["selected_window"], 30)
        self.assertFalse(decision["run_w80"])

    def test_w80_is_triggered_only_by_clear_w50_gain(self) -> None:
        config = {
            "shorter_window_margin_percent": 1.0,
            "minimum_w50_improvement_to_trigger_w80_percent": 2.0,
            "maximum_mae_deterioration_percent": 1.0,
            "near_failure_absolute_bias_tolerance_cycles": 2.0,
        }
        w30 = _result(rmse=11.0, mae=8.0, near_bias=2.0)
        w50 = _result(rmse=10.0, mae=8.0, near_bias=2.0)
        decision = decide_window_comparison(w30, w50, config)
        self.assertEqual(decision["selected_window"], 50)
        self.assertTrue(decision["run_w80"])

    def test_w80_is_selected_only_after_clear_common_endpoint_gain(self) -> None:
        config = {
            "minimum_w80_rmse_improvement_percent": 2.0,
            "maximum_mae_deterioration_percent": 1.0,
            "near_failure_absolute_bias_tolerance_cycles": 2.0,
        }
        w50 = _result(rmse=30.0, mae=20.0, near_bias=-3.0)
        w80 = _result(rmse=28.0, mae=19.5, near_bias=-4.0)
        decision = decide_long_window_comparison(w50, w80, config)
        self.assertEqual(decision["selected_window"], 80)
        self.assertTrue(decision["short_history_fallback_required"])

    def test_w50_is_retained_when_w80_gain_is_small(self) -> None:
        config = {
            "minimum_w80_rmse_improvement_percent": 2.0,
            "maximum_mae_deterioration_percent": 1.0,
            "near_failure_absolute_bias_tolerance_cycles": 2.0,
        }
        w50 = _result(rmse=30.0, mae=20.0, near_bias=-3.0)
        w80 = _result(rmse=29.7, mae=19.5, near_bias=-3.0)
        decision = decide_long_window_comparison(w50, w80, config)
        self.assertEqual(decision["selected_window"], 50)
        self.assertFalse(decision["short_history_fallback_required"])


def _result(rmse: float, mae: float, near_bias: float) -> dict:
    return {
        "validation_metrics": {
            "overall": {"rmse": rmse, "mae": mae},
            "rul_bands": {
                "near_failure_0_30": {"signed_bias": near_bias},
            },
        }
    }


if __name__ == "__main__":
    unittest.main()
