from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from ee541_rul.data import CycleRecord, StandardizationStats
from ee541_rul.stage7 import build_terminal_summary_arrays, fixed_epoch_count


class StageSevenTests(unittest.TestCase):
    def test_fixed_epoch_count_uses_median_seed_result(self) -> None:
        self.assertEqual(fixed_epoch_count([10, 8, 9]), 9)

    def test_terminal_summary_uses_one_adaptive_window_per_engine(self) -> None:
        def record(unit_id: int, cycle: int, value: float) -> CycleRecord:
            return CycleRecord(unit_id, cycle, (value,) * 24)

        grouped = {
            1: [record(1, cycle, float(cycle)) for cycle in range(1, 4)],
            2: [record(2, cycle, float(cycle)) for cycle in range(1, 6)],
        }
        stats = StandardizationStats(
            means={"sensor_1": 0.0},
            standard_deviations={"sensor_1": 1.0},
            fitted_unit_ids=(1, 2),
        )
        arrays = build_terminal_summary_arrays(
            grouped,
            (1, 2),
            (7, 11),
            maximum_window_length=4,
            minimum_history=3,
            retained_features=("sensor_1",),
            stats=stats,
            cycle_mean=3.0,
            cycle_standard_deviation=1.0,
        )
        np.testing.assert_array_equal(arrays["unit_id"], [1, 2])
        np.testing.assert_array_equal(arrays["cycle"], [3, 5])
        np.testing.assert_array_equal(arrays["history_length"], [3, 4])
        np.testing.assert_array_equal(arrays["target"], [7, 11])
        self.assertEqual(arrays["summary"].shape, (2, 4))


if __name__ == "__main__":
    unittest.main()
