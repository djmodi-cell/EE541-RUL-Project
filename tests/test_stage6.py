from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from ee541_rul.stage6 import (
    engine_error_summaries,
    select_trajectory_cases,
    summary_columns_for_channel,
)


class StageSixTests(unittest.TestCase):
    def test_summary_columns_cover_current_mean_and_slope(self) -> None:
        self.assertEqual(summary_columns_for_channel(1, 3), (2, 5, 8))

    def test_engine_summary_and_case_selection_are_objective(self) -> None:
        units = np.asarray([1, 1, 2, 2, 3, 3])
        cycles = np.asarray([30, 31, 30, 31, 30, 31])
        actual = np.asarray([1, 0, 1, 0, 1, 0], dtype=float)
        predicted = np.asarray([1, 0, 2, 1, 4, 3], dtype=float)
        summaries = engine_error_summaries(units, cycles, actual, predicted)
        cases = select_trajectory_cases(summaries)
        self.assertEqual(cases, {"strong": 1, "median": 2, "failure": 3})
        failure = next(row for row in summaries if row["unit_id"] == 3)
        self.assertEqual(failure["mean_absolute_error"], 3.0)


if __name__ == "__main__":
    unittest.main()
