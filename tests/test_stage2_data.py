from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from ee541_rul.data import (  # noqa: E402
    FEATURE_NAMES,
    CycleRecord,
    fit_standardizer,
    group_by_engine,
)
from ee541_rul.stage2_data import (  # noqa: E402
    build_stage2_arrays,
    eligible_cycle_statistics,
)


def record(unit_id: int, cycle: int, value: float) -> CycleRecord:
    features = [1.0] * len(FEATURE_NAMES)
    features[0] = value
    return CycleRecord(unit_id, cycle, tuple(features))


class StageTwoDataTests(unittest.TestCase):
    def setUp(self) -> None:
        self.records = [
            record(unit_id, cycle, float(cycle + unit_id))
            for unit_id in (1, 2)
            for cycle in range(1, 6)
        ]
        self.grouped = group_by_engine(self.records)
        self.stats = fit_standardizer(
            self.records, (1, 2), ("setting_1",)
        )

    def test_representations_have_aligned_shapes_and_metadata(self) -> None:
        mean, deviation = eligible_cycle_statistics(
            self.grouped, (1, 2), window_length=3
        )
        arrays = build_stage2_arrays(
            self.grouped,
            (1, 2),
            window_length=3,
            retained_features=("setting_1",),
            stats=self.stats,
            cycle_mean=mean,
            cycle_standard_deviation=deviation,
        )

        self.assertEqual(arrays["current"].shape, (6, 2))
        self.assertEqual(arrays["summary"].shape, (6, 4))
        self.assertEqual(arrays["window"].shape, (6, 2, 3))
        self.assertEqual(arrays["target"].shape, (6,))
        np.testing.assert_array_equal(arrays["cycle"], [3, 4, 5, 3, 4, 5])
        np.testing.assert_array_equal(arrays["target"], [2, 1, 0, 2, 1, 0])

    def test_manual_slope_preserves_increasing_direction(self) -> None:
        mean, deviation = eligible_cycle_statistics(
            self.grouped, (1,), window_length=3
        )
        arrays = build_stage2_arrays(
            self.grouped,
            (1,),
            window_length=3,
            retained_features=("setting_1",),
            stats=self.stats,
            cycle_mean=mean,
            cycle_standard_deviation=deviation,
        )

        slope_column = arrays["summary"][:, -1]
        self.assertTrue(np.all(slope_column > 0.0))


if __name__ == "__main__":
    unittest.main()
