from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from ee541_rul.data import (  # noqa: E402
    FEATURE_NAMES,
    CycleRecord,
    build_standardized_window,
    fit_standardizer,
    group_by_engine,
    linear_rul_labels,
    make_engine_split,
    validate_trajectories,
)
from ee541_rul.metrics import (  # noqa: E402
    mae,
    metric_bundle,
    metrics_by_rul_band,
    nasa_score,
    rmse,
    signed_bias,
)


def record(unit_id: int, cycle: int, first_feature: float) -> CycleRecord:
    return CycleRecord(
        unit_id=unit_id,
        cycle=cycle,
        features=(first_feature,) + (1.0,) * (len(FEATURE_NAMES) - 1),
    )


class PhaseZeroTests(unittest.TestCase):
    def test_linear_rul_reaches_zero_at_failure(self) -> None:
        trajectory = [record(1, cycle, float(cycle)) for cycle in range(1, 5)]
        self.assertEqual(linear_rul_labels(trajectory), (3, 2, 1, 0))

    def test_engine_split_is_deterministic_and_has_no_overlap(self) -> None:
        first = make_engine_split(range(1, 101), validation_fraction=0.2, seed=541)
        second = make_engine_split(range(1, 101), validation_fraction=0.2, seed=541)
        training_ids, validation_ids = first
        self.assertEqual(first, second)
        self.assertEqual(len(training_ids), 80)
        self.assertEqual(len(validation_ids), 20)
        self.assertFalse(set(training_ids) & set(validation_ids))

    def test_trajectory_validation_detects_contiguous_cycles(self) -> None:
        grouped = group_by_engine(
            [record(1, 1, 1.0), record(1, 2, 2.0), record(2, 1, 3.0)]
        )
        result = validate_trajectories(grouped)
        self.assertTrue(result["passed"])

    def test_normalization_and_window_shape_use_training_engines(self) -> None:
        records = [
            record(1, 1, 1.0),
            record(1, 2, 3.0),
            record(1, 3, 5.0),
            record(2, 1, 1000.0),
        ]
        stats = fit_standardizer(records, (1,), ("setting_1",))
        self.assertEqual(stats.fitted_unit_ids, (1,))
        self.assertAlmostEqual(stats.means["setting_1"], 3.0)
        grouped = group_by_engine(records)
        window = build_standardized_window(
            grouped[1], 2, ("setting_1",), stats
        )
        self.assertEqual((len(window), len(window[0])), (2, 1))
        self.assertLess(window[0][0], window[1][0])

    def test_metrics_match_hand_calculation_and_nasa_branches(self) -> None:
        actual = [10.0, 10.0]
        predicted = [8.0, 13.0]
        self.assertAlmostEqual(rmse(actual, predicted), math.sqrt(6.5))
        self.assertAlmostEqual(mae(actual, predicted), 2.5)
        self.assertAlmostEqual(signed_bias(actual, predicted), 0.5)
        expected_nasa = math.expm1(2.0 / 13.0) + math.expm1(3.0 / 10.0)
        self.assertAlmostEqual(nasa_score(actual, predicted), expected_nasa)

    def test_metric_bundle_and_rul_bands_preserve_counts(self) -> None:
        actual = [10.0, 40.0, 130.0]
        predicted = [12.0, 38.0, 125.0]
        self.assertEqual(metric_bundle(actual, predicted)["sample_count"], 3)
        bands = metrics_by_rul_band(actual, predicted)
        self.assertEqual(bands["near_failure_0_30"]["sample_count"], 1)
        self.assertEqual(bands["middle_life_31_125"]["sample_count"], 1)
        self.assertEqual(bands["early_life_above_125"]["sample_count"], 1)


if __name__ == "__main__":
    unittest.main()
