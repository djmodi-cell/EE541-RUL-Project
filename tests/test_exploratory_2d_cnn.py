from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from ee541_rul.exploratory_2d_cnn import stage2_windows_to_2d, threshold_counts


class ExploratoryTwoDimensionalCNNTests(unittest.TestCase):
    def test_stage2_window_conversion_removes_cycle_channel(self) -> None:
        source = np.arange(2 * 4 * 5, dtype=np.float32).reshape(2, 4, 5)
        converted = stage2_windows_to_2d(source)
        self.assertEqual(converted.shape, (2, 1, 5, 3))
        np.testing.assert_array_equal(converted[0, 0, :, 0], source[0, 1, :])

    def test_threshold_counts_are_inclusive(self) -> None:
        actual = np.asarray([10.0, 20.0, 30.0])
        predicted = np.asarray([15.0, 29.0, 61.0])
        counts = threshold_counts(actual, predicted)
        self.assertEqual(counts["5"], 1)
        self.assertEqual(counts["10"], 2)
        self.assertEqual(counts["30"], 2)
        self.assertEqual(counts["40"], 3)


if __name__ == "__main__":
    unittest.main()
