from __future__ import annotations

import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch training is validated in Colab.")
class StageTwoModelShapeTests(unittest.TestCase):
    def test_mlp_returns_one_prediction_per_sample(self) -> None:
        from ee541_rul.models import DeepMLP, ShallowMLP

        inputs = torch.zeros(3, 8)
        shallow = ShallowMLP(input_width=8, hidden_width=4)
        deep = DeepMLP(input_width=8, hidden_width=4, hidden_layer_count=3)
        self.assertEqual(tuple(shallow(inputs).shape), (3,))
        self.assertEqual(tuple(deep(inputs).shape), (3,))

    def test_one_and_two_block_cnns_return_one_prediction_per_sample(self) -> None:
        from ee541_rul.models import TemporalCNN

        inputs = torch.zeros(3, 5, 50)
        one_block = TemporalCNN(5, (4,), (5,))
        two_block = TemporalCNN(5, (4, 8), (5, 3))
        self.assertEqual(tuple(one_block(inputs).shape), (3,))
        self.assertEqual(tuple(two_block(inputs).shape), (3,))

    def test_basic_2d_cnn_returns_one_prediction_per_window(self) -> None:
        from ee541_rul.models import BasicWindow2DCNN

        inputs = torch.zeros(3, 1, 30, 17)
        model = BasicWindow2DCNN()
        self.assertEqual(tuple(model(inputs).shape), (3,))


if __name__ == "__main__":
    unittest.main()
