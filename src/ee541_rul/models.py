"""Compact neural regressors used in the Stage 2 architecture comparison."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class ShallowMLP(nn.Module):
    """One hidden layer that can learn nonlinear feature interactions."""

    def __init__(self, input_width: int, hidden_width: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_width, hidden_width),
            nn.ReLU(),
            nn.Linear(hidden_width, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs).squeeze(-1)


class DeepMLP(nn.Module):
    """Several equal-width hidden layers for a controlled depth comparison."""

    def __init__(
        self,
        input_width: int,
        hidden_width: int,
        hidden_layer_count: int,
    ) -> None:
        super().__init__()
        if hidden_layer_count < 2:
            raise ValueError("DeepMLP requires at least two hidden layers.")

        layers: list[nn.Module] = [nn.Linear(input_width, hidden_width), nn.ReLU()]
        for _ in range(hidden_layer_count - 1):
            layers.extend([nn.Linear(hidden_width, hidden_width), nn.ReLU()])
        layers.append(nn.Linear(hidden_width, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs).squeeze(-1)


class TemporalCNN(nn.Module):
    """One-dimensional convolutions over ordered engine cycles.

    Inputs have shape ``(batch, channels, time)``.  A convolutional block is a
    temporal convolution, a rectified linear activation, and two-to-one max
    pooling.  Adaptive average pooling then converts any remaining time length
    into one value per learned channel before RUL regression.
    """

    def __init__(
        self,
        input_channels: int,
        block_channels: Sequence[int],
        kernel_sizes: Sequence[int],
    ) -> None:
        super().__init__()
        if not block_channels:
            raise ValueError("TemporalCNN requires at least one block.")
        if len(block_channels) != len(kernel_sizes):
            raise ValueError("Each convolutional block needs one kernel size.")

        layers: list[nn.Module] = []
        previous_channels = input_channels
        for output_channels, kernel_size in zip(block_channels, kernel_sizes):
            if kernel_size % 2 == 0:
                raise ValueError("Odd kernel sizes preserve centered padding.")
            layers.extend(
                [
                    nn.Conv1d(
                        previous_channels,
                        output_channels,
                        kernel_size=kernel_size,
                        padding=kernel_size // 2,
                    ),
                    nn.ReLU(),
                    nn.MaxPool1d(kernel_size=2),
                ]
            )
            previous_channels = output_channels

        self.feature_extractor = nn.Sequential(*layers)
        self.temporal_pool = nn.AdaptiveAvgPool1d(1)
        self.regressor = nn.Linear(previous_channels, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        learned_features = self.feature_extractor(inputs)
        pooled = self.temporal_pool(learned_features).squeeze(-1)
        return self.regressor(pooled).squeeze(-1)


class BasicWindow2DCNN(nn.Module):
    """Basic 2D convolution over a time-by-feature window.

    Inputs have shape ``(batch, 1, time, features)``.  This exploratory model
    follows the course suggestion literally: one image-like plane contains the
    ordered cycles and retained channels.  Convolution across the feature axis
    is an explicit modeling assumption, not a claim of physical sensor space.
    """

    def __init__(self) -> None:
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.regressor = nn.Linear(32, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        learned_features = self.feature_extractor(inputs)
        pooled = self.pool(learned_features).flatten(start_dim=1)
        return self.regressor(pooled).squeeze(-1)


def parameter_count(model: nn.Module) -> int:
    """Return the number of trainable scalar parameters."""

    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
