"""Data helpers for the bounded post-test W30 2D-CNN experiment."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from .data import CycleRecord, StandardizationStats, build_standardized_window


def stage2_windows_to_2d(window_arrays: np.ndarray) -> np.ndarray:
    """Convert Stage 2 ``(N, 1+F, W)`` windows to ``(N, 1, W, F)``."""

    if window_arrays.ndim != 3 or window_arrays.shape[1] < 2:
        raise ValueError("Expected Stage 2 windows with cycle plus feature channels.")
    feature_windows = window_arrays[:, 1:, :]
    return np.ascontiguousarray(
        np.transpose(feature_windows, (0, 2, 1))[:, np.newaxis, :, :],
        dtype=np.float32,
    )


def build_terminal_2d_windows(
    grouped: Mapping[int, Sequence[CycleRecord]],
    engine_ids: Sequence[int],
    terminal_rul_values: Sequence[float],
    window_length: int,
    retained_features: Sequence[str],
    stats: StandardizationStats,
) -> dict[str, np.ndarray]:
    """Build one fixed W-by-F matrix at each test engine's final cycle."""

    ordered_ids = tuple(int(value) for value in engine_ids)
    if ordered_ids != tuple(sorted(ordered_ids)):
        raise ValueError("Test engine IDs must be supplied in sorted order.")
    if len(ordered_ids) != len(terminal_rul_values):
        raise ValueError("Each test engine requires one terminal RUL target.")
    if window_length <= 1:
        raise ValueError("window_length must be greater than one.")

    windows: list[np.ndarray] = []
    cycles: list[int] = []
    for unit_id in ordered_ids:
        trajectory = grouped[unit_id]
        if len(trajectory) < window_length:
            raise ValueError(
                f"Engine {unit_id} has {len(trajectory)} cycles, fewer than W{window_length}."
            )
        window = np.asarray(
            build_standardized_window(
                trajectory,
                window_length,
                retained_features,
                stats,
                end_index=len(trajectory) - 1,
            ),
            dtype=np.float32,
        )
        windows.append(window[np.newaxis, :, :])
        cycles.append(trajectory[-1].cycle)

    return {
        "window_2d": np.asarray(windows, dtype=np.float32),
        "target": np.asarray(terminal_rul_values, dtype=np.float32),
        "unit_id": np.asarray(ordered_ids, dtype=np.int64),
        "cycle": np.asarray(cycles, dtype=np.int64),
    }


def threshold_counts(actual: np.ndarray, predicted: np.ndarray) -> dict[str, int]:
    """Count engines inside the predeclared absolute-error thresholds."""

    if actual.shape != predicted.shape or actual.ndim != 1:
        raise ValueError("Actual and predicted RUL must be aligned one-dimensional arrays.")
    absolute_error = np.abs(predicted - actual)
    return {
        str(limit): int(np.sum(absolute_error <= limit))
        for limit in (5, 10, 15, 20, 30, 40, 50)
    }
