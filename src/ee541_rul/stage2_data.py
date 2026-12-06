"""Leakage-safe arrays for the controlled Stage 2 architecture comparison.

All four neural models use the same engine split and the same endpoints with
at least ``window_length`` cycles of history.  Only the representation changes:

* A1 sees the current cycle and current retained features.
* A2 adds the window mean and linear slope for every retained feature.
* A3 and A4 see the full ordered time-by-feature window.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from .data import (
    CycleRecord,
    StandardizationStats,
    build_standardized_window,
    linear_rul_labels,
)


def build_stage2_arrays(
    grouped: Mapping[int, Sequence[CycleRecord]],
    engine_ids: Sequence[int],
    window_length: int,
    retained_features: Sequence[str],
    stats: StandardizationStats,
    cycle_mean: float,
    cycle_standard_deviation: float,
) -> dict[str, np.ndarray]:
    """Build aligned A1, A2, and CNN inputs for eligible endpoints.

    Shapes use ``N`` for samples, ``F`` for retained features, and ``W`` for
    window length:

    * ``current``: ``(N, 1 + F)``
    * ``summary``: ``(N, 1 + 3F)``
    * ``window``: ``(N, 1 + F, W)`` for PyTorch ``Conv1d``
    * ``target``: ``(N,)``
    """

    if window_length <= 1:
        raise ValueError("Stage 2 window_length must be greater than one.")
    if cycle_standard_deviation <= 0.0:
        raise ValueError("cycle_standard_deviation must be positive.")

    current_rows: list[np.ndarray] = []
    summary_rows: list[np.ndarray] = []
    window_rows: list[np.ndarray] = []
    targets: list[float] = []
    unit_ids: list[int] = []
    cycles: list[int] = []

    time = np.arange(window_length, dtype=np.float32)
    centered_time = time - float(time.mean())
    slope_denominator = float(np.sum(centered_time * centered_time))

    for unit_id in engine_ids:
        trajectory = grouped[unit_id]
        labels = linear_rul_labels(trajectory)
        for end_index in range(window_length - 1, len(trajectory)):
            record = trajectory[end_index]
            feature_window = np.asarray(
                build_standardized_window(
                    trajectory,
                    window_length,
                    retained_features,
                    stats,
                    end_index=end_index,
                ),
                dtype=np.float32,
            )
            cycle_scaled = np.float32(
                (record.cycle - cycle_mean) / cycle_standard_deviation
            )
            current = feature_window[-1]
            mean = feature_window.mean(axis=0)
            slope = (centered_time @ feature_window) / slope_denominator

            current_rows.append(
                np.concatenate((np.asarray([cycle_scaled]), current))
            )
            summary_rows.append(
                np.concatenate((np.asarray([cycle_scaled]), current, mean, slope))
            )
            cycle_channel = np.full(
                (1, window_length), cycle_scaled, dtype=np.float32
            )
            window_rows.append(
                np.concatenate((cycle_channel, feature_window.T), axis=0)
            )
            targets.append(float(labels[end_index]))
            unit_ids.append(unit_id)
            cycles.append(record.cycle)

    if not targets:
        raise ValueError("No engine trajectory has enough history for Stage 2.")

    return {
        "current": np.asarray(current_rows, dtype=np.float32),
        "summary": np.asarray(summary_rows, dtype=np.float32),
        "window": np.asarray(window_rows, dtype=np.float32),
        "target": np.asarray(targets, dtype=np.float32),
        "unit_id": np.asarray(unit_ids, dtype=np.int64),
        "cycle": np.asarray(cycles, dtype=np.int64),
    }


def eligible_cycle_statistics(
    grouped: Mapping[int, Sequence[CycleRecord]],
    engine_ids: Sequence[int],
    window_length: int,
) -> tuple[float, float]:
    """Fit cycle mean and population deviation on eligible training endpoints."""

    cycles = np.asarray(
        [
            record.cycle
            for unit_id in engine_ids
            for record in grouped[unit_id][window_length - 1 :]
        ],
        dtype=np.float64,
    )
    if cycles.size == 0:
        raise ValueError("No eligible training cycles were available.")
    deviation = float(cycles.std())
    if deviation == 0.0:
        raise ValueError("Eligible training cycles have zero deviation.")
    return float(cycles.mean()), deviation
