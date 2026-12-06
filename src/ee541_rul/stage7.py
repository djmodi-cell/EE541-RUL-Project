"""Pure helpers for the one-time FD001 official test evaluation."""

from __future__ import annotations

from statistics import median
from typing import Mapping, Sequence

import numpy as np

from .data import CycleRecord, StandardizationStats, build_standardized_window


def fixed_epoch_count(best_epochs: Sequence[int]) -> int:
    """Return the median validation-selected epoch from an odd number of seeds."""

    epochs = tuple(int(value) for value in best_epochs)
    if not epochs or len(epochs) % 2 == 0:
        raise ValueError("An odd, non-empty set of best epochs is required.")
    if any(value <= 0 for value in epochs):
        raise ValueError("Best epochs must be positive.")
    return int(median(epochs))


def build_terminal_summary_arrays(
    grouped: Mapping[int, Sequence[CycleRecord]],
    engine_ids: Sequence[int],
    terminal_rul_values: Sequence[float],
    maximum_window_length: int,
    minimum_history: int,
    retained_features: Sequence[str],
    stats: StandardizationStats,
    cycle_mean: float,
    cycle_standard_deviation: float,
) -> dict[str, np.ndarray]:
    """Build one adaptive-history summary at each test engine's last cycle."""

    ordered_ids = tuple(int(value) for value in engine_ids)
    if ordered_ids != tuple(sorted(ordered_ids)):
        raise ValueError("Test engine IDs must be supplied in sorted order.")
    if len(ordered_ids) != len(terminal_rul_values):
        raise ValueError("Each test engine requires one terminal RUL target.")
    if maximum_window_length < minimum_history:
        raise ValueError("maximum_window_length must be at least minimum_history.")
    if cycle_standard_deviation <= 0.0:
        raise ValueError("cycle_standard_deviation must be positive.")

    summaries: list[np.ndarray] = []
    cycles: list[int] = []
    history_lengths: list[int] = []
    for unit_id in ordered_ids:
        trajectory = grouped[unit_id]
        observed_history = len(trajectory)
        if observed_history < minimum_history:
            raise ValueError(
                f"Engine {unit_id} has only {observed_history} cycles; "
                f"at least {minimum_history} are required."
            )
        window_length = min(maximum_window_length, observed_history)
        feature_window = np.asarray(
            build_standardized_window(
                trajectory,
                window_length,
                retained_features,
                stats,
                end_index=observed_history - 1,
            ),
            dtype=np.float32,
        )
        time = np.arange(window_length, dtype=np.float32)
        centered_time = time - float(time.mean())
        slope_denominator = float(np.sum(centered_time * centered_time))
        slope = (centered_time @ feature_window) / slope_denominator
        terminal_cycle = trajectory[-1].cycle
        cycle_scaled = np.float32(
            (terminal_cycle - cycle_mean) / cycle_standard_deviation
        )
        summaries.append(
            np.concatenate(
                (
                    np.asarray([cycle_scaled], dtype=np.float32),
                    feature_window[-1],
                    feature_window.mean(axis=0),
                    slope,
                )
            )
        )
        cycles.append(terminal_cycle)
        history_lengths.append(window_length)

    return {
        "summary": np.asarray(summaries, dtype=np.float32),
        "target": np.asarray(terminal_rul_values, dtype=np.float32),
        "unit_id": np.asarray(ordered_ids, dtype=np.int64),
        "cycle": np.asarray(cycles, dtype=np.int64),
        "history_length": np.asarray(history_lengths, dtype=np.int64),
    }
