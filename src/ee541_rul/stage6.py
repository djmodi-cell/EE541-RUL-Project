"""Pure helpers for validation error, failure, and trajectory analysis."""

from __future__ import annotations

from typing import Any

import numpy as np


def summary_columns_for_channel(channel_index: int, channel_count: int) -> tuple[int, int, int]:
    """Return current, mean, and slope columns for one summarized channel."""

    if not 0 <= channel_index < channel_count:
        raise IndexError("channel_index is outside the summarized feature range.")
    return (
        1 + channel_index,
        1 + channel_count + channel_index,
        1 + 2 * channel_count + channel_index,
    )


def engine_error_summaries(
    unit_ids: np.ndarray,
    cycles: np.ndarray,
    actual: np.ndarray,
    predicted: np.ndarray,
) -> list[dict[str, Any]]:
    """Summarize per-engine magnitude, terminal error, and trajectory stability."""

    if not (len(unit_ids) == len(cycles) == len(actual) == len(predicted)):
        raise ValueError("Prediction arrays must be aligned.")
    summaries: list[dict[str, Any]] = []
    for unit_id in np.unique(unit_ids):
        indices = np.flatnonzero(unit_ids == unit_id)
        order = indices[np.argsort(cycles[indices])]
        errors = predicted[order] - actual[order]
        absolute = np.abs(errors)
        worst_local = int(np.argmax(absolute))
        steps = np.diff(predicted[order])
        summaries.append(
            {
                "unit_id": int(unit_id),
                "sample_count": int(len(order)),
                "first_cycle": int(cycles[order[0]]),
                "last_cycle": int(cycles[order[-1]]),
                "mean_absolute_error": float(absolute.mean()),
                "maximum_absolute_error": float(absolute[worst_local]),
                "worst_cycle": int(cycles[order[worst_local]]),
                "worst_actual_rul": float(actual[order[worst_local]]),
                "worst_predicted_rul": float(predicted[order[worst_local]]),
                "terminal_actual_rul": float(actual[order[-1]]),
                "terminal_predicted_rul": float(predicted[order[-1]]),
                "terminal_signed_error": float(errors[-1]),
                "upward_step_count": int(np.sum(steps > 0.0)),
                "upward_step_fraction": float(np.mean(steps > 0.0)) if len(steps) else 0.0,
                "prediction_step_standard_deviation": float(np.std(steps)) if len(steps) else 0.0,
            }
        )
    return summaries


def select_trajectory_cases(
    summaries: list[dict[str, Any]],
) -> dict[str, int]:
    """Select strong, median, and failure cases by engine mean absolute error."""

    if len(summaries) < 3:
        raise ValueError("At least three engines are required for case selection.")
    ordered = sorted(summaries, key=lambda row: row["mean_absolute_error"])
    return {
        "strong": int(ordered[0]["unit_id"]),
        "median": int(ordered[len(ordered) // 2]["unit_id"]),
        "failure": int(ordered[-1]["unit_id"]),
    }
