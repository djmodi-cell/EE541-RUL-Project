"""Pure helpers for the bounded Stage 3 window-length comparison."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from .data import (
    CycleRecord,
    StandardizationStats,
    build_standardized_window,
    linear_rul_labels,
)


def filter_aligned_arrays(
    arrays: dict[str, np.ndarray], minimum_cycle: int
) -> dict[str, np.ndarray]:
    """Keep the same endpoint rows in every aligned Stage 2 array."""

    if minimum_cycle <= 0:
        raise ValueError("minimum_cycle must be positive.")
    if "cycle" not in arrays:
        raise KeyError("Aligned arrays require a cycle field.")

    sample_count = len(arrays["cycle"])
    if any(len(values) != sample_count for values in arrays.values()):
        raise ValueError("All Stage 2 arrays must contain the same samples.")

    mask = arrays["cycle"] >= minimum_cycle
    if not np.any(mask):
        raise ValueError("No samples satisfy the minimum endpoint cycle.")
    return {name: values[mask] for name, values in arrays.items()}


def build_adaptive_summary_arrays(
    grouped: Mapping[int, Sequence[CycleRecord]],
    engine_ids: Sequence[int],
    maximum_window_length: int,
    minimum_history: int,
    retained_features: Sequence[str],
    stats: StandardizationStats,
    cycle_mean: float,
    cycle_standard_deviation: float,
) -> dict[str, np.ndarray]:
    """Build fixed-width summaries using up to the available maximum history."""

    if maximum_window_length < minimum_history:
        raise ValueError("maximum_window_length must be at least minimum_history.")
    if minimum_history <= 1:
        raise ValueError("minimum_history must be greater than one for slopes.")
    if cycle_standard_deviation <= 0.0:
        raise ValueError("cycle_standard_deviation must be positive.")

    summaries: list[np.ndarray] = []
    targets: list[float] = []
    unit_ids: list[int] = []
    cycles: list[int] = []
    for unit_id in engine_ids:
        trajectory = grouped[unit_id]
        labels = linear_rul_labels(trajectory)
        for end_index in range(minimum_history - 1, len(trajectory)):
            observed_history = end_index + 1
            window_length = min(maximum_window_length, observed_history)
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
            time = np.arange(window_length, dtype=np.float32)
            centered_time = time - float(time.mean())
            slope_denominator = float(np.sum(centered_time * centered_time))
            slope = (centered_time @ feature_window) / slope_denominator
            record = trajectory[end_index]
            cycle_scaled = np.float32(
                (record.cycle - cycle_mean) / cycle_standard_deviation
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
            targets.append(float(labels[end_index]))
            unit_ids.append(unit_id)
            cycles.append(record.cycle)

    if not targets:
        raise ValueError("No trajectory has the required minimum history.")
    return {
        "summary": np.asarray(summaries, dtype=np.float32),
        "target": np.asarray(targets, dtype=np.float32),
        "unit_id": np.asarray(unit_ids, dtype=np.int64),
        "cycle": np.asarray(cycles, dtype=np.int64),
    }


def decide_window_comparison(
    window_30: dict[str, Any],
    window_50: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Choose the shorter window when comparable and gate the optional W80 run."""

    metrics_30 = window_30["validation_metrics"]
    metrics_50 = window_50["validation_metrics"]
    overall_30 = metrics_30["overall"]
    overall_50 = metrics_50["overall"]

    w50_rmse_improvement = 100.0 * (
        overall_30["rmse"] - overall_50["rmse"]
    ) / overall_30["rmse"]
    w50_mae_change = 100.0 * (
        overall_50["mae"] - overall_30["mae"]
    ) / overall_30["mae"]
    near_bias_30 = abs(
        metrics_30["rul_bands"]["near_failure_0_30"]["signed_bias"]
    )
    near_bias_50 = abs(
        metrics_50["rul_bands"]["near_failure_0_30"]["signed_bias"]
    )

    w50_guardrails = (
        w50_mae_change <= float(config["maximum_mae_deterioration_percent"])
        and near_bias_50
        <= near_bias_30
        + float(config["near_failure_absolute_bias_tolerance_cycles"])
    )
    w80_triggered = (
        w50_rmse_improvement
        >= float(config["minimum_w50_improvement_to_trigger_w80_percent"])
        and w50_guardrails
    )

    w30_rmse_deterioration = 100.0 * (
        overall_30["rmse"] - overall_50["rmse"]
    ) / overall_50["rmse"]
    w30_mae_change = 100.0 * (
        overall_30["mae"] - overall_50["mae"]
    ) / overall_50["mae"]
    w30_guardrails = (
        w30_mae_change <= float(config["maximum_mae_deterioration_percent"])
        and near_bias_30
        <= near_bias_50
        + float(config["near_failure_absolute_bias_tolerance_cycles"])
    )
    choose_w30 = (
        w30_rmse_deterioration <= float(config["shorter_window_margin_percent"])
        and w30_guardrails
    )

    if choose_w30:
        outcome = "select_w30_and_stop_window_search"
        selected_window = 30
    elif w80_triggered:
        outcome = "retain_w50_provisionally_and_run_conditional_w80"
        selected_window = 50
    else:
        outcome = "select_w50_and_stop_window_search"
        selected_window = 50

    return {
        "outcome": outcome,
        "selected_window": selected_window,
        "run_w80": w80_triggered,
        "w50_relative_rmse_improvement_percent": w50_rmse_improvement,
        "w50_relative_mae_change_percent": w50_mae_change,
        "w50_quality_guardrails_passed": w50_guardrails,
        "w30_relative_rmse_deterioration_percent": w30_rmse_deterioration,
        "w30_relative_mae_change_percent": w30_mae_change,
        "w30_quality_guardrails_passed": w30_guardrails,
    }


def decide_long_window_comparison(
    window_50: dict[str, Any],
    window_80: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Select W80 only when it clearly improves the common-endpoint W50 control."""

    metrics_50 = window_50["validation_metrics"]
    metrics_80 = window_80["validation_metrics"]
    overall_50 = metrics_50["overall"]
    overall_80 = metrics_80["overall"]

    rmse_improvement = 100.0 * (
        overall_50["rmse"] - overall_80["rmse"]
    ) / overall_50["rmse"]
    mae_change = 100.0 * (
        overall_80["mae"] - overall_50["mae"]
    ) / overall_50["mae"]
    near_bias_50 = abs(
        metrics_50["rul_bands"]["near_failure_0_30"]["signed_bias"]
    )
    near_bias_80 = abs(
        metrics_80["rul_bands"]["near_failure_0_30"]["signed_bias"]
    )
    guardrails = (
        mae_change <= float(config["maximum_mae_deterioration_percent"])
        and near_bias_80
        <= near_bias_50
        + float(config["near_failure_absolute_bias_tolerance_cycles"])
    )
    choose_w80 = (
        rmse_improvement
        >= float(config["minimum_w80_rmse_improvement_percent"])
        and guardrails
    )

    return {
        "outcome": (
            "select_w80_for_long_history_and_require_short_history_fallback"
            if choose_w80
            else "retain_w50_and_stop_window_search"
        ),
        "selected_window": 80 if choose_w80 else 50,
        "w80_relative_rmse_improvement_percent": rmse_improvement,
        "w80_relative_mae_change_percent": mae_change,
        "w80_near_failure_absolute_bias_change_cycles": near_bias_80
        - near_bias_50,
        "w80_quality_guardrails_passed": guardrails,
        "short_history_fallback_required": choose_w80,
    }
