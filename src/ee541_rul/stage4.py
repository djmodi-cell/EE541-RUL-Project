"""Decision helpers for the bounded sequential hyperparameter investigation."""

from __future__ import annotations

from typing import Any


def decide_single_candidate(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Apply the common Stage 4 decision rule to one controlled change."""

    base_metrics = baseline["validation_metrics"]
    candidate_metrics = candidate["validation_metrics"]
    base_overall = base_metrics["overall"]
    candidate_overall = candidate_metrics["overall"]
    rmse_improvement = 100.0 * (
        base_overall["rmse"] - candidate_overall["rmse"]
    ) / base_overall["rmse"]
    mae_change = 100.0 * (
        candidate_overall["mae"] - base_overall["mae"]
    ) / base_overall["mae"]
    near_bias_change = abs(
        candidate_metrics["rul_bands"]["near_failure_0_30"]["signed_bias"]
    ) - abs(
        base_metrics["rul_bands"]["near_failure_0_30"]["signed_bias"]
    )
    guardrails = (
        mae_change <= float(config["maximum_mae_deterioration_percent"])
        and near_bias_change
        <= float(config["near_failure_absolute_bias_tolerance_cycles"])
    )
    selected = (
        rmse_improvement >= float(config["minimum_rmse_improvement_percent"])
        and guardrails
    )
    return {
        "select_candidate": selected,
        "relative_rmse_improvement_percent": rmse_improvement,
        "relative_mae_change_percent": mae_change,
        "near_failure_absolute_bias_change_cycles": near_bias_change,
        "quality_guardrails_passed": guardrails,
    }


def decide_learning_rate(
    baseline: dict[str, Any],
    candidates: dict[str, dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Select a candidate only after meaningful RMSE gain and safety guardrails."""

    base_metrics = baseline["validation_metrics"]
    base_overall = base_metrics["overall"]
    base_near_bias = abs(
        base_metrics["rul_bands"]["near_failure_0_30"]["signed_bias"]
    )
    comparisons: dict[str, Any] = {}
    eligible: list[tuple[float, str]] = []
    for run_id, candidate in candidates.items():
        metrics = candidate["validation_metrics"]
        overall = metrics["overall"]
        rmse_improvement = 100.0 * (
            base_overall["rmse"] - overall["rmse"]
        ) / base_overall["rmse"]
        mae_change = 100.0 * (
            overall["mae"] - base_overall["mae"]
        ) / base_overall["mae"]
        near_bias_change = abs(
            metrics["rul_bands"]["near_failure_0_30"]["signed_bias"]
        ) - base_near_bias
        guardrails = (
            mae_change <= float(config["maximum_mae_deterioration_percent"])
            and near_bias_change
            <= float(config["near_failure_absolute_bias_tolerance_cycles"])
        )
        qualifies = (
            rmse_improvement
            >= float(config["minimum_rmse_improvement_percent"])
            and guardrails
        )
        comparisons[run_id] = {
            "relative_rmse_improvement_percent": rmse_improvement,
            "relative_mae_change_percent": mae_change,
            "near_failure_absolute_bias_change_cycles": near_bias_change,
            "quality_guardrails_passed": guardrails,
            "qualifies": qualifies,
        }
        if qualifies:
            eligible.append((rmse_improvement, run_id))

    selected_run = max(eligible)[1] if eligible else "BASE_LR_0.001"
    selected_rate = (
        baseline["learning_rate"]
        if selected_run == "BASE_LR_0.001"
        else candidates[selected_run]["learning_rate"]
    )
    return {
        "outcome": (
            "select_improved_learning_rate"
            if eligible
            else "retain_baseline_learning_rate"
        ),
        "selected_run": selected_run,
        "selected_learning_rate": selected_rate,
        "comparisons_to_baseline": comparisons,
    }
