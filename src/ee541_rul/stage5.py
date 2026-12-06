"""Summary helpers for final-configuration seed repetitions."""

from __future__ import annotations

from typing import Any

import numpy as np


def summarize_seed_runs(runs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Return population mean and standard deviation without selecting a seed."""

    if len(runs) < 2:
        raise ValueError("Seed analysis requires at least two runs.")
    metric_names = ("rmse", "mae", "signed_bias", "nasa_score")
    summary: dict[str, Any] = {"run_count": len(runs), "metrics": {}}
    for metric in metric_names:
        values = np.asarray(
            [run["validation_metrics"]["overall"][metric] for run in runs.values()],
            dtype=np.float64,
        )
        summary["metrics"][metric] = {
            "mean": float(values.mean()),
            "population_standard_deviation": float(values.std()),
            "minimum": float(values.min()),
            "maximum": float(values.max()),
        }
    return summary
