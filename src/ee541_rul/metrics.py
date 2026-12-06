"""Regression metrics used consistently throughout the RUL project."""

from __future__ import annotations

from math import expm1, sqrt
from typing import Iterable


RUL_BANDS = (
    ("near_failure_0_30", 0.0, 30.0),
    ("middle_life_31_125", 31.0, 125.0),
    ("early_life_above_125", 126.0, float("inf")),
)


def rmse(actual: Iterable[float], predicted: Iterable[float]) -> float:
    """Root mean squared error in RUL cycles."""

    actual_values, predicted_values = _paired(actual, predicted)
    return sqrt(
        sum((prediction - truth) ** 2 for truth, prediction in zip(actual_values, predicted_values))
        / len(actual_values)
    )


def mae(actual: Iterable[float], predicted: Iterable[float]) -> float:
    """Mean absolute error in RUL cycles."""

    actual_values, predicted_values = _paired(actual, predicted)
    return sum(
        abs(prediction - truth)
        for truth, prediction in zip(actual_values, predicted_values)
    ) / len(actual_values)


def signed_bias(actual: Iterable[float], predicted: Iterable[float]) -> float:
    """Mean prediction minus truth; positive values overestimate remaining life."""

    actual_values, predicted_values = _paired(actual, predicted)
    return sum(
        prediction - truth
        for truth, prediction in zip(actual_values, predicted_values)
    ) / len(actual_values)


def nasa_score(actual: Iterable[float], predicted: Iterable[float]) -> float:
    """NASA asymmetric score, with stronger penalty for late predictions.

    Error is defined as predicted RUL minus true RUL.  A positive error means
    the model says an engine has more life than it really has, so it uses the
    steeper denominator of 10.  Negative errors use a denominator of 13.
    """

    actual_values, predicted_values = _paired(actual, predicted)
    total = 0.0
    for truth, prediction in zip(actual_values, predicted_values):
        error = prediction - truth
        total += expm1(error / 10.0) if error >= 0 else expm1(-error / 13.0)
    return total


def metric_bundle(
    actual: Iterable[float], predicted: Iterable[float]
) -> dict[str, float | int]:
    """Return the common project metrics for one prediction set."""

    actual_values, predicted_values = _paired(actual, predicted)
    return {
        "sample_count": len(actual_values),
        "rmse": rmse(actual_values, predicted_values),
        "mae": mae(actual_values, predicted_values),
        "signed_bias": signed_bias(actual_values, predicted_values),
        "nasa_score": nasa_score(actual_values, predicted_values),
    }


def metrics_by_rul_band(
    actual: Iterable[float], predicted: Iterable[float]
) -> dict[str, dict[str, float | int]]:
    """Calculate the common metrics inside the predeclared RUL ranges."""

    actual_values, predicted_values = _paired(actual, predicted)
    results: dict[str, dict[str, float | int]] = {}
    for name, lower, upper in RUL_BANDS:
        selected = [
            index
            for index, truth in enumerate(actual_values)
            if lower <= truth <= upper
        ]
        if not selected:
            results[name] = {"sample_count": 0}
            continue
        band_actual = [actual_values[index] for index in selected]
        band_predicted = [predicted_values[index] for index in selected]
        results[name] = metric_bundle(band_actual, band_predicted)
    return results


def _paired(
    actual: Iterable[float], predicted: Iterable[float]
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    actual_values = tuple(float(value) for value in actual)
    predicted_values = tuple(float(value) for value in predicted)
    if not actual_values:
        raise ValueError("Metrics require at least one observation.")
    if len(actual_values) != len(predicted_values):
        raise ValueError("Actual and predicted values must have equal lengths.")
    return actual_values, predicted_values
