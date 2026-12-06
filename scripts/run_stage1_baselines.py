"""Fit and evaluate the three predeclared Stage 1 FD001 baselines."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import sklearn
from sklearn.linear_model import LinearRegression, Ridge


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from ee541_rul.data import (  # noqa: E402
    FEATURE_NAMES,
    CycleRecord,
    find_constant_features,
    fit_standardizer,
    group_by_engine,
    linear_rul_labels,
    load_trajectory_file,
    make_engine_split,
    standardized_feature_vector,
    validate_trajectories,
)
from ee541_rul.metrics import metric_bundle, metrics_by_rul_band  # noqa: E402
from ee541_rul.runtime import classical_cpu_compute, execution_provenance  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "CMAPSSData",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "stage1.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "stage1",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    started = datetime.now(timezone.utc)
    stage_start = perf_counter()

    records = load_trajectory_file(args.data_dir / "train_FD001.txt")
    grouped = group_by_engine(records)
    integrity = validate_trajectories(grouped)
    if not integrity["passed"]:
        raise RuntimeError("Training trajectory integrity checks failed.")

    training_ids, validation_ids = make_engine_split(
        grouped,
        validation_fraction=float(config["validation_fraction"]),
        seed=int(config["split_seed"]),
    )
    constant_features = find_constant_features(records, training_ids)
    retained_features = tuple(
        feature for feature in FEATURE_NAMES if feature not in set(constant_features)
    )
    stats = fit_standardizer(records, training_ids, retained_features)

    train_rows = supervised_rows(grouped, training_ids)
    validation_rows = supervised_rows(grouped, validation_ids)
    cycle_mean = float(np.mean([record.cycle for record, _ in train_rows]))
    cycle_std = float(np.std([record.cycle for record, _ in train_rows]))
    if cycle_std == 0.0:
        raise RuntimeError("Training cycles have zero standard deviation.")

    arrays = build_arrays(
        train_rows,
        validation_rows,
        retained_features,
        stats,
        cycle_mean,
        cycle_std,
    )

    run_results: dict[str, dict[str, object]] = {}
    run_results["B0"] = run_mean_baseline(arrays, args.output_dir, config)
    run_results["B1"] = run_cycle_linear(arrays, args.output_dir, config)
    run_results["B2"] = run_ridge_cycle_sensors(
        arrays, args.output_dir, config, retained_features
    )

    decision = stage_decision(run_results, config)
    summary = {
        "stage": "stage1_baselines",
        "status": "passed",
        "started_utc": started.isoformat(),
        "runtime_seconds": perf_counter() - stage_start,
        "provenance": {
            **execution_provenance(PROJECT_ROOT),
            "numpy_version": np.__version__,
            "scikit_learn_version": sklearn.__version__,
        },
        "compute": classical_cpu_compute(),
        "config": config,
        "data": {
            "training_engine_count": len(training_ids),
            "validation_engine_count": len(validation_ids),
            "training_sample_count": len(train_rows),
            "validation_sample_count": len(validation_rows),
            "constant_features": list(constant_features),
            "retained_features": list(retained_features),
            "retained_feature_count": len(retained_features),
            "cycle_mean": cycle_mean,
            "cycle_population_standard_deviation": cycle_std,
        },
        "runs": run_results,
        "decision": decision,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "stage1_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("STAGE 1 BASELINES COMPLETE")
    for run_id in ("B0", "B1", "B2"):
        overall = run_results[run_id]["validation_metrics"]["overall"]
        print(
            f"{run_id}: RMSE={overall['rmse']:.4f}, "
            f"MAE={overall['mae']:.4f}, bias={overall['signed_bias']:.4f}, "
            f"NASA={overall['nasa_score']:.4f}"
        )
    print(f"Decision: {decision['outcome']}")
    print(f"Summary: {summary_path.resolve()}")
    return 0


def supervised_rows(
    grouped: dict[int, list[CycleRecord]], engine_ids: tuple[int, ...]
) -> list[tuple[CycleRecord, float]]:
    rows: list[tuple[CycleRecord, float]] = []
    for unit_id in engine_ids:
        trajectory = grouped[unit_id]
        labels = linear_rul_labels(trajectory)
        rows.extend((record, float(label)) for record, label in zip(trajectory, labels))
    return rows


def build_arrays(
    train_rows: list[tuple[CycleRecord, float]],
    validation_rows: list[tuple[CycleRecord, float]],
    retained_features: tuple[str, ...],
    stats: object,
    cycle_mean: float,
    cycle_std: float,
) -> dict[str, object]:
    def convert(rows: list[tuple[CycleRecord, float]]) -> dict[str, np.ndarray]:
        cycles = np.asarray([record.cycle for record, _ in rows], dtype=np.float64)
        cycle_scaled = ((cycles - cycle_mean) / cycle_std).reshape(-1, 1)
        sensors = np.asarray(
            [
                standardized_feature_vector(record, retained_features, stats)
                for record, _ in rows
            ],
            dtype=np.float64,
        )
        return {
            "cycle": cycle_scaled,
            "cycle_sensors": np.concatenate([cycle_scaled, sensors], axis=1),
            "target": np.asarray([target for _, target in rows], dtype=np.float64),
            "unit_id": np.asarray([record.unit_id for record, _ in rows], dtype=np.int64),
            "raw_cycle": cycles.astype(np.int64),
        }

    return {"train": convert(train_rows), "validation": convert(validation_rows)}


def run_mean_baseline(
    arrays: dict[str, object], output_root: Path, config: dict[str, object]
) -> dict[str, object]:
    start = perf_counter()
    train = arrays["train"]
    validation = arrays["validation"]
    prediction_value = float(np.mean(train["target"]))
    predictions = np.full_like(validation["target"], prediction_value)
    return save_run(
        "B0",
        "Training-target mean",
        "How well does one constant prediction perform?",
        validation,
        predictions,
        output_root,
        config,
        {"prediction_value": prediction_value, "fitted_parameters": 1},
        perf_counter() - start,
    )


def run_cycle_linear(
    arrays: dict[str, object], output_root: Path, config: dict[str, object]
) -> dict[str, object]:
    start = perf_counter()
    train = arrays["train"]
    validation = arrays["validation"]
    model = LinearRegression()
    model.fit(train["cycle"], train["target"])
    predictions = model.predict(validation["cycle"])
    return save_run(
        "B1",
        "Cycle-only linear regression",
        "How much can engine age explain by itself?",
        validation,
        predictions,
        output_root,
        config,
        {
            "intercept": float(model.intercept_),
            "coefficients": [float(value) for value in model.coef_],
            "fitted_parameters": 2,
        },
        perf_counter() - start,
    )


def run_ridge_cycle_sensors(
    arrays: dict[str, object],
    output_root: Path,
    config: dict[str, object],
    retained_features: tuple[str, ...],
) -> dict[str, object]:
    start = perf_counter()
    train = arrays["train"]
    validation = arrays["validation"]
    model = Ridge(alpha=float(config["ridge_alpha"]))
    model.fit(train["cycle_sensors"], train["target"])
    predictions = model.predict(validation["cycle_sensors"])
    return save_run(
        "B2",
        "Ridge regression on cycle plus current retained features",
        "Do current sensor values add evidence beyond engine age?",
        validation,
        predictions,
        output_root,
        config,
        {
            "alpha": float(config["ridge_alpha"]),
            "intercept": float(model.intercept_),
            "feature_names": ["cycle"] + list(retained_features),
            "coefficients": [float(value) for value in model.coef_],
            "fitted_parameters": len(model.coef_) + 1,
        },
        perf_counter() - start,
    )


def save_run(
    run_id: str,
    model_name: str,
    question: str,
    validation: dict[str, np.ndarray],
    predictions: np.ndarray,
    output_root: Path,
    stage_config: dict[str, object],
    model_details: dict[str, object],
    runtime_seconds: float,
) -> dict[str, object]:
    overall = metric_bundle(validation["target"], predictions)
    bands = metrics_by_rul_band(validation["target"], predictions)
    negative_count = int(np.sum(predictions < 0.0))
    result = {
        "run_id": run_id,
        "model": model_name,
        "question": question,
        "device": "cpu",
        "runtime_seconds": runtime_seconds,
        "prediction_clipping": stage_config["prediction_clipping"],
        "validation_metrics": {"overall": overall, "rul_bands": bands},
        "prediction_diagnostics": {
            "minimum": float(np.min(predictions)),
            "maximum": float(np.max(predictions)),
            "negative_prediction_count": negative_count,
        },
        "model_details": model_details,
    }

    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    with (run_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["unit_id", "cycle", "actual_rul", "predicted_rul"])
        writer.writerows(
            zip(
                validation["unit_id"],
                validation["raw_cycle"],
                validation["target"],
                predictions,
            )
        )
    return result


def stage_decision(
    results: dict[str, dict[str, object]], config: dict[str, object]
) -> dict[str, object]:
    b1 = results["B1"]["validation_metrics"]
    b2 = results["B2"]["validation_metrics"]
    b1_overall = b1["overall"]
    b2_overall = b2["overall"]
    b1_near_bias = abs(b1["rul_bands"]["near_failure_0_30"]["signed_bias"])
    b2_near_bias = abs(b2["rul_bands"]["near_failure_0_30"]["signed_bias"])
    tolerance = float(config["near_failure_absolute_bias_tolerance_cycles"])

    rmse_improved = b2_overall["rmse"] < b1_overall["rmse"]
    mae_improved = b2_overall["mae"] < b1_overall["mae"]
    near_bias_acceptable = b2_near_bias <= b1_near_bias + tolerance
    passed = rmse_improved and mae_improved and near_bias_acceptable
    return {
        "outcome": "proceed_to_stage2" if passed else "pause_and_audit",
        "sensors_add_evidence_beyond_age": passed,
        "criteria": {
            "b2_rmse_lower_than_b1": rmse_improved,
            "b2_mae_lower_than_b1": mae_improved,
            "b2_near_failure_absolute_bias_within_tolerance": near_bias_acceptable,
            "near_failure_tolerance_cycles": tolerance,
        },
        "relative_rmse_improvement_percent": 100.0
        * (b1_overall["rmse"] - b2_overall["rmse"])
        / b1_overall["rmse"],
        "relative_mae_improvement_percent": 100.0
        * (b1_overall["mae"] - b2_overall["mae"])
        / b1_overall["mae"],
    }


if __name__ == "__main__":
    raise SystemExit(main())
