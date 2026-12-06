"""Analyze frozen validation predictions without training another model."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import sklearn
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from ee541_rul.data import (  # noqa: E402
    FEATURE_NAMES,
    find_constant_features,
    fit_standardizer,
    group_by_engine,
    load_trajectory_file,
    make_engine_split,
    validate_trajectories,
)
from ee541_rul.metrics import metric_bundle, metrics_by_rul_band  # noqa: E402
from ee541_rul.models import ShallowMLP  # noqa: E402
from ee541_rul.runtime import choose_torch_compute, execution_provenance  # noqa: E402
from ee541_rul.stage2_data import eligible_cycle_statistics  # noqa: E402
from ee541_rul.stage3 import build_adaptive_summary_arrays  # noqa: E402
from ee541_rul.stage6 import (  # noqa: E402
    engine_error_summaries,
    select_trajectory_cases,
    summary_columns_for_channel,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=PROJECT_ROOT / "CMAPSSData"
    )
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "stage6_analysis.json"
    )
    parser.add_argument("--baseline-run-dir", type=Path, required=True)
    parser.add_argument("--seed-run-dir", type=Path, required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "stage6"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    baseline_path = args.baseline_run_dir / "stage3_coverage_summary.json"
    baseline_summary = json.loads(baseline_path.read_text(encoding="utf-8"))
    seed_path = args.seed_run_dir / "stage5_seed_summary.json"
    seed_summary = json.loads(seed_path.read_text(encoding="utf-8"))
    validate_inputs(baseline_summary, seed_summary, config)
    started = datetime.now(timezone.utc)
    stage_started = perf_counter()

    records = load_trajectory_file(args.data_dir / "train_FD001.txt")
    grouped = group_by_engine(records)
    if not validate_trajectories(grouped)["passed"]:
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
    cycle_mean, cycle_deviation = eligible_cycle_statistics(
        grouped, training_ids, int(config["minimum_history"])
    )
    validation = build_adaptive_summary_arrays(
        grouped,
        validation_ids,
        int(config["maximum_window_length"]),
        int(config["minimum_history"]),
        retained_features,
        stats,
        cycle_mean,
        cycle_deviation,
    )
    saved_predictions = load_saved_predictions(
        args.baseline_run_dir / "ADAPTIVE_W50" / "predictions.csv", validation
    )

    compute = choose_torch_compute()
    if "PyTorch is not installed" in compute.reason:
        raise RuntimeError(compute.reason)
    device = torch.device(compute.device)
    model = ShallowMLP(
        input_width=int(validation["summary"].shape[1]),
        hidden_width=int(config["hidden_width"]),
    )
    checkpoint = load_checkpoint(
        args.baseline_run_dir / "ADAPTIVE_W50" / "best.pt", device
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    reproduced = predict_raw(
        model,
        validation["summary"],
        device,
        int(config["inference_batch_size"]),
        float(checkpoint["target_mean"]),
        float(checkpoint["target_deviation"]),
    )
    maximum_reproduction_difference = float(
        np.max(np.abs(reproduced - saved_predictions))
    )
    if maximum_reproduction_difference > float(
        config["prediction_reproduction_tolerance_cycles"]
    ):
        raise RuntimeError("Frozen checkpoint did not reproduce saved predictions.")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    base_metrics = metric_bundle(validation["target"], reproduced)
    occlusion_rows: list[dict[str, Any]] = []
    feature_count = len(retained_features)
    for channel_index, name in enumerate(retained_features):
        occluded = validation["summary"].copy()
        columns = summary_columns_for_channel(channel_index, feature_count)
        occluded[:, columns] = 0.0
        predictions = predict_raw(
            model,
            occluded,
            device,
            int(config["inference_batch_size"]),
            float(checkpoint["target_mean"]),
            float(checkpoint["target_deviation"]),
        )
        metrics = metric_bundle(validation["target"], predictions)
        occlusion_rows.append(
            {
                "channel": name,
                "channel_type": "sensor" if name.startswith("sensor_") else "setting",
                "rmse": metrics["rmse"],
                "rmse_increase": metrics["rmse"] - base_metrics["rmse"],
                "mae": metrics["mae"],
                "mae_increase": metrics["mae"] - base_metrics["mae"],
                "nasa_score": metrics["nasa_score"],
                "summary_columns_zeroed": list(columns),
            }
        )
    occlusion_rows.sort(key=lambda row: row["rmse_increase"], reverse=True)
    write_csv(args.output_dir / "channel_occlusion.csv", occlusion_rows)

    engine_rows = engine_error_summaries(
        validation["unit_id"],
        validation["cycle"],
        validation["target"],
        reproduced,
    )
    engine_rows.sort(key=lambda row: row["mean_absolute_error"], reverse=True)
    write_csv(args.output_dir / "engine_failure_summary.csv", engine_rows)
    cases = select_trajectory_cases(engine_rows)
    case_details: dict[str, Any] = {}
    for case_name, unit_id in cases.items():
        indices = np.flatnonzero(validation["unit_id"] == unit_id)
        order = indices[np.argsort(validation["cycle"][indices])]
        case_rows = [
            {
                "case": case_name,
                "unit_id": unit_id,
                "cycle": int(validation["cycle"][index]),
                "actual_rul": float(validation["target"][index]),
                "predicted_rul": float(reproduced[index]),
                "signed_error": float(reproduced[index] - validation["target"][index]),
            }
            for index in order
        ]
        write_csv(args.output_dir / f"trajectory_{case_name}.csv", case_rows)
        plot_trajectory(
            args.output_dir / f"trajectory_{case_name}.png",
            case_name,
            unit_id,
            validation["cycle"][order],
            validation["target"][order],
            reproduced[order],
        )
        case_details[case_name] = next(
            row for row in engine_rows if row["unit_id"] == unit_id
        )

    sensor_rows = [row for row in occlusion_rows if row["channel_type"] == "sensor"]
    summary = {
        "stage": config["stage"],
        "status": "complete",
        "started_utc": started.isoformat(),
        "runtime_seconds": perf_counter() - stage_started,
        "provenance": {
            **execution_provenance(PROJECT_ROOT),
            "numpy_version": np.__version__,
            "scikit_learn_version": sklearn.__version__,
            "torch_version": torch.__version__,
        },
        "compute": compute.to_dict(),
        "config": config,
        "frozen_sources": {
            "baseline_summary": str(baseline_path),
            "baseline_commit": baseline_summary["provenance"]["git"]["commit"],
            "seed_summary": str(seed_path),
            "seed_commit": seed_summary["provenance"]["git"]["commit"],
        },
        "prediction_reproduction": {
            "maximum_absolute_difference_cycles": maximum_reproduction_difference,
            "tolerance_cycles": config["prediction_reproduction_tolerance_cycles"],
        },
        "validation_metrics": {
            "overall": base_metrics,
            "rul_bands": metrics_by_rul_band(validation["target"], reproduced),
        },
        "channel_occlusion": {
            "interpretation": (
                "Zeroing a standardized channel removes its current value, mean, and "
                "slope at inference. Positive RMSE increase means the frozen model used it."
            ),
            "ranked_all_channels": occlusion_rows,
            "ranked_sensors": sensor_rows,
        },
        "failure_cases": {
            "top_by_engine_mean_absolute_error": engine_rows[
                : int(config["failure_case_count"])
            ],
            "trajectory_selection": cases,
            "selected_case_details": case_details,
        },
        "artifacts": {
            "channel_occlusion_csv": "channel_occlusion.csv",
            "engine_failure_summary_csv": "engine_failure_summary.csv",
            "trajectory_files": [
                f"trajectory_{case}.csv" for case in cases
            ]
            + [f"trajectory_{case}.png" for case in cases],
        },
    }
    summary_path = args.output_dir / "stage6_analysis_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("STAGE 6 VALIDATION ANALYSIS FINISHED")
    print(json.dumps(summary["validation_metrics"], indent=2))
    print("Top five sensor occlusion RMSE increases:")
    print(json.dumps(sensor_rows[:5], indent=2))
    print("Top five failure engines:")
    print(json.dumps(summary["failure_cases"]["top_by_engine_mean_absolute_error"], indent=2))
    print(f"Trajectory cases: {cases}")
    print(f"Summary: {summary_path.resolve()}")
    return 0


def validate_inputs(
    baseline: dict[str, Any], seeds: dict[str, Any], config: dict[str, Any]
) -> None:
    if baseline["status"] != "complete" or seeds["status"] != "complete":
        raise ValueError("A required analysis input is incomplete.")
    if baseline["provenance"]["git"]["dirty"] or seeds["provenance"]["git"]["dirty"]:
        raise ValueError("A required analysis input came from a dirty checkout.")
    if baseline["decision"]["selected_window"] != config["maximum_window_length"]:
        raise ValueError("The analysis window does not match the frozen model.")
    if int(config["training_seed"]) != 541:
        raise ValueError("Detailed analysis is predeclared for seed 541.")


def load_saved_predictions(
    path: Path, validation: dict[str, np.ndarray]
) -> np.ndarray:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    np.testing.assert_array_equal(
        np.asarray([int(row["unit_id"]) for row in rows]), validation["unit_id"]
    )
    np.testing.assert_array_equal(
        np.asarray([int(row["cycle"]) for row in rows]), validation["cycle"]
    )
    np.testing.assert_allclose(
        np.asarray([float(row["actual_rul"]) for row in rows]), validation["target"]
    )
    return np.asarray([float(row["predicted_rul"]) for row in rows])


def load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def predict_raw(
    model: torch.nn.Module,
    inputs: np.ndarray,
    device: torch.device,
    batch_size: int,
    target_mean: float,
    target_deviation: float,
) -> np.ndarray:
    batches: list[np.ndarray] = []
    use_mixed_precision = device.type == "cuda"
    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            batch = torch.from_numpy(inputs[start : start + batch_size]).to(device)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_mixed_precision,
            ):
                prediction = model(batch)
            batches.append(prediction.float().cpu().numpy())
    scaled = np.concatenate(batches).astype(np.float64)
    return scaled * target_deviation + target_mean


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty analysis table: {path.name}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_trajectory(
    path: Path,
    case_name: str,
    unit_id: int,
    cycles: np.ndarray,
    actual: np.ndarray,
    predicted: np.ndarray,
) -> None:
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.plot(cycles, actual, label="True RUL", linewidth=2)
    axis.plot(cycles, predicted, label="Predicted RUL", linewidth=1.5)
    axis.set_title(f"{case_name.title()} case: validation engine {unit_id}")
    axis.set_xlabel("Observed cycle")
    axis.set_ylabel("Remaining useful life (cycles)")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    raise SystemExit(main())
