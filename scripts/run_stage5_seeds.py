"""Confirm the frozen adaptive-W50 model across three training seeds."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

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
from ee541_rul.models import ShallowMLP, parameter_count  # noqa: E402
from ee541_rul.runtime import choose_torch_compute, execution_provenance  # noqa: E402
from ee541_rul.stage2_data import eligible_cycle_statistics  # noqa: E402
from ee541_rul.stage3 import build_adaptive_summary_arrays  # noqa: E402
from ee541_rul.stage5 import summarize_seed_runs  # noqa: E402
from ee541_rul.training import fit_regressor, set_reproducible_seed  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=PROJECT_ROOT / "CMAPSSData"
    )
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "stage5_seeds.json"
    )
    parser.add_argument("--baseline-run-dir", type=Path, required=True)
    parser.add_argument("--controls-run-dir", type=Path, required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "stage5"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    baseline_path = args.baseline_run_dir / "stage3_coverage_summary.json"
    baseline_summary = json.loads(baseline_path.read_text(encoding="utf-8"))
    controls_path = args.controls_run_dir / "stage4_training_controls_summary.json"
    controls_summary = json.loads(controls_path.read_text(encoding="utf-8"))
    validate_inputs(baseline_summary, controls_summary, config)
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
    train = build_adaptive_summary_arrays(
        grouped,
        training_ids,
        int(config["maximum_window_length"]),
        int(config["minimum_history"]),
        retained_features,
        stats,
        cycle_mean,
        cycle_deviation,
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
    validate_alignment(
        baseline_summary,
        args.baseline_run_dir / "ADAPTIVE_W50" / "predictions.csv",
        train,
        validation,
        retained_features,
        cycle_mean,
        cycle_deviation,
    )

    compute = choose_torch_compute()
    if "PyTorch is not installed" in compute.reason:
        raise RuntimeError(compute.reason)
    device = torch.device(compute.device)
    print(f"Compute: {compute.reason}")
    args.output_dir.mkdir(parents=True, exist_ok=False)

    baseline = dict(baseline_summary["results"]["ADAPTIVE_W50"])
    baseline["training_seed"] = int(config["training_seeds"][0])
    runs: dict[str, Any] = {f"SEED_{baseline['training_seed']}": baseline}
    for seed in config["new_training_seeds"]:
        seed = int(seed)
        run_id = f"SEED_{seed}"
        run_dir = args.output_dir / run_id
        run_config = {**config, "training_seed": seed}
        set_reproducible_seed(seed)
        model = ShallowMLP(
            input_width=int(train["summary"].shape[1]),
            hidden_width=int(config["hidden_width"]),
        )
        predictions, trace = fit_regressor(
            model,
            train["summary"],
            train["target"],
            validation["summary"],
            validation["target"],
            device,
            run_dir,
            run_config,
            resume=False,
        )
        result = result_bundle(
            run_id, seed, validation, predictions, model, trace, device
        )
        save_result(run_dir, validation, predictions, result)
        runs[run_id] = result

    seed_statistics = summarize_seed_runs(runs)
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
        "data": {
            "training_engine_count": len(training_ids),
            "validation_engine_count": len(validation_ids),
            "training_sample_count": int(len(train["target"])),
            "validation_sample_count": int(len(validation["target"])),
            "retained_features": list(retained_features),
            "cycle_mean": cycle_mean,
            "cycle_population_standard_deviation": cycle_deviation,
        },
        "frozen_configuration": {
            "model": "adaptive-W50 shallow A2 MLP",
            "learning_rate": config["learning_rate"],
            "batch_size": config["batch_size"],
            "weight_decay": config["weight_decay"],
            "source_controls_summary": str(controls_path),
            "source_controls_commit": controls_summary["provenance"]["git"][
                "commit"
            ],
        },
        "baseline_source": {
            "summary": str(baseline_path),
            "commit": baseline_summary["provenance"]["git"]["commit"],
        },
        "runs": runs,
        "seed_statistics": seed_statistics,
        "decision": {
            "configuration_remains_frozen": True,
            "tuning_reopened": False,
            "checkpoint_rule": (
                "Use the seed-541 checkpoint for subsequent validation analysis; "
                "report all three seed metrics and their mean and deviation."
            ),
        },
    }
    summary_path = args.output_dir / "stage5_seed_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("STAGE 5 FINAL SEED CONFIRMATION FINISHED")
    for run_id, result in runs.items():
        print_result(run_id, result)
    print(json.dumps(seed_statistics, indent=2))
    print(f"Summary: {summary_path.resolve()}")
    return 0


def validate_inputs(
    baseline: dict[str, Any], controls: dict[str, Any], config: dict[str, Any]
) -> None:
    if baseline["status"] != "complete" or controls["status"] != "complete":
        raise ValueError("A required frozen-configuration input is incomplete.")
    if baseline["provenance"]["git"]["dirty"] or controls["provenance"]["git"]["dirty"]:
        raise ValueError("A required frozen-configuration input is dirty.")
    decision = controls["decision"]
    expected = (
        decision["selected_learning_rate"],
        decision["selected_batch_size"],
        decision["selected_weight_decay"],
    )
    configured = (
        config["learning_rate"],
        config["batch_size"],
        config["weight_decay"],
    )
    if expected != configured:
        raise ValueError("Stage 5 configuration does not match the Stage 4 decision.")
    if baseline["decision"]["selected_window"] != config["maximum_window_length"]:
        raise ValueError("Stage 5 history rule does not match the selected W50 rule.")


def validate_alignment(
    baseline_summary: dict[str, Any],
    predictions_path: Path,
    train: dict[str, np.ndarray],
    validation: dict[str, np.ndarray],
    retained_features: tuple[str, ...],
    cycle_mean: float,
    cycle_deviation: float,
) -> None:
    data = baseline_summary["data"]
    if data["retained_features"] != list(retained_features):
        raise ValueError("Retained features differ from the frozen baseline.")
    if data["training_sample_count"] != len(train["target"]):
        raise ValueError("Training endpoints differ from the frozen baseline.")
    if data["validation_sample_count"] != len(validation["target"]):
        raise ValueError("Validation endpoints differ from the frozen baseline.")
    if not np.isclose(data["cycle_mean"], cycle_mean):
        raise ValueError("Cycle mean differs from the frozen baseline.")
    if not np.isclose(data["cycle_population_standard_deviation"], cycle_deviation):
        raise ValueError("Cycle deviation differs from the frozen baseline.")
    with predictions_path.open(encoding="utf-8", newline="") as handle:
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


def result_bundle(
    run_id: str,
    seed: int,
    validation: dict[str, np.ndarray],
    predictions: np.ndarray,
    model: torch.nn.Module,
    trace: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "training_seed": seed,
        "model": "Frozen adaptive-W50 shallow A2 MLP",
        "device": str(device),
        "runtime_seconds": float(trace["runtime_seconds"]),
        "prediction_clipping": "none",
        "validation_metrics": {
            "overall": metric_bundle(validation["target"], predictions),
            "rul_bands": metrics_by_rul_band(validation["target"], predictions),
        },
        "prediction_diagnostics": {
            "minimum": float(np.min(predictions)),
            "maximum": float(np.max(predictions)),
            "negative_prediction_count": int(np.sum(predictions < 0.0)),
        },
        "model_details": {
            "model_family": "fully_connected",
            "hidden_layer_count": 1,
            "hidden_widths": [model.network[0].out_features],
            "trainable_parameter_count": parameter_count(model),
            "input_shape_without_batch": list(validation["summary"].shape[1:]),
            "maximum_summary_window_length": 50,
            "minimum_history": 30,
        },
        "training_trace": trace,
    }


def save_result(
    run_dir: Path,
    validation: dict[str, np.ndarray],
    predictions: np.ndarray,
    result: dict[str, Any],
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    with (run_dir / "predictions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["unit_id", "cycle", "actual_rul", "predicted_rul"])
        writer.writerows(
            zip(
                validation["unit_id"],
                validation["cycle"],
                validation["target"],
                predictions,
            )
        )


def print_result(label: str, result: dict[str, Any]) -> None:
    overall = result["validation_metrics"]["overall"]
    print(
        f"{label}: RMSE={overall['rmse']:.4f}, MAE={overall['mae']:.4f}, "
        f"bias={overall['signed_bias']:.4f}, NASA={overall['nasa_score']:.4f}"
    )


if __name__ == "__main__":
    raise SystemExit(main())
