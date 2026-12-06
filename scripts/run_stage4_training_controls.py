"""Run sequential batch-size and weight-decay controls after learning rate."""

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
from ee541_rul.stage4 import decide_single_candidate  # noqa: E402
from ee541_rul.training import fit_regressor, set_reproducible_seed  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=PROJECT_ROOT / "CMAPSSData"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "stage4_training_controls.json",
    )
    parser.add_argument("--baseline-run-dir", type=Path, required=True)
    parser.add_argument("--learning-rate-run-dir", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "stage4_controls",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    baseline_path = args.baseline_run_dir / "stage3_coverage_summary.json"
    baseline_summary = json.loads(baseline_path.read_text(encoding="utf-8"))
    learning_rate_path = (
        args.learning_rate_run_dir / "stage4_learning_rate_summary.json"
    )
    learning_rate_summary = json.loads(
        learning_rate_path.read_text(encoding="utf-8")
    )
    validate_inputs(baseline_summary, learning_rate_summary, config)
    baseline = dict(baseline_summary["results"]["ADAPTIVE_W50"])
    baseline["batch_size"] = int(config["baseline_batch_size"])
    baseline["weight_decay"] = float(config["baseline_weight_decay"])
    baseline["learning_rate"] = float(config["learning_rate"])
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

    batch_config = training_config(
        config,
        batch_size=int(config["candidate_batch_size"]),
        weight_decay=float(config["baseline_weight_decay"]),
    )
    batch_result = train_candidate(
        "BATCH_32",
        batch_config,
        train,
        validation,
        device,
        args.output_dir,
    )
    batch_decision = decide_single_candidate(baseline, batch_result, config)
    if batch_decision["select_candidate"]:
        regularization_baseline = batch_result
        selected_batch_size = int(config["candidate_batch_size"])
        regularization_baseline_id = "BATCH_32"
    else:
        regularization_baseline = baseline
        selected_batch_size = int(config["baseline_batch_size"])
        regularization_baseline_id = "BASELINE"

    weight_config = training_config(
        config,
        batch_size=selected_batch_size,
        weight_decay=float(config["candidate_weight_decay"]),
    )
    weight_result = train_candidate(
        "WEIGHT_DECAY_0.0001",
        weight_config,
        train,
        validation,
        device,
        args.output_dir,
    )
    weight_decision = decide_single_candidate(
        regularization_baseline, weight_result, config
    )

    final_batch_size = selected_batch_size
    final_weight_decay = (
        float(config["candidate_weight_decay"])
        if weight_decision["select_candidate"]
        else float(config["baseline_weight_decay"])
    )
    selected_run = (
        "WEIGHT_DECAY_0.0001"
        if weight_decision["select_candidate"]
        else regularization_baseline_id
    )
    decision = {
        "batch_size": batch_decision,
        "weight_decay": {
            **weight_decision,
            "comparison_baseline": regularization_baseline_id,
        },
        "selected_run": selected_run,
        "selected_batch_size": final_batch_size,
        "selected_weight_decay": final_weight_decay,
        "selected_learning_rate": float(config["learning_rate"]),
    }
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
        "baseline": {
            "source_summary": str(baseline_path),
            "source_commit": baseline_summary["provenance"]["git"]["commit"],
            "result": baseline,
        },
        "learning_rate_screen": {
            "source_summary": str(learning_rate_path),
            "source_commit": learning_rate_summary["provenance"]["git"]["commit"],
            "decision": learning_rate_summary["decision"],
        },
        "runs": {
            "BATCH_32": batch_result,
            "WEIGHT_DECAY_0.0001": weight_result,
        },
        "decision": decision,
    }
    summary_path = args.output_dir / "stage4_training_controls_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("STAGE 4 SEQUENTIAL TRAINING CONTROLS FINISHED")
    print_result("BASELINE", baseline)
    print_result("BATCH_32", batch_result)
    print_result("WEIGHT_DECAY_0.0001", weight_result)
    print(json.dumps(decision, indent=2))
    print(f"Summary: {summary_path.resolve()}")
    return 0


def training_config(
    config: dict[str, Any], batch_size: int, weight_decay: float
) -> dict[str, Any]:
    return {
        **config,
        "batch_size": batch_size,
        "weight_decay": weight_decay,
    }


def train_candidate(
    run_id: str,
    run_config: dict[str, Any],
    train: dict[str, np.ndarray],
    validation: dict[str, np.ndarray],
    device: torch.device,
    output_dir: Path,
) -> dict[str, Any]:
    run_dir = output_dir / run_id
    set_reproducible_seed(int(run_config["split_seed"]))
    model = ShallowMLP(
        input_width=int(train["summary"].shape[1]),
        hidden_width=int(run_config["hidden_width"]),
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
        run_id, run_config, validation, predictions, model, trace, device
    )
    save_result(run_dir, validation, predictions, result)
    return result


def validate_inputs(
    baseline: dict[str, Any], learning_rate: dict[str, Any], config: dict[str, Any]
) -> None:
    if baseline["status"] != "complete" or learning_rate["status"] != "complete":
        raise ValueError("A required Stage 4 input is incomplete.")
    if baseline["provenance"]["git"]["dirty"] or learning_rate["provenance"]["git"]["dirty"]:
        raise ValueError("A required Stage 4 input came from a dirty checkout.")
    if baseline["decision"]["selected_window"] != config["maximum_window_length"]:
        raise ValueError("The selected adaptive history does not match W50.")
    if learning_rate["decision"]["selected_learning_rate"] != config["learning_rate"]:
        raise ValueError("The learning-rate screen did not select the configured rate.")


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
        raise ValueError("Retained features differ from the selected baseline.")
    if data["training_sample_count"] != len(train["target"]):
        raise ValueError("Training endpoints differ from the selected baseline.")
    if data["validation_sample_count"] != len(validation["target"]):
        raise ValueError("Validation endpoints differ from the selected baseline.")
    if not np.isclose(data["cycle_mean"], cycle_mean):
        raise ValueError("Cycle mean differs from the selected baseline.")
    if not np.isclose(data["cycle_population_standard_deviation"], cycle_deviation):
        raise ValueError("Cycle deviation differs from the selected baseline.")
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
    run_config: dict[str, Any],
    validation: dict[str, np.ndarray],
    predictions: np.ndarray,
    model: torch.nn.Module,
    trace: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "learning_rate": float(run_config["learning_rate"]),
        "batch_size": int(run_config["batch_size"]),
        "weight_decay": float(run_config["weight_decay"]),
        "model": "Selected adaptive-W50 shallow A2 MLP",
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
