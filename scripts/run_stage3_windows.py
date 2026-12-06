"""Compare one new 30-cycle A2 model with the verified 50-cycle A2 reference."""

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
from ee541_rul.stage2_data import (  # noqa: E402
    build_stage2_arrays,
    eligible_cycle_statistics,
)
from ee541_rul.stage3 import decide_window_comparison, filter_aligned_arrays  # noqa: E402
from ee541_rul.training import fit_regressor, set_reproducible_seed  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=PROJECT_ROOT / "CMAPSSData"
    )
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "stage3_windows.json"
    )
    parser.add_argument("--reference-run-dir", type=Path, required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "stage3"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    started = datetime.now(timezone.utc)
    stage_started = perf_counter()

    reference_summary_path = args.reference_run_dir / "stage2_summary.json"
    reference_summary = json.loads(
        reference_summary_path.read_text(encoding="utf-8")
    )
    validate_reference_configuration(reference_summary, config)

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

    minimum_endpoint_cycle = int(config["minimum_endpoint_cycle"])
    cycle_mean, cycle_deviation = eligible_cycle_statistics(
        grouped, training_ids, minimum_endpoint_cycle
    )
    candidate_window = int(config["candidate_window_length"])
    train = filter_aligned_arrays(
        build_stage2_arrays(
            grouped,
            training_ids,
            candidate_window,
            retained_features,
            stats,
            cycle_mean,
            cycle_deviation,
        ),
        minimum_endpoint_cycle,
    )
    validation = filter_aligned_arrays(
        build_stage2_arrays(
            grouped,
            validation_ids,
            candidate_window,
            retained_features,
            stats,
            cycle_mean,
            cycle_deviation,
        ),
        minimum_endpoint_cycle,
    )

    reference = reference_summary["runs"]["A2"]
    validate_reference_alignment(
        reference_summary,
        args.reference_run_dir / "A2" / "predictions.csv",
        validation,
        retained_features,
        cycle_mean,
        cycle_deviation,
        len(train["target"]),
    )

    compute = choose_torch_compute()
    if "PyTorch is not installed" in compute.reason:
        raise RuntimeError(compute.reason)
    device = torch.device(compute.device)
    print(f"Compute: {compute.reason}")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    run_dir = args.output_dir / "W30"
    set_reproducible_seed(int(config["split_seed"]))
    model = ShallowMLP(
        input_width=int(train["summary"].shape[1]),
        hidden_width=int(config["hidden_width"]),
    )
    predictions, training_trace = fit_regressor(
        model,
        train["summary"],
        train["target"],
        validation["summary"],
        validation["target"],
        device,
        run_dir,
        config,
        resume=False,
    )
    candidate = result_bundle(
        validation,
        predictions,
        model,
        training_trace,
        device,
        candidate_window,
    )
    save_result(run_dir, validation, predictions, candidate)

    decision = decide_window_comparison(candidate, reference, config)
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
            "minimum_endpoint_cycle": minimum_endpoint_cycle,
            "retained_features": list(retained_features),
            "cycle_mean": cycle_mean,
            "cycle_population_standard_deviation": cycle_deviation,
        },
        "reference_w50": {
            "source_summary": str(reference_summary_path),
            "source_commit": reference_summary["provenance"]["git"]["commit"],
            "result": reference,
        },
        "candidate_w30": candidate,
        "decision": decision,
    }
    summary_path = args.output_dir / "stage3_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("STAGE 3 BOUNDED WINDOW COMPARISON FINISHED")
    print_result("W30", candidate)
    print_result("W50 reference", reference)
    print(f"Decision: {decision['outcome']}")
    print(f"Run W80: {decision['run_w80']}")
    print(f"Summary: {summary_path.resolve()}")
    return 0


def validate_reference_configuration(
    reference_summary: dict[str, Any], config: dict[str, Any]
) -> None:
    if reference_summary["status"] != "complete":
        raise ValueError("The W50 reference summary is not complete.")
    if reference_summary["provenance"]["git"]["dirty"]:
        raise ValueError("The W50 reference came from a dirty Git checkout.")
    if "A2" not in reference_summary["runs"]:
        raise ValueError("The reference summary does not contain A2.")

    reference_config = reference_summary["config"]
    exact_keys = (
        "split_seed",
        "validation_fraction",
        "batch_size",
        "maximum_epochs",
        "early_stopping_patience",
        "minimum_validation_loss_change",
        "learning_rate",
        "weight_decay",
        "hidden_width",
        "prediction_clipping",
    )
    for key in exact_keys:
        if reference_config[key] != config[key]:
            raise ValueError(f"W50 reference mismatch for {key}.")
    if int(reference_config["window_length"]) != int(
        config["reference_window_length"]
    ):
        raise ValueError("The reference window length is not 50 cycles.")


def validate_reference_alignment(
    reference_summary: dict[str, Any],
    predictions_path: Path,
    validation: dict[str, np.ndarray],
    retained_features: tuple[str, ...],
    cycle_mean: float,
    cycle_deviation: float,
    training_sample_count: int,
) -> None:
    reference_data = reference_summary["data"]
    if reference_data["retained_features"] != list(retained_features):
        raise ValueError("The W30 and W50 retained features differ.")
    if int(reference_data["training_sample_count"]) != training_sample_count:
        raise ValueError("The W30 and W50 training endpoints differ.")
    if int(reference_data["validation_sample_count"]) != len(validation["target"]):
        raise ValueError("The W30 and W50 validation endpoint counts differ.")
    if not np.isclose(reference_data["cycle_mean"], cycle_mean):
        raise ValueError("The W30 and W50 cycle means differ.")
    if not np.isclose(
        reference_data["cycle_population_standard_deviation"], cycle_deviation
    ):
        raise ValueError("The W30 and W50 cycle deviations differ.")

    with predictions_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    reference_unit_ids = np.asarray([int(row["unit_id"]) for row in rows])
    reference_cycles = np.asarray([int(row["cycle"]) for row in rows])
    reference_targets = np.asarray([float(row["actual_rul"]) for row in rows])
    np.testing.assert_array_equal(reference_unit_ids, validation["unit_id"])
    np.testing.assert_array_equal(reference_cycles, validation["cycle"])
    np.testing.assert_allclose(reference_targets, validation["target"])


def result_bundle(
    validation: dict[str, np.ndarray],
    predictions: np.ndarray,
    model: torch.nn.Module,
    training_trace: dict[str, Any],
    device: torch.device,
    window_length: int,
) -> dict[str, Any]:
    return {
        "run_id": "W30",
        "model": "Shallow A2 MLP with current value, 30-cycle mean, and slope",
        "question": "Does 30-cycle context match or improve on the 50-cycle reference?",
        "device": str(device),
        "runtime_seconds": float(training_trace["runtime_seconds"]),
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
            "summary_window_length": window_length,
        },
        "training_trace": training_trace,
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
