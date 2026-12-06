"""Refit the frozen FD001 model and evaluate the official test set once."""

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
    load_test_rul_file,
    load_trajectory_file,
    validate_trajectories,
)
from ee541_rul.metrics import metric_bundle, metrics_by_rul_band  # noqa: E402
from ee541_rul.models import ShallowMLP, parameter_count  # noqa: E402
from ee541_rul.runtime import choose_torch_compute, execution_provenance  # noqa: E402
from ee541_rul.stage2_data import eligible_cycle_statistics  # noqa: E402
from ee541_rul.stage3 import build_adaptive_summary_arrays  # noqa: E402
from ee541_rul.stage7 import (  # noqa: E402
    build_terminal_summary_arrays,
    fixed_epoch_count,
)
from ee541_rul.training import (  # noqa: E402
    fit_fixed_epochs_regressor,
    set_reproducible_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=PROJECT_ROOT / "CMAPSSData"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "stage7_official_test.json",
    )
    parser.add_argument("--seed-run-dir", type=Path, required=True)
    parser.add_argument("--analysis-run-dir", type=Path, required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "stage7"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    seed_path = args.seed_run_dir / "stage5_seed_summary.json"
    analysis_path = args.analysis_run_dir / "stage6_analysis_summary.json"
    seed_summary = json.loads(seed_path.read_text(encoding="utf-8"))
    analysis_summary = json.loads(analysis_path.read_text(encoding="utf-8"))
    best_epochs = validate_inputs(seed_summary, analysis_summary, config)
    started = datetime.now(timezone.utc)
    stage_started = perf_counter()

    train_records = load_trajectory_file(args.data_dir / "train_FD001.txt")
    test_records = load_trajectory_file(args.data_dir / "test_FD001.txt")
    terminal_rul = load_test_rul_file(args.data_dir / "RUL_FD001.txt")
    train_grouped = group_by_engine(train_records)
    test_grouped = group_by_engine(test_records)
    if not validate_trajectories(train_grouped)["passed"]:
        raise RuntimeError("Training trajectory integrity checks failed.")
    if not validate_trajectories(test_grouped)["passed"]:
        raise RuntimeError("Test trajectory integrity checks failed.")
    train_ids = tuple(sorted(train_grouped))
    test_ids = tuple(sorted(test_grouped))
    if test_ids != tuple(range(1, len(test_ids) + 1)):
        raise RuntimeError("FD001 test engine IDs are not contiguous from one.")

    constant_features = find_constant_features(train_records, train_ids)
    retained_features = tuple(
        feature for feature in FEATURE_NAMES if feature not in set(constant_features)
    )
    if retained_features != tuple(seed_summary["data"]["retained_features"]):
        raise RuntimeError("Full-training retained channels differ from the frozen set.")
    stats = fit_standardizer(train_records, train_ids, retained_features)
    cycle_mean, cycle_deviation = eligible_cycle_statistics(
        train_grouped, train_ids, int(config["minimum_history"])
    )
    train = build_adaptive_summary_arrays(
        train_grouped,
        train_ids,
        int(config["maximum_window_length"]),
        int(config["minimum_history"]),
        retained_features,
        stats,
        cycle_mean,
        cycle_deviation,
    )
    test = build_terminal_summary_arrays(
        test_grouped,
        test_ids,
        terminal_rul,
        int(config["maximum_window_length"]),
        int(config["minimum_history"]),
        retained_features,
        stats,
        cycle_mean,
        cycle_deviation,
    )

    compute = choose_torch_compute()
    if "PyTorch is not installed" in compute.reason:
        raise RuntimeError(compute.reason)
    device = torch.device(compute.device)
    print(f"Compute: {compute.reason}")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    set_reproducible_seed(int(config["training_seed"]))
    model = ShallowMLP(
        input_width=int(train["summary"].shape[1]),
        hidden_width=int(config["hidden_width"]),
    )
    predictions, trace = fit_fixed_epochs_regressor(
        model,
        train["summary"],
        train["target"],
        test["summary"],
        device,
        args.output_dir,
        config,
    )
    metrics = metric_bundle(test["target"], predictions)
    band_metrics = metrics_by_rul_band(test["target"], predictions)
    write_predictions(args.output_dir / "test_predictions.csv", test, predictions)

    summary: dict[str, Any] = {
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
        "predeclared_final_fit_rule": {
            "validation_best_epochs_by_seed": best_epochs,
            "fixed_epoch_count": int(config["fixed_epochs"]),
            "rule": "Median best epoch across frozen seeds 541, 542, and 543.",
            "reason": (
                "Use every labelled training engine without using official test "
                "labels for early stopping or model selection."
            ),
        },
        "frozen_sources": {
            "seed_summary": str(seed_path),
            "seed_commit": seed_summary["provenance"]["git"]["commit"],
            "analysis_summary": str(analysis_path),
            "analysis_commit": analysis_summary["provenance"]["git"]["commit"],
        },
        "data": {
            "training_engine_count": len(train_ids),
            "training_endpoint_count": int(len(train["target"])),
            "test_engine_count": len(test_ids),
            "test_prediction_count": int(len(test["target"])),
            "test_history_length_minimum": int(test["history_length"].min()),
            "test_history_length_maximum": int(test["history_length"].max()),
            "retained_features": list(retained_features),
            "cycle_mean": cycle_mean,
            "cycle_population_standard_deviation": cycle_deviation,
        },
        "model": {
            "family": "shallow fully connected neural network",
            "hidden_width": int(config["hidden_width"]),
            "trainable_parameter_count": parameter_count(model),
            "input_width": int(train["summary"].shape[1]),
            "history_rule": "most recent min(50, observed cycles), minimum 30",
            "prediction_clipping": "none",
        },
        "training_trace": trace,
        "official_test_metrics": {
            "overall": metrics,
            "rul_bands": band_metrics,
        },
        "prediction_diagnostics": {
            "minimum": float(np.min(predictions)),
            "maximum": float(np.max(predictions)),
            "negative_prediction_count": int(np.sum(predictions < 0.0)),
        },
        "decision": {
            "official_test_evaluated_once": True,
            "model_selection_reopened": False,
            "additional_test_guided_training_permitted": False,
        },
        "artifacts": {
            "predictions": "test_predictions.csv",
            "training_history": "history.csv",
            "final_checkpoint": "final.pt",
        },
    }
    summary_path = args.output_dir / "stage7_official_test_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("STAGE 7 OFFICIAL TEST EVALUATION FINISHED")
    print(json.dumps(summary["official_test_metrics"], indent=2))
    print(json.dumps(summary["prediction_diagnostics"], indent=2))
    print(f"Summary: {summary_path.resolve()}")
    return 0


def validate_inputs(
    seeds: dict[str, Any], analysis: dict[str, Any], config: dict[str, Any]
) -> dict[str, int]:
    if seeds["status"] != "complete" or analysis["status"] != "complete":
        raise ValueError("A required frozen-pipeline input is incomplete.")
    if seeds["provenance"]["git"]["dirty"] or analysis["provenance"]["git"]["dirty"]:
        raise ValueError("A required frozen-pipeline input came from a dirty checkout.")
    if not seeds["decision"]["configuration_remains_frozen"]:
        raise ValueError("Stage 5 did not freeze the model configuration.")
    expected_recipe = (
        seeds["frozen_configuration"]["learning_rate"],
        seeds["frozen_configuration"]["batch_size"],
        seeds["frozen_configuration"]["weight_decay"],
    )
    configured_recipe = (
        config["learning_rate"],
        config["batch_size"],
        config["weight_decay"],
    )
    if expected_recipe != configured_recipe:
        raise ValueError("Stage 7 training recipe differs from the frozen recipe.")
    best_epochs = {
        run_id: int(result["training_trace"]["best_epoch"])
        for run_id, result in seeds["runs"].items()
    }
    if tuple(best_epochs) != ("SEED_541", "SEED_542", "SEED_543"):
        raise ValueError("Stage 5 seed order differs from the predeclared rule.")
    derived_epochs = fixed_epoch_count(tuple(best_epochs.values()))
    if derived_epochs != int(config["fixed_epochs"]):
        raise ValueError("Fixed epochs do not equal the median Stage 5 best epoch.")
    return best_epochs


def write_predictions(
    path: Path, test: dict[str, np.ndarray], predictions: np.ndarray
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "unit_id",
                "last_observed_cycle",
                "history_length_used",
                "actual_terminal_rul",
                "predicted_terminal_rul",
                "signed_error",
            ]
        )
        for unit_id, cycle, history, actual, predicted in zip(
            test["unit_id"],
            test["cycle"],
            test["history_length"],
            test["target"],
            predictions,
        ):
            writer.writerow(
                [
                    int(unit_id),
                    int(cycle),
                    int(history),
                    float(actual),
                    float(predicted),
                    float(predicted - actual),
                ]
            )


if __name__ == "__main__":
    raise SystemExit(main())
