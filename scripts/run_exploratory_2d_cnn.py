"""Run one bounded post-test W30 2D-CNN hunch experiment."""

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
    make_engine_split,
    validate_trajectories,
)
from ee541_rul.exploratory_2d_cnn import (  # noqa: E402
    build_terminal_2d_windows,
    stage2_windows_to_2d,
    threshold_counts,
)
from ee541_rul.metrics import metric_bundle, metrics_by_rul_band  # noqa: E402
from ee541_rul.models import BasicWindow2DCNN, parameter_count  # noqa: E402
from ee541_rul.runtime import choose_torch_compute, execution_provenance  # noqa: E402
from ee541_rul.stage2_data import (  # noqa: E402
    build_stage2_arrays,
    eligible_cycle_statistics,
)
from ee541_rul.training import (  # noqa: E402
    fit_fixed_epochs_regressor,
    fit_regressor,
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
        default=PROJECT_ROOT / "configs" / "exploratory_2d_cnn.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "exploratory_2d_cnn",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    started = datetime.now(timezone.utc)
    stage_started = perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=False)

    train_records = load_trajectory_file(args.data_dir / "train_FD001.txt")
    test_records = load_trajectory_file(args.data_dir / "test_FD001.txt")
    terminal_rul = load_test_rul_file(args.data_dir / "RUL_FD001.txt")
    grouped = group_by_engine(train_records)
    test_grouped = group_by_engine(test_records)
    if not validate_trajectories(grouped)["passed"]:
        raise RuntimeError("Training trajectory integrity checks failed.")
    if not validate_trajectories(test_grouped)["passed"]:
        raise RuntimeError("Test trajectory integrity checks failed.")

    training_ids, validation_ids = make_engine_split(
        grouped,
        validation_fraction=float(config["validation_fraction"]),
        seed=int(config["split_seed"]),
    )
    window_length = int(config["window_length"])
    retained = retained_feature_names(train_records, training_ids)
    stats = fit_standardizer(train_records, training_ids, retained)
    cycle_mean, cycle_deviation = eligible_cycle_statistics(
        grouped, training_ids, window_length
    )
    train_arrays = build_stage2_arrays(
        grouped,
        training_ids,
        window_length,
        retained,
        stats,
        cycle_mean,
        cycle_deviation,
    )
    validation_arrays = build_stage2_arrays(
        grouped,
        validation_ids,
        window_length,
        retained,
        stats,
        cycle_mean,
        cycle_deviation,
    )
    train_inputs = stage2_windows_to_2d(train_arrays["window"])
    validation_inputs = stage2_windows_to_2d(validation_arrays["window"])

    compute = choose_torch_compute()
    if "PyTorch is not installed" in compute.reason:
        raise RuntimeError(compute.reason)
    device = torch.device(compute.device)
    print(f"Compute: {compute.reason}")
    validation_dir = args.output_dir / "validation_fit"
    set_reproducible_seed(int(config["training_seed"]))
    validation_model = BasicWindow2DCNN()
    validation_predictions, validation_trace = fit_regressor(
        validation_model,
        train_inputs,
        train_arrays["target"],
        validation_inputs,
        validation_arrays["target"],
        device,
        validation_dir,
        config,
        resume=False,
    )
    validation_metrics = {
        "overall": metric_bundle(
            validation_arrays["target"], validation_predictions
        ),
        "rul_bands": metrics_by_rul_band(
            validation_arrays["target"], validation_predictions
        ),
    }
    write_predictions(
        validation_dir / "predictions.csv",
        validation_arrays["unit_id"],
        validation_arrays["cycle"],
        validation_arrays["target"],
        validation_predictions,
    )

    all_training_ids = tuple(sorted(grouped))
    full_retained = retained_feature_names(train_records, all_training_ids)
    if full_retained != retained:
        raise RuntimeError("Full-data retained features differ from development features.")
    full_stats = fit_standardizer(train_records, all_training_ids, full_retained)
    full_cycle_mean, full_cycle_deviation = eligible_cycle_statistics(
        grouped, all_training_ids, window_length
    )
    full_train_arrays = build_stage2_arrays(
        grouped,
        all_training_ids,
        window_length,
        full_retained,
        full_stats,
        full_cycle_mean,
        full_cycle_deviation,
    )
    full_train_inputs = stage2_windows_to_2d(full_train_arrays["window"])
    test_ids = tuple(sorted(test_grouped))
    test_arrays = build_terminal_2d_windows(
        test_grouped,
        test_ids,
        terminal_rul,
        window_length,
        full_retained,
        full_stats,
    )
    final_config = {
        **config,
        "fixed_epochs": int(validation_trace["best_epoch"]),
    }
    final_dir = args.output_dir / "full_training_fit"
    set_reproducible_seed(int(config["training_seed"]))
    final_model = BasicWindow2DCNN()
    test_predictions, final_trace = fit_fixed_epochs_regressor(
        final_model,
        full_train_inputs,
        full_train_arrays["target"],
        test_arrays["window_2d"],
        device,
        final_dir,
        final_config,
    )
    test_metrics = {
        "overall": metric_bundle(test_arrays["target"], test_predictions),
        "rul_bands": metrics_by_rul_band(
            test_arrays["target"], test_predictions
        ),
    }
    write_predictions(
        final_dir / "test_predictions.csv",
        test_arrays["unit_id"],
        test_arrays["cycle"],
        test_arrays["target"],
        test_predictions,
    )
    absolute_error = np.abs(test_predictions - test_arrays["target"])
    summary: dict[str, Any] = {
        "stage": config["stage"],
        "status": "complete",
        "classification": "post_test_exploratory_not_fresh_unbiased_test",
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
        "architecture": {
            "name": "BasicWindow2DCNN",
            "input_shape_without_batch": [1, window_length, len(retained)],
            "trainable_parameter_count": parameter_count(final_model),
            "layers": [
                "Conv2d 1->16, 3x3, ReLU",
                "MaxPool2d 2x2",
                "Conv2d 16->32, 3x3, ReLU",
                "AdaptiveAvgPool2d 1x1",
                "Linear 32->1",
            ],
        },
        "data": {
            "development_training_engines": len(training_ids),
            "validation_engines": len(validation_ids),
            "development_training_windows": int(len(train_arrays["target"])),
            "validation_windows": int(len(validation_arrays["target"])),
            "full_training_engines": len(all_training_ids),
            "full_training_windows": int(len(full_train_arrays["target"])),
            "test_engines": len(test_ids),
            "retained_features": list(retained),
        },
        "validation": {
            "metrics": validation_metrics,
            "trace": validation_trace,
            "negative_prediction_count": int(
                np.sum(validation_predictions < 0.0)
            ),
        },
        "final_refit": {
            "fixed_epoch_source": "single validation fit best epoch",
            "fixed_epochs": int(validation_trace["best_epoch"]),
            "trace": final_trace,
        },
        "post_test_exploratory_evaluation": {
            "metrics": test_metrics,
            "within_absolute_error_cycles": threshold_counts(
                test_arrays["target"], test_predictions
            ),
            "absolute_error_quantiles": {
                "minimum": float(np.min(absolute_error)),
                "q25": float(np.quantile(absolute_error, 0.25)),
                "median": float(np.median(absolute_error)),
                "q75": float(np.quantile(absolute_error, 0.75)),
                "q90": float(np.quantile(absolute_error, 0.90)),
                "maximum": float(np.max(absolute_error)),
            },
            "overestimated_count": int(
                np.sum(test_predictions > test_arrays["target"])
            ),
            "underestimated_count": int(
                np.sum(test_predictions < test_arrays["target"])
            ),
            "negative_prediction_count": int(np.sum(test_predictions < 0.0)),
        },
        "interpretation_boundary": (
            "The official test labels were already observed before this hunch was "
            "requested. These results may compare behavior but cannot replace the "
            "primary model's one-time unbiased test estimate."
        ),
    }
    summary_path = args.output_dir / "exploratory_2d_cnn_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("EXPLORATORY W30 2D CNN FINISHED")
    print("Validation:")
    print(json.dumps(validation_metrics, indent=2))
    print("Post-test exploratory evaluation:")
    print(json.dumps(summary["post_test_exploratory_evaluation"], indent=2))
    print(f"Summary: {summary_path.resolve()}")
    return 0


def retained_feature_names(records: list[Any], engine_ids: tuple[int, ...]) -> tuple[str, ...]:
    constants = set(find_constant_features(records, engine_ids))
    return tuple(name for name in FEATURE_NAMES if name not in constants)


def write_predictions(
    path: Path,
    unit_ids: np.ndarray,
    cycles: np.ndarray,
    actual: np.ndarray,
    predicted: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["unit_id", "cycle", "actual_rul", "predicted_rul", "signed_error"]
        )
        writer.writerows(
            (
                int(unit_id),
                int(cycle),
                float(truth),
                float(prediction),
                float(prediction - truth),
            )
            for unit_id, cycle, truth, prediction in zip(
                unit_ids, cycles, actual, predicted
            )
        )


if __name__ == "__main__":
    raise SystemExit(main())
