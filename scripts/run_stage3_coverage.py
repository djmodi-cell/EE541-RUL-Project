"""Compare deployable adaptive 50- and 80-cycle summary models."""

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
from ee541_rul.stage3 import (  # noqa: E402
    build_adaptive_summary_arrays,
    decide_long_window_comparison,
)
from ee541_rul.training import fit_regressor, set_reproducible_seed  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=PROJECT_ROOT / "CMAPSSData"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "stage3_coverage.json",
    )
    parser.add_argument("--trigger-run-dir", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "stage3_coverage",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    trigger_path = args.trigger_run_dir / "stage3_w80_summary.json"
    trigger = json.loads(trigger_path.read_text(encoding="utf-8"))
    validate_trigger(trigger, config)
    started = datetime.now(timezone.utc)
    stage_started = perf_counter()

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
    minimum_history = int(config["minimum_history"])
    cycle_mean, cycle_deviation = eligible_cycle_statistics(
        grouped, training_ids, minimum_history
    )

    arrays: dict[int, tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = {}
    for maximum_window in (
        int(config["control_maximum_window_length"]),
        int(config["candidate_maximum_window_length"]),
    ):
        arrays[maximum_window] = (
            build_adaptive_summary_arrays(
                grouped,
                training_ids,
                maximum_window,
                minimum_history,
                retained_features,
                stats,
                cycle_mean,
                cycle_deviation,
            ),
            build_adaptive_summary_arrays(
                grouped,
                validation_ids,
                maximum_window,
                minimum_history,
                retained_features,
                stats,
                cycle_mean,
                cycle_deviation,
            ),
        )
    validate_alignment(arrays)

    compute = choose_torch_compute()
    if "PyTorch is not installed" in compute.reason:
        raise RuntimeError(compute.reason)
    device = torch.device(compute.device)
    print(f"Compute: {compute.reason}")
    args.output_dir.mkdir(parents=True, exist_ok=False)

    results: dict[str, Any] = {}
    for maximum_window in (
        int(config["control_maximum_window_length"]),
        int(config["candidate_maximum_window_length"]),
    ):
        train, validation = arrays[maximum_window]
        run_id = f"ADAPTIVE_W{maximum_window}"
        run_dir = args.output_dir / run_id
        set_reproducible_seed(int(config["split_seed"]))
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
            config,
            resume=False,
        )
        result = result_bundle(
            run_id,
            maximum_window,
            minimum_history,
            validation,
            predictions,
            model,
            trace,
            device,
        )
        save_result(run_dir, validation, predictions, result)
        results[run_id] = result

    control_key = f"ADAPTIVE_W{int(config['control_maximum_window_length'])}"
    candidate_key = f"ADAPTIVE_W{int(config['candidate_maximum_window_length'])}"
    decision = decide_long_window_comparison(
        results[control_key], results[candidate_key], config
    )
    decision["outcome"] = (
        "select_adaptive_w80_and_close_window_search"
        if decision["selected_window"] == 80
        else "select_adaptive_w50_and_close_window_search"
    )
    decision["short_history_fallback_required"] = False
    decision["coverage_rule"] = (
        f"Use the most recent min({decision['selected_window']}, observed cycles) "
        f"cycles after at least {minimum_history} observed cycles."
    )
    train_count = len(arrays[int(config["control_maximum_window_length"])][0]["target"])
    validation_count = len(
        arrays[int(config["control_maximum_window_length"])][1]["target"]
    )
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
        "trigger": {
            "source_summary": str(trigger_path),
            "source_commit": trigger["provenance"]["git"]["commit"],
            "w80_relative_rmse_improvement_percent": trigger["decision"][
                "w80_relative_rmse_improvement_percent"
            ],
        },
        "data": {
            "training_engine_count": len(training_ids),
            "validation_engine_count": len(validation_ids),
            "training_sample_count": int(train_count),
            "validation_sample_count": int(validation_count),
            "minimum_history": minimum_history,
            "retained_features": list(retained_features),
            "cycle_mean": cycle_mean,
            "cycle_population_standard_deviation": cycle_deviation,
        },
        "results": results,
        "decision": decision,
    }
    summary_path = args.output_dir / "stage3_coverage_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("STAGE 3 ADAPTIVE-HISTORY COVERAGE AUDIT FINISHED")
    for run_id, result in results.items():
        print_result(run_id, result)
    print(f"Decision: {decision['outcome']}")
    print(f"Coverage: {decision['coverage_rule']}")
    print(f"Summary: {summary_path.resolve()}")
    return 0


def validate_trigger(trigger: dict[str, Any], config: dict[str, Any]) -> None:
    if trigger["status"] != "complete":
        raise ValueError("The W80 audit is incomplete.")
    if trigger["provenance"]["git"]["dirty"]:
        raise ValueError("The W80 audit came from a dirty Git checkout.")
    if int(trigger["decision"]["selected_window"]) != int(
        config["candidate_maximum_window_length"]
    ):
        raise ValueError("The W80 audit did not select the candidate maximum window.")
    if not trigger["decision"]["short_history_fallback_required"]:
        raise ValueError("The W80 audit did not require a coverage fallback.")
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
        "minimum_w80_rmse_improvement_percent",
        "maximum_mae_deterioration_percent",
        "near_failure_absolute_bias_tolerance_cycles",
    )
    for key in exact_keys:
        if trigger["config"][key] != config[key]:
            raise ValueError(f"W80 audit mismatch for {key}.")


def validate_alignment(
    arrays: dict[int, tuple[dict[str, np.ndarray], dict[str, np.ndarray]]]
) -> None:
    windows = sorted(arrays)
    control_train, control_validation = arrays[windows[0]]
    for window in windows[1:]:
        train, validation = arrays[window]
        for split_name, left, right in (
            ("training", control_train, train),
            ("validation", control_validation, validation),
        ):
            for field in ("unit_id", "cycle", "target"):
                try:
                    np.testing.assert_allclose(left[field], right[field])
                except AssertionError as error:
                    raise ValueError(
                        f"Adaptive W50 and W80 {split_name} {field} rows differ."
                    ) from error


def result_bundle(
    run_id: str,
    maximum_window: int,
    minimum_history: int,
    validation: dict[str, np.ndarray],
    predictions: np.ndarray,
    model: torch.nn.Module,
    trace: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "model": (
            "Shallow A2 MLP with current value and adaptive-history mean and slope"
        ),
        "question": "Can one deployable adaptive history rule preserve the W80 benefit?",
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
            "maximum_summary_window_length": maximum_window,
            "minimum_history": minimum_history,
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
