"""Train and compare the four predeclared Stage 2 FD001 architectures."""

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
from sklearn.linear_model import Ridge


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
from ee541_rul.models import DeepMLP, ShallowMLP, TemporalCNN, parameter_count  # noqa: E402
from ee541_rul.runtime import choose_torch_compute, execution_provenance  # noqa: E402
from ee541_rul.stage2_data import (  # noqa: E402
    build_stage2_arrays,
    eligible_cycle_statistics,
)
from ee541_rul.training import fit_regressor, set_reproducible_seed  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=PROJECT_ROOT / "CMAPSSData"
    )
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "stage2.json"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "stage2"
    )
    parser.add_argument(
        "--runs",
        nargs="+",
        choices=("A1", "A2", "A2D", "A3", "A4"),
        help="Optional subset. The default uses the run list declared in the config.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume each requested run from its last checkpoint when present.",
    )
    parser.add_argument(
        "--skip-completed",
        action="store_true",
        help="Reuse a requested run when its metrics and predictions already exist.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    requested_runs = tuple(args.runs or config["runs"])
    started = datetime.now(timezone.utc)
    stage_started = perf_counter()

    compute = choose_torch_compute()
    if "PyTorch is not installed" in compute.reason:
        raise RuntimeError(compute.reason)
    device = torch.device(compute.device)
    print(f"Compute: {compute.reason}")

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
    cycle_mean, cycle_deviation = eligible_cycle_statistics(
        grouped, training_ids, int(config["window_length"])
    )
    train = build_stage2_arrays(
        grouped,
        training_ids,
        int(config["window_length"]),
        retained_features,
        stats,
        cycle_mean,
        cycle_deviation,
    )
    validation = build_stage2_arrays(
        grouped,
        validation_ids,
        int(config["window_length"]),
        retained_features,
        stats,
        cycle_mean,
        cycle_deviation,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    reference = fit_b2_reference(train, validation, args.output_dir, config)
    run_results: dict[str, dict[str, Any]] = {}
    for run_id in requested_runs:
        run_dir = args.output_dir / run_id
        if args.skip_completed and completed_run_exists(run_dir):
            print(f"{run_id}: reusing completed artifacts")
            run_results[run_id] = json.loads(
                (run_dir / "metrics.json").read_text(encoding="utf-8")
            )
            continue
        run_results[run_id] = run_architecture(
            run_id,
            train,
            validation,
            retained_features,
            device,
            run_dir,
            config,
            resume=args.resume,
        )

    all_results = load_available_results(args.output_dir, run_results)
    decision = stage_decision(reference, all_results, config)
    completion_runs = (
        ("A2", "A2D")
        if config.get("comparison_mode") == "a2_depth"
        else ("A1", "A2", "A3", "A4")
    )
    summary = {
        "stage": config.get("stage", "stage2_architecture_exploration"),
        "status": "complete"
        if all(run in all_results for run in completion_runs)
        else "partial",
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
            "window_length": int(config["window_length"]),
            "constant_features": list(constant_features),
            "retained_features": list(retained_features),
            "retained_feature_count": len(retained_features),
            "cycle_mean": cycle_mean,
            "cycle_population_standard_deviation": cycle_deviation,
            "input_shapes": {
                "A1_current": list(train["current"].shape),
                "A2_summary": list(train["summary"].shape),
                "A3_A4_window": list(train["window"].shape),
            },
        },
        "B2_50_reference": reference,
        "runs": all_results,
        "decision": decision,
    }
    summary_path = args.output_dir / "stage2_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("STAGE 2 ARCHITECTURE RUN FINISHED")
    print_result("B2_50", reference)
    for run_id in ("A1", "A2", "A2D", "A3", "A4"):
        if run_id in all_results:
            print_result(run_id, all_results[run_id])
    print(f"Decision: {decision['outcome']}")
    print(f"Summary: {summary_path.resolve()}")
    return 0


def fit_b2_reference(
    train: dict[str, np.ndarray],
    validation: dict[str, np.ndarray],
    output_root: Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Refit B2 on Stage 2 endpoints so A1 has a fair comparator."""

    started = perf_counter()
    model = Ridge(alpha=float(config["ridge_alpha"]))
    model.fit(train["current"], train["target"])
    predictions = model.predict(validation["current"])
    result = result_bundle(
        "B2_50",
        "Ridge on cycle plus current features at 50-cycle-eligible endpoints",
        "Fair reference for A1 using the identical training and validation endpoints.",
        validation,
        predictions,
        runtime_seconds=perf_counter() - started,
        device="cpu",
        model_details={
            "alpha": float(config["ridge_alpha"]),
            "fitted_parameters": int(len(model.coef_) + 1),
        },
        training_trace={"optimizer": "closed-form ridge solver"},
    )
    save_result(output_root / "B2_50", validation, predictions, result)
    return result


def run_architecture(
    run_id: str,
    train: dict[str, np.ndarray],
    validation: dict[str, np.ndarray],
    retained_features: tuple[str, ...],
    device: torch.device,
    run_dir: Path,
    config: dict[str, Any],
    resume: bool,
) -> dict[str, Any]:
    specs = {
        "A1": {
            "input": "current",
            "name": "Shallow current-cycle MLP",
            "question": "Do nonlinear current sensor relationships improve over ridge regression?",
        },
        "A2": {
            "input": "summary",
            "name": "Shallow MLP with current value, 50-cycle mean, and slope",
            "question": "Does coarse recent history improve over current-cycle nonlinear features?",
        },
        "A2D": {
            "input": "summary",
            "name": "Deep MLP with current value, 50-cycle mean, and slope",
            "question": "Does added fully connected depth improve the winning A2 representation?",
        },
        "A3": {
            "input": "window",
            "name": "One-block 1D CNN with a 50-cycle window",
            "question": "Do learned ordered temporal filters improve over manual summaries?",
        },
        "A4": {
            "input": "window",
            "name": "Two-block 1D CNN with a 50-cycle window",
            "question": "Is a second convolutional block justified?",
        },
    }
    spec = specs[run_id]
    set_reproducible_seed(int(config["split_seed"]))
    if run_id in ("A1", "A2"):
        model = ShallowMLP(
            input_width=int(train[spec["input"]].shape[1]),
            hidden_width=int(config["hidden_width"]),
        )
        architecture_details = {
            "model_family": "fully_connected",
            "hidden_layer_count": 1,
            "hidden_widths": [int(config["hidden_width"])],
        }
    elif run_id == "A2D":
        deep_layer_count = int(config["deep_hidden_layer_count"])
        model = DeepMLP(
            input_width=int(train[spec["input"]].shape[1]),
            hidden_width=int(config["hidden_width"]),
            hidden_layer_count=deep_layer_count,
        )
        architecture_details = {
            "model_family": "fully_connected",
            "hidden_layer_count": deep_layer_count,
            "hidden_widths": [int(config["hidden_width"])] * deep_layer_count,
        }
    else:
        block_count = 1 if run_id == "A3" else 2
        model = TemporalCNN(
            input_channels=1 + len(retained_features),
            block_channels=config["cnn_channels"][:block_count],
            kernel_sizes=config["cnn_kernel_sizes"][:block_count],
        )
        architecture_details = {
            "model_family": "temporal_convolution",
            "convolutional_block_count": block_count,
            "block_channels": config["cnn_channels"][:block_count],
            "kernel_sizes": config["cnn_kernel_sizes"][:block_count],
        }

    predictions, training_trace = fit_regressor(
        model,
        train[spec["input"]],
        train["target"],
        validation[spec["input"]],
        validation["target"],
        device,
        run_dir,
        config,
        resume=resume,
    )
    result = result_bundle(
        run_id,
        spec["name"],
        spec["question"],
        validation,
        predictions,
        runtime_seconds=float(training_trace["runtime_seconds"]),
        device=str(device),
        model_details={
            "trainable_parameter_count": parameter_count(model),
            "input_shape_without_batch": list(train[spec["input"]].shape[1:]),
            **architecture_details,
        },
        training_trace=training_trace,
    )
    save_result(run_dir, validation, predictions, result)
    return result


def result_bundle(
    run_id: str,
    model_name: str,
    question: str,
    validation: dict[str, np.ndarray],
    predictions: np.ndarray,
    runtime_seconds: float,
    device: str,
    model_details: dict[str, Any],
    training_trace: dict[str, Any],
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "model": model_name,
        "question": question,
        "device": device,
        "runtime_seconds": runtime_seconds,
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
        "model_details": model_details,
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


def stage_decision(
    reference: dict[str, Any],
    results: dict[str, dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, Any]:
    comparisons: dict[str, Any] = {}
    if config.get("comparison_mode") == "a2_depth":
        if not all(run_id in results for run_id in ("A2", "A2D")):
            return {
                "outcome": "partial_a2_depth_run",
                "selected_architecture": None,
                "comparisons": comparisons,
            }
        comparisons["A2D"] = comparison(results["A2D"], results["A2"], config)
        deep_is_justified = comparisons["A2D"]["candidate_justified"]
        return {
            "outcome": (
                "select_deep_a2" if deep_is_justified else "retain_shallow_a2"
            ),
            "selected_architecture": "A2D" if deep_is_justified else "A2",
            "comparisons": comparisons,
        }

    chain = (("A1", reference),)
    if "A1" in results:
        chain += (("A2", results["A1"]),)
    if "A2" in results:
        chain += (("A3", results["A2"]),)
    if "A3" in results:
        chain += (("A4", results["A3"]),)
    for candidate_id, comparator in chain:
        if candidate_id in results:
            comparisons[candidate_id] = comparison(
                results[candidate_id], comparator, config
            )

    # A focused correction may intentionally request only one architecture.
    # The full chained decision is valid only when every comparator is present.
    if not all(run_id in results for run_id in ("A1", "A2", "A3", "A4")):
        return {
            "outcome": "partial_stage2_run",
            "selected_architecture": None,
            "comparisons": comparisons,
        }

    if not comparisons["A3"]["candidate_justified"]:
        outcome = "pause_before_stage3_and_interpret_temporal_model"
        selected = None
    else:
        a3_rmse = results["A3"]["validation_metrics"]["overall"]["rmse"]
        a4_rmse = results["A4"]["validation_metrics"]["overall"]["rmse"]
        a4_gain = 100.0 * (a3_rmse - a4_rmse) / a3_rmse
        if (
            a4_gain < float(config["a4_simplicity_margin_percent"])
            or not comparisons["A4"]["quality_guardrails_passed"]
        ):
            selected = "A3"
        else:
            selected = "A4"
        outcome = "proceed_to_stage3"

    return {
        "outcome": outcome,
        "selected_architecture": selected,
        "comparisons": comparisons,
    }


def comparison(
    candidate: dict[str, Any],
    comparator: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    candidate_metrics = candidate["validation_metrics"]
    comparator_metrics = comparator["validation_metrics"]
    candidate_overall = candidate_metrics["overall"]
    comparator_overall = comparator_metrics["overall"]
    rmse_improvement = 100.0 * (
        comparator_overall["rmse"] - candidate_overall["rmse"]
    ) / comparator_overall["rmse"]
    mae_change = 100.0 * (
        candidate_overall["mae"] - comparator_overall["mae"]
    ) / comparator_overall["mae"]
    candidate_near_bias = abs(
        candidate_metrics["rul_bands"]["near_failure_0_30"]["signed_bias"]
    )
    comparator_near_bias = abs(
        comparator_metrics["rul_bands"]["near_failure_0_30"]["signed_bias"]
    )
    mae_acceptable = mae_change <= float(
        config["maximum_mae_deterioration_percent"]
    )
    near_bias_acceptable = candidate_near_bias <= comparator_near_bias + float(
        config["near_failure_absolute_bias_tolerance_cycles"]
    )
    quality_guardrails = mae_acceptable and near_bias_acceptable
    return {
        "candidate": candidate["run_id"],
        "comparator": comparator["run_id"],
        "relative_rmse_improvement_percent": rmse_improvement,
        "relative_mae_change_percent": mae_change,
        "mae_guardrail_passed": mae_acceptable,
        "near_failure_bias_guardrail_passed": near_bias_acceptable,
        "quality_guardrails_passed": quality_guardrails,
        "candidate_justified": (
            rmse_improvement
            >= float(config["minimum_rmse_improvement_percent"])
            and quality_guardrails
        ),
    }


def completed_run_exists(run_dir: Path) -> bool:
    return (run_dir / "metrics.json").exists() and (
        run_dir / "predictions.csv"
    ).exists()


def load_available_results(
    output_root: Path, current: dict[str, dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    results = dict(current)
    for run_id in ("A1", "A2", "A2D", "A3", "A4"):
        metrics_path = output_root / run_id / "metrics.json"
        if run_id not in results and metrics_path.exists():
            results[run_id] = json.loads(metrics_path.read_text(encoding="utf-8"))
    return results


def print_result(run_id: str, result: dict[str, Any]) -> None:
    overall = result["validation_metrics"]["overall"]
    print(
        f"{run_id}: RMSE={overall['rmse']:.4f}, MAE={overall['mae']:.4f}, "
        f"bias={overall['signed_bias']:.4f}, NASA={overall['nasa_score']:.4f}"
    )


if __name__ == "__main__":
    raise SystemExit(main())
