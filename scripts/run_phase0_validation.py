"""Validate FD001, freeze the development split, and write a data profile."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from ee541_rul.data import (  # noqa: E402
    FEATURE_NAMES,
    build_standardized_window,
    eligible_window_count,
    find_constant_features,
    fit_standardizer,
    group_by_engine,
    linear_rul_labels,
    load_test_rul_file,
    load_trajectory_file,
    make_engine_split,
    validate_trajectories,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "CMAPSSData",
        help="Directory containing train_FD001.txt, test_FD001.txt, and RUL_FD001.txt.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "phase0.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "phase0" / "data_profile.json",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))

    train_records = load_trajectory_file(args.data_dir / "train_FD001.txt")
    test_records = load_trajectory_file(args.data_dir / "test_FD001.txt")
    test_terminal_rul = load_test_rul_file(args.data_dir / "RUL_FD001.txt")

    train_grouped = group_by_engine(train_records)
    test_grouped = group_by_engine(test_records)
    train_integrity = validate_trajectories(train_grouped)
    test_integrity = validate_trajectories(test_grouped)

    if not train_integrity["passed"] or not test_integrity["passed"]:
        raise RuntimeError("Trajectory integrity checks failed.")
    if len(test_terminal_rul) != len(test_grouped):
        raise RuntimeError("RUL_FD001 does not contain one value per test engine.")

    training_ids, validation_ids = make_engine_split(
        train_grouped,
        validation_fraction=float(config["validation_fraction"]),
        seed=int(config["split_seed"]),
    )
    if set(training_ids) & set(validation_ids):
        raise RuntimeError("An engine appears in both development partitions.")

    constant_features = find_constant_features(train_records, training_ids)
    retained_features = tuple(
        name for name in FEATURE_NAMES if name not in set(constant_features)
    )
    stats = fit_standardizer(train_records, training_ids, retained_features)
    if stats.fitted_unit_ids != training_ids:
        raise RuntimeError("Normalization was not fitted on the frozen training engines.")

    longest_training_id = max(training_ids, key=lambda unit_id: len(train_grouped[unit_id]))
    window_checks: dict[str, dict[str, int | list[int]]] = {}
    for window_length in config["window_lengths"]:
        length = int(window_length)
        window = build_standardized_window(
            train_grouped[longest_training_id],
            length,
            retained_features,
            stats,
        )
        shape = [len(window), len(window[0])]
        expected_shape = [length, len(retained_features)]
        if shape != expected_shape:
            raise RuntimeError(
                f"Window {length} produced shape {shape}, expected {expected_shape}."
            )
        window_checks[str(length)] = {
            "sample_shape_time_by_features": shape,
            "development_training_window_count": eligible_window_count(
                train_grouped, training_ids, length
            ),
            "validation_window_count": eligible_window_count(
                train_grouped, validation_ids, length
            ),
        }

    train_lifetimes = [len(trajectory) for trajectory in train_grouped.values()]
    test_observed_lengths = [len(trajectory) for trajectory in test_grouped.values()]
    maximum_training_rul = max(
        max(linear_rul_labels(trajectory)) for trajectory in train_grouped.values()
    )

    profile = {
        "phase": "0_data_and_metric_foundation",
        "status": "passed",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": {
            "python_version": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "git": git_provenance(),
        },
        "config": config,
        "test_use_boundary": (
            "Test files were read only for schema, engine-count, trajectory, and "
            "ground-truth-vector length checks. No model metric or selection decision "
            "used the official test targets."
        ),
        "raw_data": {
            "train_rows": len(train_records),
            "test_rows": len(test_records),
            "train_engines": len(train_grouped),
            "test_engines": len(test_grouped),
            "test_rul_values": len(test_terminal_rul),
            "feature_columns": len(FEATURE_NAMES),
            "total_columns": len(FEATURE_NAMES) + 2,
            "train_lifetime_cycles": {
                "minimum": min(train_lifetimes),
                "maximum": max(train_lifetimes),
            },
            "test_observed_cycles": {
                "minimum": min(test_observed_lengths),
                "maximum": max(test_observed_lengths),
            },
            "test_terminal_rul_cycles": {
                "minimum": min(test_terminal_rul),
                "maximum": max(test_terminal_rul),
            },
            "training_target_rul_cycles": {
                "minimum": 0,
                "maximum": maximum_training_rul,
            },
        },
        "integrity": {
            "train": train_integrity,
            "test": test_integrity,
        },
        "development_split": {
            "seed": config["split_seed"],
            "training_engine_count": len(training_ids),
            "validation_engine_count": len(validation_ids),
            "training_engine_ids": list(training_ids),
            "validation_engine_ids": list(validation_ids),
            "overlap_count": len(set(training_ids) & set(validation_ids)),
        },
        "features": {
            "constant_training_features": list(constant_features),
            "retained_features": list(retained_features),
            "retained_feature_count": len(retained_features),
        },
        "normalization": {
            "fitted_engine_count": len(stats.fitted_unit_ids),
            "fitted_engine_ids": list(stats.fitted_unit_ids),
            "means": dict(stats.means),
            "population_standard_deviations": dict(stats.standard_deviations),
        },
        "window_checks": window_checks,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")

    print("PHASE 0 PASSED")
    print(f"Train rows/engines: {len(train_records)}/{len(train_grouped)}")
    print(f"Test rows/engines: {len(test_records)}/{len(test_grouped)}")
    print(f"Development split: {len(training_ids)} train / {len(validation_ids)} validation engines")
    print(f"Constant features removed: {', '.join(constant_features) or 'none'}")
    print(f"Retained features: {len(retained_features)}")
    print(f"Profile: {args.output.resolve()}")
    return 0


def git_provenance() -> dict[str, str | bool]:
    """Return the current commit and whether local tracked code is modified."""

    def run_git(*arguments: str) -> str:
        result = subprocess.run(
            ["git", *arguments],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()

    try:
        commit = run_git("rev-parse", "HEAD")
        status = run_git("status", "--porcelain")
    except (FileNotFoundError, subprocess.CalledProcessError):
        return {"commit": "unavailable", "dirty": True}
    return {"commit": commit, "dirty": bool(status)}


if __name__ == "__main__":
    raise SystemExit(main())
