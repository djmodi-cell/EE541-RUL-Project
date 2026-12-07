"""Validation-only capped-target and grouped-feature sensitivity track."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ee541_rul.data import (  # noqa: E402
    FEATURE_NAMES, find_constant_features, fit_standardizer,
    group_by_engine, load_trajectory_file, make_engine_split,
    validate_trajectories,
)
from ee541_rul.metrics import metric_bundle, metrics_by_rul_band  # noqa: E402
from ee541_rul.stage2_data import eligible_cycle_statistics  # noqa: E402
from ee541_rul.stage3 import build_adaptive_summary_arrays  # noqa: E402


def setup(data_dir: Path):
    records = load_trajectory_file(data_dir / "train_FD001.txt")
    grouped = group_by_engine(records)
    train_ids, valid_ids = make_engine_split(grouped, 0.2, 541)
    constants = find_constant_features(records, train_ids)
    retained = tuple(name for name in FEATURE_NAMES if name not in constants)
    return records, grouped, train_ids, valid_ids, constants, retained


def audit(data_dir: Path, output_dir: Path) -> None:
    records, grouped, train_ids, valid_ids, constants, retained = setup(data_dir)
    integrity = validate_trajectories(grouped)
    assert integrity["passed"] and set(train_ids).isdisjoint(valid_ids)
    training = [r for r in records if r.unit_id in set(train_ids)]
    x = np.asarray([r.features for r in training], dtype=np.float64)
    assert np.isfinite(x).all()
    indices = [FEATURE_NAMES.index(name) for name in retained]
    correlations = np.corrcoef(x[:, indices], rowvar=False)
    pairs = sorted(
        (
            {"a": retained[i], "b": retained[j], "pearson_r": float(correlations[i, j])}
            for i in range(len(retained)) for j in range(i + 1, len(retained))
        ), key=lambda row: abs(row["pearson_r"]), reverse=True
    )
    bands = {"early_above_125": [], "middle_31_125": [], "near_0_30": []}
    for unit in train_ids:
        trajectory = grouped[unit]
        for record in trajectory:
            rul = trajectory[-1].cycle - record.cycle
            key = "early_above_125" if rul > 125 else ("near_0_30" if rul <= 30 else "middle_31_125")
            bands[key].append(record.features)
    band_arrays = {key: np.asarray(rows, dtype=np.float64) for key, rows in bands.items()}
    feature_rows = []
    for name in FEATURE_NAMES:
        i = FEATURE_NAMES.index(name)
        feature_rows.append({
            "feature": name, "unique_values": int(len(np.unique(x[:, i]))),
            "population_std": float(x[:, i].std()),
            "early_mean": float(band_arrays["early_above_125"][:, i].mean()),
            "middle_mean": float(band_arrays["middle_31_125"][:, i].mean()),
            "near_mean": float(band_arrays["near_0_30"][:, i].mean()),
        })
    output_dir.mkdir(parents=True, exist_ok=False)
    result = {
        "status": "complete", "phase": "A_training_only_audit",
        "integrity": integrity, "nonfinite_values": 0,
        "training_engines": len(train_ids), "validation_engines": len(valid_ids),
        "training_rows": len(training), "constant_features": list(constants),
        "retained_features": list(retained),
        "rul_band_row_counts": {k: len(v) for k, v in bands.items()},
        "feature_statistics": feature_rows, "correlation_pairs": pairs,
        "warning": "RUL bands and correlations use training engines only; correlated channels are not automatically excluded.",
    }
    (output_dir / "audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"integrity": integrity, "constant_features": constants,
                      "top_correlations": pairs[:8], "band_counts": result["rul_band_row_counts"]}, indent=2))


def _bundle(y, predictions):
    return {"overall": metric_bundle(y, predictions),
            "rul_bands": metrics_by_rul_band(y, predictions),
            "negative_predictions": int(np.sum(predictions < 0))}


def _save_predictions(path, arrays, predictions):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("unit_id", "cycle", "true_rul", "predicted_rul"))
        writer.writerows(zip(arrays["unit_id"], arrays["cycle"], arrays["target"], predictions))


def _reuse_baseline(baseline_dir: Path, validation, retained):
    summary = json.loads((baseline_dir / "stage3_coverage_summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "complete"
    assert summary["data"]["retained_features"] == list(retained)
    assert summary["data"]["validation_sample_count"] == len(validation["target"])
    config = summary["config"]
    for key, expected in (("split_seed", 541), ("validation_fraction", 0.2),
                          ("minimum_history", 30), ("hidden_width", 32),
                          ("learning_rate", 0.001), ("batch_size", 64),
                          ("weight_decay", 0.0), ("maximum_epochs", 60),
                          ("early_stopping_patience", 10)):
        assert config[key] == expected, (key, config[key])
    source = baseline_dir / "ADAPTIVE_W50" / "predictions.csv"
    with source.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(validation["target"])
    assert np.array_equal(np.asarray([int(row["unit_id"]) for row in rows]), validation["unit_id"])
    assert np.array_equal(np.asarray([int(row["cycle"]) for row in rows]), validation["cycle"])
    assert np.allclose(np.asarray([float(row["actual_rul"]) for row in rows]), validation["target"])
    predictions = np.asarray([float(row["predicted_rul"]) for row in rows])
    original = summary["results"]["ADAPTIVE_W50"]["validation_metrics"]["overall"]["rmse"]
    assert abs(metric_bundle(validation["target"], predictions)["rmse"] - original) < 0.01
    return _bundle(validation["target"], predictions), str(source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--phase", choices=("audit", "fit"), required=True)
    parser.add_argument("--baseline-dir", type=Path)
    args = parser.parse_args()
    if args.phase == "audit":
        audit(args.data_dir, args.output_dir)
        return
    assert args.baseline_dir and (args.output_dir / "audit.json").exists()
    import torch
    from ee541_rul.models import ShallowMLP
    from ee541_rul.runtime import choose_torch_compute, execution_provenance
    from ee541_rul.training import fit_regressor, set_reproducible_seed

    records, grouped, train_ids, valid_ids, constants, retained = setup(args.data_dir)
    audit_data = json.loads((args.output_dir / "audit.json").read_text(encoding="utf-8"))
    assert audit_data["retained_features"] == list(retained)
    cycle_mean, cycle_sd = eligible_cycle_statistics(grouped, train_ids, 30)
    device_choice = choose_torch_compute()
    device = torch.device(device_choice.device)
    config = {"split_seed": 541, "training_seed": 541, "learning_rate": 0.001,
              "batch_size": 64, "weight_decay": 0.0, "maximum_epochs": 60,
              "early_stopping_patience": 10, "minimum_validation_loss_change": 0.0001}

    def arrays(features):
        stats = fit_standardizer(records, train_ids, features)
        return tuple(build_adaptive_summary_arrays(grouped, ids, 50, 30, features,
                                                    stats, cycle_mean, cycle_sd)
                     for ids in (train_ids, valid_ids))

    train_full, valid_full = arrays(retained)
    baseline, baseline_source = _reuse_baseline(args.baseline_dir, valid_full, retained)

    def fit(name, features, target_kind):
        train, valid = arrays(features)
        training_target = np.minimum(train["target"], 125) if target_kind == "capped_125" else train["target"]
        stopping_target = np.minimum(valid["target"], 125) if target_kind == "capped_125" else valid["target"]
        set_reproducible_seed(541)
        model = ShallowMLP(train["summary"].shape[1], 32)
        predictions, trace = fit_regressor(model, train["summary"], training_target,
                                           valid["summary"], stopping_target, device,
                                           args.output_dir / name, config)
        _save_predictions(args.output_dir / name / "predictions.csv", valid, predictions)
        return {"target": target_kind, "features": list(features),
                "metrics_against_linear_truth": _bundle(valid["target"], predictions),
                "trace": trace}

    t1 = fit("T1_capped_125", retained, "capped_125")
    b = baseline["rul_bands"]
    c = t1["metrics_against_linear_truth"]["rul_bands"]
    near = "near_failure_0_30"; middle = "middle_life_31_125"
    improves = (c[near]["rmse"] <= .98*b[near]["rmse"] and c[middle]["rmse"] <= 1.01*b[middle]["rmse"]) or (c[middle]["rmse"] <= .98*b[middle]["rmse"] and c[near]["rmse"] <= 1.01*b[near]["rmse"])
    capped_selected = (improves and abs(c[near]["signed_bias"]) <= abs(b[near]["signed_bias"]) + 2
                       and t1["metrics_against_linear_truth"]["overall"]["nasa_score"] <= baseline["overall"]["nasa_score"])
    target_kind = "capped_125" if capped_selected else "linear"
    reference = t1["metrics_against_linear_truth"] if capped_selected else baseline
    sensor_group = {"sensor_2", "sensor_7", "sensor_15", "sensor_20", "sensor_21"}
    groups = {
        "F1_without_settings": tuple(n for n in retained if not n.startswith("setting_")),
        "F2_five_sensors": tuple(n for n in retained if n in sensor_group),
        "F3_without_five_sensors": tuple(n for n in retained if n not in sensor_group),
    }
    results = {}
    for name, features in groups.items():
        result = fit(name, features, target_kind)
        m = result["metrics_against_linear_truth"]
        result["practically_equivalent"] = (
            m["overall"]["rmse"] <= 1.01*reference["overall"]["rmse"] and
            m["overall"]["mae"] <= 1.01*reference["overall"]["mae"] and
            abs(m["rul_bands"][near]["signed_bias"]) <= abs(reference["rul_bands"][near]["signed_bias"]) + 2 and
            m["overall"]["nasa_score"] <= 1.05*reference["overall"]["nasa_score"] and
            all(m["rul_bands"][band]["rmse"] <= 1.05*reference["rul_bands"][band]["rmse"] for band in b)
        )
        results[name] = result
    summary = {"status": "complete", "classification": "post_test_validation_only_sensitivity",
               "provenance": execution_provenance(ROOT), "compute": device_choice.to_dict(),
               "baseline_source": baseline_source, "T0_linear": baseline,
               "T1_capped": t1, "capped_target_passed": bool(capped_selected),
               "phase_c_target": target_kind, "feature_runs": results}
    (args.output_dir / "sensitivity_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"baseline_rmse": baseline["overall"]["rmse"],
                      "capped_rmse": t1["metrics_against_linear_truth"]["overall"]["rmse"],
                      "capped_selected": capped_selected,
                      "feature_runs": {key: {"rmse": value["metrics_against_linear_truth"]["overall"]["rmse"],
                                             "equivalent": value["practically_equivalent"]}
                                       for key, value in results.items()}}, indent=2))


if __name__ == "__main__":
    main()
