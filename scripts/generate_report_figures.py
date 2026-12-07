"""Render report figures from saved experiment histories and predictions only.

No model is loaded, trained, or selected here. Comparison panels align engine/cycle
keys and use the original RUL truth; they are descriptive figures, not new tests.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


EXAMPLES = (89, 30, 96)  # Strong, median, failure cases selected in Stage 6.

# A source is (legend label, run-directory prefix, path inside that run).
GROUPS = {
    "architecture": [(name, "stage2_4ac9", f"{name}/predictions.csv") for name in ("B2_50", "A1", "A2", "A3", "A4")],
    "depth": [(name, "stage2_a2_depth", f"{name}/predictions.csv") for name in ("A2", "A2D")],
    "window_30_vs_50": [("W30", "stage3_9a147", "W30/predictions.csv"), ("W50", "stage2_4ac9", "A2/predictions.csv")],
    "window_50_vs_80_same_endpoints": [(name, "stage3_w80", f"{name}/predictions.csv") for name in ("W50_AT80", "W80_AT80")],
    "adaptive_window": [(name, "stage3_coverage", f"{name}/predictions.csv") for name in ("ADAPTIVE_W50", "ADAPTIVE_W80")],
    "learning_rate": [("0.001", "stage3_coverage", "ADAPTIVE_W50/predictions.csv"), ("0.0003", "stage4_lr", "LR_0.0003/predictions.csv"), ("0.003", "stage4_lr", "LR_0.003/predictions.csv")],
    "training_controls": [("baseline", "stage3_coverage", "ADAPTIVE_W50/predictions.csv"), ("batch 32", "stage4_controls", "BATCH_32/predictions.csv"), ("weight decay", "stage4_controls", "WEIGHT_DECAY_0.0001/predictions.csv")],
    "seed_stability": [("seed 541", "stage3_coverage", "ADAPTIVE_W50/predictions.csv"), ("seed 542", "stage5_seeds", "SEED_542/predictions.csv"), ("seed 543", "stage5_seeds", "SEED_543/predictions.csv")],
    "capped_target": [("linear", "stage3_coverage", "ADAPTIVE_W50/predictions.csv"), ("cap 125", "target_feature", "T1_capped_125/predictions.csv")],
    "feature_groups": [("all channels", "stage3_coverage", "ADAPTIVE_W50/predictions.csv"), ("no settings", "target_feature", "F1_without_settings/predictions.csv"), ("five sensors", "target_feature", "F2_five_sensors/predictions.csv"), ("without five", "target_feature", "F3_without_five_sensors/predictions.csv")],
    "cnn_validation_exploratory": [("selected MLP", "stage3_coverage", "ADAPTIVE_W50/predictions.csv"), ("2D CNN", "exploratory_2dcnn", "validation_fit/predictions.csv")],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, help="Optional local Stage 1 artifact directory")
    parser.add_argument("--models-only", action="store_true", help="Skip cross-run groups absent from this input root")
    parser.add_argument("--data-dir", type=Path, help="Optional FD001 directory for the dataset overview")
    return parser.parse_args()


def run_for_prefix(root: Path, prefix: str) -> Path:
    matches = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith(prefix))
    if len(matches) != 1:
        raise ValueError(f"Expected one run for {prefix!r}; found {[p.name for p in matches]}")
    return matches[0]


def read_predictions(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "true_rul" in frame and "actual_rul" not in frame:
        frame = frame.rename(columns={"true_rul": "actual_rul"})
    if {"unit_id", "cycle", "actual_rul", "predicted_rul"} <= set(frame):
        return frame[["unit_id", "cycle", "actual_rul", "predicted_rul"]].copy()
    if {"unit_id", "last_observed_cycle", "actual_terminal_rul", "predicted_terminal_rul"} <= set(frame):
        return frame.rename(columns={
            "last_observed_cycle": "cycle", "actual_terminal_rul": "actual_rul",
            "predicted_terminal_rul": "predicted_rul",
        })[["unit_id", "cycle", "actual_rul", "predicted_rul"]].copy()
    raise ValueError(f"Unexpected prediction columns in {path}: {list(frame)}")


def draw_model(source: Path, output: Path, title: str) -> dict:
    history_path = source / "history.csv"
    pred_path = source / "predictions.csv"
    if not pred_path.exists():
        pred_path = source / "test_predictions.csv"
    history = pd.read_csv(history_path) if history_path.exists() else None
    data = read_predictions(pred_path) if pred_path.exists() else None
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    fig.suptitle(title, fontsize=15)

    ax = axes[0, 0]
    if history is not None:
        ax.plot(history.epoch, history.train_mse_standardized, label="Training")
        if "validation_mse_standardized" in history:
            ax.plot(history.epoch, history.validation_mse_standardized, label="Validation")
        ax.set(xlabel="Epoch", ylabel="Mean squared error (standardized RUL)", title="Learning curve")
        ax.legend()
    else:
        ax.text(.5, .5, "No epoch-level training\n(closed-form baseline)", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Learning curve")

    if data is not None:
        ax = axes[0, 1]
        ax.scatter(data.actual_rul, data.predicted_rul, s=8, alpha=.25)
        extent = max(float(data.actual_rul.max()), float(data.predicted_rul.max()), 1)
        ax.plot([0, extent], [0, extent], color="black", linewidth=1, linestyle="--", label="Perfect")
        ax.set(xlabel="True remaining cycles", ylabel="Predicted remaining cycles", title="True versus predicted")
        ax.legend()

        ax = axes[0, 2]
        bands = [data.actual_rul.le(30), data.actual_rul.between(31, 125), data.actual_rul.gt(125)]
        values = [float(np.mean(np.abs(data.loc[m, "predicted_rul"] - data.loc[m, "actual_rul"]))) if m.any() else np.nan for m in bands]
        ax.bar(["0-30", "31-125", ">125"], values)
        ax.set(xlabel="True RUL band", ylabel="Mean absolute error (cycles)", title="Error by life stage")

        counts = data.groupby("unit_id").size()
        available = [uid for uid in EXAMPLES if uid in counts.index and counts[uid] > 1]
        if len(available) < 3:
            available += [int(uid) for uid in counts.index if counts[uid] > 1 and uid not in available][:3-len(available)]
        for ax, uid in zip(axes[1], available):
            row = data[data.unit_id.eq(uid)].sort_values("cycle")
            ax.plot(row.cycle, row.actual_rul, label="True", color="black", linewidth=1.7)
            ax.plot(row.cycle, row.predicted_rul, label="Predicted", linewidth=1.1)
            ax.set(xlabel="Observed cycle", ylabel="Remaining cycles", title=f"Engine {uid} trajectory")
            ax.legend()
        for ax in axes[1, len(available):]:
            ax.axis("off")
    else:
        for ax in axes.flat[1:]:
            ax.axis("off")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return {"history": str(history_path) if history is not None else None,
            "predictions": str(pred_path) if data is not None else None,
            "figure": str(output), "rows": len(data) if data is not None else 0}


def draw_comparison(root: Path, output: Path, name: str, sources: list[tuple[str, str, str]]) -> dict:
    frames = []
    for label, prefix, relative in sources:
        path = run_for_prefix(root, prefix) / relative
        data = read_predictions(path)
        if data.duplicated(["unit_id", "cycle"]).any():
            raise ValueError(f"Duplicate endpoint keys in {path}")
        frames.append((label, path, data))
    common = frames[0][2][["unit_id", "cycle", "actual_rul"]].rename(columns={"actual_rul": "true"})
    for label, _, data in frames:
        common = common.merge(data.rename(columns={"predicted_rul": label}), on=["unit_id", "cycle"], how="inner")
        if not np.allclose(common.true, common.actual_rul):
            raise ValueError(f"Truth mismatch in group {name}")
        common = common.drop(columns="actual_rul")
    if common.empty:
        raise ValueError(f"No shared endpoints in group {name}")
    common = common.sort_values(["unit_id", "cycle"])
    labels = [label for label, _, _ in frames]
    counts = common.groupby("unit_id").size()
    ids = [uid for uid in EXAMPLES if uid in counts.index and counts[uid] > 1]
    ids += [int(uid) for uid in counts.index if counts[uid] > 1 and uid not in ids][:3-len(ids)]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    fig.suptitle(f"{name.replace('_', ' ').title()} — shared validation endpoints", fontsize=15)
    for ax, uid in zip(axes.flat, ids):
        row = common[common.unit_id.eq(uid)]
        ax.plot(row.cycle, row.true, label="True RUL", color="black", linewidth=2)
        for label in labels:
            ax.plot(row.cycle, row[label], label=label, linewidth=1.1, alpha=.85)
        ax.set(xlabel="Observed cycle", ylabel="Remaining cycles", title=f"Engine {uid}")
    ax = axes.flat[3]
    metrics = [f"{label}: RMSE {np.sqrt(np.mean((common[label]-common.true)**2)):.2f}" for label in labels]
    ax.text(.05, .95, "Matched endpoint RMSE\n"+"\n".join(metrics)+f"\n\nShared rows: {len(common)}", va="top", transform=ax.transAxes)
    ax.axis("off")
    axes.flat[0].legend(loc="best", fontsize=8)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return {"figure": str(output), "rows": len(common), "engines": ids,
            "sources": {label: str(path) for label, path, _ in frames}}


def draw_test_comparison(root: Path, output: Path) -> dict:
    base = run_for_prefix(root, "stage7_test") / "test_predictions.csv"
    cnn = run_for_prefix(root, "exploratory_2dcnn") / "full_training_fit" / "test_predictions.csv"
    a = read_predictions(base).rename(columns={"predicted_rul": "Selected MLP"})
    b = read_predictions(cnn).rename(columns={"predicted_rul": "Exploratory CNN"})
    matched = a.merge(b, on="unit_id", suffixes=("_a", "_b"))
    if len(matched) != 100 or not np.allclose(matched.actual_rul_a, matched.actual_rul_b):
        raise ValueError("Expected 100 aligned official-test engines with identical truth")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for ax, column, label in zip(axes, ["Selected MLP", "Exploratory CNN"], ["Selected MLP", "Exploratory CNN"]):
        ax.scatter(matched.actual_rul_a, matched[column], alpha=.65, s=25)
        ax.plot([0, 300], [0, 300], color="black", linestyle="--", linewidth=1)
        rmse = np.sqrt(np.mean((matched[column]-matched.actual_rul_a)**2))
        ax.set(xlabel="True terminal RUL (cycles)", ylabel="Predicted terminal RUL (cycles)", title=f"{label}, RMSE {rmse:.2f}")
    fig.suptitle("Official FD001 test; CNN was explored after the selected model's test result")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return {"figure": str(output), "rows": len(matched), "sources": [str(base), str(cnn)]}


def draw_occlusion(root: Path, output: Path) -> dict:
    path = run_for_prefix(root, "stage6_analysis") / "channel_occlusion.csv"
    data = pd.read_csv(path)
    data = data[data.channel_type.eq("sensor")].sort_values("rmse_increase", ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)
    ax.barh(data.channel.iloc[::-1], data.rmse_increase.iloc[::-1])
    ax.axvline(0, color="black", linewidth=.8)
    ax.set(xlabel="Change in validation RMSE when channel summaries are zeroed (cycles)",
           title="Sensor occlusion: model dependence, not physical causality")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return {"figure": str(output), "source": str(path)}


def draw_dataset_overview(data_dir: Path, output: Path) -> dict:
    path = data_dir / "train_FD001.txt"
    data = pd.read_csv(path, sep=r"\s+", header=None)
    if data.shape[1] != 26:
        raise ValueError(f"Expected 26 FD001 columns in {path}; found {data.shape[1]}")
    life = data.groupby(0)[1].max().rename("failure_cycle")
    rul = data[0].map(life) - data[1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    axes[0].hist(life, bins=15, edgecolor="white")
    axes[0].set(xlabel="Failure cycle", ylabel="Training engines", title=f"Engine lifetimes (n={len(life)})")
    axes[1].hist(rul, bins=20, edgecolor="white")
    axes[1].set(xlabel="True remaining cycles", ylabel="Training rows", title="RUL labels across all cycles")
    fig.suptitle("FD001 training trajectories; row counts are not independent engines")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return {"figure": str(output), "source": str(path), "engines": len(life), "rows": len(data)}


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"models": {}, "comparisons": {}, "notes": [
        "Plots use saved raw predictions; no model was trained or changed.",
        "Training and validation learning curves show MSE in standardized target units, not RUL-cycle RMSE.",
        "Trajectory panels show Stage 6 selected engines 89, 30, and 96 where eligible; these are examples, not pooled metrics.",
        "Comparison curves use only shared engine/cycle endpoints. Do not compare their displayed RMSE with a run's full-population metric.",
        "The exploratory CNN test comparison was made after the selected model's official test result and did not drive model selection.",
    ]}
    roots = sorted(x for x in args.runs_root.iterdir() if x.is_dir())
    if args.baseline_dir and args.baseline_dir not in roots:
        roots.append(args.baseline_dir)
    for run in roots:
        if not any(run.rglob("*predictions.csv")) and not any(run.rglob("history.csv")):
            continue
        sources = sorted(set(p.parent for p in run.rglob("history.csv")) |
                         set(p.parent for p in run.rglob("predictions.csv")) |
                         set(p.parent for p in run.rglob("test_predictions.csv")))
        for source in sources:
            model = source.relative_to(run).as_posix() or "root"
            key = f"{run.name}/{model}"
            output = args.output_dir / run.name / model / "model_diagnostic.png"
            manifest["models"][key] = draw_model(source, output, key)
            print("MODEL", key, output)
    if not args.models_only:
        for name, sources in GROUPS.items():
            output = args.output_dir / "comparisons" / f"{name}.png"
            manifest["comparisons"][name] = draw_comparison(args.runs_root, output, name, sources)
            print("COMPARE", name, output)
        output = args.output_dir / "comparisons" / "official_test_vs_exploratory_cnn.png"
        manifest["comparisons"]["official_test_vs_exploratory_cnn"] = draw_test_comparison(args.runs_root, output)
        output = args.output_dir / "comparisons" / "sensor_occlusion.png"
        manifest["comparisons"]["sensor_occlusion"] = draw_occlusion(args.runs_root, output)
    if args.baseline_dir:
        sources = [(name, args.baseline_dir.name, f"{name}/predictions.csv") for name in ("B0", "B1", "B2")]
        output = args.output_dir / "comparisons" / "stage1_baselines.png"
        manifest["comparisons"]["stage1_baselines"] = draw_comparison(
            args.baseline_dir.parent, output, "stage1_baselines", sources
        )
    if args.data_dir:
        manifest["dataset_overview"] = draw_dataset_overview(
            args.data_dir, args.output_dir / "dataset_overview.png"
        )
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("TOTAL", len(manifest["models"]), "model panels and", len(manifest["comparisons"]), "comparison panels")


if __name__ == "__main__":
    main()
