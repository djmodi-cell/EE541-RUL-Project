"""Reusable PyTorch training loop with recovery and auditable traces."""

from __future__ import annotations

import csv
import random
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def set_reproducible_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch before model construction."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def fit_regressor(
    model: nn.Module,
    train_inputs: np.ndarray,
    train_targets: np.ndarray,
    validation_inputs: np.ndarray,
    validation_targets: np.ndarray,
    device: torch.device,
    run_dir: Path,
    config: dict[str, Any],
    resume: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train one model and return raw-scale validation predictions and traces."""

    run_dir.mkdir(parents=True, exist_ok=True)
    seed = int(config.get("training_seed", config["split_seed"]))
    set_reproducible_seed(seed)
    model.to(device)

    target_mean = float(np.mean(train_targets))
    target_deviation = float(np.std(train_targets))
    if target_deviation == 0.0:
        raise ValueError("Training targets have zero deviation.")
    train_scaled = ((train_targets - target_mean) / target_deviation).astype(
        np.float32
    )
    validation_scaled = (
        (validation_targets - target_mean) / target_deviation
    ).astype(np.float32)

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(train_inputs), torch.from_numpy(train_scaled)
        ),
        batch_size=int(config["batch_size"]),
        shuffle=True,
        generator=generator,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(validation_inputs),
            torch.from_numpy(validation_scaled),
        ),
        batch_size=int(config["batch_size"]),
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    loss_function = nn.MSELoss()
    use_mixed_precision = device.type == "cuda"
    scaler = _gradient_scaler(use_mixed_precision)

    best_path = run_dir / "best.pt"
    last_path = run_dir / "last.pt"
    history: list[dict[str, float | int]] = []
    start_epoch = 1
    best_validation_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    if resume and last_path.exists():
        checkpoint = _load_checkpoint(last_path, device)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_validation_loss = float(checkpoint["best_validation_loss"])
        best_epoch = int(checkpoint["best_epoch"])
        epochs_without_improvement = int(
            checkpoint["epochs_without_improvement"]
        )
        history = list(checkpoint["history"])

    maximum_epochs = int(config["maximum_epochs"])
    patience = int(config["early_stopping_patience"])
    minimum_change = float(config["minimum_validation_loss_change"])
    training_started = perf_counter()
    termination_reason = "maximum_epochs_reached"

    for epoch in range(start_epoch, maximum_epochs + 1):
        epoch_started = perf_counter()
        model.train()
        train_loss_total = 0.0
        train_count = 0
        for inputs, targets in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_mixed_precision,
            ):
                predictions = model(inputs)
                loss = loss_function(predictions, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss_total += float(loss.detach().cpu()) * len(targets)
            train_count += len(targets)

        validation_loss = _evaluate_loss(
            model,
            validation_loader,
            device,
            loss_function,
            use_mixed_precision,
        )
        train_loss = train_loss_total / train_count
        history.append(
            {
                "epoch": epoch,
                "train_mse_standardized": train_loss,
                "validation_mse_standardized": validation_loss,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "epoch_seconds": perf_counter() - epoch_started,
            }
        )

        improved = validation_loss < best_validation_loss - minimum_change
        if improved:
            best_validation_loss = validation_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "validation_loss": validation_loss,
                    "target_mean": target_mean,
                    "target_deviation": target_deviation,
                },
                best_path,
            )
        else:
            epochs_without_improvement += 1

        torch.save(
            {
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "epoch": epoch,
                "best_validation_loss": best_validation_loss,
                "best_epoch": best_epoch,
                "epochs_without_improvement": epochs_without_improvement,
                "history": history,
                "target_mean": target_mean,
                "target_deviation": target_deviation,
            },
            last_path,
        )
        _write_history(run_dir / "history.csv", history)

        print(
            f"epoch={epoch:03d} train_mse={train_loss:.6f} "
            f"validation_mse={validation_loss:.6f}"
        )
        if epochs_without_improvement >= patience:
            termination_reason = "early_stopping_patience_reached"
            break

    best_checkpoint = _load_checkpoint(best_path, device)
    model.load_state_dict(best_checkpoint["model_state"])
    predictions_scaled = _predict(
        model,
        validation_inputs,
        int(config["batch_size"]),
        device,
        use_mixed_precision,
    )
    predictions = predictions_scaled * target_deviation + target_mean
    trace = {
        "training_seed": seed,
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "best_validation_mse_standardized": best_validation_loss,
        "termination_reason": termination_reason,
        "runtime_seconds": perf_counter() - training_started,
        "target_mean": target_mean,
        "target_population_standard_deviation": target_deviation,
        "mixed_precision_enabled": use_mixed_precision,
        "history_file": "history.csv",
        "best_checkpoint": "best.pt",
        "last_checkpoint": "last.pt",
    }
    return predictions.astype(np.float64), trace


def fit_fixed_epochs_regressor(
    model: nn.Module,
    train_inputs: np.ndarray,
    train_targets: np.ndarray,
    inference_inputs: np.ndarray,
    device: torch.device,
    run_dir: Path,
    config: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Refit a frozen model for a fixed epoch count, then run inference.

    This final-fit path intentionally has no validation or early stopping.  The
    epoch count must be chosen before official test labels are evaluated.
    """

    run_dir.mkdir(parents=True, exist_ok=True)
    seed = int(config["training_seed"])
    fixed_epochs = int(config["fixed_epochs"])
    if fixed_epochs <= 0:
        raise ValueError("fixed_epochs must be positive.")

    set_reproducible_seed(seed)
    model.to(device)
    target_mean = float(np.mean(train_targets))
    target_deviation = float(np.std(train_targets))
    if target_deviation == 0.0:
        raise ValueError("Training targets have zero deviation.")
    train_scaled = ((train_targets - target_mean) / target_deviation).astype(
        np.float32
    )

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(train_inputs), torch.from_numpy(train_scaled)
        ),
        batch_size=int(config["batch_size"]),
        shuffle=True,
        generator=generator,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    loss_function = nn.MSELoss()
    use_mixed_precision = device.type == "cuda"
    scaler = _gradient_scaler(use_mixed_precision)
    history: list[dict[str, float | int]] = []
    training_started = perf_counter()

    for epoch in range(1, fixed_epochs + 1):
        epoch_started = perf_counter()
        model.train()
        train_loss_total = 0.0
        train_count = 0
        for inputs, targets in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_mixed_precision,
            ):
                predictions = model(inputs)
                loss = loss_function(predictions, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss_total += float(loss.detach().cpu()) * len(targets)
            train_count += len(targets)

        train_loss = train_loss_total / train_count
        history.append(
            {
                "epoch": epoch,
                "train_mse_standardized": train_loss,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "epoch_seconds": perf_counter() - epoch_started,
            }
        )
        _write_history(run_dir / "history.csv", history)
        print(f"epoch={epoch:03d} train_mse={train_loss:.6f}")

    checkpoint_path = run_dir / "final.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "epoch": fixed_epochs,
            "target_mean": target_mean,
            "target_deviation": target_deviation,
        },
        checkpoint_path,
    )
    predictions_scaled = _predict(
        model,
        inference_inputs,
        int(config["batch_size"]),
        device,
        use_mixed_precision,
    )
    predictions = predictions_scaled * target_deviation + target_mean
    trace = {
        "training_seed": seed,
        "fixed_epochs": fixed_epochs,
        "termination_reason": "predeclared_fixed_epoch_count_reached",
        "runtime_seconds": perf_counter() - training_started,
        "target_mean": target_mean,
        "target_population_standard_deviation": target_deviation,
        "mixed_precision_enabled": use_mixed_precision,
        "history_file": "history.csv",
        "final_checkpoint": "final.pt",
    }
    return predictions.astype(np.float64), trace


def _evaluate_loss(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_function: nn.Module,
    use_mixed_precision: bool,
) -> float:
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_mixed_precision,
            ):
                loss = loss_function(model(inputs), targets)
            total += float(loss.detach().cpu()) * len(targets)
            count += len(targets)
    return total / count


def _predict(
    model: nn.Module,
    inputs: np.ndarray,
    batch_size: int,
    device: torch.device,
    use_mixed_precision: bool,
) -> np.ndarray:
    loader = DataLoader(
        TensorDataset(torch.from_numpy(inputs)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    batches: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for (batch,) in loader:
            batch = batch.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_mixed_precision,
            ):
                prediction = model(batch)
            batches.append(prediction.float().cpu().numpy())
    return np.concatenate(batches)


def _gradient_scaler(enabled: bool) -> Any:
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def _write_history(
    path: Path, history: list[dict[str, float | int]]
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
