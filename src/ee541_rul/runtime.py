"""Runtime and provenance helpers shared by local and Colab execution."""

from __future__ import annotations

import os
import platform
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ComputeSelection:
    device: str
    accelerator_available: bool
    mixed_precision_enabled: bool
    reason: str

    def to_dict(self) -> dict[str, str | bool]:
        return asdict(self)


def choose_torch_compute() -> ComputeSelection:
    """Choose the strongest available PyTorch device and report the fallback."""

    try:
        import torch
    except ImportError:
        return ComputeSelection(
            device="cpu",
            accelerator_available=False,
            mixed_precision_enabled=False,
            reason="PyTorch is not installed locally; use the Colab runtime for neural training.",
        )

    if torch.cuda.is_available():
        return ComputeSelection(
            device="cuda",
            accelerator_available=True,
            mixed_precision_enabled=True,
            reason=f"CUDA GPU selected: {torch.cuda.get_device_name(0)}.",
        )

    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return ComputeSelection(
            device="mps",
            accelerator_available=True,
            mixed_precision_enabled=False,
            reason="Apple Metal accelerator selected; CUDA mixed precision is unavailable.",
        )

    cpu_count = os.cpu_count() or 1
    torch.set_num_threads(cpu_count)
    return ComputeSelection(
        device="cpu",
        accelerator_available=False,
        mixed_precision_enabled=False,
        reason=f"No supported accelerator was available; using {cpu_count} logical CPU threads.",
    )


def classical_cpu_compute() -> dict[str, str | int | bool]:
    """Describe the appropriate compute choice for scikit-learn baselines."""

    return {
        "device": "cpu",
        "logical_cpu_count": os.cpu_count() or 1,
        "accelerator_requested": False,
        "reason": (
            "The Stage 1 models are small classical regressions. CPU execution is "
            "faster to start and does not benefit materially from a Colab GPU."
        ),
    }


def execution_provenance(project_root: str | Path) -> dict[str, object]:
    """Record Python, platform, and Git state for a run artifact."""

    root = Path(project_root)

    def git(*arguments: str) -> str:
        result = subprocess.run(
            ["git", *arguments],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()

    try:
        commit = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain"))
    except (FileNotFoundError, subprocess.CalledProcessError):
        commit = "unavailable"
        dirty = True

    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "git": {"commit": commit, "dirty": dirty},
    }
