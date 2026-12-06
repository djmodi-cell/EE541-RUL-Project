"""FD001 data loading and integrity utilities.

Phase 0 intentionally uses only the Python standard library.  The goal is to
make the target, split, normalization, and window construction easy to inspect
before a deep-learning framework is introduced.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from pathlib import Path
from random import Random
from typing import Iterable, Mapping, Sequence


SETTING_NAMES = tuple(f"setting_{index}" for index in range(1, 4))
SENSOR_NAMES = tuple(f"sensor_{index}" for index in range(1, 22))
FEATURE_NAMES = SETTING_NAMES + SENSOR_NAMES
EXPECTED_COLUMN_COUNT = 2 + len(FEATURE_NAMES)


@dataclass(frozen=True, slots=True)
class CycleRecord:
    """One engine snapshot at one operating cycle."""

    unit_id: int
    cycle: int
    features: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.features) != len(FEATURE_NAMES):
            raise ValueError(
                f"Expected {len(FEATURE_NAMES)} features, got {len(self.features)}."
            )


@dataclass(frozen=True, slots=True)
class StandardizationStats:
    """Training-only mean and population standard deviation by feature."""

    means: Mapping[str, float]
    standard_deviations: Mapping[str, float]
    fitted_unit_ids: tuple[int, ...]


def load_trajectory_file(path: str | Path) -> list[CycleRecord]:
    """Load a C-MAPSS train or test trajectory file.

    The raw files contain 26 whitespace-separated values per row:
    engine identifier, cycle, three operating settings, and 21 sensors.
    """

    source = Path(path)
    records: list[CycleRecord] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            tokens = line.split()
            if len(tokens) != EXPECTED_COLUMN_COUNT:
                raise ValueError(
                    f"{source.name} line {line_number}: expected "
                    f"{EXPECTED_COLUMN_COUNT} columns, got {len(tokens)}."
                )
            try:
                unit_id = int(float(tokens[0]))
                cycle = int(float(tokens[1]))
                features = tuple(float(value) for value in tokens[2:])
            except ValueError as exc:
                raise ValueError(
                    f"{source.name} line {line_number}: non-numeric value."
                ) from exc
            records.append(CycleRecord(unit_id, cycle, features))

    if not records:
        raise ValueError(f"{source} contains no data rows.")
    return records


def load_test_rul_file(path: str | Path) -> list[int]:
    """Load the one terminal ground-truth RUL value supplied per test engine."""

    source = Path(path)
    values: list[int] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            tokens = line.split()
            if len(tokens) != 1:
                raise ValueError(
                    f"{source.name} line {line_number}: expected one value, "
                    f"got {len(tokens)}."
                )
            values.append(int(float(tokens[0])))
    if not values:
        raise ValueError(f"{source} contains no RUL values.")
    return values


def group_by_engine(
    records: Iterable[CycleRecord],
) -> dict[int, list[CycleRecord]]:
    """Group records by engine and order each trajectory by cycle."""

    grouped: dict[int, list[CycleRecord]] = {}
    for record in records:
        grouped.setdefault(record.unit_id, []).append(record)
    for trajectory in grouped.values():
        trajectory.sort(key=lambda record: record.cycle)
    return dict(sorted(grouped.items()))


def validate_trajectories(
    grouped: Mapping[int, Sequence[CycleRecord]],
) -> dict[str, int | bool]:
    """Verify unique, contiguous cycles beginning at cycle one."""

    duplicate_rows = 0
    non_contiguous_engines = 0
    for unit_id, trajectory in grouped.items():
        cycles = [record.cycle for record in trajectory]
        duplicate_rows += len(cycles) - len(set(cycles))
        expected = list(range(1, len(cycles) + 1))
        if cycles != expected:
            non_contiguous_engines += 1
        if any(record.unit_id != unit_id for record in trajectory):
            raise ValueError(f"Engine grouping failed for unit {unit_id}.")

    return {
        "engine_count": len(grouped),
        "duplicate_engine_cycle_rows": duplicate_rows,
        "non_contiguous_engines": non_contiguous_engines,
        "passed": duplicate_rows == 0 and non_contiguous_engines == 0,
    }


def linear_rul_labels(trajectory: Sequence[CycleRecord]) -> tuple[int, ...]:
    """Return run-to-failure RUL labels: final cycle minus current cycle."""

    if not trajectory:
        raise ValueError("Cannot create RUL labels for an empty trajectory.")
    final_cycle = max(record.cycle for record in trajectory)
    return tuple(final_cycle - record.cycle for record in trajectory)


def make_engine_split(
    engine_ids: Iterable[int], validation_fraction: float, seed: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Create one deterministic engine-level train-validation split."""

    unique_ids = sorted(set(engine_ids))
    if len(unique_ids) < 2:
        raise ValueError("At least two engines are required for a split.")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one.")

    shuffled = unique_ids.copy()
    Random(seed).shuffle(shuffled)
    validation_count = max(1, round(len(shuffled) * validation_fraction))
    validation_ids = tuple(sorted(shuffled[:validation_count]))
    training_ids = tuple(sorted(shuffled[validation_count:]))
    return training_ids, validation_ids


def find_constant_features(
    records: Iterable[CycleRecord], fitted_unit_ids: Iterable[int]
) -> tuple[str, ...]:
    """Find exactly constant features using only designated training engines."""

    allowed = set(fitted_unit_ids)
    first_values: list[float | None] = [None] * len(FEATURE_NAMES)
    constant = [True] * len(FEATURE_NAMES)
    observed = 0

    for record in records:
        if record.unit_id not in allowed:
            continue
        observed += 1
        for index, value in enumerate(record.features):
            if first_values[index] is None:
                first_values[index] = value
            elif value != first_values[index]:
                constant[index] = False

    if observed == 0:
        raise ValueError("No records belong to the requested training engines.")
    return tuple(
        name for name, is_constant in zip(FEATURE_NAMES, constant) if is_constant
    )


def fit_standardizer(
    records: Iterable[CycleRecord],
    fitted_unit_ids: Iterable[int],
    retained_features: Sequence[str],
) -> StandardizationStats:
    """Fit means and population standard deviations on training engines only."""

    feature_indices = _feature_indices(retained_features)
    allowed = set(fitted_unit_ids)
    sums = [0.0] * len(feature_indices)
    squared_sums = [0.0] * len(feature_indices)
    count = 0

    for record in records:
        if record.unit_id not in allowed:
            continue
        count += 1
        for output_index, feature_index in enumerate(feature_indices):
            value = record.features[feature_index]
            sums[output_index] += value
            squared_sums[output_index] += value * value

    if count == 0:
        raise ValueError("No records were available to fit normalization.")

    means: dict[str, float] = {}
    standard_deviations: dict[str, float] = {}
    for name, total, squared_total in zip(
        retained_features, sums, squared_sums
    ):
        mean = total / count
        variance = max(0.0, squared_total / count - mean * mean)
        standard_deviation = sqrt(variance)
        if standard_deviation == 0.0:
            raise ValueError(
                f"Feature {name} is constant but was included in retained_features."
            )
        means[name] = mean
        standard_deviations[name] = standard_deviation

    return StandardizationStats(
        means=means,
        standard_deviations=standard_deviations,
        fitted_unit_ids=tuple(sorted(allowed)),
    )


def build_standardized_window(
    trajectory: Sequence[CycleRecord],
    window_length: int,
    retained_features: Sequence[str],
    stats: StandardizationStats,
    end_index: int | None = None,
) -> tuple[tuple[float, ...], ...]:
    """Build one time-by-feature window ending at ``end_index``."""

    if window_length <= 0:
        raise ValueError("window_length must be positive.")
    if not trajectory:
        raise ValueError("Cannot build a window from an empty trajectory.")

    final_index = len(trajectory) - 1 if end_index is None else end_index
    first_index = final_index - window_length + 1
    if first_index < 0 or final_index >= len(trajectory):
        raise ValueError("The requested trajectory endpoint lacks enough history.")

    feature_indices = _feature_indices(retained_features)
    window: list[tuple[float, ...]] = []
    for record in trajectory[first_index : final_index + 1]:
        standardized = tuple(
            (record.features[index] - stats.means[name])
            / stats.standard_deviations[name]
            for name, index in zip(retained_features, feature_indices)
        )
        window.append(standardized)
    return tuple(window)


def standardized_feature_vector(
    record: CycleRecord,
    retained_features: Sequence[str],
    stats: StandardizationStats,
) -> tuple[float, ...]:
    """Return the standardized retained features for one cycle record."""

    feature_indices = _feature_indices(retained_features)
    return tuple(
        (record.features[index] - stats.means[name])
        / stats.standard_deviations[name]
        for name, index in zip(retained_features, feature_indices)
    )


def eligible_window_count(
    grouped: Mapping[int, Sequence[CycleRecord]],
    engine_ids: Iterable[int],
    window_length: int,
) -> int:
    """Count sliding-window endpoints with at least ``window_length`` cycles."""

    return sum(
        max(0, len(grouped[unit_id]) - window_length + 1)
        for unit_id in engine_ids
    )


def _feature_indices(feature_names: Sequence[str]) -> tuple[int, ...]:
    unknown = sorted(set(feature_names) - set(FEATURE_NAMES))
    if unknown:
        raise ValueError(f"Unknown feature names: {unknown}")
    return tuple(FEATURE_NAMES.index(name) for name in feature_names)
