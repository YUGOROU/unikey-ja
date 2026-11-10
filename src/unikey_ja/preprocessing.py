from __future__ import annotations

from collections.abc import Iterable
from math import acos, sqrt
from statistics import fmean

from .models import Phase, Quaternion, SensorSample, Vector3


VECTOR_FIELDS = ("user_acceleration", "rotation_rate", "gravity")
TEMPORAL_CHANNELS = (
    "user_acceleration.x",
    "user_acceleration.y",
    "user_acceleration.z",
    "rotation_rate.x",
    "rotation_rate.y",
    "rotation_rate.z",
    "gravity.x",
    "gravity.y",
    "gravity.z",
    "attitude.w",
    "attitude.x",
    "attitude.y",
    "attitude.z",
)


def _vector_values(sample: SensorSample, field: str) -> tuple[float, float, float]:
    vector: Vector3 = getattr(sample, field)
    return vector.x, vector.y, vector.z


def _mean_vectors(samples: list[SensorSample], field: str) -> tuple[float, float, float]:
    values = [_vector_values(sample, field) for sample in samples]
    return tuple(fmean(axis) for axis in zip(*values, strict=True))


def _smooth(values: list[float]) -> list[float]:
    if len(values) < 3:
        return values
    return [
        fmean(values[max(0, i - 1) : min(len(values), i + 2)])
        for i in range(len(values))
    ]


def _downsample_indexes(length: int, count: int = 6) -> list[int]:
    if length == 1:
        return [0] * count
    return [round(i * (length - 1) / (count - 1)) for i in range(count)]


def _relative_quaternion(reference: Quaternion, current: Quaternion) -> list[float]:
    norm = sqrt(reference.w**2 + reference.x**2 + reference.y**2 + reference.z**2)
    if norm == 0:
        raise ValueError("HOME attitude quaternion must be non-zero")
    inverse = (reference.w / norm**2, -reference.x / norm**2, -reference.y / norm**2, -reference.z / norm**2)
    a, b, c, d = inverse
    e, f, g, h = current.w, current.x, current.y, current.z
    return [
        round(a * e - b * f - c * g - d * h, 5),
        round(a * f + b * e + c * h - d * g, 5),
        round(a * g - b * h + c * e + d * f, 5),
        round(a * h + b * g - c * f + d * e, 5),
    ]


def _magnitude(values: tuple[float, float, float]) -> float:
    return sqrt(sum(value * value for value in values))


def _integrated_absolute(samples: list[SensorSample], field: str) -> float:
    total = 0.0
    for previous, current in zip(samples, samples[1:], strict=False):
        dt = current.timestamp - previous.timestamp
        total += 0.5 * dt * (
            _magnitude(_vector_values(previous, field)) + _magnitude(_vector_values(current, field))
        )
    return total


def _motion_magnitudes(
    active: list[SensorSample], home_attitude: Quaternion
) -> dict[str, float]:
    acceleration = [_magnitude(_vector_values(sample, "user_acceleration")) for sample in active]
    rotation = [_magnitude(_vector_values(sample, "rotation_rate")) for sample in active]
    terminal = _relative_quaternion(home_attitude, active[-1].attitude)
    terminal_angle = 2.0 * acos(max(-1.0, min(1.0, abs(terminal[0]))))
    return {
        "peak_user_acceleration": round(max(acceleration), 5),
        "integrated_absolute_user_acceleration": round(
            _integrated_absolute(active, "user_acceleration"), 5
        ),
        "peak_rotation_rate": round(max(rotation), 5),
        "integrated_absolute_rotation_rate": round(
            _integrated_absolute(active, "rotation_rate"), 5
        ),
        "terminal_orientation_angle_radians": round(terminal_angle, 5),
    }


def _temporal_row(
    sample: SensorSample,
    home_means: dict[str, tuple[float, float, float]],
    home_attitude: Quaternion,
) -> list[float]:
    row: list[float] = []
    for field in VECTOR_FIELDS:
        row.extend(
            value - home_means[field][axis]
            for axis, value in enumerate(_vector_values(sample, field))
        )
    row.extend(_relative_quaternion(home_attitude, sample.attitude))
    return row


def _interpolate_sequence(
    timestamps: list[float], rows: list[list[float]], phases: list[int], length: int
) -> tuple[list[list[float]], list[int]]:
    if len(rows) == 1:
        return [rows[0][:] for _ in range(length)], [phases[0]] * length
    start, end = timestamps[0], timestamps[-1]
    targets = [start + (end - start) * index / (length - 1) for index in range(length)]
    output: list[list[float]] = []
    output_phases: list[int] = []
    source = 0
    for target in targets:
        while source + 1 < len(timestamps) and timestamps[source + 1] < target:
            source += 1
        right = min(source + 1, len(timestamps) - 1)
        span = timestamps[right] - timestamps[source]
        alpha = 0.0 if span <= 0 else (target - timestamps[source]) / span
        output.append(
            [left + (right_value - left) * alpha for left, right_value in zip(rows[source], rows[right], strict=True)]
        )
        output_phases.append(phases[source] if alpha < 0.5 else phases[right])
    return output, output_phases


def temporal_preprocess(samples: list[SensorSample], sequence_length: int = 128) -> dict[str, object]:
    """Build the reproducible temporal Transformer input without position reconstruction."""
    home = [sample for sample in samples if sample.phase == Phase.HOME] or samples[:5]
    active = [sample for sample in samples if sample.phase in (Phase.REACH, Phase.FLICK)]
    if not active:
        active = samples
    home_means = {field: _mean_vectors(home, field) for field in VECTOR_FIELDS}
    home_attitude = home[0].attitude
    rows = [_temporal_row(sample, home_means, home_attitude) for sample in active]
    phase_ids = [1 if sample.phase == Phase.FLICK else 0 for sample in active]
    values, resampled_phases = _interpolate_sequence(
        [sample.timestamp for sample in active], rows, phase_ids, sequence_length
    )
    return {
        "schema_version": "temporal-v1",
        "sample_rate_hz": 50,
        "sequence_length": sequence_length,
        "channels": list(TEMPORAL_CHANNELS),
        "values": [[round(value, 6) for value in row] for row in values],
        "phase_ids": resampled_phases,
        "reference_frame": "HOME-relative",
        "position_reconstruction": False,
        "source_sample_count": len(active),
        "motion_magnitudes": _motion_magnitudes(active, home_attitude),
    }


def _split_phases(samples: list[SensorSample]) -> tuple[list[SensorSample], list[SensorSample], str]:
    reach = [sample for sample in samples if sample.phase == Phase.REACH]
    flick = [sample for sample in samples if sample.phase == Phase.FLICK]
    if reach and flick:
        return reach, flick, "client_labels"
    midpoint = len(samples) // 2
    return samples[:midpoint], samples[midpoint:], "midpoint_fallback"


def _compact_phase(
    samples: list[SensorSample],
    home_means: dict[str, tuple[float, float, float]],
    home_attitude: Quaternion,
) -> list[dict[str, object]]:
    points: list[dict[str, object]] = []
    normalized: dict[str, list[list[float]]] = {}
    for field in VECTOR_FIELDS:
        channels = [[], [], []]
        for sample in samples:
            for axis, value in enumerate(_vector_values(sample, field)):
                channels[axis].append(value - home_means[field][axis])
        normalized[field] = [list(axis) for axis in zip(*[_smooth(channel) for channel in channels], strict=True)]
    for index in _downsample_indexes(len(samples)):
        points.append(
            {
                "t_ms": round((samples[index].timestamp - samples[0].timestamp) * 1_000, 2),
                **{field: [round(value, 5) for value in normalized[field][index]] for field in VECTOR_FIELDS},
                "attitude_home_relative": _relative_quaternion(home_attitude, samples[index].attitude),
            }
        )
    return points


def _stats(samples: Iterable[SensorSample], field: str) -> dict[str, list[float] | float]:
    values = [_vector_values(sample, field) for sample in samples]
    means = [fmean(axis) for axis in zip(*values, strict=True)]
    peaks = [max(abs(value) for value in axis) for axis in zip(*values, strict=True)]
    magnitudes = [sqrt(sum(component * component for component in value)) for value in values]
    return {
        "mean": [round(value, 5) for value in means],
        "peak_abs": [round(value, 5) for value in peaks],
        "peak_magnitude": round(max(magnitudes), 5),
    }


def preprocess(samples: list[SensorSample]) -> dict[str, object]:
    home = [sample for sample in samples if sample.phase == Phase.HOME][:5] or samples[:5]
    active = [sample for sample in samples if sample.phase != Phase.HOME] or samples
    reach, flick, segmentation = _split_phases(active)
    home_means = {field: _mean_vectors(home, field) for field in VECTOR_FIELDS}
    home_attitude = home[0].attitude
    return {
        "reference_frame": "HOME-relative",
        "position_reconstruction": False,
        "segmentation": segmentation,
        "duration_ms": round((samples[-1].timestamp - samples[0].timestamp) * 1_000, 2),
        "sample_count": len(samples),
        "trajectory": {
            "reach": _compact_phase(reach, home_means, home_attitude),
            "flick": _compact_phase(flick, home_means, home_attitude),
        },
        "summary": {
            phase_name: {field: _stats(phase_samples, field) for field in VECTOR_FIELDS}
            for phase_name, phase_samples in (("reach", reach), ("flick", flick))
        },
        "motion_magnitudes": _motion_magnitudes(active, home_attitude),
    }
