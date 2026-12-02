from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .config import MotionSegmentationConfig


@dataclass(frozen=True)
class MotionSegment:
    """Inclusive frame interval with a discrete motion state."""

    start: int
    end: int
    state: str

    @property
    def frame_count(self) -> int:
        return self.end - self.start + 1

    def as_dict(self) -> dict[str, int | str]:
        return {
            "start_frame": int(self.start),
            "end_frame": int(self.end),
            "frame_count": int(self.frame_count),
            "state": self.state,
        }


@dataclass(frozen=True)
class MotionSegmentationResult:
    scene_scale: float
    raw_normalized_speed: np.ndarray
    filtered_normalized_speed: np.ndarray
    stationary_mask: np.ndarray
    segments: tuple[MotionSegment, ...]
    enter_threshold: float
    exit_threshold: float

    @property
    def stationary_intervals(self) -> list[tuple[int, int]]:
        return [(s.start, s.end) for s in self.segments if s.state == "stationary"]

    @property
    def moving_intervals(self) -> list[tuple[int, int]]:
        return [(s.start, s.end) for s in self.segments if s.state == "moving"]

    def as_dict(self, include_speeds: bool = True) -> dict[str, object]:
        payload: dict[str, object] = {
            "scene_scale": float(self.scene_scale),
            "translation_enter_threshold": float(self.enter_threshold),
            "translation_exit_threshold": float(self.exit_threshold),
            "segments": [segment.as_dict() for segment in self.segments],
            "stationary_intervals": [list(x) for x in self.stationary_intervals],
            "moving_intervals": [list(x) for x in self.moving_intervals],
        }
        if include_speeds:
            payload["raw_normalized_speed"] = self.raw_normalized_speed.tolist()
            payload["filtered_normalized_speed"] = self.filtered_normalized_speed.tolist()
            payload["stationary_mask"] = self.stationary_mask.astype(np.uint8).tolist()
        return payload


@dataclass(frozen=True)
class RotationSegmentationResult:
    """Automatic orientation state segmentation in degrees per frame."""

    raw_angular_speed_deg: np.ndarray
    filtered_angular_speed_deg: np.ndarray
    stationary_mask: np.ndarray
    segments: tuple[MotionSegment, ...]
    enter_threshold_deg: float
    exit_threshold_deg: float

    @property
    def stationary_intervals(self) -> list[tuple[int, int]]:
        return [(s.start, s.end) for s in self.segments if s.state == "stationary"]

    @property
    def moving_intervals(self) -> list[tuple[int, int]]:
        return [(s.start, s.end) for s in self.segments if s.state == "moving"]

    def as_dict(self, include_speeds: bool = True) -> dict[str, object]:
        payload: dict[str, object] = {
            "rotation_enter_threshold_deg_per_frame": float(self.enter_threshold_deg),
            "rotation_exit_threshold_deg_per_frame": float(self.exit_threshold_deg),
            "segments": [segment.as_dict() for segment in self.segments],
            "stationary_intervals": [list(x) for x in self.stationary_intervals],
            "moving_intervals": [list(x) for x in self.moving_intervals],
        }
        if include_speeds:
            payload["raw_angular_speed_deg_per_frame"] = self.raw_angular_speed_deg.tolist()
            payload[
                "filtered_angular_speed_deg_per_frame"
            ] = self.filtered_angular_speed_deg.tolist()
            payload["stationary_mask"] = self.stationary_mask.astype(np.uint8).tolist()
        return payload


def _odd_window(value: int, name: str) -> int:
    value = int(value)
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    if value % 2 == 0:
        raise ValueError(f"{name} must be odd, got {value}")
    return value


def _median_filter(values: np.ndarray, window: int, *, name: str = "median_window") -> np.ndarray:
    window = _odd_window(window, name)
    if window == 1 or values.size <= 1:
        return values.astype(np.float64, copy=True)
    radius = window // 2
    padded = np.pad(values, (radius, radius), mode="edge")
    return np.asarray(
        [np.median(padded[i : i + window]) for i in range(values.size)],
        dtype=np.float64,
    )


def _moving_average(values: np.ndarray, window: int, *, name: str = "smooth_window") -> np.ndarray:
    window = _odd_window(window, name)
    if window == 1 or values.size <= 1:
        return values.astype(np.float64, copy=True)
    radius = window // 2
    padded = np.pad(values, (radius, radius), mode="edge")
    kernel = np.full(window, 1.0 / float(window), dtype=np.float64)
    return np.convolve(padded, kernel, mode="valid")


def _mask_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    if mask.ndim != 1:
        raise ValueError("mask must be one-dimensional")
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, value in enumerate(mask.tolist()):
        if value and start is None:
            start = index
        elif not value and start is not None:
            runs.append((start, index - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def _merge_intervals(
    intervals: Iterable[tuple[int, int]],
    *,
    maximum_gap: int = 0,
) -> list[tuple[int, int]]:
    sorted_intervals = sorted((int(a), int(b)) for a, b in intervals)
    if not sorted_intervals:
        return []
    merged = [sorted_intervals[0]]
    for start, end in sorted_intervals[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end + 1 + int(maximum_gap):
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _validate_interval(interval: list[int] | tuple[int, int], n: int, name: str) -> tuple[int, int]:
    if len(interval) != 2:
        raise ValueError(f"Each {name} entry must be [start_frame, end_frame].")
    start, end = int(interval[0]), int(interval[1])
    if start < 0 or end < start or end >= n:
        raise ValueError(
            f"Invalid {name} interval [{start}, {end}] for a {n}-frame trajectory."
        )
    return start, end


def _safe_scene_scale(positions: np.ndarray) -> float:
    span = float(np.linalg.norm(np.max(positions, axis=0) - np.min(positions, axis=0)))
    if span > 1e-8:
        return span
    if len(positions) > 1:
        steps = np.linalg.norm(np.diff(positions, axis=0), axis=-1)
        positive = steps[steps > 1e-8]
        if positive.size:
            return float(np.median(positive))
    return 1.0


def _frame_speed_from_edges(edge_speed: np.ndarray, n: int) -> np.ndarray:
    if n == 1:
        return np.zeros(1, dtype=np.float64)
    frame_speed = np.empty(n, dtype=np.float64)
    frame_speed[0] = edge_speed[0]
    frame_speed[-1] = edge_speed[-1]
    if n > 2:
        frame_speed[1:-1] = 0.5 * (edge_speed[:-1] + edge_speed[1:])
    return frame_speed


def _frame_speed_from_positions(positions: np.ndarray, scene_scale: float) -> np.ndarray:
    n = int(positions.shape[0])
    if n == 1:
        return np.zeros(1, dtype=np.float64)
    edge_speed = np.linalg.norm(np.diff(positions, axis=0), axis=-1) / float(scene_scale)
    return _frame_speed_from_edges(edge_speed, n)


def _frame_angular_speed_deg(rotations: np.ndarray) -> np.ndarray:
    n = int(rotations.shape[0])
    if n == 1:
        return np.zeros(1, dtype=np.float64)
    relative = np.transpose(rotations[:-1], (0, 2, 1)) @ rotations[1:]
    trace = np.trace(relative, axis1=1, axis2=2)
    cos_theta = np.clip((trace - 1.0) * 0.5, -1.0, 1.0)
    vee = np.stack(
        [
            relative[:, 2, 1] - relative[:, 1, 2],
            relative[:, 0, 2] - relative[:, 2, 0],
            relative[:, 1, 0] - relative[:, 0, 1],
        ],
        axis=-1,
    )
    sin_theta = 0.5 * np.linalg.norm(vee, axis=-1)
    edge_angle_deg = np.degrees(np.arctan2(sin_theta, cos_theta))
    return _frame_speed_from_edges(edge_angle_deg, n)


def _segments_from_mask(stationary_mask: np.ndarray) -> tuple[MotionSegment, ...]:
    segments: list[MotionSegment] = []
    if stationary_mask.size == 0:
        return tuple()
    start = 0
    state = bool(stationary_mask[0])
    for index in range(1, stationary_mask.size):
        next_state = bool(stationary_mask[index])
        if next_state != state:
            segments.append(
                MotionSegment(start, index - 1, "stationary" if state else "moving")
            )
            start = index
            state = next_state
    segments.append(
        MotionSegment(start, stationary_mask.size - 1, "stationary" if state else "moving")
    )
    return tuple(segments)


def _detect_stationary_mask(
    raw_speed: np.ndarray,
    *,
    median_window: int,
    smooth_window: int,
    enter_threshold: float,
    exit_threshold: float,
    min_stationary_frames: int,
    min_moving_frames: int,
    manual_stationary_intervals: Iterable[list[int] | tuple[int, int]],
    manual_moving_intervals: Iterable[list[int] | tuple[int, int]],
    config_prefix: str,
) -> tuple[np.ndarray, np.ndarray]:
    n = int(raw_speed.size)
    enter = float(enter_threshold)
    exit_ = float(exit_threshold)
    if enter < 0.0 or exit_ <= enter:
        raise ValueError(
            f"{config_prefix} thresholds must satisfy 0 <= enter < exit; "
            f"got enter={enter}, exit={exit_}"
        )
    min_stationary = int(min_stationary_frames)
    min_moving = int(min_moving_frames)
    if min_stationary < 1 or min_moving < 1:
        raise ValueError(
            f"{config_prefix} min_stationary_frames and min_moving_frames must be >= 1"
        )

    filtered = _median_filter(
        raw_speed,
        int(median_window),
        name=f"{config_prefix}.median_window",
    )
    filtered = _moving_average(
        filtered,
        int(smooth_window),
        name=f"{config_prefix}.smooth_window",
    )

    low_mask = filtered <= enter
    high_mask = filtered >= exit_
    seed_runs = [
        (start, end)
        for start, end in _mask_runs(low_mask)
        if end - start + 1 >= min_stationary
    ]

    expanded: list[tuple[int, int]] = []
    for start, end in seed_runs:
        while start > 0 and not bool(high_mask[start - 1]):
            start -= 1
        while end + 1 < n and not bool(high_mask[end + 1]):
            end += 1
        expanded.append((start, end))

    intervals = _merge_intervals(expanded, maximum_gap=max(0, min_moving - 1))
    intervals = [
        (start, end)
        for start, end in intervals
        if end - start + 1 >= min_stationary
    ]

    stationary_mask = np.zeros(n, dtype=bool)
    for start, end in intervals:
        stationary_mask[start : end + 1] = True

    for interval in manual_stationary_intervals:
        start, end = _validate_interval(
            interval,
            n,
            f"{config_prefix}.manual_stationary_intervals",
        )
        stationary_mask[start : end + 1] = True
    for interval in manual_moving_intervals:
        start, end = _validate_interval(
            interval,
            n,
            f"{config_prefix}.manual_moving_intervals",
        )
        stationary_mask[start : end + 1] = False
    return filtered, stationary_mask


def detect_position_motion_states(
    positions: np.ndarray,
    config: MotionSegmentationConfig,
    *,
    scene_scale: float | None = None,
) -> MotionSegmentationResult:
    """Detect translation stationary intervals with hysteresis and run filtering."""
    positions = np.asarray(positions, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"positions must have shape [N,3], got {positions.shape}")
    n = int(positions.shape[0])
    if n < 2:
        raise ValueError("Motion segmentation requires at least two frames.")
    if str(config.mode).lower() != "auto":
        raise ValueError("motion_segmentation.mode currently supports only 'auto'.")

    scale = _safe_scene_scale(positions) if scene_scale is None else float(scene_scale)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"scene_scale must be positive, got {scale}")

    raw_speed = _frame_speed_from_positions(positions, scale)
    filtered, stationary_mask = _detect_stationary_mask(
        raw_speed,
        median_window=config.median_window,
        smooth_window=config.smooth_window,
        enter_threshold=config.translation_enter_threshold,
        exit_threshold=config.translation_exit_threshold,
        min_stationary_frames=config.min_stationary_frames,
        min_moving_frames=config.min_moving_frames,
        manual_stationary_intervals=config.manual_stationary_intervals,
        manual_moving_intervals=config.manual_moving_intervals,
        config_prefix="motion_segmentation.translation",
    )

    return MotionSegmentationResult(
        scene_scale=scale,
        raw_normalized_speed=raw_speed,
        filtered_normalized_speed=filtered,
        stationary_mask=stationary_mask,
        segments=_segments_from_mask(stationary_mask),
        enter_threshold=float(config.translation_enter_threshold),
        exit_threshold=float(config.translation_exit_threshold),
    )


def detect_rotation_motion_states(
    rotations: np.ndarray,
    config: MotionSegmentationConfig,
) -> RotationSegmentationResult:
    """Detect orientation stationary intervals from SO(3) geodesic step angles.

    The angular speed is measured in degrees per frame, then processed with the
    same median filter, moving average, hysteresis, minimum-run filtering, and
    manual override logic used by translation segmentation.
    """
    rotations = np.asarray(rotations, dtype=np.float64)
    if rotations.ndim != 3 or rotations.shape[1:] != (3, 3):
        raise ValueError(f"rotations must have shape [N,3,3], got {rotations.shape}")
    n = int(rotations.shape[0])
    if n < 2:
        raise ValueError("Rotation motion segmentation requires at least two frames.")
    if str(config.mode).lower() != "auto":
        raise ValueError("motion_segmentation.mode currently supports only 'auto'.")

    raw_speed = _frame_angular_speed_deg(rotations)
    filtered, stationary_mask = _detect_stationary_mask(
        raw_speed,
        median_window=config.rotation_median_window,
        smooth_window=config.rotation_smooth_window,
        enter_threshold=config.rotation_enter_threshold_deg,
        exit_threshold=config.rotation_exit_threshold_deg,
        min_stationary_frames=config.rotation_min_stationary_frames,
        min_moving_frames=config.rotation_min_moving_frames,
        manual_stationary_intervals=config.manual_rotation_stationary_intervals,
        manual_moving_intervals=config.manual_rotation_moving_intervals,
        config_prefix="motion_segmentation.rotation",
    )

    return RotationSegmentationResult(
        raw_angular_speed_deg=raw_speed,
        filtered_angular_speed_deg=filtered,
        stationary_mask=stationary_mask,
        segments=_segments_from_mask(stationary_mask),
        enter_threshold_deg=float(config.rotation_enter_threshold_deg),
        exit_threshold_deg=float(config.rotation_exit_threshold_deg),
    )
