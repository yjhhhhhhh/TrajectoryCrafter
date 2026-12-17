from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class StationaryConfig:
    enabled: bool = False
    start_frame: int | None = None
    hold_position: bool = True
    hold_rotation: bool = False
    position_anchor_mode: str = "robust_mean"
    rotation_anchor_mode: str = "geodesic_mean"
    zero_transition_velocity: bool = True
    zero_transition_acceleration: bool = True
    robust_mad_scale: float = 3.5


@dataclass
class MotionSegmentationConfig:
    enabled: bool = False
    mode: str = "auto"

    # Translation state detection
    median_window: int = 5
    smooth_window: int = 15
    translation_enter_threshold: float = 7e-4
    translation_exit_threshold: float = 1.4e-3
    min_stationary_frames: int = 12
    min_moving_frames: int = 6

    fps: float = 30.0
    position_control_points_per_second: float = 4.0
    min_position_control_points: int = 8
    max_position_control_points: int = 24
    zero_transition_velocity: bool = True
    zero_transition_acceleration: bool = True
    position_anchor_mode: str = "robust_mean"
    robust_mad_scale: float = 3.5
    manual_stationary_intervals: list[list[int]] = field(default_factory=list)
    manual_moving_intervals: list[list[int]] = field(default_factory=list)

    # Independent rotation state detection
    rotation_enabled: bool = False
    rotation_median_window: int = 5
    rotation_smooth_window: int = 15
    rotation_enter_threshold_deg: float = 0.02
    rotation_exit_threshold_deg: float = 0.05
    rotation_min_stationary_frames: int = 12
    rotation_min_moving_frames: int = 6
    rotation_control_points_per_second: float = 4.0
    min_rotation_control_points: int = 8
    max_rotation_control_points: int = 24
    rotation_zero_transition_velocity: bool = True
    rotation_zero_transition_acceleration: bool = True
    rotation_anchor_mode: str = "geodesic_mean"
    manual_rotation_stationary_intervals: list[list[int]] = field(default_factory=list)
    manual_rotation_moving_intervals: list[list[int]] = field(default_factory=list)


@dataclass
class SplineConfig:
    degree: int = 3
    iterations: int = 1600
    learning_rate: float = 1.5e-2
    position_control_points: int = 20
    rotation_control_points: int = 20
    frames_per_position_control: float = 0.0
    frames_per_rotation_control: float = 0.0
    min_control_points: int = 8
    max_control_points: int = 64
    position_fit_weight: float = 1.0
    rotation_fit_weight: float = 1.0
    position_smooth_weight: float = 0.02
    rotation_smooth_weight: float = 0.02
    max_rotation_dev_deg: float = 0.0
    rotation_dev_penalty_weight: float = 0.0
    max_position_dev_ratio: float = 0.0
    position_dev_penalty_weight: float = 0.0
    fix_endpoints: bool = True
    endpoint_weight: float = 100.0
    separate_height: bool = False
    up_vector: list[float] | None = None
    height_control_points: int = 5
    height_smooth_weight: float = 0.0
    robust_position_delta: float = 0.0
    gradient_clip: float = 100.0
    save_every: int = 50
    seed: int = 12345
    stationary: StationaryConfig = field(default_factory=StationaryConfig)
    motion_segmentation: MotionSegmentationConfig = field(
        default_factory=MotionSegmentationConfig
    )


@dataclass
class FrameSmoothConfig:
    """Geometry-only frame-wise StabiGS trajectory optimizer (no 3DGS)."""

    iterations: int = 1000
    learning_rate: float = 1e-2
    gamma_smooth: float = 1e4
    gamma_prox: float = 0.1
    wrot: float = 10.0
    beta: float = 0.8
    anchor_endpoints: bool = True
    endpoint_weight: float = 100.0
    post_smooth_iterations: int = 10
    post_smooth_lambda_t: float = 0.15
    post_smooth_lambda_r: float = 0.10
    post_smooth_keep_endpoints: bool = True
    save_every: int = 50
    seed: int = 12345


@dataclass
class StabilizerConfig:
    method: str = "spline"  # "spline" or "frame_smooth"
    spline: SplineConfig = field(default_factory=SplineConfig)
    frame_smooth: FrameSmoothConfig = field(default_factory=FrameSmoothConfig)


def _merge_dataclass(instance: Any, updates: dict[str, Any] | None) -> Any:
    if not updates:
        return instance
    for k, v in updates.items():
        if not hasattr(instance, k):
            raise ValueError(f"Unknown config field: {k!r} on {type(instance).__name__}")
        current = getattr(instance, k)
        if hasattr(current, "__dataclass_fields__") and isinstance(v, dict):
            _merge_dataclass(current, v)
        else:
            setattr(instance, k, v)
    return instance


def load_config(path: str | Path | None) -> StabilizerConfig:
    cfg = StabilizerConfig()
    if path is None:
        return cfg
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {path}")
    # Ignore unrelated sections (like render/video) if user passes a stabigs YAML directly.
    if "method" in raw:
        cfg.method = str(raw["method"]).lower()
    if "spline" in raw:
        _merge_dataclass(cfg.spline, raw["spline"])
    if "frame_smooth" in raw:
        _merge_dataclass(cfg.frame_smooth, raw["frame_smooth"])
    elif "trajectory" in raw and "spline" not in raw:
        # Allow reusing a stabigs trajectory YAML for frame_smooth mode.
        t_raw = raw["trajectory"] or {}
        allowed = {
            k: v
            for k, v in t_raw.items()
            if hasattr(cfg.frame_smooth, k)
        }
        _merge_dataclass(cfg.frame_smooth, allowed)
    return cfg


def asdict_nested(obj: Any) -> Any:
    if hasattr(obj, "__dataclass_fields__"):
        return asdict(obj)
    return obj
