from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
try:
    from tqdm import tqdm
except ImportError:
    class _DummyBar:
        def __init__(self, iterable, **_kwargs):
            self._it = iterable
        def __iter__(self):
            return iter(self._it)
        def set_postfix(self, *_args, **_kwargs):
            pass
    tqdm = _DummyBar

from .config import SplineConfig
from .rot6d import matrix_to_rotation_6d, rotation_6d_to_matrix
from .se3 import pose6d_to_c2w, so3_exp as _so3_exp, so3_log as _so3_log
from .motion_segmentation import (
    MotionSegmentationResult,
    MotionSegment,
    RotationSegmentationResult,
    detect_position_motion_states,
    detect_rotation_motion_states,
)
from .frame_optimizer import TrajectoryOptimizationResult

log = logging.getLogger(__name__)


def open_uniform_bspline_knots(
    num_control_points: int,
    degree: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Return an open-uniform clamped knot vector on [0, 1]."""
    if degree < 1:
        raise ValueError(f"degree must be >= 1, got {degree}")
    if num_control_points < degree + 1:
        raise ValueError(
            "num_control_points must be at least degree + 1; "
            f"got {num_control_points} and degree={degree}"
        )

    interior_count = num_control_points - degree - 1
    start = torch.zeros(degree + 1, dtype=dtype, device=device)
    end = torch.ones(degree + 1, dtype=dtype, device=device)
    if interior_count <= 0:
        return torch.cat([start, end], dim=0)

    interior = torch.arange(
        1,
        interior_count + 1,
        dtype=dtype,
        device=device,
    ) / float(interior_count + 1)
    return torch.cat([start, interior, end], dim=0)


def bspline_basis_matrix(
    u: torch.Tensor,
    num_control_points: int,
    degree: int = 3,
) -> torch.Tensor:
    """Evaluate an open-uniform B-spline basis matrix.

    Args:
        u: Parameters in [0, 1], shape [N].
        num_control_points: Number of B-spline control points.
        degree: Spline degree. Three gives a cubic B-spline.

    Returns:
        Basis matrix [N, num_control_points]. Each row sums to one.
    """
    if u.ndim != 1:
        raise ValueError(f"u must have shape [N], got {tuple(u.shape)}")
    if torch.any(u < 0.0) or torch.any(u > 1.0):
        raise ValueError("All spline parameters must lie in [0, 1].")

    knots = open_uniform_bspline_knots(
        num_control_points,
        degree,
        dtype=u.dtype,
        device=u.device,
    )

    # Degree-zero basis functions. The right endpoint belongs to the final span.
    left = knots[:-1]
    right = knots[1:]
    basis = ((u[:, None] >= left[None, :]) & (u[:, None] < right[None, :])).to(u.dtype)
    at_end = torch.isclose(u, torch.ones((), dtype=u.dtype, device=u.device))
    if at_end.any():
        basis[at_end] = 0.0
        basis[at_end, num_control_points - 1] = 1.0

    # Cox-de Boor recursion. The working matrix shrinks by one column per degree.
    for p in range(1, degree + 1):
        next_cols = basis.shape[1] - 1
        next_basis = torch.zeros(
            (u.shape[0], next_cols),
            dtype=u.dtype,
            device=u.device,
        )
        for i in range(next_cols):
            left_denom = knots[i + p] - knots[i]
            right_denom = knots[i + p + 1] - knots[i + 1]

            if float(left_denom.abs().item()) > 0.0:
                next_basis[:, i] += (
                    (u - knots[i]) / left_denom
                ) * basis[:, i]
            if float(right_denom.abs().item()) > 0.0:
                next_basis[:, i] += (
                    (knots[i + p + 1] - u) / right_denom
                ) * basis[:, i + 1]
        basis = next_basis

    if basis.shape[1] != num_control_points:
        raise RuntimeError(
            "Internal B-spline basis shape error: "
            f"expected {num_control_points}, got {basis.shape[1]}"
        )
    return basis


def second_difference(x: torch.Tensor) -> torch.Tensor:
    """Second finite difference along the first dimension."""
    if x.shape[0] < 3:
        return x.new_zeros((0,) + x.shape[1:])
    return x[2:] - 2.0 * x[1:-1] + x[:-2]


def rotation_geodesic_angle(R_a: torch.Tensor, R_b: torch.Tensor) -> torch.Tensor:
    """Numerically stable SO(3) geodesic angle in radians.

    atan2 avoids the infinite derivative of acos at identical rotations, which
    is important because exact endpoint anchors intentionally have zero error.
    """
    relative = R_a.transpose(-1, -2) @ R_b
    trace = relative[..., 0, 0] + relative[..., 1, 1] + relative[..., 2, 2]
    cos_theta = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0)
    vee = torch.stack(
        [
            relative[..., 2, 1] - relative[..., 1, 2],
            relative[..., 0, 2] - relative[..., 2, 0],
            relative[..., 1, 0] - relative[..., 0, 1],
        ],
        dim=-1,
    )
    sin_theta = 0.5 * torch.linalg.vector_norm(vee, dim=-1)
    return torch.atan2(sin_theta, cos_theta)


def _safe_scene_scale(t: torch.Tensor) -> torch.Tensor:
    span = torch.linalg.norm(t.amax(dim=0) - t.amin(dim=0))
    if float(span.detach().cpu()) > 1e-8:
        return span
    if t.shape[0] > 1:
        step = torch.linalg.norm(t[1:] - t[:-1], dim=-1).median()
        if float(step.detach().cpu()) > 1e-8:
            return step
    return t.new_tensor(1.0)


def _fit_initial_controls(
    basis: torch.Tensor,
    samples: torch.Tensor,
    ridge: float = 1e-6,
) -> torch.Tensor:
    """Regularized least-squares initialization for spline control values."""
    bt = basis.transpose(0, 1)
    eye = torch.eye(
        basis.shape[1],
        dtype=basis.dtype,
        device=basis.device,
    )
    lhs = bt @ basis + float(ridge) * eye
    rhs = bt @ samples
    return torch.linalg.solve(lhs, rhs)


def _set_exact_endpoint_controls(
    controls: torch.Tensor,
    samples: torch.Tensor,
    fix_endpoints: bool,
) -> torch.Tensor:
    if not fix_endpoints:
        return controls
    controls = controls.clone()
    controls[0] = samples[0]
    controls[-1] = samples[-1]
    return controls


def _fit_initial_controls_with_fixed_boundaries(
    basis: torch.Tensor,
    samples: torch.Tensor,
    *,
    fixed_start: torch.Tensor | None = None,
    fixed_start_count: int = 0,
    fixed_end: torch.Tensor | None = None,
    fixed_end_count: int = 0,
    ridge: float = 1e-6,
) -> torch.Tensor:
    """Least-squares initialization with exact fixed boundary controls.

    ``fixed_end_count`` repeated copies of ``fixed_end`` are placed at the end.
    For a clamped cubic spline, two equal final controls give zero endpoint
    velocity and three equal final controls give zero endpoint acceleration.
    """
    m = int(basis.shape[1])
    controls = samples.new_zeros((m,) + samples.shape[1:])
    fixed = torch.zeros(m, dtype=torch.bool, device=basis.device)

    if fixed_start is not None:
        start_count = int(fixed_start_count) if int(fixed_start_count) > 0 else 1
        if start_count < 1 or start_count > m:
            raise ValueError(f"fixed_start_count must lie in [1,{m}], got {start_count}")
        controls[:start_count] = fixed_start
        fixed[:start_count] = True

    if fixed_end is not None:
        count = int(fixed_end_count)
        if count < 1 or count > m:
            raise ValueError(f"fixed_end_count must lie in [1,{m}], got {count}")
        controls[-count:] = fixed_end
        fixed[-count:] = True

    free = torch.nonzero(~fixed, as_tuple=False).squeeze(-1)
    fixed_idx = torch.nonzero(fixed, as_tuple=False).squeeze(-1)
    residual = samples
    if fixed_idx.numel() > 0:
        residual = residual - basis[:, fixed_idx] @ controls[fixed_idx]

    if free.numel() > 0:
        free_basis = basis[:, free]
        bt = free_basis.transpose(0, 1)
        eye = torch.eye(
            free_basis.shape[1], dtype=basis.dtype, device=basis.device
        )
        lhs = bt @ free_basis + float(ridge) * eye
        rhs = bt @ residual
        controls[free] = torch.linalg.solve(lhs, rhs)
    return controls


def _transition_control_count(
    zero_velocity: bool,
    zero_acceleration: bool,
    *,
    config_prefix: str,
) -> int:
    if bool(zero_acceleration):
        if not bool(zero_velocity):
            raise ValueError(
                f"{config_prefix}.zero_transition_acceleration=true requires "
                f"{config_prefix}.zero_transition_velocity=true"
            )
        return 3
    if bool(zero_velocity):
        return 2
    return 1


def _stationary_end_control_count(config: SplineConfig) -> int:
    stationary = config.stationary
    return _transition_control_count(
        stationary.zero_transition_velocity,
        stationary.zero_transition_acceleration,
        config_prefix="stationary",
    )


def _robust_position_anchor(samples: torch.Tensor, mode: str, mad_scale: float) -> torch.Tensor:
    if samples.ndim != 2 or samples.shape[-1] != 3 or samples.shape[0] < 1:
        raise ValueError("Stationary position samples must have shape [K,3].")
    mode = str(mode).lower()
    if mode == "first":
        return samples[0]
    if mode == "last":
        return samples[-1]
    if mode == "mean":
        return samples.mean(dim=0)
    median = samples.median(dim=0).values
    if mode == "median":
        return median
    if mode != "robust_mean":
        raise ValueError(
            f"Unknown stationary.position_anchor_mode={mode!r}; use "
            "robust_mean, mean, median, first, or last."
        )

    distance = torch.linalg.norm(samples - median, dim=-1)
    center = distance.median()
    mad = (distance - center).abs().median()
    sigma = 1.4826 * mad
    threshold = center + float(mad_scale) * sigma
    if float(sigma.detach().cpu()) < 1e-8:
        threshold = center + samples.new_tensor(1e-6)
    keep = distance <= threshold
    if not bool(keep.any()):
        return median
    return samples[keep].mean(dim=0)


def _chordal_rotation_mean(rotations: torch.Tensor) -> torch.Tensor:
    mean_matrix = rotations.mean(dim=0)
    U, _, Vh = torch.linalg.svd(mean_matrix)
    correction = torch.eye(3, dtype=rotations.dtype, device=rotations.device)
    if bool((torch.linalg.det(U @ Vh) < 0.0).item()):
        correction[-1, -1] = -1.0
    return U @ correction @ Vh


def _geodesic_rotation_mean(
    rotations: torch.Tensor,
    *,
    max_iterations: int = 64,
    tolerance: float = 1e-7,
) -> torch.Tensor:
    """Karcher/Frechet mean on SO(3).

    Starting from the stable chordal mean, repeatedly average tangent vectors
    log(R_mean^T R_i) and retract them with the exponential map.  This makes a
    held-orientation anchor minimize the same squared geodesic error used by the
    rotation fitting objective, rather than averaging matrix entries in R^9.
    """
    if rotations.shape[0] == 1:
        return rotations[0]
    mean = _chordal_rotation_mean(rotations)
    for _ in range(max(1, int(max_iterations))):
        tangent = _so3_log(mean.transpose(-1, -2) @ rotations).mean(dim=0)
        if float(torch.linalg.norm(tangent).detach().cpu()) <= float(tolerance):
            break
        mean = mean @ _so3_exp(tangent)
    return mean


def _rotation_medoid(rotations: torch.Tensor, chunk_size: int = 256) -> torch.Tensor:
    """Return the observed rotation with minimum total squared SO(3) error."""
    count = int(rotations.shape[0])
    if count == 1:
        return rotations[0]
    scores: list[torch.Tensor] = []
    for start in range(0, count, max(1, int(chunk_size))):
        candidates = rotations[start : start + max(1, int(chunk_size))]
        relative = candidates[:, None].transpose(-1, -2) @ rotations[None, :]
        trace = relative[..., 0, 0] + relative[..., 1, 1] + relative[..., 2, 2]
        cos_theta = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0)
        vee = torch.stack(
            [
                relative[..., 2, 1] - relative[..., 1, 2],
                relative[..., 0, 2] - relative[..., 2, 0],
                relative[..., 1, 0] - relative[..., 0, 1],
            ],
            dim=-1,
        )
        sin_theta = 0.5 * torch.linalg.vector_norm(vee, dim=-1)
        angles = torch.atan2(sin_theta, cos_theta)
        scores.append(angles.square().sum(dim=1))
    score = torch.cat(scores, dim=0)
    return rotations[int(torch.argmin(score).item())]


def _rotation_anchor(rotations: torch.Tensor, mode: str) -> torch.Tensor:
    if rotations.ndim != 3 or rotations.shape[-2:] != (3, 3) or rotations.shape[0] < 1:
        raise ValueError("Stationary rotations must have shape [K,3,3].")
    mode = str(mode).lower()
    if mode == "first":
        return rotations[0]
    if mode == "last":
        return rotations[-1]
    if mode == "middle":
        return rotations[(rotations.shape[0] - 1) // 2]
    if mode == "medoid":
        return _rotation_medoid(rotations)
    if mode == "chordal_mean":
        return _chordal_rotation_mean(rotations)
    if mode == "geodesic_mean":
        return _geodesic_rotation_mean(rotations)
    raise ValueError(
        f"Unknown stationary.rotation_anchor_mode={mode!r}; use "
        "geodesic_mean, chordal_mean, medoid, middle, first, or last."
    )


def _orthonormal_horizontal_basis(up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    up = up / torch.linalg.norm(up).clamp_min(1e-8)
    axes = torch.eye(3, dtype=up.dtype, device=up.device)
    dots = torch.abs(axes @ up)
    seed = axes[torch.argmin(dots)]
    e1 = torch.linalg.cross(up, seed)
    e1 = e1 / torch.linalg.norm(e1).clamp_min(1e-8)
    e2 = torch.linalg.cross(up, e1)
    e2 = e2 / torch.linalg.norm(e2).clamp_min(1e-8)
    return e1, e2


class _ControlParameter(nn.Module):
    """Control values with exact fixed prefix/suffix constraints."""

    def __init__(
        self,
        initial: torch.Tensor,
        *,
        fix_start: bool = False,
        fixed_start_count: int = 0,
        fixed_end_count: int = 0,
    ) -> None:
        super().__init__()
        if initial.ndim < 2:
            raise ValueError("Control values must have shape [M,D...].")
        self.fixed_start_count = max(int(fixed_start_count), 1 if bool(fix_start) else 0)
        self.fixed_end_count = int(fixed_end_count)
        if self.fixed_start_count < 0 or self.fixed_start_count > initial.shape[0]:
            raise ValueError("fixed_start_count is outside the control range.")
        if self.fixed_end_count < 0 or self.fixed_end_count > initial.shape[0]:
            raise ValueError("fixed_end_count is outside the control range.")

        begin = self.fixed_start_count
        end = initial.shape[0] - self.fixed_end_count
        if begin > end:
            raise ValueError("Fixed start and end controls overlap.")

        if self.fixed_start_count > 0:
            self.register_buffer(
                "start", initial[: self.fixed_start_count].detach().clone()
            )
        if self.fixed_end_count > 0:
            self.register_buffer("end", initial[end:].detach().clone())

        middle = initial[begin:end].detach().clone()
        if middle.numel() > 0:
            self.middle = nn.Parameter(middle)
        else:
            self.register_buffer("empty_middle", middle)

    def forward(self) -> torch.Tensor:
        pieces: list[torch.Tensor] = []
        if self.fixed_start_count > 0:
            pieces.append(self.start)
        if hasattr(self, "middle"):
            pieces.append(self.middle)
        else:
            pieces.append(self.empty_middle)
        if self.fixed_end_count > 0:
            pieces.append(self.end)
        return torch.cat(pieces, dim=0)


@dataclass(frozen=True)
class _PiecewiseMovingSpec:
    segment: MotionSegment
    basis: torch.Tensor
    take_start: int
    take_end: int
    frame_weight: float


class _PiecewisePositionSpline(nn.Module):
    """Translation-only state-aware piecewise P-spline.

    Stationary intervals are emitted as exact constant anchors. Each moving
    interval is evaluated with a uniform local parameter. If it touches a
    stationary interval, the moving spline includes the adjacent held boundary
    frame and repeats the corresponding endpoint controls to impose exact zero
    transition derivatives.
    """

    def __init__(
        self,
        positions: torch.Tensor,
        segmentation: MotionSegmentationResult,
        config: SplineConfig,
    ) -> None:
        super().__init__()
        if positions.ndim != 2 or positions.shape[-1] != 3:
            raise ValueError("positions must have shape [N,3]")
        self.total_frames = int(positions.shape[0])
        self.degree = int(config.degree)
        auto = config.motion_segmentation
        self.register_buffer(
            "stationary_mask",
            torch.as_tensor(
                segmentation.stationary_mask,
                dtype=torch.bool,
                device=positions.device,
            ),
        )
        self.controls = nn.ModuleList()
        self.control_counts: list[int] = []
        self._moving_specs: list[_PiecewiseMovingSpec] = []
        self._pieces: list[tuple[str, int, int, int | None]] = []
        self._stationary_anchors: list[torch.Tensor] = []

        transition_count = _transition_control_count(
            auto.zero_transition_velocity,
            auto.zero_transition_acceleration,
            config_prefix="motion_segmentation",
        )
        fps = float(auto.fps)
        controls_per_second = float(auto.position_control_points_per_second)
        if fps <= 0.0 or controls_per_second <= 0.0:
            raise ValueError(
                "motion_segmentation.fps and position_control_points_per_second "
                "must be positive"
            )

        segments = list(segmentation.segments)
        anchors: dict[int, torch.Tensor] = {}
        anchor_buffer_indices: dict[int, int] = {}
        for index, segment in enumerate(segments):
            if segment.state != "stationary":
                continue
            anchor = _robust_position_anchor(
                positions[segment.start : segment.end + 1],
                auto.position_anchor_mode,
                auto.robust_mad_scale,
            ).detach()
            anchors[index] = anchor
            anchor_index = len(self._stationary_anchors)
            anchor_buffer_indices[index] = anchor_index
            self.register_buffer(f"stationary_anchor_{anchor_index}", anchor)
            self._stationary_anchors.append(anchor)

        moving_index = 0
        total_moving_frames = max(
            1,
            sum(segment.frame_count for segment in segments if segment.state == "moving"),
        )
        for segment_index, segment in enumerate(segments):
            if segment.state == "stationary":
                anchor_index = anchor_buffer_indices[segment_index]
                self._pieces.append(
                    ("stationary", segment.start, segment.end, anchor_index)
                )
                continue

            has_left_hold = segment_index > 0 and segments[segment_index - 1].state == "stationary"
            has_right_hold = (
                segment_index + 1 < len(segments)
                and segments[segment_index + 1].state == "stationary"
            )
            eval_start = segment.start - 1 if has_left_hold else segment.start
            eval_end = segment.end + 1 if has_right_hold else segment.end
            sample_count = eval_end - eval_start + 1
            if sample_count < self.degree + 1:
                raise ValueError(
                    "A detected moving interval is too short for the configured "
                    f"degree: frames {segment.start}..{segment.end}. Increase "
                    "min_moving_frames or reduce spline degree."
                )

            duration_seconds = max(1, sample_count - 1) / fps
            control_count = int(math.ceil(duration_seconds * controls_per_second)) + 1
            control_count = max(
                int(auto.min_position_control_points),
                self.degree + 1,
                control_count,
            )
            control_count = min(
                int(auto.max_position_control_points),
                sample_count,
                control_count,
            )

            fixed_start_count = 0
            fixed_end_count = 0
            fixed_start: torch.Tensor | None = None
            fixed_end: torch.Tensor | None = None
            if has_left_hold:
                fixed_start = anchors[segment_index - 1]
                fixed_start_count = transition_count
            elif segment.start == 0 and bool(config.fix_endpoints):
                fixed_start = positions[0]
                fixed_start_count = 1
            if has_right_hold:
                fixed_end = anchors[segment_index + 1]
                fixed_end_count = transition_count
            elif segment.end == self.total_frames - 1 and bool(config.fix_endpoints):
                fixed_end = positions[-1]
                fixed_end_count = 1

            required_controls = fixed_start_count + fixed_end_count
            if required_controls > control_count:
                control_count = required_controls
            if control_count > sample_count:
                raise ValueError(
                    "Moving interval does not contain enough frames for its exact "
                    f"boundary constraints: frames {segment.start}..{segment.end}, "
                    f"need {control_count} controls but have {sample_count} samples."
                )

            u = torch.linspace(0.0, 1.0, sample_count, device=positions.device)
            basis = bspline_basis_matrix(u, control_count, self.degree)
            samples = positions[eval_start : eval_end + 1].clone()
            if fixed_start is not None:
                samples[0] = fixed_start
            if fixed_end is not None:
                samples[-1] = fixed_end
            initial = _fit_initial_controls_with_fixed_boundaries(
                basis,
                samples,
                fixed_start=fixed_start,
                fixed_start_count=fixed_start_count,
                fixed_end=fixed_end,
                fixed_end_count=fixed_end_count,
            )
            control_module = _ControlParameter(
                initial,
                fixed_start_count=fixed_start_count,
                fixed_end_count=fixed_end_count,
            ).to(positions.device)
            self.controls.append(control_module)
            self.control_counts.append(control_count)

            take_start = 1 if has_left_hold else 0
            take_end = sample_count - 1 if has_right_hold else sample_count
            self._moving_specs.append(
                _PiecewiseMovingSpec(
                    segment=segment,
                    basis=basis,
                    take_start=take_start,
                    take_end=take_end,
                    frame_weight=float(segment.frame_count) / float(total_moving_frames),
                )
            )
            self._pieces.append(("moving", segment.start, segment.end, moving_index))
            moving_index += 1

    def forward(self) -> tuple[torch.Tensor, torch.Tensor]:
        outputs: list[torch.Tensor] = []
        smooth = None
        for state, start, end, item_index in self._pieces:
            if state == "stationary":
                assert item_index is not None
                anchor = getattr(self, f"stationary_anchor_{item_index}")
                outputs.append(anchor.expand(end - start + 1, 3))
                continue

            assert item_index is not None
            spec = self._moving_specs[item_index]
            controls = self.controls[item_index]()
            evaluated = spec.basis @ controls
            outputs.append(evaluated[spec.take_start : spec.take_end])
            d2 = second_difference(controls)
            segment_smooth = (
                d2.square().sum(dim=-1).mean()
                if d2.numel() > 0
                else controls.new_zeros(())
            )
            weighted = float(spec.frame_weight) * segment_smooth
            smooth = weighted if smooth is None else smooth + weighted

        if not outputs:
            raise RuntimeError("Motion segmentation produced no trajectory pieces.")
        trajectory = torch.cat(outputs, dim=0)
        if trajectory.shape[0] != self.total_frames:
            raise RuntimeError(
                "Piecewise trajectory assembly produced the wrong frame count: "
                f"expected {self.total_frames}, got {trajectory.shape[0]}"
            )
        if smooth is None:
            smooth = trajectory.new_zeros(())
        return trajectory, smooth


class _PiecewiseRotationSpline(nn.Module):
    """State-aware piecewise orientation P-spline on a 6D SO(3) embedding.

    Orientation-stationary intervals are emitted as exact constant rotation
    anchors. Every rotating interval uses a local uniform parameter. Repeating
    endpoint controls in the 6D representation imposes zero first/second
    derivative before the continuous Gram-Schmidt projection back to SO(3).
    """

    def __init__(
        self,
        rotations: torch.Tensor,
        segmentation: RotationSegmentationResult,
        config: SplineConfig,
    ) -> None:
        super().__init__()
        if rotations.ndim != 3 or rotations.shape[-2:] != (3, 3):
            raise ValueError("rotations must have shape [N,3,3]")
        self.total_frames = int(rotations.shape[0])
        self.degree = int(config.degree)
        auto = config.motion_segmentation
        self.register_buffer(
            "stationary_mask",
            torch.as_tensor(
                segmentation.stationary_mask,
                dtype=torch.bool,
                device=rotations.device,
            ),
        )
        self.controls = nn.ModuleList()
        self.control_counts: list[int] = []
        self._moving_specs: list[_PiecewiseMovingSpec] = []
        self._pieces: list[tuple[str, int, int, int | None]] = []
        self._stationary_anchors: list[torch.Tensor] = []
        self.stationary_anchor_records: list[dict[str, object]] = []

        transition_count = _transition_control_count(
            auto.rotation_zero_transition_velocity,
            auto.rotation_zero_transition_acceleration,
            config_prefix="motion_segmentation.rotation",
        )
        fps = float(auto.fps)
        controls_per_second = float(auto.rotation_control_points_per_second)
        if fps <= 0.0 or controls_per_second <= 0.0:
            raise ValueError(
                "motion_segmentation.fps and rotation_control_points_per_second "
                "must be positive"
            )

        rotation_samples_6d = matrix_to_rotation_6d(rotations)
        segments = list(segmentation.segments)
        anchors: dict[int, torch.Tensor] = {}
        anchor_6d: dict[int, torch.Tensor] = {}
        anchor_buffer_indices: dict[int, int] = {}
        for index, segment in enumerate(segments):
            if segment.state != "stationary":
                continue
            anchor = _rotation_anchor(
                rotations[segment.start : segment.end + 1],
                auto.rotation_anchor_mode,
            ).detach()
            anchors[index] = anchor
            anchor_6d[index] = matrix_to_rotation_6d(anchor).detach()
            anchor_index = len(self._stationary_anchors)
            anchor_buffer_indices[index] = anchor_index
            self.register_buffer(f"stationary_rotation_anchor_{anchor_index}", anchor)
            self._stationary_anchors.append(anchor)
            self.stationary_anchor_records.append(
                {
                    "start_frame": int(segment.start),
                    "end_frame": int(segment.end),
                    "mode": str(auto.rotation_anchor_mode).lower(),
                    "rotation_matrix": anchor.cpu().tolist(),
                }
            )

        moving_index = 0
        total_moving_frames = max(
            1,
            sum(segment.frame_count for segment in segments if segment.state == "moving"),
        )
        for segment_index, segment in enumerate(segments):
            if segment.state == "stationary":
                anchor_index = anchor_buffer_indices[segment_index]
                self._pieces.append(
                    ("stationary", segment.start, segment.end, anchor_index)
                )
                continue

            has_left_hold = (
                segment_index > 0
                and segments[segment_index - 1].state == "stationary"
            )
            has_right_hold = (
                segment_index + 1 < len(segments)
                and segments[segment_index + 1].state == "stationary"
            )
            eval_start = segment.start - 1 if has_left_hold else segment.start
            eval_end = segment.end + 1 if has_right_hold else segment.end
            sample_count = eval_end - eval_start + 1
            if sample_count < self.degree + 1:
                raise ValueError(
                    "A detected rotating interval is too short for the configured "
                    f"degree: frames {segment.start}..{segment.end}. Increase "
                    "rotation_min_moving_frames or reduce spline degree."
                )

            duration_seconds = max(1, sample_count - 1) / fps
            control_count = int(math.ceil(duration_seconds * controls_per_second)) + 1
            control_count = max(
                int(auto.min_rotation_control_points),
                self.degree + 1,
                control_count,
            )
            control_count = min(
                int(auto.max_rotation_control_points),
                sample_count,
                control_count,
            )

            fixed_start_count = 0
            fixed_end_count = 0
            fixed_start: torch.Tensor | None = None
            fixed_end: torch.Tensor | None = None
            if has_left_hold:
                fixed_start = anchor_6d[segment_index - 1]
                fixed_start_count = transition_count
            elif segment.start == 0 and bool(config.fix_endpoints):
                fixed_start = rotation_samples_6d[0]
                fixed_start_count = 1
            if has_right_hold:
                fixed_end = anchor_6d[segment_index + 1]
                fixed_end_count = transition_count
            elif segment.end == self.total_frames - 1 and bool(config.fix_endpoints):
                fixed_end = rotation_samples_6d[-1]
                fixed_end_count = 1

            required_controls = fixed_start_count + fixed_end_count
            if required_controls > control_count:
                control_count = required_controls
            if control_count > sample_count:
                raise ValueError(
                    "Rotating interval does not contain enough frames for its exact "
                    f"boundary constraints: frames {segment.start}..{segment.end}, "
                    f"need {control_count} controls but have {sample_count} samples."
                )

            u = torch.linspace(0.0, 1.0, sample_count, device=rotations.device)
            basis = bspline_basis_matrix(u, control_count, self.degree)
            samples = rotation_samples_6d[eval_start : eval_end + 1].clone()
            if fixed_start is not None:
                samples[0] = fixed_start
            if fixed_end is not None:
                samples[-1] = fixed_end
            initial = _fit_initial_controls_with_fixed_boundaries(
                basis,
                samples,
                fixed_start=fixed_start,
                fixed_start_count=fixed_start_count,
                fixed_end=fixed_end,
                fixed_end_count=fixed_end_count,
            )
            control_module = _ControlParameter(
                initial,
                fixed_start_count=fixed_start_count,
                fixed_end_count=fixed_end_count,
            ).to(rotations.device)
            self.controls.append(control_module)
            self.control_counts.append(control_count)

            take_start = 1 if has_left_hold else 0
            take_end = sample_count - 1 if has_right_hold else sample_count
            self._moving_specs.append(
                _PiecewiseMovingSpec(
                    segment=segment,
                    basis=basis,
                    take_start=take_start,
                    take_end=take_end,
                    frame_weight=float(segment.frame_count) / float(total_moving_frames),
                )
            )
            self._pieces.append(("moving", segment.start, segment.end, moving_index))
            moving_index += 1

    def forward(self) -> tuple[torch.Tensor, torch.Tensor]:
        outputs: list[torch.Tensor] = []
        smooth = None
        for state, start, end, item_index in self._pieces:
            if state == "stationary":
                assert item_index is not None
                anchor = getattr(self, f"stationary_rotation_anchor_{item_index}")
                outputs.append(anchor.expand(end - start + 1, 3, 3))
                continue

            assert item_index is not None
            spec = self._moving_specs[item_index]
            controls_6d = self.controls[item_index]()
            evaluated_6d = spec.basis @ controls_6d
            evaluated = rotation_6d_to_matrix(evaluated_6d)
            outputs.append(evaluated[spec.take_start : spec.take_end])

            control_rotations = rotation_6d_to_matrix(controls_6d)
            if control_rotations.shape[0] >= 3:
                increments = _so3_log(
                    control_rotations[:-1].transpose(-1, -2)
                    @ control_rotations[1:]
                )
                segment_smooth = (
                    increments[1:] - increments[:-1]
                ).square().sum(dim=-1).mean()
            else:
                segment_smooth = controls_6d.new_zeros(())
            weighted = float(spec.frame_weight) * segment_smooth
            smooth = weighted if smooth is None else smooth + weighted

        if not outputs:
            raise RuntimeError("Rotation motion segmentation produced no trajectory pieces.")
        trajectory = torch.cat(outputs, dim=0)
        if trajectory.shape[0] != self.total_frames:
            raise RuntimeError(
                "Piecewise rotation assembly produced the wrong frame count: "
                f"expected {self.total_frames}, got {trajectory.shape[0]}"
            )
        if smooth is None:
            smooth = trajectory.new_zeros(())
        return trajectory, smooth


@dataclass
class SplineFitDiagnostics:
    position_rms: float
    position_max: float
    rotation_rms_deg: float
    rotation_max_deg: float
    input_translation_acceleration: float
    output_translation_acceleration: float
    input_angular_acceleration: float
    output_angular_acceleration: float

    def as_dict(self) -> dict[str, float]:
        return {
            "position_rms": self.position_rms,
            "position_max": self.position_max,
            "rotation_rms_deg": self.rotation_rms_deg,
            "rotation_max_deg": self.rotation_max_deg,
            "input_translation_acceleration": self.input_translation_acceleration,
            "output_translation_acceleration": self.output_translation_acceleration,
            "input_angular_acceleration": self.input_angular_acceleration,
            "output_angular_acceleration": self.output_angular_acceleration,
        }


def trajectory_diagnostics(
    c2w_input: torch.Tensor,
    c2w_output: torch.Tensor,
) -> SplineFitDiagnostics:
    t0 = c2w_input[:, :3, 3]
    t1 = c2w_output[:, :3, 3]
    R0 = c2w_input[:, :3, :3]
    R1 = c2w_output[:, :3, :3]

    pos_error = torch.linalg.norm(t1 - t0, dim=-1)
    rot_error = rotation_geodesic_angle(R1, R0)

    def trans_acc_energy(t: torch.Tensor) -> torch.Tensor:
        d2 = second_difference(t)
        if d2.numel() == 0:
            return t.new_zeros(())
        return (d2.square().sum(dim=-1)).mean()

    def angular_acc_energy(R: torch.Tensor) -> torch.Tensor:
        if R.shape[0] < 3:
            return R.new_zeros(())
        omega = _so3_log(R[:-1].transpose(-1, -2) @ R[1:])
        domega = omega[1:] - omega[:-1]
        return (domega.square().sum(dim=-1)).mean()

    rad_to_deg = 180.0 / math.pi
    return SplineFitDiagnostics(
        position_rms=float(torch.sqrt(pos_error.square().mean()).detach().cpu()),
        position_max=float(pos_error.max().detach().cpu()),
        rotation_rms_deg=float(torch.sqrt(rot_error.square().mean()).detach().cpu()) * rad_to_deg,
        rotation_max_deg=float(rot_error.max().detach().cpu()) * rad_to_deg,
        input_translation_acceleration=float(trans_acc_energy(t0).detach().cpu()),
        output_translation_acceleration=float(trans_acc_energy(t1).detach().cpu()),
        input_angular_acceleration=float(angular_acc_energy(R0).detach().cpu()),
        output_angular_acceleration=float(angular_acc_energy(R1).detach().cpu()),
    )


class SplineTrajectoryFitter:
    """Fit a P-spline camera path with optional manual stationary tail.

    The moving part is sampled with a uniform parameter. When a stationary tail
    is enabled, ``start_frame`` is both the first held frame and the endpoint of
    the moving spline. Position and rotation can be held independently.
    """

    def __init__(
        self,
        config: SplineConfig,
        device: str | torch.device = "cpu",
    ) -> None:
        self.config = config
        self.device = torch.device(device)

    def _stationary_start(self, n: int) -> int | None:
        stationary = self.config.stationary
        if not bool(stationary.enabled):
            return None
        if stationary.start_frame is None:
            raise ValueError(
                "spline.stationary.enabled=true requires "
                "spline.stationary.start_frame"
            )
        start = int(stationary.start_frame)
        if start < 1 or start >= n - 1:
            raise ValueError(
                "stationary.start_frame is zero-based and must satisfy "
                f"1 <= start_frame <= {n - 2}; got {start}"
            )
        if not bool(stationary.hold_position) and not bool(stationary.hold_rotation):
            raise ValueError(
                "stationary mode is enabled but both hold_position and "
                "hold_rotation are false"
            )
        return start

    def _resolve_control_count(
        self,
        base_count: int,
        frames_per_control: float,
        sample_count: int,
    ) -> int:
        degree = int(self.config.degree)
        if float(frames_per_control) > 0.0:
            adaptive = int(round(float(sample_count) / float(frames_per_control))) + 1
            lo = max(int(self.config.min_control_points), degree + 1)
            hi = min(int(self.config.max_control_points), int(sample_count))
            if lo > hi:
                return max(degree + 1, min(int(sample_count), lo))
            return max(lo, min(hi, adaptive))
        return int(base_count)

    def _validate_counts(
        self,
        n: int,
        stationary_start: int | None,
        pos_ctrl_count: int,
        rot_ctrl_count: int,
    ) -> None:
        degree = int(self.config.degree)
        stationary = self.config.stationary
        position_samples = (
            stationary_start + 1
            if stationary_start is not None and bool(stationary.hold_position)
            else n
        )
        rotation_samples = (
            stationary_start + 1
            if stationary_start is not None and bool(stationary.hold_rotation)
            else n
        )
        for name, count, sample_count in (
            (
                "position_control_points",
                pos_ctrl_count,
                position_samples,
            ),
            (
                "rotation_control_points",
                rot_ctrl_count,
                rotation_samples,
            ),
        ):
            count = int(count)
            if count < degree + 1:
                raise ValueError(f"{name} must be >= {degree + 1}, got {count}")
            if count > sample_count:
                raise ValueError(
                    f"{name} must be <= fitted frame count ({sample_count}), got {count}"
                )

        if stationary_start is not None:
            end_count = _stationary_end_control_count(self.config)
            if bool(stationary.hold_position) and end_count > int(pos_ctrl_count):
                raise ValueError(
                    "The stationary endpoint constraints require more position "
                    "controls than are available."
                )
            if bool(stationary.hold_rotation) and end_count > int(rot_ctrl_count):
                raise ValueError(
                    "The stationary endpoint constraints require more rotation "
                    "controls than are available."
                )

        if bool(self.config.separate_height):
            if self.config.up_vector is None:
                raise ValueError(
                    "spline.separate_height=true requires spline.up_vector. "
                    "COLMAP axes are arbitrary, so do not assume Y is world-up without alignment."
                )
            count = int(self.config.height_control_points)
            if count < degree + 1 or count > position_samples:
                raise ValueError(
                    "height_control_points must satisfy "
                    f"{degree + 1} <= count <= {position_samples}, got {count}"
                )

    @staticmethod
    def _basis(frame_count: int, control_count: int, degree: int, device: torch.device) -> torch.Tensor:
        u = torch.linspace(0.0, 1.0, frame_count, device=device)
        return bspline_basis_matrix(u, control_count, degree)

    @staticmethod
    def _append_constant_tail(
        moving: torch.Tensor,
        anchor: torch.Tensor,
        total_frames: int,
    ) -> torch.Tensor:
        tail_count = total_frames - moving.shape[0]
        if tail_count <= 0:
            return moving
        tail = anchor.expand((tail_count,) + anchor.shape)
        return torch.cat([moving, tail], dim=0)

    def _fit_auto_segmented(
        self,
        c2w_input: torch.Tensor,
    ) -> TrajectoryOptimizationResult:
        """Fit independently segmented translation and orientation P-splines.

        Translation and orientation use separate state detectors because a
        camera may stop translating while continuing to pan, or rotate in place.
        Stationary intervals are exact constants; each moving interval receives
        its own uniformly parameterized local P-spline.
        """
        if bool(self.config.stationary.enabled):
            raise ValueError(
                "spline.stationary and spline.motion_segmentation cannot both be enabled"
            )
        if bool(self.config.separate_height):
            raise ValueError(
                "Automatic piecewise fitting does not yet support "
                "spline.separate_height=true. Disable separate_height for this experiment."
            )

        n = int(c2w_input.shape[0])
        degree = int(self.config.degree)
        auto = self.config.motion_segmentation

        t0 = c2w_input[:, :3, 3]
        R0 = c2w_input[:, :3, :3]
        r0 = matrix_to_rotation_6d(R0)
        scene_scale = _safe_scene_scale(t0).detach()
        position_segmentation = detect_position_motion_states(
            t0.detach().cpu().numpy(),
            auto,
            scene_scale=float(scene_scale.detach().cpu()),
        )
        position_model = _PiecewisePositionSpline(
            t0,
            position_segmentation,
            self.config,
        ).to(self.device)

        rotation_segmentation: RotationSegmentationResult | None = None
        rotation_model: _PiecewiseRotationSpline | None = None
        rotation_controls: _ControlParameter | None = None
        basis_rot: torch.Tensor | None = None
        if bool(auto.rotation_enabled):
            rotation_segmentation = detect_rotation_motion_states(
                R0.detach().cpu().numpy(),
                auto,
            )
            rotation_model = _PiecewiseRotationSpline(
                R0,
                rotation_segmentation,
                self.config,
            ).to(self.device)
        else:
            rotation_control_count = self._resolve_control_count(
                int(self.config.rotation_control_points),
                float(self.config.frames_per_rotation_control),
                n,
            )
            if rotation_control_count < degree + 1 or rotation_control_count > n:
                raise ValueError(
                    "rotation_control_points must satisfy "
                    f"{degree + 1} <= count <= {n}, got {rotation_control_count}"
                )
            basis_rot = self._basis(
                n,
                rotation_control_count,
                degree,
                self.device,
            )
            rotation_init = _set_exact_endpoint_controls(
                _fit_initial_controls(basis_rot, r0),
                r0,
                bool(self.config.fix_endpoints),
            )
            rotation_controls = _ControlParameter(
                rotation_init,
                fix_start=bool(self.config.fix_endpoints),
                fixed_end_count=1 if bool(self.config.fix_endpoints) else 0,
            ).to(self.device)

        params = list(position_model.parameters())
        if rotation_model is not None:
            params += list(rotation_model.parameters())
        else:
            assert rotation_controls is not None
            params += list(rotation_controls.parameters())
        optimizer = (
            torch.optim.Adam(params, lr=float(self.config.learning_rate))
            if params
            else None
        )
        position_moving_mask = ~position_model.stationary_mask
        rotation_moving_mask = (
            ~rotation_model.stationary_mask
            if rotation_model is not None
            else torch.ones(n, dtype=torch.bool, device=self.device)
        )

        def evaluate_curve() -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
            t_curve, position_smooth_raw = position_model()
            if rotation_model is not None:
                R_curve, rotation_smooth = rotation_model()
            else:
                assert rotation_controls is not None and basis_rot is not None
                rot_ctrl = rotation_controls()
                r_curve = basis_rot @ rot_ctrl
                R_curve = rotation_6d_to_matrix(r_curve)
                R_ctrl = rotation_6d_to_matrix(rot_ctrl)
                if R_ctrl.shape[0] >= 3:
                    increments = _so3_log(
                        R_ctrl[:-1].transpose(-1, -2) @ R_ctrl[1:]
                    )
                    rotation_smooth = (
                        increments[1:] - increments[:-1]
                    ).square().sum(dim=-1).mean()
                else:
                    rotation_smooth = R_curve.new_zeros(())
            return t_curve, R_curve, {
                "position_control_smooth": position_smooth_raw / scene_scale.square(),
                "height_control_smooth": t_curve.new_zeros(()),
                "rotation_control_smooth": rotation_smooth,
            }

        losses: list[dict[str, float]] = []
        iteration_range = range(int(self.config.iterations)) if optimizer is not None else range(0)
        pbar = tqdm(
            iteration_range,
            desc="Piecewise position/orientation P-spline fitting",
        )
        for it in pbar:
            assert optimizer is not None
            optimizer.zero_grad(set_to_none=True)
            t_curve, R_curve, smooth_terms = evaluate_curve()

            if bool(position_moving_mask.any()):
                position_residual = (
                    torch.linalg.norm(
                        t_curve[position_moving_mask] - t0[position_moving_mask],
                        dim=-1,
                    )
                    / scene_scale
                )
                if float(self.config.robust_position_delta) > 0.0:
                    delta = float(self.config.robust_position_delta)
                    abs_r = position_residual.abs()
                    position_fit = torch.where(
                        abs_r <= delta,
                        0.5 * abs_r.square(),
                        delta * (abs_r - 0.5 * delta),
                    ).mean()
                else:
                    position_fit = position_residual.square().mean()
            else:
                position_fit = t_curve.new_zeros(())

            if bool(rotation_moving_mask.any()):
                rotation_error = rotation_geodesic_angle(
                    R_curve[rotation_moving_mask],
                    R0[rotation_moving_mask],
                )
                rotation_fit = rotation_error.square().mean()
            else:
                rotation_fit = R_curve.new_zeros(())

            endpoint_position = (
                (t_curve[0] - t0[0]).square().sum()
                + (t_curve[-1] - t0[-1]).square().sum()
            ) / scene_scale.square()
            endpoint_rotation = (
                rotation_geodesic_angle(R_curve[0], R0[0]).square()
                + rotation_geodesic_angle(R_curve[-1], R0[-1]).square()
            )
            endpoint = endpoint_position + endpoint_rotation

            loss = (
                float(self.config.position_fit_weight) * position_fit
                + float(self.config.rotation_fit_weight) * rotation_fit
                + float(self.config.position_smooth_weight)
                * smooth_terms["position_control_smooth"]
                + float(self.config.rotation_smooth_weight)
                * smooth_terms["rotation_control_smooth"]
            )
            if (
                bool(rotation_moving_mask.any())
                and float(self.config.max_rotation_dev_deg) > 0.0
                and float(self.config.rotation_dev_penalty_weight) > 0.0
            ):
                max_rot_rad = math.radians(float(self.config.max_rotation_dev_deg))
                rot_excess = torch.relu(rotation_error - max_rot_rad)
                loss = loss + float(self.config.rotation_dev_penalty_weight) * rot_excess.square().mean()
            if (
                bool(position_moving_mask.any())
                and float(self.config.max_position_dev_ratio) > 0.0
                and float(self.config.position_dev_penalty_weight) > 0.0
            ):
                pos_excess = torch.relu(
                    position_residual - float(self.config.max_position_dev_ratio)
                )
                loss = loss + float(self.config.position_dev_penalty_weight) * pos_excess.square().mean()
            if not bool(self.config.fix_endpoints):
                loss = loss + float(self.config.endpoint_weight) * endpoint

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, float(self.config.gradient_clip))
            optimizer.step()

            row = {
                "iter": float(it),
                "loss": float(loss.detach().cpu()),
                "position_fit": float(position_fit.detach().cpu()),
                "rotation_fit": float(rotation_fit.detach().cpu()),
                "position_control_smooth": float(
                    smooth_terms["position_control_smooth"].detach().cpu()
                ),
                "height_control_smooth": 0.0,
                "rotation_control_smooth": float(
                    smooth_terms["rotation_control_smooth"].detach().cpu()
                ),
            }
            if (
                it % max(1, int(self.config.save_every)) == 0
                or it == int(self.config.iterations) - 1
            ):
                losses.append(row)
            pbar.set_postfix({k: f"{v:.4g}" for k, v in row.items() if k != "iter"})

        with torch.no_grad():
            t_final, R_final, _ = evaluate_curve()
            r_final = matrix_to_rotation_6d(R_final)
            c2w_final = pose6d_to_c2w(r_final, t_final)
            diagnostics = trajectory_diagnostics(c2w_input, c2w_final)

            stationary_steps: list[torch.Tensor] = []
            for start, end in position_segmentation.stationary_intervals:
                if end > start:
                    stationary_steps.append(
                        torch.linalg.norm(
                            t_final[start + 1 : end + 1] - t_final[start:end],
                            dim=-1,
                        )
                    )
            if stationary_steps:
                all_stationary_steps = torch.cat(stationary_steps)
                stationary_max_step = float(all_stationary_steps.max().detach().cpu())
                stationary_total_motion = float(all_stationary_steps.sum().detach().cpu())
            else:
                stationary_max_step = 0.0
                stationary_total_motion = 0.0

            stationary_rotation_steps: list[torch.Tensor] = []
            if rotation_segmentation is not None:
                for start, end in rotation_segmentation.stationary_intervals:
                    if end > start:
                        stationary_rotation_steps.append(
                            rotation_geodesic_angle(
                                R_final[start + 1 : end + 1],
                                R_final[start:end],
                            )
                        )
            if stationary_rotation_steps:
                all_rotation_steps = torch.cat(stationary_rotation_steps)
                rad_to_deg = 180.0 / math.pi
                stationary_rotation_max_step_deg = float(
                    all_rotation_steps.max().detach().cpu()
                ) * rad_to_deg
                stationary_rotation_total_motion_deg = float(
                    all_rotation_steps.sum().detach().cpu()
                ) * rad_to_deg
            else:
                stationary_rotation_max_step_deg = 0.0
                stationary_rotation_total_motion_deg = 0.0

            final_row: dict[str, float] = {
                "iter": float(self.config.iterations),
                **diagnostics.as_dict(),
                "motion_segment_count": float(len(position_segmentation.segments)),
                "moving_interval_count": float(
                    len(position_segmentation.moving_intervals)
                ),
                "stationary_interval_count": float(
                    len(position_segmentation.stationary_intervals)
                ),
                "stationary_position_max_step": stationary_max_step,
                "stationary_position_total_motion": stationary_total_motion,
                "rotation_motion_segment_count": float(
                    len(rotation_segmentation.segments)
                    if rotation_segmentation is not None
                    else 1
                ),
                "rotation_moving_interval_count": float(
                    len(rotation_segmentation.moving_intervals)
                    if rotation_segmentation is not None
                    else 1
                ),
                "rotation_stationary_interval_count": float(
                    len(rotation_segmentation.stationary_intervals)
                    if rotation_segmentation is not None
                    else 0
                ),
                "stationary_rotation_max_step_deg": stationary_rotation_max_step_deg,
                "stationary_rotation_total_motion_deg": stationary_rotation_total_motion_deg,
            }
            losses.append(final_row)

        log.info(
            "Automatic position-state detection found %d stationary intervals: %s",
            len(position_segmentation.stationary_intervals),
            position_segmentation.stationary_intervals,
        )
        if rotation_segmentation is not None:
            log.info(
                "Automatic orientation-state detection found %d stationary intervals: %s",
                len(rotation_segmentation.stationary_intervals),
                rotation_segmentation.stationary_intervals,
            )
        log.info(
            "Piecewise spline fit diagnostics: position RMS=%.6g, max=%.6g, "
            "rotation RMS=%.4f deg, max=%.4f deg",
            diagnostics.position_rms,
            diagnostics.position_max,
            diagnostics.rotation_rms_deg,
            diagnostics.rotation_max_deg,
        )
        metadata: dict[str, object] = {
            "motion_segmentation": position_segmentation.as_dict(include_speeds=True),
            "piecewise_position_control_counts": position_model.control_counts,
        }
        if rotation_segmentation is not None and rotation_model is not None:
            metadata["rotation_motion_segmentation"] = rotation_segmentation.as_dict(
                include_speeds=True
            )
            metadata["piecewise_rotation_control_counts"] = rotation_model.control_counts
            metadata["rotation_anchor_mode"] = str(
                self.config.motion_segmentation.rotation_anchor_mode
            ).lower()
            metadata["stationary_rotation_anchors"] = rotation_model.stationary_anchor_records
        else:
            metadata["rotation_motion_segmentation"] = {
                "enabled": False,
                "mode": "global_rotation_pspline",
            }
            metadata["piecewise_rotation_control_counts"] = [
                int(self.config.rotation_control_points)
            ]
        return TrajectoryOptimizationResult(
            c2w=c2w_final.detach().cpu().numpy().astype(np.float32),
            losses=losses,
            metadata=metadata,
        )

    def fit(self, c2w_init_np: np.ndarray) -> TrajectoryOptimizationResult:
        torch.manual_seed(int(self.config.seed))

        c2w_input = torch.as_tensor(
            c2w_init_np,
            dtype=torch.float32,
            device=self.device,
        )
        if c2w_input.ndim != 3 or c2w_input.shape[-2:] != (4, 4):
            raise ValueError(f"Expected c2w [N,4,4], got {tuple(c2w_input.shape)}")
        n = int(c2w_input.shape[0])
        if bool(self.config.motion_segmentation.enabled):
            return self._fit_auto_segmented(c2w_input)

        stationary_start = self._stationary_start(n)
        degree = int(self.config.degree)
        stationary = self.config.stationary
        hold_position = stationary_start is not None and bool(stationary.hold_position)
        hold_rotation = stationary_start is not None and bool(stationary.hold_rotation)
        position_frame_count = stationary_start + 1 if hold_position else n
        rotation_frame_count = stationary_start + 1 if hold_rotation else n

        pos_ctrl_count = self._resolve_control_count(
            int(self.config.position_control_points),
            float(self.config.frames_per_position_control),
            position_frame_count,
        )
        rot_ctrl_count = self._resolve_control_count(
            int(self.config.rotation_control_points),
            float(self.config.frames_per_rotation_control),
            rotation_frame_count,
        )
        self._validate_counts(n, stationary_start, pos_ctrl_count, rot_ctrl_count)

        basis_pos = self._basis(
            position_frame_count,
            pos_ctrl_count,
            degree,
            self.device,
        )
        basis_rot = self._basis(
            rotation_frame_count,
            rot_ctrl_count,
            degree,
            self.device,
        )

        t0 = c2w_input[:, :3, 3]
        R0 = c2w_input[:, :3, :3]
        r0 = matrix_to_rotation_6d(R0)
        scene_scale = _safe_scene_scale(t0).detach()

        position_anchor: torch.Tensor | None = None
        rotation_anchor: torch.Tensor | None = None
        fixed_end_count = _stationary_end_control_count(self.config) if stationary_start is not None else 0
        if hold_position:
            position_anchor = _robust_position_anchor(
                t0[stationary_start:],
                stationary.position_anchor_mode,
                stationary.robust_mad_scale,
            ).detach()
        if hold_rotation:
            rotation_anchor = _rotation_anchor(
                R0[stationary_start:], stationary.rotation_anchor_mode
            ).detach()

        modules: list[nn.Module] = []
        separate_height = bool(self.config.separate_height)
        if separate_height:
            up = torch.as_tensor(
                self.config.up_vector,
                dtype=t0.dtype,
                device=t0.device,
            )
            if up.numel() != 3 or float(torch.linalg.norm(up).detach().cpu()) < 1e-8:
                raise ValueError("up_vector must contain three non-zero values.")
            up = up.reshape(3)
            up = up / torch.linalg.norm(up)
            e1, e2 = _orthonormal_horizontal_basis(up)

            horizontal_samples_all = torch.stack([t0 @ e1, t0 @ e2], dim=-1)
            height_samples_all = t0 @ up
            horizontal_samples = horizontal_samples_all[:position_frame_count].clone()
            height_samples = height_samples_all[:position_frame_count, None].clone()
            basis_height = self._basis(
                position_frame_count,
                int(self.config.height_control_points),
                degree,
                self.device,
            )

            if hold_position:
                assert position_anchor is not None
                horizontal_anchor = torch.stack([position_anchor @ e1, position_anchor @ e2])
                height_anchor = (position_anchor @ up).reshape(1)
                horizontal_samples[-1] = horizontal_anchor
                height_samples[-1] = height_anchor
                horizontal_init = _fit_initial_controls_with_fixed_boundaries(
                    basis_pos,
                    horizontal_samples,
                    fixed_start=horizontal_samples[0] if bool(self.config.fix_endpoints) else None,
                    fixed_end=horizontal_anchor,
                    fixed_end_count=fixed_end_count,
                )
                height_init = _fit_initial_controls_with_fixed_boundaries(
                    basis_height,
                    height_samples,
                    fixed_start=height_samples[0] if bool(self.config.fix_endpoints) else None,
                    fixed_end=height_anchor,
                    fixed_end_count=fixed_end_count,
                )
                horizontal_controls = _ControlParameter(
                    horizontal_init,
                    fix_start=bool(self.config.fix_endpoints),
                    fixed_end_count=fixed_end_count,
                ).to(self.device)
                height_controls = _ControlParameter(
                    height_init,
                    fix_start=bool(self.config.fix_endpoints),
                    fixed_end_count=fixed_end_count,
                ).to(self.device)
            else:
                horizontal_init = _set_exact_endpoint_controls(
                    _fit_initial_controls(basis_pos, horizontal_samples),
                    horizontal_samples,
                    bool(self.config.fix_endpoints),
                )
                height_init = _set_exact_endpoint_controls(
                    _fit_initial_controls(basis_height, height_samples),
                    height_samples,
                    bool(self.config.fix_endpoints),
                )
                horizontal_controls = _ControlParameter(
                    horizontal_init,
                    fix_start=bool(self.config.fix_endpoints),
                    fixed_end_count=1 if bool(self.config.fix_endpoints) else 0,
                ).to(self.device)
                height_controls = _ControlParameter(
                    height_init,
                    fix_start=bool(self.config.fix_endpoints),
                    fixed_end_count=1 if bool(self.config.fix_endpoints) else 0,
                ).to(self.device)
            modules.extend([horizontal_controls, height_controls])
        else:
            position_samples = t0[:position_frame_count].clone()
            if hold_position:
                assert position_anchor is not None
                position_samples[-1] = position_anchor
                position_init = _fit_initial_controls_with_fixed_boundaries(
                    basis_pos,
                    position_samples,
                    fixed_start=position_samples[0] if bool(self.config.fix_endpoints) else None,
                    fixed_end=position_anchor,
                    fixed_end_count=fixed_end_count,
                )
                position_controls = _ControlParameter(
                    position_init,
                    fix_start=bool(self.config.fix_endpoints),
                    fixed_end_count=fixed_end_count,
                ).to(self.device)
            else:
                position_init = _set_exact_endpoint_controls(
                    _fit_initial_controls(basis_pos, position_samples),
                    position_samples,
                    bool(self.config.fix_endpoints),
                )
                position_controls = _ControlParameter(
                    position_init,
                    fix_start=bool(self.config.fix_endpoints),
                    fixed_end_count=1 if bool(self.config.fix_endpoints) else 0,
                ).to(self.device)
            modules.append(position_controls)

        rotation_samples = r0[:rotation_frame_count].clone()
        if hold_rotation:
            assert rotation_anchor is not None
            rotation_anchor_6d = matrix_to_rotation_6d(rotation_anchor)
            rotation_samples[-1] = rotation_anchor_6d
            rotation_init = _fit_initial_controls_with_fixed_boundaries(
                basis_rot,
                rotation_samples,
                fixed_start=rotation_samples[0] if bool(self.config.fix_endpoints) else None,
                fixed_end=rotation_anchor_6d,
                fixed_end_count=fixed_end_count,
            )
            rotation_controls = _ControlParameter(
                rotation_init,
                fix_start=bool(self.config.fix_endpoints),
                fixed_end_count=fixed_end_count,
            ).to(self.device)
        else:
            rotation_init = _set_exact_endpoint_controls(
                _fit_initial_controls(basis_rot, rotation_samples),
                rotation_samples,
                bool(self.config.fix_endpoints),
            )
            rotation_controls = _ControlParameter(
                rotation_init,
                fix_start=bool(self.config.fix_endpoints),
                fixed_end_count=1 if bool(self.config.fix_endpoints) else 0,
            ).to(self.device)
        modules.append(rotation_controls)

        params: list[nn.Parameter] = []
        for module in modules:
            params.extend(list(module.parameters()))
        if not params:
            raise RuntimeError("No optimizable spline control parameters were created.")

        optimizer = torch.optim.Adam(params, lr=float(self.config.learning_rate))

        losses: list[dict[str, float]] = []
        pbar = tqdm(
            range(int(self.config.iterations)),
            desc="P-spline trajectory fitting",
        )

        def evaluate_curve() -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
            if separate_height:
                horizontal_ctrl = horizontal_controls()
                height_ctrl = height_controls()
                horizontal_moving = basis_pos @ horizontal_ctrl
                height_moving = (basis_height @ height_ctrl).squeeze(-1)
                t_moving = (
                    horizontal_moving[:, :1] * e1[None, :]
                    + horizontal_moving[:, 1:2] * e2[None, :]
                    + height_moving[:, None] * up[None, :]
                )
                if hold_position:
                    assert position_anchor is not None
                    t_curve = self._append_constant_tail(t_moving, position_anchor, n)
                else:
                    t_curve = t_moving
                pos_d2 = second_difference(horizontal_ctrl)
                pos_smooth = (
                    pos_d2.square().sum(dim=-1).mean()
                    if pos_d2.numel() > 0
                    else horizontal_ctrl.new_zeros(())
                )
                height_d2 = second_difference(height_ctrl)
                height_smooth = (
                    height_d2.square().mean()
                    if height_d2.numel() > 0
                    else height_ctrl.new_zeros(())
                )
            else:
                position_ctrl = position_controls()
                t_moving = basis_pos @ position_ctrl
                if hold_position:
                    assert position_anchor is not None
                    t_curve = self._append_constant_tail(t_moving, position_anchor, n)
                else:
                    t_curve = t_moving
                pos_d2 = second_difference(position_ctrl)
                pos_smooth = (
                    pos_d2.square().sum(dim=-1).mean()
                    if pos_d2.numel() > 0
                    else position_ctrl.new_zeros(())
                )
                height_smooth = t_curve.new_zeros(())

            rot_ctrl = rotation_controls()
            r_moving = basis_rot @ rot_ctrl
            R_moving = rotation_6d_to_matrix(r_moving)
            if hold_rotation:
                assert rotation_anchor is not None
                R_curve = self._append_constant_tail(R_moving, rotation_anchor, n)
            else:
                R_curve = R_moving

            R_ctrl = rotation_6d_to_matrix(rot_ctrl)
            if R_ctrl.shape[0] >= 3:
                increments = _so3_log(R_ctrl[:-1].transpose(-1, -2) @ R_ctrl[1:])
                rot_smooth = (increments[1:] - increments[:-1]).square().sum(dim=-1).mean()
            else:
                rot_smooth = R_curve.new_zeros(())

            return t_curve, R_curve, {
                "position_control_smooth": pos_smooth / scene_scale.square(),
                "height_control_smooth": height_smooth / scene_scale.square(),
                "rotation_control_smooth": rot_smooth,
            }

        position_fit_end = stationary_start if hold_position else n
        rotation_fit_end = stationary_start if hold_rotation else n

        for it in pbar:
            optimizer.zero_grad(set_to_none=True)
            t_curve, R_curve, smooth_terms = evaluate_curve()

            position_residual = (
                torch.linalg.norm(
                    t_curve[:position_fit_end] - t0[:position_fit_end], dim=-1
                )
                / scene_scale
            )
            if float(self.config.robust_position_delta) > 0.0:
                delta = float(self.config.robust_position_delta)
                abs_r = position_residual.abs()
                position_fit = torch.where(
                    abs_r <= delta,
                    0.5 * abs_r.square(),
                    delta * (abs_r - 0.5 * delta),
                ).mean()
            else:
                position_fit = position_residual.square().mean()

            rotation_error = rotation_geodesic_angle(
                R_curve[:rotation_fit_end], R0[:rotation_fit_end]
            )
            rotation_fit = rotation_error.square().mean()

            endpoint_position = (t_curve[0] - t0[0]).square().sum() / scene_scale.square()
            if not hold_position:
                endpoint_position = endpoint_position + (
                    (t_curve[-1] - t0[-1]).square().sum() / scene_scale.square()
                )
            endpoint_rotation = rotation_geodesic_angle(R_curve[0], R0[0]).square()
            if not hold_rotation:
                endpoint_rotation = endpoint_rotation + rotation_geodesic_angle(
                    R_curve[-1], R0[-1]
                ).square()
            endpoint = endpoint_position + endpoint_rotation

            loss = (
                float(self.config.position_fit_weight) * position_fit
                + float(self.config.rotation_fit_weight) * rotation_fit
                + float(self.config.position_smooth_weight)
                * smooth_terms["position_control_smooth"]
                + float(self.config.height_smooth_weight)
                * smooth_terms["height_control_smooth"]
                + float(self.config.rotation_smooth_weight)
                * smooth_terms["rotation_control_smooth"]
            )
            if (
                float(self.config.max_rotation_dev_deg) > 0.0
                and float(self.config.rotation_dev_penalty_weight) > 0.0
            ):
                max_rot_rad = math.radians(float(self.config.max_rotation_dev_deg))
                rot_excess = torch.relu(rotation_error - max_rot_rad)
                loss = (
                    loss
                    + float(self.config.rotation_dev_penalty_weight)
                    * rot_excess.square().mean()
                )
            if (
                float(self.config.max_position_dev_ratio) > 0.0
                and float(self.config.position_dev_penalty_weight) > 0.0
            ):
                pos_excess = torch.relu(
                    position_residual - float(self.config.max_position_dev_ratio)
                )
                loss = (
                    loss
                    + float(self.config.position_dev_penalty_weight)
                    * pos_excess.square().mean()
                )
            if not bool(self.config.fix_endpoints):
                loss = loss + float(self.config.endpoint_weight) * endpoint

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, float(self.config.gradient_clip))
            optimizer.step()

            row = {
                "iter": float(it),
                "loss": float(loss.detach().cpu()),
                "position_fit": float(position_fit.detach().cpu()),
                "rotation_fit": float(rotation_fit.detach().cpu()),
                "position_control_smooth": float(
                    smooth_terms["position_control_smooth"].detach().cpu()
                ),
                "height_control_smooth": float(
                    smooth_terms["height_control_smooth"].detach().cpu()
                ),
                "rotation_control_smooth": float(
                    smooth_terms["rotation_control_smooth"].detach().cpu()
                ),
            }
            if it % max(1, int(self.config.save_every)) == 0 or it == int(self.config.iterations) - 1:
                losses.append(row)
            pbar.set_postfix({k: f"{v:.4g}" for k, v in row.items() if k != "iter"})

        with torch.no_grad():
            t_final, R_final, _ = evaluate_curve()
            r_final = matrix_to_rotation_6d(R_final)
            c2w_final = pose6d_to_c2w(r_final, t_final)
            diagnostics = trajectory_diagnostics(c2w_input, c2w_final)
            final_row: dict[str, float] = {
                "iter": float(self.config.iterations),
                **diagnostics.as_dict(),
            }
            if stationary_start is not None:
                final_row["stationary_start_frame"] = float(stationary_start)
                final_row["stationary_hold_position"] = float(hold_position)
                final_row["stationary_hold_rotation"] = float(hold_rotation)
                if hold_position:
                    tail_step = torch.linalg.norm(
                        t_final[stationary_start + 1 :] - t_final[stationary_start:-1],
                        dim=-1,
                    )
                    final_row["stationary_position_max_step"] = float(
                        tail_step.max().detach().cpu() if tail_step.numel() else 0.0
                    )
                    final_row["stationary_position_total_motion"] = float(
                        tail_step.sum().detach().cpu()
                    )
                if hold_rotation:
                    tail_angle = rotation_geodesic_angle(
                        R_final[stationary_start:-1],
                        R_final[stationary_start + 1 :],
                    )
                    final_row["stationary_rotation_max_step_deg"] = float(
                        tail_angle.max().detach().cpu() * (180.0 / math.pi)
                        if tail_angle.numel()
                        else 0.0
                    )
            losses.append(final_row)

        log.info(
            "Spline fit diagnostics (pos_ctrl=%d, rot_ctrl=%d): position RMS=%.6g, max=%.6g, "
            "rotation RMS=%.4f deg, max=%.4f deg",
            pos_ctrl_count,
            rot_ctrl_count,
            diagnostics.position_rms,
            diagnostics.position_max,
            diagnostics.rotation_rms_deg,
            diagnostics.rotation_max_deg,
        )
        if stationary_start is not None:
            log.info(
                "Manual stationary tail starts at zero-based frame %d; "
                "hold_position=%s, hold_rotation=%s",
                stationary_start,
                hold_position,
                hold_rotation,
            )
        log.info(
            "Translation acceleration energy: %.6g -> %.6g; "
            "angular acceleration energy: %.6g -> %.6g",
            diagnostics.input_translation_acceleration,
            diagnostics.output_translation_acceleration,
            diagnostics.input_angular_acceleration,
            diagnostics.output_angular_acceleration,
        )

        return TrajectoryOptimizationResult(
            c2w=c2w_final.detach().cpu().numpy().astype(np.float32),
            losses=losses,
            metadata={
                "resolved_position_control_points": int(pos_ctrl_count),
                "resolved_rotation_control_points": int(rot_ctrl_count),
                "max_rotation_dev_deg": float(self.config.max_rotation_dev_deg),
                "max_position_dev_ratio": float(self.config.max_position_dev_ratio),
            },
        )
