from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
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

from .config import FrameSmoothConfig, asdict_nested
from .rot6d import matrix_to_rotation_6d, rotation_6d_to_matrix
from .se3 import c2w_to_pose6d, laplacian_smooth_pose6d, pose6d_to_c2w

log = logging.getLogger(__name__)


@dataclass
class TrajectoryOptimizationResult:
    c2w: np.ndarray
    losses: list[dict[str, float]]
    metadata: dict[str, Any] | None = None

    def save_json(
        self,
        path: str | Path,
        image_names: list[str],
        Ks: np.ndarray,
        width: int,
        height: int,
        config: Any,
    ) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "stabigs_trajectory_v1",
            "width": int(width),
            "height": int(height),
            "image_names": list(image_names),
            "Ks": np.asarray(Ks, dtype=float).tolist(),
            "c2w": np.asarray(self.c2w, dtype=float).tolist(),
            "losses": self.losses,
            "config": asdict_nested(config),
            "metadata": self.metadata or {},
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _pose_norm_sq(
    r_a: torch.Tensor,
    t_a: torch.Tensor,
    r_b: torch.Tensor,
    t_b: torch.Tensor,
    wrot: float,
) -> torch.Tensor:
    rot = (r_a - r_b).pow(2).sum(dim=-1)
    trans = (t_a - t_b).pow(2).sum(dim=-1)
    return float(wrot) * rot + trans


def _proximity_loss(
    r: torch.Tensor,
    t: torch.Tensor,
    r0: torch.Tensor,
    t0: torch.Tensor,
    wrot: float,
) -> torch.Tensor:
    return _pose_norm_sq(r, t, r0, t0, wrot).mean()


def _smoothness_loss(
    r: torch.Tensor,
    t: torch.Tensor,
    wrot: float,
    beta: float,
) -> torch.Tensor:
    n = r.shape[0]
    if n < 2:
        return torch.zeros((), dtype=r.dtype, device=r.device)
    v_loss = _pose_norm_sq(r[1:], t[1:], r[:-1], t[:-1], wrot).mean()
    if n < 3:
        return float(beta) * v_loss
    r_acc = r[2:] - 2.0 * r[1:-1] + r[:-2]
    t_acc = t[2:] - 2.0 * t[1:-1] + t[:-2]
    a_loss = _pose_norm_sq(
        r_acc, t_acc, torch.zeros_like(r_acc), torch.zeros_like(t_acc), wrot
    ).mean()
    return float(beta) * v_loss + (1.0 - float(beta)) * a_loss


def _endpoint_loss(
    r: torch.Tensor,
    t: torch.Tensor,
    r0: torch.Tensor,
    t0: torch.Tensor,
    wrot: float,
) -> torch.Tensor:
    return 0.5 * (
        _pose_norm_sq(r[0], t[0], r0[0], t0[0], wrot)
        + _pose_norm_sq(r[-1], t[-1], r0[-1], t0[-1], wrot)
    )


class FrameTrajectoryOptimizer:
    """Geometry-only frame-wise StabiGS optimizer (L_smooth + L_prox + SO(3) Laplacian)."""

    def __init__(
        self,
        config: FrameSmoothConfig,
        device: str | torch.device = "cpu",
    ) -> None:
        self.config = config
        self.device = torch.device(device)

    def fit(self, c2w_init_np: np.ndarray) -> TrajectoryOptimizationResult:
        torch.manual_seed(int(self.config.seed))
        c2w_init = torch.as_tensor(
            c2w_init_np, dtype=torch.float32, device=self.device
        )
        r0, t0 = c2w_to_pose6d(c2w_init)
        r_param = r0.clone().detach().requires_grad_(True)
        t_param = t0.clone().detach().requires_grad_(True)

        opt = torch.optim.Adam(
            [r_param, t_param], lr=float(self.config.learning_rate)
        )
        losses: list[dict[str, float]] = []

        pbar = tqdm(
            range(int(self.config.iterations)),
            desc="Frame-wise trajectory smoothing",
        )
        for it in pbar:
            opt.zero_grad(set_to_none=True)
            R = rotation_6d_to_matrix(r_param)
            r_cur = matrix_to_rotation_6d(R)

            l_prox = _proximity_loss(r_cur, t_param, r0, t0, self.config.wrot)
            l_smooth = _smoothness_loss(
                r_cur, t_param, self.config.wrot, self.config.beta
            )
            if self.config.anchor_endpoints:
                l_prox = l_prox + float(self.config.endpoint_weight) * _endpoint_loss(
                    r_cur, t_param, r0, t0, self.config.wrot
                )

            loss = (
                float(self.config.gamma_smooth) * l_smooth
                + float(self.config.gamma_prox) * l_prox
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_([r_param, t_param], max_norm=1e3)
            opt.step()

            if (
                it % max(1, int(self.config.save_every)) == 0
                or it == int(self.config.iterations) - 1
            ):
                row = {
                    "iter": float(it),
                    "loss": float(loss.detach().cpu()),
                    "L_smooth": float(l_smooth.detach().cpu()),
                    "L_prox": float(l_prox.detach().cpu()),
                }
                losses.append(row)
                pbar.set_postfix(
                    {k: f"{v:.4g}" for k, v in row.items() if k != "iter"}
                )

        with torch.no_grad():
            r_final = matrix_to_rotation_6d(rotation_6d_to_matrix(r_param.detach()))
            t_final = t_param.detach()
            if int(self.config.post_smooth_iterations) > 0:
                r_final, t_final = laplacian_smooth_pose6d(
                    r_final,
                    t_final,
                    iterations=int(self.config.post_smooth_iterations),
                    lambda_t=float(self.config.post_smooth_lambda_t),
                    lambda_r=float(self.config.post_smooth_lambda_r),
                    keep_endpoints=bool(self.config.post_smooth_keep_endpoints),
                )
            final_c2w = (
                pose6d_to_c2w(r_final, t_final)
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )

        return TrajectoryOptimizationResult(
            c2w=final_c2w,
            losses=losses,
            metadata={"method": "frame_smooth"},
        )
