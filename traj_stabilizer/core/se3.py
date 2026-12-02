from __future__ import annotations

import torch

from .rot6d import matrix_to_rotation_6d, rotation_6d_to_matrix


def c2w_to_pose6d(c2w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    R = c2w[..., :3, :3]
    t = c2w[..., :3, 3]
    return matrix_to_rotation_6d(R), t


def pose6d_to_c2w(r6d: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    R = rotation_6d_to_matrix(r6d)
    eye = torch.eye(4, dtype=R.dtype, device=R.device).expand(R.shape[:-2] + (4, 4)).clone()
    eye[..., :3, :3] = R
    eye[..., :3, 3] = t
    return eye


def invert_transform(T: torch.Tensor) -> torch.Tensor:
    """Exact inverse of rigid SE(3) matrix (..., 4, 4)."""
    R = T[..., :3, :3]
    t = T[..., :3, 3]
    out = torch.eye(4, dtype=T.dtype, device=T.device).expand(T.shape[:-2] + (4, 4)).clone()
    Rt = R.transpose(-1, -2)
    out[..., :3, :3] = Rt
    out[..., :3, 3] = -(Rt @ t.unsqueeze(-1)).squeeze(-1)
    return out


def skew(w: torch.Tensor) -> torch.Tensor:
    """Convert vectors (..., 3) to skew-symmetric matrices (..., 3, 3)."""
    wx, wy, wz = w.unbind(dim=-1)
    zeros = torch.zeros_like(wx)
    row0 = torch.stack([zeros, -wz, wy], dim=-1)
    row1 = torch.stack([wz, zeros, -wx], dim=-1)
    row2 = torch.stack([-wy, wx, zeros], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def so3_log(R: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Log map from SO(3) (..., 3, 3) to so(3) (..., 3)."""
    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos_theta = ((trace - 1.0) * 0.5).clamp(-1.0 + eps, 1.0 - eps)
    theta = torch.acos(cos_theta)
    sin_theta = torch.sin(theta)
    vee_raw = torch.stack(
        [
            R[..., 2, 1] - R[..., 1, 2],
            R[..., 0, 2] - R[..., 2, 0],
            R[..., 1, 0] - R[..., 0, 1],
        ],
        dim=-1,
    )
    coef = torch.where(
        sin_theta.abs() > eps,
        theta / (2.0 * sin_theta),
        torch.full_like(theta, 0.5),
    )
    return coef.unsqueeze(-1) * vee_raw


def so3_exp(w: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Exp map from so(3) (..., 3) to SO(3) (..., 3, 3)."""
    theta = torch.linalg.norm(w, dim=-1, keepdim=True)
    K = skew(w)
    eye = torch.eye(3, dtype=w.dtype, device=w.device).expand(w.shape[:-1] + (3, 3))
    theta_mat = theta.unsqueeze(-1)
    theta2 = theta_mat * theta_mat
    sin_term = torch.where(
        theta_mat > eps,
        torch.sin(theta_mat) / theta_mat,
        torch.ones_like(theta_mat),
    )
    cos_term = torch.where(
        theta_mat > eps,
        (1.0 - torch.cos(theta_mat)) / theta2.clamp_min(eps),
        torch.full_like(theta_mat, 0.5),
    )
    return eye + sin_term * K + cos_term * (K @ K)


def laplacian_smooth_pose6d(
    r6d: torch.Tensor,
    t: torch.Tensor,
    iterations: int,
    lambda_t: float,
    lambda_r: float,
    keep_endpoints: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Temporal Laplacian smoothing on translation + SO(3) tangent space."""
    if iterations <= 0 or r6d.shape[0] < 3:
        return r6d, t

    r = r6d.clone()
    trans = t.clone()
    n = r.shape[0]
    lambda_t = float(lambda_t)
    lambda_r = float(lambda_r)

    for _ in range(int(iterations)):
        r_old = r.clone()
        t_old = trans.clone()
        R_old = rotation_6d_to_matrix(r_old)

        if n > 2:
            trans[1:-1] = t_old[1:-1] + lambda_t * (
                0.5 * (t_old[:-2] + t_old[2:]) - t_old[1:-1]
            )
            R_prev = R_old[:-2]
            R_curr = R_old[1:-1]
            R_next = R_old[2:]
            delta_prev = so3_log(R_curr.transpose(-1, -2) @ R_prev)
            delta_next = so3_log(R_curr.transpose(-1, -2) @ R_next)
            delta = 0.5 * (delta_prev + delta_next)
            R_mid = R_curr @ so3_exp(lambda_r * delta)
            r[1:-1] = matrix_to_rotation_6d(R_mid)

        if not keep_endpoints and n >= 2:
            trans[0] = t_old[0] + lambda_t * (t_old[1] - t_old[0])
            trans[-1] = t_old[-1] + lambda_t * (t_old[-2] - t_old[-1])
            d0 = so3_log(R_old[0].transpose(-1, -2) @ R_old[1])
            dend = so3_log(R_old[-1].transpose(-1, -2) @ R_old[-2])
            r[0] = matrix_to_rotation_6d(R_old[0] @ so3_exp(lambda_r * d0))
            r[-1] = matrix_to_rotation_6d(R_old[-1] @ so3_exp(lambda_r * dend))

        r = matrix_to_rotation_6d(rotation_6d_to_matrix(r))

    return r, trans
