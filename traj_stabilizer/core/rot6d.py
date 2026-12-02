from __future__ import annotations

import torch
import torch.nn.functional as F


def matrix_to_rotation_6d(R: torch.Tensor) -> torch.Tensor:
    """Convert rotation matrices (..., 3, 3) to continuous 6D representation."""
    return torch.cat([R[..., :, 0], R[..., :, 1]], dim=-1)


def rotation_6d_to_matrix(d6: torch.Tensor) -> torch.Tensor:
    """Convert 6D rotations (..., 6) to valid SO(3) matrices via Gram-Schmidt."""
    a1 = d6[..., 0:3]
    a2 = d6[..., 3:6]
    b1 = F.normalize(a1, dim=-1, eps=1e-8)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1, eps=1e-8)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)
