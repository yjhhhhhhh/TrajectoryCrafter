from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .colmap_io import ColmapScene, scale_K
from .se3 import invert_transform
from .spline_trajectory import trajectory_diagnostics

log = logging.getLogger(__name__)


def build_rotation_only_c2w(
    c2w_src: np.ndarray,
    c2w_stable: np.ndarray,
) -> np.ndarray:
    """Keep stabilized rotations while preserving original translations."""
    out = np.asarray(c2w_src, dtype=np.float32).copy()
    out[:, :3, :3] = np.asarray(c2w_stable, dtype=np.float32)[:, :3, :3]
    return out


def _decompose_relative_to_approx_traj(
    pose_s: np.ndarray,
    pose_t: np.ndarray,
    ref_depth: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Approximate per-frame relative transform as (theta_deg, phi_deg, r_ratio).

    Note: TrajectoryCrafter's native 3-line `--traj_txt` only supports (theta, phi, r)
    and cannot represent roll or x/y pan. Use `trajectorycrafter_poses.pt` for exact
    6-DoF stabilization.
    """
    n = pose_s.shape[0]
    thetas = np.zeros(n, dtype=np.float64)
    phis = np.zeros(n, dtype=np.float64)
    rs = np.zeros(n, dtype=np.float64)
    ref_depth = max(float(ref_depth), 1e-4)

    for i in range(n):
        T_rel = pose_t[i] @ np.linalg.inv(pose_s[i])
        R = T_rel[:3, :3]
        t = T_rel[:3, 3]
        # Extract approximate pitch (X) and yaw (Y) from R_y * R_x
        sin_x = float(np.clip(-R[1, 2], -1.0, 1.0))
        theta_rad = math.asin(sin_x)
        phi_rad = math.atan2(float(R[0, 2]), float(R[2, 2]))
        thetas[i] = math.degrees(theta_rad)
        phis[i] = math.degrees(phi_rad)
        rs[i] = float(np.clip(-t[2] / ref_depth, -0.5, 0.5))

    return thetas, phis, rs


def align_disparity_to_colmap_depth(
    raw_disp: torch.Tensor,
    sparse_obs: list[np.ndarray] | None,
    orig_w: int,
    orig_h: int,
    *,
    min_points: int = 30,
    min_depth: float = 0.05,
    max_depth: float = 500.0,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Align DepthCrafter normalized disparity [N,1,H,W] in [0,1] to COLMAP metric/world depth.

    Fits a single global affine model in inverse-depth (disparity) space:
        1 / Z_colmap ~= a * raw_disp + b   (a > 0)
    using IRLS (Huber-like robust weighting) so temporal consistency is preserved.
    """
    if raw_disp.ndim != 4 or raw_disp.shape[1] != 1:
        raise ValueError(f"Expected raw_disp [N,1,H,W], got {tuple(raw_disp.shape)}")

    n, _, h, w = raw_disp.shape
    disp_np = raw_disp[:, 0].detach().cpu().numpy().astype(np.float64)

    if not sparse_obs or len(sparse_obs) != n:
        log.warning(
            "Sparse COLMAP 3D points unavailable (len=%s vs N=%d); falling back to default depth scaling.",
            0 if not sparse_obs else len(sparse_obs),
            n,
        )
        fallback = 10000.0 / np.maximum(disp_np * 3900.0, 1e-5)
        fallback = np.clip(fallback, min_depth, max_depth).astype(np.float32)
        return (
            torch.from_numpy(fallback).unsqueeze(1).to(raw_disp.device),
            {"aligned": False, "reason": "no_sparse_obs"},
        )

    sx = float(w) / float(orig_w)
    sy = float(h) / float(orig_h)

    d_samples: list[np.ndarray] = []
    invz_samples: list[np.ndarray] = []

    for i in range(n):
        obs = sparse_obs[i]
        if obs is None or len(obs) == 0:
            continue
        u = np.clip(np.round(obs[:, 0] * sx).astype(np.int64), 0, w - 1)
        v = np.clip(np.round(obs[:, 1] * sy).astype(np.int64), 0, h - 1)
        z = obs[:, 2].astype(np.float64)
        valid = np.isfinite(z) & (z > 1e-3)
        if not np.any(valid):
            continue
        d_val = disp_np[i, v[valid], u[valid]]
        invz = 1.0 / z[valid]
        d_samples.append(d_val)
        invz_samples.append(invz)

    if not d_samples:
        fallback = 10000.0 / np.maximum(disp_np * 3900.0, 1e-5)
        fallback = np.clip(fallback, min_depth, max_depth).astype(np.float32)
        return (
            torch.from_numpy(fallback).unsqueeze(1).to(raw_disp.device),
            {"aligned": False, "reason": "zero_valid_samples"},
        )

    x = np.concatenate(d_samples, axis=0)
    y = np.concatenate(invz_samples, axis=0)

    # Trim extreme 2% inverse-depth outliers before IRLS
    lo, hi = np.percentile(y, [2.0, 98.0])
    keep = (y >= lo) & (y <= hi)
    if np.sum(keep) >= min_points:
        x = x[keep]
        y = y[keep]

    if x.size < min_points or float(np.std(x)) < 1e-6:
        med_invz = float(np.median(y))
        med_d = max(float(np.median(x)), 1e-3)
        a, b = med_invz / med_d, 0.0
    else:
        A = np.stack([x, np.ones_like(x)], axis=1)
        weights = np.ones_like(x)
        a, b = 1.0, 0.0
        for _ in range(8):
            Aw = A * weights[:, None]
            yw = y * weights
            sol, _, _, _ = np.linalg.lstsq(Aw, yw, rcond=None)
            a, b = float(sol[0]), float(sol[1])
            resid = np.abs(y - (a * x + b))
            mad = float(np.median(resid)) * 1.4826
            delta = max(1.5 * mad, 1e-5)
            weights = np.where(resid <= delta, 1.0, delta / np.maximum(resid, 1e-8))

        if a <= 1e-8:
            # Enforce positive slope: closer points have larger disparity.
            med_invz = float(np.median(y))
            med_d = max(float(np.median(x)), 1e-3)
            a, b = med_invz / med_d, 0.0

    pred_invz = a * disp_np + b
    min_invz = max(1.0 / float(max_depth), float(np.percentile(y, 1.0)) * 0.25)
    aligned = 1.0 / np.maximum(pred_invz, min_invz)
    aligned = np.clip(aligned, min_depth, max_depth).astype(np.float32)

    z_gt = 1.0 / y
    z_pred = 1.0 / np.maximum(a * x + b, min_invz)
    rel_err = np.abs(z_pred - z_gt) / np.maximum(z_gt, 1e-6)
    stats = {
        "aligned": True,
        "num_points": int(x.size),
        "scale_a": float(a),
        "shift_b": float(b),
        "median_rel_depth_error": float(np.median(rel_err)),
        "p90_rel_depth_error": float(np.percentile(rel_err, 90.0)),
        "median_colmap_depth": float(np.median(z_gt)),
        "aligned_depth_min": float(aligned.min()),
        "aligned_depth_median": float(np.median(aligned)),
        "aligned_depth_max": float(aligned.max()),
    }
    log.info(
        "Depth alignment: pts=%d, a=%.5f, b=%.5f, median_rel_err=%.3f, median_Z=%.3f",
        stats["num_points"],
        stats["scale_a"],
        stats["shift_b"],
        stats["median_rel_depth_error"],
        stats["median_colmap_depth"],
    )
    return torch.from_numpy(aligned).unsqueeze(1).to(raw_disp.device), stats


def export_for_trajectorycrafter(
    *,
    out_dir: str | Path,
    scene: ColmapScene,
    c2w_stable: np.ndarray,
    image_dir: str | Path | None,
    sparse_dir: str | Path | None,
    losses: list[dict[str, float]],
    config_obj: Any,
    metadata: dict[str, Any] | None = None,
    tc_width: int = 1024,
    tc_height: int = 576,
    save_plots: bool = True,
    fg_mask_dir: str | Path | None = None,
    fg_instance_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Export stabilized trajectory in all formats needed by TrajectoryCrafter.

    Produces:
      1. `stable_poses.json`: StabiGS-compatible `stabigs_trajectory_v1` JSON.
      2. `trajectorycrafter_poses.pt`: Direct PyTorch bundle with `pose_s` (w2c_src),
         `pose_t` (w2c_stable 6-DoF), `pose_t_rot_only` (w2c pure-rotation),
         `K` (scaled to tc_width x tc_height), `K_orig`, `c2w_src`, `c2w_stable`,
         `sparse_obs`, `image_names`, and source paths.
      3. `traj_approx.txt`: Approximate 3-line (theta / phi / r) file compatible with
         unmodified `TrajectoryCrafter/inference.py --camera traj --traj_txt`.
      4. `metrics.json`: Quantitative stabilization metrics.
      5. `trajectory_diagnostics.png` (optional, if matplotlib is installed).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    c2w_src = np.asarray(scene.c2w, dtype=np.float32)
    c2w_stab = np.asarray(c2w_stable, dtype=np.float32)
    c2w_rot_only = build_rotation_only_c2w(c2w_src, c2w_stab)

    pose_s = invert_transform(torch.from_numpy(c2w_src)).numpy().astype(np.float32)
    pose_t = invert_transform(torch.from_numpy(c2w_stab)).numpy().astype(np.float32)
    pose_t_rot_only = (
        invert_transform(torch.from_numpy(c2w_rot_only)).numpy().astype(np.float32)
    )

    K_orig = np.asarray(scene.Ks, dtype=np.float32)
    K_tc = scale_K(
        scene.Ks, scene.width, scene.height, int(tc_width), int(tc_height)
    ).astype(np.float32)

    diag_obj = trajectory_diagnostics(
        torch.from_numpy(c2w_src), torch.from_numpy(c2w_stab)
    )
    diag = diag_obj.as_dict()
    in_t_acc = max(float(diag["input_translation_acceleration"]), 1e-12)
    in_r_acc = max(float(diag["input_angular_acceleration"]), 1e-12)
    diag["position_accel_reduction_ratio"] = 1.0 - float(
        diag["output_translation_acceleration"]
    ) / in_t_acc
    diag["rotation_accel_reduction_ratio"] = 1.0 - float(
        diag["output_angular_acceleration"]
    ) / in_r_acc

    # 1. stable_poses.json (StabiGS v1 format)
    json_path = out_dir / "stable_poses.json"
    from .config import asdict_nested

    payload = {
        "format": "stabigs_trajectory_v1",
        "width": int(scene.width),
        "height": int(scene.height),
        "image_names": list(scene.image_names),
        "Ks": np.asarray(scene.Ks, dtype=float).tolist(),
        "c2w": c2w_stab.astype(float).tolist(),
        "c2w_src": c2w_src.astype(float).tolist(),
        "losses": losses,
        "config": asdict_nested(config_obj),
        "metadata": metadata or {},
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # 2. trajectorycrafter_poses.pt (exact 6-DoF & rotation-only bundle)
    pt_path = out_dir / "trajectorycrafter_poses.pt"
    ref_depth = 1.0
    if scene.sparse_obs:
        all_z = [obs[:, 2] for obs in scene.sparse_obs if len(obs) > 0]
        if all_z:
            ref_depth = float(np.median(np.concatenate(all_z, axis=0)))

    bundle = {
        "format": "trajectorycrafter_stabilized_v1",
        "pose_s": torch.from_numpy(pose_s),  # [N, 4, 4] w2c_src
        "pose_t": torch.from_numpy(pose_t),  # [N, 4, 4] w2c_stable (6-DoF)
        "pose_t_rot_only": torch.from_numpy(pose_t_rot_only),  # [N, 4, 4] pure rotation
        "c2w_src": torch.from_numpy(c2w_src),
        "c2w_stable": torch.from_numpy(c2w_stab),
        "c2w_stable_rot_only": torch.from_numpy(c2w_rot_only),
        "K": torch.from_numpy(K_tc),  # [N, 3, 3] scaled to tc_width x tc_height
        "K_orig": torch.from_numpy(K_orig),  # [N, 3, 3] original COLMAP resolution
        "width": int(scene.width),
        "height": int(scene.height),
        "tc_width": int(tc_width),
        "tc_height": int(tc_height),
        "image_names": list(scene.image_names),
        "image_dir": str(Path(image_dir).resolve()) if image_dir is not None else None,
        "sparse_dir": str(Path(sparse_dir).resolve()) if sparse_dir is not None else None,
        "fg_mask_dir": str(Path(fg_mask_dir).resolve()) if fg_mask_dir is not None else None,
        "fg_instance_dir": (
            str(Path(fg_instance_dir).resolve()) if fg_instance_dir is not None else None
        ),
        "sparse_obs": scene.sparse_obs,
        "ref_depth": float(ref_depth),
        "diagnostics": diag,
        "metadata": metadata or {},
    }
    torch.save(bundle, pt_path)

    # 3. traj_approx.txt (native TrajectoryCrafter 3-line txt approximation)
    txt_path = out_dir / "traj_approx.txt"
    thetas, phis, rs = _decompose_relative_to_approx_traj(
        pose_s, pose_t, ref_depth=ref_depth
    )
    txt_lines = [
        " ".join(f"{v:.4f}" for v in thetas),
        " ".join(f"{v:.4f}" for v in phis),
        " ".join(f"{v:.5f}" for v in rs),
    ]
    txt_path.write_text("\n".join(txt_lines) + "\n", encoding="utf-8")

    # 4. metrics.json
    metrics_path = out_dir / "metrics.json"
    metrics_payload = {
        "num_frames": int(c2w_src.shape[0]),
        "width": int(scene.width),
        "height": int(scene.height),
        "tc_width": int(tc_width),
        "tc_height": int(tc_height),
        "ref_depth_median": float(ref_depth),
        "diagnostics": diag,
        "approx_traj_ranges": {
            "theta_deg_min_max": [float(thetas.min()), float(thetas.max())],
            "phi_deg_min_max": [float(phis.min()), float(phis.max())],
            "r_ratio_min_max": [float(rs.min()), float(rs.max())],
        },
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    outputs = {
        "stable_poses_json": json_path,
        "trajectorycrafter_pt": pt_path,
        "traj_approx_txt": txt_path,
        "metrics_json": metrics_path,
    }

    # 5. Optional diagnostic plot
    if save_plots:
        plot_path = _save_diagnostic_plot(
            out_dir / "trajectory_diagnostics.png", c2w_src, c2w_stab
        )
        if plot_path is not None:
            outputs["diagnostics_plot"] = plot_path

    return outputs


def _save_diagnostic_plot(
    path: Path,
    c2w_src: np.ndarray,
    c2w_stab: np.ndarray,
) -> Path | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        log.info("matplotlib not available; skipping diagnostic plot.")
        return None

    n = c2w_src.shape[0]
    t_src = c2w_src[:, :3, 3]
    t_stab = c2w_stab[:, :3, 3]
    frames = np.arange(n)

    def _ang_steps(c2w: np.ndarray) -> np.ndarray:
        if c2w.shape[0] < 2:
            return np.zeros(0)
        R = c2w[:, :3, :3]
        rel = np.transpose(R[:-1], (0, 2, 1)) @ R[1:]
        tr = rel[:, 0, 0] + rel[:, 1, 1] + rel[:, 2, 2]
        cos_a = np.clip((tr - 1.0) * 0.5, -1.0, 1.0)
        return np.degrees(np.arccos(cos_a))

    pos_step_src = np.linalg.norm(t_src[1:] - t_src[:-1], axis=-1) if n > 1 else np.zeros(0)
    pos_step_stab = np.linalg.norm(t_stab[1:] - t_stab[:-1], axis=-1) if n > 1 else np.zeros(0)
    ang_src = _ang_steps(c2w_src)
    ang_stab = _ang_steps(c2w_stab)

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    axes[0, 0].plot(frames, t_src[:, 0], alpha=0.5, label="src X")
    axes[0, 0].plot(frames, t_stab[:, 0], linewidth=2, label="stab X")
    axes[0, 0].plot(frames, t_src[:, 1], alpha=0.5, label="src Y")
    axes[0, 0].plot(frames, t_stab[:, 1], linewidth=2, label="stab Y")
    axes[0, 0].set_title("Camera Center X / Y")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(frames, t_src[:, 2], alpha=0.5, label="src Z")
    axes[0, 1].plot(frames, t_stab[:, 2], linewidth=2, label="stab Z")
    axes[0, 1].set_title("Camera Center Z")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(True, alpha=0.3)

    if n > 1:
        axes[1, 0].plot(frames[1:], pos_step_src, alpha=0.6, label="src")
        axes[1, 0].plot(frames[1:], pos_step_stab, linewidth=2, label="stabilized")
    axes[1, 0].set_title("Per-Frame Translation Step")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(True, alpha=0.3)

    if n > 1:
        axes[1, 1].plot(frames[1:], ang_src, alpha=0.6, label="src")
        axes[1, 1].plot(frames[1:], ang_stab, linewidth=2, label="stabilized")
    axes[1, 1].set_title("Per-Frame Angular Step (deg/frame)")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
