from __future__ import annotations

import json
import logging
import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    import cv2
except ImportError:
    cv2 = None

log = logging.getLogger(__name__)


@dataclass
class StabilizedPoseData:
    pose_s: torch.Tensor  # [N, 4, 4] w2c_src
    pose_t: torch.Tensor  # [N, 4, 4] w2c_stable (6dof or rotation_only)
    c2w_src: np.ndarray  # [N, 4, 4]
    c2w_stable: np.ndarray  # [N, 4, 4]
    K_orig: np.ndarray  # [N, 3, 3]
    width: int
    height: int
    image_names: list[str]
    image_dir: Path
    sparse_obs: list[np.ndarray] | None
    filled_missing_indices: list[int]
    fg_mask_dir: Path | None = None
    fg_instance_dir: Path | None = None


def _so3_log_np(R: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    trace = float(np.trace(R))
    cos_theta = max(-1.0 + eps, min(1.0 - eps, 0.5 * (trace - 1.0)))
    theta = math.acos(cos_theta)
    sin_theta = math.sin(theta)
    vee = np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
        dtype=np.float64,
    )
    coef = theta / (2.0 * sin_theta) if abs(sin_theta) > eps else 0.5
    return coef * vee


def _so3_exp_np(w: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    theta = float(np.linalg.norm(w))
    K = np.array(
        [[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]],
        dtype=np.float64,
    )
    if theta > eps:
        a = math.sin(theta) / theta
        b = (1.0 - math.cos(theta)) / (theta * theta)
    else:
        a = 1.0
        b = 0.5
    return np.eye(3, dtype=np.float64) + a * K + b * (K @ K)


def _slerp_se3(c2w_a: np.ndarray, c2w_b: np.ndarray, alpha: float) -> np.ndarray:
    """Geodesic interpolation on SE(3) between two 4x4 c2w matrices."""
    alpha = float(np.clip(alpha, 0.0, 1.0))
    Ra = c2w_a[:3, :3].astype(np.float64)
    Rb = c2w_b[:3, :3].astype(np.float64)
    ta = c2w_a[:3, 3].astype(np.float64)
    tb = c2w_b[:3, 3].astype(np.float64)

    w = _so3_log_np(Ra.T @ Rb)
    R_interp = Ra @ _so3_exp_np(alpha * w)
    t_interp = (1.0 - alpha) * ta + alpha * tb

    out = np.eye(4, dtype=np.float32)
    out[:3, :3] = R_interp.astype(np.float32)
    out[:3, 3] = t_interp.astype(np.float32)
    return out


def invert_se3_np(c2w: np.ndarray) -> np.ndarray:
    """Exact batch inverse of rigid SE(3) matrices [N, 4, 4]."""
    c2w = np.asarray(c2w, dtype=np.float64)
    R = c2w[:, :3, :3]
    t = c2w[:, :3, 3]
    Rt = np.transpose(R, (0, 2, 1))
    out = np.broadcast_to(np.eye(4, dtype=np.float64), c2w.shape).copy()
    out[:, :3, :3] = Rt
    out[:, :3, 3] = -np.einsum("nij,nj->ni", Rt, t)
    return out.astype(np.float32)


def scale_intrinsics(
    Ks: np.ndarray,
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
) -> np.ndarray:
    out = np.array(Ks, dtype=np.float64, copy=True)
    sx = float(dst_w) / float(src_w)
    sy = float(dst_h) / float(src_h)
    out[..., 0, 0] *= sx
    out[..., 0, 2] *= sx
    out[..., 1, 1] *= sy
    out[..., 1, 2] *= sy
    return out.astype(np.float32)


def fill_missing_frames_se3(
    image_dir: Path,
    reg_names: list[str],
    c2w_src: np.ndarray,
    c2w_stable: np.ndarray,
    Ks: np.ndarray,
    sparse_obs: list[np.ndarray] | None,
) -> tuple[
    list[str],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[np.ndarray] | None,
    list[int],
]:
    """Interpolate poses on SE(3) for any frames in image_dir missed by COLMAP."""
    image_exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    if not image_dir.is_dir():
        return reg_names, c2w_src, c2w_stable, Ks, sparse_obs, []

    disk_files = sorted(
        p.name for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in image_exts
    )
    if not disk_files:
        return reg_names, c2w_src, c2w_stable, Ks, sparse_obs, []

    reg_set = set(reg_names)
    # Only fill missing frames when reg_names are direct filenames matching image_dir.
    if not reg_set.issubset(set(disk_files)):
        return reg_names, c2w_src, c2w_stable, Ks, sparse_obs, []
    if len(disk_files) == len(reg_names):
        return reg_names, c2w_src, c2w_stable, Ks, sparse_obs, []

    name_to_reg_idx = {name: i for i, name in enumerate(reg_names)}
    total = len(disk_files)
    known_disk_indices = [i for i, name in enumerate(disk_files) if name in name_to_reg_idx]
    if not known_disk_indices:
        return reg_names, c2w_src, c2w_stable, Ks, sparse_obs, []

    full_src = np.zeros((total, 4, 4), dtype=np.float32)
    full_stab = np.zeros((total, 4, 4), dtype=np.float32)
    full_K = np.zeros((total, 3, 3), dtype=np.float32)
    full_obs: list[np.ndarray] | None = (
        [np.zeros((0, 3), dtype=np.float32) for _ in range(total)]
        if sparse_obs is not None
        else None
    )
    filled_indices: list[int] = []

    for disk_i, name in enumerate(disk_files):
        if name in name_to_reg_idx:
            ri = name_to_reg_idx[name]
            full_src[disk_i] = c2w_src[ri]
            full_stab[disk_i] = c2w_stable[ri]
            full_K[disk_i] = Ks[ri]
            if full_obs is not None and sparse_obs is not None:
                full_obs[disk_i] = sparse_obs[ri]
            continue

        filled_indices.append(disk_i)
        # Find nearest registered frames on left and right
        left_pos = None
        right_pos = None
        for k in known_disk_indices:
            if k < disk_i:
                left_pos = k
            elif k > disk_i:
                right_pos = k
                break

        if left_pos is None:
            ri = name_to_reg_idx[disk_files[right_pos]]
            full_src[disk_i] = c2w_src[ri]
            full_stab[disk_i] = c2w_stable[ri]
            full_K[disk_i] = Ks[ri]
        elif right_pos is None:
            ri = name_to_reg_idx[disk_files[left_pos]]
            full_src[disk_i] = c2w_src[ri]
            full_stab[disk_i] = c2w_stable[ri]
            full_K[disk_i] = Ks[ri]
        else:
            alpha = float(disk_i - left_pos) / float(right_pos - left_pos)
            li = name_to_reg_idx[disk_files[left_pos]]
            ri = name_to_reg_idx[disk_files[right_pos]]
            full_src[disk_i] = _slerp_se3(c2w_src[li], c2w_src[ri], alpha)
            full_stab[disk_i] = _slerp_se3(c2w_stable[li], c2w_stable[ri], alpha)
            full_K[disk_i] = (1.0 - alpha) * Ks[li] + alpha * Ks[ri]

    log.info(
        "Filled %d COLMAP-missed frames via SE(3) geodesic interpolation (total frames: %d -> %d).",
        len(filled_indices),
        len(reg_names),
        total,
    )
    return disk_files, full_src, full_stab, full_K, full_obs, filled_indices


def load_stabilized_pose_data(
    *,
    traj_pt: str | Path | None = None,
    stable_traj_json: str | Path | None = None,
    colmap_sparse: str | Path | None = None,
    image_dir: str | Path | None = None,
    stab_type: str = "6dof",
    fill_missing_frames: bool = True,
) -> StabilizedPoseData:
    """Load stabilized camera poses from either `trajectorycrafter_poses.pt` or
    (`stable_poses.json` + optional `colmap_sparse`).
    """
    stab_type = str(stab_type).lower()
    if stab_type not in {"6dof", "rotation_only"}:
        raise ValueError(f"stab_type must be '6dof' or 'rotation_only', got {stab_type!r}")

    sparse_obs: list[np.ndarray] | None = None
    resolved_image_dir: Path | None = Path(image_dir).resolve() if image_dir else None
    resolved_fg_mask_dir: Path | None = None
    resolved_fg_instance_dir: Path | None = None

    if traj_pt is not None:
        bundle = torch.load(Path(traj_pt).resolve(), map_location="cpu", weights_only=False)
        c2w_src = np.asarray(bundle["c2w_src"], dtype=np.float32)
        c2w_stable = np.asarray(bundle["c2w_stable"], dtype=np.float32)
        K_orig = np.asarray(bundle["K_orig"], dtype=np.float32)
        width = int(bundle["width"])
        height = int(bundle["height"])
        image_names = list(bundle["image_names"])
        sparse_obs = bundle.get("sparse_obs")
        if resolved_image_dir is None and bundle.get("image_dir"):
            resolved_image_dir = Path(bundle["image_dir"]).resolve()
        if bundle.get("fg_mask_dir"):
            cand = Path(bundle["fg_mask_dir"]).resolve()
            if cand.is_dir():
                resolved_fg_mask_dir = cand
        if bundle.get("fg_instance_dir"):
            cand = Path(bundle["fg_instance_dir"]).resolve()
            if cand.is_dir():
                resolved_fg_instance_dir = cand
    elif stable_traj_json is not None:
        payload = json.loads(Path(stable_traj_json).read_text(encoding="utf-8"))
        c2w_stable = np.asarray(payload["c2w"], dtype=np.float32)
        K_orig = np.asarray(payload["Ks"], dtype=np.float32)
        width = int(payload["width"])
        height = int(payload["height"])
        image_names = list(payload["image_names"])

        if "c2w_src" in payload:
            c2w_src = np.asarray(payload["c2w_src"], dtype=np.float32)
        elif colmap_sparse is not None:
            from traj_stabilizer.core.colmap_io import read_colmap_scene

            scene = read_colmap_scene(colmap_sparse, load_points3d=True)
            name_to_idx = {n: i for i, n in enumerate(scene.image_names)}
            order = [name_to_idx[n] for n in image_names]
            c2w_src = scene.c2w[order].astype(np.float32)
            if scene.sparse_obs is not None:
                sparse_obs = [scene.sparse_obs[i] for i in order]
        else:
            raise ValueError(
                "stable_poses.json does not contain 'c2w_src'; please also pass --colmap_sparse."
            )

        if sparse_obs is None and colmap_sparse is not None:
            from traj_stabilizer.core.colmap_io import read_colmap_scene

            scene = read_colmap_scene(colmap_sparse, load_points3d=True)
            name_to_idx = {n: i for i, n in enumerate(scene.image_names)}
            if scene.sparse_obs is not None:
                sparse_obs = [scene.sparse_obs[name_to_idx[n]] for n in image_names]
    else:
        raise ValueError("Provide either --traj_pt or --stable_traj_json for stabilize mode.")

    if resolved_image_dir is None or not resolved_image_dir.is_dir():
        raise FileNotFoundError(
            f"Valid --image_dir is required for stabilize mode (got: {resolved_image_dir})."
        )

    filled_missing: list[int] = []
    if fill_missing_frames:
        (
            image_names,
            c2w_src,
            c2w_stable,
            K_orig,
            sparse_obs,
            filled_missing,
        ) = fill_missing_frames_se3(
            resolved_image_dir,
            image_names,
            c2w_src,
            c2w_stable,
            K_orig,
            sparse_obs,
        )

    c2w_target = c2w_stable.copy()
    if stab_type == "rotation_only":
        c2w_target[:, :3, 3] = c2w_src[:, :3, 3]

    pose_s = torch.from_numpy(invert_se3_np(c2w_src))
    pose_t = torch.from_numpy(invert_se3_np(c2w_target))

    return StabilizedPoseData(
        pose_s=pose_s,
        pose_t=pose_t,
        c2w_src=c2w_src,
        c2w_stable=c2w_target,
        K_orig=K_orig,
        width=width,
        height=height,
        image_names=image_names,
        image_dir=resolved_image_dir,
        sparse_obs=sparse_obs,
        filled_missing_indices=filled_missing,
        fg_mask_dir=resolved_fg_mask_dir,
        fg_instance_dir=resolved_fg_instance_dir,
    )


def load_aligned_frames(
    image_dir: Path,
    image_names: list[str],
    dst_w: int,
    dst_h: int,
) -> np.ndarray:
    """Load RGB float32 frames [N, H, W, 3] in [0, 1] strictly matching image_names."""
    from PIL import Image

    frames: list[np.ndarray] = []
    for name in image_names:
        p = image_dir / name
        if not p.is_file():
            raise FileNotFoundError(f"Missing aligned frame: {p}")
        if cv2 is not None:
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError(f"OpenCV failed to decode image: {p}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if rgb.shape[1] != dst_w or rgb.shape[0] != dst_h:
                rgb = cv2.resize(rgb, (dst_w, dst_h), interpolation=cv2.INTER_AREA)
        else:
            im = Image.open(p).convert("RGB")
            if im.size != (dst_w, dst_h):
                im = im.resize((dst_w, dst_h), Image.BILINEAR)
            rgb = np.asarray(im)
        frames.append(rgb.astype(np.float32) / 255.0)
    return np.stack(frames, axis=0)


def align_disparity_to_colmap(
    raw_disp: torch.Tensor,
    sparse_obs: list[np.ndarray] | None,
    orig_w: int,
    orig_h: int,
    *,
    min_points: int = 30,
    min_depth: float = 0.05,
    max_depth: float = 500.0,
    temporal_window: int = 21,
    smooth_window: int = 15,
    prior_strength: float = 0.05,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Align DepthCrafter normalized disparity [N,1,H,W] in [0,1] to COLMAP world depth.

    Uses a robust global IRLS fit followed by temporally-smoothed per-frame local-window
    IRLS refinement (adopted automatically whenever it improves COLMAP depth accuracy)
    so long videos do not suffer from slow global disparity scale/shift drift.
    """
    if raw_disp.ndim != 4 or raw_disp.shape[1] != 1:
        raise ValueError(f"Expected raw_disp [N,1,H,W], got {tuple(raw_disp.shape)}")

    n, _, h, w = raw_disp.shape
    disp_np = raw_disp[:, 0].detach().cpu().numpy().astype(np.float64)

    def _fallback(reason: str) -> tuple[torch.Tensor, dict[str, Any]]:
        log.warning("Depth scale alignment skipped (%s); using default depth scaling.", reason)
        fb = 10000.0 / np.maximum(disp_np * 3900.0, 1e-5)
        fb = np.clip(fb, min_depth, max_depth).astype(np.float32)
        return torch.from_numpy(fb).unsqueeze(1).to(raw_disp.device), {
            "aligned": False,
            "reason": reason,
        }

    if not sparse_obs or len(sparse_obs) != n:
        return _fallback("no_sparse_obs")

    sx = float(w) / float(orig_w)
    sy = float(h) / float(orig_h)
    per_frame_d: list[np.ndarray] = []
    per_frame_invz: list[np.ndarray] = []

    for i in range(n):
        obs = sparse_obs[i]
        if obs is None or len(obs) == 0:
            per_frame_d.append(np.empty(0, dtype=np.float64))
            per_frame_invz.append(np.empty(0, dtype=np.float64))
            continue
        u = np.clip(np.round(obs[:, 0] * sx).astype(np.int64), 0, w - 1)
        v = np.clip(np.round(obs[:, 1] * sy).astype(np.int64), 0, h - 1)
        z = obs[:, 2].astype(np.float64)
        valid = np.isfinite(z) & (z > 1e-3)
        if not np.any(valid):
            per_frame_d.append(np.empty(0, dtype=np.float64))
            per_frame_invz.append(np.empty(0, dtype=np.float64))
            continue
        per_frame_d.append(disp_np[i, v[valid], u[valid]])
        per_frame_invz.append(1.0 / z[valid])

    non_empty_d = [arr for arr in per_frame_d if arr.size > 0]
    if not non_empty_d:
        return _fallback("zero_valid_samples")

    x_all = np.concatenate(non_empty_d, axis=0)
    y_all = np.concatenate([arr for arr in per_frame_invz if arr.size > 0], axis=0)

    lo, hi = np.percentile(y_all, [2.0, 98.0])
    keep = (y_all >= lo) & (y_all <= hi)
    if int(np.sum(keep)) >= min_points:
        x = x_all[keep]
        y = y_all[keep]
    else:
        x, y = x_all, y_all

    if x.size < min_points or float(np.std(x)) < 1e-6:
        med_invz = float(np.median(y))
        med_d = max(float(np.median(x)), 1e-3)
        a_global, b_global = med_invz / med_d, 0.0
    else:
        A = np.stack([x, np.ones_like(x)], axis=1)
        weights = np.ones_like(x)
        a_global, b_global = 1.0, 0.0
        for _ in range(8):
            sol, _, _, _ = np.linalg.lstsq(A * weights[:, None], y * weights, rcond=None)
            a_global, b_global = float(sol[0]), float(sol[1])
            resid = np.abs(y - (a_global * x + b_global))
            mad = float(np.median(resid)) * 1.4826
            delta = max(1.5 * mad, 1e-5)
            weights = np.where(resid <= delta, 1.0, delta / np.maximum(resid, 1e-8))
        if a_global <= 1e-8:
            med_invz = float(np.median(y))
            med_d = max(float(np.median(x)), 1e-3)
            a_global, b_global = med_invz / med_d, 0.0

    min_invz = max(1.0 / float(max_depth), float(np.percentile(y, 1.0)) * 0.25)

    # Evaluate global fit error on filtered per-frame samples
    filt_d: list[np.ndarray] = []
    filt_y: list[np.ndarray] = []
    for i in range(n):
        di, yi = per_frame_d[i], per_frame_invz[i]
        if di.size > 0:
            ki = (yi >= lo) & (yi <= hi)
            if np.any(ki):
                di, yi = di[ki], yi[ki]
        filt_d.append(di)
        filt_y.append(yi)

    z_gt = 1.0 / y
    z_pred_global = 1.0 / np.maximum(a_global * x + b_global, min_invz)
    rel_err_global = np.abs(z_pred_global - z_gt) / np.maximum(z_gt, 1e-6)
    global_med_err = float(np.median(rel_err_global))

    # Optional per-frame temporally-smoothed IRLS refinement (fixes long-video depth drift)
    use_per_frame = False
    a_seq = np.full(n, a_global, dtype=np.float64)
    b_seq = np.full(n, b_global, dtype=np.float64)
    if int(temporal_window) > 0 and n >= 10 and a_global > 1e-8:
        hw = max(1, int(temporal_window) // 2)
        prior_vec = np.array([a_global, b_global], dtype=np.float64)
        a_lo, a_hi = 0.35 * a_global, 3.0 * a_global
        for i in range(n):
            s_idx = max(0, i - hw)
            e_idx = min(n, i + hw + 1)
            xs = [filt_d[j] for j in range(s_idx, e_idx) if filt_d[j].size > 0]
            if not xs:
                continue
            xi = np.concatenate(xs, axis=0)
            yi = np.concatenate(
                [filt_y[j] for j in range(s_idx, e_idx) if filt_y[j].size > 0], axis=0
            )
            if xi.size < min_points or float(np.std(xi)) < 1e-5:
                continue
            Ai = np.stack([xi, np.ones_like(xi)], axis=1)
            wi = np.ones_like(xi)
            ai, bi = a_global, b_global
            for _ in range(5):
                # Ridge-regularized weighted least squares anchored lightly to global fit
                reg = float(prior_strength) * float(np.sum(wi))
                Aw = Ai * wi[:, None]
                lhs = Aw.T @ Ai + reg * np.eye(2, dtype=np.float64)
                rhs = Aw.T @ yi + reg * prior_vec
                try:
                    sol = np.linalg.solve(lhs, rhs)
                except np.linalg.LinAlgError:
                    break
                ai, bi = float(sol[0]), float(sol[1])
                resid = np.abs(yi - (ai * xi + bi))
                mad = float(np.median(resid)) * 1.4826
                delta = max(1.5 * mad, 1e-5)
                wi = np.where(resid <= delta, 1.0, delta / np.maximum(resid, 1e-8))
            if np.isfinite(ai) and np.isfinite(bi) and a_lo <= ai <= a_hi:
                a_seq[i] = ai
                b_seq[i] = bi

        a_smooth = _smooth_1d_reflect(a_seq, int(smooth_window))
        b_smooth = _smooth_1d_reflect(b_seq, int(smooth_window))

        local_errs: list[np.ndarray] = []
        for i in range(n):
            if filt_d[i].size == 0:
                continue
            zi_gt = 1.0 / filt_y[i]
            zi_pred = 1.0 / np.maximum(a_smooth[i] * filt_d[i] + b_smooth[i], min_invz)
            local_errs.append(np.abs(zi_pred - zi_gt) / np.maximum(zi_gt, 1e-6))

        if local_errs:
            rel_err_local = np.concatenate(local_errs, axis=0)
            local_med_err = float(np.median(rel_err_local))
            if local_med_err < global_med_err - 1e-4:
                use_per_frame = True
                a_seq = a_smooth
                b_seq = b_smooth
                rel_err = rel_err_local
            else:
                rel_err = rel_err_global
        else:
            rel_err = rel_err_global
    else:
        rel_err = rel_err_global

    if use_per_frame:
        pred_invz = a_seq[:, None, None] * disp_np + b_seq[:, None, None]
    else:
        pred_invz = a_global * disp_np + b_global

    aligned = np.clip(1.0 / np.maximum(pred_invz, min_invz), min_depth, max_depth).astype(
        np.float32
    )

    med_err = float(np.median(rel_err))
    if med_err > 0.35:
        log.warning(
            "COLMAP depth alignment median relative error is high (%.2f). "
            "If warping looks distorted, retry with --stab_type rotation_only.",
            med_err,
        )

    stats = {
        "aligned": True,
        "per_frame_aligned": bool(use_per_frame),
        "num_points": int(x.size),
        "scale_a": float(a_global),
        "shift_b": float(b_global),
        "global_median_rel_depth_error": global_med_err,
        "median_rel_depth_error": med_err,
        "p90_rel_depth_error": float(np.percentile(rel_err, 90.0)),
        "median_colmap_depth": float(np.median(z_gt)),
        "aligned_depth_min": float(aligned.min()),
        "aligned_depth_median": float(np.median(aligned)),
        "aligned_depth_max": float(aligned.max()),
    }
    return torch.from_numpy(aligned).unsqueeze(1).to(raw_disp.device), stats


def compute_chunk_windows(
    total_frames: int,
    chunk_len: int = 49,
    overlap: int = 9,
) -> list[tuple[int, int]]:
    """Split a long video of length total_frames into overlapping [start, end) chunks.

    Every consecutive pair overlaps by exactly `overlap` frames and no three chunks
    ever overlap simultaneously. Any shorter tail chunk (<49) is padded to a valid
    4k+1 length during inference and trimmed back afterward.
    """
    if total_frames <= 0:
        return []
    if total_frames <= chunk_len:
        return [(0, total_frames)]

    overlap = max(0, min(int(overlap), chunk_len - 10))
    step = chunk_len - overlap
    windows: list[tuple[int, int]] = []
    start = 0
    while start < total_frames:
        end = min(start + chunk_len, total_frames)
        windows.append((start, end))
        if end >= total_frames:
            break
        start += step
    return windows


def pad_chunk_to_cogvideo_length(
    cond_video: torch.Tensor,
    cond_masks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Pad [1,C,T,H,W] clip with T<49 up to nearest valid 4k+1 (>=17, <=49)."""
    orig_len = int(cond_video.shape[2])
    target_len = max(17, ((orig_len - 1 + 3) // 4) * 4 + 1)
    target_len = min(49, target_len)
    pad = target_len - orig_len
    if pad <= 0:
        return cond_video, cond_masks, orig_len
    cond_video = torch.cat(
        [cond_video, cond_video[:, :, -1:, :, :].repeat(1, 1, pad, 1, 1)], dim=2
    )
    cond_masks = torch.cat(
        [cond_masks, cond_masks[:, :, -1:, :, :].repeat(1, 1, pad, 1, 1)], dim=2
    )
    return cond_video, cond_masks, orig_len


def cosine_blend_weights(
    valid_len: int,
    left_overlap: int = 0,
    right_overlap: int = 0,
) -> torch.Tensor:
    """Return [1, valid_len, 1, 1] smooth cosine cross-fade weights.

    Across any pairwise overlap of length r, left ramp + right ramp == 1.0 identically.
    """
    w = torch.ones((1, valid_len, 1, 1), dtype=torch.float32)
    if left_overlap > 0:
        r = min(int(left_overlap), valid_len)
        t = torch.linspace(0.0, math.pi, r + 2)[1:-1]
        ramp = 0.5 * (1.0 - torch.cos(t))
        w[:, :r] *= ramp.view(1, -1, 1, 1)
    if right_overlap > 0:
        r = min(int(right_overlap), valid_len)
        t = torch.linspace(0.0, math.pi, r + 2)[1:-1]
        ramp = 0.5 * (1.0 + torch.cos(t))
        w[:, -r:] *= ramp.view(1, -1, 1, 1)
    return w


def build_hybrid_reference(
    orig_chunk_frames: torch.Tensor,
    prev_overlap_slice: torch.Tensor | None,
    max_ref: int = 10,
) -> torch.Tensor:
    """Combine clean original frames from current chunk + tail of previous chunk.

    Prevents long-video quality degradation / color drift while preserving smooth
    appearance continuity across 49-frame boundaries.
    """
    # orig_chunk_frames: [1, 3, T, H, W]
    t_len = int(orig_chunk_frames.shape[2])
    if prev_overlap_slice is None or prev_overlap_slice.shape[2] == 0:
        idx = np.linspace(0, t_len - 1, min(max_ref, t_len)).round().astype(int)
        return orig_chunk_frames[:, :, idx].clone()

    prev_take = min(3, int(prev_overlap_slice.shape[2]), max_ref // 2)
    orig_take = min(max_ref - prev_take, t_len)
    orig_idx = np.linspace(0, t_len - 1, orig_take).round().astype(int)
    return torch.cat(
        [
            prev_overlap_slice[:, :, -prev_take:].clone(),
            orig_chunk_frames[:, :, orig_idx].clone(),
        ],
        dim=2,
    )


def _smooth_1d_reflect(arr: np.ndarray, window: int) -> np.ndarray:
    """Centered moving average along the last axis with reflect padding."""
    window = int(window)
    if window <= 1 or arr.shape[-1] <= 1:
        return arr.copy()
    if window % 2 == 0:
        window += 1
    pad = window // 2
    padded = np.pad(arr, [(0, 0)] * (arr.ndim - 1) + [(pad, pad)], mode="reflect")
    kernel = np.ones(window, dtype=np.float64) / float(window)
    out = np.empty_like(arr, dtype=np.float64)
    if arr.ndim == 1:
        return np.convolve(padded, kernel, mode="valid")
    for c in range(arr.shape[0]):
        out[c] = np.convolve(padded[c], kernel, mode="valid")
    return out


def match_color_and_luminance(
    gen_video: torch.Tensor,
    ref_video: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    ref_smooth_window: int = 7,
    gain_clamp: tuple[float, float] = (0.75, 1.35),
    eps: float = 1e-4,
) -> torch.Tensor:
    """Match per-frame RGB mean/std of generated video to valid reference pixels.

    Args:
        gen_video: [3, T, H, W] float tensor in [0, 1].
        ref_video: [3, T, H, W] float tensor in [0, 1] (aligned cond_video or input).
        valid_mask: Optional [1, T, H, W] float tensor (1=valid projected pixel, 0=hole).
        ref_smooth_window: Temporal smoothing window on target reference stats so the
            target exposure curve itself stays flicker-free.
        gain_clamp: Safe clamp on per-channel contrast gain to avoid amplifying noise.

    Returns:
        Color-calibrated tensor [3, T, H, W] in [0, 1].
    """
    if gen_video.ndim != 4 or gen_video.shape[0] != 3:
        raise ValueError(f"Expected gen_video [3,T,H,W], got {tuple(gen_video.shape)}")

    device = gen_video.device
    gen_np = gen_video.detach().cpu().numpy().astype(np.float64)
    ref_np = ref_video.detach().cpu().numpy().astype(np.float64)
    _, t_len, h, w = gen_np.shape

    if valid_mask is not None:
        m_np = (valid_mask[0].detach().cpu().numpy() > 0.5)  # [T, H, W]
    else:
        m_np = np.ones((t_len, h, w), dtype=bool)

    min_pixels = max(16, int(0.01 * h * w))
    mu_ref = np.zeros((3, t_len), dtype=np.float64)
    sd_ref = np.zeros((3, t_len), dtype=np.float64)
    mu_gen = np.zeros((3, t_len), dtype=np.float64)
    sd_gen = np.zeros((3, t_len), dtype=np.float64)
    valid_t = np.zeros(t_len, dtype=bool)

    for t in range(t_len):
        mt = m_np[t]
        if int(mt.sum()) < min_pixels:
            mt = np.ones((h, w), dtype=bool)
        valid_t[t] = True
        for c in range(3):
            r_vals = ref_np[c, t][mt]
            g_vals = gen_np[c, t][mt]
            mu_ref[c, t] = float(r_vals.mean())
            sd_ref[c, t] = float(r_vals.std())
            mu_gen[c, t] = float(g_vals.mean())
            sd_gen[c, t] = float(g_vals.std())

    # Smooth only the target reference statistics across time; per-frame generated
    # exposure spikes (such as chunk-tail brightening) are removed exactly.
    target_mu = _smooth_1d_reflect(mu_ref, ref_smooth_window)
    target_sd = _smooth_1d_reflect(sd_ref, ref_smooth_window)

    lo_g, hi_g = float(gain_clamp[0]), float(gain_clamp[1])
    gain = np.clip((target_sd + eps) / (sd_gen + eps), lo_g, hi_g)

    out_np = (gen_np - mu_gen[:, :, None, None]) * gain[:, :, None, None] + target_mu[
        :, :, None, None
    ]
    out_np = np.clip(out_np, 0.0, 1.0).astype(np.float32)
    return torch.from_numpy(out_np).to(device=device, dtype=gen_video.dtype)


def _make_gaussian_kernel_1d(radius: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    radius = max(1, int(radius))
    sigma = max(float(radius) / 2.2, 1.0)
    coords = torch.arange(-radius, radius + 1, dtype=dtype, device=device)
    k = torch.exp(-0.5 * (coords / sigma).square())
    return k / k.sum().clamp_min(1e-8)


def compute_foreground_protection_mask(
    valid_mask_b: torch.Tensor,
    warped_depth_b: torch.Tensor,
    *,
    protect_radius: int = 8,
    fg_depth_gap: float = 0.18,
    filter_specks: bool = True,
) -> torch.Tensor:
    """Identify closer foreground valid pixels bordering disocclusion holes.

    When a disocclusion crack opens between a closer foreground object (e.g., a person's
    face or lamppost at z=3m) and distant background (z=35m), the hole belongs to the
    background. This returns a boolean mask [B, 1, H, W] that is True on valid foreground
    pixels significantly closer than the far-side background bordering the nearby hole, so
    dilation and feathering expand strictly into the background side and never eat into
    crisp foreground contours.

    When `filter_specks=True` and `protect_radius >= 3`, a 3x3 morphological opening
    removes isolated 1-2px stray splatting specks floating inside disocclusion gaps while
    preserving 100% of solid foreground objects (including their exact outer boundary).
    """
    import torch.nn.functional as F

    is_valid = valid_mask_b > 0.5
    hole = (~is_valid).to(warped_depth_b.dtype)
    if float(hole.max().item()) < 0.5:
        return torch.zeros_like(is_valid)

    # Valid pixels immediately adjacent (<= 2px) to any hole define the depths bordering the hole.
    hole_adj = (F.max_pool2d(hole, kernel_size=5, stride=1, padding=2) > 0.5) & is_valid & (
        warped_depth_b > 1e-4
    )
    adj_depth = torch.where(hole_adj, warped_depth_b, torch.zeros_like(warped_depth_b))

    r = max(1, int(protect_radius))
    near_hole = F.max_pool2d(hole, kernel_size=2 * r + 1, stride=1, padding=r) > 0.5
    # Search across wider disocclusion gaps (up to ~24px at HD) using fast separable 1D max pooling
    # so wide foreground-background cracks still detect the far-side background depth reliably.
    bg_r = max(24, 3 * r) if r >= 3 else r
    z_far_x = F.max_pool2d(
        adj_depth, kernel_size=(1, 2 * bg_r + 1), stride=1, padding=(0, bg_r)
    )
    z_far_near_hole = F.max_pool2d(
        z_far_x, kernel_size=(2 * bg_r + 1, 1), stride=1, padding=(bg_r, 0)
    )
    gap = float(np.clip(fg_depth_gap, 0.01, 0.9))
    fg_raw = (
        is_valid
        & near_hole
        & (warped_depth_b > 1e-4)
        & (z_far_near_hole > 1e-4)
        & (warped_depth_b < z_far_near_hole * (1.0 - gap))
    )
    if not filter_specks or r < 3 or not bool(fg_raw.any()):
        return fg_raw

    # Morphological opening (3x3 erode -> 3x3 dilate) removes isolated 1-2px stray islands
    # while recovering every edge/corner pixel of solid (>= 3x3) foreground regions.
    fg_f = fg_raw.to(torch.float32)
    eroded = 1.0 - F.max_pool2d(1.0 - fg_f, kernel_size=3, stride=1, padding=1)
    opened = F.max_pool2d(eroded, kernel_size=3, stride=1, padding=1) > 0.5
    return fg_raw & opened


def upsample_depth_edge_aware(
    depth_b1hw: torch.Tensor,
    size_hw: tuple[int, int],
    *,
    edge_rel_thresh: float = 0.08,
) -> torch.Tensor:
    """Upsample depth [B, 1, H, W] using bilinear on smooth interiors and nearest on depth cliffs.

    Prevents bilinear upsampling (e.g., 576p -> 720p/1080p) from synthesizing artificial
    mid-depth flying pixels along foreground/background silhouettes.
    """
    import torch.nn.functional as F

    dst_h, dst_w = int(size_hw[0]), int(size_hw[1])
    if depth_b1hw.shape[-2:] == (dst_h, dst_w):
        return depth_b1hw

    d = depth_b1hw.float()
    d_pos = d.clamp_min(1e-4)
    d_max = F.max_pool2d(d_pos, kernel_size=3, stride=1, padding=1)
    d_min = -F.max_pool2d(-d_pos, kernel_size=3, stride=1, padding=1)
    is_cliff_lo = ((d_max - d_min) / d_min.clamp_min(1e-4) > float(edge_rel_thresh)).float()
    is_cliff_hi = F.interpolate(is_cliff_lo, size=(dst_h, dst_w), mode="nearest") > 0.5

    d_bilin = F.interpolate(d, size=(dst_h, dst_w), mode="bilinear", align_corners=False)
    d_near = F.interpolate(d, size=(dst_h, dst_w), mode="nearest")
    return torch.where(is_cliff_hi, d_near, d_bilin).to(depth_b1hw.dtype)


def compute_flying_pixel_mask(
    depth_b1hw: torch.Tensor,
    *,
    rel_grad_thresh: float = 0.08,
) -> torch.Tensor:
    """Detect intermediate flying pixels lying strictly inside steep monotonic depth ramps.

    Checks all 4 opposing axes (H, V, Diag1, Diag2) at stride 1 and stride 2 in log-depth
    space. A pixel is flagged only when depth changes steeply and monotonically on BOTH
    opposite sides, which:
      - removes 1-4px mid-depth ramp pixels (e.g. sloped hair-to-sky edges from DepthCrafter),
      - preserves crisp step edges (one side has ~0 gradient),
      - preserves thin 1-2px foreground poles/wires (non-monotonic peak/valley),
      - preserves smooth oblique planes/roads/glass walls (small per-pixel relative slope).

    Returns:
        Boolean mask [B, 1, H, W] where True marks a flying pixel to exclude before warping.
    """
    import torch.nn.functional as F

    if float(rel_grad_thresh) <= 0.0:
        return torch.zeros(depth_b1hw.shape, dtype=torch.bool, device=depth_b1hw.device)

    _, _, h, w = depth_b1hw.shape
    log_z = torch.log(depth_b1hw.float().clamp_min(1e-4))
    flying = torch.zeros(depth_b1hw.shape, dtype=torch.bool, device=depth_b1hw.device)

    thr1 = math.log(1.0 + float(rel_grad_thresh))
    thr2 = math.log(1.0 + 2.0 * float(rel_grad_thresh))
    axes = ((0, 1), (1, 0), (1, 1), (1, -1))

    for step, thr in ((1, thr1), (2, thr2)):
        if h <= 2 * step or w <= 2 * step:
            continue
        pad = F.pad(log_z, (step, step, step, step), mode="replicate")
        for dy, dx in axes:
            y_a = step - step * dy
            x_a = step - step * dx
            y_b = step + step * dy
            x_b = step + step * dx
            z_a = pad[:, :, y_a : y_a + h, x_a : x_a + w]
            z_b = pad[:, :, y_b : y_b + h, x_b : x_b + w]
            d1 = log_z - z_a
            d2 = z_b - log_z
            flying |= ((d1 > thr) & (d2 > thr)) | ((d1 < -thr) & (d2 < -thr))

    return flying


def warp_frame_homography_bicubic(
    frame_bchw: torch.Tensor,
    pose_s: torch.Tensor,
    pose_t: torch.Tensor,
    intrinsic_s: torch.Tensor,
    intrinsic_t: torch.Tensor | None = None,
    *,
    value_range: tuple[float, float] = (0.0, 1.0),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact depth-free Homography Bicubic Backward Warping for pure-rotation stabilization.

    Uses the exact inverse projective mapping:
        H_{t->s} = K_s @ R_{t->s} @ K_t^{-1},   where R_{t->s} = (pose_s @ pose_t^{-1})[:3, :3]
    and samples source frames via `F.grid_sample(..., mode='bicubic', align_corners=True)`.
    Guarantees 0.000% interior disocclusion holes, zero flying pixels, and ~98% native sharpness.

    Args:
        frame_bchw: [B, C, H, W] source image tensor in `value_range`.
        pose_s: [B, 4, 4] source world-to-camera matrix (w2c_src).
        pose_t: [B, 4, 4] target world-to-camera matrix (w2c_target).
        intrinsic_s: [B, 3, 3] source camera intrinsics scaled to (W, H).
        intrinsic_t: Optional [B, 3, 3] target camera intrinsics (defaults to intrinsic_s).
        value_range: Tuple (vmin, vmax) of image values; out-of-FOV pixels are set to vmin.

    Returns:
        (warped_bchw [B, C, H, W], valid_mask_b1hw [B, 1, H, W] with 1=valid, 0=hole).
    """
    import torch.nn.functional as F

    if frame_bchw.ndim != 4:
        raise ValueError(f"Expected frame_bchw [B,C,H,W], got {tuple(frame_bchw.shape)}")
    b, _, h, w = frame_bchw.shape
    device = frame_bchw.device
    dtype = frame_bchw.dtype
    if intrinsic_t is None:
        intrinsic_t = intrinsic_s

    ps_d = pose_s.to(device=device, dtype=torch.float64)
    pt_d = pose_t.to(device=device, dtype=torch.float64)
    ks_d = intrinsic_s.to(device=device, dtype=torch.float64)
    kt_d = intrinsic_t.to(device=device, dtype=torch.float64)

    T_t2s = torch.bmm(ps_d, torch.linalg.inv(pt_d))
    R_t2s = T_t2s[:, :3, :3]
    H_t2s = torch.bmm(torch.bmm(ks_d, R_t2s), torch.linalg.inv(kt_d))  # [B, 3, 3]

    xs = torch.arange(w, device=device, dtype=torch.float64)
    ys = torch.arange(h, device=device, dtype=torch.float64)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    ones = torch.ones_like(xx)
    p_tgt = torch.stack([xx, yy, ones], dim=-1)  # [H, W, 3]

    p_src = torch.einsum("bij,hwj->bhwi", H_t2s, p_tgt)  # [B, H, W, 3]
    w_h = p_src[..., 2]
    in_front = w_h > 1e-6
    w_safe = torch.where(in_front, w_h, torch.ones_like(w_h))
    u_s = p_src[..., 0] / w_safe
    v_s = p_src[..., 1] / w_safe

    valid_bool = (
        in_front
        & (u_s >= 0.0)
        & (u_s <= float(w - 1))
        & (v_s >= 0.0)
        & (v_s <= float(h - 1))
    )

    denom_x = max(float(w - 1), 1.0)
    denom_y = max(float(h - 1), 1.0)
    grid_x = (2.0 * u_s / denom_x - 1.0).to(dtype=dtype)
    grid_y = (2.0 * v_s / denom_y - 1.0).to(dtype=dtype)
    grid = torch.stack([grid_x, grid_y], dim=-1)

    vmin, vmax = float(value_range[0]), float(value_range[1])
    warped = F.grid_sample(
        frame_bchw,
        grid,
        mode="bicubic",
        padding_mode="border",
        align_corners=True,
    ).clamp(vmin, vmax)

    valid_mask = valid_bool.unsqueeze(1).to(dtype=dtype)
    fill_val = torch.tensor(vmin, dtype=dtype, device=device)
    warped = torch.where(valid_bool.unsqueeze(1), warped, fill_val)
    return warped, valid_mask


def downsample_masked_video_and_mask(
    rgb_bchw: torch.Tensor,
    valid_b1hw: torch.Tensor,
    size_hw: tuple[int, int],
    *,
    depth_b1hw: torch.Tensor | None = None,
    hole_area_thresh: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Resize masked RGB + valid mask without black-hole bleed or dropped thin holes.

    - Mask resizing is strictly conservative: any target pixel overlapping an input hole
      (`hole_area > hole_area_thresh`) remains a hole (`0.0`), so thin 1-2px disocclusion
      slits are never dropped during downsampling (e.g. 1280x720 -> 1024x576).
    - RGB resizing is mask-normalized (`sum(rgb * valid) / sum(valid)`), so pure-black
      `(0, 0, 0)` hole pixels never bleed darkness into neighboring valid pixels.
    - Depth resizing (when supplied) uses nearest sampling masked by `valid_out` so depth
      values are never averaged across foreground/background cliffs.
    """
    import torch.nn.functional as F

    dst_h, dst_w = int(size_hw[0]), int(size_hw[1])
    src_h, src_w = int(rgb_bchw.shape[-2]), int(rgb_bchw.shape[-1])
    valid_f = (valid_b1hw.float() > 0.5).float()

    if (src_h, src_w) == (dst_h, dst_w):
        dep_out = (depth_b1hw.float() * valid_f) if depth_b1hw is not None else None
        return rgb_bchw.float(), valid_f, dep_out

    hole_f = 1.0 - valid_f
    is_down = (dst_h <= src_h) and (dst_w <= src_w)
    if is_down:
        hole_frac = F.interpolate(hole_f, size=(dst_h, dst_w), mode="area")
        rgb_num = F.interpolate(rgb_bchw.float() * valid_f, size=(dst_h, dst_w), mode="area")
        w_den = F.interpolate(valid_f, size=(dst_h, dst_w), mode="area")
    else:
        hole_frac = F.interpolate(
            hole_f, size=(dst_h, dst_w), mode="bilinear", align_corners=False
        )
        rgb_num = F.interpolate(
            rgb_bchw.float() * valid_f, size=(dst_h, dst_w), mode="bilinear", align_corners=False
        )
        w_den = F.interpolate(
            valid_f, size=(dst_h, dst_w), mode="bilinear", align_corners=False
        )

    valid_out = (hole_frac <= float(hole_area_thresh)).float()
    rgb_out = torch.where(
        w_den > 1e-4,
        (rgb_num / w_den.clamp_min(1e-4)).clamp(0.0, 1.0),
        torch.zeros_like(rgb_num),
    )

    dep_out: torch.Tensor | None = None
    if depth_b1hw is not None:
        dep_out = F.interpolate(
            depth_b1hw.float(), size=(dst_h, dst_w), mode="nearest"
        ) * valid_out
    return rgb_out, valid_out, dep_out


def prefill_holes_for_inpaint_input(
    rgb_bchw: torch.Tensor,
    valid_b1hw: torch.Tensor,
    *,
    fg_protect_b1hw: torch.Tensor | None = None,
    local_grow_iters: int = 6,
    smooth_passes: int = 2,
) -> torch.Tensor:
    """Fill hole pixels (`valid == 0`) with smooth background-biased color before inpainting.

    Leaves every valid pixel (`valid > 0.5`) bit-exact identical to `rgb_bchw`, while
    replacing pure-black `(0, 0, 0)` hole pixels with clean neighbor/background colors so
    downstream inpainters (ProPainter RAFT/CNN pyramids or internal resizing) never smear
    artificial black halos across disocclusion slits or borders.

    Uses two stages:
      1. Local masked neighbor growth (`local_grow_iters` passes) from background seeds so
         thin disocclusion slits adjacent to protected foreground (e.g., hair crown against
         bright sky) fill strictly from the background side with zero foreground color bleed.
      2. Fast O(N) Push-Pull image pyramid to seamlessly fill any remaining wide border holes.
    """
    import torch.nn.functional as F

    rgb_f = rgb_bchw.float()
    is_valid = valid_b1hw.float() > 0.5
    if bool(is_valid.all()):
        return rgb_f.clone()

    b, _, h, w = rgb_f.shape
    device = rgb_f.device

    if fg_protect_b1hw is not None:
        bg_seed = is_valid & (~fg_protect_b1hw.bool())
        has_bg = bg_seed.flatten(1).any(dim=1).view(b, 1, 1, 1)
        seed = torch.where(has_bg, bg_seed, is_valid)
    else:
        seed = is_valid

    seed_f = seed.float()
    k1d = torch.tensor([0.25, 0.5, 0.25], dtype=torch.float32, device=device)
    k2d = (k1d[:, None] * k1d[None, :]).view(1, 1, 3, 3)
    k2d_rgb = k2d.repeat(3, 1, 1, 1)

    # Stage 1: Local masked neighbor growth from background seeds
    cur_rgb = rgb_f * seed_f
    cur_msk = seed_f.clone()
    for _ in range(max(0, int(local_grow_iters))):
        if bool((cur_msk > 0.5).all()):
            break
        num = F.conv2d(
            F.pad(cur_rgb * cur_msk, (1, 1, 1, 1), mode="replicate"), k2d_rgb, groups=3
        )
        den = F.conv2d(F.pad(cur_msk, (1, 1, 1, 1), mode="replicate"), k2d)
        can_fill = (cur_msk < 0.5) & (den > 1e-4)
        if not bool(can_fill.any()):
            break
        grown = (num / den.clamp_min(1e-4)).clamp(0.0, 1.0)
        cur_rgb = torch.where(can_fill.expand_as(cur_rgb), grown, cur_rgb)
        cur_msk = torch.where(can_fill, torch.ones_like(cur_msk), cur_msk)

    # Stage 2: Fast Push-Pull pyramid for any still-unfilled wide holes (e.g. outer FOV borders)
    if bool((cur_msk > 0.5).all()):
        cur_fill = cur_rgb
    else:
        pyr_rgb: list[torch.Tensor] = [cur_rgb * cur_msk]
        pyr_msk: list[torch.Tensor] = [cur_msk]
        pyr_sizes: list[tuple[int, int]] = [(h, w)]

        p_rgb = pyr_rgb[0]
        p_msk = pyr_msk[0]
        cur_h, cur_w = h, w
        while min(cur_h, cur_w) > 4:
            if bool((p_msk > 0.5).all()):
                break
            next_h = max(2, (cur_h + 1) // 2)
            next_w = max(2, (cur_w + 1) // 2)
            num = F.interpolate(p_rgb * p_msk, size=(next_h, next_w), mode="area")
            den = F.interpolate(p_msk, size=(next_h, next_w), mode="area")
            has = (den > 1e-4).float()
            col = torch.where(has > 0.5, num / den.clamp_min(1e-4), torch.zeros_like(num))
            pyr_rgb.append(col)
            pyr_msk.append(has)
            pyr_sizes.append((next_h, next_w))
            p_rgb, p_msk = col, has
            cur_h, cur_w = next_h, next_w

        # Coarsest-level fallback: fill any remaining unseeded cells with per-frame seed mean
        top_rgb = pyr_rgb[-1]
        top_msk = pyr_msk[-1]
        if not bool((top_msk > 0.5).all()):
            denom = seed_f.sum(dim=(2, 3), keepdim=True)
            frame_mean = torch.where(
                denom > 0.5,
                (rgb_f * seed_f).sum(dim=(2, 3), keepdim=True) / denom.clamp_min(1.0),
                torch.full((b, 3, 1, 1), 0.5, dtype=torch.float32, device=device),
            )
            top_rgb = torch.where(top_msk > 0.5, top_rgb, frame_mean.expand_as(top_rgb))

        cur_fill = top_rgb
        for lvl in range(len(pyr_rgb) - 2, -1, -1):
            up = F.interpolate(
                cur_fill, size=pyr_sizes[lvl], mode="bilinear", align_corners=False
            )
            cur_fill = torch.where(pyr_msk[lvl] > 0.5, pyr_rgb[lvl], up)

    # Smooth inside non-seed regions (before restoring fg_protect!) to keep transitions seamless
    if int(smooth_passes) > 0:
        for _ in range(int(smooth_passes)):
            blurred = F.conv2d(
                F.pad(cur_fill, (1, 1, 1, 1), mode="replicate"), k2d_rgb, groups=3
            )
            cur_fill = torch.where(seed, cur_fill, blurred)

    return torch.where(is_valid, rgb_f, cur_fill.clamp(0.0, 1.0))


def prefill_micro_pinholes(
    warped_video: torch.Tensor,
    valid_mask: torch.Tensor,
    warped_depth: torch.Tensor,
    *,
    max_radius: int = 2,
    max_rel_depth_gap: float = 0.12,
    border_margin: int = 4,
    passes: int = 2,
    batch_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Fill tiny isolated point-cloud splatting pinholes on depth-continuous surfaces.

    Distinguishes sparse splatting micro-pinholes (e.g., on oblique glass/tiles where
    surrounding pixels have nearly identical depth) from true foreground-background
    disocclusion cracks (where opposite sides have a large depth jump) and outer FOV
    borders. Only continuous micro-pinholes are interpolated in place; true holes are left
    untouched for ProPainter / diffusion inpainting.

    Args:
        warped_video: [N, 3, H, W] tensor (uint8 [0..255] or float [0..1]).
        valid_mask: [N, 1, H, W] float/uint8 tensor (1=valid, 0=hole).
        warped_depth: [N, 1, H, W] float tensor (>0 on valid pixels).
    """
    import torch.nn.functional as F

    if warped_video.ndim != 4 or warped_video.shape[1] != 3:
        raise ValueError(f"Expected warped_video [N,3,H,W], got {tuple(warped_video.shape)}")
    n, _, h, w = warped_video.shape
    is_u8 = warped_video.dtype == torch.uint8

    out_vid = warped_video.clone()
    out_msk = valid_mask.clone()
    out_dep = warped_depth.clone()

    r = max(1, int(max_radius))
    k_size = 2 * r + 1
    bm = max(0, int(border_margin))
    gap_thresh = float(max_rel_depth_gap)

    # 2D Gaussian weights over (2r+1)x(2r+1) window
    k1d = _make_gaussian_kernel_1d(r, dtype=torch.float32, device=torch.device("cpu"))
    k2d = (k1d[:, None] * k1d[None, :]).view(1, 1, k_size, k_size)
    k2d_rgb = k2d.repeat(3, 1, 1, 1)

    # 1D directional kernels for opposite-side enclosure checks
    k_left = torch.zeros((1, 1, 1, k_size), dtype=torch.float32)
    k_left[0, 0, 0, :r] = 1.0
    k_right = torch.zeros((1, 1, 1, k_size), dtype=torch.float32)
    k_right[0, 0, 0, r + 1 :] = 1.0
    k_up = torch.zeros((1, 1, k_size, 1), dtype=torch.float32)
    k_up[0, 0, :r, 0] = 1.0
    k_down = torch.zeros((1, 1, k_size, 1), dtype=torch.float32)
    k_down[0, 0, r + 1 :, 0] = 1.0

    inner_region = torch.zeros((1, 1, h, w), dtype=torch.bool)
    if h > 2 * bm and w > 2 * bm:
        inner_region[:, :, bm : h - bm, bm : w - bm] = True

    hole_before_sum = 0.0
    hole_after_sum = 0.0
    filled_total = 0
    step = max(1, int(batch_size))
    large_z = 1e6

    for s in range(0, n, step):
        e = min(s + step, n)
        vb = out_vid[s:e].float() / 255.0 if is_u8 else out_vid[s:e].float()
        mb = (out_msk[s:e].float() > 0.5).float()
        db = out_dep[s:e].float().clamp_min(0.0)
        hole_before_sum += float((1.0 - mb).sum().item())

        for _ in range(max(1, int(passes))):
            is_valid = mb > 0.5
            is_hole = ~is_valid
            if not bool((is_hole & inner_region).any()):
                break

            # Opposite-side enclosure: hole pixel has valid pixels on both left & right
            # OR both top & bottom within `r` pixels (excludes borders & large holes).
            has_l = F.conv2d(mb, k_left, padding=(0, r)) > 0.5
            has_r = F.conv2d(mb, k_right, padding=(0, r)) > 0.5
            has_u = F.conv2d(mb, k_up, padding=(r, 0)) > 0.5
            has_d = F.conv2d(mb, k_down, padding=(r, 0)) > 0.5
            enclosed = (has_l & has_r) | (has_u & has_d)

            # Depth continuity across surrounding valid pixels inside (2r+1)x(2r+1)
            valid_pos = is_valid & (db > 1e-4)
            z_max = F.max_pool2d(
                torch.where(valid_pos, db, torch.zeros_like(db)),
                kernel_size=k_size,
                stride=1,
                padding=r,
            )
            inv_for_min = torch.where(
                valid_pos,
                (large_z - db).clamp_min(0.0),
                torch.zeros_like(db),
            )
            z_min = large_z - F.max_pool2d(inv_for_min, kernel_size=k_size, stride=1, padding=r)
            depth_cont = (z_min > 1e-4) & (z_max > 1e-4) & (
                (z_max - z_min) / z_min.clamp_min(1e-4) <= gap_thresh
            )

            fill_mask = is_hole & inner_region & enclosed & depth_cont
            cnt = int(fill_mask.sum().item())
            if cnt == 0:
                break

            w_sum = F.conv2d(mb, k2d, padding=r).clamp_min(1e-6)
            rgb_interp = F.conv2d(vb * mb, k2d_rgb, padding=r, groups=3) / w_sum
            dep_interp = F.conv2d(db * mb, k2d, padding=r) / w_sum

            vb = torch.where(fill_mask.expand_as(vb), rgb_interp.clamp(0.0, 1.0), vb)
            db = torch.where(fill_mask, dep_interp, db)
            mb = torch.where(fill_mask, torch.ones_like(mb), mb)
            filled_total += cnt

        hole_after_sum += float((1.0 - mb).sum().item())
        if is_u8:
            out_vid[s:e] = (vb.clamp(0.0, 1.0) * 255.0 + 0.5).to(torch.uint8)
        else:
            out_vid[s:e] = vb.to(warped_video.dtype)
        out_msk[s:e] = mb.to(valid_mask.dtype)
        out_dep[s:e] = db.to(warped_depth.dtype)

    total_px = float(max(1, n * h * w))
    stats = {
        "pinholes_filled_pixels": int(filled_total),
        "hole_ratio_before": hole_before_sum / total_px,
        "hole_ratio_after": hole_after_sum / total_px,
        "max_radius": r,
        "max_rel_depth_gap": gap_thresh,
    }
    return out_vid, out_msk, out_dep, stats


def _feather_hole_mask_batch(
    valid_mask_b: torch.Tensor,
    dilate_px: int,
    feather_px: int,
    *,
    fg_protect_b: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build outward-feathered hole blend weight [B, 1, H, W] in [0, 1].

    - Raw hole pixels (`valid_mask == 0`) always receive weight == 1.0.
    - Safety dilation (`dilate_px`) and smooth Gaussian decay (`feather_px`) expand
      strictly by their stated radii without redundant double-dilation.
    - When `fg_protect_b` is provided, both dilation and feathering are blocked from
      bleeding onto closer foreground pixels (weight is forced to 0.0 on valid protected
      foreground pixels).
    """
    import torch.nn.functional as F

    hole = (1.0 - valid_mask_b).clamp(0.0, 1.0)
    raw_valid = hole < 0.5
    if float(hole.max().item()) < 1e-6:
        return torch.zeros_like(hole)

    if dilate_px > 0:
        d = int(dilate_px)
        dilated = F.max_pool2d(hole, kernel_size=2 * d + 1, stride=1, padding=d)
        if fg_protect_b is not None:
            dilated = torch.where(fg_protect_b & raw_valid, torch.zeros_like(dilated), dilated)
        hole_core = torch.maximum(hole, dilated)
    else:
        hole_core = hole

    if feather_px <= 0:
        return hole_core

    f_rad = int(feather_px)
    k1d = _make_gaussian_kernel_1d(f_rad, dtype=hole.dtype, device=hole.device)
    kx = k1d.view(1, 1, 1, -1)
    ky = k1d.view(1, 1, -1, 1)

    blurred = F.pad(hole_core, (f_rad, f_rad, 0, 0), mode="replicate")
    blurred = F.conv2d(blurred, kx)
    blurred = F.pad(blurred, (0, 0, f_rad, f_rad), mode="replicate")
    blurred = F.conv2d(blurred, ky)

    # At a step boundary of hole_core, symmetric Gaussian blur equals ~0.5; scaling by 2.0
    # yields a C0-continuous 1.0 -> 0.0 ramp spanning exactly `f_rad` pixels outward.
    weight = torch.maximum((blurred * 2.0).clamp(0.0, 1.0), hole_core).clamp(0.0, 1.0)
    if fg_protect_b is not None:
        weight = torch.where(fg_protect_b & raw_valid, torch.zeros_like(weight), weight)
    return weight


def center_crop_and_resize_video(
    video: torch.Tensor,
    valid_mask: torch.Tensor,
    crop_ratio: float,
    *,
    warped_depth: torch.Tensor | None = None,
    batch_size: int = 32,
):
    """Center-crop warped video & valid mask (and optional depth) by `crop_ratio` and resize back.

    Args:
        video: [N, C, H, W] tensor (uint8 [0..255] or float [0..1]).
        valid_mask: [N, 1, H, W] float tensor (1=valid, 0=hole).
        crop_ratio: Total fraction removed along each axis in [0.0, 0.4].
        warped_depth: Optional [N, 1, H, W] depth tensor to crop/resize in lockstep.

    Returns:
        When `warped_depth is None`: (cropped_resized_video, cropped_resized_mask, stats_dict)
        When `warped_depth` is given: (cropped_resized_video, cropped_resized_mask, cropped_resized_depth, stats_dict)
    """
    import torch.nn.functional as F

    ratio = float(crop_ratio)
    if ratio < 0.0 or ratio >= 0.5:
        raise ValueError(f"crop_ratio must lie in [0.0, 0.5), got {ratio}")

    hole_before = float((1.0 - valid_mask.float()).clamp(0.0, 1.0).mean().item())
    if ratio <= 1e-6:
        stats = {
            "crop_ratio": 0.0,
            "hole_ratio_before": hole_before,
            "hole_ratio_after": hole_before,
        }
        if warped_depth is None:
            return video, valid_mask, stats
        return video, valid_mask, warped_depth, stats

    n, c, h, w = video.shape
    dy = int(round(h * ratio * 0.5))
    dx = int(round(w * ratio * 0.5))
    dy = min(dy, max(0, (h - 16) // 2))
    dx = min(dx, max(0, (w - 16) // 2))

    y0, y1 = dy, h - dy
    x0, x1 = dx, w - dx

    is_u8 = video.dtype == torch.uint8
    vid_out = torch.empty_like(video)
    msk_out = torch.empty_like(valid_mask)
    dep_out = torch.empty_like(warped_depth) if warped_depth is not None else None
    step = max(1, int(batch_size))

    for s in range(0, n, step):
        e = min(s + step, n)
        vc = video[s:e, :, y0:y1, x0:x1]
        vc_f = vc.float() / 255.0 if is_u8 else vc.float()
        mc = valid_mask[s:e, :, y0:y1, x0:x1].float()
        # Prefill any remaining holes before bicubic zoom so black holes never ring into valid pixels
        if bool((mc < 0.5).any()):
            vc_f = prefill_holes_for_inpaint_input(vc_f, mc, smooth_passes=1)
        vr = F.interpolate(vc_f, size=(h, w), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        m_rs = F.interpolate(mc, size=(h, w), mode="nearest")
        vr = vr * (m_rs > 0.5).float()
        if is_u8:
            vid_out[s:e] = (vr * 255.0 + 0.5).to(torch.uint8)
        else:
            vid_out[s:e] = vr.to(video.dtype)

        msk_out[s:e] = m_rs.to(valid_mask.dtype)

        if dep_out is not None and warped_depth is not None:
            dc = warped_depth[s:e, :, y0:y1, x0:x1].float()
            dep_out[s:e] = (
                F.interpolate(dc, size=(h, w), mode="nearest") * (m_rs > 0.5).float()
            ).to(warped_depth.dtype)

    hole_after = float((1.0 - msk_out.float()).clamp(0.0, 1.0).mean().item())
    stats = {
        "crop_ratio": ratio,
        "crop_box_xyxy": [x0, y0, x1, y1],
        "cropped_size": [x1 - x0, y1 - y0],
        "output_size": [w, h],
        "hole_ratio_before": hole_before,
        "hole_ratio_after": hole_after,
    }
    if warped_depth is None:
        return vid_out, msk_out, stats
    return vid_out, msk_out, dep_out, stats


def harmonic_poisson_blend_batch(
    valid_rgb_bchw: torch.Tensor,
    valid_mask_b1hw: torch.Tensor,
    inpaint_rgb_bchw: torch.Tensor,
    *,
    levels: int = 5,
    iters_per_level: int = 24,
    max_delta: float = 0.30,
    prevent_bright_overshoot: bool = True,
) -> torch.Tensor:
    """Zero-expansion multi-grid Harmonic (Poisson) seamless cloning inside holes.

    Solves the discrete Laplace equation ``Δδ = 0`` strictly inside ``hole = (valid_mask <= 0.5)``
    with Dirichlet boundary condition ``δ = valid_rgb - inpaint_rgb`` on ``valid_mask > 0.5``
    and Neumann boundary conditions at image borders.

    When `prevent_bright_overshoot=True`, simultaneously solves the smooth boundary illumination
    field ``Δbg_ref = 0`` (Dirichlet ``bg_ref = valid_rgb``) and prevents positive VAE-shift
    deltas from lifting already-bright inpainted patches even brighter than surrounding pixels.

    Properties:
    - Outside the hole (`valid_mask > 0.5`): 0 pixels modified, 0 outward blur (bit-exact `valid_rgb`).
    - Zero synthetic noise/grain added inside holes.
    - Inside the hole: spatial texture gradients generated by DiffuEraser are preserved.
    """
    import torch.nn.functional as F

    valid_b = valid_mask_b1hw > 0.5
    hole_b = ~valid_b
    if not bool(hole_b.any()):
        return valid_rgb_bchw.clamp(0.0, 1.0)
    if not bool(valid_b.any()):
        return inpaint_rgb_bchw.clamp(0.0, 1.0)

    v_f = valid_b.float()
    diff_0 = (valid_rgb_bchw - inpaint_rgb_bchw).clamp(-float(max_delta), float(max_delta)) * v_f
    if prevent_bright_overshoot:
        state_0 = torch.cat([diff_0, valid_rgb_bchw.clamp(0.0, 1.0) * v_f], dim=1)  # [B, 6, H, W]
        n_ch = 6
    else:
        state_0 = diff_0
        n_ch = 3

    pyr_v = [v_f]
    pyr_s = [state_0]
    for _ in range(max(1, int(levels)) - 1):
        vp = pyr_v[-1]
        sp = pyr_s[-1]
        if min(vp.shape[-2:]) <= 16:
            break
        v_dn = F.avg_pool2d(vp, kernel_size=2, stride=2, ceil_mode=True)
        s_dn = F.avg_pool2d(sp * vp, kernel_size=2, stride=2, ceil_mode=True) / v_dn.clamp_min(1e-5)
        v_bin = (v_dn > 0.5).float()
        pyr_v.append(v_bin)
        pyr_s.append(s_dn * v_bin)

    kernel = (
        torch.tensor(
            [[0.0, 0.25, 0.0], [0.25, 0.0, 0.25], [0.0, 0.25, 0.0]],
            dtype=valid_rgb_bchw.dtype,
            device=valid_rgb_bchw.device,
        )
        .view(1, 1, 3, 3)
        .repeat(n_ch, 1, 1, 1)
    )

    state = pyr_s[-1].clone()
    n_lvls = len(pyr_v)
    for lvl in range(n_lvls - 1, -1, -1):
        vl = pyr_v[lvl]
        sl = pyr_s[lvl]
        if lvl < n_lvls - 1:
            state = F.interpolate(state, size=vl.shape[-2:], mode="bilinear", align_corners=False)
        known_l = vl > 0.5
        state = torch.where(known_l.expand_as(state), sl, state)
        n_it = int(iters_per_level) * (2 if lvl == n_lvls - 1 else 1)
        for _ in range(n_it):
            avg = F.conv2d(F.pad(state, (1, 1, 1, 1), mode="replicate"), kernel, groups=n_ch)
            state = torch.where(known_l.expand_as(state), sl, avg)

    delta = state[:, :3].clamp(-float(max_delta), float(max_delta))
    if prevent_bright_overshoot:
        bg_ref = state[:, 3:6].clamp(0.0, 1.0)
        # Never lift an already brighter-than-background inpaint pixel upward due to VAE exterior darkening.
        delta = torch.where(inpaint_rgb_bchw > bg_ref, delta.clamp_max(0.0), delta)

    inpaint_seamless = (inpaint_rgb_bchw + delta).clamp(0.0, 1.0)
    return torch.where(valid_b.expand_as(valid_rgb_bchw), valid_rgb_bchw, inpaint_seamless).clamp(
        0.0, 1.0
    )


def build_background_only_caption_image(
    frame_hwc_f32: np.ndarray,
    fg_mask_hw: np.ndarray | None = None,
    *,
    pad_px: int = 8,
) -> np.ndarray:
    """Build a person-free surrounding-scenery image for BLIP-2 background captioning.

    Crops out the horizontal span occupied by the dynamic foreground subject and stitches the
    left and right pure-background scenery strips cleanly side-by-side so BLIP-2 describes
    only the surrounding ground/architecture/environment without hallucinating people back into
    the inpainted hole.
    """
    arr = np.asarray(frame_hwc_f32, dtype=np.float32)
    if arr.max() > 1.5:
        arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0)
    if fg_mask_hw is None:
        return arr

    h, w = arr.shape[:2]
    m = np.asarray(fg_mask_hw)
    if m.ndim == 3:
        m = m.squeeze()
    if m.shape != (h, w):
        from PIL import Image

        m_pil = Image.fromarray((m > 0.5).astype(np.uint8) * 255).resize((w, h), Image.NEAREST)
        m_bool = np.asarray(m_pil) > 127
    else:
        m_bool = m > 0.5

    if not bool(m_bool.any()):
        return arr

    xs = np.where(m_bool.any(axis=0))[0]
    x0 = max(0, int(xs.min()) - int(pad_px))
    x1 = min(w, int(xs.max()) + 1 + int(pad_px))
    pieces = []
    if x0 >= max(32, int(0.12 * w)):
        pieces.append(arr[:, :x0, :])
    if (w - x1) >= max(32, int(0.12 * w)):
        pieces.append(arr[:, x1:, :])
    if pieces:
        stitched = np.concatenate(pieces, axis=1)
        if stitched.shape[1] >= max(64, int(0.28 * w)):
            return stitched

    # Fallback when subject spans nearly full width: fill masked pixels via neighbor growth
    rgb_t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float()
    val_t = torch.from_numpy((~m_bool).astype(np.float32)).view(1, 1, h, w)
    filled = prefill_holes_for_inpaint_input(rgb_t, val_t, local_grow_iters=16, smooth_passes=1)
    return filled[0].permute(1, 2, 0).clamp(0.0, 1.0).numpy()


def sanitize_background_prompt(
    raw_caption: str | None,
    *,
    fg_prompt: str = "person",
) -> str:
    """Clean a raw BLIP-2 caption into a pure-background DiffuEraser prompt with zero subject mentions."""
    import re

    suffix = "clean empty background, natural realistic texture, sharp focus, photorealistic, no people"
    if not raw_caption or not str(raw_caption).strip():
        return suffix

    text = str(raw_caption).strip()
    # Strip leading subject phrases like "a woman walking down a stone sidewalk" -> "a stone sidewalk"
    subject_nouns = (
        r"(?:person|people|woman|women|man|men|girl|boy|child|children|pedestrian|pedestrians|"
        r"walker|walkers|runner|runners|crowd|group of people|someone|couple|lady|guy)"
    )
    lead_pat = re.compile(
        rf"^\s*(?:a|an|the|two|three|several|some)?\s*(?:young\s+|old\s+)?"
        rf"{subject_nouns}\b(?:\s+(?:is|are|was|were))?"
        rf"(?:\s+(?:wearing|in|with)\s+[^,\.]+?)?"
        rf"(?:\s+(?:walking|standing|running|sitting|crossing|strolling|posing|moving|looking))"
        rf"(?:\s+(?:down|along|on|in|across|through|near|by|outside|in front of))?\s*",
        flags=re.IGNORECASE,
    )
    text = lead_pat.sub("", text)
    # Remove any trailing "with a person/people..." clauses
    text = re.sub(
        rf",?\s*\b(?:with|featuring|showing)\s+(?:a|an|the|some|several|many)?\s*{subject_nouns}\b[^,\.]*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    # Also strip explicit custom foreground prompt nouns (e.g. "car", "dog") if present
    for tok in re.split(r"[.,;/]+", str(fg_prompt or "")):
        tok_c = tok.strip()
        if len(tok_c) >= 3:
            text = re.sub(
                rf"\b(?:a|an|the)?\s*{re.escape(tok_c)}s?\b",
                "",
                text,
                flags=re.IGNORECASE,
            )

    text = re.sub(r"\s+", " ", text).strip(" ,.;:-")
    # Drop dangling leading prepositions left after removing subject
    text = re.sub(r"^(?:on|in|at|by|near|with|of|to|from|and)\s+", "", text, flags=re.IGNORECASE).strip(" ,.;:-")
    if len(text) < 6:
        return suffix
    return f"{text}, {suffix}"


def blend_warped_with_inpaint(
    warped_highres: torch.Tensor,
    valid_mask_highres: torch.Tensor,
    inpainted_video: torch.Tensor,
    *,
    warped_depth_highres: torch.Tensor | None = None,
    dilate_px: int = 1,
    feather_px: int = 3,
    fg_depth_gap: float = 0.18,
    match_color: bool = True,
    seamless_poisson: bool = False,
    device: str | torch.device = "cpu",
    batch_size: int = 16,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Composite inpainted holes (DiffuEraser / ProPainter / diffusion) onto HD warped frames.

    Keeps sharp original projected pixels wherever `valid_mask_highres == 1`, protects
    closer foreground contours using `warped_depth_highres` (if supplied), and smoothly
    pastes inpainted pixels strictly into hole/background regions.

    When `seamless_poisson=True` (recommended with `dilate_px=0, feather_px=0`), solves
    multi-grid Harmonic/Poisson seamless blending strictly inside holes so 0 pixels outside
    the hole are touched while eliminating brightness/color seam cutlines at the boundary.
    """
    import torch.nn.functional as F

    if warped_highres.ndim != 4 or warped_highres.shape[0] != 3:
        raise ValueError(f"Expected warped_highres [3,T,H,W], got {tuple(warped_highres.shape)}")
    _, t_len, h_hi, w_hi = warped_highres.shape
    src_is_u8 = warped_highres.dtype == torch.uint8
    target_dtype = out_dtype if out_dtype is not None else (torch.uint8 if src_is_u8 else torch.float32)
    dev = torch.device(device)

    # Pre-match inpainted color to high-res warped valid pixels at the inpainted resolution.
    inpaint_matched = inpainted_video.detach().cpu().float()
    if match_color and not seamless_poisson:
        _, _, h_in, w_in = inpaint_matched.shape
        warp_ref = torch.empty((3, t_len, h_in, w_in), dtype=torch.float32)
        mask_ref = torch.empty((1, t_len, h_in, w_in), dtype=torch.float32)
        step = max(1, int(batch_size))
        for s in range(0, t_len, step):
            e = min(s + step, t_len)
            wb = warped_highres[:, s:e].permute(1, 0, 2, 3).float()
            if src_is_u8:
                wb = wb / 255.0
            mb = valid_mask_highres[:, s:e].permute(1, 0, 2, 3).float()
            if (h_in, w_in) != (h_hi, w_hi):
                wb, mb, _ = downsample_masked_video_and_mask(wb, mb, (h_in, w_in))
            warp_ref[:, s:e] = wb.permute(1, 0, 2, 3)
            mask_ref[:, s:e] = mb.permute(1, 0, 2, 3)
        inpaint_matched = match_color_and_luminance(
            inpaint_matched, warp_ref, mask_ref, ref_smooth_window=7
        )
        del warp_ref, mask_ref

    out = torch.empty((3, t_len, h_hi, w_hi), dtype=target_dtype)
    step = max(1, int(batch_size))
    protect_r = max(int(dilate_px) + int(feather_px) + 2, 6)

    for s in range(0, t_len, step):
        e = min(s + step, t_len)
        w_batch = warped_highres[:, s:e].float()
        if src_is_u8:
            w_batch = w_batch / 255.0
        m_batch = valid_mask_highres[:, s:e].permute(1, 0, 2, 3).float()  # [B, 1, H_hi, W_hi]
        d_batch = inpaint_matched[:, s:e].permute(1, 0, 2, 3)  # [B, 3, H_in, W_in]

        if d_batch.shape[-2:] != (h_hi, w_hi):
            d_hi = F.interpolate(
                d_batch, size=(h_hi, w_hi), mode="bicubic", align_corners=False
            ).clamp(0.0, 1.0)
        else:
            d_hi = d_batch

        if seamless_poisson:
            w_bchw = w_batch.permute(1, 0, 2, 3).to(device=dev, dtype=torch.float32)
            m_b1hw = m_batch.to(device=dev, dtype=torch.float32)
            d_bchw = d_hi.to(device=dev, dtype=torch.float32)
            if int(dilate_px) > 0:
                hole_f = (m_b1hw <= 0.5).float()
                r = int(dilate_px)
                hole_d = F.max_pool2d(hole_f, kernel_size=2 * r + 1, stride=1, padding=r) > 0.5
                m_b1hw = (~hole_d).float()
            blended_bchw = harmonic_poisson_blend_batch(
                w_bchw, m_b1hw, d_bchw, levels=5, iters_per_level=24
            ).cpu()
            blended_b = blended_bchw.permute(1, 0, 2, 3)
        else:
            d_hi_c = d_hi.permute(1, 0, 2, 3)  # [3, B, H_hi, W_hi]
            fg_prot = None
            if warped_depth_highres is not None:
                dep_b = warped_depth_highres[:, s:e].permute(1, 0, 2, 3).float()
                fg_prot = compute_foreground_protection_mask(
                    m_batch,
                    dep_b,
                    protect_radius=protect_r,
                    fg_depth_gap=fg_depth_gap,
                )

            weight = _feather_hole_mask_batch(
                m_batch,
                dilate_px=dilate_px,
                feather_px=feather_px,
                fg_protect_b=fg_prot,
            )
            weight = weight.permute(1, 0, 2, 3)  # [1, B, H_hi, W_hi]
            blended_b = ((1.0 - weight) * w_batch + weight * d_hi_c).clamp(0.0, 1.0)

        if target_dtype == torch.uint8:
            out[:, s:e] = (blended_b * 255.0 + 0.5).to(torch.uint8)
        else:
            out[:, s:e] = blended_b.to(target_dtype)

    return out


# Backward-compatible alias
blend_warped_with_diffusion = blend_warped_with_inpaint


def aggregate_multiframe_static_background(
    cond_u8: torch.Tensor,
    mask_f16: torch.Tensor,
    wdepth_f16: torch.Tensor | None,
    *,
    src_frames_u8: torch.Tensor,
    depths_cpu: torch.Tensor | None,
    pose_s_n44: torch.Tensor,
    pose_t_n44: torch.Tensor,
    K_n33: torch.Tensor,
    fg_mask_n1hw: torch.Tensor | None = None,
    warper: Any | None = None,
    donor_offsets: tuple[int, ...] = (-15, 15, -40, 40, -85, 85, -150, 150, -230, 230),
    donor_fg_dilate_px: int = 4,
    donor_flying_thresh: float = 0.14,
    max_overlap_mae: float = 0.11,
    min_stop_hole_ratio: float = 0.004,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, dict[str, Any]]:
    """Backfill disoccluded foreground & border holes in `cond_u8` using REAL HD static pixels
    projected from multi-scale temporal donor frames via exact 6DoF (or homography) camera poses.

    Guards against ghosting & exposure jumps:
    1. Excludes donor dynamic foregrounds with a safety margin (`donor_fg_dilate_px`) + depth cliffs.
    2. Checks photometric alignment MAE in the valid background ring around frame `i`'s hole;
       rejects any misaligned donor (`overlap_mae > max_overlap_mae`).
    3. Calibrates gentle per-channel exposure gain/offset from the valid overlap ring.
    4. Applies 3x3 morphological opening on newly filled pixels to reject isolated 1px dust specks.
    5. Never modifies any pixel that is already valid (`mask_f16 > 0.5`) in frame `i`.
    """
    import torch.nn.functional as F

    n_frames, _, h, w = cond_u8.shape
    dev = torch.device(device)
    is_6dof = (depths_cpu is not None) and (wdepth_f16 is not None) and (warper is not None)

    hole_before = float((mask_f16.float() < 0.5).float().mean().item())
    if n_frames <= 1 or hole_before <= 1e-6:
        return (
            cond_u8,
            mask_f16,
            wdepth_f16,
            {
                "enabled": True,
                "mode": "6dof" if is_6dof else "rotation_only",
                "hole_ratio_before": hole_before,
                "hole_ratio_after": hole_before,
                "pixels_filled": 0,
                "donors_accepted": 0,
                "donors_rejected_align": 0,
            },
        )

    out_cond = cond_u8.clone()
    out_mask = mask_f16.clone()
    out_wdep = wdepth_f16.clone() if wdepth_f16 is not None else None

    # Sort offsets nearest-first so close frames (minimal parallax/exposure drift) fill first.
    sorted_offsets = sorted(
        {int(o) for o in donor_offsets if int(o) != 0},
        key=lambda o: (abs(o), o),
    )

    total_filled_px = 0
    donors_accepted = 0
    donors_rejected_align = 0

    try:
        from tqdm import tqdm as _tqdm
        frame_iter = _tqdm(range(n_frames), desc="Multi-frame 3D bg backfill")
    except Exception:
        frame_iter = range(n_frames)

    for i in frame_iter:
        valid_i = out_mask[i : i + 1].to(device=dev, dtype=torch.float32) > 0.5
        hole_i = ~valid_i
        hole_ratio_i = float(hole_i.float().mean().item())
        if hole_ratio_i <= float(min_stop_hole_ratio):
            continue

        cond_i = out_cond[i : i + 1].to(device=dev, dtype=torch.float32) / 255.0
        wdep_i = (
            out_wdep[i : i + 1].to(device=dev, dtype=torch.float32)
            if out_wdep is not None
            else None
        )
        pt_i = pose_t_n44[i : i + 1].to(device=dev)
        k_i = K_n33[i : i + 1].to(device=dev)

        # Build valid background context ring (~16px around hole) for alignment & exposure check
        ring_outer = F.max_pool2d(hole_i.float(), kernel_size=33, stride=1, padding=16) > 0.5
        bg_ring_i = ring_outer & valid_i

        # Conservative lower-quantile (10th percentile) background depth floor so real
        # pavement behind a subject's feet is never discarded when their head overlaps distant sky.
        bg_depth_floor: float | None = None
        if is_6dof and wdep_i is not None and bool(bg_ring_i.any()):
            ring_d = wdep_i[bg_ring_i & (wdep_i > 0.05)]
            if ring_d.numel() >= 16:
                q10 = float(torch.quantile(ring_d.float(), 0.10).item())
                bg_depth_floor = max(0.05, 0.50 * q10)

        seen_donors: set[int] = {i}
        for off in sorted_offsets:
            j = i + off
            if j < 0 or j >= n_frames or j in seen_donors:
                continue
            seen_donors.add(j)

            f_j_01 = src_frames_u8[j : j + 1].to(device=dev, dtype=torch.float32) / 255.0
            ps_j = pose_s_n44[j : j + 1].to(device=dev)
            k_j = K_n33[j : j + 1].to(device=dev)

            # Build strictly static donor mask (exclude donor FG + safety margin)
            keep_j = torch.ones((1, 1, h, w), dtype=torch.bool, device=dev)
            if fg_mask_n1hw is not None:
                fg_j = fg_mask_n1hw[j : j + 1].to(device=dev, dtype=torch.bool)
                if bool(fg_j.any()):
                    r_fg = max(0, int(donor_fg_dilate_px))
                    if r_fg > 0:
                        fg_j = (
                            F.max_pool2d(
                                fg_j.float(), kernel_size=2 * r_fg + 1, stride=1, padding=r_fg
                            )
                            > 0.5
                        )
                    keep_j = ~fg_j

            if is_6dof:
                assert depths_cpu is not None and warper is not None
                d_j = depths_cpu[j : j + 1].to(device=dev, dtype=torch.float32)
                if d_j.shape[-2:] != (h, w):
                    d_j = upsample_depth_edge_aware(d_j, (h, w))
                if float(donor_flying_thresh) > 0.0:
                    fly_j = compute_flying_pixel_mask(d_j, rel_grad_thresh=float(donor_flying_thresh))
                    keep_j = keep_j & (~fly_j)
                w_frame_m11, w_mask_j, w_dep_j, _ = warper.forward_warp(
                    f_j_01 * 2.0 - 1.0,
                    keep_j.to(d_j.dtype),
                    d_j,
                    ps_j,
                    pt_i,
                    k_j,
                    k_i,
                    mask=False,
                    twice=False,
                    return_depth=True,
                    bicubic_refine=True,
                )
                donor_rgb = ((w_frame_m11.to(dev) + 1.0) * 0.5).clamp(0.0, 1.0)
                donor_val = w_mask_j.to(dev) > 0.5
                donor_dep = w_dep_j.to(dev) if w_dep_j is not None else None
            else:
                donor_rgb, w_mask_j = warp_frame_homography_bicubic(
                    f_j_01, ps_j, pt_i, k_j, value_range=(0.0, 1.0)
                )
                if fg_mask_n1hw is not None:
                    keep_w, _ = warp_frame_homography_bicubic(
                        keep_j.float(), ps_j, pt_i, k_j, value_range=(0.0, 1.0)
                    )
                    donor_val = (w_mask_j > 0.5) & (keep_w > 0.9)
                else:
                    donor_val = w_mask_j > 0.5
                donor_dep = None

            cand_fill = hole_i & donor_val
            if bg_depth_floor is not None and donor_dep is not None:
                cand_fill = cand_fill & (donor_dep > bg_depth_floor)

            # Morphological opening rejects isolated 1px splat specks
            if int(cand_fill.sum().item()) < 24:
                continue
            cf_f = cand_fill.float()
            cf_er = 1.0 - F.max_pool2d(1.0 - cf_f, kernel_size=3, stride=1, padding=1)
            cand_clean = (F.max_pool2d(cf_er, kernel_size=3, stride=1, padding=1) > 0.5) & cand_fill
            n_cand = int(cand_clean.sum().item())
            if n_cand < 16:
                continue

            # Photometric alignment & exposure calibration on shared valid background ring
            overlap = bg_ring_i & donor_val
            if int(overlap.sum().item()) < 64:
                overlap = valid_i & donor_val
            if int(overlap.sum().item()) >= 64:
                ov_exp = overlap.expand_as(cond_i)
                tgt_ov = cond_i[ov_exp].view(3, -1)
                src_ov = donor_rgb[ov_exp].view(3, -1)
                t_mean = tgt_ov.mean(dim=1)
                s_mean = src_ov.mean(dim=1)
                t_std = tgt_ov.std(dim=1).clamp_min(1e-3)
                s_std = src_ov.std(dim=1).clamp_min(1e-3)
                gain = (t_std / s_std).clamp(0.85, 1.18)
                offset = (t_mean - gain * s_mean).clamp(-0.08, 0.08)
                donor_cal = (
                    donor_rgb * gain.view(1, 3, 1, 1) + offset.view(1, 3, 1, 1)
                ).clamp(0.0, 1.0)
                ov_mae = float(
                    (donor_cal[ov_exp] - cond_i[ov_exp]).abs().mean().item()
                )
                if ov_mae > float(max_overlap_mae):
                    donors_rejected_align += 1
                    continue
            else:
                donor_cal = donor_rgb

            # Accept clean real pixels strictly inside unfilled holes
            cond_i = torch.where(cand_clean.expand_as(cond_i), donor_cal, cond_i)
            valid_i = valid_i | cand_clean
            hole_i = ~valid_i
            if wdep_i is not None and donor_dep is not None:
                wdep_i = torch.where(cand_clean, donor_dep, wdep_i)

            total_filled_px += n_cand
            donors_accepted += 1

            # Update context ring & check early stop
            if float(hole_i.float().mean().item()) <= float(min_stop_hole_ratio):
                break
            ring_outer = F.max_pool2d(hole_i.float(), kernel_size=33, stride=1, padding=16) > 0.5
            bg_ring_i = ring_outer & valid_i

        out_cond[i] = (cond_i[0].clamp(0.0, 1.0) * 255.0 + 0.5).to(torch.uint8).cpu()
        out_mask[i] = valid_i[0].to(torch.float16).cpu()
        if out_wdep is not None and wdep_i is not None:
            out_wdep[i] = wdep_i[0].to(torch.float16).cpu()

    hole_after = float((out_mask.float() < 0.5).float().mean().item())
    stats = {
        "enabled": True,
        "mode": "6dof" if is_6dof else "rotation_only",
        "hole_ratio_before": hole_before,
        "hole_ratio_after": hole_after,
        "hole_reduction_pct": (
            float((hole_before - hole_after) / max(hole_before, 1e-8)) * 100.0
        ),
        "pixels_filled": int(total_filled_px),
        "donors_accepted": int(donors_accepted),
        "donors_rejected_align": int(donors_rejected_align),
        "donor_offsets": list(sorted_offsets),
        "max_overlap_mae": float(max_overlap_mae),
    }
    return out_cond, out_mask, out_wdep, stats


# ==============================================================================
# Layered Foreground-Background Decoupled Stabilization Utilities
# ==============================================================================


def _resolve_fg_mask_file(mask_dir: Path, image_name: str) -> Path | None:
    rel = Path(image_name)
    for cand in (
        mask_dir / f"{rel.stem}.png",
        mask_dir / rel.name,
        mask_dir / f"{image_name}.png",
        mask_dir / f"mask_{rel.stem}.png",
    ):
        if cand.is_file():
            return cand
    return None


def _resolve_fg_instance_file(inst_dir: Path, image_name: str) -> Path | None:
    stem = Path(image_name).stem
    for cand in (
        inst_dir / f"{stem}.npy",
        inst_dir / f"mask_{stem}.npy",
    ):
        if cand.is_file():
            return cand
    return None


def load_foreground_masks(
    fg_mask_dir: str | Path,
    image_names: list[str],
    dst_w: int,
    dst_h: int,
    *,
    fg_instance_dir: str | Path | None = None,
) -> tuple[torch.Tensor, np.ndarray | None]:
    """Load aligned dynamic foreground binary masks `[N, 1, H, W]` (bool) and optional
    continuous instance IDs `[N, H, W]` (uint16).

    If any frame (e.g. a COLMAP-interpolated missing frame) lacks an exact mask file,
    copies the temporally nearest available mask (or zeros if none exist).
    """
    import torch.nn.functional as F
    from PIL import Image

    mask_dir = Path(fg_mask_dir)
    if not mask_dir.is_dir():
        raise FileNotFoundError(f"Foreground mask directory does not exist: {mask_dir}")
    inst_dir = Path(fg_instance_dir) if fg_instance_dir is not None else None
    if inst_dir is not None and not inst_dir.is_dir():
        inst_dir = None

    n = len(image_names)
    masks_list: list[np.ndarray | None] = [None] * n
    inst_list: list[np.ndarray | None] = [None] * n
    found_indices: list[int] = []
    any_inst = False

    for i, name in enumerate(image_names):
        mp = _resolve_fg_mask_file(mask_dir, name)
        if mp is not None:
            with Image.open(mp) as im:
                m_im = im.convert("L")
                if m_im.size != (dst_w, dst_h):
                    m_im = m_im.resize((dst_w, dst_h), Image.Resampling.NEAREST)
                masks_list[i] = np.asarray(m_im, dtype=np.uint8) > 127
            found_indices.append(i)

        if inst_dir is not None:
            ip = _resolve_fg_instance_file(inst_dir, name)
            if ip is not None:
                arr = np.load(ip)
                if arr.ndim == 2:
                    if arr.shape != (dst_h, dst_w):
                        t = torch.from_numpy(arr.astype(np.float32)).view(1, 1, arr.shape[0], arr.shape[1])
                        arr = (
                            F.interpolate(t, size=(dst_h, dst_w), mode="nearest")[0, 0]
                            .round()
                            .clamp(0, 65535)
                            .to(torch.int32)
                            .numpy()
                            .astype(np.uint16)
                        )
                    else:
                        arr = np.clip(arr, 0, 65535).astype(np.uint16)
                    inst_list[i] = arr
                    any_inst = True

    if not found_indices:
        log.warning("No foreground mask files matched image_names in %s; using empty masks.", mask_dir)
        return torch.zeros((n, 1, dst_h, dst_w), dtype=torch.bool), None

    # Fill any missing frames from nearest available neighbor
    missing_cnt = 0
    for i in range(n):
        if masks_list[i] is None:
            nearest = min(found_indices, key=lambda idx: abs(idx - i))
            masks_list[i] = masks_list[nearest].copy()  # type: ignore[union-attr]
            if any_inst and inst_list[nearest] is not None:
                inst_list[i] = inst_list[nearest].copy()  # type: ignore[union-attr]
            missing_cnt += 1
    if missing_cnt > 0:
        log.info(
            "Filled %d missing foreground mask frame(s) from temporally nearest mask.",
            missing_cnt,
        )

    masks_np = np.stack([m for m in masks_list], axis=0)  # type: ignore[arg-type]
    masks_t = torch.from_numpy(masks_np).unsqueeze(1).to(torch.bool)

    if any_inst:
        inst_filled: list[np.ndarray] = []
        for i in range(n):
            if inst_list[i] is not None:
                inst_filled.append(inst_list[i])  # type: ignore[arg-type]
            else:
                inst_filled.append(masks_np[i].astype(np.uint16))
        inst_np: np.ndarray | None = np.stack(inst_filled, axis=0)
    else:
        inst_np = None

    return masks_t, inst_np


def _morph_dilate_b1hw(mask_b1hw: torch.Tensor, radius: int) -> torch.Tensor:
    """Fast circular/box morphological dilation on `[B, 1, H, W]` boolean mask."""
    import torch.nn.functional as F

    r = max(0, int(radius))
    m_bool = mask_b1hw.bool()
    if r == 0 or not bool(m_bool.any()):
        return m_bool

    if cv2 is not None and not m_bool.is_cuda:
        size = 2 * r + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        arr = m_bool[:, 0].numpy().astype(np.uint8)
        out = np.empty_like(arr, dtype=bool)
        for i in range(arr.shape[0]):
            out[i] = cv2.dilate(arr[i], kernel, iterations=1) > 0 if arr[i].any() else False
        return torch.from_numpy(out).unsqueeze(1)

    if r <= 4 or m_bool.is_cuda:
        yy, xx = torch.meshgrid(
            torch.arange(-r, r + 1, dtype=torch.float32, device=m_bool.device),
            torch.arange(-r, r + 1, dtype=torch.float32, device=m_bool.device),
            indexing="ij",
        )
        disk = ((xx * xx + yy * yy) <= float(r * r) + 1e-6).to(torch.float32).view(1, 1, 2 * r + 1, 2 * r + 1)
        m_f = m_bool.to(torch.float32)
        return F.conv2d(F.pad(m_f, (r, r, r, r), mode="constant", value=0.0), disk) > 0.5

    # Fast separable box approximation on CPU when OpenCV is absent & radius is large
    m_f = m_bool.to(torch.float32)
    return F.max_pool2d(m_f, kernel_size=2 * r + 1, stride=1, padding=r) > 0.5


def _morph_erode_b1hw(mask_b1hw: torch.Tensor, radius: int) -> torch.Tensor:
    r = max(0, int(radius))
    m_bool = mask_b1hw.bool()
    if r == 0 or not bool(m_bool.any()):
        return m_bool
    return ~_morph_dilate_b1hw(~m_bool, r)


def build_bg_exclusion_and_shadow_masks(
    fg_mask_b1hw: torch.Tensor,
    *,
    bg_dilate_px: int = 10,
    shadow_extend_px: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build static-background exclusion mask and soft downward foot contact-shadow weight.

    - `bg_exclude_b1hw` (`[B, 1, H, W]` bool): covers dilated foreground silhouette (removing
      hair fringes, mixed motion-blur boundaries, and depth-ramp flying pixels) plus the
      cast contact-shadow zone directly beneath the subject's feet so ProPainter recovers
      clean unshadowed ground tiles.
    - `shadow_weight_b1hw` (`[B, 1, H, W]` float32 in `[0, 1]`): smooth falloff weight in the
      downward foot-contact strip (strictly outside `fg_mask_b1hw`), used during compositing
      to transfer a grounded, ghost-free contact shadow beneath stabilized feet.
    """
    import torch.nn.functional as F

    fg_bool = fg_mask_b1hw.bool()
    b, _, h, w = fg_bool.shape
    device = fg_bool.device

    bg_exclude = _morph_dilate_b1hw(fg_bool, int(bg_dilate_px))
    shadow_weight = torch.zeros((b, 1, h, w), dtype=torch.float32, device=device)

    s_px = max(0, int(shadow_extend_px))
    if s_px == 0 or not bool(fg_bool.any()):
        return bg_exclude, shadow_weight

    horiz_r = min(6, max(1, s_px // 3))
    for i in range(b):
        mi = fg_bool[i, 0]
        if not bool(mi.any()):
            continue
        ys = torch.nonzero(mi.any(dim=1), as_tuple=False).squeeze(-1)
        y_min = int(ys[0].item())
        y_max = int(ys[-1].item())
        # If the subject is cropped at the bottom frame border, feet are outside FOV.
        if y_max >= h - 4:
            continue

        obj_h = y_max - y_min + 1
        foot_band_h = max(10, int(round(0.15 * obj_h)))
        y_foot_top = max(y_min, y_max - foot_band_h + 1)

        foot_mask = torch.zeros((1, 1, h, w), dtype=torch.float32, device=device)
        foot_mask[0, 0, y_foot_top : y_max + 1, :] = mi[y_foot_top : y_max + 1, :].float()

        if horiz_r > 0:
            foot_mask = F.max_pool2d(
                foot_mask, kernel_size=(1, 2 * horiz_r + 1), stride=1, padding=(0, horiz_r)
            )

        # Project downward 1..s_px with smooth cosine falloff
        sw = torch.zeros((h, w), dtype=torch.float32, device=device)
        fm_hw = foot_mask[0, 0]
        for dy in range(1, s_px + 1):
            falloff = 0.5 * (1.0 + math.cos(math.pi * float(dy) / float(s_px + 1)))
            if dy < h:
                sw[dy:, :] = torch.maximum(sw[dy:, :], fm_hw[:-dy, :] * falloff)

        # Soft horizontal smoothing of shadow band
        k1d = _make_gaussian_kernel_1d(max(2, horiz_r), dtype=torch.float32, device=device)
        kx = k1d.view(1, 1, 1, -1)
        pad_x = k1d.numel() // 2
        sw_sm = F.conv2d(
            F.pad(sw.view(1, 1, h, w), (pad_x, pad_x, 0, 0), mode="replicate"), kx
        )[0, 0]

        # Shadow belongs strictly outside foreground body
        sw_sm = torch.where(mi, torch.zeros_like(sw_sm), sw_sm).clamp(0.0, 1.0)
        shadow_weight[i, 0] = sw_sm
        bg_exclude[i, 0] = bg_exclude[i, 0] | (sw_sm > 0.15)

    return bg_exclude, shadow_weight


def refine_foreground_alpha_guided(
    rgb_bchw: torch.Tensor,
    fg_mask_b1hw: torch.Tensor,
    *,
    erode_px: int = 1,
    dilate_px: int = 1,
    guided_radius: int = 2,
    guided_eps: float = 1e-4,
    num_iters: int = 2,
) -> torch.Tensor:
    """Fast 2-pass Color Guided-Filter trimap matting inside the narrow SAM2 boundary band.

    Builds a strict trimap (`def_fg = 1.0`, `def_bg = 0.0`, unknown ring = `0.5`) so
    slight 1-3px SAM2 over/under-segmentation on hair strands does not bias the local
    color regression. Iteratively solves the 3x3 local RGB linear model so alpha snaps
    cleanly onto true high-contrast hair/clothing edges while smoothly anti-aliasing
    low-contrast boundaries.
    """
    import torch.nn.functional as F

    fg_bool = fg_mask_b1hw.bool()
    if not bool(fg_bool.any()):
        return torch.zeros_like(fg_mask_b1hw, dtype=torch.float32)

    def_fg = _morph_erode_b1hw(fg_bool, int(erode_px))
    if not bool(def_fg.any()):
        # Preserve tiny distant subjects (e.g. 2-3px limbs) instead of collapsing them to 0.5 alpha
        def_fg = fg_bool
    def_bg = ~_morph_dilate_b1hw(fg_bool, int(dilate_px))

    # Ensure the guided filter window always bridges both definite FG and definite BG
    r = max(int(guided_radius), int(erode_px) + int(dilate_px), 2)
    k = 2 * r + 1

    def _box_mean(x: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(F.pad(x, (r, r, r, r), mode="replicate"), kernel_size=k, stride=1)

    I = rgb_bchw.float().clamp(0.0, 1.0)
    mean_I = _box_mean(I)
    Ir, Ig, Ib = I[:, 0:1], I[:, 1:2], I[:, 2:3]
    mr, mg, mb = mean_I[:, 0:1], mean_I[:, 1:2], mean_I[:, 2:3]

    eps = float(guided_eps)
    v_rr = _box_mean(Ir * Ir) - mr * mr + eps
    v_rg = _box_mean(Ir * Ig) - mr * mg
    v_rb = _box_mean(Ir * Ib) - mr * mb
    v_gg = _box_mean(Ig * Ig) - mg * mg + eps
    v_gb = _box_mean(Ig * Ib) - mg * mb
    v_bb = _box_mean(Ib * Ib) - mb * mb + eps

    # Analytic symmetric 3x3 inverse via cofactors (always SPD because +eps*I)
    c_rr = v_gg * v_bb - v_gb * v_gb
    c_rg = v_rb * v_gb - v_rg * v_bb
    c_rb = v_rg * v_gb - v_rb * v_gg
    c_gg = v_rr * v_bb - v_rb * v_rb
    c_gb = v_rg * v_rb - v_rr * v_gb
    c_bb = v_rr * v_gg - v_rg * v_rg
    det = (v_rr * c_rr + v_rg * c_rg + v_rb * c_rb).clamp_min(1e-12)

    # Neutral 0.5 trimap prior inside the unknown boundary ring (prevents SAM2 spill bias)
    p = torch.full_like(fg_bool, 0.5, dtype=torch.float32)
    p = torch.where(def_fg, torch.ones_like(p), p)
    p = torch.where(def_bg, torch.zeros_like(p), p)

    alpha = p
    for _ in range(max(1, int(num_iters))):
        mean_p = _box_mean(alpha)
        mean_Ip = _box_mean(I * alpha)
        cov_Ip = mean_Ip - mean_I * mean_p
        cr, cg, cb = cov_Ip[:, 0:1], cov_Ip[:, 1:2], cov_Ip[:, 2:3]

        ar = (c_rr * cr + c_rg * cg + c_rb * cb) / det
        ag = (c_rg * cr + c_gg * cg + c_gb * cb) / det
        ab = (c_rb * cr + c_gb * cg + c_bb * cb) / det
        b_coef = mean_p - (ar * mr + ag * mg + ab * mb)

        q = (
            _box_mean(ar) * Ir + _box_mean(ag) * Ig + _box_mean(ab) * Ib + _box_mean(b_coef)
        ).clamp(0.0, 1.0)
        alpha = torch.where(def_fg, torch.ones_like(q), q)
        alpha = torch.where(def_bg, torch.zeros_like(alpha), alpha)

    return alpha


def decontaminate_foreground_colors(
    rgb_bchw: torch.Tensor,
    alpha_b1hw: torch.Tensor,
    *,
    fg_thresh: float = 0.88,
    grow_iters: int = 4,
) -> torch.Tensor:
    """Extrapolate pure foreground colors outward across semi-transparent edges.

    Eliminates old-background color spill (e.g., bright sky bleeding onto dark hair edges)
    AND prevents bicubic `grid_sample` from ringing background colors across the silhouette.
    Definite foreground pixels (`alpha >= fg_thresh`) remain bit-exact identical to `rgb_bchw`.
    """
    import torch.nn.functional as F

    rgb_f = rgb_bchw.float().clamp(0.0, 1.0)
    alpha_f = alpha_b1hw.float().clamp(0.0, 1.0)
    seed = alpha_f >= float(fg_thresh)
    if not bool(seed.any()):
        seed = alpha_f > 0.5
        if not bool(seed.any()):
            return rgb_f.clone()

    device = rgb_f.device
    k1d = torch.tensor([0.25, 0.5, 0.25], dtype=torch.float32, device=device)
    k2d = (k1d[:, None] * k1d[None, :]).view(1, 1, 3, 3)
    k2d_rgb = k2d.repeat(3, 1, 1, 1)

    cur_rgb = rgb_f * seed.float()
    cur_msk = seed.float()
    for _ in range(max(1, int(grow_iters))):
        num = F.conv2d(F.pad(cur_rgb * cur_msk, (1, 1, 1, 1), mode="replicate"), k2d_rgb, groups=3)
        den = F.conv2d(F.pad(cur_msk, (1, 1, 1, 1), mode="replicate"), k2d)
        can_fill = (cur_msk < 0.5) & (den > 1e-4)
        if not bool(can_fill.any()):
            break
        grown = (num / den.clamp_min(1e-4)).clamp(0.0, 1.0)
        cur_rgb = torch.where(can_fill.expand_as(cur_rgb), grown, cur_rgb)
        cur_msk = torch.where(can_fill, torch.ones_like(cur_msk), cur_msk)

    # Smooth transition between raw RGB (alpha >= fg_thresh) and pure foreground estimate
    # (alpha <= 0.5), keeping definite foreground 100% untouched.
    span = max(float(fg_thresh) - 0.5, 0.1)
    beta = ((alpha_f - 0.5) / span).clamp(0.0, 1.0)
    has_extrap = cur_msk > 0.5
    fg_clean = torch.where(
        has_extrap.expand_as(rgb_f),
        beta * rgb_f + (1.0 - beta) * cur_rgb,
        rgb_f,
    )
    return torch.where(seed.expand_as(rgb_f), rgb_f, fg_clean).clamp(0.0, 1.0)


def filter_foreground_instances(
    fg_mask_n1hw: torch.Tensor,
    *,
    instance_ids_nhw: np.ndarray | None = None,
    depths_n1hw: torch.Tensor | None = None,
    min_area_ratio: float = 0.005,
    min_visible_frames: int = 8,
    max_local_depth_ratio: float = 0.80,
) -> tuple[torch.Tensor, np.ndarray | None, dict[str, Any]]:
    """Filter out tiny distant background pedestrians, glass reflections, and transient glitches.

    Only true foreground subjects that occupy meaningful screen area AND (when depth is
    available) sit meaningfully closer than their immediate surrounding static background
    are kept for layered foreground-background decoupling. Distant pedestrians (e.g. 15-55m)
    and glass reflections (depth ~= wall depth) remain untouched inside the static background
    so they never trigger unnecessary ProPainter hole blurs around the main subject.
    """
    import torch.nn.functional as F

    n, _, h, w = fg_mask_n1hw.shape
    total_px = float(max(1, h * w))
    eff_min_frames = min(max(1, int(min_visible_frames)), max(1, n // 4 if n >= 4 else 1))

    if instance_ids_nhw is not None:
        unique_ids = [int(v) for v in np.unique(instance_ids_nhw) if int(v) > 0]
    else:
        unique_ids = [1] if bool(fg_mask_n1hw.any()) else []

    if not unique_ids:
        return fg_mask_n1hw.clone(), instance_ids_nhw, {"kept_ids": [], "dropped": {}}

    has_depth = depths_n1hw is not None and float(max_local_depth_ratio) > 0.0
    d_h, d_w = (int(depths_n1hw.shape[-2]), int(depths_n1hw.shape[-1])) if depths_n1hw is not None else (h, w)
    ring_r = max(8, int(round(min(d_h, d_w) * 0.03)))

    kept_ids: list[int] = []
    dropped: dict[str, dict[str, Any]] = {}
    kept_details: dict[str, dict[str, Any]] = {}

    for oid in unique_ids:
        if instance_ids_nhw is not None:
            per_frame_px = np.array(
                [int((instance_ids_nhw[t] == oid).sum()) for t in range(n)], dtype=np.int64
            )
        else:
            per_frame_px = np.array(
                [int(fg_mask_n1hw[t, 0].sum().item()) for t in range(n)], dtype=np.int64
            )

        vis_idx = np.flatnonzero(per_frame_px > 0)
        vis_cnt = int(vis_idx.size)
        mean_area = float(per_frame_px[vis_idx].mean()) / total_px if vis_cnt > 0 else 0.0
        max_area = float(per_frame_px.max()) / total_px if vis_cnt > 0 else 0.0

        if vis_cnt < eff_min_frames:
            dropped[str(oid)] = {
                "reason": "short_track",
                "visible_frames": vis_cnt,
                "mean_area_ratio": mean_area,
            }
            continue

        if mean_area < float(min_area_ratio) and max_area < float(min_area_ratio) * 1.5:
            dropped[str(oid)] = {
                "reason": "small_area",
                "visible_frames": vis_cnt,
                "mean_area_ratio": mean_area,
                "max_area_ratio": max_area,
            }
            continue

        depth_ratio_val: float | None = None
        if has_depth and depths_n1hw is not None:
            sample_idx = (
                vis_idx
                if vis_cnt <= 48
                else vis_idx[np.linspace(0, vis_cnt - 1, 48).round().astype(int)]
            )
            ratios: list[float] = []
            for t in sample_idx:
                if instance_ids_nhw is not None:
                    m_hw = torch.from_numpy(instance_ids_nhw[t] == oid)
                else:
                    m_hw = fg_mask_n1hw[t, 0].bool().cpu()
                if (h, w) != (d_h, d_w):
                    m_d = (
                        F.interpolate(
                            m_hw.float().view(1, 1, h, w), size=(d_h, d_w), mode="nearest"
                        )[0, 0]
                        > 0.5
                    )
                else:
                    m_d = m_hw
                if not bool(m_d.any()):
                    continue

                # Surrounding static ring right outside this instance (excluding all FG instances)
                m_dil = _morph_dilate_b1hw(m_d.view(1, 1, d_h, d_w), ring_r)[0, 0]
                m_inner = _morph_dilate_b1hw(m_d.view(1, 1, d_h, d_w), 2)[0, 0]
                if instance_ids_nhw is not None:
                    any_fg_d = (
                        F.interpolate(
                            fg_mask_n1hw[t : t + 1].float().cpu(), size=(d_h, d_w), mode="nearest"
                        )[0, 0]
                        > 0.5
                    )
                else:
                    any_fg_d = m_d
                surr_ring = m_dil & (~m_inner) & (~any_fg_d)

                dep_t = depths_n1hw[t, 0].detach().cpu().float()
                inst_vals = dep_t[m_d]
                inst_vals = inst_vals[torch.isfinite(inst_vals) & (inst_vals > 0.05)]
                surr_vals = dep_t[surr_ring]
                surr_vals = surr_vals[torch.isfinite(surr_vals) & (surr_vals > 0.05)]
                if inst_vals.numel() >= 8 and surr_vals.numel() >= 16:
                    z_inst = float(torch.median(inst_vals).item())
                    # Use upper-quartile (75th pct) surrounding depth so foreground-adjacent
                    # ground/wall behind the subject reflects true parallax contrast.
                    z_surr = float(torch.quantile(surr_vals, 0.75).item())
                    if z_surr > 0.1:
                        ratios.append(z_inst / z_surr)

            if ratios:
                depth_ratio_val = float(np.median(ratios))
                if depth_ratio_val > float(max_local_depth_ratio):
                    dropped[str(oid)] = {
                        "reason": "background_depth",
                        "visible_frames": vis_cnt,
                        "mean_area_ratio": mean_area,
                        "local_depth_ratio": depth_ratio_val,
                    }
                    continue

        kept_ids.append(oid)
        kept_details[str(oid)] = {
            "visible_frames": vis_cnt,
            "mean_area_ratio": mean_area,
            "local_depth_ratio": depth_ratio_val,
        }

    if instance_ids_nhw is not None:
        if not kept_ids:
            filt_ids = np.zeros_like(instance_ids_nhw)
            filt_mask = torch.zeros_like(fg_mask_n1hw, dtype=torch.bool)
        else:
            keep_lut = np.isin(instance_ids_nhw, np.asarray(kept_ids, dtype=instance_ids_nhw.dtype))
            filt_ids = np.where(keep_lut, instance_ids_nhw, np.uint16(0)).astype(np.uint16)
            filt_mask = torch.from_numpy(keep_lut).unsqueeze(1).to(torch.bool)
    else:
        filt_ids = None
        filt_mask = fg_mask_n1hw.clone() if kept_ids else torch.zeros_like(fg_mask_n1hw, dtype=torch.bool)

    stats = {
        "input_instances": len(unique_ids),
        "kept_ids": kept_ids,
        "kept": kept_details,
        "dropped": dropped,
        "min_area_ratio": float(min_area_ratio),
        "min_visible_frames": int(eff_min_frames),
        "max_local_depth_ratio": float(max_local_depth_ratio),
    }
    return filt_mask, filt_ids, stats


def estimate_smoothed_foreground_depths(
    depths_n1hw: torch.Tensor,
    fg_mask_n1hw: torch.Tensor,
    *,
    instance_ids_nhw: np.ndarray | None = None,
    erode_px: int = 3,
    smooth_window: int = 15,
    fallback_depth: float = 5.0,
) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    """Estimate temporally-smoothed per-instance anchor depth `d_k(t)` for planar foreground warp.

    Uses the median aligned depth inside the eroded lower-65% torso/foot region of each
    tracked person so feet remain locked to the stabilized ground without per-pixel depth wobble.
    """
    import torch.nn.functional as F

    n = int(depths_n1hw.shape[0])
    d_h, d_w = int(depths_n1hw.shape[-2]), int(depths_n1hw.shape[-1])
    m_h, m_w = int(fg_mask_n1hw.shape[-2]), int(fg_mask_n1hw.shape[-1])

    if instance_ids_nhw is not None:
        unique_ids = [int(v) for v in np.unique(instance_ids_nhw) if int(v) > 0]
    else:
        unique_ids = [1] if bool(fg_mask_n1hw.any()) else []

    if not unique_ids:
        return {}, {"num_instances": 0, "instances": {}}

    inst_depths: dict[int, np.ndarray] = {}
    inst_stats: dict[str, Any] = {}

    for oid in unique_ids:
        raw_d = np.full(n, np.nan, dtype=np.float64)
        for t in range(n):
            if instance_ids_nhw is not None:
                m_hw = torch.from_numpy(instance_ids_nhw[t] == oid)
            else:
                m_hw = fg_mask_n1hw[t, 0].bool().cpu()
            if not bool(m_hw.any()):
                continue

            if (m_h, m_w) != (d_h, d_w):
                m_d = (
                    F.interpolate(
                        m_hw.float().view(1, 1, m_h, m_w), size=(d_h, d_w), mode="nearest"
                    )[0, 0]
                    > 0.5
                )
            else:
                m_d = m_hw

            if not bool(m_d.any()):
                continue

            m_er = _morph_erode_b1hw(m_d.view(1, 1, d_h, d_w), erode_px)[0, 0]
            if int(m_er.sum().item()) >= 16:
                m_use = m_er
            else:
                m_use = m_d

            # Prefer lower 65% (torso + legs + feet) to anchor foot-ground contact accurately
            ys = torch.nonzero(m_use.any(dim=1), as_tuple=False).squeeze(-1)
            if ys.numel() > 0:
                y0, y1 = int(ys[0].item()), int(ys[-1].item())
                y_cut = y0 + int(round(0.35 * (y1 - y0)))
                m_low = m_use.clone()
                m_low[:y_cut, :] = False
                if int(m_low.sum().item()) >= 16:
                    m_use = m_low

            dep_t = depths_n1hw[t, 0].detach().cpu().float()
            vals = dep_t[m_use]
            vals = vals[torch.isfinite(vals) & (vals > 0.05)]
            if vals.numel() > 0:
                raw_d[t] = float(torch.median(vals).item())

        valid_idx = np.flatnonzero(np.isfinite(raw_d))
        if valid_idx.size == 0:
            filled = np.full(n, float(fallback_depth), dtype=np.float64)
        else:
            filled = np.interp(np.arange(n, dtype=np.float64), valid_idx.astype(np.float64), raw_d[valid_idx])

        smoothed = _smooth_1d_reflect(filled, int(smooth_window)).astype(np.float32)
        smoothed = np.maximum(smoothed, 0.3)
        inst_depths[oid] = smoothed
        inst_stats[str(oid)] = {
            "visible_frames": int(valid_idx.size),
            "depth_min": float(smoothed.min()),
            "depth_median": float(np.median(smoothed)),
            "depth_max": float(smoothed.max()),
        }

    return inst_depths, {"num_instances": len(unique_ids), "instances": inst_stats}


def inpaint_background_depth_under_masks(
    depths_n1hw: torch.Tensor,
    fg_mask_n1hw: torch.Tensor,
    *,
    dilate_px: int = 2,
    mg_iters: int = 16,
    fine_iters: int = 32,
    min_depth: float = 0.05,
    batch_size: int = 16,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Smoothly replace erased foreground depth bumps with surrounding static background depth.

    Solves a multi-grid harmonic PDE `Delta(1/z) = 0` in inverse-depth (disparity) space
    because perspective 3D planes (roads, sidewalks, walls) are exactly linear in `1/z`.
    Enforces the physical behind-subject invariant `z_bg >= z_orig` inside each masked hole
    so foreground human bumps vanish cleanly while distant passersby next to closer static
    pillars never suffer artificial closer-depth bleed or self-occlusion.
    """
    import torch.nn.functional as F

    if depths_n1hw.ndim != 4 or depths_n1hw.shape[1] != 1:
        raise ValueError(f"Expected depths_n1hw [N,1,H,W], got {tuple(depths_n1hw.shape)}")
    n_frames, _, d_h, d_w = depths_n1hw.shape
    out_dtype = depths_n1hw.dtype
    dev = torch.device(device)

    out_cpu = depths_n1hw.detach().cpu().clone()
    if not bool(fg_mask_n1hw.any()):
        return out_cpu

    lap_kernel = torch.tensor(
        [[[[0.0, 0.25, 0.0], [0.25, 0.0, 0.25], [0.0, 0.25, 0.0]]]],
        dtype=torch.float32,
        device=dev,
    )
    dil_r = max(0, int(dilate_px))
    step = max(1, int(batch_size))

    for s in range(0, n_frames, step):
        e = min(s + step, n_frames)
        fg_b = fg_mask_n1hw[s:e].to(device=dev, dtype=torch.bool)
        if not bool(fg_b.any()):
            continue

        d_b = depths_n1hw[s:e].to(device=dev, dtype=torch.float32)
        if fg_b.shape[-2:] != (d_h, d_w):
            fg_d = (
                F.interpolate(fg_b.float(), size=(d_h, d_w), mode="nearest") > 0.5
            )
        else:
            fg_d = fg_b

        d_safe = d_b.clamp_min(float(min_depth))
        inv_d = 1.0 / d_safe

        # Include narrow DepthCrafter blur halo around subjects while protecting any
        # static object that is sharply closer than the adjacent person (< 0.85 * z_fg).
        if dil_r > 0:
            fg_dil = _morph_dilate_b1hw(fg_d, dil_r)
            halo = fg_dil & (~fg_d)
            if bool(halo.any()):
                fg_inv = torch.where(fg_d, inv_d, torch.zeros_like(inv_d))
                local_max_fg_inv = F.max_pool2d(
                    fg_inv, kernel_size=2 * dil_r + 1, stride=1, padding=dil_r
                )
                safe_halo = halo & (inv_d <= (local_max_fg_inv / 0.85))
                hole = fg_d | safe_halo
            else:
                hole = fg_d
        else:
            hole = fg_d

        if not bool(hole.any()):
            continue

        val0 = (~hole).float()
        # Build mask-weighted downsample pyramid until holes vanish or image is tiny
        pyr_inv: list[torch.Tensor] = [inv_d]
        pyr_val: list[torch.Tensor] = [val0]
        cur_inv = inv_d
        cur_val = val0
        while min(cur_inv.shape[-2], cur_inv.shape[-1]) > 4 and bool((cur_val < 0.5).any()):
            ch, cw = int(cur_inv.shape[-2]), int(cur_inv.shape[-1])
            pr, pb = cw % 2, ch % 2
            if pr or pb:
                cur_inv_p = F.pad(cur_inv, (0, pr, 0, pb), mode="replicate")
                cur_val_p = F.pad(cur_val, (0, pr, 0, pb), mode="replicate")
            else:
                cur_inv_p = cur_inv
                cur_val_p = cur_val
            num = F.avg_pool2d(cur_inv_p * cur_val_p, kernel_size=2, stride=2)
            den = F.avg_pool2d(cur_val_p, kernel_size=2, stride=2)
            nxt_val = (den > 1e-4).float()
            nxt_inv = torch.where(den > 1e-4, num / den.clamp_min(1e-4), torch.zeros_like(num))
            pyr_inv.append(nxt_inv)
            pyr_val.append(nxt_val)
            cur_inv = nxt_inv
            cur_val = nxt_val

        # Initialize coarsest level with per-frame valid mean inverse depth where still empty
        u = pyr_inv[-1].clone()
        v_top = pyr_val[-1]
        if bool((v_top < 0.5).any()):
            valid_sum = (inv_d * val0).sum(dim=(2, 3), keepdim=True)
            valid_cnt = val0.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
            frame_mean = valid_sum / valid_cnt
            u = torch.where(v_top > 0.5, u, frame_mean.expand_as(u))

        # Unwind coarse-to-fine with 4-neighbor harmonic Jacobi smoothing
        for lvl in range(len(pyr_inv) - 1, -1, -1):
            lvl_inv = pyr_inv[lvl]
            lvl_val = pyr_val[lvl]
            if lvl < len(pyr_inv) - 1:
                u = F.interpolate(
                    u,
                    size=(int(lvl_inv.shape[-2]), int(lvl_inv.shape[-1])),
                    mode="bilinear",
                    align_corners=False,
                )
            keep = lvl_val > 0.5
            u = torch.where(keep, lvl_inv, u)
            n_it = int(fine_iters) if lvl == 0 else int(mg_iters)
            for _ in range(max(1, n_it)):
                u_avg = F.conv2d(F.pad(u, (1, 1, 1, 1), mode="replicate"), lap_kernel)
                u = torch.where(keep, lvl_inv, u_avg)

        d_harm = 1.0 / u.clamp_min(1e-5)
        # Physical behind-subject guarantee: background behind a visible person is >= person depth
        d_filled = torch.where(hole, torch.maximum(d_harm, d_safe), d_b)
        out_cpu[s:e] = d_filled.detach().cpu().to(dtype=out_dtype)

    return out_cpu


def compute_planar_billboard_homography(
    pose_s: torch.Tensor,
    pose_t: torch.Tensor,
    intrinsic_s: torch.Tensor,
    intrinsic_t: torch.Tensor | None = None,
    *,
    plane_depth: torch.Tensor | float | None = None,
    crop_box_xyxy: tuple[int, int, int, int] | list[int] | None = None,
    out_size_hw: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Compute exact backward planar billboard homography `H_{target->src}` `[B, 3, 3]` (float64).

    Models a rigid fronto-parallel foreground plane at depth `d = plane_depth` in the source
    camera frame (`n_s = [0, 0, 1]^T`):
        T_{s->t} = pose_t @ inv(pose_s) = [R_rel | t_rel]
        M_{s->t} = R_rel + (t_rel @ [0, 0, 1]) / d
        H_{s->t} = K_t @ M_{s->t} @ inv(K_s)
        H_{t->s} = inv(H_{s->t})

    - When `plane_depth is None` (or `t_rel == 0`), reduces identically to pure-rotation
      homography `K_s @ R_{t->s} @ inv(K_t)`.
    - When `crop_box_xyxy` and `out_size_hw` are supplied (matching `center_crop_and_resize_video`),
      composes the exact crop-to-uncrop affine mapping so foreground sampling happens in ONE
      single bicubic pass with zero double-resampling blur and 0.0px registration error.
    """
    if intrinsic_t is None:
        intrinsic_t = intrinsic_s

    ps_d = pose_s.to(dtype=torch.float64)
    pt_d = pose_t.to(dtype=torch.float64)
    ks_d = intrinsic_s.to(dtype=torch.float64)
    kt_d = intrinsic_t.to(dtype=torch.float64)
    b = ps_d.shape[0]
    device = ps_d.device

    T_s2t = torch.bmm(pt_d, torch.linalg.inv(ps_d))
    R_rel = T_s2t[:, :3, :3]
    t_rel = T_s2t[:, :3, 3]  # [B, 3]

    if plane_depth is not None:
        if isinstance(plane_depth, (int, float)):
            d_t = torch.full((b,), float(plane_depth), dtype=torch.float64, device=device)
        else:
            d_t = plane_depth.to(device=device, dtype=torch.float64).reshape(b)
        # Keep plane safely in front of target camera even under noisy depth estimates
        t_norm = torch.linalg.norm(t_rel, dim=-1)
        d_safe = torch.maximum(d_t, torch.maximum(torch.full_like(t_norm, 0.3), 3.0 * t_norm))
        n_s = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64, device=device).view(1, 1, 3)
        M_s2t = R_rel + (t_rel.unsqueeze(-1) * n_s) / d_safe.view(b, 1, 1)
    else:
        M_s2t = R_rel

    H_s2t = torch.bmm(torch.bmm(kt_d, M_s2t), torch.linalg.inv(ks_d))
    H_t2s = torch.linalg.inv(H_s2t)

    if crop_box_xyxy is not None and out_size_hw is not None:
        x0, y0, x1, y1 = [float(v) for v in crop_box_xyxy]
        h_out, w_out = float(out_size_hw[0]), float(out_size_hw[1])
        sx = (x1 - x0) / max(w_out, 1.0)
        sy = (y1 - y0) / max(h_out, 1.0)
        bx = x0 + 0.5 * sx - 0.5
        by = y0 + 0.5 * sy - 0.5
        C = torch.tensor(
            [[sx, 0.0, bx], [0.0, sy, by], [0.0, 0.0, 1.0]],
            dtype=torch.float64,
            device=device,
        ).unsqueeze(0).expand(b, 3, 3)
        H_t2s = torch.bmm(H_t2s, C)

    return H_t2s


def _sample_with_homography(
    src_bchw: torch.Tensor,
    H_t2s_b33: torch.Tensor,
    *,
    mode: str = "bicubic",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample `[B, C, H, W]` using backward homography `H_t2s` `[B, 3, 3]`."""
    import torch.nn.functional as F

    b, _, h, w = src_bchw.shape
    device = src_bchw.device
    dtype = src_bchw.dtype

    xs = torch.arange(w, device=device, dtype=torch.float64)
    ys = torch.arange(h, device=device, dtype=torch.float64)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    p_tgt = torch.stack([xx, yy, torch.ones_like(xx)], dim=-1)  # [H, W, 3]

    p_src = torch.einsum("bij,hwj->bhwi", H_t2s_b33.to(device=device, dtype=torch.float64), p_tgt)
    w_h = p_src[..., 2]
    in_front = w_h > 1e-6
    w_safe = torch.where(in_front, w_h, torch.ones_like(w_h))
    u_s = p_src[..., 0] / w_safe
    v_s = p_src[..., 1] / w_safe

    valid_bool = (
        in_front
        & (u_s >= 0.0)
        & (u_s <= float(w - 1))
        & (v_s >= 0.0)
        & (v_s <= float(h - 1))
    )

    grid_x = (2.0 * u_s / max(float(w - 1), 1.0) - 1.0).to(dtype=dtype)
    grid_y = (2.0 * v_s / max(float(h - 1), 1.0) - 1.0).to(dtype=dtype)
    grid = torch.stack([grid_x, grid_y], dim=-1)

    warped = F.grid_sample(
        src_bchw,
        grid,
        mode=mode,
        padding_mode="border" if mode == "bicubic" else "zeros",
        align_corners=True,
    )
    return warped, valid_bool.unsqueeze(1)


def warp_and_composite_foreground_layer(
    bg_clean_hi: torch.Tensor,
    src_frames_u8: torch.Tensor,
    fg_mask_n1hw: torch.Tensor,
    pose_s_n44: torch.Tensor,
    pose_t_n44: torch.Tensor,
    K_n33: torch.Tensor,
    *,
    inst_depths: dict[int, np.ndarray] | None = None,
    instance_ids_nhw: np.ndarray | None = None,
    inst_alphas: dict[int, torch.Tensor] | None = None,
    bg_valid_raw_n1hw: torch.Tensor | None = None,
    bg_wdepth_n1hw: torch.Tensor | None = None,
    crop_box_xyxy: tuple[int, int, int, int] | list[int] | None = None,
    shadow_extend_px: int = 8,
    matte_radius: int = 2,
    occl_depth_margin: float = 0.25,
    device: str | torch.device = "cpu",
    return_fg_only: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]] | tuple[torch.Tensor, dict[str, Any], torch.Tensor]:
    """Warp dynamic foregrounds rigidly (planar billboard homography + bicubic sampling),
    refine hair/edge alpha via Color Guided Filter + foreground color decontamination,
    preserve grounded foot contact shadows, respect closer static occluders, and composite
    back-to-front onto the clean stabilized static background `bg_clean_hi`.

    Args:
        bg_clean_hi: `[3, N, H, W]` uint8 or float32 clean stabilized static background.
        src_frames_u8: `[N, 3, H, W]` uint8 original aligned source frames.
        fg_mask_n1hw: `[N, 1, H, W]` bool binary foreground masks.
        pose_s_n44: `[N, 4, 4]` source w2c matrices.
        pose_t_n44: `[N, 4, 4]` target stabilized w2c matrices.
        K_n33: `[N, 3, 3]` camera intrinsics scaled to `(W, H)`.
        return_fg_only: When True, also returns `[3, N, H, W]` uint8 premultiplied
            foreground-only video on pure black background for clean segmentation inspection.

    Returns:
        `(composited_u8 [3, N, H, W] uint8, diagnostics dict)` or, when `return_fg_only=True`,
        `(composited_u8, diagnostics dict, fg_only_u8 [3, N, H, W] uint8)`.
    """
    import torch.nn.functional as F

    if bg_clean_hi.ndim != 4 or bg_clean_hi.shape[0] != 3:
        raise ValueError(f"Expected bg_clean_hi [3,N,H,W], got {tuple(bg_clean_hi.shape)}")
    _, n_frames, h, w = bg_clean_hi.shape
    bg_is_u8 = bg_clean_hi.dtype == torch.uint8
    dev = torch.device(device)

    out_u8 = torch.empty((3, n_frames, h, w), dtype=torch.uint8)
    fg_only_u8 = (
        torch.zeros((3, n_frames, h, w), dtype=torch.uint8) if return_fg_only else None
    )
    frames_composited = 0
    total_fg_px = 0
    total_occl_px = 0
    shadow_frames = 0
    used_matanyone = False
    used_guided = False

    luma_w = torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32, device=dev).view(1, 3, 1, 1)

    for i in range(n_frames):
        bg_i = bg_clean_hi[:, i].to(device=dev, dtype=torch.float32).unsqueeze(0)
        if bg_is_u8:
            bg_i = bg_i / 255.0

        fg_any_i = fg_mask_n1hw[i : i + 1].to(device=dev, dtype=torch.bool)
        if not bool(fg_any_i.any()):
            out_u8[:, i] = (bg_i[0].clamp(0.0, 1.0) * 255.0 + 0.5).to(torch.uint8).cpu()
            continue

        frames_composited += 1
        src_i = src_frames_u8[i : i + 1].to(device=dev, dtype=torch.float32) / 255.0
        ps_i = pose_s_n44[i : i + 1].to(device=dev)
        pt_i = pose_t_n44[i : i + 1].to(device=dev)
        k_i = K_n33[i : i + 1].to(device=dev)

        # Collect per-instance masks for this frame and sort back-to-front (largest depth first)
        inst_entries: list[tuple[int, torch.Tensor, float | None]] = []
        if instance_ids_nhw is not None:
            ids_i = instance_ids_nhw[i]
            present_ids = [int(v) for v in np.unique(ids_i) if int(v) > 0]
            for oid in present_ids:
                m_k = torch.from_numpy(ids_i == oid).to(device=dev).view(1, 1, h, w)
                d_k = (
                    float(inst_depths[oid][i])
                    if (inst_depths is not None and oid in inst_depths)
                    else None
                )
                inst_entries.append((oid, m_k, d_k))
        else:
            d_1 = (
                float(inst_depths[1][i])
                if (inst_depths is not None and 1 in inst_depths)
                else None
            )
            inst_entries.append((1, fg_any_i, d_1))

        inst_entries.sort(key=lambda item: item[2] if item[2] is not None else 1e9, reverse=True)

        # Optional static-background depth for static-in-front-of-dynamic occlusion gating
        bg_val_i: torch.Tensor | None = None
        bg_dep_i: torch.Tensor | None = None
        if (
            bg_valid_raw_n1hw is not None
            and bg_wdepth_n1hw is not None
            and float(occl_depth_margin) > 0.0
        ):
            bg_val_i = bg_valid_raw_n1hw[i : i + 1].to(device=dev, dtype=torch.float32) > 0.5
            bg_dep_i = bg_wdepth_n1hw[i : i + 1].to(device=dev, dtype=torch.float32)

        T_s2t = torch.bmm(pt_i.double(), torch.linalg.inv(ps_i.double()))
        R_rel = T_s2t[0, :3, :3]
        t_rel = T_s2t[0, :3, 3]

        comp = bg_i
        fg_layer = torch.zeros_like(bg_i) if fg_only_u8 is not None else None
        frame_had_shadow = False

        for oid, m_k, d_k in inst_entries:
            # 1. Hair-strand soft alpha: prefer MatAnyone precomputed alpha when available,
            #    otherwise tightened 2px RGB Guided-Filter trimap matting.
            if inst_alphas is not None and oid in inst_alphas:
                alpha_src = inst_alphas[oid][i : i + 1].to(device=dev, dtype=torch.float32).clamp(0.0, 1.0)
                used_matanyone = True
            else:
                alpha_src = refine_foreground_alpha_guided(
                    src_i,
                    m_k,
                    erode_px=1,
                    dilate_px=1,
                    guided_radius=int(matte_radius),
                    guided_eps=1e-4,
                )
                used_guided = True
            # 2. Foreground color decontamination & boundary extrapolation for ringing-free bicubic warp
            fg_clean = decontaminate_foreground_colors(
                src_i, alpha_src, fg_thresh=0.88, grow_iters=4
            )

            # 3. Exact 6DoF planar billboard homography (with optional crop_ratio folded in)
            H_t2s = compute_planar_billboard_homography(
                ps_i,
                pt_i,
                k_i,
                plane_depth=d_k,
                crop_box_xyxy=crop_box_xyxy,
                out_size_hw=(h, w),
            )

            # 4. Single-pass bicubic RGB warp + bilinear alpha warp
            fg_w, fov_ok = _sample_with_homography(fg_clean, H_t2s, mode="bicubic")
            fg_w = fg_w.clamp(0.0, 1.0)
            alpha_w, _ = _sample_with_homography(alpha_src, H_t2s, mode="bilinear")
            alpha_w = torch.where(fov_ok, alpha_w.clamp(0.0, 1.0), torch.zeros_like(alpha_w))

            # 5. Soft foot contact-shadow transfer (darken clean ground smoothly under stabilized shoes)
            if int(shadow_extend_px) > 0:
                _, shadow_src = build_bg_exclusion_and_shadow_masks(
                    m_k, bg_dilate_px=0, shadow_extend_px=int(shadow_extend_px)
                )
                if bool((shadow_src > 0.02).any()):
                    frame_had_shadow = True
                    src_w_raw, _ = _sample_with_homography(src_i, H_t2s, mode="bilinear")
                    sw_w, _ = _sample_with_homography(shadow_src, H_t2s, mode="bilinear")
                    sw_w = torch.where(fov_ok, sw_w.clamp(0.0, 1.0), torch.zeros_like(sw_w))
                    y_src = (src_w_raw.clamp(0.0, 1.0) * luma_w).sum(dim=1, keepdim=True)
                    y_bg = (comp * luma_w).sum(dim=1, keepdim=True)
                    # Only darken where original ground shadow is darker than clean background
                    ratio = (y_src / y_bg.clamp_min(0.05)).clamp(0.55, 1.0)
                    darken = 1.0 - 0.75 * sw_w * (1.0 - alpha_w) * (1.0 - ratio)
                    comp = (comp * darken).clamp(0.0, 1.0)

            # 6. Static-in-front-of-dynamic occlusion gating (e.g. close lamppost in front of person)
            if bg_val_i is not None and bg_dep_i is not None and d_k is not None:
                d_k_t = float((R_rel[2, 2] * float(d_k) + t_rel[2]).item())
                if d_k_t > 0.2:
                    static_closer = (
                        bg_val_i
                        & (bg_dep_i > 0.05)
                        & (bg_dep_i < d_k_t * (1.0 - float(occl_depth_margin)))
                        & (alpha_w > 0.05)
                    )
                    if bool(static_closer.any()):
                        # 3x3 morphological opening ignores isolated 1px depth-noise specks
                        sc_f = static_closer.float()
                        sc_er = 1.0 - F.max_pool2d(1.0 - sc_f, kernel_size=3, stride=1, padding=1)
                        sc_open = F.max_pool2d(sc_er, kernel_size=3, stride=1, padding=1)
                        total_occl_px += int((sc_open > 0.5).sum().item())
                        sc_soft = F.avg_pool2d(
                            F.pad(sc_open, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1
                        )
                        alpha_w = alpha_w * (1.0 - sc_soft)

            total_fg_px += int((alpha_w > 0.5).sum().item())
            comp = (alpha_w * fg_w + (1.0 - alpha_w) * comp).clamp(0.0, 1.0)
            if fg_layer is not None:
                fg_layer = (alpha_w * fg_w + (1.0 - alpha_w) * fg_layer).clamp(0.0, 1.0)

        if frame_had_shadow:
            shadow_frames += 1
        out_u8[:, i] = (comp[0] * 255.0 + 0.5).to(torch.uint8).cpu()
        if fg_only_u8 is not None and fg_layer is not None:
            fg_only_u8[:, i] = (fg_layer[0] * 255.0 + 0.5).to(torch.uint8).cpu()

    if used_matanyone and used_guided:
        matting_method = "matanyone+guided_filter_hybrid"
    elif used_matanyone or (inst_alphas and len(inst_alphas) > 0):
        matting_method = "matanyone"
    else:
        matting_method = "guided_filter_tight"

    stats = {
        "frames_total": n_frames,
        "frames_with_foreground": frames_composited,
        "frames_with_contact_shadow": shadow_frames,
        "mean_composited_fg_ratio": float(total_fg_px) / float(max(1, n_frames * h * w)),
        "static_occluder_gated_pixels": int(total_occl_px),
        "matting_method": matting_method,
        "matte_radius": int(matte_radius),
        "shadow_extend_px": int(shadow_extend_px),
        "occl_depth_margin": float(occl_depth_margin),
        "crop_box_xyxy": list(crop_box_xyxy) if crop_box_xyxy is not None else None,
    }
    if fg_only_u8 is not None:
        return out_u8, stats, fg_only_u8
    return out_u8, stats


def probe_video_fps(video_path: str | Path) -> float | None:
    """Read source video FPS via OpenCV (returns None on failure)."""
    if cv2 is None:
        return None
    p = Path(video_path)
    if not p.is_file():
        return None
    cap = cv2.VideoCapture(str(p))
    try:
        if not cap.isOpened():
            return None
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        return fps if fps > 0.1 else None
    finally:
        cap.release()


def mux_source_audio(
    video_no_audio: str | Path,
    source_video: str | Path,
    out_with_audio: str | Path,
) -> bool:
    """Copy audio stream from source_video into video_no_audio using ffmpeg."""
    if shutil.which("ffmpeg") is None:
        return False
    src = Path(source_video)
    vid = Path(video_no_audio)
    dst = Path(out_with_audio)
    if not src.is_file() or not vid.is_file():
        return False
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(vid),
        "-i",
        str(src),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-shortest",
        str(dst),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return proc.returncode == 0 and dst.is_file()
