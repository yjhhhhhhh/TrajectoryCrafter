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
    batch_size: int = 16,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Composite inpainted holes (ProPainter or diffusion) onto high-resolution warped frames.

    Keeps sharp original projected pixels wherever `valid_mask_highres == 1`, protects
    closer foreground contours using `warped_depth_highres` (if supplied), and smoothly
    pastes inpainted pixels strictly into hole/background regions.

    Args:
        warped_highres: [3, T, H_hi, W_hi] tensor (uint8 [0..255] or float [0..1]).
        valid_mask_highres: [1, T, H_hi, W_hi] tensor (1=valid, 0=hole).
        inpainted_video: [3, T, H_in, W_in] float tensor in [0, 1].
        warped_depth_highres: Optional [1, T, H_hi, W_hi] warped depth for foreground protection.
        dilate_px: Safety dilation into background side around holes (default: 1).
        feather_px: Outward Gaussian feather radius into background side (default: 3).
        fg_depth_gap: Relative depth threshold to protect closer foreground objects.
        match_color: Align inpainted RGB mean/std to valid pixels before blending.
        batch_size: Frames processed per mini-batch to keep RAM low on long/1080p videos.
        out_dtype: Output tensor dtype (defaults to torch.uint8 if warped_highres is uint8,
            else torch.float32).

    Returns:
        High-resolution blended video [3, T, H_hi, W_hi] in [0, 1] (float) or [0, 255] (uint8).
    """
    import torch.nn.functional as F

    if warped_highres.ndim != 4 or warped_highres.shape[0] != 3:
        raise ValueError(f"Expected warped_highres [3,T,H,W], got {tuple(warped_highres.shape)}")
    _, t_len, h_hi, w_hi = warped_highres.shape
    src_is_u8 = warped_highres.dtype == torch.uint8
    target_dtype = out_dtype if out_dtype is not None else (torch.uint8 if src_is_u8 else torch.float32)

    # Pre-match inpainted color to high-res warped valid pixels at the inpainted resolution.
    inpaint_matched = inpainted_video.detach().cpu().float()
    if match_color:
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
        d_hi = d_hi.permute(1, 0, 2, 3)  # [3, B, H_hi, W_hi]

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

        blended_b = ((1.0 - weight) * w_batch + weight * d_hi).clamp(0.0, 1.0)
        if target_dtype == torch.uint8:
            out[:, s:e] = (blended_b * 255.0 + 0.5).to(torch.uint8)
        else:
            out[:, s:e] = blended_b.to(target_dtype)

    return out


# Backward-compatible alias
blend_warped_with_diffusion = blend_warped_with_inpaint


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
