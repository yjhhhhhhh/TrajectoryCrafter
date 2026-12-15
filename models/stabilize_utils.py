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
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Align DepthCrafter normalized disparity [N,1,H,W] in [0,1] to COLMAP world depth."""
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
        d_samples.append(disp_np[i, v[valid], u[valid]])
        invz_samples.append(1.0 / z[valid])

    if not d_samples:
        return _fallback("zero_valid_samples")

    x = np.concatenate(d_samples, axis=0)
    y = np.concatenate(invz_samples, axis=0)

    lo, hi = np.percentile(y, [2.0, 98.0])
    keep = (y >= lo) & (y <= hi)
    if int(np.sum(keep)) >= min_points:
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
            sol, _, _, _ = np.linalg.lstsq(A * weights[:, None], y * weights, rcond=None)
            a, b = float(sol[0]), float(sol[1])
            resid = np.abs(y - (a * x + b))
            mad = float(np.median(resid)) * 1.4826
            delta = max(1.5 * mad, 1e-5)
            weights = np.where(resid <= delta, 1.0, delta / np.maximum(resid, 1e-8))
        if a <= 1e-8:
            med_invz = float(np.median(y))
            med_d = max(float(np.median(x)), 1e-3)
            a, b = med_invz / med_d, 0.0

    pred_invz = a * disp_np + b
    min_invz = max(1.0 / float(max_depth), float(np.percentile(y, 1.0)) * 0.25)
    aligned = np.clip(1.0 / np.maximum(pred_invz, min_invz), min_depth, max_depth).astype(
        np.float32
    )

    z_gt = 1.0 / y
    z_pred = 1.0 / np.maximum(a * x + b, min_invz)
    rel_err = np.abs(z_pred - z_gt) / np.maximum(z_gt, 1e-6)
    med_err = float(np.median(rel_err))
    if med_err > 0.35:
        log.warning(
            "COLMAP depth alignment median relative error is high (%.2f). "
            "If warping looks distorted, retry with --stab_type rotation_only.",
            med_err,
        )

    stats = {
        "aligned": True,
        "num_points": int(x.size),
        "scale_a": float(a),
        "shift_b": float(b),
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


def _feather_hole_mask_batch(
    valid_mask_b: torch.Tensor,
    dilate_px: int,
    feather_px: int,
) -> torch.Tensor:
    """Build outward-feathered hole blend weight [B, 1, H, W] in [0, 1].

    - Raw hole pixels (valid_mask == 0) and their `dilate_px` safety margin receive
      weight == 1.0 (100% diffusion inpainting, zero dark hole bleeding).
    - Outside the dilated core, weight smoothly decays from 1.0 -> 0.0 over `feather_px`
      pixels into valid projected pixels.
    """
    import torch.nn.functional as F

    hole = (1.0 - valid_mask_b).clamp(0.0, 1.0)
    if float(hole.max().item()) < 1e-6:
        return torch.zeros_like(hole)

    if dilate_px > 0:
        d = int(dilate_px)
        hole_core = F.max_pool2d(hole, kernel_size=2 * d + 1, stride=1, padding=d)
    else:
        hole_core = hole

    if feather_px <= 0:
        return hole_core

    # Expand by half feather radius before Gaussian blur so transition starts at hole_core edge
    f_rad = int(feather_px)
    half_f = max(1, f_rad // 2)
    expanded = F.max_pool2d(
        hole_core, kernel_size=2 * half_f + 1, stride=1, padding=half_f
    )

    k1d = _make_gaussian_kernel_1d(f_rad, dtype=hole.dtype, device=hole.device)
    kx = k1d.view(1, 1, 1, -1)
    ky = k1d.view(1, 1, -1, 1)

    blurred = F.pad(expanded, (f_rad, f_rad, 0, 0), mode="replicate")
    blurred = F.conv2d(blurred, kx)
    blurred = F.pad(blurred, (0, 0, f_rad, f_rad), mode="replicate")
    blurred = F.conv2d(blurred, ky)

    return torch.maximum(blurred, hole_core).clamp(0.0, 1.0)


def center_crop_and_resize_video(
    video: torch.Tensor,
    valid_mask: torch.Tensor,
    crop_ratio: float,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Center-crop warped video & valid mask by `crop_ratio` and resize back to original size.

    Args:
        video: [N, C, H, W] float tensor in [0, 1].
        valid_mask: [N, 1, H, W] float tensor (1=valid, 0=hole).
        crop_ratio: Total fraction removed along each axis in [0.0, 0.4].
            E.g., 0.06 crops ~3% from left/right and ~3% from top/bottom, keeping the
            central 94% x 94% region and scaling it back to (H, W).

    Returns:
        (cropped_resized_video, cropped_resized_mask, stats_dict)
    """
    import torch.nn.functional as F

    ratio = float(crop_ratio)
    if ratio < 0.0 or ratio >= 0.5:
        raise ValueError(f"crop_ratio must lie in [0.0, 0.5), got {ratio}")

    hole_before = float((1.0 - valid_mask).clamp(0.0, 1.0).mean().item())
    if ratio <= 1e-6:
        return video, valid_mask, {
            "crop_ratio": 0.0,
            "hole_ratio_before": hole_before,
            "hole_ratio_after": hole_before,
        }

    _, _, h, w = video.shape
    dy = int(round(h * ratio * 0.5))
    dx = int(round(w * ratio * 0.5))
    dy = min(dy, max(0, (h - 16) // 2))
    dx = min(dx, max(0, (w - 16) // 2))

    y0, y1 = dy, h - dy
    x0, x1 = dx, w - dx

    vid_crop = video[:, :, y0:y1, x0:x1]
    msk_crop = valid_mask[:, :, y0:y1, x0:x1]

    vid_out = F.interpolate(
        vid_crop, size=(h, w), mode="bicubic", align_corners=False
    ).clamp(0.0, 1.0)
    msk_out = F.interpolate(msk_crop, size=(h, w), mode="nearest")
    hole_after = float((1.0 - msk_out).clamp(0.0, 1.0).mean().item())

    return vid_out, msk_out, {
        "crop_ratio": ratio,
        "crop_box_xyxy": [x0, y0, x1, y1],
        "cropped_size": [x1 - x0, y1 - y0],
        "output_size": [w, h],
        "hole_ratio_before": hole_before,
        "hole_ratio_after": hole_after,
    }


def blend_warped_with_inpaint(
    warped_highres: torch.Tensor,
    valid_mask_highres: torch.Tensor,
    inpainted_video: torch.Tensor,
    *,
    dilate_px: int = 4,
    feather_px: int = 8,
    match_color: bool = True,
    batch_size: int = 16,
) -> torch.Tensor:
    """Composite inpainted holes (ProPainter or diffusion) onto high-resolution warped frames.

    Keeps sharp original projected pixels wherever `valid_mask_highres == 1` while smoothly
    pasting color-matched inpainted content into hole/border regions.

    Args:
        warped_highres: [3, T, H_hi, W_hi] float tensor in [0, 1].
        valid_mask_highres: [1, T, H_hi, W_hi] float tensor (1=valid, 0=hole).
        inpainted_video: [3, T, H_in, W_in] float tensor in [0, 1].
        dilate_px: Safety dilation around holes to cover point-cloud edge jaggedness.
        feather_px: Outward Gaussian feather radius for seamless blending.
        match_color: Align inpainted RGB mean/std to high-res valid pixels before blending.
        batch_size: Frames processed per mini-batch to keep RAM low on long videos.

    Returns:
        High-resolution blended video [3, T, H_hi, W_hi] float32 in [0, 1].
    """
    import torch.nn.functional as F

    if warped_highres.ndim != 4 or warped_highres.shape[0] != 3:
        raise ValueError(f"Expected warped_highres [3,T,H,W], got {tuple(warped_highres.shape)}")
    _, t_len, h_hi, w_hi = warped_highres.shape

    # Pre-match inpainted color to high-res warped valid pixels at the inpainted resolution.
    inpaint_matched = inpainted_video.detach().cpu().float()
    if match_color:
        _, _, h_in, w_in = inpaint_matched.shape
        if (h_in, w_in) != (h_hi, w_hi):
            warp_ref = F.interpolate(
                warped_highres.permute(1, 0, 2, 3).float(),
                size=(h_in, w_in),
                mode="bilinear",
                align_corners=False,
            ).permute(1, 0, 2, 3)
            mask_ref = F.interpolate(
                valid_mask_highres.permute(1, 0, 2, 3).float(),
                size=(h_in, w_in),
                mode="nearest",
            ).permute(1, 0, 2, 3)
        else:
            warp_ref = warped_highres.float()
            mask_ref = valid_mask_highres.float()
        inpaint_matched = match_color_and_luminance(
            inpaint_matched, warp_ref, mask_ref, ref_smooth_window=7
        )

    out = torch.empty((3, t_len, h_hi, w_hi), dtype=torch.float32)
    step = max(1, int(batch_size))
    for s in range(0, t_len, step):
        e = min(s + step, t_len)
        w_batch = warped_highres[:, s:e].float()  # [3, B, H_hi, W_hi]
        m_batch = valid_mask_highres[:, s:e].permute(1, 0, 2, 3).float()  # [B, 1, H_hi, W_hi]
        d_batch = inpaint_matched[:, s:e].permute(1, 0, 2, 3)  # [B, 3, H_in, W_in]

        if d_batch.shape[-2:] != (h_hi, w_hi):
            d_hi = F.interpolate(
                d_batch, size=(h_hi, w_hi), mode="bicubic", align_corners=False
            ).clamp(0.0, 1.0)
        else:
            d_hi = d_batch
        d_hi = d_hi.permute(1, 0, 2, 3)  # [3, B, H_hi, W_hi]

        weight = _feather_hole_mask_batch(m_batch, dilate_px=dilate_px, feather_px=feather_px)
        weight = weight.permute(1, 0, 2, 3)  # [1, B, H_hi, W_hi]

        out[:, s:e] = ((1.0 - weight) * w_batch + weight * d_hi).clamp(0.0, 1.0)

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
