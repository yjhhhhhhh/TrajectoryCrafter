from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

try:
    import cv2
except ImportError:
    cv2 = None

from models.propainter_runner import (
    ChunkSpec,
    round_multiple_of_8,
    valid_mask_to_propainter_masks,
)
from models.stabilize_utils import (
    compute_foreground_protection_mask,
    downsample_masked_video_and_mask,
    prefill_holes_for_inpaint_input,
)

log = logging.getLogger(__name__)

# Upstream DiffuEraser enforces `n_total_frames >= 22`; pad/extend to >= 24 for safety.
MIN_DIFFUERASER_CHUNK_FRAMES = 24


class DiffuEraserError(RuntimeError):
    """Raised when DiffuEraser subprocess execution fails across all retry tiers."""


@dataclass
class DiffuEraserRunConfig:
    diffueraser_root: Path
    python_exe: str | None = None
    worker_script: Path | None = None
    weights_dir: Path | None = None
    propainter_weights_fallback: Path | None = None
    ckpt: str = "2-Step"
    max_img_size: int = 960
    mask_dilate: int = 0
    diffueraser_mask_dilation: int = 8
    fg_depth_gap: float = 0.18
    subvideo_length: int = 50
    neighbor_length: int = 10
    ref_stride: int = 10
    chunk_core_frames: int = 150
    chunk_context_frames: int = 16
    fps: float = 30.0
    seed: int = 42
    blended: bool = True
    prefill_holes: bool = True
    onion_peel_prior: bool = False
    flow_only_prior_mask: bool = False
    prompt: str | None = None
    negative_prompt: str | None = None
    guidance_scale: float | None = None
    keep_attempts: bool = False
    retry_settings: list[tuple[int, int, int, int]] | None = None


def compute_diffueraser_chunks(
    total_frames: int,
    core_frames: int = 150,
    context_frames: int = 16,
    min_work_frames: int = MIN_DIFFUERASER_CHUNK_FRAMES,
) -> list[ChunkSpec]:
    """Split `[0, total_frames)` into non-overlapping core spans with symmetric context windows.

    Ensures every chunk's `[work_start, work_end)` covers at least `min(total_frames, min_work_frames)`
    frames so short tail chunks never trigger DiffuEraser's `< 22 frames` error.
    """
    if total_frames <= 0:
        return []
    core = max(1, int(core_frames))
    ctx = max(0, int(context_frames))
    min_w = min(total_frames, max(1, int(min_work_frames)))

    chunks: list[ChunkSpec] = []
    core_start = 0
    idx = 0
    while core_start < total_frames:
        core_end = min(total_frames, core_start + core)
        work_start = max(0, core_start - ctx)
        work_end = min(total_frames, core_end + ctx)
        if (work_end - work_start) < min_w:
            deficit = min_w - (work_end - work_start)
            shift_left = min(work_start, deficit)
            work_start -= shift_left
            deficit -= shift_left
            if deficit > 0:
                work_end = min(total_frames, work_end + deficit)
        chunks.append(
            ChunkSpec(
                chunk_idx=idx,
                core_start=core_start,
                core_end=core_end,
                work_start=work_start,
                work_end=work_end,
            )
        )
        core_start = core_end
        idx += 1
    return chunks


def build_diffueraser_retry_schedule(
    cfg: DiffuEraserRunConfig,
) -> list[tuple[int, int, int, int]]:
    """Build deduplicated OOM fallback tiers: `(max_img_size, subvideo_length, neighbor_length, ref_stride)`."""
    if cfg.retry_settings:
        raw = [
            (max(256, min(1920, int(m))), max(4, int(sv)), max(2, int(nb)), max(2, int(rs)))
            for m, sv, nb, rs in cfg.retry_settings
        ]
    else:
        m0 = max(256, min(1920, int(cfg.max_img_size)))
        sv0 = max(4, int(cfg.subvideo_length))
        nb0 = max(2, int(cfg.neighbor_length))
        rs0 = max(2, int(cfg.ref_stride))
        raw = [(m0, sv0, nb0, rs0)]
        if m0 > 960:
            raw.append((960, min(sv0, 40), min(nb0, 10), max(rs0, 10)))
        raw.extend([
            (min(m0, 768), min(sv0, 30), min(nb0, 8), max(rs0, 12)),
            (min(m0, 640), min(sv0, 24), min(nb0, 6), max(rs0, 14)),
            (min(m0, 512), min(sv0, 16), min(nb0, 6), max(rs0, 16)),
        ])

    dedup: list[tuple[int, int, int, int]] = []
    for item in raw:
        if item not in dedup:
            dedup.append(item)
    return dedup


def resolve_diffueraser_weights(
    diffueraser_root: Path,
    weights_dir: Path | None = None,
    propainter_weights_fallback: Path | None = None,
) -> dict[str, Path]:
    """Locate the 5 required DiffuEraser weight folders across `<root>/weights` and custom dirs."""
    roots: list[Path] = []
    if weights_dir is not None:
        roots.append(Path(weights_dir).expanduser().resolve())
    roots.append((diffueraser_root / "weights").resolve())

    def _has_weight_payload(d: Path, require_pth: bool = False) -> bool:
        if not d.is_dir():
            return False
        entries = list(d.iterdir())
        if not entries:
            return False
        if require_pth:
            # Avoid matching DiffuEraser's own Python source folder `<root>/propainter/`
            return any(
                p.is_file() and p.suffix.lower() in {".pth", ".pt", ".ckpt", ".safetensors", ".bin"}
                for p in entries
            )
        return True

    def _find_dir(
        names: list[str],
        extra_candidates: list[Path] | None = None,
        require_pth: bool = False,
    ) -> Path | None:
        cands: list[Path] = []
        for r in roots:
            for n in names:
                cands.append(r / n)
        if extra_candidates:
            cands.extend(extra_candidates)
        for c in cands:
            if _has_weight_payload(c, require_pth=require_pth):
                return c.resolve()
        return None

    base_model = _find_dir(["stable-diffusion-v1-5", "sd15", "runwayml/stable-diffusion-v1-5"])
    vae_dir = _find_dir(["sd-vae-ft-mse", "vae"])
    de_dir = _find_dir(["diffuEraser", "diffueraser", "DiffuEraser"])
    pcm_dir = _find_dir(["PCM_Weights", "pcm_weights"])

    pp_extras: list[Path] = []
    if propainter_weights_fallback is not None:
        pp_fb = Path(propainter_weights_fallback).expanduser().resolve()
        pp_extras.extend([pp_fb / "weights", pp_fb])
    pp_dir = _find_dir(
        ["propainter", "ProPainter"], extra_candidates=pp_extras, require_pth=True
    )

    missing: list[str] = []
    resolved: dict[str, Path] = {}
    for key, found, expected in (
        ("base_model_path", base_model, "stable-diffusion-v1-5"),
        ("vae_path", vae_dir, "sd-vae-ft-mse"),
        ("diffueraser_path", de_dir, "diffuEraser"),
        ("pcm_weights_dir", pcm_dir, "PCM_Weights"),
        ("propainter_model_dir", pp_dir, "propainter"),
    ):
        if found is None:
            missing.append(expected)
        else:
            resolved[key] = found

    if missing:
        searched = ", ".join(str(r) for r in roots)
        raise DiffuEraserError(
            f"Missing DiffuEraser weight subdirectories: {missing}. "
            f"Searched under: [{searched}]. "
            "Download weights following https://github.com/lixiaowen-xw/DiffuEraser into "
            "`<DiffuEraser>/weights/` or pass `--diffueraser_weights_dir <dir>`."
        )
    return resolved


def _is_oom_output(stdout: str) -> bool:
    s = (stdout or "").lower()
    return any(
        token in s
        for token in (
            "out of memory",
            "cuda out of memory",
            "cuda error: out of memory",
            "cudnn_status_alloc_failed",
            "cublas_status_alloc_failed",
            "alloc_failed",
            "oom",
        )
    )


def _write_rgb_video_mp4(frames_thwc_u8: np.ndarray, dst: Path, fps: int = 25) -> None:
    """Write uint8 RGB `[T, H, W, 3]` video with exact integer `fps` readable by torchvision & cv2."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(frames_thwc_u8, dtype=np.uint8)
    try:
        import torchvision

        torchvision.io.write_video(
            str(dst),
            torch.from_numpy(arr),
            fps=int(fps),
            video_codec="h264",
            options={"crf": "10"},
        )
        return
    except Exception:
        pass

    if cv2 is not None:
        _, h, w, _ = arr.shape
        writer = cv2.VideoWriter(
            str(dst), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h)
        )
        if writer.isOpened():
            for t in range(arr.shape[0]):
                writer.write(cv2.cvtColor(arr[t], cv2.COLOR_RGB2BGR))
            writer.release()
            return

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is not None:
        _, h, w, _ = arr.shape
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{w}x{h}",
                "-r",
                str(int(fps)),
                "-i",
                "pipe:0",
                "-c:v",
                "libx264",
                "-crf",
                "10",
                "-pix_fmt",
                "yuv420p",
                str(dst),
            ],
            input=arr.tobytes(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if proc.returncode == 0 and dst.is_file():
            return
        raise DiffuEraserError(
            f"ffmpeg failed writing {dst} (rc={proc.returncode}): {proc.stderr.decode('utf-8', 'replace')}"
        )

    raise DiffuEraserError(
        f"Neither torchvision.io.write_video, cv2, nor ffmpeg available to write {dst}."
    )


def _read_rgb_video_mp4(src: Path, expected_frames: int, dst_wh: tuple[int, int]) -> np.ndarray:
    """Read RGB video frames `[T, H, W, 3]` uint8 and resize cleanly to `dst_wh=(W, H)`."""
    w, h = dst_wh
    frames: list[np.ndarray] = []

    if cv2 is not None:
        cap = cv2.VideoCapture(str(src))
        if cap.isOpened():
            while True:
                ret, bgr = cap.read()
                if not ret:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if (rgb.shape[1], rgb.shape[0]) != (w, h):
                    rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_CUBIC)
                frames.append(rgb)
            cap.release()

    if not frames:
        try:
            import torchvision

            vframes, _, _ = torchvision.io.read_video(str(src), pts_unit="sec")
            arr = vframes.numpy()
            for t in range(arr.shape[0]):
                im = Image.fromarray(arr[t], mode="RGB")
                if im.size != (w, h):
                    im = im.resize((w, h), Image.Resampling.BICUBIC)
                frames.append(np.asarray(im, dtype=np.uint8))
        except Exception:
            pass

    if not frames:
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is not None:
            proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-v",
                    "error",
                    "-i",
                    str(src),
                    "-vf",
                    f"scale={w}:{h}:flags=bicubic",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "pipe:1",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            if proc.returncode == 0 and proc.stdout:
                frame_bytes = w * h * 3
                n_read = len(proc.stdout) // frame_bytes
                if n_read > 0:
                    raw = np.frombuffer(
                        proc.stdout[: n_read * frame_bytes], dtype=np.uint8
                    ).reshape(n_read, h, w, 3)
                    frames = [raw[t].copy() for t in range(n_read)]

    if len(frames) < expected_frames:
        raise DiffuEraserError(
            f"DiffuEraser output video {src} has only {len(frames)} frames, expected >= {expected_frames}."
        )
    return np.stack(frames[:expected_frames], axis=0)


def _run_streaming_subprocess(cmd: list[str], cwd: Path) -> tuple[int, str]:
    sys.stdout.flush()
    sys.stderr.flush()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        errors="replace",
    )
    all_lines: list[str] = []
    tail: deque[str] = deque(maxlen=200)
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            all_lines.append(line)
            tail.append(line)
            sys.stdout.write(line)
            sys.stdout.flush()
        rc = proc.wait()
    except KeyboardInterrupt:
        log.warning("Interrupted by user; terminating DiffuEraser worker (pid=%d)...", proc.pid)
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        raise
    finally:
        if proc.stdout is not None:
            proc.stdout.close()
    return rc, "".join(all_lines)


def run_diffueraser_inpainting(
    warped_highres: torch.Tensor,
    valid_mask_highres: torch.Tensor,
    work_dir: str | Path,
    cfg: DiffuEraserRunConfig,
    *,
    warped_depth_highres: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Run DiffuEraser as an isolated subprocess to inpaint holes in 3D-warped frames.

    Args:
        warped_highres: `[3, T, H, W]` uint8 `[0..255]` or float `[0..1]`.
        valid_mask_highres: `[1, T, H, W]` float/half (1=valid pixel, 0=hole).
        work_dir: Temporary workspace directory for chunk MP4 I/O.
        cfg: DiffuEraserRunConfig.
        warped_depth_highres: Optional `[1, T, H, W]` warped depth for foreground protection.

    Returns:
        `(inpainted_video [3, T, H_base, W_base] float32 in [0, 1], metadata dict)`
    """
    if warped_highres.ndim != 4 or warped_highres.shape[0] != 3:
        raise ValueError(
            f"Expected warped_highres [3, T, H, W], got {tuple(warped_highres.shape)}"
        )
    _, n_frames, h_hi, w_hi = warped_highres.shape
    if valid_mask_highres.shape != (1, n_frames, h_hi, w_hi):
        raise ValueError(
            f"valid_mask_highres shape {tuple(valid_mask_highres.shape)} != {(1, n_frames, h_hi, w_hi)}"
        )

    root = Path(cfg.diffueraser_root).expanduser().resolve()
    if not root.is_dir():
        raise DiffuEraserError(f"DiffuEraser root directory does not exist: {root}")
    if not (root / "diffueraser" / "diffueraser.py").is_file():
        raise DiffuEraserError(
            f"Invalid DiffuEraser root (missing diffueraser/diffueraser.py): {root}"
        )

    worker_script = (
        Path(cfg.worker_script).expanduser().resolve()
        if cfg.worker_script is not None
        else (Path(__file__).resolve().parent / "diffueraser_worker.py")
    )
    if not worker_script.is_file():
        raise DiffuEraserError(f"DiffuEraser worker script not found: {worker_script}")

    weights = resolve_diffueraser_weights(
        root,
        weights_dir=cfg.weights_dir,
        propainter_weights_fallback=cfg.propainter_weights_fallback,
    )
    python_exe = cfg.python_exe or sys.executable

    # Cap working video resolution cleanly to multiple of 8 <= max_img_size.
    src_is_u8 = warped_highres.dtype == torch.uint8
    cap = max(256, min(1920, int(cfg.max_img_size)))
    long_edge = max(w_hi, h_hi)
    if long_edge > cap:
        s_cap = float(cap) / float(long_edge)
        base_w = round_multiple_of_8(w_hi * s_cap)
        base_h = round_multiple_of_8(h_hi * s_cap)
    else:
        base_w = round_multiple_of_8(w_hi)
        base_h = round_multiple_of_8(h_hi)

    # Downsample mask & depth to (base_h, base_w).
    # When `prefill_holes=False` (pre-warp raw video person erasure), mirror official
    # `diffueraser.py::read_mask` nearest resizing so masks match official runs bit-for-bit.
    if (base_h, base_w) != (h_hi, w_hi):
        valid_base = torch.empty((1, n_frames, base_h, base_w), dtype=torch.float32)
        depth_base = (
            torch.empty((1, n_frames, base_h, base_w), dtype=torch.float32)
            if warped_depth_highres is not None
            else None
        )
        for s in range(0, n_frames, 32):
            e = min(s + 32, n_frames)
            vb = valid_mask_highres[:, s:e].permute(1, 0, 2, 3).detach().cpu().float()
            db = (
                warped_depth_highres[:, s:e].permute(1, 0, 2, 3).detach().cpu().float()
                if warped_depth_highres is not None
                else None
            )
            if cfg.prefill_holes:
                _, vb_ds, db_ds = downsample_masked_video_and_mask(
                    torch.zeros((e - s, 1, h_hi, w_hi), dtype=torch.float32),
                    vb,
                    (base_h, base_w),
                    depth_b1hw=db,
                )
            else:
                vb_ds = (
                    F.interpolate(vb, size=(base_h, base_w), mode="nearest") > 0.5
                ).float()
                db_ds = (
                    F.interpolate(db, size=(base_h, base_w), mode="nearest")
                    if db is not None
                    else None
                )
            valid_base[:, s:e] = vb_ds.permute(1, 0, 2, 3)
            if depth_base is not None and db_ds is not None:
                depth_base[:, s:e] = db_ds.permute(1, 0, 2, 3)
    else:
        valid_base = (valid_mask_highres.detach().cpu().float() > 0.5).float()
        depth_base = (
            warped_depth_highres.detach().cpu().float()
            if warped_depth_highres is not None
            else None
        )

    fg_gap = float(cfg.fg_depth_gap)
    de_masks = valid_mask_to_propainter_masks(
        valid_base,
        dilate_px=int(cfg.mask_dilate),
        warped_depth_highres=depth_base,
        fg_depth_gap=fg_gap,
    )
    raw_hole_ratio = float((valid_base < 0.5).float().mean().item())
    dilated_hole_ratio = float((de_masks > 127).mean())

    work_dir = Path(work_dir)
    attempts_root = work_dir / "attempts"
    shutil.rmtree(work_dir, ignore_errors=True)
    attempts_root.mkdir(parents=True, exist_ok=True)

    chunks = compute_diffueraser_chunks(
        total_frames=n_frames,
        core_frames=int(cfg.chunk_core_frames),
        context_frames=int(cfg.chunk_context_frames),
        min_work_frames=MIN_DIFFUERASER_CHUNK_FRAMES,
    )
    schedule = build_diffueraser_retry_schedule(cfg)

    print(
        f"==> [DiffuEraser] frames={n_frames} (warp={w_hi}x{h_hi}, base={base_w}x{base_h}), "
        f"chunks={len(chunks)} (core={cfg.chunk_core_frames}, ctx={cfg.chunk_context_frames}), "
        f"ckpt={cfg.ckpt}, raw_hole={raw_hole_ratio*100:.2f}%, "
        f"dilated_hole={dilated_hole_ratio*100:.2f}% (pre_dilate={cfg.mask_dilate}px, "
        f"de_dilate={cfg.diffueraser_mask_dilation})"
    )

    # Pre-build base-resolution RGB frames once:
    # - `prefill_holes=True` (warped video with black holes): mask-normalized downsample + push-pull prefill
    # - `prefill_holes=False` (raw unwarped video for official pre-warp person erasure): clean bicubic
    #   downsample of genuine RGB frames with zero push-pull distortion (matches official run_diffueraser.py)
    protect_r = max(int(cfg.mask_dilate) + 3, 6)
    base_rgb_u8 = np.empty((n_frames, base_h, base_w, 3), dtype=np.uint8)
    for g_s in range(0, n_frames, 16):
        g_e = min(g_s + 16, n_frames)
        rgb_b = warped_highres[:, g_s:g_e].permute(1, 0, 2, 3).detach().cpu().float()
        if src_is_u8:
            rgb_b = rgb_b / 255.0
        if cfg.prefill_holes:
            val_hi_b = valid_mask_highres[:, g_s:g_e].permute(1, 0, 2, 3).detach().cpu().float()
            if (base_h, base_w) != (h_hi, w_hi):
                rgb_base_b, val_base_b, _ = downsample_masked_video_and_mask(
                    rgb_b, val_hi_b, (base_h, base_w)
                )
            else:
                rgb_base_b = rgb_b
                val_base_b = (val_hi_b > 0.5).float()

            fg_prot_b = None
            if depth_base is not None:
                dep_b = depth_base[:, g_s:g_e].permute(1, 0, 2, 3).detach().cpu().float()
                fg_prot_b = compute_foreground_protection_mask(
                    val_base_b,
                    dep_b,
                    protect_radius=protect_r,
                    fg_depth_gap=fg_gap,
                )

            rgb_clean_b = prefill_holes_for_inpaint_input(
                rgb_base_b,
                val_base_b,
                fg_protect_b1hw=fg_prot_b,
                smooth_passes=2,
            )
        else:
            if (base_h, base_w) != (h_hi, w_hi):
                rgb_clean_b = F.interpolate(
                    rgb_b, size=(base_h, base_w), mode="bicubic", align_corners=False
                ).clamp(0.0, 1.0)
            else:
                rgb_clean_b = rgb_b.clamp(0.0, 1.0)
        arr = (rgb_clean_b.clamp(0.0, 1.0).permute(0, 2, 3, 1).numpy() * 255.0 + 0.5).astype(
            np.uint8
        )
        base_rgb_u8[g_s:g_e] = arr

    # Use an exact integer internal FPS for temporary chunk MP4s so video/mask/priori FPS
    # match bit-for-bit inside DiffuEraser (output video still uses original out_fps).
    io_fps = 25

    failures: list[dict[str, Any]] = []
    for attempt_idx, (max_sz, subvid_len, neigh_len, ref_stride) in enumerate(schedule, start=1):
        attempt_dir = attempts_root / f"attempt_{attempt_idx:02d}_max{max_sz}"
        shutil.rmtree(attempt_dir, ignore_errors=True)
        attempt_dir.mkdir(parents=True, exist_ok=True)

        print(
            f"==> [DiffuEraser] Attempt {attempt_idx}/{len(schedule)}: "
            f"max_img_size={max_sz}, subvideo={subvid_len}, neighbor={neigh_len}, "
            f"ref_stride={ref_stride}, ckpt={cfg.ckpt}"
        )

        result_tensor = torch.empty((3, n_frames, base_h, base_w), dtype=torch.float32)
        skipped_chunks = 0
        manifest_entries: list[dict[str, Any]] = []
        active_chunks: list[tuple[ChunkSpec, Path, int]] = []

        # Cap chunk input video size to current attempt's `max_sz` so BOTH Stage 1 ProPainter
        # and Stage 2 DiffuEraser actually downscale cleanly on OOM fallback attempts.
        base_long = max(base_w, base_h)
        if base_long > max_sz:
            s_att = float(max_sz) / float(base_long)
            att_w = round_multiple_of_8(base_w * s_att)
            att_h = round_multiple_of_8(base_h * s_att)
        else:
            att_w, att_h = base_w, base_h

        for chunk in chunks:
            if not bool((de_masks[chunk.core_start : chunk.core_end] > 127).any()):
                src_slice = torch.from_numpy(
                    base_rgb_u8[chunk.core_start : chunk.core_end]
                ).permute(3, 0, 1, 2).float() / 255.0
                result_tensor[:, chunk.core_start : chunk.core_end] = src_slice
                skipped_chunks += 1
                print(
                    f"    chunk {chunk.chunk_idx + 1}/{len(chunks)} "
                    f"core=[{chunk.core_start}..{chunk.core_end - 1}]: 0% hole, skipped."
                )
                continue

            chunk_dir = attempt_dir / f"chunk_{chunk.chunk_idx + 1:04d}"
            chunk_dir.mkdir(parents=True, exist_ok=True)
            vid_mp4 = chunk_dir / "input_video.mp4"
            msk_mp4 = chunk_dir / "input_mask.mp4"
            pri_mp4 = chunk_dir / "priori.mp4"
            dz_msk_mp4 = chunk_dir / "deadzone_mask.mp4"
            out_mp4 = chunk_dir / "diffueraser_result.mp4"

            vid_slice = base_rgb_u8[chunk.work_start : chunk.work_end]
            msk_slice_gray = de_masks[chunk.work_start : chunk.work_end]
            if (att_w, att_h) != (base_w, base_h):
                vid_slice = np.stack(
                    [
                        np.asarray(
                            Image.fromarray(f).resize((att_w, att_h), Image.Resampling.BICUBIC),
                            dtype=np.uint8,
                        )
                        for f in vid_slice
                    ],
                    axis=0,
                )
                msk_slice_gray = np.stack(
                    [
                        np.asarray(
                            Image.fromarray(m).resize((att_w, att_h), Image.Resampling.NEAREST),
                            dtype=np.uint8,
                        )
                        for m in msk_slice_gray
                    ],
                    axis=0,
                )
            pad_tail = max(0, MIN_DIFFUERASER_CHUNK_FRAMES - vid_slice.shape[0])
            if pad_tail > 0:
                vid_slice = np.concatenate(
                    [vid_slice, np.repeat(vid_slice[-1:], pad_tail, axis=0)], axis=0
                )
                msk_slice_gray = np.concatenate(
                    [msk_slice_gray, np.repeat(msk_slice_gray[-1:], pad_tail, axis=0)], axis=0
                )
            msk_slice_rgb = np.repeat(msk_slice_gray[..., None], 3, axis=-1)

            _write_rgb_video_mp4(vid_slice, vid_mp4, fps=io_fps)
            _write_rgb_video_mp4(msk_slice_rgb, msk_mp4, fps=io_fps)

            manifest_entries.append(
                {
                    "chunk_idx": chunk.chunk_idx,
                    "video_mp4": str(vid_mp4),
                    "mask_mp4": str(msk_mp4),
                    "priori_mp4": str(pri_mp4),
                    "deadzone_mask_mp4": str(dz_msk_mp4),
                    "output_mp4": str(out_mp4),
                    "num_frames": int(vid_slice.shape[0]),
                }
            )
            active_chunks.append((chunk, out_mp4, int(vid_slice.shape[0])))

        if not manifest_entries:
            meta = {
                "backend": "diffueraser",
                "diffueraser_root": str(root),
                "attempt_used": attempt_idx,
                "max_img_size": max_sz,
                "target_resolution": [base_w, base_h],
                "warp_resolution": [w_hi, h_hi],
                "ckpt": cfg.ckpt,
                "num_chunks": len(chunks),
                "skipped_zero_hole_chunks": skipped_chunks,
                "raw_hole_ratio": raw_hole_ratio,
                "dilated_hole_ratio": dilated_hole_ratio,
                "failures_before_success": failures,
            }
            return result_tensor.clamp(0.0, 1.0), meta

        manifest_path = attempt_dir / "chunks_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest_entries, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        cmd = [
            python_exe,
            str(worker_script),
            "--diffueraser_root",
            str(root),
            "--chunks_manifest",
            str(manifest_path),
            "--base_model_path",
            str(weights["base_model_path"]),
            "--vae_path",
            str(weights["vae_path"]),
            "--diffueraser_path",
            str(weights["diffueraser_path"]),
            "--propainter_model_dir",
            str(weights["propainter_model_dir"]),
            "--pcm_weights_dir",
            str(weights["pcm_weights_dir"]),
            "--ckpt",
            str(cfg.ckpt),
            "--max_img_size",
            str(max_sz),
            "--mask_dilation_iter",
            str(max(0, int(cfg.diffueraser_mask_dilation))),
            "--ref_stride",
            str(max(1, ref_stride)),
            "--neighbor_length",
            str(max(2, neigh_len)),
            "--subvideo_length",
            str(max(4, subvid_len)),
            "--fps",
            str(io_fps),
            "--seed",
            str(int(cfg.seed)),
        ]
        if not cfg.blended:
            cmd.append("--no_blend")
        if not cfg.onion_peel_prior:
            cmd.append("--no_onion_peel_prior")
        if not cfg.flow_only_prior_mask:
            cmd.append("--no_flow_only_mask")
        if cfg.prompt and str(cfg.prompt).strip():
            cmd.extend(["--prompt", str(cfg.prompt).strip()])
        if cfg.negative_prompt and str(cfg.negative_prompt).strip():
            cmd.extend(["--negative_prompt", str(cfg.negative_prompt).strip()])
        if cfg.guidance_scale is not None:
            cmd.extend(["--guidance_scale", str(float(cfg.guidance_scale))])

        rc, stdout = _run_streaming_subprocess(cmd, cwd=root)
        (attempt_dir / "diffueraser.log").write_text(stdout, encoding="utf-8")

        if rc != 0:
            oom_flag = _is_oom_output(stdout)
            failures.append(
                {
                    "attempt": attempt_idx,
                    "returncode": rc,
                    "is_oom": oom_flag,
                    "max_img_size": max_sz,
                    "subvideo_length": subvid_len,
                    "neighbor_length": neigh_len,
                    "ref_stride": ref_stride,
                    "tail": stdout[-2000:],
                }
            )
            if not cfg.keep_attempts:
                shutil.rmtree(attempt_dir, ignore_errors=True)
            if not oom_flag:
                raise DiffuEraserError(
                    f"DiffuEraser worker failed with non-OOM error (rc={rc}):\n{stdout[-2000:]}"
                )
            log.warning(
                "DiffuEraser attempt %d hit OOM (rc=%d). Retrying lower tier...",
                attempt_idx,
                rc,
            )
            continue

        attempt_ok = True
        for chunk, out_mp4, written_frames in active_chunks:
            if not out_mp4.is_file():
                failures.append(
                    {
                        "attempt": attempt_idx,
                        "chunk": chunk.chunk_idx + 1,
                        "returncode": 0,
                        "is_oom": False,
                        "error": f"Missing output video: {out_mp4}",
                        "tail": stdout[-2000:],
                    }
                )
                attempt_ok = False
                break
            try:
                out_arr = _read_rgb_video_mp4(
                    out_mp4, expected_frames=chunk.work_len, dst_wh=(base_w, base_h)
                )
            except DiffuEraserError as exc:
                failures.append(
                    {
                        "attempt": attempt_idx,
                        "chunk": chunk.chunk_idx + 1,
                        "returncode": 0,
                        "is_oom": False,
                        "error": str(exc),
                        "tail": stdout[-2000:],
                    }
                )
                attempt_ok = False
                break

            core_off_s = chunk.core_start - chunk.work_start
            core_off_e = chunk.core_end - chunk.work_start
            core_arr = out_arr[core_off_s:core_off_e]
            result_tensor[:, chunk.core_start : chunk.core_end] = (
                torch.from_numpy(core_arr).permute(3, 0, 1, 2).float() / 255.0
            )
            _ = written_frames

        if attempt_ok:
            if not cfg.keep_attempts:
                shutil.rmtree(attempts_root, ignore_errors=True)
            meta = {
                "backend": "diffueraser",
                "diffueraser_root": str(root),
                "weights": {k: str(v) for k, v in weights.items()},
                "attempt_used": attempt_idx,
                "max_img_size": max_sz,
                "target_resolution": [base_w, base_h],
                "warp_resolution": [w_hi, h_hi],
                "ckpt": cfg.ckpt,
                "mask_dilate": int(cfg.mask_dilate),
                "diffueraser_mask_dilation": int(cfg.diffueraser_mask_dilation),
                "depth_fg_protect": depth_base is not None,
                "subvideo_length": subvid_len,
                "neighbor_length": neigh_len,
                "ref_stride": ref_stride,
                "blended": bool(cfg.blended),
                "prefill_holes": bool(cfg.prefill_holes),
                "onion_peel_prior": bool(cfg.onion_peel_prior),
                "flow_only_prior_mask": bool(cfg.flow_only_prior_mask),
                "prompt": cfg.prompt,
                "negative_prompt": cfg.negative_prompt,
                "guidance_scale": cfg.guidance_scale,
                "chunk_core_frames": int(cfg.chunk_core_frames),
                "chunk_context_frames": int(cfg.chunk_context_frames),
                "num_chunks": len(chunks),
                "skipped_zero_hole_chunks": skipped_chunks,
                "raw_hole_ratio": raw_hole_ratio,
                "dilated_hole_ratio": dilated_hole_ratio,
                "failures_before_success": failures,
            }
            return result_tensor.clamp(0.0, 1.0), meta

        if not cfg.keep_attempts:
            shutil.rmtree(attempt_dir, ignore_errors=True)

    raise DiffuEraserError(
        "All DiffuEraser retry attempts failed. Last failure:\n"
        + (json.dumps(failures[-1], indent=2, ensure_ascii=False) if failures else "no details")
    )
