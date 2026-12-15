from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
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

log = logging.getLogger(__name__)


class ProPainterError(RuntimeError):
    """Raised when ProPainter subprocess execution fails across all retry tiers."""


@dataclass(frozen=True)
class ChunkSpec:
    chunk_idx: int
    core_start: int
    core_end: int
    work_start: int
    work_end: int

    @property
    def core_len(self) -> int:
        return self.core_end - self.core_start

    @property
    def work_len(self) -> int:
        return self.work_end - self.work_start


@dataclass
class ProPainterRunConfig:
    propainter_root: Path
    inference_script: str = "inference_propainter.py"
    python_exe: str | None = None
    scale: float = 1.0
    mask_dilate: int = 4
    subvideo_length: int = 40
    neighbor_length: int = 10
    ref_stride: int = 10
    chunk_core_frames: int = 100
    chunk_context_frames: int = 12
    fps: float = 30.0
    fp16: bool = True
    keep_attempts: bool = False
    retry_settings: list[tuple[float, int, int, int]] | None = None


def round_multiple_of_8(value: float) -> int:
    """Round spatial dimension to a multiple of 8 (>= 16) for RAFT / ProPainter."""
    return max(16, int(round(float(value) / 8.0)) * 8)


def compute_propainter_chunks(
    total_frames: int,
    core_frames: int = 100,
    context_frames: int = 12,
) -> list[ChunkSpec]:
    """Split [0, total_frames) into non-overlapping core spans with symmetric context windows."""
    if total_frames <= 0:
        return []
    core = max(1, int(core_frames))
    ctx = max(0, int(context_frames))
    chunks: list[ChunkSpec] = []
    core_start = 0
    idx = 0
    while core_start < total_frames:
        core_end = min(total_frames, core_start + core)
        work_start = max(0, core_start - ctx)
        work_end = min(total_frames, core_end + ctx)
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


def build_retry_schedule(cfg: ProPainterRunConfig) -> list[tuple[float, int, int, int]]:
    """Construct deduplicated OOM fallback tiers: (scale, subvideo_length, neighbor_length, ref_stride)."""
    if cfg.retry_settings:
        raw = [
            (float(s), int(sv), int(nb), int(rs))
            for s, sv, nb, rs in cfg.retry_settings
        ]
    else:
        s0 = max(0.1, min(1.0, float(cfg.scale)))
        sv0 = max(4, int(cfg.subvideo_length))
        nb0 = max(2, int(cfg.neighbor_length))
        rs0 = max(2, int(cfg.ref_stride))
        raw = [
            (s0, sv0, nb0, rs0),
            (s0, min(sv0, 24), min(nb0, 8), max(rs0, 12)),
            (min(s0, 0.75), min(sv0, 24), min(nb0, 6), max(rs0, 14)),
            (min(s0, 0.50), min(sv0, 16), min(nb0, 6), max(rs0, 16)),
        ]

    dedup: list[tuple[float, int, int, int]] = []
    for item in raw:
        key = (round(item[0], 4), item[1], item[2], item[3])
        if all(
            (round(x[0], 4), x[1], x[2], x[3]) != key
            for x in dedup
        ):
            dedup.append(item)
    return dedup


def valid_mask_to_propainter_masks(
    valid_mask_highres: torch.Tensor,
    dilate_px: int = 4,
) -> np.ndarray:
    """Convert TrajectoryCrafter valid mask [1, T, H, W] (1=valid, 0=hole) to
    ProPainter binary uint8 masks [T, H, W] (255=hole to inpaint, 0=known).
    """
    if valid_mask_highres.ndim != 4 or valid_mask_highres.shape[0] != 1:
        raise ValueError(
            f"Expected valid_mask_highres [1, T, H, W], got {tuple(valid_mask_highres.shape)}"
        )

    hole_bool = (valid_mask_highres[0].detach().cpu().float() < 0.5)  # [T, H, W]
    r = max(0, int(dilate_px))
    if r == 0:
        return np.where(hole_bool.numpy(), 255, 0).astype(np.uint8)

    if cv2 is not None:
        size = 2 * r + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        hole_np = hole_bool.numpy().astype(np.uint8)
        out = np.empty_like(hole_np, dtype=np.uint8)
        for t in range(hole_np.shape[0]):
            if hole_np[t].any():
                out[t] = np.where(cv2.dilate(hole_np[t], kernel, iterations=1) > 0, 255, 0)
            else:
                out[t] = 0
        return out

    # Pure-PyTorch circular dilation fallback when OpenCV is unavailable.
    yy, xx = torch.meshgrid(
        torch.arange(-r, r + 1, dtype=torch.float32),
        torch.arange(-r, r + 1, dtype=torch.float32),
        indexing="ij",
    )
    disk = ((xx * xx + yy * yy) <= float(r * r) + 1e-6).to(torch.float32)
    disk = disk.view(1, 1, 2 * r + 1, 2 * r + 1)
    hole_t = hole_bool.to(torch.float32).unsqueeze(1)  # [T, 1, H, W]
    dilated = F.conv2d(F.pad(hole_t, (r, r, r, r), mode="constant", value=0.0), disk) > 0.5
    return np.where(dilated[:, 0].numpy(), 255, 0).astype(np.uint8)


def _probe_supported_flags(python_exe: str, script_path: Path, cwd: Path) -> set[str]:
    """Inspect `inference_propainter.py -h` to safely pass only supported flags."""
    try:
        proc = subprocess.run(
            [python_exe, str(script_path), "-h"],
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=30,
        )
        help_text = proc.stdout or ""
    except Exception as exc:
        log.warning("Could not probe ProPainter help flags (%s); using standard flags.", exc)
        help_text = ""

    known = [
        "--mode",
        "--mask_dilation",
        "--fp16",
        "--save_frames",
        "--save_fps",
        "--width",
        "--height",
        "--subvideo_length",
        "--neighbor_length",
        "--ref_stride",
    ]
    return {flag for flag in known if flag in help_text}


def _locate_propainter_frames(output_dir: Path, expected_count: int) -> list[Path]:
    """Locate saved PNG frames produced by ProPainter `--save_frames`."""
    candidates = [
        output_dir / "video" / "frames",
        output_dir / "images" / "frames",
        output_dir / "frames" / "frames",
        output_dir / "frames",
    ]
    for directory in candidates:
        if directory.is_dir():
            frames = sorted(directory.glob("*.png"))
            if len(frames) >= expected_count:
                return frames

    counts: dict[Path, list[Path]] = {}
    for p in output_dir.rglob("*.png"):
        counts.setdefault(p.parent, []).append(p)
    if counts:
        best_dir = max(counts, key=lambda d: len(counts[d]))
        frames = sorted(counts[best_dir])
        if len(frames) >= expected_count:
            return frames

    raise ProPainterError(
        f"Expected at least {expected_count} ProPainter output PNG frames under {output_dir}, "
        f"found {max((len(v) for v in counts.values()), default=0)}."
    )


def _recreate_dir(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)


def _save_uint8_rgb_png(rgb_chw: torch.Tensor, dst: Path) -> None:
    arr = (
        rgb_chw.detach()
        .cpu()
        .float()
        .clamp(0.0, 1.0)
        .permute(1, 2, 0)
        .numpy()
        * 255.0
        + 0.5
    ).astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(dst)


def _is_oom_output(stdout: str) -> bool:
    s = (stdout or "").lower()
    return any(
        token in s
        for token in (
            "out of memory",
            "cuda out of memory",
            "cudnn_status_alloc_failed",
            "cublas_status_alloc_failed",
            "oom",
        )
    )


def run_propainter_inpainting(
    warped_highres: torch.Tensor,
    valid_mask_highres: torch.Tensor,
    work_dir: str | Path,
    cfg: ProPainterRunConfig,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Run ProPainter as an isolated subprocess to inpaint holes in 3D-warped frames.

    Args:
        warped_highres: [3, T, H, W] float tensor in [0, 1].
        valid_mask_highres: [1, T, H, W] float tensor (1=valid pixel, 0=hole).
        work_dir: Temporary workspace directory for chunk inputs/outputs.
        cfg: ProPainterRunConfig specifying root path, chunking, and retry settings.

    Returns:
        (inpainted_video [3, T, H, W] float32 in [0, 1], metadata dict)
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

    root = Path(cfg.propainter_root).expanduser().resolve()
    script_path = Path(cfg.inference_script)
    if not script_path.is_absolute():
        script_path = root / script_path
    script_path = script_path.resolve()

    if not root.is_dir():
        raise ProPainterError(f"ProPainter root directory does not exist: {root}")
    if not script_path.is_file():
        raise ProPainterError(f"ProPainter inference script not found: {script_path}")

    python_exe = cfg.python_exe or sys.executable
    supported_flags = _probe_supported_flags(python_exe, script_path, cwd=root)

    # Convert TrajectoryCrafter valid mask (1=valid, 0=hole) -> ProPainter mask (255=hole, 0=known)
    pp_masks = valid_mask_to_propainter_masks(
        valid_mask_highres, dilate_px=int(cfg.mask_dilate)
    )
    raw_hole_ratio = float((valid_mask_highres < 0.5).float().mean().item())
    dilated_hole_ratio = float((pp_masks > 127).mean())

    work_dir = Path(work_dir)
    attempts_root = work_dir / "attempts"
    _recreate_dir(work_dir)
    attempts_root.mkdir(parents=True, exist_ok=True)

    chunks = compute_propainter_chunks(
        total_frames=n_frames,
        core_frames=int(cfg.chunk_core_frames),
        context_frames=int(cfg.chunk_context_frames),
    )
    schedule = build_retry_schedule(cfg)

    print(
        f"==> [ProPainter] frames={n_frames} ({w_hi}x{h_hi}), chunks={len(chunks)} "
        f"(core={cfg.chunk_core_frames}, ctx={cfg.chunk_context_frames}), "
        f"raw_hole={raw_hole_ratio*100:.2f}%, dilated_hole={dilated_hole_ratio*100:.2f}% "
        f"(dilate={cfg.mask_dilate}px)"
    )

    failures: list[dict[str, Any]] = []
    for attempt_idx, (scale, subvid_len, neigh_len, ref_stride) in enumerate(
        schedule, start=1
    ):
        run_w = round_multiple_of_8(w_hi * scale)
        run_h = round_multiple_of_8(h_hi * scale)
        attempt_dir = attempts_root / f"attempt_{attempt_idx:02d}_{run_w}x{run_h}"
        _recreate_dir(attempt_dir)

        print(
            f"==> [ProPainter] Attempt {attempt_idx}/{len(schedule)}: "
            f"res={run_w}x{run_h} (scale={scale:.2f}), subvideo={subvid_len}, "
            f"neighbor={neigh_len}, ref_stride={ref_stride}, fp16={cfg.fp16}"
        )

        result_tensor = torch.empty((3, n_frames, h_hi, w_hi), dtype=torch.float32)
        skipped_chunks = 0
        attempt_ok = True

        for chunk in chunks:
            # Fast-path: skip ProPainter subprocess if all kept core frames have zero holes.
            if not bool((pp_masks[chunk.core_start : chunk.core_end] > 127).any()):
                result_tensor[:, chunk.core_start : chunk.core_end] = warped_highres[
                    :, chunk.core_start : chunk.core_end
                ].detach().cpu().float()
                skipped_chunks += 1
                print(
                    f"    chunk {chunk.chunk_idx + 1}/{len(chunks)} "
                    f"core=[{chunk.core_start}..{chunk.core_end - 1}]: 0% hole, skipped."
                )
                continue

            chunk_dir = attempt_dir / f"chunk_{chunk.chunk_idx + 1:04d}"
            chunk_vid_dir = chunk_dir / "video"
            chunk_msk_dir = chunk_dir / "mask"
            chunk_out_dir = chunk_dir / "output"
            chunk_vid_dir.mkdir(parents=True, exist_ok=True)
            chunk_msk_dir.mkdir(parents=True, exist_ok=True)

            # Write PNG sequence for [work_start, work_end)
            for local_i, global_i in enumerate(range(chunk.work_start, chunk.work_end)):
                fname = f"{local_i:05d}.png"
                _save_uint8_rgb_png(warped_highres[:, global_i], chunk_vid_dir / fname)
                Image.fromarray(pp_masks[global_i], mode="L").save(chunk_msk_dir / fname)

            cmd = [
                python_exe,
                str(script_path),
                "--video",
                str(chunk_vid_dir),
                "--mask",
                str(chunk_msk_dir),
                "--output",
                str(chunk_out_dir),
                "--width",
                str(run_w),
                "--height",
                str(run_h),
                "--save_frames",
                "--subvideo_length",
                str(max(1, subvid_len)),
                "--neighbor_length",
                str(max(1, neigh_len)),
                "--ref_stride",
                str(max(1, ref_stride)),
            ]
            if "--mode" in supported_flags:
                cmd += ["--mode", "video_inpainting"]
            if "--mask_dilation" in supported_flags:
                # Dilation is already applied cleanly before writing PNG masks.
                cmd += ["--mask_dilation", "0"]
            if "--save_fps" in supported_flags:
                cmd += ["--save_fps", str(max(1, int(round(cfg.fps))))]
            if cfg.fp16 and ("--fp16" in supported_flags or not supported_flags):
                cmd.append("--fp16")

            print(
                f"    chunk {chunk.chunk_idx + 1}/{len(chunks)} "
                f"core=[{chunk.core_start}..{chunk.core_end - 1}] "
                f"work=[{chunk.work_start}..{chunk.work_end - 1}] ({chunk.work_len} frames)..."
            )
            proc = subprocess.run(
                cmd,
                cwd=str(root),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            stdout = proc.stdout or ""
            (chunk_dir / "propainter.log").write_text(stdout, encoding="utf-8")

            if proc.returncode != 0:
                oom_flag = _is_oom_output(stdout)
                log.warning(
                    "ProPainter attempt %d chunk %d failed (rc=%d, oom=%s). Retrying lower tier...",
                    attempt_idx,
                    chunk.chunk_idx + 1,
                    proc.returncode,
                    oom_flag,
                )
                print(
                    f"    [WARN] ProPainter failed on attempt {attempt_idx}, chunk {chunk.chunk_idx + 1} "
                    f"(rc={proc.returncode}, oom={oom_flag}). Tail:\n{stdout[-800:]}"
                )
                failures.append(
                    {
                        "attempt": attempt_idx,
                        "chunk": chunk.chunk_idx + 1,
                        "returncode": proc.returncode,
                        "is_oom": oom_flag,
                        "resolution": [run_w, run_h],
                        "subvideo_length": subvid_len,
                        "neighbor_length": neigh_len,
                        "ref_stride": ref_stride,
                        "tail": stdout[-2000:],
                    }
                )
                attempt_ok = False
                break

            try:
                out_frames = _locate_propainter_frames(
                    chunk_out_dir, expected_count=chunk.work_len
                )
            except ProPainterError as exc:
                log.warning("ProPainter output frame discovery failed: %s", exc)
                failures.append(
                    {
                        "attempt": attempt_idx,
                        "chunk": chunk.chunk_idx + 1,
                        "returncode": 0,
                        "is_oom": False,
                        "resolution": [run_w, run_h],
                        "error": str(exc),
                        "tail": stdout[-2000:],
                    }
                )
                attempt_ok = False
                break

            # Extract only the non-overlapping core frames and restore to (w_hi, h_hi)
            for global_i in range(chunk.core_start, chunk.core_end):
                local_i = global_i - chunk.work_start
                im = Image.open(out_frames[local_i]).convert("RGB")
                if im.size != (w_hi, h_hi):
                    im = im.resize((w_hi, h_hi), Image.Resampling.LANCZOS)
                arr = np.asarray(im, dtype=np.float32) / 255.0
                result_tensor[:, global_i] = torch.from_numpy(arr).permute(2, 0, 1)

            if not cfg.keep_attempts:
                shutil.rmtree(chunk_dir, ignore_errors=True)

        if attempt_ok:
            if not cfg.keep_attempts:
                shutil.rmtree(attempts_root, ignore_errors=True)
            meta = {
                "backend": "propainter",
                "propainter_root": str(root),
                "attempt_used": attempt_idx,
                "resolution": [run_w, run_h],
                "target_resolution": [w_hi, h_hi],
                "scale": scale,
                "mask_dilate": int(cfg.mask_dilate),
                "subvideo_length": subvid_len,
                "neighbor_length": neigh_len,
                "ref_stride": ref_stride,
                "fp16": bool(cfg.fp16),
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

    raise ProPainterError(
        "All ProPainter retry attempts failed. Last failure:\n"
        + (json.dumps(failures[-1], indent=2, ensure_ascii=False) if failures else "no details")
    )
