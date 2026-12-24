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

log = logging.getLogger(__name__)


class MatAnyoneError(RuntimeError):
    """Raised when MatAnyone subprocess inference fails."""


@dataclass
class MatAnyoneRunConfig:
    matanyone_root: Path
    python_exe: str | None = None
    checkpoint_path: Path | None = None
    max_size: int = 1080
    r_erode: int = 5
    r_dilate: int = 5
    warmup: int = 10
    sam2_envelope_px: int = 14
    min_area_ratio: float = 0.005
    keep_tmp: bool = False


def discover_matanyone_script(matanyone_root: Path) -> Path:
    for name in ("inference_matanyone.py", "inference_matanyone2.py"):
        cand = matanyone_root / name
        if cand.is_file():
            return cand.resolve()
    raise MatAnyoneError(
        f"Could not find inference_matanyone.py (or inference_matanyone2.py) under {matanyone_root}"
    )


def discover_matanyone_checkpoint(
    matanyone_root: Path,
    explicit_ckpt: str | Path | None = None,
    extra_dirs: list[Path] | None = None,
) -> Path | None:
    if explicit_ckpt:
        p = Path(explicit_ckpt).expanduser()
        if not p.is_absolute():
            p = matanyone_root / p
        p = p.resolve()
        if not p.is_file():
            raise MatAnyoneError(f"Explicit MatAnyone checkpoint not found: {p}")
        return p

    search_dirs: list[Path] = []
    if extra_dirs:
        search_dirs.extend(Path(d) for d in extra_dirs)
    search_dirs.extend(
        [
            matanyone_root / "pretrained_models",
            matanyone_root / "checkpoints",
            matanyone_root,
            matanyone_root.parent / "checkpoints" / "MatAnyone",
            matanyone_root.parent / "checkpoints",
        ]
    )
    for fname in ("matanyone2.pth", "matanyone.pth"):
        for d in search_dirs:
            cand = d / fname
            if cand.is_file():
                return cand.resolve()
    return None


def _probe_supported_flags(python_exe: str, script_path: Path, cwd: Path) -> set[str]:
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
        log.warning("Could not probe MatAnyone help flags (%s); using standard flags.", exc)
        help_text = ""

    known = [
        "--save_image",
        "--max_size",
        "--r_erode",
        "--r_dilate",
        "--warmup",
        "--ckpt_path",
        "--model_path",
        "--suffix",
    ]
    return {flag for flag in known if flag in help_text}


def _run_streaming_subprocess(cmd: list[str], cwd: Path) -> str:
    log.info("Running MatAnyone: %s", " ".join(cmd))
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
    tail: deque[str] = deque(maxlen=120)
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            all_lines.append(line)
            tail.append(line)
            sys.stdout.write(line)
            sys.stdout.flush()
        rc = proc.wait()
    except KeyboardInterrupt:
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

    if rc != 0:
        raise MatAnyoneError(
            f"MatAnyone failed (exit={rc}):\n{' '.join(cmd)}\n"
            f"--- Last {len(tail)} lines ---\n{''.join(tail)}"
        )
    return "".join(all_lines)


def _locate_alpha_frames(output_dir: Path, expected_count: int) -> list[Path] | None:
    """Find per-frame alpha images produced by MatAnyone `--save_image`."""
    candidates: list[tuple[int, list[Path]]] = []
    by_parent: dict[Path, list[Path]] = {}
    for ext in ("*.png", "*.jpg", "*.jpeg"):
        for p in output_dir.rglob(ext):
            by_parent.setdefault(p.parent, []).append(p)

    for parent, files in by_parent.items():
        if len(files) < expected_count:
            continue
        pname = parent.name.lower()
        # Handle both dedicated `pha/` subfolder and flat folders containing `pha_*.png`
        pha_files = [f for f in files if ("pha" in f.stem.lower() or "alpha" in f.stem.lower())]
        if len(pha_files) >= expected_count:
            candidates.append((3, sorted(pha_files)))
            continue
        priority = 2 if ("pha" in pname or "alpha" in pname) else 0
        if "fgr" in pname or pname.endswith("_fg") or pname == "fg":
            priority = -1
        candidates.append((priority, sorted(files)))

    if candidates:
        candidates.sort(key=lambda item: (item[0], len(item[1])), reverse=True)
        best_prio, best_files = candidates[0]
        if best_prio >= 0:
            return best_files[:expected_count]
    return None


def _load_alpha_sequence(
    output_dir: Path,
    expected_count: int,
    dst_wh: tuple[int, int],
) -> list[np.ndarray]:
    """Load `expected_count` grayscale float32 alpha frames in [0, 1] from PNGs or `*_pha.mp4`."""
    w, h = dst_wh
    alpha_files = _locate_alpha_frames(output_dir, expected_count=expected_count)
    if alpha_files is not None:
        out: list[np.ndarray] = []
        for fpath in alpha_files:
            with Image.open(fpath) as im:
                im_l = im.convert("L")
                if im_l.size != (w, h):
                    im_l = im_l.resize((w, h), Image.Resampling.BILINEAR)
                out.append(np.asarray(im_l, dtype=np.float32) / 255.0)
        return out

    # Fallback: decode `*_pha.mp4` if MatAnyone only wrote video output
    pha_videos = sorted(
        p for p in output_dir.rglob("*.mp4") if ("pha" in p.stem.lower() or "alpha" in p.stem.lower())
    )
    if pha_videos:
        import torchvision

        vframes, _, _ = torchvision.io.read_video(str(pha_videos[0]), pts_unit="sec")
        if vframes.shape[0] >= expected_count:
            out = []
            for idx in range(expected_count):
                arr = vframes[idx].numpy()
                gray = arr[..., 0] if arr.ndim == 3 else arr
                im_l = Image.fromarray(gray.astype(np.uint8), mode="L")
                if im_l.size != (w, h):
                    im_l = im_l.resize((w, h), Image.Resampling.BILINEAR)
                out.append(np.asarray(im_l, dtype=np.float32) / 255.0)
            return out

    raise MatAnyoneError(
        f"Could not locate {expected_count} MatAnyone alpha frames or *_pha.mp4 under {output_dir}."
    )


def _dilate_envelope_n1hw(mask_n1hw: torch.Tensor, radius: int) -> torch.Tensor:
    r = max(0, int(radius))
    if r == 0:
        return mask_n1hw.bool()
    m_f = mask_n1hw.float()
    return F.max_pool2d(m_f, kernel_size=2 * r + 1, stride=1, padding=r) > 0.5


def run_matanyone_alpha_matting(
    src_frames_u8: torch.Tensor,
    fg_mask_n1hw: torch.Tensor,
    work_dir: str | Path,
    cfg: MatAnyoneRunConfig,
    *,
    instance_ids_nhw: np.ndarray | None = None,
) -> tuple[dict[int, torch.Tensor], dict[str, Any]]:
    """Run MatAnyone as an isolated subprocess to obtain hair-strand soft alpha mattes
    for each kept foreground instance, softly bounded by SAM2's tracking envelope to
    prevent long-video drift.

    Args:
        src_frames_u8: `[N, 3, H, W]` uint8 aligned undistorted HD frames.
        fg_mask_n1hw: `[N, 1, H, W]` bool filtered foreground mask.
        work_dir: Temporary directory for MatAnyone frame/mask I/O.
        cfg: MatAnyoneRunConfig.
        instance_ids_nhw: Optional `[N, H, W]` uint16 filtered instance IDs.

    Returns:
        `(inst_alphas: dict[int, Tensor[N, 1, H, W] float16 in [0,1]], meta dict)`
    """
    n_frames, _, h, w = src_frames_u8.shape
    root = Path(cfg.matanyone_root).expanduser().resolve()
    if not root.is_dir():
        raise MatAnyoneError(f"MatAnyone root directory does not exist: {root}")
    script_path = discover_matanyone_script(root)
    python_exe = cfg.python_exe or sys.executable
    supported_flags = _probe_supported_flags(python_exe, script_path, cwd=root)
    ckpt_path = discover_matanyone_checkpoint(root, explicit_ckpt=cfg.checkpoint_path)

    work_dir = Path(work_dir)
    shutil.rmtree(work_dir, ignore_errors=True)
    frames_dir = work_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    # Identify kept instances
    if instance_ids_nhw is not None:
        inst_ids = [int(v) for v in np.unique(instance_ids_nhw) if int(v) > 0]
    else:
        inst_ids = [1] if bool(fg_mask_n1hw.any()) else []

    if not inst_ids:
        return {}, {"enabled": True, "instances": {}, "reason": "no_foreground_instances"}

    # Selective MatAnyone gating: run hair-strand video matting on large prominent subjects
    # while letting tiny distant passersby (< min_area_ratio) use fast tight 2px Guided Filter.
    total_px = float(max(1, h * w))
    min_area = max(0.0, float(cfg.min_area_ratio))
    matanyone_ids: list[int] = []
    skipped_small: dict[str, dict[str, Any]] = {}
    for oid in inst_ids:
        if instance_ids_nhw is not None:
            per_f = np.array([int((instance_ids_nhw[t] == oid).sum()) for t in range(n_frames)], dtype=np.int64)
        else:
            per_f = np.array([int(fg_mask_n1hw[t, 0].sum().item()) for t in range(n_frames)], dtype=np.int64)
        vis = per_f[per_f > 0]
        if vis.size == 0:
            continue
        mean_area = float(vis.mean()) / total_px
        max_area = float(vis.max()) / total_px
        if min_area > 0.0 and mean_area < min_area and max_area < min_area * 1.5:
            skipped_small[str(oid)] = {
                "visible_frames": int(vis.size),
                "mean_area_ratio": mean_area,
                "max_area_ratio": max_area,
                "fallback": "guided_filter_tight",
            }
        else:
            matanyone_ids.append(oid)

    if skipped_small:
        print(
            f"==> [MatAnyone] Refining {len(matanyone_ids)} large instance(s) {matanyone_ids}; "
            f"routing {len(skipped_small)} small distant instance(s) "
            f"{[int(k) for k in skipped_small]} (< {min_area*100:.2f}% area) to tight Guided Filter.",
            flush=True,
        )

    if not matanyone_ids:
        return {}, {
            "enabled": True,
            "matanyone_root": str(root),
            "script": script_path.name,
            "checkpoint": str(ckpt_path) if ckpt_path is not None else "auto/default",
            "max_size": int(cfg.max_size),
            "sam2_envelope_px": int(cfg.sam2_envelope_px),
            "min_area_ratio": min_area,
            "instances": {},
            "skipped_small_instances": skipped_small,
        }

    # Export PNG frames once for all selected instances (lossless, zero H.264 re-compression blur)
    for i in range(n_frames):
        arr = src_frames_u8[i].detach().cpu().permute(1, 2, 0).numpy()
        Image.fromarray(arr, mode="RGB").save(frames_dir / f"{i:05d}.png")

    inst_alphas: dict[int, torch.Tensor] = {}
    inst_meta: dict[str, Any] = {}

    for oid in matanyone_ids:
        if instance_ids_nhw is not None:
            m_n1hw = torch.from_numpy(instance_ids_nhw == oid).unsqueeze(1).to(torch.bool)
        else:
            m_n1hw = fg_mask_n1hw.bool().cpu()

        vis_frames = [t for t in range(n_frames) if bool(m_n1hw[t].any())]
        if not vis_frames:
            continue
        t_start = vis_frames[0]
        t_end = vis_frames[-1] + 1  # exclusive
        span_len = t_end - t_start

        inst_dir = work_dir / f"inst_{oid:03d}"
        inst_out = inst_dir / "output"
        inst_dir.mkdir(parents=True, exist_ok=True)

        # If instance enters mid-video (t_start > 0) or exits early, build a lightweight symlink/copy slice
        if t_start == 0 and t_end == n_frames:
            seq_dir = frames_dir
        else:
            seq_dir = inst_dir / "frames_slice"
            seq_dir.mkdir(parents=True, exist_ok=True)
            for local_i, global_i in enumerate(range(t_start, t_end)):
                src_p = frames_dir / f"{global_i:05d}.png"
                dst_p = seq_dir / f"{local_i:05d}.png"
                try:
                    dst_p.symlink_to(src_p)
                except OSError:
                    shutil.copy2(src_p, dst_p)

        first_mask_path = inst_dir / "first_mask.png"
        m0_u8 = np.where(m_n1hw[t_start, 0].numpy(), 255, 0).astype(np.uint8)
        Image.fromarray(m0_u8, mode="L").save(first_mask_path)

        cmd = [
            python_exe,
            str(script_path),
            "-i",
            str(seq_dir),
            "-m",
            str(first_mask_path),
            "-o",
            str(inst_out),
        ]
        if "--save_image" in supported_flags or not supported_flags:
            cmd.append("--save_image")
        # Upstream MatAnyone/inference_matanyone.py raises UnboundLocalError('new_h')
        # when `--max_size > 0` and `min(h, w) <= max_size`. Pass `-1` unless downscaling is needed.
        eff_max_size = (
            int(cfg.max_size)
            if (int(cfg.max_size) > 0 and min(h, w) > int(cfg.max_size))
            else -1
        )
        if "--max_size" in supported_flags:
            cmd += ["--max_size", str(eff_max_size)]
        if "--r_erode" in supported_flags:
            cmd += ["--r_erode", str(max(0, int(cfg.r_erode)))]
        if "--r_dilate" in supported_flags:
            cmd += ["--r_dilate", str(max(0, int(cfg.r_dilate)))]
        if "--warmup" in supported_flags:
            cmd += ["--warmup", str(max(1, int(cfg.warmup)))]
        if ckpt_path is not None:
            if "--ckpt_path" in supported_flags:
                cmd += ["--ckpt_path", str(ckpt_path)]
            elif "--model_path" in supported_flags:
                cmd += ["--model_path", str(ckpt_path)]

        print(
            f"==> [MatAnyone] Refining instance {oid}: frames [{t_start}..{t_end - 1}] "
            f"({span_len} frames, max_size={eff_max_size})...",
            flush=True,
        )
        _run_streaming_subprocess(cmd, cwd=root)

        alpha_seq = _load_alpha_sequence(inst_out, expected_count=span_len, dst_wh=(w, h))
        alpha_full = torch.zeros((n_frames, 1, h, w), dtype=torch.float16)

        env_r = max(0, int(cfg.sam2_envelope_px))
        for local_i, global_i in enumerate(range(t_start, t_end)):
            a_t = torch.from_numpy(alpha_seq[local_i]).view(1, 1, h, w)
            # Constrain softly to SAM2 spatial envelope so MatAnyone refines wispy hair strands
            # while never drifting onto distant background objects over long sequences.
            if env_r > 0:
                env = _dilate_envelope_n1hw(m_n1hw[global_i : global_i + 1], env_r)
                a_t = torch.where(env, a_t, torch.zeros_like(a_t))
            alpha_full[global_i] = a_t[0].clamp(0.0, 1.0).to(torch.float16)

        inst_alphas[oid] = alpha_full
        inst_meta[str(oid)] = {
            "span": [t_start, t_end - 1],
            "num_frames": span_len,
            "mean_alpha_gt_0_5_ratio": float((alpha_full.float() > 0.5).float().mean().item()),
        }

    if not cfg.keep_tmp:
        shutil.rmtree(work_dir, ignore_errors=True)

    meta = {
        "enabled": True,
        "matanyone_root": str(root),
        "script": script_path.name,
        "checkpoint": str(ckpt_path) if ckpt_path is not None else "auto/default",
        "max_size": int(cfg.max_size),
        "sam2_envelope_px": int(cfg.sam2_envelope_px),
        "min_area_ratio": min_area,
        "instances": inst_meta,
        "skipped_small_instances": skipped_small,
    }
    return inst_alphas, meta
