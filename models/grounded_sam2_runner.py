from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
from collections import deque
from dataclasses import asdict, dataclass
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

from models.grounded_sam2_worker import normalize_gdino_prompt

log = logging.getLogger(__name__)

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


class GroundedSAM2Error(RuntimeError):
    """Raised when Grounded-SAM-2 foreground segmentation or mask conversion fails."""


@dataclass
class GroundedSAM2Config:
    gsam2_root: Path
    prompt: str = "person"
    python_exe: str | None = None
    custom_runner: str | None = None
    sam2_checkpoint: str | None = None
    sam2_config: str | None = None
    ckpt_dir: str | None = None
    grounding_model_id: str = "IDEA-Research/grounding-dino-tiny"
    step: int = 20
    box_threshold: float = 0.35
    text_threshold: float = 0.25
    sam_max_side: int = 1024
    dynamic_mask_dilate_px: int = 0
    colmap_mask_dilate_px: int = 8
    min_static_ratio: float = 0.02
    device: str = "cuda"


@dataclass(frozen=True)
class DynamicMaskOutputs:
    root: Path
    sam_images: Path
    sam_output: Path
    mask_data: Path
    dynamic_mask: Path
    instance_mask: Path
    colmap_mask: Path
    manifest: Path


def dynamic_mask_outputs(workspace: str | Path) -> DynamicMaskOutputs:
    root = Path(workspace)
    sam_output = root / "grounded_sam2_outputs"
    return DynamicMaskOutputs(
        root=root,
        sam_images=root / "sam_images",
        sam_output=sam_output,
        mask_data=sam_output / "mask_data",
        dynamic_mask=root / "dynamic_mask",
        instance_mask=root / "instance_mask",
        colmap_mask=root / "colmap_mask",
        manifest=root / "dynamic_masks_manifest.json",
    )


def _list_images(image_dir: str | Path) -> list[Path]:
    image_dir = Path(image_dir)
    if not image_dir.is_dir():
        raise GroundedSAM2Error(f"Image directory does not exist: {image_dir}")
    images = sorted(
        p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
    )
    if not images:
        raise GroundedSAM2Error(f"No supported images found in {image_dir}")
    stems = [p.stem for p in images]
    if len(stems) != len(set(stems)):
        raise GroundedSAM2Error(
            "Image stems must be unique so SAM2 masks map 1-to-1 to frames."
        )
    return images


def _recreate_dir(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)


def _fill_binary_holes(mask: np.ndarray) -> np.ndarray:
    """Fill enclosed interior holes inside a 2D boolean foreground mask."""
    mask_b = mask.astype(bool)
    if not bool(mask_b.any()):
        return mask_b

    if cv2 is not None:
        src = mask_b.astype(np.uint8) * 255
        padded = cv2.copyMakeBorder(src, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        flood = padded.copy()
        ff_mask = np.zeros((flood.shape[0] + 2, flood.shape[1] + 2), dtype=np.uint8)
        cv2.floodFill(flood, ff_mask, (0, 0), 255)
        holes = cv2.bitwise_not(flood)[1:-1, 1:-1]
        return (cv2.bitwise_or(src, holes) > 127)

    # Pure-NumPy BFS flood fill from border background (no OpenCV/SciPy needed)
    h, w = mask_b.shape
    bg = ~mask_b
    visited = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()
    for x in range(w):
        if bg[0, x]:
            visited[0, x] = True
            q.append((0, x))
        if bg[h - 1, x] and not visited[h - 1, x]:
            visited[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(1, h - 1):
        if bg[y, 0] and not visited[y, 0]:
            visited[y, 0] = True
            q.append((y, 0))
        if bg[y, w - 1] and not visited[y, w - 1]:
            visited[y, w - 1] = True
            q.append((y, w - 1))

    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and bg[ny, nx] and not visited[ny, nx]:
                visited[ny, nx] = True
                q.append((ny, nx))
    return ~visited


def _dilate_binary(mask: np.ndarray, radius: int) -> np.ndarray:
    mask_b = mask.astype(bool)
    r = max(0, int(radius))
    if r == 0 or not bool(mask_b.any()):
        return mask_b

    if cv2 is not None:
        size = 2 * r + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        return cv2.dilate(mask_b.astype(np.uint8), kernel, iterations=1) > 0

    yy, xx = torch.meshgrid(
        torch.arange(-r, r + 1, dtype=torch.float32),
        torch.arange(-r, r + 1, dtype=torch.float32),
        indexing="ij",
    )
    disk = ((xx * xx + yy * yy) <= float(r * r) + 1e-6).to(torch.float32).view(1, 1, 2 * r + 1, 2 * r + 1)
    m_t = torch.from_numpy(mask_b.astype(np.float32)).view(1, 1, mask_b.shape[0], mask_b.shape[1])
    out = F.conv2d(F.pad(m_t, (r, r, r, r), mode="constant", value=0.0), disk) > 0.5
    return out[0, 0].numpy()


def prepare_sam_jpg_sequence(
    image_dir: str | Path,
    output_dir: str | Path,
    *,
    max_side: int = 1024,
    jpeg_quality: int = 95,
) -> list[Path]:
    """Export flat JPG sequence for SAM2 VideoPredictor (SAM2 expects JPG frames)."""
    images = _list_images(image_dir)
    output_dir = Path(output_dir)
    _recreate_dir(output_dir)
    out_paths: list[Path] = []
    for p in images:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            if max_side > 0:
                w, h = rgb.size
                scale = min(1.0, float(max_side) / float(max(w, h)))
                if scale < 1.0:
                    rgb = rgb.resize(
                        (max(1, round(w * scale)), max(1, round(h * scale))),
                        Image.Resampling.BICUBIC,
                    )
            dst = output_dir / f"{p.stem}.jpg"
            rgb.save(dst, quality=jpeg_quality)
            out_paths.append(dst)
    return out_paths


def _run_streaming_subprocess(cmd: list[str], cwd: Path) -> str:
    log.info("Running Grounded-SAM-2: %s", " ".join(cmd))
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
    tail: deque[str] = deque(maxlen=150)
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
        raise GroundedSAM2Error(
            f"Grounded-SAM-2 failed (exit={rc}):\n{' '.join(cmd)}\n"
            f"--- Last {len(tail)} lines ---\n{''.join(tail)}"
        )
    return "".join(all_lines)


def convert_sam_mask_data(
    image_dir: str | Path,
    mask_data_dir: str | Path,
    workspace: str | Path,
    *,
    dynamic_mask_dilate_px: int = 0,
    colmap_mask_dilate_px: int = 8,
    min_static_ratio: float = 0.02,
    config_meta: dict[str, Any] | None = None,
) -> DynamicMaskOutputs:
    """Convert `mask_<stem>.npy` instance IDs to full-res binary, instance, and COLMAP masks.

    Output conventions:
      - `dynamic_mask/<stem>.png`      : 255 = dynamic foreground, 0 = static background
      - `instance_mask/<stem>.npy`     : uint16 instance IDs (0 = bg, >0 = continuous object ID)
      - `colmap_mask/<image_name>.png` : COLMAP double-extension (`000001.png.png`);
                                         255 = extract static features, 0 = ignore dynamic
    """
    images = _list_images(image_dir)
    mask_data_dir = Path(mask_data_dir)
    if not mask_data_dir.is_dir():
        raise GroundedSAM2Error(f"SAM2 mask_data directory not found: {mask_data_dir}")

    paths = dynamic_mask_outputs(workspace)
    for d in (paths.dynamic_mask, paths.instance_mask, paths.colmap_mask):
        _recreate_dir(d)

    missing: list[str] = []
    records: list[dict[str, Any]] = []
    for idx, img_path in enumerate(images):
        with Image.open(img_path) as im:
            w, h = im.size
        npy_path = mask_data_dir / f"mask_{img_path.stem}.npy"
        if not npy_path.is_file():
            missing.append(img_path.name)
            continue

        raw_ids = np.load(npy_path)
        if raw_ids.ndim != 2:
            raise GroundedSAM2Error(
                f"Expected 2D instance mask in {npy_path}, got shape {raw_ids.shape}"
            )
        if raw_ids.shape != (h, w):
            # Nearest-neighbor preserves exact integer instance IDs
            raw_t = torch.from_numpy(raw_ids.astype(np.float32)).view(1, 1, raw_ids.shape[0], raw_ids.shape[1])
            ids_full = (
                F.interpolate(raw_t, size=(h, w), mode="nearest")[0, 0]
                .round()
                .clamp(0, 65535)
                .to(torch.int32)
                .numpy()
                .astype(np.uint16)
            )
        else:
            ids_full = np.clip(raw_ids, 0, 65535).astype(np.uint16)

        base_dyn = _fill_binary_holes(ids_full > 0)
        # Fill any tiny enclosed interior hole in instance IDs using nearest valid ID
        filled_only = base_dyn & (ids_full == 0)
        if bool(filled_only.any()):
            nonzero_ids = ids_full[ids_full > 0]
            fallback_id = int(np.bincount(nonzero_ids).argmax()) if nonzero_ids.size > 0 else 1
            ids_full = ids_full.copy()
            ids_full[filled_only] = np.uint16(fallback_id)

        dyn_out = _dilate_binary(base_dyn, dynamic_mask_dilate_px)
        colmap_dyn = _dilate_binary(base_dyn, colmap_mask_dilate_px)

        static_ratio = float((~colmap_dyn).mean())
        if static_ratio < float(min_static_ratio):
            log.warning(
                "Frame %s has very low static ratio (%.3f < %.3f); relaxing COLMAP dilation for this frame.",
                img_path.name,
                static_ratio,
                min_static_ratio,
            )
            colmap_dyn = base_dyn
            static_ratio = float((~colmap_dyn).mean())

        dyn_u8 = np.where(dyn_out, 255, 0).astype(np.uint8)
        colmap_u8 = np.where(colmap_dyn, 0, 255).astype(np.uint8)

        Image.fromarray(dyn_u8, mode="L").save(paths.dynamic_mask / f"{img_path.stem}.png")
        np.save(paths.instance_mask / f"{img_path.stem}.npy", ids_full)
        # COLMAP `--ImageReader.mask_path` requires `<complete_image_filename>.png`
        Image.fromarray(colmap_u8, mode="L").save(paths.colmap_mask / f"{img_path.name}.png")

        records.append(
            {
                "index": idx,
                "image": img_path.name,
                "dynamic_ratio": float(base_dyn.mean()),
                "colmap_static_ratio": static_ratio,
                "num_instances": int(len(np.unique(ids_full[ids_full > 0]))),
            }
        )

    if missing:
        raise GroundedSAM2Error(
            f"Missing SAM2 masks for {len(missing)} frame(s); first missing: {missing[:10]}"
        )

    manifest = {
        "schema": "trajectorycrafter_dynamic_masks_v1",
        "image_dir": str(Path(image_dir).resolve()),
        "mask_data_dir": str(mask_data_dir.resolve()),
        "num_images": len(images),
        "frames_with_foreground": sum(1 for r in records if r["dynamic_ratio"] > 0.0),
        "mean_dynamic_ratio": float(np.mean([r["dynamic_ratio"] for r in records])) if records else 0.0,
        "mean_colmap_static_ratio": float(np.mean([r["colmap_static_ratio"] for r in records]))
        if records
        else 1.0,
        "config": config_meta or {},
        "records": records,
    }
    paths.manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return paths


def run_grounded_sam2_masks(
    image_dir: str | Path,
    workspace: str | Path,
    cfg: GroundedSAM2Config,
    *,
    existing_mask_data_dir: str | Path | None = None,
) -> DynamicMaskOutputs:
    """Run Grounded-SAM-2 on `image_dir` and generate dynamic, instance, and COLMAP masks."""
    paths = dynamic_mask_outputs(workspace)
    paths.root.mkdir(parents=True, exist_ok=True)

    if existing_mask_data_dir is not None:
        mask_data = Path(existing_mask_data_dir).expanduser().resolve()
    else:
        gsam2_root = Path(cfg.gsam2_root).expanduser().resolve()
        if not gsam2_root.is_dir():
            raise GroundedSAM2Error(f"Grounded-SAM-2 root directory not found: {gsam2_root}")

        prepare_sam_jpg_sequence(image_dir, paths.sam_images, max_side=int(cfg.sam_max_side))
        python_exe = cfg.python_exe or sys.executable
        prompt = normalize_gdino_prompt(cfg.prompt)

        if cfg.custom_runner:
            runner_path = Path(cfg.custom_runner).expanduser()
            if not runner_path.is_absolute():
                runner_path = gsam2_root / runner_path
            runner_path = runner_path.resolve()
            if not runner_path.is_file():
                raise GroundedSAM2Error(f"Custom Grounded-SAM-2 runner not found: {runner_path}")
            cmd = [
                python_exe,
                str(runner_path),
                "--video_dir",
                str(paths.sam_images.resolve()),
                "--output_dir",
                str(paths.sam_output.resolve()),
                "--text",
                prompt,
                "--step",
                str(int(cfg.step)),
                "--box_threshold",
                str(float(cfg.box_threshold)),
                "--text_threshold",
                str(float(cfg.text_threshold)),
                "--grounding_model_id",
                cfg.grounding_model_id,
            ]
            if cfg.sam2_checkpoint:
                cmd += ["--sam2_checkpoint", str(cfg.sam2_checkpoint)]
            if cfg.sam2_config:
                cmd += ["--sam2_config", str(cfg.sam2_config)]
            cwd = gsam2_root
        else:
            worker_path = Path(__file__).resolve().parent / "grounded_sam2_worker.py"
            cmd = [
                python_exe,
                str(worker_path),
                "--gsam2_root",
                str(gsam2_root),
                "--video_dir",
                str(paths.sam_images.resolve()),
                "--output_dir",
                str(paths.sam_output.resolve()),
                "--text",
                prompt,
                "--step",
                str(int(cfg.step)),
                "--box_threshold",
                str(float(cfg.box_threshold)),
                "--text_threshold",
                str(float(cfg.text_threshold)),
                "--grounding_model_id",
                cfg.grounding_model_id,
                "--device",
                cfg.device,
            ]
            if cfg.sam2_checkpoint:
                cmd += ["--sam2_checkpoint", str(cfg.sam2_checkpoint)]
            if cfg.sam2_config:
                cmd += ["--sam2_config", str(cfg.sam2_config)]
            if cfg.ckpt_dir:
                cmd += ["--ckpt_dir", str(cfg.ckpt_dir)]
            cwd = gsam2_root

        _run_streaming_subprocess(cmd, cwd=cwd)
        mask_data = paths.mask_data

    cfg_dict = asdict(cfg)
    cfg_dict["gsam2_root"] = str(cfg.gsam2_root)
    return convert_sam_mask_data(
        image_dir=image_dir,
        mask_data_dir=mask_data,
        workspace=workspace,
        dynamic_mask_dilate_px=int(cfg.dynamic_mask_dilate_px),
        colmap_mask_dilate_px=int(cfg.colmap_mask_dilate_px),
        min_static_ratio=float(cfg.min_static_ratio),
        config_meta=cfg_dict,
    )


def _colmap_camera_params(camera) -> tuple[float, float, float, float, str, np.ndarray]:
    """Extract (fx, fy, cx, cy, model_upper, dist_params) from a COLMAP Camera namedtuple."""
    p = np.asarray(camera.params, dtype=np.float64)
    model = str(camera.model).upper()
    if model == "SIMPLE_PINHOLE":
        return float(p[0]), float(p[0]), float(p[1]), float(p[2]), model, np.zeros(0, dtype=np.float64)
    if model == "PINHOLE":
        return float(p[0]), float(p[1]), float(p[2]), float(p[3]), model, np.zeros(0, dtype=np.float64)
    if model == "SIMPLE_RADIAL":
        return float(p[0]), float(p[0]), float(p[1]), float(p[2]), model, p[3:4]
    if model == "RADIAL":
        return float(p[0]), float(p[0]), float(p[1]), float(p[2]), model, p[3:5]
    if model == "OPENCV":
        return float(p[0]), float(p[1]), float(p[2]), float(p[3]), model, p[4:8]
    # Fallback: pinhole approximation for exotic models
    fx = float(p[0])
    fy = float(p[1]) if len(p) >= 4 else fx
    cx = float(p[2]) if len(p) >= 4 else float(p[1])
    cy = float(p[3]) if len(p) >= 4 else float(p[2])
    return fx, fy, cx, cy, "PINHOLE", np.zeros(0, dtype=np.float64)


def _build_colmap_undistort_grid(
    src_cam,
    dst_cam,
) -> torch.Tensor:
    """Build exact PyTorch `grid_sample(..., align_corners=False)` grid mapping undistorted
    COLMAP `dense/images` pixel centers back to raw distorted camera pixel coordinates.
    """
    fx_s, fy_s, cx_s, cy_s, model_s, dist_s = _colmap_camera_params(src_cam)
    fx_d, fy_d, cx_d, cy_d, _, _ = _colmap_camera_params(dst_cam)
    w_s, h_s = int(src_cam.width), int(src_cam.height)
    w_d, h_d = int(dst_cam.width), int(dst_cam.height)

    # COLMAP pixel centers are at (j + 0.5, i + 0.5)
    xs = torch.arange(w_d, dtype=torch.float64) + 0.5
    ys = torch.arange(h_d, dtype=torch.float64) + 0.5
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")

    x = (xx - cx_d) / fx_d
    y = (yy - cy_d) / fy_d
    r2 = x * x + y * y

    if model_s == "SIMPLE_RADIAL" and dist_s.size >= 1:
        k1 = float(dist_s[0])
        radial = 1.0 + k1 * r2
        xd = x * radial
        yd = y * radial
    elif model_s == "RADIAL" and dist_s.size >= 2:
        k1, k2 = float(dist_s[0]), float(dist_s[1])
        radial = 1.0 + k1 * r2 + k2 * (r2 * r2)
        xd = x * radial
        yd = y * radial
    elif model_s == "OPENCV" and dist_s.size >= 4:
        k1, k2, p1, p2 = (float(dist_s[i]) for i in range(4))
        radial = 1.0 + k1 * r2 + k2 * (r2 * r2)
        xy = x * y
        xd = x * radial + 2.0 * p1 * xy + p2 * (r2 + 2.0 * x * x)
        yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * xy
    else:
        xd, yd = x, y

    u_s = fx_s * xd + cx_s
    v_s = fy_s * yd + cy_s

    # Map COLMAP pixel center coordinates [0.5 .. W-0.5] to align_corners=False normalized [-1, 1]
    gx = (2.0 * u_s / float(w_s) - 1.0).to(torch.float32)
    gy = (2.0 * v_s / float(h_s) - 1.0).to(torch.float32)
    return torch.stack([gx, gy], dim=-1).unsqueeze(0)  # [1, H_d, W_d, 2]


def _read_colmap_cameras_and_images(sparse_dir: Path):
    from traj_stabilizer.core.colmap_io import (
        read_cameras_binary,
        read_cameras_text,
        read_images_binary,
        read_images_text,
    )

    if (sparse_dir / "cameras.bin").is_file():
        return read_cameras_binary(sparse_dir / "cameras.bin"), read_images_binary(
            sparse_dir / "images.bin"
        )
    if (sparse_dir / "cameras.txt").is_file():
        return read_cameras_text(sparse_dir / "cameras.txt"), read_images_text(
            sparse_dir / "images.txt"
        )
    raise FileNotFoundError(f"No COLMAP cameras.bin/txt found in {sparse_dir}")


def undistort_masks_with_colmap(
    raw_dynamic_mask_dir: str | Path,
    out_dynamic_mask_dir: str | Path,
    raw_sparse_dir: str | Path,
    undist_sparse_dir: str | Path,
    *,
    raw_instance_mask_dir: str | Path | None = None,
    out_instance_mask_dir: str | Path | None = None,
) -> int:
    """Remap raw-frame SAM2 binary & instance masks into COLMAP undistorted pixel coordinates.

    Ensures 0-pixel radial distortion misalignment when `colmap image_undistorter` changes
    camera intrinsics/distortion between `sfm_work/images` and `dense/images`.
    """
    raw_dyn_dir = Path(raw_dynamic_mask_dir)
    out_dyn_dir = Path(out_dynamic_mask_dir)
    raw_inst_dir = Path(raw_instance_mask_dir) if raw_instance_mask_dir else None
    out_inst_dir = Path(out_instance_mask_dir) if out_instance_mask_dir else None

    _recreate_dir(out_dyn_dir)
    if out_inst_dir is not None:
        _recreate_dir(out_inst_dir)

    src_cams, src_imgs = _read_colmap_cameras_and_images(Path(raw_sparse_dir))
    dst_cams, dst_imgs = _read_colmap_cameras_and_images(Path(undist_sparse_dir))

    src_by_name = {entry.name: entry for entry in src_imgs.values()}
    dst_entries = sorted(dst_imgs.values(), key=lambda e: e.name)

    grid_cache: dict[tuple[int, int], torch.Tensor] = {}
    remapped_count = 0

    for dst_entry in dst_entries:
        name = dst_entry.name
        stem = Path(name).stem
        raw_mask_path = raw_dyn_dir / f"{stem}.png"
        if not raw_mask_path.is_file():
            raw_mask_path = raw_dyn_dir / name
        if not raw_mask_path.is_file():
            raise GroundedSAM2Error(f"Missing raw dynamic mask for undistorted frame {name}")

        dst_cam = dst_cams[dst_entry.camera_id]
        src_entry = src_by_name.get(name)
        src_cam = src_cams[src_entry.camera_id] if src_entry is not None else next(iter(src_cams.values()))

        cache_key = (int(src_cam.id), int(dst_cam.id))
        grid = grid_cache.get(cache_key)
        if grid is None:
            grid = _build_colmap_undistort_grid(src_cam, dst_cam)
            grid_cache[cache_key] = grid

        with Image.open(raw_mask_path) as im:
            m_arr = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
        m_t = torch.from_numpy(m_arr).view(1, 1, m_arr.shape[0], m_arr.shape[1])
        m_undist = F.grid_sample(
            m_t, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )[0, 0]
        m_u8 = torch.where(m_undist > 0.5, 255, 0).to(torch.uint8).numpy()
        Image.fromarray(m_u8, mode="L").save(out_dyn_dir / f"{stem}.png")

        if raw_inst_dir is not None and out_inst_dir is not None:
            inst_path = raw_inst_dir / f"{stem}.npy"
            if inst_path.is_file():
                ids = np.load(inst_path)
                ids_t = torch.from_numpy(ids.astype(np.float32)).view(1, 1, ids.shape[0], ids.shape[1])
                ids_undist = (
                    F.grid_sample(
                        ids_t, grid, mode="nearest", padding_mode="zeros", align_corners=False
                    )[0, 0]
                    .round()
                    .clamp(0, 65535)
                    .to(torch.int32)
                    .numpy()
                    .astype(np.uint16)
                )
                np.save(out_inst_dir / f"{stem}.npy", ids_undist)

        remapped_count += 1

    log.info(
        "Undistorted %d foreground masks via COLMAP camera remap -> %s",
        remapped_count,
        out_dyn_dir,
    )
    return remapped_count
