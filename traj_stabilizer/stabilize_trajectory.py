#!/usr/bin/env python3
"""Standalone StabiGS-based camera trajectory stabilizer for TrajectoryCrafter.

Turns a shaky input video (or extracted image folder, or existing COLMAP sparse
reconstruction) into a stabilized camera trajectory package that can be directly
fed into TrajectoryCrafter.

Examples:
    # 1. End-to-end from a raw video (extract frames -> COLMAP -> P-spline -> export)
    python stabilize_trajectory.py \
        --video /path/to/shaky.mp4 \
        --out_dir /Data/yanjiahui/results/TrajectoryCrafter/stabilized_traj \
        --config configs/pspline_auto_segments.yaml

    # 2. Directly from an existing COLMAP sparse/0 (seconds on CPU)
    python stabilize_trajectory.py \
        --sparse /path/to/colmap/sparse/0 \
        --image_dir /path/to/images \
        --out_dir /Data/yanjiahui/results/TrajectoryCrafter/stabilized_traj \
        --config configs/pspline_auto_segments.yaml
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

import numpy as np

# Ensure local `core` package is importable regardless of current working directory.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from core.colmap_io import read_colmap_scene
from core.colmap_runner import run_colmap_sfm
from core.config import load_config
from core.exporter import export_for_trajectorycrafter
from core.frame_optimizer import FrameTrajectoryOptimizer
from core.spline_trajectory import SplineTrajectoryFitter
from core.video import extract_frames

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("stabilize_trajectory")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Extract and stabilize camera trajectory from a monocular video for TrajectoryCrafter."
    )

    # Input source (choose one of --video, --image_dir, or --sparse)
    p.add_argument("--video", type=str, default=None, help="Input shaky video path (.mp4/.mov/...).")
    p.add_argument(
        "--image_dir",
        type=str,
        default=None,
        help="Input image directory (used directly with --sparse, or as input to COLMAP when --video is not set).",
    )
    p.add_argument(
        "--sparse",
        type=str,
        default=None,
        help="Existing COLMAP sparse/0 directory. When provided, skips frame extraction and COLMAP.",
    )
    p.add_argument(
        "--mask_dir",
        type=str,
        default=None,
        help="Optional COLMAP feature mask directory (excluding dynamic regions during SfM).",
    )

    # Output & workspace
    p.add_argument(
        "--out_dir",
        type=str,
        required=True,
        help="Output directory for stabilized trajectory files.",
    )
    p.add_argument(
        "--work_dir",
        type=str,
        default=None,
        help="Intermediate workspace for extracted frames and COLMAP (defaults to <out_dir>/sfm_work).",
    )

    # Frame extraction options (only when --video is set)
    p.add_argument("--fps", type=float, default=None, help="Optional target FPS when extracting frames.")
    p.add_argument("--stride", type=int, default=1, help="Frame sampling stride when extracting from video.")
    p.add_argument("--max_frames", type=int, default=None, help="Optional cap on extracted frame count.")

    # COLMAP SfM options (only when --sparse is not set)
    p.add_argument(
        "--sfm_backend",
        type=str,
        default="auto",
        choices=["auto", "colmap", "glomap", "colmap-global"],
        help="SfM backend: auto (glomap if installed else colmap), colmap, glomap, or colmap-global.",
    )
    p.add_argument("--camera_model", type=str, default="SIMPLE_RADIAL", help="COLMAP camera model.")
    p.add_argument("--multi_camera", action="store_true", help="Do not share intrinsics across frames.")
    p.add_argument("--matcher", type=str, default="sequential", choices=["sequential", "exhaustive"])
    p.add_argument("--sequential_overlap", type=int, default=30, help="COLMAP sequential matcher overlap.")
    p.add_argument("--colmap_cpu", action="store_true", help="Force CPU mode for COLMAP.")
    p.add_argument(
        "--no_undistort",
        action="store_true",
        help="Skip COLMAP image_undistorter (recommended to keep undistort enabled unless frames are already pinhole).",
    )

    # Trajectory stabilization config
    p.add_argument(
        "--config",
        type=str,
        default=str(_THIS_DIR / "configs" / "pspline_global.yaml"),
        help="YAML config file for trajectory stabilization (default: pspline_global.yaml).",
    )
    p.add_argument(
        "--method",
        type=str,
        default=None,
        choices=["spline", "frame_smooth"],
        help="Override stabilization method from config ('spline' or 'frame_smooth').",
    )
    p.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="PyTorch device for trajectory fitting (default: cpu; fast enough and uses zero VRAM).",
    )

    # TrajectoryCrafter export geometry
    p.add_argument(
        "--tc_width",
        type=int,
        default=None,
        help="Target width for scaled intrinsics K in trajectorycrafter_poses.pt (auto: 1024 landscape / 576 portrait).",
    )
    p.add_argument(
        "--tc_height",
        type=int,
        default=None,
        help="Target height for scaled intrinsics K in trajectorycrafter_poses.pt (auto: 576 landscape / 1024 portrait).",
    )
    p.add_argument("--no_plots", action="store_true", help="Disable matplotlib diagnostic plots.")
    p.add_argument(
        "--keep_sfm_work",
        action="store_true",
        help="Keep duplicate extracted frames and COLMAP database.db (cleaned by default to save disk).",
    )
    return p


def main() -> None:
    args = build_parser().parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(args.work_dir).resolve() if args.work_dir else (out_dir / "sfm_work")

    # Step 1: Resolve COLMAP sparse reconstruction and corresponding image directory.
    sparse_dir: Path
    final_image_dir: Path | None = Path(args.image_dir).resolve() if args.image_dir else None

    if args.sparse is not None:
        sparse_dir = Path(args.sparse).resolve()
        log.info("Using existing COLMAP sparse reconstruction: %s", sparse_dir)
    else:
        if args.video is not None:
            extracted_dir = work_dir / "images"
            log.info("Extracting frames from %s -> %s", args.video, extracted_dir)
            extract_frames(
                args.video,
                extracted_dir,
                fps=args.fps,
                stride=args.stride,
                max_frames=args.max_frames,
            )
            sfm_image_dir = extracted_dir
        elif args.image_dir is not None:
            sfm_image_dir = Path(args.image_dir).resolve()
        else:
            raise SystemExit(
                "Error: You must specify one of --video, --image_dir, or --sparse."
            )

        log.info("Running SfM on %s (backend=%s)", sfm_image_dir, args.sfm_backend)
        sparse_dir, final_image_dir = run_colmap_sfm(
            sfm_image_dir,
            work_dir / "colmap",
            mask_dir=args.mask_dir,
            camera_model=args.camera_model,
            single_camera=not args.multi_camera,
            use_gpu=not args.colmap_cpu,
            matcher=args.matcher,
            sequential_overlap=args.sequential_overlap,
            sfm_backend=args.sfm_backend,
            undistort=not args.no_undistort,
        )
        log.info("COLMAP finished: sparse=%s, images=%s", sparse_dir, final_image_dir)

        # Immediately remove redundant intermediate files (COLMAP database.db, stereo dir,
        # and raw pre-undistort frames when undistorted frames were generated) to cut peak disk usage.
        if not args.keep_sfm_work:
            colmap_db_dir = work_dir / "colmap" / "colmap_work"
            if colmap_db_dir.is_dir():
                shutil.rmtree(colmap_db_dir, ignore_errors=True)
            stereo_dir = work_dir / "colmap" / "dense" / "stereo"
            if stereo_dir.is_dir():
                shutil.rmtree(stereo_dir, ignore_errors=True)
            if (
                args.video is not None
                and final_image_dir is not None
                and final_image_dir.resolve() != (work_dir / "images").resolve()
                and (work_dir / "images").is_dir()
            ):
                shutil.rmtree(work_dir / "images", ignore_errors=True)
            log.info("Cleaned redundant COLMAP intermediate files to save disk space.")

    # Step 2: Load COLMAP camera trajectory, intrinsics, and sparse 3D observations.
    scene = read_colmap_scene(sparse_dir, load_points3d=True)
    log.info(
        "Loaded COLMAP scene: %d registered frames, resolution=%dx%d, sparse_obs=%s",
        len(scene.image_names),
        scene.width,
        scene.height,
        "yes" if scene.sparse_obs is not None else "no",
    )
    if len(scene.image_names) < 4:
        raise SystemExit(
            f"Error: COLMAP scene at {sparse_dir} only has {len(scene.image_names)} registered "
            "frame(s); at least 4 frames are required for trajectory stabilization."
        )

    # Step 3: Stabilize camera trajectory using StabiGS method.
    cfg = load_config(args.config)
    method = (args.method or cfg.method).lower()
    log.info("Stabilizing trajectory with method=%s on device=%s", method, args.device)

    if method == "spline":
        fitter = SplineTrajectoryFitter(cfg.spline, device=args.device)
        result = fitter.fit(scene.c2w.astype(np.float32))
        used_cfg = cfg.spline
    elif method == "frame_smooth":
        optimizer = FrameTrajectoryOptimizer(cfg.frame_smooth, device=args.device)
        result = optimizer.fit(scene.c2w.astype(np.float32))
        used_cfg = cfg.frame_smooth
    else:
        raise ValueError(f"Unsupported method: {method!r}")

    # Step 4: Determine aspect-aware TrajectoryCrafter working resolution for K.
    if args.tc_width is not None and args.tc_height is not None:
        tc_w, tc_h = int(args.tc_width), int(args.tc_height)
    elif scene.height > scene.width:
        # Portrait video -> preserve vertical orientation
        tc_w, tc_h = 576, 1024
    else:
        # Landscape video -> default TrajectoryCrafter warping resolution
        tc_w, tc_h = 1024, 576

    outputs = export_for_trajectorycrafter(
        out_dir=out_dir,
        scene=scene,
        c2w_stable=result.c2w,
        image_dir=final_image_dir,
        sparse_dir=sparse_dir,
        losses=result.losses,
        config_obj=used_cfg,
        metadata=result.metadata,
        tc_width=tc_w,
        tc_height=tc_h,
        save_plots=not args.no_plots,
    )

    import json
    metrics_data = json.loads(outputs["metrics_json"].read_text(encoding="utf-8"))
    diag = metrics_data.get("diagnostics")
    print("\n=== Trajectory Stabilization Completed ===")
    print(f"Frames: {len(scene.image_names)} ({scene.width}x{scene.height} -> K scaled to {tc_w}x{tc_h})")
    for key, path in outputs.items():
        print(f"  - {key}: {path}")
    if isinstance(diag, dict):
        pos_red = diag.get("position_accel_reduction_ratio")
        rot_red = diag.get("rotation_accel_reduction_ratio")
        rot_max = diag.get("rotation_max_deg")
        if pos_red is not None and rot_red is not None:
            print(
                f"Diagnostics: pos_accel_reduction={pos_red*100:.1f}%, "
                f"rot_accel_reduction={rot_red*100:.1f}%, max_rot_diff={rot_max:.2f} deg"
            )
    print("\nNext step (run TrajectoryCrafter without modifying its original files):")
    print(
        f"  python {Path(__file__).resolve().parent / 'run_trajectorycrafter_stabilize.py'} "
        f"--traj_pt {outputs['trajectorycrafter_pt']} "
        f"--out_dir <your_video_output_dir> --low_gpu_memory_mode True --cpu_offload sequential"
    )


if __name__ == "__main__":
    main()
