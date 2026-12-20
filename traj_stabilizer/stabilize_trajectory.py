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

# Ensure local `core` package and repo root (`models`) are importable regardless of cwd.
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.colmap_io import read_colmap_scene
from core.colmap_runner import _select_best_sparse_model, run_colmap_sfm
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

    # COLMAP / GLOMAP SfM options (only when --sparse is not set)
    p.add_argument(
        "--sfm_backend",
        type=str,
        default="colmap-global",
        choices=["auto", "colmap", "glomap", "colmap-global"],
        help="SfM backend: colmap-global (default, COLMAP built-in GLOMAP), auto, colmap, or standalone glomap.",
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

    # Dynamic foreground segmentation (Grounded-SAM-2) for masked SfM + layered stabilization
    p.add_argument(
        "--enable_fg_seg",
        action="store_true",
        help="Run Grounded-SAM-2 to segment dynamic foregrounds before SfM and export aligned masks for layered stabilization.",
    )
    p.add_argument(
        "--gsam2_root",
        type=str,
        default=None,
        help="Path to Grounded-SAM-2 repository root (containing sam2/ and checkpoints/).",
    )
    p.add_argument(
        "--gsam2_python",
        type=str,
        default=None,
        help="Optional Python executable for Grounded-SAM-2 (defaults to current interpreter).",
    )
    p.add_argument(
        "--gsam2_runner",
        type=str,
        default=None,
        help="Optional custom Grounded-SAM-2 runner script (default uses built-in models/grounded_sam2_worker.py).",
    )
    p.add_argument(
        "--gsam2_prompt",
        type=str,
        default="person",
        help="Text prompt for Grounded-SAM-2 dynamic foreground segmentation (default: 'person').",
    )
    p.add_argument("--gsam2_checkpoint", type=str, default=None, help="Optional explicit SAM2 checkpoint path.")
    p.add_argument("--gsam2_config", type=str, default=None, help="Optional explicit SAM2 Hydra config path.")
    p.add_argument(
        "--gsam2_ckpt_dir",
        type=str,
        default=None,
        help="Optional external checkpoint directory containing SAM2 .pt and/or GroundingDINO weights.",
    )
    p.add_argument(
        "--gsam2_grounding_model_id",
        type=str,
        default="IDEA-Research/grounding-dino-tiny",
        help="HuggingFace model ID for GroundingDINO (default: IDEA-Research/grounding-dino-tiny).",
    )
    p.add_argument("--gsam2_step", type=int, default=20, help="Keyframe re-detection interval for SAM2 tracking.")
    p.add_argument("--gsam2_box_threshold", type=float, default=0.35, help="GroundingDINO box confidence threshold.")
    p.add_argument("--gsam2_text_threshold", type=float, default=0.25, help="GroundingDINO text confidence threshold.")
    p.add_argument(
        "--gsam2_max_side",
        type=int,
        default=0,
        help="Max image long edge passed to SAM2 tracker (0 = full original resolution for sharpest masks; default: 0).",
    )
    p.add_argument(
        "--colmap_mask_dilate_px",
        type=int,
        default=8,
        help="Dilation radius (px) around dynamic foregrounds excluded from COLMAP/GLOMAP feature extraction.",
    )
    p.add_argument(
        "--gsam2_device",
        type=str,
        default="cuda",
        help="Device for Grounded-SAM-2 worker (default: cuda).",
    )
    p.add_argument(
        "--fg_mask_dir",
        type=str,
        default=None,
        help="Optional precomputed foreground binary mask directory (aligned with final image_dir).",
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
    return p


def main() -> None:
    args = build_parser().parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(args.work_dir).resolve() if args.work_dir else (out_dir / "sfm_work")

    # Step 1: Resolve COLMAP sparse reconstruction and corresponding image directory.
    sparse_dir: Path
    final_image_dir: Path | None = Path(args.image_dir).resolve() if args.image_dir else None
    final_fg_mask_dir: Path | None = Path(args.fg_mask_dir).resolve() if args.fg_mask_dir else None
    final_fg_instance_dir: Path | None = None

    def _run_fg_segmentation(target_images_dir: Path):
        from models.grounded_sam2_runner import GroundedSAM2Config, run_grounded_sam2_masks

        if not args.gsam2_root:
            raise SystemExit(
                "Error: --enable_fg_seg requires --gsam2_root pointing to Grounded-SAM-2."
            )
        gsam_cfg = GroundedSAM2Config(
            gsam2_root=Path(args.gsam2_root),
            prompt=args.gsam2_prompt,
            python_exe=args.gsam2_python,
            custom_runner=args.gsam2_runner,
            sam2_checkpoint=args.gsam2_checkpoint,
            sam2_config=args.gsam2_config,
            ckpt_dir=args.gsam2_ckpt_dir,
            grounding_model_id=args.gsam2_grounding_model_id,
            step=int(args.gsam2_step),
            box_threshold=float(args.gsam2_box_threshold),
            text_threshold=float(args.gsam2_text_threshold),
            sam_max_side=int(args.gsam2_max_side),
            dynamic_mask_dilate_px=0,
            colmap_mask_dilate_px=int(args.colmap_mask_dilate_px),
            device=args.gsam2_device,
        )
        log.info(
            "Running Grounded-SAM-2 dynamic foreground segmentation on %s (prompt=%r)...",
            target_images_dir,
            args.gsam2_prompt,
        )
        return run_grounded_sam2_masks(
            image_dir=target_images_dir,
            workspace=work_dir / "dynamic_masks",
            cfg=gsam_cfg,
        )

    if args.sparse is not None:
        sparse_dir = Path(args.sparse).resolve()
        log.info("Using existing COLMAP sparse reconstruction: %s", sparse_dir)
        if args.enable_fg_seg and final_fg_mask_dir is None:
            if final_image_dir is None or not final_image_dir.is_dir():
                raise SystemExit(
                    "Error: --enable_fg_seg with --sparse requires --image_dir."
                )
            dyn_out = _run_fg_segmentation(final_image_dir)
            final_fg_mask_dir = out_dir / "fg_masks"
            final_fg_instance_dir = out_dir / "fg_instance_ids"
            shutil.rmtree(final_fg_mask_dir, ignore_errors=True)
            shutil.rmtree(final_fg_instance_dir, ignore_errors=True)
            shutil.copytree(dyn_out.dynamic_mask, final_fg_mask_dir)
            shutil.copytree(dyn_out.instance_mask, final_fg_instance_dir)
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

        effective_mask_dir: str | Path | None = args.mask_dir
        dyn_out = None
        if args.enable_fg_seg:
            dyn_out = _run_fg_segmentation(sfm_image_dir)
            if effective_mask_dir is None:
                effective_mask_dir = dyn_out.colmap_mask
                log.info(
                    "Passing Grounded-SAM-2 static mask to SfM (--ImageReader.mask_path=%s)",
                    effective_mask_dir,
                )

        log.info("Running SfM on %s (backend=%s)", sfm_image_dir, args.sfm_backend)
        sparse_dir, final_image_dir = run_colmap_sfm(
            sfm_image_dir,
            work_dir / "colmap",
            mask_dir=effective_mask_dir,
            camera_model=args.camera_model,
            single_camera=not args.multi_camera,
            use_gpu=not args.colmap_cpu,
            matcher=args.matcher,
            sequential_overlap=args.sequential_overlap,
            sfm_backend=args.sfm_backend,
            undistort=not args.no_undistort,
        )
        log.info("SfM finished: sparse=%s, images=%s", sparse_dir, final_image_dir)

        if dyn_out is not None:
            final_fg_mask_dir = out_dir / "fg_masks"
            final_fg_instance_dir = out_dir / "fg_instance_ids"
            if not args.no_undistort:
                from models.grounded_sam2_runner import undistort_masks_with_colmap

                raw_sparse, _ = _select_best_sparse_model(work_dir / "colmap" / "sparse")
                undistort_masks_with_colmap(
                    raw_dynamic_mask_dir=dyn_out.dynamic_mask,
                    out_dynamic_mask_dir=final_fg_mask_dir,
                    raw_sparse_dir=raw_sparse,
                    undist_sparse_dir=sparse_dir,
                    raw_instance_mask_dir=dyn_out.instance_mask,
                    out_instance_mask_dir=final_fg_instance_dir,
                )
            else:
                shutil.rmtree(final_fg_mask_dir, ignore_errors=True)
                shutil.rmtree(final_fg_instance_dir, ignore_errors=True)
                shutil.copytree(dyn_out.dynamic_mask, final_fg_mask_dir)
                shutil.copytree(dyn_out.instance_mask, final_fg_instance_dir)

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
        fg_mask_dir=final_fg_mask_dir,
        fg_instance_dir=final_fg_instance_dir,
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
