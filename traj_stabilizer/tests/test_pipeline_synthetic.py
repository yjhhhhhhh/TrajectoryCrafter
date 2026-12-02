#!/usr/bin/env python3
"""Self-contained synthetic tests for traj_stabilizer (no COLMAP or GPU required)."""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

_PKG_DIR = Path(__file__).resolve().parent.parent
if str(_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(_PKG_DIR))

from core.colmap_io import read_colmap_scene
from core.config import load_config
from core.exporter import align_disparity_to_colmap_depth, export_for_trajectorycrafter
from core.frame_optimizer import FrameTrajectoryOptimizer
from core.se3 import so3_exp
from core.spline_trajectory import SplineTrajectoryFitter


def _rotmat_to_qvec(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to COLMAP wxyz quaternion."""
    trace = np.trace(R)
    if trace > 0:
        s = 0.5 / math.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    else:
        idx = int(np.argmax([R[0, 0], R[1, 1], R[2, 2]]))
        if idx == 0:
            s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            w = (R[2, 1] - R[1, 2]) / s
            x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s
            z = (R[0, 2] + R[2, 0]) / s
        elif idx == 1:
            s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            w = (R[0, 2] - R[2, 0]) / s
            x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s
            z = (R[1, 2] + R[2, 1]) / s
        else:
            s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            w = (R[1, 0] - R[0, 1]) / s
            x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s
            z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / np.linalg.norm(q)


def _create_synthetic_colmap_txt(sparse_dir: Path, n_frames: int = 80) -> None:
    """Create a synthetic shaky COLMAP text reconstruction with stationary head & tail."""
    sparse_dir.mkdir(parents=True, exist_ok=True)
    w, h = 1280, 720
    fx, fy, cx, cy = 900.0, 900.0, 640.0, 360.0

    # cameras.txt
    (sparse_dir / "cameras.txt").write_text(
        f"# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
        f"1 PINHOLE {w} {h} {fx} {fy} {cx} {cy}\n",
        encoding="utf-8",
    )

    # Synthetic 3D points in front of the camera (Z in [3, 12])
    rng = np.random.default_rng(42)
    pts3d = np.column_stack(
        [
            rng.uniform(-2.0, 4.0, size=60),
            rng.uniform(-1.5, 1.5, size=60),
            rng.uniform(3.0, 12.0, size=60),
        ]
    )
    pt_lines = ["# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]"]
    for idx, p in enumerate(pts3d, start=1):
        pt_lines.append(f"{idx} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} 128 128 128 0.5")
    (sparse_dir / "points3D.txt").write_text("\n".join(pt_lines) + "\n", encoding="utf-8")

    # Smooth trajectory + stationary head (0..19) + moving (20..59) + stationary tail (60..79) + high-freq jitter
    img_lines = ["# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME"]
    for i in range(n_frames):
        if i < 20:
            s = 0.0
        elif i < 60:
            u = (i - 20) / 40.0
            s = 3 * u * u - 2 * u * u * u  # smoothstep
        else:
            s = 1.0

        # True smooth center + high-frequency hand-held jitter
        jitter_t = np.array(
            [
                0.008 * math.sin(1.9 * i),
                0.012 * math.cos(2.3 * i),
                0.005 * math.sin(1.5 * i),
            ]
        )
        # Keep stationary segments slightly noisy to test stationary detection
        scale_jit = 0.02 if (i < 20 or i >= 60) else 1.0
        c = np.array([1.5 * s, 0.2 * math.sin(math.pi * s), 0.3 * s]) + scale_jit * jitter_t

        yaw = 0.25 * s + scale_jit * 0.03 * math.sin(2.1 * i)
        pitch = 0.05 * math.sin(math.pi * s) + scale_jit * 0.025 * math.cos(1.7 * i)
        roll = scale_jit * 0.02 * math.sin(2.7 * i)
        R_c2w = so3_exp(torch.tensor([pitch, yaw, roll], dtype=torch.float64)).numpy()

        # Convert c2w -> w2c for COLMAP
        R_w2c = R_c2w.T
        t_w2c = -R_w2c @ c
        qvec = _rotmat_to_qvec(R_w2c)

        # Project 3D points to build 2D-3D correspondences
        obs_tokens: list[str] = []
        for pid, p in enumerate(pts3d, start=1):
            pc = R_w2c @ p + t_w2c
            if pc[2] <= 0.5:
                continue
            u_px = fx * (pc[0] / pc[2]) + cx
            v_px = fy * (pc[1] / pc[2]) + cy
            if 0.0 <= u_px < w and 0.0 <= v_px < h:
                obs_tokens.append(f"{u_px:.2f} {v_px:.2f} {pid}")

        img_lines.append(
            f"{i+1} {qvec[0]:.8f} {qvec[1]:.8f} {qvec[2]:.8f} {qvec[3]:.8f} "
            f"{t_w2c[0]:.8f} {t_w2c[1]:.8f} {t_w2c[2]:.8f} 1 {i+1:06d}.png"
        )
        img_lines.append(" ".join(obs_tokens))

    (sparse_dir / "images.txt").write_text("\n".join(img_lines) + "\n", encoding="utf-8")


def run_all_tests() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        sparse_dir = tmp_path / "sparse"
        _create_synthetic_colmap_txt(sparse_dir, n_frames=80)

        # 1. Test COLMAP scene + sparse 3D observations reading
        scene = read_colmap_scene(sparse_dir, load_points3d=True)
        assert scene.c2w.shape == (80, 4, 4)
        assert scene.Ks.shape == (80, 3, 3)
        assert scene.sparse_obs is not None and len(scene.sparse_obs) == 80
        assert sum(len(o) for o in scene.sparse_obs) > 500

        # 2. Test all 4 configs (auto-segmented P-spline, global P-spline, lowdim B-spline, frame_smooth)
        for cfg_name in [
            "pspline_auto_segments.yaml",
            "pspline_global.yaml",
            "bspline_lowdim.yaml",
            "frame_smooth.yaml",
        ]:
            cfg = load_config(_PKG_DIR / "configs" / cfg_name)
            if cfg.method == "spline":
                cfg.spline.iterations = 250  # fast test run
                res = SplineTrajectoryFitter(cfg.spline, device="cpu").fit(
                    scene.c2w.astype(np.float32)
                )
            else:
                cfg.frame_smooth.iterations = 150
                res = FrameTrajectoryOptimizer(cfg.frame_smooth, device="cpu").fit(
                    scene.c2w.astype(np.float32)
                )

            out_dir = tmp_path / f"out_{cfg_name.replace('.yaml', '')}"
            outputs = export_for_trajectorycrafter(
                out_dir=out_dir,
                scene=scene,
                c2w_stable=res.c2w,
                image_dir=None,
                sparse_dir=sparse_dir,
                losses=res.losses,
                config_obj=cfg,
                metadata=res.metadata,
                tc_width=1024,
                tc_height=576,
                save_plots=False,
            )

            # Verify exported files and geometric validity
            bundle = torch.load(
                outputs["trajectorycrafter_pt"], map_location="cpu", weights_only=False
            )
            assert bundle["pose_s"].shape == (80, 4, 4)
            assert bundle["pose_t"].shape == (80, 4, 4)
            assert bundle["pose_t_rot_only"].shape == (80, 4, 4)
            assert bundle["K"].shape == (80, 3, 3)

            # Verify pose_s == inv(c2w_src) and pose_t == inv(c2w_stable)
            eye = torch.eye(4).unsqueeze(0).expand(80, 4, 4)
            err_s = (bundle["pose_s"] @ bundle["c2w_src"] - eye).abs().max().item()
            err_t = (bundle["pose_t"] @ bundle["c2w_stable"] - eye).abs().max().item()
            assert err_s < 1e-4, f"pose_s inversion error too large: {err_s}"
            assert err_t < 1e-4, f"pose_t inversion error too large: {err_t}"

            # Verify rotation-only keeps exact original translation
            t_diff_rot = (
                bundle["c2w_stable_rot_only"][:, :3, 3] - bundle["c2w_src"][:, :3, 3]
            ).abs().max().item()
            assert t_diff_rot < 1e-6

            # Verify acceleration energy decreased substantially
            metrics = json.loads(outputs["metrics_json"].read_text(encoding="utf-8"))
            pos_red = metrics["diagnostics"]["position_accel_reduction_ratio"]
            rot_red = metrics["diagnostics"]["rotation_accel_reduction_ratio"]
            assert pos_red > 0.5, f"{cfg_name}: pos_red={pos_red}"
            assert rot_red > 0.5, f"{cfg_name}: rot_red={rot_red}"

            # Verify 3-line approx txt exists and has 3 lines of 80 floats
            txt_lines = outputs["traj_approx_txt"].read_text(encoding="utf-8").strip().splitlines()
            assert len(txt_lines) == 3
            assert all(len(line.split()) == 80 for line in txt_lines)

            print(
                f"[PASS] {cfg_name}: pos_accel_reduction={pos_red*100:.1f}%, "
                f"rot_accel_reduction={rot_red*100:.1f}%"
            )

        # 3. Test DepthCrafter disparity -> COLMAP sparse depth alignment
        # Construct synthetic inverse depth: disp = (1/Z - b_true) / a_true
        h_d, w_d = 144, 256
        raw_disp = torch.full((80, 1, h_d, w_d), 0.3, dtype=torch.float32)
        a_true, b_true = 0.25, 0.05
        sx, sy = w_d / float(scene.width), h_d / float(scene.height)
        for i, obs in enumerate(scene.sparse_obs):
            for u, v, z in obs:
                ui = min(w_d - 1, max(0, int(round(u * sx))))
                vi = min(h_d - 1, max(0, int(round(v * sy))))
                d_val = (1.0 / z - b_true) / a_true
                raw_disp[i, 0, vi, ui] = float(np.clip(d_val, 0.0, 1.0))

        aligned_depth, align_stats = align_disparity_to_colmap_depth(
            raw_disp, scene.sparse_obs, scene.width, scene.height
        )
        assert aligned_depth.shape == (80, 1, h_d, w_d)
        assert align_stats["aligned"] is True
        assert align_stats["median_rel_depth_error"] < 0.05, align_stats
        print(
            f"[PASS] depth alignment: median_rel_err={align_stats['median_rel_depth_error']:.4f}, "
            f"a={align_stats['scale_a']:.4f} (true {a_true}), b={align_stats['shift_b']:.4f} (true {b_true})"
        )

    print("\nAll traj_stabilizer synthetic tests passed!")


if __name__ == "__main__":
    run_all_tests()
