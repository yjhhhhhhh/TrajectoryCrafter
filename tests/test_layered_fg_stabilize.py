"""Offline CPU-only unit tests for Grounded-SAM-2 + GLOMAP layered FG/BG stabilization."""

from __future__ import annotations

import importlib
import json
import math
import py_compile
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.grounded_sam2_runner import (
    GroundedSAM2Config,
    run_grounded_sam2_masks,
    undistort_masks_with_colmap,
)
from models.grounded_sam2_worker import (
    discover_local_grounding_dino_hf_dir,
    discover_sam2_checkpoint_and_config,
    normalize_gdino_prompt,
)
from models.matanyone_runner import MatAnyoneRunConfig, run_matanyone_alpha_matting
from models.stabilize_utils import (
    build_bg_exclusion_and_shadow_masks,
    center_crop_and_resize_video,
    compute_planar_billboard_homography,
    decontaminate_foreground_colors,
    estimate_smoothed_foreground_depths,
    filter_foreground_instances,
    load_foreground_masks,
    refine_foreground_alpha_guided,
    warp_and_composite_foreground_layer,
    warp_frame_homography_bicubic,
)


MOCK_GSAM2_RUNNER = r'''#!/usr/bin/env python3
"""Mock Grounded-SAM-2 runner for offline CPU unit testing."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--text", required=True)
    p.add_argument("--step", type=int, default=20)
    p.add_argument("--box_threshold", type=float, default=0.35)
    p.add_argument("--text_threshold", type=float, default=0.25)
    p.add_argument("--grounding_model_id", default="")
    p.add_argument("--sam2_checkpoint", default=None)
    p.add_argument("--sam2_config", default=None)
    args = p.parse_args()

    assert args.text == "person.", f"Expected normalized prompt 'person.', got {args.text!r}"
    out_data = Path(args.output_dir) / "mask_data"
    out_data.mkdir(parents=True, exist_ok=True)
    for jpg in sorted(Path(args.video_dir).glob("*.jpg")):
        with Image.open(jpg) as im:
            w, h = im.size
        # Create instance 1 (centered rectangle with a 2x2 enclosed interior hole to test flood-fill)
        ids = np.zeros((h, w), dtype=np.uint16)
        y0, y1 = h // 4, (3 * h) // 4
        x0, x1 = w // 3, (2 * w) // 3
        ids[y0:y1, x0:x1] = 1
        ids[(y0 + y1) // 2 - 1 : (y0 + y1) // 2 + 1, (x0 + x1) // 2 - 1 : (x0 + x1) // 2 + 1] = 0
        np.save(out_data / f"mask_{jpg.stem}.npy", ids)


if __name__ == "__main__":
    main()
'''


class TestLayeredFGStabilize(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # ------------------------------------------------------------------
    # 1. Prompt normalization & SAM2 checkpoint auto-discovery
    # ------------------------------------------------------------------
    def test_prompt_normalization_and_checkpoint_discovery(self) -> None:
        self.assertEqual(normalize_gdino_prompt("person"), "person.")
        self.assertEqual(normalize_gdino_prompt("  Person. "), "person.")
        self.assertEqual(normalize_gdino_prompt("person, car; bicycle"), "person. car. bicycle.")
        self.assertEqual(normalize_gdino_prompt(""), "person.")

        fake_root = self.tmp_dir / "Grounded-SAM-2"
        ckpts = fake_root / "checkpoints"
        ckpts.mkdir(parents=True)
        (ckpts / "sam2.1_hiera_tiny.pt").write_bytes(b"tiny")
        ckpt, cfg = discover_sam2_checkpoint_and_config(fake_root)
        self.assertEqual(ckpt.name, "sam2.1_hiera_tiny.pt")
        self.assertEqual(cfg, "configs/sam2.1/sam2.1_hiera_t.yaml")

        # When large checkpoint is also present, prefer large over tiny
        (ckpts / "sam2.1_hiera_large.pt").write_bytes(b"large")
        ckpt2, cfg2 = discover_sam2_checkpoint_and_config(fake_root)
        self.assertEqual(ckpt2.name, "sam2.1_hiera_large.pt")
        self.assertEqual(cfg2, "configs/sam2.1/sam2.1_hiera_l.yaml")

        # External shared checkpoints/Grounded-SAM-2 directory auto-discovery (SAM2 + HF GroundingDINO)
        ext_ckpt_dir = self.tmp_dir / "shared_ckpts" / "Grounded-SAM-2"
        gdino_dir = ext_ckpt_dir / "grounding-dino-tiny"
        gdino_dir.mkdir(parents=True)
        (ext_ckpt_dir / "sam2.1_hiera_base_plus.pt").write_bytes(b"base_plus")
        (gdino_dir / "config.json").write_text("{}", encoding="utf-8")
        (gdino_dir / "model.safetensors").write_bytes(b"weights")

        empty_root = self.tmp_dir / "Empty-Grounded-SAM-2"
        empty_root.mkdir()
        ckpt3, cfg3 = discover_sam2_checkpoint_and_config(
            empty_root, extra_ckpt_dirs=[ext_ckpt_dir]
        )
        self.assertEqual(ckpt3.name, "sam2.1_hiera_base_plus.pt")
        self.assertEqual(cfg3, "configs/sam2.1/sam2.1_hiera_b+.yaml")
        hf_found = discover_local_grounding_dino_hf_dir(
            "IDEA-Research/grounding-dino-tiny", empty_root, extra_ckpt_dirs=[ext_ckpt_dir]
        )
        self.assertEqual(hf_found, gdino_dir.resolve())

    # ------------------------------------------------------------------
    # 2. Mock Grounded-SAM-2 runner & COLMAP double-extension masks
    # ------------------------------------------------------------------
    def test_grounded_sam2_runner_and_colmap_masks(self) -> None:
        gsam_root = self.tmp_dir / "Grounded-SAM-2"
        gsam_root.mkdir(parents=True)
        runner = gsam_root / "mock_runner.py"
        runner.write_text(MOCK_GSAM2_RUNNER, encoding="utf-8")

        img_dir = self.tmp_dir / "images"
        img_dir.mkdir()
        h, w = 64, 96
        for i in range(3):
            arr = np.full((h, w, 3), 120 + i * 20, dtype=np.uint8)
            Image.fromarray(arr, mode="RGB").save(img_dir / f"{i + 1:06d}.png")

        cfg = GroundedSAM2Config(
            gsam2_root=gsam_root,
            prompt="person",
            custom_runner=str(runner),
            sam_max_side=48,  # tests downscale -> nearest upscale back to 96x64
            dynamic_mask_dilate_px=0,
            colmap_mask_dilate_px=4,
        )
        out = run_grounded_sam2_masks(img_dir, self.tmp_dir / "dyn_ws", cfg)

        self.assertTrue(out.manifest.is_file())
        manifest = json.loads(out.manifest.read_text(encoding="utf-8"))
        self.assertEqual(manifest["num_images"], 3)
        self.assertEqual(manifest["frames_with_foreground"], 3)

        # Verify full-res dynamic mask has enclosed center hole filled
        dyn0 = np.asarray(Image.open(out.dynamic_mask / "000001.png").convert("L"))
        self.assertEqual(dyn0.shape, (h, w))
        self.assertEqual(int(dyn0[h // 2, w // 2]), 255)
        self.assertEqual(int(dyn0[2, 2]), 0)

        # Verify COLMAP mask uses double extension `000001.png.png` and inverted polarity (255=static, 0=dynamic)
        colmap_mask_path = out.colmap_mask / "000001.png.png"
        self.assertTrue(colmap_mask_path.is_file())
        cm0 = np.asarray(Image.open(colmap_mask_path).convert("L"))
        self.assertEqual(cm0.shape, (h, w))
        self.assertEqual(int(cm0[h // 2, w // 2]), 0)   # dynamic ignored
        self.assertEqual(int(cm0[2, 2]), 255)          # static extracted
        # Dilated margin around dynamic box is also ignored (0)
        self.assertGreater((cm0 == 0).sum(), (dyn0 == 255).sum())

        # Verify continuous instance IDs preserved
        inst0 = np.load(out.instance_mask / "000001.npy")
        self.assertEqual(inst0.dtype, np.uint16)
        self.assertEqual(int(inst0[h // 2, w // 2]), 1)

    # ------------------------------------------------------------------
    # 3. Exact COLMAP SIMPLE_RADIAL undistortion mask remapping
    # ------------------------------------------------------------------
    def test_colmap_simple_radial_mask_undistortion(self) -> None:
        raw_sparse = self.tmp_dir / "raw_sparse"
        undist_sparse = self.tmp_dir / "undist_sparse"
        raw_masks = self.tmp_dir / "raw_masks"
        raw_insts = self.tmp_dir / "raw_insts"
        out_masks = self.tmp_dir / "out_masks"
        out_insts = self.tmp_dir / "out_insts"
        for d in (raw_sparse, undist_sparse, raw_masks, raw_insts):
            d.mkdir(parents=True)

        w, h = 160, 120
        f, cx, cy, k1 = 120.0, 80.0, 60.0, -0.20

        (raw_sparse / "cameras.txt").write_text(
            f"1 SIMPLE_RADIAL {w} {h} {f} {cx} {cy} {k1}\n", encoding="utf-8"
        )
        (raw_sparse / "images.txt").write_text(
            "1 1 0 0 0 0 0 0 1 000001.png\n\n", encoding="utf-8"
        )
        (undist_sparse / "cameras.txt").write_text(
            f"1 PINHOLE {w} {h} {f} {f} {cx} {cy}\n", encoding="utf-8"
        )
        (undist_sparse / "images.txt").write_text(
            "1 1 0 0 0 0 0 0 1 000001.png\n\n", encoding="utf-8"
        )

        # True undistorted circle centered off-axis at (u_u=130, v_u=90), radius=12
        # Construct its distorted counterpart in raw camera pixels using exact forward SIMPLE_RADIAL
        yy, xx = np.meshgrid(np.arange(h) + 0.5, np.arange(w) + 0.5, indexing="ij")
        x_u = (xx - cx) / f
        y_u = (yy - cy) / f
        r2 = x_u * x_u + y_u * y_u
        u_d = f * x_u * (1.0 + k1 * r2) + cx
        v_d = f * y_u * (1.0 + k1 * r2) + cy

        # Build distorted raw mask by marking distorted coordinates of an undistorted circle
        # Evaluate raw pixels directly by inverting via fixed-point iteration
        raw_mask = np.zeros((h, w), dtype=np.uint8)
        raw_inst = np.zeros((h, w), dtype=np.uint16)
        u_c, v_c, rad = 125.0, 85.0, 14.0
        for iy in range(h):
            for ix in range(w):
                xd = (ix + 0.5 - cx) / f
                yd = (iy + 0.5 - cy) / f
                # Fixed-point inverse of x_d = x_u * (1 + k1 * r_u^2)
                xu, yu = xd, yd
                for _ in range(10):
                    ru2 = xu * xu + yu * yu
                    denom = 1.0 + k1 * ru2
                    xu = xd / denom
                    yu = yd / denom
                uu = f * xu + cx
                vv = f * yu + cy
                if (uu - u_c) ** 2 + (vv - v_c) ** 2 <= rad ** 2:
                    raw_mask[iy, ix] = 255
                    raw_inst[iy, ix] = 3

        Image.fromarray(raw_mask, mode="L").save(raw_masks / "000001.png")
        np.save(raw_insts / "000001.npy", raw_inst)

        cnt = undistort_masks_with_colmap(
            raw_masks, out_masks, raw_sparse, undist_sparse,
            raw_instance_mask_dir=raw_insts, out_instance_mask_dir=out_insts,
        )
        self.assertEqual(cnt, 1)

        undist_m = np.asarray(Image.open(out_masks / "000001.png").convert("L")) > 127
        expected_m = ((xx - u_c) ** 2 + (yy - v_c) ** 2) <= rad ** 2
        iou = float((undist_m & expected_m).sum()) / float((undist_m | expected_m).sum())
        self.assertGreater(iou, 0.94, f"Undistorted mask IoU too low: {iou:.4f}")
        undist_i = np.load(out_insts / "000001.npy")
        self.assertEqual(int(undist_i[int(v_c), int(u_c)]), 3)

    # ------------------------------------------------------------------
    # 4. Guided-filter edge alpha matting & color decontamination
    # ------------------------------------------------------------------
    def test_guided_matting_and_color_decontamination(self) -> None:
        h, w = 64, 64
        # Dark hair left of x=30 ([0.08, 0.08, 0.08]), bright sky right of x=30 ([0.88, 0.90, 0.94])
        rgb = torch.zeros((1, 3, h, w), dtype=torch.float32)
        rgb[:, :, :, :30] = 0.08
        rgb[:, 0, :, 30:] = 0.88
        rgb[:, 1, :, 30:] = 0.90
        rgb[:, 2, :, 30:] = 0.94

        # Imperfect SAM2 mask over-extends 2px into bright sky (x < 32)
        fg_mask = torch.zeros((1, 1, h, w), dtype=torch.bool)
        fg_mask[:, :, 12:52, 10:32] = True

        alpha = refine_foreground_alpha_guided(
            rgb, fg_mask, erode_px=3, dilate_px=3, guided_radius=4, guided_eps=1e-4
        )
        # Interior hair (x=20) locked to 1.0; far sky (x=42) locked to 0.0
        self.assertAlmostEqual(float(alpha[0, 0, 32, 20]), 1.0, places=5)
        self.assertAlmostEqual(float(alpha[0, 0, 32, 42]), 0.0, places=5)
        # Guided filter snaps sharply to the true RGB edge at x=30:
        # x=29 (true dark hair) stays high (>0.75) while x=31 (bright sky spill) drops low (<0.25)!
        self.assertGreater(float(alpha[0, 0, 32, 29]), 0.75)
        self.assertLess(float(alpha[0, 0, 32, 31]), 0.25)

        # Decontamination replaces bright sky color on semi-transparent boundary pixels with dark hair
        fg_clean = decontaminate_foreground_colors(rgb, alpha, fg_thresh=0.92, grow_iters=6)
        # Definite foreground interior bit-exact
        self.assertLess(float((fg_clean[:, :, 32, 20] - rgb[:, :, 32, 20]).abs().max()), 1e-6)
        # Boundary pixel at x=31 (was sky 0.90) is now decontaminated close to dark hair (0.08)
        self.assertLess(float(fg_clean[:, :, 32, 31].mean()), 0.20)

    # ------------------------------------------------------------------
    # 5. Exact 6DoF Planar Billboard Homography (rotation, lateral, Z, crop)
    # ------------------------------------------------------------------
    def test_planar_billboard_homography_exact_geometry(self) -> None:
        h, w = 96, 128
        fx, fy, cx, cy = 120.0, 120.0, 64.0, 48.0
        K = torch.tensor([[[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]], dtype=torch.float32)
        pose_s = torch.eye(4, dtype=torch.float32).unsqueeze(0)

        # (a) Pure lateral camera shake: t_rel = [dx=0.20, dy=-0.10, 0] at d_fg = 4.0m
        # Expected pixel shift: du = fx * 0.20 / 4.0 = +6.0 px, dv = fy * (-0.10) / 4.0 = -3.0 px
        pose_t = torch.eye(4, dtype=torch.float32).unsqueeze(0)
        pose_t[0, 0, 3] = 0.20
        pose_t[0, 1, 3] = -0.10
        H_t2s = compute_planar_billboard_homography(pose_s, pose_t, K, plane_depth=4.0)
        # Target pixel (u_t=70, v_t=45) must map back to source pixel (u_s=64, v_s=48)
        p_t = torch.tensor([70.0, 45.0, 1.0], dtype=torch.float64)
        p_s = H_t2s[0] @ p_t
        p_s = p_s / p_s[2]
        self.assertAlmostEqual(float(p_s[0]), 64.0, places=4)
        self.assertAlmostEqual(float(p_s[1]), 48.0, places=4)

        # (b) Pure Z bounce: t_rel = [0, 0, dz=1.0] at d_fg = 4.0m -> target scales by 4/5 = 0.8 around (cx, cy)
        pose_tz = torch.eye(4, dtype=torch.float32).unsqueeze(0)
        pose_tz[0, 2, 3] = 1.0
        H_z = compute_planar_billboard_homography(pose_s, pose_tz, K, plane_depth=4.0)
        # Source pixel (cx + 20, cy + 10) moves to (cx + 16, cy + 8) in target
        p_tz = torch.tensor([cx + 16.0, cy + 8.0, 1.0], dtype=torch.float64)
        p_sz = H_z[0] @ p_tz
        p_sz = p_sz / p_sz[2]
        self.assertAlmostEqual(float(p_sz[0]), cx + 20.0, places=4)
        self.assertAlmostEqual(float(p_sz[1]), cy + 10.0, places=4)

        # (c) Pure rotation matches warp_frame_homography_bicubic
        ang = math.radians(3.0)
        pose_rot = torch.eye(4, dtype=torch.float32).unsqueeze(0)
        pose_rot[0, 0, 0] = math.cos(ang)
        pose_rot[0, 0, 2] = math.sin(ang)
        pose_rot[0, 2, 0] = -math.sin(ang)
        pose_rot[0, 2, 2] = math.cos(ang)
        H_rot = compute_planar_billboard_homography(pose_s, pose_rot, K, plane_depth=None)
        T_t2s_R = (pose_s.double() @ torch.linalg.inv(pose_rot.double()))[0, :3, :3]
        H_expected = K[0].double() @ T_t2s_R @ torch.linalg.inv(K[0].double())
        diff = (H_rot[0] / H_rot[0, 2, 2] - H_expected / H_expected[2, 2]).abs().max().item()
        self.assertLess(diff, 1e-10)

        # (d) Exact crop_ratio registration: center_crop_and_resize_video vs folded crop_box_xyxy
        vid = torch.zeros((1, 3, h, w), dtype=torch.float32)
        yy = torch.linspace(0.1, 0.9, h).view(1, 1, h, 1).expand(1, 1, h, w)
        xx = torch.linspace(0.1, 0.9, w).view(1, 1, 1, w).expand(1, 1, h, w)
        vid[:, 0:1] = xx
        vid[:, 1:2] = yy
        vid[:, 2:3] = 0.5
        valid = torch.ones((1, 1, h, w), dtype=torch.float32)
        vid_crop, _, crop_stats = center_crop_and_resize_video(vid, valid, crop_ratio=0.12)
        crop_box = crop_stats["crop_box_xyxy"]

        H_crop = compute_planar_billboard_homography(
            pose_s, pose_s, K, plane_depth=None, crop_box_xyxy=crop_box, out_size_hw=(h, w)
        )
        # Check center & off-center pixels match cropped-resized image accurately
        from models.stabilize_utils import _sample_with_homography

        vid_h, _ = _sample_with_homography(vid, H_crop, mode="bicubic")
        interior_err = (vid_h[:, :, 8:-8, 8:-8] - vid_crop[:, :, 8:-8, 8:-8]).abs().max().item()
        self.assertLess(interior_err, 0.01)

    # ------------------------------------------------------------------
    # 6. End-to-end layered compositing (shadow + static occlusion + depth sort)
    # ------------------------------------------------------------------
    def test_layered_fg_composite_shadow_and_static_occlusion(self) -> None:
        n, h, w = 4, 96, 128
        fx, fy, cx, cy = 120.0, 120.0, 64.0, 48.0
        K = torch.tensor([[[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]], dtype=torch.float32).repeat(n, 1, 1)
        pose_s = torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(n, 1, 1)
        # Small lateral camera stabilization shift (+4px on person at z=4.0m -> dx = 4*4/120 = 0.1333)
        pose_t = pose_s.clone()
        pose_t[:, 0, 3] = 4.0 * 4.0 / 120.0

        # Source frames: bright ground [200, 200, 200], dark red person [180, 30, 30] in [y=20..65, x=48..76],
        # plus dark ground contact shadow [120, 120, 120] right beneath feet [y=65..74, x=48..76]
        src_u8 = torch.full((n, 3, h, w), 200, dtype=torch.uint8)
        src_u8[:, 0, 20:65, 48:76] = 180
        src_u8[:, 1, 20:65, 48:76] = 30
        src_u8[:, 2, 20:65, 48:76] = 30
        src_u8[:, :, 65:74, 48:76] = 120  # cast contact shadow under shoes

        fg_mask = torch.zeros((n, 1, h, w), dtype=torch.bool)
        fg_mask[:, :, 20:65, 48:76] = True

        # Check bg exclusion includes dilated person AND downward foot shadow (but NOT above head)
        bg_excl, sw = build_bg_exclusion_and_shadow_masks(fg_mask[:1], bg_dilate_px=4, shadow_extend_px=12)
        self.assertGreater(float(sw[0, 0, 68, 62]), 0.3)
        self.assertEqual(float(sw[0, 0, 15, 62]), 0.0)
        self.assertTrue(bool(bg_excl[0, 0, 68, 62]))

        # Aligned depths: person at 4.0m, background at 30.0m
        depths = torch.full((n, 1, h, w), 30.0, dtype=torch.float32)
        depths[:, :, 20:65, 48:76] = 4.0
        inst_depths, dep_stats = estimate_smoothed_foreground_depths(depths, fg_mask, smooth_window=3)
        self.assertEqual(dep_stats["num_instances"], 1)
        self.assertAlmostEqual(float(inst_depths[1][0]), 4.0, places=3)

        # Clean ProPainter static background: bright unshadowed plaza [200, 200, 200],
        # plus a close static lamppost [40, 180, 40] at x=58..64, z=1.5m (in front of person!)
        bg_clean = torch.full((3, n, h, w), 200, dtype=torch.uint8)
        bg_clean[0, :, 10:80, 58:64] = 40
        bg_clean[1, :, 10:80, 58:64] = 180
        bg_clean[2, :, 10:80, 58:64] = 40

        bg_valid_raw = torch.ones((n, 1, h, w), dtype=torch.float32)
        bg_wdepth = torch.full((n, 1, h, w), 30.0, dtype=torch.float32)
        bg_wdepth[:, :, 10:80, 58:64] = 1.5  # closer than 4.0m person!

        comp_u8, stats = warp_and_composite_foreground_layer(
            bg_clean_hi=bg_clean,
            src_frames_u8=src_u8,
            fg_mask_n1hw=fg_mask,
            pose_s_n44=pose_s,
            pose_t_n44=pose_t,
            K_n33=K,
            inst_depths=inst_depths,
            bg_valid_raw_n1hw=bg_valid_raw,
            bg_wdepth_n1hw=bg_wdepth,
            shadow_extend_px=12,
            matte_radius=3,
            occl_depth_margin=0.25,
            device="cpu",
        )
        self.assertEqual(comp_u8.dtype, torch.uint8)
        self.assertEqual(stats["frames_with_foreground"], n)
        self.assertEqual(stats["frames_with_contact_shadow"], n)
        self.assertGreater(stats["static_occluder_gated_pixels"], 0)

        # Person shifted +4px right: x=48..76 -> x=52..80
        # 1) Unoccluded person pixel at (y=40, x=72) MUST be sharp red person [180, 30, 30]
        person_px = comp_u8[:, 0, 40, 72].numpy().astype(float)
        np.testing.assert_allclose(person_px, [180, 30, 30], atol=5.0)
        # 2) Close static lamppost at (y=40, x=61) MUST remain green [40, 180, 40] in front of person!
        pole_px = comp_u8[:, 0, 40, 61].numpy().astype(float)
        np.testing.assert_allclose(pole_px, [40, 180, 40], atol=10.0)
        # 3) Contact shadow right under stabilized feet at (y=68, x=72) is subtly darkened (< 190, > 120)
        shadow_luma = float(comp_u8[:, 0, 68, 72].float().mean().item())
        self.assertLess(shadow_luma, 185.0)
        self.assertGreater(shadow_luma, 115.0)
        # 4) Far background at (y=10, x=10) stays exact [200, 200, 200]
        np.testing.assert_allclose(comp_u8[:, 0, 10, 10].numpy(), [200, 200, 200], atol=1.0)

    # ------------------------------------------------------------------
    # 7. Foreground subject filtering (keeps close woman, drops distant passersby & reflections)
    # ------------------------------------------------------------------
    def test_filter_foreground_instances_drops_passersby_and_reflections(self) -> None:
        n, h, w = 20, 100, 160
        inst = np.zeros((n, h, w), dtype=np.uint16)
        depths = torch.full((n, 1, h, w), 18.0, dtype=torch.float32)

        # ID 1: Main close foreground subject (all 20 frames, ~11% area, z=2.2m vs surrounding 18m)
        inst[:, 20:85, 60:88] = 1
        depths[:, :, 20:85, 60:88] = 2.2

        # ID 2: Tiny distant passerby (all 20 frames, ~0.2% area, z=35m) -> dropped by small_area
        inst[:, 30:38, 120:124] = 2
        depths[:, :, 30:38, 120:124] = 35.0

        # ID 3: Large glass-door reflection (all 20 frames, ~4% area, depth == wall 18m) -> dropped by background_depth
        inst[:, 25:65, 10:26] = 3
        depths[:, :, 25:65, 10:26] = 17.8

        # ID 4: Transient 2-frame glitch (large & close, only 2 frames) -> dropped by short_track
        inst[:2, 40:70, 130:150] = 4
        depths[:2, :, 40:70, 130:150] = 3.0

        fg_mask = torch.from_numpy(inst > 0).unsqueeze(1).to(torch.bool)
        filt_mask, filt_inst, stats = filter_foreground_instances(
            fg_mask,
            instance_ids_nhw=inst,
            depths_n1hw=depths,
            min_area_ratio=0.005,
            min_visible_frames=8,
            max_local_depth_ratio=0.80,
        )
        self.assertEqual(stats["kept_ids"], [1])
        self.assertEqual(stats["dropped"]["2"]["reason"], "small_area")
        self.assertEqual(stats["dropped"]["3"]["reason"], "background_depth")
        self.assertEqual(stats["dropped"]["4"]["reason"], "short_track")
        assert filt_inst is not None
        self.assertTrue(bool((filt_inst[:, 20:85, 60:88] == 1).all()))
        self.assertEqual(int((filt_inst == 2).sum()), 0)
        self.assertEqual(int((filt_inst == 3).sum()), 0)
        self.assertEqual(int((filt_inst == 4).sum()), 0)
        self.assertEqual(int(filt_mask.sum().item()), int((filt_inst > 0).sum()))

        # With Option B defaults (min_area_ratio=0.0, max_local_depth_ratio=0.0, min_visible_frames=1),
        # ALL SAM2 instances (including tiny distant passersby and short tracks) are preserved!
        all_mask, all_inst, all_stats = filter_foreground_instances(
            fg_mask,
            instance_ids_nhw=inst,
            depths_n1hw=depths,
            min_area_ratio=0.0,
            min_visible_frames=1,
            max_local_depth_ratio=0.0,
        )
        self.assertEqual(all_stats["kept_ids"], [1, 2, 3, 4])
        self.assertEqual(all_stats["dropped"], {})
        assert all_inst is not None
        self.assertEqual(int(all_mask.sum().item()), int(fg_mask.sum().item()))

    # ------------------------------------------------------------------
    # 8. MatAnyone isolated runner with mid-video entry & SAM2 spatial envelope clamping
    # ------------------------------------------------------------------
    def test_matanyone_runner_and_composite_integration(self) -> None:
        mock_ma_root = self.tmp_dir / "MatAnyone"
        mock_ma_root.mkdir(parents=True)
        mock_script = mock_ma_root / "inference_matanyone.py"
        mock_script.write_text(
            r'''#!/usr/bin/env python3
import argparse
from pathlib import Path
import numpy as np
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("-i", "--input_path", required=True)
p.add_argument("-m", "--mask_path", required=True)
p.add_argument("-o", "--output_path", required=True)
p.add_argument("--save_image", action="store_true")
p.add_argument("--max_size", type=int, default=-1)
p.add_argument("--r_erode", type=int, default=5)
p.add_argument("--r_dilate", type=int, default=5)
p.add_argument("--warmup", type=int, default=10)
args = p.parse_args()

frames = sorted(Path(args.input_path).glob("*.png"))
m0 = np.asarray(Image.open(args.mask_path).convert("L"))
h, w = m0.shape
# Mirror upstream MatAnyone/inference_matanyone.py bug: max_size > 0 when min(h, w) <= max_size fails!
if args.max_size > 0 and min(h, w) <= args.max_size:
    raise UnboundLocalError("local variable 'new_h' referenced before assignment")
pha_dir = Path(args.output_path) / "frames_pha"
pha_dir.mkdir(parents=True, exist_ok=True)
for idx, _ in enumerate(frames):
    # Soft alpha around m0 + an intentional distant false drift blob at (y=2..6, x=2..6)
    alpha = m0.copy()
    alpha[2:6, 2:6] = 255
    Image.fromarray(alpha, mode="L").save(pha_dir / f"{idx:05d}.png")
''',
            encoding="utf-8",
        )

        n, h, w = 5, 48, 64
        src_u8 = torch.full((n, 3, h, w), 140, dtype=torch.uint8)
        # Subject enters at frame 2 (mid-video!) at y=16..36, x=24..44
        inst = np.zeros((n, h, w), dtype=np.uint16)
        inst[2:, 16:36, 24:44] = 1
        fg_mask = torch.from_numpy(inst > 0).unsqueeze(1).to(torch.bool)

        cfg = MatAnyoneRunConfig(
            matanyone_root=mock_ma_root,
            max_size=1080,
            sam2_envelope_px=6,
            keep_tmp=False,
        )
        alphas, meta = run_matanyone_alpha_matting(
            src_u8, fg_mask, work_dir=self.tmp_dir / "_ma_tmp", cfg=cfg, instance_ids_nhw=inst
        )
        self.assertTrue(meta["enabled"])
        self.assertIn(1, alphas)
        a1 = alphas[1].float()
        self.assertEqual(tuple(a1.shape), (n, 1, h, w))
        # Frames 0..1 (before subject entry) MUST stay 0
        self.assertEqual(float(a1[:2].max().item()), 0.0)
        # Frames 2..4 inside subject MUST be 1.0
        self.assertGreater(float(a1[2:, 0, 26, 34].min().item()), 0.99)
        # Intentional drift blob at (2..6, 2..6) outside SAM2 6px envelope MUST be clamped to 0.0!
        self.assertEqual(float(a1[:, 0, 2:6, 2:6].max().item()), 0.0)

        # Verify compositing directly consumes MatAnyone alphas
        bg = torch.full((3, n, h, w), 50, dtype=torch.uint8)
        eye = torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(n, 1, 1)
        K = torch.tensor([[[60.0, 0.0, 32.0], [0.0, 60.0, 24.0], [0.0, 0.0, 1.0]]]).repeat(n, 1, 1)
        comp, cstats = warp_and_composite_foreground_layer(
            bg, src_u8, fg_mask, eye, eye, K, instance_ids_nhw=inst, inst_alphas=alphas, shadow_extend_px=0
        )
        self.assertEqual(cstats["matting_method"], "matanyone")
        self.assertGreater(int(comp[0, 3, 26, 34]), 130)
        self.assertLess(int(comp[0, 3, 4, 4]), 60)

        # Hybrid matting check: add a tiny distant passerby (ID 2, 3x4 px = 0.39% < 0.50% min_area)
        # -> MatAnyone runs ONLY on large ID 1 while tiny ID 2 routes cleanly to tight Guided Filter
        # and BOTH instances are composited onto bg & fg_only!
        inst_hybrid = inst.copy()
        inst_hybrid[:, 10:14, 6:9] = 2  # tiny 3x4px distant person
        src_hybrid = src_u8.clone()
        src_hybrid[:, 0, 10:14, 6:9] = 220
        src_hybrid[:, 1, 10:14, 6:9] = 40
        src_hybrid[:, 2, 10:14, 6:9] = 40
        fg_hybrid = torch.from_numpy(inst_hybrid > 0).unsqueeze(1).to(torch.bool)

        cfg_hyb = MatAnyoneRunConfig(
            matanyone_root=mock_ma_root,
            max_size=1080,
            sam2_envelope_px=6,
            min_area_ratio=0.005,
            keep_tmp=False,
        )
        hyb_alphas, hyb_meta = run_matanyone_alpha_matting(
            src_hybrid, fg_hybrid, work_dir=self.tmp_dir / "_ma_hyb", cfg=cfg_hyb, instance_ids_nhw=inst_hybrid
        )
        self.assertIn(1, hyb_alphas)
        self.assertNotIn(2, hyb_alphas)
        self.assertIn("2", hyb_meta["skipped_small_instances"])

        comp_hyb, hstats, fg_only_hyb = warp_and_composite_foreground_layer(
            bg, src_hybrid, fg_hybrid, eye, eye, K,
            instance_ids_nhw=inst_hybrid, inst_alphas=hyb_alphas, shadow_extend_px=0, return_fg_only=True
        )
        self.assertEqual(hstats["matting_method"], "matanyone+guided_filter_hybrid")
        # Both large ID 1 (140) and tiny ID 2 ([220, 40, 40]) appear sharply in comp and fg_only!
        self.assertGreater(int(comp_hyb[0, 3, 26, 34]), 130)
        self.assertGreater(int(comp_hyb[0, 3, 12, 7]), 180)
        self.assertGreater(int(fg_only_hyb[0, 3, 12, 7]), 180)

    # ------------------------------------------------------------------
    # 9. CLI defaults, py_compile & shell script checks
    # ------------------------------------------------------------------
    def test_defaults_cli_syntax_and_shell_lf(self) -> None:
        sh_path = REPO_ROOT / "traj_stabilizer" / "run_stabilize_server.sh"
        raw = sh_path.read_bytes()
        self.assertNotIn(b"\r", raw, "run_stabilize_server.sh must use pure Unix LF line endings!")
        sh_text = raw.decode("utf-8")
        self.assertIn('SFM_BACKEND="colmap-global"', sh_text)
        self.assertIn('FG_PROMPT="person"', sh_text)
        self.assertIn('FG_DECOUPLE="true"', sh_text)
        self.assertIn('FG_BG_DILATE="0"', sh_text)
        self.assertIn('GSAM2_MAX_SIDE="0"', sh_text)

        bash_exe = shutil.which("bash")
        if bash_exe:
            proc = subprocess.run(
                [bash_exe, "-n", str(sh_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, f"bash -n failed:\n{proc.stdout}")

        for rel in (
            "models/grounded_sam2_worker.py",
            "models/grounded_sam2_runner.py",
            "models/matanyone_runner.py",
            "models/stabilize_utils.py",
            "models/propainter_runner.py",
            "demo.py",
            "inference.py",
            "traj_stabilizer/stabilize_trajectory.py",
            "traj_stabilizer/core/colmap_runner.py",
            "traj_stabilizer/core/exporter.py",
        ):
            py_compile.compile(str(REPO_ROOT / rel), doraise=True)

        # Verify stabilize_trajectory.py CLI defaults
        ts_dir = str(REPO_ROOT / "traj_stabilizer")
        if ts_dir not in sys.path:
            sys.path.insert(0, ts_dir)
        import stabilize_trajectory as st

        st_args = st.build_parser().parse_args(["--out_dir", "tmp"])
        self.assertEqual(st_args.sfm_backend, "colmap-global")
        self.assertEqual(st_args.gsam2_prompt, "person")
        self.assertEqual(st_args.gsam2_max_side, 0)
        self.assertEqual(st_args.colmap_mask_dilate_px, 8)

        # Verify inference.py CLI defaults
        orig_demo = sys.modules.get("demo")
        orig_inf = sys.modules.get("inference")
        try:
            stub_demo = types.ModuleType("demo")
            stub_demo.TrajCrafter = object
            sys.modules["demo"] = stub_demo
            sys.modules.pop("inference", None)
            inf = importlib.import_module("inference")
            defaults = inf.get_parser().parse_args([])
            self.assertFalse(defaults.no_fg_decouple)
            self.assertEqual(defaults.fg_bg_dilate_px, 0)
            self.assertEqual(defaults.fg_shadow_px, 0)
            self.assertEqual(defaults.fg_matte_radius, 2)
            self.assertAlmostEqual(defaults.fg_min_area_ratio, 0.0)
            self.assertAlmostEqual(defaults.fg_max_local_depth_ratio, 0.0)
            self.assertAlmostEqual(defaults.matanyone_min_area_ratio, 0.005)
            self.assertAlmostEqual(defaults.fg_occl_depth_margin, 0.25)
            self.assertFalse(defaults.no_prewarp_fg_erase)
            self.assertEqual(defaults.border_inpaint_backend, "same")
            self.assertEqual(defaults.diffueraser_border_mask_dilation, 4)
            self.assertEqual(defaults.matanyone_max_size, 1080)
            self.assertFalse(defaults.no_matanyone)
        finally:
            if orig_demo is None:
                sys.modules.pop("demo", None)
            else:
                sys.modules["demo"] = orig_demo
            if orig_inf is None:
                sys.modules.pop("inference", None)
            else:
                sys.modules["inference"] = orig_inf


if __name__ == "__main__":
    unittest.main()
