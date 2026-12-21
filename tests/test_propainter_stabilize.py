"""Offline CPU-only unit tests for the ProPainter stabilization backend.

Covers:
1. Mask polarity inversion (TrajectoryCrafter 1=valid/0=hole -> ProPainter 255=hole/0=known)
   and dilation correctness (+ passing --mask_dilation 0 to prevent double dilation).
2. Long-video context-window chunking, exact frame stitching order/count, zero-hole chunk skip,
   and automatic temporary workspace cleanup.
3. Multi-tier OOM auto-fallback retry and resolution restoration.
4. Optional --crop_ratio center-crop/resize and high-res mask-feathered paste-back fidelity.
5. Pure-LF line endings + bash syntax check on run_stabilize_server.sh, py_compile on modified
   modules, and CLI argument parsing in inference.py.
"""

from __future__ import annotations

import importlib
import json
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

from models.propainter_runner import (
    ProPainterError,
    ProPainterRunConfig,
    build_retry_schedule,
    compute_propainter_chunks,
    round_multiple_of_8,
    run_propainter_inpainting,
    valid_mask_to_propainter_masks,
)
from models.stabilize_utils import (
    align_disparity_to_colmap,
    blend_warped_with_diffusion,
    blend_warped_with_inpaint,
    center_crop_and_resize_video,
    compute_flying_pixel_mask,
    compute_foreground_protection_mask,
    downsample_masked_video_and_mask,
    prefill_holes_for_inpaint_input,
    prefill_micro_pinholes,
    upsample_depth_edge_aware,
    warp_frame_homography_bicubic,
)


MOCK_PROPAINTER_SCRIPT = r'''#!/usr/bin/env python3
"""Mock inference_propainter.py for offline CPU unit testing."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description="Mock ProPainter")
    parser.add_argument("--video", type=str, required=True)
    parser.add_argument("--mask", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--width", type=int, default=-1)
    parser.add_argument("--height", type=int, default=-1)
    parser.add_argument("--subvideo_length", type=int, default=80)
    parser.add_argument("--neighbor_length", type=int, default=10)
    parser.add_argument("--ref_stride", type=int, default=10)
    parser.add_argument("--mask_dilation", type=int, default=4)
    parser.add_argument("--mode", type=str, default="video_inpainting")
    parser.add_argument("--save_fps", type=int, default=24)
    parser.add_argument("--save_frames", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    args = parser.parse_args()

    # Optional call recorder via env var
    rec_path = os.environ.get("MOCK_PP_RECORD_JSON")
    if rec_path:
        records = []
        p = Path(rec_path)
        if p.is_file():
            records = json.loads(p.read_text(encoding="utf-8"))
        records.append({
            "cwd": os.getcwd(),
            "width": args.width,
            "height": args.height,
            "subvideo_length": args.subvideo_length,
            "neighbor_length": args.neighbor_length,
            "ref_stride": args.ref_stride,
            "mask_dilation": args.mask_dilation,
            "mode": args.mode,
            "save_frames": args.save_frames,
            "fp16": args.fp16,
            "num_input_frames": len(sorted(Path(args.video).glob("*.png"))),
        })
        p.write_text(json.dumps(records, indent=2), encoding="utf-8")

    # Optional simulated CUDA OOM threshold
    max_w = int(os.environ.get("MOCK_PP_MAX_WIDTH", "99999"))
    max_sv = int(os.environ.get("MOCK_PP_MAX_SUBVIDEO", "99999"))
    if args.width > max_w or args.subvideo_length > max_sv:
        print(
            f"RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB "
            f"(width={args.width}, subvideo={args.subvideo_length})",
            flush=True,
        )
        sys.exit(1)

    vid_dir = Path(args.video)
    msk_dir = Path(args.mask)
    vid_files = sorted(vid_dir.glob("*.png"))
    msk_files = sorted(msk_dir.glob("*.png"))
    assert len(vid_files) == len(msk_files) and len(vid_files) > 0

    out_frames_dir = Path(args.output) / vid_dir.name / "frames"
    out_frames_dir.mkdir(parents=True, exist_ok=True)

    for i, (vf, mf) in enumerate(zip(vid_files, msk_files)):
        im = Image.open(vf).convert("RGB")
        mk = Image.open(mf).convert("L")
        if args.width > 0 and args.height > 0:
            im = im.resize((args.width, args.height), Image.Resampling.BILINEAR)
            mk = mk.resize((args.width, args.height), Image.Resampling.NEAREST)
        arr = np.asarray(im, dtype=np.uint8).copy()
        m_arr = np.asarray(mk, dtype=np.uint8)
        hole = m_arr > 127
        known = ~hole
        assert known.any(), "Test frame must have known pixels"
        # Fill hole pixels with deterministic transform of THAT frame's known-region color
        # (so any frame-index misalignment across chunk stitching is immediately caught).
        known_mean = arr[known].mean(axis=0)
        fill_rgb = np.array([
            int(round(known_mean[0])),
            255 - int(round(known_mean[1])),
            min(255, int(round(known_mean[2])) + 40),
        ], dtype=np.uint8)
        arr[hole] = fill_rgb
        Image.fromarray(arr, mode="RGB").save(out_frames_dir / f"{i:04d}.png")


if __name__ == "__main__":
    main()
'''


def _create_mock_propainter_root(base_dir: Path) -> Path:
    root = base_dir / "ProPainter"
    root.mkdir(parents=True, exist_ok=True)
    script = root / "inference_propainter.py"
    script.write_text(MOCK_PROPAINTER_SCRIPT, encoding="utf-8")
    return root


class TestProPainterStabilize(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.mock_root = _create_mock_propainter_root(self.tmp_dir)
        self._env_backup: dict[str, str | None] = {}

    def tearDown(self) -> None:
        import os

        for k, v in self._env_backup.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._tmp.cleanup()

    def _set_env(self, key: str, value: str | None) -> None:
        import os

        if key not in self._env_backup:
            self._env_backup[key] = os.environ.get(key)
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value

    # ------------------------------------------------------------------
    # 1. Mask polarity inversion & dilation
    # ------------------------------------------------------------------
    def test_mask_polarity_inversion_and_dilation(self) -> None:
        h, w = 32, 32
        valid = torch.ones((1, 2, h, w), dtype=torch.float32)
        # Single hole pixel at (16, 16) in frame 0; frame 1 has no holes.
        valid[0, 0, 16, 16] = 0.0

        m0 = valid_mask_to_propainter_masks(valid, dilate_px=0)
        self.assertEqual(m0.dtype, np.uint8)
        self.assertEqual(m0.shape, (2, h, w))
        # Polarity: hole (valid==0) -> 255; known (valid==1) -> 0
        self.assertEqual(int(m0[0, 16, 16]), 255)
        self.assertEqual(int(m0[0, 16, 17]), 0)
        self.assertEqual(int(m0[0].sum()), 255)
        self.assertEqual(int(m0[1].sum()), 0)

        m3 = valid_mask_to_propainter_masks(valid, dilate_px=3)
        # Center and pixels within radius 3 become 255; pixels at distance 4 stay 0
        self.assertEqual(int(m3[0, 16, 16]), 255)
        self.assertEqual(int(m3[0, 16, 19]), 255)  # dist = 3
        self.assertEqual(int(m3[0, 19, 16]), 255)  # dist = 3
        self.assertEqual(int(m3[0, 16, 20]), 0)    # dist = 4
        self.assertEqual(int(m3[0, 19, 19]), 0)    # dist = sqrt(18) > 3
        self.assertEqual(int(m3[1].sum()), 0)      # zero-hole frame stays all 0

    # ------------------------------------------------------------------
    # 2. Long-video context chunking, exact stitching & zero-hole skip
    # ------------------------------------------------------------------
    def test_chunk_splitting_and_context_stitching(self) -> None:
        specs = compute_propainter_chunks(total_frames=25, core_frames=10, context_frames=3)
        self.assertEqual(len(specs), 3)
        self.assertEqual(
            [(c.core_start, c.core_end, c.work_start, c.work_end) for c in specs],
            [(0, 10, 0, 13), (10, 20, 7, 23), (20, 25, 17, 25)],
        )

        # Build 25-frame synthetic video where each frame t has unique RGB signature:
        # R = 10 + 9*t, G = 240 - 8*t, B = 20 + 5*t
        n_frames, h, w = 25, 32, 48
        warped = torch.zeros((3, n_frames, h, w), dtype=torch.float32)
        valid = torch.ones((1, n_frames, h, w), dtype=torch.float32)
        for t in range(n_frames):
            warped[0, t] = (10 + 9 * t) / 255.0
            warped[1, t] = (240 - 8 * t) / 255.0
            warped[2, t] = (20 + 5 * t) / 255.0
            # Put holes on chunk 1 (0..9) and chunk 3 (20..24), leave chunk 2 (10..19) hole-free!
            if t < 10 or t >= 20:
                valid[0, t, :, :8] = 0.0
                warped[:, t, :, :8] = 0.0

        rec_file = self.tmp_dir / "calls_chunk.json"
        self._set_env("MOCK_PP_RECORD_JSON", str(rec_file))
        self._set_env("MOCK_PP_MAX_WIDTH", "99999")
        self._set_env("MOCK_PP_MAX_SUBVIDEO", "99999")

        work_dir = self.tmp_dir / "_pp_work_chunk"
        cfg = ProPainterRunConfig(
            propainter_root=self.mock_root,
            scale=1.0,
            mask_dilate=0,
            subvideo_length=16,
            neighbor_length=6,
            ref_stride=6,
            chunk_core_frames=10,
            chunk_context_frames=3,
            fp16=True,
            keep_attempts=False,
        )
        out, meta = run_propainter_inpainting(warped, valid, work_dir=work_dir, cfg=cfg)

        self.assertEqual(tuple(out.shape), (3, n_frames, h, w))
        self.assertEqual(meta["num_chunks"], 3)
        self.assertEqual(meta["skipped_zero_hole_chunks"], 1)
        self.assertEqual(meta["attempt_used"], 1)
        self.assertEqual(meta["failures_before_success"], [])

        # Confirm mock script was invoked exactly 2 times (chunk 1 & chunk 3),
        # with --mask_dilation 0, --mode video_inpainting, --fp16, and exact work_len frames.
        calls = json.loads(rec_file.read_text(encoding="utf-8"))
        self.assertEqual(len(calls), 2)
        self.assertEqual([c["num_input_frames"] for c in calls], [13, 8])
        for c in calls:
            self.assertEqual(c["mask_dilation"], 0)
            self.assertEqual(c["mode"], "video_inpainting")
            self.assertTrue(c["fp16"])
            self.assertTrue(c["save_frames"])
            self.assertEqual(Path(c["cwd"]).resolve(), self.mock_root.resolve())

        # Confirm attempts directory was auto-cleaned when keep_attempts=False
        self.assertFalse((work_dir / "attempts").exists())

        # Verify exact frame-by-frame stitching across all 25 frames (zero off-by-one shifts)
        for t in range(n_frames):
            r_exp = 10 + 9 * t
            g_exp = 240 - 8 * t
            b_exp = 20 + 5 * t
            # Known pixel at (16, 30)
            known_px = (out[:, t, 16, 30].numpy() * 255.0).round()
            np.testing.assert_allclose(known_px, [r_exp, g_exp, b_exp], atol=1.0)
            # Hole region at (16, 2)
            hole_px = (out[:, t, 16, 2].numpy() * 255.0).round()
            if t < 10 or t >= 20:
                np.testing.assert_allclose(
                    hole_px, [r_exp, 255 - g_exp, min(255, b_exp + 40)], atol=1.0
                )
            else:
                # Skipped zero-hole chunk preserves warped pixel directly
                np.testing.assert_allclose(hole_px, [r_exp, g_exp, b_exp], atol=1.0)

    # ------------------------------------------------------------------
    # 3. OOM auto-fallback retry & resolution restoration
    # ------------------------------------------------------------------
    def test_oom_retry_fallback_and_failure(self) -> None:
        self.assertEqual(round_multiple_of_8(1024 * 0.75), 768)
        self.assertEqual(round_multiple_of_8(576 * 0.75), 432)
        self.assertEqual(round_multiple_of_8(1024 * 0.5), 512)

        n_frames, h, w = 6, 64, 128
        warped = torch.full((3, n_frames, h, w), 0.35, dtype=torch.float32)
        valid = torch.ones((1, n_frames, h, w), dtype=torch.float32)
        valid[:, :, :, :16] = 0.0
        warped[:, :, :, :16] = 0.0

        rec_file = self.tmp_dir / "calls_oom.json"
        self._set_env("MOCK_PP_RECORD_JSON", str(rec_file))
        # Force attempts 1 (128x64, sv=40), 2 (128x64, sv=24), 3 (96x48, sv=24) to OOM;
        # Attempt 4 (64x32, sv=16) succeeds.
        self._set_env("MOCK_PP_MAX_WIDTH", "80")
        self._set_env("MOCK_PP_MAX_SUBVIDEO", "24")

        cfg = ProPainterRunConfig(
            propainter_root=self.mock_root,
            scale=1.0,
            mask_dilate=2,
            subvideo_length=40,
            neighbor_length=10,
            ref_stride=10,
            chunk_core_frames=100,
            chunk_context_frames=12,
        )
        schedule = build_retry_schedule(cfg)
        self.assertEqual(len(schedule), 4)

        out, meta = run_propainter_inpainting(
            warped, valid, work_dir=self.tmp_dir / "_pp_oom", cfg=cfg
        )
        self.assertEqual(tuple(out.shape), (3, n_frames, h, w))
        self.assertEqual(meta["attempt_used"], 4)
        self.assertEqual(meta["resolution"], [64, 32])
        self.assertEqual(meta["target_resolution"], [128, 64])
        self.assertEqual(len(meta["failures_before_success"]), 3)
        self.assertTrue(all(f["is_oom"] for f in meta["failures_before_success"]))

        # Verify restored hole pixel is no longer black (0.0)
        self.assertGreater(float(out[:, 0, 32, 4].mean()), 0.3)

        # If ALL attempts fail, ProPainterError must be raised cleanly
        self._set_env("MOCK_PP_MAX_WIDTH", "8")
        with self.assertRaises(ProPainterError):
            run_propainter_inpainting(
                warped, valid, work_dir=self.tmp_dir / "_pp_oom_fail", cfg=cfg
            )

    # ------------------------------------------------------------------
    # 4. --crop_ratio & high-res mask-feathered blending fidelity
    # ------------------------------------------------------------------
    def test_crop_ratio_and_highres_blending_fidelity(self) -> None:
        n_frames, h, w = 4, 64, 128
        # Build warped video with a rich gradient pattern and 6px black border holes
        yy = torch.linspace(0.2, 0.8, h).view(1, 1, h, 1).expand(n_frames, 1, h, w)
        xx = torch.linspace(0.1, 0.9, w).view(1, 1, 1, w).expand(n_frames, 1, h, w)
        zz = torch.full((n_frames, 1, h, w), 0.5)
        warped_nchw = torch.cat([yy, xx, zz], dim=1)
        valid_nchw = torch.ones((n_frames, 1, h, w), dtype=torch.float32)
        valid_nchw[:, :, :6, :] = 0.0
        valid_nchw[:, :, -6:, :] = 0.0
        valid_nchw[:, :, :, :6] = 0.0
        valid_nchw[:, :, :, -6:] = 0.0
        warped_nchw = warped_nchw * valid_nchw

        # crop_ratio=0.0 is an exact no-op
        v0, m0, st0 = center_crop_and_resize_video(warped_nchw, valid_nchw, crop_ratio=0.0)
        self.assertTrue(torch.equal(v0, warped_nchw))
        self.assertTrue(torch.equal(m0, valid_nchw))
        self.assertEqual(st0["hole_ratio_before"], st0["hole_ratio_after"])

        # crop_ratio=0.12 crops ~4px top/bottom and ~8px left/right -> substantially shrinks holes
        vc, mc, stc = center_crop_and_resize_video(warped_nchw, valid_nchw, crop_ratio=0.12)
        self.assertEqual(tuple(vc.shape), (n_frames, 3, h, w))
        self.assertEqual(tuple(mc.shape), (n_frames, 1, h, w))
        self.assertLess(stc["hole_ratio_after"], stc["hole_ratio_before"] * 0.5)

        with self.assertRaises(ValueError):
            center_crop_and_resize_video(warped_nchw, valid_nchw, crop_ratio=0.5)
        with self.assertRaises(ValueError):
            center_crop_and_resize_video(warped_nchw, valid_nchw, crop_ratio=-0.05)

        # High-res feathered paste-back fidelity test
        warped_hi = warped_nchw.permute(1, 0, 2, 3).contiguous()  # [3, T, H, W]
        valid_hi = valid_nchw.permute(1, 0, 2, 3).contiguous()    # [1, T, H, W]
        # Distinct constant-color inpainted video (easy to distinguish from warped gradient)
        inpaint_hi = torch.full((3, n_frames, h, w), 0.77, dtype=torch.float32)

        blended = blend_warped_with_inpaint(
            warped_hi,
            valid_hi,
            inpaint_hi,
            dilate_px=3,
            feather_px=4,
            match_color=False,
        )
        self.assertEqual(tuple(blended.shape), (3, n_frames, h, w))
        self.assertIs(blend_warped_with_diffusion, blend_warped_with_inpaint)

        # Deep inside original valid interior (far from 6px border + 3px dilate + 4px feather = 13px):
        # pixels MUST match warped_hi identically (100% sharp original fidelity)
        interior_diff = (blended[:, :, 20:-20, 20:-20] - warped_hi[:, :, 20:-20, 20:-20]).abs().max()
        self.assertLess(float(interior_diff.item()), 1e-6)

        # Inside raw border hole (0..6px) + dilate core:
        # pixels MUST equal 0.77 (100% inpainted, zero black-hole bleed)
        hole_diff = (blended[:, :, :6, :] - 0.77).abs().max()
        self.assertLess(float(hole_diff.item()), 1e-6)

        # Also verify lower-res inpainted tensor upscales cleanly
        inpaint_lo = torch.full((3, n_frames, h // 2, w // 2), 0.65, dtype=torch.float32)
        blended_lo = blend_warped_with_inpaint(
            warped_hi,
            valid_hi,
            inpaint_lo,
            dilate_px=2,
            feather_px=4,
            match_color=False,
        )
        self.assertEqual(tuple(blended_lo.shape), (3, n_frames, h, w))
        self.assertLess(
            float((blended_lo[:, :, 20:-20, 20:-20] - warped_hi[:, :, 20:-20, 20:-20]).abs().max().item()),
            1e-6,
        )
        self.assertLess(float((blended_lo[:, :, :5, :] - 0.65).abs().max().item()), 1e-5)

    # ------------------------------------------------------------------
    # 5. Shell script LF + bash syntax check, py_compile & CLI parser
    # ------------------------------------------------------------------
    def test_shell_script_lf_syntax_and_cli_parser(self) -> None:
        sh_path = REPO_ROOT / "traj_stabilizer" / "run_stabilize_server.sh"
        raw = sh_path.read_bytes()
        self.assertNotIn(b"\r", raw, "run_stabilize_server.sh must use pure Unix LF line endings!")

        bash_exe = shutil.which("bash")
        if bash_exe:
            # Skip WSL stub if it isn't functional; prefer Git Bash when present
            proc = subprocess.run(
                [bash_exe, "-n", str(sh_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"bash -n failed on {sh_path}:\n{proc.stdout}",
            )

        # Bytecode syntax compile check on all modified/created Python files
        for rel in (
            "models/propainter_runner.py",
            "models/stabilize_utils.py",
            "models/utils.py",
            "models/infer.py",
            "demo.py",
            "inference.py",
            "traj_stabilizer/core/colmap_runner.py",
            "traj_stabilizer/core/config.py",
            "traj_stabilizer/core/spline_trajectory.py",
        ):
            py_compile.compile(str(REPO_ROOT / rel), doraise=True)

        # Verify inference.py::get_parser() cleanly parses all new flags without requiring diffusers
        orig_demo = sys.modules.get("demo")
        orig_inf = sys.modules.get("inference")
        try:
            stub_demo = types.ModuleType("demo")
            stub_demo.TrajCrafter = object
            sys.modules["demo"] = stub_demo
            sys.modules.pop("inference", None)
            inf = importlib.import_module("inference")

            parser = inf.get_parser()
            defaults = parser.parse_args([])
            self.assertEqual(defaults.inpaint_backend, "diffueraser")
            self.assertAlmostEqual(defaults.crop_ratio, 0.0)
            self.assertEqual(defaults.out_max_res, 1280)
            self.assertAlmostEqual(defaults.fg_depth_gap, 0.18)
            self.assertFalse(defaults.no_fg_protect)
            self.assertFalse(defaults.no_prefill_pinholes)
            self.assertFalse(defaults.no_bicubic_refine)
            self.assertAlmostEqual(defaults.flying_pixel_thresh, 0.08)
            self.assertEqual(defaults.depth_vae_chunk_size, 0)
            self.assertEqual(defaults.blend_dilate_px, 1)
            self.assertEqual(defaults.blend_feather_px, 3)
            self.assertEqual(
                defaults.propainter_root,
                "/Data/yanjiahui/datasets/TrajectoryCrafter/ProPainter",
            )
            self.assertAlmostEqual(defaults.propainter_scale, 1.0)
            self.assertEqual(defaults.propainter_mask_dilate, 2)
            self.assertEqual(defaults.propainter_subvideo_length, 40)
            self.assertEqual(defaults.propainter_neighbor_length, 10)
            self.assertEqual(defaults.propainter_ref_stride, 10)
            self.assertEqual(defaults.propainter_chunk_core, 100)
            self.assertEqual(defaults.propainter_chunk_context, 12)
            self.assertFalse(defaults.propainter_fp32)
            self.assertFalse(defaults.keep_intermediate)

            custom = parser.parse_args([
                "--mode", "stabilize",
                "--inpaint_backend", "diffusion",
                "--crop_ratio", "0.06",
                "--out_max_res", "1920",
                "--fg_depth_gap", "0.22",
                "--no_fg_protect",
                "--no_prefill_pinholes",
                "--no_bicubic_refine",
                "--flying_pixel_thresh", "0.12",
                "--depth_vae_chunk_size", "2",
                "--propainter_scale", "0.75",
                "--propainter_mask_dilate", "6",
                "--propainter_subvideo_length", "32",
                "--propainter_neighbor_length", "8",
                "--propainter_ref_stride", "12",
                "--propainter_chunk_core", "80",
                "--propainter_chunk_context", "10",
                "--propainter_fp32",
                "--keep_intermediate",
            ])
            self.assertEqual(custom.mode, "stabilize")
            self.assertEqual(custom.inpaint_backend, "diffusion")
            self.assertAlmostEqual(custom.crop_ratio, 0.06)
            self.assertEqual(custom.out_max_res, 1920)
            self.assertAlmostEqual(custom.fg_depth_gap, 0.22)
            self.assertTrue(custom.no_fg_protect)
            self.assertTrue(custom.no_prefill_pinholes)
            self.assertTrue(custom.no_bicubic_refine)
            self.assertAlmostEqual(custom.flying_pixel_thresh, 0.12)
            self.assertEqual(custom.depth_vae_chunk_size, 2)
            self.assertAlmostEqual(custom.propainter_scale, 0.75)
            self.assertEqual(custom.propainter_mask_dilate, 6)
            self.assertEqual(custom.propainter_subvideo_length, 32)
            self.assertEqual(custom.propainter_neighbor_length, 8)
            self.assertEqual(custom.propainter_ref_stride, 12)
            self.assertEqual(custom.propainter_chunk_core, 80)
            self.assertEqual(custom.propainter_chunk_context, 10)
            self.assertTrue(custom.propainter_fp32)
            self.assertTrue(custom.keep_intermediate)
        finally:
            if orig_demo is None:
                sys.modules.pop("demo", None)
            else:
                sys.modules["demo"] = orig_demo
            if orig_inf is None:
                sys.modules.pop("inference", None)
            else:
                sys.modules["inference"] = orig_inf

    # ------------------------------------------------------------------
    # 6. Phase-1: Micro-pinhole prefill vs disocclusion slit & border preservation
    # ------------------------------------------------------------------
    def test_prefill_micro_pinholes_distinguishes_surface_from_occlusion(self) -> None:
        h, w = 48, 64
        vid = torch.zeros((1, 3, h, w), dtype=torch.float32)
        valid = torch.ones((1, 1, h, w), dtype=torch.float32)
        depth = torch.full((1, 1, h, w), 35.0, dtype=torch.float32)

        # Background region (x >= 20): green [0.2, 0.6, 0.3], depth=35m
        vid[0, 0, :, 20:] = 0.2
        vid[0, 1, :, 20:] = 0.6
        vid[0, 2, :, 20:] = 0.3
        # Closer foreground region (x < 18): warm skin [0.9, 0.7, 0.6], depth=3.5m
        vid[0, 0, :, :18] = 0.9
        vid[0, 1, :, :18] = 0.7
        vid[0, 2, :, :18] = 0.6
        depth[0, 0, :, :18] = 3.5

        # (a) True 2px disocclusion slit between foreground (x=17, z=3.5m) and background (x=20, z=35m)
        valid[0, 0, 10:38, 18:20] = 0.0
        vid[0, :, 10:38, 18:20] = 0.0
        depth[0, 0, 10:38, 18:20] = 0.0

        # (b) Isolated 2x2 splatting micro-pinhole inside continuous glass wall (z=35m)
        valid[0, 0, 22:24, 42:44] = 0.0
        vid[0, :, 22:24, 42:44] = 0.0
        depth[0, 0, 22:24, 42:44] = 0.0

        # (c) Outer border hole (left 3 columns)
        valid[0, 0, :, :3] = 0.0
        vid[0, :, :, :3] = 0.0
        depth[0, 0, :, :3] = 0.0

        out_v, out_m, out_d, stats = prefill_micro_pinholes(
            vid, valid, depth, max_radius=2, max_rel_depth_gap=0.12, border_margin=4, passes=2
        )
        # Micro-pinhole (b) MUST be filled cleanly with background color & depth
        self.assertGreaterEqual(stats["pinholes_filled_pixels"], 4)
        self.assertTrue(bool((out_m[0, 0, 22:24, 42:44] > 0.5).all()))
        np.testing.assert_allclose(
            out_v[0, :, 22, 42].numpy(), [0.2, 0.6, 0.3], atol=1e-4
        )
        self.assertAlmostEqual(float(out_d[0, 0, 22, 42]), 35.0, places=3)

        # True foreground-background disocclusion slit (a) MUST stay hole (valid == 0)
        self.assertTrue(bool((out_m[0, 0, 14:34, 18:20] < 0.5).all()))

        # Outer border hole (c) MUST stay hole (valid == 0)
        self.assertTrue(bool((out_m[0, 0, :, :3] < 0.5).all()))

    # ------------------------------------------------------------------
    # 7. Phase-1: Depth-gated foreground protection blocks dilation & feather bleed
    # ------------------------------------------------------------------
    def test_depth_gated_foreground_protection(self) -> None:
        h, w = 48, 64
        warped = torch.zeros((3, 2, h, w), dtype=torch.float32)
        valid = torch.ones((1, 2, h, w), dtype=torch.float32)
        depth = torch.full((1, 2, h, w), 35.0, dtype=torch.float32)

        # Left half x < 24: close foreground face at z=3.5m, color [0.9, 0.7, 0.6]
        warped[0, :, :, :24] = 0.9
        warped[1, :, :, :24] = 0.7
        warped[2, :, :, :24] = 0.6
        depth[0, :, :, :24] = 3.5

        # Right half x >= 27: far background wall at z=35m, color [0.2, 0.3, 0.4]
        warped[0, :, :, 27:] = 0.2
        warped[1, :, :, 27:] = 0.3
        warped[2, :, :, 27:] = 0.4

        # 3px disocclusion hole between foreground and background at x = 24..26
        valid[0, :, :, 24:27] = 0.0
        depth[0, :, :, 24:27] = 0.0

        # 1) Depth-safe ProPainter mask dilation must NOT eat into foreground x <= 23
        pp_mask = valid_mask_to_propainter_masks(
            valid, dilate_px=3, warped_depth_highres=depth, fg_depth_gap=0.18
        )
        # Hole itself is 255
        self.assertTrue(bool((pp_mask[:, :, 24:27] == 255).all()))
        # Background side (x=27..29) IS dilated into 255
        self.assertTrue(bool((pp_mask[:, 24, 27:30] == 255).all()))
        # Foreground side (x=0..23, including immediate boundary x=23!) MUST stay 0!
        self.assertTrue(bool((pp_mask[:, :, :24] == 0).all()))

        # 2) Depth-safe feathered blending must produce ZERO bleed onto foreground x <= 23
        inpaint = torch.zeros((3, 2, h, w), dtype=torch.float32)
        inpaint[1] = 1.0  # bright cyan [0, 1, 1] to detect any tiny bleed
        inpaint[2] = 1.0

        blended = blend_warped_with_inpaint(
            warped,
            valid,
            inpaint,
            warped_depth_highres=depth,
            dilate_px=2,
            feather_px=4,
            fg_depth_gap=0.18,
            match_color=False,
        )
        # Every foreground pixel up to exact edge x=23 MUST match warped identically
        fg_diff = (blended[:, :, :, :24] - warped[:, :, :, :24]).abs().max()
        self.assertLess(float(fg_diff.item()), 1e-6)
        # Raw hole x=24..26 MUST be 100% inpainted cyan
        hole_diff = (blended[:, :, :, 24:27] - inpaint[:, :, :, 24:27]).abs().max()
        self.assertLess(float(hole_diff.item()), 1e-6)
        # Background side x=27..28 is dilated into inpaint, while far background x >= 40 stays pure warped
        bg_far_diff = (blended[:, :, :, 40:] - warped[:, :, :, 40:]).abs().max()
        self.assertLess(float(bg_far_diff.item()), 1e-6)

    # ------------------------------------------------------------------
    # 8. Phase-1: Per-frame temporally-smoothed IRLS depth alignment & HD cap uint8
    # ------------------------------------------------------------------
    def test_per_frame_depth_alignment_and_hd_uint8_pipeline(self) -> None:
        rng = np.random.default_rng(7)
        n, h, w = 36, 32, 48
        # True inverse depth has gradual scale drift across frames; raw disparity does not
        raw_disp = torch.zeros((n, 1, h, w), dtype=torch.float32)
        sparse_obs = []
        yy, xx = np.meshgrid(np.linspace(0.1, 0.9, h), np.linspace(0.1, 0.9, w), indexing="ij")
        for i in range(n):
            base_d = 0.2 + 0.6 * yy
            raw_disp[i, 0] = torch.from_numpy(base_d.astype(np.float32))
            true_a = 0.25 + 0.25 * (i / float(n - 1))  # 2x scale drift over clip
            true_b = 0.02
            us = rng.integers(2, w - 2, size=80)
            vs = rng.integers(2, h - 2, size=80)
            zs = 1.0 / (true_a * base_d[vs, us] + true_b)
            sparse_obs.append(np.stack([us, vs, zs], axis=1).astype(np.float32))

        aligned, stats = align_disparity_to_colmap(
            raw_disp, sparse_obs, orig_w=w, orig_h=h, temporal_window=11, smooth_window=7
        )
        self.assertEqual(tuple(aligned.shape), (n, 1, h, w))
        self.assertTrue(stats["aligned"])
        self.assertTrue(stats["per_frame_aligned"])
        self.assertLess(stats["median_rel_depth_error"], stats["global_median_rel_depth_error"] * 0.5)

        # Verify uint8 HD tensor with ProPainter max_inpaint_res cap + uint8 HD composite
        warped_u8 = torch.full((3, 4, 64, 128), 110, dtype=torch.uint8)
        valid = torch.ones((1, 4, 64, 128), dtype=torch.float16)
        valid[:, :, :, :10] = 0.0
        warped_u8[:, :, :, :10] = 0
        self._set_env("MOCK_PP_MAX_WIDTH", "99999")
        self._set_env("MOCK_PP_MAX_SUBVIDEO", "99999")
        self._set_env("MOCK_PP_RECORD_JSON", None)
        cfg = ProPainterRunConfig(
            propainter_root=self.mock_root,
            scale=1.0,
            max_inpaint_res=64,
            mask_dilate=1,
            subvideo_length=16,
            neighbor_length=6,
            ref_stride=6,
            chunk_core_frames=10,
            chunk_context_frames=2,
        )
        inpainted, meta = run_propainter_inpainting(
            warped_u8, valid, work_dir=self.tmp_dir / "_pp_hd_u8", cfg=cfg
        )
        self.assertEqual(meta["target_resolution"], [64, 32])
        self.assertEqual(meta["warp_resolution"], [128, 64])
        self.assertEqual(tuple(inpainted.shape), (3, 4, 32, 64))

        blended_u8 = blend_warped_with_inpaint(
            warped_u8, valid, inpainted, dilate_px=1, feather_px=2, match_color=False, out_dtype=torch.uint8
        )
        self.assertEqual(blended_u8.dtype, torch.uint8)
        self.assertEqual(tuple(blended_u8.shape), (3, 4, 64, 128))
        # Valid interior stays exact uint8=110
        self.assertTrue(bool((blended_u8[:, :, :, 20:] == 110).all()))
        # Border hole is filled (no longer 0)
        self.assertGreater(int(blended_u8[:, 0, 32, 2].float().mean().item()), 60)

    # ------------------------------------------------------------------
    # 9. Phase-1: Adaptive FoV-aware spline trajectory optimization
    # ------------------------------------------------------------------
    def test_adaptive_fov_aware_spline_trajectory(self) -> None:
        ts_dir = str(REPO_ROOT / "traj_stabilizer")
        if ts_dir not in sys.path:
            sys.path.insert(0, ts_dir)
        from core.config import load_config
        from core.spline_trajectory import SplineTrajectoryFitter, trajectory_diagnostics

        n = 360
        t_axis = np.linspace(0.0, 12.0, n)
        c2w = np.repeat(np.eye(4, dtype=np.float32)[None], n, axis=0)
        # Smooth walking path + slow 5-deg yaw curve + 1.5-deg high-freq walking shake
        c2w[:, 0, 3] = 0.5 * np.sin(0.5 * t_axis) + 0.04 * np.sin(14.0 * t_axis)
        c2w[:, 1, 3] = 0.05 * np.sin(16.0 * t_axis)
        c2w[:, 2, 3] = np.linspace(0.0, 12.0, n)
        yaw = np.deg2rad(5.0 * np.sin(0.6 * t_axis) + 1.5 * np.sin(15.0 * t_axis))
        for i, a in enumerate(yaw):
            ca, sa = np.cos(a), np.sin(a)
            c2w[i, :3, :3] = [[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]]

        cfg = load_config(REPO_ROOT / "traj_stabilizer" / "configs" / "pspline_global.yaml")
        cfg.spline.iterations = 400
        opt = SplineTrajectoryFitter(cfg.spline, device="cpu")
        res = opt.fit(c2w)

        self.assertEqual(res.c2w.shape, (n, 4, 4))
        self.assertGreater(res.metadata["resolved_rotation_control_points"], 15)
        diag = trajectory_diagnostics(torch.from_numpy(c2w), torch.from_numpy(res.c2w))
        # High-frequency jitter heavily suppressed AND max rotation deviation stays compact
        self.assertLess(diag.output_angular_acceleration, diag.input_angular_acceleration * 0.05)
        self.assertLess(diag.rotation_max_deg, 3.0)

    # ------------------------------------------------------------------
    # 10. Phase-2: Conservative mask downsampling & zero black-bleed ProPainter input
    # ------------------------------------------------------------------
    def test_conservative_mask_downsampling_and_zero_black_bleed(self) -> None:
        # 5:4 downsampling ratio (160x200 -> 128x160), identical to 1280x720 -> 1024x576
        h_hi, w_hi = 160, 200
        h_lo, w_lo = 128, 160
        rgb_hi = torch.zeros((1, 3, h_hi, w_hi), dtype=torch.float32)
        val_hi = torch.ones((1, 1, h_hi, w_hi), dtype=torch.float32)
        dep_hi = torch.full((1, 1, h_hi, w_hi), 35.0, dtype=torch.float32)

        # Bright sky (y < 79, z=35m) above dark hair (y >= 80, z=3.5m), separated by a 1px black slit at y=79
        rgb_hi[:, 0, :79, :] = 0.50
        rgb_hi[:, 1, :79, :] = 0.52
        rgb_hi[:, 2, :79, :] = 0.55
        rgb_hi[:, :, 80:, :] = 0.08
        dep_hi[:, :, 80:, :] = 3.5

        # 1px thin hair-crown disocclusion hole at y = 79 (pure black RGB=0)
        val_hi[:, :, 79, :] = 0.0
        rgb_hi[:, :, 79, :] = 0.0
        dep_hi[:, :, 79, :] = 0.0

        rgb_lo, val_lo, dep_lo = downsample_masked_video_and_mask(
            rgb_hi, val_hi, (h_lo, w_lo), depth_b1hw=dep_hi
        )
        assert dep_lo is not None
        # Every column MUST preserve the 1px slit as a hole (never dropped!)
        hole_cols = (val_lo[0, 0] < 0.5).any(dim=0)
        self.assertTrue(bool(hole_cols.all()), "Conservative downsampling dropped a 1px slit!")
        # Valid sky pixels above the slit must have ZERO black bleed
        sky_valid = (val_lo[0, 0, :60, :] > 0.5)
        self.assertGreater(float(rgb_lo[0, 0, :60, :][sky_valid].min().item()), 0.495)

        # Background-biased Push-Pull prefill must fill the slit with bright sky (~0.52),
        # NOT pure black (0.0) and NOT dark hair (0.08), while leaving valid pixels bit-exact.
        fg_prot = compute_foreground_protection_mask(
            val_lo, dep_lo, protect_radius=6, fg_depth_gap=0.18
        )
        prefilled = prefill_holes_for_inpaint_input(
            rgb_lo, val_lo, fg_protect_b1hw=fg_prot, smooth_passes=2
        )
        is_hole_lo = val_lo[0, 0] < 0.5
        is_valid_lo = ~is_hole_lo
        # Valid pixels (sky + hair) must be bit-exact untouched
        valid_diff = (prefilled[0, :, is_valid_lo] - rgb_lo[0, :, is_valid_lo]).abs().max()
        self.assertLess(float(valid_diff.item()), 1e-6)
        # Hole slit must be bright sky (> 0.45), zero black bleed or dark hair bleed
        slit_vals = prefilled[0, :, is_hole_lo]
        self.assertGreater(float(slit_vals.min().item()), 0.45)

        # Verify end-to-end written PNGs inside run_propainter_inpainting have zero black in the slit
        warped_cthw = rgb_hi.permute(1, 0, 2, 3).contiguous()  # [3, 1, 160, 200]
        valid_cthw = val_hi.permute(1, 0, 2, 3).contiguous()
        depth_cthw = dep_hi.permute(1, 0, 2, 3).contiguous()
        self._set_env("MOCK_PP_MAX_WIDTH", "99999")
        self._set_env("MOCK_PP_MAX_SUBVIDEO", "99999")
        self._set_env("MOCK_PP_RECORD_JSON", None)
        work_dir = self.tmp_dir / "_pp_bleed_check"
        cfg = ProPainterRunConfig(
            propainter_root=self.mock_root,
            scale=1.0,
            max_inpaint_res=160,  # forces 200x160 -> 160x128 downsampling
            mask_dilate=1,
            subvideo_length=16,
            neighbor_length=6,
            ref_stride=6,
            chunk_core_frames=10,
            chunk_context_frames=2,
            keep_attempts=True,
        )
        out_pp, meta_pp = run_propainter_inpainting(
            warped_cthw, valid_cthw, work_dir=work_dir, cfg=cfg, warped_depth_highres=depth_cthw
        )
        self.assertTrue(meta_pp["conservative_mask_downsample"])
        self.assertTrue(meta_pp["prefill_inpaint_input"])
        self.assertEqual(tuple(out_pp.shape), (3, 1, h_lo, w_lo))

        # Inspect actual PNGs fed to ProPainter
        in_vid_png = sorted((work_dir / "attempts").rglob("video/00000.png"))[0]
        in_msk_png = sorted((work_dir / "attempts").rglob("mask/00000.png"))[0]
        arr_rgb = np.asarray(Image.open(in_vid_png).convert("RGB"))
        arr_msk = np.asarray(Image.open(in_msk_png).convert("L"))
        # Mask covers every column of the 1px slit and never eats into dark hair below
        self.assertTrue(bool((arr_msk > 127).any(axis=0).all()))
        # Inside the masked slit, written input RGB must be bright sky (>110), zero pure black!
        slit_rgb = arr_rgb[arr_msk > 127]
        self.assertGreater(int(slit_rgb.min()), 110)

    # ------------------------------------------------------------------
    # 11. Phase-2: Edge-aware depth upsampling, flying-pixel filter & speck-free fg_protect
    # ------------------------------------------------------------------
    def test_edge_aware_depth_flying_pixels_and_speck_free_fg_protect(self) -> None:
        # (a) Edge-aware depth upsampling across sharp 3.5m | 35.0m step (48x64 -> 60x80)
        d_lo = torch.full((1, 1, 48, 64), 35.0, dtype=torch.float32)
        d_lo[:, :, :, :32] = 3.5
        d_hi = upsample_depth_edge_aware(d_lo, (60, 80), edge_rel_thresh=0.08)
        self.assertEqual(tuple(d_hi.shape), (1, 1, 60, 80))
        # No hallucinated mid-depth pixels (between 4m and 30m) anywhere!
        mid_depth = (d_hi > 4.0) & (d_hi < 30.0)
        self.assertEqual(int(mid_depth.sum().item()), 0)

        # (b) Flying-pixel filter distinguishes sloped ramps from sharp steps, thin poles & oblique planes
        d_test = torch.full((1, 1, 32, 64), 35.0, dtype=torch.float32)
        # Sharp step on rows 0..7: [3.5 | 35.0] -> zero flying pixels
        d_test[0, 0, :8, :20] = 3.5
        # 3px sloped ramp on rows 10..17: 3.5 -> 6.2 -> 11.1 -> 19.7 -> 35.0
        d_test[0, 0, 10:18, :20] = 3.5
        d_test[0, 0, 10:18, 20] = 6.2
        d_test[0, 0, 10:18, 21] = 11.1
        d_test[0, 0, 10:18, 22] = 19.7
        # Thin 1px foreground pole at x=45 on rows 0..7 -> must NOT be flagged
        d_test[0, 0, :8, 45] = 3.5
        # Smooth oblique plane on rows 22..31 (~2% per pixel) -> must NOT be flagged
        oblique = 10.0 * (1.02 ** torch.arange(64, dtype=torch.float32))
        d_test[0, 0, 22:32, :] = oblique.view(1, -1)

        fly = compute_flying_pixel_mask(d_test, rel_grad_thresh=0.08)
        # Sharp step edge has zero flying pixels
        self.assertFalse(bool(fly[0, 0, 2:6, 18:23].any()))
        # All 3 ramp interior pixels are detected as flying pixels; endpoints 19 and 23 are kept
        self.assertTrue(bool(fly[0, 0, 12:16, 20:23].all()))
        self.assertFalse(bool(fly[0, 0, 12:16, 19].any()))
        self.assertFalse(bool(fly[0, 0, 12:16, 23].any()))
        # Thin 1px pole is preserved
        self.assertFalse(bool(fly[0, 0, 2:6, 45].any()))
        # Smooth oblique plane is preserved
        self.assertFalse(bool(fly[0, 0, 25:30, 5:58].any()))

        # (c) Speck-free foreground protection drops isolated 1x1 & 2x2 islands in holes
        h, w = 48, 64
        valid = torch.ones((1, 1, h, w), dtype=torch.float32)
        depth = torch.full((1, 1, h, w), 35.0, dtype=torch.float32)
        depth[:, :, :, :20] = 3.5       # solid foreground object
        valid[:, :, :, 20:32] = 0.0     # wide disocclusion gap
        depth[:, :, :, 20:32] = 0.0
        # Plant a 1x1 stray speck at (12, 25) and a 2x2 stray speck at (30:32, 25:27)
        valid[:, :, 12, 25] = 1.0
        depth[:, :, 12, 25] = 6.0
        valid[:, :, 30:32, 25:27] = 1.0
        depth[:, :, 30:32, 25:27] = 6.0

        fg = compute_foreground_protection_mask(
            valid, depth, protect_radius=8, fg_depth_gap=0.18, filter_specks=True
        )
        # Isolated stray specks MUST NOT be protected
        self.assertFalse(bool(fg[0, 0, 12, 25]))
        self.assertFalse(bool(fg[0, 0, 30:32, 25:27].any()))
        # Solid foreground edge x=19 MUST remain 100% protected across full height
        self.assertTrue(bool(fg[0, 0, :, 19].all()))

    # ------------------------------------------------------------------
    # 12. Phase-2: Backward bicubic refinement & depth-free Homography verification
    # ------------------------------------------------------------------
    def test_warper_bicubic_refine_and_homography_pure_rotation(self) -> None:
        # Import Warper with lightweight stubs if optional packages (cv2/scipy/skimage/decord) are absent
        stubs_added: list[str] = []
        for mod_name in (
            "cv2",
            "scipy",
            "scipy.interpolate",
            "skimage",
            "skimage.io",
            "decord",
            "torchvision",
            "tqdm",
        ):
            if mod_name not in sys.modules:
                try:
                    importlib.import_module(mod_name)
                except Exception:
                    stub = types.ModuleType(mod_name)
                    if mod_name == "scipy.interpolate":
                        stub.UnivariateSpline = object
                        stub.interp1d = object
                    elif mod_name == "decord":
                        stub.VideoReader = object
                        stub.cpu = lambda x=0: x
                    elif mod_name == "tqdm":
                        stub.tqdm = lambda it, **kw: it
                    sys.modules[mod_name] = stub
                    stubs_added.append(mod_name)

        try:
            sys.modules.pop("models.utils", None)
            utils_mod = importlib.import_module("models.utils")
            Warper = utils_mod.Warper

            h, w = 96, 128
            yi, xi = torch.meshgrid(
                torch.arange(h, dtype=torch.float32),
                torch.arange(w, dtype=torch.float32),
                indexing="ij",
            )
            # Crisp realistic 3-6px fine texture (similar to glasses rims, eyes, text & mullions)
            # plus smooth shading so both alignment and high-frequency sharpness are tested.
            fine_grid = ((xi.long() // 3 + yi.long() // 3) % 2).float()
            fine_stripes = 0.5 + 0.5 * torch.sin(xi * (2.0 * np.pi / 4.5)) * torch.cos(
                yi * (2.0 * np.pi / 4.5)
            )
            r = 0.20 + 0.55 * fine_grid + 0.15 * (xi / w)
            g = 0.15 + 0.60 * fine_stripes + 0.15 * (yi / h)
            b = 0.20 + 0.50 * (1.0 - fine_grid) + 0.15 * ((xi + yi) / (h + w))
            img_01 = torch.stack([r, g, b], dim=0).unsqueeze(0).clamp(0.0, 1.0)
            img_m11 = img_01 * 2.0 - 1.0

            K = torch.tensor(
                [[[110.0, 0.0, w / 2.0], [0.0, 110.0, h / 2.0], [0.0, 0.0, 1.0]]],
                dtype=torch.float32,
            )
            pose_s = torch.eye(4, dtype=torch.float32).unsqueeze(0)

            def _rot_mat(yaw_deg: float, pitch_deg: float, roll_deg: float) -> torch.Tensor:
                cy, sy = np.cos(np.deg2rad(yaw_deg)), np.sin(np.deg2rad(yaw_deg))
                cp, sp = np.cos(np.deg2rad(pitch_deg)), np.sin(np.deg2rad(pitch_deg))
                cr, sr = np.cos(np.deg2rad(roll_deg)), np.sin(np.deg2rad(roll_deg))
                Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
                Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
                Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
                return torch.from_numpy((Rz @ Rx @ Ry).astype(np.float32))

            def _grad_mag(x_bchw: torch.Tensor) -> float:
                gx = (x_bchw[:, :, :, 1:] - x_bchw[:, :, :, :-1]).abs().mean()
                gy = (x_bchw[:, :, 1:, :] - x_bchw[:, :, :-1, :]).abs().mean()
                return float((gx + gy).item() * 0.5)

            warper = Warper(device="cpu")

            # (1) Pure rotation: Homography Bicubic MUST match Warper + have 0% interior holes + high sharpness
            pose_rot = torch.eye(4, dtype=torch.float32).unsqueeze(0)
            pose_rot[0, :3, :3] = _rot_mat(2.5, -1.5, 1.2)
            depth_const = torch.full((1, 1, h, w), 10.0, dtype=torch.float32)

            h_warp, h_mask = warp_frame_homography_bicubic(
                img_01, pose_s, pose_rot, K, value_range=(0.0, 1.0)
            )
            w_splat, w_mask_s, _, _ = warper.forward_warp(
                img_m11, None, depth_const, pose_s, pose_rot, K, None, return_depth=True, bicubic_refine=False
            )
            w_bicub, w_mask_b, _, _ = warper.forward_warp(
                img_m11, None, depth_const, pose_s, pose_rot, K, None, return_depth=True, bicubic_refine=True
            )
            w_splat_01 = (w_splat + 1.0) * 0.5
            w_bicub_01 = (w_bicub + 1.0) * 0.5

            # Strictly 0.000% interior holes for Homography Bicubic (check central 70% box)
            self.assertTrue(bool((h_mask[:, :, 16:-16, 20:-20] > 0.5).all()))
            # Exact geometric match between Homography Bicubic and Warper bicubic refinement!
            common = (h_mask > 0.5) & (w_mask_b > 0.5)
            common[:, :, :16, :] = False
            common[:, :, -16:, :] = False
            common[:, :, :, :20] = False
            common[:, :, :, -20:] = False
            diff_hb = (h_warp - w_bicub_01).abs()[common.expand_as(h_warp)].mean()
            self.assertLess(float(diff_hb.item()), 0.003)

            # Sharpness check: both Homography Bicubic & Warper bicubic_refine MUST beat bilinear splatting
            in_grad = _grad_mag(img_01[:, :, 16:-16, 20:-20])
            splat_grad = _grad_mag(w_splat_01[:, :, 16:-16, 20:-20])
            bicub_grad = _grad_mag(w_bicub_01[:, :, 16:-16, 20:-20])
            homo_grad = _grad_mag(h_warp[:, :, 16:-16, 20:-20])
            self.assertGreater(homo_grad / in_grad, 0.92)
            self.assertGreater(bicub_grad / in_grad, 0.92)
            self.assertGreater(bicub_grad, splat_grad * 1.10)

            # (2) 6DoF translation + rotation: bicubic_refine beats bilinear splatting cleanly
            pose_6dof = pose_rot.clone()
            pose_6dof[0, :3, 3] = torch.tensor([0.12, -0.06, 0.04], dtype=torch.float32)
            w6_splat, _, _, _ = warper.forward_warp(
                img_m11, None, depth_const, pose_s, pose_6dof, K, None, return_depth=True, bicubic_refine=False
            )
            w6_bicub, _, _, _ = warper.forward_warp(
                img_m11, None, depth_const, pose_s, pose_6dof, K, None, return_depth=True, bicubic_refine=True
            )
            self.assertGreater(
                _grad_mag(((w6_bicub + 1.0) * 0.5)[:, :, 16:-16, 20:-20]),
                _grad_mag(((w6_splat + 1.0) * 0.5)[:, :, 16:-16, 20:-20]) * 1.10,
            )

            # (3) Identity pose recovers exact source pixels
            id_h, id_hm = warp_frame_homography_bicubic(img_01, pose_s, pose_s, K)
            self.assertTrue(bool((id_hm > 0.5).all()))
            self.assertLess(float((id_h - img_01).abs().max().item()), 1e-5)

            id_w, _, _, _ = warper.forward_warp(
                img_m11, None, depth_const, pose_s, pose_s, K, None, return_depth=True, bicubic_refine=True
            )
            self.assertLess(float((((id_w + 1.0) * 0.5) - img_01).abs().max().item()), 1e-5)
        finally:
            sys.modules.pop("models.utils", None)
            for mod_name in stubs_added:
                sys.modules.pop(mod_name, None)


if __name__ == "__main__":
    unittest.main(verbosity=2)
