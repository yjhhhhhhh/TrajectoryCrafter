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
    blend_warped_with_diffusion,
    blend_warped_with_inpaint,
    center_crop_and_resize_video,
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
            "demo.py",
            "inference.py",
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
            self.assertEqual(defaults.inpaint_backend, "propainter")
            self.assertAlmostEqual(defaults.crop_ratio, 0.0)
            self.assertEqual(
                defaults.propainter_root,
                "/Data/yanjiahui/datasets/TrajectoryCrafter/ProPainter",
            )
            self.assertAlmostEqual(defaults.propainter_scale, 1.0)
            self.assertEqual(defaults.propainter_mask_dilate, 4)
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
