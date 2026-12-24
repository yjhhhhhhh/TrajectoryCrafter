"""Offline CPU-only unit tests for the DiffuEraser inpainting backend & fg_only.mp4 export.

Covers:
1. Chunk splitting with >=24-frame tail safety extension (satisfies DiffuEraser >=22 frame rule).
2. Weight directory resolution (standard weights/, external weights dir, ProPainter fallback,
   skipping empty placeholder folders, and actionable error on missing weights).
3. End-to-end `run_diffueraser_inpainting` via real `models/diffueraser_worker.py` subprocess
   against a mock DiffuEraser package:
   - Staged GPU loading (ProPainter loaded once -> freed -> DiffuEraser loaded once)
   - External `PCM_Weights` relative `weights/PCM_Weights` working directory staging
   - Short-video (<24 frames) tail padding and exact frame-count recovery
   - Multi-tier OOM auto-fallback (960 -> 768) and non-OOM fast-fail
   - Zero-hole chunk skip fast-path
4. `diffusers>=0.30` runtime compatibility shim (`_patch_unet_motion_peft_mixin`).
5. `warp_and_composite_foreground_layer(..., return_fg_only=True)` clean premultiplied
   foreground-only output (pure black background, zero white rim, zero face holes even when
   foreground matches background brightness).
6. Pure LF line endings + bash syntax check on `traj_stabilizer/run_stabilize_server.sh`,
   `py_compile` on all modified/created files, and `inference.py` CLI parsing.
"""

from __future__ import annotations

import importlib
import json
import os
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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.diffueraser_runner import (
    MIN_DIFFUERASER_CHUNK_FRAMES,
    DiffuEraserError,
    DiffuEraserRunConfig,
    build_diffueraser_retry_schedule,
    compute_diffueraser_chunks,
    resolve_diffueraser_weights,
    run_diffueraser_inpainting,
)
from models.stabilize_utils import (
    aggregate_multiframe_static_background,
    blend_warped_with_inpaint,
    estimate_smoothed_foreground_depths,
    harmonic_poisson_blend_batch,
    inpaint_background_depth_under_masks,
    warp_and_composite_foreground_layer,
)


MOCK_PROPAINTER_INF_PY = r'''
import json
import os
from pathlib import Path
import numpy as np
import torch


def get_device():
    return torch.device("cpu")


def binary_mask(mask, th=0.1):
    mask[mask > th] = 1
    mask[mask <= th] = 0
    return mask


def read_mask(mpath, frames_len, size, flow_mask_dilates=8, mask_dilates=5):
    return [], []


class Propainter:
    def __init__(self, propainter_model_dir, device):
        self.model_dir = propainter_model_dir
        self.device = device
        rec = os.environ.get("MOCK_DE_RECORD_JSON")
        if rec:
            p = Path(rec)
            data = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else []
            data.append({"event": "init_propainter", "model_dir": str(propainter_model_dir)})
            p.write_text(json.dumps(data), encoding="utf-8")

    def forward(
        self,
        video,
        mask,
        output_path,
        resize_ratio=0.6,
        video_length=2,
        height=-1,
        width=-1,
        mask_dilation=4,
        ref_stride=10,
        neighbor_length=10,
        subvideo_length=80,
        raft_iter=20,
        save_fps=24,
        save_frames=False,
        fp16=True,
    ):
        # Copy video as priori output so frame count & fps match identically
        import shutil
        shutil.copy2(video, output_path)
        rec = os.environ.get("MOCK_DE_RECORD_JSON")
        if rec:
            p = Path(rec)
            data = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else []
            data.append({
                "event": "propainter_forward",
                "video_length": video_length,
                "mask_dilation": mask_dilation,
                "subvideo_length": subvideo_length,
                "ref_stride": ref_stride,
                "neighbor_length": neighbor_length,
            })
            p.write_text(json.dumps(data), encoding="utf-8")
        return output_path
'''

MOCK_DIFFUERASER_PY = r'''
import json
import os
import shutil
from pathlib import Path
import numpy as np
import torch


class UNetMotionModel:
    pass


checkpoints = {
    "2-Step": ["pcm_{}_smallcfg_2step_converted.safetensors", 2, 0.0],
    "4-Step": ["pcm_{}_smallcfg_4step_converted.safetensors", 4, 0.0],
    "Normal CFG 4-Step": ["pcm_{}_normalcfg_4step_converted.safetensors", 4, 7.5],
}


def read_mask(validation_mask, fps, n_total_frames, img_size, mask_dilation_iter, frames):
    return [], []


class DiffuEraser:
    def __init__(
        self,
        device,
        base_model_path,
        vae_path,
        diffueraser_path,
        revision=None,
        ckpt="Normal CFG 4-Step",
        mode="sd15",
        loaded=None,
    ):
        # Verify upstream's hardcoded relative weights/PCM_Weights resolves from cwd!
        pcm_rel = Path("weights/PCM_Weights")
        if not pcm_rel.is_dir():
            raise FileNotFoundError(f"Relative weights/PCM_Weights not found in cwd={os.getcwd()}")
        self.ckpt = ckpt
        rec = os.environ.get("MOCK_DE_RECORD_JSON")
        if rec:
            p = Path(rec)
            data = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else []
            data.append({
                "event": "init_diffueraser",
                "ckpt": ckpt,
                "pcm_exists": True,
                "cwd": os.getcwd(),
            })
            p.write_text(json.dumps(data), encoding="utf-8")

    def forward(
        self,
        validation_image,
        validation_mask,
        priori,
        output_path,
        max_img_size=1280,
        video_length=2,
        mask_dilation_iter=4,
        nframes=22,
        seed=None,
        revision=None,
        guidance_scale=None,
        blended=True,
    ):
        # Simulate non-OOM failure if requested
        if os.environ.get("MOCK_DE_NON_OOM_FAIL") == "1":
            raise RuntimeError("Simulated missing checkpoint config error")

        # Simulate OOM above configured max_img_size
        max_ok = int(os.environ.get("MOCK_DE_MAX_IMG_SIZE", "99999"))
        if max_img_size > max_ok:
            raise RuntimeError(
                f"CUDA out of memory. Tried to allocate 2.50 GiB (max_img_size={max_img_size})"
            )

        # Read input video and fill masked pixels with bright green (40, 210, 60)
        import subprocess
        def _probe_and_read(path):
            p_info = subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "v:0",
                 "-show_entries", "stream=width,height,r_frame_rate",
                 "-of", "json", str(path)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True,
            )
            st = json.loads(p_info.stdout)["streams"][0]
            w, h = int(st["width"]), int(st["height"])
            num, den = st["r_frame_rate"].split("/")
            fps_v = int(round(float(num) / float(den)))
            raw = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", str(path),
                 "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
            ).stdout
            fb = w * h * 3
            n = len(raw) // fb
            return np.frombuffer(raw[:n * fb], dtype=np.uint8).reshape(n, h, w, 3).copy(), fps_v

        v_np, fps = _probe_and_read(validation_image)
        m_rgb, _ = _probe_and_read(validation_mask)
        n_f, h, w, _ = v_np.shape
        if n_f < 22:
            raise ValueError("The effective video duration is too short (<22 frames).")
        if int(video_length * fps) < n_f:
            raise ValueError(f"video_length={video_length}s too short for {n_f} frames at {fps}fps")

        m_np = (m_rgb[..., 0] > 127)
        v_np[m_np] = np.array([40, 210, 60], dtype=np.uint8)

        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0",
             "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", str(output_path)],
            input=v_np.tobytes(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
        )
        # Mirror upstream deleting priori.mp4
        if os.path.isfile(priori):
            os.remove(priori)

        rec = os.environ.get("MOCK_DE_RECORD_JSON")
        if rec:
            p = Path(rec)
            data = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else []
            data.append({
                "event": "diffueraser_forward",
                "num_frames": n_f,
                "max_img_size": max_img_size,
                "mask_dilation_iter": mask_dilation_iter,
                "guidance_scale": guidance_scale,
                "blended": blended,
            })
            p.write_text(json.dumps(data), encoding="utf-8")
        return output_path
'''


def _create_mock_diffueraser_repo(base_dir: Path, external_weights: bool = False) -> tuple[Path, Path]:
    root = base_dir / "DiffuEraser"
    (root / "diffueraser").mkdir(parents=True, exist_ok=True)
    (root / "propainter").mkdir(parents=True, exist_ok=True)
    (root / "diffueraser" / "__init__.py").write_text("", encoding="utf-8")
    (root / "propainter" / "__init__.py").write_text("", encoding="utf-8")
    (root / "diffueraser" / "diffueraser.py").write_text(MOCK_DIFFUERASER_PY, encoding="utf-8")
    (root / "propainter" / "inference.py").write_text(MOCK_PROPAINTER_INF_PY, encoding="utf-8")

    w_root = (base_dir / "ext_weights") if external_weights else (root / "weights")
    for sub in ("diffuEraser", "stable-diffusion-v1-5", "sd-vae-ft-mse", "PCM_Weights", "propainter"):
        d = w_root / sub
        d.mkdir(parents=True, exist_ok=True)
        if sub == "PCM_Weights":
            sd15 = d / "sd15"
            sd15.mkdir(parents=True, exist_ok=True)
            (sd15 / "pcm_sd15_smallcfg_2step_converted.safetensors").write_text("ok", encoding="utf-8")
            (sd15 / "pcm_sd15_smallcfg_4step_converted.safetensors").write_text("ok", encoding="utf-8")
            (sd15 / "pcm_sd15_normalcfg_4step_converted.safetensors").write_text("ok", encoding="utf-8")
        else:
            fname = "ProPainter.pth" if sub == "propainter" else "dummy.txt"
            (d / fname).write_text("ok", encoding="utf-8")
    return root, w_root


class TestDiffuEraserStabilize(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self._env_backup: dict[str, str | None] = {}

    def tearDown(self) -> None:
        for k, v in self._env_backup.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._tmp.cleanup()

    def _set_env(self, key: str, value: str | None) -> None:
        if key not in self._env_backup:
            self._env_backup[key] = os.environ.get(key)
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value

    # ------------------------------------------------------------------
    # 1. Chunking & >=24 frame minimum tail guard
    # ------------------------------------------------------------------
    def test_chunk_splitting_and_tail_min_frames(self) -> None:
        # 155 frames with core=150, ctx=16 -> chunk 2 core=[150..155) (5f) must expand work_start
        # so work_len >= 24 (DiffuEraser requires >= 22 frames).
        chunks = compute_diffueraser_chunks(total_frames=155, core_frames=150, context_frames=16)
        self.assertEqual(len(chunks), 2)
        self.assertEqual((chunks[0].core_start, chunks[0].core_end), (0, 150))
        self.assertEqual((chunks[1].core_start, chunks[1].core_end), (150, 155))
        self.assertGreaterEqual(chunks[1].work_len, MIN_DIFFUERASER_CHUNK_FRAMES)
        self.assertEqual(chunks[1].work_end, 155)

        # Tiny 10-frame video stays single chunk with work_len=10 (padded to 24 in runner)
        tiny = compute_diffueraser_chunks(total_frames=10, core_frames=150, context_frames=16)
        self.assertEqual(len(tiny), 1)
        self.assertEqual(tiny[0].work_len, 10)

    # ------------------------------------------------------------------
    # 2. Weights discovery (external dir + ProPainter fallback + empty placeholder skip)
    # ------------------------------------------------------------------
    def test_weight_resolution_and_fallback(self) -> None:
        root, ext_w = _create_mock_diffueraser_repo(self.tmp_dir, external_weights=True)
        # Put an empty placeholder propainter folder inside ext_w and real weights in fallback dir
        shutil.rmtree(ext_w / "propainter")
        (ext_w / "propainter").mkdir(parents=True)
        pp_fb = self.tmp_dir / "ProPainter"
        (pp_fb / "weights").mkdir(parents=True)
        (pp_fb / "weights" / "ProPainter.pth").write_text("x", encoding="utf-8")

        resolved = resolve_diffueraser_weights(
            root, weights_dir=ext_w, propainter_weights_fallback=pp_fb
        )
        self.assertEqual(resolved["propainter_model_dir"], (pp_fb / "weights").resolve())
        self.assertEqual(resolved["pcm_weights_dir"], (ext_w / "PCM_Weights").resolve())

        # Missing required folder raises actionable DiffuEraserError
        shutil.rmtree(ext_w / "PCM_Weights")
        with self.assertRaises(DiffuEraserError) as ctx:
            resolve_diffueraser_weights(root, weights_dir=ext_w)
        self.assertIn("PCM_Weights", str(ctx.exception))

    # ------------------------------------------------------------------
    # 3. End-to-end runner + real worker subprocess (staged load, external PCM, short video, OOM fallback)
    # ------------------------------------------------------------------
    def test_runner_staged_loading_external_pcm_and_oom_fallback(self) -> None:
        try:
            import torchvision  # noqa: F401
        except Exception:
            self.skipTest("torchvision unavailable for MP4 I/O test")

        root, ext_w = _create_mock_diffueraser_repo(self.tmp_dir, external_weights=True)
        rec_path = self.tmp_dir / "records.json"
        self._set_env("MOCK_DE_RECORD_JSON", str(rec_path))
        self._set_env("MOCK_DE_MAX_IMG_SIZE", "768")

        # 30 frames split into 2 chunks (core=20, ctx=4) -> tests staged 1x load across multiple chunks
        # plus OOM retry from max_img_size=960 -> 768!
        n_frames, h, w = 30, 64, 96
        warped = torch.full((3, n_frames, h, w), 100, dtype=torch.uint8)
        valid = torch.ones((1, n_frames, h, w), dtype=torch.float32)
        valid[:, :, 20:44, 30:66] = 0.0  # central hole

        cfg = DiffuEraserRunConfig(
            diffueraser_root=root,
            weights_dir=ext_w,
            ckpt="2-Step",
            max_img_size=960,
            mask_dilate=0,
            diffueraser_mask_dilation=1,
            chunk_core_frames=20,
            chunk_context_frames=4,
            keep_attempts=False,
        )
        sched = build_diffueraser_retry_schedule(cfg)
        self.assertEqual([s[0] for s in sched], [960, 768, 640, 512])

        work_dir = self.tmp_dir / "_de_work"
        out, meta = run_diffueraser_inpainting(warped, valid, work_dir=work_dir, cfg=cfg)

        self.assertEqual(tuple(out.shape), (3, n_frames, h, w))
        self.assertEqual(meta["backend"], "diffueraser")
        self.assertEqual(meta["attempt_used"], 2)
        self.assertEqual(meta["max_img_size"], 768)
        self.assertEqual(len(meta["failures_before_success"]), 1)
        self.assertTrue(meta["failures_before_success"][0]["is_oom"])

        # Hole region should now be green (~[40, 210, 60] / 255)
        hole_rgb = out[:, :, 28:36, 40:56].mean(dim=(1, 2, 3)).numpy() * 255.0
        self.assertGreater(hole_rgb[1], 180.0)
        self.assertLess(hole_rgb[0], 80.0)

        # Verify staged loading: on successful attempt 2, ProPainter initialized once (2 forwards)
        # followed by DiffuEraser initialized once (2 forwards), NOT reloaded per chunk!
        records = json.loads(rec_path.read_text(encoding="utf-8"))
        init_de = [r for r in records if r["event"] == "init_diffueraser"]
        self.assertEqual(len(init_de), 2)  # 1 failed attempt + 1 succeeded attempt
        self.assertTrue(all(r["pcm_exists"] for r in init_de))

        # Non-OOM failure must fail fast on attempt 1 without retrying 4 times
        rec_path.unlink()
        self._set_env("MOCK_DE_NON_OOM_FAIL", "1")
        with self.assertRaises(DiffuEraserError):
            run_diffueraser_inpainting(warped, valid, work_dir=self.tmp_dir / "_de_fail", cfg=cfg)
        fail_records = json.loads(rec_path.read_text(encoding="utf-8"))
        self.assertEqual(sum(1 for r in fail_records if r["event"] == "init_diffueraser"), 1)

    # ------------------------------------------------------------------
    # 4. Short video (<24f) tail padding + zero-hole skip
    # ------------------------------------------------------------------
    def test_short_video_padding_and_zero_hole_skip(self) -> None:
        try:
            import torchvision  # noqa: F401
        except Exception:
            self.skipTest("torchvision unavailable for MP4 I/O test")

        root, w_root = _create_mock_diffueraser_repo(self.tmp_dir, external_weights=False)
        n_frames, h, w = 8, 64, 96
        warped = torch.full((3, n_frames, h, w), 120, dtype=torch.uint8)
        valid_hole = torch.ones((1, n_frames, h, w), dtype=torch.float32)
        valid_hole[:, :, 16:48, 24:72] = 0.0

        cfg = DiffuEraserRunConfig(
            diffueraser_root=root,
            weights_dir=w_root,
            max_img_size=960,
            mask_dilate=0,
            diffueraser_mask_dilation=0,
        )
        out, meta = run_diffueraser_inpainting(
            warped, valid_hole, work_dir=self.tmp_dir / "_de_short", cfg=cfg
        )
        self.assertEqual(tuple(out.shape), (3, n_frames, h, w))
        self.assertEqual(meta["attempt_used"], 1)

        # Zero-hole video skips subprocess completely
        valid_full = torch.ones((1, n_frames, h, w), dtype=torch.float32)
        out_skip, meta_skip = run_diffueraser_inpainting(
            warped, valid_full, work_dir=self.tmp_dir / "_de_zero", cfg=cfg
        )
        self.assertEqual(tuple(out_skip.shape), (3, n_frames, h, w))
        self.assertEqual(meta_skip["skipped_zero_hole_chunks"], 1)

    # ------------------------------------------------------------------
    # 5. Diffusers>=0.30 UNetMotionModel PeftAdapterMixin compatibility patch
    # ------------------------------------------------------------------
    def test_peft_mixin_runtime_patch(self) -> None:
        from models.diffueraser_worker import _patch_unet_motion_peft_mixin

        class DummyUNet:
            pass

        _patch_unet_motion_peft_mixin(DummyUNet)
        try:
            from diffusers.loaders import PeftAdapterMixin  # noqa: F401
            has_peft_mixin = True
        except Exception:
            has_peft_mixin = False
        if has_peft_mixin:
            self.assertTrue(hasattr(DummyUNet, "load_lora_adapter"))

    # ------------------------------------------------------------------
    # 6. Foreground-only (`fg_only.mp4`) clean premultiplied export
    # ------------------------------------------------------------------
    def test_fg_only_export_pure_black_bg_and_no_face_holes(self) -> None:
        n, h, w = 4, 96, 128
        fx, fy, cx, cy = 120.0, 120.0, 64.0, 48.0
        K = torch.tensor(
            [[[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]], dtype=torch.float32
        ).repeat(n, 1, 1)
        pose_s = torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(n, 1, 1)
        pose_t = pose_s.clone()
        pose_t[:, 0, 3] = 4.0 * 4.0 / 120.0  # +4px shift at z=4.0m

        # Make part of the person's shirt IDENTICAL RGB [200, 200, 200] to the bright bg
        # (which would have been punched out as black holes by ffmpeg diff!)
        src_u8 = torch.full((n, 3, h, w), 200, dtype=torch.uint8)
        src_u8[:, :, 20:42, 48:76] = 200  # matches bright bg exactly!
        src_u8[:, 0, 42:65, 48:76] = 40   # dark navy jacket
        src_u8[:, 1, 42:65, 48:76] = 50
        src_u8[:, 2, 42:65, 48:76] = 80

        fg_mask = torch.zeros((n, 1, h, w), dtype=torch.bool)
        fg_mask[:, :, 20:65, 48:76] = True

        depths = torch.full((n, 1, h, w), 30.0, dtype=torch.float32)
        depths[:, :, 20:65, 48:76] = 4.0
        inst_depths, _ = estimate_smoothed_foreground_depths(depths, fg_mask, smooth_window=3)

        # Bright milky bg_clean [200, 200, 200] + close static pole at x=58..64
        bg_clean = torch.full((3, n, h, w), 200, dtype=torch.uint8)
        bg_valid_raw = torch.ones((n, 1, h, w), dtype=torch.float32)
        bg_wdepth = torch.full((n, 1, h, w), 30.0, dtype=torch.float32)
        bg_wdepth[:, :, 10:80, 58:64] = 1.5

        comp_u8, stats, fg_only_u8 = warp_and_composite_foreground_layer(
            bg_clean_hi=bg_clean,
            src_frames_u8=src_u8,
            fg_mask_n1hw=fg_mask,
            pose_s_n44=pose_s,
            pose_t_n44=pose_t,
            K_n33=K,
            inst_depths=inst_depths,
            bg_valid_raw_n1hw=bg_valid_raw,
            bg_wdepth_n1hw=bg_wdepth,
            shadow_extend_px=8,
            matte_radius=2,
            occl_depth_margin=0.25,
            device="cpu",
            return_fg_only=True,
        )
        self.assertEqual(comp_u8.shape, (3, n, h, w))
        self.assertEqual(fg_only_u8.shape, (3, n, h, w))
        self.assertEqual(fg_only_u8.dtype, torch.uint8)
        self.assertEqual(stats["frames_with_foreground"], n)

        # 1) Outside foreground must be pure black [0, 0, 0] (zero bright bg spill)
        np.testing.assert_array_equal(fg_only_u8[:, 0, 5, 5].numpy(), [0, 0, 0])
        np.testing.assert_array_equal(fg_only_u8[:, 0, 80, 100].numpy(), [0, 0, 0])

        # 2) Bright shirt pixel (matches bg RGB=200!) shifted +4px to x=72 MUST stay [200, 200, 200] (no holes!)
        shirt_px = fg_only_u8[:, 0, 30, 72].numpy().astype(float)
        np.testing.assert_allclose(shirt_px, [200, 200, 200], atol=5.0)

        # 3) Dark navy jacket pixel at (y=54, x=72) MUST stay [40, 50, 80] with NO white fringe
        jacket_px = fg_only_u8[:, 0, 54, 72].numpy().astype(float)
        np.testing.assert_allclose(jacket_px, [40, 50, 80], atol=5.0)

        # 4) Static occluder pole at x=61 masks fg_only cleanly to black
        pole_fg_px = fg_only_u8[:, 0, 54, 61].numpy().astype(float)
        self.assertLess(float(pole_fg_px.max()), 5.0)

        # 5) Default return_fg_only=False keeps exact 2-tuple signature
        two_tuple = warp_and_composite_foreground_layer(
            bg_clean_hi=bg_clean,
            src_frames_u8=src_u8,
            fg_mask_n1hw=fg_mask,
            pose_s_n44=pose_s,
            pose_t_n44=pose_t,
            K_n33=K,
            device="cpu",
        )
        self.assertEqual(len(two_tuple), 2)

    # ------------------------------------------------------------------
    # 7. Syntax, pure LF shell endings, and inference.py CLI defaults
    # ------------------------------------------------------------------
    def test_compile_shell_and_cli_defaults(self) -> None:
        for rel in (
            "models/diffueraser_worker.py",
            "models/diffueraser_runner.py",
            "models/stabilize_utils.py",
            "demo.py",
            "inference.py",
        ):
            py_compile.compile(str(REPO_ROOT / rel), doraise=True)

        sh_path = REPO_ROOT / "traj_stabilizer" / "run_stabilize_server.sh"
        raw = sh_path.read_bytes()
        self.assertNotIn(b"\r\n", raw, "run_stabilize_server.sh must use pure LF endings")
        bash_bin = shutil.which("bash")
        if bash_bin:
            proc = subprocess.run(
                [bash_bin, "-n", str(sh_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, f"bash -n failed:\n{proc.stdout}")

        # Parse inference.py CLI defaults with lightweight stub for demo
        stub_demo = types.ModuleType("demo")
        stub_demo.TrajCrafter = object
        prev_demo = sys.modules.get("demo")
        sys.modules["demo"] = stub_demo
        sys.modules.pop("inference", None)
        try:
            inf = importlib.import_module("inference")
            parser = inf.get_parser()
            defaults = parser.parse_args([])
            self.assertEqual(defaults.inpaint_backend, "diffueraser")
            self.assertEqual(defaults.diffueraser_ckpt, "2-Step")
            self.assertEqual(defaults.diffueraser_max_img_size, 960)
            self.assertEqual(defaults.diffueraser_mask_dilation, 8)
            self.assertEqual(defaults.diffueraser_border_mask_dilation, 4)
            self.assertFalse(defaults.no_prewarp_fg_erase)
            self.assertEqual(defaults.border_inpaint_backend, "same")
            self.assertEqual(defaults.diffueraser_subvideo_length, 50)
            self.assertEqual(defaults.diffueraser_chunk_core, 150)
            self.assertEqual(defaults.diffueraser_chunk_context, 16)
            self.assertEqual(defaults.fg_bg_dilate_px, 0)
            self.assertEqual(defaults.fg_shadow_px, 0)
            self.assertAlmostEqual(defaults.fg_min_area_ratio, 0.0)
            self.assertAlmostEqual(defaults.fg_max_local_depth_ratio, 0.0)
            self.assertAlmostEqual(defaults.matanyone_min_area_ratio, 0.005)
            self.assertFalse(defaults.diffueraser_no_blend)
            self.assertFalse(defaults.onion_peel_prior)
            self.assertFalse(defaults.no_onion_peel_prior)
            self.assertFalse(defaults.flow_only_mask)
            self.assertFalse(defaults.no_flow_only_mask)
            self.assertFalse(defaults.auto_bg_prompt)
            self.assertFalse(defaults.no_auto_bg_prompt)
            self.assertIsNone(defaults.diffueraser_prompt)
            self.assertIsNone(defaults.diffueraser_guidance_scale)
            self.assertFalse(defaults.multiframe_bg_fill)
            self.assertFalse(defaults.no_multiframe_bg_fill)
            self.assertFalse(defaults.poisson_blend)
            self.assertFalse(defaults.no_poisson_blend)

            custom = parser.parse_args([
                "--mode", "stabilize",
                "--inpaint_backend", "diffueraser",
                "--diffueraser_root", "/tmp/DiffuEraser",
                "--diffueraser_python", "/tmp/py",
                "--diffueraser_weights_dir", "/tmp/weights",
                "--diffueraser_ckpt", "8-Step",
                "--diffueraser_max_img_size", "768",
                "--diffueraser_mask_dilation", "2",
                "--diffueraser_border_mask_dilation", "3",
                "--no_prewarp_fg_erase",
                "--border_inpaint_backend", "propainter",
                "--matanyone_min_area_ratio", "0.01",
                "--diffueraser_chunk_core", "120",
                "--diffueraser_chunk_context", "12",
                "--diffueraser_no_blend",
                "--onion_peel_prior",
                "--flow_only_mask",
                "--auto_bg_prompt",
                "--diffueraser_prompt", "empty stone pavement",
                "--diffueraser_guidance_scale", "3.5",
                "--multiframe_bg_fill",
                "--poisson_blend",
            ])
            self.assertEqual(custom.diffueraser_ckpt, "8-Step")
            self.assertEqual(custom.diffueraser_max_img_size, 768)
            self.assertEqual(custom.diffueraser_border_mask_dilation, 3)
            self.assertTrue(custom.no_prewarp_fg_erase)
            self.assertEqual(custom.border_inpaint_backend, "propainter")
            self.assertAlmostEqual(custom.matanyone_min_area_ratio, 0.01)
            self.assertTrue(custom.diffueraser_no_blend)
            self.assertTrue(custom.onion_peel_prior)
            self.assertTrue(custom.flow_only_mask)
            self.assertTrue(custom.auto_bg_prompt)
            self.assertEqual(custom.diffueraser_prompt, "empty stone pavement")
            self.assertAlmostEqual(custom.diffueraser_guidance_scale, 3.5)
            self.assertTrue(custom.multiframe_bg_fill)
            self.assertTrue(custom.poisson_blend)
        finally:
            sys.modules.pop("inference", None)
            if prev_demo is None:
                sys.modules.pop("demo", None)
            else:
                sys.modules["demo"] = prev_demo

    # ------------------------------------------------------------------
    # 8. Method 3: Zero Gibbs white ringing across carved FG mask in _backward_bicubic_refine
    # ------------------------------------------------------------------
    def test_bicubic_no_gibbs_white_ringing_across_fg_mask(self) -> None:
        stubs_added: list[str] = []
        for mod_name in (
            "cv2", "scipy", "scipy.interpolate", "skimage", "skimage.io",
            "decord", "torchvision", "tqdm",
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
            warper = utils_mod.Warper(device="cpu")

            h, w = 80, 96
            # Uniform bright sidewalk [180/255] with a very dark carved-out jacket [15/255] in center
            img_01 = torch.full((1, 3, h, w), 180.0 / 255.0, dtype=torch.float32)
            img_01[:, :, 16:64, 32:64] = 15.0 / 255.0
            mask1 = torch.ones((1, 1, h, w), dtype=torch.float32)
            mask1[:, :, 16:64, 32:64] = 0.0  # carved dark subject
            depth1 = torch.full((1, 1, h, w), 5.0, dtype=torch.float32)

            K = torch.tensor([[[100.0, 0.0, w / 2.0], [0.0, 100.0, h / 2.0], [0.0, 0.0, 1.0]]], dtype=torch.float32)
            pose_s = torch.eye(4, dtype=torch.float32).unsqueeze(0)
            pose_t = pose_s.clone()
            # Sub-pixel translation (+0.45 px) triggers bicubic negative-lobe overshoot if mask1 isn't guarded
            pose_t[0, 0, 3] = 0.45 * 5.0 / 100.0

            w_frame, w_mask, _, _ = warper.forward_warp(
                img_01 * 2.0 - 1.0, mask1, depth1, pose_s, pose_t, K, None,
                mask=False, twice=False, return_depth=True, bicubic_refine=True,
            )
            w_01 = ((w_frame + 1.0) * 0.5).clamp(0.0, 1.0)
            valid_vals = w_01[:, 0][w_mask[:, 0] > 0.5]
            # Must NOT overshoot above 180/255 (previously hit ~195-210/255 bright white line!)
            self.assertLessEqual(float(valid_vals.max().item()) * 255.0, 181.5)
            # Must NOT pull dark jacket color (<175/255) into valid sidewalk!
            self.assertGreaterEqual(float(valid_vals.min().item()) * 255.0, 178.5)

            # Also verify behind-camera points (large forward translation pushing depth<=0)
            # are cleanly excluded without NaN or upside-down splatting over valid pixels.
            pose_fwd = pose_s.clone()
            pose_fwd[0, 2, 3] = -6.0  # moves camera 6m forward past depth=5m -> trans_z = -1.0 < 0
            w_behind, m_behind, d_behind, _ = warper.forward_warp(
                img_01 * 2.0 - 1.0,
                torch.ones_like(mask1),
                depth1,
                pose_s,
                pose_fwd,
                K,
                None,
                mask=False,
                twice=False,
                return_depth=True,
                bicubic_refine=True,
            )
            self.assertFalse(bool(torch.isnan(w_behind).any()))
            self.assertFalse(bool(torch.isnan(d_behind).any()))
            self.assertEqual(float(m_behind.sum().item()), 0.0)

            # Verify Warper.get_device supports both 'cuda:0' and 'gpu0' without silent CPU fallback
            expected_cuda = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
            self.assertEqual(utils_mod.Warper.get_device("cuda:0"), expected_cuda)
            self.assertEqual(utils_mod.Warper.get_device("gpu0"), expected_cuda)
            self.assertEqual(utils_mod.Warper.get_device("cpu"), torch.device("cpu"))
        finally:
            sys.modules.pop("models.utils", None)
            for mod_name in stubs_added:
                sys.modules.pop(mod_name, None)

    # ------------------------------------------------------------------
    # 9. Method 3: Zero-expansion Harmonic/Poisson seamless blending
    # ------------------------------------------------------------------
    def test_harmonic_poisson_blend_zero_outward_change_and_zero_seam(self) -> None:
        t, h, w = 2, 64, 80
        # Real sidewalk background: horizontal gradient from 0.45 (left) to 0.70 (right)
        xs = torch.linspace(0.45, 0.70, w).view(1, 1, 1, w).expand(3, t, h, w).clone()
        valid = torch.ones((1, t, h, w), dtype=torch.float32)
        valid[:, :, 16:48, 24:56] = 0.0  # central person hole

        # Inpainted output has a +0.15 brightness shift AND a dark tile seam line inside the hole
        inpaint = (xs + 0.15).clamp(0.0, 1.0)
        inpaint[:, :, 31:33, 24:56] -= 0.10  # crisp horizontal tile joint generated inside hole

        warped_u8 = (xs * 255.0 + 0.5).to(torch.uint8)
        blended_u8 = blend_warped_with_inpaint(
            warped_u8,
            valid,
            inpaint,
            dilate_px=0,
            feather_px=0,
            match_color=False,
            seamless_poisson=True,
            device="cpu",
            out_dtype=torch.uint8,
        )
        # 1) Outside hole: BIT-EXACT identical to warped_u8 (0 pixels modified/blurred!)
        outside = (valid > 0.5).expand_as(warped_u8)
        self.assertEqual(int((blended_u8[outside] != warped_u8[outside]).sum().item()), 0)

        # 2) Across left/right hole boundary (x=23->24 and x=55->56): brightness jump eliminated (< 3/255 vs 38/255 raw!)
        bl_f = blended_u8.float() / 255.0
        jump_l = (bl_f[:, 0, 20:28, 24] - bl_f[:, 0, 20:28, 23]).abs().mean().item()
        jump_r = (bl_f[:, 0, 20:28, 55] - bl_f[:, 0, 20:28, 56]).abs().mean().item()
        self.assertLess(jump_l, 0.015)
        self.assertLess(jump_r, 0.015)

        # 3) Texture gradient (tile joint at y=31..32 inside hole) MUST be preserved!
        tile_contrast = (bl_f[:, 0, 27, 40] - bl_f[:, 0, 31, 40]).mean().item()
        self.assertGreater(tile_contrast, 0.07)

    # ------------------------------------------------------------------
    # 10. Method 2: Multi-frame 3D temporal static background backfill
    # ------------------------------------------------------------------
    def test_multiframe_3d_static_background_backfill(self) -> None:
        n, h, w = 8, 64, 80
        fx, fy, cx, cy = 80.0, 80.0, w / 2.0, h / 2.0
        K = torch.tensor([[[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]], dtype=torch.float32).repeat(n, 1, 1)
        # Static camera (rotation_only / homography path tests exact multi-frame backfill cleanly)
        pose_s = torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(n, 1, 1)
        pose_t = pose_s.clone()

        # Ground truth static tiled background
        yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        bg_gt = torch.stack([
            (0.4 + 0.3 * ((xx // 8) % 2).float()),
            (0.45 + 0.25 * ((yy // 8) % 2).float()),
            torch.full((h, w), 0.55),
        ], dim=0)  # [3, H, W]

        src_u8 = (bg_gt.unsqueeze(0).repeat(n, 1, 1, 1) * 255.0 + 0.5).to(torch.uint8)
        fg_mask = torch.zeros((n, 1, h, w), dtype=torch.bool)
        # Frame 0..3: person stands on left [x=16..36]; Frame 4..7: person moves to right [x=44..64]
        fg_mask[:4, :, 12:52, 16:36] = True
        fg_mask[4:, :, 12:52, 44:64] = True
        # Paint dark person in src_u8 where fg_mask is True (plus mild +5% brightness drift in frames 4..7)
        for t in range(n):
            if t >= 4:
                src_u8[t] = (src_u8[t].float() * 1.06).clamp(0, 255).to(torch.uint8)
            src_u8[t][:, fg_mask[t, 0]] = 20

        # Initial single-frame warped background has person holes carved out
        cond_u8 = src_u8.clone()
        mask_f16 = (~fg_mask).to(torch.float16)
        for t in range(n):
            cond_u8[t][:, fg_mask[t, 0]] = 0

        filled_cond, filled_mask, _, stats = aggregate_multiframe_static_background(
            cond_u8,
            mask_f16,
            None,
            src_frames_u8=src_u8,
            depths_cpu=None,
            pose_s_n44=pose_s,
            pose_t_n44=pose_t,
            K_n33=K,
            fg_mask_n1hw=fg_mask,
            warper=None,
            donor_offsets=(-4, 4, -5, 5),
            donor_fg_dilate_px=2,
            max_overlap_mae=0.10,
            device="cpu",
        )
        # Hole ratio must drop dramatically (from ~15.6% down to <1.5%)
        self.assertGreater(stats["hole_ratio_before"], 0.14)
        self.assertLess(stats["hole_ratio_after"], 0.02)
        self.assertGreater(stats["donors_accepted"], 0)

        # Recovered pixels inside Frame 0's person hole must match true tiled background (exposure-calibrated!)
        rec_f0 = filled_cond[0].float() / 255.0
        mae_hole0 = (rec_f0[:, 16:48, 20:32] - bg_gt[:, 16:48, 20:32]).abs().mean().item()
        self.assertLess(mae_hole0, 0.03)

    # ------------------------------------------------------------------
    # 11. Method 2: DiffuEraser 4-Step auto-fallback to 2-Step when 4-Step file absent
    # ------------------------------------------------------------------
    def test_diffueraser_4step_auto_fallback_to_2step(self) -> None:
        root, w_root = _create_mock_diffueraser_repo(self.tmp_dir, external_weights=True)
        # Delete the 4-Step safetensors file so ONLY 2-Step exists
        (w_root / "PCM_Weights" / "sd15" / "pcm_sd15_smallcfg_4step_converted.safetensors").unlink()
        rec_path = self.tmp_dir / "rec_fb.json"
        self._set_env("MOCK_DE_RECORD_JSON", str(rec_path))
        self._set_env("MOCK_DE_MAX_IMG_SIZE", "99999")
        self._set_env("MOCK_DE_NON_OOM_FAIL", None)

        warped = torch.full((3, 8, 64, 96), 120, dtype=torch.uint8)
        valid = torch.ones((1, 8, 64, 96), dtype=torch.float32)
        valid[:, :, 16:48, 24:72] = 0.0

        cfg = DiffuEraserRunConfig(
            diffueraser_root=root,
            weights_dir=w_root,
            ckpt="4-Step",
            mask_dilate=0,
            diffueraser_mask_dilation=0,
            blended=False,
        )
        out, meta = run_diffueraser_inpainting(
            warped, valid, work_dir=self.tmp_dir / "_de_fb", cfg=cfg
        )
        self.assertEqual(tuple(out.shape), (3, 8, 64, 96))
        self.assertEqual(meta["attempt_used"], 1)
        records = json.loads(rec_path.read_text(encoding="utf-8"))
        init_de = [r for r in records if r["event"] == "init_diffueraser"]
        self.assertEqual(len(init_de), 1)
        self.assertEqual(init_de[0]["ckpt"], "2-Step")

    # ------------------------------------------------------------------
    # 12. Strictly 3x3 valid-edge onion-peel fill blocks sky bleed & stops at mask
    # ------------------------------------------------------------------
    def test_onion_peel_3x3_blocks_sky_bleed_and_stops_at_mask(self) -> None:
        from models.diffueraser_worker import onion_peel_3x3_inpaint_bchw

        h, w = 128, 96
        # Top y < 22: bright overcast sky (230/255); below y >= 22: grey sidewalk (140/255)
        img_01 = torch.full((1, 3, h, w), 140.0 / 255.0, dtype=torch.float32)
        img_01[:, :, :22, :] = 230.0 / 255.0

        # Tall narrow person-shaped hole touching the bright sky at y=22..112, x=30..66 (width=36, height=90)
        hole = torch.zeros((1, 1, h, w), dtype=torch.float32)
        hole[:, :, 22:112, 30:66] = 1.0
        img_masked = img_01 * (1.0 - hole)  # 0 inside hole

        # 1) Single-step check (max_iters=1): ONLY immediate 1px frontier touching valid pixels
        #    is filled; interior pixels whose 3x3 neighborhood is all mask stay strictly untouched (0.0).
        step1 = onion_peel_3x3_inpaint_bchw(img_masked, hole, max_iters=1)
        self.assertAlmostEqual(float(step1[0, 0, 60, 30].item()), 140.0 / 255.0, places=3)
        self.assertAlmostEqual(float(step1[0, 0, 60, 65].item()), 140.0 / 255.0, places=3)
        self.assertEqual(float(step1[0, 0, 60, 48].item()), 0.0)
        self.assertEqual(float(step1[0, 0, 60, 31].item()), 0.0)

        # 2) Full convergence check: torso/legs center (y=60..105, x=30..66) MUST match
        #    grey sidewalk (~140/255), NOT bright sky (>160/255)!
        full_01 = onion_peel_3x3_inpaint_bchw(img_masked, hole)
        torso_vals = full_01[0, :, 60:105, 30:66] * 255.0
        self.assertAlmostEqual(float(torso_vals.mean().item()), 140.0, delta=1.5)
        self.assertLess(float(torso_vals.max().item()), 145.0)
        # Exterior valid pixels must remain bit-exact untouched
        self.assertEqual(float((full_01 - img_01).abs()[:, :, :, :30].max().item()), 0.0)

        # 3) Scale-and-shift invariance in ProPainter's [-1, 1] range
        img_m11 = img_01 * 2.0 - 1.0
        full_m11 = onion_peel_3x3_inpaint_bchw(img_m11 * (1.0 - hole), hole)
        torso_m11_255 = ((full_m11[0, :, 60:105, 30:66] + 1.0) * 127.5)
        self.assertAlmostEqual(float(torso_m11_255.mean().item()), 140.0, delta=1.5)

    # ------------------------------------------------------------------
    # 13. ProPainter forward hook replaces dead-zone Transformer sky bleed cleanly
    # ------------------------------------------------------------------
    def test_onion_peel_prior_hook_replaces_deadzone_keeps_flow_pixels(self) -> None:
        from models.diffueraser_worker import _install_onion_peel_prior_hook

        class DummyInpaintGenerator(torch.nn.Module):
            def img_propagation(self, *args, **kwargs):
                return args[0], args[2]

            def forward(self, masked_frames, completed_flows, masks, masks_updated, num_local_frames):
                # Simulate ProPainter global Transformer polluting the entire hole with milky-white (+0.7 ≈ 217/255)
                b, _, c, h, w = masked_frames.shape
                loc = masked_frames[:, :num_local_frames].reshape(b * num_local_frames, c, h, w)
                loc_m = masks[:, :num_local_frames].reshape(b * num_local_frames, 1, h, w)
                white_polluted = torch.full_like(loc, 0.70)
                return torch.where(loc_m > 0.5, white_polluted, loc)

        class DummyPropainter:
            def __init__(self) -> None:
                self.model = DummyInpaintGenerator()

        pp = DummyPropainter()
        handle, stats = _install_onion_peel_prior_hook(pp)
        self.assertIsNotNone(handle)
        self.assertEqual(stats["hooked"], 1)

        try:
            b, t_sel, l_t, h, w = 1, 4, 2, 96, 80
            sidewalk_m11 = (140.0 / 255.0) * 2.0 - 1.0
            sky_m11 = (230.0 / 255.0) * 2.0 - 1.0
            flow_tile_m11 = (128.0 / 255.0) * 2.0 - 1.0  # distinct crisp optical-flow-recovered ground

            selected_imgs = torch.full((b, t_sel, 3, h, w), sidewalk_m11, dtype=torch.float32)
            selected_imgs[:, :, :, :16, :] = sky_m11

            # Original person hole: y=16..88, x=24..56
            selected_masks = torch.zeros((b, t_sel, 1, h, w), dtype=torch.float32)
            selected_masks[:, :, :, 16:88, 24:56] = 1.0

            # Flow succeeded on outer 4px rim (x=24..28 and x=52..56); failed on inner dead-zone (x=28..52)
            selected_update_masks = torch.zeros_like(selected_masks)
            selected_update_masks[:, :, :, 16:88, 28:52] = 1.0
            flow_rim = (selected_masks > 0.5) & (selected_update_masks < 0.5)
            selected_imgs = torch.where(flow_rim.expand_as(selected_imgs), torch.full_like(selected_imgs, flow_tile_m11), selected_imgs)
            selected_imgs = torch.where((selected_update_masks > 0.5).expand_as(selected_imgs), torch.zeros_like(selected_imgs), selected_imgs)

            out = pp.model(selected_imgs, None, selected_masks, selected_update_masks, l_t)
            self.assertEqual(tuple(out.shape), (b * l_t, 3, h, w))
            self.assertEqual(stats["calls"], 1)
            self.assertGreater(stats["flow_filled_px"], 0)
            self.assertGreater(stats["onion_filled_px"], 0)

            out_255 = (out + 1.0) * 127.5
            # 1) Optical-flow-recovered rim MUST keep crisp flow pixel (~128), NOT white Transformer (+217)!
            rim_mean = float(out_255[0, :, 45:75, 25:27].mean().item())
            self.assertAlmostEqual(rim_mean, 128.0, delta=1.5)
            # 2) Dead-zone torso MUST be filled via 3x3 onion-peel from flow/sidewalk (~128), NOT white (+217)!
            dead_mean = float(out_255[0, :, 50:80, 32:48].mean().item())
            self.assertAlmostEqual(dead_mean, 128.0, delta=2.0)
            self.assertLess(dead_mean, 140.0)
        finally:
            if handle is not None:
                handle.remove()

    # ------------------------------------------------------------------
    # 14. Poisson blend: zero synthetic grain & no upward brightening on bright holes
    # ------------------------------------------------------------------
    def test_poisson_no_upward_bright_overshoot_and_no_grain(self) -> None:
        from models.stabilize_utils import harmonic_poisson_blend_batch

        b, h, w = 1, 64, 64
        # Real sidewalk = 185/255 (with crisp texture exterior); SD1.5 VAE darkened exterior to 178/255
        # while brightening the hole interior to 199/255!
        valid_rgb = torch.full((b, 3, h, w), 185.0 / 255.0, dtype=torch.float32)
        valid_rgb[:, :, :, ::2] += 10.0 / 255.0  # crisp exterior texture so old grain code would have triggered!
        valid_rgb = valid_rgb.clamp(0.0, 1.0)
        valid_mask = torch.ones((b, 1, h, w), dtype=torch.float32)
        valid_mask[:, :, 16:48, 16:48] = 0.0

        inpaint_bright = torch.full((b, 3, h, w), 178.0 / 255.0, dtype=torch.float32)
        inpaint_bright[:, :, 16:48, 16:48] = 199.0 / 255.0

        out_bright = harmonic_poisson_blend_batch(valid_rgb, valid_mask, inpaint_bright)
        hole_vals = out_bright[0, :, 20:44, 20:44] * 255.0
        # 1) Must NEVER push bright 199 patch upward to 202+!
        self.assertLessEqual(float(hole_vals.max().item()), 199.2)
        # 2) Must have ZERO artificial grain speckles (constant 199 stays flat, std < 0.05!)
        self.assertLess(float(hole_vals.std().item()), 0.05)

        # 3) Dark hole patch (150/255 vs ~190/255 surrounding) MUST still lift smoothly!
        inpaint_dark = torch.full((b, 3, h, w), 150.0 / 255.0, dtype=torch.float32)
        out_dark = harmonic_poisson_blend_batch(valid_rgb, valid_mask, inpaint_dark)
        dark_lifted = float((out_dark[0, :, 24:40, 24:40] * 255.0).mean().item())
        self.assertGreater(dark_lifted, 182.0)

    # ------------------------------------------------------------------
    # 15. BLIP-2 person-free background crop & prompt sanitization
    # ------------------------------------------------------------------
    def test_blip2_background_only_image_and_prompt_sanitization(self) -> None:
        from models.stabilize_utils import (
            build_background_only_caption_image,
            sanitize_background_prompt,
        )

        h, w = 80, 120
        frame = np.full((h, w, 3), 0.6, dtype=np.float32)
        frame[:, 45:75, :] = 0.05  # dark central person
        fg_mask = np.zeros((h, w), dtype=bool)
        fg_mask[10:75, 45:75] = True

        bg_crop = build_background_only_caption_image(frame, fg_mask, pad_px=4)
        # Central dark person strip must be completely absent from the stitched pure-background crop!
        self.assertGreater(float(bg_crop.min()), 0.5)
        self.assertLess(bg_crop.shape[1], w)

        cleaned = sanitize_background_prompt(
            "a young woman wearing a dark jacket walking down a gray stone paved walkway in front of glass buildings",
            fg_prompt="person",
        )
        self.assertNotIn("woman", cleaned.lower())
        self.assertNotIn("walking", cleaned.lower())
        self.assertIn("gray stone paved walkway", cleaned.lower())
        self.assertIn("no people", cleaned.lower())

        fallback = sanitize_background_prompt("a person walking")
        self.assertIn("clean empty background", fallback.lower())
        self.assertNotIn("person", fallback.lower())

    # ------------------------------------------------------------------
    # 16. DiffuEraser prompt proxy & flow-only dead-zone tracker handoff
    # ------------------------------------------------------------------
    def test_diffueraser_prompt_proxy_and_flow_only_deadzone_tracker(self) -> None:
        from models.diffueraser_worker import (
            _build_chunk_thumb_tracker,
            _install_diffueraser_prompt_proxy,
            _install_onion_peel_prior_hook,
            _write_mask_video_mp4,
        )
        from models.diffueraser_runner import _write_rgb_video_mp4

        class DummyPipe:
            vae = "mock_vae_obj"

            def __call__(self, prompt="", negative_prompt=None, guidance_scale=0.0, **kwargs):
                return {"prompt": prompt, "neg": negative_prompt, "gs": guidance_scale, "kw": kwargs}

        class DummyDE:
            def __init__(self) -> None:
                self.pipeline = DummyPipe()

        de = DummyDE()
        proxy = _install_diffueraser_prompt_proxy(
            de,
            prompt="gray stone plaza, no people",
            negative_prompt="person, white fog",
            guidance_scale=3.5,
        )
        self.assertIsNotNone(proxy)
        # Attribute passthrough works identically to underlying pipeline
        self.assertEqual(de.pipeline.vae, "mock_vae_obj")
        res = de.pipeline(prompt=["clean background"], guidance_scale=0.0, num_frames=24)
        self.assertEqual(res["prompt"], ["gray stone plaza, no people"])
        self.assertEqual(res["neg"], ["person, white fog"])
        self.assertAlmostEqual(res["gs"], 3.5)
        self.assertEqual(proxy.call_count, 1)

        # Verify flow-only chunk tracker aligns sliding-window dead-zone masks frame-for-frame
        t_len, h, w = 6, 48, 64
        # Give each frame a distinct horizontal brightness ramp so 16x16 thumbnails are unique
        vid = np.zeros((t_len, h, w, 3), dtype=np.uint8)
        msk = np.zeros((t_len, h, w), dtype=np.uint8)
        for t in range(t_len):
            vid[t] = int(60 + t * 25)
            msk[t, 12:36, 20:44] = 255
        vid_p = self.tmp_dir / "tr_vid.mp4"
        msk_p = self.tmp_dir / "tr_msk.mp4"
        _write_rgb_video_mp4(vid, vid_p, fps=25)
        _write_mask_video_mp4(msk, msk_p, fps=25)

        tracker = _build_chunk_thumb_tracker(vid_p, msk_p)
        self.assertIsNotNone(tracker)

        class DummyGen(torch.nn.Module):
            def img_propagation(self, *a, **kw):
                return a[0], a[2]

            def forward(self, imgs, flows, masks, upd_masks, l_t):
                b, _, c, hh, ww = imgs.shape
                return imgs[:, :l_t].reshape(b * l_t, c, hh, ww)

        class DummyPP:
            model = DummyGen()

        pp = DummyPP()
        ref = [tracker]
        handle, stats = _install_onion_peel_prior_hook(pp, chunk_tracker_ref=ref)
        try:
            imgs_t = torch.from_numpy(vid.astype(np.float32) / 127.5 - 1.0).permute(0, 3, 1, 2).unsqueeze(0)
            masks_t = torch.from_numpy((msk > 127).astype(np.float32)).view(1, t_len, 1, h, w)
            # Only inner core [18:30, 26:38] is dead-zone; outer ring of hole was flow-filled!
            upd_t = torch.zeros_like(masks_t)
            upd_t[:, :, :, 18:30, 26:38] = 1.0
            pp.model(imgs_t, None, masks_t, upd_t, t_len)
        finally:
            if handle is not None:
                handle.remove()

        self.assertTrue(bool((tracker["seen_counts"] > 0).all()))
        self.assertLess(float(tracker["max_match_err"]), 0.05)
        # Flow-filled rim pixel (14, 22) must be False in deadzone_accum; dead-zone center (24, 32) must be True!
        self.assertFalse(bool(tracker["deadzone_accum"][2, 14, 22]))
        self.assertTrue(bool(tracker["deadzone_accum"][2, 24, 32]))

        # Also verify out-of-frame near-black pixels (-1.0) marked `updated_masks=0` are reclassified as dead-zone!
        imgs_oob = imgs_t.clone()
        imgs_oob[:, :, :, 14, 22] = -1.0  # pure black out-of-frame sample from grid_sample zeros
        tracker2 = _build_chunk_thumb_tracker(vid_p, msk_p)
        ref2 = [tracker2]
        handle2, _ = _install_onion_peel_prior_hook(pp, chunk_tracker_ref=ref2)
        try:
            pp.model(imgs_oob, None, masks_t, upd_t, t_len)
        finally:
            if handle2 is not None:
                handle2.remove()
        self.assertTrue(bool(tracker2["deadzone_accum"][2, 14, 22]))

    # ------------------------------------------------------------------
    # 17. Option B: Harmonic inverse-depth inpainting under erased subjects
    # ------------------------------------------------------------------
    def test_inpaint_background_depth_under_masks_planar_and_occluder_safe(self) -> None:
        n, h, w = 2, 80, 96
        yy, xx = torch.meshgrid(
            torch.arange(h, dtype=torch.float32),
            torch.arange(w, dtype=torch.float32),
            indexing="ij",
        )
        # Exact tilted 3D perspective ground plane: 1/z = 0.04 + 0.0012*y + 0.0004*x
        gt_inv_d = 0.04 + 0.0012 * yy + 0.0004 * xx
        gt_d = (1.0 / gt_inv_d).view(1, 1, h, w).repeat(n, 1, 1, 1)

        depths = gt_d.clone()
        fg_mask = torch.zeros((n, 1, h, w), dtype=torch.bool)

        # (a) Close main person at [y=20..64, x=32..56] with z=2.0m + 2px blur halo z=2.5m
        fg_mask[:, :, 20:64, 32:56] = True
        depths[:, :, 18:66, 30:58] = 2.5
        depths[:, :, 20:64, 32:56] = 2.0

        # (b) Distant passerby at [y=10..20, x=76..82] (z=22.0m) right next to a closer static column
        #     at [y=8..24, x=72..76] (z=4.0m)
        depths[:, :, 8:24, 72:76] = 4.0
        fg_mask[:, :, 10:20, 76:82] = True
        depths[:, :, 10:20, 76:82] = 22.0

        filled = inpaint_background_depth_under_masks(
            depths, fg_mask, dilate_px=2, mg_iters=16, fine_iters=40, device="cpu"
        )
        self.assertEqual(tuple(filled.shape), (n, 1, h, w))

        # 1) Close person center recovers tilted ground plane accurately (<4% relative error)
        rel_err = (
            (filled[:, :, 24:60, 36:52] - gt_d[:, :, 24:60, 36:52]).abs()
            / gt_d[:, :, 24:60, 36:52]
        ).mean().item()
        self.assertLess(rel_err, 0.04)
        # 2px blur halo around close person is also cleaned (no 2.5m ring left!)
        self.assertGreater(float(filled[0, 0, 19, 44].item()), float(gt_d[0, 0, 19, 44].item()) * 0.90)

        # 2) Distant passerby behind-subject invariant: filled depth NEVER drops below 22.0m
        self.assertGreaterEqual(float(filled[:, :, 10:20, 76:82].min().item()), 21.99)

        # 3) Closer static column (4.0m) right next to distant passerby stays untouched at 4.0m!
        self.assertAlmostEqual(float(filled[0, 0, 15, 75].item()), 4.0, places=3)

    # ------------------------------------------------------------------
    # 18. Option B: DiffuEraser `prefill_holes=False` raw official pre-warp mode
    # ------------------------------------------------------------------
    def test_diffueraser_prefill_holes_false_raw_prewarp_mode(self) -> None:
        try:
            import torchvision  # noqa: F401
        except Exception:
            self.skipTest("torchvision unavailable for MP4 I/O test")

        root, w_root = _create_mock_diffueraser_repo(self.tmp_dir, external_weights=False)
        n_frames, h, w = 8, 64, 96
        raw_vid = torch.full((3, n_frames, h, w), 135, dtype=torch.uint8)
        raw_vid[:, :, 16:48, 28:68] = 30  # dark person on grey plaza
        bg_valid = torch.ones((1, n_frames, h, w), dtype=torch.float16)
        bg_valid[:, :, 16:48, 28:68] = 0.0

        cfg = DiffuEraserRunConfig(
            diffueraser_root=root,
            weights_dir=w_root,
            ckpt="2-Step",
            max_img_size=960,
            mask_dilate=0,
            diffueraser_mask_dilation=8,
            blended=True,
            prefill_holes=False,
        )
        out, meta = run_diffueraser_inpainting(
            raw_vid, bg_valid, work_dir=self.tmp_dir / "_de_prewarp", cfg=cfg
        )
        self.assertEqual(tuple(out.shape), (3, n_frames, h, w))
        self.assertFalse(meta["prefill_holes"])
        self.assertEqual(meta["attempt_used"], 1)
        # Masked person interior replaced by mock DiffuEraser green [40, 210, 60]
        hole_rgb = out[:, :, 24:40, 36:60].mean(dim=(1, 2, 3)).numpy() * 255.0
        self.assertGreater(hole_rgb[1], 180.0)
        # Unmasked background stays untouched ~135
        bg_rgb = out[:, :, 4:10, 4:10].mean(dim=(1, 2, 3)).numpy() * 255.0
        np.testing.assert_allclose(bg_rgb, [135.0, 135.0, 135.0], atol=4.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
