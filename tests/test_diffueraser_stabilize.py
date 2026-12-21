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
    estimate_smoothed_foreground_depths,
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
            self.assertEqual(defaults.diffueraser_mask_dilation, 4)
            self.assertEqual(defaults.diffueraser_chunk_core, 150)
            self.assertEqual(defaults.diffueraser_chunk_context, 16)
            self.assertFalse(defaults.diffueraser_no_blend)

            custom = parser.parse_args([
                "--mode", "stabilize",
                "--inpaint_backend", "diffueraser",
                "--diffueraser_root", "/tmp/DiffuEraser",
                "--diffueraser_python", "/tmp/py",
                "--diffueraser_weights_dir", "/tmp/weights",
                "--diffueraser_ckpt", "4-Step",
                "--diffueraser_max_img_size", "768",
                "--diffueraser_mask_dilation", "2",
                "--diffueraser_chunk_core", "120",
                "--diffueraser_chunk_context", "12",
                "--diffueraser_no_blend",
            ])
            self.assertEqual(custom.diffueraser_ckpt, "4-Step")
            self.assertEqual(custom.diffueraser_max_img_size, 768)
            self.assertTrue(custom.diffueraser_no_blend)
        finally:
            sys.modules.pop("inference", None)
            if prev_demo is None:
                sys.modules.pop("demo", None)
            else:
                sys.modules["demo"] = prev_demo


if __name__ == "__main__":
    unittest.main(verbosity=2)
