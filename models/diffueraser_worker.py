#!/usr/bin/env python3
"""Isolated subprocess worker for Alibaba Tongyi Lab's DiffuEraser video inpainting.

Features:
1. Loads ProPainter prior first, runs all chunks, then frees ProPainter from GPU before
   loading DiffuEraser (saves ~1.5-2 GB peak VRAM on 24 GB RTX 3090 GPUs).
2. Loads DiffuEraser ONCE across all chunks instead of reloading ~6 GB weights per chunk.
3. Injects non-invasive runtime compatibility shims when running inside environments with
   diffusers >= 0.30 (e.g., the `trajcrafter` conda env) so DiffuEraser can run without
   downgrading diffusers/transformers or editing upstream DiffuEraser source files.
4. Supports arbitrary weights directories (including hardcoded relative `weights/PCM_Weights`
   inside upstream DiffuEraser.__init__) and clean >127 binary mask thresholding against
   video codec compression noise.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import sys
import tempfile
import types
from pathlib import Path


def _install_diffusers_compat_shims() -> None:
    """Keep upstream DiffuEraser (written for diffusers==0.29.2) working on diffusers>=0.30."""
    try:
        import diffusers.models.lora as _lora_mod  # type: ignore

        if not hasattr(_lora_mod, "adjust_lora_scale_text_encoder"):
            _lora_mod.adjust_lora_scale_text_encoder = lambda *_args, **_kwargs: None
    except Exception:
        stub = types.ModuleType("diffusers.models.lora")
        stub.adjust_lora_scale_text_encoder = lambda *_args, **_kwargs: None  # type: ignore[attr-defined]
        sys.modules["diffusers.models.lora"] = stub


def _patch_unet_motion_peft_mixin(unet_motion_cls: type) -> None:
    """In diffusers>=0.31, LoraLoaderMixin.load_lora_weights expects UNet classes to provide
    PeftAdapterMixin methods (e.g. `load_lora_adapter`), which upstream DiffuEraser's custom
    `libs.unet_motion_model.UNetMotionModel` omits. Bind any missing methods cleanly.
    """
    if hasattr(unet_motion_cls, "load_lora_adapter"):
        return
    try:
        from diffusers.loaders import PeftAdapterMixin  # type: ignore
    except Exception:
        return

    for attr_name in (
        "load_lora_adapter",
        "add_adapter",
        "set_adapter",
        "set_adapters",
        "delete_adapters",
        "disable_adapters",
        "enable_adapters",
        "active_adapters",
        "unload_lora",
        "fuse_lora",
        "unfuse_lora",
    ):
        if not hasattr(unet_motion_cls, attr_name) and hasattr(PeftAdapterMixin, attr_name):
            setattr(unet_motion_cls, attr_name, getattr(PeftAdapterMixin, attr_name))


def _install_clean_mask_threshold_wrappers(de_mod, pp_mod) -> None:
    """Prevent H.264/MP4V compression ringing (values 1..15 in black background) from turning
    valid background pixels into masked holes (`mask > 0` in upstream DiffuEraser/ProPainter).
    """
    try:
        import cv2
    except ImportError:
        return
    import numpy as np
    from PIL import Image

    if hasattr(pp_mod, "binary_mask"):
        def _clean_binary_mask(mask, th=0.1):
            arr = np.asarray(mask)
            # Upstream passes uint8 [0..255] with th=0.1; threshold at 127 for uint8, 0.5 for float.
            thr = 127 if arr.max() > 1.5 else max(float(th), 0.5)
            out = np.where(arr > thr, 1, 0).astype(arr.dtype)
            return out

        pp_mod.binary_mask = _clean_binary_mask

    if hasattr(pp_mod, "read_mask"):
        orig_pp_read_mask = pp_mod.read_mask

        def _clean_pp_read_mask(mpath, frames_len, size, flow_mask_dilates=8, mask_dilates=5):
            import scipy.ndimage

            masks_img = []
            masks_dilated = []
            flow_masks = []
            if mpath.endswith(("jpg", "jpeg", "png", "JPG", "JPEG", "PNG")):
                masks_img = [Image.open(mpath)]
            elif mpath.endswith(("mp4", "mov", "avi", "MP4", "MOV", "AVI")):
                cap = cv2.VideoCapture(mpath)
                if not cap.isOpened():
                    raise RuntimeError(f"Could not open ProPainter mask video: {mpath}")
                idx = 0
                while idx < frames_len:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    masks_img.append(Image.fromarray(frame))
                    idx += 1
                cap.release()
            else:
                for mp in sorted(os.listdir(mpath)):
                    masks_img.append(Image.open(os.path.join(mpath, mp)))

            for mask_img in masks_img:
                if size is not None:
                    mask_img = mask_img.resize(size, Image.NEAREST)
                raw = np.array(mask_img.convert("L"))
                bin_m = (raw > 127).astype(np.uint8)
                if flow_mask_dilates > 0:
                    fm = scipy.ndimage.binary_dilation(bin_m, iterations=flow_mask_dilates).astype(
                        np.uint8
                    )
                else:
                    fm = bin_m
                flow_masks.append(Image.fromarray(fm * 255))

                if mask_dilates > 0:
                    dm = scipy.ndimage.binary_dilation(bin_m, iterations=mask_dilates).astype(
                        np.uint8
                    )
                else:
                    dm = bin_m
                masks_dilated.append(Image.fromarray(dm * 255))

            if len(masks_img) == 1:
                flow_masks = flow_masks * frames_len
                masks_dilated = masks_dilated * frames_len
            return flow_masks, masks_dilated

        _ = orig_pp_read_mask
        pp_mod.read_mask = _clean_pp_read_mask

    if hasattr(de_mod, "read_mask"):
        def _clean_de_read_mask(
            validation_mask, fps, n_total_frames, img_size, mask_dilation_iter, frames
        ):
            cap = cv2.VideoCapture(validation_mask)
            if not cap.isOpened():
                raise RuntimeError(f"Could not open DiffuEraser mask video: {validation_mask}")
            mask_fps = cap.get(cv2.CAP_PROP_FPS)
            if abs(float(mask_fps) - float(fps)) > 0.1:
                cap.release()
                raise ValueError(
                    f"Frame rate mismatch between video ({fps}) and mask ({mask_fps})."
                )
            masks = []
            masked_images = []
            idx = 0
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            while idx < n_total_frames:
                ret, frame = cap.read()
                if not ret:
                    break
                mask_pil = Image.fromarray(frame[..., ::-1]).convert("L")
                if mask_pil.size != img_size:
                    mask_pil = mask_pil.resize(img_size, Image.NEAREST)
                m = (np.asarray(mask_pil) > 127).astype(np.uint8)
                if int(mask_dilation_iter) > 0:
                    m = cv2.dilate(m, kernel, iterations=int(mask_dilation_iter))
                mask_out = Image.fromarray(m * 255)
                masks.append(mask_out)

                f_arr = np.asarray(frames[idx], dtype=np.float32)
                masked_arr = f_arr * (1.0 - m[:, :, np.newaxis].astype(np.float32))
                masked_images.append(Image.fromarray(masked_arr.clip(0, 255).astype(np.uint8)))
                idx += 1
            cap.release()
            return masks, masked_images

        de_mod.read_mask = _clean_de_read_mask


def _prepare_pcm_cwd(diffueraser_root: Path, pcm_weights_dir: Path | None) -> tuple[Path, Path | None]:
    """Ensure relative path `weights/PCM_Weights` exists from the working directory because
    upstream `DiffuEraser.__init__` hardcodes `load_lora_weights("weights/PCM_Weights", ...)`.
    Returns `(target_cwd, optional_temp_dir_to_cleanup)`.
    """
    default_pcm = diffueraser_root / "weights" / "PCM_Weights"
    if pcm_weights_dir is None or pcm_weights_dir.resolve() == default_pcm.resolve():
        return diffueraser_root, None

    if not pcm_weights_dir.is_dir():
        raise FileNotFoundError(f"PCM_Weights directory not found: {pcm_weights_dir}")

    # If pcm_weights_dir is already `<parent>/weights/PCM_Weights`, chdir to `<parent>`.
    if pcm_weights_dir.name == "PCM_Weights" and pcm_weights_dir.parent.name == "weights":
        return pcm_weights_dir.parent.parent, None

    tmp_root = Path(tempfile.mkdtemp(prefix="diffueraser_cwd_"))
    weights_dir = tmp_root / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    link_path = weights_dir / "PCM_Weights"
    try:
        link_path.symlink_to(pcm_weights_dir.resolve(), target_is_directory=True)
    except OSError:
        shutil.copytree(pcm_weights_dir, link_path)
    return tmp_root, tmp_root


def onion_peel_3x3_inpaint_bchw(
    img_bchw: "torch.Tensor",
    hole_b1hw: "torch.Tensor",
    *,
    horiz_weight: float = 2.0,
    vert_weight: float = 1.0,
    diag_weight: float = 0.5,
    max_iters: int | None = None,
) -> "torch.Tensor":
    """Strictly outward-from-valid-edge 3x3 non-mask onion-peel fill.

    Starting from the valid exterior (`hole_b1hw < 0.5`):
    - Each iteration inspects every remaining hole pixel's 3x3 neighborhood.
    - Pixels whose 3x3 neighbors are all mask stay untouched (stops at mask).
    - Frontier hole pixels touching >=1 valid (non-mask) neighbor are filled strictly
      by weighted averaging over their valid (non-mask) 3x3 neighbors only.
    - Promotes the newly filled 1px frontier ring to valid and repeats until filled.

    Because tall narrow subject holes close from left & right long before distant top-sky
    boundaries can advance downward, this prevents bright sky colors from bleeding into
    ground/pavement holes while remaining 100% scale-and-shift invariant (`[-1, 1]` or `[0, 1]`).
    """
    import torch
    import torch.nn.functional as F

    b, c, h, w = img_bchw.shape
    valid = (hole_b1hw < 0.5).to(device=img_bchw.device, dtype=img_bchw.dtype)
    if bool((valid > 0.5).all()) or not bool((valid > 0.5).any()):
        return img_bchw

    k2d = torch.tensor(
        [
            [float(diag_weight), float(vert_weight), float(diag_weight)],
            [float(horiz_weight), 0.0, float(horiz_weight)],
            [float(diag_weight), float(vert_weight), float(diag_weight)],
        ],
        dtype=img_bchw.dtype,
        device=img_bchw.device,
    )
    k_c = k2d.view(1, 1, 3, 3).repeat(c, 1, 1, 1)
    k_1 = k2d.view(1, 1, 3, 3)

    cur = img_bchw * valid
    limit = int(max_iters) if max_iters is not None else (max(h, w) + 2)
    for _ in range(limit):
        remaining = valid < 0.5
        if not bool(remaining.any()):
            break
        # Zero padding ensures out-of-frame borders contribute weight 0.
        w_sum = F.conv2d(valid, k_1, padding=1)
        frontier = remaining & (w_sum > 1e-6)
        if not bool(frontier.any()):
            break
        c_sum = F.conv2d(cur * valid, k_c, padding=1, groups=c)
        filled_vals = c_sum / w_sum.clamp_min(1e-6)
        cur = torch.where(frontier.expand_as(cur), filled_vals, cur)
        valid = torch.where(frontier, torch.ones_like(valid), valid)

    return cur


def _read_video_rgb_thwc(mp4_path: str | Path) -> "np.ndarray":
    """Read an MP4 video into uint8 RGB `[T, H, W, 3]` with torchvision -> cv2 -> ffmpeg fallback."""
    import subprocess
    import numpy as np

    p = str(mp4_path)
    try:
        import torchvision

        vframes, _, _ = torchvision.io.read_video(p, pts_unit="sec", output_format="THWC")
        if vframes.numel() > 0:
            return vframes.numpy().astype(np.uint8, copy=False)
    except Exception:
        pass

    try:
        import cv2

        cap = cv2.VideoCapture(p)
        if cap.isOpened():
            frames = []
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            cap.release()
            if frames:
                return np.stack(frames, axis=0).astype(np.uint8, copy=False)
    except Exception:
        pass

    ffprobe = shutil.which("ffprobe")
    ffmpeg = shutil.which("ffmpeg")
    if ffprobe and ffmpeg:
        probe = subprocess.check_output(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height",
                "-of",
                "csv=p=0:s=x",
                p,
            ]
        ).decode().strip().splitlines()[0].split("x")
        w, h = int(probe[0]), int(probe[1])
        raw = subprocess.check_output(
            [ffmpeg, "-v", "error", "-i", p, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        )
        n = len(raw) // (w * h * 3)
        return np.frombuffer(raw[: n * w * h * 3], dtype=np.uint8).reshape(n, h, w, 3).copy()

    raise RuntimeError(f"Unable to decode video: {p}")


def _write_mask_video_mp4(masks_thw_u8: "np.ndarray", dst_path: str | Path, fps: int = 25) -> None:
    """Write binary `[T, H, W]` uint8 mask (0 or 255) as RGB MP4 with exact integer FPS."""
    import subprocess
    import numpy as np
    import torch

    arr = np.repeat(np.ascontiguousarray(masks_thw_u8, dtype=np.uint8)[..., None], 3, axis=-1)
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        import torchvision

        torchvision.io.write_video(
            str(dst),
            torch.from_numpy(arr),
            fps=int(fps),
            video_codec="h264",
            options={"crf": "10"},
        )
        return
    except Exception:
        pass

    try:
        import cv2

        _, h, w, _ = arr.shape
        writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
        if writer.isOpened():
            for t in range(arr.shape[0]):
                writer.write(arr[t])
            writer.release()
            return
    except Exception:
        pass

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        _, h, w, _ = arr.shape
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-v",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{w}x{h}",
                "-r",
                str(int(fps)),
                "-i",
                "pipe:0",
                "-c:v",
                "libx264",
                "-crf",
                "10",
                "-pix_fmt",
                "yuv420p",
                str(dst),
            ],
            input=arr.tobytes(),
            check=True,
        )
        return
    raise RuntimeError(f"Unable to encode mask video: {dst}")


class _PromptInjectingPipelineProxy:
    """Transparent proxy around `StableDiffusionDiffuEraserPipeline` that injects
    pure-background `prompt`, `negative_prompt`, and `guidance_scale` on every call
    while forwarding all attribute lookups (`vae`, `unet`, `scheduler`, `.to(...)`, etc.).
    """

    def __init__(
        self,
        pipe: object,
        *,
        prompt: str | None = None,
        negative_prompt: str | None = None,
        guidance_scale: float | None = None,
    ) -> None:
        import inspect

        self._pipe = pipe
        self._prompt = prompt.strip() if isinstance(prompt, str) and prompt.strip() else None
        self._neg_prompt = (
            negative_prompt.strip()
            if isinstance(negative_prompt, str) and negative_prompt.strip()
            else None
        )
        self._guidance = float(guidance_scale) if guidance_scale is not None else None
        self.call_count = 0
        self.last_kwargs: dict[str, object] = {}

        try:
            sig = inspect.signature(pipe.__call__)  # type: ignore[attr-defined]
            has_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            self._accepts_prompt = has_var_kw or ("prompt" in sig.parameters)
            self._accepts_neg = has_var_kw or ("negative_prompt" in sig.parameters)
            self._accepts_gs = has_var_kw or ("guidance_scale" in sig.parameters)
        except Exception:
            self._accepts_prompt = True
            self._accepts_neg = True
            self._accepts_gs = True

    def __getattr__(self, name: str):
        return getattr(self._pipe, name)

    def __call__(self, *args, **kwargs):
        call_args = list(args)
        kw = dict(kwargs)
        orig_p = kw.get("prompt", None)
        if self._prompt is not None and self._accepts_prompt:
            if call_args and isinstance(call_args[0], (str, list)) and "prompt" not in kw:
                orig_p = call_args[0]
                if isinstance(orig_p, list):
                    call_args[0] = [self._prompt] * len(orig_p)
                else:
                    call_args[0] = self._prompt
            elif isinstance(orig_p, list):
                kw["prompt"] = [self._prompt] * len(orig_p)
            else:
                kw["prompt"] = self._prompt

        eff_gs = self._guidance if self._guidance is not None else kw.get("guidance_scale", None)
        if self._guidance is not None and self._accepts_gs:
            kw["guidance_scale"] = self._guidance

        if (
            self._neg_prompt is not None
            and self._accepts_neg
            and eff_gs is not None
            and float(eff_gs) > 1.0
        ):
            cur_p = kw.get("prompt", call_args[0] if call_args and isinstance(call_args[0], (str, list)) else orig_p)
            if isinstance(cur_p, list):
                kw["negative_prompt"] = [self._neg_prompt] * len(cur_p)
            else:
                kw["negative_prompt"] = self._neg_prompt

        self.call_count += 1
        if self.call_count == 1 and isinstance(kw.get("images"), list) and kw["images"]:
            print(f"[DiffuEraserWorker] Pipeline input WH={kw['images'][0].size}, "
                  f"window={kw.get('num_frames')}", flush=True)
        self.last_kwargs = {
            "prompt": kw.get("prompt", call_args[0] if call_args and isinstance(call_args[0], (str, list)) else None),
            "negative_prompt": kw.get("negative_prompt"),
            "guidance_scale": kw.get("guidance_scale"),
        }
        return self._pipe(*call_args, **kw)  # type: ignore[operator]


def _install_diffueraser_prompt_proxy(
    video_inpainting_sd: object,
    *,
    prompt: str | None,
    negative_prompt: str | None,
    guidance_scale: float | None,
) -> _PromptInjectingPipelineProxy | None:
    pipe = getattr(video_inpainting_sd, "pipeline", None)
    if pipe is None or not callable(pipe):
        return None
    proxy = _PromptInjectingPipelineProxy(
        pipe,
        prompt=prompt,
        negative_prompt=negative_prompt,
        guidance_scale=guidance_scale,
    )
    setattr(video_inpainting_sd, "pipeline", proxy)
    return proxy


def _build_chunk_thumb_tracker(video_mp4: str | Path, mask_mp4: str | Path) -> dict[str, object] | None:
    """Prepare lightweight 16x16 masked grayscale signatures for exact frame-index matching
    of ProPainter sliding windows so we can extract per-frame `deadzone_mask` accurately.
    """
    import numpy as np
    import torch
    import torch.nn.functional as F

    try:
        vid_u8 = _read_video_rgb_thwc(video_mp4)
        msk_u8 = _read_video_rgb_thwc(mask_mp4)[..., 0]
    except Exception:
        return None
    n_f = min(len(vid_u8), len(msk_u8))
    if n_f <= 0:
        return None
    vid_u8 = vid_u8[:n_f]
    msk_u8 = (msk_u8[:n_f] > 127).astype(np.uint8)
    h, w = vid_u8.shape[1:3]

    # Compute 16x16 valid-only gray thumbnails in [-1, 1] matching ProPainter's `selected_imgs`
    gray = (
        torch.from_numpy(vid_u8.astype(np.float32)).mean(dim=-1, keepdim=True).permute(0, 3, 1, 2)
        / 127.5
        - 1.0
    )
    valid = torch.from_numpy((msk_u8 == 0).astype(np.float32)).unsqueeze(1)
    v_th = F.interpolate(valid, size=(16, 16), mode="area")
    g_th = F.interpolate(gray * valid, size=(16, 16), mode="area") / v_th.clamp_min(1e-4)
    g_th = torch.where(v_th > 0.25, g_th, torch.zeros_like(g_th))

    return {
        "num_frames": n_f,
        "height": h,
        "width": w,
        "orig_masks": msk_u8,  # [T, H, W] uint8 (0 or 1)
        "ref_thumbs": g_th.reshape(n_f, -1),  # [T, 256] float32 CPU
        "ref_valid": (v_th.reshape(n_f, -1) > 0.25),  # [T, 256] bool CPU
        "deadzone_accum": np.ones((n_f, h, w), dtype=np.bool_),  # intersected across windows
        "seen_counts": np.zeros((n_f,), dtype=np.int32),
        "max_match_err": 0.0,
    }


def _install_onion_peel_prior_hook(
    propainter,
    chunk_tracker_ref: list[dict[str, object] | None] | None = None,
) -> tuple[object | None, dict[str, int]]:
    """Attach a non-invasive forward hook to ProPainter's InpaintGenerator so:
    1. Valid background pixels and optical-flow-propagated real pixels (`updated_masks == 0`)
       are preserved cleanly without global Transformer sky-bleed contamination;
    2. Dead-zone hole pixels that optical flow could NOT recover (`updated_masks == 1`) are
       filled strictly outward-from-valid-edge via `onion_peel_3x3_inpaint_bchw`;
    3. Optionally records per-frame `deadzone_mask` in `chunk_tracker_ref[0]` so Stage 2
       DiffuEraser can inpaint ONLY the optical-flow dead-zone using the background prompt.
    """
    import numpy as np
    import torch
    import torch.nn.functional as F

    stats: dict[str, int] = {
        "hooked": 0,
        "calls": 0,
        "total_hole_px": 0,
        "flow_filled_px": 0,
        "onion_filled_px": 0,
    }
    gen_model = None
    for attr in ("model", "inpaint_model", "fix_inpaint_model"):
        cand = getattr(propainter, attr, None)
        if isinstance(cand, torch.nn.Module) and hasattr(cand, "img_propagation"):
            gen_model = cand
            break
    if gen_model is None and hasattr(propainter, "__dict__"):
        for cand in propainter.__dict__.values():
            if isinstance(cand, torch.nn.Module) and hasattr(cand, "img_propagation"):
                gen_model = cand
                break
    if gen_model is None:
        return None, stats

    def _forward_hook(_module, inputs, output):
        if not isinstance(output, torch.Tensor) or output.ndim != 4 or len(inputs) < 4:
            return output
        selected_imgs = inputs[0]
        selected_masks = inputs[2]
        selected_update_masks = inputs[3]
        if (
            not isinstance(selected_imgs, torch.Tensor)
            or not isinstance(selected_masks, torch.Tensor)
            or not isinstance(selected_update_masks, torch.Tensor)
            or selected_imgs.ndim != 5
        ):
            return output

        bsz, t_sel, ch, h, w = selected_imgs.shape
        if ch != output.shape[1] or (h, w) != tuple(output.shape[-2:]):
            return output
        if len(inputs) >= 5 and isinstance(inputs[4], int):
            l_t = int(inputs[4])
        else:
            if output.shape[0] % max(bsz, 1) != 0:
                return output
            l_t = output.shape[0] // bsz
        if l_t <= 0 or l_t > t_sel or bsz * l_t != output.shape[0]:
            return output

        loc_imgs = (
            selected_imgs[:, :l_t]
            .reshape(bsz * l_t, ch, h, w)
            .to(device=output.device, dtype=output.dtype)
        )
        loc_masks = (
            selected_masks[:, :l_t]
            .reshape(bsz * l_t, 1, h, w)
            .to(device=output.device, dtype=output.dtype)
        )
        loc_upd = (
            selected_update_masks[:, :l_t]
            .reshape(bsz * l_t, 1, h, w)
            .to(device=output.device, dtype=output.dtype)
        )

        orig_hole = loc_masks > 0.5
        dead_zone = orig_hole & (loc_upd > 0.5)
        flow_filled = orig_hole & (~dead_zone)

        stats["calls"] += 1
        stats["total_hole_px"] += int(orig_hole.sum().item())
        stats["flow_filled_px"] += int(flow_filled.sum().item())
        stats["onion_filled_px"] += int(dead_zone.sum().item())

        # Record frame-aligned dead-zone masks for flow-only Stage 1 -> DiffuEraser Stage 2 handoff
        tracker = chunk_tracker_ref[0] if (chunk_tracker_ref and chunk_tracker_ref[0]) else None
        if tracker is not None and bsz == 1:
            n_ref = int(tracker["num_frames"])
            th_h = int(tracker["height"])
            th_w = int(tracker["width"])
            ref_thumbs = tracker["ref_thumbs"]  # [n_ref, 256]
            ref_valid = tracker["ref_valid"]    # [n_ref, 256]
            dz_accum = tracker["deadzone_accum"]
            seen_cnt = tracker["seen_counts"]

            with torch.no_grad():
                val_f = (~orig_hole).float()
                gray_loc = loc_imgs.float().mean(dim=1, keepdim=True)
                v_th = F.interpolate(val_f, size=(16, 16), mode="area")
                g_th = F.interpolate(gray_loc * val_f, size=(16, 16), mode="area") / v_th.clamp_min(1e-4)
                g_th_cpu = g_th.reshape(l_t, -1).cpu()
                v_th_cpu = (v_th.reshape(l_t, -1).cpu() > 0.25)

                dz_f = dead_zone.float()
                if (h, w) != (th_h, th_w):
                    dz_f = F.interpolate(dz_f, size=(th_h, th_w), mode="nearest")
                dz_np = (dz_f[:, 0].cpu().numpy() > 0.5)

                prev_idx: int | None = None
                for k in range(l_t):
                    shared = ref_valid & v_th_cpu[k : k + 1]  # [n_ref, 256]
                    cnt = shared.float().sum(dim=1).clamp_min(1.0)
                    dists = ((ref_thumbs - g_th_cpu[k : k + 1]).abs() * shared.float()).sum(dim=1) / cnt
                    min_d = float(dists.min().item())
                    if prev_idx is not None and (prev_idx + 1) < n_ref and float(dists[prev_idx + 1].item()) <= min_d + 0.015:
                        best_f = prev_idx + 1
                    else:
                        best_f = int(torch.argmin(dists).item())
                    match_err = float(dists[best_f].item())
                    if match_err > float(tracker["max_match_err"]):
                        tracker["max_match_err"] = match_err
                    # Intersect: if optical flow filled a pixel in any window, keep it flow-filled.
                    if seen_cnt[best_f] == 0:
                        dz_accum[best_f] = dz_np[k]
                    else:
                        dz_accum[best_f] &= dz_np[k]
                    seen_cnt[best_f] += 1
                    prev_idx = best_f

        if not bool(dead_zone.any()):
            # Still preserve pure optical-flow pixels on `orig_hole` without Transformer blur/bleed
            return torch.where(orig_hole.expand_as(output), loc_imgs, output)

        # Grow dead-zone strictly outward from valid original + flow-propagated pixels (`loc_imgs`)
        # so global Transformer sky-bleed cannot contaminate either dead-zone or adjacent flow pixels.
        onion_filled = onion_peel_3x3_inpaint_bchw(
            loc_imgs,
            dead_zone.to(dtype=loc_imgs.dtype),
            horiz_weight=2.0,
            vert_weight=1.0,
            diag_weight=0.5,
        )
        # Keep pure optical-flow-propagated real pixels on `flow_filled` and 3x3 onion-peel
        # pixels on `dead_zone`; keep `output` outside `orig_hole` (unused by ProPainter mask paste).
        return torch.where(orig_hole.expand_as(output), onion_filled, output)

    handle = gen_model.register_forward_hook(_forward_hook)
    stats["hooked"] = 1
    return handle, stats


def _enable_spatial_ff_chunking(unet) -> int:
    """Split the spatial FFN batch, never the motion blocks' H*W batch."""
    count = 0
    for module in unet.modules():
        if type(module).__name__ != "Transformer2DModel":
            continue
        for block in module.transformer_blocks:
            block.set_chunk_feed_forward(chunk_size=1, dim=0)
            count += 1
    if not count:
        raise RuntimeError("FF chunking requested but no spatial Transformer2D blocks found")
    return count


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DiffuEraser chunked inference worker")
    p.add_argument("--diffueraser_root", type=str, required=True)
    p.add_argument("--chunks_manifest", type=str, required=True)
    p.add_argument("--base_model_path", type=str, required=True)
    p.add_argument("--vae_path", type=str, required=True)
    p.add_argument("--diffueraser_path", type=str, required=True)
    p.add_argument("--propainter_model_dir", type=str, required=True)
    p.add_argument("--pcm_weights_dir", type=str, default=None)
    p.add_argument("--ckpt", type=str, default="2-Step")
    p.add_argument("--max_img_size", type=int, default=960)
    p.add_argument("--ff_chunking", action="store_true")
    p.add_argument("--mask_dilation_iter", type=int, default=4)
    p.add_argument("--ref_stride", type=int, default=10)
    p.add_argument("--neighbor_length", type=int, default=10)
    p.add_argument("--subvideo_length", type=int, default=50)
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_blend", action="store_true", default=False)
    p.add_argument("--no_onion_peel_prior", action="store_true", default=False)
    p.add_argument("--no_flow_only_mask", action="store_true", default=False)
    p.add_argument("--prompt", type=str, default=None)
    p.add_argument("--negative_prompt", type=str, default=None)
    p.add_argument("--guidance_scale", type=float, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    de_root = Path(args.diffueraser_root).expanduser().resolve()
    if not de_root.is_dir():
        raise FileNotFoundError(f"DiffuEraser root does not exist: {de_root}")

    if str(de_root) not in sys.path:
        sys.path.insert(0, str(de_root))

    _install_diffusers_compat_shims()

    import torch
    import diffueraser.diffueraser as de_mod
    import propainter.inference as pp_mod

    if hasattr(de_mod, "UNetMotionModel"):
        _patch_unet_motion_peft_mixin(de_mod.UNetMotionModel)
    _install_clean_mask_threshold_wrappers(de_mod, pp_mod)

    chunks = json.loads(Path(args.chunks_manifest).read_text(encoding="utf-8"))
    if not chunks:
        print("[DiffuEraserWorker] Empty chunk manifest; nothing to do.", flush=True)
        return

    device = pp_mod.get_device()
    pcm_dir = Path(args.pcm_weights_dir).expanduser().resolve() if args.pcm_weights_dir else None
    target_cwd, cleanup_cwd = _prepare_pcm_cwd(de_root, pcm_dir)
    orig_cwd = os.getcwd()

    try:
        os.chdir(str(target_cwd))

        # ---------------- Stage 1: ProPainter prior for all chunks ----------------
        print(
            f"[DiffuEraserWorker] Stage 1/2: Loading ProPainter prior from "
            f"{args.propainter_model_dir} (chunks={len(chunks)})...",
            flush=True,
        )
        propainter = pp_mod.Propainter(args.propainter_model_dir, device=device)
        onion_handle = None
        onion_stats: dict[str, int] = {"hooked": 0}
        chunk_tracker_ref: list[dict[str, object] | None] = [None]
        want_flow_only_mask = (not bool(args.no_flow_only_mask)) and (not bool(args.no_onion_peel_prior))
        chunk_deadzone_ready: dict[int, tuple[str, int]] = {}
        if not bool(args.no_onion_peel_prior):
            onion_handle, onion_stats = _install_onion_peel_prior_hook(
                propainter, chunk_tracker_ref=chunk_tracker_ref if want_flow_only_mask else None
            )
            if onion_stats.get("hooked"):
                print(
                    "[DiffuEraserWorker] Installed ProPainter optical-flow-only + 3x3 valid-edge "
                    "onion-peel prior hook.",
                    flush=True,
                )
        for ch in chunks:
            n_f = int(ch["num_frames"])
            vid_len_sec = int(math.ceil(float(n_f) / float(max(1, args.fps)))) + 2
            print(
                f"[DiffuEraserWorker]   Prior chunk {ch['chunk_idx'] + 1}/{len(chunks)} "
                f"({n_f} frames, subvideo={args.subvideo_length})...",
                flush=True,
            )
            if want_flow_only_mask and onion_stats.get("hooked") and ch.get("deadzone_mask_mp4"):
                chunk_tracker_ref[0] = _build_chunk_thumb_tracker(ch["video_mp4"], ch["mask_mp4"])
            else:
                chunk_tracker_ref[0] = None

            propainter.forward(
                ch["video_mp4"],
                ch["mask_mp4"],
                ch["priori_mp4"],
                video_length=vid_len_sec,
                ref_stride=int(args.ref_stride),
                neighbor_length=int(args.neighbor_length),
                subvideo_length=int(args.subvideo_length),
                mask_dilation=int(args.mask_dilation_iter),
                save_fps=int(args.fps),
            )

            tracker = chunk_tracker_ref[0]
            chunk_tracker_ref[0] = None
            if tracker is not None and ch.get("deadzone_mask_mp4"):
                import numpy as np
                import torch.nn.functional as F

                seen_cnt = tracker["seen_counts"]
                max_err = float(tracker["max_match_err"])
                if bool((seen_cnt > 0).all()) and max_err <= 0.08:
                    orig_m = tracker["orig_masks"] > 0  # [T, H, W] bool
                    dz_m = tracker["deadzone_accum"] & orig_m
                    # Dilate dead-zone by 2px strictly inside `orig_m` for smooth flow<->diffusion seam
                    dz_t = torch.from_numpy(dz_m.astype(np.float32)).unsqueeze(1)
                    dz_d = (F.max_pool2d(dz_t, kernel_size=5, stride=1, padding=2) > 0.5)[:, 0].numpy()
                    dz_final = (dz_d & orig_m).astype(np.uint8) * 255
                    dz_px = int((dz_final > 127).sum())
                    orig_px = max(1, int(orig_m.sum()))
                    _write_mask_video_mp4(dz_final, ch["deadzone_mask_mp4"], fps=int(args.fps))
                    chunk_deadzone_ready[int(ch["chunk_idx"])] = (str(ch["deadzone_mask_mp4"]), dz_px)
                    print(
                        f"[DiffuEraserWorker]   Chunk {ch['chunk_idx'] + 1} flow-only handoff ready: "
                        f"flow_filled={100.0 * (1.0 - dz_px / orig_px):.1f}%, "
                        f"diffueraser_deadzone={100.0 * dz_px / orig_px:.1f}% (max_match_err={max_err:.4f}).",
                        flush=True,
                    )
                else:
                    print(
                        f"[DiffuEraserWorker]   Chunk {ch['chunk_idx'] + 1} deadzone alignment check "
                        f"(seen={int((seen_cnt > 0).sum())}/{len(seen_cnt)}, max_err={max_err:.4f}); "
                        f"falling back to full chunk mask.",
                        flush=True,
                    )

            torch.cuda.empty_cache()

        if onion_handle is not None:
            onion_handle.remove()
            tot_h = max(1, int(onion_stats.get("total_hole_px", 0)))
            fl_pct = 100.0 * float(onion_stats.get("flow_filled_px", 0)) / float(tot_h)
            on_pct = 100.0 * float(onion_stats.get("onion_filled_px", 0)) / float(tot_h)
            print(
                f"[DiffuEraserWorker] ProPainter flow-only summary: windows={onion_stats.get('calls', 0)}, "
                f"flow_filled={fl_pct:.1f}%, deadzone_for_diffueraser={on_pct:.1f}%.",
                flush=True,
            )

        del propainter
        gc.collect()
        torch.cuda.empty_cache()

        # ---------------- Stage 2: DiffuEraser diffusion for all chunks ----------------
        # Auto-fallback along ["4-Step", "2-Step"] if requested PCM file is not downloaded.
        eff_ckpt = str(args.ckpt)
        eff_guidance: float | None = (
            float(args.guidance_scale) if args.guidance_scale is not None else None
        )
        eff_prompt = args.prompt.strip() if isinstance(args.prompt, str) and args.prompt.strip() else None
        eff_neg = (
            args.negative_prompt.strip()
            if isinstance(args.negative_prompt, str) and args.negative_prompt.strip()
            else None
        )

        if hasattr(de_mod, "checkpoints") and eff_ckpt in de_mod.checkpoints:
            ckpt_info = de_mod.checkpoints[eff_ckpt]
            ckpt_fname = ckpt_info[0].format("sd15")
            pcm_file = Path("weights/PCM_Weights/sd15") / ckpt_fname
            if not pcm_file.is_file():
                for fb_ckpt in ("4-Step", "2-Step"):
                    if fb_ckpt == eff_ckpt or fb_ckpt not in de_mod.checkpoints:
                        continue
                    fb_file = Path("weights/PCM_Weights/sd15") / de_mod.checkpoints[fb_ckpt][0].format("sd15")
                    if fb_file.is_file():
                        print(
                            f"[DiffuEraserWorker] [WARN] Requested ckpt '{eff_ckpt}' ({ckpt_fname}) not found "
                            f"in weights/PCM_Weights/sd15/; falling back cleanly to '{fb_ckpt}'.",
                            flush=True,
                        )
                        eff_ckpt = fb_ckpt
                        ckpt_info = de_mod.checkpoints[eff_ckpt]
                        break
            if eff_guidance is None:
                is_normal_cfg = "normal" in eff_ckpt.lower() or (
                    len(ckpt_info) >= 3 and float(ckpt_info[2]) > 2.0
                )
                if is_normal_cfg:
                    # Cap video CFG at 3.5 by default for crisp background texture without temporal flicker.
                    eff_guidance = 3.5
                elif eff_prompt is not None and "4-step" in eff_ckpt.lower():
                    # Gentle small-CFG (1.5) lets the BLIP-2 background prompt guide 4-Step smallcfg safely.
                    eff_guidance = 1.5
                else:
                    eff_guidance = 0.0

        print(
            f"[DiffuEraserWorker] Stage 2/2: Loading DiffuEraser (ckpt={eff_ckpt}, "
            f"guidance={eff_guidance}, max_img_size={args.max_img_size}, "
            f"mask_dilation={args.mask_dilation_iter}, blended={not bool(args.no_blend)}, "
            f"flow_only_chunks={len(chunk_deadzone_ready)}/{len(chunks)})...",
            flush=True,
        )
        if eff_prompt:
            print(f"[DiffuEraserWorker]   Background prompt : {eff_prompt}", flush=True)
        if eff_neg and eff_guidance is not None and eff_guidance > 1.0:
            print(f"[DiffuEraserWorker]   Negative prompt   : {eff_neg}", flush=True)

        video_inpainting_sd = de_mod.DiffuEraser(
            device,
            args.base_model_path,
            args.vae_path,
            args.diffueraser_path,
            ckpt=eff_ckpt,
        )
        if args.ff_chunking:
            n_blocks = _enable_spatial_ff_chunking(video_inpainting_sd.unet_main)
            print(f"[DiffuEraserWorker] Spatial FF chunking: {n_blocks} blocks, size=1, dim=0", flush=True)
        prompt_proxy = _install_diffueraser_prompt_proxy(
            video_inpainting_sd,
            prompt=eff_prompt,
            negative_prompt=eff_neg,
            guidance_scale=eff_guidance,
        )
        for ch in chunks:
            ch_id = int(ch["chunk_idx"])
            n_f = int(ch["num_frames"])
            vid_len_sec = int(math.ceil(float(n_f) / float(max(1, args.fps)))) + 2

            in_vid_mp4 = ch["video_mp4"]
            in_msk_mp4 = ch["mask_mp4"]
            if ch_id in chunk_deadzone_ready:
                dz_mp4, dz_px = chunk_deadzone_ready[ch_id]
                if dz_px == 0:
                    print(
                        f"[DiffuEraserWorker]   Diffusion chunk {ch_id + 1}/{len(chunks)}: "
                        f"100% filled by ProPainter optical flow; copying prior directly.",
                        flush=True,
                    )
                    shutil.copy2(ch["priori_mp4"], ch["output_mp4"])
                    continue
                # Use a separate copy of ProPainter's optical-flow-filled video as context so
                # upstream's `os.remove(priori)` never touches `validation_image`, and diffuse ONLY dead-zone!
                flow_vid_mp4 = str(Path(ch["priori_mp4"]).with_name("flow_prior_video.mp4"))
                shutil.copy2(ch["priori_mp4"], flow_vid_mp4)
                in_vid_mp4 = flow_vid_mp4
                in_msk_mp4 = dz_mp4

            print(
                f"[DiffuEraserWorker]   Diffusion chunk {ch_id + 1}/{len(chunks)} "
                f"({n_f} frames, max_img_size={args.max_img_size}, "
                f"mask={'deadzone' if ch_id in chunk_deadzone_ready else 'full'})...",
                flush=True,
            )
            if args.ff_chunking:
                torch.cuda.reset_peak_memory_stats()
            video_inpainting_sd.forward(
                in_vid_mp4,
                in_msk_mp4,
                ch["priori_mp4"],
                ch["output_mp4"],
                max_img_size=int(args.max_img_size),
                video_length=vid_len_sec,
                mask_dilation_iter=int(args.mask_dilation_iter),
                seed=int(args.seed) + ch_id,
                guidance_scale=eff_guidance,
                blended=not bool(args.no_blend),
            )
            if args.ff_chunking:
                print(f"[DiffuEraserWorker] Diffusion chunk {ch_id + 1} peak allocated "
                      f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
            torch.cuda.empty_cache()

        if prompt_proxy is not None and prompt_proxy.call_count > 0:
            print(
                f"[DiffuEraserWorker] Prompt proxy injected into {prompt_proxy.call_count} "
                f"pipeline call(s) (guidance={prompt_proxy.last_kwargs.get('guidance_scale')}).",
                flush=True,
            )

        del video_inpainting_sd
        gc.collect()
        torch.cuda.empty_cache()
        print("[DiffuEraserWorker] All chunks finished successfully.", flush=True)
    finally:
        os.chdir(orig_cwd)
        if cleanup_cwd is not None and cleanup_cwd.is_dir():
            shutil.rmtree(cleanup_cwd, ignore_errors=True)


if __name__ == "__main__":
    main()
