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


def _install_onion_peel_prior_hook(propainter) -> tuple[object | None, dict[str, int]]:
    """Attach a non-invasive forward hook to ProPainter's InpaintGenerator so:
    1. Valid background pixels and optical-flow-propagated real pixels (`updated_masks == 0`)
       are preserved cleanly without global Transformer sky-bleed contamination;
    2. Dead-zone hole pixels that optical flow could NOT recover (`updated_masks == 1`) are
       filled strictly outward-from-valid-edge via `onion_peel_3x3_inpaint_bchw`.
    """
    import torch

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

        if not bool(dead_zone.any()):
            return output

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
    p.add_argument("--mask_dilation_iter", type=int, default=4)
    p.add_argument("--ref_stride", type=int, default=10)
    p.add_argument("--neighbor_length", type=int, default=10)
    p.add_argument("--subvideo_length", type=int, default=50)
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_blend", action="store_true", default=False)
    p.add_argument("--no_onion_peel_prior", action="store_true", default=False)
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
        if not bool(args.no_onion_peel_prior):
            onion_handle, onion_stats = _install_onion_peel_prior_hook(propainter)
            if onion_stats.get("hooked"):
                print(
                    "[DiffuEraserWorker] Installed 3x3 valid-edge onion-peel prior hook for "
                    "optical-flow dead-zone holes.",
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
            torch.cuda.empty_cache()

        if onion_handle is not None:
            onion_handle.remove()
            tot_h = max(1, int(onion_stats.get("total_hole_px", 0)))
            fl_pct = 100.0 * float(onion_stats.get("flow_filled_px", 0)) / float(tot_h)
            on_pct = 100.0 * float(onion_stats.get("onion_filled_px", 0)) / float(tot_h)
            print(
                f"[DiffuEraserWorker] 3x3 onion-peel prior summary: windows={onion_stats.get('calls', 0)}, "
                f"flow_filled={fl_pct:.1f}%, onion_peel_deadzone={on_pct:.1f}%.",
                flush=True,
            )

        del propainter
        gc.collect()
        torch.cuda.empty_cache()

        # ---------------- Stage 2: DiffuEraser diffusion for all chunks ----------------
        # Auto-fallback along ["4-Step", "2-Step"] if requested PCM file is not downloaded.
        eff_ckpt = str(args.ckpt)
        eff_guidance: float | None = None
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
            # Respect non-zero guidance_scale for "Normal CFG ..." presets (upstream hardcodes 0 in __init__).
            if len(ckpt_info) >= 3 and float(ckpt_info[2]) > 0.0:
                eff_guidance = float(ckpt_info[2])

        print(
            f"[DiffuEraserWorker] Stage 2/2: Loading DiffuEraser (ckpt={eff_ckpt}, "
            f"guidance={eff_guidance}, max_img_size={args.max_img_size}, "
            f"mask_dilation={args.mask_dilation_iter}, blended={not bool(args.no_blend)})...",
            flush=True,
        )
        video_inpainting_sd = de_mod.DiffuEraser(
            device,
            args.base_model_path,
            args.vae_path,
            args.diffueraser_path,
            ckpt=eff_ckpt,
        )
        for ch in chunks:
            n_f = int(ch["num_frames"])
            vid_len_sec = int(math.ceil(float(n_f) / float(max(1, args.fps)))) + 2
            print(
                f"[DiffuEraserWorker]   Diffusion chunk {ch['chunk_idx'] + 1}/{len(chunks)} "
                f"({n_f} frames, max_img_size={args.max_img_size})...",
                flush=True,
            )
            video_inpainting_sd.forward(
                ch["video_mp4"],
                ch["mask_mp4"],
                ch["priori_mp4"],
                ch["output_mp4"],
                max_img_size=int(args.max_img_size),
                video_length=vid_len_sec,
                mask_dilation_iter=int(args.mask_dilation_iter),
                seed=int(args.seed) + int(ch["chunk_idx"]),
                guidance_scale=eff_guidance,
                blended=not bool(args.no_blend),
            )
            torch.cuda.empty_cache()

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
