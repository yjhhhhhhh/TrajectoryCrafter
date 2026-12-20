#!/usr/bin/env python3
"""Isolated Grounded-SAM-2 continuous-ID video segmentation worker.

Designed to run cleanly inside the `trajcrafter` conda environment (requiring only
`hydra-core` and `iopath` on top of existing PyTorch + transformers==4.47) OR inside
a dedicated Grounded-SAM-2 conda environment, without requiring `supervision` or
compiled GroundingDINO CUDA extensions.

Outputs:
  <output_dir>/mask_data/mask_<stem>.npy   (2D uint16 array: 0=bg, >0=continuous instance ID)
  <output_dir>/worker_meta.json            (model/checkpoint/prompt diagnostics)
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image


# Ordered from highest quality to fastest; automatically matched to its Hydra config.
_SAM2_CHECKPOINT_CANDIDATES: list[tuple[str, str]] = [
    ("sam2.1_hiera_large.pt", "configs/sam2.1/sam2.1_hiera_l.yaml"),
    ("sam2.1_hiera_base_plus.pt", "configs/sam2.1/sam2.1_hiera_b+.yaml"),
    ("sam2.1_hiera_small.pt", "configs/sam2.1/sam2.1_hiera_s.yaml"),
    ("sam2.1_hiera_tiny.pt", "configs/sam2.1/sam2.1_hiera_t.yaml"),
    ("sam2_hiera_large.pt", "sam2_hiera_l.yaml"),
    ("sam2_hiera_base_plus.pt", "sam2_hiera_b+.yaml"),
    ("sam2_hiera_small.pt", "sam2_hiera_s.yaml"),
    ("sam2_hiera_tiny.pt", "sam2_hiera_t.yaml"),
]


def normalize_gdino_prompt(prompt: str) -> str:
    """Normalize text prompt to GroundingDINO's required lowercase dot-delimited format."""
    raw = str(prompt or "").strip().lower()
    if not raw:
        return "person."
    # Split on '.' or ',' or ';' and re-join with '. '
    parts: list[str] = []
    for token in raw.replace(",", ".").replace(";", ".").split("."):
        tok = token.strip()
        if tok:
            parts.append(tok)
    if not parts:
        return "person."
    return ". ".join(parts) + "."


def discover_sam2_checkpoint_and_config(
    gsam2_root: Path,
    explicit_checkpoint: str | None = None,
    explicit_config: str | None = None,
    extra_ckpt_dirs: list[Path] | None = None,
) -> tuple[Path, str]:
    """Locate a SAM2 checkpoint and its corresponding Hydra config under `gsam2_root`
    or external checkpoint directories (e.g. `<DATA_ROOT>/checkpoints/Grounded-SAM-2`)."""
    if explicit_checkpoint:
        ckpt = Path(explicit_checkpoint).expanduser()
        if not ckpt.is_absolute():
            ckpt = gsam2_root / ckpt
        ckpt = ckpt.resolve()
        if not ckpt.is_file():
            raise FileNotFoundError(f"SAM2 checkpoint not found: {ckpt}")
        if explicit_config:
            return ckpt, explicit_config
        name_lower = ckpt.name.lower()
        for fname, cfg_rel in _SAM2_CHECKPOINT_CANDIDATES:
            if name_lower == fname.lower():
                return ckpt, cfg_rel
        raise ValueError(
            f"Could not infer --sam2_config from checkpoint name {ckpt.name!r}; "
            "please pass --sam2_config explicitly."
        )

    search_dirs: list[Path] = []
    if extra_ckpt_dirs:
        for d in extra_ckpt_dirs:
            search_dirs.append(Path(d))
            search_dirs.append(Path(d) / "checkpoints")
    search_dirs.extend(
        [
            gsam2_root / "checkpoints",
            gsam2_root,
            gsam2_root.parent / "checkpoints" / "Grounded-SAM-2",
            gsam2_root.parent / "checkpoints",
        ]
    )
    for fname, cfg_rel in _SAM2_CHECKPOINT_CANDIDATES:
        for base in search_dirs:
            cand = base / fname
            if cand.is_file():
                return cand.resolve(), (explicit_config or cfg_rel)

    searched = ", ".join(str(d) for d in search_dirs)
    raise FileNotFoundError(
        f"No SAM2 checkpoint (*.pt) found under [{searched}]. "
        "Download e.g. sam2.1_hiera_base_plus.pt into "
        f"{gsam2_root / 'checkpoints'} or pass --sam2_checkpoint."
    )


def discover_local_grounding_dino_hf_dir(
    model_id: str,
    gsam2_root: Path,
    extra_ckpt_dirs: list[Path] | None = None,
) -> Path | None:
    """Detect a local HuggingFace-format GroundingDINO directory (config.json + weights)."""
    def _is_hf_dir(d: Path) -> bool:
        return (
            d.is_dir()
            and (d / "config.json").is_file()
            and ((d / "model.safetensors").is_file() or (d / "pytorch_model.bin").is_file())
        )

    cand_explicit = Path(model_id).expanduser()
    if _is_hf_dir(cand_explicit):
        return cand_explicit.resolve()

    bases: list[Path] = []
    if extra_ckpt_dirs:
        bases.extend(Path(d) for d in extra_ckpt_dirs)
    bases.extend(
        [
            gsam2_root.parent / "checkpoints" / "Grounded-SAM-2",
            gsam2_root / "checkpoints",
            gsam2_root / "gdino_checkpoints",
            gsam2_root,
        ]
    )
    subdirs = ("grounding-dino-tiny", "grounding-dino-base", "IDEA-Research/grounding-dino-tiny", "")
    for base in bases:
        for sub in subdirs:
            cand = (base / sub) if sub else base
            if _is_hf_dir(cand):
                return cand.resolve()
    return None


def _list_jpg_frames(video_dir: Path) -> list[Path]:
    exts = {".jpg", ".jpeg"}
    files = sorted(p for p in video_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
    if not files:
        raise FileNotFoundError(f"No .jpg/.jpeg frames found in {video_dir}")
    return files


class _HFGroundingDINODetector:
    """Zero-C++-extension GroundingDINO detector backed by HuggingFace `transformers`."""

    def __init__(self, model_id: str, device: str, *, local_files_only: bool = False) -> None:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.device = device
        self.model_id = model_id
        self.processor = AutoProcessor.from_pretrained(model_id, local_files_only=local_files_only)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            model_id, local_files_only=local_files_only
        ).to(device)
        self.model.eval()

        # transformers changed `box_threshold` -> `threshold` in v4.46+
        sig = inspect.signature(self.processor.post_process_grounded_object_detection)
        self._box_kwarg = "threshold" if "threshold" in sig.parameters else "box_threshold"

    @torch.inference_mode()
    def detect(
        self,
        image_pil: Image.Image,
        prompt: str,
        box_threshold: float,
        text_threshold: float,
    ) -> np.ndarray:
        """Return boxes [K, 4] in XYXY pixel coordinates (float32)."""
        inputs = self.processor(images=image_pil, text=prompt, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        kwargs: dict[str, Any] = {
            self._box_kwarg: float(box_threshold),
            "text_threshold": float(text_threshold),
            "target_sizes": [image_pil.size[::-1]],
        }
        results = self.processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, **kwargs
        )
        if not results:
            return np.zeros((0, 4), dtype=np.float32)
        boxes = results[0].get("boxes")
        if boxes is None or len(boxes) == 0:
            return np.zeros((0, 4), dtype=np.float32)
        return boxes.detach().cpu().numpy().astype(np.float32)


class _LocalGroundingDINODetector:
    """Fallback detector using local Grounded-SAM-2 `grounding_dino` + `.pth` checkpoints."""

    def __init__(
        self,
        gsam2_root: Path,
        device: str,
        extra_ckpt_dirs: list[Path] | None = None,
    ) -> None:
        from grounding_dino.groundingdino.util.inference import load_model, predict
        import torchvision.transforms as T

        pairs = [
            (
                gsam2_root / "grounding_dino/groundingdino/config/GroundingDINO_SwinT_OGC.py",
                "groundingdino_swint_ogc.pth",
            ),
            (
                gsam2_root / "grounding_dino/groundingdino/config/GroundingDINO_SwinB_cfg.py",
                "groundingdino_swinb_cogcoor.pth",
            ),
        ]
        ckpt_dirs: list[Path] = []
        if extra_ckpt_dirs:
            ckpt_dirs.extend(Path(d) for d in extra_ckpt_dirs)
        ckpt_dirs.extend(
            [
                gsam2_root / "gdino_checkpoints",
                gsam2_root / "checkpoints",
                gsam2_root.parent / "checkpoints" / "Grounded-SAM-2",
            ]
        )
        selected: tuple[Path, Path] | None = None
        for cfg_p, ckpt_name in pairs:
            if not cfg_p.is_file():
                continue
            for cdir in ckpt_dirs:
                ckpt_p = cdir / ckpt_name
                if ckpt_p.is_file():
                    selected = (cfg_p, ckpt_p)
                    break
            if selected is not None:
                break
        if selected is None:
            searched = ", ".join(str(d) for d in ckpt_dirs)
            raise FileNotFoundError(
                f"No local GroundingDINO .pth checkpoint found under [{searched}]"
            )

        self.device = device
        self.model_id = str(selected[1])
        self._predict = predict
        self.model = load_model(str(selected[0]), str(selected[1]), device=device)
        self.transform = T.Compose(
            [
                T.Resize(800, max_size=1333),
                T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    @torch.inference_mode()
    def detect(
        self,
        image_pil: Image.Image,
        prompt: str,
        box_threshold: float,
        text_threshold: float,
    ) -> np.ndarray:
        w, h = image_pil.size
        img_t = self.transform(image_pil)
        boxes_cxcywh, _, _ = self._predict(
            model=self.model,
            image=img_t,
            caption=prompt,
            box_threshold=float(box_threshold),
            text_threshold=float(text_threshold),
            device=self.device,
        )
        if boxes_cxcywh is None or len(boxes_cxcywh) == 0:
            return np.zeros((0, 4), dtype=np.float32)
        b = boxes_cxcywh.detach().cpu().numpy().astype(np.float32)
        cx, cy, bw, bh = b[:, 0] * w, b[:, 1] * h, b[:, 2] * w, b[:, 3] * h
        xyxy = np.stack([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], axis=1)
        xyxy[:, 0::2] = np.clip(xyxy[:, 0::2], 0.0, float(w))
        xyxy[:, 1::2] = np.clip(xyxy[:, 1::2], 0.0, float(h))
        return xyxy


def _build_detector(
    model_id: str,
    gsam2_root: Path,
    device: str,
    extra_ckpt_dirs: list[Path] | None = None,
):
    local_hf_dir = discover_local_grounding_dino_hf_dir(
        model_id, gsam2_root, extra_ckpt_dirs=extra_ckpt_dirs
    )
    if local_hf_dir is not None:
        print(f"==> [Grounded-SAM-2] Using local HF GroundingDINO: {local_hf_dir}", flush=True)
        return _HFGroundingDINODetector(
            model_id=str(local_hf_dir), device=device, local_files_only=True
        )

    hf_err: Exception | None = None
    try:
        return _HFGroundingDINODetector(model_id=model_id, device=device)
    except Exception as exc:
        hf_err = exc
        print(
            f"[WARN] HF GroundingDINO ({model_id}) failed ({exc}); "
            "attempting local GroundingDINO fallback...",
            flush=True,
        )
    try:
        return _LocalGroundingDINODetector(
            gsam2_root=gsam2_root, device=device, extra_ckpt_dirs=extra_ckpt_dirs
        )
    except Exception as local_exc:
        raise RuntimeError(
            f"Failed to load GroundingDINO via HuggingFace ({hf_err}) "
            f"and local fallback ({local_exc})."
        ) from local_exc


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.logical_and(a, b).sum())
    if inter == 0:
        return 0.0
    union = int(np.logical_or(a, b).sum())
    return float(inter) / float(max(union, 1))


def _match_and_register_objects(
    prev_masks: dict[int, np.ndarray],
    new_masks: list[np.ndarray],
    next_obj_id: int,
    iou_threshold: float = 0.45,
) -> tuple[dict[int, np.ndarray], int]:
    """Merge newly detected masks with previously tracked masks while preserving object IDs."""
    active: dict[int, np.ndarray] = {}
    matched_prev_ids: set[int] = set()

    for mask in new_masks:
        if not bool(mask.any()):
            continue
        best_id: int | None = None
        best_iou = 0.0
        for pid, pmask in prev_masks.items():
            if pid in matched_prev_ids:
                continue
            iou = _mask_iou(mask, pmask)
            if iou > best_iou:
                best_iou = iou
                best_id = pid
        if best_id is not None and best_iou >= iou_threshold:
            active[best_id] = mask
            matched_prev_ids.add(best_id)
        else:
            # Check if this detection heavily overlaps an already-assigned active object (duplicate box)
            dup = any(_mask_iou(mask, amask) >= 0.75 for amask in active.values())
            if not dup:
                active[next_obj_id] = mask
                next_obj_id += 1

    # Retain recently-tracked objects that GroundingDINO transiently missed on this keyframe
    # (as long as they did not collapse to empty or fully overlap an already-matched detection).
    for pid, pmask in prev_masks.items():
        if pid in matched_prev_ids or not bool(pmask.any()):
            continue
        overlapped = any(_mask_iou(pmask, amask) >= 0.5 for amask in active.values())
        if not overlapped:
            active[pid] = pmask

    return active, next_obj_id


def _compose_id_map(obj_masks: dict[int, np.ndarray], h: int, w: int) -> np.ndarray:
    """Combine per-object boolean masks into a 2D uint16 instance ID map (smaller objects on top)."""
    out = np.zeros((h, w), dtype=np.uint16)
    if not obj_masks:
        return out
    # Paint larger masks first so smaller/foreground objects are not occluded by background masks
    ordered = sorted(obj_masks.items(), key=lambda kv: int(kv[1].sum()), reverse=True)
    for oid, m in ordered:
        out[m] = np.uint16(min(int(oid), 65535))
    return out


def run_worker(args: argparse.Namespace) -> None:
    gsam2_root = Path(args.gsam2_root).expanduser().resolve()
    if not gsam2_root.is_dir():
        raise FileNotFoundError(f"Grounded-SAM-2 root directory not found: {gsam2_root}")

    # Allow importing `sam2` directly from the Grounded-SAM-2 checkout even without `pip install -e .`
    if str(gsam2_root) not in sys.path:
        sys.path.insert(0, str(gsam2_root))
    os.chdir(gsam2_root)

    try:
        import hydra  # noqa: F401
        import iopath  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            f"Missing dependency required by SAM2: {exc}. "
            "Install safely in your active env without touching PyTorch/transformers:\n"
            "  pip install hydra-core iopath"
        ) from exc

    from sam2.build_sam import build_sam2, build_sam2_video_predictor
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    video_dir = Path(args.video_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    mask_data_dir = output_dir / "mask_data"
    shutil.rmtree(output_dir, ignore_errors=True)
    mask_data_dir.mkdir(parents=True, exist_ok=True)

    frame_paths = _list_jpg_frames(video_dir)
    n_frames = len(frame_paths)
    with Image.open(frame_paths[0]) as im0:
        w, h = im0.size

    extra_ckpt_dirs = (
        [Path(args.ckpt_dir).expanduser().resolve()] if args.ckpt_dir else None
    )
    prompt = normalize_gdino_prompt(args.text)
    ckpt_path, sam2_cfg = discover_sam2_checkpoint_and_config(
        gsam2_root,
        explicit_checkpoint=args.sam2_checkpoint,
        explicit_config=args.sam2_config,
        extra_ckpt_dirs=extra_ckpt_dirs,
    )
    device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"

    print(
        f"==> [Grounded-SAM-2] frames={n_frames} ({w}x{h}), prompt={prompt!r}, "
        f"step={args.step}, ckpt={ckpt_path.name}, cfg={sam2_cfg}, device={device}",
        flush=True,
    )

    detector = _build_detector(
        args.grounding_model_id, gsam2_root, device, extra_ckpt_dirs=extra_ckpt_dirs
    )
    video_predictor = build_sam2_video_predictor(sam2_cfg, str(ckpt_path), device=device)
    sam2_image_model = build_sam2(sam2_cfg, str(ckpt_path), device=device)
    image_predictor = SAM2ImagePredictor(sam2_image_model)

    init_sig = inspect.signature(video_predictor.init_state)
    init_kwargs: dict[str, Any] = {"video_path": str(video_dir)}
    if "offload_video_to_cpu" in init_sig.parameters:
        init_kwargs["offload_video_to_cpu"] = True
    if "async_loading_frames" in init_sig.parameters:
        init_kwargs["async_loading_frames"] = False
    inference_state = video_predictor.init_state(**init_kwargs)

    use_amp = device.startswith("cuda")
    amp_dtype = (
        torch.bfloat16
        if (use_amp and torch.cuda.is_bf16_supported())
        else torch.float16
    )

    step = max(1, int(args.step))
    min_box_area = float(args.min_box_area_ratio) * float(w * h)
    frame_masks: list[dict[int, np.ndarray]] = [{} for _ in range(n_frames)]
    next_obj_id = 1
    total_detections = 0

    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=amp_dtype)
        if use_amp
        else torch.no_grad()
    )
    with torch.inference_mode(), amp_ctx:
        for start_idx in range(0, n_frames, step):
            end_idx = min(n_frames - 1, start_idx + step)
            with Image.open(frame_paths[start_idx]) as im_pil:
                img_rgb = im_pil.convert("RGB")
                boxes = detector.detect(
                    img_rgb,
                    prompt=prompt,
                    box_threshold=args.box_threshold,
                    text_threshold=args.text_threshold,
                )
                if len(boxes) > 0 and min_box_area > 0.0:
                    areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(
                        0.0, boxes[:, 3] - boxes[:, 1]
                    )
                    boxes = boxes[areas >= min_box_area]

                new_masks: list[np.ndarray] = []
                if len(boxes) > 0:
                    total_detections += len(boxes)
                    image_predictor.set_image(np.asarray(img_rgb))
                    masks_pred, _, _ = image_predictor.predict(
                        point_coords=None,
                        point_labels=None,
                        box=boxes,
                        multimask_output=False,
                    )
                    if masks_pred.ndim == 2:
                        masks_pred = masks_pred[None, :, :]
                    elif masks_pred.ndim == 4:
                        masks_pred = masks_pred.squeeze(1)
                    for m in masks_pred:
                        m_bool = np.asarray(m) > 0.0
                        if m_bool.shape == (h, w) and bool(m_bool.any()):
                            new_masks.append(m_bool)

            prev_at_start = frame_masks[start_idx]
            active_objs, next_obj_id = _match_and_register_objects(
                prev_at_start,
                new_masks,
                next_obj_id=next_obj_id,
                iou_threshold=float(args.iou_threshold),
            )

            print(
                f"    [Grounded-SAM-2] window [{start_idx}..{end_idx}]/{n_frames - 1}: "
                f"detected={len(new_masks)}, active_tracks={len(active_objs)}",
                flush=True,
            )

            if not active_objs:
                continue

            frame_masks[start_idx] = dict(active_objs)
            if start_idx >= n_frames - 1:
                continue

            video_predictor.reset_state(inference_state)
            for obj_id, mask_bool in active_objs.items():
                video_predictor.add_new_mask(
                    inference_state=inference_state,
                    frame_idx=start_idx,
                    obj_id=int(obj_id),
                    mask=mask_bool.astype(np.uint8),
                )

            track_len = min(step, n_frames - 1 - start_idx)
            for out_frame_idx, out_obj_ids, out_mask_logits in video_predictor.propagate_in_video(
                inference_state,
                start_frame_idx=start_idx,
                max_frame_num_to_track=track_len,
            ):
                if out_frame_idx < 0 or out_frame_idx >= n_frames:
                    continue
                cur: dict[int, np.ndarray] = {}
                for k, out_oid in enumerate(out_obj_ids):
                    m_bool = (out_mask_logits[k] > 0.0).detach().cpu().numpy()
                    if m_bool.ndim == 3:
                        m_bool = m_bool[0]
                    if bool(m_bool.any()):
                        cur[int(out_oid)] = m_bool
                frame_masks[out_frame_idx] = cur

    fg_frames = 0
    fg_ratios: list[float] = []
    for idx, fpath in enumerate(frame_paths):
        id_map = _compose_id_map(frame_masks[idx], h=h, w=w)
        ratio = float((id_map > 0).mean())
        fg_ratios.append(ratio)
        if ratio > 0.0:
            fg_frames += 1
        np.save(mask_data_dir / f"mask_{fpath.stem}.npy", id_map)

    meta = {
        "schema": "trajectorycrafter_gsam2_worker_v1",
        "num_frames": n_frames,
        "resolution": [w, h],
        "prompt": prompt,
        "step": step,
        "box_threshold": float(args.box_threshold),
        "text_threshold": float(args.text_threshold),
        "sam2_checkpoint": str(ckpt_path),
        "sam2_config": sam2_cfg,
        "grounding_model_id": getattr(detector, "model_id", args.grounding_model_id),
        "unique_object_ids": next_obj_id - 1,
        "total_keyframe_detections": total_detections,
        "frames_with_foreground": fg_frames,
        "mean_foreground_ratio": float(np.mean(fg_ratios)) if fg_ratios else 0.0,
    }
    (output_dir / "worker_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"==> [Grounded-SAM-2] Done: {fg_frames}/{n_frames} frames have foreground "
        f"(mean area={meta['mean_foreground_ratio']*100:.2f}%, tracks={meta['unique_object_ids']}).",
        flush=True,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Grounded-SAM-2 continuous-ID video mask worker")
    p.add_argument("--gsam2_root", type=str, required=True)
    p.add_argument("--video_dir", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--text", type=str, default="person.")
    p.add_argument("--step", type=int, default=20)
    p.add_argument("--box_threshold", type=float, default=0.35)
    p.add_argument("--text_threshold", type=float, default=0.25)
    p.add_argument("--iou_threshold", type=float, default=0.45)
    p.add_argument("--min_box_area_ratio", type=float, default=0.0005)
    p.add_argument("--sam2_checkpoint", type=str, default=None)
    p.add_argument("--sam2_config", type=str, default=None)
    p.add_argument("--ckpt_dir", type=str, default=None)
    p.add_argument("--grounding_model_id", type=str, default="IDEA-Research/grounding-dino-tiny")
    p.add_argument("--device", type=str, default="cuda")
    return p


if __name__ == "__main__":
    run_worker(build_parser().parse_args())
