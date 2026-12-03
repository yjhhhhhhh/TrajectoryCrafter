from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

log = logging.getLogger(__name__)


def extract_frames(
    video_path: str | Path,
    out_dir: str | Path,
    fps: float | None = None,
    stride: int = 1,
    max_frames: int | None = None,
    ext: str = "jpg",
) -> list[Path]:
    """Extract video frames to zero-padded image files (high-quality JPG by default to save disk).

    Uses ffmpeg when available and no custom stride/max_frames filtering is needed;
    otherwise falls back to OpenCV VideoCapture so it works even without ffmpeg.
    """
    video_path = Path(video_path)
    out_dir = Path(out_dir)
    if not video_path.is_file():
        raise FileNotFoundError(f"Input video not found: {video_path}")

    ext = ext.lstrip(".").lower()
    if ext not in {"jpg", "jpeg", "png"}:
        raise ValueError(f"Unsupported frame format ext={ext!r}; use 'jpg' or 'png'.")

    out_dir.mkdir(parents=True, exist_ok=True)
    for pattern in ("*.png", "*.jpg", "*.jpeg"):
        for old in out_dir.glob(pattern):
            old.unlink()

    use_ffmpeg = (
        shutil.which("ffmpeg") is not None
        and int(stride) == 1
        and max_frames is None
    )
    if use_ffmpeg:
        vf: list[str] = []
        if fps is not None and fps > 0:
            vf = ["-vf", f"fps={fps}"]
        quality_opts = ["-q:v", "2"] if ext in {"jpg", "jpeg"} else []
        base_cmd = ["ffmpeg", "-y", "-i", str(video_path), *vf]
        out_pattern = str(out_dir / f"%06d.{ext}")

        # FFmpeg 5.1+ replaced `-vsync 0` with `-fps_mode passthrough`, and FFmpeg 8+/9+ removed `-vsync`.
        # Try `-fps_mode passthrough` first, falling back to `-vsync 0` for older FFmpeg (< 5.1).
        attempts = [
            [*base_cmd, "-fps_mode", "passthrough", *quality_opts, out_pattern],
            [*base_cmd, "-vsync", "0", *quality_opts, out_pattern],
        ]
        last_cmd = attempts[0]
        last_proc: subprocess.CompletedProcess[str] | None = None
        for idx_try, cmd in enumerate(attempts):
            last_cmd = cmd
            log.info("Running: %s", " ".join(cmd))
            proc = subprocess.run(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            )
            last_proc = proc
            if proc.returncode == 0:
                saved_ff = sorted(out_dir.glob(f"*.{ext}"))
                if not saved_ff:
                    raise RuntimeError(
                        f"ffmpeg succeeded but extracted 0 frames from {video_path}"
                    )
                return saved_ff
            if idx_try == 0 and "fps_mode" in (proc.stdout or ""):
                log.warning(
                    "ffmpeg does not support -fps_mode; retrying with legacy -vsync 0"
                )
                continue
            break

        assert last_proc is not None
        raise RuntimeError(
            f"ffmpeg failed ({last_proc.returncode}):\n{' '.join(last_cmd)}\n{last_proc.stdout}"
        )

    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video via OpenCV: {video_path}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    step = max(1, int(stride))
    if fps is not None and fps > 0 and src_fps > 0:
        step = max(1, int(round(src_fps / float(fps))))

    imwrite_params = [int(cv2.IMWRITE_JPEG_QUALITY), 95] if ext in {"jpg", "jpeg"} else []
    saved: list[Path] = []
    idx = 0
    out_idx = 1
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                dst = out_dir / f"{out_idx:06d}.{ext}"
                cv2.imwrite(str(dst), frame, imwrite_params)
                saved.append(dst)
                out_idx += 1
                if max_frames is not None and len(saved) >= int(max_frames):
                    break
            idx += 1
    finally:
        cap.release()

    if not saved:
        raise RuntimeError(f"No frames extracted from {video_path}")
    log.info("Extracted %d frames (.%s) to %s", len(saved), ext, out_dir)
    return saved
