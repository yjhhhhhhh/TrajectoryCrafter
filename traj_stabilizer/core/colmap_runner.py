from __future__ import annotations

import logging
import os
import shutil
import struct
import subprocess
import sys
from collections import deque
from pathlib import Path

log = logging.getLogger(__name__)


def _resolve_executable(name: str) -> str | None:
    env_keys = (
        ("TRAJ_STAB_GLOMAP_BIN_DIR", "TRAJ_STAB_COLMAP_BIN_DIR")
        if name == "glomap"
        else ("TRAJ_STAB_COLMAP_BIN_DIR", "TRAJ_STAB_GLOMAP_BIN_DIR")
    )
    for key in env_keys:
        bin_dir = os.environ.get(key)
        if bin_dir:
            candidate = Path(bin_dir) / name
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate)
    return shutil.which(name)


class SfMError(RuntimeError):
    """Raised when COLMAP / GLOMAP fails."""


def _run(cmd: list[str], *, stream_output: bool = True) -> str:
    log.info("Running: %s", " ".join(cmd))
    if not stream_output:
        proc = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
        )
        if proc.returncode != 0:
            raise SfMError(
                f"SfM command failed ({proc.returncode}):\n{' '.join(cmd)}\n{proc.stdout}"
            )
        return proc.stdout

    sys.stdout.flush()
    sys.stderr.flush()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        errors="replace",
    )
    all_lines: list[str] = []
    tail_lines: deque[str] = deque(maxlen=200)
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            all_lines.append(line)
            tail_lines.append(line)
            sys.stdout.write(line)
            sys.stdout.flush()
        returncode = proc.wait()
    except KeyboardInterrupt:
        log.warning("Interrupted by user; terminating SfM subprocess (pid=%d)...", proc.pid)
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        raise
    finally:
        if proc.stdout is not None:
            proc.stdout.close()

    if returncode != 0:
        tail = "".join(tail_lines)
        raise SfMError(
            f"SfM command failed ({returncode}):\n{' '.join(cmd)}\n"
            f"--- Last {len(tail_lines)} lines of output ---\n{tail}"
        )
    return "".join(all_lines)


def _help_text(cmd: list[str]) -> str:
    proc = subprocess.run(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    return proc.stdout or ""


def _first_supported_option(
    help_cmd: list[str], names: list[str], value: str
) -> list[str]:
    text = _help_text(help_cmd)
    for name in names:
        if name in text:
            return [f"--{name}", value]
    return []


def _read_num_reg_images_bin(images_bin: Path) -> int:
    if not images_bin.is_file() or images_bin.stat().st_size < 8:
        return 0
    with open(images_bin, "rb") as fid:
        return int(struct.unpack("<Q", fid.read(8))[0])


def _select_best_sparse_model(
    sparse: Path, total_images: int | None = None
) -> tuple[Path, int]:
    """Select the COLMAP sub-model with the most registered images."""
    sparse0 = sparse / "0"
    root_bins = [
        sparse / "cameras.bin",
        sparse / "images.bin",
        sparse / "points3D.bin",
    ]
    if any(p.exists() for p in root_bins):
        sparse0.mkdir(parents=True, exist_ok=True)
        for p in sparse.glob("*.bin"):
            shutil.move(str(p), sparse0 / p.name)

    model_dirs = sorted(
        {
            p.parent
            for p in sparse.rglob("cameras.bin")
            if (p.parent / "images.bin").is_file()
            and (p.parent / "points3D.bin").is_file()
        }
    )
    if not model_dirs:
        raise SfMError(
            f"No complete COLMAP sparse reconstruction (cameras.bin, images.bin, points3D.bin) found under {sparse}."
        )

    scored = [
        (
            d,
            _read_num_reg_images_bin(d / "images.bin"),
            (d / "images.bin").stat().st_size,
        )
        for d in model_dirs
    ]
    best_dir, best_count, _ = max(scored, key=lambda x: (x[1], x[2]))
    summary = ", ".join(
        f"{d.relative_to(sparse)} ({cnt} imgs)" for d, cnt, _ in scored
    )
    if total_images is not None:
        log.info(
            "COLMAP sub-models: %s -> selected '%s' (%d/%d frames registered)",
            summary,
            best_dir.relative_to(sparse),
            best_count,
            total_images,
        )
    else:
        log.info(
            "COLMAP sub-models: %s -> selected '%s' (%d frames registered)",
            summary,
            best_dir.relative_to(sparse),
            best_count,
        )

    if best_count < 4:
        total_str = f" out of {total_images}" if total_images is not None else ""
        raise SfMError(
            f"COLMAP only registered {best_count} frame(s){total_str} "
            f"(sub-models: {summary}). Cannot stabilize trajectory with < 4 poses. "
            "Common causes: near-stationary or pure-rotation video (insufficient parallax), "
            "very high FPS with tiny inter-frame motion (try --stride 2 or 3), "
            "or --sequential_overlap too small."
        )
    if total_images and best_count < 0.5 * total_images:
        log.warning(
            "COLMAP only registered %d/%d frames (%.1f%%). "
            "Trajectory will cover only the registered subset.",
            best_count,
            total_images,
            100.0 * best_count / total_images,
        )
    return best_dir, best_count


def run_colmap_sfm(
    image_dir: str | Path,
    workspace: str | Path,
    *,
    mask_dir: str | Path | None = None,
    camera_model: str = "SIMPLE_RADIAL",
    single_camera: bool = True,
    use_gpu: bool = True,
    matcher: str = "sequential",
    sequential_overlap: int = 30,
    sfm_backend: str = "colmap-global",
    overwrite: bool = True,
    convert_to_txt: bool = False,
    undistort: bool = True,
    stream_output: bool = True,
) -> tuple[Path, Path]:
    """Run COLMAP/GLOMAP SfM on extracted video frames.

    Args:
        sfm_backend:
            - "auto": use "glomap" if available in PATH, otherwise standard "colmap"
            - "colmap": standard incremental `colmap mapper` (works on all COLMAP builds)
            - "glomap": fast global `glomap mapper`
            - "colmap-global": `colmap global_mapper`

    Returns:
        (sparse_dir, final_image_dir)
        When undistort=True, returns (workspace/dense/sparse, workspace/dense/images).
        When undistort=False, returns (workspace/sparse/0, image_dir).
    """
    colmap_bin = _resolve_executable("colmap")
    if colmap_bin is None:
        raise SfMError(
            "COLMAP executable not found in PATH. Install via `conda install -c conda-forge colmap`."
        )

    image_dir = Path(image_dir)
    workspace = Path(workspace)
    mask_dir = Path(mask_dir) if mask_dir is not None else None
    if not image_dir.is_dir():
        raise SfMError(f"image_dir does not exist: {image_dir}")

    glomap_bin = _resolve_executable("glomap")
    backend = sfm_backend.lower()
    if backend == "auto":
        colmap_help = _help_text([colmap_bin, "-h"])
        if "global_mapper" in colmap_help:
            backend = "colmap-global"
        elif glomap_bin is not None and Path(glomap_bin).parent == Path(colmap_bin).parent:
            backend = "glomap"
        else:
            backend = "colmap"
        log.info("Auto-selected SfM backend: %s", backend)
    if backend not in {"colmap", "glomap", "colmap-global"}:
        raise ValueError(
            f"sfm_backend must be 'auto', 'colmap', 'glomap', or 'colmap-global'; got {sfm_backend!r}"
        )
    if backend == "glomap" and glomap_bin is None:
        raise SfMError(
            "glomap executable not found in PATH or isolated conda env. "
            "Install glomap (or pass --glomap-bin <dir>), or fall back via "
            "--sfm-backend colmap-global or --sfm-backend colmap."
        )
    if backend == "glomap" and glomap_bin is not None:
        if Path(glomap_bin).resolve().parent != Path(colmap_bin).resolve().parent:
            log.warning(
                "colmap (%s) and glomap (%s) come from different directories; "
                "if SQLite schema mismatches occur, use --sfm_backend colmap-global "
                "or pin both binaries to the same conda env.",
                colmap_bin,
                glomap_bin,
            )

    matcher = matcher.lower()
    if matcher not in {"sequential", "exhaustive"}:
        raise ValueError("matcher must be 'sequential' or 'exhaustive'")

    sparse = workspace / "sparse"
    colmap_work = workspace / "colmap_work"
    db = colmap_work / "database.db"
    dense = workspace / "dense"

    if overwrite:
        shutil.rmtree(sparse, ignore_errors=True)
        shutil.rmtree(colmap_work, ignore_errors=True)
        shutil.rmtree(dense, ignore_errors=True)

    workspace.mkdir(parents=True, exist_ok=True)
    sparse.mkdir(parents=True, exist_ok=True)
    colmap_work.mkdir(parents=True, exist_ok=True)

    feature_gpu_opt: list[str] = []
    match_gpu_opt: list[str] = []
    if use_gpu:
        feature_gpu_opt = _first_supported_option(
            [colmap_bin, "feature_extractor", "-h"],
            ["SiftExtraction.use_gpu", "FeatureExtraction.use_gpu"],
            "1",
        )
        match_gpu_opt = _first_supported_option(
            [colmap_bin, f"{matcher}_matcher", "-h"],
            ["SiftMatching.use_gpu", "FeatureMatching.use_gpu"],
            "1",
        )

    feature_cmd = [
        colmap_bin,
        "feature_extractor",
        "--database_path",
        str(db),
        "--image_path",
        str(image_dir),
        "--ImageReader.single_camera",
        "1" if single_camera else "0",
        "--ImageReader.camera_model",
        camera_model,
    ]
    if mask_dir is not None:
        feature_cmd += ["--ImageReader.mask_path", str(mask_dir)]
    feature_cmd += feature_gpu_opt
    _run(feature_cmd, stream_output=stream_output)

    if matcher == "sequential":
        _run(
            [
                colmap_bin,
                "sequential_matcher",
                "--database_path",
                str(db),
                *match_gpu_opt,
                "--SequentialMatching.overlap",
                str(sequential_overlap),
            ],
            stream_output=stream_output,
        )
    else:
        _run(
            [
                colmap_bin,
                "exhaustive_matcher",
                "--database_path",
                str(db),
                *match_gpu_opt,
            ],
            stream_output=stream_output,
        )

    if backend == "glomap":
        assert glomap_bin is not None
        glomap_gpu_opt: list[str] = []
        if use_gpu:
            glomap_help = _help_text([glomap_bin, "mapper", "-h"])
            if "GlobalPositioning.use_gpu" in glomap_help:
                glomap_gpu_opt += ["--GlobalPositioning.use_gpu", "1"]
            if "BundleAdjustment.use_gpu" in glomap_help:
                glomap_gpu_opt += ["--BundleAdjustment.use_gpu", "1"]
        _run(
            [
                glomap_bin,
                "mapper",
                "--database_path",
                str(db),
                "--image_path",
                str(image_dir),
                "--output_path",
                str(sparse),
                *glomap_gpu_opt,
            ],
            stream_output=stream_output,
        )
    elif backend == "colmap-global":
        gm_help = _help_text([colmap_bin, "global_mapper", "-h"])
        gm_gpu_opt: list[str] = []
        gpu_val = "1" if use_gpu else "0"
        if "GlobalMapper.gp_use_gpu" in gm_help:
            gm_gpu_opt += ["--GlobalMapper.gp_use_gpu", gpu_val]
        if "GlobalMapper.ba_ceres_use_gpu" in gm_help:
            gm_gpu_opt += ["--GlobalMapper.ba_ceres_use_gpu", gpu_val]
        _run(
            [
                colmap_bin,
                "global_mapper",
                "--database_path",
                str(db),
                "--image_path",
                str(image_dir),
                "--output_path",
                str(sparse),
                *gm_gpu_opt,
            ],
            stream_output=stream_output,
        )
    else:
        _run(
            [
                colmap_bin,
                "mapper",
                "--database_path",
                str(db),
                "--image_path",
                str(image_dir),
                "--output_path",
                str(sparse),
            ],
            stream_output=stream_output,
        )

    total_input_images = sum(1 for p in image_dir.iterdir() if p.is_file())
    best_sparse, _ = _select_best_sparse_model(sparse, total_images=total_input_images)

    if convert_to_txt:
        sparse_txt = sparse / "best_txt"
        shutil.rmtree(sparse_txt, ignore_errors=True)
        sparse_txt.mkdir(parents=True, exist_ok=True)
        _run(
            [
                colmap_bin,
                "model_converter",
                "--input_path",
                str(best_sparse),
                "--output_path",
                str(sparse_txt),
                "--output_type",
                "TXT",
            ],
            stream_output=stream_output,
        )

    if not undistort:
        return best_sparse, image_dir

    _run(
        [
            colmap_bin,
            "image_undistorter",
            "--image_path",
            str(image_dir),
            "--input_path",
            str(best_sparse),
            "--output_path",
            str(dense),
            "--output_type",
            "COLMAP",
        ],
        stream_output=stream_output,
    )
    return dense / "sparse", dense / "images"
