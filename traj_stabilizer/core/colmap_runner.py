from __future__ import annotations

import logging
import os
import shutil
import subprocess
from pathlib import Path

log = logging.getLogger(__name__)


def _resolve_executable(name: str) -> str | None:
    bin_dir = os.environ.get("TRAJ_STAB_COLMAP_BIN_DIR")
    if bin_dir:
        candidate = Path(bin_dir) / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return shutil.which(name)


class SfMError(RuntimeError):
    """Raised when COLMAP / GLOMAP fails."""


def _run(cmd: list[str]) -> str:
    log.info("Running: %s", " ".join(cmd))
    proc = subprocess.run(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    if proc.returncode != 0:
        raise SfMError(
            f"SfM command failed ({proc.returncode}):\n{' '.join(cmd)}\n{proc.stdout}"
        )
    return proc.stdout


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


def _normalize_sparse_to_zero(sparse: Path) -> Path:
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

    if not (sparse0 / "cameras.bin").exists():
        model_dirs = sorted({p.parent for p in sparse.rglob("cameras.bin")})
        if model_dirs:
            # Prefer the largest registered reconstruction when multiple models exist.
            best_dir = max(
                model_dirs,
                key=lambda d: (d / "images.bin").stat().st_size
                if (d / "images.bin").exists()
                else 0,
            )
            sparse0.mkdir(parents=True, exist_ok=True)
            if best_dir != sparse0:
                for p in best_dir.glob("*.bin"):
                    shutil.copy2(p, sparse0 / p.name)

    required = [
        sparse0 / "cameras.bin",
        sparse0 / "images.bin",
        sparse0 / "points3D.bin",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise SfMError(
            "COLMAP sparse/0 is incomplete. Missing:\n" + "\n".join(missing)
        )
    return sparse0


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
    sfm_backend: str = "auto",
    overwrite: bool = True,
    convert_to_txt: bool = False,
    undistort: bool = True,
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
        backend = "glomap" if glomap_bin is not None else "colmap"
        log.info("Auto-selected SfM backend: %s", backend)
    if backend not in {"colmap", "glomap", "colmap-global"}:
        raise ValueError(
            f"sfm_backend must be 'auto', 'colmap', 'glomap', or 'colmap-global'; got {sfm_backend!r}"
        )
    if backend == "glomap" and glomap_bin is None:
        raise SfMError("glomap executable not found in PATH.")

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
    _run(feature_cmd)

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
            ]
        )
    else:
        _run(
            [
                colmap_bin,
                "exhaustive_matcher",
                "--database_path",
                str(db),
                *match_gpu_opt,
            ]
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
            ]
        )
    elif backend == "colmap-global":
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
                "--GlobalMapper.gp_use_gpu",
                "1" if use_gpu else "0",
                "--GlobalMapper.ba_ceres_use_gpu",
                "1" if use_gpu else "0",
            ]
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
            ]
        )

    sparse0 = _normalize_sparse_to_zero(sparse)

    if convert_to_txt:
        sparse_txt = sparse / "0_txt"
        shutil.rmtree(sparse_txt, ignore_errors=True)
        sparse_txt.mkdir(parents=True, exist_ok=True)
        _run(
            [
                colmap_bin,
                "model_converter",
                "--input_path",
                str(sparse0),
                "--output_path",
                str(sparse_txt),
                "--output_type",
                "TXT",
            ]
        )

    if not undistort:
        return sparse0, image_dir

    _run(
        [
            colmap_bin,
            "image_undistorter",
            "--image_path",
            str(image_dir),
            "--input_path",
            str(sparse0),
            "--output_path",
            str(dense),
            "--output_type",
            "COLMAP",
        ]
    )
    return dense / "sparse", dense / "images"
