from __future__ import annotations

import collections
import logging
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

log = logging.getLogger(__name__)

Camera = collections.namedtuple("Camera", ["id", "model", "width", "height", "params"])
ImageEntry = collections.namedtuple(
    "ImageEntry", ["id", "qvec", "tvec", "camera_id", "name", "xys", "point3D_ids"]
)

CAMERA_MODEL_IDS = {
    0: "SIMPLE_PINHOLE",
    1: "PINHOLE",
    2: "SIMPLE_RADIAL",
    3: "RADIAL",
    4: "OPENCV",
    5: "OPENCV_FISHEYE",
    6: "FULL_OPENCV",
    7: "FOV",
    8: "SIMPLE_RADIAL_FISHEYE",
    9: "RADIAL_FISHEYE",
    10: "THIN_PRISM_FISHEYE",
}
CAMERA_MODEL_NUM_PARAMS = {
    "SIMPLE_PINHOLE": 3,
    "PINHOLE": 4,
    "SIMPLE_RADIAL": 4,
    "RADIAL": 5,
    "OPENCV": 8,
    "OPENCV_FISHEYE": 8,
    "FULL_OPENCV": 12,
    "FOV": 5,
    "SIMPLE_RADIAL_FISHEYE": 4,
    "RADIAL_FISHEYE": 5,
    "THIN_PRISM_FISHEYE": 12,
}


def _read_next_bytes(fid: BinaryIO, num_bytes: int, fmt: str, endian: str = "<"):
    data = fid.read(num_bytes)
    if len(data) != num_bytes:
        raise EOFError("Unexpected end of COLMAP binary file.")
    return struct.unpack(endian + fmt, data)


def qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    qvec = np.asarray(qvec, dtype=np.float64)
    qvec = qvec / max(np.linalg.norm(qvec), 1e-12)
    w, x, y, z = qvec
    return np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
            [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
            [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
        ],
        dtype=np.float64,
    )


def w2c_to_c2w(qvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    R = qvec2rotmat(qvec)
    t = np.asarray(tvec, dtype=np.float64).reshape(3)
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = R.T
    c2w[:3, 3] = -R.T @ t
    return c2w


def read_cameras_binary(path: str | Path) -> dict[int, Camera]:
    cameras: dict[int, Camera] = {}
    with open(path, "rb") as fid:
        num_cameras = _read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_cameras):
            camera_id, model_id, width, height = _read_next_bytes(fid, 24, "iiQQ")
            model = CAMERA_MODEL_IDS[model_id]
            num_params = CAMERA_MODEL_NUM_PARAMS[model]
            params = np.array(
                _read_next_bytes(fid, 8 * num_params, "d" * num_params),
                dtype=np.float64,
            )
            cameras[camera_id] = Camera(camera_id, model, width, height, params)
    return cameras


def read_images_binary(path: str | Path) -> dict[int, ImageEntry]:
    images: dict[int, ImageEntry] = {}
    with open(path, "rb") as fid:
        num_reg_images = _read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_reg_images):
            props = _read_next_bytes(fid, 64, "idddddddi")
            image_id = props[0]
            qvec = np.array(props[1:5], dtype=np.float64)
            tvec = np.array(props[5:8], dtype=np.float64)
            camera_id = props[8]
            name = ""
            ch = _read_next_bytes(fid, 1, "c")[0]
            while ch != b"\x00":
                name += ch.decode("utf-8")
                ch = _read_next_bytes(fid, 1, "c")[0]
            num_points2D = _read_next_bytes(fid, 8, "Q")[0]
            x_y_id_s = _read_next_bytes(fid, 24 * num_points2D, "ddq" * num_points2D)
            if num_points2D:
                xys = np.column_stack(
                    [
                        tuple(map(float, x_y_id_s[0::3])),
                        tuple(map(float, x_y_id_s[1::3])),
                    ]
                )
                point3D_ids = np.array(
                    tuple(map(int, x_y_id_s[2::3])), dtype=np.int64
                )
            else:
                xys = np.zeros((0, 2), dtype=np.float64)
                point3D_ids = np.zeros((0,), dtype=np.int64)
            images[image_id] = ImageEntry(
                image_id, qvec, tvec, camera_id, name, xys, point3D_ids
            )
    return images


def read_points3D_binary(path: str | Path) -> dict[int, np.ndarray]:
    """Return mapping {point3D_id: xyz[3]} from COLMAP points3D.bin."""
    points: dict[int, np.ndarray] = {}
    with open(path, "rb") as fid:
        num_points = _read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_points):
            props = _read_next_bytes(fid, 43, "QdddBBBd")
            pt_id = int(props[0])
            xyz = np.array(props[1:4], dtype=np.float64)
            track_length = _read_next_bytes(fid, 8, "Q")[0]
            fid.seek(8 * track_length, 1)
            points[pt_id] = xyz
    return points


def read_cameras_text(path: str | Path) -> dict[int, Camera]:
    cameras: dict[int, Camera] = {}
    with open(path, "r", encoding="utf-8") as fid:
        for line in fid:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            elems = line.split()
            camera_id = int(elems[0])
            model = elems[1]
            width = int(elems[2])
            height = int(elems[3])
            params = np.array(tuple(map(float, elems[4:])), dtype=np.float64)
            cameras[camera_id] = Camera(camera_id, model, width, height, params)
    return cameras


def read_images_text(path: str | Path) -> dict[int, ImageEntry]:
    images: dict[int, ImageEntry] = {}
    with open(path, "r", encoding="utf-8") as fid:
        lines = [
            line.strip()
            for line in fid
            if line.strip() and not line.startswith("#")
        ]
    for i in range(0, len(lines), 2):
        elems = lines[i].split()
        image_id = int(elems[0])
        qvec = np.array(tuple(map(float, elems[1:5])), dtype=np.float64)
        tvec = np.array(tuple(map(float, elems[5:8])), dtype=np.float64)
        camera_id = int(elems[8])
        name = elems[9]
        if i + 1 < len(lines):
            pts = lines[i + 1].split()
            if pts:
                xs = np.array(tuple(map(float, pts[0::3])), dtype=np.float64)
                ys = np.array(tuple(map(float, pts[1::3])), dtype=np.float64)
                xys = np.stack([xs, ys], axis=-1)
                point3D_ids = np.array(
                    tuple(map(int, pts[2::3])), dtype=np.int64
                )
            else:
                xys = np.zeros((0, 2), dtype=np.float64)
                point3D_ids = np.zeros((0,), dtype=np.int64)
        else:
            xys = np.zeros((0, 2), dtype=np.float64)
            point3D_ids = np.zeros((0,), dtype=np.int64)
        images[image_id] = ImageEntry(
            image_id, qvec, tvec, camera_id, name, xys, point3D_ids
        )
    return images


def read_points3D_text(path: str | Path) -> dict[int, np.ndarray]:
    """Return mapping {point3D_id: xyz[3]} from COLMAP points3D.txt."""
    points: dict[int, np.ndarray] = {}
    with open(path, "r", encoding="utf-8") as fid:
        for line in fid:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            elems = line.split()
            pt_id = int(elems[0])
            xyz = np.array(
                [float(elems[1]), float(elems[2]), float(elems[3])],
                dtype=np.float64,
            )
            points[pt_id] = xyz
    return points


def camera_to_K(camera: Camera) -> np.ndarray:
    p = camera.params
    model = camera.model.upper()
    if model == "SIMPLE_PINHOLE":
        fx = fy = p[0]
        cx, cy = p[1], p[2]
    elif model == "PINHOLE":
        fx, fy, cx, cy = p[:4]
    elif model in {
        "SIMPLE_RADIAL",
        "RADIAL",
        "SIMPLE_RADIAL_FISHEYE",
        "RADIAL_FISHEYE",
        "FOV",
    }:
        fx = fy = p[0]
        cx, cy = p[1], p[2]
        log.warning(
            "Ignoring distortion parameters for COLMAP camera model %s. "
            "Use --undistort for best geometric accuracy.",
            model,
        )
    elif model in {"OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV", "THIN_PRISM_FISHEYE"}:
        fx, fy, cx, cy = p[:4]
        log.warning(
            "Ignoring distortion parameters for COLMAP camera model %s. "
            "Use --undistort for best geometric accuracy.",
            model,
        )
    else:
        raise ValueError(f"Unsupported COLMAP camera model: {model}")
    return np.array(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64
    )


@dataclass
class ColmapScene:
    c2w: np.ndarray  # [N, 4, 4]
    Ks: np.ndarray  # [N, 3, 3]
    image_names: list[str]
    width: int
    height: int
    # Per-frame sparse depth observations: list of [M_i, 3] arrays (x_px, y_px, depth_z)
    sparse_obs: list[np.ndarray] | None = None


def read_colmap_scene(
    sparse_dir: str | Path,
    load_points3d: bool = True,
) -> ColmapScene:
    sparse_dir = Path(sparse_dir)
    points3d: dict[int, np.ndarray] | None = None

    if (sparse_dir / "cameras.bin").exists():
        cameras = read_cameras_binary(sparse_dir / "cameras.bin")
        images = read_images_binary(sparse_dir / "images.bin")
        if load_points3d and (sparse_dir / "points3D.bin").exists():
            points3d = read_points3D_binary(sparse_dir / "points3D.bin")
    elif (sparse_dir / "cameras.txt").exists():
        cameras = read_cameras_text(sparse_dir / "cameras.txt")
        images = read_images_text(sparse_dir / "images.txt")
        if load_points3d and (sparse_dir / "points3D.txt").exists():
            points3d = read_points3D_text(sparse_dir / "points3D.txt")
    else:
        raise FileNotFoundError(f"No COLMAP cameras.bin/txt found in {sparse_dir}")

    entries = sorted(images.values(), key=lambda x: x.name)
    if not entries:
        raise RuntimeError(f"No registered COLMAP images found in {sparse_dir}")

    c2w_list: list[np.ndarray] = []
    K_list: list[np.ndarray] = []
    names: list[str] = []
    sparse_obs: list[np.ndarray] = []
    width: int | None = None
    height: int | None = None

    for e in entries:
        cam = cameras[e.camera_id]
        c2w_list.append(w2c_to_c2w(e.qvec, e.tvec))
        K_list.append(camera_to_K(cam))
        names.append(e.name)
        if width is None:
            width = int(cam.width)
            height = int(cam.height)

        if points3d is not None:
            R = qvec2rotmat(e.qvec)
            t = np.asarray(e.tvec, dtype=np.float64).reshape(3)
            valid_rows: list[tuple[float, float, float]] = []
            for (u, v), pid in zip(e.xys, e.point3D_ids):
                if pid < 0 or pid not in points3d:
                    continue
                xyz_cam = R @ points3d[pid] + t
                z = float(xyz_cam[2])
                if z > 1e-4 and 0.0 <= u < cam.width and 0.0 <= v < cam.height:
                    valid_rows.append((float(u), float(v), z))
            if valid_rows:
                sparse_obs.append(np.asarray(valid_rows, dtype=np.float32))
            else:
                sparse_obs.append(np.zeros((0, 3), dtype=np.float32))

    return ColmapScene(
        c2w=np.stack(c2w_list, axis=0),
        Ks=np.stack(K_list, axis=0),
        image_names=names,
        width=int(width),
        height=int(height),
        sparse_obs=sparse_obs if points3d is not None else None,
    )


def scale_K(
    Ks: np.ndarray,
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
) -> np.ndarray:
    out = np.array(Ks, dtype=np.float64, copy=True)
    sx = float(dst_w) / float(src_w)
    sy = float(dst_h) / float(src_h)
    out[..., 0, 0] *= sx
    out[..., 0, 2] *= sx
    out[..., 1, 1] *= sy
    out[..., 1, 2] *= sy
    return out
