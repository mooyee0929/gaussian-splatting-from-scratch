"""Read COLMAP sparse models (binary or text): cameras, images (poses) and 3D points."""
from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# model id -> (name, number of parameters)
CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4), 2: ("SIMPLE_RADIAL", 4), 3: ("RADIAL", 5),
    4: ("OPENCV", 8), 5: ("OPENCV_FISHEYE", 8), 6: ("FULL_OPENCV", 12), 7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4), 9: ("RADIAL_FISHEYE", 5), 10: ("THIN_PRISM_FISHEYE", 12),
}
_NAME_TO_ID = {v[0]: k for k, v in CAMERA_MODELS.items()}


@dataclass
class ColmapCamera:
    id: int
    model: str
    width: int
    height: int
    params: np.ndarray

    def intrinsics(self) -> tuple[float, float, float, float]:
        """(fx, fy, cx, cy); distortion parameters, if any, are ignored."""
        p = self.params
        if self.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE",
                          "RADIAL_FISHEYE"):
            return float(p[0]), float(p[0]), float(p[1]), float(p[2])
        if self.model in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV", "FOV",
                          "THIN_PRISM_FISHEYE"):
            return float(p[0]), float(p[1]), float(p[2]), float(p[3])
        raise ValueError(f"unsupported camera model {self.model}")

    @property
    def has_distortion(self) -> bool:
        return self.model not in ("SIMPLE_PINHOLE", "PINHOLE")


@dataclass
class ColmapImage:
    id: int
    qvec: np.ndarray   # (w, x, y, z), world-to-camera rotation
    tvec: np.ndarray   # world-to-camera translation
    camera_id: int
    name: str

    def rotation(self) -> np.ndarray:
        w, x, y, z = self.qvec / np.linalg.norm(self.qvec)
        return np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ])


@dataclass
class ColmapModel:
    cameras: dict[int, ColmapCamera]
    images: dict[int, ColmapImage]
    points: np.ndarray   # (P, 3) float64
    colors: np.ndarray   # (P, 3) uint8


def _read(f, fmt: str):
    return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))


def read_cameras_binary(path: Path) -> dict[int, ColmapCamera]:
    cams = {}
    with open(path, "rb") as f:
        (n,) = _read(f, "Q")
        for _ in range(n):
            cid, mid, w, h = _read(f, "iiQQ")
            name, npar = CAMERA_MODELS[mid]
            params = np.array(_read(f, "d" * npar))
            cams[cid] = ColmapCamera(cid, name, int(w), int(h), params)
    return cams


def read_images_binary(path: Path) -> dict[int, ColmapImage]:
    imgs = {}
    with open(path, "rb") as f:
        (n,) = _read(f, "Q")
        for _ in range(n):
            iid, qw, qx, qy, qz, tx, ty, tz, cid = _read(f, "idddddddi")
            name = b""
            while (c := f.read(1)) != b"\x00":
                name += c
            (npts,) = _read(f, "Q")
            f.seek(24 * npts, 1)  # skip (x, y, point3D_id) per 2D point
            imgs[iid] = ColmapImage(iid, np.array([qw, qx, qy, qz]), np.array([tx, ty, tz]), cid,
                                    name.decode())
    return imgs


def read_points_binary(path: Path) -> tuple[np.ndarray, np.ndarray]:
    xyz, rgb = [], []
    with open(path, "rb") as f:
        (n,) = _read(f, "Q")
        for _ in range(n):
            data = _read(f, "QdddBBBd")
            xyz.append(data[1:4])
            rgb.append(data[4:7])
            (tl,) = _read(f, "Q")
            f.seek(8 * tl, 1)
    return np.array(xyz, dtype=np.float64).reshape(-1, 3), np.array(rgb, dtype=np.uint8).reshape(-1, 3)


def _text_lines(path: Path):
    for line in open(path):
        line = line.strip()
        if line and not line.startswith("#"):
            yield line


def read_cameras_text(path: Path) -> dict[int, ColmapCamera]:
    cams = {}
    for line in _text_lines(path):
        e = line.split()
        cid, model, w, h = int(e[0]), e[1], int(e[2]), int(e[3])
        cams[cid] = ColmapCamera(cid, model, w, h, np.array([float(x) for x in e[4:]]))
    return cams


def read_images_text(path: Path) -> dict[int, ColmapImage]:
    imgs = {}
    lines = list(_text_lines_keep_empty(path))
    for i in range(0, len(lines), 2):
        e = lines[i].split()
        iid = int(e[0])
        imgs[iid] = ColmapImage(iid, np.array([float(x) for x in e[1:5]]),
                                np.array([float(x) for x in e[5:8]]), int(e[8]), " ".join(e[9:]))
    return imgs


def _text_lines_keep_empty(path: Path):
    # images.txt has two lines per image; the second (2D points) may be empty.
    for line in open(path):
        if line.startswith("#"):
            continue
        yield line.rstrip("\n")


def read_points_text(path: Path) -> tuple[np.ndarray, np.ndarray]:
    xyz, rgb = [], []
    for line in _text_lines(path):
        e = line.split()
        xyz.append([float(x) for x in e[1:4]])
        rgb.append([int(x) for x in e[4:7]])
    return np.array(xyz, dtype=np.float64).reshape(-1, 3), np.array(rgb, dtype=np.uint8).reshape(-1, 3)


def read_model(path: str | Path) -> ColmapModel:
    """Read ``cameras``, ``images`` and ``points3D`` from a sparse model folder (.bin or .txt)."""
    path = Path(path)
    if (path / "cameras.bin").exists():
        cams = read_cameras_binary(path / "cameras.bin")
        imgs = read_images_binary(path / "images.bin")
        pts, cols = read_points_binary(path / "points3D.bin")
    elif (path / "cameras.txt").exists():
        cams = read_cameras_text(path / "cameras.txt")
        imgs = read_images_text(path / "images.txt")
        pts, cols = read_points_text(path / "points3D.txt")
    else:
        raise FileNotFoundError(f"no COLMAP model in {path}")
    return ColmapModel(cams, imgs, pts, cols)


def write_model_text(model: ColmapModel, path: str | Path) -> None:
    """Write a model in COLMAP text format (2D point lists left empty)."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    with open(path / "cameras.txt", "w") as f:
        for c in model.cameras.values():
            f.write(f"{c.id} {c.model} {c.width} {c.height} {' '.join(repr(float(p)) for p in c.params)}\n")
    with open(path / "images.txt", "w") as f:
        for im in model.images.values():
            q, t = im.qvec, im.tvec
            f.write(f"{im.id} {' '.join(repr(float(x)) for x in q)} {' '.join(repr(float(x)) for x in t)} "
                    f"{im.camera_id} {im.name}\n\n")
    with open(path / "points3D.txt", "w") as f:
        for i, (p, c) in enumerate(zip(model.points, model.colors)):
            x, y, z = (repr(float(v)) for v in p)
            f.write(f"{i + 1} {x} {y} {z} {int(c[0])} {int(c[1])} {int(c[2])} 0\n")
