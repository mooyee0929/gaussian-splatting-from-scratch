"""Scene loading: COLMAP poses + an image folder, with the Mip-NeRF 360 train/test split."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import Tensor

from .camera import Camera
from .colmap import read_model


@dataclass
class Scene:
    train_cams: list[Camera]
    test_cams: list[Camera]
    train_images: list[Tensor]   # uint8 (H, W, 3)
    test_images: list[Tensor]
    points: Tensor               # (P, 3) SfM points for initialisation
    colors: Tensor               # (P, 3) in [0, 1]
    extent: float                # radius of the camera centres, as in the original code


def camera_extent(centers: np.ndarray) -> float:
    """1.1 x the largest distance from a camera centre to the mean centre."""
    c = centers.mean(0)
    return float(np.linalg.norm(centers - c, axis=1).max() * 1.1)


def load_colmap_scene(root: str | Path, images: str = "images_4", sparse: str = "sparse/0",
                      test_every: int = 8, device: str = "cpu", max_points: int | None = None,
                      ) -> Scene:
    """Load a COLMAP scene. Every ``test_every``-th image (sorted by name) is a test view."""
    root = Path(root)
    model = read_model(root / sparse)
    img_dir = root / images
    entries = sorted(model.images.values(), key=lambda im: im.name)
    cams, imgs, centers = [], [], []
    for im in entries:
        cc = model.cameras[im.camera_id]
        path = img_dir / im.name
        if not path.exists():
            alt = [p for p in img_dir.glob(Path(im.name).stem + ".*")]
            if not alt:
                raise FileNotFoundError(path)
            path = alt[0]
        pil = Image.open(path).convert("RGB")
        w, h = pil.size
        fx, fy, cx, cy = cc.intrinsics()
        sx, sy = w / cc.width, h / cc.height
        R = im.rotation()
        cams.append(Camera(torch.tensor(R, dtype=torch.float32).to(device),
                           torch.tensor(im.tvec, dtype=torch.float32).to(device),
                           fx * sx, fy * sy, cx * sx, cy * sy, w, h, im.name))
        imgs.append(torch.from_numpy(np.asarray(pil).copy()).to(device))
        centers.append(-R.T @ im.tvec)
    is_test = [i % test_every == 0 for i in range(len(cams))] if test_every > 0 else [False] * len(cams)
    pts, cols = model.points, model.colors
    if max_points is not None and len(pts) > max_points:
        idx = np.random.default_rng(0).choice(len(pts), max_points, replace=False)
        pts, cols = pts[idx], cols[idx]
    return Scene(
        train_cams=[c for c, t in zip(cams, is_test) if not t],
        test_cams=[c for c, t in zip(cams, is_test) if t],
        train_images=[x for x, t in zip(imgs, is_test) if not t],
        test_images=[x for x, t in zip(imgs, is_test) if t],
        points=torch.tensor(pts, dtype=torch.float32, device=device),
        colors=torch.tensor(cols, dtype=torch.float32, device=device) / 255.0,
        extent=camera_extent(np.array(centers)),
    )
