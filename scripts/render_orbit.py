"""Render a smooth orbit around a trained scene, for the README animations.

The path circles the point the capture cameras look at, at the height and distance of the
nearest capture cameras (smoothed over the orbit angle), so it stays where the training
views were. Writes numbered PNG frames.

With ``--path sweep`` the camera instead swings back and forth over the arc the capture
covers (the circle minus its largest angular gap), for captures that do not go all the
way round, so the path never looks at the side no photo saw.

Usage:
    python scripts/render_orbit.py outputs/garden/point_cloud.ply data/360_v2/garden \
        --out /path/to/frames/garden --frames 120 --scale 0.5
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch

from gs.camera import Camera, look_at
from gs.data import load_colmap_scene
from gs.export import load_ply
from gs.model import render


def orbit_cameras(cams: list[Camera], n: int, scale: float, bandwidth: float = 0.35,
                  radius_factor: float = 1.0, path: str = "orbit") -> list[Camera]:
    R = np.stack([c.R.cpu().numpy() for c in cams]).astype(np.float64)
    t = np.stack([c.t.cpu().numpy() for c in cams]).astype(np.float64)
    centers = -np.einsum("nji,nj->ni", R, t)          # -R^T t
    forward = R[:, 2, :]                               # camera z axis in world
    up = -R[:, 1, :].mean(0)                           # camera y points down
    up /= np.linalg.norm(up)

    # Point closest to every optical axis (least squares).
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for c, f in zip(centers, forward):
        P = np.eye(3) - np.outer(f, f)
        A += P
        b += P @ c
    target = np.linalg.solve(A, b)

    e1 = np.cross(up, forward.mean(0))
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.cross(up, [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    d = centers - target
    height = d @ up
    planar = d - np.outer(height, up)
    radius = np.linalg.norm(planar, axis=1)
    angle = np.arctan2(planar @ e2, planar @ e1)

    if path == "sweep":
        # Covered arc: start after the largest gap between neighbouring capture angles.
        a = np.sort(np.mod(angle, 2 * math.pi))
        gaps = np.diff(np.r_[a, a[0] + 2 * math.pi])
        g = int(np.argmax(gaps))
        start, span = a[(g + 1) % len(a)], 2 * math.pi - gaps[g]
    ref = cams[0]
    out = []
    for k in range(n):
        if path == "sweep":   # ease in and out at both ends of the arc
            th = start + span * 0.5 * (1 - math.cos(2 * math.pi * k / n))
        else:
            th = angle[0] + 2 * math.pi * k / n
        # Circular Gaussian smoothing of radius and height over the orbit angle.
        w = np.exp((np.cos(angle - th) - 1) / bandwidth ** 2)
        w /= w.sum()
        r = float(w @ radius) * radius_factor
        h = float(w @ height)
        eye = target + h * up + r * (math.cos(th) * e1 + math.sin(th) * e2)
        Rk, tk = look_at(torch.tensor(eye, dtype=torch.float32),
                         torch.tensor(target, dtype=torch.float32),
                         torch.tensor(up, dtype=torch.float32))
        cam = Camera(Rk, tk, ref.fx, ref.fy, ref.cx, ref.cy, ref.width, ref.height, f"orbit_{k:04d}")
        out.append(cam.scaled(scale))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ply")
    ap.add_argument("scene")
    ap.add_argument("--images", default="images_4")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--radius-factor", type=float, default=1.0)
    ap.add_argument("--backend", default="cuda", choices=["cuda", "ref"])
    ap.add_argument("--path", default="orbit", choices=["orbit", "sweep"],
                    help="full circle, or back and forth over the arc the capture covers")
    a = ap.parse_args()

    scene = load_colmap_scene(a.scene, images=a.images)
    cams = sorted(scene.train_cams + scene.test_cams, key=lambda c: c.name)
    path = orbit_cameras(cams, a.frames, a.scale, radius_factor=a.radius_factor, path=a.path)
    model = load_ply(a.ply)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for cam in path:
            img = render(model, cam.to("cuda"), model.max_sh_degree, backend=a.backend).image
            iio.imwrite(out / f"{cam.name}.png", (img.clamp(0, 1) * 255).byte().cpu().numpy())
    print(f"wrote {len(path)} frames to {out}")


if __name__ == "__main__":
    main()
