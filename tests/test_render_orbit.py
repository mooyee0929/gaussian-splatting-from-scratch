"""Orbit paths of scripts/render_orbit.py (CPU only)."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import torch

from gs.camera import Camera, look_at

_spec = importlib.util.spec_from_file_location(
    "render_orbit", Path(__file__).resolve().parents[1] / "scripts" / "render_orbit.py")
render_orbit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(render_orbit)


def _arc_cameras(a0: float, a1: float, n: int = 12) -> list[Camera]:
    """Cameras on a circle of radius 4 at height 1 (world up = -y), looking at the origin."""
    cams = []
    up = torch.tensor([0.0, -1.0, 0.0])
    for k in range(n):
        a = a0 + (a1 - a0) * k / (n - 1)
        eye = torch.tensor([4 * math.cos(a), -1.0, 4 * math.sin(a)])
        R, t = look_at(eye, torch.zeros(3), up)
        cams.append(Camera(R, t, 100.0, 100.0, 50.0, 40.0, 100, 80, f"c{k:02d}"))
    return cams


def _angles(cams: list[Camera]) -> np.ndarray:
    c = np.stack([(-c.R.T @ c.t).numpy() for c in cams])
    return np.arctan2(c[:, 2], c[:, 0])


def test_sweep_stays_on_the_captured_arc_and_orbit_goes_round():
    cams = _arc_cameras(0.0, math.pi / 2)
    sweep = _angles(render_orbit.orbit_cameras(cams, 40, 1.0, path="sweep"))
    assert sweep.min() > -0.05 and sweep.max() < math.pi / 2 + 0.05
    assert sweep.max() - sweep.min() > math.pi / 2 - 0.05   # covers the whole arc
    orbit = np.mod(_angles(render_orbit.orbit_cameras(cams, 40, 1.0, path="orbit")), 2 * math.pi)
    assert orbit.max() - orbit.min() > 1.8 * math.pi
