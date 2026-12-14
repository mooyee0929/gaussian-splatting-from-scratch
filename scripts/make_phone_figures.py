"""README figures for the phone-captured scene: orbit animation and held-out comparisons.

    python scripts/make_phone_figures.py --scene /path/gs_scene --model /path/out/model \
        --frames /path/out/frames_orbit

writes assets/orbit_phone.webp (from scripts/render_orbit.py frames in <frames>/phone) and
assets/phone_compare.jpg (ground truth | render for the held-out views saved by gs.train,
labelled with the PSNR of each view, computed here from the saved 8-bit images).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_readme_figures import ASSETS, _labelled_grid, animations  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gs.colmap import read_model  # noqa: E402


def psnr8(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) / 255 - b.astype(np.float64) / 255) ** 2)
    return float(-10 * np.log10(mse))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=Path, required=True, help="COLMAP scene folder (sparse/0)")
    ap.add_argument("--model", type=Path, required=True, help="gs.train --out folder (renders/test_*.png)")
    ap.add_argument("--frames", type=Path, default=None, help="folder with a phone/ subfolder of orbit frames")
    ap.add_argument("--test-every", type=int, default=8)
    ap.add_argument("--max-mb", type=float, default=3.9)
    a = ap.parse_args()

    names = sorted(im.name for im in read_model(a.scene / "sparse" / "0").images.values())
    test_names = names[::a.test_every]
    rows, labels = [], []
    for k, f in enumerate(sorted((a.model / "renders").glob("test_*.png"))):
        both = np.asarray(Image.open(f).convert("RGB"))
        w = both.shape[1] // 2
        gt, ours = both[:, :w], both[:, w:]
        rows.append([gt, ours])
        labels.append(f"held-out view {Path(test_names[k]).stem}  ·  PSNR {psnr8(gt, ours):.2f} dB")
    out = ASSETS / "phone_compare.jpg"
    _labelled_grid(rows, labels, ["Ground truth (held out)", "Ours (CUDA renderer)"], out,
                   cell_w=440, quality=85)
    print(f"{out.name}: {len(rows)} views, {out.stat().st_size / 1e6:.2f} MB")
    if a.frames:
        animations(a.frames, scenes=["phone"], max_mb=a.max_mb)


if __name__ == "__main__":
    main()
