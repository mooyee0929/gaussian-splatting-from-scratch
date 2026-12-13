"""Command line: ``gs train``, ``gs render``, ``gs export``."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _render(argv) -> None:
    import imageio.v3 as iio
    import torch

    from .data import load_colmap_scene
    from .export import load_ply
    from .model import render

    ap = argparse.ArgumentParser(prog="gs render", description="Render the test views of a scene")
    ap.add_argument("ply")
    ap.add_argument("scene")
    ap.add_argument("--images", default="images_4")
    ap.add_argument("--out", default="renders")
    ap.add_argument("--backend", default="cuda", choices=["cuda", "ref"])
    ap.add_argument("--split", default="test", choices=["test", "train"])
    a = ap.parse_args(argv)
    model = load_ply(a.ply)
    scene = load_colmap_scene(a.scene, images=a.images)
    cams = scene.test_cams if a.split == "test" else scene.train_cams
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for cam in cams:
            img = render(model, cam.to("cuda"), model.max_sh_degree, backend=a.backend).image
            iio.imwrite(out / (Path(cam.name).stem + ".png"),
                        (img.clamp(0, 1) * 255).byte().cpu().numpy())
    print(f"wrote {len(cams)} images to {out}")


def _export(argv) -> None:
    from .export import load_ply
    from .splat_format import save_splat

    ap = argparse.ArgumentParser(prog="gs export",
                                 description="Convert a trained .ply into a compact .splat for web viewers")
    ap.add_argument("ply")
    ap.add_argument("out")
    ap.add_argument("--min-opacity", type=float, default=0.02)
    ap.add_argument("--max-count", type=int, default=None,
                    help="keep only the N largest (opacity x volume) Gaussians")
    ap.add_argument("--scene", default=None,
                    help="COLMAP scene folder: also write <out>.cameras.json for the viewer")
    ap.add_argument("--images", default="images_8")
    a = ap.parse_args(argv)
    model = load_ply(a.ply, device="cpu")
    n = save_splat(model, a.out, a.min_opacity, a.max_count)
    print(f"wrote {n} Gaussians to {a.out}")
    if a.scene:
        from .data import load_colmap_scene
        from .splat_format import save_cameras_json
        scene = load_colmap_scene(a.scene, images=a.images, test_every=0)
        out = str(a.out).removesuffix(".splat") + ".cameras.json"
        save_cameras_json(scene.train_cams, model.means.detach(), out)
        print(f"wrote {out}")


def main(argv=None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print("usage: gs {train,render,export} ...")
        return
    cmd, rest = argv[0], argv[1:]
    if cmd == "train":
        from .train import main as train_main
        train_main(rest)
    elif cmd == "render":
        _render(rest)
    elif cmd == "export":
        _export(rest)
    else:
        raise SystemExit(f"unknown command {cmd!r}")


if __name__ == "__main__":
    main()
