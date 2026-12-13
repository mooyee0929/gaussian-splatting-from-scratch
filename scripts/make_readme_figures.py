"""Build the README figures in assets/ from results/*.json and the saved test renders.

Every number drawn comes from results/bench/*.json, results/profile_*.json or the training
histories in outputs/*/history.json; images come from outputs/*/renders (left half ground
truth, right half the render) and, for the animations, from frames written by
scripts/render_orbit.py.

Usage:
    python scripts/make_readme_figures.py                       # charts + comparisons
    python scripts/make_readme_figures.py --frames /path/frames # also the orbit animations
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
SCENES = ["bicycle", "garden", "stump", "room", "counter", "kitchen", "bonsai"]
FONT = Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"
FONT_B = Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf"

# Reference palette (dataviz skill): slot 1 blue, slot 2 orange; text and grid tokens.
THEMES = {
    "light": dict(surface="#ffffff", text="#191919", text2="#666666", grid="#e6e6e6",
                  s1="#257de0", s2="#f47230"),
    "dark": dict(surface="#191919", text="#efefef", text2="#9c9c9c", grid="#333333",
                 s1="#338ced", s2="#e76624"),
}


def bench(scene: str, backend: str, iters: int) -> dict:
    return json.loads((ROOT / f"results/bench/{scene}_{backend}_{iters}_images_4.json").read_text())


# ---------------------------------------------------------------- charts

def _style(ax, th):
    ax.set_facecolor(th["surface"])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(th["grid"])
    ax.tick_params(colors=th["text2"], length=0, labelsize=10)
    ax.grid(axis="x", color=th["grid"], linewidth=1)
    ax.set_axisbelow(True)


def _fig(th, w, h):
    fig = plt.figure(figsize=(w, h), dpi=150, facecolor=th["surface"])
    plt.rcParams["font.family"] = "DejaVu Sans"
    return fig


def chart_psnr_delta(th, out):
    fig = _fig(th, 7.2, 3.9)
    ax = fig.add_subplot(111)
    _style(ax, th)
    rows = SCENES + ["mean (7 scenes)"]
    y = np.arange(len(rows))[::-1]
    for iters, color, dy, label in ((7000, th["s1"], 0.13, "7k schedule"),
                                    (30000, th["s2"], -0.13, "30k schedule")):
        d = [bench(s, "cuda", iters)["psnr"] - bench(s, "gsplat", iters)["psnr"] for s in SCENES]
        d.append(float(np.mean(d)))
        ax.scatter(d, y + dy, s=64, color=color, edgecolors=th["surface"], linewidths=2,
                   zorder=3, label=label)
    ax.axvline(0, color=th["text2"], linewidth=1.5, linestyle=(0, (6, 4)), zorder=2)
    ax.set_yticks(y, rows, color=th["text"])
    ax.set_xlabel("PSNR difference, ours − gsplat (dB)  ·  right of 0 = ours higher",
                  color=th["text2"], fontsize=10)
    lim = 1.0
    ax.set_xlim(-lim, lim)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
              labelcolor=th["text"], fontsize=10)
    fig.tight_layout()
    fig.savefig(out, facecolor=th["surface"])
    plt.close(fig)


def chart_training(th, out):
    hist = {b: json.loads((ROOT / f"outputs/garden_{b}_30000_images_4/history.json").read_text())
            for b in ("cuda", "gsplat")}
    fig = _fig(th, 7.2, 3.3)
    axes = fig.subplots(1, 2)
    names = {"cuda": "ours (CUDA)", "gsplat": "gsplat 1.5.3"}
    colors = {"cuda": th["s1"], "gsplat": th["s2"]}
    for ax in axes:
        _style(ax, th)
        ax.grid(axis="y", color=th["grid"], linewidth=1)
    for b, h in hist.items():
        it = np.array([r["iter"] for r in h])
        ps = np.array([r["psnr_train_view"] for r in h])
        k = 10  # rolling mean over 10 logged steps (1,000 iterations)
        sm = np.convolve(ps, np.ones(k) / k, mode="valid")
        axes[0].plot(it[k - 1:], sm, color=colors[b], linewidth=2, label=names[b],
                     solid_capstyle="round")
        axes[1].plot(it, np.array([r["num"] for r in h]) / 1e6, color=colors[b], linewidth=2,
                     label=names[b], solid_capstyle="round")
    axes[0].set_title("Training-view PSNR (dB, rolling mean)", color=th["text"], fontsize=10, loc="left")
    axes[1].set_title("Gaussians (millions)", color=th["text"], fontsize=10, loc="left")
    for ax in axes:
        ax.set_xlabel("iteration", color=th["text2"], fontsize=9)
        ax.set_xticks([0, 10000, 20000, 30000], ["0", "10K", "20K", "30K"])
    axes[1].legend(loc="lower right", frameon=False, labelcolor=th["text"], fontsize=9)
    fig.suptitle("garden, 30k schedule", color=th["text2"], fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, facecolor=th["surface"])
    plt.close(fig)


def _hbar(ax, y, left, width, color, th, h=0.36):
    ax.barh(y, width, left=left, height=h, color=color, edgecolor=th["surface"], linewidth=2)


def chart_step(th, out):
    v1 = json.loads((ROOT / "results/profile_step_garden_v1.json").read_text())["ms"]
    v3 = json.loads((ROOT / "results/profile_step_garden_v3.json").read_text())["ms"]
    rows = [("before: grouped-conv SSIM", v1["loss_fwd_bwd_only"], v1["full_step"]["cuda"]),
            ("after: separable SSIM", v3["loss_fwd_bwd_only"], v3["full_step"]["cuda"])]
    fig = _fig(th, 7.2, 3.0)
    ax = fig.add_subplot(111)
    _style(ax, th)
    for i, (name, loss, full) in enumerate(rows):
        y = 1 - i
        _hbar(ax, y, 0, loss, th["s2"], th)
        _hbar(ax, y, loss, full - loss, th["s1"], th)
        ax.text(full + 4, y, f"{full:.0f} ms", va="center", color=th["text"], fontsize=10)
    ax.set_yticks([1, 0], [r[0] for r in rows], color=th["text"])
    ax.set_xlim(0, 270)
    ax.set_xlabel("ms per training step (garden, 1.57M Gaussians, 1297×840, V100)",
                  color=th["text2"], fontsize=9)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=th["s2"], label="L1 + SSIM loss, forward + backward"),
                       Patch(color=th["s1"], label="everything else (render, backward, Adam)")],
              loc="upper center", bbox_to_anchor=(0.45, -0.38), ncol=1, frameon=False,
              labelcolor=th["text"], fontsize=9)
    fig.tight_layout()
    fig.savefig(out, facecolor=th["surface"])
    plt.close(fig)


def chart_render(th, out):
    p = json.loads((ROOT / "results/profile_garden_30000_images_4.json").read_text())["backends"]
    rows = [("ours (CUDA projection + raster)", p["cuda"]),
            ("gsplat 1.5.3", p["gsplat"]),
            ("PyTorch projection + our CUDA raster", p["cuda_raster"])]
    fig = _fig(th, 7.2, 2.7)
    ax = fig.add_subplot(111)
    _style(ax, th)
    for i, (name, r) in enumerate(rows):
        y = 2 - i
        _hbar(ax, y + 0.19, 0, r["forward_ms"], th["s1"], th, h=0.34)
        _hbar(ax, y - 0.19, 0, r["forward_backward_ms"], th["s2"], th, h=0.34)
        ax.text(r["forward_ms"] + 6, y + 0.19, f"{r['forward_ms']:.1f}", va="center",
                color=th["text"], fontsize=9)
        ax.text(r["forward_backward_ms"] + 6, y - 0.19, f"{r['forward_backward_ms']:.1f}",
                va="center", color=th["text"], fontsize=9)
    ax.set_yticks([2, 1, 0], [r[0] for r in rows], color=th["text"])
    ax.set_xlim(0, 760)
    ax.set_xlabel("ms per view (garden 30k model, 5.36M Gaussians, 1297×840, V100)",
                  color=th["text2"], fontsize=9)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=th["s1"], label="forward"),
                       Patch(color=th["s2"], label="forward + backward")],
              loc="upper right", frameon=False, labelcolor=th["text"], fontsize=9)
    fig.tight_layout()
    fig.savefig(out, facecolor=th["surface"])
    plt.close(fig)


# ---------------------------------------------------------------- image comparisons

def _halves(scene, backend, k=0):
    a = np.asarray(Image.open(ROOT / f"outputs/{scene}_{backend}_30000_images_4/renders/test_{k:02d}.png"))
    w = a.shape[1] // 2
    return a[:, :w], a[:, w:]


def _font(size, bold=False):
    return ImageFont.truetype(str(FONT_B if bold else FONT), size)


def _labelled_grid(rows, row_labels, col_labels, out, cell_w, quality=85):
    """rows: list of lists of HxWx3 arrays (same size within a row)."""
    pad, head, side = 6, 34, 0
    cells = [[Image.fromarray(c) for c in r] for r in rows]
    scale = [cell_w / r[0].width for r in cells]
    heights = [int(round(r[0].height * s)) for r, s in zip(cells, scale)]
    lab_h = 26
    W = len(col_labels) * cell_w + (len(col_labels) + 1) * pad + side
    H = head + sum(h + lab_h + pad for h in heights) + pad
    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)
    for j, c in enumerate(col_labels):
        x = side + pad + j * (cell_w + pad)
        d.text((x + cell_w / 2, head / 2 + 2), c, fill="#191919", font=_font(18, True), anchor="mm")
    y = head
    for r, s, h, lab in zip(cells, scale, heights, row_labels):
        d.text((side + pad, y + lab_h / 2 + 1), lab, fill="#666666", font=_font(15), anchor="lm")
        y += lab_h
        for j, im in enumerate(r):
            x = side + pad + j * (cell_w + pad)
            canvas.paste(im.resize((cell_w, h), Image.LANCZOS), (x, y))
        y += h + pad
    canvas.save(out, quality=quality, optimize=True, progressive=True)


def comparisons():
    cols = ["Ground truth (held-out view)", "Ours (CUDA renderer)", "gsplat 1.5.3"]
    rows, labels = [], []
    for s in SCENES:
        gt, ours = _halves(s, "cuda")
        _, gs = _halves(s, "gsplat")
        rows.append([gt, ours, gs])
        po, pg = bench(s, "cuda", 30000)["psnr"], bench(s, "gsplat", 30000)["psnr"]
        labels.append(f"{s}  ·  test PSNR over all held-out views: ours {po:.2f} dB, gsplat {pg:.2f} dB")
    _labelled_grid(rows, labels, cols, ASSETS / "compare_all_scenes.jpg", cell_w=400, quality=82)

    # Native-resolution crops (no resampling) of the first held-out view.
    crops = [("garden", 640, 260), ("bicycle", 430, 470), ("kitchen", 480, 250), ("bonsai", 350, 230)]
    rows, labels = [], []
    for s, cx, cy in crops:
        gt, ours = _halves(s, "cuda")
        _, gs = _halves(s, "gsplat")
        x0, y0 = cx - 210, cy - 140
        rows.append([im[y0:y0 + 280, x0:x0 + 420] for im in (gt, ours, gs)])
        labels.append(f"{s}, 420×280 crop at training resolution (images_4)")
    _labelled_grid(rows, labels, cols, ASSETS / "compare_crops.jpg", cell_w=420, quality=88)


# ---------------------------------------------------------------- animations

def animations(frames: Path, width: int = 480, fps: int = 20, scenes: list[str] | None = None,
               max_mb: float = 2.9):
    """Animated WebP per scene; lower the quality until the file is under ``max_mb``."""
    for scene_dir in sorted(p for p in frames.iterdir() if p.is_dir()):
        if scenes and scene_dir.name not in scenes:
            continue
        files = sorted(scene_dir.glob("orbit_*.png"))
        if not files:
            continue
        ims = []
        for f in files:
            im = Image.open(f).convert("RGB")
            h = int(round(im.height * width / im.width))
            ims.append(im.resize((width, h), Image.LANCZOS))
        out = ASSETS / f"orbit_{scene_dir.name}.webp"
        for quality in (72, 62, 52, 42):
            ims[0].save(out, save_all=True, append_images=ims[1:], duration=int(1000 / fps),
                        loop=0, quality=quality, method=6)
            if out.stat().st_size / 1e6 <= max_mb:
                break
        print(f"{out.name}: {len(ims)} frames, quality {quality}, {out.stat().st_size / 1e6:.2f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=Path, default=None)
    ap.add_argument("--only-anim", action="store_true")
    ap.add_argument("--scenes", nargs="*", default=None, help="limit the animations to these scenes")
    a = ap.parse_args()
    ASSETS.mkdir(exist_ok=True)
    if not a.only_anim:
        for mode, th in THEMES.items():
            chart_psnr_delta(th, ASSETS / f"psnr_vs_gsplat_{mode}.png")
            chart_training(th, ASSETS / f"training_garden_{mode}.png")
            chart_step(th, ASSETS / f"train_step_{mode}.png")
            chart_render(th, ASSETS / f"render_time_{mode}.png")
        comparisons()
    if a.frames:
        animations(a.frames, scenes=a.scenes)
    for f in sorted(ASSETS.iterdir()):
        print(f"{f.name:32s} {f.stat().st_size / 1e6:6.2f} MB")


if __name__ == "__main__":
    main()
