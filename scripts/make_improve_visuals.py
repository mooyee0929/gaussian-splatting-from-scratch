"""Image visuals for the README "Improvements" section (photos and animations, not charts).

Inputs are saved renders only (no training): the held-out test renders that every sweep run
writes (left half ground truth, right half render) under $GS_OUT/<tag>/renders, and the pruned
models' renders and orbit frames written by greatlakes/visuals.sbatch under $GS_VIS.

Outputs (assets/):
  improve_absgs_crops.jpg    AbsGS vs baseline where it helps (stump) and where it hurts (room)
  improve_bbox_crop.jpg      --bbox gsplat vs baseline with an error-difference heatmap
  improve_prune_crops.jpg    garden / bonsai at 0%, 66%, 80% pruned
  improve_prune_orbit.webp   garden orbit, 0% vs 66% pruned, side by side
  improve_summary_{light,dark}.png  before/after panel

Crops are native-resolution windows (no resampling) placed where the per-pixel error difference
between the two models is largest, so they show the effect at its most visible; the labels give
the full-test-set metrics so the crop is not mistaken for the average.

Usage: python scripts/make_improve_visuals.py [--only absgs,bbox,prune,orbit,summary]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
RUNS = ROOT / "results/improve/runs"
SCR = Path(f"/scratch/cse584f26_class_root/cse584f26_class/{os.environ.get('USER', '')}")
GS_OUT = Path(os.environ.get("GS_OUT", SCR / "gs_improve"))
GS_VIS = Path(os.environ.get("GS_VIS", SCR / "gs_visuals"))
FONT_DIR = Path(__import__("matplotlib").get_data_path()) / "fonts/ttf"
CW, CH = 420, 280   # crop size, as in assets/compare_crops.jpg


def _font(size, bold=False):
    return ImageFont.truetype(str(FONT_DIR / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


def halves(path: Path):
    a = np.asarray(Image.open(path).convert("RGB"))
    w = a.shape[1] // 2
    return a[:, :w], a[:, w:]


def psnr(a, b):
    d = (a.astype(np.float32) - b.astype(np.float32)) / 255.0
    return float(-10 * np.log10((d ** 2).mean()))


def run(tag):
    return json.loads((RUNS / f"{tag}.json").read_text())


def best_window(score: np.ndarray, w=CW, h=CH):
    """Top-left corner of the w x h window with the largest sum of ``score`` (integral image)."""
    S = np.pad(score, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    tot = S[h:, w:] - S[:-h, w:] - S[h:, :-w] + S[:-h, :-w]
    y, x = np.unravel_index(np.argmax(tot), tot.shape)
    return int(x), int(y)


def grid(rows, row_labels, col_labels, out: Path, quality=86):
    """Rows of equal-size crops with a bold header row and a grey caption above each row."""
    pad, head, lab_h = 6, 34, 26
    w = rows[0][0].shape[1]
    W = len(col_labels) * w + (len(col_labels) + 1) * pad
    H = head + sum(r[0].shape[0] + lab_h + pad for r in rows) + pad
    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)
    for j, c in enumerate(col_labels):
        x = pad + j * (w + pad)
        d.text((x + w / 2, head / 2 + 2), c, fill="#191919", font=_font(16, True), anchor="mm")
    y = head
    for r, lab in zip(rows, row_labels):
        d.text((pad, y + lab_h / 2 + 1), lab, fill="#666666", font=_font(14), anchor="lm")
        y += lab_h
        for j, im in enumerate(r):
            canvas.paste(Image.fromarray(im), (pad + j * (w + pad), y))
        y += r[0].shape[0] + pad
    canvas.save(out, quality=quality, optimize=True, progressive=True)
    print(f"{out.name}: {canvas.size[0]}x{canvas.size[1]}, {out.stat().st_size / 1e3:.0f} KB")


def err_heat(gt, a, b, vmax=0.15):
    """Diverging map of |err_a| - |err_b| per pixel: blue where b is closer to GT, orange where a
    is; grey = no difference. Uses the reference palette's diverging poles."""
    ea = np.abs(gt.astype(np.float32) - a.astype(np.float32)).mean(-1) / 255.0
    eb = np.abs(gt.astype(np.float32) - b.astype(np.float32)).mean(-1) / 255.0
    t = np.clip((ea - eb) / vmax, -1, 1)[..., None]
    mid = np.array([0.93, 0.93, 0.93])
    pos = np.array([0x25, 0x7d, 0xe0]) / 255.0   # b better
    neg = np.array([0xf4, 0x72, 0x30]) / 255.0   # a better
    rgb = np.where(t >= 0, mid + t * (pos - mid), mid + (-t) * (neg - mid))
    return (rgb * 255).astype(np.uint8)


# ---------------------------------------------------------------- AbsGS

def absgs():
    cases = [("stump", 1, 2, "helps"), ("room", 1, 0, "hurts")]
    rows, labels = [], []
    for sc, seed, k, verdict in cases:
        gt, b = halves(GS_OUT / f"base_{sc}_s{seed}/renders/test_{k:02d}.png")
        _, x = halves(GS_OUT / f"absgs_{sc}_s{seed}/renders/test_{k:02d}.png")
        eb = np.abs(gt.astype(np.float32) - b).mean(-1)
        ex = np.abs(gt.astype(np.float32) - x).mean(-1)
        x0, y0 = best_window(eb - ex if verdict == "helps" else ex - eb)
        crop = lambda im: im[y0:y0 + CH, x0:x0 + CW]
        rb, rx = run(f"base_{sc}_s{seed}"), run(f"absgs_{sc}_s{seed}")
        dv = psnr(gt, x) - psnr(gt, b)
        rows.append([crop(gt), crop(b), crop(x)])
        labels.append(f"{sc} (AbsGS {verdict}): this view ΔPSNR {dv:+.2f} dB · all test views "
                      f"ΔPSNR {rx['psnr'] - rb['psnr']:+.2f} dB, SSIM {rb['ssim']:.3f}→{rx['ssim']:.3f}, "
                      f"LPIPS {rb['lpips']:.3f}→{rx['lpips']:.3f}")
    grid(rows, labels, ["Ground truth (held-out)", "Baseline", "AbsGS (--absgrad)"],
         ASSETS / "improve_absgs_crops.jpg")


# ---------------------------------------------------------------- bbox

def bbox():
    sc, seed, k = "counter", 2, 1
    gt, b = halves(GS_OUT / f"base_{sc}_s{seed}/renders/test_{k:02d}.png")
    _, x = halves(GS_OUT / f"bboxg_{sc}_s{seed}/renders/test_{k:02d}.png")
    eb = np.abs(gt.astype(np.float32) - b).mean(-1)
    ex = np.abs(gt.astype(np.float32) - x).mean(-1)
    x0, y0 = best_window(eb - ex)
    crop = lambda im: im[y0:y0 + CH, x0:x0 + CW]
    rb, rx = run(f"base_{sc}_s{seed}"), run(f"bboxg_{sc}_s{seed}")
    dv = psnr(gt, x) - psnr(gt, b)
    print(f"bbox crop at ({x0},{y0}); window mean |err| base {eb[y0:y0+CH, x0:x0+CW].mean():.2f}, "
          f"bboxg {ex[y0:y0+CH, x0:x0+CW].mean():.2f} (0-255)")
    grid([[crop(gt), crop(b), crop(x), crop(err_heat(gt, b, x))]],
         [f"{sc}, held-out view {k}: this view ΔPSNR {dv:+.2f} dB · all test views "
          f"ΔPSNR {rx['psnr'] - rb['psnr']:+.2f} dB (7-scene mean over 3 seeds: +0.06 dB)"],
         ["Ground truth (held-out)", "Baseline (paper 3σ square)", "--bbox gsplat",
          "error difference (blue: bbox closer)"], ASSETS / "improve_bbox_crop.jpg")


# ---------------------------------------------------------------- pruning stills

def prune():
    crops = {"garden": None, "bonsai": None}
    ratios = ["0", "0.66", "0.8"]
    rows, labels = [], []
    for sc in crops:
        meta = json.loads((ROOT / f"results/improve/prune_{sc}30k_visual.json").read_text())
        by = {f"{r['prune_ratio']:g}": r for r in meta["rows"]}
        ims = {}
        for r in ratios:
            gt, ims[r] = halves(GS_VIS / f"prune/{sc}/r{r}/renders/test_00.png")
        e0 = np.abs(gt.astype(np.float32) - ims["0"]).mean(-1)
        e8 = np.abs(gt.astype(np.float32) - ims["0.8"]).mean(-1)
        x0, y0 = best_window(e8 - e0)    # where 80% pruning loses the most
        crop = lambda im: im[y0:y0 + CH, x0:x0 + CW]
        rows.append([crop(gt)] + [crop(ims[r]) for r in ratios])
        labels.append(f"{sc} 30k, held-out view 0 · " + " | ".join(
            f"{float(r) * 100:.0f}%: {by[r]['psnr']:.2f} dB, {by[r]['size_mb']:.0f} MB, "
            f"{by[r]['render_fps']:.0f} FPS" for r in ratios))
    grid(rows, labels, ["Ground truth (held-out)", "0% pruned", "66% pruned", "80% pruned"],
         ASSETS / "improve_prune_crops.jpg")


def orbit(width=400, fps=20, max_mb=2.9):
    sc = "garden"
    meta = json.loads((ROOT / f"results/improve/prune_{sc}30k_visual.json").read_text())
    by = {f"{r['prune_ratio']:g}": r for r in meta["rows"]}
    a_files = sorted((GS_VIS / f"orbit/{sc}_r0").glob("orbit_*.png"))
    b_files = sorted((GS_VIS / f"orbit/{sc}_r0.66").glob("orbit_*.png"))
    assert a_files and len(a_files) == len(b_files)
    frames = []
    for fa, fb in zip(a_files, b_files):
        ia, ib = Image.open(fa).convert("RGB"), Image.open(fb).convert("RGB")
        h = int(round(ia.height * width / ia.width))
        ia, ib = ia.resize((width, h), Image.LANCZOS), ib.resize((width, h), Image.LANCZOS)
        bar = 24
        c = Image.new("RGB", (2 * width + 4, h + bar), "white")
        c.paste(ia, (0, bar))
        c.paste(ib, (width + 4, bar))
        d = ImageDraw.Draw(c)
        for x, r in ((0, "0"), (width + 4, "0.66")):
            d.text((x + width / 2, bar / 2 + 1),
                   f"{float(r) * 100:.0f}% pruned · {by[r]['num_gaussians'] / 1e6:.2f}M · "
                   f"{by[r]['size_mb']:.0f} MB · {by[r]['psnr']:.2f} dB",
                   fill="#191919", font=_font(13, True), anchor="mm")
        frames.append(c)
    out = ASSETS / "improve_prune_orbit.webp"
    for q in (70, 60, 50, 40, 30):
        frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 / fps),
                       loop=0, quality=q, method=6)
        if out.stat().st_size / 1e6 <= max_mb:
            break
    print(f"{out.name}: {len(frames)} frames, quality {q}, {out.stat().st_size / 1e6:.2f} MB")


# ---------------------------------------------------------------- summary panel

THEMES = {
    "light": dict(surface="#ffffff", card="#f5f5f5", text="#191919", text2="#666666", s1="#257de0"),
    "dark": dict(surface="#191919", card="#262626", text="#efefef", text2="#9c9c9c", s1="#338ced"),
}


def summary():
    acc = json.loads((ROOT / "results/improve/accuracy_7k.json").read_text())
    rows = {m: {r["config"]: r for r in acc["rows"][m]} for m in ("psnr", "train_time_s")}
    t0, t1 = rows["train_time_s"]["base"]["mean"], rows["train_time_s"]["base"]["mean"] + rows["train_time_s"]["exact"]["delta"]
    ex = rows["psnr"]["exact"]
    bb = rows["psnr"]["bboxg"]
    pr = {s: json.loads((ROOT / f"results/improve/prune_{s}30k.json").read_text()) for s in ("garden", "bonsai", "counter", "bicycle")}
    g = {f"{r['prune_ratio']:g}": r for r in pr["garden"]["rows"]}
    fps = [({f"{r['prune_ratio']:g}": r for r in d["rows"]}) for d in pr.values()]
    fps_x = [f["0.66"]["render_fps"] / f["0"]["render_fps"] for f in fps]
    dps = [f["0.66"]["psnr"] - f["0"]["psnr"] for f in fps]
    tiles = [
        ("Training time, 7k iters", f"{t0:.1f} s → {t1:.1f} s", f"{t0 / t1:.2f}× faster · ΔPSNR {ex['delta']:+.3f} dB "
         f"[{ex['delta_ci95'][0]:+.2f}, {ex['delta_ci95'][1]:+.2f}]", "--sh-split --adam fused --ssim fused"),
        ("Accuracy, 7k (7 scenes × 3 seeds)", f"{bb['delta']:+.3f} dB", f"95% CI [{bb['delta_ci95'][0]:+.3f}, "
         f"{bb['delta_ci95'][1]:+.3f}] · better on {bb['scenes_better']}/7 scenes", "--bbox gsplat"),
        ("Model size, 66% pruned", f"{g['0']['size_mb']:.0f} → {g['0.66']['size_mb']:.0f} MB",
         f"garden · ΔPSNR {min(dps):+.2f} to {max(dps):+.2f} dB over 4 scenes", "scripts/prune_finetune.py"),
        ("Render FPS, 66% pruned", f"{min(fps_x):.1f}–{max(fps_x):.1f}× faster",
         f"garden {g['0']['render_fps']:.0f} → {g['0.66']['render_fps']:.0f} FPS (V100)", "scripts/prune_finetune.py"),
    ]
    for theme, th in THEMES.items():
        S = 2   # supersample for crisp text
        tw, thh, gap = 380 * S, 150 * S, 12 * S
        W, H = 4 * tw + 5 * gap, thh + 2 * gap
        im = Image.new("RGB", (W, H), th["surface"])
        d = ImageDraw.Draw(im)
        for i, (title, big, sub, flag) in enumerate(tiles):
            x, y = gap + i * (tw + gap), gap
            d.rounded_rectangle((x, y, x + tw, y + thh), radius=10 * S, fill=th["card"])
            d.text((x + 18 * S, y + 16 * S), title, fill=th["text2"], font=_font(14 * S))
            d.text((x + 18 * S, y + 40 * S), big, fill=th["text"], font=_font(30 * S, True))
            d.text((x + 18 * S, y + 90 * S), sub, fill=th["text2"], font=_font(12 * S))
            d.text((x + 18 * S, y + 116 * S), flag, fill=th["s1"], font=_font(12 * S))
        im = im.resize((W // S, H // S), Image.LANCZOS)
        out = ASSETS / f"improve_summary_{theme}.png"
        im.save(out, optimize=True)
        print(f"{out.name}: {im.size}, {out.stat().st_size / 1e3:.0f} KB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="absgs,bbox,prune,orbit,summary")
    a = ap.parse_args()
    for name in a.only.split(","):
        globals()[name]()


if __name__ == "__main__":
    main()
