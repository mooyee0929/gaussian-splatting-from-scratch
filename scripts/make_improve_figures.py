"""Figures for the README "Improvements" section, light and dark, into assets/improve_*.png.

Inputs (all produced by the improvement jobs; a missing input just skips its figure):
  results/improve/accuracy_7k.json        scripts/summarize_improve.py
  results/improve/profile_<scene>30k.json scripts/profile_improve.py
  results/improve/prune_<scene>30k.json   scripts/prune_finetune.py
  results/bench/<scene>_gsplat_30000_images_4.json  (gsplat reference points)

Usage: python scripts/make_improve_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
IMP = ROOT / "results/improve"

# Reference palette (dataviz skill), slots 1-4 in fixed order; validated for both surfaces.
THEMES = {
    "light": dict(surface="#ffffff", text="#191919", text2="#666666", grid="#e6e6e6",
                  s=["#257de0", "#f47230", "#00b894", "#f2a600"]),
    "dark": dict(surface="#191919", text="#efefef", text2="#9c9c9c", grid="#333333",
                 s=["#338ced", "#e76624", "#00a888", "#d28e05"]),
}

# Accuracy configurations in display order, with the README's short description.
ACC = [
    ("gsplat", "gsplat renderer"),
    ("a999", "alpha clamp 0.999"),
    ("bboxg", "opacity-aware bbox"),
    ("a999bboxg", "both of the above"),
    ("absgs", "AbsGS densify"),
    ("mip3d", "Mip 3D filter"),
    ("exact", "speed: exact"),
    ("fast", "speed: + sparse Adam"),
]   # exposure (3 outdoor scenes, -1.1 dB) is reported in the README table, not drawn: it would
    # compress every other row's axis.
SPEED = [
    ("baseline", "baseline"),
    ("sh_split", "SH split (no cat)"),
    ("fused_adam", "fused Adam"),
    ("fused_ssim", "fused SSIM"),
    ("selective_adam", "sparse Adam"),
    ("all_exact", "exact: split + fused Adam + SSIM"),
    ("all", "fast: split + sparse Adam + SSIM"),
    ("gsplat", "gsplat 1.5.3"),
]


def _load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def _fig(th, w, h):
    plt.rcParams["font.family"] = "DejaVu Sans"
    return plt.figure(figsize=(w, h), dpi=150, facecolor=th["surface"])


def _style(ax, th, grid="x"):
    ax.set_facecolor(th["surface"])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(th["grid"])
    ax.tick_params(colors=th["text2"], length=0, labelsize=9)
    ax.grid(axis=grid, color=th["grid"], linewidth=1)
    ax.set_axisbelow(True)


def _save(fig, name, theme):
    ASSETS.mkdir(exist_ok=True)
    fig.savefig(ASSETS / f"{name}_{theme}.png", facecolor=fig.get_facecolor(),
                bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


# ---------------------------------------------------------------- accuracy deltas with CIs

def chart_accuracy(th, theme, acc):
    rows = {m: {r["config"]: r for r in acc["rows"][m]} for m in ("psnr", "ssim", "lpips")}
    cfgs = [(c, lab) for c, lab in ACC if c in rows["psnr"] and "delta" in rows["psnr"][c]]
    if not cfgs:
        return
    floor = {nf["metric"]: nf["pooled_seed_std"] for nf in acc["noise_floor"]
             if nf["config"] == acc["ref"]}
    fig = _fig(th, 9.6, 0.42 * len(cfgs) + 1.5)
    titles = {"psnr": "ΔPSNR (dB)  · higher is better", "ssim": "ΔSSIM  · higher is better",
              "lpips": "ΔLPIPS  · lower is better"}
    y = np.arange(len(cfgs))[::-1]
    for k, m in enumerate(("psnr", "ssim", "lpips")):
        ax = fig.add_subplot(1, 3, k + 1)
        _style(ax, th)
        if floor.get(m):
            ax.axvspan(-floor[m], floor[m], color=th["grid"], alpha=0.8, lw=0, zorder=1)
        ax.axvline(0, color=th["text2"], linewidth=1.2, linestyle=(0, (6, 4)), zorder=2)
        for yi, (c, _) in zip(y, cfgs):
            r = rows[m][c]
            col = th["s"][1] if c == "gsplat" else th["s"][0]
            lo, hi = r["delta_ci95"]
            ax.plot([lo, hi], [yi, yi], color=col, linewidth=2, solid_capstyle="round", zorder=3)
            ax.scatter([r["delta"]], [yi], s=56, color=col, edgecolors=th["surface"],
                       linewidths=2, zorder=4)
        ax.set_yticks(y, [lab for _, lab in cfgs] if k == 0 else [""] * len(cfgs),
                      color=th["text"], fontsize=9)
        ax.set_title(titles[m], color=th["text"], fontsize=10, loc="left")
        lim = max(max(abs(v) for v in rows[m][c]["delta_ci95"]) for c, _ in cfgs)
        lim = max(lim, floor.get(m) or 0) * 1.15
        ax.set_xlim(-lim, lim)
    fig.text(0.0, -0.04, "Each row: mean over 7 scenes of the paired difference to our baseline "
             "(same scene and seed), 95% hierarchical bootstrap CI over scenes and seeds. "
             "Grey band: ±1 seed s.d. of the baseline.", color=th["text2"], fontsize=8)
    _save(fig, "improve_accuracy", theme)


# ---------------------------------------------------------------- training step time

def chart_speed(th, theme, profs):
    scenes = [s for s in ("garden", "bonsai") if s in profs]
    if not scenes:
        return
    cfgs = [(c, lab) for c, lab in SPEED if all(c in profs[s]["configs"] for s in scenes)]
    fig = _fig(th, 8.0, 0.42 * len(cfgs) + 1.2)
    ax = fig.add_subplot(111)
    _style(ax, th)
    y = np.arange(len(cfgs))[::-1].astype(float)
    h = 0.36
    for k, s in enumerate(scenes):
        p = profs[s]
        n = p["configs"]["baseline"]["num_gaussians"] / 1e6
        vals = [p["configs"][c]["step_ms_median"] for c, _ in cfgs]
        yy = y + (h / 2 + 0.02) * (1 if k == 0 else -1)
        ax.barh(yy, vals, height=h, color=th["s"][k], label=f"{s} 30k ({n:.2f}M Gaussians)",
                edgecolor=th["surface"], linewidth=1)
        for yi, v in zip(yy, vals):
            ax.text(v + 0.8, yi, f"{v:.1f}", va="center", fontsize=8, color=th["text2"])
    ax.set_yticks(y, [lab for _, lab in cfgs], color=th["text"], fontsize=9)
    ax.set_xlabel("full training step, median ms (V100)  · shorter is faster", color=th["text2"],
                  fontsize=9)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
              labelcolor=th["text"], fontsize=9)
    _save(fig, "improve_speed", theme)


# ---------------------------------------------------------------- accuracy vs train time Pareto

def _frontier(pts):
    """Indices of points not dominated (lower x and higher y)."""
    keep = []
    for i, (x, yv) in enumerate(pts):
        if not any((x2 <= x and y2 >= yv) and (x2, y2) != (x, yv) for x2, y2 in pts):
            keep.append(i)
    return sorted(keep, key=lambda i: pts[i][0])


def _spread(ys, gap):
    """Shift label y positions apart by at least ``gap`` while keeping their order."""
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)
    for a, b in zip(order[:-1], order[1:]):
        if out[b] - out[a] < gap:
            out[b] = out[a] + gap
    return out


def chart_pareto_time(th, theme, acc):
    """Accuracy vs training time. Each configuration is placed at the baseline's mean plus its
    paired mean difference (same scenes and seeds), so configurations run on a subset of scenes
    (exposure: outdoor only) or with unequal seed counts stay comparable."""
    psnr = {r["config"]: r for r in acc["rows"]["psnr"]}
    tt = {r["config"]: r for r in acc["rows"]["train_time_s"]}
    names = dict([("base", "baseline")] + ACC)
    ref = acc["ref"]
    if ref not in psnr or ref not in tt:
        return
    cfgs = [c for c in names if c == ref or ("delta" in psnr.get(c, {}) and "delta" in tt.get(c, {}))]
    if len(cfgs) < 2:
        return
    fig = _fig(th, 7.6, 4.4)
    ax = fig.add_subplot(111)
    _style(ax, th, grid="both")
    def pos(c):
        if c == ref:
            return tt[c]["mean"], psnr[c]["mean"], None
        return (tt[ref]["mean"] + tt[c]["delta"], psnr[ref]["mean"] + psnr[c]["delta"],
                [psnr[ref]["mean"] + v for v in psnr[c]["delta_ci95"]])
    P = {c: pos(c) for c in cfgs}
    pts = [(P[c][0], P[c][1]) for c in cfgs]
    fr = _frontier(pts)
    ax.plot([pts[i][0] for i in fr], [pts[i][1] for i in fr], color=th["text2"], lw=1.2,
            linestyle=(0, (4, 3)), zorder=2, label="Pareto front")
    for c in cfgs:
        x, yv, ci = P[c]
        col = th["s"][1] if c == "gsplat" else th["s"][0]
        if ci:
            ax.plot([x, x], ci, color=col, lw=1.5, alpha=0.6, zorder=3)
        ax.scatter([x], [yv], s=60, color=col, edgecolors=th["surface"], linewidths=2, zorder=4)
    ys = [P[c][1] for c in cfgs]
    gap = (max(ys) - min(ys) + 0.2) * 0.075
    ly = _spread(ys, gap)
    for c, l in zip(cfgs, ly):
        x, yv, _ = P[c]
        ax.annotate(names[c], (x, yv), xytext=(x + 6, l), textcoords="data", fontsize=8,
                    color=th["text"], va="center",
                    arrowprops=dict(arrowstyle="-", color=th["grid"], lw=0.8, shrinkA=0, shrinkB=4))
    xs = [p[0] for p in pts]
    ax.set_xlim(min(xs) - 8, max(xs) + 40)
    ax.set_xlabel("7k-iteration training time, mean over scenes (s, V100)  · left is faster",
                  color=th["text2"], fontsize=9)
    ax.set_ylabel("test PSNR (dB): baseline mean + paired Δ", color=th["text2"], fontsize=9)
    ax.legend(loc="lower right", frameon=False, labelcolor=th["text"], fontsize=8)
    fig.text(0.0, -0.05, "Vertical bars: 95% CI of the paired PSNR difference. Times exclude "
             "two runs that included a one-off CUDA extension build.", color=th["text2"], fontsize=8)
    _save(fig, "improve_pareto_time", theme)


# ---------------------------------------------------------------- pruning Pareto

def chart_prune(th, theme, prunes):
    if not prunes:
        return
    fig = _fig(th, 10.0, 4.0)
    axes = [fig.add_subplot(1, 2, k + 1) for k in range(2)]
    for ax, (key, xlabel) in zip(axes, (("size_mb", "model size (MB, float32 .ply)  · log scale"),
                                        ("render_fps", "test-view render FPS (V100)"))):
        _style(ax, th, grid="both")
        for k, (s, d) in enumerate(prunes.items()):
            rows = sorted(d["rows"], key=lambda r: r[key])
            x = [r[key] for r in rows]
            yv = [r["psnr"] for r in rows]
            col = th["s"][k]
            ax.plot(x, yv, color=col, lw=2, zorder=3, label=s)
            ax.scatter(x, yv, s=36, color=col, edgecolors=th["surface"], linewidths=1.5, zorder=4)
            ref = _load(ROOT / f"results/bench/{s}_gsplat_30000_images_4.json")
            if ref is not None:
                xr = ref["num_gaussians"] * 62 * 4 / 1e6 if key == "size_mb" else ref.get("render_fps")
                if xr:
                    ax.scatter([xr], [ref["psnr"]], s=60, marker="D", facecolor="none",
                               edgecolors=col, linewidths=1.5, zorder=4)
            end = max(rows, key=lambda r: r[key]) if key == "render_fps" else rows[-1]
            ax.annotate(s, (end[key], end["psnr"]), xytext=(6, 0), textcoords="offset points",
                        fontsize=8, color=th["text"], va="center")
        if key == "size_mb":
            ax.set_xscale("log")
        ax.set_xlabel(xlabel, color=th["text2"], fontsize=9)
    axes[0].set_ylabel("test PSNR (dB)", color=th["text2"], fontsize=9)
    axes[0].legend(loc="lower center", bbox_to_anchor=(1.1, 1.0), ncol=4, frameon=False,
                   labelcolor=th["text"], fontsize=9)
    fig.text(0.0, -0.06, "Points: 0/30/50/66/80/90% of the 30k model pruned by blending-weight "
             "importance, then 3k fine-tuning iterations. Hollow diamonds: gsplat 30k.",
             color=th["text2"], fontsize=8)
    _save(fig, "improve_prune", theme)


def main() -> None:
    acc = _load(IMP / "accuracy_7k.json")
    profs = {s: d for s in ("garden", "bonsai") if (d := _load(IMP / f"profile_{s}30k.json"))}
    prunes = {s: d for s in ("garden", "bicycle", "bonsai", "counter")
              if (d := _load(IMP / f"prune_{s}30k.json"))}
    for theme, th in THEMES.items():
        if acc:
            chart_accuracy(th, theme, acc)
            chart_pareto_time(th, theme, acc)
        chart_speed(th, theme, profs)
        chart_prune(th, theme, prunes)
    print("wrote", sorted(p.name for p in ASSETS.glob("improve_*.png")))


if __name__ == "__main__":
    main()
