"""Aggregate results/improve/runs/<config>_<scene>_s<seed>.json into accuracy tables with CIs.

For every configuration, metrics are paired with a reference configuration (default: ``base``,
our baseline) on the same (scene, seed): same initial points, same view order. Reported:
  * mean over scenes (each scene averaged over its seeds) of the metric and of the paired delta;
  * a 95% CI of the mean delta from a hierarchical bootstrap (resample scenes, then seeds
    within each scene), so both scene-to-scene and seed-to-seed variation are included;
  * the number of scenes whose seed-averaged delta favours the configuration;
  * the seed noise floor: pooled within-scene standard deviation of the baseline over seeds.

Usage: python scripts/summarize_improve.py [--iters 7000] [--ref base] [--out results/improve/accuracy]
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results/improve/runs"
METRICS = ("psnr", "ssim", "lpips", "num_gaussians", "train_time_s")
HIGHER_BETTER = {"psnr": True, "ssim": True, "lpips": False, "num_gaussians": False,
                 "train_time_s": False}
# Runs whose train_time_s includes a one-off JIT build of a CUDA extension (the first run of job
# 939262, before improve.sbatch pre-built the extensions); their accuracy is used, their time not.
TIME_EXCLUDE = {"base_bicycle_s1", "gsplat_bicycle_s1"}
TAG = re.compile(r"^(?P<cfg>.+)_(?P<scene>[a-z]+)_s(?P<seed>\d+)$")


def load(iters: int) -> dict:
    data: dict = defaultdict(lambda: defaultdict(dict))   # cfg -> scene -> seed -> result
    for f in sorted(RUNS.glob("*.json")):
        m = TAG.match(f.stem)
        if not m:
            continue
        r = json.loads(f.read_text())
        if f.stem in TIME_EXCLUDE:
            r.pop("train_time_s", None)
        if r.get("iters") != iters or "psnr" not in r:
            continue
        data[m["cfg"]][m["scene"]][int(m["seed"])] = r
    return data


def boot_ci(d: dict[str, dict[int, float]], n: int = 20000, seed: int = 0) -> tuple[float, float]:
    """95% hierarchical-bootstrap CI of the mean over scenes of per-scene seed means."""
    rng = np.random.default_rng(seed)
    scenes = sorted(d)
    vals = [np.array(list(d[s].values())) for s in scenes]
    S = len(scenes)
    out = np.empty(n)
    for b in range(n):
        pick = rng.integers(0, S, S)
        out[b] = np.mean([rng.choice(vals[i], len(vals[i])).mean() for i in pick])
    lo, hi = np.percentile(out, [2.5, 97.5])
    return float(lo), float(hi)


def summarize(data, ref: str, metric: str) -> list[dict]:
    rows = []
    base = data.get(ref, {})
    for cfg in sorted(data):
        per_scene, deltas = {}, defaultdict(dict)
        for scene, seeds in data[cfg].items():
            per_scene[scene] = np.mean([r[metric] for r in seeds.values() if metric in r])
            for sd, r in seeds.items():
                if metric in r and scene in base and sd in base[scene] and metric in base[scene][sd]:
                    deltas[scene][sd] = r[metric] - base[scene][sd][metric]
        row = {"config": cfg, "metric": metric, "scenes": len(per_scene),
               "runs": sum(len(v) for v in data[cfg].values()),
               "mean": float(np.mean(list(per_scene.values())))}
        if cfg != ref and deltas:
            deltas = {s: v for s, v in deltas.items() if v}
            scene_d = {s: np.mean(list(v.values())) for s, v in deltas.items()}
            row["paired_scenes"] = len(scene_d)
            row["paired_runs"] = sum(len(v) for v in deltas.values())
            row["delta"] = float(np.mean(list(scene_d.values())))
            row["delta_ci95"] = boot_ci(deltas)
            better = [(v > 0) == HIGHER_BETTER[metric] for v in scene_d.values() if v != 0]
            row["scenes_better"] = int(sum(better))
            row["per_scene_delta"] = {s: float(v) for s, v in sorted(scene_d.items())}
        rows.append(row)
    return rows


def noise_floor(data, cfg: str, metric: str) -> dict:
    sds = [np.std([r[metric] for r in seeds.values()], ddof=1)
           for seeds in data.get(cfg, {}).values() if len(seeds) > 1]
    return {"config": cfg, "metric": metric, "scenes": len(sds),
            "pooled_seed_std": float(np.sqrt(np.mean(np.square(sds)))) if sds else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=7000)
    ap.add_argument("--ref", default="base")
    ap.add_argument("--out", default=str(ROOT / "results/improve/accuracy_7k"))
    a = ap.parse_args()
    data = load(a.iters)
    res = {"iters": a.iters, "ref": a.ref,
           "noise_floor": [noise_floor(data, c, m) for c in (a.ref, "gsplat") for m in ("psnr", "ssim", "lpips")],
           "rows": {m: summarize(data, a.ref, m) for m in METRICS}}
    Path(a.out + ".json").write_text(json.dumps(res, indent=2))
    lines = [f"# Accuracy at {a.iters} iterations (paired with `{a.ref}` on scene and seed)", "",
             "Generated by `scripts/summarize_improve.py`; CI = 95% hierarchical bootstrap over scenes and seeds.", "",
             "| config | scenes | runs | PSNR | dPSNR [95% CI] | better | SSIM | dSSIM | LPIPS | dLPIPS | #G (M) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    by = {m: {r["config"]: r for r in res["rows"][m]} for m in METRICS}
    for cfg in by["psnr"]:
        p, s, l, g = (by[m][cfg] for m in ("psnr", "ssim", "lpips", "num_gaussians"))
        if "delta" in p:
            dp = f"{p['delta']:+.3f} [{p['delta_ci95'][0]:+.3f}, {p['delta_ci95'][1]:+.3f}]"
            better = f"{p['scenes_better']}/{p['paired_scenes']}"
            ds, dl = f"{s['delta']:+.4f}", f"{l['delta']:+.4f}"
        else:
            dp, better, ds, dl = "ref", "", "", ""
        lines.append(f"| {cfg} | {p['scenes']} | {p['runs']} | {p['mean']:.3f} | {dp} | {better} | "
                     f"{s['mean']:.4f} | {ds} | {l['mean']:.4f} | {dl} | {g['mean'] / 1e6:.2f} |")
    lines += ["", "Seed noise floor (pooled within-scene std over seeds):", ""]
    for nf in res["noise_floor"]:
        if nf["pooled_seed_std"] is not None:
            lines.append(f"- {nf['config']} {nf['metric']}: {nf['pooled_seed_std']:.4f} ({nf['scenes']} scenes)")
    Path(a.out + ".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
