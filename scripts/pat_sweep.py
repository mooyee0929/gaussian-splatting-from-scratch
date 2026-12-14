"""PAT pilot driver: train each run of a list, measure popping on the orbit, delete the model.

Run list lines: ``tag | scene | extra train args`` (as scripts/run_sweep.py).
Writes results/pat/runs/<tag>.json (training + test metrics) and results/pat/pop/<tag>.json
(popping metrics, scripts/pat_eval.py). A run is skipped when its pop json exists.
Usage: python scripts/pat_sweep.py results/pat/lists/<list>.txt [--frames 300]
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_sweep import parse  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def run(cmd: list[str]) -> int:
    p = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail = [ln for ln in p.stdout.splitlines() if '"iter"' not in ln][-3:]
    print("\n".join(tail), flush=True)
    return p.returncode


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runlist")
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--data", default=str(ROOT / "data/360_v2"))
    a = ap.parse_args()
    out_root = Path(os.environ.get("GS_OUT", ROOT / "outputs/pat"))
    runs_dir, pop_dir = ROOT / "results/pat/runs", ROOT / "results/pat/pop"
    runs_dir.mkdir(parents=True, exist_ok=True)
    pop_dir.mkdir(parents=True, exist_ok=True)
    runs = parse(Path(a.runlist))
    todo = [r for r in runs if not (pop_dir / f"{r[0]}.json").exists()]
    print(f"{len(runs)} runs listed, {len(todo)} to do", flush=True)
    for k, (tag, scene, extra) in enumerate(todo):
        out = out_root / tag
        ply = out / "point_cloud.ply"
        rj = runs_dir / f"{tag}.json"
        t0 = time.time()
        print(f"=== [{k + 1}/{len(todo)}] {tag} {time.strftime('%H:%M:%S')}: {' '.join(extra)}", flush=True)
        if not (rj.exists() and ply.exists()):
            rc = run([sys.executable, "-m", "gs.train", f"{a.data}/{scene}", "--out", str(out),
                      "--result-json", str(rj), *extra])
            if rc != 0:
                print(f"FAILED train {tag} (exit {rc})", flush=True)
                continue
            r = json.loads(rj.read_text())
            r["node"], r["train_args"] = socket.gethostname(), extra
            r["commit"] = os.environ.get("GS_COMMIT", "working-tree")
            rj.write_text(json.dumps(r, indent=2))
        t1 = time.time()
        cmd = [sys.executable, "scripts/pat_eval.py", str(ply), f"{a.data}/{scene}",
               "--out", str(pop_dir / f"{tag}.json"), "--frames", str(a.frames)]
        if tag.endswith("_s0"):
            cmd += ["--save-frames", str(ROOT / "results/pat/frames" / tag)]
        rc = run(cmd)
        if rc != 0:
            print(f"FAILED eval {tag} (exit {rc})", flush=True)
            continue
        ply.unlink(missing_ok=True)
        print(f"--- {tag} train {t1 - t0:.0f} s, eval {time.time() - t1:.0f} s", flush=True)


if __name__ == "__main__":
    main()
