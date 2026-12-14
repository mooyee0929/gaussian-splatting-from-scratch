"""Run a list of training configurations, skipping any whose result file already exists.

Each line of the run list is ``tag | scene | extra train args`` (``#`` starts a comment).
Results go to ``results/improve/runs/<tag>.json``; model outputs go to ``$GS_OUT/<tag>``
(default: outputs/improve), and the .ply is deleted unless the tag is listed in ``--keep``.

Usage: python scripts/run_sweep.py runs/<list>.txt [--keep tag1,tag2] [--data data/360_v2]
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def parse(path: Path) -> list[tuple[str, str, list[str]]]:
    runs = []
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        tag, scene, extra = (s.strip() for s in line.split("|"))
        runs.append((tag, scene, shlex.split(extra)))
    return runs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runlist")
    ap.add_argument("--keep", default="")
    ap.add_argument("--data", default=str(ROOT / "data/360_v2"))
    a = ap.parse_args()
    out_root = Path(os.environ.get("GS_OUT", ROOT / "outputs/improve"))
    res_dir = ROOT / "results/improve/runs"
    res_dir.mkdir(parents=True, exist_ok=True)
    keep = set(filter(None, a.keep.split(",")))
    runs = parse(Path(a.runlist))
    todo = [r for r in runs if not (res_dir / f"{r[0]}.json").exists()]
    print(f"{len(runs)} runs listed, {len(todo)} to do", flush=True)
    for k, (tag, scene, extra) in enumerate(todo):
        out = out_root / tag
        cmd = [sys.executable, "-m", "gs.train", f"{a.data}/{scene}", "--out", str(out),
               "--result-json", str(res_dir / f"{tag}.json"), *extra]
        print(f"=== [{k + 1}/{len(todo)}] {tag} {time.strftime('%H:%M:%S')}: {' '.join(cmd[3:])}",
              flush=True)
        t0 = time.time()
        p = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        tail = [ln for ln in p.stdout.splitlines() if '"iter"' not in ln][-3:]
        print("\n".join(tail), flush=True)
        if p.returncode != 0:
            print(f"FAILED {tag} (exit {p.returncode})", flush=True)
        else:  # provenance: which frozen code snapshot and node produced this result
            rf = res_dir / f"{tag}.json"
            r = json.loads(rf.read_text())
            r["snapshot"] = os.environ.get("GS_SNAPSHOT", "working-tree")
            r["node"] = socket.gethostname()
            r["train_args"] = extra
            rf.write_text(json.dumps(r, indent=2))
        print(f"--- {tag} took {time.time() - t0:.0f} s", flush=True)
        if tag not in keep:
            (out / "point_cloud.ply").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
