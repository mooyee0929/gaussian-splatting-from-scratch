"""Download a subset of Mip-NeRF 360 (images_4, images_8, sparse) via HTTP range requests.

The official 360_v2.zip is 12.5 GB; extracting only the downsampled images and the COLMAP
model of each scene needs about 2 GB. Usage:
    python scripts/download_mipnerf360.py --out data/360_v2 [--scenes garden bicycle ...]
"""
import argparse
import os

from remotezip import RemoteZip

URL = "http://storage.googleapis.com/gresearch/refraw360/360_v2.zip"
SCENES = ["bicycle", "garden", "stump", "room", "counter", "kitchen", "bonsai"]
KEEP = ("images_4/", "images_8/", "sparse/", "poses_bounds.npy")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/360_v2")
    ap.add_argument("--scenes", nargs="*", default=SCENES)
    ap.add_argument("--folders", nargs="*", default=list(KEEP))
    args = ap.parse_args()
    with RemoteZip(URL) as z:
        names = [
            i for i in z.infolist()
            if not i.is_dir()
            and i.filename.split("/")[0] in args.scenes
            and any(i.filename.split("/", 1)[1].startswith(k) for k in args.folders)
        ]
        for k, info in enumerate(names):
            dst = os.path.join(args.out, info.filename)
            if os.path.exists(dst) and os.path.getsize(dst) == info.file_size:
                continue
            z.extract(info, args.out)
            if k % 100 == 0:
                print(f"{k}/{len(names)} {info.filename}", flush=True)
    print("done", len(names), "files")


if __name__ == "__main__":
    main()
