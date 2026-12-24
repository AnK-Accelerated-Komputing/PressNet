"""Download released PressNet++ checkpoints and dataset files from Google Drive.

    python scripts/download_release.py --checkpoints transolver            # 3 stage networks (+ monolithic), ~45 MB
    python scripts/download_release.py --checkpoints all                   # every released network, ~110 MB
    python scripts/download_release.py --data coarse --splits explicit     # one dataset split, ~0.5 GB
    python scripts/download_release.py --data coarse                       # every coarse file, ~8 GB

Files land where the configs and docs expect them: checkpoints/<mesh>/<model>/<stage>/ and
datasets/data/<mesh>/. Existing files with the right size are skipped, so interrupted downloads can be resumed.
The file list (Drive ids and sizes) is datasets/release_files.json. Requires `pip install gdown`.
If Drive answers "download quota exceeded" for a large file, wait a day or use the folder link in the README.
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = ["gcn", "reg_dgcnn", "meshgraphnet", "dilated_dgcnn", "transolver"]
SPLITS = ["train_val", "explicit", "ranges", "test"]


def fetch(path, entry, dest):
    import gdown
    if os.path.isfile(dest) and os.path.getsize(dest) == entry["size"]:
        print(f"[have] {path}")
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"[get ] {path}  ({entry['size'] / 1e6:.1f} MB)")
    out = gdown.download(id=entry["id"], output=dest, quiet=False, resume=False)
    if out is None or not os.path.isfile(dest) or os.path.getsize(dest) != entry["size"]:
        sys.exit(f"download of {path} failed or is incomplete (see message above)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoints", nargs="+", metavar="MODEL", help="'all' or any of: " + " ".join(MODELS))
    ap.add_argument("--data", choices=["coarse", "medium", "fine"], help="mesh resolution of the dataset files")
    ap.add_argument("--splits", nargs="+", default=["all"], help="'all' or any of: " + " ".join(SPLITS))
    args = ap.parse_args()
    if not args.checkpoints and not args.data:
        ap.error("nothing to do: pass --checkpoints and/or --data")
    files = json.load(open(os.path.join(ROOT, "datasets", "release_files.json")))

    if args.checkpoints:
        models = MODELS if "all" in args.checkpoints else args.checkpoints
        for m in models:
            if m not in MODELS:
                ap.error(f"unknown model {m}")
            sel = [p for p in files if p.startswith(f"checkpoints/coarse/{m}/")]
            if not sel:
                sys.exit(f"no released checkpoint for {m}")
            for p in sorted(sel):
                fetch(p, files[p], os.path.join(ROOT, p))
    if args.data:
        splits = SPLITS if "all" in args.splits else args.splits
        for s in splits:
            sel = [p for p in files if p.startswith(f"datasets/{args.data}/{args.data}_1500_{s}")]
            if not sel:
                print(f"[skip] no {args.data} {s} file in the release")
            for p in sorted(sel):
                fetch(p, files[p], os.path.join(ROOT, "datasets", "data", p.split("/", 1)[1]))
    print("done")


if __name__ == "__main__":
    main()
