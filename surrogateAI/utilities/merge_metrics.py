"""Merge per_trajectory_metrics.json files of several inference chunks into one journal-style summary.

Use with inference.py --traj_start/--traj_end when the full split does not fit into memory:

    python -m utilities.merge_metrics --chunks out/c0/evaluation out/c1/evaluation ... --out out/merged
"""
import argparse
import json
import os

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--chunks", nargs="+", required=True, help="evaluation folders that contain per_trajectory_metrics.json")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    merged = {}
    for d in a.chunks:
        with open(os.path.join(d, "per_trajectory_metrics.json")) as f:
            for k, v in json.load(f).items():
                merged.setdefault(k, []).extend(v)
    n = len(next(iter(merged.values())))

    def fmt(key, pct):
        v = np.asarray(merged[key])
        return f"{v.mean() * 100:.3f}% +/- {v.std() * 100:.3f}%" if pct else f"{v.mean():.5f} +/- {v.std():.5f}"

    summary = {
        "metadata": {"total_trajectories_evaluated": n},
        "stress_metrics": {"MAE_raw": fmt("mae_stress", False), "RMSE_raw": fmt("rmse_stress", False),
                           "nMAE": fmt("nmae_stress", True), "nRMSE": fmt("nrmse_stress", True)},
        "deformation_y_metrics": {"MAE_raw": fmt("mae_deform", False), "RMSE_raw": fmt("rmse_deform", False),
                                  "nMAE": fmt("nmae_deform", True), "nRMSE": fmt("nrmse_deform", True)},
    }
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "journal_metrics_summary.json"), "w") as f:
        json.dump(summary, f, indent=4)
    with open(os.path.join(a.out, "per_trajectory_metrics.json"), "w") as f:
        json.dump(merged, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
