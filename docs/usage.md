# Step-by-step usage guide

This guide takes you from a clean machine to a rolled-out, evaluated PressNet++ prediction. Every command is run from the repository root unless stated otherwise.

## Fastest way: the Colab notebook

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AnK-Accelerated-Komputing/PressNet/blob/pressnet-plusplus/notebooks/PressNet_PlusPlus_quickstart.ipynb) walks through steps 1, 2 and 4 below in the browser (clone, download one released model and the 13-trajectory extrapolation file, roll out, read the metrics).

## 1. Install

```bash
git clone -b pressnet-plusplus https://github.com/AnK-Accelerated-Komputing/PressNet.git PressNet-plusplus
cd PressNet-plusplus
pip install torch                      # build for your CUDA, see https://pytorch.org
pip install -r requirements.txt gdown
```

A CUDA GPU is recommended; the code also runs on CPU, slowly. `torch-scatter` is optional (built-in fallback). A conda file is available too: `conda env create -f environment.yml`. See the README for the optional farthest-point-sampling extension.

## 2. Download data and checkpoints

```bash
python scripts/download_release.py --checkpoints all                  # released networks, ~110 MB
python scripts/download_release.py --data coarse --splits explicit    # smallest test file, ~0.55 GB
python scripts/download_release.py --data coarse                      # all coarse files, ~8 GB
```

The files come from the public Drive folder (link in the README) and are placed in `checkpoints/` and `datasets/data/<mesh>/`; you can also download them by hand from the folder:

| What | Drive path | Put it in |
|---|---|---|
| Checkpoints (one per network, coarse mesh) | `PressNet++_release/checkpoints/coarse/<model>/stage{1,2,3}` | `checkpoints/coarse/...` |
| Coarse dataset | `PressNet++_release/datasets/coarse/` | `datasets/data/coarse/` |
| Medium / fine dataset | `.../datasets/medium/`, `.../datasets/fine/` | `datasets/data/medium/`, `datasets/data/fine/` |
| Raw ANSYS exports (optional) | `.../datasets/raw_ansys/` | anywhere, only needed to regenerate HDF5 |

Dataset file names and what each split contains: [datasets/README.md](../datasets/README.md). Start with the **coarse** mesh: the files are smaller and all released checkpoints are for it (medium and fine checkpoints are not released yet).

## 3. Check the data

```bash
python tutorials/inspect_h5.py datasets/data/coarse/coarse_1500_test.h5 --plot
```

You should see the trajectory count (33 for `test`), node and cell counts per trajectory and the three stages of the 1500-step cycle.

## 4. Roll out a trained model

```bash
cd surrogateAI
python inference.py --config ../configs/inference/transolver_coarse.json \
    --data ../datasets/data/coarse/coarse_1500_train_val.h5 --split val \
    --out ../outputs/transolver_coarse/val --evaluate
```

- `--config` names the three stage checkpoints, the architecture and any per-stage settings (`stage_params`).
- `--data` + `--split` choose the trajectories: `train_val` file with `--split val` for the 35 in-distribution validation trajectories, the `*_explicit.h5` file (extrapolation) or `*_ranges.h5` file (unseen shapes) with `--split test`.
- Any config value can be overridden on the command line (`--stage1_ckpt`, `--stage2_ckpt`, `--stage3_ckpt`, `--core_model`).
- `--one_step` feeds the ground truth at every step instead of the model's own prediction.

Outputs in `--out`: `rollout_stage_{1,2,3}.pkl`, `concatenated_rollout_all.pkl` (the full 0 to 15 s trajectory), `rollout_info.json` (timings) and, with `--evaluate`, `evaluation/journal_metrics_summary.json` with mean and standard deviation of nMAE and nRMSE for y-displacement and stress.

## 5. Evaluate all three splits at once

```bash
bash scripts/evaluate_all_splits.sh transolver coarse
```

## 6. Look at the result

```bash
cd surrogateAI
python -m utilities.animate_compare --rollout ../outputs/transolver_coarse/val/concatenated_rollout_all.pkl \
    --out ../outputs/gifs --index 0 --key stress
```

For ParaView figures and the Transolver slice analysis see [tools/](../tools/) and [reproducing_paper.md](reproducing_paper.md).

## 7. Train your own

```bash
bash scripts/train_all_stages.sh transolver coarse        # press, dwell and release networks
STAGES="4" bash scripts/train_all_stages.sh transolver coarse   # monolithic baseline
```

Training settings live in `configs/train/<model>.json`. Then create an inference config that points to your new stage folders (copy one from `configs/inference/`).

## 8. Use your own geometry

Generate HDF5 files from your own ANSYS runs with [tutorials/generate_data.md](../tutorials/generate_data.md). The staged networks need trajectories of 1500 steps (dt 0.01 s) with the same HDF5 layout.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Data file not found` | path given to `--data` is wrong; check `datasets/data/<mesh>/` |
| Shape mismatch while loading a checkpoint | the config does not match the architecture settings the checkpoint was trained with; use the shipped config for that checkpoint (`stage_params`) |
| `weights_only` / unpickling error | run from `surrogateAI/` so the `models` package is importable; only load checkpoints you trust |
| CUDA out of memory | the fine mesh needs a large GPU; use the coarse files first |
| Process killed / system out of memory during a rollout | the full split is held in RAM; roll out windows with `--traj_start`/`--traj_end` and merge with `python -m utilities.merge_metrics` (see surrogateAI/README) |
| `ModuleNotFoundError: torch_scatter` | not needed any more: a built-in fallback is used; install `torch-scatter` only for a small speed-up |
