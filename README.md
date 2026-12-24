# PressNet++

Code, dataset tooling and pretrained checkpoints for **PressNet++: a staged multi-model surrogate for transient press forming**.
PressNet++ extends the [PressNet](https://github.com/AnK-Accelerated-Komputing/PressNet) benchmark (ASME IDETC/CIE 2025) from the pressing stage alone to the **complete 15 s forming cycle** (press, dwell, release), with stress prediction. (A parallel temperature network is part of the paper; its code and weights are not released yet, see the status list below.)

| | |
|---|---|
| Try it now | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AnK-Accelerated-Komputing/PressNet/blob/pressnet-plusplus/notebooks/PressNet_PlusPlus_quickstart.ipynb) one-click tutorial: download a released model, roll it out, read the metrics |
| Paper | *(link to be added on publication)* |
| Dataset | [Google Drive](https://drive.google.com/drive/folders/1VfqKx-3ZT0dXTih01L5etlQRcybabZ12?usp=sharing) (`PressNet++_release/datasets`), see [datasets/README.md](datasets/README.md) |
| Checkpoints | [Google Drive](https://drive.google.com/drive/folders/1VfqKx-3ZT0dXTih01L5etlQRcybabZ12?usp=sharing) (`PressNet++_release/checkpoints`), see [checkpoints/README.md](checkpoints/README.md) |

## Status of this release

| Component | Status |
|---|---|
| Staged training and inference (press / dwell / release), five architectures | released, tested |
| Monolithic single-network baseline | released, tested |
| Evaluation (one-step and rolled-out nMAE / nRMSE, step-wise curves, per-component errors) | released, tested |
| Dataset: coarse, medium, fine meshes + raw ANSYS exports | on Google Drive (see [datasets/README.md](datasets/README.md) for the exact file list) |
| Checkpoints: coarse mesh, all five architectures; monolithic for MeshGraphNet and Transolver | on Google Drive, checksummed, evaluated with this code ([checkpoints/README.md](checkpoints/README.md)) |
| Checkpoints: medium / fine mesh | not released yet |
| Temperature network (training, inference, checkpoints) | not released yet |
| Reg-DGCNN and Dilated-DGCNN weights | released, but their errors are higher than the paper tables (see below) |
| ANSYS to HDF5 data generation code, visualisation tools | released |

## Method in one picture

A press-forming cycle contains three physically different regimes. Instead of one network that has to learn all of them from the current state alone, PressNet++ trains **one network per regime** and hands the final mesh state of each stage to the next at inference time.

![Training architecture](docs/images/training_arch.png)
![Inference architecture](docs/images/inference_arch.png)

| Stage | Regime | Time | Simulation steps (dt = 0.01 s) |
|---|---|---|---|
| 1 | Press | 0 to 5 s | 1 to 500 |
| 2 | Dwell | 5 to 10 s | 501 to 1000 |
| 3 | Release (spring-back) | 10 to 15 s | 1001 to 1500 |
| T | Temperature (parallel, not released yet) | 0 to 15 s | 1 to 1500 |

Every network is an autoregressive one-step simulator trained on every third solver step (skip-3, so one network call advances 0.03 s). The loss is a masked MSE on the normalised displacement increment plus the normalised von Mises stress of the blank nodes.

![Staged vs monolithic](docs/images/staged_vs_monolithic.png)

### Architectures

| Name in the code (`--model_name`) | Paper name | Family |
|---|---|---|
| `gcn` | GCN | graph |
| `regDGCNN_seg` | Reg-DGCNN | graph |
| `encode_process_decode` | MeshGraphNet | graph |
| `dilated_dgcnn` | Dilated-DGCNN | graph |
| `transolver` | Transolver | transformer |

### Results

**Paper** (in-distribution, rolled-out, staged, overall 0 to 15 s) next to what the **released checkpoints** give with this repository (35 validation trajectories, [how to reproduce](docs/usage.md)):

| Model | Paper y / stress nRMSE | Released checkpoints, y / stress nRMSE |
|---|---|---|
| GCN | 14.74 % / 14.65 % | 14.74 % / 14.64 % |
| Reg-DGCNN | 4.70 % / 4.51 % | 5.63 % / 5.01 % |
| MeshGraphNet | 6.87 % / 5.56 % | 6.87 % / 5.56 % |
| Dilated-DGCNN | 5.30 % / 5.24 % | 15.22 % / 6.83 % |
| Transolver | **3.20 %** / 4.51 % | 3.20 % / 4.51 % |

GCN, MeshGraphNet and Transolver reproduce the paper values. For Reg-DGCNN and Dilated-DGCNN the released weights are the closest checkpoints we could recover and do not reach the paper numbers; retrain with `configs/train/` (stage settings in `configs/inference/`) to reproduce those two rows. Held-out splits and one-step results of the released weights are listed in [checkpoints/README.md](checkpoints/README.md); the paper reports 6.57 % rolled-out y nRMSE for monolithic Transolver, the released monolithic checkpoint gives 9.97 %.

## Repository structure

```
PressNet-plusplus/
├── README.md
├── environment.yml / requirements.txt   # dependencies
├── configs/
│   ├── train/                           # one JSON per architecture (paper hyperparameters)
│   └── inference/                       # three stage checkpoints per architecture and mesh
├── notebooks/
│   └── PressNet_PlusPlus_quickstart.ipynb   # Colab tutorial
├── datasets/
│   ├── README.md                        # HDF5 layout, splits, file list
│   ├── release_files.json               # Drive ids / sizes used by scripts/download_release.py
│   └── data_gen/                        # raw ANSYS export -> HDF5 + meta JSON
├── checkpoints/
│   └── README.md                        # layout, provenance, measured results
├── surrogateAI/
│   ├── README.md                        # detailed CLI reference
│   ├── train.py                         # train one stage network (or the monolithic baseline)
│   ├── inference.py                     # staged press -> dwell -> release rollout
│   ├── inference_monolithic.py          # single-network baseline rollout
│   ├── models/                          # GCN, Reg-DGCNN, MeshGraphNet, Dilated-DGCNN, Transolver
│   ├── utilities/                       # dataset, rollout, metrics, plots, GIFs
│   └── pointnet2_ops_lib/               # optional CUDA farthest-point sampling
├── scripts/
│   ├── download_release.py              # fetch checkpoints / dataset files from Drive
│   ├── train_all_stages.sh
│   └── evaluate_all_splits.sh
├── tools/
│   ├── paraview/                        # VTU export + ParaView rendering
│   └── slice_visualisation/             # Transolver learned-slice analysis
├── tutorials/                           # inspect the HDF5, generate your own data
└── docs/
    ├── reproducing_paper.md             # every table / figure -> command
    └── images/
```

## Installation

No installation at all: open the [Colab notebook](https://colab.research.google.com/github/AnK-Accelerated-Komputing/PressNet/blob/pressnet-plusplus/notebooks/PressNet_PlusPlus_quickstart.ipynb).

Locally (Python 3.10+, a CUDA GPU is recommended but not required for inference):

```bash
git clone --branch pressnet-plusplus https://github.com/AnK-Accelerated-Komputing/PressNet.git
cd PressNet
pip install torch                      # pick the build for your CUDA from https://pytorch.org
pip install -r requirements.txt gdown
```

`torch-scatter` is optional: a built-in pure-PyTorch fallback is used when it is not installed. A conda environment is also provided (`conda env create -f environment.yml`). Optional, only for Dilated-DGCNN with fast farthest-point sampling (a slower pure-PyTorch fallback is used otherwise; needs a CUDA toolchain):

```bash
pip install ./surrogateAI/pointnet2_ops_lib
```

## Data and checkpoints

Everything is in one public Drive folder: [PressNet++_release](https://drive.google.com/drive/folders/1VfqKx-3ZT0dXTih01L5etlQRcybabZ12?usp=sharing) (`datasets/`, `checkpoints/`, with a `README.md` and `SHA256SUMS`). The script below fetches exactly the files you need and puts them where the configs expect them (existing files are skipped):

```bash
python scripts/download_release.py --checkpoints transolver              # one model, 3 stage networks (+ monolithic), ~45 MB
python scripts/download_release.py --checkpoints all                     # every released network, ~110 MB
python scripts/download_release.py --data coarse --splits explicit       # 13 extrapolation trajectories, ~0.55 GB
python scripts/download_release.py --data coarse                         # all coarse files, ~8 GB
```

Layouts: [checkpoints/README.md](checkpoints/README.md) and [datasets/README.md](datasets/README.md). If Drive reports an exceeded download quota for a large file, retry later or download it by hand from the folder.

## Quick start: roll out a trained model

All commands run from `surrogateAI/`.

```bash
cd surrogateAI

# staged rollout (press -> dwell -> release) on the 35 in-distribution validation trajectories
python inference.py --config ../configs/inference/transolver_coarse.json \
    --data ../datasets/data/coarse/coarse_1500_train_val.h5 --split val \
    --out ../outputs/transolver_coarse/val --evaluate
```

This writes `rollout_stage_{1,2,3}.pkl`, the stitched `concatenated_rollout_all.pkl`, per-stage timings (`rollout_info.json`) and `evaluation/journal_metrics_summary.json` (mean +/- std nMAE / nRMSE of y-displacement and stress).

Useful variants:

```bash
# held-out splits: pass the extrapolation / unseen-shape file with --split test
python inference.py --config ../configs/inference/transolver_coarse.json \
    --data ../datasets/data/coarse/coarse_1500_ranges.h5 --split test --out ../outputs/transolver_coarse/unseen --evaluate

# one-step protocol (ground truth fed at every step, no error accumulation)
python inference.py ... --one_step

# monolithic baseline
python inference_monolithic.py --checkpoint ../checkpoints/coarse/transolver/monolithic \
    --core_model transolver --data ../datasets/data/coarse/coarse_1500_train_val.h5 --split val --out ../outputs/mono_val

# mixed architectures per stage
python inference.py --core_model gcn transolver dilated_dgcnn --stage1_ckpt ... --stage2_ckpt ... --stage3_ckpt ... --data ... --out ...

# ground truth vs prediction GIF
python -m utilities.animate_compare --rollout ../outputs/transolver_coarse/val/concatenated_rollout_all.pkl \
    --out ../outputs/gifs --index 0 --key stress
```

## Train from scratch

```bash
# three stage networks of one architecture on the coarse mesh (about 1260 epochs each)
bash scripts/train_all_stages.sh transolver coarse

# monolithic baseline = one network on the whole trajectory
STAGES="4" bash scripts/train_all_stages.sh transolver coarse

# a single stage with custom settings
cd surrogateAI
python train.py --config ../configs/train/transolver.json --stage 2 --slice 128
```

Optimisation settings (Adam, lr 1e-4, cosine annealing with warm restarts T0=20, Tmult=2, eta_min=1e-6, validation by rolled-out L1 every 20 epochs, best-L1 checkpoint) are identical for every architecture and stage and are stored in `configs/train/*.json`. Stages are independent, so they can be trained in parallel on different GPUs (`STAGES="1"`, `STAGES="2"`, `STAGES="3"`). Weights & Biases logging is optional (remove `--no_wandb` and set `use_wandb`).

## Visualisation tools

Both tools are fully argument-driven (`--help` on each).

```bash
# ParaView figures: rollout pickles -> VTU series -> rendered frames / movies
python tools/paraview/convert_pkls_to_vtu.py --model Transolver=<rollout.pkl> --samples all --out vtu
pvbatch tools/paraview/paraview_render.py --vtu-root vtu --out-root figures --models Transolver --skip 10

# Transolver learned-slice analysis (checkpoints and rollout passed directly)
python tools/slice_visualisation/slice_visualisation.py export --press-ckpt <dir> --dwell-ckpt <dir>     --release-ckpt <dir> --rollout <rollout.pkl> --out slices
```

Details: [tools/slice_visualisation/README.md](tools/slice_visualisation/README.md).

## Reproducing the paper

New here? Follow the [step-by-step usage guide](docs/usage.md). [docs/reproducing_paper.md](docs/reproducing_paper.md) maps every table and figure (benchmark, staged vs monolithic, ablations, extrapolation and unseen shapes, one-step vs rolled-out, mesh transfer, timing, slice analysis) to the command that produces it.

## Citation

If you use the PressNet++ code, please cite:

```bibtex
@article{pressnetpp2026,
  title   = {PressNet++: a staged multi-model surrogate for transient press forming},
  author  = {TBA},
  journal = {TBA},
  year    = {2026}
}
```

and the PressNet dataset:

```bibtex
@inproceedings{PRESSNET2025,
  author    = {Prince Panta and Saroj Belbase and Rachit Rijal and Bipin Shrestha and Nirmal Prasad Panta and Dikshya Parajuli and Rujal Acharya and Saugat Kafley and Amit Regmi and Ken Igeta and Akio Tanaka and Christopher McComb},
  title     = {{PRESSNET: A Forming Dataset for Structural Simulation in Pressed Blanks with Deep Learning Benchmarks}},
  booktitle = {Proceedings of the ASME 2025 International Design Engineering Technical Conferences and Computers and Information in Engineering Conference (IDETC/CIE 2025)},
  year      = {2025},
  address   = {Anaheim, CA, USA},
  paperid   = {IDETC2025-163821},
  publisher = {American Society of Mechanical Engineers (ASME)},
  doi       = {10.1115/DETC2025-163821},
  url       = {https://doi.org/10.1115/DETC2025-163821}
}
```

## License

- **Code:** [Apache License 2.0](LICENSE) (see [NOTICE](NOTICE) for third-party components that keep their own licenses).
- **Dataset and checkpoints** (Google Drive release): [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). You may share and adapt them, including commercially, as long as you give credit by citing the papers below.

Copyright 2026 Accelerated Komputing Pvt. Ltd.
