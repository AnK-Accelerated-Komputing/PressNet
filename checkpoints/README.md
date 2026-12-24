# Pretrained checkpoints

One checkpoint per network: the weights behind the paper results. A staged model is its three stage networks (press / dwell / release).

**Download:** [Google Drive](https://drive.google.com/drive/folders/1bg84cJDI-JheQmmEUm2vOapzYo0dRI91?usp=sharing), folder `PressNet++_release/checkpoints`. Unpack into this directory so that the paths in `configs/inference/*.json` resolve. `SHA256SUMS` lists every file; verify with `sha256sum -c SHA256SUMS`. `CHECKPOINTS.md` (next to it) records the training run each folder was taken from.

## Layout

```
checkpoints/
└── coarse/
    ├── gcn/            stage1  stage2  stage3
    ├── meshgraphnet/   stage1  stage2  stage3
    └── transolver/     stage1  stage2  stage3
```

Coarse mesh only. Other architectures can be trained with `configs/train/`; their inference configs in `configs/inference/` expect checkpoints at the same path layout.

## What a checkpoint is

PressNet++ is **staged**: one network per regime of the 15 s forming cycle. A model such as `transolver` therefore consists of three checkpoint folders that are used together, one after the other:

| Folder | Network | Regime | Time | Solver steps | Used for |
|---|---|---|---|---|---|
| `stage1/` | press network | blank pushed between the dies | 0 to 5 s | 1 to 500 | first part of the rollout, starts from the initial mesh |
| `stage2/` | dwell network | dies held closed | 5 to 10 s | 501 to 1000 | starts from the last state predicted by `stage1` |
| `stage3/` | release network | dies opened, spring-back | 10 to 15 s | 1001 to 1500 | starts from the last state predicted by `stage2` |

The three stage networks are trained independently and only meet at inference, where `inference.py` hands the final mesh state of each stage to the next and stitches the three rollouts into one trajectory (`concatenated_rollout_all.pkl`). A single stage folder is not a complete model: it only predicts its own time window.

### Files inside a stage folder

Each folder is one saved snapshot (the epoch with the best validation loss during training):

| File | What it is |
|---|---|
| `best_model_checkpoint_learned_model.pth` | the trained network itself (weights of GCN, MeshGraphNet or Transolver), saved as a whole PyTorch module |
| `best_model_checkpoint_output_normalizer.pth` | mean / standard deviation of the 3-component displacement increment the network predicts; turns the network output back into millimetres per step |
| `best_model_checkpoint_stress_output_normalizer.pth` | the same for the von Mises stress output |
| `best_model_checkpoint_mesh_edge_normalizer.pth` | normalises the mesh-edge input features (relative reference position, relative current position and their lengths) |
| `best_model_checkpoint_world_edge_normalizer.pth` | normalises the world-edge input features (relative position and distance between die nodes and nearby blank nodes) |
| `best_model_checkpoint_node_normalizer.pth`, `best_model_checkpoint_node_dynamic_normalizer.pth` | statistics of the node input features |
| `best_info.json` | epoch and validation loss of the saved snapshot (`best_epoch`, `best_loss`) |
| `best_epoch_checkpoint.pth` | the epoch number of the snapshot |

The normalisers are running statistics collected during training and frozen at inference. They belong to the `learned_model` file in the same folder: **never mix files from different stage folders or different models**, the predictions would be on the wrong scale.

`inference.py` picks the files by prefix: `best_model_checkpoint_*` if present, else `epoch_model_checkpoint_*`, else `model_checkpoint_*`. The released folders contain the `best_` files.

## How the checkpoints were trained, and the monolithic baseline

**Training of the three stage checkpoints.** Every network is a one-step simulator: given the blank at solver step *t*, it predicts the state at step *t + 3* (0.03 s later; skip-3). To roll out 15 s it is called again and again on its own output. The three stage networks differ only in **which part of the cycle they see during training**. All of them train on the same 82 training trajectories (the `train_val` file is split 70/30 with a fixed seed into 82 train / 35 validation trajectories), but each one only gets the steps of its own regime:

| Checkpoint folder | Trained on (solver steps) | Command |
|---|---|---|
| `stage1/` (press) | 1 to 500 | `STAGES="1" bash scripts/train_all_stages.sh <model> coarse` |
| `stage2/` (dwell) | 501 to 1000 | `STAGES="2" bash scripts/train_all_stages.sh <model> coarse` |
| `stage3/` (release) | 1001 to the end of the trajectory | `STAGES="3" bash scripts/train_all_stages.sh <model> coarse` |

Without `STAGES`, `bash scripts/train_all_stages.sh <model> coarse` trains all three one after the other and writes three checkpoint folders. The stages share no weights, so they can be trained in parallel on different GPUs. During training the checkpoint with the best validation loss is saved (that is the `best_` snapshot in the folder). The reason for splitting is that press, dwell and release are physically very different, so each network only has to learn one of them.

**Monolithic baseline (what it is).** The same architecture trained as **one single network on the whole trajectory** (solver steps 1 to the end, no split into regimes). At inference one monolithic checkpoint rolls out the full 0 to 15 s by itself (`inference_monolithic.py`), while a staged model hands over between three checkpoints (`inference.py`). The paper uses it as the control that shows what staging buys, for example for Transolver on the coarse mesh the rolled-out y-displacement nRMSE goes from 6.57 % (monolithic) to 3.20 % (staged). A monolithic checkpoint is one folder (no `stage1/2/3`). Monolithic checkpoints are not part of this download; to reproduce that comparison train it yourself and score both with the same evaluation:

```bash
STAGES="4" bash scripts/train_all_stages.sh transolver coarse        # monolithic = stage 4 = whole trajectory
cd surrogateAI
python inference_monolithic.py --checkpoint <monolithic checkpoint folder> --core_model transolver \
    --data ../datasets/data/coarse/coarse_1500_train_val.h5 --split val --out ../outputs/mono_val
python -m utilities.evaluate_metrics --rollout ../outputs/mono_val/concatenated_rollout_all.pkl --out ../outputs/mono_val/evaluation
```

**Which released checkpoints give which paper numbers.** The staged results in the paper (in-distribution benchmark, extrapolation, unseen shapes, one-step vs rolled-out) are produced by the three stage folders of a model used together:

| Paper experiment | Checkpoints used | Data and flags |
|---|---|---|
| In-distribution, rolled-out (the main benchmark table) | `stage1` + `stage2` + `stage3` of the model | `coarse_1500_train_val.h5`, `--split val` (35 trajectories) |
| Extrapolation (withheld parametric variations of seen shapes) | the same three folders | `coarse_1500_explicit.h5`, `--split test` (13 trajectories) |
| Unseen die shapes | the same three folders | `coarse_1500_ranges.h5`, `--split test` (20 trajectories) |
| One-step instead of rolled-out | the same three folders | add `--one_step` |

The exact commands for every table and figure are in [docs/reproducing_paper.md](../docs/reproducing_paper.md); the numbers these released checkpoints give are in the results table below.

## How to use them

You normally never open these files yourself. A config names the three folders and the architecture, and `inference.py` does the rest:

```json
{
  "core_model": "transolver",
  "checkpoints": {
    "stage_1": "../checkpoints/coarse/transolver/stage1",
    "stage_2": "../checkpoints/coarse/transolver/stage2",
    "stage_3": "../checkpoints/coarse/transolver/stage3"
  }
}
```

```bash
cd surrogateAI
python inference.py --config ../configs/inference/transolver_coarse.json \
    --data ../datasets/data/coarse/coarse_1500_explicit.h5 --split test --out ../outputs/transolver_test --evaluate
```

- The configs in `configs/inference/` already point at the folders above (`gcn_coarse.json`, `meshgraphnet_coarse.json`, `transolver_coarse.json`), and name the architecture (`core_model`). Use the config of the model whose checkpoints you are loading.
- Any path can be overridden on the command line (`--stage1_ckpt`, `--stage2_ckpt`, `--stage3_ckpt`, `--core_model`), for example to evaluate a checkpoint you trained yourself.
- Download only what you need: `python scripts/download_release.py --checkpoints transolver` (one model, all three stages), or `--checkpoints all`. To check the files: `sha256sum -c SHA256SUMS` in the downloaded checkpoints folder.

## Results of the released weights

Measured with this repository on the held-out sets (see [docs/usage.md](../docs/usage.md) and [docs/reproducing_paper.md](../docs/reproducing_paper.md)). Rolled-out nRMSE over normal nodes, mean over trajectories; y = deformation, stress in the unit of the dataset.

| Model | Val (35 traj.), y / stress nRMSE % | One-step, extrapolation (13), y / stress nRMSE % |
|---|---|---|
| GCN | 14.743 / 14.640 | 0.249 / 6.135 |
| MeshGraphNet | 6.874 / 5.561 | 0.259 / 5.628 |
| Transolver | 3.197 / 4.507 | 0.266 / 5.254 |

## Notes

- The network and the running-statistics normalisers are saved with `torch.save` of the whole module, so loading needs the `models/` package of this repository importable (run from `surrogateAI/`) and `torch.load(..., weights_only=False)`, which the code already does. Only load checkpoints from sources you trust.
- A checkpoint must be used with the architecture it was trained with (`core_model` in the inference config).
- Cross-resolution transfer just uses a coarse config with `--data` pointing at a fine file, and vice versa.
