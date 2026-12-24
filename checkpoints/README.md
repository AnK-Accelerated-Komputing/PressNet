# Pretrained checkpoints

One checkpoint per network: the weights behind the paper results. A staged model is its three stage networks (press / dwell / release).

**Download:** [Google Drive](https://drive.google.com/drive/folders/1uM7avSw1_Ah34AjE-eqrxCvSyziz-8pX?usp=sharing), folder `PressNet++_release/checkpoints`. Unpack into this directory so that the paths in `configs/inference/*.json` resolve. `SHA256SUMS` lists every file; verify with `sha256sum -c SHA256SUMS`. `CHECKPOINTS.md` (next to it) records the training run each folder was taken from.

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
