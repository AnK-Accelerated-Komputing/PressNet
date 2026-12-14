# Pretrained checkpoints

One checkpoint per network: the weights behind the paper results. A staged model is its three stage networks (press / dwell / release); the monolithic baselines are a single network trained on the full trajectory.

**Download:** [Google Drive](https://drive.google.com/drive/folders/1VfqKx-3ZT0dXTih01L5etlQRcybabZ12?usp=sharing), folder `PressNet++_release/checkpoints`. Unpack into this directory so that the paths in `configs/inference/*.json` resolve. `SHA256SUMS` lists every file; verify with `sha256sum -c SHA256SUMS`. `CHECKPOINTS.md` (next to it) records the training run each folder was taken from.

## Layout

```
checkpoints/
└── coarse/
    ├── gcn/            stage1  stage2  stage3
    ├── reg_dgcnn/      stage1  stage2  stage3
    ├── meshgraphnet/   stage1  stage2  stage3  monolithic
    ├── dilated_dgcnn/  stage1  stage2  stage3
    └── transolver/     stage1  stage2  stage3  monolithic
```

`stage1` = press, `stage2` = dwell, `stage3` = release. Coarse mesh only; checkpoints for other meshes and the thermal network are not part of this release yet (see the status table in the top-level README).

Each folder holds the model weights and the normalisers the model was trained with:

```
{best,epoch,}_model_checkpoint_learned_model.pth
{best,epoch,}_model_checkpoint_output_normalizer.pth
{best,epoch,}_model_checkpoint_stress_output_normalizer.pth
{best,epoch,}_model_checkpoint_node_normalizer.pth
{best,epoch,}_model_checkpoint_node_dynamic_normalizer.pth
{best,epoch,}_model_checkpoint_mesh_edge_normalizer.pth
{best,epoch,}_model_checkpoint_world_edge_normalizer.pth
```

`inference.py` loads `best_model_checkpoint_*` if present, else `epoch_model_checkpoint_*`, else `model_checkpoint_*`.

## Results of the released weights

Measured with this repository on the held-out sets (see [docs/usage.md](../docs/usage.md) and [docs/reproducing_paper.md](../docs/reproducing_paper.md)). Rolled-out nRMSE over normal nodes, mean over trajectories; y = deformation, stress in the unit of the dataset.

| Model | Val (35 traj.), y / stress nRMSE % | One-step, extrapolation (13), y / stress nRMSE % |
|---|---|---|
| GCN | 14.743 / 14.640 | 0.249 / 6.135 |
| Reg-DGCNN | 5.630 / 5.014 | - |
| MeshGraphNet | 6.874 / 5.561 | 0.259 / 5.628 |
| Dilated-DGCNN | 15.220 / 6.828 | - |
| Transolver | 3.197 / 4.507 | 0.266 / 5.254 |

Monolithic baselines, val y / stress nRMSE %: MeshGraphNet 10.513 / 6.432, Transolver 9.974 / 6.168.

## Notes

- The network and the running-statistics normalisers are saved with `torch.save` of the whole module, so loading needs the `models/` package of this repository importable (run from `surrogateAI/`) and `torch.load(..., weights_only=False)`, which the code already does. Only load checkpoints from sources you trust.
- A checkpoint must be used with the architecture it was trained with (`core_model` in the inference config) and with the per-stage settings in `configs/inference/*.json` (`stage_params`).
- Cross-resolution transfer just uses a coarse config with `--data` pointing at a fine file, and vice versa.
