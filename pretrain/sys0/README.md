# Sys0 pretraining with the released post-training model

This recipe trains the 13-channel `SageVLAD0` used by `posttrain/train.sh sys0`. The earlier 15-channel DirectKV experiments use different checkpoints, target statistics, and conditioning. Use independently measured downstream results to compare the recipes.

## Data and model contract

Each observation supplies one causal camera/state prefix to the frozen SageVLA-D0-Base Sys1 student. Run its action expert online. Decode the predicted right-EEF slots 25 through 33 with the source action mean and scale, reconstruct the two rotation columns, and resample the physical relative trajectory to 50 points at 30 Hz. FMB and ManuFacet use their respective native 10 and 15 Hz action steps. For RH20T the adapter uses the fitted 30 Hz plan statistics. This is a transfer assumption for RH20T.

Four decisions share the observation, at offsets of 100, 125, 150, and 175 ms. Each has 50 history and 50 future samples at 120 Hz. Interpolate position and force linearly and orientation with SLERP, respecting each source's gap limit, segment boundaries and decision cutoff. The shared release forward consumes wrench history, encodes the reanchored predicted plan and metadata, and learns the base-relative xyz/wxyz and native six-axis wrench target. The numeric loss is pose velocity MSE plus 0.3 times wrench velocity MSE. The frozen student's pose prediction and K/V depend only on observations and rollout noise.

Fit one set of 13-channel target quantiles on 2,048 sampled training groups (8,192 decision windows). The same transform encodes history, targets and relative metadata pose.

## Run

Use the [post-training environment](../../tutorials/installation.md). From the repository root, create a private JSON configuration based on [the example](config.example.json). Supply the following prepared assets.

- `prepared` contains the three-source `sys0-directkv-prepared-v1` manifest, one global eligible-index array per source (`RH20T.npy`, `ManuFacet.npy`, `FMB.npy`), and `rh_action_statistics.json`. Use indices from the same population and source order as the observation archive.
- The manifest's `observation_root` contains `datasets.json` with RH20T scene ranges and FMB/ManuFacet async roots and anchor indices. Its `prepared.json` supplies native state caches, 98-slot statistics and camera bindings. The data paths stored in these assets must resolve on each worker. Set `observations` in the private config to relocate the observation directory.
- `qwen` is the matching local model and processor directory. Set `vla_checkpoint` to the 350k SageVLA-D0-Base PyTorch file (`posttrain-init.pt`) produced by the [checkpoint setup](../../posttrain/README.md#configure-private-assets). Set `ae_checkpoint` to a compatible checkpoint from any training step. Use separate output directories for smoke and formal training.

Set `steps` to the number of updates you want for formal training. The smoke run performs one update.

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python pretrain/sys0/fit.py "$CONFIG" "$STATISTICS"
python pretrain/sys0/train.py "$CONFIG" "$SMOKE_OUT" --smoke
torchrun --standalone --nproc-per-node=8 pretrain/sys0/train.py "$CONFIG" "$TRAIN_OUT"
```

Set `statistics` in the config to the file produced by `fit.py`. The single-GPU smoke updates on real data from all three sources, exports EMA weights, strictly reloads them using the post-training model, and compares velocity and loss at fixed randomness. The dataset has an all-training split. Smoke losses are integration checks.

The formal run samples observation groups in proportions RH20T 50%, FMB 25% and ManuFacet 25%. A global batch of 48 groups corresponds to 192 decision windows per update. AdamW uses 1,000 warmup updates, a peak rate of 0.0001, cosine decay to 0.000005, gradient clipping at 1 and EMA decay 0.99. `microbatch` can divide the per-rank batch for gradient accumulation. To resume, use the same config and output directory and add `--resume "$TRAIN_OUT/resume.pt"`.

## Initialize post-training

Set these fields in the existing [post-training config](../../posttrain/README.md).

| Field | Asset |
| --- | --- |
| `assets.trained_sys1` | The task-adapted Sys1 used to guide downstream training |
| `assets.sys0_initial` | The selected `sys0_ema_<step>.pt` from this run |
| `data.sys0_statistics` | The task's usual statistics, verified against its grouped index |
| `data.pretrained_sys0_statistics` | The exact file produced by `fit.py`, used to normalize the downstream Sys0 |

The initialization verifies the hash of all 13 channels' statistics and loads the full Sys0 state strictly. Keep the task's Sys1 normalization. For deployment of the resulting checkpoint, set deployment's `sys0_statistics` to the inherited file identified by the checkpoint.
