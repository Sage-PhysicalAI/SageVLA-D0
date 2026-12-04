# SageVLA D0 post-training

Fine-tune the arm-and-hand policy (System 1, or Sys1), fit the high-rate arm controller (System 0, or Sys0) using that policy, or train both together. Run the commands from the repository root. [train.sh](train.sh) launches [train.py](train.py) through `torchrun`.

## Choose the run

| Requested workflow | Launcher arguments | Initialization | Default updates |
| --- | --- | --- | ---: |
| Train Sys1 | `sys1` | `assets.pretrain_sys1` | 60,000 |
| Train SageVLA D0 Sys0 with frozen Sys1 | `sys0` | `assets.trained_sys1` from the Sys1 stage | 40,000 |
| Train both with Sys0 gradients into Sys1 | `joint --mode full` | `assets.pretrain_sys1` | 80,000 |
| Train both with stop-gradient from Sys0 to Sys1 | `joint --mode ki` | `assets.pretrain_sys1` | 80,000 |

Both joint modes train Sys1 with its own continuous-action flow-matching loss. In `full` mode, the Sys0 loss also backpropagates through the Sys1 vision–language model (VLM) prefix and the final Sys1 action-expert evaluation. In `ki` mode, the Sys1 rollout that supplies the pose plan and VLM key/value cache to Sys0 runs with gradients disabled, so the Sys0 loss updates only Sys0. Both modes use the same Sys0 architecture with an eight-feature metadata token, the VLM cache, reanchored Sys1 poses, and causal wrench history.

## Configure private assets

1. Set up the [SageVLA D0 model environment](../tutorials/installation.md#data-preparation-and-post-training).
   Set `POSTTRAIN_PYTHON` if the environment's interpreter is outside `PATH`.
2. Copy the [Revo2 template](configs/sagevla_d0.example.json) or [Wuji template](configs/sagevla_d0.wuji.example.json)
   to a private directory. Supply absolute paths to
   the local Qwen3.5-2B model and processor (`assets.qwen`) and the SageVLA-D0-Base PyTorch checkpoint described below (`assets.pretrain_sys1`).
   Set `POSTTRAIN_CONFIG` to the private JSON path. For separate Sys0 training, set `assets.trained_sys1` to the checkpoint produced by task-specific Sys1 training.
3. Supply your private dataset, prepared indexes and matching statistics. Use
   [the preparation command](data-format.md#prepare-a-lerobot-dataset) to generate them
   from LeRobot files, or supply assets that already match the documented contract.
4. Use a new output directory for a fresh run. For resume, identify the exact `checkpoint.pt` and recover the
   original stage, joint mode, training budget, and rank count before forming the command.

The [Base download](../README.md#download-the-weights) is a directory. The post-training launcher reads a PyTorch file containing the `model` and `step` entries. If you downloaded the Hugging Face weights, run this once from the repository root in the model environment, using the same `D0_CKPT_ROOT` as in the download commands. Set `assets.pretrain_sys1` to the absolute path printed by the command.

```bash
python - "$D0_CKPT_ROOT/pretrain/350000" <<'PYTHON'
import sys
from pathlib import Path

import torch
from d0_runtime.benchmark_checkpoint import load_checkpoint

base = Path(sys.argv[1])
payload = load_checkpoint(base)
output = base / "posttrain-init.pt"
torch.save({"model": payload["model"], "step": payload["step"]}, output)
print(output.resolve())
PYTHON
```

Sys0 warm-starts from the selected Sys1 action expert and time MLP, with the pose projections adjusted to
the prepared quantiles. Set `assets.sys0_initial` to load a compatible Sys0 `model` mapping fitted to the same
pose quantiles. When training Sys0 with Sys1 held fixed, the launcher keeps the original 80,000-update cosine decay horizon and stops at 40,000
updates by default.

Revo2 uses six SDK positions and the right-arm Sys1 slots. Wuji uses the left-arm slots and all 20
measured joints in radians, in finger-major hardware order. The Wuji template uses the prepared
episode format. For LeRobot v3 with 20-dimensional radian hand observations, use
`data.format: lerobot_v3` and supply a native index.

## Configuration reference

| Field | Contract |
| --- | --- |
| `assets.qwen` | Local Qwen checkpoint and processor directory. Keep `config.json`, `tokenizer.json`, `tokenizer_config.json` and `preprocessor_config.json` identical across training and serving. |
| `assets.pretrain_sys1` | Path to the PyTorch file containing SageVLA-D0-Base weights for `sys1` and `joint`. |
| `assets.trained_sys1` | Saved Sys1 weights used by the separate `sys0` stage. Use this same Sys1 checkpoint when deploying the resulting Sys0 controller. |
| `assets.sys0_initial` | Optional Sys0 checkpoint with a compatible `model` state and the same pose quantiles. Used by `sys0` and `joint`. |
| `data.pretrained_sys0_statistics` | For an EMA export from [Sys0 pretraining](../pretrain/sys0/README.md), supply its fitted 13-channel statistics here. Keep the task-specific index and statistics in `data.sys0_statistics` for source validation. The checkpoint records the hash of the normalization actually used. |
| `data` | All stages need `root`, three ordered `cameras`, `sys1_index` and `sys1_statistics`. Native LeRobot v3 also needs `native_index`. The `sys0` and `joint` stages additionally need `joint_index` and `sys0_statistics`. See the [data contract](data-format.md). |
| `training.<stage>` | Stage-specific overrides for `sys1`, `sys0` or `joint`. Batch size is per GPU. `accumulation` is the number of microbatches per optimizer update. |

By default the launcher starts eight processes on a single eight-GPU host, one per GPU. Set
`POSTTRAIN_NPROC=1` for a smoke test. Training requires `--output`.
`--check-data` and `--check-weights` can run without an output directory.
The first reads one indexed sample on CPU. The second constructs the
selected model and loads the configured initialization on GPU.

## Check before training

Start with `sys1` for staged training. Use `sys0` to check the second stage after setting `assets.trained_sys1`. For a joint run, use `joint` with the planned `--mode`.

```bash
POSTTRAIN_NPROC=1 bash posttrain/train.sh sys1 \
  --config "$POSTTRAIN_CONFIG" --check-data
POSTTRAIN_NPROC=1 bash posttrain/train.sh sys1 \
  --config "$POSTTRAIN_CONFIG" --check-weights
```

- `--check-data` uses CPU to read one sample and reports the index size and tensor shapes. For Sys0 or joint,
  expect history and targets of shape `[4, 50, 13]` and metadata of shape `[4, 8]`.
- `--check-weights` uses one GPU in this example and reports the loaded Sys1 step and state-entry counts.
- For a short training smoke, use one GPU, a separate output directory and `--stop-after 1`. Set the selected
  stage's `batch_size` and `accumulation` to 1 in the smoke config to reduce memory. A one-rank checkpoint
  supports one-rank resume. Start the eight-rank run with the selected initialization weights.

## Run training

Set each output variable to the requested run directory.

```bash
# Staged training
bash posttrain/train.sh sys1 --config "$POSTTRAIN_CONFIG" --output "$SYS1_OUTPUT"
# Set assets.trained_sys1 to the checkpoint saved under SYS1_OUTPUT.
bash posttrain/train.sh sys0 --config "$POSTTRAIN_CONFIG" --output "$SYS0_OUTPUT"

# Joint training. Set JOINT_MODE to full or ki.
bash posttrain/train.sh joint --mode "$JOINT_MODE" \
  --config "$POSTTRAIN_CONFIG" --output "$JOINT_OUTPUT"
```

Stage overrides accept `steps`, `batch_size`, `accumulation`, `workers`,
`seed`, `save_every`, `log_every` and `save_resume_state`. `--stop-after` is an absolute update number and preserves the configured training
budget and schedule.

## Inspect, resume and report

The launcher prints JSON progress records with `stage`, `step` and `last_loss`. The loss belongs to the most
recent microbatch on rank 0. The run directory contains the atomically replaced `checkpoint.pt`. Read its
`step` and `identity` to confirm the saved stage, joint mode, and rank count.

`save_resume_state` defaults to `true`. The saved optimizer, scheduler and per-rank RNG state restore the
training session. The sampler reconstructs position from the completed update and effective global batch.

```bash
bash posttrain/train.sh joint --mode "$JOINT_MODE" --config "$POSTTRAIN_CONFIG" \
  --output "$JOINT_OUTPUT" --resume "$JOINT_OUTPUT/checkpoint.pt"
```

Set `training.<stage>.save_resume_state` to `false` or pass `--no-save-resume-state` to write model weights,
training metadata and, where available, an exponential moving average (EMA) of the weights. A Sys1 checkpoint saved this way can supply the fixed policy for Sys0 training. The resulting Sys0 checkpoint stores the controller weights and identifies the Sys1 checkpoint to pair with them at deployment.

For an agent handoff, report the command and checks completed, the stage and mode, the last saved update,
the checkpoint path, and whether resume state is present. For failures, report the failing command and the
first error with the relevant config field or asset. Keep private task text, dataset contents and credentials
in the local environment.
