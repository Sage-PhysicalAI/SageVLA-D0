# InternVLA-D0

This branch contains the 98-dimensional InternVLA-D0 pretraining model and the inference code used for DexJoCo, DexVerse and Bench2Dex, plus the archived LIBERO adapter. Each benchmark uses its own action representation, statistics and checkpoint. Select the benchmark before starting its policy.

For SageVLA D0 post-training and real-robot deployment, start with the
[agent guide](AGENTS.md) or the [deployment guide](deployment/README.md).

## Checkpoints

The weights archive contains `pretrain/`, `dexjoco/`, `dexverse/` and `bench2dex/`. Set `D0_CKPT_ROOT` to its local directory or pass a checkpoint file explicitly. Each benchmark checkpoint contains its normalization statistics. The README alongside the weights lists pinned backbone downloads and official simulator assets.

Each policy directory contains `model.safetensors` (student parameters and buffers), `config.json` (policy metadata) and `stats.json` (normalization keyed by embodiment). The 350k and 485k pretraining checkpoints share one table of 652 normalization groups across 27 trajectory components. Each benchmark uses the statistics shipped alongside its own weights. The Qwen processor/tokenizer and Wan dependencies are installed separately as described below.

All four entry points also accept an explicit path to a trusted full training `.pt` file. To export a benchmark checkpoint, run `python d0_runtime/export_checkpoint.py checkpoint.pt new_policy_directory`. For either pretraining checkpoint, also pass `--stats "$D0_CKPT_ROOT/pretrain/485000/stats.json"` to include the published grouped statistics. Exact training continuation uses the full checkpoint.

The table lists the published defaults. To evaluate a compatible checkpoint from another training step, pass `--checkpoint /path/to/policy_directory` to `pretrain/load_student.py` or `evaluation/serve_sim_policy.py`. For DexJoCo, pass the same `--checkpoint` option after the two positional episode arguments. The reported step comes from the selected checkpoint.

| Model | Initialization → saved step | Path below the prefix | Model input and output |
|---|---|---|---|
| Pretrain | PT v6, 485k | `pretrain/485000/` | Text state, 98D student, 951 entries. Last complete save before the voluntary pause. |
| Pretrain | PT v4, 350k | `pretrain/350000/` | Text state. Initialization used by the DexJoCo and LIBERO branches. |
| DexJoCo | 350k → 200k | `dexjoco/` | Continuous state, trained projection, 953 entries. One checkpoint for single and dual arms. |
| DexVerse | 200k → 60k | `dexverse/` | Shared 19-task text-state policy. Shadow wrist and finger commands. |
| Bench2Dex | 200k or 310k → 10k | `bench2dex/taskNN/` | 26 single-task policies with robot-specific joint maps. Tasks 26 and 32 use 200k. The remaining 24 use 310k. |

The Bench2Dex [task index](evaluation/Bench2Dex/tasks.json) maps each task to its checkpoint, policy and official dataset directory name.

## Inference environment

Use Linux with a CUDA GPU supporting BF16. The reference policy environment uses PyTorch 2.10.0, torchvision 0.25.0 and Transformers 5.2.0. In a dedicated Python 3.11 policy environment, install CUDA 12.8 PyTorch as described in [the installation guide](tutorials/installation.md). Use the upstream Transformers 5.2.0 Qwen module. The D0 adapters handle the prefix cache inside the policy. Skip the A1.5 Transformers replacement step in the stock installation guide. Install each simulator in its own environment using its official instructions. DexJoCo uses MuJoCo with EGL. DexVerse and Bench2Dex use Isaac Sim with an RTX renderer.

```bash
python -m pip install -e '.[benchmarks]'
python -m pip install flash-attn==2.8.3 flash-linear-attention==0.5.0 causal-conv1d==1.6.1 --no-build-isolation
export D0_POLICY_PYTHON="$(command -v python)"
export D0_CKPT_ROOT=/path/to/release_D0
export INTERNVLA_QWEN_PATH=/path/to/Qwen3.5-2B
export D0_WAN_PATH=/path/to/Wan2.2-TI2V-5B
```

The pretraining loader also reads the official A1.5-base weights during construction. Download the pinned file and set its directory before calling `pretrain/load_student.py`:

```bash
export D0_A15_BASE="$HOME/models/InternVLA-A1.5-base"
mkdir -p "$D0_A15_BASE"
curl -fL --retry 3 'https://huggingface.co/InternRobotics/InternVLA-A1.5-base/resolve/0b7de07193fe1ea67e2e7bdf12d095ffcf5bf865/model.safetensors' -o "$D0_A15_BASE/model.safetensors"
```

## Pretraining

`pretrain/fullpool-v210-resume-v6/` contains the deployed training loop, sampler, checkpoint writer, source-service reader and text-state model constructor. The sampler uses 85% trajectory and 15% M1 inputs. The checkpoint predates the randomized abs/delta candidate. The training loop requires the original data, adapters and eight-node runtime. See [training inputs and paths](pretrain/README.md) for the files supplied by the operator. The following command constructs the actual model on one GPU, loads the complete 485k student and checks every saved tensor against the loaded value:

```bash
"$D0_POLICY_PYTHON" -B pretrain/load_student.py
```

## Post-training

Start with [SageVLA D0 post-training](posttrain/README.md), the shared entry point
for users and agents running staged Sys1 and Sys0 training or joint Full/KI training.
To inspect the pretraining statistics, select the group used by the trajectory adapter. For example, `HRhuman/allegro` identifies the HRhuman Allegro hand profile. The sample mask determines the active slots. Groups with an `eef_scale_policy` also specify a scale floor for end-effector coordinates.

```python
import json
import os
from pathlib import Path

table = json.loads((Path(os.environ["D0_CKPT_ROOT"]) / "pretrain/485000/stats.json").read_text())
group = table["HRhuman/allegro"]
state_stats, action_stats = group["observation.state"], group["action"]
```

## DexJoCo

Set `DEXJOCO_ROOT` to the official checkout containing the `dexjoco/` simulator package and the OpenPI client. In the simulator environment, set its Python interpreter and run either example from the D0 checkout:

```bash
export D0_SIM_PYTHON="$(command -v python)"
export DEXJOCO_ROOT=/path/to/dexjoco
bash evaluation/DexJoCo98/run_episode.sh pick_bucket "$PWD/bucket-result"
bash evaluation/DexJoCo98/run_episode.sh bimanual_hanoi "$PWD/hanoi-result"
```

Each command requires a new output directory. The default is one episode. Use `--episodes 50` for the paper’s per-task sample size. It starts a local policy, loads all 953 student entries, performs two warmups, resets the policy seed and runs one real `rand_obj` episode with seed 0. The FM policy makes 10 denoising steps and predicts 50×98 actions. The adapter returns 50×22 for the single arm or 50×44 for the dual arm. The asynchronous evaluator uses horizon 30 and replans when fewer than 24 actions remain. `episode/EVALUATION_CONTRACT.json` records the checked server identity, environment outcome and camera videos. A completed episode can have either outcome.

## DexVerse and Bench2Dex

Launch the policy and the Isaac Sim 5.1 client in separate processes. The simulator connects to the policy on localhost. When running on two machines, forward the selected port. Run the appropriate server in the policy environment:

```bash
"$D0_POLICY_PYTHON" evaluation/serve_sim_policy.py DexVerse --output /tmp/new-dexverse-server
# Or, for a Bench2Dex task:
"$D0_POLICY_PYTHON" evaluation/serve_sim_policy.py Bench2Dex --task-id 44 --output /tmp/new-bench44-server
```

Use one server at a time per port. Both predict 50 steps and return 10 steps per observation. For DexVerse set `DEXVERSE_REPO` to the installed [DexVerse develop checkout](https://github.com/ycyao216/DexVerse/tree/17c03896047364f2d7c62f95008bd7039b26598e) with the Shadow robot, scenes, meshes and textures. With its Isaac Python active:

```bash
export PYTHONPATH="$DEXVERSE_REPO/source/dexverse:$DEXVERSE_REPO/scripts/demo_tools${PYTHONPATH:+:$PYTHONPATH}"
python evaluation/DexVerse/eval_task_v2.py --task Dexverse-BimanualLiftCarton-v0 \
    --start-episode 0 --episodes 1 --port 19020 --device cuda:0 --headless --output /tmp/dexverse-episode
```

For Bench2Dex install the [native simulator and dataset](https://github.com/Bench2Dex/Bench2Dex/tree/fc9fc3da6719d5a09d2d306dcc80144cba2cc629) and set `BENCH2DEX_ROOT` to the checkout containing `run_policy.py`. The released scene must match the installed one. Download the task's official teleopdata replay files and point `--dataset-root` at the directory containing the named task folders. Use the Isaac Python environment and select one visible GPU. For example:

```bash
export CUDA_VISIBLE_DEVICES=0
python evaluation/Bench2Dex/run_episode.py --task-id 44 --generalization-profile none --port 19020 \
    --dataset-root /path/to/teleopdata/dataset --output /tmp/new-bench44-episode
```

On hosts where the Isaac renderer index differs from the visible CUDA ordinal, set `BENCH_PHYSICAL_GPU` to the renderer index. The client selects the task's native dimension, four-camera observations, original episode budget and seed. The channels are `none`, `cov_only`, `inv_only` and `inv_cov`. The first three use frozen anchors. The task servers preserve their original checkpoint bindings and inference configurations, including the distinct constructors used for the two 310k evaluation batches.

## LIBERO

For the archived LIBERO policy, set `D0_LIBERO_CHECKPOINT` to the local path of the restored 200k `checkpoint.pt`. The release includes the native policy loader, suite normalization, RGB observation encoder, live-pose action decoder and reference vector protocol. For a one-step native smoke, activate the LIBERO simulator environment and supply the task's official BDDL, initialization file and instruction. The smoke uses held-out initial state 20 and the same five settling steps as the frozen evaluation:

```bash
export D0_LIBERO_CHECKPOINT=/path/to/libero/checkpoint.pt
export PYTHONPATH="$PWD/evaluation/LIBERO-D0/policy:$PWD/src:$PWD/d0_runtime:$LIBERO_ROOT"
python -m libero98.smoke --suite libero_spatial --bddl "$BDDL" \
    --init-states "$INIT_STATES" --instruction "$INSTRUCTION"
```

The native LIBERO environment requires robosuite, simulator assets and its configuration.
