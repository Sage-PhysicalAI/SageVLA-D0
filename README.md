# InternVLA-D0

This branch contains the 98-dimensional InternVLA-D0 pretraining model and the inference code used for DexJoCo, DexVerse, Bench2Dex and LIBERO. Each benchmark uses its own action representation, statistics and checkpoint. Select the benchmark before starting its policy.

For SageVLA D0 post-training and real-robot deployment, start with the
[agent guide](AGENTS.md) or the [deployment guide](deployment/README.md).

## Checkpoints

The four directories are `pretrain/`, `dexjoco/`, `dexverse/` and `bench2dex/`. Each Bench2Dex task directory contains its checkpoint, training statistics, completion receipt and anchors. The object-store prefix is `eailab_ft:linchengyu/checkpoints/InternVLA-D0/release_D0/`. On PT it is mounted at `/path/to/private-resource`. Set `D0_CKPT_ROOT` when using another filesystem mount. Keep `COMPLETE.json` beside each `checkpoint.pt`. The files are trusted PyTorch training checkpoints and include optimizer state. The inference loaders select the model and the corresponding statistics.

| Model | Initialization → saved step | Path below the prefix | Model input and output |
|---|---|---|---|
| Pretrain | PT v6, 485k | `pretrain/485000/checkpoint.pt` | Text state, 98D student, 951 entries. Last complete save before the voluntary pause. |
| Pretrain | PT v4, 350k | `pretrain/350000/checkpoint.pt` | Text state. Initialization used by the DexJoCo and LIBERO branches. |
| DexJoCo | 350k → 200k | `dexjoco/checkpoint.pt` | Continuous state, trained projection, 953 entries. One checkpoint for single and dual arms. |
| DexVerse | 200k → 60k | `dexverse/checkpoint.pt` | Shared 19-task text-state policy. Shadow wrist and finger commands. |
| Bench2Dex | 200k or 310k → 10k | `bench2dex/taskNN/checkpoint.pt` | 26 single-task policies with robot-specific joint maps. Tasks 26 and 32 use 200k. The remaining 24 use 310k. |

`manifest.json` in the checkpoint prefix records file sizes and source paths. The Bench2Dex [task index](evaluation/Bench2Dex/tasks.json) binds task, robot, checkpoint, inference code, native dimension and anchors. DexVerse and Bench2Dex also have an external copy of their training statistics beside the checkpoint.

## PT environment

The policy and simulator use separate interpreters. The PT policy environment used for this release has PyTorch 2.10.0, torchvision 0.25.0 and Transformers 5.2.0. The DexJoCo simulator uses MuJoCo 3.4.0, NumPy 1.26.4 and PyOpenGL 3.1.10. Set the paths below for a different installation. Model assets, native simulators and drivers are external dependencies.

```bash
export D0_POLICY_PYTHON=/path/to/private-resource
export D0_SIM_PYTHON=/path/to/private-resource
export D0_ACTIVATE=/path/to/private-resource
export INTERNVLA_QWEN_PATH=/path/to/private-resource
export D0_WAN_PATH=/path/to/private-resource
export INTERNVLA_FAST_TOKENIZER_PATH=/path/to/private-resource
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
```

Use the local Qwen processor/tokenizer and Wan checkpoint index, three diffusion shards and VAE. The pretraining constructor additionally accepts `D0_A15_BASE`, the directory containing the original A1.5 `model.safetensors`. Stock A1.5 training and other benchmark launchers have been removed from this release branch.

## Pretraining

`pretrain/fullpool-v210-resume-v6/` contains the deployed training loop, sampler, checkpoint writer, source-service reader and text-state model constructor. The sampler uses 85% trajectory and 15% M1 inputs. The checkpoint predates the randomized abs/delta candidate. Full training requires the private PT manifests, GPFS packs, dataset adapters, calibration and eight-node runtime. The release includes the original recipe and resume binding for inspection. The following command constructs the actual model on one GPU, loads the complete 485k student and checks every saved tensor against the loaded value:

```bash
source "$D0_ACTIVATE"
"$D0_POLICY_PYTHON" -B pretrain/load_student.py
```

## Post-training

Start with [SageVLA D0 post-training](posttrain/README.md), the shared entry point
for users and agents running staged Sys1 and Sys0 training or joint Full/KI training.

## DexJoCo

Use one visible GPU, the complete DexJoCo simulation checkout including its assets and OpenPI client, and an EGL-capable driver. Set `DEXJOCO_ROOT` to the simulator root and `D0_WS_DEPS` to the policy environment's websocket package directory if needed. Both have PT defaults. On PT development machine `dev-d897457d-0`, enable its matching NVIDIA EGL userspace libraries before launching. On a machine with system EGL, omit this override.

```bash
export D0_EGL_ROOT=/path/to/private-resource
bash evaluation/DexJoCo98/run_episode.sh pick_bucket "$PWD/bucket-result"
bash evaluation/DexJoCo98/run_episode.sh bimanual_hanoi "$PWD/hanoi-result"
```

Each command requires a new output directory. It starts a local policy, loads all 953 student entries, performs two warmups, resets the policy seed and runs one real `rand_obj` episode with seed 0. The FM policy makes 10 denoising steps and predicts 50×98 actions. The adapter returns 50×22 for the single arm or 50×44 for the dual arm. The asynchronous evaluator uses horizon 30 and replans when fewer than 24 actions remain. `episode/EVALUATION_CONTRACT.json` records the checked server identity, environment outcome and camera videos. A completed episode can have either outcome.

## DexVerse and Bench2Dex

Launch the policy and the Isaac Sim 5.1 client in separate processes. The simulator connects to the policy on localhost. When running on two machines, forward the selected port. On PT the extra HDF5 Python package used by the policies is available at:

```bash
export D0_POLICY_DEPS=/path/to/private-resource
source "$D0_ACTIVATE"
"$D0_POLICY_PYTHON" evaluation/serve_sim_policy.py DexVerse --output /tmp/new-dexverse-server
# Or, for a Bench2Dex task:
"$D0_POLICY_PYTHON" evaluation/serve_sim_policy.py Bench2Dex --task-id 44 --output /tmp/new-bench44-server
```

Use one server at a time per port. Both predict 50 steps and return 10 steps per observation. For DexVerse set `DEXVERSE_REPO` to the installed [DexVerse develop checkout](https://github.com/ycyao216/DexVerse/tree/develop) with the Shadow robot, scenes, meshes and textures. With its Isaac Python active:

```bash
export PYTHONPATH="$DEXVERSE_REPO/source/dexverse:$DEXVERSE_REPO/scripts/demo_tools"
python evaluation/DexVerse/eval_task_v2.py --task Dexverse-BimanualLiftCarton-v0 \
    --episode-start 0 --episodes 1 --port 19020 --device cuda:0 --headless --output /tmp/dexverse-episode
```

For Bench2Dex install the [native simulator and dataset](https://github.com/Bench2Dex/Bench2Dex) and set `BENCH2DEX_ROOT` to the checkout containing `run_policy.py`. The released scene must match the installed one. Extract the task's Ceph `bench2dex/taskNN/anchors.tar.gz` into an anchor root. Use the Isaac Python environment, a single visible GPU and the physical renderer index. For example:

```bash
export BENCH_PHYSICAL_GPU=0
python evaluation/Bench2Dex/run_episode.py --task-id 44 --channel none --port 19020 \
    --anchor-root /path/to/extracted/anchors --output /tmp/new-bench44-episode
```

The client selects the task's native dimension, four-camera observations, original episode budget and seed. The channels are `none`, `cov_only`, `inv_only` and `inv_cov`. The first three use frozen anchors. The task servers preserve their original checkpoint bindings and inference configurations, including the distinct constructors used for the two 310k evaluation batches.

## LIBERO

The LIBERO checkpoint is available separately at `eailab_ft:linchengyu/checkpoints/libero-c350-bs4-200k-resume180k-v9/200000/checkpoint.pt`. Keep its `COMPLETE.json` alongside it and set `D0_LIBERO_CHECKPOINT` if using a different local mount. The release includes the native policy loader, suite normalization, RGB observation encoder, live-pose action decoder and reference vector protocol. For a one-step native smoke, activate the LIBERO simulator environment and supply the task's official BDDL, initialization file and instruction. The smoke uses held-out initial state 20 and the same five settling steps as the frozen evaluation:

```bash
export PYTHONPATH="$PWD/evaluation/LIBERO-D0/policy:$PWD/src:$PWD/d0_runtime:$LIBERO_ROOT"
python -m libero98.smoke --suite libero_spatial --bddl "$BDDL" \
    --init-states "$INIT_STATES" --instruction "$INSTRUCTION"
```

The native LIBERO environment must include robosuite, simulator assets and its configuration. The PT reference used OSMesa for this benchmark. The DexJoCo checks above use NVIDIA EGL.
