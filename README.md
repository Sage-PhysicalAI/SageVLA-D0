<div align="center">

<h1>SageVLA-D0</h1>
<h3>A Dual-System Framework for High-Frequency Interaction-Aware Dexterous Manipulation</h3>

[![Paper on arXiv](https://img.shields.io/badge/Paper-arXiv-red.svg)](https://arxiv.org/abs/2612.02556)
[![Project Page](https://img.shields.io/badge/Website-Project_Page-blue.svg)](https://sage-physicalai.github.io/SageVLA-D0/)
[![Models on Hugging Face](https://img.shields.io/badge/HuggingFace-Models-blue?logo=huggingface)](https://huggingface.co/collections/InternRobotics/sagevla-d0)
[![License](https://img.shields.io/badge/License-CC_BY--NC--SA_4.0-lightgrey.svg)](LICENSE)

<a href="https://arxiv.org/html/2612.02556v1#S0.F1">
  <img src="assets/sagevla-d0-overview.png" alt="SageVLA-D0 training data, dual-system policy, and real-world and simulation evaluations" width="95%">
</a>

</div>

<a id="table-of-contents"></a>

## 📚 Table of Contents

- [✨ Highlights](#highlights)
- [📦 Checkpoints](#checkpoints)
- [🗂️ Repository Layout](#repository-layout)
- [⚙️ Installation](#installation)
- [🚀 Quick Start](#quick-start)
- [🧩 Pretraining](#pretraining)
- [🧪 Simulation Evaluation](#simulation-evaluation)
  - [DexJoCo](#dexjoco) · [DexVerse](#dexverse) · [Bench2Dex](#bench2dex)
- [🎯 Post-training](#post-training)
- [🦾 Real-Robot Deployment](#real-robot-deployment)
- [⚡ Inference Acceleration Skill](#inference-acceleration-skill)
- [📌 License and Citation](#license-and-citation)

<a id="highlights"></a>

## ✨ Highlights

- **Dual-system policy for contact-rich manipulation.** System 1 plans coordinated arm and hand motion at 10 Hz. System 0 refines arm motion at 40 Hz by combining System 1’s hybrid guidance (cached vision–language context and the planned arm trajectory) with live wrist force–torque feedback.
- **Cross-embodiment dexterity pretraining.** System 1 learns coordinated arm–hand planning from approximately 12,000 hours of human and robot manipulation across 19 datasets, alongside vision–language data. A shared 98-dimensional state and action layout supports training across embodiments. System 0 is then pretrained on paired pose and wrench recordings with System 1 frozen.
- **Asynchronous deployment and inference acceleration.** System 0 continues refining arm motion while System 1 computes its next plan. The bundled inference optimization skill helps agents profile bottlenecks and validate numerical agreement and latency gains against native inference.

**Real-world results.** SageVLA-D0 achieved **85.71% mean success** across seven settings covering six contact-rich tasks, compared with **45.71%** for System 1 alone. [Table 1](https://arxiv.org/html/2612.02556v1#S6.T1)

**Simulation results.** Standalone System 1 results on DexJoCo and DexVerse. [Tables 4 and 5](https://arxiv.org/html/2612.02556v1#S6.T4)

| DexJoCo · `rand_obj` (11 tasks) | DexVerse (19 tasks) |
| :---: | :---: |
| **66.18% success** | **53.79% success** |

<a id="checkpoints"></a>

## 📦 Checkpoints

| Model | Intended use | Hugging Face |
| --- | --- | :---: |
| SageVLA-D0-Base | Initialize downstream training from the 350k-step pretrained policy. | [![Download Base](https://img.shields.io/badge/HuggingFace-Model-blue?logo=huggingface)](https://huggingface.co/InternRobotics/SageVLA-D0-Base) |
| SageVLA-D0-Dexjoco | Evaluate one policy on six single-arm and five bimanual DexJoCo tasks. | [![Download DexJoCo](https://img.shields.io/badge/HuggingFace-Model-blue?logo=huggingface)](https://huggingface.co/InternRobotics/SageVLA-D0-Dexjoco) |
| SageVLA-D0-Dexverse | Evaluate one Shadow hand policy across 19 DexVerse tasks. | [![Download DexVerse](https://img.shields.io/badge/HuggingFace-Model-blue?logo=huggingface)](https://huggingface.co/InternRobotics/SageVLA-D0-Dexverse) |

> [!NOTE]
> All three checkpoints contain System 1. Use each model with the configuration and normalization statistics from its own repository. The [real-robot deployment guide](deployment/README.md) describes the additional System 0 or joint checkpoint for dual-system control.

<a id="repository-layout"></a>

## 🗂️ Repository Layout

```text
SageVLA-D0/
├── assets/                          # README figures
├── configs/                         # Pretraining weight rules
├── d0_runtime/                      # Checkpoint loading and runtime utilities
├── deployment/
│   ├── configs/                     # Robot station templates
│   ├── hardware/                    # Hardware adapters
│   ├── client.py                    # Robot client and mock mode
│   └── serve.py                     # Policy server
├── evaluation/                      # Simulation evaluation adapters
├── posttrain/
│   ├── configs/                     # Training configuration templates
│   ├── data-format.md               # Dataset preparation and format
│   ├── train.py                     # Post-training entry point
│   └── train.sh                     # Staged and joint training launcher
├── pretrain/
│   ├── training/                    # System 1 training loop
│   └── sys0/                        # System 0 pretraining recipe
├── skills/
│   ├── data-clean/                  # Dataset cleaning
│   └── vla-inference-optimizer/      # Inference acceleration
├── src/lerobot/
│   ├── datasets/sagevla_d0/          # Dataset preparation and loaders
│   └── policies/sagevla_d0/         # System 1 and System 0 implementations
├── tests/                           # Regression checks
└── tutorials/                       # Environment setup
```

<a id="installation"></a>

## ⚙️ Installation

The policy environment uses **Python 3.11**, **CUDA 12.8** and **PyTorch 2.10.0** on Linux with a BF16-capable NVIDIA GPU. Run the following commands in Bash.

### Inference Environment

```bash
git clone https://github.com/Sage-PhysicalAI/SageVLA-D0.git SageVLA-D0
cd SageVLA-D0
conda create -y -n d0-policy python=3.11
conda activate d0-policy
conda install -y -c conda-forge ffmpeg
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[benchmarks]'
python -m pip install flash-attn==2.8.3 flash-linear-attention==0.5.0 causal-conv1d==1.6.1 --no-build-isolation
export D0_POLICY_PYTHON="$(command -v python)"
```

Use the Qwen implementation shipped with Transformers 5.2.0 in this environment. The Transformers replacement step in the stock A1.5 tutorial applies only to A1.5.

See the [installation guide](tutorials/installation.md#sagevla-d0-model-environment) for the post-training, server, and client environments.

<a id="quick-start"></a>

## 🚀 Quick Start

Load SageVLA-D0-Base on one GPU. A simulator is only required for [closed-loop evaluation](#simulation-evaluation).

> **Using a coding agent?** Tell it your goal and ask it to read [AGENTS.md](AGENTS.md) for the relevant workflow and validation steps.

### Download the Weights

Choose a local model directory and run the following in the same shell. SageVLA-D0-Base provides the pretrained System 1 policy weights in `model.safetensors`, its configuration in `config.json`, and normalization statistics grouped by data source and embodiment in `stats.json`. The Base loader also uses the original InternVLA-A1.5 weights during model construction.

```bash
export D0_ASSET_ROOT="$HOME/models/SageVLA-D0"
export D0_CKPT_ROOT="$D0_ASSET_ROOT/checkpoints"
export INTERNVLA_QWEN_PATH="$D0_ASSET_ROOT/Qwen3.5-2B"
export D0_WAN_PATH="$D0_ASSET_ROOT/Wan2.2-TI2V-5B"
export D0_A15_BASE="$D0_ASSET_ROOT/InternVLA-A1.5-base"

hf download InternRobotics/SageVLA-D0-Base model.safetensors config.json stats.json \
  --local-dir "$D0_CKPT_ROOT/pretrain/350000"
hf download InternRobotics/InternVLA-A1.5-base model.safetensors \
  --revision 0b7de07193fe1ea67e2e7bdf12d095ffcf5bf865 --local-dir "$D0_A15_BASE"
```

<details>
<summary>Download the shared Qwen processor and backbone files and the Wan weights (required once, 27.39 GB)</summary>

Base, DexJoCo and DexVerse use the same Qwen and Wan directories. These commands download the files from the pinned ModelScope revisions.

```bash
qwen_url='https://modelscope.cn/Qwen/Qwen3.5-2B/resolve/a134f7aed769e9f4ad1e2a10ee1d5ebc62c3d67c'
wan_url='https://modelscope.cn/Wan-AI/Wan2.2-TI2V-5B/resolve/31446ec137fae50c444fcca852c06e218b5dedf3'

(
  set -e
  mkdir -p "$INTERNVLA_QWEN_PATH" "$D0_WAN_PATH"
  for file in config.json model.safetensors.index.json \
      model.safetensors-00001-of-00001.safetensors \
      preprocessor_config.json video_preprocessor_config.json chat_template.jinja \
      tokenizer.json tokenizer_config.json vocab.json merges.txt; do
    curl -fL --retry 3 "$qwen_url/$file" -o "$INTERNVLA_QWEN_PATH/$file"
  done
  for file in config.json diffusion_pytorch_model.safetensors.index.json \
      diffusion_pytorch_model-00001-of-00003.safetensors \
      diffusion_pytorch_model-00002-of-00003.safetensors \
      diffusion_pytorch_model-00003-of-00003.safetensors Wan2.2_VAE.pth; do
    curl -fL --retry 3 "$wan_url/$file" -o "$D0_WAN_PATH/$file"
  done
)
```

</details>

### Load Base

```bash
CUDA_VISIBLE_DEVICES=0 "$D0_POLICY_PYTHON" pretrain/load_student.py \
  --checkpoint "$D0_CKPT_ROOT/pretrain/350000"
```

On success the final JSON line includes `"passed": true`, `"step": 350000` and `"tokenize_state": true`. The loader checks the saved weights against the loaded model. The `tokenize_state` field means the policy encodes robot state as text tokens. To train on your own data, continue with [post-training](#post-training).

<a id="pretraining"></a>

## 🧩 Pretraining

We pretrain SageVLA-D0's System 1 on manipulation trajectories (85%) and vision–language examples (15%). Reproducing this recipe requires the prepared data, dataset adapters, source manifests and distributed runtime. The System 1 architecture is based on [InternVLA-A1.5](https://github.com/Sage-PhysicalAI/SageVLA-A-series/tree/internvla-a15).

System 0 is pretrained on paired end-effector poses and wrist wrenches under guidance from the frozen System 1.

See the [pretraining guide](pretrain/README.md) for both systems' training recipes.

<a id="simulation-evaluation"></a>

## 🧪 Simulation Evaluation

Start from the policy environment and shared backbones above. Each benchmark uses its own simulator environment, policy checkpoint and statistics. Run commands from the D0 repository root and choose a fresh output directory for each run.

### DexJoCo

Download the DexJoCo policy, then install the [official MuJoCo simulator and OpenPI client](https://github.com/brave-eai/dexjoco/tree/8d23b0fab23b17a58c4b55f3942e17013aaf8267). The simulator uses EGL for rendering.

```bash
hf download InternRobotics/SageVLA-D0-Dexjoco model.safetensors config.json stats.json \
  --local-dir "$D0_CKPT_ROOT/dexjoco"
export DEXJOCO_ROOT="$HOME/benchmarks/dexjoco"
git clone https://github.com/brave-eai/dexjoco.git "$DEXJOCO_ROOT"
git -C "$DEXJOCO_ROOT" checkout 8d23b0fab23b17a58c4b55f3942e17013aaf8267
(cd "$DEXJOCO_ROOT" && conda env create -f environment-dexjoco.yaml)
conda activate dexjoco
export D0_SIM_PYTHON="$(command -v python)"

bash evaluation/DexJoCo98/run_episode.sh pick_bucket "$PWD/bucket-result"
bash evaluation/DexJoCo98/run_episode.sh bimanual_hanoi "$PWD/hanoi-result"
```

The examples run one single-arm and one bimanual episode. Each writes `episode/EVALUATION_CONTRACT.json` under its output directory. For the paper protocol, run all 11 tasks with `--episodes 50` per task.

### DexVerse

The [official DexVerse checkout](https://github.com/ycyao216/DexVerse/tree/17c03896047364f2d7c62f95008bd7039b26598e) supplies the simulator. Install it with Isaac Sim 5.1 and an RTX renderer, and obtain the Shadow robot, task scenes, meshes and textures from the [official assets](https://huggingface.co/datasets/dexverse/DexVerse_release).

In the **policy terminal**, activate `d0-policy` and use the model paths from the quick start:

```bash
hf download InternRobotics/SageVLA-D0-Dexverse model.safetensors config.json stats.json \
  --local-dir "$D0_CKPT_ROOT/dexverse"
python evaluation/serve_sim_policy.py DexVerse --output "$PWD/dexverse-server"
```

Once the server is ready, run one episode in a **second terminal** from the D0 repository root with the Isaac environment active. Set `DEXVERSE_REPO` to the installed DexVerse checkout.

```bash
export PYTHONPATH="$DEXVERSE_REPO/source/dexverse:$DEXVERSE_REPO/scripts/demo_tools${PYTHONPATH:+:$PYTHONPATH}"
python evaluation/DexVerse/eval_task.py --task Dexverse-BimanualLiftCarton-v0 \
  --start-episode 0 --episodes 1 --port 19020 --device cuda:0 --headless \
  --output "$PWD/dexverse-episode"
```

### Bench2Dex

The [Bench2Dex adapter](evaluation/Bench2Dex/) supports 26 task-specific policies. Their weights are outside the three-model Hugging Face collection. Users who already have a compatible checkpoint can select the matching [task ID](evaluation/Bench2Dex/tasks.json) and install the [official simulator and replay data](https://github.com/Bench2Dex/Bench2Dex/tree/fc9fc3da6719d5a09d2d306dcc80144cba2cc629).

<a id="post-training"></a>

## 🎯 Post-training

SageVLA-D0-Base provides the starting weights for System 1. In the [post-training environment](tutorials/installation.md#data-preparation-and-post-training), fill in the [config template](posttrain/configs/sagevla_d0.example.json) with your [LeRobot v3 dataset](posttrain/data-format.md) and model paths, then save it as `$HOME/sagevla-d0-posttrain/input.json`.

From the repository root, prepare the dataset and use the generated `training.json` to train System 1.

```bash
RUN="$HOME/sagevla-d0-posttrain"
PYTHONPATH=src python -m lerobot.datasets.sagevla_d0.prepare \
  --config "$RUN/input.json" --output "$RUN/prepared"
bash posttrain/train.sh sys1 --config "$RUN/prepared/training.json" --output "$RUN/sys1"
```

After System 1 finishes, set `assets.trained_sys1` in `training.json` to the path of `$RUN/sys1/checkpoint.pt`. Then train System 0 with System 1 frozen.

```bash
bash posttrain/train.sh sys0 --config "$RUN/prepared/training.json" --output "$RUN/sys0"
```

See the [post-training guide](posttrain/README.md) for checkpoint setup and joint training.

<a id="real-robot-deployment"></a>

## 🦾 Real-Robot Deployment

Use your post-training checkpoints and matching normalization statistics to prepare a private deployment config. Set up the server and client environments.

From the repository root, start the server in one terminal. Once it is ready, run the mock client in a second terminal to check the full inference loop with synthetic observations.

```bash
# Server terminal
python -m deployment.serve --config /path/to/station.json

# Client terminal
python -m deployment.client --config /path/to/station.json --mock --duration 20
```

See the [deployment guide](deployment/README.md) for environment setup, hardware execution, and the interface contract.

<a id="inference-acceleration-skill"></a>

## ⚡ Inference Acceleration Skill

To optimize VLA inference, open this repository in your coding agent and give it a request like this.

```text
Read and follow skills/vla-inference-optimizer/SKILL.md to optimize SageVLA-D0 inference.
```

If the skill is registered, invoke it as `$vla-inference-optimizer`.

Parts of the inference acceleration implementation draw on [RealtimeVLA](https://github.com/dexmal/realtime-vla) and [FluxVLA](https://github.com/FluxVLA/FluxVLA).

See the [inference acceleration guide](skills/vla-inference-optimizer/README.md) for setup and examples.

<a id="license-and-citation"></a>

## 📌 License and Citation

The code and the three SageVLA-D0 checkpoints are released under [CC BY-NC-SA 4.0](LICENSE). If you use SageVLA-D0 in your research, please cite the [technical report](https://arxiv.org/abs/2612.02556).

```bibtex
@misc{zhu2026sagevlad0dualsystemframeworkhighfrequency,
      title={SageVLA-D0: A Dual-System Framework for High-Frequency Interaction-Aware Dexterous Manipulation},
      author={Yangkun Zhu and Yifan Zhu and Chengyu Lin and Jiaqi Quan and Zilong Xie and Wensi Huang and Yang Li and Minghao Liu and Jinda Du and Xingyu Ji and Yao Mu and Tutian Tang and Haoxiang Ma and Junhao Cai and Dong Wei and Jianwei Niu and Xiaoxu Xu and Yuan Xie and Fengming Shi and Wenqiang Xu and Xueyue Zhu and Yifu Yuan and Ce Hao and Jinhui Ye and Shiquan Wang and Cewu Lu and Qiaojun Yu and Weinan Zhang},
      year={2026},
      eprint={2612.02556},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2612.02556},
}
```
