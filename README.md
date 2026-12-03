# SageVLA-D0: A Dual-System Framework for High-Frequency Interaction-Aware Dexterous Manipulation

[![SageVLA-D0 training data, dual-system policy, and real-world and simulation evaluations](assets/sagevla-d0-overview.png)](https://arxiv.org/html/2612.02556v1#S0.F1)

[![Paper on arXiv](https://img.shields.io/badge/Paper-arXiv-red.svg)](https://arxiv.org/abs/2612.02556)
[![Project Page](https://img.shields.io/badge/Website-Project_Page-blue.svg)](https://sage-physicalai.github.io/SageVLA-D0/)
[![Models on Hugging Face](https://img.shields.io/badge/HuggingFace-Models-blue?logo=huggingface)](https://huggingface.co/collections/InternRobotics/sagevla-d0)
[![License](https://img.shields.io/badge/License-CC_BY--NC--SA_4.0-lightgrey.svg)](LICENSE)

## Highlights

> **SageVLA-D0** pairs a vision–language–action policy that plans arm and hand movements with a faster controller that responds to contact.

- **System 1 · Motion planning at 10 Hz.** Given camera images, an instruction and the observed state, the policy predicts a chunk of 50 coordinated arm and hand actions. It uses a shared 98-dimensional action layout across embodiments.
- **System 0 · Arm refinement at 40 Hz.** Between plans, the controller uses recent end-effector poses and force–torque measurements to refine arm motion.

**Simulation results.** Mean success rates for standalone System 1, evaluated over 50 episodes per task. The model cards include the per-task breakdowns from [Tables 4 and 5 of the paper](https://arxiv.org/html/2612.02556v1#S6.T4).

| DexJoCo · `rand_obj` (11 tasks) | DexVerse (19 tasks) |
| :---: | :---: |
| **66.18%** (550 episodes) | **53.79%** (511 of 950 episodes) |

## Checkpoints

| Model | Intended use | Hugging Face |
| --- | --- | :---: |
| SageVLA-D0-Base | Initialize downstream training from the 485k-step pretrained policy. | [![Download Base](https://img.shields.io/badge/HuggingFace-Model-blue?logo=huggingface)](https://huggingface.co/InternRobotics/SageVLA-D0-Base) |
| SageVLA-D0-Dexjoco | Evaluate one policy on six single-arm and five bimanual DexJoCo tasks. | [![Download DexJoCo](https://img.shields.io/badge/HuggingFace-Model-blue?logo=huggingface)](https://huggingface.co/InternRobotics/SageVLA-D0-Dexjoco) |
| SageVLA-D0-Dexverse | Evaluate one Shadow hand policy across 19 DexVerse tasks. | [![Download DexVerse](https://img.shields.io/badge/HuggingFace-Model-blue?logo=huggingface)](https://huggingface.co/InternRobotics/SageVLA-D0-Dexverse) |

> [!NOTE]
> All three checkpoints contain System 1. Use each model with the configuration and normalization statistics from its own repository. The [real-robot deployment guide](deployment/README.md) describes the additional System 0 or joint checkpoint for dual-system control.

## Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Pretraining](#pretraining)
- [Post-training](#post-training)
- [Simulation Evaluation](#simulation-evaluation)
  - [DexJoCo](#dexjoco) · [DexVerse](#dexverse) · [Bench2Dex](#bench2dex)
- [Real-Robot Deployment](#real-robot-deployment)
- [License and Citation](#license-and-citation)

---

## Installation

The policy environment uses **Python 3.11**, **CUDA 12.8** and **PyTorch 2.10.0** on Linux with a BF16-capable NVIDIA GPU. Run the following commands in Bash.

### Inference Environment

```bash
git clone --branch release_D0 https://github.com/Sage-PhysicalAI/SageVLA-D0.git SageVLA-D0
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

---

## Quick Start

Load SageVLA-D0-Base on one GPU. A simulator is only required for [closed-loop evaluation](#simulation-evaluation).

### Download the Weights

Choose a local model directory and run the following in the same shell. SageVLA-D0-Base provides the pretrained System 1 policy weights in `model.safetensors`, its configuration in `config.json`, and normalization statistics grouped by data source and embodiment in `stats.json`. The Base loader also uses the original InternVLA-A1.5 weights during model construction.

```bash
export D0_ASSET_ROOT="$HOME/models/SageVLA-D0"
export D0_CKPT_ROOT="$D0_ASSET_ROOT/checkpoints"
export INTERNVLA_QWEN_PATH="$D0_ASSET_ROOT/Qwen3.5-2B"
export D0_WAN_PATH="$D0_ASSET_ROOT/Wan2.2-TI2V-5B"
export D0_A15_BASE="$D0_ASSET_ROOT/InternVLA-A1.5-base"

hf download InternRobotics/SageVLA-D0-Base model.safetensors config.json stats.json \
  --local-dir "$D0_CKPT_ROOT/pretrain/485000"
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
  --checkpoint "$D0_CKPT_ROOT/pretrain/485000"
```

On success the final JSON line includes `"passed": true`, `"step": 485000` and `"tokenize_state": true`. The loader checks the saved weights against the loaded model. The `tokenize_state` field means the policy encodes robot state as text tokens. To train on your own data, continue with [post-training](#post-training).

---

## Pretraining

The original System 1 recipe mixes manipulation trajectories (85%) with vision–language examples (15%). Re-running it requires the prepared data, dataset adapters, source manifests and distributed runtime described in the [pretraining guide](pretrain/README.md). For downstream tasks, initialize System 1 from SageVLA-D0-Base. Use the [post-training guide](posttrain/README.md#configure-private-assets) to prepare the weights for the training launcher.

---

## Post-training

To train on your own trajectories, start with [data preparation](posttrain/data-format.md) and the [post-training guide](posttrain/README.md). The guide covers training System 1 from Base, fitting System 0 with System 1 frozen, and joint training. It includes Revo2 and Wuji configuration templates and single-rank checks for the data and weights.

---

## Simulation Evaluation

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
python evaluation/DexVerse/eval_task_v2.py --task Dexverse-BimanualLiftCarton-v0 \
  --start-episode 0 --episodes 1 --port 19020 --device cuda:0 --headless \
  --output "$PWD/dexverse-episode"
```

### Bench2Dex

The [Bench2Dex adapter](evaluation/Bench2Dex/) supports 26 task-specific policies. Their weights are outside the three-model Hugging Face collection. Users who already have a compatible checkpoint can select the matching [task ID](evaluation/Bench2Dex/tasks.json) and install the [official simulator and replay data](https://github.com/Bench2Dex/Bench2Dex/tree/fc9fc3da6719d5a09d2d306dcc80144cba2cc629).

---

## Real-Robot Deployment

The [deployment guide](deployment/README.md) runs a policy server and a robot client for Flexiv setups. Supply the paired System 1 and System 0 checkpoints or a joint checkpoint, the corresponding normalization statistics, and the calibration for your station. Start with the guide’s mock-client example to check timing before connecting hardware. The [interface specification](deployment/interface.md) documents camera order, state slots and control timing.

---

## License and Citation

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
