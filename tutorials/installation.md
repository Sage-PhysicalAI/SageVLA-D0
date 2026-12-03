# Installation

For the pretrained Base model and simulation benchmarks, follow the
[inference environment](../README.md#inference-environment) and
[checkpoint downloads](../README.md#download-the-weights). Use the Qwen
implementation supplied with Transformers 5.2.0.

For data preparation, post-training and Flexiv deployment, use the
role-specific environments below. Run commands from the SageVLA-D0
repository root.

## SageVLA D0 model environment

Use Linux x86-64 with an NVIDIA driver that supports CUDA 12.8. Run these
commands from the repository root. Set up the environment for the role you
need. Training and serving use different PyTorch versions.

### Data preparation and post-training

```bash
conda create -y -n sagevla-d0-train python=3.11 'ffmpeg=6' -c conda-forge
conda activate sagevla-d0-train
python -m pip install torch==2.10.0 torchvision==0.25.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[sagevla-d0-posttrain]'
python -m pip check
python -c "from torchcodec.decoders import VideoDecoder"
```

### Model server

```bash
conda create -y -n sagevla-d0-serve python=3.11 'ffmpeg=6' -c conda-forge
conda activate sagevla-d0-serve
python -m pip install torch==2.7.1 torchvision==0.22.1 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[sagevla-d0-serve]'
python -m pip install ./skills/vla-inference-optimizer
python -m pip install 'https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.6.2.post1/causal_conv1d-1.6.2.post1%2Bcu12torch2.7cxx11abiTRUE-cp311-cp311-linux_x86_64.whl'
python -m pip check
```

TorchCodec matches the PyTorch version in each environment and uses FFmpeg
shared libraries. The serving extra selects an OpenCV wheel compatible with
OpenPI's NumPy 1.x requirement. Both environments use Transformers 5.2.0 and
Flash Linear Attention for gated delta layers. The server uses the bundled
optimizer package for the fused kernels on SM120 with PyTorch 2.7.1/CUDA 12.8,
Triton 3.3.1 and FLA 0.5.2. Other CUDA configurations use the same CUDA Graphs
with standard Torch/FLA operators. The server uses the official CUDA
causal-conv1d wheel for Sys1 and leaves the Sys0 and training convolutions
on Torch. [TorchCodec compatibility](https://github.com/meta-pytorch/torchcodec#compatibility-with-torch-versions) · [OpenPI client package](https://pypi.org/project/openpi-client/0.1.2/)

## SageVLA D0 client environment

The client can use a separate Python interpreter on the same host as the
server. The following Python 3.10 environment also supports the Flexiv RDK 1.9
wheel for Linux x86-64 with glibc 2.35 or newer. `--mock` uses the base client
environment.

```bash
conda create -y -n sagevla-d0-client python=3.10
conda activate sagevla-d0-client
python -m pip install -r deployment/requirements-client.txt
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m deployment.client --help
```

For `--execute`, install the Flexiv and RealSense packages plus the package for
the configured hand. RealSense uses the host's `libusb-1.0` and `libudev`
runtime libraries. The station needs USB/serial permissions for its devices
and a Flexiv software version compatible with the selected RDK. [Flexiv compatibility](https://www.flexiv.com/software/rdk/manual/v1.x/robot_software_compatibility.html) · [RealSense package](https://pypi.org/project/pyrealsense2/) · [Revo2 SDK](https://brainco.tech/docs/revolimb-hand/en/revo2/get_sdk.html) · [Wuji SDK releases](https://github.com/wuji-technology/wujihandpy/releases)

```bash
python -m pip install flexivrdk==1.9.0 pyrealsense2==2.58.1.10581
# Revo2 over RS-485
python -m pip install bc-stark-sdk==2.0.2
# Wuji over USB
python -m pip install wujihandpy==1.8.0
python -m pip check
```

Continue with the [post-training guide](../posttrain/README.md) or
[deployment guide](../deployment/README.md).

## Stock InternVLA-A1.5 installation

The following steps apply to the original A1.5 repository. For D0 use the environments above.

### 1. Clone the repository

```bash
git clone https://github.com/InternRobotics/InternVLA-A-series.git InternVLA-A1.5
cd InternVLA-A1.5
```

### 2. Create Conda environment

```bash
conda create -y -n internvla_a1_5 python=3.11
conda activate internvla_a1_5
pip install --upgrade pip
```

### 3. Install system dependencies

We use FFmpeg for video encoding/decoding and SVT-AV1 for efficient storage.

```bash
conda install -c conda-forge ffmpeg svt-av1 -y
```

### 4. Install PyTorch for CUDA 12.8

```bash
pip install torch==2.10.0 torchvision==0.25.0 \
  --index-url https://download.pytorch.org/whl/cu128
```

### 5. Install Python dependencies

```bash
pip install transformers==5.2.0
pip install -e .
```

### 6. Install attention kernels

```bash
pip install flash-attn==2.8.3 flash-linear-attention==0.5.0 causal-conv1d==1.6.1 \
  --no-build-isolation
```

If the installation fails on your CUDA/PyTorch platform, follow the upstream build instructions and install the matching versions from [flash-attn](https://github.com/Dao-AILab/flash-attention), [flash-linear-attention](https://github.com/fla-org/flash-linear-attention), and [causal-conv1d](https://github.com/Dao-AILab/causal-conv1d).

### 7. Patch HuggingFace Transformers for stock A1.5

InternVLA-A1.5 uses custom model code for Qwen3.5 and robot-learning policies. Copy the replacement modules into the installed Transformers package:

```bash
TRANSFORMERS_DIR=${CONDA_PREFIX}/lib/python3.11/site-packages/transformers/

cp -r src/lerobot/policies/pi0/transformers_replace/models ${TRANSFORMERS_DIR}
cp -r src/lerobot/policies/pi05/transformers_replace/models ${TRANSFORMERS_DIR}
cp -r src/lerobot/policies/internvla_a1_5/transformers_replace/models ${TRANSFORMERS_DIR}
```

Make sure `${TRANSFORMERS_DIR}` exists before copying.

### 8. Configure environment variables

```bash
export HF_TOKEN=your_token
export HF_HOME=path_to_huggingface
export HF_LEROBOT_HOME=${HF_HOME}/lerobot
```

### 9. Optional: download VGM weights

If you need to train with the VGM (video generation model) branch enabled, download **Wan2.2-TI2V-5B** to `${HF_HOME}/hub`:

```bash
huggingface-cli download Wan-AI/Wan2.2-TI2V-5B \
  --local-dir ${HF_HOME}/hub/Wan2.2-TI2V-5B
```

This step can be skipped for action-only inference/evaluation or runs that disable video foresight supervision.

### 10. Link local LeRobot cache

If your datasets are stored under `${HF_HOME}/lerobot`, link them into this repository:

```bash
ln -s ${HF_HOME}/lerobot data
```

This allows the training scripts to access datasets through `./data/`.
