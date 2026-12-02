# DexJoCo、DexVerse、Bench2Dex 的公共模型文件

三个 benchmark 共用一份 Qwen3.5-2B 和一份 Wan2.2-TI2V-5B。下载一次后，各 benchmark 另选自己的 D0 后训练 `checkpoint.pt`。以下命令从 ModelScope 的固定提交下载 16 个公共文件，合计 27.39 GB（十进制）。

| 模型 | 固定版本与下载清单 | 下载内容 |
|---|---|---|
| Qwen/Qwen3.5-2B | [a134f7aed769e9f4ad1e2a10ee1d5ebc62c3d67c](https://modelscope.cn/api/v1/models/Qwen/Qwen3.5-2B/repo/files?Revision=a134f7aed769e9f4ad1e2a10ee1d5ebc62c3d67c&Recursive=false) | 10 个文件，4.57 GB。包括模型配置、权重索引、1 个权重分片、图像和视频 processor 配置、tokenizer 及对话模板。 |
| Wan-AI/Wan2.2-TI2V-5B | [31446ec137fae50c444fcca852c06e218b5dedf3](https://modelscope.cn/api/v1/models/Wan-AI/Wan2.2-TI2V-5B/repo/files?Revision=31446ec137fae50c444fcca852c06e218b5dedf3&Recursive=false) | 6 个文件，22.82 GB。包括模型配置、diffusion 权重索引、3 个分片及 VAE。 |

## 下载与配置

在 Bash 中执行。可把第一行改成自己的模型存放目录。两个路径变量均指向直接包含 `config.json` 的目录。

```bash
export D0_ASSET_ROOT="$HOME/models/InternVLA-D0"
export INTERNVLA_QWEN_PATH="$D0_ASSET_ROOT/Qwen3.5-2B"
export D0_WAN_PATH="$D0_ASSET_ROOT/Wan2.2-TI2V-5B"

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

下载后，在运行策略的同一 shell 中设置以下变量。`D0_CKPT_ROOT` 指向从发布包下载或挂载的目录，其下一层可以直接看到 `dexjoco/`、`dexverse/` 和 `bench2dex/`。新开 shell 时也需重新导出上述两个模型路径。

```bash
export D0_CKPT_ROOT=/path/to/release_D0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
```

各 benchmark 的启动命令、模拟器和环境要求见[发布 README](../README.md)。策略使用的路径变量定义在 [release_paths.py](../d0_runtime/release_paths.py)，Wan 加载器按[权重索引](https://modelscope.cn/Wan-AI/Wan2.2-TI2V-5B/resolve/31446ec137fae50c444fcca852c06e218b5dedf3/diffusion_pytorch_model.safetensors.index.json)读取三个分片。

## D0 发布包目录

Ceph 前缀为 `eailab_ft:linchengyu/checkpoints/InternVLA-D0/release_D0/`。以下是删除训练回执后的对象清单，公共模型按上节下载。

| 相对目录 | 文件 | 对象数 |
|---|---|---:|
| `pretrain/{350000,485000}/` | 每个步数各 1 个 `checkpoint.pt` | 2 |
| `dexjoco/` | `checkpoint.pt`，单臂与双臂共用 | 1 |
| `dexverse/` | `checkpoint.pt`、`stats.json` | 2 |
| `bench2dex/` | `anchors.json` | 1 |
| `bench2dex/taskNN/` | [26 个任务](../evaluation/Bench2Dex/tasks.json)，每个各有 `checkpoint.pt`、`stats.json`、`anchors.tar.gz` | 78 |
| **合计** | **30 个 checkpoint、27 个统计文件、1 个 anchors 索引、26 个 anchors 压缩包** | **84** |
