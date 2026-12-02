---
name: data-clean
description: 清洗 LeRobot v3.0 或 v2.1 机器人轨迹数据，按 YAML 预检字段、过滤坏帧、切分连续片段并回溯源帧。也适用于 RH20T 原始三视角数据清洗、100 Hz 对齐和旋转表示转换。
---

# 机器人轨迹数据清洗

先检查输入目录。有 `meta/info.json` 的 LeRobot 数据走 `data-clean` 命令；RH20T 原始场景走下方的专用脚本。实现、示例和测试都在本 skill 的 [pipeline](pipeline/) 中，源自 `data_clean_pipeline` 提交 `44faf089`。

## LeRobot

从仓库根目录，在 Python 3.10+ 环境中安装。安装后可以在任意工作目录使用命令。

```bash
python -m pip install ./skills/data-clean/pipeline
```

**用视频样例验证安装。** 以下命令会生成输入、清洗配置和报告。默认样例为 v3，加上 `--lerobot-version v2.1` 可验证旧格式。两种格式的预期结果都是 3 条源 episode、120 帧，清洗后保留 2 条源 episode，生成 4 个连续片段、52 帧。

```bash
demo_dir=$(mktemp -d)
data-clean demo "$demo_dir/sample" --video
data-clean check "$demo_dir/sample/clean.yaml"
data-clean run "$demo_dir/sample/clean.yaml"
data-clean report "$demo_dir/sample/cleaned"
```

**清洗实际数据。** 设置 `RAW` 为数据集根目录，`RUN` 为本次任务的新工作目录。先从元数据生成配置。

```bash
data-clean init "$RAW" -o "$RUN/clean.yaml" --output "$RUN/cleaned"
```

核对生成的版本、相机和 RGB 声明，并按实测字段、维度、单位和任务选择规则。静止裁剪要考虑夹爪、接触和等待阶段。基础配置见 [clean_example.yaml](pipeline/config/clean_example.yaml)，信号保护和视频质量规则见 [quality_example.yaml](pipeline/config/quality_example.yaml)。用 `data-clean rules <规则名>` 查看参数。配置中的相对路径以 YAML 所在目录为基准。

```bash
data-clean check "$RUN/clean.yaml"
data-clean run "$RUN/clean.yaml" --dry-run --output "$RUN/preview"
data-clean report "$RUN/preview"
```

`check` 核对元数据和字段依赖。试跑实际执行检测规则，生成报告；重点检查各数据集的 `problem_episodes.jsonl`、失败数和保留帧数。确认规则效果后导出，每次运行使用新的输出目录。

```bash
data-clean run "$RUN/clean.yaml"
data-clean report "$RUN/cleaned"
```

清洗结果位于 `cleaned/<dataset-id>/dataset/`，输出格式与输入版本一致。用同级的 `source_map.parquet` 追溯每个输出帧的源 episode、帧号和时间戳。需要逐帧查看时运行 `data-clean review "$RUN/cleaned"`。

## RH20T 原始场景

从仓库根目录运行，设置 `RAW` 为 RH20T RGB 原始场景根目录，`RUN` 为本次任务的工作目录。先用 `--pilot-per-cfg 1` 从每组配置取一个有高频数据的场景。首步检查原始时间戳、解码所选相机并筛选三视角记录；第二步在连续片段内生成 100 Hz 的位置、四元数和力数据。

```bash
rh=skills/data-clean/pipeline/rh20t_raw
python "$rh/clean.py" --raw "$RAW" --output "$RUN/native" --require-three-views --decode-selected --pilot-per-cfg 1
python "$rh/resample_100hz.py" --source "$RUN/native" --output "$RUN/hz100"
```

检查各步的 `report.json` 和场景 manifest，核对有效场景数、保留记录数及错误。需要 rot6D 时运行 `python "$rh/convert_rot6d.py" --source "$RUN/hz100" --output "$RUN/rot6d"`。这些输出引用源场景和视频，读取时须保留对应路径。

## 验证代码改动

```bash
cd skills/data-clean/pipeline
python -m pip install -e '.[dev]'
python -m pytest
```
