# VLA Inference Toolkit

[English](README.md) | 简体中文

以优化经验库驱动新 VLA 模型的接入、验证与优化。经验库随 Codex skill
维护，执行代码作为独立 Python 包维护；目标模型仓库、权重和部署入口保留在外部。

## 固定工作流程

| 阶段 | 工作内容 | 完成标准 |
|---|---|---|
| a 原生基线 | 完整阅读代码和文档，确认结构、输入输出及逐算子 shape；冻结源码、权重、环境、配置和输入；正确性基准与全链路 profiling | 原生路径可复现，计时边界明确 |
| b CUDA Graph 适配 | 静态输入、shape 管理、预热、捕获重放、输出所有权、原始路径切换 | 数值通过，正常部署可运行，即适配完成；本阶段禁止融合等计算优化 |
| c 执行结构优化 | 不变量外提、跨步复用、缓存组织、减少复制和无用状态计算 | 每项独立数值/耗时验证与消融 |
| d 算子优化 | norm、MLP、GEMM、attention、布局、融合；覆盖视觉、VLM/VLMA、AE 等全部模块 | 按热点验证，保留有稳定收益的实现 |
| e 整合验收 | 组合增量消融、完整服务回归、新进程复现 | 最终配置、性能报告、回退方案齐全 |

每个阶段必须报告 **Vision、VLM、AE forward、AE 完整去噪、纯模型、完整服务** 六项耗时。
c、d 前分别建立分模块耗时与占比；逐算子先检索经验，验证已有方案后再分析残余候选。
AE 与 VLM 的序列、M/N/K、mask、cache 用途分别建档和选方案。匹配失败需要诊断
shape/语义/平台差异，探索关联变体。保留方案同时进入实现库和经验案例，拒绝理由同样记录。

## 目录与当前能力

- `SKILL.md`、`agents/`、`references/`：skill、工作流程及优化经验库。
- `src/vla_inference/`：算子契约、显式调度、PyTorch 参考、后端扩展、运行时和验证工具。
- `scripts/`：经验检索、环境诊断、实验初始化、数值比较、报告检查与汇总。
- `experiments/`：实际配置及测量记录，默认不提交大型运行产物。
- `tests/`、`benchmarks/`、`examples/`：行为验证、测量入口和接入示例。

包含 19 类独立经验，以及通用和 Revo2 专用 Triton 实现：RMSNorm/LayerNorm、自适应及残差
归一化、GEMM 后处理/FP32 Split-K、RMS 因子与 GEMM、packed 门控 MLP、
QKV+RoPE、动态前缀 softmax、位置拼接及视觉 patch projection。另有权重转换、
时间条件预计算、请求内 KV 缓存与独立分支 stream 调度工具，以及 FP32 attention
参考和精度保护经验。

本工具包的实现、案例元数据和适用条件均保存在本目录。通用工具无需取得原项目；
模型专用入口仍需外部模型源码、权重及服务 API，部分历史证据原件不随包发布。通用经验族保持
`experimental`；模型子变体按独立证据记录状态。CPU 解释器与离线 CUDA 编译不等于
GPU 数值/性能验证。
详见 [本地实现索引](references/source-map.md)、
[算子契约](docs/operator_contracts.md) 和 [验证记录](docs/portable_validation.md)。
Revo2 保留独立的原生接入、整轮 Graph/缓存结构经验及保持原生舍入的算子候选；
早期完整优化 adapter 和最优配置已归档；本目录包含后续重新适配的实现及部分历史证据，
这些历史结果不表示新目标模型已经通过验收。
当前没有完整 Pi05 加载适配，也未提供 TileLang 核；后端缺失会明确报错。

例如在模型环境中测试 AE 的归一化与 GEMM 候选：

```bash
python benchmarks/benchmark_fusions.py --backend triton --device cuda --dtype bfloat16 \
  --component ae --m 50 --k 1024 --n 2560 --atol 0.03 --rtol 0.03 \
  --samples 100 --repeats 3 --output experiments/probe/rms_gemm.json
```

上面容差仅为合成数据演示参数，需按目标模型预先约定。微基准会先比较数值，失败则
不计时；记录原始时延样本及环境，完整阶段的六项耗时仍需由模型和服务实际测量。

## 开始使用

以下相对命令均从本 skill 目录执行，即包含 `SKILL.md` 和 `pyproject.toml` 的目录。
从模型仓库根目录调用时，为脚本路径添加 `skills/vla-inference-optimizer/` 前缀。

在目标模型的 Python 环境中安装，保留已有 torch/CUDA 版本。已有兼容依赖时可用
`python -m pip install -e . --no-deps`；新的环境按需安装 `[reference]`、`[triton]`、
`[tilelang]` 或 `[test]` 可选依赖。代码包安装与 skill 安装是两个步骤。

```bash
python scripts/doctor.py
python scripts/install_skill.py --destination /path/to/path/to/private-resource
python scripts/search_experiences.py --component ae --pattern norm_gemm --backend triton
python scripts/search_experiences.py --validate
python -m pytest -q
```

发现目录必须显式指定为 skill 目录以外的位置，例如
`install_skill.py --destination <workspace>/.agents/skills`，或直接让 Codex 阅读本目录
`SKILL.md`。安装工具拒绝覆盖已有不同 skill。
链接指向包含源码和经验库的完整 skill；移动后重新建立链接。脚本可直接从源码运行。
迁移来源、外部实验证据和旧模型入口的范围见 [迁移说明](docs/migration.md)。

## 以 InternVLA 为例

在 Codex 任务中明确本 skill 根目录、目标仓库和实际模型源码根目录，三者分别解析。
包含本 skill 的仓库不会自动成为 Revo2 adapter 的目标。InternVLA 的 Revo2 可能使用
checkpoint 配套源码快照，必须核对实际导入路径，不能仅按根目录的同名源码推断。

先阅读 [接入示例](examples/internvla_a15/README.md)，然后让 Codex 使用
`$vla-inference-optimizer` 按阶段执行。只需初始化实验和新增 adapter；初始化器生成
pending 记录，完全不会加载模型、测量耗时或声称已冻结基线。
当前入口与历史归档见 [重新适配指南](docs/revo2_readaptation.md)。
模型入口的必填资源参数、批量任务清单与报告输入见
[Revo2 入口说明](references/models/revo2.md)。运行入口不再使用旧部署模块的默认模型路径。
重新建立原生基线、实现模型 adapter 并做独立和组合消融，区分 Graph 总收益、
新增算子收益与经验对适配过程的帮助，不继承历史配置或耗时验收。

历史证据的文件位置、哈希和适用条件见 [证据索引](evidence/index.json)。
`python scripts/check_evidence.py` 校验随 skill 保存的证据；拥有外部原件的用户可通过
`--verify-external --source-root ... --history-root ...` 校验原件。公开包不提供外部原件的下载地址，
也不包含原机器路径。历史完整性不等于当前模型已验证，详见 [证据与报告说明](docs/evidence.md)。

详细规则见 [设计](docs/design_zh.md)、[安装](docs/installation.md)、
[经验格式](docs/experience_schema.md)、[验证口径](docs/validation.md)。

## 发布与许可证

本目录可以独立分发，也可以放在其他仓库的 `skills/vla-inference-optimizer/` 下。
首次使用见 [安装说明](docs/installation.md)；生成带文件哈希清单的独立源码包见
[发布说明](docs/releasing.md)。迁移验收覆盖目录、入口和证据完整性；无需接入 D0
或重新执行模型性能测试，且不宣称已完成这些验证。

工具包自身作品沿用 [MIT](LICENSE)；第三方代码保留各自的 MIT 或 Apache-2.0 许可与署名，
见 [第三方声明](THIRD_PARTY_NOTICES.md)。外层仓库、模型源码及权重不属于这个独立发布包；
许可证范围见 [说明](docs/licensing.md)。
