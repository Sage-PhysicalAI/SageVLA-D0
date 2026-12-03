# VLA Inference Toolkit

[English](README.md) | 简体中文

以优化经验库驱动新 VLA 模型的接入、验证与优化。经验库随 Codex skill
维护，执行代码作为独立 Python 包维护；目标模型仓库、权重和部署入口保留在外部。

## 固定工作流程

耗时报告中的 VLM 指视觉语言模型，AE 指预测动作序列的动作专家（action expert）。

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

内置优化经验库及 CUDA Graph、执行结构和算子优化工具。Codex 会根据目标模型检索
适用方案，并通过实际验证决定是否采用。实现范围与限制见[本地实现索引](references/source-map.md)，
验证方法见[验证说明](docs/validation.md)。

## 如何调用

可以直接让 Codex 阅读 skill：

```text
请阅读 /path/to/skills/vla-inference-optimizer/SKILL.md，
使用这个 skill 优化我的模型推理。模型仓库位于 /path/to/my-model。
```

也可以先注册 skill，再通过 `$vla-inference-optimizer` 调用。
注册方式和 Python 包安装步骤见[安装说明](docs/installation.md)。
环境检查、所需依赖确认和经验检索可由 Codex 在执行任务时完成。

## 适配 D0 或自定义模型

将下面的示例请求发给 Codex，并替换成你的模型资源路径即可。
Codex 会检查已有推理代码，按需实现适配层，并执行优化和验证；用户无需提前编写
adapter 或启动服务。如果未自动发现 skill，可让 Codex 按绝对路径阅读其 `SKILL.md`。

### 本仓库的 D0

下面以 D0 的 DexVerse 推理为例。路径仅展示一种本地目录安排，使用时替换为实际环境、
检查点和录制的观测，并按模型要求约定数值容限。其他 D0 基准填写对应名称及资源即可。

```text
请使用 /workspace/InternVLA-D0/skills/vla-inference-optimizer 下的
$vla-inference-optimizer，优化 D0 的 DexVerse 推理。

仓库：/workspace/InternVLA-D0
Python：/opt/venvs/d0/bin/python
环境配置脚本：/workspace/envs/activate-d0.sh
D0_CKPT_ROOT：/data/checkpoints/release_D0
检查点：/data/checkpoints/release_D0/dexverse/
录制的观测：/data/fixtures/dexverse/observations.jsonl
实验输出：/data/optimization/d0-dexverse/run-001
原生服务入口：evaluation/serve_sim_policy.py DexVerse

请阅读仓库 README 和原生入口，检查模型资源、实际源码导入、检查点统计量、
预处理及动作解码。按需实现适配层和观测读取器，建立新的原生基线，再按 a-e 五阶段优化。
保持原生 dtype、动作长度、去噪步数和基准语义不变。
本示例要求输出为有限值，解码动作相对原生结果满足 atol=0.001、rtol=0.001，
同时验证中间输出和完整去噪轨迹。
使用离线观测，在测量完整服务耗时时按需启动本地原生/优化服务，不启动仿真 episode。
每轮预热 10 次、测量 100 次，共两轮，并反转原生/优化的测量顺序。
报告六项耗时、p50/p95、数值结果、支持的输入形状、最终配置及已验证的原生回退。
```

实际推理需要模型权重、配套资源和兼容环境。直接调用模型无需启动服务；
测量完整服务耗时时才需要运行服务，由 Codex 按需启动。

模型结构和输入输出约定兼容时，Codex 可以跨 D0 任务或检查点复用适配层及优化方案，
并使用所选权重和输入重新验证。只需调整不兼容的部分，不会因为更换基准就从头适配。

用户自己的模型也是类似的方式调用 skill 即可。

Codex 会按 skill 工作流程初始化实验记录，并在实际运行后记录验证结果与优化前后的耗时。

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
