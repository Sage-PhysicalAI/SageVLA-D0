# 独立算子与经验的验证

2026-10-23，本仓库将优化模式整理为 17 类经验，配套本地源码、变体和可独立阅读的
案例。所有实现目前为 `experimental`，没有自动晋升为任意新模型的部署方案。
下面记录验证方法和边界；单个测试通过不替代五阶段验收。

## 本地可重现检查

验证环境：Python 3.11，PyTorch 2.7.1+cu128，Triton 3.3.1。
当前执行环境没有 `/dev/nvidia*`，PyTorch CUDA 初始化失败；没有执行实际 GPU 核、
模型或服务计时。TileLang 未安装，也没有新增该后端实现。

本次结果：39 项测试通过，28 项 GPU 测试跳过；17 条经验校验及 skill 校验通过。
wheel 构建成功，从 `/tmp` 以隔离导入路径加载构建包，通过了独立导入、延迟后端
注册和第三方许可文件检查。未安装或导入任何来源仓库。

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 python -m pytest -q
python scripts/search_experiences.py --validate
TRITON_INTERPRET=1 PYTHONPATH=src python tests/ops/interpreter_cases.py
```

测试分为以下层次：

| 层次 | 检查内容 | 不证明什么 |
|---|---|---|
| CPU 参考/运行时测试 | affine/packing、RMS scale 约定、缓存所有权及失效、经验索引 | 目标模型等价或 GPU 性能 |
| Triton CPU 解释器 | 42 个算术用例，覆盖 M/N/K 尾块、共享/逐行 gate、归一化、GQA、mask、位置和 patch 顺序 | GPU 执行、舍入完全一致或并发安全 |
| 离线 NVIDIA 编译 | SM80/SM120 × FP16/BF16，生成 PTX 和 cubin | 对应硬件实际执行正确或有收益 |
| GPU 测试入口 | 数值、输出所有权、动态长度 graph replay；无 CUDA 时明确跳过 | 模型整体或服务验收 |

解释器发现并修复了共享 gate 的指针/mask 广播错误；离线编译发现并修复了
位置拼接不同分支的 FP16/BF16 与 FP32 类型不一致。这些检查有效，但不能替代设备执行。
测试中的容差用于确定的合成输入，不是目标模型的默认验收容差。

## 在目标环境运行

先按模型原生环境检查设备、PyTorch/Triton 兼容性；不为了运行微基准随意升级环境。
GPU 可用后重新执行整个测试集，然后使用真实 shape 检查候选：

```bash
python benchmarks/benchmark_ops.py --op packed_gate_up --backend triton \
  --device cuda --dtype bfloat16 --component ae --m 50 --k 1024 --n 4096 \
  --activation gelu_tanh --atol 0.03 --rtol 0.03 --samples 100 --repeats 3 \
  --output experiments/probe/ae_mlp.json

python benchmarks/benchmark_ops.py --op linear --backend triton \
  --device cuda --dtype bfloat16 --component vlm --m 512 --k 16384 --n 2048 \
  --tile 64 64 64 --split-k 1 --atol 0.03 --rtol 0.03 \
  --output experiments/probe/vlm_gemm.json
```

参数中的容差是演示值，需先按模型误差预算约定。入口先比较原生 Torch 表达式与候选；
数值失败则返回非零且不生成时延样本。计时为同步 wall time，包含 Python 调度和分配，
排除编译与离线 packing；保留全部样本，并交替 baseline/candidate 的重复运行顺序。
初始化成本、常驻内存和 graph replay 的计时需要额外记录，不能从这个微基准推断。

`--backend reference` 在 CPU 上也可用于入口检查；它会两次运行同一 Torch 路径，
不代表优化。`--backend tilelang` 明确拒绝。`stage_metrics` 的 AE、VLM、纯模型、
完整服务四项保持空值，必须由实际阶段实验填入。稳定收益需要独立消融和真实输入，
合成微基准的通过只允许继续评估。

## 已记录的适配风险

- RMS gamma/1+gamma 折叠、RMS 因子外移和融合后处理可能改变 BF16 中间舍入。
- shared time style 不能用于具有逐 action-token 时间条件的分支。
- RoPE 只实现相邻配对；split-half 需要显式转换并对齐所有消费者，V 不参与转换。
- prefix cache 只在同一次观测请求中复用，变化的 AE suffix 不能复用。
- Split-K 采用 FP32 scratch，与低精度 partial 方案是不同变体；需包含合并成本。
- 固定容量 prefix softmax 不是完整 attention 内核，长序列优先比较成熟的 SDPA。
- 普通 stream helper 未实现持久多流 graph、逐层就绪流水线或 PDL。
- 当前没有绑定真实 checkpoint 的整模型实现，没有测得模型或服务提速数字。

每个不适用案例保留匹配经验 ID、差异诊断、候选变体及保留/拒绝原因；不能把一个
shape 或组件的结果扩大为全库适用范围。
