# Local implementation and experience map

All runnable references below are toolkit-root relative. No unavailable source
checkout, import path, model framework or checkpoint is needed to inspect or
reuse a candidate. Legal provenance is confined to `THIRD_PARTY_NOTICES.md`
and `LICENSES/`; notice IDs connect cases to that attribution.

| Experience | Local implementation | Test / numerical oracle |
|---|---|---|
| graph-static-buffers | runtime/cuda_graph.py:CudaGraphRunner | tests/ops/test_migrated.py graph replay; GPU required |
| fixed-time-conditioning | runtime/reuse.py:ConditioningTable | tests/runtime/test_reuse.py |
| prefix-kv-reuse | runtime/reuse.py:RequestKVCache | tests/runtime/test_reuse.py |
| stream-pipeline | runtime/streams.py:run_independent | target stream/lifetime profiling required |
| affine-composition | ops/transforms.py:compose_affine | tests/ops/test_migrated.py |
| rmsnorm-gemm | ops/backends/triton/linear.py:rms_norm_linear | factor + GEMM, no normalized X buffer |
| packed-gated-mlp | ops/backends/triton/gated_mlp.py:packed_gate_up | ops/reference/fusions.py:packed_gate_up |
| qkv-rope | ops/backends/triton/rope.py:qkv_rope | ops/reference/fusions.py:qkv_rope |
| shape-aware-gemm | ops/backends/triton/linear.py:linear | distinct AE/VLM tile seeds |
| gemm-epilogue | ops/backends/triton/linear.py:linear | ops/reference/fusions.py:linear_epilogue |
| split-k-gemm | ops/backends/triton/linear.py:linear | FP32 partials + single merge epilogue |
| adaptive-norm | ops/backends/triton/norm.py:normalize | ops/reference/fusions.py:adaptive_norm |
| residual-norm | ops/backends/triton/norm.py:normalize | rounded residual + norm tested independently |
| attention-mask | ops/backends/triton/attention.py:masked_softmax | ops/reference/fusions.py:masked_softmax |
| concat-position | ops/backends/triton/position.py:concat_position | ops/reference/fusions.py:concat_position |
| patch-embedding | ops/backends/triton/vision.py:patch_embed | independent Conv2d comparison |
| protected-attention | ops/reference/attention.py:math_attention_fp32 | double-precision, autocast and cached-mask CPU tests |
| graph-static-buffers / whole-loop | runtime/stateful_graph.py:capture_callable | generic capture primitive; model integration must be rebuilt |
| adaptive-norm / native rounding | ops/recipes/revo2/triton/exact.py:exact_rms | separate AE/VLM guarded dispatcher; fresh model acceptance required |
| packed-gated-mlp / dual projections | ops/recipes/revo2/triton/exact.py:dual_mlp | intermediate BF16 rounding preserved |
| qkv-rope / partial rotary | ops/recipes/revo2/triton/rotary.py:partial_rotary | partial head rotation and native rounding |
| gated-delta-short-sequence | ops/recipes/revo2/triton/short_gdn.py:_short_h | low-level candidate; guarded wrapper and fresh acceptance required |
| denoising-execution-structure | retained lessons, recipe metadata | no complete model backend supplied in the active workspace |

Implementation column paths are under `src/vla_inference/`.
All experiences have a self-contained `cases/portable.md`.
Run `python scripts/search_experiences.py --validate` to validate local
implementation paths/symbols or explicit Markdown recipe references, plus metadata.

## Evidence Levels

- Runtime/transforms: CPU tests cover cache invalidation, ownership and algebra.
- Triton interpreter: `tests/ops/interpreter_cases.py` runs synthetic arithmetic
  and tail/mask cases on CPU; not GPU execution.
- Offline NVIDIA codegen: `tests/ops/test_compile.py` compiles FP16/BF16 kernels
  for SM80 and SM120; not hardware correctness or timing.
- GPU execution: `tests/ops/test_migrated.py` contains skipped-when-unavailable
  numerical, ownership and dynamic-mask graph replay tests.
- Operator timing: `benchmarks/benchmark_ops.py` compares explicit native Torch
  expressions and candidates, requires tolerances and records repeated samples.
- Model/service acceptance: target-specific five-stage experiments remain required.

See [portable validation](../docs/portable_validation.md) for actual local
validation and [operator contracts](../docs/operator_contracts.md) for APIs.

## Candidate Boundaries

Applicability is recorded per variant. Revo2 variants are experimental candidates
for fresh adaptation; historical validation is preserved as archive provenance,
not active acceptance. Structure-only candidates use recipe_ref rather than a
nonexistent complete backend. See
[Revo2 re-adaptation guide](../docs/revo2_readaptation.md).
Source-specific launch tiles, 2/3-view and fixed-prompt assumptions are tuning
history only; wrapper contracts determine current supported shapes. Generic
wrappers bound tail loads and reject incompatible dtype/layout rather than
silently changing inputs. AE and VLM have separate component/cache/tuning cases.

The local stream helper is an independent-branch scheduling example. Layerwise
prefix-ready pipelines, persistent multi-stream graph plans, PDL and custom
cuBLASLt C++ extensions are not supplied. Use explicit native libraries as
baselines, then implement a related variant only when profiling justifies it.
The attention primitive here is masked softmax, not a full FlashAttention
implementation; prefer a proven SDPA/FlashAttention engine for the core attention
unless target measurements justify a different plan. No TileLang kernel is
claimed. Do not inherit validation across backend or component boundaries.
