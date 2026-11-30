# Third-Party Notices

This distribution contains adapted implementations and independently implemented
variants of the sources identified below. These names and locations are legal
attribution and audit provenance only. None is a runtime import, installation
requirement or instruction to obtain another repository. Operational recipes,
APIs, cases and tests are entirely local.

## MIT-01

Source snapshot: MIT-01, revision
`eb46c8d8ccf5216fd4bb71a48429f2da9dcf36a0`.
Copyright (c) 2025 Dexmal. MIT License, reproduced in
[LICENSES/MIT-Dexmal.txt](LICENSES/MIT-Dexmal.txt).

Adapted source families and audit locations:

- `pi0_infer.py:61-429,754-870,973-1037,1246-1271,1472-1534`:
  GEMM epilogues, gated MLP, RMS factors, grouped/tile and Split-K patterns.
- `pi0_infer.py:432-450,452-600`: patch projection and normalization.
- `pi0_infer.py:899-940`, `pi05_infer.py:140-217`: QKV projection/rotary writes.
- `pi05_infer.py:87-124`: adaptive RMS normalization.
- `convert_from_jax.py:46-102,142-198`, `pi05_infer.py:834-887`:
  scale/layout transforms and time-only conditioning recipes.
- `pi0_infer.py:1122-1186,1537-1610,1737-1773`:
  request-local prefix K/V, execution and scheduling recipes.

Corresponding adapted code is in `src/vla_inference/ops/backends/triton/`
(`norm.py`, `linear.py`, `gated_mlp.py`, `rope.py`, `vision.py`).
Transforms and runtime helpers are local implementations of the recorded
transformations. Modified files carry attribution and modification notices.

Changes: explicit tensor contracts, generic tail masks and epsilon handling,
caller-owned outputs, broader GQA shapes, FP32 Split-K scratch, independent
oracles, offline codegen and interpreter tests. Hardware-specific PDL assembly
and the original model execution code are not redistributed.

## APACHE-01

Source snapshot: APACHE-01, revision
`d7fdeb434888d0df66ae3c356712a4c148604e2e`.
Copyright 2026 Limx Dynamics. Project license: Apache License 2.0,
reproduced in [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt).

- `ops/triton/attention_triton_ops.py:80-147`: dynamic prefix and
  prefix/suffix masking, adapted in local `attention.py`.
- `ops/triton/position_embedding.py:166-330`: concatenation and
  action-local position addition, adapted in local `position.py`.
- `ops/atomic_ops.py`,
  `models/heads/flow_matching_inference_head.py`,
  `models/vlas/pi05_flowmatching_inference.py` and
  `docs/inference_acceleration.md`: architecture/optimization case analysis.

Changes: exact masked zeros and defined all-masked behavior, strict layout/dtype
guards and standalone FP32 math attention derived from
`engines/utils/model_utils.py:302-345`, with tests informed by
`test/test_models/test_pi05_attention_precision.py`. FP32 reference code is
in `src/vla_inference/ops/reference/attention.py`. Other changes include
feature-tail coverage, FP32 branch type alignment and output ownership.
No project-specific model framework, robot runner or CUDA extension is imported.

The source files `ops/triton/norm_triton_ops.py` and
`matmul_triton_ops.py` explicitly identify MIT-licensed modified material from
MIT-01. Their normalization, shared/rowwise modulation, GEMM and SiLU gate/up
patterns were reviewed together with the MIT source; the local MIT-derived
kernel files retain Dexmal attribution. Limx Dynamics' contribution is
acknowledged here and in the relevant source files.

## MIT-02: short-sequence linear attention

The guarded recipe `ops/recipes/revo2/triton/short_gdn.py` derives
from FLA 0.5.2 `fla.ops.common.chunk_delta_h`. Copyright (c) 2023-2026 Songlin
Yang, Yu Zhang, Zhiyuan Li. The MIT license is reproduced in
[LICENSES/MIT-FLA.txt](LICENSES/MIT-FLA.txt). Changes specialize two chunk64
blocks at T100/110 and omit zero-initial-state products and unconsumed final
updates, preserving the remaining casts and state equations.

The Revo2 exact kernels were migrated from a locally measured deployment
implementation. Source identity and historical validation are preserved in the
archive described in [re-adaptation](docs/revo2_readaptation.md). The early complete
graph adapter is archived; the later readaptation implementation is included
in this distribution. Active operator use has no archive dependency.
Neither a source checkout nor checkpoint weights are bundled. Dual projection,
RoPE and norm variants retain MIT-01/APACHE-01 attribution and explicit native
rounding boundaries. Deployment imports only toolkit, the target model and its
declared PyTorch/Triton/Transformers/FLA dependencies.

## Distribution Scope

The toolkit's original work is MIT licensed; Apache-derived files retain their
Apache-2.0 notices. Both third-party license texts and this notice are included
in wheels. No model checkpoint, tokenizer, dataset, recorded action or source
repository checkout is redistributed.

PyTorch, Triton, TileLang, NumPy and PyYAML are separately distributed dependencies
under their respective licenses. Source-reported aggregate model speedups are
not local operator benchmarks and are not carried into validation metadata.

This notice and the toolkit license apply to this standalone skill directory.
They do not license its enclosing repository, external model code or model
weights. See [license scope](docs/licensing.md).
