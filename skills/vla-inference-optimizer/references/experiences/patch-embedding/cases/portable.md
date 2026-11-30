# patch-embedding: portable case

Implementation: `src/vla_inference/ops/backends/triton/vision.py:patch_embed`, relative to toolkit root.
Status: experimental; provenance notice IDs: MIT-01, APACHE-01.

Synthetic NHWC [2,8,12,3], patch_size=4, W[48,37], bias[37], position[6,37] exercises ragged output width. Real multi-view input such as [2,224,224,3], P=14 is a tuning candidate only. Compare native Conv2d plus positional add, then complete vision/VLM/model timing.

Validation entrypoints: `tests/ops/interpreter_cases.py`,
`tests/ops/test_migrated.py`, `tests/runtime/test_reuse.py`,
`benchmarks/benchmark_ops.py`. Refer to [local map](../../../source-map.md)
for the applicable test and API. No checkpoint or service run is bundled.
CPU/interpreter checks do not establish GPU correctness or performance.

Decision: keep as a reusable experimental candidate. The target model must supply
numerical tolerances, measured baseline/candidate repeats, reason to retain or
reject, and AE denoising/VLM/pure-model/full-service timings. A mismatch in shape,
style, masks, layout or cache scope becomes a diagnosed child variant.
