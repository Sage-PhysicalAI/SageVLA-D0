# concat-position: portable case

Implementation: `src/vla_inference/ops/backends/triton/position.py:concat_position`, relative to toolkit root.
Status: experimental; provenance notice IDs: APACHE-01.

B=2, Ts=1, Tf=3, Ta=5, D=1031 checks broadcasting, batch order and feature tails. Compare against torch.cat plus action-local position addition, then validate full AE output and copy time. Measure preallocated output to separate allocation savings from fusion.

Validation entrypoints: `tests/ops/interpreter_cases.py`,
`tests/ops/test_migrated.py`, `tests/runtime/test_reuse.py`,
`benchmarks/benchmark_ops.py`. Refer to [local map](../../../source-map.md)
for the applicable test and API. No checkpoint or service run is bundled.
CPU/interpreter checks do not establish GPU correctness or performance.

Decision: keep as a reusable experimental candidate. The target model must supply
numerical tolerances, measured baseline/candidate repeats, reason to retain or
reject, and AE denoising/VLM/pure-model/full-service timings. A mismatch in shape,
style, masks, layout or cache scope becomes a diagnosed child variant.
