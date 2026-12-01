# residual-norm: portable case

Implementation: `src/vla_inference/ops/backends/triton/norm.py:normalize`, relative to toolkit root.
Status: experimental; provenance notice IDs: MIT-01, APACHE-01.

Vision or VLM rows [513,1152] deliberately exercise non-power-of-two widths and row tails. Validate norm output and residual stream independently, then final hidden states. Do not compare only cosine similarity of the normalized branch.

Validation entrypoints: `tests/ops/interpreter_cases.py`,
`tests/ops/test_migrated.py`, `tests/runtime/test_reuse.py`,
`benchmarks/benchmark_ops.py`. Refer to [local map](../../../source-map.md)
for the applicable test and API. No checkpoint or service run is bundled.
CPU/interpreter checks do not establish GPU correctness or performance.

Decision: keep as a reusable experimental candidate. The target model must supply
numerical tolerances, measured baseline/candidate repeats, reason to retain or
reject, and AE denoising/VLM/pure-model/full-service timings. A mismatch in shape,
style, masks, layout or cache scope becomes a diagnosed child variant.
