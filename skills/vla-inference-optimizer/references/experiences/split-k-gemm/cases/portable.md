# split-k-gemm: portable case

Implementation: `src/vla_inference/ops/backends/triton/linear.py:linear`, relative to toolkit root.
Status: experimental; provenance notice IDs: MIT-01.

Try split_k=1,2,4 on a vision FFN down or AE short-row projection. Compare both native GEMM and split_k=1, including merge and scratch costs. A split_k=4 numerical pass is not proof of benefit; reject if repeated total kernel time or model latency regresses.

Validation entrypoints: `tests/ops/interpreter_cases.py`,
`tests/ops/test_migrated.py`, `tests/runtime/test_reuse.py`,
`benchmarks/benchmark_ops.py`. Refer to [local map](../../../source-map.md)
for the applicable test and API. No checkpoint or service run is bundled.
CPU/interpreter checks do not establish GPU correctness or performance.

Decision: keep as a reusable experimental candidate. The target model must supply
numerical tolerances, measured baseline/candidate repeats, reason to retain or
reject, and AE denoising/VLM/pure-model/full-service timings. A mismatch in shape,
style, masks, layout or cache scope becomes a diagnosed child variant.
