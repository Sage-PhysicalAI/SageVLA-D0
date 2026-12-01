# gemm-epilogue: portable case

Implementation: `src/vla_inference/ops/backends/triton/linear.py:linear`, relative to toolkit root.
Status: experimental; provenance notice IDs: MIT-01, APACHE-01.

AE output projection [50,1024]@[1024,32] has a narrow N; vision FFN projection may have [512,1152]@[1152,4304]. Tune and measure these separately. Tests also use [17,65]@[65,49] to exercise all tails and verify shared versus rowwise gate.

Validation entrypoints: `tests/ops/interpreter_cases.py`,
`tests/ops/test_migrated.py`, `tests/runtime/test_reuse.py`,
`benchmarks/benchmark_ops.py`. Refer to [local map](../../../source-map.md)
for the applicable test and API. No checkpoint or service run is bundled.
CPU/interpreter checks do not establish GPU correctness or performance.

Decision: keep as a reusable experimental candidate. The target model must supply
numerical tolerances, measured baseline/candidate repeats, reason to retain or
reject, and AE denoising/VLM/pure-model/full-service timings. A mismatch in shape,
style, masks, layout or cache scope becomes a diagnosed child variant.
