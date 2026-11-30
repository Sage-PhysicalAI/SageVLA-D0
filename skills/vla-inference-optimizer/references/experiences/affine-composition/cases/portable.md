# affine-composition: portable case

Implementation: `src/vla_inference/ops/transforms.py:compose_affine`, relative to toolkit root.
Status: experimental; provenance notice IDs: MIT-01.

Use compose_affine(w1,b1,w2,b2) for [I,H],[H],[H,O],[O]. Validate on the actual action range and noise schedule. Reject the transformation when an intervening activation is found; record that semantic mismatch rather than trying looser tolerances.

Validation entrypoints: `tests/ops/interpreter_cases.py`,
`tests/ops/test_migrated.py`, `tests/runtime/test_reuse.py`,
`benchmarks/benchmark_ops.py`. Refer to [local map](../../../source-map.md)
for the applicable test and API. No checkpoint or service run is bundled.
CPU/interpreter checks do not establish GPU correctness or performance.

Decision: keep as a reusable experimental candidate. The target model must supply
numerical tolerances, measured baseline/candidate repeats, reason to retain or
reject, and AE denoising/VLM/pure-model/full-service timings. A mismatch in shape,
style, masks, layout or cache scope becomes a diagnosed child variant.
