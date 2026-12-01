# adaptive-norm: portable case

Implementation: `src/vla_inference/ops/backends/triton/norm.py:normalize`, relative to toolkit root.
Status: experimental; provenance notice IDs: MIT-01, APACHE-01.

X [50,1024], scale/shift [1024] for shared style or [50,1024] for token-specific style. Call normalize(x,kind='rms',scale=s,shift=b,eps=1e-6). Compare every step and prefix length; a failure when prefix changes creates a rowwise child variant rather than rejecting all adaptive norm fusion.

Validation entrypoints: `tests/ops/interpreter_cases.py`,
`tests/ops/test_migrated.py`, `tests/runtime/test_reuse.py`,
`benchmarks/benchmark_ops.py`. Refer to [local map](../../../source-map.md)
for the applicable test and API. No checkpoint or service run is bundled.
CPU/interpreter checks do not establish GPU correctness or performance.

Decision: keep as a reusable experimental candidate. The target model must supply
numerical tolerances, measured baseline/candidate repeats, reason to retain or
reject, and AE denoising/VLM/pure-model/full-service timings. A mismatch in shape,
style, masks, layout or cache scope becomes a diagnosed child variant.
