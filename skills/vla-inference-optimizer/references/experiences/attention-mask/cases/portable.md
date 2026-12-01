# attention-mask: portable case

Implementation: `src/vla_inference/ops/backends/triton/attention.py:masked_softmax`, relative to toolkit root.
Status: experimental; provenance notice IDs: APACHE-01.

Allocated prefix 128 plus suffix 9 gives logits[17,137]. Test logical prefix lengths 0,5,127,128 and repeated graph replay without allocating new length tensors. For VLM self-attention use prefix_capacity=N; for AE prefix+suffix use the explicit capacity. RTC action-prefix masks are a separate concept from VLM prefix validity.

Validation entrypoints: `tests/ops/interpreter_cases.py`,
`tests/ops/test_migrated.py`, `tests/runtime/test_reuse.py`,
`benchmarks/benchmark_ops.py`. Refer to [local map](../../../source-map.md)
for the applicable test and API. No checkpoint or service run is bundled.
CPU/interpreter checks do not establish GPU correctness or performance.

Decision: keep as a reusable experimental candidate. The target model must supply
numerical tolerances, measured baseline/candidate repeats, reason to retain or
reject, and AE denoising/VLM/pure-model/full-service timings. A mismatch in shape,
style, masks, layout or cache scope becomes a diagnosed child variant.
