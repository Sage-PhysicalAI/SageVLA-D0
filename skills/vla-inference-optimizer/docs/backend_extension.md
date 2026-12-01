# Adding a backend or implementation

1. Preserve the operator contract and independent reference.
2. Implement in ops/backends/backend or model-specific adapters/model/kernels/backend.
3. Keep backend imports lazy. Package presence, GPU support, operator coverage,
   tested shapes and graph compatibility are separate facts.
4. Register a uniquely named Implementation with a conservative supports predicate.
   Record backend/compiler/device requirements and the numerical validation scope.
5. Test semantic, shape, dtype, tail, layout, cache and output ownership boundaries.
6. Benchmark representative AE and VLM cases separately, then model and service.
7. Add a linked experience variant and model case with actual evidence. Rejected
   ports stay in the experiment ledger, linked to the original variant.

Triton and TileLang need not have identical internal tiling, pipelining, scratch
or weight layouts. Public semantics should agree for overlapping supported cases.
Do not turn a missing TileLang kernel into a PyTorch fallback labelled TileLang.
Capture safety, stream and event integration must be validated for actual backend
versions. Compilation/packing overhead and resident memory are reported separately.

The Triton capability report lists supplied experimental entrypoints separately
from validated operators. `backend.register(registry)` registers lazy candidates;
their wrappers enforce complete tensor contracts after metadata selection.
Package availability, codegen tests and measured performance remain separate facts.
TileLang currently reports no implemented kernels and never delegates to Triton.
