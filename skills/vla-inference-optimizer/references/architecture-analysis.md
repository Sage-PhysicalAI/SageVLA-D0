# Source inspection and operator shape inventory

Read model and deployment docs, configs, forward/sample loops, weight loading,
processors, transforms, attention/masking/cache implementation and custom backend
code. Inspect executed dependency code, not just high-level layer names. Identify
the real source root when multiple LeRobot or checkpoint snapshots coexist.
Record file/line references and remaining unknowns in `architecture.md`.

Map external request -> preprocessing -> vision -> VLM/VLMA -> AE (all steps)
-> decode/normalization -> serialized response. Explain which outputs and caches
cross stages. Map the model's names to functional roles: do not assume VLMA means
the same thing in every architecture or that every model is a Pi-family model.

## Required operator inventory

Each row of `operators.yaml` needs:

- Stable call-site ID, component, source location, operator semantics and repeats.
- Every input and output: tensor name, concrete shape for each fixture, symbolic
  dimensions/bounds, dtype, device, strides/layout and alias/in-place behavior.
- For GEMM, flattened M/N/K, transpose conventions, batch/head grouping, bias,
  residual and activation; retain the original tensor dimensions too.
- Sequence lengths for image/text/state/action/history, masks/padding, position
  indices, head counts and Q/K/V dimensions. For dynamic shapes list every
  validated family and the policy outside it; do not use an unexplained N.
- Cache owner, contents, valid length, allocation, update/reset rules and lifetime
  (within a call, denoising steps, requests, sessions); effect of input changes.
- Partition timings, call count, aggregate cost, known bottleneck, experience
  search results and final optimization/review decision.

Instrument representative real runs to verify static reasoning. Control-flow
and functional operators that evade module hooks still need explicit tracing or
profiling. Record warm/steady/dynamic paths and note conditional modules. Stop
the baseline completion gate until missing executed shapes are resolved.

## AE and VLM are separate workloads

AE is often short-sequence, repeatedly invoked and weight/launch sensitive; VLM
may have longer sequences, larger matrices and prefix/state caches. These are
hypotheses to profile, not universal rules. Inventory and tune both separately.
Do not apply one AE tile, decoder mask or cache policy to VLM by operator name.
Same shape with different masks/cache semantics is a distinct validation case.

For InternVLA-A1.5, include Base/Force variants and actual checkpoint source,
VLM dependency implementations, AE attention/cache update, and any force/history
path. Verify the active import and backend; project directory names and old
README defaults are insufficient. Do not import target packages implicitly from
this toolkit: configure the source root and check the resolved module path.
