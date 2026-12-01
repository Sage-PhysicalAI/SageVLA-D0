# Explore the residual workload

Start after the experience reuse pass. Review the full residual operator table,
including unmatched cases and failed matches, in every module. Prioritize by
measured aggregate cost and critical path; give every residual operator a
candidate or an explicit evidence-based deferral reason. Avoid implying an
exhaustive global optimizer: document the investigated space and stopping budget.

Stage c candidates include invariant extraction, cross-step reuse, cache write
organization, copy elimination and dependency-proven dead state computation.
Stage d candidates include reduction/norm, GEMM tiling/packing/Split-K, gated MLP,
attention/mask strategy, layout and fusion. Re-profile after accepted changes.
Keep a model-appropriate precision/sampling contract; algorithmic changes require
their own explicit scope and quality validation rather than hidden kernel tuning.

Record candidates in `candidates.yaml` following docs/experience_schema.md:
stable ID, stage, call sites, component, M/N/K and tensor shapes, preconditions,
backend/compiler, experience searches and parent variant, hypothesis, numerical
report, measured repeats against a specified baseline, decision and reason.
Declare minimum useful benefit before tuning. Declare operator-screen,
partition-integration and release criteria separately; a single percentage on
a host-bound full model can hide real device gains. Provisional results remain
experimental. Interaction groups need numerical/incremental/removal evidence
and cannot double-count standalone gains. Re-evaluate candidates after graph
coverage or bottlenecks change. Interleave or randomize repeat order, control
contention/clocks and warmup, and report spread/tail latency.
At least two repeats are a minimum evidence format, not a statistical guarantee.

Keep candidates with finite, threshold-passing numerics and stable meaningful
benefit. Reject regressions; defer unresolved results instead of describing them
as accepted. Kernel-level wins also need model/service evaluation: conversions,
packing, copies and dispatch overhead can erase the gain. Account for extra
memory, first-use compilation and initialization separately.

Promote retained common kernels to ops/backends; keep model-specific kernels in
adapters/model/kernels/backend. Stage c implementations belong to runtime or
adapter as appropriate. Every retained implementation gains an experience
variant and model case with frozen evidence links. A first-model success can be
published as that scope only. Revalidate the integrated configuration in e.
