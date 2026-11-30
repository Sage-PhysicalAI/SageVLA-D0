# Execution boundaries and search order

Use the actual imported backend and complete critical path to choose work.
The Revo2 failure mode was accepting MLP/norm graphs while most of the repeated
AE dispatch remained eager. The remedy is workload-specific evidence, not a
universal requirement to rewrite every model in kernels or use one service graph.

## Diagnose before selecting operators

Record preprocessing, Vision, VLM prefix, AE forward (all steps), full denoising,
postprocessing and real service boundaries. Preserve event spans and synchronized
wall samples separately. In a separate equivalent profiler run record kernel
counts, device activity, copies, host dispatch/synchronization and stream overlap.
Use the union of device intervals when analyzing activity on a shared timeline;
do not subtract a sum of overlapping kernels from a wall duration. Compare the
same callable eagerly and as a graph when possible. Freeze native autotune plans
for paired experiments, then separately validate fresh native-autotune processes.

Inspect existing optimized backends in documentation, launchers and actual source
snapshots. Native is the numerical oracle; the strongest relevant deployed route
is an additional performance baseline. A source-only or unavailable backend stays
explicitly unmeasured. Existing implementation evidence is a reuse hypothesis
until it passes through the new toolkit integration.

## Choose and enlarge graph boundaries

For launch-bound denoising, first attempt the entire unchanged loop. Reasonable
boundaries are full Vision, full VLM prefix and all AE steps. Keep unsupported
host preprocessing outside. Stateless layer graphs remain useful candidates,
but count graph instances separately from captured steps and critical-path scope.

Stage b permits static storage, guarded shape/control specialization, warmup,
capture/replay, state reset required to preserve the original lifecycle, output
ownership and explicit fallback. Native per-step conditioning, copies and
operators stay in place. Prove any replacement of tensor-driven loop control
against the original schedule and all trajectory states for the supported steps.

If capture needs invariant hoisting, additional reuse, copy/dead-state removal
or layout/precision changes, keep b scoped and move the dependent candidate to
c or d. Record the failed attempt/exception, source branch, shape and next action.
Resolve high-priority capture blockers before spending the search on small kernels.
A blocker is not proof that the model cannot be captured.

The runtime owns bounded graph entries and revision invalidation. The model
adapter owns masks/positions, cache reads/writes, request/step lifetimes and state
reset. Every changing observation is injected again, even when its tensor address
is unchanged. Weight/config/implementation changes invalidate dependent graphs.
Reject concurrency or allocate separately owned state; test retained outputs.

## Search on the current execution baseline

After enlarging capture, reprofile c/d and reconsider earlier no-gain candidates.
Prioritize aggregate repeated work and the current critical path. Preserve exact
reduction order, intermediate casts, masks and consumed-state semantics when the
target requires them. A generic reduction or packed GEMM failure motivates a
specific rounding-preserving variant; it does not reject the operator family.

Predeclare separate operator, partition and release criteria. Measure all six
stage metrics, but do not demand the same relative gain at every layer of the
measurement hierarchy. Small service changes may be unresolved by noise.
Provisional operator wins stay experimental until integration acceptance.
For interactions use independent, incremental and removal ablations; validate a
declared group as a group and do not sum overlapping standalone gains.

## Completion evidence

New runs use report schema 2: hashed artifacts, observed implementation/plan,
per-partition graph scope/count/replays, expected versus unexpected fallbacks,
whole-loop attempt evidence for partial AE, and cross-stage followups.
Report target attainment separately from adaptation and service acceptance.
If a target is missed, list measured remaining bottlenecks and the stopping reason.
Check artifacts and real service selection; a schema checker cannot establish
search completeness or scientific validity.
