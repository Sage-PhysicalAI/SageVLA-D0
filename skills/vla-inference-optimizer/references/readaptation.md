# Re-adaptation using retained knowledge

Use this procedure when measuring whether retained experience and operator
candidates help a model that has already been optimized. This is experience
reuse, not a blind test on an unseen model.

## Allowed inputs and history

Freeze the active toolkit/skill revision, dirty/untracked files and knowledge
manifest before experiments. Inspect the actual native target, dependencies,
weights, inputs and service entry as in the normal a-e workflow. Allowed inputs
include the active experience recipes, guarded operators, generic runtime and
native-only loader. Model names in operator conditions are applicability limits,
not permission to reuse an archived complete deployment.

Complete old adapters, accepted feature combinations, deployment configurations,
autotune plans, traces, output gold and timing reports are historical artifacts.
Do not read/import/copy them into the new adaptation or use them as current
acceptance. Create fresh native gold and freeze the current native autotune
choices; do not tune the oracle to make a candidate agree. Historical provenance
in a recipe is a pointer for later auditing, not a dependency of search or runtime.
An explicitly authorized evaluator may compare history after the new results are
frozen. Missing archives never block active operator use or recipe inspection.

## Fresh implementation and comparison

Create separate Base/Force runs with `scripts/init_experiment.py --mode
readaptation`. The initializer records allowed knowledge hashes and pending
comparison groups; it does not load a checkpoint or certify any implementation.
Read structural recipes, then implement the model-specific capture, masks,
positions, caches and service switching anew. Reuse the generic Graph ownership
and invalidation mechanisms. Preserve stage b versus c/d boundaries.

Measure at least these groups under the same frozen conditions:

| Group | Purpose |
|---|---|
| native | Independent correctness oracle and end-to-end speedup baseline |
| structural_control | Newly adapted Graph/structure path with new operator recipes disabled |
| candidate_library | Same adapter/structure, independently enable retained operator candidates |
| integrated | Newly selected combination after independent/incremental/removal ablations |

The native-versus-integrated comparison establishes total acceleration. The
structural-control-versus-candidate comparison isolates operator benefit. Any
buffer, shape, packing or scheduling change needed by a kernel is part of its
declared candidate, with costs reported; do not call unequal adapters an
operator-only comparison. Re-profile after Graph expansion. Keep rejected and
no-benefit variants, and re-evaluate overlapping candidates in combination.

Experience quality is a separate question: freeze a control knowledge/toolkit
version or declared catalog subset, use separate contexts and equal experiment
budgets, and record candidate count, failures, engineering/experiment time and
final accepted latency. Existing knowledge in the same context prevents a blind
claim. Without a measured control, report reuse outcomes, not a causal improvement
in search efficiency. Do not synthesize a missing older-toolkit result.

## Evidence and outcomes

Each retained candidate needs fresh native output/trajectory comparisons before
timing. Record its origin as existing operator, recipe adaptation or new work.
All historical target-validated variants are candidates for this new integration.
Preserve their former status in archive provenance; do not borrow old samples,
service acceptance, selected flags or validation conclusions.

Freeze numerical and benefit criteria before trials. Measure six stage metrics,
including the real complete AE-request and service boundaries, with raw samples,
warmups/repeats, p50/p95/max, event versus synchronized wall and first-use costs.
Use alternating/bracketing controls and fresh-process repetition to expose drift.
Check changed inputs, supported shape families, fallback, cache lifetimes and
owned outputs separately for both checkpoints. A narrower loop diagnostic never
replaces the primary AE-request target. Record search budget/stopping reason
without changing tolerances or performance gates after seeing outcomes.
