---
name: vla-inference-optimizer
description: Adapt and optimize new VLA inference models using an experience library, CUDA Graph adaptation, execution restructuring, and separately validated Triton or TileLang operators. Use for model onboarding, inference profiling, numerical alignment, fusion experiments, and performance acceptance across AE and VLM modules.
---

# VLA inference optimizer

## Entry and scope

The profiling guides use VLM for the vision–language model and AE for the action expert that predicts the action sequence.

This skill directory is also the toolkit root: it contains `src/`, `scripts/`,
`tools/`, `docs/` and the experience library. Resolve this directory from the
canonical path of `SKILL.md`, independently of the working directory. Resolve
the target model repository and actual imported source as separate roots. Follow
[installation](docs/installation.md) for local linking and tools.
Read [migration scope](docs/migration.md) before using historical experiment
evidence or the retained Revo2-specific runners.
For Revo2 execution, batch jobs or report assembly, read
[Revo2 entrypoints](references/models/revo2.md) for required model resources and
explicit experiment paths. Generic scripts do not require these model bindings.
For historical evidence audits, missing artifacts or report assembly, read
[evidence handling](docs/evidence.md). Keep historical integrity separate from
new-model acceptance; do not load bundled historical payloads for re-adaptation.

First read [workflow](references/workflow.md), then
[architecture analysis](references/architecture-analysis.md). Fully inspect the
target model's code and documentation before proposing changes: model graph,
actual imported files, deployment entry, preprocessing/postprocessing, every
module and operator, inputs/outputs, and concrete plus dynamic tensor shapes.
Record inspected files, source locations and unresolved questions. Follow
relevant dependencies into their implementation. Do not mark inspection complete
while an executed path or operator shape remains unknown.

Preserve the user's model semantics, precision and denoising schedule. Record
existing optimized paths rather than silently replacing the native reference.
Keep checkpoints and source snapshots external; hash and identify them.

For repeated denoising or a launch-bound profile, read
[execution planning](references/execution-planning.md) before selecting Graph
boundaries. Inspect existing deployment backends and compare to the strongest
relevant one while keeping native outputs as the correctness reference.

When the user requests re-adaptation to evaluate retained knowledge, read
[re-adaptation](references/readaptation.md). Respect its declared input boundary:
archived complete adapters, selections and timing records are excluded from the
new work. Reuse recipes/operators as candidates and collect fresh acceptance;
do not substitute reproduction of a solved deployment for a new adaptation.
For Revo2 candidate conditions and known failure modes, consult
[retained lessons](references/revo2-lessons.md).

## Five stages and completion gates

1. **a: Native baseline.** Freeze source including dirty/untracked code, weights,
   environment, configuration and inputs. Establish output references and full
   chain profiling. Complete only when the native path reproduces and timing
   boundaries are explicit.
2. **b: CUDA Graph adaptation.** Static buffers, shape management, warmup,
   capture/replay, output ownership and original-path switching only. Do not fuse
   operators, hoist invariants, reuse additional caches, repack weights, change
   precision or alter compute semantics. Numerical acceptance plus a working
   deployment and tested fallback means **adaptation complete at the reported
   scope**. A collection of layer graphs does not establish whole-loop capture.
   Attempt the complete denoising loop or record concrete attempt evidence,
   blockers and cross-stage followups. Structure-dependent capture work stays in c.
3. **c: Execution structure.** Hoist invariants, reuse across steps, organize
   caches, reduce copies and remove demonstrably unused state computation.
   Validate and ablate every individual change.
4. **d: Operators.** Review norm, MLP, GEMM, attention, layouts and fusions across
   every module, including AE, VLM/VLMA and vision. Prioritize actual hotspots,
   retain only numerically accepted implementations with stable measured benefit.
5. **e: Integrated acceptance.** Incremental combination ablations, full service
   regression and fresh-process reproduction. Deliver final configuration,
   performance evidence and a tested fallback.

Use [integration validation](references/integration-validation.md) and
[validation specification](docs/validation.md). Every stage, including
baseline and rejected-change stages, must report **Vision, VLM, AE forward,
AE total denoising, pure-model and full-service latency**. State how per-step
AE forward samples are measured; measure the whole loop at its real boundary.
Missing measurements
remain pending and block stage completion; never infer service time from model
time or substitute zero. State measured boundaries and distinguish first-run
cost from steady state.

## Experience-first optimization

Before **each** of c and d, profile partitions (preprocessing, vision tower,
VLM/VLMA, AE, postprocessing and service overhead) and their timing shares. Record
overlap instead of forcing concurrent times to sum to total latency.
Classify the critical path using device activity, launches, host dispatch,
copies and synchronization. Use comparable eager/Graph spans where feasible;
device activity sums alone do not measure launch gaps. Revisit earlier
operator candidates after expanding Graph coverage or changing the bottleneck.

Read [experience reuse](references/experience-reuse.md). For **every operator**
in the inventory, search experience and log match/no-match, applicability and
decision. AE and VLM must have separate M/N/K, sequence lengths, masks, strides,
cache ownership/lifetime, invocation counts and selected implementations.
A shared operator name does not establish interchangeable plans or launch tiles.

Validate matching recipes numerically and by timing on the new model before
retaining them. If a match fails, compare source and target shape, component,
dtype, layout, mask, epsilon, cache semantics, hardware and compiler version.
Record the diagnosed mismatch and a follow-up candidate or a concrete reason
no valid adaptation exists. Do not classify a whole experience family as invalid
because one variant failed.

After this pass, read [candidate exploration](references/candidate-exploration.md).
Analyze all operators still unoptimized, including rejected matches. Generate
new candidates or document why no useful candidate is supported by profiling.
Validate independently, then revalidate the final combination.

For each candidate record conditions, component, shapes, backend, source
experience/variant, numerical results, measured gain, and retained/rejected/
deferred reason. Retained optimizations enter the operator/runtime/adapter
library and gain an experience variant plus a model case and evidence links.
Preserve parent relationships and exact validated conditions. Triton and
TileLang implementations require separate evidence; source-derived seed recipes
are hypotheses for a new model, not measured results.

## Tools and delivery

From the toolkit root, use `scripts/doctor.py`, `search_experiences.py`,
`init_experiment.py`, `compare_outputs.py`, `check_report.py` and
`summarize_experiment.py`; check shapes and per-stage operator coverage with
`check_inventory.py`. See their `--help`. Use the model's interpreter and
explicit source/checkpoint paths. Read [source map](references/source-map.md)
when selecting a bundled implementation or checking its evidence level. Use
local `implementation_ref` paths and `cases/portable.md`; no external source
checkout is required. Legal attribution is kept in the toolkit notices. Reference implementations and backend
contracts are documented in [operator contracts](docs/operator_contracts.md).

Save architecture/operator coverage, frozen provenance, all five stage reports,
candidate ledger, independent and integrated ablations, final configuration,
environment and rollback instructions. Report incomplete gates honestly.
Distinguish integration acceptance, Graph coverage and performance-target
attainment. Unmet targets require residual bottlenecks and an evidence-based
stopping reason; do not infer impossibility from a finite search. When
an authorized run ends without benefit, preserve rejected evidence and restore
only that run's candidate changes; do not alter unrelated user work.
