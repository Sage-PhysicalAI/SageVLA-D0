# Five-stage workflow

The user-defined order is mandatory. Create a run with `scripts/init_experiment.py`.
The initializer writes pending records, not fabricated evidence or a frozen
baseline. Complete the source inspection and provenance before changing runtime.

| Stage | Permitted work | Required completion |
|---|---|---|
| a | Read and trace model, freeze inputs/source/weights/config/environment; native reference; full-chain profiling | Reproduced native outputs, operator inventory, explicit timing boundaries |
| b | Static input storage, shape buckets/guards, warmup, graph capture/replay, output ownership, native switching | Numerical pass, deployment smoke, fallback and retained-output tests; adaptation complete |
| c | Invariant hoisting, cross-step reuse, cache organization, copies, unused state work | Fresh partition profile and coverage; per-change numerical/timing evidence and independent ablation |
| d | Norm, MLP, GEMM, attention, layout and fusion across all components | Fresh partition profile and coverage; hotspot validation and repeatable measured benefit |
| e | Combine retained changes and validate the whole service in fresh processes | Incremental ablations, service regression, final config, performance report, rollback |

## Stage a: freeze what actually runs

Record actual `module.__file__`, imported dependency and transformer patches,
model and service revisions, dirty diff, untracked execution code and immutable
source snapshot/hash manifest. A Git HEAD alone cannot reproduce a dirty checkout.
Hash weight shards, configs, normalization stats, processor/tokenizer files and
representative input fixtures. Freeze input values, preprocessing, masks, state,
force/history inputs, seeds and diffusion noise, precision, sampling schedule,
batch, view count, action horizon and dynamic sequence profiles. Record package,
compiler, GPU/driver versions and relevant environment variables; omit secrets.
Freeze allowed tolerances and the minimum meaningful benefit before searching.
Use separate tuning and held-out validation fixtures. Record native and any
existing production backend separately; compare to the strongest relevant
deployment baseline without losing the native correctness reference.

## Stage b: adaptation, not mathematical optimization

Add a graph route and an explicit original route. Allocate stable inputs,
shape-specific graph instances and scratch buffers; preserve values and masks.
Warm on the appropriate stream; define reset of mutable caches and RNG. Avoid
capturing file I/O, tokenization or other unsupported host operations. Handle
shape guards and recapture/fallback explicitly. No new fusion, invariant
precomputation, weight packing, dead-work removal or precision changes here.

Prove that outputs retained by callers survive later replays, or expose and test
an explicitly documented borrowed-output contract at the service boundary.
Test A/B/A input sequences, shape transitions, reset, fallback and multiple
requests; avoid stale caches and mutable captured output aliasing. Deploy using
the normal server route with recorded backend selection. Run no robot motion
for software acceptance. A slower but correct and runnable graph route may
complete adaptation, with its lack of speedup reported honestly.
Report that completion at its actual capture scope. For repeated launch-bound
denoising, a partial route needs full-loop capture attempt evidence and a tracked
followup. Revisit structure-dependent blockers in c; preserve b's unchanged
computation rather than mixing structural work into its performance claim.

## Stages c and d: cover before selecting

Before each stage regenerate the partition profile and operator coverage table.
Classify launch, compute, memory, transfer and mixed bottlenecks using actual
host/device evidence. Re-profile after a material graph-boundary change and
re-evaluate candidates whose earlier gains were hidden by dispatch overhead.
For each call site record experience searches, matches and their checks; then
review the residual unoptimized set. Cover low-cost operators as reviewed even
when the decision is to defer implementation with a reason. Include preprocessing,
vision, VLM/VLMA, all AE denoising steps, postprocessing and model-specific
force/history branches. Repeated identical call sites may share a shape family,
but the inventory must link every call site and repetition count to that family.

For each change compare the stage input baseline versus that change alone, then
measure its incremental effect on the current retained combination. Preserve
the original a and graph-only b references. Record isolated operator timings and
the four mandatory full-stage metrics. Restructure only after proving invariance,
cache lifetime, masks and dead-output dependencies. A cache hit is valid only for
the complete input/config/position contract, not merely a matching tensor shape.

## Stage e: release evidence

Keep an incremental sequence b -> b+c1 -> b+c1+c2 -> ... -> final with four
latency metrics and numerical reports at every checkpoint. Test all retained
combinations, state resets, multiple requests, view/sequence buckets, errors and
original-path switching. Repeat from a fresh process with frozen fixture/noise,
including compilation/capture startup cost and steady-state latency separately.
Save final implementation IDs, compiler/launch settings, model/source/config
fingerprints and service command. The normal deployment must consume the final
configuration and its rollback configuration. Incomplete or unavailable service
measurement leaves the stage pending; kernel benchmarks alone cannot close it.
