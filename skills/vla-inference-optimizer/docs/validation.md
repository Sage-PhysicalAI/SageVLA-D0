# Measurement and acceptance specification

## Required metrics at every stage

| Key | Boundary |
|---|---|
| vision | Actual declared vision tower boundary; identify included embedding work |
| ae_forward | Expert forward per step or recorded per-step samples; state cache-copy coverage |
| ae_denoise | Entire AE denoising loop across the fixed step count, including per-step conditioning/cache work; record per-step detail separately |
| vlm | The declared VLM/VLMA forward/prefix work; explicitly state whether vision is included and keep that choice invariant |
| model | Complete model call from declared prepared inputs to declared model outputs; state input copies and graph replay boundaries |
| service | Normal deployed request/response path including preprocessing, dispatch, model and postprocessing/serialization; state network, queue and client boundary |

Use comparable frozen inputs and boundaries across a/b/c/d/e. Stage b can pass
without a speedup but must pass correctness, deployment and fallback tests.
Do not equate service latency with model replay. If a metric is unavailable,
record the reason and keep the stage incomplete. A genuinely absent component
requires a documented model-specific protocol revision, not a fake zero time.

Before both c and d, measure preprocessing, vision, VLM, AE, postprocessing and
service overhead. Store raw samples, repetitions, invocation counts, boundary
definitions, timing method, profiler traces and timing shares. GPU events or
profiler ranges are appropriate for device segments; host NVTX duration alone
does not measure asynchronous GPU work. Full-service measurement uses the real
service route. Align streams or use dependency-aware profiling. Overlapping
durations are not additive shares of wall time; record overlap and critical path.

The wall-clock helper requires an explicit synchronization callback for GPU
work. Warmup/compile/capture/weight packing are separate from steady state.
Do not synchronize between components in a production timing run if that changes
its pipeline; collect decomposition in a separate equivalent profiling run.
Record p50/p95/p99, distributions, repeated-run variation and resource contention.

## Numerical validation

Declare atol/rtol per output/intermediate before exploration, based on model and
physical output sensitivity. Freeze images, prompts, state, masks, force/history,
noise, RNG and sampling schedule. Use held-out validation cases as well as tuning
cases. Compare each shape family, dynamic masks/tails and reset/multiple-request
paths. The helper disallows broadcasting, empty arrays and NaN/Inf acceptance.
MAE alone is insufficient; inspect maximum error and relevant physical actions.
End-task or closed-loop validation is separate from numerical alignment.

## Evidence gates

New `results.json` files use schema 2 and six metrics; legacy schema 1 retains
four-metric validation for historical reports. Schema 2 additionally requires
hashed evidence_files, bottleneck_profile for a/c/d, existing_backends for a,
observed execution plan/source/partition coverage and fallback evidence for b-e,
and an optimization_outcome distinct from integration completion for e.
Partial AE coverage requires whole-loop attempt evidence and a cross-stage
followup. Target attainment is checked against measured p50 samples; an unmet
or partial result needs remaining bottlenecks and a stopping reason.

`results.json` stores stages with pending/complete status, gates (passed plus
evidence reference), timing records (method/boundary/samples_ms), numerical
acceptance and baseline_ref. Stage b changes use only the explicit graph-plumbing
allowlist. c/d also need operator coverage and candidate/ablation evidence; e
needs fresh-process service acceptance. `check_report.py` checks current and
prior stages and candidate structure. Evidence documents must be inspected:
nonempty paths and booleans are not proof of scientific validity.

For retained candidates declare the minimum useful gain, baseline scope, method
and raw repeated samples. At least two repeats must pass it. This is a minimum
format, not sufficient statistical confidence for tiny gains. Independently
ablate each candidate, then incrementally validate combinations. Record all four
stage metrics for every acceptance checkpoint and investigate model/service
regressions even when a standalone kernel improves.
