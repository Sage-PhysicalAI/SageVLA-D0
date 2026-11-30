# Experience and experiment records

## Experience metadata

Each skill references/experiences/ID contains experience.yaml with unique id,
title, stage b/c/d, searchable patterns, components, preconditions, source
notice IDs and a self-contained local case, validation_status and relative variant metadata paths.
explanation.md explains the transformation. variants/BACKEND/variant.yaml has
unique id, parent_variant (null for roots), backend, status, conditions,
implementation_ref or recipe_ref and separate numerical/performance evidence references.

Use source_reviewed for analysis-only recipes; experimental for a local candidate;
target_validated for measured
scope. A parent variant's evidence does not transfer to a new shape, component,
cache policy, compiler or backend. Name variants by meaningful differences such
as ae-short-m-bf16 versus vlm-long-prefix; list concrete validated M/N/K and
tensor shapes, epsilon/activation/masks/layout, GPU/compiler and cache scope.
Include runnable examples when there is a runnable implementation. Do not add
nonfunctional kernel placeholders or turn upstream descriptions into fake tests.

`implementation_ref` is always `src/vla_inference/...py:top_level_symbol`.
Catalog validation checks safe paths and existing symbols in the paired toolkit.
For a structural proposal without a bundled implementation, use `recipe_ref`
instead: a variant-relative Markdown file inside the catalog. Exactly one of
these fields is required. Recipe-only entries cannot be `target_validated`.
Do not point to a generic primitive as if it implemented an entire model recipe.

For re-adaptation, a variant may retain `historical_validation` with its former
status, archive ID, original variant path and SHA256. Its active status returns
to `experimental` and active numerical/performance evidence is empty until fresh
acceptance. This does not retract the historical result: that result and its
original status remain intact in the archive. Search and runtime never load the
archive. No historical deployment selection is current acceptance.
The distribution's `evidence/index.json` independently records historical
applicability, artifact hashes/locations and `current_target_validation: not_run`.
See [evidence handling](evidence.md) for bundled payloads and integrity auditing.
Newly published variants use `validation_context.scope: recorded_run` and
`context_evidence` to identify their measured environment and input/output scope.
Cases must explain the complete transformation and a concrete shape without
requiring another source checkout. Keep legally required provenance in root
notices and refer to its stable notice ID. Interpreter/codegen test paths are
useful check references but must not be put in target GPU evidence fields.

cases/MODEL.md records model/checkpoint/source/config/input identities, variant,
component, shape families, numerical errors/tolerances, measured gain and limits,
experiment location, decision and cause. Add a variant with parent_variant for
a successful adaptation after an original match fails. Keep the failure record.

## Candidate ledger

Example structure below illustrates fields, not measured results:

```yaml
schema_version: 1
candidates:
  - id: ae-rms-gemm-new-shape
    stage: d
    component: ae
    operator: rmsnorm_gemm
    shapes: {X: [50, 1024], W: [1024, 2560], M: 50, N: 2560, K: 1024}
    conditions: {dtype: bfloat16, cache_role: denoising_suffix}
    backend: triton
    origin: matched_variant
    experience_search: {pattern: norm_gemm, matched: [rmsnorm-gemm]}
    parent_variant: rmsnorm-gemm-triton-source
    decision: deferred
    reason: Requires target numerical and GPU timing evidence.
    mismatch_analysis: null
    followup: null
```

Each retained entry additionally needs numerics (passed and evidence), performance
(scope, boundary, evidence, min_gain_fraction, repeats with baseline_ms and
candidate_ms), implementation_ref, experience_ref and case_ref. A rejected
matched_variant needs mismatch_analysis and followup (new candidate ID or reason
no feasible adaptation exists). Rejected/deferred entries preserve any measured
numerical errors and timing results, not just their decision.

Every operator inventory row links to these searches/decisions even if no code
is changed. Candidate IDs and variant lineage distinguish AE/VLM and backend
choices. No central entry may silently expand applicability after one success.

## Experiment content

An initialized run has config.yaml, candidates.yaml, results.json and report.md.
New runs use report schema2. Historical schema1 records retain their original
four-metric contract. Schema2 requires six measured metrics (vision, vlm,
ae_forward, ae_denoise, model, service), hashed evidence files, measured
bottleneck classification, actual per-partition graph/replay counters and
fallback evidence. AE forward records all measured steps; the loop is measured
at its own boundary. Instrumented diagnostics and uninstrumented steady-state
samples must remain distinguishable. A performance target outcome is separate
from integration acceptance; a partial graph is never whole-loop acceptance.
Before closing stages add architecture.md, operators.yaml, source/weights/input
hash manifests, environment.json, profiles and numerical/ablation files. Capture
actual imported files, dirty diff and untracked execution source. Each evidence
reference must identify stable artifacts and versions; large files may live in
external immutable storage. Save final_config.yaml and rollback.md for e.

## Operator inventory format

`check_inventory.py operators.yaml --stage c` checks concrete shapes and
experience-first coverage. Each call-site/fixture shape family has a unique ID.
Include every tensor argument and output; non-tensor arguments use an explicit
kind and description. Record symbolic bounds/strides as additional fields.

```yaml
operators:
  - id: ae.layer0.norm.fixture1
    component: ae
    source: actual-model.py:120
    semantics: rowwise RMSNorm, epsilon=1e-6, actual multiplicative gamma
    cache: {role: none}
    repeats: 10
    inputs:
      x: {shape: [50, 1024], dtype: bfloat16, device: 'cuda:0', layout: contiguous}
      gamma: {shape: [1024], dtype: bfloat16, device: 'cuda:0', layout: contiguous}
    outputs:
      y: {shape: [50, 1024], dtype: bfloat16, device: 'cuda:0', layout: contiguous}
    reviews:
      c:
        experience_search: {patterns: [rmsnorm], matched: [rmsnorm-gemm]}
        decision: deferred
        reason: Operator-level fusion is reserved for stage d.
```

These are illustrative shapes only. Stage d needs its own review; stage e checks
both c and d. Link real searches, candidate IDs and evidence rather than reusing
an illustrative review. The inventory validator checks recorded coverage, not
whether source inspection has truly discovered every executed call site.
