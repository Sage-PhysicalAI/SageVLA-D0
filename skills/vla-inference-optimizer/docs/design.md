# Project design

English | [简体中文](design_zh.md)

The core asset is an optimization experience that can be identified, implemented,
and validated. Each experience records its pattern, prerequisites, backend
variants, implementation references, model cases, and experimental evidence.
Experiences live in the skill's `references/` directory; search their metadata
first and read details as needed. The skill defines the workflow and acceptance
criteria, scripts perform repeatable operations, and model adapters handle model
differences. Use matching versions of the complete toolkit and Python package.

The workflow has five stages: a, native baseline; b, Graph-only adaptation;
c, execution structure; d, operators; and e, integrated acceptance. Passing b
completes adaptation; measure subsequent optimization gains separately. The
authoritative definition is in the [workflow](../references/workflow.md).

Search for matching experience for every operator, validate numerical behavior
and latency, then review the remaining unoptimized operators. When a recipe
fails on a new model, diagnose differences in shape, numerical path, layout,
cache semantics, or backend variant. Retain the failure evidence and propose a
new variant or explain why further exploration is not justified. A first
successful validation can enter the library with explicitly limited scope.

Cover AE, VLM/VLMA, vision, and other branches separately. Different source names
may share an experience family when their semantics match; identical operator
names need separate applicability conditions when semantics or cache lifetimes
differ. Principles may be shared, but Triton and TileLang implementations,
parameters, and evidence are maintained separately and do not inherit validation.

Within `src/vla_inference/`, shared operators belong in `ops/backends/`, model
kernels in `adapters/<model>/kernels/<backend>/`, and execution structure changes
in the runtime or adapter. Generalize implementations after validation. Add
shared utilities when there is a concrete use; standalone Triton implementations
are available, while TileLang and other backends require actual implementations
and independent validation before expansion. Experience implementation references
point to local source and symbols, which the catalog validator checks.

Experiment records index evidence and retain raw samples, results, versions,
and decisions. Keep source snapshots, weights, and large datasets external;
frozen provenance must cover their full content and actual import origins.
Structural report checks establish completeness, not human review or model
quality. Source inspection, CPU arithmetic cases, and synthetic latency results
do not establish measured GPU gains on a target model.
