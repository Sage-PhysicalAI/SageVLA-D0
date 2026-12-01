# VLA Inference Toolkit

English | [简体中文](README.zh-CN.md)

Adapt, validate, and optimize new VLA models using a library of optimization
experience. The library is maintained with a Codex skill, and executable code is
provided as a standalone Python package. Target model repositories, weights, and
deployment entrypoints remain external.

## Workflow

| Stage | Work | Completion criteria |
|---|---|---|
| a: Native baseline | Inspect code and documentation, architecture, inputs/outputs, and operator shapes; freeze source, weights, environment, configuration, and inputs; establish correctness references and full-chain profiling | Reproducible native path and explicit timing boundaries |
| b: CUDA Graph adaptation | Static inputs, shape management, warmup, capture/replay, output ownership, and native-path switching | Numerical checks pass and deployment works; adaptation is complete at this scope. No fusion or other computation optimization in this stage |
| c: Execution structure | Hoist invariants, reuse across steps, organize caches, reduce copies, and remove unused state computation | Independent numerical and latency validation and ablation for each change |
| d: Operators | Norm, MLP, GEMM, attention, layouts, and fusion across vision, VLM/VLMA, AE, and all other modules | Validate measured hotspots and retain implementations with stable gains |
| e: Integrated acceptance | Incremental combination ablations, full-service regression, and reproduction in fresh processes | Final configuration, performance report, and tested fallback |

Every stage reports six latency metrics: **Vision, VLM, AE forward, complete AE
denoising, pure model, and full service**. Profile component times and shares
before each of stages c and d. Search experience for every operator, validate
existing recipes, then analyze remaining candidates. Record sequence lengths,
M/N/K, masks, and cache roles separately for AE and VLM. Diagnose shape, semantic,
or platform differences when a match fails and explore related variants. Add
retained solutions to the implementation library and experience cases; record
rejection reasons as well.

## Layout and capabilities

- `SKILL.md`, `agents/`, `references/`: skill instructions, workflow, and experience library.
- `src/vla_inference/`: operator contracts, explicit dispatch, PyTorch references, backend extensions, runtime, and validation utilities.
- `scripts/`: experience search, environment diagnostics, experiment initialization, numerical comparison, report checks, and summaries.
- `experiments/`: actual configurations and measurements; large run artifacts are excluded from version control by default.
- `tests/`, `benchmarks/`, `examples/`: behavioral checks, measurement entrypoints, and integration examples.

The library contains 19 experience families, with generic and Revo2-specific
Triton implementations: RMSNorm/LayerNorm, adaptive and residual normalization,
GEMM postprocessing/FP32 Split-K, RMS factors with GEMM, packed gated MLP,
QKV+RoPE, dynamic-prefix softmax, positional concatenation, and vision patch
projection. It also includes weight conversion, time-conditioning precomputation,
KV caching within a request, stream scheduling for independent branches,
FP32 attention references, and precision-preservation guidance.

Implementations, case metadata, and applicability conditions are local to this
directory. Generic tools work without the original project. Model-specific
entrypoints require external model source, weights, and service APIs; some
original historical evidence is not distributed. Generic experience families
remain `experimental`, while model variants record their status against
independent evidence. CPU interpretation and offline CUDA compilation do not
establish GPU numerical or performance acceptance. See the
[implementation map](references/source-map.md),
[operator contracts](docs/operator_contracts.md), and
[validation record](docs/portable_validation.md).

Revo2 retains standalone native integration, whole-loop Graph/cache structure
experience, and operator candidates that preserve native rounding. Earlier
complete optimized adapters and best configurations have been archived. This
directory contains later re-adaptation implementations and selected historical
evidence; those results do not establish acceptance on a new target. Complete
Pi05 loading and TileLang kernels are not provided; unavailable backends fail
explicitly.

For example, probe an AE normalization/GEMM candidate in the model environment:

```bash
python benchmarks/benchmark_fusions.py --backend triton --device cuda --dtype bfloat16 \
  --component ae --m 50 --k 1024 --n 2560 --atol 0.03 --rtol 0.03 \
  --samples 100 --repeats 3 --output experiments/probe/rms_gemm.json
```

These tolerances are demonstration values for synthetic inputs; agree on the
target model's tolerances in advance. The microbenchmark checks numerics before
timing and records raw latency samples and environment details. Numerical
failure prevents timing. All six stage metrics still require actual model and
service measurements.

## Getting started

Run the following relative commands from this skill directory, which contains
`SKILL.md` and `pyproject.toml`. When invoking scripts from the enclosing model
repository, prefix their paths with `skills/vla-inference-optimizer/`.

Install in the target model's Python environment, preserving its existing
PyTorch/CUDA versions. With compatible dependencies already installed, use
`python -m pip install -e . --no-deps`. In a new environment, install the
`[reference]`, `[triton]`, `[tilelang]`, or `[test]` extras as needed. Installing
the Python package and registering the skill are separate steps.

```bash
python scripts/doctor.py
python scripts/install_skill.py --destination /path/to/path/to/private-resource
python scripts/search_experiences.py --component ae --pattern norm_gemm --backend triton
python scripts/search_experiences.py --validate
python -m pytest -q
```

Explicitly choose a discovery directory outside the skill, such as
`install_skill.py --destination <workspace>/.agents/skills`, or ask Codex to read
this directory's `SKILL.md` directly. The installer refuses to replace a different
existing skill. The link includes the source and experience library; recreate it
after moving the directory. Scripts also run directly from source. See
[migration scope](docs/migration.md) for provenance, external experiment evidence,
and the scope of retained model entrypoints.

## InternVLA example

Specify the skill root, target repository, and actual model source root
separately in the Codex task. The repository containing this skill is not
automatically selected as the Revo2 adapter's target. InternVLA's Revo2 may use
source snapshots supplied with a checkpoint: verify actual import paths rather
than inferring them from similarly named source in the repository root.

Read the [integration example](examples/internvla_a15/README.md), then ask Codex
to use `$vla-inference-optimizer` through the stages. Start by initializing an
experiment and adding a model adapter as needed. The initializer creates pending
records; it does not load a model, measure latency, or freeze a baseline. See the
[re-adaptation guide](docs/revo2_readaptation.md) for current entrypoints and
historical archives, and [Revo2 entrypoints](references/models/revo2.md) for
required resources, batch manifests, and report inputs. Runtime entrypoints no
longer use the old deployment module's default model paths.

Establish a fresh native baseline, implement the model adapter, and run
independent and combined ablations. Distinguish total Graph gains, incremental
operator gains, and the value of experience reuse during adaptation. Historical
configurations and timing acceptance do not transfer automatically.

The [evidence index](evidence/index.json) records historical artifact locations,
hashes, and applicability conditions. Run `python scripts/check_evidence.py` to
verify bundled evidence. With access to external originals, add
`--verify-external --source-root ... --history-root ...`. The public bundle
contains neither download locations for external originals nor machine-local
paths. Historical integrity is separate from current-model acceptance; see
[evidence and reports](docs/evidence.md).

Further details: [design](docs/design.md), [installation](docs/installation.md),
[experience schema](docs/experience_schema.md), and
[validation specification](docs/validation.md).

## Distribution and licensing

Distribute this directory on its own or place it under another repository's
`skills/vla-inference-optimizer/`. See [installation](docs/installation.md) for
setup and [releasing](docs/releasing.md) for a standalone source archive with a
file-hash manifest. Migration acceptance covers layout, entrypoints, and
evidence integrity. It does not require D0 integration or new model performance
tests, and does not claim that those validations have been completed.

Original toolkit work retains the [MIT license](LICENSE). Third-party code
retains its MIT or Apache-2.0 licenses and attribution; see
[third-party notices](THIRD_PARTY_NOTICES.md). The enclosing repository, model
source, and weights are outside this standalone distribution. See
[licensing scope](docs/licensing.md).
