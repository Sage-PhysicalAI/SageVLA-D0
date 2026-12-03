# VLA Inference Toolkit

English | [简体中文](README.zh-CN.md)

Adapt, validate, and optimize new VLA models using a library of optimization
experience. The library is maintained with a Codex skill, and executable code is
provided as a standalone Python package. Target model repositories, weights, and
deployment entrypoints remain external.

## Workflow

In the timing reports, VLM refers to the vision–language model and AE to the action expert that predicts the action sequence.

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

The toolkit includes an optimization experience library and tools for CUDA Graphs,
execution structure, and operator optimization. Codex searches for applicable
recipes for the target model and validates them before deciding which to retain.
See the [implementation map](references/source-map.md) for scope and limitations,
and the [validation guide](docs/validation.md) for validation methods.

## How to invoke

You can ask Codex to read the skill directly:

```text
Read /path/to/skills/vla-inference-optimizer/SKILL.md and use it to optimize
my model's inference. The model repository is /path/to/my-model.
```

Alternatively, register the skill and invoke it as `$vla-inference-optimizer`.
See [installation](docs/installation.md) for registration and package setup.
Codex can check the environment, identify required dependencies, and search the
experience library as part of the task.

## Adapting D0 or a custom model

Paste a request like the example below into Codex. Replace the
paths with your model's resources. Codex inspects the existing inference code,
implements any required adapter, and runs optimization and validation; you do
not need to write an adapter or start a service beforehand. If the skill is not
discovered automatically, ask Codex to read its `SKILL.md` by absolute path.

### D0 in this repository

This example uses D0 on DexVerse. The paths describe an illustrative local setup;
use your actual environment, checkpoint, and recorded observations, and agree on
numerical tolerances for your model. For another D0 benchmark, specify its name
and corresponding resources.

```text
Use $vla-inference-optimizer at
/workspace/InternVLA-D0/skills/vla-inference-optimizer to optimize D0 DexVerse.

Repository: /workspace/InternVLA-D0
Python: /opt/venvs/d0/bin/python
Environment setup: /workspace/envs/activate-d0.sh
D0_CKPT_ROOT: /data/checkpoints/release_D0
Checkpoint: /data/checkpoints/release_D0/dexverse/
Recorded observations: /data/fixtures/dexverse/observations.jsonl
Run output: /data/optimization/d0-dexverse/run-001
Native service entrypoint: evaluation/serve_sim_policy.py DexVerse

Read the repository README and native entrypoint. Check model resources, actual
source imports, checkpoint statistics, preprocessing, and action decoding.
Implement any required adapter and observation reader, establish a fresh native
baseline, and follow stages a-e. Preserve native dtype, action horizon, denoising
steps, and benchmark semantics. For this example, require finite outputs and
compare decoded actions with atol=0.001 and rtol=0.001; also validate intermediate
outputs and the full denoising trajectory.
Use offline observations. Start local native/optimized services as needed for
full-service measurements; do not launch simulator episodes.
Measure 100 requests per round after 10 warmups, with two rounds in reversed
baseline/optimized order. Report all six latency metrics, p50/p95, numerical
results, supported shapes, final configuration, and tested native fallback.
```

Model inference requires the actual weights, model assets, and a compatible
environment. A running server is needed for full-service measurements, but not
for direct model calls; Codex handles service startup when needed.

When model structure and input/output contracts remain compatible, Codex can
reuse the adapter and optimization recipes across D0 tasks or checkpoints and
revalidate them with the selected weights and inputs. Only incompatible paths
need adaptation; a different benchmark does not by itself require starting over.

You can invoke the skill in a similar way for your own model.

Codex initializes experiment records as part of the skill workflow and records
validation results and before/after latency measurements after actual execution.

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
