# Revo2 tool entrypoints

These tools support the external Revo2 Base/Force deployment API. They do not
load the enclosing D0 model. Generic experience search, experiment initialization,
numerical comparison and report validation remain in `scripts/`; model-specific
execution and report assembly remain in `tools/`.

All commands below are relative to the skill root. Absolute script paths also
work from another working directory. CLI path arguments resolve from the caller's
working directory; paths inside a JSON run manifest resolve from that manifest's
directory. `--help` and missing/invalid path checks run before model imports.

## Model resources

Every model-loading entrypoint requires all five arguments:

```bash
python tools/a15_native.py \
  --model revo2_base \
  --target /path/to/deployment-checkout \
  --source /path/to/checkpoint-matched/src \
  --checkpoint /path/to/checkpoint-directory \
  --vlm-path /path/to/vlm-assets
```

`--target` must contain
`EmbodiedDeployment/playground/policy/internvla_a15_server.py`. The other three
resource paths must be existing directories. The loader receives the explicit
checkpoint, source and VLM resources with `inference_backend='standard'`; it no
longer uses the external server module's default paths. The source path must be
the source actually intended for the checkpoint, not inferred from a model name.
Path checks establish existence, not checkpoint compatibility or acceptance.

| Entrypoint | Purpose | Additional required inputs |
|---|---|---|
| `a15_native.py` | Original policy through the target's loopback service | None; optional `--port`, `--validation-noise` |
| `revo2_serve.py` | Native or declared Graph route | `--backend native\|graph`; Graph requires `--config` |
| `revo2_readapt.py` | Fresh native baseline and optional trials | `--output` run directory; optional `--inventory`, `--trials` |
| `revo2_trials.py` | Graph/structure/operator experiments on an existing baseline | `--output` existing run directory |
| `revo2_accept.py` | Fresh-process acceptance or service subprocess checks | `--output` existing run directory; optional `--part` |

Graph configuration remains separate from model resource binding. It declares
`model`, `structures`, `operators` and optional `capacity`; it does not select a
checkpoint or source. Acceptance passes all five model arguments to each native,
graph-only and final service subprocess. Frozen provenance records the requested
resources as well as the actually loaded checkpoint and imported files.

The runners retain their Revo2-specific fixture shapes, numerical criteria and
execution logic. Prepare their baseline and selected-plan artifacts as described
in [re-adaptation](../../docs/revo2_readaptation.md); an empty output directory
does not supply those artifacts. No D0 support is implied by path configuration.

The retained runners assume a single visible CUDA GPU and include allocations
on the default device and logical `cuda:0`. They are not multi-GPU adapters.
If selecting a physical GPU, expose it as the single visible device before
starting the process. Exact Revo2 operator recipes additionally enforce their
recorded PyTorch 2.7.1/cu128, Triton 3.3.1, SM120 and shape/numerical contracts;
the package's general optional-dependency minimums do not establish compatibility
with these specialized recipes. Portability of the skill does not imply that
these model-specific kernels have been validated on another environment.
Measurement entrypoints reject nonpositive sample counts, negative warmups and
ports outside 1–65535 before importing the model stack.

## Batch jobs

Provide a JSON manifest with one or both supported model variants, each at most
once. Each `output` is an existing individual experiment directory; the batch
tool's `--output` is a separate location for logs and command records.

```json
{
  "runs": [
    {
      "model": "revo2_base",
      "target": "/path/to/deployment-checkout",
      "source": "/path/to/base/src",
      "checkpoint": "/path/to/base/checkpoint",
      "vlm_path": "/path/to/vlm-assets",
      "output": "runs/base"
    },
    {
      "model": "revo2_force",
      "target": "/path/to/deployment-checkout",
      "source": "/path/to/force/src",
      "checkpoint": "/path/to/force/checkpoint",
      "vlm_path": "/path/to/vlm-assets",
      "output": "runs/force"
    }
  ]
}
```

```bash
python tools/revo2_batch.py --runs /path/to/runs.json \
  --output /path/to/batch-logs --phase final --dry-run
```

`--dry-run` validates paths and prints argument arrays without creating files or
launching jobs. Omit it to execute jobs serially. Phases are `final`, `witness`,
`shapes`, `services` and `probes`; `--samples`, `--warmups` and `--port` are forwarded
to each child. The file does not accept implicit target/checkpoint defaults.

## Report and delivery tools

These entrypoints read existing evidence and do not load a policy:

```bash
python tools/revo2_report.py --model revo2_base --output /path/to/run \
  --architecture /path/to/architecture.md --criteria /path/to/criteria.json \
  --run-id my-run-001
python tools/revo2_deliver.py --runs /path/to/runs.json --output /path/to/delivery
```

The report tool takes an existing run, an architecture document and a nonempty
JSON criteria object. `--run-id` distinguishes generated candidate IDs from the
historical 20261025 records; use a distinct identifier for each new run. Only
`--publish` writes new variants/cases into the skill's experience catalog, and
existing acceptance gates still apply. External experiment paths are retained
as absolute evidence locations; bundled experiment paths remain toolkit-relative.

Reports now derive hardware, package versions, input/output shapes and sampling
counts from the supplied run, and keep missing observations unmeasured. Explicit
workflow gates and coverage records must already be supported in `results.json`;
the assembler does not infer completed reviews or deployment from numerical passes.
See [evidence handling](../../docs/evidence.md) for data sources, pending-report
behavior, publication checks and historical evidence storage.

Delivery accepts the same run manifest but needs only `model` and `output` for
each entry, so model-loading arguments are not required. Native identity checks
still require the referenced native files and checkpoints to be accessible for
hash verification. Run
report links and final-knowledge references are computed from the supplied
locations, without fixed model-folder names or a fixed experiment date.

`a15_inventory.py` consumes explicitly named inventory directories;
`revo2_frontend_inventory.py` and `revo2_operator_probe.py` are helper modules used
by the runners, not standalone model launchers.
