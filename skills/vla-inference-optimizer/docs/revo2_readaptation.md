# Revo2 knowledge-only re-adaptation workspace

The active toolkit retains experience, guarded operator candidates, generic
runtime and native service access. It does not ship the previously completed
Revo2 acceleration adapter or a ready-to-use accepted deployment combination.
Selected historical timing records are bundled for provenance only; see
[evidence handling](evidence.md) for availability and verification. No new model optimization or latency acceptance has been performed by
this reorganization.

## Start a new experiment

Use the model's existing interpreter and actual imported source. Read the
target's handoff document and verify the paths; the placeholders below are not
automatically inferred from the repository name.

```bash
python scripts/init_experiment.py --mode readaptation --model revo2_base \
  --output experiments/revo2_base_new --model-root /absolute/model/checkout \
  --source-root /absolute/checkpoint-matched/src
python scripts/search_experiences.py --component ae --backend triton
python scripts/check_report.py experiments/revo2_base_new --stage a
```

The last command must fail until actual stage-a evidence exists. Use a separate
directory for Force. The initializer creates pending a-e reports, active knowledge
hashes and a pending comparison plan. Re-freeze source and knowledge identities
if implementation changes during the run. It never imports the old deployment.

The native-only loopback service preserves the target's actual PolicyServer:

```bash
python tools/a15_native.py --target /absolute/model/checkout \
  --model revo2_base --source /absolute/checkpoint-matched/src \
  --checkpoint /absolute/checkpoint-directory --vlm-path /absolute/vlm-assets --port 8800
```

All model-loading runners require these explicit resources. Batch, report and
delivery paths are also explicit; see [Revo2 entrypoints](../references/models/revo2.md).

The Revo2 adapter lives in `adapters/internvla_a15/deployment.py`. Start
its service with `tools/revo2_serve.py`. See [evidence handling](evidence.md)
for the available checkpoint-specific measurements and the external artifacts
needed to verify historical results.

Omit fixed noise in ordinary serving. `--validation-noise /absolute/noise.npy`
is only for offline comparison. No hardware client/controller is loaded. The
target's independent standard server entry remains available without toolkit.
There is no active `fused`/`partitioned` installer or old-config switch.

Read [retained lessons](../references/revo2-lessons.md)
and [comparison protocol](../references/readaptation.md).
Native timings, Graph timings, new-operator ablations and full service samples
must all be measured anew. Existing implementations are candidates, not accepted
choices for the new integration.

For access to archived experiments, see [historical evidence](migration.md#historical-evidence).
